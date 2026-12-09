"""Performance benchmark subprocess owned by the Studio controller."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
import tkinter as tk
from tkinter import ttk
from environment.safe_io import read_json


def run_trial(root, data, exe, device, port, slots, transitions, inference, cancel, progress):
    parent=Path(data)/"benchmarks"
    parent.mkdir(parents=True,exist_ok=True)
    name="perf-"+time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:8]
    output=parent/name
    log=parent/(name+".log")
    with tempfile.TemporaryDirectory(prefix="studio-perf-") as tmp:
        stop=Path(tmp)/"stop"
        state=Path(tmp)/"progress.json"
        args=[sys.executable,"-u",str(Path(root)/"ai/tools/performance_benchmark.py"),
              "--exe",str(exe),"--output",str(output),"--commit","local",
              "--binary-commit","local","--device",device,"--base-port",str(port),
              "--slots",str(slots),"--transitions",str(transitions),"--stop-file",str(stop),
              "--progress-file",str(state)]
        if inference:args.append("--inference-only")
        with log.open("wb") as stream:
            p=subprocess.Popen(args,cwd=root,stdout=stream,stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL,shell=False)
            last=None
            while p.poll() is None:
                if cancel.is_set() and not stop.exists():
                    stop.touch()
                    progress(dict(phase="stopping"))
                try:
                    current=read_json(state,limit=65536)
                    if current!=last and not cancel.is_set():
                        progress(current);last=current
                except (OSError,ValueError):
                    pass
                time.sleep(.2)
            code=p.wait()
    summary=output/"summary.json"
    if not summary.is_file():
        raise RuntimeError(f"Benchmark завершился с кодом {code}; журнал: {log}")
    result=read_json(summary,limit=2*1024**2)
    result["output"]=str(output)
    result["log"]=str(log)
    if code and result.get("status")!="cancelled":
        raise RuntimeError(f"{result.get('error','Benchmark failed')} | журнал: {log}")
    return result


class PerformancePanel:
    def __init__(self,tabs,root,data,settings,submit,cancel,progress):
        self.tab=ttk.Frame(tabs,padding=12)
        tabs.add(self.tab,text="Производительность")
        self.root,self.data,self.settings,self.submit=root,data,settings,submit
        self.cancel,self.progress=cancel,progress
        self.slots=tk.StringVar(value="1")
        self.transitions=tk.StringVar(value="160")
        self.inference=tk.BooleanVar(value=False)
        self.message=tk.StringVar(value="Короткий тест реальных игровых переходов; веса случайные, текущая сессия должна быть остановлена.")
        self.result=None
        form=ttk.Frame(self.tab);form.pack(fill="x")
        for i,(label,var) in enumerate((("Игровых экземпляров (1–16)",self.slots),("Переходов",self.transitions))):
            ttk.Label(form,text=label).grid(row=i,column=0,sticky='w',padx=4,pady=4)
            ttk.Entry(form,textvariable=var,width=12).grid(row=i,column=1,sticky='w')
        ttk.Checkbutton(form,text="Только инференс (без PPO)",variable=self.inference).grid(row=2,column=0,columnspan=2,sticky='w')
        ttk.Label(self.tab,text="CPU/GPU, EXE и порт берутся из раздела «Запуск». Фиксированный seed, ASCII, без Replay. Отдельная модель и миры.",wraplength=850).pack(fill='x',pady=8)
        row=ttk.Frame(self.tab);row.pack(fill='x')
        self.start_button=ttk.Button(row,text="Запустить benchmark",command=self.start)
        self.start_button.pack(side='left')
        self.stop_button=ttk.Button(row,text="Стоп",command=cancel.set,state='disabled')
        self.stop_button.pack(side='left',padx=4)
        self.folder_button=ttk.Button(row,text="Открыть отчёт",command=self.open_result,state='disabled')
        self.folder_button.pack(side='left',padx=4)
        self.bar=ttk.Progressbar(self.tab,maximum=1,value=0);self.bar.pack(fill='x',pady=8)
        ttk.Label(self.tab,textvariable=self.message,wraplength=880,justify='left').pack(fill='x')

    def controls(self,idle,running):
        self.start_button.configure(state='normal' if idle else 'disabled')
        self.stop_button.configure(state='normal' if running else 'disabled')

    def start(self):
        try:
            n,t=int(self.slots.get()),int(self.transitions.get())
            if not 1<=n<=16 or not n<=t<=10000 or t%n:
                raise ValueError("Число переходов должно делиться на число игр; предел 10000")
            exe,device,port=self.settings()
            exe=Path(exe).expanduser().resolve(strict=True)
            if not exe.is_file() or not 1<=port<=65536-n:
                raise ValueError("Неверный EXE или диапазон портов")
            self.cancel.clear()
            self.progress.take()
            if self.submit("performance",run_trial,self.root,self.data,exe,device,port,n,t,self.inference.get(),self.cancel,self.progress.put):
                self.bar.configure(maximum=t,value=0)
                self.message.set("Запуск benchmark…")
        except Exception as exc:
            self.message.set(str(exc))

    def show(self,event):
        phase=event.get("phase")
        if phase=="ppo":
            self.bar.configure(maximum=max(1,event["samples_total"]),value=event["samples"])
            self.message.set(f"PPO | эпоха {event['epoch']}/{event['epochs']} | minibatch {event['minibatches']}")
        elif phase=="stopping":
            self.message.set("Остановка после безопасной границы…")
        else:
            self.bar.configure(maximum=max(1,event.get("target",1)),value=event.get("transitions",0))
            self.message.set(f"{phase} | {event.get('transitions',0)}/{event.get('target','—')}")

    def finished(self,result):
        self.result=result
        self.folder_button.configure(state='normal')
        text=f"{result.get('status')} | переходов: {result.get('transitions',0)}"
        if result.get("transitions_per_second") is not None:
            text+=f" | {result['transitions_per_second']:.3f} переходов/с"
        if result.get("training"):
            text+=f" | PPO {result['training'].get('update_seconds',0):.2f} с"
        text+="\n"+result["output"]+"\nsummary.json, resources.json, agent-frames.zip"
        self.message.set(text)

    def open_result(self):
        if self.result:
            import webbrowser
            webbrowser.open((Path(self.result["output"])/"summary.json").as_uri())
