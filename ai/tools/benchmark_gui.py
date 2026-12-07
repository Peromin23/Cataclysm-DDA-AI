"""Tk launcher for the integration benchmark; graceful stop at batch boundaries."""
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import webbrowser

from benchmark import PROFILES, ROOT


def main():
    root = tk.Tk()
    root.title("CDDA AI Benchmark")
    root.geometry("860x620")
    fields = dict(config=tk.StringVar(value=str(ROOT/"ai/config/environment.json")),
                  profile=tk.StringVar(value="smoke"), instances=tk.StringVar(value="1"),
                  duration=tk.StringVar(value=""), steps=tk.StringVar(value=""),
                  source=tk.StringVar(value="ascii"), model=tk.StringVar(value=""),
                  checkpoint=tk.StringVar(value=""), device=tk.StringVar(value="auto"))
    hidden = tk.BooleanVar(value=True)
    timing = tk.BooleanVar(value=True)
    tmp = tempfile.TemporaryDirectory(prefix="cdda-benchmark-gui-")
    stop_file = Path(tmp.name)/"stop"
    events = queue.Queue()
    process = None
    report_path = None
    closing = False

    form = ttk.Frame(root, padding=10)
    form.pack(fill="x")
    form.columnconfigure(1,weight=1)
    for i,(key,label) in enumerate((("config","Configuration JSON"),("profile","Profile"),("instances","Instances"),
          ("duration","Duration seconds (optional)"),("steps","Steps per slot (optional)"),
          ("source","Frame source"),("model","Model module:factory"),("checkpoint","Weights file"),("device","Device"))):
        ttk.Label(form,text=label).grid(row=i,column=0,sticky="w")
        if key in ("profile","source"):
            ttk.Combobox(form,textvariable=fields[key],state="readonly",
                         values=PROFILES if key=="profile" else ("ascii","human")).grid(row=i,column=1,sticky="ew")
        else:
            ttk.Entry(form,textvariable=fields[key]).grid(row=i,column=1,sticky="ew")
        if key in ("config","checkpoint"):
            def browse(k=key):
                p=filedialog.askopenfilename()
                if p: fields[k].set(p)
            ttk.Button(form,text="Browse",command=browse).grid(row=i,column=2)
    ttk.Checkbutton(form,text="Hidden window",variable=hidden).grid(row=9,column=1,sticky="w")
    ttk.Checkbutton(form,text="Detailed timings",variable=timing).grid(row=10,column=1,sticky="w")
    buttons=ttk.Frame(root,padding=6)
    buttons.pack(fill="x")
    log=tk.Text(root,wrap="word",height=12)
    log.pack(fill="both",expand=True,padx=10,pady=6)
    status=tk.StringVar(value="Idle")
    ttk.Label(root,textvariable=status).pack(fill="x")

    def start():
        nonlocal process,report_path
        if process is not None: return
        stop_file.unlink(missing_ok=True)
        args=[sys.executable,"-u",str(ROOT/"ai/tools/benchmark.py"),"--config",fields["config"].get(),
              "--profile",fields["profile"].get(),"--instances",fields["instances"].get(),
              "--frame-source",fields["source"].get(),"--offscreen" if hidden.get() else "--visible",
              "--stop-file",str(stop_file)]
        for key in ("duration","steps","model","checkpoint","device"):
            if fields[key].get(): args += ["--"+key,fields[key].get()]
        if not timing.get(): args.append("--no-timing")
        try:
            process=subprocess.Popen(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                     text=True,encoding="utf-8",errors="replace",
                                     env={**os.environ,"PYTHONIOENCODING":"utf-8"})
        except OSError as e:
            messagebox.showerror("Benchmark",str(e))
            return
        report_path=None
        log.delete("1.0","end")
        status.set("Running")
        proc=process
        def reader():
            for line in proc.stdout:
                events.put(("line",line))
            events.put(("exit",proc.wait()))
        threading.Thread(target=reader,daemon=True).start()

    def stop():
        if process is not None:
            stop_file.touch()
            status.set("Stop requested — waiting for active operation")

    def tick():
        nonlocal process,report_path
        try:
            while True:
                kind,value=events.get_nowait()
                if kind=="line":
                    log.insert("end",value)
                    log.see("end")
                    if value.startswith("REPORT: "):
                        report_path=Path(value[8:].strip())
                else:
                    process=None
                    status.set("Exit code "+str(value))
        except queue.Empty:
            pass
        if closing and process is None:
            tmp.cleanup()
            root.destroy()
            return
        root.after(100,tick)

    def close():
        nonlocal closing
        closing=True
        stop()

    def open_report():
        if report_path and report_path.is_file():
            webbrowser.open(report_path.as_uri())
    ttk.Button(buttons,text="Run",command=start).pack(side="left")
    ttk.Button(buttons,text="Stop safely",command=stop).pack(side="left")
    ttk.Button(buttons,text="Open report",command=open_report).pack(side="left")
    root.protocol("WM_DELETE_WINDOW",close)
    root.after(100,tick)
    root.mainloop()


if __name__=="__main__":
    main()
