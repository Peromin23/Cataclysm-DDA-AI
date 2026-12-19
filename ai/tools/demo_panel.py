"""Studio demonstration controls. GUI owns widgets; worker owns game/training."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox,simpledialog
from datetime import datetime
from PIL import Image,ImageTk
from environment.demonstrations import list_demos,read_meta,iter_chunks
from environment.env import load_manifest
from environment.behavior_cloning import BCConfig
from environment.library import export_demos,import_demos,annotate_demo,demo_annotation,delete_demo


from environment.human_input import action_from_key
from studio_widgets import update_rows
from studio_viewer import FrameViewer
import numpy as np


class DemoPanel:
    def __init__(self,tabs,root_dir,on_action,on_record,on_stop_record,on_train,on_cancel,submit=None,protected_demos=None,readers=None):
        self.root_dir=Path(root_dir)
        self.submit=submit
        self.readers=readers
        self.annotations={}
        self.preview_window=None
        self.last_render=None
        self.fullscreen=None
        self.fullscreen_screen=None
        self.preview_serial=0
        self.protected_demos=protected_demos or (lambda:[])
        self.manage_buttons=[]
        self.actions=load_manifest()[0]
        self.on_action=on_action
        self.tab=ttk.Frame(tabs,padding=10)
        tabs.add(self.tab,text="Демонстрации")
        self.tabs=tabs
        self.rows={}
        self.photo=None
        self.record_text=tk.StringVar(value="Выберите manual и запустите игру")
        self.train_text=tk.StringVar(value="Обучение выполняется без запуска игры")
        bar=ttk.Frame(self.tab)
        bar.pack(fill="x")
        self.record=ttk.Button(bar,text="Начать запись",command=on_record,state="disabled")
        self.record.pack(side="left")
        self.stop_record=ttk.Button(bar,text="Остановить запись",command=on_stop_record,state="disabled")
        self.stop_record.pack(side="left",padx=4)
        ttk.Button(bar,text="Обновить список",command=self.refresh).pack(side="left",padx=4)
        ttk.Label(bar,textvariable=self.record_text,wraplength=750).pack(side="left",padx=8)
        panes=ttk.Panedwindow(self.tab,orient="horizontal")
        panes.pack(fill="both",expand=True,pady=4)
        play=ttk.Frame(panes)
        library=ttk.Frame(panes)
        panes.add(play,weight=3)
        panes.add(library,weight=2)
        play_bar=ttk.Frame(play)
        play_bar.pack(fill="x")
        ttk.Label(play_bar,text="Ручная игра: щёлкните по кадру для ввода.").pack(side="left")
        self.fullscreen_button=ttk.Button(play_bar,text="На весь экран (Ctrl+F11)",
                                          command=self.toggle_fullscreen,state="disabled")
        self.fullscreen_button.pack(side="right",padx=4)
        self.screen=tk.Canvas(play,background="#222222",takefocus=True,highlightthickness=2,
                              highlightcolor="#32976d",highlightbackground="#999999")
        self.screen.pack(fill="both",expand=True)
        self.screen.bind("<Button-1>",lambda _:self.screen.focus_set())
        self.screen.bind("<KeyPress>",self.key)
        self.screen.bind("<Configure>",lambda _:self.draw_screen())
        self.rgb=None
        self.manual_active=False
        self.manual_ready=False
        ttk.Label(play,text="Одна клавиша на подтверждённый кадр; ввод во время обработки не ставится в очередь.").pack(anchor="w")
        ttk.Label(library,text=str(self.root_dir),wraplength=480).pack(fill="x")
        cols=("name","steps","profile","end")
        self.table=ttk.Treeview(library,columns=cols,show="headings",selectmode="extended",height=9)
        for k,title,width in zip(cols,("Запись","Шаги","Профиль","Завершение"),(145,65,90,110)):
            self.table.heading(k,text=title)
            self.table.column(k,width=width)
        y=ttk.Scrollbar(library,orient='vertical',command=self.table.yview);y.pack(side='right',fill='y')
        self.table.configure(yscrollcommand=y.set)
        self.table.pack(fill="both",expand=True)
        self.table.bind("<<TreeviewSelect>>",lambda _:self.selection_info())
        self.details=tk.StringVar(value="Выберите записи (Ctrl/Shift)")
        ttk.Label(library,textvariable=self.details,wraplength=480).pack(fill="x")
        self.preview_button=ttk.Button(library,text="Посмотреть запись",command=self.preview)
        self.preview_button.pack(anchor="w",pady=3)
        tools=ttk.Frame(library);tools.pack(fill='x')
        for label,fn in (('Импорт',self.import_archive),('Экспорт',self.export_archive),('Описание',self.annotate),('Удалить',self.delete)):
            b=ttk.Button(tools,text=label,command=fn);b.pack(side='left',padx=2);self.manage_buttons.append(b)
        form=ttk.Frame(self.tab)
        form.pack(fill="x",pady=4)
        self.vars={}
        defaults=BCConfig()
        for i,(key,label,value) in enumerate((
            ("epochs","Эпохи",defaults.epochs),("learning_rate","Learning rate",defaults.learning_rate),
            ("sequence_length","Длина последовательности",defaults.sequence_length),
            ("microbatch","CNN microbatch",defaults.microbatch),
            ("validation_fraction","Валидация (доля 0–1)",defaults.validation_fraction))):
            ttk.Label(form,text=label).grid(row=i//3,column=(i%3)*2,sticky="w",padx=4)
            var=tk.StringVar(value=str(value))
            self.vars[key]=var
            ttk.Entry(form,textvariable=var,width=12).grid(row=i//3,column=(i%3)*2+1,padx=4,pady=3)
        resume_bar=ttk.Frame(self.tab);resume_bar.pack(fill='x')
        self.resume_path=tk.StringVar()
        ttk.Label(resume_bar,text='BC resume (необязательно)').pack(side='left')
        ttk.Entry(resume_bar,textvariable=self.resume_path,width=55).pack(side='left',padx=4)
        b=ttk.Button(resume_bar,text='…',command=self.choose_resume);b.pack(side='left');self.manage_buttons.append(b)
        footer=ttk.Frame(self.tab)
        footer.pack(fill="x")
        self.train=ttk.Button(footer,text="Обучить на выбранных записях",command=on_train)
        self.train.pack(side="left")
        self.cancel=ttk.Button(footer,text="Отменить обучение",command=on_cancel,state="disabled")
        self.cancel.pack(side="left",padx=4)
        self.progress=ttk.Progressbar(footer,maximum=1,value=0)
        self.progress.pack(side="left",fill="x",expand=True,padx=8)
        ttk.Label(self.tab,textvariable=self.train_text,wraplength=1100).pack(fill="x")
        tabs.bind("<<NotebookTabChanged>>",self.tab_changed,add="+")

    def tab_changed(self,_):
        if self.tabs.select()==str(self.tab):
            self.refresh()
            self.draw_screen()

    def key(self,event):
        # Escape and unmodified F11 are real CDDA actions; reserve Ctrl+F11 only.
        if event.keysym=="F11" and event.state & 0x4:
            self.toggle_fullscreen()
            return "break"
        action=action_from_key(event.keysym,event.char,event.state,self.actions)
        if action is not None:
            if self.manual_ready:
                self.on_action(action)
            elif self.rgb is not None:
                self.record_text.set("Клавиша не принята: ожидание подтверждённого кадра")
        return "break"

    def toggle_fullscreen(self):
        if self.fullscreen is not None:
            self.close_fullscreen()
            return
        if not self.manual_active:
            return
        win=tk.Toplevel(self.tab)
        self.fullscreen=win
        win.title("CDDA AI — ручная игра")
        win.protocol("WM_DELETE_WINDOW",self.close_fullscreen)
        bar=ttk.Frame(win,padding=4)
        bar.pack(fill="x")
        ttk.Label(bar,textvariable=self.record_text).pack(side="left",padx=6)
        ttk.Button(bar,text="Выйти из полноэкранного режима (Ctrl+F11)",
                   command=self.close_fullscreen).pack(side="right")
        self.fullscreen_screen=tk.Canvas(win,background="#181818",highlightthickness=0,takefocus=True)
        self.fullscreen_screen.pack(fill="both",expand=True)
        self.fullscreen_screen.bind("<Button-1>",lambda _:self.fullscreen_screen.focus_set())
        self.fullscreen_screen.bind("<KeyPress>",self.key)
        self.fullscreen_screen.bind("<Configure>",lambda _:self.draw_screen())
        win.attributes("-fullscreen",True)
        self.screen.delete("all")
        self.photo=None
        self.last_render=None
        self.fullscreen_screen.focus_set()
        self.draw_screen()

    def close_fullscreen(self,restore=True):
        win,self.fullscreen=self.fullscreen,None
        self.fullscreen_screen=None
        if win is not None:
            win.destroy()
            self.photo=None
            self.last_render=None
            if restore:
                self.draw_screen()
                self.screen.focus_set()

    def update_controls(self,manual_ready,recording,can_train,training):
        self.manual_ready=manual_ready
        self.record.configure(state="normal" if manual_ready and not recording else "disabled")
        self.stop_record.configure(state="normal" if manual_ready and recording else "disabled")
        self.train.configure(state="normal" if can_train else "disabled")
        self.cancel.configure(state="normal" if training else "disabled")
        for b in self.manage_buttons:b.configure(state='normal' if can_train else 'disabled')

    def snapshot(self,s):
        d=s.get("demonstration",{})
        if s["policy"]=="manual":
            if not self.manual_active:
                self.last_render=None
            self.manual_active=True
            self.fullscreen_button.configure(state="normal")
            self.rgb=s.get("manual_rgb")
            if self.fullscreen is not None or self.tabs.select()==str(self.tab):
                self.draw_screen()
            size = "" if self.rgb is None else f" | Экран {self.rgb.shape[1]}×{self.rgb.shape[0]}"
            if s.get("rgb") is not None:
                size += f" | Вход сети {s['rgb'].shape[1]}×{s['rgb'].shape[0]}"
            self.record_text.set(("Запись: " if d.get("recording") else "Не записывается: ")+
                                 str(d.get("steps",0))+" действий"+size+(" | "+d["error"] if d.get("error") else ""))
        elif self.manual_active:
            self.clear()

    def draw_screen(self):
        screen=self.fullscreen_screen if self.fullscreen_screen is not None else self.screen
        margin=0 if self.fullscreen_screen is not None else 6
        w,h=max(1,screen.winfo_width()-margin),max(1,screen.winfo_height()-margin)
        old=self.last_render
        if old is not None and old[0:2]==(w,h) and ((self.rgb is None and old[2] is None) or
                (self.rgb is not None and old[2] is not None and np.array_equal(self.rgb,old[2]))):
            return
        self.last_render=(w,h,self.rgb)
        screen.delete("all")
        if self.rgb is None:
            self.photo=None
            screen.create_text(max(1,screen.winfo_width())/2,max(1,screen.winfo_height())/2,
                                    text=("Графический кадр недоступен.\nРазверните окно игры; для старой версии игры выберите human."
                                          if self.manual_active else "Ручной режим не запущен"),fill="white")
            return
        im=Image.fromarray(self.rgb)
        ratio=min(w/im.width,h/im.height)
        im=im.resize((max(1,int(im.width*ratio)),max(1,int(im.height*ratio))),Image.Resampling.NEAREST)
        self.photo=ImageTk.PhotoImage(im)
        screen.create_image((w+margin)/2,(h+margin)/2,image=self.photo)

    def clear(self):
        self.close_fullscreen(restore=False)
        self.fullscreen_button.configure(state="disabled")
        self.rgb=None
        self.manual_active=False
        self.last_render=None
        self.manual_ready=False
        self.draw_screen()
        self.record_text.set("Выберите manual и запустите игру")

    def refresh(self,selection=None):
        def scan():
            rows={m["path"]:m for m in list_demos(self.root_dir)}
            return rows,{p:demo_annotation(p) for p in rows}
        def done(result):
            self.rows,self.annotations=result
            update_rows(self.table,[(p,(self.annotations[p].get("title") or datetime.fromtimestamp(m["created"]).strftime("%Y-%m-%d %H:%M:%S"),
                m["steps"],m["identity"]["capture_profile_id"],m.get("end_reason") or "незавершена"),()) for p,m in self.rows.items()])
            if selection is not None:
                self.table.selection_set([p for p in selection if p in self.rows])
            self.selection_info()
        def failed(exc):self.details.set("Ошибка списка: "+str(exc))
        if self.readers is not None:
            self.readers.request("demos",scan,done,failed)
        else:
            try:done(scan())
            except Exception as exc:failed(exc)

    def selection_info(self):
        selected=[self.rows[k] for k in self.table.selection() if k in self.rows]
        suffix=""
        if len(selected)==1:
            a=self.annotations.get(selected[0]["path"],{})
            suffix=" | "+a.get("description","")+" | "+", ".join(a.get("tags",[]))
        self.details.set(f"Выбрано: {len(selected)} | действий: {sum(m['steps'] for m in selected)} | "
                         "Для валидации нужны разные эпизоды/seed."+suffix)

    def choose_resume(self):
        p=filedialog.askopenfilename(filetypes=[("BC checkpoint","*.bc-resume.pt"),("PyTorch","*.pt")])
        if p:self.resume_path.set(p)

    def import_archive(self):
        p=filedialog.askopenfilename(filetypes=[("Demonstrations","*.zip")])
        if p:self.submit("demo_import",import_demos,p,self.root_dir)

    def export_archive(self):
        paths=list(self.table.selection())
        if not paths:return
        p=filedialog.asksaveasfilename(defaultextension=".zip",filetypes=[("Demonstrations","*.zip")])
        if p:self.submit("demo_export",export_demos,paths,p)

    def annotate(self):
        ids=self.table.selection()
        if len(ids)!=1:return
        path=ids[0]
        old=demo_annotation(path)
        title=simpledialog.askstring("Название","Название записи",initialvalue=old.get("title",""))
        if title is None:return
        desc=simpledialog.askstring("Описание","Описание",initialvalue=old.get("description",""))
        if desc is None:return
        tags=simpledialog.askstring("Теги","Через запятую",initialvalue=",".join(old.get("tags",[])))
        if tags is None:return
        self.submit("demo_annotate",annotate_demo,path,title,desc,tags.split(","))

    def delete(self):
        ids=list(self.table.selection())
        if not ids:return
        try:
            protected=self.protected_demos()
        except RuntimeError as exc:
            messagebox.showerror("Демонстрации",str(exc))
            return
        if {Path(p).resolve() for p in ids}&{Path(p).resolve() for p in protected}:
            messagebox.showerror("Демонстрации","Запись используется в очереди экспериментов")
            return
        if messagebox.askyesno("Удалить",f"Удалить {len(ids)} записей без возможности восстановления?"):
            self.submit("demo_delete",self._delete_all,ids,self.root_dir)

    @staticmethod
    def _delete_all(ids,root):
        for p in ids:delete_demo(p,Path(root).parent)

    def training_request(self,seed):
        paths=list(self.table.selection())
        if not paths:
            raise ValueError("Выберите записи")
        config=BCConfig(epochs=int(self.vars["epochs"].get()),learning_rate=float(self.vars["learning_rate"].get()),
                        sequence_length=int(self.vars["sequence_length"].get()),microbatch=int(self.vars["microbatch"].get()),
                        validation_fraction=float(self.vars["validation_fraction"].get()),seed=seed)
        models=self.root_dir.parent/"models"
        models.mkdir(parents=True,exist_ok=True)
        path=filedialog.asksaveasfilename(defaultextension=".pt",filetypes=[("PyTorch weights","*.pt *.pth")],
                                          initialdir=str(models),title="Новый файл обученных весов")
        return (paths,path,config) if path else None

    def show_progress(self,p):
        if p["phase"]=="metrics":
            m=p["metrics"]
            tr=m["train"]
            va=m["validation"]
            self.train_text.set(f"Эпоха {p['epoch']}/{p['epochs']} | train loss {tr['loss']:.4f}, accuracy {tr['accuracy']:.1%}"+
                                (f" | val loss {va['loss']:.4f}, accuracy {va['accuracy']:.1%}" if va else ""))
        else:
            self.progress.configure(maximum=max(1,p["total"]),value=p["steps"])
            self.train_text.set(f"Эпоха {p['epoch']}/{p['epochs']} | {p['phase']} | {p['steps']}/{p['total']}")

    def preview(self):
        ids=self.table.selection()
        if len(ids)!=1:
            self.details.set("Для просмотра выберите одну запись")
            return
        if self.readers is None:
            self.details.set("Фоновый просмотр недоступен")
            return
        path=Path(ids[0])
        if self.preview_window is not None and self.preview_window.alive():
            self.preview_window.close()
        self.preview_serial+=1
        serial=self.preview_serial
        def done(m):
            if serial!=self.preview_serial:return
            offsets=[]
            n=0
            for chunk in m["chunks"]:
                offsets.append(n)
                n+=chunk["count"]
            cache={"index":None,"data":None}
            def load(step):
                i=max(i for i,start in enumerate(offsets) if start<=step)
                if cache["index"]!=i:
                    cache.update(index=None,data=None)
                    # Preserve prefix validation; only a single chunk remains cached.
                    for j,data in enumerate(iter_chunks(path,m)):
                        if j==i:
                            cache.update(index=i,data=data)
                            break
                d=cache["data"]
                k=step-offsets[i]
                name=self.actions[int(d["actions"][k])]["name"]
                return d["frames"][k].copy(),d["frames"][k+1].copy(),f"Клавиша {name} | reward {d['rewards'][k]:+.3f}"
            self.preview_window=FrameViewer(self.tab,self.readers,"demo-frame","Демонстрация "+path.name,n,load)
        self.readers.request("demo-meta",lambda:read_meta(path),done,lambda exc:self.details.set(str(exc)))
