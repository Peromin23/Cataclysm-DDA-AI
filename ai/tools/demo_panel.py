"""Studio demonstration controls. GUI owns widgets; worker owns game/training."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from datetime import datetime
from PIL import Image,ImageTk
from environment.demonstrations import list_demos,read_meta,iter_chunks
from environment.env import load_manifest
from environment.behavior_cloning import BCConfig


def action_from_key(keysym,char,state,actions=None):
    actions=load_manifest()[0] if actions is None else actions
    # Ctrl/Alt shortcuts are not part of the current single-key manifest.
    if state & (0x4|0x8|0x20000):
        return None
    special={"Return":"ENTER","Escape":"ESCAPE","Tab":"TAB","BackSpace":"BACKSPACE",
             "Delete":"DELETE","Home":"HOME","End":"END","Prior":"PAGEUP","Next":"PAGEDOWN",
             "Up":"UP","Down":"DOWN","Left":"LEFT","Right":"RIGHT","space":"SPACE",
             "KP_Insert":"KP_0","KP_End":"KP_1","KP_Down":"KP_2","KP_Next":"KP_3",
             "KP_Left":"KP_4","KP_Begin":"KP_5","KP_Right":"KP_6","KP_Home":"KP_7",
             "KP_Up":"KP_8","KP_Prior":"KP_9","KP_Delete":"KP_PERIOD",
             "KP_Decimal":"KP_PERIOD","KP_Add":"KP_PLUS","KP_Subtract":"KP_MINUS",
             "KP_Multiply":"KP_MULTIPLY","KP_Divide":"KP_DIVIDE","KP_Enter":"KP_ENTER"}
    name=special.get(keysym)
    if name is None and (keysym in {f"F{i}" for i in range(1,13)} or
                         keysym in {f"KP_{i}" for i in range(10)}):
        name=keysym
    if name is None and len(char)==1 and 32<=ord(char)<=126:
        name="SPACE" if char==" " else char
    return next((a["id"] for a in actions if a["name"]==name),None)


class DemoPanel:
    def __init__(self,tabs,root_dir,on_action,on_record,on_stop_record,on_train,on_cancel):
        self.root_dir=Path(root_dir)
        self.root_dir.mkdir(parents=True,exist_ok=True)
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
        ttk.Label(play,text="Ручная игра: щёлкните по кадру, затем нажимайте игровые клавиши.").pack(anchor="w")
        self.screen=tk.Canvas(play,background="#222222",takefocus=True,highlightthickness=2,
                              highlightcolor="#32976d",highlightbackground="#999999")
        self.screen.pack(fill="both",expand=True)
        self.screen.bind("<Button-1>",lambda _:self.screen.focus_set())
        self.screen.bind("<KeyPress>",self.key)
        self.screen.bind("<Configure>",lambda _:self.draw_screen())
        self.rgb=None
        self.manual_ready=False
        ttk.Label(play,text="Одна клавиша на подтверждённый кадр; ввод во время обработки не ставится в очередь.").pack(anchor="w")
        ttk.Label(library,text=str(self.root_dir),wraplength=480).pack(fill="x")
        cols=("name","steps","profile","end")
        self.table=ttk.Treeview(library,columns=cols,show="headings",selectmode="extended",height=9)
        for k,title,width in zip(cols,("Запись","Шаги","Профиль","Завершение"),(145,65,90,110)):
            self.table.heading(k,text=title)
            self.table.column(k,width=width)
        self.table.pack(fill="both",expand=True)
        self.table.bind("<<TreeviewSelect>>",lambda _:self.selection_info())
        self.details=tk.StringVar(value="Выберите записи (Ctrl/Shift)")
        ttk.Label(library,textvariable=self.details,wraplength=480).pack(fill="x")
        self.preview_button=ttk.Button(library,text="Посмотреть запись",command=self.preview)
        self.preview_button.pack(anchor="w",pady=3)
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

    def key(self,event):
        action=action_from_key(event.keysym,event.char,event.state,self.actions)
        if action is not None and self.manual_ready:
            self.on_action(action)
        return "break"

    def update_controls(self,manual_ready,recording,can_train,training):
        self.manual_ready=manual_ready
        self.record.configure(state="normal" if manual_ready and not recording else "disabled")
        self.stop_record.configure(state="normal" if manual_ready and recording else "disabled")
        self.train.configure(state="normal" if can_train else "disabled")
        self.cancel.configure(state="normal" if training else "disabled")

    def snapshot(self,s):
        d=s.get("demonstration",{})
        if s["policy"]=="manual":
            self.rgb=s["rgb"]
            self.draw_screen()
            self.record_text.set(("Запись: " if d.get("recording") else "Не записывается: ")+
                                 str(d.get("steps",0))+" действий"+(" | "+d["error"] if d.get("error") else ""))
        else:
            self.clear()

    def draw_screen(self):
        self.screen.delete("all")
        if self.rgb is None:
            self.photo=None
            self.screen.create_text(max(1,self.screen.winfo_width())/2,max(1,self.screen.winfo_height())/2,
                                    text="Ручной режим не запущен",fill="white")
            return
        im=Image.fromarray(self.rgb)
        w,h=max(1,self.screen.winfo_width()-6),max(1,self.screen.winfo_height()-6)
        im.thumbnail((w,h))
        self.photo=ImageTk.PhotoImage(im)
        self.screen.create_image((w+6)/2,(h+6)/2,image=self.photo)

    def clear(self):
        self.rgb=None
        self.manual_ready=False
        self.draw_screen()
        self.record_text.set("Выберите manual и запустите игру")

    def refresh(self):
        try:
            old=set(self.table.selection())
            self.rows={m["path"]:m for m in list_demos(self.root_dir)}
            self.table.delete(*self.table.get_children())
            for path,m in self.rows.items():
                self.table.insert("","end",iid=path,values=(
                    datetime.fromtimestamp(m["created"]).strftime("%Y-%m-%d %H:%M:%S"),
                    m["steps"],m["identity"]["capture_profile_id"],
                    m.get("end_reason") or "незавершена"))
            self.table.selection_set([k for k in old if k in self.rows])
            self.selection_info()
        except Exception as exc:
            self.details.set("Ошибка списка: "+str(exc))

    def selection_info(self):
        selected=[self.rows[k] for k in self.table.selection() if k in self.rows]
        self.details.set(f"Выбрано: {len(selected)} | действий: {sum(m['steps'] for m in selected)} | "
                         "Для валидации нужны разные эпизоды/seed.")

    def training_request(self,seed):
        paths=list(self.table.selection())
        if not paths:
            raise ValueError("Выберите записи")
        config=BCConfig(epochs=int(self.vars["epochs"].get()),learning_rate=float(self.vars["learning_rate"].get()),
                        sequence_length=int(self.vars["sequence_length"].get()),microbatch=int(self.vars["microbatch"].get()),
                        validation_fraction=float(self.vars["validation_fraction"].get()),seed=seed)
        path=filedialog.asksaveasfilename(defaultextension=".pt",filetypes=[("PyTorch weights","*.pt *.pth")],
                                          initialdir=str(self.root_dir.parent),title="Новый файл обученных весов")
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
        try:
            path=Path(ids[0])
            m=read_meta(path)
            win=tk.Toplevel(self.tab)
            win.title("Демонстрация "+path.name)
            label=ttk.Label(win)
            label.pack()
            text=tk.StringVar()
            ttk.Label(win,textvariable=text).pack()
            cache={"index":None,"data":None}
            offsets=[]
            n=0
            for chunk in m["chunks"]:
                offsets.append(n)
                n+=chunk["count"]
            def show(value):
                try:
                    step=min(n-1,max(0,int(float(value))))
                    i=max(i for i,start in enumerate(offsets) if start<=step)
                    if cache["index"]!=i:
                        # Bounded RAM: only one chunk. Validate prefix on seek.
                        for j,data in enumerate(iter_chunks(path,m)):
                            if j==i:
                                cache.update(index=i,data=data)
                                break
                    d=cache["data"]
                    k=step-offsets[i]
                    im=Image.fromarray(d["frames"][k].transpose(1,2,0))
                    label.image=ImageTk.PhotoImage(im)
                    label.configure(image=label.image)
                    text.set(f"Шаг {step+1}/{n} | клавиша {self.actions[int(d['actions'][k])]['name']} | reward {d['rewards'][k]:+.3f}")
                except Exception as exc:
                    text.set(str(exc))
            ttk.Scale(win,from_=0,to=max(0,n-1),command=show).pack(fill="x")
            show(0)
        except Exception as exc:
            messagebox.showerror("Демонстрация",str(exc))
