"""Model, resources and sequential experiment controls."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog,messagebox,simpledialog
from environment.library import model_files,model_info,import_model,delete_model,resource_inventory,cleanup_candidates,cleanup,stopped_worlds,delete_world
from environment.experiment_queue import ExperimentQueue
from studio_widgets import update_rows

class LibraryPanel:
    def __init__(self,tabs,root,submit,apply_model,settings,protected,on_run,on_cancel,readers=None):
        self.root=Path(root)
        self.submit=submit
        self.readers=readers
        self.idle=True
        self.model_rows={}
        self.apply_model=apply_model
        self.settings=settings
        self.protected=protected
        self.queue=ExperimentQueue(self.root/"experiments")
        self.buttons=[]
        self.models=ttk.Frame(tabs,padding=10)
        tabs.add(self.models,text="Модели")
        self.model_table=self.table(self.models,("path","type","size"),("Файл","Тип","МиБ"),(660,140,80))
        self.model_text=tk.StringVar()
        self.model_table.bind('<<TreeviewSelect>>',lambda _:self.model_detail())
        ttk.Label(self.models,textvariable=self.model_text,wraplength=1100).pack(fill="x")
        b=ttk.Frame(self.models);b.pack(fill="x")
        for label,fn in (("Обновить",self.refresh_models),("Импорт весов",self.import_weights),
                         ("Выбрать модель",self.load_model),("Resume",self.resume_model),("Удалить выбранную",self.remove_model)):
            self.button(b,label,fn)
        self.resources=ttk.Frame(tabs,padding=10)
        tabs.add(self.resources,text="Ресурсы")
        self.resource_table=self.table(self.resources,("category","count","size"),("Категория","Файлов","МиБ"),(240,120,120))
        self.resource_files=self.table(self.resources,('category','path','size'),('Категория','Крупнейшие файлы (до 200)','МиБ'),(130,650,80))
        self.resource_text=tk.StringVar()
        ttk.Label(self.resources,textvariable=self.resource_text,wraplength=1100).pack(fill="x")
        limits=ttk.Frame(self.resources);limits.pack(fill='x')
        bar=ttk.Frame(self.resources);bar.pack(fill="x")
        self.keep=tk.StringVar(value="5")
        self.days=tk.StringVar(value="30")
        self.world_days=tk.StringVar(value="0")
        for label,var in (("Оставить checkpoint на запуск",self.keep),("Возраст replay, дней",self.days),("Временные миры, дней (0=нет)",self.world_days)):
            ttk.Label(limits,text=label).pack(side="left")
            ttk.Entry(limits,textvariable=var,width=5).pack(side="left",padx=4)
        self.button(bar,"Обновить",self.refresh_resources)
        self.button(bar,"Очистить служебные",self.clean)
        self.button(bar,"Удалить остановленный мир",self.remove_world)
        self.auto=tk.BooleanVar(value=False)
        ttk.Checkbutton(self.resources,text="Очистка при завершении сессии",variable=self.auto).pack(anchor="w")
        ttk.Label(self.resources,text="Демонстрации, лучшие модели и пользовательские веса не удаляются автоматически. Временные миры — только подтверждённо остановленные; сохранённые миры удаляются вручную. БД не очищается.").pack(anchor="w")
        self.experiments=ttk.Frame(tabs,padding=10)
        tabs.add(self.experiments,text="Эксперименты")
        self.job_table=self.table(self.experiments,("name","status","budget","steps","life"),
                                  ("Эксперимент","Статус","PPO updates","Шаги","Оценка жизни, с"),(280,120,110,110,140))
        bar=ttk.Frame(self.experiments);bar.pack(fill="x")
        self.name=tk.StringVar(value="Experiment")
        self.updates=tk.StringVar(value="10")
        self.eval_steps=tk.StringVar(value="256")
        self.eval_seed=tk.StringVar(value="987654")
        for label,var,width in (("Название",self.name,16),("PPO",self.updates,5),("Eval steps",self.eval_steps,6),("Eval seed",self.eval_seed,10)):
            ttk.Label(bar,text=label).pack(side="left")
            ttk.Entry(bar,textvariable=var,width=width).pack(side="left",padx=4)
        self.button(bar,"В очередь",self.add_job)
        self.button(bar,"Удалить",self.remove_job)
        self.button(bar,"Запустить очередь",on_run)
        self.cancel=ttk.Button(bar,text="Стоп",command=on_cancel,state="disabled");self.cancel.pack(side="left")
        self.job_text=tk.StringVar(value=self.queue.error or "Настройте модель/PPO и добавьте текущую конфигурацию.")
        ttk.Label(self.experiments,textvariable=self.job_text,wraplength=1100).pack(fill="x")
        self.job_table.bind("<<TreeviewSelect>>",lambda _:self.job_detail())
        tabs.bind("<<NotebookTabChanged>>",lambda _:self.tab_changed(tabs),add="+")
        self.refresh_jobs()

    def table(self,parent,cols,labels,widths):
        frame=ttk.Frame(parent);frame.pack(fill="both",expand=True)
        t=ttk.Treeview(frame,columns=cols,show="headings",selectmode="browse")
        for key,label,width in zip(cols,labels,widths):
            t.heading(key,text=label);t.column(key,width=width)
        y=ttk.Scrollbar(frame,orient="vertical",command=t.yview);t.configure(yscrollcommand=y.set)
        x=ttk.Scrollbar(frame,orient='horizontal',command=t.xview);t.configure(xscrollcommand=x.set)
        x.pack(side='bottom',fill='x');y.pack(side="right",fill="y");t.pack(fill="both",expand=True)
        return t

    def button(self,parent,label,fn):
        b=ttk.Button(parent,text=label,command=fn);b.pack(side="left",padx=3);self.buttons.append(b)

    def controls(self,idle,queue_running):
        self.idle=idle
        for b in self.buttons:
            b.configure(state="normal" if idle else "disabled")
        self.cancel.configure(state="normal" if queue_running else "disabled")

    def tab_changed(self,tabs):
        # Queue worker owns the queue while running. Do not edit/read its list.
        if self.cancel.instate(["!disabled"]):
            return
        if tabs.select()==str(self.models):self.refresh_models()
        if tabs.select()==str(self.resources):self.refresh_resources()
        if tabs.select()==str(self.experiments):self.refresh_jobs()

    def _read(self,key,fn,done,failed):
        if self.readers is not None:
            self.readers.request(key,fn,done,failed)
        else:
            try:done(fn())
            except Exception as exc:failed(exc)

    def refresh_models(self):
        def done(models):
            self.model_rows={m["path"]:m for m in models}
            update_rows(self.model_table,[(m["path"],(m["path"],m["kind"],f"{m['size']/1048576:.1f}"),()) for m in models])
            self.model_detail()
        self._read("models",lambda:model_files(self.root),done,lambda exc:self.model_text.set(str(exc)))

    def model_detail(self):
        s=self.model_table.selection()
        if s and s[0] in self.model_rows:
            self.describe_model(self.model_rows[s[0]])

    def describe_model(self,info):
        m=info.get("metadata") or {}
        a=m.get("architecture") or {}
        self.model_text.set(f"{Path(info['path']).name} | {info.get('kind','—')} | шагов {info.get('steps','—')} | PPO {info.get('updates','—')}\n"
            f"Сетка {a.get('adaptive_pool_size','—')}, GRU {a.get('gru_hidden_size','—')}, банк {'да' if a.get('memory_enabled') else 'нет / неизвестно'} | "
            f"Кадры: {m.get('frame_source','—')} | родитель: {info.get('parent') or '—'}\n{info['path']}")

    def import_weights(self):
        p=filedialog.askopenfilename(filetypes=[("PyTorch","*.pt *.pth")])
        if p and messagebox.askyesno("Импорт весов","Загружайте только модели из доверенных источников. Проверки формата не гарантируют безопасность чужих PyTorch файлов. Продолжить?"):
            self.submit("model_import",import_model,p,self.root)

    def load_model(self):
        s=self.model_table.selection()
        if s:self.submit("model_info",model_info,s[0])

    def resume_model(self):
        s=self.model_table.selection()
        if s:self.submit("model_resume",model_info,s[0])

    def remove_model(self):
        s=self.model_table.selection()
        if self.queue.error:
            self.model_text.set(self.queue.error)
            return
        if s and messagebox.askyesno("Удалить веса",s[0]):
            self.submit("resource_delete",delete_model,s[0],self.root,self.protected()+self.queue.protected())

    def refresh_resources(self):
        def scan():
            import shutil
            totals={}
            inventory=resource_inventory(self.root)
            for r in inventory:
                n,size=totals.get(r["category"],(0,0));totals[r["category"]]=(n+1,size+r["size"])
            free=shutil.disk_usage(self.root).free/1048576 if self.root.exists() else 0
            return totals,sorted(inventory,key=lambda r:r["size"],reverse=True)[:200],free
        def done(result):
            totals,files,free=result
            update_rows(self.resource_table,[(k,(k,n,f"{size/1048576:.1f}"),()) for k,(n,size) in sorted(totals.items())])
            update_rows(self.resource_files,[(r["path"],(r["category"],r["path"],f"{r['size']/1048576:.1f}"),()) for r in files])
            self.resource_text.set(f"Всего: {sum(v[1] for v in totals.values())/1048576:.1f} МиБ | свободно: {free:.0f} МиБ")
        self._read("resources",scan,done,lambda exc:self.resource_text.set(str(exc)))

    def clean(self,automatic=False):
        try:
            keep,days,world_days=int(self.keep.get()),int(self.days.get()),int(self.world_days.get())
            protected=self.protected()+self.queue.protected()
            if self.queue.error:
                raise RuntimeError("Нельзя чистить файлы: очередь повреждена, неизвестны используемые веса")
            def done(paths):
                if not self.idle:
                    self.resource_text.set("Очистка отменена: другая операция уже запущена")
                    return
                if not paths:
                    self.resource_text.set("Нет служебных файлов для очистки")
                    return
                preview="\n".join(str(p.relative_to(self.root.resolve())) for p in paths[:12])
                if automatic or messagebox.askyesno("Очистка",f"Удалить {len(paths)} старых служебных файлов/каталогов?\n\n"+preview+("\n…" if len(paths)>12 else "")):
                    # Re-evaluate the protection set at confirmation time.
                    current=self.protected()+self.queue.protected()
                    if self.queue.error or not self.submit("resource_cleanup",cleanup,self.root,keep,days,current,world_days,expected=paths):
                        self.resource_text.set("Очистка не запущена: состояние изменилось")
            self._read("cleanup-preview",lambda:cleanup_candidates(self.root,keep,days,protected,world_days),done,lambda exc:self.resource_text.set(str(exc)))
        except Exception as exc:self.resource_text.set(str(exc))

    def remove_world(self):
        worlds=list(stopped_worlds(self.root))
        if not worlds:
            self.resource_text.set("Нет подтверждённо остановленных миров")
            return
        path=filedialog.askdirectory(initialdir=str(self.root/"instances"),title="Выберите каталог поколения остановленного мира")
        if path and messagebox.askyesno("Удалить мир","Безвозвратно удалить выбранный мир?"):
            self.submit("resource_delete",delete_world,path,self.root,allow_kept=True)

    def refresh_jobs(self):
        self.job_table.delete(*self.job_table.get_children())
        for j in self.queue.jobs:
            self.job_table.insert("","end",iid=j["id"],values=(j["name"],j["status"],j["updates"],j.get("steps","—"),
              f"{j['evaluation']['mean_observed_survival_seconds']:.1f}" if j.get("evaluation") else "—"))

    def add_job(self):
        try:
            self.queue.add(self.name.get(),self.settings(),int(self.updates.get()),int(self.eval_steps.get()),int(self.eval_seed.get()))
            self.refresh_jobs()
        except Exception as exc:self.job_text.set(str(exc))

    def remove_job(self):
        if self.job_table.selection() and messagebox.askyesno("Очередь","Удалить запись очереди? Файлы результатов останутся."):
            try:self.queue.remove(self.job_table.selection());self.refresh_jobs()
            except Exception as exc:self.job_text.set(str(exc))

    def job_detail(self):
        if self.cancel.instate(["!disabled"]):return
        s=self.job_table.selection()
        if s:
            j=next((x for x in self.queue.jobs if x["id"]==s[0]),None)
            if j:self.job_text.set(json.dumps(j,ensure_ascii=False,default=str)[:2500])

    def show_progress(self,p):
        self.job_text.set(f"{p['name']} | {p['phase']} | {p['updates']}/{p['target']} | шагов {p['steps']}")
