"""Session analytics UI. All database work runs in Studio ReadTasks."""
import csv
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from environment.analytics import summarize, SURVIVAL_HOURS
from environment.history import list_runs
from environment.safe_io import atomic_json
from studio_widgets import update_rows

MODES={"Вся сессия":"session","Последние N действий":"steps","Последние N эпизодов":"episodes"}
NEEDS={"health":"Здоровье","hydration":"Гидратация","nutrition":"Питание","alertness":"Бодрость"}
def fmt(x, digits=1):
    return "—" if x is None else f"{x:.{digits}f}"

class AnalyticsPanel:
    def __init__(self,tabs,path,read,label):
        self.tabs,self.path,self.read,self.label=tabs,path,read,label
        self.page=ttk.Frame(tabs,padding=8)
        tabs.add(self.page,text="Навыки и выживание")
        self.runs={}
        self.result=None
        self.open_replay=None
        self.busy=False
        self.serial=0
        self.mode=tk.StringVar(value="Последние N действий")
        self.count=tk.StringVar(value="100000")
        self.session=tk.StringVar(value="Последняя сессия")
        bar=ttk.Frame(self.page);bar.pack(fill="x")
        self.session_box=ttk.Combobox(bar,textvariable=self.session,state="readonly",width=35,values=("Последняя сессия",))
        self.session_box.pack(side="left")
        self.session_box.bind("<<ComboboxSelected>>",lambda _:self.refresh())
        mode=ttk.Combobox(bar,textvariable=self.mode,state="readonly",width=24,values=tuple(MODES))
        mode.pack(side="left",padx=4)
        mode.bind("<<ComboboxSelected>>",self.change_mode)
        self.n=ttk.Entry(bar,textvariable=self.count,width=11);self.n.pack(side="left")
        self.n.bind("<Return>",lambda _:self.refresh())
        ttk.Button(bar,text="Обновить",command=self.refresh).pack(side="left",padx=4)
        ttk.Button(bar,text="JSON",command=self.export).pack(side="left")
        ttk.Button(bar,text="CSV",command=lambda:self.export(True)).pack(side="left",padx=4)
        self.status=tk.StringVar(value="Нет данных")
        ttk.Label(self.page,textvariable=self.status,wraplength=1050).pack(fill="x",pady=4)
        notebook=ttk.Notebook(self.page);notebook.pack(fill="both",expand=True)
        self.survival=ttk.Frame(notebook);notebook.add(self.survival,text="Выживание / потребности")
        self.summary=tk.StringVar()
        ttk.Label(self.survival,textvariable=self.summary,justify="left",wraplength=1050).pack(fill="x",pady=4)
        self.chart=tk.Canvas(self.survival,height=180,background="#f6f7f9",highlightthickness=0)
        self.chart.pack(fill="x");self.chart.bind("<Configure>",lambda _:self.draw())
        self.needs=self.table(self.survival,("Потребность","Минимум %","Среднее %","Максимум %","Замеры"),(180,110,110,110,100),4)
        self.reasons=self.table(self.survival,("Причина","Эпизодов"),(460,100),5)
        skill=ttk.Frame(notebook);notebook.add(skill,text="Навыки / события")
        ttk.Label(skill,text="Фактические события и наблюдаемые восстановления; количество не является вероятностью успеха.").pack(anchor="w")
        self.skills=self.table(skill,("Событие","Кол-во","Сумма","Эпизодов","Первый шаг","Последний шаг","Награда"),(340,80,85,80,110,110,90),13)
        milestones=ttk.Frame(notebook);notebook.add(milestones,text="Достижения")
        self.milestones=self.table(milestones,("Первое событие в сессии","Шаг"),(500,120),9)
        self.events=self.table(milestones,("Последние события диапазона","Шаг","Игра","Эпизод","Игровых ч"),(390,105,65,90,90),8)
        self.events.bind("<Double-1>",self.open_selected_event)
        behavior=ttk.Frame(notebook);notebook.add(behavior,text="Действия / PPO")
        self.behavior=tk.StringVar()
        ttk.Label(behavior,textvariable=self.behavior,justify="left",wraplength=1050).pack(fill="x")
        self.actions=self.table(behavior,("Клавиша","Кол-во","Доля %"),(150,110,100),11)
        self.rewards=self.table(behavior,("Награда","Значение"),(260,120),7)
        tabs.bind("<<NotebookTabChanged>>",self.on_tab,add="+")
        self.page.after(10000,self.periodic)
    @staticmethod
    def table(parent,columns,widths,height):
        frame=ttk.Frame(parent);frame.pack(fill="both",expand=True,pady=3)
        tree=ttk.Treeview(frame,columns=tuple(range(len(columns))),show="headings",height=height)
        for i,(name,width) in enumerate(zip(columns,widths)):
            tree.heading(str(i),text=name);tree.column(str(i),width=width,stretch=i==0)
        scroll=ttk.Scrollbar(frame,orient="vertical",command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left",fill="both",expand=True);scroll.pack(side="right",fill="y")
        return tree
    def on_tab(self,_):
        if self.tabs.select()==str(self.page):self.refresh()
    def periodic(self):
        if self.tabs.select()==str(self.page) and not self.busy:
            self.refresh()
        self.page.after(10000,self.periodic)
    def open_selected_event(self,_):
        selected=self.events.selection()
        if self.open_replay and self.result and selected:
            self.open_replay(dict(self.result["events"][int(selected[0])],run_id=self.result["run_id"]))
    def change_mode(self,_):
        mode=MODES[self.mode.get()]
        self.count.set("20" if mode=="episodes" else "100000")
        self.n.configure(state="disabled" if mode=="session" else "normal")
        self.refresh()
    def refresh(self):
        try:
            mode=MODES[self.mode.get()]
            count=int(self.count.get()) if mode!="session" else 1
            if count<1 or count>1000000000:raise ValueError("Укажите N от 1 до 1 000 000 000")
        except ValueError as exc:
            self.status.set(str(exc));return
        selected=self.runs.get(self.session.get())
        self.serial+=1;serial=self.serial
        self.busy=True
        self.status.set("Чтение статистики…")
        def work():
            runs=list_runs(self.path)
            run=next((r for r in runs if r["id"]==selected),None) or (runs[0] if runs else None)
            return runs,summarize(self.path,run["id"],mode,count) if run else None
        def done(payload):
            if serial!=self.serial:return
            self.busy=False
            runs,result=payload
            self.runs={datetime.fromtimestamp(r["started"]).strftime("%d.%m %H:%M")+" | "+r["id"][:8]:r["id"] for r in runs}
            self.session_box.configure(values=("Последняя сессия",*self.runs))
            if self.session.get() not in ("Последняя сессия",*self.runs):self.session.set("Последняя сессия")
            self.result=result
            if result:self.render()
            else:self.status.set("Нет записанных сессий")
        def failed(exc):
            if serial==self.serial:
                self.busy=False
                self.status.set(str(exc))
        self.read("scoped-analytics",work,done,failed)
    def event_label(self,k):
        if k.startswith("gameplay."):
            return {"gameplay.sleep":"Сон (начало)","gameplay.drink":"Выпит напиток","gameplay.eat":"Принята пища"}.get(k,k)
        if k.startswith("achievement."):return "Достижение: "+k.split(".",1)[1]
        if k.startswith("observed.recovery."):return "Восстановление: "+NEEDS.get(k.split(".")[-1],k)
        if k.startswith("observed."):return k
        return self.label(k)
    def render(self):
        d=self.result;l=d["life"];base=d["base"]
        self.status.set(f"Сессия {d['run_id'][:8]} | {d['mode']} | шаги {d['start']-base:,}…{d['end']-base:,} | "+("Телеметрия событий" if d["telemetry_available"] else "Старый формат: события отсутствуют"))
        self.summary.set(f"Завершено: {l['completed']} | жизней без крашей: {l['terminal']} | среднее {fmt(l['mean']/3600 if l['mean'] is not None else None)} ч | медиана {fmt(l['median']/3600 if l['median'] is not None else None)} ч | рекорд {fmt(l['maximum']/3600 if l['maximum'] is not None else None)} ч")
        update_rows(self.needs,[(k,(NEEDS[k],fmt(r["min"]),fmt(r["mean"]),fmt(r["max"]),r["count"]),()) for k,r in d["needs"].items()])
        update_rows(self.reasons,[(k,(k,v),()) for k,v in sorted(l["reasons"].items(),key=lambda x:-x[1])])
        update_rows(self.skills,[(r["kind"],(self.event_label(r["kind"]),r["n"],fmt(r["amount"],2),r["episodes"],r["first"]-base,r["last"]-base,fmt(r["reward"],3)),()) for r in d["skills"]])
        update_rows(self.milestones,[(r["kind"],(self.event_label(r["kind"]),r["steps"]-base),()) for r in d["milestones"]])
        update_rows(self.events,[(str(i),(self.event_label(r["kind"]),r["steps"]-base,r["slot"],r["episode"],fmt(r["seconds"]/3600)),()) for i,r in enumerate(d["events"])])
        c=d["counters"]
        if c:
            n=c["steps"]
            scope=(f"По границам сохранённых замеров: {c['start']-base:,}…{c['end']-base:,}" if c["start"] is not None else f"Эпизодов с новой телеметрией: {c['covered']}/{l['completed']} | максимум действий без времени: {c['idle_max']}")
            text=f"{scope} | действий: {n:,} | без времени: {fmt(100*c['no_time']/n if n else None)}% | награда: {fmt(c['reward'],3)} | энтропия клавиш: {fmt(c['action_entropy'],3)}"
            text+="\nПоследний PPO: "+" | ".join(f"{k}: {fmt(c['training'][k],4)}" for k in ("entropy","approx_kl","clip_fraction","value_loss","rollout_reward","grad_norm","explained_variance","gru_rms","gru_saturation") if isinstance(c["training"].get(k),(float,int)))
            actions=sorted(c["actions"].items(),key=lambda x:-x[1])
            update_rows(self.actions,[(k,(k,int(v),fmt(v*100/n if n else None)),()) for k,v in actions])
            update_rows(self.rewards,[(k,(self.label(k),fmt(v,3)),()) for k,v in c["rewards"].items()])
        else:
            text="Общие счётчики действий не относятся однозначно к выбранным завершённым эпизодам."
            update_rows(self.actions,[]);update_rows(self.rewards,[])
        self.behavior.set(text);self.draw()
    def draw(self):
        self.chart.delete("all")
        if not self.result:return
        l=self.result["life"];n=l["terminal"]
        w=max(100,self.chart.winfo_width());h=max(100,self.chart.winfo_height())
        for i,hours in enumerate(SURVIVAL_HOURS):
            x=8+i*(w-16)/len(SURVIVAL_HOURS);bw=(w-16)/len(SURVIVAL_HOURS)-10
            count=l["thresholds"][str(hours)];p=count/n if n else 0
            self.chart.create_rectangle(x,h-25-(h-50)*p,x+bw,h-25,fill="#365eab",outline="")
            self.chart.create_text(x+bw/2,h-12,text=f"{hours} ч")
            self.chart.create_text(x+bw/2,h-33-(h-50)*p,text=f"{p*100:.0f}%" if n else "—")
    def export(self,as_csv=False):
        if not self.result:return
        path=filedialog.asksaveasfilename(defaultextension=".csv" if as_csv else ".json")
        if not path:return
        try:
            if as_csv:
                with open(path,"w",newline="",encoding="utf-8-sig") as out:
                    writer=csv.DictWriter(out,fieldnames=("kind","n","amount","episodes","first","last","reward"))
                    writer.writeheader()
                    for row in self.result["skills"]:writer.writerow(row)
            else:atomic_json(path,self.result)
        except Exception as exc:messagebox.showerror("Экспорт",str(exc))
