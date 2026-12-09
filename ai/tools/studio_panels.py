"""Read-only session analytics and pre-session reward editor for CDDA AI Studio."""
from collections import deque
import json
import math
from datetime import datetime
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from environment.history import list_runs, read_run


class StudioPanels:
    def __init__(self, tabs, root_path, config, status, settings_widgets):
        self.tabs, self.root_path, self.config, self.status = tabs, root_path, config, status
        self.points = deque(maxlen=600)
        self.latest = None
        self.reward_path = None
        self.reward_fields = {}
        monitor, rewards, stats = [ttk.Frame(tabs, padding=10) for _ in range(3)]
        self.stats_tab = stats
        for tab, label in ((monitor,"Мониторинг"), (rewards,"Награды"), (stats,"Статистика")):
            tabs.add(tab, text=label)
        self.monitor_text = tk.StringVar(value="Нет активной сессии")
        ttk.Label(monitor, textvariable=self.monitor_text, justify="left").pack(fill="x")
        self.charts = []
        for label in ("Скорость, действий/с", "Суммарная награда",
                      "RAM, МиБ: синий — игры, оранжевый — агент"):
            ttk.Label(monitor, text=label).pack(anchor="w", pady=(8,2))
            canvas = tk.Canvas(monitor, height=125, background="#f6f7f9", highlightthickness=0)
            canvas.pack(fill="both", expand=True)
            self.charts.append(canvas)
        self.reward_label = tk.StringVar(value="Файл наград не загружен")
        ttk.Label(rewards, textvariable=self.reward_label, wraplength=1100).pack(fill="x")
        form = ttk.Frame(rewards)
        form.pack(fill="x", pady=8)
        labels = {"state_hour":"Состояние / час", "survival_hour":"Выживание / час",
                  "day_bonus":"Сутки", "damage":"Урон / HP", "healing":"Лечение / HP",
                  "death":"Смерть", "crash":"Вылет", "practical":"Практический навык",
                  "theoretical":"Теоретический навык", "blocked":"Запрещённое действие",
                  "idle_grace_steps":"Порог бездействия", "idle_penalty":"Штраф бездействия"}
        for i, (key, label) in enumerate(labels.items()):
            row, col = divmod(i, 2)
            ttk.Label(form, text=label).grid(row=row, column=col*2, sticky="w", padx=8, pady=4)
            var = tk.StringVar()
            self.reward_fields[key] = var
            widget = ttk.Entry(form, textvariable=var, width=16)
            widget.grid(row=row, column=col*2+1, sticky="w", padx=8, pady=4)
            settings_widgets.append((widget, "normal"))
        bar = ttk.Frame(rewards)
        bar.pack(fill="x")
        for label, fn in (("Перечитать", self.reload_rewards), ("Сохранить", self.save_rewards)):
            widget = ttk.Button(bar, text=label, command=fn)
            widget.pack(side="left", padx=4)
            settings_widgets.append((widget, "normal"))
        ttk.Label(rewards, text="Настройки применяются при следующем запуске. Кривые и веса потребностей не меняются.").pack(anchor="w", pady=10)
        self.stats_text = tk.StringVar(value="Нет данных")
        ttk.Label(stats, textvariable=self.stats_text, justify="left", wraplength=1100).pack(fill="x")
        panes = ttk.Panedwindow(stats, orient="horizontal")
        panes.pack(fill="both", expand=True, pady=6)
        action_panel, episode_panel = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(action_panel, weight=1)
        panes.add(episode_panel, weight=2)
        self.action_table = self.table(action_panel, "Частота действий",
                                      ("Действие","Количество","Доля %"), (120,90,75))
        self.episode_table = self.table(episode_panel, "Последние завершённые эпизоды",
                                       ("Игра","Эпизод","Шаги","Секунды","Награда","Причина"),
                                       (45,60,65,85,85,120))
        ttk.Button(stats, text="Экспорт статистики (JSON)", command=self.export).pack(anchor="w")
        self.memory_tab=ttk.Frame(tabs,padding=10)
        tabs.add(self.memory_tab,text="Память")
        self.memory_text=tk.StringVar(value="Банк отключён")
        ttk.Label(self.memory_tab,textvariable=self.memory_text,justify="left",wraplength=1150).pack(fill="x")
        ttk.Label(self.memory_tab,text="Выбор игры — на вкладке «Экземпляры». Занятость: зелёный; чтение: синяя полоска; запись: оранжевая.").pack(anchor="w",pady=4)
        self.memory_canvas=tk.Canvas(self.memory_tab,background="#f6f7f9",highlightthickness=0)
        self.memory_canvas.pack(fill="both",expand=True)
        self.memory_canvas.bind("<Configure>",lambda _:self.render_memory())
        self.memory_latest=None
        self.history_path=Path(os.environ.get("CDDA_AI_DATA_DIR",str(root_path)))/"training-history.sqlite3"
        self.history_tab=ttk.Frame(tabs,padding=10)
        tabs.add(self.history_tab,text="История обучения")
        self.history_text=tk.StringVar(value=str(self.history_path))
        ttk.Label(self.history_tab,textvariable=self.history_text,wraplength=1150,justify="left").pack(fill="x")
        hbar=ttk.Frame(self.history_tab)
        hbar.pack(fill="x")
        ttk.Button(hbar,text="Обновить",command=self.refresh_history).pack(side="left")
        ttk.Button(hbar,text="Экспорт выбранного (JSON)",command=self.export_history).pack(side="left",padx=6)
        history_list=ttk.Frame(self.history_tab)
        history_list.pack(fill="x")
        self.history_table=self.table(history_list,"Сессии (Ctrl/Shift — сравнение до 4)",
                                      ("Начало","Режим","Банк","Шаги сессии","PPO","Эпизоды","Сред. жизнь, с","Вылеты","Статус"),
                                      (145,80,75,95,65,75,110,65,100))
        self.history_table.configure(selectmode="extended",height=7)
        self.history_table.bind("<<TreeviewSelect>>",lambda _:self.render_history())
        metrics=ttk.Frame(self.history_tab)
        metrics.pack(fill="x",pady=4)
        ttk.Label(metrics,text="Сравнить:").pack(side="left")
        self.history_metric=tk.StringVar(value="Выживание, с")
        selector=ttk.Combobox(metrics,textvariable=self.history_metric,state="readonly",width=35,
                             values=("Выживание, с","Награда с начала сессии","Игровое время, ч","Действий/с",
                                     "RAM агента, МиБ","RAM игр, МиБ","VRAM, МиБ","Inference, мс","PPO entropy","PPO KL",
                                     "Память: Read gate","Память: Write gate","Память: активная доля","Память: градиент",
                                     "Здоровье, %","Гидратация, %","Питание, %","Бодрость, %"))
        selector.pack(side="left",padx=4)
        selector.bind("<<ComboboxSelected>>",lambda _:self.render_history())
        self.history_chart=tk.Canvas(self.history_tab,height=170,background="#f6f7f9",highlightthickness=0)
        self.history_chart.pack(fill="both",expand=True)
        self.history_chart.bind("<Configure>",lambda _:self.render_history())
        ttk.Label(self.history_tab,text="X — действия с начала сессии. Последние 500 записей; выживание — средняя последних 20 terminal без crash, потребности и память — среднее по доступным играм.").pack(anchor="w")
        self.history_detail=tk.Text(self.history_tab,height=10,wrap="word",state="disabled")
        self.history_detail.pack(fill="both",expand=True)
        self.history_rows={}
        tabs.bind("<<NotebookTabChanged>>", self.on_tab, add="+")

    @staticmethod
    def table(parent, label, columns, widths):
        ttk.Label(parent, text=label).pack(anchor="w")
        tree = ttk.Treeview(parent, columns=columns, show="headings", height=12)
        for col, width in zip(columns, widths):
            tree.heading(col, text=col)
            tree.column(col, width=width, anchor="center")
        scroll = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        scroll.pack(side="right", fill="y")
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(fill="both", expand=True)
        return tree

    def resolve_reward_path(self):
        cfg = json.loads(Path(self.config.get()).read_text(encoding="utf-8"))
        path = Path(cfg.get("reward_config", "ai/config/rewards.json")).expanduser()
        return (self.root_path / path).resolve() if not path.is_absolute() else path.resolve()

    def reload_rewards(self):
        self.reward_path = None
        try:
            path = self.resolve_reward_path()
            data = json.loads(path.read_text(encoding="utf-8"))
            defaults = {"crash":-100, "idle_grace_steps":100, "idle_penalty":-.001}
            for key, var in self.reward_fields.items():
                var.set(str(data.get(key, defaults.get(key, ""))))
            self.reward_path = path
            self.reward_label.set(str(path))
        except Exception as exc:
            self.reward_label.set("Ошибка: " + str(exc))

    def save_rewards(self):
        try:
            if self.reward_path is None or self.resolve_reward_path() != self.reward_path:
                raise ValueError("Сначала перечитайте выбранный файл наград")
            updated = json.loads(self.reward_path.read_text(encoding="utf-8"))
            for key, var in self.reward_fields.items():
                value = int(var.get()) if key == "idle_grace_steps" else float(var.get())
                negative = key in ("damage", "death", "crash", "blocked", "idle_penalty")
                if not math.isfinite(value) or (value > 0 if negative else value < 0):
                    raise ValueError(f"Недопустимый коэффициент: {key}")
                if key == "idle_grace_steps" and value > 2**64-1:
                    raise ValueError("Слишком большой порог")
                updated[key] = value
            if updated["healing"] > -updated["damage"]:
                raise ValueError("Награда за лечение превышает штраф за урон")
            tmp = self.reward_path.with_suffix(self.reward_path.suffix + ".tmp")
            tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")
            os.replace(tmp, self.reward_path)
            self.reload_rewards()
            self.status.set("Коэффициенты сохранены; применятся при следующем запуске")
        except Exception as exc:
            messagebox.showerror("Награды", str(exc))

    def export(self):
        if self.latest is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON","*.json")])
        if path:
            try:
                Path(path).write_text(json.dumps(self.latest, ensure_ascii=False, indent=2), encoding="utf-8")
                self.status.set("Статистика экспортирована")
            except Exception as exc:
                messagebox.showerror("Экспорт", str(exc))

    @staticmethod
    def draw_chart(canvas, series):
        canvas.delete("all")
        w, h = max(80, canvas.winfo_width()), max(60, canvas.winfo_height())
        values = [v for line, _ in series for v in line]
        if not values:
            return
        low, high = min(0, min(values)), max(0, max(values))
        if high == low:
            high = low+1
        canvas.create_text(4,4,anchor="nw",text=f"{high:.2f}",fill="#475467")
        canvas.create_text(4,h-4,anchor="sw",text=f"{low:.2f}",fill="#475467")
        for line, color in series:
            if len(line)>1:
                pts = [v for i,x in enumerate(line) for v in
                       (65+i*(w-75)/(len(line)-1), 8+(high-x)/(high-low)*(h-16))]
                canvas.create_line(*pts, fill=color, width=2)

    def update(self, snapshot, rate, ram):
        st = snapshot["statistics"]
        total = snapshot["total_steps"]
        crashes = sum(r.get("crashes",0) for r in snapshot["rows"])
        finished = sum(r.get("episodes",0) for r in snapshot["rows"])
        self.latest = dict(st, total_steps=total, crashes=crashes, finished=finished)
        summary = (f"Действий: {total} | Завершено эпизодов: {finished} | Вылетов: {crashes} | "
                   f"Без продвижения времени: {100*st['no_time_steps']/max(1,total-crashes):.1f}% | "
                   f"Игровое время: {st['game_seconds']/3600:.2f} ч")
        self.stats_text.set(summary + "\n" + " | ".join(f"{k}: {v:+.3f}" for k,v in st["rewards"].items()))
        self.monitor_text.set(summary + f"\nRAM игр: {ram:.0f} МиБ; агент: {snapshot['agent_rss_mib']} МиБ")
        self.points.append((rate, sum(r["total_reward"] for r in snapshot["rows"]), ram,
                            snapshot["agent_rss_mib"] or 0))
        self.render_charts()
        self.memory_latest=snapshot
        if self.tabs.select()==str(self.memory_tab):
            self.render_memory()
        if self.tabs.select() == str(self.stats_tab):
            self.render_tables()

    def render_memory(self):
        canvas=self.memory_canvas
        canvas.delete("all")
        s=self.memory_latest or {}
        d=s.get("memory")
        if not s.get("memory_enabled"):
            self.memory_text.set("Банк отключён или нет активной сессии")
            return
        if not d:
            self.memory_text.set("Новый эпизод: ожидание первого решения")
            return
        grad=(s.get("training") or {}).get("bank_grad_norm")
        self.memory_text.set(f"Игра #{s['selected']+1}, наблюдение {d['step']} | активные (занятость ≥ 0.05): {d['active']}/{d['slots']} | "
                             f"сумма занятости: {d['occupied']:.2f}\n"
                             f"Read gate: {d['read_gate']:.4f} | Write gate: {d['write_gate']:.4f} | "
                             f"эффективное чтение: {d['effective_read']:.4f} | вклад памяти / hidden: {d['residual_ratio']:.4f} | "
                             f"L2 градиента банка (последний PPO): {grad if grad is not None else '—'}")
        n=d["slots"]
        columns=max(1,math.ceil(math.sqrt(n*2)))
        rows=math.ceil(n/columns)
        size=max(1,min((max(2,canvas.winfo_width())-8)/columns,(max(2,canvas.winfo_height())-8)/rows))
        read_max=max(d["read"],default=0) or 1
        write_max=max(d["write"],default=0) or 1
        for i,(mass,read,write) in enumerate(zip(d["occupancy"],d["read"],d["write"])):
            x=4+(i%columns)*size
            y=4+(i//columns)*size
            m=max(0,min(1,mass))
            color="#%02x%02x%02x"%(int(240-195*m),int(244-100*m),int(241-155*m))
            canvas.create_rectangle(x,y,x+size-1,y+size-1,fill=color,outline="")
            if read>0:
                canvas.create_rectangle(x,y,x+(size-1)*read/read_max,y+max(1,size*.18),fill="#365eab",outline="")
            if write>0:
                canvas.create_rectangle(x,y+size-max(1,size*.18),x+(size-1)*write/write_max,y+size-1,fill="#b57624",outline="")

    def refresh_history(self):
        try:
            selected=self.history_table.selection()
            self.history_rows={r["id"]:r for r in list_runs(self.history_path)}
            self.history_table.delete(*self.history_table.get_children())
            for key,r in self.history_rows.items():
                meta=r["metadata"]
                d=r["latest"]
                steps=d.get("training") or {}
                self.history_table.insert("","end",iid=key,values=(
                    datetime.fromtimestamp(r["started"]).strftime("%Y-%m-%d %H:%M"),
                    r["policy"],"Да" if meta.get("architecture",{}).get("memory_enabled") else "Нет",
                    r["latest_steps"]-r["base_steps"],
                    steps.get("updates","—"),r["completed"],
                    f"{r['mean_life']:.1f}" if r["mean_life"] is not None else "—",r["crashes"],r["status"]))
            self.history_table.selection_set([k for k in selected if k in self.history_rows])
            self.history_text.set(f"{self.history_path} | последних сессий: {len(self.history_rows)}")
            self.render_history()
        except Exception as exc:
            self.history_text.set("История: "+str(exc))

    @staticmethod
    def history_series(d,metric):
        base=d["run"]["base_steps"]
        if metric=="Выживание, с":
            return [(x["steps"]-base,x["mean_seconds"]) for x in d["survival"]]
        initial=d.get("baseline",{})
        def val(s):
            t=s.get("training") or {}
            resources=s.get("resources",{})
            if metric=="Награда с начала сессии":
                return s.get("totals",{}).get("total_reward",0)-initial.get("totals",{}).get("total_reward",0)
            if metric=="Игровое время, ч":
                return (s.get("game_seconds",0)-initial.get("game_seconds",0))/3600
            direct={"Действий/с":s.get("steps_per_second"),"RAM агента, МиБ":resources.get("agent_rss_mib"),
                    "RAM игр, МиБ":s.get("game_ram_mib"),"VRAM, МиБ":resources.get("cuda_used_mib"),
                    "Inference, мс":s.get("inference_ms"),"PPO entropy":t.get("entropy"),
                    "PPO KL":t.get("approx_kl"),"Память: градиент":t.get("bank_grad_norm")}
            if metric in direct:
                return direct[metric]
            if metric.startswith("Память:"):
                rows=s.get("memory",[])
                key={"Память: Read gate":"read_gate","Память: Write gate":"write_gate"}.get(metric)
                values=[r[key] for r in rows if key in r] if key else [
                    r["active"]/max(1,r["slots"]) for r in rows]
            else:
                key={"Здоровье, %":"health","Гидратация, %":"hydration","Питание, %":"nutrition","Бодрость, %":"alertness"}.get(metric)
                values=[r["values"][key] for r in s.get("needs",[]) if key in r.get("values",{})]
            return sum(values)/len(values) if values else None
        result=[]
        for row in d["samples"]:
            y=val(row["data"])
            if y is not None and math.isfinite(y):
                result.append((row["steps"]-base,y))
        return result

    def render_history(self):
        canvas=self.history_chart
        canvas.delete("all")
        colors=("#365eab","#25804b","#b57624","#8e5cb4")
        series,detail=[],[]
        try:
            for i,key in enumerate(self.history_table.selection()[:4]):
                d=read_run(self.history_path,key)
                r=d["run"]
                last=d["samples"][-1]["data"] if d["samples"] else {}
                series.append((colors[i],self.history_series(d,self.history_metric.get())))
                detail.append(f"Сессия {key[:8]} ({colors[i]})\nКонфигурация: "+json.dumps(r["metadata"],ensure_ascii=False,default=str)+
                              "\nПоследний снимок: "+json.dumps(last,ensure_ascii=False,default=str)+
                              "\nПричины окончания: "+json.dumps(d["reasons"],ensure_ascii=False))
            points=[p for _,line in series for p in line]
            w,h=max(100,canvas.winfo_width()),max(80,canvas.winfo_height())
            if points:
                x_max=max(1,max(x for x,y in points))
                y_min=min(0,min(y for x,y in points))
                y_max=max(0,max(y for x,y in points))
                if y_max==y_min:
                    y_max=y_min+1
                canvas.create_text(4,4,anchor="nw",text=f"{y_max:.3g}")
                canvas.create_text(4,h-4,anchor="sw",text=f"{y_min:.3g}")
                canvas.create_text(w-4,h-4,anchor="se",text=f"{x_max} шагов")
                for color,line in series:
                    xy=[z for x,y in line for z in (60+x*(w-70)/x_max,8+(y_max-y)/(y_max-y_min)*(h-28))]
                    if len(xy)>=4:
                        canvas.create_line(*xy,fill=color,width=2)
                    elif xy:
                        canvas.create_oval(xy[0]-2,xy[1]-2,xy[0]+2,xy[1]+2,fill=color,outline="")
            else:
                canvas.create_text(w/2,h/2,text="Нет данных для выбранной метрики")
        except Exception as exc:
            detail.append("Ошибка: "+str(exc))
        self.history_detail.configure(state="normal")
        self.history_detail.delete("1.0","end")
        self.history_detail.insert("end","\n\n".join(detail))
        self.history_detail.configure(state="disabled")

    def export_history(self):
        ids=self.history_table.selection()[:4]
        if not ids:
            return
        path=filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("JSON","*.json")])
        if path:
            try:
                # The DB retains the full history; this export is bounded to the latest 500 records per table.
                Path(path).write_text(json.dumps([read_run(self.history_path,k) for k in ids],ensure_ascii=False,indent=2),encoding="utf-8")
                self.status.set("Экспорт: последние 500 записей каждого типа на выбранную сессию")
            except Exception as exc:
                messagebox.showerror("История",str(exc))

    def render_charts(self):
        for i, series in enumerate((((0,"#25804b"),), ((1,"#365eab"),),
                                    ((2,"#365eab"),(3,"#b57624")))):
            self.draw_chart(self.charts[i], [([p[k] for p in self.points], color) for k,color in series])

    def render_tables(self):
        if self.latest is None:
            return
        st = self.latest
        for tree in (self.action_table, self.episode_table):
            tree.delete(*tree.get_children())
        for name,n in st["actions"]:
            self.action_table.insert("", "end", values=(name,n,f"{100*n/max(1,st['total_steps']):.1f}"))
        for e in reversed(st["episodes"][-200:]):
            self.episode_table.insert("", "end", values=(e["slot"],e["episode"],e["steps"],
                                      f"{e['seconds']:.1f}",f"{e['reward']:+.3f}",e["reason"]))

    def on_tab(self, _event):
        self.render_charts()
        if self.tabs.select()==str(self.memory_tab):
            self.render_memory()
        if self.tabs.select()==str(self.history_tab):
            self.refresh_history()
        if self.tabs.select() == str(self.stats_tab):
            self.render_tables()

    def clear(self):
        self.points.clear()
        self.memory_latest=None
        self.render_memory()
        for canvas in self.charts:
            canvas.delete("all")
        self.monitor_text.set("Сессия остановлена")
        # Keep the last session's statistics available for export.
