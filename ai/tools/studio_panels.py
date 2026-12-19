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
from environment.safe_io import read_json,atomic_json
from studio_widgets import update_rows,scroll_form
from studio_analytics import AnalyticsPanel


# Optional experiment. Keep installed reward files and the original presets intact.
MENU_REWARDS = dict(idle_grace_steps=1, idle_penalty=-0.03, idle_limit=-0.05,
                    useful_bonus=3, damage=-0.15, healing=0.03, death=-50, crash=-50)


def idle_total(count, grace, penalty, limit):
    """Undiscounted idle component for a fresh streak, matching reward_config::idle_cost."""
    extra = max(0, count - grace)
    if not limit or not penalty:
        return extra * penalty
    return (min(extra, 70) * penalty
            + min(max(0, extra - 70), 200) * (penalty + limit) / 2
            + max(0, extra - 270) * limit)


_NEED_NAMES = {"health":"Здоровье","hydration":"Вода","nutrition":"Питание","alertness":"Бодрость"}
_REWARD_NAMES = {
    "state":"Состояние", "change":"Изменение потребностей", "event":"События", "survival":"Выживание",
    "survival.time":"Время жизни", "survival.days":"Полные сутки",
    "event.damage":"Урон", "event.healing":"Лечение", "event.death":"Смерть", "event.crash":"Вылет",
    "gameplay.useful_drink":"Утоление жажды", "gameplay.useful_eat":"Утоление голода",
    "gameplay.useful_medicine":"Перевязка раны", "gameplay.useful_sleep":"Восстановление во сне",
    "event.blocked":"Запрещённое действие", "event.idle":"Бездействие",
    "activity.kill_hostile":"Убийство врага", "activity.kill_neutral":"Убийство нейтрального",
    "activity.kill_friendly":"Убийство дружественного", "activity.pulp_corpse":"Обезвреживание трупа",
    "activity.visit_new_tile":"Посещение новой клетки", "activity.discover_new_tile":"Открытие клетки",
    "activity.discover_overmap_tile":"Открытие клетки глобальной карты",
    "activity.discover_location":"Открытие локации", "activity.craft_new_recipe":"Новый рецепт",
    "activity.acquire_useful_item":"Новый полезный предмет", "activity.complete_mission":"Задание",
}
for _key,_label in _NEED_NAMES.items():
    _REWARD_NAMES["state."+_key]="Состояние: "+_label
    _REWARD_NAMES["change."+_key]="Изменение: "+_label


def reward_label(key):
    for prefix,label in (("event.practical.","Практический навык: "),("event.theoretical.","Теоретический навык: ")):
        if key.startswith(prefix):
            return label+key[len(prefix):]
    return _REWARD_NAMES.get(key,key)


def reward_diagnostic_lines(row, all_agents=None):
    """Pure formatting: never infer a reward source or add aggregate to detail."""
    lines=[]
    def heading(value):
        lines.append((value,"heading"))
    def amounts(values):
        for key,value in sorted(values.items(),key=lambda item:(-abs(item[1]),item[0])):
            if value:
                lines.append((f"  {reward_label(key)}: {value:+.6g}", "positive" if value>0 else "negative"))
    step=row.get("last_reward_step")
    heading("Последний переход" if step is None else
            f"Последний переход #{step} | {row.get('last_reward_game_seconds',0):.1f} с игрового времени")
    if step is None:
        lines.append(("Ожидание первого действия",""))
    else:
        amounts(row.get("last_reward_details",{}))
        residual=float(row.get("reward") or 0)-sum(row.get("last_reward_details",{}).values())
        if abs(residual)>1e-6:
            lines.append((f"  Не объяснено деталями: {residual:+.6g}","negative"))
    heading("Накоплено за текущий эпизод")
    amounts(row.get("episode_reward_details",{}))
    heading("Накоплено с запуска (только этот агент)")
    amounts(row.get("session_reward_details",{}))
    if all_agents is not None:
        heading("Накоплено с запуска (все агенты)")
        amounts(all_agents)
    peak=row.get("peak_reward")
    if peak:
        heading(f"Максимальная награда за действие: {peak['reward']:+.6g} | эп. {peak['episode']}, шаг {peak['step']} | {peak['action']} | {peak['seconds']:.1f} с")
        amounts(peak.get("details",{}))
        if peak.get("omitted"):
            lines.append((f"  Событий вне лимита журнала: {peak['omitted']} (суммы учтены)",""))
    heading("Последние 20 значимых переходов (включая прошлые эпизоды)")
    for item in reversed(row.get("recent_rewards",[])):
        heading(f"Эп. {item['episode']} / шаг {item['step']} | {item['action']} | {item['reward']:+.6g} | {item['seconds']:.1f} с")
        amounts(item.get("details",{}))
        if item.get("omitted"):
            lines.append((f"  Событий вне лимита журнала: {item['omitted']} (суммы учтены)",""))
    return tuple(lines)


class StudioPanels:
    def __init__(self, tabs, root_path, config, status, settings_widgets, readers=None):
        self.tabs, self.root_path, self.config, self.status = tabs, root_path, config, status
        self.readers=readers
        self.history_cache={}
        self.history_pending=None
        self.history_after=None
        self.points = deque(maxlen=600)
        self.latest = None
        self.reward_path = None
        self.reward_fields = {}
        monitor,stats=[ttk.Frame(tabs,padding=10) for _ in range(2)]
        reward_page,rewards=scroll_form(tabs)
        self.monitor_tab=monitor
        self.stats_tab = stats
        for tab, label in ((monitor,"Мониторинг"), (reward_page,"Награды"), (stats,"Статистика")):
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
                  "idle_grace_steps":"Порог бездействия", "idle_penalty":"Штраф бездействия",
                  "idle_limit":"Предельный штраф (0 — постоянный)",
                  "useful_bonus":"Бонус за полезное действие (0–10)"}
        self.activity_defaults = {"kill_hostile":2,"kill_neutral":0.1,"kill_friendly":-10,"pulp_corpse":0.5,"visit_new_tile":0.005,"discover_new_tile":0.001,"discover_overmap_tile":0.1,"discover_location":0.5,"craft_new_recipe":0.3,"acquire_useful_item":0.05,"complete_mission":5}
        activity_labels = {
            "kill_hostile": "Убийство враждебного существа",
            "kill_neutral": "Убийство нейтрального существа",
            "kill_friendly": "Убийство дружественного существа",
            "pulp_corpse": "Обезвреживание оживающего трупа",
            "visit_new_tile": "Первое посещение клетки",
            "discover_new_tile": "Открытие новой клетки",
            "discover_overmap_tile": "Открытие клетки глобальной карты",
            "discover_location": "Новый тип локации",
            "craft_new_recipe": "Новый рецепт (крафт)",
            "acquire_useful_item": "Новый тип полезного предмета",
            "complete_mission": "Выполненное задание"
        }
        labels.update(activity_labels)
        for i, (key, label) in enumerate(labels.items()):
            row, col = divmod(i, 2)
            ttk.Label(form, text=label).grid(row=row, column=col*2, sticky="w", padx=8, pady=4)
            var = tk.StringVar()
            self.reward_fields[key] = var
            widget = ttk.Entry(form, textvariable=var, width=16)
            widget.grid(row=row, column=col*2+1, sticky="w", padx=8, pady=4)
            settings_widgets.append((widget, "normal"))
        def practice_preset():
            for key, value in dict(idle_grace_steps=30, idle_penalty=-0.01,
                                   idle_limit=-0.05, useful_bonus=3).items():
                self.reward_fields[key].set(str(value))
        self.idle_preview = tk.StringVar()
        for key in ("idle_grace_steps", "idle_penalty", "idle_limit"):
            self.reward_fields[key].trace_add("write", self.preview_idle)
        ttk.Label(rewards, textvariable=self.idle_preview, wraplength=920).pack(anchor="w")
        ttk.Label(rewards, wraplength=920, text="После порога первые 70 действий получают обычный штраф, "
                  "следующие 200 — средний между обычным и предельным, далее — предельный. Бонус за "
                  "полезное действие начисляется не чаще раза в игровой час для каждого навыка.").pack(anchor="w")
        bar = ttk.Frame(rewards)
        bar.pack(fill="x")
        for label, fn in (("Перечитать", self.reload_rewards), ("Учебный профиль", practice_preset),
                          ("Меньше меню", self.menu_profile), ("Сохранить", self.save_rewards)):
            widget = ttk.Button(bar, text=label, command=fn)
            widget.pack(side="left", padx=4)
            settings_widgets.append((widget, "normal"))
        for title, dynamic in (("Выживание", False), ("Динамичный геймплей", True)):
            widget = ttk.Button(bar, text=title, command=lambda d=dynamic: self.activity_profile(d))
            widget.pack(side="left", padx=4)
            settings_widgets.append((widget, "normal"))
        ttk.Label(rewards, wraplength=920, justify="left",
                  text="«Меньше меню» меняет штрафы за простой, урон, смерть и вылет, награды за лечение "
                       "и полезные действия. Рекомендуется γ = 0.9995 и 0 секунд на дисконт в настройках PPO. "
                       "Профили заполняют поля. Нажмите «Сохранить» перед запуском.").pack(anchor="w", pady=10)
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
                                       ("Игра","Эпизод","Шаги","Секунды","Награда","Итог","Причина"),
                                       (40,55,60,65,70,75,180))
        self.episode_table.bind("<Double-1>", self.show_episode_diagnostic)
        ttk.Label(stats, text="Двойной щелчок по эпизоду — подробности завершения и пути к логам.").pack(anchor="w")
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
        self.history_chart.bind("<Configure>",lambda _:self.schedule_history())
        ttk.Label(self.history_tab,text="X — действия с начала сессии. Последние 500 записей; выживание — средняя последних 20 terminal без crash, потребности и память — среднее по доступным играм.").pack(anchor="w")
        self.history_detail=tk.Text(self.history_tab,height=10,wrap="word",state="disabled")
        self.history_detail.pack(fill="both",expand=True)
        self.history_rows={}
        self.analytics=AnalyticsPanel(tabs,self.history_path,self._read,reward_label)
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
        cfg = read_json(self.config.get())
        path = Path(cfg.get("reward_config", "ai/config/rewards.json")).expanduser()
        return (self.root_path / path).resolve() if not path.is_absolute() else path.resolve()

    def menu_profile(self):
        for key, value in MENU_REWARDS.items():
            self.reward_fields[key].set(str(value))
        self.status.set("«Меньше меню» выбран. Проверьте коэффициенты и сохраните награды перед запуском.")

    def preview_idle(self, *_):
        try:
            grace = int(self.reward_fields["idle_grace_steps"].get())
            penalty = float(self.reward_fields["idle_penalty"].get())
            limit = float(self.reward_fields["idle_limit"].get())
            if (not 0 <= grace < 2**64 or not math.isfinite(penalty) or not math.isfinite(limit)
                    or penalty > 0 or (limit and (limit > penalty or not penalty))):
                raise ValueError
            parts = [f"{n} → {idle_total(n, grace, penalty, limit):.2f}" for n in (5, 10, 49, 100, 300)]
            self.idle_preview.set("Суммарный штраф за серию действий без игрового времени    " + "    |    ".join(parts))
        except (ValueError, OverflowError):
            self.idle_preview.set("Проверьте порог и штрафы бездействия.")

    def activity_profile(self, dynamic):
        for key, value in self.activity_defaults.items():
            self.reward_fields[key].set(str(value if dynamic else 0))

    def reload_rewards(self):
        self.reward_path = None
        try:
            path = self.resolve_reward_path()
            data = read_json(path)
            defaults = {"idle_limit":0, "useful_bonus":0, "crash":-100, "idle_grace_steps":100, "idle_penalty":-.001}
            defaults.update(dict.fromkeys(self.activity_defaults, 0))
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
            updated = read_json(self.reward_path)
            for key, var in self.reward_fields.items():
                value = int(var.get()) if key == "idle_grace_steps" else float(var.get())
                negative = key in ("damage", "death", "crash", "blocked", "idle_penalty", "idle_limit")
                if not math.isfinite(value) or (abs(value) > 10000 if key in self.activity_defaults else (value > 0 if negative else value < 0)):
                    raise ValueError(f"Недопустимый коэффициент: {key}")
                if key == "idle_grace_steps" and value > 2**64-1:
                    raise ValueError("Слишком большой порог")
                if key not in updated and value == 0 and key in ("idle_limit", "useful_bonus"):
                    continue
                updated[key] = value
            limit = updated.get("idle_limit", 0)
            if limit and (limit > updated["idle_penalty"] or not updated["idle_penalty"]):
                raise ValueError("Для нарастания задайте оба штрафа. Предельный должен быть сильнее.")
            if updated.get("useful_bonus", 0) > 10:
                raise ValueError("Максимальный бонус за полезное действие равен 10")
            if updated["healing"] > -updated["damage"]:
                raise ValueError("Награда за лечение превышает штраф за урон")
            atomic_json(self.reward_path,updated)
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
        self.latest = dict(st, total_steps=total, crashes=crashes, finished=finished,
                           session_reward=snapshot.get("session_reward",0),
                           session_reward_details=snapshot.get("session_reward_details",{}),
                           reward_diagnostics=[{k:r[k] for k in ("index","needs","episode_reward_details",
                               "session_reward","session_reward_details","recent_rewards","peak_reward",
                               "last_reward_details","last_reward_events") if k in r} for r in snapshot["rows"]])
        summary = (f"Действий: {total} | Завершено эпизодов: {finished} | Вылетов: {crashes} | "
                   f"Без продвижения времени: {100*st['no_time_steps']/max(1,total-crashes):.1f}% | "
                   f"Игровое время: {st['game_seconds']/3600:.2f} ч")
        activity = " | ".join(f"{k.removeprefix('activity.')}: {v:+.3f}" for k,v in st.get("activity_rewards",{}).items())
        self.stats_text.set(summary + "\n" + " | ".join(f"{k}: {v:+.3f}" for k,v in st["rewards"].items()) + ("\nАктивность: "+activity if activity else ""))
        self.monitor_text.set(summary + f"\nRAM игр: {ram:.0f} МиБ; агент: {snapshot['agent_rss_mib']} МиБ")
        self.points.append((rate, sum(r["total_reward"] for r in snapshot["rows"]), ram,
                            snapshot["agent_rss_mib"] or 0))
        if self.tabs.select()==str(self.monitor_tab):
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

    def _read(self,key,fn,done,failed):
        if self.readers is not None:
            self.readers.request(key,fn,done,failed)
        else:
            try:done(fn())
            except Exception as exc:failed(exc)

    def refresh_history(self):
        def done(rows):
            self.history_rows={r["id"]:r for r in rows}
            result=[]
            for key,r in self.history_rows.items():
                meta=r["metadata"]
                d=r["latest"]
                steps=d.get("training") or {}
                values=(datetime.fromtimestamp(r["started"]).strftime("%Y-%m-%d %H:%M"),
                    r["policy"],"Да" if meta.get("architecture",{}).get("memory_enabled") else "Нет",
                    r["latest_steps"]-r["base_steps"],steps.get("updates","—"),r["completed"],
                    f"{r['mean_life']:.1f}" if r["mean_life"] is not None else "—",r["crashes"],r["status"])
                result.append((key,values,()))
            update_rows(self.history_table,result)
            self.history_cache.clear()
            self.history_text.set(f"{self.history_path} | последних сессий: {len(self.history_rows)}")
            self.render_history()
        self._read("history-list",lambda:list_runs(self.history_path),done,lambda exc:self.history_text.set("История: "+str(exc)))

    def schedule_history(self):
        if self.history_after is not None:
            self.history_chart.after_cancel(self.history_after)
        def draw():
            self.history_after=None
            self.render_history()
        self.history_after=self.history_chart.after(120,draw)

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
        if self.tabs.select()!=str(self.history_tab):
            return
        ids=tuple(self.history_table.selection()[:4])
        if any(k not in self.history_cache for k in ids):
            if self.history_pending==ids:
                return
            self.history_pending=ids
            def done(data):
                self.history_pending=None
                # Bound cached history to the currently selected runs.
                self.history_cache=data
                self.render_history()
            def failed(exc):
                self.history_pending=None
                self.history_text.set("История: "+str(exc))
            self._read("history-detail",lambda:{k:read_run(self.history_path,k) for k in ids},done,failed)
            return
        canvas=self.history_chart
        canvas.delete("all")
        colors=("#365eab","#25804b","#b57624","#8e5cb4")
        series,detail=[],[]
        try:
            for i,key in enumerate(self.history_table.selection()[:4]):
                d=self.history_cache[key]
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
                def export_data():
                    atomic_json(path,[read_run(self.history_path,k) for k in ids])
                self._read("history-export",export_data,lambda _:self.status.set("Экспорт: последние 500 записей каждого типа на выбранную сессию"),
                           lambda exc:messagebox.showerror("История",str(exc)))
            except Exception as exc:
                messagebox.showerror("История",str(exc))

    def render_charts(self):
        for i, series in enumerate((((0,"#25804b"),), ((1,"#365eab"),),
                                    ((2,"#365eab"),(3,"#b57624")))):
            self.draw_chart(self.charts[i], [([p[k] for p in self.points], color) for k,color in series])

    @staticmethod
    def episode_cause(e):
        reason = e.get("reason", "")
        d = e.get("diagnostic", {})
        cause = e.get("cause") or d.get("cause") or ("unknown" if reason in ("death","crash") else reason)
        names = {"unknown":"Не установлена", "asthma":"Астма", "overdose":"Передозировка",
                 "bleeding":"Кровотечение", "hypovolemia":"Гиповолемия", "redcells_loss":"Потеря эритроцитов",
                 "infection":"Инфекция", "starvation":"Голод", "dehydration":"Обезвоживание",
                 "fatal_attack":"Смертельная атака", "fatal_damage":"Смертельный урон",
                 "process_exit":"Завершение процесса", "process_signal":"Сигнал ОС",
                 "access_violation":"Нарушение доступа к памяти", "stack_overflow":"Переполнение стека",
                 "no_memory":"Недостаточно памяти", "fail_fast":"Аварийное завершение",
                 "illegal_instruction":"Недопустимая инструкция", "integer_divide_by_zero":"Деление на ноль",
                 "heap_corruption":"Повреждение кучи", "reset":"Сброс", "manual_override":"Ручное вмешательство"}
        label = names.get(cause, cause)
        extra = d.get("exit_hex") or d.get("signal") or d.get("message") or ""
        return label + (" — " + str(extra)[:150] if extra else "")

    def show_episode_diagnostic(self, event):
        iid = self.episode_table.identify_row(event.y)
        if not iid or self.latest is None:
            return
        for episode in reversed(self.latest.get("episodes", [])):
            if iid == f"{episode['slot']}:{episode['generation']}:{episode['episode']}":
                messagebox.showinfo("Причина завершения эпизода", self.episode_cause(episode) + "\\n\\n" +
                    json.dumps(episode, ensure_ascii=False, indent=2), parent=self.episode_table)
                break

    def render_tables(self):
        if self.latest is None:
            return
        st = self.latest
        update_rows(self.action_table,[(name,(name,n,f"{100*n/max(1,st['total_steps']):.1f}"),()) for name,n in st["actions"]])
        update_rows(self.episode_table,[(f"{e['slot']}:{e['generation']}:{e['episode']}",(e["slot"],e["episode"],e["steps"],
                                      f"{e['seconds']:.1f}",f"{e['reward']:+.3f}",e["reason"],self.episode_cause(e)),()) for e in reversed(st["episodes"][-200:])])

    def on_tab(self, _event):
        if self.tabs.select()==str(self.monitor_tab):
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
