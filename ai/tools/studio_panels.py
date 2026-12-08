"""Read-only session analytics and pre-session reward editor for CDDA AI Studio."""
from collections import deque
import json
import math
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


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
        if self.tabs.select() == str(self.stats_tab):
            self.render_tables()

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
        if self.tabs.select() == str(self.stats_tab):
            self.render_tables()

    def clear(self):
        self.points.clear()
        for canvas in self.charts:
            canvas.delete("all")
        self.monitor_text.set("Сессия остановлена")
        # Keep the last session's statistics available for export.
