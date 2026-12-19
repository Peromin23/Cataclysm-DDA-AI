"""Unified desktop GUI for inference and explicitly selected PPO training."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.agent_session import AgentSession
from environment.safe_io import DataRootLease, read_json, atomic_json
from studio_runtime import Controller, Latest, ReadTasks, start_with_snapshot
from studio_widgets import GroupedNotebook, scroll_form, update_rows
from studio_settings import load_settings, save_settings, forecast, apply_world_mode
from studio_viewer import FrameViewer
from studio_perf import PerformancePanel
from environment.ppo import PPOConfig
from environment.practice import Practice
from environment.autonomy import AutonomyConfig, StopRequested
from environment.replay import load_replay, session_replays
from environment.evaluation import EvaluationConfig
from dataclasses import asdict
from environment.instance_manager import ROOT,load_config
from studio_panels import StudioPanels
from demo_panel import DemoPanel
from library_panel import LibraryPanel
from environment.behavior_cloning import train as train_bc, Cancelled as BCCancelled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "ai/config/environment.json"))
    parser.add_argument("--ui-check", action="store_true", help="Build and close the UI without launching games")
    args = parser.parse_args()
    root = tk.Tk()
    try:
        lease=DataRootLease(Path(os.environ.get("CDDA_AI_DATA_DIR",str(ROOT)))) if not args.ui_check else None
    except (OSError,ValueError,RuntimeError) as exc:
        messagebox.showerror("CDDA AI Studio",str(exc),parent=root)
        root.destroy()
        return
    root.title("CDDA AI Studio | Управление агентом")
    root.geometry(f"{min(1320,root.winfo_screenwidth()-24)}x{min(880,root.winfo_screenheight()-90)}")
    root.minsize(1000, 680)
    session = AgentSession()
    controller=Controller()
    readers=ReadTasks()
    activity=None
    controls_key=None
    preview_key=None
    budget_key=None
    last_budget=0.
    last_snapshot = None
    last_sample = 0.0
    graph_points = []
    rate = 0.0
    previous = None
    photo = None
    manual_wait_frame=False
    run_cancel=controller.run_cancel
    bc_cancel=threading.Event()
    bc_progress=Latest()
    queue_cancel=threading.Event()
    queue_progress=Latest()
    perf_cancel=threading.Event()
    perf_progress=Latest()

    config = tk.StringVar(value=args.config)
    exe = tk.StringVar()
    count = tk.StringVar(value="4")
    port = tk.StringVar(value="15001")
    source = tk.StringVar(value="human")
    observation_resolution = tk.StringVar(value="1080p")
    random_worlds = tk.BooleanVar(value=True)
    manual_resolution = tk.StringVar(value="1080p")
    hidden = tk.BooleanVar(value=True)
    keep = tk.BooleanVar(value=True)
    policy = tk.StringVar(value="model")
    device = tk.StringVar(value="auto")
    weights = tk.StringVar()
    auto_resume_path = tk.StringVar()
    auto_resume_rewards = tk.StringVar()
    seed = tk.StringVar(value="123")
    status = tk.StringVar(value="Готов к запуску")
    metrics = tk.StringVar(value="Нет активной сессии")
    preview_caption = tk.StringVar(value="Ожидание наблюдений")
    detail = tk.StringVar()
    history = tk.IntVar(value=9)
    preview_enabled = tk.BooleanVar(value=True)
    settings_widgets = []
    hot_request = None
    last_active_count = None
    hot_status = tk.StringVar(value="Настройки применяются при запуске")
    data = {}

    def read_config(path, initial=False):
        nonlocal data
        data = read_json(path)
        if not isinstance(data,dict):
            raise ValueError('Конфигурация должна быть JSON-объектом')
        exe.set(str(data.get("executable", "cataclysm-tiles.exe")))
        count.set(str(data.get("instance_count", 4)))
        port.set(str(data.get("base_port", 15001)))
        source.set(data.get("frame_source", "ascii"))
        observation_resolution.set(str(data.get("observation_height",480))+"p")
        random_worlds.set(data.get("seed_mode","random") == "random")
        hidden.set(data.get("offscreen", True))
        keep.set(data.get("keep_worlds", True))

    def browse(var, types, on_select=None, initialdir=None):
        options = dict(parent=root, filetypes=types)
        if initialdir and Path(initialdir).is_dir():
            options["initialdir"] = str(Path(initialdir))
        value = filedialog.askopenfilename(**options)
        if value:
            try:
                value = str(Path(value))  # Tk returns forward slashes even on Windows.
                if on_select:
                    on_select(value)
                var.set(value)
                if var is config:
                    panels.reload_rewards()
            except Exception as exc:
                report_error("Выбор файла", exc, modal=True)

    tabs=GroupedNotebook(root)
    instances=ttk.Frame(tabs)
    tabs.add(instances,text='Экземпляры')
    launch_page,launch_form=scroll_form(tabs)
    tabs.add(launch_page,text='Запуск')
    settings = ttk.LabelFrame(launch_form, text="Параметры запуска", padding=8)
    settings.pack(fill="x", padx=8, pady=(8, 4))
    settings.columnconfigure(1, weight=1)
    settings.columnconfigure(4, weight=1)

    def entry(label, var, row, col, width=14, choices=None, browse_types=None, callback=None):
        ttk.Label(settings, text=label).grid(row=row, column=col, sticky="w", padx=4, pady=3)
        w = (ttk.Combobox(settings, textvariable=var, values=choices, state="readonly", width=width)
             if choices else ttk.Entry(settings, textvariable=var, width=width))
        w.grid(row=row, column=col+1, sticky="ew", padx=4, pady=3)
        settings_widgets.append((w, "readonly" if choices else "normal"))
        if browse_types:
            b = ttk.Button(settings, text="…", width=3, command=lambda: browse(var, browse_types, callback))
            b.grid(row=row, column=col+2, padx=2)
            settings_widgets.append((b, "normal"))
        return w

    entry("Конфигурация", config, 0, 0, 45, browse_types=[("JSON", "*.json")], callback=read_config)
    entry("EXE игры", exe, 1, 0, 45, browse_types=[("Исполняемый файл", "*.exe"), ("Все файлы", "*")])
    entry("Веса / checkpoint", weights, 2, 0, 45, browse_types=[("PyTorch", "*.pt *.pth"), ("Все файлы", "*")],
          callback=lambda _:clear_resume())
    entry("Экземпляров", count, 3, 0)
    entry("Первый порт", port, 4, 0)
    entry("Источник кадров", source, 5, 0, choices=("ascii", "human"))
    resolution_widget=entry("Разрешение агента", observation_resolution, 5, 3, choices=("480p","720p","1080p"))
    entry("Агент", policy, 0, 3, choices=("model", "random", "training", "manual"))
    entry("Устройство", device, 1, 3, choices=("auto", "cpu", "cuda", "cuda:0"))
    entry("Seed агента", seed, 2, 3)
    entry("Графика ручной игры", manual_resolution, 3, 3, choices=("720p", "1080p", "1440p"))
    world_toggle = ttk.Checkbutton(settings, text="Новый случайный сид каждого мира", variable=random_worlds)
    world_toggle.grid(row=4,column=3,columnspan=3,sticky="w",padx=4)
    settings_widgets.append((world_toggle, "normal"))
    for col, text, var in [(0, "Скрытые окна игры", hidden), (3, "Сохранять игровые миры", keep)]:
        w = ttk.Checkbutton(settings, text=text, variable=var)
        w.grid(row=6, column=col, columnspan=3, sticky="w", padx=4)
        settings_widgets.append((w, "normal"))
    ttk.Label(settings, text="Случайные миры применяются в training и manual. Без галочки сид повторяется для каждого экземпляра. Для оценки поколений используется тестовый сид.",wraplength=650).grid(row=7, column=0, columnspan=6, sticky="w",pady=6)
    budget_text=tk.StringVar(value='Прогноз RAM будет рассчитан по конфигурации')
    ttk.Label(launch_form,textvariable=budget_text,wraplength=820,justify='left').pack(fill='x',padx=8,pady=8)
    profile_bar=ttk.Frame(launch_form)
    profile_bar.pack(fill='x',padx=8,pady=4)

    controls = ttk.Frame(root, padding=(8, 4))
    controls.pack(fill="x")
    buttons = {}
    def button(name, label, cmd):
        parent=instance_controls if name in ('reset','recover','restart','show','hide') else controls
        b = ttk.Button(parent, text=label, command=cmd)
        b.pack(side="left", padx=3)
        buttons[name] = b

    ttk.Label(root,textvariable=metrics,padding=(12,4),wraplength=920).pack(fill="x")
    metrics_bar=ttk.Frame(root,padding=(8,4));metrics_bar.pack(fill="x")
    metric_vars={k:tk.StringVar(value="—") for k in ("rate","steps","ppo","ram","vram","crashes","reward")}
    for key,label in (("rate","Действий/с"),("steps","Переходы"),("ppo","PPO"),("ram","RAM игр + агент"),("vram","VRAM"),("crashes","Вылеты"),("reward","Награда с запуска")):
        cell=ttk.LabelFrame(metrics_bar,text=label,padding=4);cell.pack(side="left",fill="x",expand=True,padx=2)
        ttk.Label(cell,textvariable=metric_vars[key],font=("TkDefaultFont",11,"bold")).pack()
    state_text=tk.StringVar(value="Готов")
    ttk.Label(controls,textvariable=state_text,padding=(10,0)).pack(side="right")
    phase_text=tk.StringVar(value="")
    ttk.Label(root,textvariable=phase_text,padding=(12,2)).pack(fill="x")
    phase_bar=ttk.Progressbar(root,mode="determinate",maximum=1,value=0)
    phase_bar.pack(fill="x",padx=12,pady=2)
    nav=ttk.Frame(root,padding=(8,4));nav.pack(fill="x")
    tabs.pack(fill="both", expand=True, padx=8, pady=4)
    panels = StudioPanels(tabs, ROOT, config, status, settings_widgets, readers=readers)
    practice_page, practice_form = scroll_form(tabs)
    tabs.add(practice_page, text="Учебные сценарии")
    practice_vars = {}
    practice_defaults = asdict(Practice(enabled=True, replay_coef=0.03))
    practice_status = tk.StringVar(value="Расписание появится после запуска обучения.")
    for row, (key, label) in enumerate((
        ("enabled", "Автоматически распределять учебные миры в режиме training"),
        ("normal_slots", "Первые N экземпляров играют в обычных мирах"),
        ("successes", "Успешных эпизодов для перехода к следующему заданию"),
        ("steps", "Максимум действий за учебный эпизод"),
        ("attempts", "Неудач подряд до временной смены задания"),
        ("replay_coef", "Вес обучения на своих успехах (0–0,2, отключить — 0)"),
        ("replay_mib", "Лимит памяти для примеров, МиБ (16–512)"),
    )):
        if key == "enabled":
            var = tk.BooleanVar(value=True)
            w = ttk.Checkbutton(practice_form, text=label, variable=var)
            w.grid(row=row, column=0, columnspan=2, sticky="w", pady=8)
        else:
            var = tk.StringVar(value=str(practice_defaults[key]))
            ttk.Label(practice_form, text=label).grid(row=row, column=0, sticky="w", pady=5, padx=4)
            w = ttk.Entry(practice_form, textvariable=var, width=12)
            w.grid(row=row, column=1, sticky="w", padx=12)
        practice_vars[key] = var
        settings_widgets.append((w, "normal"))
    for row, text in enumerate((
        "Питьё → перевязка → еда → сон. Лишние экземпляры начинают с разных заданий. "
        "Сложность растёт при следующем возвращении к освоенному заданию.",
        "Повторы используют успешные действия из всех миров. Буфер хранится до остановки сессии. "
        "Учебный прогресс сохраняется в чекпоинте. Оценка проходит в обычных мирах.",
        "Для учебных миров нужен обновлённый EXE. Нарастающий штраф и бонус за полезное действие "
        "можно включить отдельно в настройках наград. Изменения применяются при новом запуске."
    ), 8):
        ttk.Label(practice_form, text=text, wraplength=800, justify="left").grid(
            row=row, column=0, columnspan=3, sticky="w", pady=6)
    ttk.Label(practice_form, textvariable=practice_status, wraplength=900, justify="left").grid(
        row=11, column=0, columnspan=3, sticky="w", pady=10)

    def practice_settings():
        return asdict(Practice(**{k: type(v)(practice_vars[k].get()) for k, v in practice_defaults.items()}))

    model_tab_page,model_tab=scroll_form(tabs)
    tabs.add(model_tab_page,text="Нейросеть")
    model_vars = {}
    for i, (key, label, default, choices) in enumerate((
        ("pool", "Пространственная сетка (H×W)", "4x4", ("4x4","6x8","8x8","12x16")),
        ("hidden", "GRU hidden size", "256", ("128","256","512","1024")),
        ("precision", "Точность (AMP только CUDA)", "fp32", ("auto","fp32","fp16","bf16")),
        ("microbatch", "Кадров в микробатче (0 — без ограничения)", "4", None))):
        ttk.Label(model_tab, text=label).grid(row=i,column=0,sticky="w",padx=5,pady=5)
        var = tk.StringVar(value=default)
        model_vars[key] = var
        w = ttk.Combobox(model_tab,textvariable=var,values=choices,state="readonly") if choices else ttk.Entry(model_tab,textvariable=var)
        w.grid(row=i,column=1,sticky="w")
        settings_widgets.append((w,"readonly" if choices else "normal"))
    for i,(key,label,default) in enumerate((("cache","Кэш признаков неизменного кадра CNN",True),
        ("deduplicate","Повторное использование одинаковых RGB кадров",True),
        ("mlp","Раздельные MLP-головы Actor/Critic",False),("multiscale","Многомасштабное CNN (локальные детали)",False)),start=4):
        var = tk.BooleanVar(value=default)
        model_vars[key] = var
        w = ttk.Checkbutton(model_tab,text=label,variable=var)
        w.grid(row=i,column=0,columnspan=2,sticky="w",pady=4)
        settings_widgets.append((w,"normal"))
    bank_widgets=[]
    model_vars["memory_enabled"]=tk.BooleanVar(value=False)
    bank_toggle=ttk.Checkbutton(model_tab,text="Обучаемый банк воспоминаний",variable=model_vars["memory_enabled"],
                                command=lambda: refresh_buttons())
    bank_toggle.grid(row=8,column=0,columnspan=2,sticky="w",pady=4)
    settings_widgets.append((bank_toggle,"normal"))
    for row,(key,label,default,choices) in enumerate((
        ("memory_slots","Ячеек памяти","512",("64","128","256","512","1024","2048")),
        ("memory_dimension","Размер ключа и значения","256",("64","128","256","512")),
        ("memory_read_heads","Голов чтения","1",("1","2","4"))),start=9):
        ttk.Label(model_tab,text=label).grid(row=row,column=0,sticky="w",padx=5,pady=4)
        model_vars[key]=tk.StringVar(value=default)
        w=ttk.Combobox(model_tab,textvariable=model_vars[key],values=choices,state="disabled")
        w.grid(row=row,column=1,sticky="w")
        bank_widgets.append(w)
    ttk.Label(model_tab,text="Изменение сетки, GRU или голов требует совместимых весов. Stateful GRU: память на весь эпизод. FIFO: 10 кадров для просмотра.\nКэш, дедупликацию и размер микробатча можно применить на вкладке «Запуск».").grid(row=13,column=0,columnspan=2,sticky="w",pady=10)
    train_tab_page,train_tab=scroll_form(tabs)
    tabs.add(train_tab_page,text="Обучение PPO")
    ppo_vars = {}
    defaults = asdict(PPOConfig())
    ppo_labels=dict(horizon="Горизонт на игру",learning_rate="Скорость обучения",gamma="Дисконт γ",gae_lambda="GAE λ",clip="Ограничение PPO",epochs="Эпохи",minibatch="Переходов в minibatch",entropy_coef="Вес энтропии",value_coef="Вес Critic",max_grad_norm="Максимум нормы градиента",microbatch="CNN microbatch",sequence_length="Длина GRU сегмента",bc_coef="Вес обучения на демонстрациях",discount_seconds="Секунд на дисконт (0 = по действиям)")
    for i,(key,value) in enumerate(defaults.items()):
        row,col = divmod(i,2)
        ttk.Label(train_tab,text=ppo_labels[key]).grid(row=row,column=col*2,sticky="w",padx=8,pady=4)
        var = tk.StringVar(value=str(value))
        ppo_vars[key] = var
        w = ttk.Entry(train_tab,textvariable=var,width=16)
        w.grid(row=row,column=col*2+1,sticky="w",padx=8)
        settings_widgets.append((w,"normal"))
    train_status = tk.StringVar(value="Выберите training для обучения. По умолчанию inference.")
    ttk.Label(train_tab,textvariable=train_status,justify="left",wraplength=1000).grid(row=8,column=0,columnspan=4,sticky="w",pady=12)
    train_progress = ttk.Progressbar(train_tab,mode="determinate",length=500)
    train_progress.grid(row=9,column=0,columnspan=4,sticky="ew",pady=8)
    resume_path = tk.StringVar()
    allow_reward_mismatch = tk.BooleanVar(value=False)
    checkpoint_dir = tk.StringVar(value=str(Path(os.environ.get("CDDA_AI_DATA_DIR", str(ROOT))) / "checkpoints"))
    checkpoint_interval = tk.StringVar(value="1")
    checkpoint_keep = tk.StringVar(value="5")
    for row,label,var in ((10,"Возобновить checkpoint",resume_path),
                          (11,"Каталог контрольных точек",checkpoint_dir),
                          (12,"Сохранять каждые N обновлений",checkpoint_interval),
                          (13,"Хранить последних копий",checkpoint_keep)):
        ttk.Label(train_tab,text=label).grid(row=row,column=0,sticky="w",padx=8,pady=4)
        w=ttk.Entry(train_tab,textvariable=var,width=55 if row<12 else 10)
        w.grid(row=row,column=1,columnspan=2,sticky="w")
        settings_widgets.append((w,"normal"))
    def choose_resume():
        current = resume_path.get().strip()
        directory = Path(current).parent if current else Path(checkpoint_dir.get().strip())
        def select_checkpoint(_):
            clear_resume()
            weights.set("")
        browse(resume_path,[("Checkpoint","*.pt *.pth"),("Все файлы","*")],select_checkpoint,initialdir=directory)
    w=ttk.Button(train_tab,text="…",command=choose_resume)
    w.grid(row=10,column=3,sticky="w")
    settings_widgets.append((w,"normal"))
    def choose_checkpoint_dir():
        path=filedialog.askdirectory(parent=root)
        if path:
            checkpoint_dir.set(str(Path(path)))
    w=ttk.Button(train_tab,text="…",command=choose_checkpoint_dir)
    w.grid(row=11,column=3,sticky="w")
    settings_widgets.append((w,"normal"))
    checkpoint_status=tk.StringVar(value="Контрольные точки ещё не созданы")
    ttk.Label(train_tab,textvariable=checkpoint_status,wraplength=1050).grid(row=14,column=0,columnspan=4,sticky="w",pady=8)
    def save_now():
        path=filedialog.asksaveasfilename(defaultextension=".pt",filetypes=[("Checkpoint","*.pt")])
        if path:
            operate("Checkpoint",session.save_checkpoint,path)
    save_button=ttk.Button(train_tab,text="Сохранить checkpoint…",command=save_now,state="disabled")
    save_button.grid(row=15,column=0,columnspan=2,sticky="w")
    def rollback_now():
        path=filedialog.askopenfilename(filetypes=[("Checkpoint","*.pt *.pth")])
        if path and messagebox.askyesno("Откат","Отбросить текущий rollout и загрузить выбранную контрольную точку?"):
            operate("Откат",session.rollback,path)
    rollback_button=ttk.Button(train_tab,text="Откат к checkpoint…",command=rollback_now,state="disabled")
    rollback_button.grid(row=15,column=2,columnspan=2,sticky="w")
    def export_now():
        model_dir=Path(os.environ.get("CDDA_AI_DATA_DIR",str(ROOT)))/"models"
        model_dir.mkdir(parents=True,exist_ok=True)
        path=filedialog.asksaveasfilename(defaultextension=".pt",filetypes=[("PyTorch weights","*.pt")],initialdir=str(model_dir))
        if path:
            operate("Экспорт весов",session.export_weights,path)
    export_button=ttk.Button(train_tab,text="Экспорт чистых весов…",command=export_now,state="disabled")
    export_button.grid(row=16,column=0,columnspan=2,sticky="w")
    ttk.Label(train_tab,text="Resume: Adam и счётчики сохраняются. Поле весов: новая сессия. bc_coef > 0: выберите демонстрации на вкладке «Демонстрации».",
              wraplength=950).grid(row=17,column=0,columnspan=4,sticky="w",pady=4)
    reward_override_widget = ttk.Checkbutton(train_tab,
        text="Разрешить изменённые награды при Resume (на свой риск)",
        variable=allow_reward_mismatch)
    reward_override_widget.grid(row=18,column=0,columnspan=4,sticky="w",padx=8,pady=6)
    settings_widgets.append((reward_override_widget,"normal"))
    ttk.Label(train_tab,text="Сохраняет Adam и счётчики; прежние награды несопоставимы. "
              "Архитектура, действия и формат checkpoint проверяются всегда.",wraplength=950).grid(
                  row=19,column=0,columnspan=4,sticky="w",padx=8)
    auto_tab_page,auto_tab=scroll_form(tabs)
    tabs.add(auto_tab_page,text="Автономная работа")
    auto_defaults=asdict(AutonomyConfig())
    auto_vars={}
    labels={"enabled":"Автоматическое восстановление", "retries":"Попыток до нового успешного PPO",
            "max_steps":"Лимит действий", "max_updates":"Лимит обновлений PPO",
            "max_hours":"Лимит часов работы", "min_disk_mib":"Минимум свободного диска, МиБ",
            "min_ram_mib":"Минимум свободной RAM, МиБ", "max_vram_mib":"Максимум VRAM устройства, МиБ",
             "autoscale":"Автомасштабирование экземпляров", "scale_min":"Минимум игр",
             "scale_max":"Максимум игр", "scale_every_updates":"Проверять через N обновлений PPO",
             "scale_ram_margin_mib":"Дополнительный запас RAM, МиБ",
             "scale_vram_margin_mib":"Запас VRAM, МиБ"}
    for i,(key,value) in enumerate(auto_defaults.items()):
        var=tk.BooleanVar(value=value) if type(value) is bool else tk.StringVar(value=str(value))
        auto_vars[key]=var
        ttk.Label(auto_tab,text=labels[key]).grid(row=i,column=0,sticky="w",padx=8,pady=5)
        w=ttk.Checkbutton(auto_tab,variable=var) if type(value) is bool else ttk.Entry(auto_tab,textvariable=var,width=16)
        w.grid(row=i,column=1,sticky="w")
        settings_widgets.append((w,"normal"))
    auto_status=tk.StringVar(value="0 — отключить соответствующий лимит. Только training.")
    ttk.Label(auto_tab,textvariable=auto_status,wraplength=950,justify="left").grid(row=len(auto_defaults)+1,column=0,columnspan=2,sticky="w",pady=8)
    replay_tab_page,replay_tab=scroll_form(tabs)
    tabs.add(replay_tab_page,text="Записи эпизодов")
    replay_defaults=dict(enabled=True,frames=32,keep=50,reward_threshold=25.0)
    replay_vars={}
    for i,(key,value) in enumerate(replay_defaults.items()):
        var=tk.BooleanVar(value=value) if type(value) is bool else tk.StringVar(value=str(value))
        replay_vars[key]=var
        ttk.Label(replay_tab,text={"enabled":"Записывать события при training","frames":"Кадров до события",
                  "keep":"Хранить последних записей","reward_threshold":"Порог большой награды (0 — отключить)"}[key]).grid(row=i,column=0,sticky="w",padx=8,pady=5)
        w=ttk.Checkbutton(replay_tab,variable=var) if type(value) is bool else ttk.Entry(replay_tab,textvariable=var,width=16)
        w.grid(row=i,column=1,sticky="w")
        settings_widgets.append((w,"normal"))
    replay_viewer=None
    def open_replay(path=None):
        nonlocal replay_viewer
        if path is None:
            path=filedialog.askopenfilename(initialdir=checkpoint_dir.get(),filetypes=[("Replay","*.npz")])
        if not path:
            return
        if replay_viewer is not None and replay_viewer.alive():
            replay_viewer.close()
        def done(result):
            nonlocal replay_viewer
            frames,meta=result
            def load(i):
                event=meta["events"][i]
                # Modern highlights store post-action frames. Compare adjacent captures.
                after=frames[i+1] if i+1<len(frames) and not event.get("synthetic_terminal") else None
                return frames[i],after,f"Игра {meta['slot']} | эпизод {meta['episode']} | {meta.get('highlight_source','agent_legacy')} {frames.shape[-1]}×{frames.shape[-2]} | "+json.dumps(event,ensure_ascii=False)
            replay_viewer=FrameViewer(root,readers,"replay-frame","Replay | "+", ".join(meta["tags"]),len(frames),load)
        readers.request("replay-load",lambda:load_replay(path),done,lambda exc:messagebox.showerror("Replay",str(exc)))
    replay_rows = {}
    replay_filter = tk.StringVar(value="Все")
    replay_status = tk.StringVar(value="")
    replay_bar = ttk.Frame(replay_tab)
    replay_bar.grid(row=5,column=0,columnspan=2,sticky="ew",padx=8,pady=8)
    def replay_kind(tags):
        if "death" in tags or "practice_death" in tags: return "Смерть"
        if "crash" in tags: return "Краш"
        if "practice_success" in tags: return "Навык"
        if any(t.startswith("achievement.") for t in tags): return "Достижение"
        if any(t.startswith(("event.practical.","event.theoretical.","gameplay.")) for t in tags): return "Навык"
        if "survival_record" in tags: return "Рекорд"
        if "high_reward" in tags: return "Награда"
        return "Прочее"
    replay_table = ttk.Treeview(replay_tab,columns=("date","kind","detail","slot","episode","resolution"),show="headings",height=14,selectmode="browse")
    for key,label,width in (("date","Дата",140),("kind","Тип",85),("detail","Событие",290),("slot","Игра",55),("episode","Эпизод",100),("resolution","Кадры",140)):
        replay_table.heading(key,text=label)
        replay_table.column(key,width=width,stretch=key=="detail")
    replay_table.grid(row=6,column=0,columnspan=2,sticky="nsew",padx=8)
    replay_scroll=ttk.Scrollbar(replay_tab,orient="vertical",command=replay_table.yview)
    replay_scroll.grid(row=6,column=2,sticky="ns")
    replay_table.configure(yscrollcommand=replay_scroll.set)
    def render_replay_catalog():
        rows=[]
        for path,r in replay_rows.items():
            kind=replay_kind(r["tags"])
            if replay_filter.get() not in ("Все",kind): continue
            res=r["resolution"]
            resolution="×".join(map(str,res)) if isinstance(res,list) else "старый формат"
            detail=", ".join(t.replace("achievement.","Достижение: ",1) if t.startswith("achievement.") else t for t in r["tags"])
            if r["cause"]: detail+=" | "+str(r["cause"])
            if r.get("global_step") is not None: detail+=" | шаг "+str(r["global_step"])
            rows.append((path,(time.strftime("%d.%m %H:%M:%S",time.localtime(r["stamp"])),kind,detail,r["slot"],r["episode"],str(r["source"])+" "+resolution),()))
        update_rows(replay_table,rows)
        replay_status.set(f"Записей: {len(rows)} / {len(replay_rows)}")
    def refresh_replays():
        directory=Path(checkpoint_dir.get().strip() or ROOT/"checkpoints").expanduser()
        def done(rows):
            replay_rows.clear()
            replay_rows.update((r["path"],r) for r in rows)
            render_replay_catalog()
        readers.request("replay-catalog",lambda:session_replays(directory, library.root/"experiments"),done,lambda exc:replay_status.set(str(exc)))
    def open_selected_replay():
        selected=replay_table.selection()
        if selected and selected[0] in replay_rows:
            open_replay(selected[0])
    ttk.Button(replay_bar,text="Обновить",command=refresh_replays).pack(side="left")
    ttk.Button(replay_bar,text="Смотреть",command=open_selected_replay).pack(side="left",padx=4)
    ttk.Button(replay_bar,text="Открыть файл…",command=open_replay).pack(side="left",padx=4)
    replay_combo=ttk.Combobox(replay_bar,textvariable=replay_filter,state="readonly",width=14,values=("Все","Смерть","Краш","Достижение","Навык","Рекорд","Награда","Прочее"))
    replay_combo.pack(side="left",padx=4)
    replay_combo.bind("<<ComboboxSelected>>",lambda _:render_replay_catalog())
    replay_table.bind("<Double-1>",lambda _:open_selected_replay())
    ttk.Label(replay_tab,textvariable=replay_status).grid(row=7,column=0,columnspan=2,sticky="w",padx=8)
    ttk.Label(replay_tab,text="При краше нового кадра нет. Старые записи сохраняют исходное разрешение.").grid(row=8,column=0,columnspan=2,sticky="w",padx=8)
    def open_event_replay(event):
        directory=Path(checkpoint_dir.get().strip() or ROOT/"checkpoints").expanduser()
        def done(rows):
            match=next((r for r in rows if r.get("run_id")==event["run_id"]
                and r.get("global_step")==event["steps"] and str(r.get("generation"))==str(event["generation"])
                and str(r.get("episode"))==str(event["episode"]) and r.get("slot")==event["slot"]),None)
            if match:
                open_replay(match["path"])
            else:
                messagebox.showinfo("Запись события","Реплей не записан или удалён по лимиту хранения.")
        readers.request("event-replay",lambda:session_replays(directory, library.root/"experiments"),done,lambda exc:messagebox.showerror("Replay",str(exc)))
    panels.analytics.open_replay=open_event_replay
    def replay_tab_changed(_):
        if tabs.select()==str(replay_tab_page):
            refresh_replays()
    tabs.bind("<<NotebookTabChanged>>",replay_tab_changed,add="+")
    eval_tab_page,eval_tab=scroll_form(tabs)
    tabs.add(eval_tab_page,text="Оценка поколений")
    eval_defaults=asdict(EvaluationConfig())
    eval_vars={}
    for i,(key,value) in enumerate(eval_defaults.items()):
        var=tk.StringVar(value=str(value))
        eval_vars[key]=var
        ttk.Label(eval_tab,text={"interval":"Обновлений PPO между оценками (0 — отключить)",
                  "slots":"Тестовых экземпляров","steps":"Шагов на тестовый экземпляр",
                  "seed":"Начальный тестовый seed"}[key]).grid(row=i,column=0,sticky="w",padx=8,pady=4)
        w=ttk.Entry(eval_tab,textvariable=var,width=16)
        w.grid(row=i,column=1,sticky="w")
        settings_widgets.append((w,"normal"))
    eval_text=tk.StringVar(value="Оценки ещё не проведены")
    ttk.Label(eval_tab,textvariable=eval_text,wraplength=1050).grid(row=4,column=0,columnspan=3,sticky="w",pady=8)
    eval_table=ttk.Treeview(eval_tab,columns=("update","mean","max","crash","reward","status"),show="headings",height=9)
    for col,label in zip(("update","mean","max","crash","reward","status"),("PPO","Среднее, с","Максимум, с","Вылеты","Награда","Статус")):
        eval_table.heading(col,text=label)
        eval_table.column(col,width=120,anchor="center")
    eval_table.tag_configure('fault',foreground='#b42318')
    eval_table.grid(row=5,column=0,columnspan=3,sticky="nsew")
    ttk.Label(eval_tab,text="Незавершённые жизни учитываются по наблюдаемой длительности; это не итоговая продолжительность жизни.").grid(row=6,column=0,columnspan=3,sticky="w",pady=8)
    instance_controls=ttk.Frame(instances,padding=4);instance_controls.pack(fill="x")
    body = ttk.Panedwindow(instances, orient="horizontal")
    body.pack(fill="both", expand=True)
    left = ttk.Frame(body)
    right = ttk.Frame(body)
    body.add(left, weight=3)
    body.add(right, weight=2)
    table_frame = ttk.Frame(left)
    table_frame.pack(fill="both", expand=True)
    columns = ("slot", "state", "episode", "step", "action", "health", "hydration", "nutrition", "alertness", "reward", "total", "cpu", "ram", "restarts")
    table = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse", height=7)
    for col, label, width in zip(columns,
            ("Порт", "Состояние", "Эпизод", "Шаг", "Действие", "Здор. %", "Вода %", "Еда %", "Бодр. %", "Награда", "Сумма", "CPU %", "RAM МиБ", "Рестарты"),
            (67, 85, 55, 55, 65, 50, 55, 55, 55, 75, 75, 60, 75, 65)):
        table.heading(col, text=label)
        table.column(col, width=width, minwidth=45, anchor="center", stretch=False)
    table.tag_configure("fault", foreground="#b42318")
    xs = ttk.Scrollbar(table_frame, orient="horizontal", command=table.xview)
    ys = ttk.Scrollbar(table_frame, orient="vertical", command=table.yview)
    table.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
    xs.pack(side="bottom", fill="x")
    ys.pack(side="right", fill="y")
    table.pack(fill="both", expand=True)

    graph = tk.Canvas(left, height=125, background="#f6f7f9", highlightthickness=0)
    graph.pack(fill="x", pady=6)
    ttk.Label(left, text="События сессии").pack(anchor="w")
    log = tk.Text(left, height=7, wrap="word", state="disabled")
    log.pack(fill="both", expand=True)
    ttk.Label(right, textvariable=preview_caption, wraplength=480).pack(fill="x")
    preview_host = ttk.Frame(right, width=320, height=180)
    preview_host.pack(fill="both", expand=True)
    preview = ttk.Label(preview_host, anchor="center", padding=0)
    preview.place(relwidth=1, relheight=1)
    bar = ttk.Frame(right)
    bar.pack(fill="x")
    ttk.Checkbutton(bar, text="Показывать кадры", variable=preview_enabled).pack(side="left")
    ttk.Label(bar, text="FIFO:").pack(side="left", padx=4)
    ttk.Spinbox(bar, from_=0, to=9, textvariable=history, width=4, state="readonly").pack(side="left")
    ttk.Label(bar, text="0 — старый, 9 — новый").pack(side="left", padx=4)
    ttk.Label(right, textvariable=detail, wraplength=480, justify="left", padding=(4, 4)).pack(fill="x")
    reward_frame = ttk.LabelFrame(right,text="За что начислена награда",padding=4)
    reward_frame.pack(fill="x")
    reward_text = tk.Text(reward_frame,height=9,wrap="word",state="disabled")
    reward_scroll = ttk.Scrollbar(reward_frame,orient="vertical",command=reward_text.yview)
    reward_scroll.pack(side="right",fill="y")
    reward_text.configure(yscrollcommand=reward_scroll.set)
    reward_text.pack(side="left",fill="both",expand=True)
    reward_text.tag_configure("positive",foreground="#187348")
    reward_text.tag_configure("negative",foreground="#b42318")
    reward_text.tag_configure("heading",font=("TkDefaultFont",10,"bold"))
    def inspect_frame():
        s=last_snapshot
        if not s or s.get('rgb') is None or s['selected']!=selected():return
        frame=s['rgb'].transpose(2,0,1).copy()
        row=s['rows'][s['selected']]
        if getattr(inspect_frame,'viewer',None) is not None and inspect_frame.viewer.alive():inspect_frame.viewer.close()
        caption=f"Игра {row['index']+1} | шаг {row['step_id']} | FIFO {s['history']}"
        inspect_frame.viewer=FrameViewer(root,readers,'live-frame','Зафиксированный кадр',1,lambda _:(frame,None,caption))
    ttk.Button(bar,text='1:1 / PNG',command=inspect_frame).pack(side='right')
    ttk.Label(root, textvariable=status, wraplength=1240, padding=8).pack(fill="x")

    def selected():
        sel = table.selection()
        return int(sel[0]) if sel else 0

    def fmt(x, digits=2):
        return "—" if x is None else f"{x:.{digits}f}"

    def submit(name, fn, *a, **kw):
        if not controller.submit(name,fn,*a,**kw):
            return False
        refresh_buttons()
        return True

    def model_options():
        return dict(adaptive_pool_size=tuple(map(int,model_vars["pool"].get().split("x"))),
                    gru_hidden_size=int(model_vars["hidden"].get()),mlp_heads=model_vars["mlp"].get(),multiscale=model_vars["multiscale"].get(),
                    memory_enabled=model_vars["memory_enabled"].get(),memory_slots=int(model_vars["memory_slots"].get()),
                    memory_dimension=int(model_vars["memory_dimension"].get()),memory_read_heads=int(model_vars["memory_read_heads"].get()))

    def start():
        nonlocal hot_request, last_active_count
        hot_request = None
        last_active_count = None
        hot_status.set("Настройки применяются при запуске")
        if controller.pending is not None or controller.active or controller.stopping or controller.closing:
            return
        try:
            cfg = read_json(config.get())
            cfg.update(executable=exe.get(), instance_count=int(count.get()), base_port=int(port.get()),
                       frame_source=source.get(), observation_height=480 if source.get()=="ascii" else int(observation_resolution.get()[:-1]), offscreen=hidden.get(), keep_worlds=keep.get())
            if policy.get() in ("training", "manual"):
                apply_world_mode(cfg,random_worlds.get())
            cfg["practice"] = practice_settings() if policy.get() == "training" else {}
            cfg["manual_preview_height"] = 0
            if policy.get()=="manual":
                # A visible game provides human highlight frames while the selected
                # observation source remains unchanged for demonstration recording.
                cfg.update(instance_count=1,fixed_layout=True,offscreen=False,
                           manual_preview_height={"720p":720,"1080p":1080,"1440p":1440}[manual_resolution.get()])
                history.set(9)
            if hidden.get() or cfg["observation_height"]!=480:
                cfg["fixed_layout"] = True
            if not exe.get().strip():
                raise ValueError("Укажи путь к EXE")
            cfg=load_config(cfg)
            # Automatically selected checkpoints resume the optimizer only
            # while the reward objective is unchanged.
            auto_switch = False
            if (policy.get()=="training" and auto_resume_path.get()
                    and resume_path.get().strip()==auto_resume_path.get()
                    and not weights.get().strip()):
                current_rewards = read_json(cfg["reward_config"]) if cfg.get("reward_config") else {}
                if current_rewards != json.loads(auto_resume_rewards.get() or "{}"):
                    weights.set(resume_path.get())
                    resume_path.set("")
                    auto_resume_path.set("")
                    auto_resume_rewards.set("")
                    auto_switch = True
            if policy.get()=="training" and resume_path.get().strip() and weights.get().strip():
                raise ValueError("Выберите либо начальные веса, либо PPO checkpoint в разделе «Обучение».")
            def checked_file(value, label):
                try:
                    p = Path(value).expanduser().resolve(strict=True)
                    if not p.is_file():
                        raise ValueError("Указан не файл")
                    return str(p)
                except (OSError, ValueError, RuntimeError) as exc:
                    raise ValueError(f"{label}: {value}\n{exc}") from exc
            resume = resume_path.get().strip() if policy.get()=="training" else ""
            if resume:
                resume = checked_file(resume, "Возобновить checkpoint")
                resume_path.set(resume)
            checkpoint = None if policy.get()=="manual" else weights.get().strip() or None
            if checkpoint:
                checkpoint = checked_file(checkpoint, "Веса / checkpoint")
                weights.set(checkpoint)
            persist_settings()
            action_seed = int(seed.get())
            status.set("Награды изменены: загружаются веса, Adam и счётчики с нуля…" if auto_switch else
                       "Загрузка модели, запуск процессов, генерация миров…")
            opts = dict(cache=model_vars["cache"].get(),deduplicate=model_vars["deduplicate"].get(),
                        precision=model_vars["precision"].get(),max_frames=int(model_vars["microbatch"].get()),
                        model_options=model_options())
            train_opts = None
            if policy.get() == "training":
                train_opts = {k:type(v)(ppo_vars[k].get()) for k,v in defaults.items()}
                PPOConfig(**train_opts)
            reward_override = bool(resume and allow_reward_mismatch.get())
            if reward_override and not messagebox.askyesno("Resume на свой риск",
                    "Разрешить продолжение обучения при изменении наград?\n\n"
                    "Веса, Adam и счётчики будут сохранены. Критик и оптимизатор могут "
                    "потребовать адаптации; старые и новые награды несопоставимы. "
                    "Проверки архитектуры, формата и целостности останутся включены.",
                    parent=root, default="no"):
                status.set("Запуск отменён")
                return
            start_options = dict(
                policy=policy.get(), device=device.get(),
                checkpoint=None if policy.get()=="manual" else checkpoint, seed=action_seed,
                inference_options=opts, training_options=train_opts,
                resume=resume or None, allow_reward_mismatch=reward_override,
                checkpoint_directory=checkpoint_dir.get().strip() or None,
                checkpoint_interval=int(checkpoint_interval.get()), checkpoint_keep=int(checkpoint_keep.get()),
                autonomy_options={k:type(v)(auto_vars[k].get()) for k,v in auto_defaults.items()},
                replay_options={k:type(v)(replay_vars[k].get()) for k,v in replay_defaults.items()},
                evaluation_options={k:int(eval_vars[k].get()) for k in eval_defaults},
                history_path=panels.history_path, demonstration_paths=list(demos.table.selection()),
                progress=controller.progress.put, stop_event=controller.stop_event)
            snapshot_options = dict(
                index=selected(), history=9 if policy.get()=="manual" else history.get(),
                include_frame=(preview_enabled.get() and tabs.select()==str(instances)) or policy.get()=="manual",
                include_memory=tabs.select()==str(panels.memory_tab))
            if submit("start", start_with_snapshot, session, cfg, start_options, snapshot_options):
                allow_reward_mismatch.set(False)  # Consent is never persisted or reused.
        except Exception as exc:
            report_error("Запуск", exc, modal=True)

    def manual_action(action):
        nonlocal manual_wait_frame
        if controller.active and policy.get()=="manual" and not controller.stopping and not manual_wait_frame and (last_snapshot or {}).get("ready"):
            if submit("manual_step",session.manual_step,action):
                manual_wait_frame=True
                demos.manual_ready=False

    def begin_record():
        operate("Начать запись",session.start_recording,demos.root_dir)

    def end_record():
        operate("Остановить запись",session.stop_recording)

    def cancel_bc():
        bc_cancel.set()
        demos.train_text.set("Остановка после текущего обучающего сегмента…")

    def begin_bc():
        if controller.active or controller.pending is not None or controller.stopping or controller.closing:
            return
        try:
            req=demos.training_request(int(seed.get()))
            if req is None:
                return
            paths,out,bc_config=req
            resume_bc=demos.resume_path.get().strip() or None
            checkpoint=weights.get().strip() or None
            if resume_bc and checkpoint:
                raise ValueError("Оставьте один источник: начальные веса или продолжение BC.")
            bc_cancel.clear()
            submit("bc",train_bc,paths,out,config=bc_config,device=device.get(),checkpoint=checkpoint,
                   model_options=model_options(),precision=model_vars["precision"].get(),cancel=bc_cancel,progress=bc_progress.put,resume=resume_bc)
        except Exception as exc:
            demos.train_text.set(str(exc))

    demos=DemoPanel(tabs,Path(os.environ.get("CDDA_AI_DATA_DIR",str(ROOT)))/"demos",
                    manual_action,begin_record,end_record,begin_bc,cancel_bc,submit,
                    lambda:library.queue.protected_demos(),readers=readers,weights=weights)

    def experiment_settings():
        cfg=read_json(config.get())
        cfg["practice"] = practice_settings()
        apply_world_mode(cfg,random_worlds.get())
        cfg.update(executable=exe.get(),instance_count=int(count.get()),base_port=int(port.get()),frame_source=source.get(),observation_height=480 if source.get()=="ascii" else int(observation_resolution.get()[:-1]),offscreen=hidden.get(),keep_worlds=False)
        if hidden.get() or cfg['observation_height']!=480:cfg['fixed_layout']=True
        cfg={k:str(v) if isinstance(v,Path) else v for k,v in load_config(cfg).items()}
        train_opts={k:type(v)(ppo_vars[k].get()) for k,v in defaults.items()}
        PPOConfig(**train_opts)
        return dict(config=cfg,device=device.get(),checkpoint=weights.get().strip() or None,seed=int(seed.get()),
                    inference_options=dict(cache=model_vars['cache'].get(),deduplicate=model_vars['deduplicate'].get(),precision=model_vars['precision'].get(),max_frames=int(model_vars['microbatch'].get()),model_options=model_options()),
                    training_options=train_opts,history_path=str(panels.history_path),demonstration_paths=list(demos.table.selection()),
                    checkpoint_keep=int(checkpoint_keep.get()),checkpoint_interval=int(checkpoint_interval.get()),
                    autonomy_options={k:type(v)(auto_vars[k].get()) for k,v in auto_defaults.items()},
                    replay_options={k:type(v)(replay_vars[k].get()) for k,v in replay_defaults.items()})

    def clear_resume():
        resume_path.set("")
        auto_resume_path.set("")
        auto_resume_rewards.set("")
        allow_reward_mismatch.set(False)
        demos.resume_path.set("")

    def apply_model(info,resume=False):
        if resume and info.get('kind') not in ('PPO checkpoint','BC checkpoint'):
            raise ValueError('Выберите контрольную точку PPO или BC')
        meta=info.get('metadata')
        if meta:
            from environment.env import load_manifest
            if meta.get("manifest_hash")!=load_manifest()[2]:
                raise ValueError("Модель обучена с другим набором действий")
            if meta.get('factory')!='cdda_agent:create_model':raise ValueError('Неподдерживаемая модель')
            a=meta['architecture']
            if a.get('cnn_feature_size',256)!=256 or a.get('gru_num_layers',1)!=1:raise ValueError('Архитектура не поддерживается настройками Studio')
            profiles=meta.get("capture_profiles",[])
            frame_source=meta.get("frame_source")
            if not frame_source and len(profiles)==1:
                if profiles[0].startswith("human-"):
                    frame_source="human"
                elif profiles[0].startswith(("cdda-ascii-","ascii-")):
                    frame_source="ascii"
            if frame_source in ("ascii","human"):
                source.set(frame_source)
            if meta.get("observation_shape") and meta["observation_shape"][-2] in (480,720,1080):
                observation_resolution.set(str(meta["observation_shape"][-2])+"p")
            model_vars['pool'].set('x'.join(map(str,a.get('adaptive_pool_size',[4,4]))))
            model_vars['hidden'].set(str(a.get('gru_hidden_size',256)))
            model_vars['mlp'].set(bool(a.get('mlp_heads',False)))
            model_vars['multiscale'].set(bool(a.get('multiscale',False)))
            for k,default in (('memory_enabled',False),('memory_slots',512),('memory_dimension',256),('memory_read_heads',1)):
                model_vars[k].set(bool(a.get(k,default)) if k=='memory_enabled' else str(a.get(k,default)))
        clear_resume()
        if info.get('kind')=='BC checkpoint':
            weights.set("")
            demos.resume_path.set(info['path'])
            if info.get("precision") in ("fp32","fp16","bf16"):
                model_vars["precision"].set(info["precision"])
            bc=info.get('bc_config',{})
            for k,v in bc.items():
                if k in demos.vars:demos.vars[k].set(str(v))
                elif k=='seed':seed.set(str(v))
            demos.vars['epochs'].set(str(max(int(demos.vars['epochs'].get()),info.get('epoch',0)+1)))
            wanted=[r['path'] for group in info.get('dataset',{}).values() for r in group]
            tabs.select(demos.tab)
            demos.refresh(selection=wanted)
            demos.train_text.set(f"BC — завершено эпох: {info['epoch']}. Проверьте записи и общее число эпох.")
        elif resume:
            if info.get('kind')!='PPO checkpoint':raise ValueError('Это не PPO checkpoint')
            weights.set('');resume_path.set(info['path']);policy.set('training')
            for k,v in info.get('ppo_config',{}).items():
                if k in ppo_vars:ppo_vars[k].set(str(v))
            if meta and meta.get('expert_dataset'):
                demos.refresh(selection=[r['path'] for r in meta['expert_dataset']])
        else:
            weights.set(info['path']);resume_path.set('')
        library.describe_model(info)
        refresh_budget(force=True)

    def run_queue():
        if not controller.active and controller.pending is None and not controller.closing:
            if library.queue.error:
                library.job_text.set(library.queue.error)
                return
            if not any(j["status"]=="queued" for j in library.queue.jobs):
                library.job_text.set("Нет заданий в очереди")
                return
            queue_cancel.clear();submit('queue',library.queue.run,queue_cancel,queue_progress.put)

    library=LibraryPanel(tabs,Path(os.environ.get('CDDA_AI_DATA_DIR',str(ROOT))),submit,apply_model,experiment_settings,
                         lambda:[weights.get(),resume_path.get(),demos.resume_path.get()],run_queue,queue_cancel.set,readers=readers)

    perf=PerformancePanel(tabs,ROOT,Path(os.environ.get('CDDA_AI_DATA_DIR',str(ROOT))),
                          lambda:(exe.get(),device.get(),int(port.get())),submit,perf_cancel,perf_progress)

    def step():
        if controller.active and policy.get()!="manual" and not controller.stopping and not controller.running and controller.pending is None and (last_snapshot or {}).get("ready"):
            status.set("Выполняется один батч")
            submit("step", session.supervised_step)

    def run_pause():
        if controller.active and policy.get()!="manual" and not controller.stopping and (controller.running or (last_snapshot or {}).get("ready")):
            if controller.running:
                controller.pause()
            else:
                controller.resume()
            status.set("Автоматический выбор действий" if controller.running else "Пауза после текущего батча")

    def operate(name, fn, *a, **kw):
        if not controller.active or controller.stopping:
            return
        controller.pause()
        if submit(name, fn, *a, **kw):
            status.set(name + "…")
        else:
            status.set("Дождись завершения текущего батча")

    def stop():
        nonlocal hot_request
        hot_request = None
        if controller.pending is not None and controller.kind=="queue":
            queue_cancel.set()
            return
        if controller.pending is not None and controller.kind=='performance':
            perf_cancel.set()
            return
        if controller.pending is not None and controller.kind=="bc":
            cancel_bc()
            return
        if controller.active or controller.pending is not None:
            if activity=='ppo' and not controller.closing and not messagebox.askyesno('Остановка PPO','Прервать обновление после текущего minibatch? Частичное обновление будет отброшено; последний сохранённый checkpoint останется.'):
                return
            controller.stop()
            status.set("Остановка после текущей операции…")

    def request_live(cancel=False):
        nonlocal hot_request
        if not controller.active or controller.stopping or controller.closing or policy.get()=="manual":
            return
        try:
            if cancel:
                hot_request = ("cancel_settings", session.cancel_settings, {})
            else:
                training = policy.get()=="training"
                opts = dict(count=int(count.get()))
                if training:
                    opts.update(ppo={k:type(v)(ppo_vars[k].get()) for k,v in defaults.items()},
                                autonomy={k:type(v)(auto_vars[k].get()) for k,v in auto_defaults.items()},
                                replay={k:type(v)(replay_vars[k].get()) for k,v in replay_defaults.items()},
                                evaluation={k:int(eval_vars[k].get()) for k,v in eval_defaults},
                                checkpoint_interval=int(checkpoint_interval.get()),
                                checkpoint_keep=int(checkpoint_keep.get()))
                    PPOConfig(**opts["ppo"])
                    AutonomyConfig(**opts["autonomy"])
                    EvaluationConfig(**opts["evaluation"])
                if policy.get() in ("model","training"):
                    opts["inference"] = dict(cache=model_vars["cache"].get(),
                        deduplicate=model_vars["deduplicate"].get(),
                        max_frames=int(model_vars["microbatch"].get()))
                hot_request = ("live_settings", session.request_settings, opts)
            hot_status.set("Запрос: после текущей операции")
        except Exception as exc:
            hot_status.set(str(exc))

    def draw(s):
        nonlocal photo, previous, rate, last_snapshot, last_sample, manual_wait_frame, preview_key, last_active_count
        manual_wait_frame=False
        last_snapshot = s
        last_sample = time.monotonic()
        active_count = s.get("active_slots",len(s["rows"]))
        if (last_active_count is not None and count.get() == str(last_active_count)
                and hot_request is None and not s.get("settings_pending")):
            count.set(str(active_count))
        last_active_count = active_count
        if hot_request is None:
            hot_status.set(s.get("settings_status") or "Измените доступные поля и нажмите «Применить»")
        now = s["elapsed"]
        if previous is not None and now - previous[0] >= .25:
            rate = max(0, s["total_steps"]-previous[1])/max(.001, now-previous[0])
            graph_points.append(rate)
            del graph_points[:-100]
            previous = (now, s["total_steps"])
        elif previous is None:
            previous = (now, s["total_steps"])
        ram = sum(r.get("rss_bytes") or 0 for r in s["rows"])/1048576
        cuda = (f" | VRAM устройства {fmt(s['cuda_used_mib'],0)}/{fmt(s['cuda_total_mib'],0)} МиБ"
                f" (модель {fmt(s['cuda_allocated_mib'],0)} МиБ)") if s["cuda_total_mib"] is not None else ""
        metrics.set(f"{s['device']} | {len(s['rows'])} игр | {s['total_steps']} действий | {rate:.2f} действий/с"
                    f" | inference {s['inference_ms']:.1f} мс | игра {s['game_ms']:.1f} мс | обработка {s.get('processing_ms',0):.0f} | reset {s.get('reset_ms',0):.0f} мс"
                    f" | RAM игр {ram:.0f} МиБ + агент {fmt(s['agent_rss_mib'],0)} МиБ" + cuda)
        values=dict(rate=f"{rate:.2f}",steps=str(s["total_steps"]),ppo=str((s.get("training") or {}).get("updates","—")),
                    ram=f"{(ram+(s['agent_rss_mib'] or 0))/1024:.2f} ГиБ",
                    vram="—" if s["cuda_used_mib"] is None else f"{s['cuda_used_mib']/1024:.2f} ГиБ",
                    crashes=str(sum(r.get("crashes",0) for r in s["rows"])+
                                s.get("statistics",{}).get("archived_slot_totals",{}).get("crashes",0)),
                    reward=f"{s.get('session_reward',0):+.3f}")
        for key,value in values.items():
            if metric_vars[key].get()!=value:metric_vars[key].set(value)
        schedule = list(s.get("practice", []))
        repeats = (s.get("training") or {}).get("success_replay")
        if repeats:
            schedule.append(f"В буфере {repeats['clips']} примеров · использовано {repeats['trained']} раз · "
                            f"{repeats['bytes']/1048576:.1f} МиБ")
        practice_status.set("\n".join(schedule) or "Учебные сценарии и повторы сейчас не используются.")
        panels.update(s, rate, ram)
        demos.snapshot(s)
        if s.get('history_error'):
            status.set('История SQLite: '+s['history_error'])
        tr = s.get("training")
        if tr is not None:
            train_progress.configure(maximum=tr["target"],value=tr["collected"])
            checkpoint_status.set(tr.get("checkpoint_error") or tr.get("checkpoint") or "Ожидание первого обновления")
            e=tr.get("evaluation") or {}
            best=e.get("best")
            eval_text.set((f"Оценка: {e.get('batches',0)}/{e.get('target',0)} | " if e.get("active") else "") + (f"Лучшая PPO #{best['update']}: {best['mean_observed_survival_seconds']:.1f} с | {best['checkpoint']}" if best else "Нет лучшей модели"))
            if tabs.select()==str(eval_tab_page):
                update_rows(eval_table,[(str(i),(r['update'],fmt(r.get('mean_observed_survival_seconds')),fmt(r.get('max_observed_survival_seconds')),r.get('crashes','—'),fmt(r.get('total_reward')),r.get('error','Готово')),('fault',) if r.get('error') else ()) for i,r in enumerate(reversed(e.get('history',[])[-200:]))])
            a=tr.get("autonomy") or {}
            auto_status.set(f"Автовосстановление: {a.get('enabled',False)} | использовано попыток: {a.get('failures',0)}/{a.get('retries',0)} | автомасштабирование: {'вкл.' if s.get('autoscale') else 'выкл.'} | игр: {active_count}")
            budget=s.get("memory_budget") or {}
            estimate=f" | прогноз RAM: {budget['typical_bytes']/1048576:.0f} МиБ" if budget else ""
            train_status.set(f"Rollout: {tr['collected']}/{tr['target']} | обновлений: {tr['updates']} | обучено переходов: {tr['trained_steps']} | RAM буфера: {tr['buffer_bytes']/1048576:.1f} МиБ{estimate} | VRAM буфера: {tr.get('buffer_device_bytes',0)/1048576:.1f} МиБ | пропусков replay: {s.get('replay_dropped',0)}\n" + "\n".join(f"{k}: {tr[k]:.5g}" for k in ("actor_loss","value_loss","entropy","approx_kl","clip_fraction","update_seconds","bc_loss") if k in tr) + ("\nОшибка обновления; перезапустите сессию" if tr["failed"] else ""))
        else:
            train_status.set("Inference: веса не обновляются")
            train_progress.configure(value=0)
        rows=[]
        for r in s["rows"]:
            iid = str(r["index"])
            state = "Ошибка" if r["fault"] else (r.get("bridge_mode") or r["state"])
            needs = r.get("needs", {})
            v = (r["port"], state, r["episode_id"], r["step_id"], r["action_name"],
                 *(fmt(needs.get(k),0) for k in ("health","hydration","nutrition","alertness")), fmt(r["reward"],3),
                 fmt(r["total_reward"],3), fmt(r.get("cpu_percent"),1),
                 fmt(None if r.get("rss_bytes") is None else r["rss_bytes"]/1048576,0), r["restarts"])
            tags = ("fault",) if r["fault"] else ()
            rows.append((iid,v,tags))
        if tabs.select()==str(instances) or not table.get_children():
            update_rows(table,rows)
        if not table.selection() and table.get_children():
            table.selection_set(table.get_children()[0])
        r = s["rows"][s["selected"]]
        actual_size="" if s.get("rgb") is None else f" | {s['rgb'].shape[1]}×{s['rgb'].shape[0]}"
        world_seed = "" if r.get("seed") is None else f"сид {r['seed']} | "
        preview_caption.set(f"#{r['index']+1} | FIFO {s['history']}/9 | " + world_seed +
                            f"эпизод {r['episode_id']}, шаг {r['step_id']} | {r['capture_profile']}"+actual_size
                            + (" | последнее доступное наблюдение" if r["fault"] else ""))
        if tabs.select()==str(instances) and preview_enabled.get() and s['rgb'] is not None:
            w,h=max(1,preview.winfo_width()-4),max(1,preview.winfo_height()-4)
            key=(w,h,s['selected'],s['history'],r['generation_id'],r['episode_id'],r['step_id'])
            if photo is None or preview_key!=key:
                im=Image.fromarray(s['rgb'])
                ratio=min(w/im.width,h/im.height,2.)
                im=im.resize((max(1,int(im.width*ratio)),max(1,int(im.height*ratio))),Image.Resampling.NEAREST)
                photo=ImageTk.PhotoImage(im)
                preview.configure(image=photo)
                preview_key=key
        elif photo is not None:
            preview.configure(image='')
            photo=None
            preview_key=None
        breakdown = "  ".join(f"{k}: {v:+.3f}" for k,v in r["reward_breakdown"].items())
        detail.set(f"Последнее действие: {r['action_name']} | ID {r['action'] if r['action'] is not None else '—'}"
                   f" | P={fmt(r['probability'],4)} | V={fmt(r['value'],3)}\n"
                   f"Награда эпизода: {r['episode_reward']:+.3f} | с запуска: {r.get('session_reward',0):+.3f} | всего: {r['total_reward']:+.3f}\n"
                   f"{breakdown}\nPID {r['pid']} | возраст персонажа {fmt(r.get('character_seconds'),1)} с"
                   + (f"\nОшибка: {r['fault']}" if r["fault"] else ""))
        if tabs.select()!=str(instances):
            return
        timings=r.get("last_timing",{})
        if timings:
            detail.set(detail.get()+"\n"+" | ".join(f"{label}: {fmt(timings.get(key),1)} мс" for key,label in (("engine_ms","Движок"),("ui_ms","UI"),("capture_ms","Захват"),("client_ms","Ответ"),("fifo_ms","FIFO/сжатие"))))
        needs=r.get("needs",{})
        detail.set(detail.get()+"\n"+" | ".join(f"{label}: {fmt(needs.get(key),1)}%" for key,label in
                   (("health","Здоровье"),("hydration","Вода"),("nutrition","Питание"),("alertness","Бодрость"))))
        from studio_panels import reward_diagnostic_lines
        diagnostic = reward_diagnostic_lines(r, s.get('session_reward_details', {}))
        signature = (r["index"], diagnostic)
        if getattr(reward_text,"diagnostic_signature",None)!=signature:
            old_position=reward_text.yview()[0]
            changed_slot=(getattr(reward_text,"diagnostic_signature",None) or (-1,))[0]!=r["index"]
            reward_text.configure(state="normal")
            reward_text.delete("1.0","end")
            for line,tag in diagnostic:
                reward_text.insert("end",line+"\n",tag)
            reward_text.configure(state="disabled")
            reward_text.yview_moveto(0 if changed_slot else old_position)
            reward_text.diagnostic_signature=signature
        graph.delete("all")
        w, h = max(1, graph.winfo_width()), max(1, graph.winfo_height())
        graph.create_text(8, 5, anchor="nw", text=f"Суммарные действия/с: {rate:.2f}", fill="#344054")
        if len(graph_points)>1:
            peak = max(1, max(graph_points))
            pts = [v for i,x in enumerate(graph_points)
                   for v in (8+i*(w-16)/(len(graph_points)-1), h-8-x/peak*(h-35))]
            graph.create_line(*pts, fill="#25804b", width=2)
        text = "\n".join(s["events"])
        if log.get("1.0", "end-1c") != text:
            log.configure(state="normal")
            log.delete("1.0","end")
            log.insert("end",text)
            log.see("end")
            log.configure(state="disabled")

    def clear():
        nonlocal last_snapshot, last_sample, previous, photo, rate, manual_wait_frame
        manual_wait_frame=False
        demos.clear()
        demos.refresh()
        last_snapshot = previous = photo = None
        last_sample = rate = 0.0
        graph_points.clear()
        practice_status.set("Расписание появится после запуска обучения.")
        panels.clear()
        train_progress.configure(value=0)
        phase_bar.configure(maximum=1,value=0)
        phase_text.set("Сессия остановлена")
        train_status.set("Сессия остановлена")
        for iid in table.get_children():
            table.delete(iid)
        preview.configure(image="")
        graph.delete("all")
        metrics.set("Нет активной сессии")
        for var in metric_vars.values():var.set("—")
        preview_caption.set("Ожидание наблюдений")
        detail.set("")
        reward_text.configure(state="normal")
        reward_text.delete("1.0","end")
        reward_text.configure(state="disabled")
        reward_text.diagnostic_signature=None
        log.configure(state="normal")
        log.delete("1.0","end")
        log.configure(state="disabled")

    # Only UI choices are persisted; the launcher's managed EXE/config remain
    # authoritative after an application update.
    settings_path=Path(os.environ.get("CDDA_AI_DATA_DIR",str(ROOT)))/"studio-settings.json"
    setting_vars=dict(random_worlds=random_worlds,count=count,port=port,source=source,observation_resolution=observation_resolution,manual_resolution=manual_resolution,hidden=hidden,keep=keep,policy=policy,device=device,
                      weights=weights,seed=seed,preview=preview_enabled,resume=resume_path,checkpoint_dir=checkpoint_dir,
                       auto_resume_path=auto_resume_path,auto_resume_rewards=auto_resume_rewards,
                      checkpoint_interval=checkpoint_interval,checkpoint_keep=checkpoint_keep,
                      bc_resume=demos.resume_path,cleanup_keep=library.keep,cleanup_days=library.days,
                      cleanup_world_days=library.world_days,cleanup_auto=library.auto)
    for prefix,values in (("practice",practice_vars),("model",model_vars),("ppo",ppo_vars),("auto",auto_vars),("replay",replay_vars),("eval",eval_vars),("bc",demos.vars)):
        setting_vars.update({prefix+"."+k:v for k,v in values.items()})

    def persist_settings():
        if args.ui_check:
            return
        try:
            save_settings(settings_path,setting_vars)
        except Exception as exc:
            status.set("Настройки не сохранены: "+str(exc))

    def apply_profile(name):
        if controller.active or controller.busy or controller.stopping:
            return
        if name=="hd":
            policy.set("training");source.set("human");observation_resolution.set("1080p");count.set("5")
            device.set("auto");hidden.set(True);model_vars["precision"].set("auto")
            model_vars["pool"].set("6x8");model_vars["multiscale"].set(True);model_vars["microbatch"].set("1");ppo_vars["microbatch"].set("1");ppo_vars["horizon"].set("128")
            ppo_vars["gamma"].set("0.999");ppo_vars["gae_lambda"].set("0.98")
            eval_vars["interval"].set("0");keep.set(False)
        elif name=="cpu":
            source.set("ascii");observation_resolution.set("480p");model_vars["multiscale"].set(False)
            policy.set("training");device.set("cpu");count.set("1");model_vars["precision"].set("fp32")
            model_vars["memory_enabled"].set(False);model_vars["microbatch"].set("1")
            ppo_vars["horizon"].set("128");ppo_vars["microbatch"].set("1")
            eval_vars["interval"].set("0");replay_vars["enabled"].set(False)
            keep.set(False)
        elif name=="cuda":
            policy.set("training");device.set("cuda");count.set("2");model_vars["precision"].set("fp16")
            model_vars["memory_enabled"].set(False);model_vars["microbatch"].set("4")
            ppo_vars["horizon"].set("128");ppo_vars["microbatch"].set("4")
            eval_vars["interval"].set("0")
        else:
            policy.set("manual");count.set("1");preview_enabled.set(True);hidden.set(False)
        status.set("Профиль применён. Проверьте конфигурацию перед запуском.")
        refresh_budget(force=True)

    for label,key in (("Full HD · 5 агентов","hd"),("Экономный CPU","cpu"),("CUDA FP16","cuda"),("Ручная игра","manual")):
        w=ttk.Button(profile_bar,text=label,command=lambda p=key:apply_profile(p))
        w.pack(side="left",padx=3)
        settings_widgets.append((w,"normal"))
    def new_model():
        clear_resume()
        weights.set("")
        status.set("Новая модель: веса и оптимизатор с нуля")
        persist_settings()
    w=ttk.Button(profile_bar,text="Новая модель (без весов)",command=new_model)
    w.pack(side="left",padx=3)
    settings_widgets.append((w,"normal"))
    w=ttk.Button(profile_bar,text="Сохранить настройки",command=persist_settings)
    w.pack(side="left",padx=3)
    settings_widgets.append((w,"normal"))

    def refresh_budget(force=False):
        nonlocal budget_key,last_budget
        if controller.active or controller.busy:
            return
        now=time.monotonic()
        if not force and now-last_budget<.5:
            return
        last_budget=now
        key=tuple(v.get() for v in [count,policy,source,observation_resolution,*ppo_vars.values(),*model_vars.values(),*replay_vars.values(),*eval_vars.values(),*practice_vars.values()])
        # Available system RAM changes even when parameters do not.
        if key==budget_key and not force:
            return
        budget_key=key
        try:
            n=int(count.get())
            mode=policy.get()
            train={k:type(v)(ppo_vars[k].get()) for k,v in defaults.items()} if mode=="training" else {}
            replay={k:type(v)(replay_vars[k].get()) for k,v in replay_defaults.items()} if mode=="training" else {}
            eval_slots=int(eval_vars["slots"].get()) if mode=="training" and int(eval_vars["interval"].get()) else 0
            b=forecast(n,mode,train,model_options(),replay,eval_slots,480 if source.get()=="ascii" else int(observation_resolution.get()[:-1]))
            if mode == "training":
                plan = practice_settings()
                if plan["replay_coef"]:
                    for field in ("typical_bytes", "upper_buffer_bytes"):
                        b[field] += plan["replay_mib"] * 1024**2
            typical=b["typical_bytes"]/1048576
            upper=b["upper_buffer_bytes"]/1048576
            # This game RSS is an observed short Windows test, not a limit.
            game=(b["slots"]+b["evaluation_slots"])*1400
            text=f"Буферы агента: ~{typical:.0f} МиБ (верхняя оценка {upper:.0f}). Игры: ~{game/1024:.1f} ГиБ по короткому тесту."
            if b["evaluation_slots"]:
                text+=f" Оценка может добавить {b['evaluation_slots']} игр."
            try:
                import psutil
                free=psutil.virtual_memory().available/1048576
                text+=f" Доступно сейчас: {free/1024:.1f} ГиБ."
                if typical+game+512>free:
                    text+=" ВНИМАНИЕ: возможна нехватка памяти."
            except (ImportError,OSError):
                pass
            if "gpu_input_bytes" in b:
                text+=f" Вход GPU на микробатч: минимум {b['gpu_input_bytes']/1048576:.0f} МиБ FP32."
            budget_text.set(text+" Без активаций модели, PyTorch и прочих процессов. Реальное потребление зависит от мира.")
        except Exception as exc:
            budget_text.set("Проверьте параметры: "+str(exc))

    def refresh_buttons():
        nonlocal controls_key
        busy = controller.busy
        ready = bool((last_snapshot or {}).get("ready"))
        manual=policy.get()=="manual"
        recording=bool(((last_snapshot or {}).get("demonstration") or {}).get("recording"))
        phase=controller.phase(ready,activity).value
        if state_text.get()!=phase:state_text.set(phase)
        rows=(last_snapshot or {}).get("rows",[])
        fault=bool(rows and rows[min(selected(),len(rows)-1)].get("fault"))
        failed=bool(((last_snapshot or {}).get("training") or {}).get("failed"))
        key=(busy,controller.kind,controller.active,controller.running,controller.stopping,controller.closing,ready,manual,recording,manual_wait_frame,model_vars["memory_enabled"].get(),policy.get(),source.get(),fault,failed)
        if controls_key==key:return
        controls_key=key
        idle=not controller.active and not busy and not controller.stopping and not controller.closing
        library.controls(idle,busy and controller.kind=='queue')
        perf.controls(idle,busy and controller.kind=='performance')
        demos.update_controls(controller.active and manual and ready and not busy and not controller.stopping and not manual_wait_frame,
                              recording,not controller.active and not busy and not controller.stopping and not controller.closing,busy and controller.kind=="bc")
        hot = controller.active and not manual and not controller.stopping and not controller.closing
        live_vars = {str(count)}
        if policy.get() in ("model", "training"):
            live_vars.update(str(model_vars[k]) for k in ("cache", "deduplicate", "microbatch"))
        if policy.get() == "training":
            live_vars.update(str(v) for k,v in ppo_vars.items() if k != "bc_coef")
            live_vars.update(str(v) for group in (auto_vars,replay_vars,eval_vars) for v in group.values())
            live_vars.update((str(checkpoint_interval),str(checkpoint_keep)))
        for w, normal in settings_widgets:
            variable = str(w.cget("textvariable")) if "textvariable" in w.keys() else ""
            if not variable and "variable" in w.keys():
                variable = str(w.cget("variable"))
            w.configure(state=normal if hot and variable in live_vars else
                        "disabled" if controller.active or busy or controller.stopping else normal)
        live_apply.configure(state="normal" if hot else "disabled")
        live_cancel.configure(state="normal" if hot else "disabled")
        if idle and source.get()=="ascii":
            if observation_resolution.get()!="480p":observation_resolution.set("480p")
            resolution_widget.configure(state="disabled")
        for w in bank_widgets:
            w.configure(state="readonly" if model_vars["memory_enabled"].get() and not (controller.active or busy or controller.stopping) else "disabled")
        permissions=controller.permissions(ready,manual,fault)
        for key,b in buttons.items():
            b.configure(state="normal" if permissions.get(key,False) and not (manual and key=="hide") else "disabled")
        buttons["run"].configure(text="Пауза" if controller.running else "Запустить агента")
        save_button.configure(state="normal" if controller.active and not busy and not controller.stopping and policy.get()=="training" and not ((last_snapshot or {}).get("training") or {}).get("failed") else "disabled")
        rollback_button.configure(state="normal" if controller.active and not busy and not controller.stopping and policy.get()=="training" else "disabled")
        export_button.configure(state="normal" if controller.active and not busy and not controller.stopping and policy.get() in ("model","training") and not ((last_snapshot or {}).get("training") or {}).get("failed") else "disabled")

    def show_activity(event):
        phase=event["phase"]
        if phase=="ppo":
            phase_bar.configure(maximum=max(1,event["samples_total"]),value=event["samples"])
            phase_text.set(f"PPO #{event['update']} | эпоха {event['epoch']}/{event['epochs']} | переходов обработано {event['samples']}/{event['samples_total']} | minibatch {event['minibatches']}")
        elif phase=="game_wait":
            phase_text.set(f"Ожидание {event['method']}: игры {event['slots']}, {event['seconds']:.0f} с")
        elif phase=="game_reset":
            phase_text.set(f"Генерация нового мира: игры {event['slots']}")
        elif phase=="evaluation":
            phase_bar.configure(maximum=max(1,event["target"]),value=event["steps"])
            phase_text.set(f"Оценка PPO #{event['update']}: {event['steps']}/{event['target']}")
        else:
            phase_bar.configure(maximum=1,value=0)
            phase_text.set({"model":"Загрузка модели","launch":"Запуск процессов","worlds":"Генерация миров","prepare":"Подготовка сессии","checkpoint":"Сохранение контрольной точки","closing":"Закрытие игр","ready":"Готов к работе","fault":"Требуется восстановление","rollout":"Сбор переходов","burn_in":"Обновление памяти GRU"}.get(phase,phase))

    def tick_once():
        nonlocal last_sample, manual_wait_frame, activity, hot_request
        readers.poll()
        refresh_budget()
        event=queue_progress.take()
        if event is not None:library.show_progress(event)
        event=perf_progress.take()
        if event is not None:perf.show(event)
        event=bc_progress.take()
        if event is not None:demos.show_progress(event)
        event=controller.progress.take()
        if event is not None:
            activity=event["phase"]
            show_activity(event)
        f=controller.completed()
        if f is not None:
            try:
                result = f.result()
                if controller.kind == "start":
                    activity=None
                    controller.active = True
                    # Startup returns the first real snapshot, not None. Render it
                    # before announcing readiness or enabling the agent controls.
                    draw(result)
                    if not result.get("ready"):
                        issues = [f"#{row['index']+1}: {row['fault']}" for row in result.get("rows",[]) if row.get("fault")]
                        detail_text = "; ".join(issues) or "проверьте состояние игровых экземпляров"
                        status.set("Игры запущены, но агент не готов: " + detail_text)
                    elif policy.get()=="manual":
                        tabs.select(demos.tab)
                        status.set("Ручная игра: щёлкни по кадру на вкладке «Демонстрации».")
                    else:
                        status.set("Готово. Запусти агента или выполни один шаг.")
                elif controller.kind=="queue":
                    library.refresh_jobs();library.refresh_models();status.set("Очередь завершена")
                elif controller.kind=='performance':
                    perf.finished(result);status.set('Benchmark: '+result.get('status','—'))
                elif controller.kind in ("model_info","model_resume","bc_resume_info"):
                    if controller.kind=="bc_resume_info" and result.get("kind")!="BC checkpoint":
                        raise ValueError("Для продолжения BC выберите файл .bc-resume.pt")
                    apply_model(result,resume=controller.kind!="model_info")
                elif controller.kind in ("demo_import","demo_export","demo_annotate","demo_delete"):
                    demos.refresh();status.set("Операция с демонстрациями завершена")
                elif controller.kind in ("model_import","resource_cleanup","resource_delete"):
                    library.refresh_models();library.refresh_resources();status.set("Операция завершена")
                elif controller.kind=="bc":
                    demos.train_text.set("Готово: "+result["weights"]+f" | эпоха {result['selected_epoch']}")
                    clear_resume()
                    weights.set(result["weights"])
                    persist_settings()
                    library.refresh_models()
                    status.set("BC завершено. Веса выбраны. Для PPO выберите режим training.")
                elif controller.kind=="manual_step":
                    last_sample=0
                elif controller.kind == "close":
                    activity=None
                    controller.active = controller.stopping = False
                    clear()
                    status.set("Остановлено")
                    if result and result.get("checkpoint"):
                        saved = result["checkpoint"]
                        clear_resume()
                        weights.set("")
                        resume_path.set(saved)
                        auto_resume_path.set(saved)
                        allow_reward_mismatch.set(False)
                        auto_resume_rewards.set(json.dumps(result.get("rewards", {}), ensure_ascii=False))
                        persist_settings()
                        if result.get("previous_checkpoint"):
                            status.set("Обновление PPO прервано. Выбран предыдущий checkpoint: "+saved)
                        else:
                            status.set("Остановлено. Для следующего запуска выбран checkpoint: "+saved)
                    if library.auto.get() and not controller.closing:
                        library.clean(automatic=True)
                elif controller.kind in ("live_settings", "cancel_settings"):
                    hot_status.set(result or "Отложенные настройки отменены")
                    last_sample = 0
                elif controller.kind == "sample":
                    draw(result)
                    if not result["ready"] and not (controller.running and ((result.get("training") or {}).get("autonomy") or {}).get("enabled")):
                        controller.running = False
                        if not controller.stopping:
                            status.set("Требуется восстановление одного из экземпляров")
                elif controller.kind not in ("step","run_slice"):
                    status.set(controller.kind + ": завершено")
                    if policy.get()=="manual":
                        manual_wait_frame=True
                        demos.refresh()
                    last_sample = 0
            except BCCancelled as exc:
                demos.train_text.set(str(exc))
            except StopRequested as exc:
                controller.pause()
                controller.stopping = controller.active
                activity=None
                status.set(str(exc))
                last_sample = 0
            except Exception as exc:
                controller.pause()
                activity=None
                report_error("Запуск" if controller.kind=="start" else controller.kind, exc, modal=controller.kind=="start" and not controller.closing)
                if controller.kind in ("live_settings", "cancel_settings"):
                    hot_status.set(str(exc))
                if controller.kind in ("bc","bc_resume_info","model_info"):
                    demos.train_text.set(str(exc))
                if controller.kind=='performance':
                    perf.message.set(str(exc))
                if controller.kind=="manual_step":
                    manual_wait_frame=True
                if controller.kind == "start":
                    controller.active = False
                    controller.stopping = False
                if controller.kind == "close":
                    controller.active = controller.stopping = False
                    clear()
                last_sample = 0
        if controller.pending is None:
            if controller.stopping or controller.closing:
                if controller.active:
                    submit("close", session.stop)
                else:
                    controller.stopping = False
                    if controller.closing:
                        controller.shutdown()
                        readers.close()
                        persist_settings()
                        root.destroy()
                        return False
            elif controller.active:
                if hot_request is not None:
                    name, fn, kwargs = hot_request
                    if submit(name, fn, **kwargs):
                        hot_request = None
                elif last_snapshot is None or manual_wait_frame or time.monotonic()-last_sample >= .35:
                    submit("sample", session.snapshot, selected(), 9 if policy.get()=="manual" else history.get(),
                           include_frame=(preview_enabled.get() and tabs.select()==str(instances)) or policy.get()=="manual",
                           include_memory=tabs.select()==str(panels.memory_tab))
                elif controller.running:
                    submit("run_slice", session.run_slice, run_cancel)
        refresh_buttons()
        return True

    def tick():
        try:
            if not tick_once():return
        except Exception as exc:
            controller.pause()
            report_error('Цикл GUI',exc)
        root.after(30,tick)

    button("start","Запустить игры",start)
    button("run","Запустить агента",run_pause)
    button("step","Один батч",step)
    button("reset","Новый мир",lambda: operate("Сброс",session.reset,selected()))
    button("recover","Восстановить",lambda: operate("Восстановление",session.recover,selected()))
    button("restart","Перезапустить",lambda: operate("Перезапуск",session.recover,selected(),force=True))
    button("show","Показать игру",lambda: operate("Показать",session.window,selected(),True))
    button("hide","Скрыть игру",lambda: operate("Скрыть",session.window,selected(),False))
    button("stop","Остановить всё",stop)
    live_bar=ttk.Frame(launch_form,padding=6)
    live_bar.pack(fill="x",padx=8)
    live_apply=ttk.Button(live_bar,text="Применить изменения",command=request_live,state="disabled")
    live_apply.pack(side="left",padx=4)
    live_cancel=ttk.Button(live_bar,text="Отменить отложенные",command=lambda:request_live(True),state="disabled")
    live_cancel.pack(side="left",padx=4)
    ttk.Label(launch_form,textvariable=hot_status,wraplength=900).pack(fill="x",padx=8)
    ttk.Label(launch_form,text="Лимиты, replay и checkpoint — после текущей операции. Число игр, PPO и кэш — после завершения rollout. Отмена не откатывает уже применённые настройки. Автомасштабирование настраивается на вкладке «Автономная работа».",wraplength=900).pack(fill="x",padx=8)

    def shutdown():
        controller.closing = True
        stop()
        refresh_buttons()

    root.protocol("WM_DELETE_WINDOW",shutdown)
    def report_error(where,exc, *, modal=False):
        # Persistent short error summary, bounded; never collect protocol tokens or environment dumps.
        text=f'{where}: {type(exc).__name__}: {exc}'
        status.set(text)
        if args.ui_check:return
        try:
            path=Path(os.environ.get('CDDA_AI_DATA_DIR',str(ROOT)))/'studio-errors.log'
            if path.exists() and path.stat().st_size>1024**2:
                os.replace(path,path.with_suffix('.previous.log'))
            with path.open('a',encoding='utf-8') as stream:
                stream.write(time.strftime('%Y-%m-%d %H:%M:%S')+' '+text[:4000]+'\n')
        except OSError:
            pass
        if modal and not controller.closing:
            messagebox.showerror("CDDA AI Studio — ошибка", text[:4000], parent=root)
    root.report_callback_exception=lambda t,v,tb:report_error('GUI',v)
    tabs.initialize(nav)
    try:
        read_config(config.get(), initial=True)
        if not args.ui_check:
            load_settings(settings_path,setting_vars)
            # Old Studio could save conflicting selections after completing BC.
            if weights.get().strip() and resume_path.get() and resume_path.get()==auto_resume_path.get():
                resume_path.set("")
                auto_resume_path.set("")
                auto_resume_rewards.set("")
            if demos.resume_path.get() and weights.get():
                weights.set("")
        refresh_budget(force=True)
        panels.reload_rewards()
        if not args.ui_check:
            demos.refresh()
    except Exception as exc:
        status.set(f"Конфигурация: {exc}")
    if args.ui_check:
        # Fail CI on callback errors; Tk normally prints and continues.
        errors=[]
        root.report_callback_exception=lambda t,v,tb:errors.append(str(v))
        refresh_buttons()
        # Exercise every navigation group and wait for bounded async scans.
        for tab in tabs.tabs():
            tabs.select(tab)
            root.update()
            if tabs.select()!=tab:raise RuntimeError('GUI group navigation failed')
        deadline=time.monotonic()+8
        while readers.pending and time.monotonic()<deadline:
            readers.poll();root.update();time.sleep(.01)
        if readers.pending:raise RuntimeError('GUI read worker smoke timed out')
        tabs.select(instances)
        root.update()
        viewer=FrameViewer(root,readers,'smoke-frame','Synthetic viewer test',2,
                           lambda i:(np.full((3,8,8),i,np.uint8),np.full((3,8,8),i+1,np.uint8),'fixture'))
        deadline=time.monotonic()+3
        while viewer.loaded is None and time.monotonic()<deadline:
            readers.poll();root.update();time.sleep(.01)
        if viewer.loaded is None:raise RuntimeError('GUI frame viewer smoke failed')
        viewer.compare.set(True);viewer.render();viewer.close()
        # Manual fullscreen must use the same session and leave game keys intact.
        tabs.select(demos.tab)
        demos.snapshot(dict(policy="manual",manual_rgb=np.zeros((48,64,3),np.uint8),demonstration={}))
        demos.toggle_fullscreen();root.update()
        if demos.fullscreen is None or demos.fullscreen_screen is None or demos.photo is None:
            raise RuntimeError("Manual fullscreen smoke failed")
        from types import SimpleNamespace
        accepted=[]
        original_action=demos.on_action
        demos.on_action=accepted.append
        demos.manual_ready=True
        demos.key(SimpleNamespace(keysym="Escape",char="\\x1b",state=0))
        demos.key(SimpleNamespace(keysym="F11",char="",state=0))
        if len(accepted)!=2 or demos.fullscreen is None:
            raise RuntimeError("Fullscreen consumed a game key")
        demos.key(SimpleNamespace(keysym="F11",char="",state=4))
        if demos.fullscreen is not None:raise RuntimeError("Fullscreen shortcut failed")
        demos.on_action=original_action
        demos.toggle_fullscreen();root.update();demos.clear()
        if demos.fullscreen is not None or demos.rgb is not None:
            raise RuntimeError("Manual fullscreen cleanup failed")
        root.geometry("1000x680")
        root.update()
        for widget in (demos.table, demos.train, demos.screen, demos.fullscreen_button):
            if not widget.winfo_ismapped() or widget.winfo_height()<20:
                raise RuntimeError("Недоступный элемент вкладки демонстраций: "+str(widget))
        resume_path.set("previous.pt")
        auto_resume_path.set("previous.pt")
        demos.resume_path.set("cancelled.bc-resume.pt")
        apply_model(dict(kind="Legacy weights",path="trained.pt"))
        if any(v.get() for v in (resume_path,auto_resume_path,demos.resume_path)) or demos.weights.get()!="trained.pt":
            raise RuntimeError("Конфликт начальных весов и восстановления")
        new_model()
        apply_profile('cpu')
        if count.get()!='1' or policy.get()!='training':raise RuntimeError('CPU preset failed')
        if errors:raise RuntimeError("GUI smoke: "+"; ".join(errors))
        root.update_idletasks()
        root.update()
        controller.worker.shutdown(wait=True)
        readers.close()
        root.destroy()
        print("GUI construction passed")
        return
    tick()
    root.mainloop()


if __name__ == "__main__":
    main()
