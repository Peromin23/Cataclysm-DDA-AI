"""Launch a separate CDDA process with a local AI endpoint."""
import os
from pathlib import Path
import secrets
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parents[2]


def main():
    window = tk.Tk()
    window.title("CDDA AI — запуск экземпляра")
    window.columnconfigure(1, weight=1)
    executable = tk.StringVar(value=str(ROOT / "cataclysm-tiles.exe"))
    port = tk.StringVar(value="15001")
    userdir = tk.StringVar(value="")
    ai_enabled = tk.BooleanVar(value=True)
    ai_control = tk.BooleanVar(value=True)
    offscreen = tk.BooleanVar(value=False)
    fixed_layout = tk.BooleanVar(value=True)
    sound = tk.BooleanVar(value=False)
    auto_episode = tk.BooleanVar(value=True)
    auto_restart = tk.BooleanVar(value=True)
    fixed_seed = tk.BooleanVar(value=False)
    episode_seed = tk.StringVar(value="12345")
    keep_worlds = tk.BooleanVar(value=False)
    profile_path = tk.StringVar(value=str(ROOT / "ai/config/character.json"))
    frame_source = tk.StringVar(value="ASCII (рекомендуется)")
    token = tk.StringVar()
    status = tk.StringVar(value="Выберите собранный SDL-клиент CDDA.")
    processes = {}

    def browse():
        selected = filedialog.askopenfilename(title="Выберите исполняемый файл CDDA")
        if selected:
            executable.set(selected)

    def launch():
        try:
            exe = Path(executable.get()).expanduser().resolve(strict=True)
            if not exe.is_file():
                raise ValueError("Укажите исполняемый файл.")
            args = [str(exe)]
            env = os.environ.copy()
            env.pop("CDDA_AI_TOKEN", None)
            if ai_enabled.get():
                p = int(port.get())
                if not 1 <= p <= 65535:
                    raise ValueError("Порт должен быть в диапазоне 1–65535.")
                if p in processes and processes[p][0].poll() is None:
                    raise ValueError("Экземпляр с этим портом уже запущен.")
                directory = (Path(userdir.get()).expanduser() if userdir.get().strip()
                             else ROOT / "instances" / str(p)).resolve()
                for process, used_directory in processes.values():
                    if process.poll() is None and directory == used_directory:
                        raise ValueError("Этот каталог уже используется экземпляром.")
                directory.mkdir(parents=True, exist_ok=True)
                key = secrets.token_hex(32)
                env["CDDA_AI_TOKEN"] = key
                env["CDDA_AI_REWARDS"] = str(ROOT / "ai/config/rewards.json")
                source = "human" if frame_source.get() == "Обычная графика" else "ascii"
                args.extend(["--ai-port", str(p), "--userdir", str(directory),
                             "--ai-frame-source", source])
                if offscreen.get() and not (ai_control.get() and auto_episode.get() and fixed_layout.get()):
                    raise ValueError("Скрытый режим требует AI-управления, автоэпизода и фиксированной компоновки.")
                if ai_control.get():
                    args.append("--ai-control")
                    if offscreen.get():
                        args.append("--ai-offscreen")
                    if fixed_layout.get():
                        args.append("--ai-fixed-layout")
                    if not sound.get():
                        args.append("--ai-no-sound")
                    if auto_episode.get():
                        profile = Path(profile_path.get()).expanduser().resolve(strict=True)
                        if not profile.is_file():
                            raise ValueError("Укажите JSON-файл персонажа.")
                        args.extend(["--ai-auto-episode", "--ai-character-profile", str(profile)])
                        if not auto_restart.get():
                            args.append("--ai-no-restart")
                        if keep_worlds.get():
                            args.append("--ai-keep-worlds")
                        if fixed_seed.get():
                            seed = int(episode_seed.get())
                            if not 0 <= seed <= 4294967295:
                                raise ValueError("Seed должен быть от 0 до 4294967295.")
                            args.extend(["--ai-episode-seed", str(seed)])
                process = subprocess.Popen(args, cwd=exe.parent, env=env)
                processes[p] = (process, directory)
                token.set(key)
                status.set(f"Запущен PID {process.pid}; порт {p}. Подключение проверить через hello.")
            else:
                if userdir.get().strip():
                    directory = Path(userdir.get()).expanduser().resolve()
                    args.extend(["--userdir", str(directory)])
                process = subprocess.Popen(args, cwd=exe.parent, env=env)
                token.set("")
                status.set(f"Запущена обычная игра, PID {process.pid}.")
        except (ValueError, OSError) as exc:
            messagebox.showerror("Ошибка запуска", str(exc))

    ttk.Label(window, text="Исполняемый файл").grid(row=0, column=0, padx=8, pady=8, sticky="w")
    ttk.Entry(window, textvariable=executable, width=55).grid(row=0, column=1, sticky="ew")
    ttk.Button(window, text="Обзор", command=browse).grid(row=0, column=2, padx=8)
    ttk.Checkbutton(window, text="Включить AI Bridge", variable=ai_enabled).grid(row=1, column=1, sticky="w")
    ttk.Label(window, text="Порт AI").grid(row=2, column=0, padx=8, sticky="w")
    ttk.Spinbox(window, from_=1, to=65535, textvariable=port, width=10).grid(row=2, column=1, sticky="w")
    ttk.Label(window, text="Кадр для нейросети").grid(row=3, column=0, padx=8, pady=8, sticky="w")
    ttk.Combobox(window, textvariable=frame_source, state="readonly",
                 values=("ASCII (рекомендуется)", "Обычная графика"), width=25).grid(
                     row=3, column=1, sticky="w")
    ttk.Checkbutton(window, text="Управление ИИ после загрузки персонажа (тестовый режим)",
                    variable=ai_control).grid(row=4, column=1, sticky="w")
    ttk.Checkbutton(window, text="Автоматически создавать мир и персонажа",
                    variable=auto_episode).grid(row=5, column=1, sticky="w")
    ttk.Checkbutton(window, text="Новый эпизод после смерти автоматически",
                    variable=auto_restart).grid(row=6, column=1, sticky="w")
    ttk.Checkbutton(window, text="Сохранять завершённые миры",
                    variable=keep_worlds).grid(row=7, column=1, sticky="w")
    ttk.Checkbutton(window, text="Фиксированный seed",
                    variable=fixed_seed).grid(row=8, column=0, padx=8, sticky="w")
    ttk.Entry(window, textvariable=episode_seed, width=15).grid(row=8, column=1, sticky="w")
    ttk.Label(window, text="Профиль персонажа").grid(row=9, column=0, padx=8, sticky="w")
    ttk.Entry(window, textvariable=profile_path).grid(row=9, column=1, sticky="ew")
    def browse_profile():
        selected = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if selected:
            profile_path.set(selected)
    ttk.Button(window, text="Обзор", command=browse_profile).grid(row=9, column=2, padx=8)
    ttk.Label(window, text="Миры обучения изолируются в отдельном каталоге сессии.").grid(
        row=10, column=1, sticky="w")
    ttk.Label(window, text="Userdir (необязательно)").grid(row=11, column=0, padx=8, pady=8, sticky="w")
    ttk.Entry(window, textvariable=userdir).grid(row=11, column=1, sticky="ew")
    ttk.Label(window, text="По умолчанию: instances/<порт>").grid(row=12, column=1, sticky="w")
    ttk.Button(window, text="Запустить игру", command=launch).grid(row=13, column=1, pady=8, sticky="w")
    ttk.Label(window, text="Токен последнего запуска").grid(row=14, column=0, padx=8, sticky="w")
    ttk.Entry(window, textvariable=token, state="readonly").grid(row=14, column=1, sticky="ew")
    def copy_token():
        window.clipboard_clear()
        window.clipboard_append(token.get())

    ttk.Button(window, text="Копировать", command=copy_token).grid(row=14, column=2, padx=8)
    ttk.Label(window, textvariable=status, wraplength=560).grid(row=15, column=0, columnspan=3, padx=8, pady=12)
    ttk.Checkbutton(window, text="Без видимого окна", variable=offscreen).grid(row=16, column=1, sticky="w")
    ttk.Checkbutton(window, text="Фиксированная компоновка", variable=fixed_layout).grid(row=17, column=1, sticky="w")
    ttk.Checkbutton(window, text="Воспроизводить звук", variable=sound).grid(row=18, column=1, sticky="w")
    window.mainloop()


if __name__ == "__main__":
    main()
