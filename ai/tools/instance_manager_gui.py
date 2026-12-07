"""Standalone operator/smoke-test GUI. Owns the games; do not attach a second trainer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment import InstanceManager, VectorError
from environment.instance_manager import ROOT

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = ImageTk = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "ai/config/environment.json"))
    args = parser.parse_args()
    root = tk.Tk()
    root.title("CDDA AI — Instance Manager")
    config = tk.StringVar(value=args.config)
    status = tk.StringVar(value="Select configuration and start")
    summary = tk.StringVar(value="")
    live = tk.BooleanVar(value=False)
    running = False
    manager = None
    pending = None
    task_name = ""
    queued = None
    closing = False
    last_sample = None
    rates = []
    worker = ThreadPoolExecutor(max_workers=1)
    rng = np.random.default_rng()

    top = ttk.Frame(root, padding=6)
    top.pack(fill="x")
    ttk.Entry(top, textvariable=config, width=65).pack(side="left", fill="x", expand=True)
    def browse():
        p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if p:
            config.set(p)
    ttk.Button(top, text="Browse", command=browse).pack(side="left")
    ttk.Label(root, textvariable=summary).pack(fill="x")
    columns = ("port", "pid", "state", "window", "cpu", "ram", "steps", "episodes", "rate", "age", "restarts")
    table = ttk.Treeview(root, columns=columns, show="headings", selectmode="browse", height=7)
    for col, label, width in zip(columns,
            ("Port", "PID", "State", "Window", "CPU %", "RAM MiB", "Steps", "Episodes", "Avg step/s", "Game age s", "Restarts"),
            (65, 75, 150, 75, 70, 90, 75, 80, 90, 100, 75)):
        table.heading(col, text=label)
        table.column(col, width=width, anchor="center")
    table.pack(fill="both", expand=True, padx=6)
    graph = tk.Canvas(root, height=75, highlightthickness=0, background="#f5f5f5")
    graph.pack(fill="x", padx=6, pady=4)
    image = ttk.Label(root)
    image.pack()
    buttons = ttk.Frame(root, padding=6)
    buttons.pack(fill="x")
    ttk.Label(root, textvariable=status, wraplength=850).pack(fill="x", padx=6)

    def selected():
        sel = table.selection()
        return int(sel[0]) if sel else None

    def start(path):
        m = InstanceManager(path)
        try:
            m.start()
            return m
        except BaseException:
            m.close()
            raise

    def stop():
        if manager is not None:
            manager.close()

    def random_step():
        env = manager.vector_env
        actions = rng.integers(env.action_space.n, size=env.num_envs)
        _, _, terminated, truncated, _ = env.step(actions)
        for i in range(env.num_envs):
            if terminated[i] or truncated[i]:
                env.reset_at(i)

    def sample(index, preview):
        rows = manager.snapshot()
        rgb = None
        if preview and index is not None and rows[index]["state"] != "recovery_required":
            rgb = manager.vector_env.call_at(index, "render")
        return rows, rgb

    def submit(name, fn, *args):
        nonlocal pending, task_name, queued
        if closing:
            return False
        if pending is None:
            task_name = name
            pending = worker.submit(fn, *args)
            return True
        if name not in ("sample", "step") and (queued is None or name == "stop"):
            queued = (name, fn, args)
            status.set(name + " queued")
            return True
        status.set("Operation in progress")
        return False

    def update_rows(rows, rgb):
        nonlocal last_sample
        selected_id = table.selection()
        old_ids = set(table.get_children())
        now = time.monotonic()
        counts = {r["generation_id"]: r.get("steps", 0) for r in rows}
        if last_sample is not None:
            prev_time, prev_counts = last_sample
            rate = sum(max(0, n-prev_counts.get(g, n)) for g, n in counts.items()) / max(.001, now-prev_time)
            rates.append(rate)
            del rates[:-60]
        last_sample = now, counts
        ram = sum(r.get("rss_bytes") or 0 for r in rows) / 1048576
        summary.set(f"Instances {sum(r['state']=='running' for r in rows)}/{len(rows)} | RAM {ram:.0f} MiB | {rates[-1] if rates else 0:.1f} steps/s")
        def fmt(n, digits=0):
            return "—" if n is None else f"{n:.{digits}f}"
        for r in rows:
            iid = str(r["index"])
            state = r["state"] if r["state"] != "running" else (r.get("bridge_phase") or "running")
            visible = r.get("window_visible")
            window_state = ("Pending" if r.get("window_pending") else
                            "Error" if r.get("window_error") else
                            "—" if visible is None else "Visible" if visible else "Hidden")
            values = (r["port"], r["pid"], state, window_state, fmt(r.get("cpu_percent"),1),
                      fmt(None if r.get("rss_bytes") is None else r["rss_bytes"]/1048576),
                      r.get("steps",0), r.get("episodes",0), fmt(r.get("steps_per_sec"),1),
                      fmt(r.get("character_seconds")), r["restarts"])
            if table.exists(iid):
                table.item(iid, values=values)
            else:
                table.insert("", "end", iid=iid, values=values)
            old_ids.discard(iid)
        for iid in old_ids:
            table.delete(iid)
        if selected_id and table.exists(selected_id[0]):
            table.selection_set(selected_id)
        graph.delete("all")
        if len(rates)>1:
            w,h = max(1, graph.winfo_width()),75
            peak = max(1,max(rates))
            coords = [v for i,n in enumerate(rates) for v in (i*w/max(1,len(rates)-1), h-5-n/peak*(h-12))]
            graph.create_line(*coords, fill="#25804b", width=2)
        if rgb is not None and Image is not None:
            image.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            image.configure(image=image.photo)

    def pause_run():
        nonlocal running
        running = False
        if manager is not None:
            submit("pause", lambda: [manager.vector_env.call_at(i,"pause") for i in range(manager.vector_env.num_envs)])

    def visibility(show):
        i = selected()
        if manager is not None and i is not None:
            command = "show_window" if show else "hide_window"
            submit(command, lambda: manager.vector_env.call_at(i, command))

    def recover(force):
        nonlocal running
        running = False
        i = selected()
        if manager is not None and i is not None:
            submit("recover", lambda: manager.recover_at(i, force=force))

    def toggle_run():
        nonlocal running
        if manager is not None:
            running = not running
            status.set("Random smoke test running" if running else "Random smoke test stopped")

    def initialize():
        if manager is not None:
            submit("reset", manager.vector_env.reset)

    def tick():
        nonlocal pending, manager, running, task_name, last_sample, queued
        if pending is not None and pending.done():
            name = task_name
            future, pending = pending, None
            try:
                result = future.result()
                if name == "start":
                    manager = result
                    status.set("Processes launched; waiting for initial worlds")
                    if not closing and queued is None:
                        initialize()
                elif name == "sample":
                    update_rows(*result)
                elif name == "stop":
                    manager = None
                    last_sample = None
                    rates.clear()
                    for iid in table.get_children():
                        table.delete(iid)
                    image.configure(image="")
                    summary.set("")
                    status.set("Stopped")
                else:
                    status.set(name + " completed")
            except Exception as exc:
                running = False
                status.set(str(exc))
                if queued is not None and queued[0] != "stop":
                    queued = None
        if closing:
            if pending is None:
                if manager is not None:
                    task_name = "stop"
                    pending = worker.submit(stop)
                else:
                    worker.shutdown(wait=False)
                    root.destroy()
                    return
            root.after(100,tick)
            return
        if pending is None and queued is not None:
            name, fn, args = queued
            queued = None
            submit(name, fn, *args)
        if pending is None and manager is not None:
            # Alternate actual work and resource snapshots; no second socket.
            if running and task_name != "step":
                submit("step", random_step)
            else:
                submit("sample", sample, selected(), live.get())
        root.after(250,tick)

    def start_button():
        if manager is None and pending is None:
            submit("start", start, config.get())

    def stop_button():
        nonlocal running
        running = False
        if manager is not None:
            submit("stop", stop)

    for label, fn in [
        ("Start all", start_button), ("Reset all", initialize),
        ("Run/stop random", toggle_run), ("Pause all", pause_run),
        ("Resume all", lambda: manager is not None and submit("resume", lambda: [manager.vector_env.call_at(i,"resume") for i in range(manager.vector_env.num_envs)])),
        ("Recover selected", lambda: recover(False)), ("Restart selected", lambda: recover(True)),
        ("Stop all", stop_button)]:
        ttk.Button(buttons,text=label,command=fn).pack(side="left")
    window_buttons = ttk.Frame(root, padding=6)
    window_buttons.pack(fill="x")
    ttk.Button(window_buttons, text="Show selected window", command=lambda: visibility(True)).pack(side="left")
    ttk.Button(window_buttons, text="Hide selected window", command=lambda: visibility(False)).pack(side="left")
    ttk.Checkbutton(buttons,text="Preview",variable=live,
                    state="normal" if Image else "disabled").pack(side="left")

    def shutdown():
        nonlocal closing, running, queued
        closing, running = True, False
        queued = None
        status.set("Closing owned processes")

    root.protocol("WM_DELETE_WINDOW",shutdown)
    tick()
    root.mainloop()


if __name__ == "__main__":
    main()
