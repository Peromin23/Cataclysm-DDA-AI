"""Display exactly the received RGB pixels; use instead of a trainer, not alongside it."""
import argparse
import os
import getpass
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment import CDDAEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=15001)
    args = parser.parse_args()
    root = tk.Tk()
    root.title("CDDA AI — received frame")
    worker = ThreadPoolExecutor(max_workers=1)
    token = os.environ.get("CDDA_AI_TOKEN") or getpass.getpass("CDDA AI token: ")
    env = worker.submit(CDDAEnv, port=args.port, token=token).result()
    image_label = ttk.Label(root)
    image_label.pack()
    controls = ttk.Frame(root)
    controls.pack(fill="x")
    status = tk.StringVar(value="Connect via CDDA_AI_TOKEN")
    choices = [f"{a['id']}: {a['name']}" for a in env.actions]
    choice = ttk.Combobox(controls, values=choices, state="readonly", width=20)
    choice.current(0)
    choice.pack(side="left")
    ttk.Label(root, textvariable=status).pack(fill="x")
    pending = None
    kind = None
    queued = None
    closing = False
    live = tk.BooleanVar(value=True)
    ttk.Checkbutton(controls, text="Live", variable=live).pack(side="left")

    def submit(name, fn, *args, auto=False):
        nonlocal pending, kind, queued
        if closing:
            return
        if pending is None:
            kind = name
            pending = worker.submit(fn, *args)
        elif not auto:
            if queued is None:
                queued = (name, fn, args)
                status.set("Command queued")
            else:
                status.set("Wait for the queued command")

    def show(rgb):
        if rgb is not None:
            image_label.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            image_label.configure(image=image_label.photo)

    def tick():
        nonlocal pending, queued
        if closing:
            return
        if pending is not None and pending.done():
            try:
                value = pending.result()
                if kind == "frame":
                    show(value)
                elif kind in ("reset", "step"):
                    show(value[0][-1].transpose(1, 2, 0))
                    status.set(str(value[-1]))
                else:
                    status.set(str(value))
            except Exception as exc:
                status.set(str(exc))
                live.set(False)
                queued = None
            pending = None
            if queued is not None:
                name, fn, args = queued
                queued = None
                submit(name, fn, *args)
        root.after(100, tick)

    def refresh():
        if not closing:
            if live.get():
                submit("frame", env.render, auto=True)
            root.after(500, refresh)

    for label, fn in [
        ("Reset", lambda: submit("reset", env.reset)),
        ("Step", lambda: submit("step", env.step, choice.current())),
        ("Frame", lambda: submit("frame", env.render)),
        ("Pause", lambda: submit("pause", env.pause)),
        ("Resume", lambda: submit("resume", env.resume)),
        ("Reconnect", lambda: submit("reconnect", env.reconnect)),
        ("Status", lambda: submit("status", env.status)),
    ]:
        ttk.Button(controls, text=label, command=fn).pack(side="left")

    def shutdown():
        nonlocal closing
        closing = True
        worker.submit(env.close)
        worker.shutdown(wait=False)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", shutdown)
    tick()
    root.after(500, refresh)
    root.mainloop()


if __name__ == "__main__":
    main()
