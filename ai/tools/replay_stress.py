"""Replay the exact two-slot failed stress trace, without PyTorch or saved frames."""
import argparse
import base64
import csv
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai"))
from environment import InstanceManager, VectorError
from environment.env import load_manifest
from benchmark import initial_check, transition_check


def load_replay(path):
    fixture = json.loads(path.read_text(encoding="utf-8"))
    actions, _, digest = load_manifest()
    if fixture["manifest_hash"] != digest:
        raise ValueError("Replay action manifest mismatch")
    streams = [list(base64.b64decode(a, validate=True)) for a in fixture["actions"]]
    if len(streams) != 2 or any(len(a) != fixture["failed_step"] for a in streams):
        raise ValueError("Replay length mismatch")
    if any(not 0 <= a < len(actions) for seq in streams for a in seq):
        raise ValueError("Invalid recorded action")
    return fixture, streams, actions


def native_diagnostics(pid, output):
    # Collect window titles and thread stacks only. No screenshots/minidumps.
    if os.name != "nt":
        return
    try:
        from ctypes import wintypes
        user = ctypes.windll.user32
        callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user.IsWindowVisible.argtypes = [wintypes.HWND]
        windows = []
        @callback
        def visit(hwnd, _):
            owner = wintypes.DWORD()
            tid = user.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value == pid:
                title, cls = ctypes.create_unicode_buffer(512), ctypes.create_unicode_buffer(256)
                user.GetWindowTextW(hwnd, title, len(title))
                user.GetClassNameW(hwnd, cls, len(cls))
                windows.append(dict(title=title.value, cls=cls.value, tid=tid,
                                    visible=bool(user.IsWindowVisible(hwnd))))
            return True
        user.EnumWindows.argtypes = [callback, wintypes.LPARAM]
        user.EnumWindows(visit, 0)
        (output/"windows.json").write_text(json.dumps(windows, ensure_ascii=False, indent=2), encoding="utf-8")
        print("WINDOWS:", windows, flush=True)
    except Exception as exc:
        print("Window enumeration failed:", exc, flush=True)
    try:
        debugger = shutil.which("cdb.exe")
        if not debugger:
            sdk = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Windows Kits" / "10" / "Debuggers" / "x64" / "cdb.exe"
            debugger = str(sdk) if sdk.is_file() else None
        if debugger:
            with (output/"native-stack.log").open("w", encoding="utf-8") as log:
                # Noninvasive attach; no writes to the game or process memory dump.
                subprocess.run([debugger, "-pv", "-p", str(pid), "-c", "~* kb; qd"],
                               stdout=log, stderr=subprocess.STDOUT, timeout=30, check=False)
        else:
            (output/"native-stack.log").write_text("Windows debugger not installed", encoding="utf-8")
    except Exception as exc:
        print("Native stack unavailable:", exc, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--binary-commit", required=True)
    p.add_argument("--fixture", type=Path, default=ROOT/"ai/tests/fixtures/stress_894.json")
    p.add_argument("--renderer", choices=("default", "direct3d11", "software"), default="default",
                   help="Diagnostic override of SDL_RENDER_DRIVER, not an automatic fallback")
    args = p.parse_args()
    if args.renderer != "default":
        os.environ["SDL_RENDER_DRIVER"] = args.renderer
    fixture, streams, actions = load_replay(args.fixture)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    game_root = Path(tempfile.mkdtemp(prefix="replay-", dir=os.environ.get("RUNNER_TEMP")))
    cfg = json.loads((ROOT/"ai/config/environment.json").read_text(encoding="utf-8"))
    cfg.update(executable=str(args.exe.resolve(strict=True)), instance_count=2, seed_mode="sequence",
               seed=fixture["seed"], frame_source=fixture["frame_source"], offscreen=fixture["offscreen"],
               fixed_layout=True, keep_worlds=False, restart_on_crash=False,
               instances_directory=str(game_root), startup_timeout_sec=180, socket_timeout_ms=5000,
               step_timeout_sec=90)
    os.environ["CDDA_AI_TRACE_INPUT"] = "1"
    report = dict(status="failed", binary_commit=args.binary_commit, fixture=fixture["source_run"],
                  renderer_requested=args.renderer,
                  expected_batches=len(streams[0]), completed_batches=0, actual_steps=[0,0],
                  game_seconds=[0.,0.], failed_action=None)
    manager = None
    def save():
        (output/"ci-summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    try:
        manager = InstanceManager(cfg)
        manager.start()
        env = manager.vector_env
        obs, infos = env.reset()
        for i in range(2):
            initial_check(obs[i], infos[i])
        with (output/"performance.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["slot","step_id","episode_id","action","action_name",
                                                   "reward","game_seconds","terminated","truncated"])
            writer.writeheader()
            started = time.monotonic()
            for n, pair in enumerate(zip(*streams), 1):
                report["last_attempt"] = [dict(slot=i, step_id=infos[i]["step_id"]+1,
                                              action=a, action_name=actions[a]["name"])
                                          for i,a in enumerate(pair)]
                failure = None
                try:
                    batch, rewards, terminated, truncated, nxt = env.step(pair)
                    rows = {i:(batch[i],rewards[i],terminated[i],truncated[i],nxt[i]) for i in range(2)}
                except VectorError as exc:
                    rows, failure = exc.results, exc
                for i,row in rows.items():
                    new,reward,terminated,truncated,info = row
                    transition_check(obs[i],new,infos[i],info,reward)
                    writer.writerow(dict(slot=i,step_id=info["step_id"],episode_id=info["episode_id"],
                                         action=pair[i],action_name=actions[pair[i]]["name"],reward=float(reward),
                                         game_seconds=info["game_elapsed_seconds"],terminated=bool(terminated),
                                         truncated=bool(truncated)))
                    report["actual_steps"][i] += 1
                    report["game_seconds"][i] += info["game_elapsed_seconds"]
                    obs[i],infos[i] = new,info
                    if terminated or truncated:
                        raise AssertionError("Replay diverged: unexpected terminal transition")
                if failure is not None:
                    report["slot_errors"] = {str(i):dict(type=type(e).__name__,message=str(e),
                        traceback="".join(traceback.format_exception(type(e),e,e.__traceback__)))
                        for i,e in failure.errors.items()}
                    report["failed_action"] = report["last_attempt"]
                    save()
                    print("REPLAY FAILURE:", json.dumps(report["slot_errors"], ensure_ascii=False), flush=True)
                    for i in failure.errors:
                        slot = manager.slots[i]
                        if slot.process is not None and slot.process.poll() is None:
                            target = output / f"slot-{i}"
                            target.mkdir(exist_ok=True)
                            native_diagnostics(slot.process.pid,target)
                    raise failure
                report["completed_batches"] = n
                if n % 50 == 0 or n >= len(streams[0])-5:
                    f.flush()
                    save()
                    print(f"REPLAY {n}/{len(streams[0])}, {time.monotonic()-started:.1f}s", flush=True)
        report["status"] = "passed"
    except Exception as exc:
        report.update(error=str(exc),traceback=traceback.format_exc())
        print(report["traceback"], flush=True)
    finally:
        if manager is not None:
            try:
                manager.close()
            except Exception as exc:
                report.update(status="failed",cleanup_error=str(exc))
        for log in game_root.rglob("*"):
            if log.is_file() and log.name in ("process.log","debug.log","crash.log","episodes.jsonl","ai-startup.log","ai-input.log"):
                dest=output/"game-logs"/log.relative_to(game_root)
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(log,dest)
        save()
    print("REPLAY RESULT:",report["status"],flush=True)
    return int(report["status"]!="passed")


if __name__ == "__main__":
    raise SystemExit(main())
