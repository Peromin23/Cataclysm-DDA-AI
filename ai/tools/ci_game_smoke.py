"""Bounded Windows integration trials using an already built game distribution.

Run only owned local processes, preserve text/CSV/JSON diagnostics, never
save frames. This does not certify interactive UI or GPU performance.
"""
import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import sys
import time
import traceback

import psutil

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")


def visible_windows(pid):
    if os.name != "nt":
        return None
    user32 = ctypes.windll.user32
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    windows = []
    @callback_type
    def callback(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd, title, len(title))
            windows.append(title.value)
        return True
    user32.EnumWindows(callback, 0)
    return windows


def ordinary_start(exe, output):
    # No AI flags; private profile; bounded startup/observation.
    # A visible window does not guarantee that the main menu loaded.
    profile = output / "ordinary-profile"
    profile.mkdir()
    (profile / "config").mkdir()
    with (output / "ordinary.log").open("wb") as log:
        proc = subprocess.Popen([str(exe), "--userdir", str(profile)],
                                cwd=exe.parent, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 30
            windows = []
            while time.monotonic() < deadline and proc.poll() is None:
                windows = visible_windows(proc.pid)
                if windows:
                    time.sleep(3)
                    break
                time.sleep(.5)
            if proc.poll() is not None:
                return dict(status="failed", exit_code=proc.returncode,
                            note="Ordinary game exited during startup")
            if not windows:
                return dict(status="inconclusive", note="Process alive but no visible desktop window observed")
            return dict(status="observed", windows=windows,
                        note="Ordinary process alive and window observed; menu not verified")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)


def stop_trial_tree(proc):
    """Stop only this trial's subprocess and its own descendants."""
    try:
        children = psutil.Process(proc.pid).children(recursive=True) if proc.poll() is None else []
    except psutil.NoSuchProcess:
        children = []
    if proc.poll() is None:
        proc.kill()
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(children, timeout=5)
    proc.wait(timeout=10)


def run_trial(exe, root, name, profile, source, hidden, count, steps, model=False):
    directory = root / name
    directory.mkdir()
    config = json.loads((ROOT / "ai/config/environment.json").read_text(encoding="utf-8"))
    config.update(executable=str(exe), keep_worlds=False, startup_timeout_sec=180,
                  socket_timeout_ms=5000, step_timeout_sec=90)
    path = directory / "config.json"
    write_json(path, config)
    # Avoid deep Windows save paths. Copy only diagnostics into the report.
    game_root = Path(tempfile.mkdtemp(prefix="ca-", dir=os.environ.get("RUNNER_TEMP")))
    command = [sys.executable, "-u", str(ROOT / "ai/tools/benchmark.py"),
               "--instances-directory", str(game_root),
               "--config", str(path), "--output", str(directory / "runs"),
               "--profile", profile, "--frame-source", source,
               "--offscreen" if hidden else "--visible", "--instances", str(count),
               "--steps", str(steps)]
    command += (["--model", "cdda_agent:create_model", "--device", "cpu"]
                if model else ["--scripted"])
    print("TRIAL:", name, flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    # Never block on a pipe kept open by a hung descendant.
    # Independent wall-clock limit, including startup, steps and cleanup.
    timed_out = False
    log_path = directory / "benchmark.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + 420
        try:
            with log_path.open("rb") as reader:
                while proc.poll() is None:
                    chunk = reader.read()
                    if chunk:
                        print(chunk.decode("utf-8", "replace"), end="", flush=True)
                    if time.monotonic() >= deadline:
                        timed_out = True
                        print("TRIAL WATCHDOG: 420 s elapsed; stopping owned process tree", flush=True)
                        stop_trial_tree(proc)
                        break
                    time.sleep(.5)
                tail = reader.read()
                if tail:
                    print(tail.decode("utf-8", "replace"), end="", flush=True)
        finally:
            if proc.poll() is None:
                stop_trial_tree(proc)
        code = proc.wait(timeout=10)
    for log in game_root.rglob("*"):
        if log.is_file() and log.name in ("process.log","debug.log","debug.log.prev","crash.log","episodes.jsonl","ai-startup.log"):
            destination = directory / "game-logs" / log.relative_to(game_root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(log, destination)
    # List only files/dirs directly under each generated profile for diagnostics.
    for profile_dir in game_root.glob("*/*/*"):
        if profile_dir.is_dir():
            print("PROFILE", profile_dir, "entries", sorted(p.name for p in profile_dir.iterdir()), flush=True)
    files = sorted((directory / "runs").glob("*/summary.json"))
    summaries = json.loads(files[-1].read_text(encoding="utf-8")) if files else []
    result = dict(status="passed" if code == 0 and not timed_out else "failed",
                  exit_code=code, watchdog_timeout=timed_out, summaries=summaries)
    if code:
        # Only known local text diagnostics, no frames, no saved-world data.
        for log in sorted(directory.rglob("*")):
            if log.is_file() and log.name in ("process.log","debug.log","errors.jsonl","crash.log","episodes.jsonl","ai-startup.log"):
                try:
                    with log.open("rb") as f:
                        f.seek(max(0,log.stat().st_size-16000))
                        tail=f.read().decode("utf-8","replace")
                    print("DIAGNOSTIC", log.relative_to(directory), flush=True)
                    print(tail, flush=True)
                except OSError as exc:
                    print("Cannot read diagnostic:", exc, flush=True)
    write_json(directory / "result.json", result)
    return result


def practice_trial(exe, output):
    """Use one real process to check initial conditions and all four reset paths."""
    sys.path.insert(0, str(ROOT / "ai"))
    from environment.instance_manager import InstanceManager
    from environment.practice import Curriculum, Practice, SKILLS
    cfg = dict(executable=str(exe), instance_count=1, offscreen=True, fixed_layout=True,
               instances_directory=str(output / "practice"), keep_worlds=False)
    plan = Curriculum(Practice(enabled=True, normal_slots=0, successes=1))
    manager = InstanceManager(cfg)
    manager.curriculum = plan
    trials = []
    with manager:
        directory = manager.slots[0].directory
        for skill, need, threshold in zip(SKILLS, ("hydration", "health", "nutrition", "alertness"),
                                          (60, 100, 95, 60)):
            _, info = manager.vector_env.reset_at(0)
            task = plan.confirm(0, directory)
            value = info["needs"][need]
            if task["skill"] != skill or value >= threshold or task["placed"] != task["level"]:
                raise RuntimeError(f"Unexpected practice start {task}, {need}={value}")
            trials.append(dict(task=task, need=need, value=value))
            # Advance the scheduler only. Never supply invented transitions to training.
            plan.finish(0, True, task["placed"])
            plan.publish(0, directory)
    return dict(status="passed", starts=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--binary-commit", required=True)
    p.add_argument("--model-smoke", action="store_true",
                   help="Two concurrent game instances; model inference only")
    args = p.parse_args()
    exe = args.exe.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(binary_commit=args.binary_commit, binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                  model_smoke=args.model_smoke, trials={}, limitations=["No physical GPU benchmark",
                  "Random initial weights; no training", "No frame files or screenshots"])
    def save():
        write_json(output / "ci-summary.json", report)
    try:
        if args.model_smoke:
            report["ordinary"] = dict(status="skipped", note="Dedicated two-instance model integration")
        else:
            try:
                report["ordinary"] = ordinary_start(exe, output)
            except Exception as exc:
                report["ordinary"] = dict(status="failed", error=str(exc), traceback=traceback.format_exc())
        print("ORDINARY:", report["ordinary"], flush=True)
        save()
        plan = [
            ("visible-ascii-steps", "performance", "ascii", False, 1, 10),
            ("visible-human", "performance", "human", False, 1, 10),
            ("visible-ascii-controls", "smoke", "ascii", False, 1, 10),
            ("hidden-ascii", "performance", "ascii", True, 1, 10),
            ("hidden-human", "performance", "human", True, 1, 10),
            ("four-instances", "performance", "ascii", True, 4, 10),
            ("recovery", "recovery", "ascii", True, 2, 10),
        ]
        if args.model_smoke:
            plan = [
                ("two-ascii-model-recovery", "recovery", "ascii", True, 2, 20),
                ("two-human-model-controls", "smoke", "human", False, 2, 20),
            ]
        for name, profile, source, hidden, count, steps in plan:
            # First validate the actual game; don't repeat long startup failures.
            if not args.model_smoke and name not in ("visible-ascii-steps","visible-human") and report["trials"]["visible-ascii-steps"]["status"] != "passed":
                report["trials"][name] = dict(status="skipped", reason="Initial real-game trial failed")
            elif name in ("four-instances", "recovery") and report["trials"]["hidden-ascii"]["status"] != "passed":
                report["trials"][name] = dict(status="skipped", reason="Hidden single-instance trial failed")
            else:
                try:
                    report["trials"][name] = run_trial(exe, output, name, profile, source, hidden, count, steps,
                                                       model=args.model_smoke)
                except Exception as exc:
                    report["trials"][name] = dict(status="failed", error=str(exc), traceback=traceback.format_exc())
            save()
        if (not args.model_smoke and args.binary_commit == os.environ.get("GITHUB_SHA")
                and report["trials"]["hidden-ascii"]["status"] == "passed"):
            try:
                report["trials"]["practice"] = practice_trial(exe, output)
            except Exception as exc:
                report["trials"]["practice"] = dict(status="failed", error=str(exc), traceback=traceback.format_exc())
            save()
    finally:
        save()
    print("CI SUMMARY:", output / "ci-summary.json", flush=True)
    return int(report.get("ordinary", {}).get("status") == "failed" or
               not report["trials"] or any(t["status"] != "passed" for t in report["trials"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
