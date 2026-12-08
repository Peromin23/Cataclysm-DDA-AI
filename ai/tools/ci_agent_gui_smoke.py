"""Real Windows integration of the same controller used by agent_gui.py."""
import argparse
import csv
import hashlib
import math
import time
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai"))
from environment.agent_session import AgentSession
from environment.vector_env import VectorError


def check(ok, message):
    if not ok:
        raise AssertionError(message)


class StressSession(AgentSession):
    """Instrument the actual GUI controller, including terminal observations."""
    def __init__(self, writer):
        super().__init__()
        self.writer = writer
        self.terminations = [0, 0]
        self.truncations = [0, 0]
        self.game_seconds = [0.0, 0.0]

    def _transition(self, i, row, action, value, log_prob):
        obs, reward, terminated, truncated, info = row
        breakdown = info["reward_breakdown"]
        check(set(breakdown) == {"state", "change", "event", "survival"},
              "Reward categories differ")
        check(all(math.isfinite(v) for v in breakdown.values()), "Nonfinite reward breakdown")
        check(math.isclose(float(reward), sum(breakdown.values()), rel_tol=1e-6, abs_tol=1e-5),
              "Reward sum differs")
        elapsed = info["game_elapsed_seconds"]
        check(math.isfinite(elapsed) and elapsed >= 0, "Invalid game time")
        check(value is not None and log_prob is not None and
              math.isfinite(float(value)) and math.isfinite(float(log_prob)),
              "Invalid model output")
        check(0 <= int(action) < len(self.actions), "Action outside manifest")
        terminal = super()._transition(i, row, action, value, log_prob)
        self.terminations[i] += int(terminated)
        self.truncations[i] += int(truncated)
        self.game_seconds[i] += elapsed
        self.writer.writerow(dict(slot=i, generation_id=info["generation_id"],
            episode_id=info["episode_id"], step_id=info["step_id"], action=int(action),
            reward=float(reward), cumulative_reward=self.records[i]["total_reward"],
            terminated=bool(terminated), truncated=bool(truncated), reason=info.get("reason"),
            game_seconds=elapsed, value=float(value), log_prob=float(log_prob),
            inference_ms=self.inference_ms, game_ms=self.game_ms, **breakdown))
        return terminal


def stress(session, output, report, batches, weights, mark):
    before = weights()
    report.update(target_steps_per_slot=batches, initial_weights_sha256=before,
                  completed_batches=0, total_steps=0)
    started = time.monotonic()
    samples = []
    baseline_generations = [i["generation_id"] for i in session.infos]
    last = started
    last_steps = 0
    for b in range(1, batches+1):
        session.step()
        if b == 1 or b % 25 == 0 or b == batches:
            snap = session.snapshot(0, 9)
            check(snap["ready"], "Session not ready")
            check(snap["total_steps"] == b*2, "Incorrect transition count")
            check(all(r["steps"] == b for r in snap["rows"]), "Unequal slot counts")
            check([r["generation_id"] for r in snap["rows"]] == baseline_generations,
                  "Unexpected process replacement")
            check(np.array_equal(snap["rgb"], session.observations[0][-1].transpose(1,2,0)),
                  "Preview differs from actual agent observation")
            now = time.monotonic()
            rss = [r.get("rss_bytes") for r in snap["rows"]]
            sample = dict(batch=b, seconds=now-started, steps=snap["total_steps"],
                          rate=(snap["total_steps"]-last_steps)/max(.001,now-last),
                          game_rss_mib=sum(rss)/1048576 if all(v is not None for v in rss) else None,
                          agent_rss_mib=snap["agent_rss_mib"],
                          inference_ms=snap["inference_ms"], game_ms=snap["game_ms"],
                          slots=snap["rows"])
            last, last_steps = now, snap["total_steps"]
            samples.append(sample)
            with (output/"resources.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(sample, default=str, allow_nan=False)+"\n")
            report.update(completed_batches=b, total_steps=snap["total_steps"],
                          elapsed_seconds=now-started, rows=snap["rows"],
                          terminations=session.terminations, truncations=session.truncations,
                          game_seconds=session.game_seconds)
            (output/"ci-summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            print(f"STRESS {b}/{batches} batches | {snap['total_steps']} transitions | "
                  f"{sample['rate']:.2f} steps/s | game RSS {sample['game_rss_mib']} MiB | "
                  f"agent RSS {sample['agent_rss_mib']} MiB | terminal {session.terminations} "
                  f"truncated {session.truncations}", flush=True)
    report["steps_per_sec"] = session.total_steps / max(.001, time.monotonic()-started)
    for key in ("game_rss_mib", "agent_rss_mib"):
        points = [(p["seconds"], p[key]) for p in samples if p[key] is not None]
        if points:
            warm = points[len(points)//4:]
            report[key] = dict(first=points[0][1], last=points[-1][1],
                               peak=max(v for _,v in points),
                               post_warmup_slope_mib_per_min=float(np.polyfit(*zip(*warm),1)[0])*60
                               if len(warm)>=3 else None)
    report["final_weights_sha256"] = weights()
    check(report["final_weights_sha256"] == before, "Weights changed")
    check(not session.model.model.training, "Model in training mode")
    mark("all_requested_transitions")
    mark("fifo_identity_reward_and_policy_checks")
    mark("weights_unchanged")
    report["natural_termination_observed"] = bool(sum(session.terminations))
    report["natural_truncation_observed"] = bool(sum(session.truncations))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--binary-commit", required=True)
    p.add_argument("--stress-steps", type=int, default=0,
                   help="Run this many model batches per slot instead of short control checks")
    args = p.parse_args()
    if args.stress_steps < 0:
        p.error("--stress-steps must be nonnegative")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    game_root = Path(tempfile.mkdtemp(prefix="gui-", dir=os.environ.get("RUNNER_TEMP")))
    cfg = json.loads((ROOT / "ai/config/environment.json").read_text(encoding="utf-8"))
    cfg.update(executable=str(args.exe.resolve(strict=True)), instance_count=2,
               instances_directory=str(game_root), keep_worlds=False, offscreen=True,
               fixed_layout=True, frame_source="ascii", restart_on_crash=False,
               startup_timeout_sec=180,
               socket_timeout_ms=5000, step_timeout_sec=90)
    report = dict(status="failed", checks={}, binary_commit=args.binary_commit,
                  binary_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),
                  limitation="CPU inference; no training; no screenshots or image persistence")
    trace = None
    if args.stress_steps:
        trace = (output/"performance.csv").open("w", newline="", encoding="utf-8")
        writer = csv.DictWriter(trace, fieldnames=[
            "slot","generation_id","episode_id","step_id","action","reward","cumulative_reward",
            "terminated","truncated","reason","game_seconds","value","log_prob","inference_ms","game_ms",
            "state","change","event","survival"])
        writer.writeheader()
        session = StressSession(writer)
    else:
        session = AgentSession()

    def mark(name):
        report["checks"][name] = "passed"
        print("PASS:", name, flush=True)

    def weights():
        h = hashlib.sha256()
        for k, v in session.model.model.state_dict().items():
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    try:
        session.start(cfg, device="cpu")
        start = session.snapshot(0, 9)
        check(start["ready"] and len(start["rows"]) == 2, "Two instances not ready")
        check(start["rgb"].shape == (480,640,3), "Preview shape")
        check(np.array_equal(start["rgb"], session.snapshot(0,0)["rgb"]), "Initial FIFO differs")
        before_weights = weights()
        mark("two_instances_and_initial_fifo")
        if args.stress_steps:
            stress(session, output, report, args.stress_steps, weights, mark)
        else:
            for _ in range(5):
                session.step()
            snap = session.snapshot(1,9)
            check(snap["total_steps"] == 10 and all(r["step_id"] == 5 for r in snap["rows"]),
                  "Five model batches not completed")
            check(all(r["action"] is not None and r["value"] is not None and r["probability"] is not None
                      for r in snap["rows"]), "Missing policy metadata")
            check(np.array_equal(snap["rgb"], session.observations[1][-1].transpose(1,2,0)),
                  "Preview not from accepted observation")
            mark("actual_model_batches_and_fifo_preview")
            old0, peer = snap["rows"]
            session.reset(0)
            snap = session.snapshot(0,0)
            check(snap["rows"][0]["episode_id"] != old0["episode_id"] and snap["rows"][0]["step_id"] == 0,
                  "Selected reset not applied")
            check(all(snap["rows"][1][k] == peer[k] for k in ("generation_id","episode_id","step_id")),
                  "Peer changed during reset")
            mark("isolated_reset")
            session.recover(0, force=True)
            snap = session.snapshot(0,9)
            check(snap["rows"][0]["generation_id"] != old0["generation_id"], "No new generation")
            check(all(snap["rows"][1][k] == peer[k] for k in ("generation_id","episode_id","step_id")),
                  "Peer changed during restart")
            mark("selected_restart")
            session.window(1, True)
            session.window(1, False)
            mark("window_controls")
            for _ in range(5):
                session.step()
            snap = session.snapshot(1,9)
            check(snap["total_steps"] == 20 and snap["rows"][1]["step_id"] == 10, "Continuation after recovery failed")
            check(weights() == before_weights, "Weights changed")
            report.update(total_steps=snap["total_steps"], device=snap["device"],
                          initial_weights_sha256=before_weights, final_weights_sha256=weights(),
                          rows=snap["rows"], inference_ms=snap["inference_ms"], game_ms=snap["game_ms"])
            mark("model_continues_after_restart_without_training")
        report["actual_steps_per_slot"] = [r["steps"] for r in session.records]
        owned = [s.process for s in session.manager.slots]
        session.close()
        check(all(p.poll() is not None for p in owned), "Owned process cleanup failed")
        mark("owned_process_cleanup")
        report["status"] = "passed"
    except Exception as exc:
        report.update(error=str(exc), traceback=traceback.format_exc(),
                      last_attempt=session.last_attempt)
        if isinstance(exc, VectorError):
            report["slot_errors"] = {
                str(i): dict(type=type(e).__name__, message=str(e),
                             traceback="".join(traceback.format_exception(type(e), e, e.__traceback__)))
                for i, e in exc.errors.items()
            }
            report["successful_slots"] = list(exc.results)
            print("LAST ATTEMPT:", json.dumps(session.last_attempt, ensure_ascii=False), flush=True)
            print("SLOT ERRORS:", json.dumps(report["slot_errors"], ensure_ascii=False), flush=True)
        if session.manager is not None:
            try:
                snap = session.snapshot()
                report["failure_snapshot"] = {k:v for k,v in snap.items() if k != "rgb"}
            except Exception as err:
                report["failure_snapshot_error"] = str(err)
        print(report["traceback"], flush=True)
    finally:
        if trace is not None:
            trace.close()
            if session.model is not None and report.get("initial_weights_sha256"):
                report["final_weights_sha256"] = weights()
                report["weights_unchanged"] = report["initial_weights_sha256"] == report["final_weights_sha256"]
            report["actual_steps"] = session.total_steps
            report["actual_steps_per_slot"] = [r["steps"] for r in session.records] if session.records else report.get("actual_steps_per_slot", [])
        try:
            session.close()
        except Exception as exc:
            report.update(status="failed", cleanup_error=str(exc))
        for log in game_root.rglob("*"):
            if log.is_file() and log.name in ("process.log","debug.log","episodes.jsonl","ai-startup.log"):
                dest = output / "game-logs" / log.relative_to(game_root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(log, dest)
        (output / "ci-summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("GUI CONTROLLER RESULT:", report["status"], flush=True)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
