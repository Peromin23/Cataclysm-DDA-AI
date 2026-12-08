"""Real Windows integration of the same controller used by agent_gui.py."""
import argparse
import hashlib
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


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--binary-commit", required=True)
    args = p.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    game_root = Path(tempfile.mkdtemp(prefix="gui-", dir=os.environ.get("RUNNER_TEMP")))
    cfg = json.loads((ROOT / "ai/config/environment.json").read_text(encoding="utf-8"))
    cfg.update(executable=str(args.exe.resolve(strict=True)), instance_count=2,
               instances_directory=str(game_root), keep_worlds=False, offscreen=True,
               fixed_layout=True, frame_source="ascii", startup_timeout_sec=180,
               socket_timeout_ms=5000, step_timeout_sec=90)
    report = dict(status="failed", checks={}, binary_commit=args.binary_commit,
                  binary_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),
                  limitation="CPU inference; no training; no screenshots or image persistence")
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
        owned = [s.process for s in session.manager.slots]
        session.close()
        check(all(p.poll() is not None for p in owned), "Owned process cleanup failed")
        mark("owned_process_cleanup")
        report["status"] = "passed"
    except Exception as exc:
        report.update(error=str(exc), traceback=traceback.format_exc())
        print(report["traceback"], flush=True)
    finally:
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
