"""End-to-end live-game verification of visible and hidden event highlights."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT/"ai"))
from environment.agent_session import AgentSession
from environment.replay import ReplayRecorder, load_replay, replay_catalog


class ForcedEventSession(AgentSession):
    """Make the first real transition produce a deterministic highlight event."""
    def _transition(self, index, row, action, value, log_prob):
        obs, reward, terminated, truncated, info = row
        if not info.get("synthetic_terminal"):
            row = (obs, 100.0, terminated, truncated, info)
        return super()._transition(index, row, action, value, log_prob)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def run_case(exe, root, visible, hd=False):
    label="full-hd-hidden" if hd else "visible" if visible else "hidden"
    out=root/label
    out.mkdir()
    game_root=root/(label+"-games")
    config=json.loads((ROOT/"ai/config/environment.json").read_text(encoding="utf-8"))
    config.update(executable=str(exe),instance_count=1,instances_directory=str(game_root),
                  keep_worlds=False,offscreen=not visible,fixed_layout=True,frame_source="human" if hd else "ascii",
                  observation_height=1080 if hd else 480,
                  startup_timeout_sec=180,step_timeout_sec=90,socket_timeout_ms=5000)
    session=ForcedEventSession()
    report=dict(mode=label,status="failed")
    try:
        session.start(config,policy="random",device="cpu",history_path=out/"history.sqlite3")
        # No model or optimizer is needed for a capture/metadata integration check.
        session.recorder=ReplayRecorder(out/"checkpoints"/"replays",frames=4,keep=2,reward_threshold=.001)
        session.manager.set_highlights(True)
        check(session.ready,"Session not ready")
        session.window(0,visible)
        session.step()
        path=Path(session.recorder.last_path) if session.recorder.last_path else None
        check(path is not None and path.is_file(),"No event archive written from live frame")
        frames,meta=load_replay(path)
        expected="human" if visible or hd else "ascii"
        check(meta.get("format")=="cdda-replay-v3","Wrong archive format")
        check(meta.get("highlight_source")==expected,
              f"Expected {expected} capture, got {meta.get('highlight_source')}")
        w,h=meta["resolution"]
        check(frames.shape==(1,3,h,w),"Frame dimensions disagree with archive metadata")
        check((w,h)==(1920,1080) if hd else 1<=w<=1280 and 1<=h<=720,"Unexpected highlight dimensions")
        catalog=replay_catalog(path.parent)
        check(len(catalog)==1 and catalog[0]["global_step"]==1 and catalog[0]["run_id"]==session.history_log.id,"Replay catalog identity mismatch")
        check(meta["trigger_step"]==meta["events"][-1]["step"],"Highlight/action step identity mismatch")
        check(meta["events"][-1]["observation_after_action"] is True,"Frame is not tied to accepted action")
        check(not meta.get("trigger_frame_missing"),"Trigger frame missing")
        check(int(frames.nbytes)<=(1920*1080 if hd else 1280*720)*3,"Unexpected decoded frame size")
        report.update(status="passed",source=expected,resolution=[w,h],steps=[e["step"] for e in meta["events"]],
                      archive_bytes=path.stat().st_size,frame_bytes=int(frames.nbytes),
                      nonuniform=bool(np.any(frames != frames.reshape(3,-1)[:,0].reshape(1,3,1,1))))
        print(f"PASS {label}: {expected} {w}x{h}, archive={path.stat().st_size} bytes",flush=True)
        return report
    except Exception as exc:
        report.update(error=str(exc),traceback=traceback.format_exc())
        print(report["traceback"],flush=True)
        raise
    finally:
        session.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--binary-commit",required=True)
    parser.add_argument("--hd-only",action="store_true")
    args=parser.parse_args()
    exe=args.exe.resolve(strict=True)
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="failed",binary_commit=args.binary_commit,results={},
                limitations=["CPU policy; one real action per mode; no gameplay-quality claim"])
    try:
        with tempfile.TemporaryDirectory(prefix="highlight-",dir=os.environ.get("RUNNER_TEMP")) as tmp:
            root=Path(tmp)
            for visible,hd in ([(False,True)] if args.hd_only else [(False,False),(True,False)]):
                result=run_case(exe,root,visible,hd)
                report["results"][result["mode"]]=result
        report["status"]="passed"
    except Exception as exc:
        report["error"]=str(exc)
        report["traceback"]=traceback.format_exc()
    finally:
        (out/"highlight-summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print("HIGHLIGHT RESULT:",report["status"],flush=True)
    return int(report["status"]!="passed")


if __name__=="__main__":
    raise SystemExit(main())
