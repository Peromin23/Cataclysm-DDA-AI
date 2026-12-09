"""First full real-CDDA PPO integration; fresh disposable model, never existing weights."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"ai"))
from environment.agent_session import AgentSession
from environment.checkpoint import CheckpointManager
from environment.ppo import PPOConfig


def check(ok,message):
    if not ok:
        raise AssertionError(message)


def digest(state):
    h=hashlib.sha256()
    for name,value in state.items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",default="cpu")
    p.add_argument("--cycles",type=int,default=4)
    p.add_argument("--memory-bank",action="store_true",help="Exercise the optional trainable bank")
    p.add_argument("--binary-commit",default="local")
    args=p.parse_args()
    if args.cycles<1:
        p.error("positive cycle count required")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if (out/"ci-summary.json").exists() or (out/"checkpoints").exists():
        p.error("use a new output directory")
    game_root=Path(tempfile.mkdtemp(prefix="ppo-",dir=os.environ.get("RUNNER_TEMP")))
    cfg=json.loads((ROOT/"ai/config/environment.json").read_text(encoding="utf-8"))
    cfg.update(executable=str(args.exe.resolve(strict=True)),instance_count=4,
               instances_directory=str(game_root),keep_worlds=False,offscreen=True,
               fixed_layout=True,frame_source="ascii",restart_on_crash=True,
               startup_timeout_sec=300,step_timeout_sec=120,socket_timeout_ms=5000)
    session=AgentSession()
    ppo=PPOConfig()
    report=dict(status="failed",binary_commit=args.binary_commit,device=args.device,
                binary_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),
                target_cycles=args.cycles,slots=4,horizon=ppo.horizon,updates=[],memory_bank=args.memory_bank,
                limitation="Fresh test weights; no evaluation until update 9; CPU run is not GPU validation.")
    start=time.monotonic()
    def write():
        report["elapsed_seconds"]=time.monotonic()-start
        (out/"ci-summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str,allow_nan=False),encoding="utf-8")
    try:
        session.start(cfg,policy="training",device=args.device,seed=123,
                      inference_options=dict(cache=True,deduplicate=True,max_frames=4,
                                             model_options=dict(memory_enabled=args.memory_bank)),
                      checkpoint_directory=out/"checkpoints",checkpoint_interval=1,
                      checkpoint_keep=max(5,args.cycles+1),
                      autonomy_options=dict(enabled=True,retries=3),
                      evaluation_options=dict(interval=0))
        initial=digest(session.model.model.state_dict())
        report["initial_weights_sha256"]=initial
        previous=initial
        last_update=0
        check(len(session.records)==4 and session.ready,"Four games not ready")
        write()
        batches=0
        # Bound failed rollouts and recovery loops in addition to workflow timeout.
        max_batches=args.cycles*ppo.horizon*3
        while session.trainer.updates<args.cycles:
            check(batches<max_batches,"Batch budget exhausted")
            session.supervised_step()
            batches+=1
            if session.trainer.updates!=last_update:
                update=session.trainer.updates
                check(update==last_update+1,"PPO rollback or skipped cycle")
                current=digest(session.model.model.state_dict())
                check(current!=previous,"Weights unchanged after PPO")
                status=session.trainer.status()
                check(status["trained_steps"]==update*4*ppo.horizon,"Wrong trained transition count")
                minimum=ppo.epochs*(4*ppo.horizon//ppo.minibatch)
                check(status["optimizer_steps"]>=minimum if args.memory_bank else status["optimizer_steps"]==minimum,
                      "Wrong optimizer step count")
                check(all(math.isfinite(float(status[k])) for k in ("actor_loss","value_loss","entropy","approx_kl","clip_fraction")),"Nonfinite PPO metrics")
                check(not session.trainer.buffer.rows,"Rollout was not cleared")
                saved=Path(session.checkpoints.last_path)
                payload=CheckpointManager.read(saved,session.model.torch)
                check(payload["updates"]==update and payload["trained_steps"]==status["trained_steps"],"Checkpoint counters mismatch")
                check(digest(payload["model"])==current,"Checkpoint weights mismatch")
                check(bool(payload["optimizer"]["state"]),"Empty optimizer checkpoint")
                report["updates"].append(dict(status,weights_sha256=current,checkpoint=str(saved.relative_to(out))))
                previous=current
                last_update=update
                print(f"PPO UPDATE {update}/{args.cycles}: {status}; weights={current}",flush=True)
                write()
            if batches%25==0 or session.trainer.updates==args.cycles:
                snap=session.snapshot()
                report.update(batches=batches,total_steps=session.total_steps,
                              rows=snap["rows"],training=snap["training"],statistics=snap["statistics"])
                print(f"BATCH {batches}: steps={session.total_steps}, updates={session.trainer.updates}, rollout={len(session.trainer.buffer.rows)}, RSS={snap['agent_rss_mib']} MiB",flush=True)
                write()
        check(last_update==args.cycles,"Incomplete training")
        final=session.checkpoints.last_path
        # Round-trip actual final model and Adam state; games remain at their boundary.
        session.rollback(final)
        check(digest(session.model.model.state_dict())==previous,"Restored model differs")
        check(session.trainer.updates==args.cycles,"Restore update count differs")
        check(bool(session.trainer.optimizer.state),"Restored optimizer empty")
        report.update(final_weights_sha256=previous,restore_verified=True,
                      final_checkpoint=str(Path(final).relative_to(out)),total_steps=session.total_steps)
        owned=[s.process for s in session.manager.slots]
        session.close()
        check(all(p.poll() is not None for p in owned),"Owned games not stopped")
        report["status"]="passed"
    except Exception as exc:
        report.update(error=str(exc),traceback=traceback.format_exc(),last_attempt=session.last_attempt)
        print(report["traceback"],flush=True)
    finally:
        try:
            session.close()
        except Exception as exc:
            report.update(status="failed",cleanup_error=str(exc))
        for log in game_root.rglob("*"):
            if log.is_file() and log.name in ("process.log","debug.log","crash.log","episodes.jsonl","ai-startup.log","ai-input.log"):
                target=out/"game-logs"/log.relative_to(game_root)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(log,target)
        write()
    print("TRAINING RESULT:",report["status"],flush=True)
    return int(report["status"]!="passed")


if __name__=="__main__":
    raise SystemExit(main())
