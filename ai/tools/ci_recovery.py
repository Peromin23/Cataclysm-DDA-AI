"""Short destructive tests only on fresh CI-owned games and disposable weights."""
import argparse
import json
import hashlib
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"ai"))
from environment.agent_session import AgentSession
from environment.autonomy import StopRequested
from environment.checkpoint import CheckpointManager
from ci_training import digest, check


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--binary-commit",required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    check(not (out/"checkpoints").exists(),"Use a fresh output directory")
    config=json.loads((ROOT/"ai/config/environment.json").read_text(encoding="utf-8"))
    config.update(executable=str(args.exe.resolve(strict=True)),instance_count=2,
                  instances_directory=str(out/"games"),keep_worlds=False,offscreen=True,
                  fixed_layout=True,frame_source="ascii",restart_on_crash=True)
    s=AgentSession()
    report=dict(status="failed",binary_commit=args.binary_commit,
                binary_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),checks=[])
    def mark(name):
        report["checks"].append(name)
        print("PASS:",name,flush=True)
    def weights():
        return digest(s.model.model.state_dict())
    def advance(target):
        for _ in range(24):
            if s.trainer.updates==target:
                return
            s.supervised_step()
        raise AssertionError("Training did not resume")
    opts=dict(policy="training",device="cpu",inference_options=dict(cache=True,deduplicate=True,max_frames=4),
              training_options=dict(horizon=2,epochs=1,minibatch=4,microbatch=1),
              checkpoint_directory=out/"checkpoints",evaluation_options=dict(interval=0),
              replay_options=dict(enabled=False))
    try:
        s.start(config,**opts)
        advance(1)
        stable=weights()
        saved=s.checkpoints.last_path
        mark("real_baseline_update")
        old=s.infos[0]["generation_id"]
        peer=s.infos[1]["generation_id"]
        p=s.manager.slots[0].process
        p.kill()
        p.wait(timeout=10)
        s.supervised_step()
        check(s.infos[0]["generation_id"]!=old,"Crashed slot not replaced")
        check(s.infos[1]["generation_id"]==peer,"Healthy peer replaced")
        check(s.records[0]["crashes"]==1,"Missing crash counter")
        row=s.last_transitions[0]
        check(row[2] and row[1]==s.crash_penalty and row[-1]["synthetic_terminal"],"Crash reward missing")
        mark("actual_process_kill_terminal_and_peer_continuation")
        advance(2)
        stable=weights()
        saved=s.checkpoints.last_path

        # Fault before an unacknowledged step: never repeat an unknown action.
        env=s.manager.vector_env
        old=[x["generation_id"] for x in s.infos]
        before=s.total_steps
        before_updates=s.trainer.updates
        # The production session uses step_rows, not the legacy stacked API.
        with patch.object(env,"step_rows",side_effect=TimeoutError("injected transport timeout")) as injected:
            s.supervised_step()
            check(injected.call_count==1,"Unknown step not injected exactly once")
        check(s.ready and all(x["generation_id"]!=g for x,g in zip(s.infos,old)),"Unknown transport recovery failed")
        check(all(x["step_id"]==0 and x["input_source"]=="initial" for x in s.infos),"Recovery did not return initial frames")
        check(s.total_steps==before and not s.last_transitions,"Unknown action counted as transition")
        check(s.trainer.updates==before_updates and weights()==stable,"Unknown action modified policy")
        check(not s.trainer.buffer.rows,"Unknown rollout retained")
        mark("injected_transport_timeout_new_generations")
        # Fail after partial model modification. Rollback must restore Adam too.
        old_trainer=s.trainer
        def fail_update(*, progress=None, cancel=None):
            with s.model.torch.no_grad():
                next(s.model.model.parameters()).fill_(float("nan"))
            old_trainer.failed=True
            raise ValueError("injected nonfinite optimizer update")
        with patch.object(old_trainer,"update",side_effect=fail_update) as injected_update:
            for _ in range(6):
                s.supervised_step()
                if s.trainer is not old_trainer:
                    break
        check(injected_update.call_count==1,"Partial optimizer fault was not actually injected")
        check(s.trainer is not old_trainer and s.trainer.updates==2 and weights()==stable,"Rollback failed")
        check(bool(s.trainer.optimizer.state),"Adam was not restored")
        check(not s.trainer.buffer.rows,"Failed rollout retained")
        mark("injected_nan_after_partial_update_rollback")
        advance(3)
        stable=weights()

        # The next action is not issued until checkpoint writing recovers.
        steps=s.total_steps
        s.checkpoint_error="injected write failure"
        with patch.object(s.checkpoints,"save",side_effect=OSError("injected disk write error")):
            s.supervised_step()
        check(s.total_steps==steps and weights()==stable,"Advanced during write failure")
        s.supervised_step()
        check(not s.checkpoint_error and s.total_steps==steps,"Checkpoint retry failed")
        mark("injected_checkpoint_io_retry")
        # Verify the separate evaluator, including unchanged training worlds/weights.
        from environment.evaluation import EvaluationConfig
        s.eval_config=EvaluationConfig(interval=1,slots=1,steps=3)
        old=[(x["generation_id"],x["episode_id"],x["step_id"]) for x in s.infos]
        before=s.total_steps
        for _ in range(8):
            s.supervised_step()
            if s.last_evaluated==3:
                break
        check(s.best_eval is not None and Path(s.best_eval["checkpoint"]).is_file(),"Best checkpoint missing")
        check(s.evaluation is None and s.total_steps==before and weights()==stable,"Evaluation affected training")
        check(old==[(x["generation_id"],x["episode_id"],x["step_id"]) for x in s.infos],"Evaluation moved training worlds")
        mark("real_separate_evaluation_and_best_model")
        # Fresh one-slot run with different PPO config preserves optimizer and totals.
        resume=s.checkpoints.last_path
        total=s.total_steps
        s.close()
        config["instance_count"]=1
        opts["training_options"]=dict(horizon=3,epochs=1,minibatch=3,microbatch=1,learning_rate=.0001)
        s.start(config,resume=resume,**opts)
        check(s.trainer.updates==3 and weights()==stable and s.total_steps==total,"Portable resume failed")
        check(s.trainer.optimizer.param_groups[0]["lr"]==.0001,"New LR ignored")
        check(bool(s.archived_slot_totals),"Previous slot statistics lost")
        exported=s.export_weights(out/"weights.pt")
        check(digest(s.model.torch.load(exported,weights_only=True))==stable,"Export mismatch")
        mark("portable_resume_slots_lr_and_weights_export")
        advance(4)
        # Simulated low RAM uses the actual resource guard; no real memory exhaustion.
        from types import SimpleNamespace
        with patch("psutil.virtual_memory",return_value=SimpleNamespace(available=0)):
            try:
                s.autonomy.guard(s,force=True)
            except StopRequested:
                mark("simulated_low_ram_safe_stop")
            else:
                raise AssertionError("Low RAM guard failed")
        # A persistent save failure must eventually exhaust the retry budget.
        s.checkpoint_error="injected persistent I/O failure"
        with patch.object(s.checkpoints,"save",side_effect=OSError("persistent I/O error")):
            for _ in range(s.autonomy.config.retries+2):
                try:
                    s.supervised_step()
                except StopRequested:
                    mark("persistent_io_failure_bounded_stop")
                    break
            else:
                raise AssertionError("Recovery loop unbounded")
        s.stop()
        report["status"]="passed"
    except Exception as exc:
        report.update(error=str(exc),traceback=traceback.format_exc(),events=list(s.events))
        print(report["traceback"],flush=True)
    finally:
        s.close()
        (out/"recovery-summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print("RECOVERY RESULT:",report["status"],flush=True)
    return int(report["status"]!="passed")


if __name__=="__main__":
    raise SystemExit(main())
