"""Persistent sequential experiments. Each job starts fresh; no concurrent games."""
from copy import deepcopy
import json
from pathlib import Path
import time
import uuid
from .demonstrations import atomic_json
from .autonomy import StopRequested

class ExperimentQueue:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.path=self.root/"queue.json"
        self.jobs=json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else []
        # Interrupted runs are never silently retried as if they were fresh.
        for j in self.jobs:
            if j["status"]=="running":
                j["status"]="interrupted"
        self.save()

    def save(self):
        self.root.mkdir(parents=True,exist_ok=True)
        atomic_json(self.path,self.jobs)

    def add(self,name,settings,updates,eval_steps=256,eval_seed=987654):
        if type(updates) is not int or updates<1 or type(eval_steps) is not int or eval_steps<1:
            raise ValueError("Positive update/evaluation budget required")
        if type(eval_seed) is not int or not 0<=eval_seed<2**32:
            raise ValueError("Invalid evaluation seed")
        job=dict(id=uuid.uuid4().hex,name=str(name)[:200],settings=deepcopy(settings),
                 updates=updates,eval_steps=eval_steps,eval_seed=eval_seed,status="queued",created=time.time())
        self.jobs.append(job)
        self.save()
        return job

    def remove(self,ids):
        ids=set(ids)
        if any(j["id"] in ids and j["status"]=="running" for j in self.jobs):
            raise ValueError("Running job")
        self.jobs=[j for j in self.jobs if j["id"] not in ids]
        self.save()

    def protected(self):
        return [j["settings"].get("checkpoint") for j in self.jobs if j["status"] in ("queued","running")]

    def run(self,cancel,progress=None,session_factory=None):
        from .agent_session import AgentSession
        from .evaluation import EvaluationConfig,summarize
        session_factory=session_factory or AgentSession
        for job in self.jobs:
            if job["status"]!="queued" or cancel.is_set():
                continue
            job["status"]="running"
            self.save()
            s=session_factory()
            e=None
            try:
                opts=deepcopy(job["settings"])
                cfg=opts.pop("config")
                directory=self.root/job["id"]
                cfg.update(instances_directory=str(directory/"instances"),keep_worlds=False)
                # Same update budget across variants with equal slots/horizon.
                auto=dict(opts.pop("autonomy_options",{}))
                auto.update(max_steps=0,max_updates=0,max_hours=0)
                opts.update(policy="training",checkpoint_directory=str(directory/"checkpoints"),
                            autonomy_options=auto,evaluation_options=dict(interval=0))
                s.start(cfg,**opts)
                target_steps=job["updates"]*len(s.records)*s.trainer.config.horizon
                job["target_steps"]=target_steps
                while s.trainer.updates<job["updates"] and s.total_steps<target_steps:
                    if cancel.is_set():
                        raise InterruptedError("Cancelled")
                    s.supervised_step()
                    if progress:
                        progress(dict(id=job["id"],name=job["name"],phase="training",updates=s.trainer.updates,
                                      target=job["updates"],steps=s.total_steps))
                job["trained_steps"]=s.trainer.trained_steps
                job["actual_updates"]=s.trainer.updates
                job["steps"]=s.total_steps
                job["weights"]=s.export_weights(directory/"final.pt")
                # Evaluate independently from training on fixed seed and budget.
                state={k:v.detach().cpu().clone() for k,v in s.model.model.state_dict().items()}
                s.stop()
                if cancel.is_set():
                    raise InterruptedError("Cancelled")
                ec=EvaluationConfig(interval=0,slots=1,steps=job["eval_steps"],seed=job["eval_seed"])
                ecfg=dict(cfg,instances_directory=str(directory/"evaluation"),instance_count=1,
                          seed_mode="fixed",seed=ec.seed,keep_worlds=False)
                e=session_factory()
                e.start(ecfg,policy="model",device=opts.get("device","auto"),seed=ec.seed,
                        inference_options=opts.get("inference_options"),deterministic_actions=True)
                e.model.model.load_state_dict(state,strict=True)
                e.model.clear_cache()
                for i in range(ec.steps):
                    if cancel.is_set():
                        raise InterruptedError("Cancelled")
                    e.step()
                    if progress:
                        progress(dict(id=job["id"],name=job["name"],phase="evaluation",updates=i+1,target=ec.steps,steps=e.total_steps))
                job["evaluation"]=summarize(e,job["updates"],ec)
                job["status"]="completed" if job["actual_updates"]==job["updates"] else "budget_exhausted"
            except InterruptedError:
                job["status"]="cancelled"
            except Exception as exc:
                job["status"]="failed"
                job["error"]=str(exc)
            finally:
                for session in (e,s):
                    if session is not None:
                        try:
                            session.close()
                        except Exception as exc:
                            job["cleanup_error"]=str(exc)
                job["ended"]=time.time()
                self.save()
                if progress:
                    progress(dict(id=job["id"],name=job["name"],phase=job["status"],updates=0,target=1,steps=job.get("steps",0)))
            if cancel.is_set():
                break
        return deepcopy(self.jobs)
