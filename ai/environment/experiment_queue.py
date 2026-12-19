"""Persistent sequential experiments. Each job starts fresh; no concurrent games."""
from copy import deepcopy
import json
import re
from pathlib import Path
import time
import uuid
from .demonstrations import atomic_json
from .autonomy import StopRequested
from .safe_io import read_json,require_plain

class ExperimentQueue:
    def __init__(self,root):
        self.root=Path(root).absolute()
        self.path=self.root/"queue.json"
        self.jobs=[]
        self.error=""
        try:
            if self.path.exists() or self.path.is_symlink():
                self.jobs=read_json(self.path,limit=16*1024**2)
                if not isinstance(self.jobs,list) or len(self.jobs)>10000:
                    raise ValueError("Invalid experiment queue")
                ids=set()
                for j in self.jobs:
                    self.validate(j)
                    if j["id"] in ids:raise ValueError("Duplicate experiment ID")
                    ids.add(j["id"])
                changed=False
                for j in self.jobs:
                    if j["status"]=="running":
                        j["status"]="interrupted";changed=True
                if changed:self.save()
        except (OSError,ValueError,TypeError,KeyError,AttributeError) as exc:
            self.jobs=[]
            self.error="Queue is read-only; original file preserved: "+str(exc)

    @staticmethod
    def validate(j):
        if not isinstance(j,dict) or not re.fullmatch(r"[a-f0-9]{32}",j.get("id","")):
            raise ValueError("Invalid experiment ID")
        if j["status"] not in ("queued","running","interrupted","completed","cancelled","failed","budget_exhausted"):
            raise ValueError("Invalid experiment status")
        if not isinstance(j["name"],str) or len(j["name"])>200:
            raise ValueError("Invalid experiment name")
        for key in ("updates","eval_steps"):
            if type(j[key]) is not int or not 1<=j[key]<=10**9:
                raise ValueError("Invalid experiment budget")
        if type(j["eval_seed"]) is not int or not 0<=j["eval_seed"]<2**32:
            raise ValueError("Invalid evaluation seed")
        settings=j["settings"]
        allowed={"config","device","checkpoint","seed","inference_options","training_options",
                 "history_path","demonstration_paths","checkpoint_keep","checkpoint_interval","autonomy_options","replay_options"}
        if not isinstance(settings,dict) or set(settings)-allowed or not isinstance(settings.get("config"),dict):
            raise ValueError("Unexpected experiment settings (external factories/resume are not supported)")
        if "frozen_configs" in j:
            frozen=j["frozen_configs"]
            if not isinstance(frozen,dict) or set(frozen)-{"reward_config","character_profile"} or not all(isinstance(v,dict) for v in frozen.values()):
                raise ValueError("Invalid frozen configuration")

    def writable(self):
        if self.error:raise RuntimeError(self.error)

    def save(self):
        self.writable()
        self.root.mkdir(parents=True,exist_ok=True)
        require_plain(self.root)
        atomic_json(self.path,self.jobs)

    def add(self,name,settings,updates,eval_steps=256,eval_seed=987654):
        if type(updates) is not int or updates<1 or type(eval_steps) is not int or eval_steps<1:
            raise ValueError("Positive update/evaluation budget required")
        if type(eval_seed) is not int or not 0<=eval_seed<2**32:
            raise ValueError("Invalid evaluation seed")
        job=dict(id=uuid.uuid4().hex,name=str(name)[:200],settings=deepcopy(settings),
                 updates=updates,eval_steps=eval_steps,eval_seed=eval_seed,status="queued",created=time.time())
        self.writable()
        self.validate(job)
        job["frozen_configs"]={k:read_json(settings["config"][k]) for k in ("reward_config","character_profile")
                               if k in settings["config"]}
        self.validate(job)
        self.jobs.append(job)
        try:self.save()
        except BaseException:
            self.jobs.pop();raise
        return job

    def remove(self,ids):
        ids=set(ids)
        if any(j["id"] in ids and j["status"]=="running" for j in self.jobs):
            raise ValueError("Running job")
        self.writable()
        old=self.jobs
        self.jobs=[j for j in self.jobs if j["id"] not in ids]
        try:self.save()
        except BaseException:
            self.jobs=old;raise

    def protected_demos(self):
        self.writable()
        return [p for j in self.jobs if j['status'] in ('queued','running') for p in j['settings'].get('demonstration_paths',[])]

    def protected(self):
        return [j["settings"].get("checkpoint") for j in self.jobs if j["status"] in ("queued","running")]

    def run(self,cancel,progress=None,session_factory=None):
        from .agent_session import AgentSession
        from .evaluation import EvaluationConfig,summarize
        self.writable()
        session_factory=session_factory or AgentSession
        for job in self.jobs:
            if job["status"]!="queued" or cancel.is_set():
                continue
            self.validate(job)
            job["status"]="running"
            self.save()
            s=e=None
            try:
                s=session_factory()
                opts=deepcopy(job["settings"])
                cfg=opts.pop("config")
                directory=self.root/job["id"]
                require_plain(self.root)
                directory.mkdir(exist_ok=False)
                for key,value in job.get("frozen_configs",{}).items():
                    target=directory/(key+".json")
                    atomic_json(target,value)
                    cfg[key]=str(target)
                if opts.get("history_path"):
                    opts["history_path"]=str(self.root.parent/"training-history.sqlite3")
                cfg.update(instances_directory=str(directory/"instances"),keep_worlds=False)
                # Same update budget across variants with equal slots/horizon.
                auto=dict(opts.pop("autonomy_options",{}))
                auto.update(max_steps=0,max_updates=0,max_hours=0)
                opts.update(policy="training",checkpoint_directory=str(directory/"checkpoints"),
                            autonomy_options=auto,evaluation_options=dict(interval=0))
                s.start(cfg, stop_event=cancel, **opts)
                target_steps=job["updates"]*len(s.records)*s.trainer.config.horizon
                job["target_steps"]=target_steps
                idle=0
                next_sample=time.monotonic()+5
                while s.trainer.updates<job["updates"] and s.total_steps<target_steps:
                    if cancel.is_set():
                        raise InterruptedError("Cancelled")
                    old=(s.total_steps,s.trainer.updates)
                    s.supervised_step()
                    idle=idle+1 if old==(s.total_steps,s.trainer.updates) else 0
                    if idle>=32:raise StopRequested("Experiment stalled: no training progress")
                    if time.monotonic()>=next_sample and hasattr(s,"snapshot"):
                        s.snapshot()
                        next_sample=time.monotonic()+5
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
                ecfg=dict(cfg,practice={},instances_directory=str(directory/"evaluation"),instance_count=1,
                          seed_mode="fixed",seed=ec.seed,keep_worlds=False)
                e=session_factory()
                e.start(ecfg,stop_event=cancel,policy="model",device=opts.get("device","auto"),seed=ec.seed,
                        inference_options=opts.get("inference_options"),deterministic_actions=True)
                e.model.model.load_state_dict(state,strict=True)
                e.model.clear_cache()
                for i in range(ec.steps):
                    if cancel.is_set():
                        raise InterruptedError("Cancelled")
                    e.step()
                    if progress:
                        progress(dict(id=job["id"],name=job["name"],phase="evaluation",updates=i+1,target=ec.steps,steps=e.total_steps))
                job["evaluation"]=summarize(e,job["actual_updates"],ec)
                job["status"]="completed" if job["actual_updates"]==job["updates"] else "budget_exhausted"
            except (InterruptedError,StopRequested) as exc:
                job["status"]="cancelled" if cancel.is_set() or isinstance(exc,InterruptedError) else "failed"
                job["error"]=str(exc)
                if s is not None and getattr(s,"manager",None) is not None:
                    try:
                        s.stop()
                    except Exception as err:
                        job["checkpoint_error"]=str(err)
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
            if cancel.is_set() or job.get("cleanup_error"):
                break
        return deepcopy(self.jobs)
