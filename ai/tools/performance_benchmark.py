"""Benchmark real CDDA agent transitions, PPO and resource use; export exact observations."""
import argparse
import hashlib
import heapq
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback
import zipfile

import numpy as np
from PIL import Image
import psutil

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"ai"))
from environment.agent_session import AgentSession
from environment.autonomy import StopRequested
from environment.safe_io import atomic_json


def stats(xs):
    if not xs:
        return None
    return dict(mean=float(np.mean(xs)),p50=float(np.percentile(xs,50)),
                p95=float(np.percentile(xs,95)),p99=float(np.percentile(xs,99)),max=float(max(xs)))


class ResourceSampler:
    def __init__(self):
        self.done=threading.Event()
        self.samples=[]
        self.thread=threading.Thread(target=self.sample,daemon=True)
        self.proc=psutil.Process()

    def sample(self):
        start=time.monotonic()
        while not self.done.is_set():
            try:
                own=self.proc.memory_info().rss
                children=0
                for p in self.proc.children(recursive=True):
                    try:
                        children+=p.memory_info().rss
                    except psutil.Error:
                        pass
                self.samples.append(dict(seconds=time.monotonic()-start,agent_rss=own,child_rss=children,
                    available_ram=psutil.virtual_memory().available))
            except psutil.Error:
                pass
            self.done.wait(.1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self,*_):
        self.done.set()
        self.thread.join()


def save_frames(path, heap, metadata):
    """10 changed before/after pairs at most; no overlaid labels or fabricated pixels."""
    from io import BytesIO
    manifest=[]
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for index,(_,_,info,before,after) in enumerate(sorted(heap,key=lambda e:e[1]),1):
            entry=dict(info)
            for name,frame in (("before",before),("after",after)):
                file=f"{index:02d}-{name}.png"
                out=BytesIO()
                Image.fromarray(frame.transpose(1,2,0)).save(out,format="PNG",compress_level=6)
                z.writestr(file,out.getvalue(),compress_type=zipfile.ZIP_STORED)
                entry[name]=file
                entry[name+"_rgb_sha256"]=hashlib.sha256(frame.transpose(1,2,0).tobytes()).hexdigest()
            manifest.append(entry)
        z.writestr("manifest.json",json.dumps(dict(metadata=metadata,pairs=manifest),ensure_ascii=False,indent=2,allow_nan=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--commit",required=True)
    p.add_argument("--binary-commit",required=True)
    p.add_argument("--transitions",type=int,default=160)
    p.add_argument("--slots",type=int,default=4)
    p.add_argument("--device",default="cpu")
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--seed",type=int,default=123)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--inference-only",action="store_true")
    p.add_argument("--frames",type=int,default=10,help="max changed frame pairs")
    p.add_argument('--stop-file',type=Path)
    p.add_argument('--progress-file',type=Path)
    p.add_argument('--base-port',type=int,default=15001)
    args=p.parse_args()
    if not 1<=args.slots<=16 or not 1<=args.transitions<=100000 or args.transitions%args.slots or not 1<=args.epochs<=8 or not 0<=args.frames<=20:
        p.error("Use positive limits and transitions divisible by slots")
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    root=Path(tempfile.mkdtemp(prefix="pf-",dir=os.environ.get("RUNNER_TEMP")))
    cfg=json.loads((ROOT/"ai/config/environment.json").read_text(encoding="utf-8"))
    cfg.update(executable=str(args.exe.resolve(strict=True)),instances_directory=str(root/"games"),base_port=args.base_port,
               instance_count=args.slots,seed_mode="sequence",seed=12345,
               keep_worlds=False,offscreen=True,fixed_layout=True,frame_source="ascii",
               restart_on_crash=False)
    for k in ("character_profile","reward_config"):
        cfg[k]=str((ROOT/cfg[k]).resolve())
    os.environ["CDDA_AI_TIMING"]="1"
    report=dict(commit=args.commit,binary_commit=args.binary_commit,device=args.device,
        torch=torch.__version__,slots=args.slots,target=args.transitions,epochs=args.epochs,
        seed=args.seed,game_seed=cfg["seed"],policy="model" if args.inference_only else "training",
        checkpoint=str(args.checkpoint) if args.checkpoint else None,status="failed")
    stages={k:[] for k in ("batch_ms","inference_ms","game_ms","capture_ms","client_ms","fifo_ms","engine_ms","ui_ms")}
    pairs=[]; changes=0; serial=0
    session=AgentSession()
    class StopFile:
        def is_set(self):
            return args.stop_file is not None and args.stop_file.exists()
    stop=StopFile()
    last_progress=0.
    def progress(event):
        nonlocal last_progress
        now=time.monotonic()
        if args.progress_file and (now-last_progress>=.3 or event['phase'] in ('model','worlds','ready','closing')):
            atomic_json(args.progress_file,dict(event,transitions=session.total_steps,target=args.transitions))
            last_progress=now
    # The matched baseline still accepts the original CLI and session API.
    controls=dict(progress=progress,stop_event=stop) if args.stop_file or args.progress_file else {}
    sampler=ResourceSampler()
    try:
        start=time.perf_counter()
        session.start(cfg,policy=report["policy"],device=args.device,seed=args.seed,
                      checkpoint=str(args.checkpoint) if args.checkpoint else None,
                      inference_options=dict(cache=True,deduplicate=True),
                      training_options=dict(horizon=args.transitions//args.slots,epochs=args.epochs,
                                            minibatch=16,microbatch=4,sequence_length=16),
                      replay_options=dict(enabled=False),evaluation_options=dict(interval=0),
                      checkpoint_directory=root/"checkpoints",
                      autonomy_options=dict(enabled=False,min_ram_mib=512),**controls)
        report["startup_seconds"]=time.perf_counter()-start
        if session.model.device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(session.model.device)
        started=time.perf_counter()
        capture_seconds=0.
        with sampler:
            while session.total_steps<args.transitions:
                if stop.is_set():raise StopRequested('Benchmark cancelled')
                before=[obs[-1] for obs in session.observations]
                t=time.perf_counter()
                rows=session.step()
                stages["batch_ms"].append((time.perf_counter()-t)*1000)
                stages["inference_ms"].append(session.inference_ms)
                stages["game_ms"].append(session.game_ms)
                t=time.perf_counter()
                for i,row in rows.items():
                    after,reward,terminated,truncated,info=row
                    for k,v in info.get("timing",{}).items():
                        if k in stages:
                            stages[k].append(float(v))
                    if info.get("synthetic_terminal"):
                        continue
                    rgb=after[-1]
                    difference=int(np.count_nonzero(np.any(rgb!=before[i],axis=0)))
                    if difference:
                        changes+=1
                        serial+=1
                        if args.frames and (len(pairs)<args.frames or difference>pairs[0][0]):
                            action=session.last_attempt[i]
                            item=(difference,serial,dict(slot=i,episode_id=info["episode_id"],step_id=info["step_id"],
                                  action=action["action"],action_name=action["action_name"],reward=float(reward),
                                  changed_pixels=difference,terminated=bool(terminated),truncated=bool(truncated)),
                                  before[i].copy(),rgb.copy())
                            if len(pairs)<args.frames:
                                heapq.heappush(pairs,item)
                            else:
                                heapq.heapreplace(pairs,item)
                capture_seconds+=time.perf_counter()-t
                progress(dict(phase='rollout'))
        if session.model.device.type=="cuda":
            torch.cuda.synchronize(session.model.device)
            report["peak_vram_bytes"]=torch.cuda.max_memory_allocated(session.model.device)
        elapsed=time.perf_counter()-started
        report.update(status="passed",transitions=session.total_steps,wall_seconds=elapsed,
                      archive_selection_seconds=capture_seconds,
                      transitions_per_second=session.total_steps/max(elapsed-capture_seconds,1e-6),
                      measured_wall_rate=session.total_steps/max(elapsed,1e-6),changed_frames=changes,
                      action_counts={session.actions[i]["name"]:n for i,n in session.action_counts.items()},
                      stage_ms={k:stats(v) for k,v in stages.items()},
                      training=None if session.trainer is None else session.trainer.status(),
                      memory_budget=getattr(session,"memory_budget",None),
                      peak_agent_rss=max((s["agent_rss"] for s in sampler.samples),default=None),
                      peak_child_rss=max((s["child_rss"] for s in sampler.samples),default=None))
        if not args.inference_only:
            if session.trainer.updates!=1 or session.trainer.trained_steps!=args.transitions:
                raise RuntimeError("Expected one complete PPO update")
    except StopRequested as exc:
        report.update(status='cancelled',error=str(exc),transitions=session.total_steps)
    except Exception as exc:
        report.update(status="failed",error=str(exc),traceback=traceback.format_exc(),last_attempt=session.last_attempt)
        raise
    finally:
        try:
            session.close()
        finally:
            (output/"summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
            (output/"resources.json").write_text(json.dumps(sampler.samples),encoding="utf-8")
            save_frames(output/"agent-frames.zip",pairs,report)
            print(json.dumps(report,ensure_ascii=False,default=str),flush=True)


if __name__=="__main__":
    main()
