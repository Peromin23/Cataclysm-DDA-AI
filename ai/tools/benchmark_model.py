"""Synthetic model-only comparison; no game launch or weight updates."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.model_adapter import ModelAdapter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="auto")
    p.add_argument("--instances",type=int,default=2)
    p.add_argument("--steps",type=int,default=20)
    p.add_argument("--microbatch",type=int,default=4)
    p.add_argument("--checkpoint")
    p.add_argument("--memory-bank",action="store_true")
    p.add_argument("--memory-slots",type=int,default=512)
    p.add_argument("--memory-dimension",type=int,default=256)
    p.add_argument("--memory-read-heads",type=int,default=1)
    args = p.parse_args()
    if min(args.instances,args.steps,args.microbatch)<1:
        p.error("positive counts required")
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else torch.device(args.device)
    profiles = [("baseline",{}),("cache",dict(cache=True)),("cache_dedup",dict(cache=True,deduplicate=True)),
                ("microbatch",dict(cache=True,deduplicate=True,max_frames=args.microbatch))]
    if device.type=="cuda":
        profiles.append(("amp_fp16",dict(cache=True,deduplicate=True,max_frames=args.microbatch,precision="fp16")))
    for name,options in profiles:
        model = ModelAdapter("cdda_agent:create_model",136,str(device),args.checkpoint,123,
                             model_options=dict(memory_enabled=args.memory_bank,memory_slots=args.memory_slots,
                                                memory_dimension=args.memory_dimension,memory_read_heads=args.memory_read_heads),**options)
        rng = np.random.default_rng(42)
        pixels = np.zeros((args.instances,10,3,480,640),np.uint8)
        infos = [dict(instance_id=str(i),generation_id="g",episode_id=1,capture_profile_id="synthetic",step_id=0) for i in range(args.instances)]
        model.predict(pixels,infos)
        if device.type=="cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        count = model.encoded_frames
        start = time.perf_counter()
        for step in range(1,args.steps+1):
            pixels[:,:-1] = pixels[:,1:].copy()
            if step%3:
                pixels[:,-1] = rng.integers(0,256,pixels[:,-1].shape,dtype=np.uint8)
            for info in infos:
                info["step_id"] = step
            model.predict(pixels,infos)
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter()-start
        print(json.dumps(dict(profile=name,device=str(device),instances=args.instances,memory_bank=args.memory_bank,
            actions_per_second=args.instances*args.steps/elapsed,encoded_frames=model.encoded_frames-count,
            peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1048576 if device.type=="cuda" else None,
            peak_reserved_mib=torch.cuda.max_memory_reserved(device)/1048576 if device.type=="cuda" else None)),flush=True)
        del model
        if device.type=="cuda":
            torch.cuda.empty_cache()


if __name__=="__main__":
    main()
