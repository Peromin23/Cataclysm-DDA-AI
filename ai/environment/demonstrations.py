"""Lossless human decision recordings. One directory per contiguous segment.

Metadata is the commit index; a chunk is visible only after its file is atomically
renamed and the metadata is replaced. No pickle, no screen/OS keyboard recording.
"""
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid
import zipfile

import numpy as np
from .env import load_manifest
from .frame_buffer import SHAPE,retain_frame,FRAME_SHAPES
from .frame_archive import write_delta_npz,decode_delta_frames
from .safe_io import atomic_json,read_json,require_plain,load_npz

LEGACY_FORMAT="cdda-human-demo-v1"
FORMAT="cdda-human-demo-v2"
FRAME_SHAPE=SHAPE[1:]
IDENTITY=("instance_id","generation_id","episode_id","capture_profile_id")
MAX_CHUNK=256


def identity(info):
    return {k:str(info[k]) for k in IDENTITY}


class DemoWriter:
    def __init__(self,root,info,frame,metadata=None,chunk_size=128,min_free_bytes=2*1024**3):
        if type(chunk_size) is not int or not 1<=chunk_size<=MAX_CHUNK:
            raise ValueError("Invalid demonstration chunk size")
        self.root=Path(root).expanduser().absolute()
        self.root.mkdir(parents=True,exist_ok=True)
        require_plain(self.root)
        if not isinstance(frame,np.ndarray) or frame.shape not in FRAME_SHAPES or frame.dtype!=np.uint8:
            raise ValueError('Invalid demonstration RGB frame')
        self.frame_shape=tuple(frame.shape)
        self.chunk_size=min(chunk_size,max(1,64*1024**2//frame.nbytes-1))
        self.min_free_bytes=min_free_bytes
        self._check_frame(frame)
        self._space(frame.nbytes*(self.chunk_size+1))
        self.path=self.root/(time.strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex)
        self.path.mkdir()
        actions,version,digest=load_manifest()
        self.meta=dict(format=FORMAT,source="human",created=time.time(),
                       identity=identity(info),seed=info.get("seed"),manifest_version=version,
                       manifest_hash=digest,action_count=len(actions),frame_shape=list(self.frame_shape),
                       chunk_size=self.chunk_size,start_step=int(info["step_id"]),steps=0,chunks=[],
                       end_reason=None,settings=metadata or {})
        self.frames=[retain_frame(frame)]
        self.rows=[]
        self.next_step=int(info["step_id"])
        self.closed=False
        self.terminal=False
        atomic_json(self.path/"metadata.json",self.meta)

    def _space(self,required):
        if shutil.disk_usage(self.root).free < self.min_free_bytes+required:
            raise OSError("Not enough free disk space for demonstration (reserved 2 GiB)")

    def _check_frame(self,frame):
        if not isinstance(frame,np.ndarray) or frame.shape not in FRAME_SHAPES or frame.shape!=self.frame_shape or frame.dtype!=np.uint8:
            raise ValueError("Invalid demonstration RGB frame")

    def append(self,before,prev,action,row):
        if self.closed or self.terminal:
            raise RuntimeError("Demonstration segment is closed")
        obs,reward,terminated,truncated,info=row
        self._check_frame(before)
        self._check_frame(obs[-1])
        if (identity(prev)!=self.meta["identity"] or identity(info)!=self.meta["identity"] or
                prev["step_id"]!=self.next_step or info["step_id"]!=self.next_step+1 or
                not np.array_equal(before,self.frames[-1]) or info.get("synthetic_terminal") or
                info.get("input_source")!="ai" or (terminated and truncated)):
            raise ValueError("Noncontiguous or unconfirmed human transition")
        elapsed=float(info.get("game_elapsed_seconds",0))
        action=int(action)
        if not 0<=action<self.meta["action_count"] or not math.isfinite(float(reward)) or not math.isfinite(elapsed) or elapsed<0:
            raise ValueError("Invalid demonstration action/reward/time")
        self.rows.append((action,float(reward),elapsed,bool(terminated),bool(truncated),
                          json.dumps(info.get("reward_breakdown",{}),allow_nan=False),
                          str(info.get("reason") or "")))
        self.frames.append(retain_frame(obs[-1]))
        self.next_step+=1
        self.terminal=bool(terminated or truncated)
        if len(self.rows)>=self.chunk_size or self.terminal:
            self.flush()

    @property
    def steps(self):
        return self.meta["steps"]+len(self.rows)

    def flush(self):
        if not self.rows:
            return
        n=len(self.rows)
        self._space(sum(f.nbytes for f in self.frames))
        name=f"chunk-{len(self.meta['chunks']):08d}.npz"
        target=self.path/name
        tmp=target.with_suffix(".npz.tmp")
        action,reward,elapsed,terminated,truncated,breakdown,reason=zip(*self.rows)
        try:
            with tmp.open("wb") as stream:
                write_delta_npz(stream,self.frames,actions=np.asarray(action,np.int64),
                    rewards=np.asarray(reward,np.float64),elapsed=np.asarray(elapsed,np.float64),
                    terminated=np.asarray(terminated,np.bool_),truncated=np.asarray(truncated,np.bool_),
                    steps=np.arange(self.next_step-n,self.next_step,dtype=np.int64),
                    breakdown=np.asarray(breakdown,dtype=np.str_),reason=np.asarray(reason,dtype=np.str_))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp,target)
            meta=dict(self.meta,steps=self.meta["steps"]+n,
                      chunks=self.meta["chunks"]+[dict(file=name,count=n)])
            atomic_json(self.path/"metadata.json",meta)
            self.meta=meta
            self.rows.clear()
            self.frames=[self.frames[-1]]
        finally:
            tmp.unlink(missing_ok=True)

    def close(self,reason="stopped"):
        if self.closed:
            return
        try:
            self.flush()
            meta=dict(self.meta,end_reason=str(reason),ended=time.time())
            atomic_json(self.path/"metadata.json",meta)
            self.meta=meta
        finally:
            self.closed=True


def read_meta(path):
    path=require_plain(path)
    meta=read_json(path/"metadata.json")
    if not isinstance(meta,dict):
        raise ValueError("Invalid demonstration metadata")
    actions,version,digest=load_manifest()
    if (meta.get("format") not in (FORMAT,LEGACY_FORMAT) or meta.get("source")!="human" or meta.get("manifest_hash")!=digest or
            meta.get("manifest_version")!=version or meta.get("action_count")!=len(actions) or
            not any(meta.get("frame_shape")==list(s) for s in FRAME_SHAPES)):
        raise ValueError(f"Incompatible demonstration: {path}")
    if (not isinstance(meta["identity"],dict) or set(meta["identity"])!=set(IDENTITY) or
            any(not isinstance(v,str) or not v or len(v)>256 for v in meta["identity"].values()) or
            type(meta["start_step"]) is not int or not 0<=meta["start_step"]<2**63 or
            type(meta["chunk_size"]) is not int or not 1<=meta["chunk_size"]<=MAX_CHUNK or
            type(meta["steps"]) is not int or not 0<=meta["steps"]<2**63-meta["start_step"] or
            not isinstance(meta["chunks"],list) or not isinstance(meta.get("settings",{}),dict) or
            type(meta.get("created")) not in (int,float) or not 0<=meta["created"]<=253402300799 or
            (meta.get("end_reason") is not None and not isinstance(meta["end_reason"],str)) or
            (meta.get("seed") is not None and type(meta["seed"]) is not int)):

        raise ValueError("Invalid demonstration metadata")
    total=0
    for i,chunk in enumerate(meta["chunks"]):
        if (not isinstance(chunk,dict) or chunk["file"]!=f"chunk-{i:08d}.npz" or type(chunk["count"]) is not int or
                not 1<=chunk["count"]<=meta["chunk_size"] or not (path/chunk["file"]).is_file()):
            raise ValueError("Invalid demonstration chunk index")
        require_plain(path/chunk["file"])
        total+=chunk["count"]
    if total!=meta["steps"]:
        raise ValueError("Demonstration count mismatch")
    return meta


def list_demos(root):
    root=Path(root)
    if not root.is_dir():
        return []
    result=[]
    for path in sorted(root.iterdir(),reverse=True):
        if not path.is_dir() or not (path/"metadata.json").is_file():
            continue
        try:
            m=read_meta(path)
            if m["steps"]:
                result.append(dict(m,path=str(path.resolve())))
        except (OSError,ValueError,TypeError,KeyError):
            # Invalid directories stay on disk; explicit selection reports error.
            continue
    return result


def iter_chunks(path,meta=None):
    path=require_plain(path)
    meta=read_meta(path) if meta is None else meta
    frame_shape=tuple(meta["frame_shape"])
    next_step=meta["start_step"]
    previous=None
    ended=False
    for chunk in meta["chunks"]:
        n=chunk["count"]
        target=path/chunk["file"]
        if ended:
            raise ValueError("Data after terminal")
        def exact(shape,dtype):
            return lambda s,d:s==shape and d==np.dtype(dtype)
        def text(s,d):
            return s==(n,) and d.kind=="U" and d.itemsize<=32768
        rules=dict(frames=exact((n+1,)+frame_shape,np.uint8),
                   actions=exact((n,),np.int64),steps=exact((n,),np.int64),
                   rewards=exact((n,),np.float64),elapsed=exact((n,),np.float64),
                   terminated=exact((n,),np.bool_),truncated=exact((n,),np.bool_),
                   breakdown=text,reason=text)
        d=load_npz(target,rules,(n+1)*math.prod(frame_shape)+n*65536+65536)
        required=set(rules)
        frames=d["frames"]
        if meta["format"]==FORMAT:
            decode_delta_frames(frames)
        if frames.shape!=(n+1,)+frame_shape or frames.dtype!=np.uint8:
            raise ValueError("Invalid recorded frames")
        if any(d[k].shape!=(n,) for k in required-{"frames"}):
            raise ValueError("Invalid recorded transition arrays")
        if (d["actions"].dtype!=np.int64 or d["steps"].dtype!=np.int64 or
                d["terminated"].dtype!=np.bool_ or d["truncated"].dtype!=np.bool_ or
                d["rewards"].dtype!=np.float64 or d["elapsed"].dtype!=np.float64 or
                d["breakdown"].dtype.kind!="U" or d["reason"].dtype.kind!="U" or
                np.any(d["actions"]<0) or np.any(d["actions"]>=meta["action_count"]) or
                not np.array_equal(d["steps"],np.arange(next_step,next_step+n)) or
                not np.isfinite(d["rewards"]).all() or not np.isfinite(d["elapsed"]).all() or np.any(d["elapsed"]<0)):
            raise ValueError("Invalid recorded action/step/reward")
        terminal=d["terminated"]|d["truncated"]
        if np.any(d["terminated"]&d["truncated"]) or terminal[:-1].any():
            raise ValueError("Invalid demonstration boundary")
        if previous is not None and not np.array_equal(previous,frames[0]):
            raise ValueError("Noncontiguous chunk pixels")
        previous=frames[-1].copy()
        next_step+=n
        ended=bool(terminal[-1])
        yield d


def demo_group(meta):
    """Segments sharing a seed or a known episode must stay together."""
    if meta.get("seed") is not None:
        return ("seed", str(meta["seed"]))
    ident = meta["identity"]
    return ("episode", ident["instance_id"], ident["generation_id"], ident["episode_id"])


def split_demos(paths,validation_fraction,seed):
    if not 0<=validation_fraction<1:
        raise ValueError("Validation fraction must be in [0,1)")
    items=[]
    groups={}
    profiles=set()
    seen=set()
    for path in paths:
        path=require_plain(path)
        if path in seen:
            continue
        seen.add(path)
        m=read_meta(path)
        if not m["steps"]:
            raise ValueError(f"Empty demonstration: {path}")
        profiles.add((m["identity"]["capture_profile_id"], tuple(m["frame_shape"])))
        groups.setdefault(demo_group(m),[]).append((path,m))
        items.append((path,m))
    if not items or len(profiles)!=1:
        raise ValueError("Select nonempty demonstrations with one capture profile")
    if not validation_fraction:
        return items,[]
    if len(groups)<2:
        raise ValueError("Validation needs at least two independent seeds/episodes; use 0% for train-only")
    keys=list(groups)
    rng=np.random.default_rng(seed)
    rng.shuffle(keys)
    n=max(1,min(len(keys)-1,round(len(keys)*validation_fraction)))
    valid=set(keys[:n])
    return ([x for k in keys if k not in valid for x in groups[k]],
            [x for k in keys if k in valid for x in groups[k]])
