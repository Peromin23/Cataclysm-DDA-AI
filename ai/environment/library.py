"""Model provenance, portable demonstrations and conservative resource management."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
import uuid
import zipfile

from .demonstrations import read_meta,iter_chunks,atomic_json
from .checkpoint import FORMAT,architecture,load_weights
from .env import load_manifest
from .frame_buffer import SHAPE
from .safe_io import linked,require_plain,read_json

MODEL_FORMAT="cdda-model-card-v1"
FACTORY="cdda_agent:create_model"

def card_path(path):
    return Path(str(path)+".model.json")

def write_model_card(path,metadata,**details):
    path=Path(path).resolve()
    data=dict(format=MODEL_FORMAT,path=str(path),created=time.time(),metadata=metadata,**details)
    atomic_json(card_path(path),data)
    return data

def model_info(path):
    """Read trusted tensor-only files; metadata-less old weights are not guessed."""
    import torch
    path=Path(path).resolve()
    payload=load_weights(torch,path)
    if not isinstance(payload,dict):
        raise ValueError("Invalid weight file")
    fmt=payload.get("format")
    if fmt==FORMAT:
        meta=payload["metadata"]
        return dict(path=str(path),kind="PPO checkpoint",metadata=meta,steps=payload.get("trained_steps",0),
                    updates=payload.get("updates",0),parent=payload.get("initialized_from"),format=fmt,
                    ppo_config=payload.get("ppo_config",{}))
    if fmt=="cdda-bc-checkpoint-v1":
        s=payload["settings"]
        return dict(path=str(path),kind="BC checkpoint",metadata=dict(factory=FACTORY,architecture=s["architecture"],
                    manifest_hash=s["manifest_hash"],capture_profiles=[s["capture_profile"]]),
                    epoch=payload["epoch"],format=fmt,bc_config=dict(s["config"],
                    epochs=payload.get("report",{}).get("config",{}).get("epochs",payload["epoch"]+1)),
                    precision=s.get("precision"),dataset=s["dataset"])
    if not payload or not all(isinstance(k,str) and torch.is_tensor(v) for k,v in payload.items()):
        raise ValueError("Unsupported tensor weights")
    side=card_path(path)
    if side.is_file():
        c=read_json(side)
        if c.get("format")!=MODEL_FORMAT:
            raise ValueError("Invalid model card")
        return dict(c,path=str(path),kind=c.get("kind","Weights"))
    report=Path(str(path)+".json")
    if report.is_file():
        c=read_json(report,limit=16*1024**2)
        if c.get("format")=="cdda-bc-report-v1":
            return dict(path=str(path),kind="BC weights",metadata=dict(factory=FACTORY,architecture=c["architecture"],
                        manifest_hash=c["manifest_hash"],capture_profiles=[c["capture_profile"]]),
                        steps=c["train_steps"],epoch=c["selected_epoch"],parent=c.get("initialized_from"),report=c)
    return dict(path=str(path),kind="Legacy weights",metadata=None)

def _safe_tree(root):
    root=Path(root)
    if not root.is_dir():
        return
    try:require_plain(root)
    except (OSError,ValueError):return
    for current,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if not linked(Path(current)/d)]
        for name in files:
            p=Path(current)/name
            if p.is_file() and not linked(p):
                yield p

def model_files(root):
    root=Path(root)
    result=[]
    for base in (root/"models",root/"checkpoints",root/"experiments"):
        for p in _safe_tree(base):
            if p.suffix.lower() not in (".pt",".pth"):
                continue
            info=dict(path=str(p.resolve()),size=p.stat().st_size,modified=p.stat().st_mtime,
                      kind="BC checkpoint" if p.name.endswith(".bc-resume.pt") else "PPO checkpoint" if p.name.startswith("update-") or p.name=="best.pt" else "Weights")
            side=card_path(p)
            if side.is_file():
                try:
                    c=read_json(side)
                    if isinstance(c,dict) and c.get("format")==MODEL_FORMAT:
                        info.update({k:v for k,v in c.items() if k not in ("path","size","modified")})
                except (OSError,ValueError):
                    pass
            result.append(info)
    return sorted(result,key=lambda r:r["modified"],reverse=True)

def import_model(source,root):
    source=require_plain(source)
    info=model_info(source)
    target=Path(root)/"models"/(uuid.uuid4().hex[:8]+"-"+source.name)
    target.parent.mkdir(parents=True,exist_ok=True)
    require_plain(target.parent)
    if shutil.disk_usage(target.parent).free<source.stat().st_size+2*1024**3:
        raise OSError("Insufficient disk space for model import")
    temp=target.with_suffix(target.suffix+".tmp")
    created=[]
    try:
        with source.open("rb") as a,temp.open("xb") as b:
            shutil.copyfileobj(a,b,1024*1024)
            b.flush();os.fsync(b.fileno())
        for suffix in (".model.json",".json"):
            side=Path(str(source)+suffix)
            if side.is_file():
                dest=Path(str(target)+suffix)
                atomic_json(dest,read_json(side,limit=16*1024**2))
                created.append(dest)
        os.replace(temp,target)
        return str(target)
    except BaseException:
        for path in created:path.unlink(missing_ok=True)
        raise
    finally:
        temp.unlink(missing_ok=True)

def annotate_demo(path,title,description,tags):
    path=require_plain(path)
    read_meta(path)
    # Annotation is separate from signed dataset metadata.
    atomic_json(path/"annotation.json",dict(title=str(title)[:200],description=str(description)[:4000],
                                           tags=[str(t).strip()[:100] for t in tags if str(t).strip()][:50]))

def demo_annotation(path):
    try:
        a=read_json(Path(path)/"annotation.json")
        if not isinstance(a,dict) or not isinstance(a.get("title",""),str) or not isinstance(a.get("description",""),str) or not isinstance(a.get("tags",[]),list) or not all(isinstance(t,str) for t in a.get("tags",[])):
            return {}
        return a
    except (OSError,ValueError):
        return {}

def export_demos(paths,output):
    output=Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".demo-",suffix=".tmp",dir=output.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
            for i,path in enumerate(paths):
                path=require_plain(path)
                m=read_meta(path)
                if not m["steps"]:
                    raise ValueError("Empty demonstration")
                for _ in iter_chunks(path,m):
                    pass
                # Don't expose local executable/profile paths in shared archives.
                portable=dict(m,settings={k:v for k,v in m.get("settings",{}).items() if k not in ("executable","character_profile")})
                z.writestr(f"demo-{i:06d}/metadata.json",json.dumps(portable,ensure_ascii=False,allow_nan=False))
                for name in [c["file"] for c in m["chunks"]]+(["annotation.json"] if (path/"annotation.json").is_file() else []):
                    z.write(path/name,f"demo-{i:06d}/{name}")
        os.replace(tmp,output)
    finally:
        Path(tmp).unlink(missing_ok=True)

def import_demos(source,root):
    root=Path(root).absolute()
    root.mkdir(parents=True,exist_ok=True)
    require_plain(root)
    stage=Path(tempfile.mkdtemp(prefix=".import-",dir=root))
    published=[]
    try:
        with zipfile.ZipFile(source) as z:
            entries=z.infolist()
            if len(entries)>100000:
                raise ValueError("Too many archive entries")
            names=set()
            total=0
            for entry in entries:
                name=entry.filename
                if (not re.fullmatch(r"demo-[0-9]{6}/(?:metadata\.json|annotation\.json|chunk-[0-9]{8}\.npz)",name)
                    or name in names or stat.S_ISLNK(entry.external_attr>>16)):
                    raise ValueError("Invalid archive entry")
                names.add(name)
                total+=entry.file_size
                if entry.file_size>(2*1024**2 if name.endswith(".json") else 300*1024**2):
                    raise ValueError("Oversized demo archive entry")
            if total+2*1024**3>shutil.disk_usage(root).free:
                raise OSError("Insufficient free disk space")
            for entry in entries:
                target=stage/entry.filename
                target.parent.mkdir(exist_ok=True)
                with z.open(entry) as src,target.open("xb") as dst:
                    shutil.copyfileobj(src,dst,length=1024*1024)
        dirs=sorted(stage.iterdir())
        if not dirs:
            raise ValueError("Empty archive")
        for path in dirs:
            m=read_meta(path)
            if not m["steps"]:
                raise ValueError("Empty demonstration")
            expected={"metadata.json"}|{c["file"] for c in m["chunks"]}
            actual={p.name for p in path.iterdir()}-{"annotation.json"}
            if actual!=expected:
                raise ValueError("Unexpected archive contents")
            for _ in iter_chunks(path,m):
                pass
        for path in dirs:
            target=root/("import-"+uuid.uuid4().hex)
            path.rename(target)
            published.append(target)
        return [str(p) for p in published]
    except BaseException:
        for path in published:
            shutil.rmtree(path)
        raise
    finally:
        shutil.rmtree(stage,ignore_errors=True)

def resource_inventory(root):
    root=Path(root).resolve()
    result=[]
    for category in ("models","checkpoints","demos","instances","experiments","benchmarks"):
        base=root/category
        for p in _safe_tree(base):
            try:
                size=p.stat().st_size
                result.append(dict(category=category,path=str(p),size=size,modified=p.stat().st_mtime))
            except OSError:
                continue
    for p in root.glob("training-history.sqlite3*"):
        if p.is_file() and not p.is_symlink():
            result.append(dict(category="history",path=str(p),size=p.stat().st_size,modified=p.stat().st_mtime))
    return result

def _direct_child(path,base):
    raw=require_plain(path)
    base=require_plain(base)
    if raw.parent!=base:
        raise ValueError("Not a managed direct child")
    return raw.resolve()

def delete_demo(path,root):
    path=_direct_child(path,Path(root)/"demos")
    read_meta(path)
    # Never follow links; reject any reparse point inside the target.
    for current,dirs,files in os.walk(path,followlinks=False):
        for name in dirs+files:
            p=Path(current)/name
            if linked(p):
                raise ValueError("Linked demo is not removable")
    shutil.rmtree(path)

def delete_model(path,root,protected=()):
    p=require_plain(path)
    allowed={Path(x["path"]) for x in model_files(root)}
    if p.is_symlink() or p.resolve() not in allowed or p.resolve() in {Path(x).resolve() for x in protected if x}:
        raise ValueError("Model is not managed or is in use")
    if p.name=="best.pt":
        raise ValueError("Best checkpoints are protected")
    p.unlink()
    for suffix in (".model.json",".json"):
        side=Path(str(p)+suffix)
        if side.is_file() and not side.is_symlink():
            side.unlink()

def stopped_worlds(root):
    root=Path(root).absolute()
    for base in (root/"instances",root/"experiments"):
        for marker in _safe_tree(base):
            if marker.name!=".cdda-ai-stopped.json":
                continue
            p=marker.parent
            try:
                m=read_json(marker,limit=65536)
                if (isinstance(m,dict) and type(m.get("keep_worlds")) is bool and isinstance(m.get("ended"),(int,float)) and m.get("format")=="cdda-ai-owned-world-v1" and m.get("generation")==p.name and
                    re.fullmatch(r"[a-f0-9]{32}",p.name) and str(m.get("port"))==p.parent.name):
                    yield p,m
            except (OSError,ValueError,TypeError):
                continue

def delete_world(path,root,*,allow_kept=False):
    p=require_plain(path)
    worlds={x:m for x,m in stopped_worlds(root)}
    if p not in worlds or (worlds[p].get("keep_worlds",True) and not allow_kept):
        raise ValueError("World is not a confirmed stopped managed instance")
    for current,dirs,files in os.walk(p,followlinks=False):
        for name in dirs+files:
            child=Path(current)/name
            if linked(child):
                raise ValueError("Linked world is not removable")
    size=sum(x.stat().st_size for x in _safe_tree(p))
    shutil.rmtree(p)
    return size

def cleanup_candidates(root,keep=5,replay_days=30,protected=(),world_days=0):
    """Only stale generated checkpoints and event replay files, never demos/models.
    Keep newest K per run, best.pt, selected/queued weights. No automatic world deletion."""
    if type(keep) is not int or keep<1 or type(replay_days) is not int or replay_days<0 or type(world_days) is not int or world_days<0:
        raise ValueError("Invalid retention")
    root=Path(root).absolute()
    if root.exists():require_plain(root)
    pinned={Path(p).resolve() for p in protected if p}
    groups={}
    replay=[]
    for p in list(_safe_tree(root/"checkpoints"))+list(_safe_tree(root/"experiments")):
        if p.resolve() in pinned:
            continue
        if re.fullmatch(r"update-[0-9]{12}-[0-9a-f]{8}\.pt",p.name):
            groups.setdefault(p.parent,[]).append(p)
        elif replay_days and p.parent.name=="replays" and re.fullmatch(r"replay-[0-9a-f]{32}\.npz",p.name) and p.stat().st_mtime<time.time()-86400*replay_days:
            replay.append(p)
    result=replay
    for paths in groups.values():
        paths.sort(key=lambda p:(p.stat().st_mtime_ns,p.name),reverse=True)
        result+=paths[keep:]
    if world_days:
        result += [p for p,m in stopped_worlds(root) if not m.get("keep_worlds",True) and float(m["ended"])<time.time()-86400*world_days]
    return sorted(result)

def cleanup(root,keep=5,replay_days=30,protected=(),world_days=0,*,expected=None):
    result=[]
    paths=cleanup_candidates(root,keep,replay_days,protected,world_days)
    if expected is not None and set(paths)!=set(expected):
        raise ValueError("Cleanup candidates changed; refresh preview")
    for p in paths:
        if p.is_dir():
            result.append((str(p),delete_world(p,root)))
            continue
        require_plain(p)
        size=p.stat().st_size
        p.unlink()
        for suffix in (".model.json",".json"):
            side=Path(str(p)+suffix)
            if side.is_file() and not side.is_symlink():
                side.unlink()
        result.append((str(p),size))
    return result
