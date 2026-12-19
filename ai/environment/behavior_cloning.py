"""Offline supervised imitation of confirmed human decisions, never PPO data."""
from dataclasses import dataclass,asdict
import math
import hashlib
from pathlib import Path
import time
import numpy as np

from .demonstrations import iter_chunks,split_demos,atomic_json,demo_group
from .env import load_manifest
from .checkpoint import atomic_torch_save,architecture,load_weights,validate_model_state,validate_optimizer
from .model_adapter import ModelAdapter


@dataclass(frozen=True)
class BCConfig:
    epochs:int=10
    learning_rate:float=.0003
    sequence_length:int=32
    microbatch:int=1
    validation_fraction:float=.2
    seed:int=123

    def __post_init__(self):
        if any(type(x) is not int or x<1 for x in (self.epochs,self.sequence_length,self.microbatch)):
            raise ValueError("Invalid BC epoch/sequence/microbatch")
        if self.sequence_length>256 or self.microbatch>self.sequence_length:
            raise ValueError("BC sequence must be <=256 and microbatch <= sequence")
        if not math.isfinite(self.learning_rate) or not 0<self.learning_rate<=1:
            raise ValueError("Invalid BC learning rate")
        if not 0<=self.validation_fraction<1 or type(self.seed) is not int or not 0<=self.seed<2**32:
            raise ValueError("Invalid BC validation/seed")


class Cancelled(RuntimeError):
    pass


def _detach(state):
    return tuple(t.detach() for t in state) if isinstance(state,tuple) else state.detach()


def _check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise Cancelled("Обучение на демонстрациях остановлено")


def _epoch(adapter,items,config,optimizer=None,scaler=None,cancel=None,progress=None):
    torch=adapter.torch
    from torch.utils.checkpoint import checkpoint
    model=adapter.model
    training=optimizer is not None
    model.train(training)
    count=correct=top5=0
    loss_sum=0.
    by_action=np.zeros((adapter.action_count,2),dtype=np.int64)
    for path,meta in items:
        # Each contiguous recording starts with empty hidden/bank; a mid-episode
        # recording is a new segment, never reconstruct an unseen prefix.
        state=model.initial_hidden(1)
        previous=-1
        for data in iter_chunks(path,meta):
            for start in range(0,len(data["actions"]),config.sequence_length):
                _check_cancel(cancel)
                stop=min(start+config.sequence_length,len(data["actions"]))
                # O_t only. frames[stop] is the outcome after the last label.
                x=torch.from_numpy(data["frames"][start:stop])
                y=torch.as_tensor(data["actions"][start:stop],device=adapter.device,dtype=torch.long)
                with torch.set_grad_enabled(training),torch.autocast(device_type=adapter.device.type,
                      dtype=torch.bfloat16 if adapter.precision=="bf16" else torch.float16,
                      enabled=adapter.precision!="fp32"):
                    def encode_cpu(part):
                        return model.encode_frames(part.to(adapter.device,dtype=torch.float32).div_(255))
                    z=torch.cat([checkpoint(encode_cpu,part,use_reentrant=False) if training else
                                 encode_cpu(part) for part in x.split(config.microbatch)],dim=0)
                    prev=torch.cat((y.new_tensor([previous]),y[:-1])).unsqueeze(0)
                    logits,_,next_state=model.recurrent_features(z.unsqueeze(0),state,previous_actions=prev)
                    previous=int(data["actions"][stop-1])
                    logits=logits[0].float()
                    loss=torch.nn.functional.cross_entropy(logits,y)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite BC loss")
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=not scaler.is_enabled())
                    scaler.step(optimizer)
                    scaler.update()
                state=_detach(next_state)
                with torch.no_grad():
                    pred=logits.argmax(-1)
                    ok=pred==y
                    n=len(y)
                    count+=n
                    correct+=int(ok.sum())
                    top5+=int((logits.topk(min(5,adapter.action_count),dim=-1).indices==y[:,None]).any(-1).sum())
                    loss_sum+=float(loss.detach())*n
                    labels=y.cpu().numpy()
                    np.add.at(by_action[:,0],labels,1)
                    np.add.at(by_action[:,1],labels,ok.cpu().numpy().astype(np.int64))
                if progress:
                    progress(count)
    if not count:
        raise ValueError("No training transitions")
    return dict(steps=count,loss=loss_sum/count,accuracy=correct/count,top5=top5/count,
                by_action={str(i):dict(count=int(n),correct=int(k)) for i,(n,k) in enumerate(by_action) if n})


BC_FORMAT="cdda-bc-checkpoint-v1"

def dataset_signature(items, cancel=None):
    # Hash actual contents, not paths or timestamps. Resume cannot silently use
    # a modified training set. Stream files to bound memory.
    result=[]
    for path,meta in items:
        h=hashlib.sha256()
        for name in ["metadata.json"]+[c["file"] for c in meta["chunks"]]:
            with (Path(path)/name).open("rb") as stream:
                for block in iter(lambda:stream.read(1024*1024),b""):
                    _check_cancel(cancel)
                    h.update(block)
        result.append(dict(path=str(path),sha256=h.hexdigest()))
    return result

def match_recordings(items, signatures, expected):
    """Match by file contents with multiplicity. Paths remain local provenance."""
    from collections import defaultdict, deque
    available = defaultdict(deque)
    for item, entry in zip(items, signatures, strict=True):
        available[entry["sha256"]].append((item, entry))
    ordered, current = [], []
    for saved in expected:
        matches = available[saved["sha256"]]
        if not matches:
            raise ValueError("BC resume: запись отсутствует или изменена — " + saved["path"])
        item, entry = matches.popleft()
        ordered.append(item)
        current.append(entry)
    if any(available.values()) or not ordered:
        raise ValueError("BC resume: набор записей отличается от сохранённого")
    return ordered, current


def _resume_split(items, dataset, cancel):
    """Recover the exact saved split/order, even after moving a data directory."""
    count = len(dataset["train"])
    if not count:
        raise ValueError("BC resume: пустой обучающий набор")
    ordered, entries = match_recordings(items, dataset_signature(items, cancel),
                                        dataset["train"] + dataset["validation"])
    parts = dict(train=ordered[:count], validation=ordered[count:])
    signature = dict(train=entries[:count], validation=entries[count:])
    groups = {demo_group(m) for _, m in parts["train"]}
    if any(demo_group(m) in groups for _, m in parts["validation"]):
        raise ValueError("BC resume: один мир попал в обучение и валидацию")
    return parts["train"], parts["validation"], signature


def expert_batches(adapter,items,sequence_length,microbatch):
    """Cyclic, chronological supervised batches with detached recurrent state.
    Caller consumes one loss per PPO optimizer step; no on-policy samples."""
    torch=adapter.torch
    from torch.utils.checkpoint import checkpoint
    model=adapter.model
    while True:
        for path,meta in items:
            state=model.initial_hidden(1)
            previous=-1
            for data in iter_chunks(path,meta):
                for start in range(0,len(data["actions"]),sequence_length):
                    stop=min(start+sequence_length,len(data["actions"]))
                    x=torch.from_numpy(data["frames"][start:stop])
                    y=torch.as_tensor(data["actions"][start:stop],device=adapter.device,dtype=torch.long)
                    prev=torch.cat((y.new_tensor([previous]),y[:-1])).unsqueeze(0)
                    with torch.autocast(device_type=adapter.device.type,dtype=torch.bfloat16 if adapter.precision=="bf16" else torch.float16,enabled=adapter.precision!="fp32"):
                        def encode_cpu(part):
                            return model.encode_frames(part.to(adapter.device,dtype=torch.float32).div_(255))
                        z=torch.cat([checkpoint(encode_cpu,p,use_reentrant=False) for p in x.split(microbatch)])
                        logits,_,state=model.recurrent_features(z.unsqueeze(0),state,previous_actions=prev)
                        loss=torch.nn.functional.cross_entropy(logits[0].float(),y)
                    state=_detach(state)
                    previous=int(data["actions"][stop-1])
                    yield loss
                    del loss,logits,z,x,y,prev

def train(paths,output,*,config=None,device="auto",checkpoint=None,model_options=None,
          precision="fp32",cancel=None,progress=None,resume=None):
    config=config or BCConfig()
    output=Path(output).expanduser().resolve()
    if output.suffix.lower() not in (".pt",".pth"):
        raise ValueError("Use a .pt or .pth output file")
    report_path=output.with_suffix(output.suffix+".json")
    if output.exists() or report_path.exists():
        raise FileExistsError("Choose a new weights filename")
    resume_path=output.with_suffix(output.suffix+".bc-resume.pt")
    if resume_path.exists() and (not resume or not resume_path.samefile(resume)):
        raise FileExistsError("У файла уже есть другая контрольная точка BC. Выберите новое имя.")
    if resume and checkpoint:
        raise ValueError("Choose BC resume or initial weights, not both")
    _check_cancel(cancel)
    train_items,valid_items=split_demos(paths,0 if resume else config.validation_fraction,config.seed)
    if resume:
        import torch
        saved = load_weights(torch, resume)
        if not isinstance(saved, dict) or saved.get("format") != BC_FORMAT:
            raise ValueError("Для продолжения BC нужен файл .bc-resume.pt. Готовые веса выбираются отдельно.")
        train_items,valid_items,signature = _resume_split(train_items, saved["settings"]["dataset"], cancel)
    else:
        signature = dict(train=dataset_signature(train_items, cancel),
                         validation=dataset_signature(valid_items, cancel))
    train_steps=sum(m["steps"] for _,m in train_items)
    valid_steps=sum(m["steps"] for _,m in valid_items)
    _check_cancel(cancel)
    actions,_,digest=load_manifest()
    factory="cdda_agent:create_model"
    adapter=ModelAdapter(factory,len(actions),device,checkpoint,config.seed,
                         precision=precision,model_options=model_options)
    torch=adapter.torch
    precision=adapter.precision
    model=adapter.model
    # Critic parameters receive no CE gradient; shared encoder/GRU still change.
    optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
    scaler=torch.amp.GradScaler("cuda",enabled=precision=="fp16")
    rng=np.random.default_rng(config.seed)
    report=dict(format="cdda-bc-report-v1",architecture=architecture(factory,model_options),
                manifest_hash=digest,capture_profile=train_items[0][1]["identity"]["capture_profile_id"],
                config=asdict(config),device=str(adapter.device),precision=precision,
                initialized_from=str(checkpoint) if checkpoint else None,
                train=[str(p) for p,_ in train_items],validation=[str(p) for p,_ in valid_items],
                train_steps=train_steps,validation_steps=valid_steps,epochs=[])
    best=None
    best_state=None
    done=0
    settings=dict(architecture=report["architecture"],manifest_hash=digest,capture_profile=report["capture_profile"],
                  action_input="previous-action-residual-v1",config={k:v for k,v in asdict(config).items() if k!="epochs"},dataset=signature,
                  precision=precision)
    if resume:
        old = saved["settings"]
        differences = [k for k in settings.keys() | old.keys()
                       if k not in ("config","dataset") and settings.get(k) != old.get(k)]
        differences += [k for k in settings["config"].keys() | old["config"].keys()
                        if settings["config"].get(k) != old["config"].get(k)]
        if differences:
            raise ValueError("BC resume: отличаются параметры — " + ", ".join(sorted(differences)))
        done=int(saved["epoch"])
        if not 0<=done<=config.epochs:
            raise ValueError("Invalid completed epoch count")
        validate_model_state(torch,model,saved["model"])
        validate_optimizer(torch,optimizer,saved["optimizer"])
        if saved["best_state"] is not None:
            validate_model_state(torch,model,saved["best_state"])
        model.load_state_dict(saved["model"],strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        rng.bit_generator.state=saved["rng"]
        torch.set_rng_state(saved["torch_rng"])
        if adapter.device.type=="cuda" and saved.get("cuda_rng") and len(saved["cuda_rng"])==torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        best,best_state=saved["best"],saved["best_state"]
        if (done and best_state is None) or len(saved["report"]["epochs"]) != done:
            raise ValueError("Повреждена история эпох BC")
        report.update(epochs=saved["report"]["epochs"], initialized_from=saved["report"].get("initialized_from"),
                      resumed_from=str(resume))
        if done:
            report["selected_epoch"] = saved["report"]["selected_epoch"]
        del saved
    started=time.monotonic()
    def save_epoch(epoch):
        atomic_torch_save(torch,dict(format=BC_FORMAT,settings=settings,epoch=epoch,
            model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
            rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if adapter.device.type=="cuda" else [],
            best=best,best_state=best_state,report=report),resume_path)
    # A cancelled/failed partial epoch is replayed from its last committed boundary.
    _check_cancel(cancel)
    save_epoch(done)
    for epoch in range(done+1,config.epochs+1):
        order=[train_items[i] for i in rng.permutation(len(train_items))]
        def notify(phase,count,total,epoch=epoch):
            if progress:
                progress(dict(epoch=epoch,epochs=config.epochs,phase=phase,steps=count,total=total))
        notify("train",0,train_steps)
        tr=_epoch(adapter,order,config,optimizer,scaler,cancel,lambda n:notify("train",n,train_steps))
        _check_cancel(cancel)
        va=None
        if valid_items:
            notify("validation",0,valid_steps)
            va=_epoch(adapter,valid_items,config,cancel=cancel,progress=lambda n:notify("validation",n,valid_steps))
        row=dict(epoch=epoch,train=tr,validation=va)
        report["epochs"].append(row)
        if progress:
            progress(dict(epoch=epoch,epochs=config.epochs,phase="metrics",metrics=row))
        # Select the best held-out loss, otherwise final epoch; CPU copy only.
        if va is None or best is None or va["loss"]<best:
            best=va["loss"] if va is not None else None
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            report["selected_epoch"]=epoch
        save_epoch(epoch)
    _check_cancel(cancel)
    report.update(seconds=time.monotonic()-started,weights=str(output))
    # No optimizer or fake PPO log probabilities. Export normal state_dict for Studio.
    atomic_torch_save(torch,best_state,output)
    atomic_json(report_path,report)
    from .library import write_model_card
    from .frame_buffer import HISTORY
    meta = train_items[0][1]
    write_model_card(output,dict(factory=factory,architecture=report["architecture"],manifest_hash=digest,
                                observation_shape=[HISTORY, *meta["frame_shape"]],
                                frame_source=meta.get("settings",{}).get("frame_source"),
                                capture_profiles=[report["capture_profile"]]),kind="BC weights",
                     parent=report.get("initialized_from"),steps=report["train_steps"],epoch=report["selected_epoch"])
    resume_path.unlink(missing_ok=True)
    return report
