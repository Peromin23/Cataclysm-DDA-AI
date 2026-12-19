"""On-policy recurrent PPO; independent-window path for external legacy factories."""
from dataclasses import dataclass, asdict
import math
import time
import zlib

import numpy as np
from .frame_buffer import retain_frame
from .autonomy import StopRequested


@dataclass(frozen=True)
class PPOConfig:
    horizon: int = 256
    learning_rate: float = .0003
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    epochs: int = 4
    minibatch: int = 16
    entropy_coef: float = .01
    value_coef: float = .5
    max_grad_norm: float = .5
    microbatch: int = 1  # CNN checkpoint chunk / legacy windows
    sequence_length: int = 16
    bc_coef: float = 0.0  # optional separate supervised loss
    discount_seconds: float = 0.0  # 0: per action; otherwise minimum one discount per action

    def __post_init__(self):
        for key in ("horizon", "epochs", "minibatch", "microbatch", "sequence_length"):
            n = getattr(self, key)
            if type(n) is not int or n < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.microbatch > self.minibatch:
            raise ValueError("microbatch must not exceed minibatch")
        for key in ("learning_rate", "gamma", "gae_lambda", "clip", "entropy_coef",
                    "value_coef", "max_grad_norm", "bc_coef", "discount_seconds"):
            x = getattr(self, key)
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError(f"invalid {key}")
        if not (0 < self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip < 1
                and self.learning_rate > 0 and self.max_grad_norm > 0):
            raise ValueError("invalid PPO range")


def identity(info):
    return tuple(info[k] for k in ("instance_id", "generation_id", "episode_id",
                                   "capture_profile_id", "step_id"))


@dataclass
class Transition:
    slot: int
    key: tuple
    next_key: tuple
    window: tuple
    next_window: tuple
    action: int
    reward: float
    value: float
    log_prob: float
    terminated: bool
    truncated: bool
    game_seconds: float
    hidden_before: object = None
    hidden_after: object = None
    bank_before: object = None
    bank_after: object = None
    previous_action: int = -1


@dataclass(frozen=True)
class PackedFrame:
    shape: tuple
    data: bytes

    @property
    def nbytes(self):
        return len(self.data)

    def decode(self):
        return np.frombuffer(zlib.decompress(self.data),np.uint8).reshape(self.shape)


class RolloutBuffer:
    """One copied frame per sequential transition; frame indices never cross episodes."""
    def __init__(self, deduplicate=False, compress=False):
        self.deduplicate = deduplicate
        self.compress = compress
        self.clear()

    def clear(self):
        self.frames = []
        self.rows = []
        self.tails = {}
        self.bank_tails = {}
        self._frame_index = {}
        self.frame_reuses = 0

    def _frame_at(self, index):
        frame = self.frames[index]
        return frame.decode() if isinstance(frame,PackedFrame) else frame

    def _frame(self, rgb):
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        if self.deduplicate:
            key = (rgb.shape, zlib.crc32(rgb))
            for i in self._frame_index.get(key, ()):
                if np.array_equal(self._frame_at(i), rgb):
                    self.frame_reuses += 1
                    return i
        i = len(self.frames)
        if self.compress:
            packed = zlib.compress(memoryview(rgb).cast("B"),1)
            frame = PackedFrame(rgb.shape,packed) if len(packed)<rgb.nbytes else retain_frame(rgb)
        else:
            frame = retain_frame(rgb)
        self.frames.append(frame)
        if self.deduplicate:
            self._frame_index.setdefault(key, []).append(i)
        return i

    def bank_segment_start(self,slot,key,limit):
        previous=self.bank_tails.get(slot)
        if previous is None:
            return True
        i,count=previous
        r=self.rows[i]
        return r.terminated or r.truncated or r.next_key!=key or count>=limit

    def add(self, slot, obs, info, row, action, value, log_prob, memory=None, bank=None):
        nxt, reward, terminated, truncated, next_info = row
        key, next_key = identity(info), identity(next_info)
        if key[:-1] != next_key[:-1] or next_key[-1] != key[-1]+1:
            raise ValueError("transition identity mismatch")
        if obs.dtype != np.uint8 or nxt.dtype != np.uint8 or obs.shape != nxt.shape:
            raise ValueError("invalid pixels")
        elapsed = float(next_info.get("game_elapsed_seconds", 0.0))
        if not all(math.isfinite(float(v)) for v in (reward, value, log_prob, elapsed)) or elapsed < 0:
            raise ValueError("nonfinite rollout")
        if terminated and truncated:
            raise ValueError("ambiguous terminal")
        tail = self.tails.get(slot)
        if memory is not None:
            before,after=(np.array(h,dtype=np.float32,copy=True) for h in memory)
            if before.ndim != 2 or before.shape != after.shape or not (
                    np.isfinite(before).all() and np.isfinite(after).all()):
                raise ValueError("Invalid recurrent hidden state")
        else:
            before=after=None
        if tail is not None and tail[0] == key:
            window = tail[1]
        elif memory is not None:
            window=(self._frame(obs[-1]),)
        elif all(np.array_equal(obs[0], f) for f in obs[1:]):
            window = (self._frame(obs[0]),)*len(obs)
        else:
            window = tuple(self._frame(f) for f in obs)
        # Terminal observations are never bootstrapped, including crash placeholders.
        next_window = () if terminated else window[1:] + (self._frame(nxt[-1]),)
        bank_before=bank_after=None
        if bank is not None:
            bank_before,bank_after=bank
            previous=self.bank_tails.get(slot)
            count=1
            if previous is not None:
                i,n=previous
                old=self.rows[i]
                if not old.terminated and not old.truncated and old.next_key==key:
                    old.bank_after=None  # successor value already covers bootstrap
                    if bank_before is None:
                        count=n+1
            if bank_before is None and count==1:
                raise ValueError("Missing recurrent bank segment snapshot")
            self.bank_tails[slot]=(len(self.rows),count)
        self.rows.append(Transition(slot, key, next_key, window, next_window, int(action),
                                    float(reward), float(value), float(log_prob),
                                    bool(terminated), bool(truncated), elapsed, before, after, bank_before, bank_after,int(info.get('previous_action',-1))))
        if terminated or truncated:
            self.tails.pop(slot, None)
        else:
            self.tails[slot] = (next_key, next_window)

    def pixels(self, windows):
        return np.stack([np.stack([self._frame_at(i) for i in window]) for window in windows])

    def latest_pixels(self, windows):
        """Gather only the newest frame per window for recurrent policies."""
        return np.stack([self._frame_at(window[-1]) for window in windows])

    @property
    def nbytes(self):
        return sum(f.nbytes for f in self.frames)+sum(a.nbytes for r in self.rows for a in (r.hidden_before,r.hidden_after,r.bank_before,r.bank_after) if a is not None and getattr(getattr(a,'device',None),'type','cpu')=='cpu')

    @property
    def device_nbytes(self):
        return sum(a.nbytes for r in self.rows for a in (r.bank_before,r.bank_after) if a is not None and getattr(getattr(a,'device',None),'type','cpu')!='cpu')


def advantages(rows, next_values, gamma, lam, discount_seconds=0.0):
    """GAE per slot and contiguous episode; truncation bootstraps but cuts trace."""
    if len(rows) != len(next_values):
        raise ValueError("bootstrap count mismatch")
    adv = np.zeros(len(rows), dtype=np.float64)
    following = {}
    for i in reversed(range(len(rows))):
        r = rows[i]
        bootstrap = 0.0 if r.terminated else next_values[i]
        exponent = max(1.0, r.game_seconds/discount_seconds) if discount_seconds else 1.0
        discount = gamma**exponent
        delta = r.reward + discount*bootstrap - r.value
        successor = following.get(r.slot)
        if not (r.terminated or r.truncated) and successor is not None and successor[0] == r.next_key:
            delta += discount*lam*successor[1]
        adv[i] = delta
        following[r.slot] = (r.key, delta)
    returns = adv + np.array([r.value for r in rows], dtype=np.float64)
    return adv, returns


class PPOTrainer:
    def __init__(self, adapter, config, slots, seed=123):
        self.adapter, self.config, self.slots = adapter, config, slots
        self.torch = torch = adapter.torch
        self.model = adapter.model
        self.recurrent = getattr(adapter, 'recurrent', False)
        self.bank_enabled = getattr(adapter,'bank_enabled',False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.scaler = torch.amp.GradScaler("cuda", enabled=adapter.precision == "fp16")
        self.rng = np.random.default_rng(seed)
        self.buffer = RolloutBuffer(deduplicate=self.recurrent, compress=getattr(adapter,'observation_shape',(0,0,480,640))[-2]>480)
        self.training_frame_reuses = 0
        self.updates = 0
        self.trained_steps = 0
        self.metrics = {}
        self.failed = False
        self.early_update = False
        self.success = None
        self.expert_items=[]
        self.expert_stream=None

    def configure_expert(self,paths,profiles):
        self.expert_items=[]
        self.expert_stream=None
        if not self.config.bc_coef:
            return []
        if not self.recurrent or not hasattr(self.model,"action_embedding"):
            raise ValueError("BC auxiliary requires the built-in recurrent policy")
        from .demonstrations import split_demos
        from .behavior_cloning import dataset_signature
        items,_=split_demos(paths,0,123)
        if any(m["identity"]["capture_profile_id"] not in profiles for _,m in items):
            raise ValueError("Demonstrations and PPO capture profile mismatch")
        self.expert_items=items
        return dataset_signature(items)

    def record(self, *args):
        if self.failed:
            raise RuntimeError("Trainer failed; restart session")
        memory=self.adapter.transition_memory(args[2]) if self.recurrent else None
        bank=None
        if self.bank_enabled:
            slot,_,info,row=args[:4]
            start=self.buffer.bank_segment_start(slot,identity(info),min(self.config.sequence_length,self.config.minibatch))
            if callable(getattr(self.adapter,'transition_bank_deferred',None)):
                bank=self.adapter.transition_bank_deferred(info,before=start,after=not row[2],truncated=row[3])
            else:
                bank=self.adapter.transition_bank(info,before=start,after=not row[2])
        self.buffer.add(*args,memory=memory,bank=bank)
        if self.success is not None:
            self.success.observe(self.buffer, args[2], args[3][4])

    def discard(self):
        self.buffer.clear()
        self.early_update=False
        self.adapter.clear_cache()

    def _forward(self, windows):
        torch = self.torch
        x = torch.from_numpy(self.buffer.pixels(windows)).to(self.adapter.device, dtype=torch.float32).div_(255)
        with torch.autocast(device_type=self.adapter.device.type,
                            dtype=torch.bfloat16 if self.adapter.precision == "bf16" else torch.float16,
                            enabled=self.adapter.precision != "fp32"):
            logits, values = self.model(x)
        return logits.float(), values.float().reshape(-1)

    def _recurrent_forward(self, windows, hidden, bank=None, previous_actions=None, *, source=None):
        torch = self.torch
        from torch.utils.checkpoint import checkpoint
        # Exact identity dedup within this graph only; no stale CNN features.
        # External encoders can have batch-dependent/stochastic layers.
        source = self.buffer if source is None else source
        ids = [w[-1] for w in windows]
        unique = list(dict.fromkeys(ids)) if getattr(self.model, "deterministic_frame_encoder", False) else ids
        positions = {v:i for i,v in enumerate(unique)}
        inverse = [positions[v] for v in ids] if len(unique) != len(ids) else None
        if torch.is_grad_enabled():
            self.training_frame_reuses += len(ids)-len(unique)
        # Decode and transfer one uint8 microbatch at a time. Checkpoint retains
        # CPU bytes rather than the full float32 segment on the GPU.
        def encode_cpu(chunk):
            x = chunk.to(self.adapter.device, dtype=torch.float32).div_(255)
            return self.model.encode_frames(x)
        h=torch.as_tensor(hidden,device=self.adapter.device,dtype=torch.float32).unsqueeze(1)
        if self.bank_enabled:
            if bank is None:
                raise ValueError("Missing initial bank for recurrent forward")
            h=(h,torch.as_tensor(bank,device=self.adapter.device,dtype=torch.float32).unsqueeze(1))
        with torch.autocast(device_type=self.adapter.device.type,
                            dtype=torch.bfloat16 if self.adapter.precision=="bf16" else torch.float16,
                            enabled=self.adapter.precision!="fp32"):
            parts=[]
            for start in range(0,len(unique),self.config.microbatch):
                chunk=torch.from_numpy(source.latest_pixels([(i,) for i in unique[start:start+self.config.microbatch]]))
                parts.append(checkpoint(encode_cpu,chunk,use_reentrant=False)
                             if torch.is_grad_enabled() else encode_cpu(chunk))
            z=torch.cat(parts,dim=0)
            if inverse is not None:
                z=z.index_select(0,torch.as_tensor(inverse,device=z.device))
            z=z.unsqueeze(0)
            kwargs=dict(previous_actions=torch.as_tensor(previous_actions,device=self.adapter.device,dtype=torch.long).reshape(1,-1)) if previous_actions is not None and hasattr(self.model,'action_embedding') else {}
            logits,values,_=self.model.recurrent_features(z,h,**kwargs)
        return logits[0].float(),values[0].float().reshape(-1)

    def _minibatches(self,rows):
        cfg=self.config
        if not self.recurrent:
            order=self.rng.permutation(len(rows))
            for start in range(0,len(order),cfg.minibatch):
                ids=order[start:start+cfg.minibatch]
                yield [ids[i:i+cfg.microbatch] for i in range(0,len(ids),cfg.microbatch)]
            return
        by_slot={}
        for i,r in enumerate(rows):
            by_slot.setdefault(r.slot,[]).append(i)
        segments=[]
        limit=min(cfg.sequence_length,cfg.minibatch)
        for indices in by_slot.values():
            current=[]
            for i in indices:
                if current:
                    prev=rows[current[-1]]
                    if prev.terminated or prev.truncated or prev.next_key!=rows[i].key or len(current)==limit or (
                            self.bank_enabled and rows[i].bank_before is not None):
                        segments.append(current)
                        current=[]
                current.append(i)
            if current:
                segments.append(current)
        if self.bank_enabled:
            # Never split a bank segment at a location lacking its snapshot.
            batch,size=[],0
            for index in self.rng.permutation(len(segments)):
                ids=segments[index]
                if rows[ids[0]].bank_before is None:
                    raise ValueError("Missing bank segment snapshot")
                if batch and size+len(ids)>cfg.minibatch:
                    yield batch
                    batch,size=[],0
                batch.append(np.asarray(ids,dtype=np.int64))
                size+=len(ids)
            if batch:
                yield batch
            return
        # Exact transition-count minibatches; only split at chronological boundaries.
        batch,size=[],0
        for index in self.rng.permutation(len(segments)):
            ids=segments[index]
            while ids:
                take=min(len(ids),cfg.minibatch-size)
                batch.append(np.asarray(ids[:take],dtype=np.int64))
                ids=ids[take:]
                size+=take
                if size==cfg.minibatch:
                    yield batch
                    batch,size=[],0
        if batch:
            yield batch

    def _bootstrap(self):
        rows = self.buffer.rows
        result = np.zeros(len(rows), dtype=np.float64)
        values = {(r.slot, r.key): r.value for r in rows}
        pending = []
        for i,r in enumerate(rows):
            if r.terminated:
                continue
            if not r.truncated and (r.slot,r.next_key) in values:
                result[i] = values[r.slot,r.next_key]
            else:
                pending.append(i)
        with self.torch.no_grad():
            if self.recurrent:
                values = []
                for i in pending:
                    _,v=self._recurrent_forward([rows[i].next_window],rows[i].hidden_after,rows[i].bank_after,[rows[i].action])
                    values.append(v)
                if values:
                    result[pending]=self.torch.cat(values).cpu().numpy()
            else:
                for start in range(0,len(pending),self.config.microbatch):
                    ids=pending[start:start+self.config.microbatch]
                    _,v=self._forward([rows[i].next_window for i in ids])
                    result[ids]=v.cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("nonfinite bootstrap")
        return result

    @property
    def due(self):
        return bool(self.buffer.rows) and (self.early_update or len(self.buffer.rows) >= self.slots*self.config.horizon)

    def update(self, *, progress=None, cancel=None):
        if self.failed or not self.due:
            raise RuntimeError("Trainer not ready")
        cfg, torch = self.config, self.torch
        rows = self.buffer.rows
        started = time.monotonic()
        # Eval mode matches the rollout policy (no dropout or batch-stat changes).
        # Autograd remains enabled during optimization.
        self.model.eval()
        # CUDA cuDNN GRU requires a training-mode forward to retain its
        # reserve space for backward. The built-in GRU has dropout=0;
        # train mode does not change its policy distribution.
        gru = getattr(getattr(self.model, "temporal", None), "gru", None)
        if self.recurrent and isinstance(gru, torch.nn.GRU) and gru.dropout == 0:
            gru.train()
        optimizer_started = False
        def check_cancel():
            if cancel is not None and cancel.is_set():
                if optimizer_started:
                    raise StopRequested("PPO прерван во время обновления. Доступен предыдущий checkpoint.")
                raise StopRequested("PPO остановлен до изменения весов.")
        def notify(**data):
            if progress is not None:
                progress(dict(phase="ppo", update=self.updates+1, epochs=cfg.epochs,
                              samples_total=len(rows)*cfg.epochs, **data))
        try:
            check_cancel()
            notify(stage="bootstrap", epoch=0, samples=0, minibatches=0)
            adv, returns = advantages(rows, self._bootstrap(), cfg.gamma, cfg.gae_lambda, cfg.discount_seconds)
            check_cancel()
            adv = (adv-adv.mean())/(adv.std()+1e-8)
            if not np.isfinite(adv).all() or not np.isfinite(returns).all():
                raise ValueError("nonfinite GAE")
            metrics = torch.zeros(5, dtype=torch.float64, device=self.adapter.device)
            self.training_frame_reuses = 0
            samples = 0
            optimizer_steps = 0
            skipped_steps = 0
            bank_grad_sum = None
            grad_stats=torch.zeros(2,dtype=torch.float64,device=self.adapter.device)
            expert_sum=torch.zeros((),device=self.adapter.device,dtype=torch.float64)
            if cfg.bc_coef and not self.expert_items:
                raise ValueError("Select human demonstrations for BC auxiliary")
            if cfg.bc_coef and self.expert_stream is None:
                from .behavior_cloning import expert_batches
                self.expert_stream=expert_batches(self.adapter,self.expert_items,min(cfg.sequence_length,cfg.minibatch),cfg.microbatch)
            replay_loss = None
            for epoch in range(1,cfg.epochs+1):
                for segments in self._minibatches(rows):
                    check_cancel()
                    batch_size=sum(len(ix) for ix in segments)
                    self.optimizer.zero_grad(set_to_none=True)
                    for ix in segments:
                        if self.recurrent:
                            logits,v=self._recurrent_forward([rows[i].window for i in ix],rows[ix[0]].hidden_before,rows[ix[0]].bank_before,[rows[i].previous_action for i in ix])
                        else:
                            logits,v=self._forward([rows[i].window for i in ix])
                        dist = torch.distributions.Categorical(logits=logits)
                        def tensor(data, dtype=torch.float32):
                            return torch.as_tensor(data, dtype=dtype, device=self.adapter.device)
                        logp = dist.log_prob(tensor([rows[i].action for i in ix], torch.long))
                        old = tensor([rows[i].log_prob for i in ix])
                        logratio = logp-old
                        ratio = logratio.exp()
                        a = tensor(adv[ix])
                        actor = -torch.minimum(ratio*a, ratio.clamp(1-cfg.clip,1+cfg.clip)*a).mean()
                        critic = .5*(v-tensor(returns[ix])).square().mean()
                        entropy = dist.entropy().mean()
                        loss = actor + cfg.value_coef*critic - cfg.entropy_coef*entropy
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite PPO loss")
                        self.scaler.scale(loss*(len(ix)/batch_size)).backward()
                        with torch.no_grad():
                            kl = ((ratio-1)-logratio).mean()
                            clipfrac = ((ratio-1).abs()>cfg.clip).float().mean()
                            metrics += len(ix)*torch.stack((actor,critic,entropy,kl,clipfrac)).detach().to(torch.float64)
                            samples += len(ix)
                    if cfg.bc_coef:
                        expert_loss=next(self.expert_stream)
                        if not torch.isfinite(expert_loss):
                            raise ValueError("Nonfinite auxiliary BC loss")
                        self.scaler.scale(cfg.bc_coef*expert_loss).backward()
                        expert_sum+=expert_loss.detach().to(torch.float64)
                        del expert_loss
                    if self.success is not None and optimizer_steps == 0 and not skipped_steps:
                        aux = self.success.loss(self)
                        if aux is not None:
                            if not torch.isfinite(aux):
                                raise ValueError("Nonfinite success replay loss")
                            self.scaler.scale(self.success.coef * aux).backward()
                            replay_loss = float(aux.detach().item())
                            del aux
                    self.scaler.unscale_(self.optimizer)
                    if self.bank_enabled:
                        # Pre-clipping gradient L2 per optimizer step; aggregate on device.
                        with torch.no_grad():
                            norms=[p.grad.detach().float().norm() for p in self.model.memory_bank.parameters() if p.grad is not None]
                            norm=torch.stack(norms).norm() if norms else torch.zeros((),device=self.adapter.device)
                            bank_grad_sum=norm if bank_grad_sum is None else bank_grad_sum+norm
                    amp=self.scaler.is_enabled()
                    old_scale=self.scaler.get_scale() if amp else 1.0
                    norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),cfg.max_grad_norm,error_if_nonfinite=not amp)
                    valid=torch.isfinite(norm)
                    grad_stats+=torch.stack((torch.where(valid,norm,torch.zeros_like(norm)),valid.to(norm.dtype))).detach().to(torch.float64)
                    optimizer_started = True
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if amp and self.scaler.get_scale()<old_scale:
                        skipped_steps += 1
                    else:
                        optimizer_steps += 1
                    notify(stage='optimizer',epoch=epoch,samples=samples,minibatches=optimizer_steps)
            if not optimizer_steps:
                raise RuntimeError('All PPO optimizer steps overflowed; no weights updated')
            self.updates += 1
            self.trained_steps += len(rows)
            names = ("actor_loss","value_loss","entropy","approx_kl","clip_fraction")
            self.metrics = dict(zip(names,(metrics/samples).cpu().tolist()))
            grad_sum,grad_count=grad_stats.cpu().tolist()
            if grad_count:self.metrics['grad_norm']=grad_sum/grad_count
            variance=float(np.var(returns))
            if variance>1e-12:
                prediction=np.asarray([r.value for r in rows],dtype=np.float64)
                explained=1-float(np.var(returns-prediction))/variance
                if math.isfinite(explained):self.metrics['explained_variance']=explained
            self.metrics.update(update_seconds=time.monotonic()-started, optimizer_steps=optimizer_steps, amp_skipped_steps=skipped_steps,
                                rollout_reward=float(np.mean([r.reward for r in rows])),
                                rollout_frame_reuses=self.buffer.frame_reuses,
                                training_frame_reuses=self.training_frame_reuses)
            if replay_loss is not None:
                self.metrics["success_loss"] = replay_loss
            if cfg.bc_coef:
                self.metrics["bc_loss"]=float((expert_sum/(optimizer_steps+skipped_steps)).item())
            if bank_grad_sum is not None:
                self.metrics["bank_grad_norm"]=float((bank_grad_sum/(optimizer_steps+skipped_steps)).item())
        except BaseException as exc:
            # A stop before the first optimizer step leaves the last completed
            # update checkpointable even when the save interval is > 1.
            self.failed = optimizer_started or not isinstance(exc, StopRequested)
            self.expert_stream=None
            raise
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.eval()
            self.discard()
        return dict(self.metrics)

    def status(self):
        return dict(config=asdict(self.config), collected=len(self.buffer.rows),
                    target=len(self.buffer.rows) if self.early_update else self.slots*self.config.horizon, buffer_bytes=self.buffer.nbytes,
                    buffer_device_bytes=self.buffer.device_nbytes,
                    updates=self.updates, trained_steps=self.trained_steps,
                    success_replay=self.success.status() if self.success is not None else None,
                    failed=self.failed, **self.metrics)
