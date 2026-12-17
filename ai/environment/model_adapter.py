"""Trusted external PyTorch model adapter. Model receives pixels only."""
import importlib
import numpy as np

from .checkpoint import FORMAT, architecture, load_weights, validate_model_state
from .env import load_manifest
from .frame_buffer import SHAPE, immutable_bytes, OBSERVATION_SHAPES, FRAME_SHAPES


def _parts(state):
    return state if isinstance(state,tuple) else (state,)


def _pack(parts):
    return tuple(parts) if len(parts)>1 else parts[0]


def _clone(state):
    return _pack([x.clone() for x in _parts(state)])


def _slice(state,i):
    return _pack([x[:,i:i+1].clone() for x in _parts(state)])


def _cat(states,torch):
    return _pack([torch.cat(xs,dim=1) for xs in zip(*map(_parts,states))])


class ModelAdapter:
    def __init__(self, factory, action_count, device="auto", checkpoint=None, seed=123, *, cache=False, deduplicate=False, precision="fp32", max_frames=0, model_options=None):
        import torch
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        torch.manual_seed(seed)
        module, sep, name = factory.partition(":")
        if not sep or not module or not name:
            raise ValueError("Model factory must be module:function")
        self.model = getattr(importlib.import_module(module), name)(action_count, **(model_options or {})).to(self.device)
        self.bank_enabled = getattr(self.model,'memory_bank',None) is not None
        self.action_input = hasattr(self.model,'action_embedding')
        if checkpoint:
            # Full checkpoints can also initialize a fresh policy. Never restore
            # optimizer/counters through this path; never unpickle executable code.
            payload = load_weights(torch,checkpoint)
            if isinstance(payload,dict) and payload.get("format") == FORMAT:
                meta = payload["metadata"]
                source=architecture(factory,meta.get("architecture"))
                target=architecture(factory,model_options)
                def base(a):
                    return {k:v for k,v in a.items() if not k.startswith("memory_")}
                adding_bank=(factory=="cdda_agent:create_model" and self.bank_enabled
                             and not source.get("memory_enabled",False) and base(source)==base(target))
                if (meta.get("factory") != factory
                        or (source != target and not adding_bank)
                        or meta.get("manifest_hash") != load_manifest()[2]
                        or tuple(meta.get("observation_shape", ())) not in OBSERVATION_SHAPES):
                    raise ValueError("Checkpoint weights incompatible with model or action manifest")
                payload = payload["model"]
            # Only the explicit upgrade from a complete base state is allowed.
            if not isinstance(payload,dict):
                raise ValueError("Invalid weights")
            expected=set(self.model.state_dict())
            supplied=set(payload)
            bank_keys={k for k in expected if k.startswith("memory_bank.")}
            action_keys={k for k in expected if k.startswith(("action_embedding.","action_projection."))}
            missing=expected-supplied
            allowed=[set(),bank_keys,action_keys,bank_keys|action_keys]
            if missing and missing in allowed and not supplied-expected:
                validate_model_state(torch,self.model,payload,missing)
                result=self.model.load_state_dict(payload,strict=False)
                if set(result.missing_keys)!=missing or result.unexpected_keys:
                    raise ValueError("Incomplete base weights")
            else:
                validate_model_state(torch,self.model,payload)
                self.model.load_state_dict(payload,strict=True)
        self.model.eval()
        self.action_count = action_count
        self.recurrent = all(callable(getattr(self.model, k, None)) for k in
                             ("initial_hidden", "recurrent_features", "encode_frames"))
        self._memory = {}
        self._cpu_memory = {}
        self._revision = 0
        self.configure(cache=cache, deduplicate=deduplicate, precision=precision, max_frames=max_frames)

    def configure(self, *, cache=False, deduplicate=False, precision="fp32", max_frames=0):
        if precision == "auto":
            precision = "fp16" if self.device.type == "cuda" else "fp32"
        if precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("Invalid precision")
        if precision != "fp32" and self.device.type != "cuda":
            raise ValueError("AMP requires CUDA")
        if precision == "bf16" and not self.torch.cuda.is_bf16_supported():
            raise ValueError("BF16 not supported")
        if type(max_frames) is not int or max_frames < 0:
            raise ValueError("Invalid microbatch size")
        self.split = all(callable(getattr(self.model, k, None)) for k in ("encode_frames", "predict_from_features"))
        if (cache or deduplicate or max_frames) and not self.split:
            raise ValueError("Model does not support split encoder")
        self.cache, self.deduplicate = cache, deduplicate
        self.precision, self.max_frames = precision, max_frames
        self.clear_cache()

    def clear_cache(self):
        self._windows = {}
        self._frame_cache = {}
        self._revision += 1
        self.encoded_frames = 0

    def reset_memory(self):
        self._memory.clear()
        self._cpu_memory.clear()
        self.clear_cache()

    @staticmethod
    def _identity(info):
        return tuple(info[k] for k in ("instance_id", "generation_id", "episode_id", "capture_profile_id"))

    def prepare_transition_memory(self, infos):
        if not self.recurrent:
            return
        self._cpu_memory.clear()
        keys = [self._identity(i) for i in infos]
        entries = [self._memory[k] for k in keys]
        if any(e['step']!=i['step_id'] for e,i in zip(entries,infos)):
            raise ValueError('Recurrent action identity mismatch')
        # One transfer for all slots and both GRU states, not 2*N synchronizations.
        with self.torch.inference_mode():
            data = self.torch.stack([self.torch.stack([_parts(e[x])[0][:,0] for x in ('before','after')]) for e in entries]).float().cpu().numpy()
        self._cpu_memory = {k:(e['step'],data[i]) for i,(k,e) in enumerate(zip(keys,entries))}

    def transition_memory(self, info):
        entry = self._memory[self._identity(info)]
        if entry["step"] != info["step_id"]:
            raise ValueError("Recurrent action identity mismatch")
        cached=self._cpu_memory.get(self._identity(info))
        if cached is not None and cached[0]==info['step_id']:
            return tuple(cached[1])
        return tuple(_parts(h)[0][:,0].float().cpu().numpy().copy() for h in (entry["before"],entry["after"]))

    def transition_bank(self,info,*,before,after):
        entry=self._memory[self._identity(info)]
        if entry["step"]!=info["step_id"] or not self.bank_enabled:
            raise ValueError("Bank snapshot identity mismatch")
        def copy(which,enabled):
            return entry[which][1][:,0].float().cpu().numpy().copy() if enabled else None
        return copy("before",before),copy("after",after)

    def transition_bank_deferred(self, info, *, before, after, truncated):
        """Keep the live tail on device; copy only segment starts/truncations."""
        entry=self._memory[self._identity(info)]
        if entry["step"]!=info["step_id"] or not self.bank_enabled:
            raise ValueError("Bank snapshot identity mismatch")
        start=entry["before"][1][:,0].float().cpu().numpy().copy() if before else None
        tail=entry["after"][1][:,0].detach() if after else None
        if tail is not None and truncated:
            tail=tail.float().cpu().numpy().copy()
        return start,tail

    def gru_diagnostics(self):
        # Called at persistent history sampling frequency, never every action.
        if not self.recurrent or not self._memory:
            return {}
        with self.torch.inference_mode():
            states=[entry["after"][0] if self.bank_enabled else entry["after"] for entry in self._memory.values()]
            h=self.torch.cat([s.float().reshape(-1) for s in states])
            if not h.numel():
                return {}
            rms,saturated=self.torch.stack((h.square().mean().sqrt(),(h.abs()>=.95).float().mean())).cpu().tolist()
            return dict(gru_rms=rms,gru_saturation=saturated)

    def memory_diagnostics(self,info,*,include_cells=False):
        if not self.bank_enabled:
            return None
        entry=self._memory.get(self._identity(info))
        if entry is None or entry["step"] not in (info["step_id"],info["step_id"]-1):
            return None
        diag=entry.get("diagnostics")
        if diag is None:
            return None
        with self.torch.inference_mode():
            result=dict(step=entry["step"],slots=int(diag["occupancy"].numel()),
                        occupied=float(diag["occupancy"].sum().item()),
                        active=int((diag["occupancy"]>=.05).sum().item()),
                        read_gate=float(diag["read_gate"].item()),
                        write_gate=float(diag["write_gate"].item()),
                        residual_ratio=float((diag["residual_norm"]/diag["hidden_norm"].clamp_min(1e-8)).item()),
                        effective_read=float(diag["read"].sum().item()))
            if include_cells:
                result.update({k:diag[k].float().cpu().tolist() for k in ("occupancy","read","write")})
            return result

    def _predict_recurrent(self, pixels, infos):
        torch = self.torch
        self._cpu_memory.clear()
        keys = [self._identity(info) for info in infos] if infos is not None else list(range(len(pixels)))
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate recurrent slot identity")
        prior = self._memory if infos is not None else {}
        next_memory, logits, values = {}, [None]*len(keys), [None]*len(keys)
        pending, inputs, hidden, frame_ids, unique, features = [], [], [], [], {}, []
        prev_actions=[]
        for i,key in enumerate(keys):
            step = infos[i]["step_id"] if infos is not None else 0
            old = prior.get(key)
            previous=int(infos[i].get("previous_action",-1)) if infos is not None else -1
            if not -1<=previous<self.action_count or (step==0 and previous!=-1):
                raise ValueError("Invalid previous action")
            rgb = pixels[i]
            raw = immutable_bytes(rgb) or rgb.tobytes()
            if old is not None and step == old["step"]:
                if raw != old["raw"] or previous!=old.get("previous_action",-1):
                    raise ValueError("Changed pixels for the same recurrent step")
                if old["revision"] == self._revision:
                    next_memory[key] = old
                    logits[i], values[i] = old["logits"], old["value"]
                    continue
                h = old["before"]
            elif old is not None and step == old["step"]+1:
                h = old["after"]
            else:
                h = self.model.initial_hidden(1)
            cached = self._frame_cache.get(key) if self.cache and infos is not None else None
            if cached is not None and cached[0] == raw:
                z, index = cached[1], None
            else:
                z = None
                index = unique.get(raw) if self.deduplicate else None
                if index is None:
                    index = len(inputs)
                    inputs.append(rgb)
                    if self.deduplicate:
                        unique[raw] = index
            pending.append((i,key,step,raw))
            hidden.append(h)
            prev_actions.append(previous)
            frame_ids.append(index)
            features.append(z)
        if pending:
            encoded = self._encode(inputs) if inputs else None
            z = torch.stack([encoded[j] if j is not None else f for j,f in zip(frame_ids,features)])
            kwargs=dict(previous_actions=torch.tensor(prev_actions,device=self.device).reshape(-1,1)) if self.action_input else {}
            out,val,after = self.model.recurrent_features(z.unsqueeze(1),_cat(hidden,torch),**kwargs)
            for j,(i,key,step,raw) in enumerate(pending):
                logits[i],values[i] = out[j,0],val[j,0]
                next_memory[key] = dict(step=step,raw=raw,previous_action=prev_actions[j],before=_clone(hidden[j]),
                                        after=_slice(after,j),logits=logits[i],value=values[i],
                                        revision=self._revision)
                if not self.bank_enabled:
                    old=prior.get(key)
                    recent=list(old.get("recent",())) if old is not None and step in (old["step"],old["step"]+1) else []
                    recent=[r for r in recent if r[0]<step]
                    recent.append((step,raw,prev_actions[j],next_memory[key]["before"]))
                    next_memory[key]["recent"]=recent[-8:]
                    next_memory[key]["frame_shape"]=pixels[i].shape
                if self.bank_enabled:
                    diag=self.model.memory_bank.last_diagnostics
                    if diag is not None:
                        next_memory[key]["diagnostics"]={k:v[j].clone() for k,v in diag.items()}
                if self.cache and infos is not None:
                    self._frame_cache[key]=(raw,z[j].clone())
        logits,values=torch.stack(logits).float(),torch.stack(values).float()
        if logits.shape != (len(keys),self.action_count) or values.shape not in ((len(keys),),(len(keys),1)):
            raise ValueError("Unexpected recurrent output shape")
        finite = [torch.isfinite(logits).all(),torch.isfinite(values).all()]
        finite.extend(torch.isfinite(part).all() for e in next_memory.values() for part in _parts(e["after"]))
        if not torch.stack(finite).all():
            raise ValueError("Nonfinite recurrent model output")
        if infos is not None:
            self._memory=next_memory
            self._frame_cache={k:v for k,v in self._frame_cache.items() if k in next_memory}
        return logits,values

    def refresh_after_update(self):
        """Bounded GRU burn-in using the new encoder/GRU at the PPO boundary.
        Preserve an older anchor rather than resetting an entire episode.
        The optional differentiable memory bank keeps its existing semantics.
        """
        if not self.recurrent or self.bank_enabled:
            return
        torch=self.torch
        with torch.inference_mode(), torch.autocast(device_type=self.device.type,
                dtype=torch.bfloat16 if self.precision=="bf16" else torch.float16,
                enabled=self.precision!="fp32"):
            for entry in self._memory.values():
                recent=entry.get("recent",())
                if not recent:
                    continue
                frames=[np.frombuffer(r[1],np.uint8).reshape(entry["frame_shape"]) for r in recent]
                features=self._encode(frames)
                state=recent[0][3]
                refreshed=[]
                for i,(step,raw,action,_) in enumerate(recent):
                    before=_clone(state)
                    kwargs=dict(previous_actions=torch.tensor([[action]],device=self.device)) if self.action_input else {}
                    logits,value,state=self.model.recurrent_features(features[i:i+1].unsqueeze(0),state,**kwargs)
                    refreshed.append((step,raw,action,before))
                if not all(torch.isfinite(t).all() for t in (logits,value,*_parts(state))):
                    raise ValueError("Nonfinite GRU burn-in")
                entry.update(before=refreshed[-1][3],after=_clone(state),logits=logits[0,0],
                             value=value[0,0],revision=self._revision,recent=refreshed)
        self._cpu_memory.clear()

    def _encode(self, frames):
        torch = self.torch
        limit = self.max_frames or len(frames)
        parts = []
        for start in range(0, len(frames), limit):
            x = torch.from_numpy(np.stack(frames[start:start+limit])).to(self.device, dtype=torch.float32).div_(255)
            parts.append(self.model.encode_frames(x))
        self.encoded_frames += len(frames)
        return torch.cat(parts, dim=0)

    def predict(self, pixels, infos=None):
        torch = self.torch
        full_history = pixels.ndim == 5 and pixels.shape[1:] in OBSERVATION_SHAPES
        latest_only = self.recurrent and pixels.ndim == 4 and pixels.shape[1:] in FRAME_SHAPES
        if pixels.dtype != np.uint8 or not (full_history or latest_only) or not len(pixels):
            raise ValueError("Expected uint8 RGB observations in a supported resolution")
        if infos is not None and len(infos) != len(pixels):
            raise ValueError("Observation identity count mismatch")
        with torch.inference_mode(), torch.autocast(device_type=self.device.type,
                dtype=torch.bfloat16 if self.precision == "bf16" else torch.float16,
                enabled=self.precision != "fp32"):
            if self.recurrent:
                return self._predict_recurrent(pixels[:,-1] if full_history else pixels, infos)
            if not (self.cache or self.deduplicate or self.max_frames):
                logits, value = self.model(torch.from_numpy(pixels).to(self.device, dtype=torch.float32).div_(255))
                self.encoded_frames += len(pixels)*10
            else:
                pending, locations, windows, fresh = [], [], [], {}
                # Cache only the most recent accepted window per slot. The
                # session passes identities of observations, not attempted actions.
                for i, frames in enumerate(pixels):
                    info = infos[i] if infos is not None else None
                    key = tuple(info[k] for k in ("instance_id","generation_id","episode_id","capture_profile_id")) if info is not None else None
                    step = info["step_id"] if info is not None else None
                    old = self._windows.get(i) if self.cache and key is not None else None
                    z = [None]*10
                    if old is not None and old[0] == key:
                        if step == old[1]:
                            z = list(old[2])
                        elif step == old[1]+1:
                            z[:9] = list(old[2][1:])
                    for j in range(10):
                        if z[j] is not None:
                            continue
                        # Equality uses the actual RGB bytes, not a lossy hash.
                        identity = frames[j].tobytes() if self.deduplicate else None
                        if identity is not None and identity in fresh:
                            k = fresh[identity]
                        else:
                            k = len(pending)
                            pending.append(frames[j])
                            if identity is not None:
                                fresh[identity] = k
                        locations.append((i,j,k))
                    windows.append(z)
                if pending:
                    encoded = self._encode(pending)
                    for i,j,k in locations:
                        windows[i][j] = encoded[k]
                features = torch.stack([torch.stack(z) for z in windows])
                logits, value = self.model.predict_from_features(features)
                if self.cache and infos is not None:
                    self._windows = {i: (tuple(info[k] for k in ("instance_id","generation_id","episode_id","capture_profile_id")),
                        info["step_id"], features[i].clone()) for i,info in enumerate(infos)}
                else:
                    self._windows.clear()
            logits, value = logits.float(), value.float()
            b = len(pixels)
            if logits.shape != (b, self.action_count) or value.shape not in ((b,), (b, 1)):
                raise ValueError("Unexpected Actor/Critic output dimensions")
            if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
                raise ValueError("Model output not finite")
            return logits, value

    def select_latest(self, frames, infos=None, deterministic=False):
        if not self.recurrent or not frames or any(f.dtype!=np.uint8 or f.shape not in FRAME_SHAPES for f in frames):
            raise ValueError('Expected recurrent RGB frames')
        if infos is not None and len(infos)!=len(frames):
            raise ValueError('Observation identity count mismatch')
        torch=self.torch
        with torch.inference_mode(), torch.autocast(device_type=self.device.type,
                dtype=torch.bfloat16 if self.precision=='bf16' else torch.float16,
                enabled=self.precision!='fp32'):
            logits,value=self._predict_recurrent(frames,infos)
            return self._sample(logits,value,deterministic)

    def select(self, pixels, infos=None, deterministic=False):
        with self.torch.inference_mode():
            logits, value = self.predict(pixels, infos)
            return self._sample(logits,value,deterministic)

    def _sample(self, logits, value, deterministic):
        with self.torch.inference_mode():
            distribution = self.torch.distributions.Categorical(logits=logits)
            actions = logits.argmax(dim=-1) if deterministic else distribution.sample()
            packed = self.torch.stack((actions.float(), value.reshape(len(logits)),
                                       distribution.log_prob(actions))).cpu().numpy()
            return packed[0].astype(np.int64),packed[1],packed[2]
