"""Versioned, atomic training checkpoints. No serialized executable Python objects."""
import json
import os
from pathlib import Path
import random
import tempfile
import uuid
import zipfile
import math
import re
from .safe_io import require_plain
from dataclasses import asdict

import numpy as np


FORMAT = "cdda-ppo-checkpoint-v1"


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def architecture(factory, options):
    options = dict(options or {})
    if factory == "cdda_agent:create_model":
        options = dict(cnn_feature_size=256, gru_hidden_size=256, gru_num_layers=1,
                       adaptive_pool_size=(4,4), mlp_heads=False, multiscale=False,
                       memory_enabled=False,memory_slots=512,memory_dimension=256,memory_read_heads=1) | options
        if not options["memory_enabled"]:
            options.update(memory_slots=512,memory_dimension=256,memory_read_heads=1)
    return canonical(options)


def compatibility(metadata, portable=False):
    result = canonical(metadata)
    # Missing optional activity coefficients and explicit zero have identical semantics.
    if isinstance(result.get("rewards"), dict):
        for key in ["idle_limit","useful_bonus","kill_hostile","kill_neutral","kill_friendly","pulp_corpse","visit_new_tile","discover_new_tile","discover_overmap_tile","discover_location","craft_new_recipe","acquire_useful_item","complete_mission"]:
            if key in result["rewards"] and type(result["rewards"][key]) in (int,float) and result["rewards"][key] == 0:
                result["rewards"].pop(key)
    if "factory" in result:
        result["architecture"] = architecture(result["factory"], result.get("architecture"))
    if portable:
        for key in ("device_type","precision","slots"):
            result.pop(key,None)
        for entry in result.get("expert_dataset", []):
            if isinstance(entry,dict) and re.fullmatch(r"[a-f0-9]{64}", entry.get("sha256","")):
                entry.pop("path",None)
    return result


MAX_WEIGHT_BYTES=2*1024**3

def load_weights(torch,path):
    """Trusted artifacts only. Bounded ZIP, tensor-only unpickler, CPU mapping."""
    # GHSA-63cw-57p8-fm3p affects even weights_only=True through 2.9.1.
    version=re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[\w.-]+)?",str(torch.__version__))
    if version is None or tuple(map(int,version.groups()))<(2,10,0):
        raise ValueError("Checkpoint loading requires stable PyTorch >= 2.10.0; upgrade the runtime")
    path=require_plain(path)
    if not path.is_file() or not 0<path.stat().st_size<=MAX_WEIGHT_BYTES:
        raise ValueError("Invalid or oversized weight file (2 GiB limit)")
    if not zipfile.is_zipfile(path):
        raise ValueError("Only modern ZIP-format PyTorch checkpoints are supported")
    with zipfile.ZipFile(path) as z:
        entries=z.infolist()
        if len(entries)>100000 or len({e.filename for e in entries})!=len(entries) or sum(e.file_size for e in entries)>MAX_WEIGHT_BYTES:
            raise ValueError("Oversized or ambiguous PyTorch archive")
    return torch.load(path,map_location="cpu",weights_only=True)

def validate_model_state(torch,model,state,allowed_missing=()):
    if not isinstance(state,dict):
        raise ValueError("Invalid model state")
    expected=model.state_dict()
    if set(expected)-set(state)!=set(allowed_missing) or set(state)-set(expected):
        raise ValueError("Model state keys mismatch")
    for k,t in state.items():
        ref=expected[k]
        if (not torch.is_tensor(t) or t.layout!=torch.strided or t.is_quantized or t.shape!=ref.shape or
                t.dtype!=ref.dtype or not torch.isfinite(t).all()):
            raise ValueError("Invalid or nonfinite model tensor: "+k)

def validate_optimizer(torch,optimizer,state):
    # This project persists Adam. Reject corrupt moment arrays before loading.
    groups=state["param_groups"]
    if len(groups)!=len(optimizer.param_groups):
        raise ValueError("Optimizer parameter groups mismatch")
    expected={}
    for old,new in zip(groups,optimizer.param_groups):
        if len(old["params"])!=len(new["params"]):
            raise ValueError("Optimizer parameters mismatch")
        for idx,p in zip(old["params"],new["params"]):
            if type(idx) is not int or idx in expected:
                raise ValueError("Invalid optimizer parameter ID")
            expected[idx]=p
        if not math.isfinite(old["lr"]) or old["lr"]<=0:
            raise ValueError("Invalid optimizer learning rate")
    for idx,values in state["state"].items():
        if (type(idx) is not int or idx not in expected or not isinstance(values,dict)
                or not {"step", "exp_avg", "exp_avg_sq"} <= values.keys()):
            raise ValueError("Incomplete optimizer state")
        for key,t in values.items():
            if key not in ("step","exp_avg","exp_avg_sq","max_exp_avg_sq") or not torch.is_tensor(t) or t.layout!=torch.strided or not torch.isfinite(t).all():
                raise ValueError("Invalid optimizer tensor")
            if key=="step":
                if t.numel()!=1 or t.item()<0 or not float(t.item()).is_integer():
                    raise ValueError("Invalid optimizer step")
            elif t.shape!=expected[idx].shape or t.dtype!=expected[idx].dtype:
                raise ValueError("Invalid optimizer moment shape/dtype")
            elif key in ("exp_avg_sq","max_exp_avg_sq") and (t < 0).any():
                raise ValueError("Negative optimizer second moment")

def atomic_torch_save(torch, payload, path):
    path = Path(path).absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    require_plain(path.parent)
    if path.exists() or path.is_symlink():require_plain(path)
    fd, tmp = tempfile.mkstemp(prefix=".checkpoint-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return str(path)


class CheckpointManager:
    def __init__(self, directory, metadata, keep=5):
        if type(keep) is not int or keep < 1:
            raise ValueError("Invalid checkpoint retention")
        self.directory = Path(directory)
        self.metadata = canonical(metadata)
        self.keep = keep
        self.last_path = None
        self.initialized_from=None
        self.resume_rewards_changed = False

    @staticmethod
    def read(path, torch):
        data = load_weights(torch,path)
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError("Unsupported training checkpoint format")
        return data

    def save(self, trainer, session_rng, statistics, path=None):
        if trainer.failed:
            raise RuntimeError("Cannot checkpoint a failed optimizer update")
        torch = trainer.torch
        # The optimizer and policy are unchanged during a partial rollout.
        # Save their last consistent version, but deliberately omit rollout pixels.
        legacy = np.random.get_state()
        payload = dict(format=FORMAT, metadata=self.metadata, initialized_from=self.initialized_from,
                       ppo_config=asdict(trainer.config), model=trainer.model.state_dict(),
                       optimizer=trainer.optimizer.state_dict(), scaler=trainer.scaler.state_dict(),
                       updates=trainer.updates, trained_steps=trainer.trained_steps,
                       metrics=canonical(trainer.metrics), statistics=canonical(statistics),
                       discarded_rollout_steps=len(trainer.buffer.rows),
                       rng=dict(python=random.getstate(),
                                numpy_legacy=[legacy[0], legacy[1].tolist(), *legacy[2:]],
                                session=canonical(session_rng.bit_generator.state),
                                shuffle=canonical(trainer.rng.bit_generator.state),
                                torch_cpu=torch.get_rng_state(),
                                cuda=torch.cuda.get_rng_state_all() if trainer.adapter.device.type == "cuda" else []))
        automatic = path is None
        if automatic:
            path = self.directory / f"update-{trainer.updates:012d}-{uuid.uuid4().hex[:8]}.pt"
        path = Path(atomic_torch_save(torch, payload, path))
        self.last_path = str(path)
        if automatic:
            # Only automatic checkpoint names in this run's dedicated directory.
            # Filesystems can assign equal timestamps to consecutive saves.
            # Always retain this publication and never prune a named manual export.
            files = sorted((p for p in path.parent.glob("update-*.pt")
                            if p != path and re.fullmatch(r"update-\d{12}-[0-9a-f]{8}\.pt", p.name)
                            and p.is_file() and not p.is_symlink()),
                           key=lambda x: (x.stat().st_mtime_ns, x.name), reverse=True)
            for stale in files[self.keep-1:]:
                stale.unlink(missing_ok=True)
        return str(path)

    def restore(self, path, trainer, session_rng, *, portable=False, allow_reward_mismatch=False):
        if trainer.buffer.rows:
            raise RuntimeError("Restore requires an empty rollout")
        prepared = self.prepare_restore(path, trainer, portable, allow_reward_mismatch)
        return self.apply_restore(prepared, trainer, session_rng)

    def prepare_restore(self, path, trainer, portable=False, allow_reward_mismatch=False):
        """Check the file before a live rollback drops the current rollout or optimizer."""
        torch = trainer.torch
        data = self.read(path, torch)
        saved_meta = compatibility(data["metadata"], portable)
        current_meta = compatibility(self.metadata, portable)
        changed = sorted(k for k in saved_meta.keys() | current_meta.keys()
                         if k not in saved_meta or k not in current_meta or saved_meta[k] != current_meta[k])
        # Only the reward configuration is overridable, and only on explicit resume.
        reward_override = (allow_reward_mismatch is True and changed == ["rewards"]
                           and "rewards" in saved_meta and "rewards" in current_meta)
        if changed and not reward_override:
            message = "Checkpoint metadata mismatch: " + ", ".join(changed)
            if changed == ["rewards"]:
                message += (". Изменены награды. Для сохранения Adam и счётчиков включите "
                            "«Разрешить изменённые награды при Resume (на свой риск)» "
                            "на вкладке «Обучение PPO». Для нового оптимизатора используйте "
                            "«Запуск → Веса / checkpoint».")
            raise ValueError(message)
        if not portable and ({"discount_seconds": 0.0} | data["ppo_config"]) != asdict(trainer.config):
            raise ValueError("Checkpoint PPO settings mismatch")
        if any(type(data[k]) is not int or data[k] < 0 for k in ("updates", "trained_steps")):
            raise ValueError("Invalid training counters")
        rng = data["rng"]
        cuda = trainer.adapter.device.type == "cuda"
        matching_cuda = cuda and len(rng["cuda"]) == torch.cuda.device_count()
        if cuda and not matching_cuda and not portable:
            raise ValueError("Checkpoint CUDA RNG device count mismatch")
        validate_model_state(torch,trainer.model,data["model"])
        validate_optimizer(torch,trainer.optimizer,data["optimizer"])
        if not isinstance(data["statistics"],dict) or not isinstance(data["metrics"],dict):
            raise ValueError("Invalid training statistics")
        random.Random().setstate(rng["python"])
        legacy = rng["numpy_legacy"]
        np.random.RandomState().set_state((legacy[0],np.asarray(legacy[1],dtype=np.uint32),*legacy[2:]))
        for key in ("session","shuffle"):
            np.random.default_rng().bit_generator.state = rng[key]
        torch.Generator().set_state(rng["torch_cpu"])
        return data, str(Path(path).resolve()), portable, matching_cuda, reward_override

    def apply_restore(self, prepared, trainer, session_rng):
        if trainer.buffer.rows:
            raise RuntimeError("Restore requires an empty rollout")
        data, path, portable, matching_cuda, reward_override = prepared
        torch, rng = trainer.torch, data["rng"]
        cuda = trainer.adapter.device.type == "cuda"
        trainer.model.load_state_dict(data["model"], strict=True)
        trainer.optimizer.load_state_dict(data["optimizer"])
        # PyTorch moves Adam moment tensors to each parameter's device.
        # The requested learning rate wins over the saved parameter-group LR.
        if portable:
            for group in trainer.optimizer.param_groups:
                group["lr"] = trainer.config.learning_rate
        if trainer.scaler.is_enabled() and data["scaler"]:
            trainer.scaler.load_state_dict(data["scaler"])
        trainer.updates, trainer.trained_steps = data["updates"], data["trained_steps"]
        trainer.metrics = dict(data["metrics"])
        trainer.discard()
        random.setstate(rng["python"])
        legacy = rng["numpy_legacy"]
        np.random.set_state((legacy[0], np.asarray(legacy[1], dtype=np.uint32), *legacy[2:]))
        session_rng.bit_generator.state = rng["session"]
        trainer.rng.bit_generator.state = rng["shuffle"]
        torch.set_rng_state(rng["torch_cpu"])
        if matching_cuda:
            torch.cuda.set_rng_state_all(rng["cuda"])
        elif cuda:
            # There is no CUDA RNG history in a CPU checkpoint; seed a new stream.
            torch.cuda.manual_seed_all(torch.initial_seed())
        self.last_path = str(Path(path).resolve())
        self.resume_rewards_changed = reward_override
        return data["statistics"]
