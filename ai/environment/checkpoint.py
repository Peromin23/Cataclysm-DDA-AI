"""Versioned, atomic training checkpoints. No serialized executable Python objects."""
import json
import os
from pathlib import Path
import random
import tempfile
import uuid
from dataclasses import asdict

import numpy as np


FORMAT = "cdda-ppo-checkpoint-v1"


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def architecture(factory, options):
    options = dict(options or {})
    if factory == "cdda_agent:create_model":
        options = dict(cnn_feature_size=256, gru_hidden_size=256, gru_num_layers=1,
                       adaptive_pool_size=(4,4), mlp_heads=False,
                       memory_enabled=False,memory_slots=512,memory_dimension=256,memory_read_heads=1) | options
        if not options["memory_enabled"]:
            options.update(memory_slots=512,memory_dimension=256,memory_read_heads=1)
    return canonical(options)


def compatibility(metadata, portable=False):
    result = canonical(metadata)
    if "factory" in result:
        result["architecture"] = architecture(result["factory"], result.get("architecture"))
    if portable:
        for key in ("device_type","precision","slots"):
            result.pop(key,None)
    return result


def atomic_torch_save(torch, payload, path):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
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

    @staticmethod
    def read(path, torch):
        data = torch.load(path, map_location="cpu", weights_only=True)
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
            files = sorted(self.directory.glob("update-*.pt"),
                           key=lambda x: (x.stat().st_mtime_ns, x.name), reverse=True)
            for stale in files[self.keep:]:
                if stale.resolve() != path:
                    stale.unlink()
        return str(path)

    def restore(self, path, trainer, session_rng, *, portable=False):
        if trainer.buffer.rows:
            raise RuntimeError("Restore requires an empty rollout")
        torch = trainer.torch
        data = self.read(path, torch)
        if compatibility(data["metadata"],portable) != compatibility(self.metadata,portable):
            raise ValueError("Checkpoint metadata mismatch (model, manifest, capture, rewards or device)")
        if not portable and data["ppo_config"] != asdict(trainer.config):
            raise ValueError("Checkpoint PPO settings mismatch")
        if any(type(data[k]) is not int or data[k] < 0 for k in ("updates", "trained_steps")):
            raise ValueError("Invalid training counters")
        rng = data["rng"]
        cuda = trainer.adapter.device.type == "cuda"
        matching_cuda = cuda and len(rng["cuda"]) == torch.cuda.device_count()
        if cuda and not matching_cuda and not portable:
            raise ValueError("Checkpoint CUDA RNG device count mismatch")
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
        return data["statistics"]
