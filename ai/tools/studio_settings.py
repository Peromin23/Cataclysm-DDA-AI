"""Versioned local UI settings and inexpensive configuration-only RAM estimates."""
from pathlib import Path
from types import SimpleNamespace
from environment.safe_io import read_json, atomic_json
from environment.memory_budget import estimate_memory
from environment.ppo import PPOConfig
from environment.frame_buffer import FRAME_BYTES, HISTORY, observation_shape
from math import prod


def load_settings(path, variables):
    if not Path(path).exists():
        return
    data=read_json(path)
    if not isinstance(data,dict) or data.get("version")!=1 or not isinstance(data.get("values"),dict):
        raise ValueError("Неподдерживаемый формат настроек Studio")
    for key,var in variables.items():
        value=data["values"].get(key)
        if type(value) is type(var.get()) and (not isinstance(value,str) or len(value)<=8192):
            var.set(value)


def save_settings(path,variables):
    atomic_json(path,dict(version=1,values={key:var.get() for key,var in variables.items()}))


def apply_world_mode(config, random_worlds):
    """Use one launch policy for interactive and queued training."""
    if random_worlds:
        config["seed_mode"] = "random"
    elif config.get("seed_mode", "random") == "random":
        config.update(seed_mode="sequence")
        config.setdefault("seed", 12345)


def forecast(slots,policy,ppo,model,replay,evaluation_slots=0, observation_height=480):
    if type(slots) is not int or not 1<=slots<=128:
        raise ValueError("Количество игр должно быть от 1 до 128")
    if policy=="manual":
        slots=1
    shape=observation_shape(observation_height)
    frame_bytes=prod(shape[1:])
    if policy!="training":
        return dict(typical_bytes=slots*(HISTORY+1)*frame_bytes,
                    upper_buffer_bytes=slots*(HISTORY+1)*frame_bytes,slots=slots,evaluation_slots=0)
    config=PPOConfig(**ppo)
    if int(model['gru_hidden_size']) not in (128,256,512,1024):
        raise ValueError('Некорректный размер GRU для профиля Studio')
    if model['memory_enabled'] and (not 1<=int(model['memory_slots'])<=2048 or not 1<=int(model['memory_dimension'])<=512):
        raise ValueError('Некорректный размер банка памяти')
    if not 0<=evaluation_slots<=128:
        raise ValueError('Некорректное число игр оценки')
    gru=SimpleNamespace(num_layers=1,hidden_size=int(model["gru_hidden_size"]))
    bank=SimpleNamespace(slots=int(model["memory_slots"]),dimension=int(model["memory_dimension"])) if model["memory_enabled"] else None
    net=SimpleNamespace(temporal=SimpleNamespace(gru=gru),memory_bank=bank)
    n=int(replay["frames"]) if replay["enabled"] else 0
    if not 0<=n<=256:
        raise ValueError("Некорректное число кадров Replay")
    b=estimate_memory(slots,config,SimpleNamespace(recurrent=True,model=net,observation_shape=shape),n)
    b.update(slots=slots,evaluation_slots=evaluation_slots)
    return b
