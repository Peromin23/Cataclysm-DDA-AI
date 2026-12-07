"""Keep the low-level protocol importable without optional NumPy."""
from .protocol import BridgeClient, BridgeError

__all__ = ["CDDAEnv", "BridgeClient", "BridgeError", "VectorCDDAEnv", "VectorError"]


def __getattr__(name):
    if name == "CDDAEnv":
        from .env import CDDAEnv
        return CDDAEnv
    if name in ("VectorCDDAEnv", "VectorError"):
        from . import vector_env
        return getattr(vector_env, name)
    raise AttributeError(name)
