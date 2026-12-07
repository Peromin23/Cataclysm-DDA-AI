"""Keep the low-level protocol importable without optional NumPy."""
from .protocol import BridgeClient, BridgeError

__all__ = ["CDDAEnv", "BridgeClient", "BridgeError", "VectorCDDAEnv", "VectorError", "InstanceManager", "InstanceLost"]


def __getattr__(name):
    if name == "CDDAEnv":
        from .env import CDDAEnv
        return CDDAEnv
    if name in ("VectorCDDAEnv", "VectorError"):
        from . import vector_env
        return getattr(vector_env, name)
    if name in ("InstanceManager", "InstanceLost"):
        from . import instance_manager
        return getattr(instance_manager, name)
    raise AttributeError(name)
