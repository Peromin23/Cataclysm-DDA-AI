"""Trusted external PyTorch model adapter. Model receives pixels only."""
import importlib
import numpy as np


class ModelAdapter:
    def __init__(self, factory, action_count, device="auto", checkpoint=None, seed=123):
        import torch
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        torch.manual_seed(seed)
        module, sep, name = factory.partition(":")
        if not sep or not module or not name:
            raise ValueError("Model factory must be module:function")
        self.model = getattr(importlib.import_module(module), name)(action_count).to(self.device)
        if checkpoint:
            # Load only a weights state_dict; do not unpickle arbitrary objects.
            self.model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True))
        self.model.eval()
        self.action_count = action_count

    def select(self, pixels):
        torch = self.torch
        if pixels.dtype != np.uint8 or pixels.ndim != 5 or pixels.shape[1:] != (10, 3, 480, 640):
            raise ValueError("Expected uint8 B x 10 x 3 x 480 x 640")
        with torch.inference_mode():
            obs = torch.from_numpy(pixels).to(self.device, dtype=torch.float32).div_(255)
            logits, value = self.model(obs)
            b = len(pixels)
            if logits.shape != (b, self.action_count) or value.shape not in ((b,), (b, 1)):
                raise ValueError("Unexpected Actor/Critic output dimensions")
            if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
                raise ValueError("Model output not finite")
            distribution = torch.distributions.Categorical(logits=logits)
            actions = distribution.sample()
            return (actions.cpu().numpy(), value.reshape(b).cpu().numpy(),
                    distribution.log_prob(actions).cpu().numpy())
