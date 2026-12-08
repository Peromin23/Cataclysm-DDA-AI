"""Optional PyTorch tests for the restored CDDAAgent and its adapter."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
class ModelTests(unittest.TestCase):
    def test_original_architecture(self):
        import torch
        from cdda_agent import CDDAAgent
        model = CDDAAgent(num_actions=20).eval()
        with torch.inference_mode():
            logits, values = model(torch.zeros(2, 10, 3, 480, 640))
        self.assertEqual(tuple(logits.shape), (2, 20))
        self.assertEqual(tuple(values.shape), (2, 1))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(values).all())

    def test_manifest_and_adapter(self):
        from environment.model_adapter import ModelAdapter
        count = len(json.loads((AI / "config/actions.json").read_text(encoding="utf-8"))["actions"])
        adapter = ModelAdapter("cdda_agent:create_model", count, device="cpu")
        actions, values, log_probs = adapter.select(np.zeros((1, 10, 3, 480, 640), dtype=np.uint8))
        self.assertEqual(actions.shape, (1,))
        self.assertEqual(values.shape, (1,))
        self.assertEqual(log_probs.shape, (1,))
        self.assertTrue(0 <= actions[0] < count)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.isfinite(log_probs).all())


if __name__ == "__main__":
    unittest.main()
