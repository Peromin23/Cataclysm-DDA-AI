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

    def test_stateful_equivalence_and_reset(self):
        import torch
        from environment.model_adapter import ModelAdapter
        a = ModelAdapter("cdda_agent:create_model",20,device="cpu",cache=True,
                         deduplicate=True,max_frames=2)
        pixels=np.zeros((2,10,3,480,640),dtype=np.uint8)
        infos=[dict(instance_id=str(i),generation_id="g",episode_id=1,
                    capture_profile_id="p",step_id=0) for i in range(2)]
        h=None
        for step in range(3):
            pixels[0,-1]=step
            pixels[1,-1]=step+7
            for info in infos:
                info["step_id"]=step
            with torch.inference_mode():
                logits,value,h=a.model.forward_step(torch.from_numpy(pixels[:,-1]).float()/255,h)
            actual=a.predict(pixels,infos)
            torch.testing.assert_close(actual[0],logits,atol=1e-5,rtol=1e-4)
            torch.testing.assert_close(actual[1],value,atol=1e-5,rtol=1e-4)
            for i,info in enumerate(infos):
                np.testing.assert_allclose(a.transition_memory(info)[1],h[:,i].cpu().numpy(),atol=1e-5)
        count=a.encoded_frames
        a.predict(pixels,infos)
        self.assertEqual(a.encoded_frames,count)
        a.clear_cache()
        infos[0].update(episode_id=2,step_id=0)
        infos[1]["step_id"]=3
        a.predict(pixels,infos)
        np.testing.assert_allclose(a.transition_memory(infos[0])[0],0)
        np.testing.assert_allclose(a.transition_memory(infos[1])[0],h[:,1].cpu().numpy(),atol=1e-5)
        a.reset_memory()
        a.predict(pixels,infos)
        np.testing.assert_allclose(a.transition_memory(infos[1])[0],0)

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
