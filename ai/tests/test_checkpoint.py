"""Checkpoint round-trip on disposable tiny networks; no game or production weights."""
import importlib.util
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.checkpoint import CheckpointManager
from environment.ppo import PPOConfig, PPOTrainer


@unittest.skipUnless(importlib.util.find_spec("torch"),"optional torch")
class CheckpointTests(unittest.TestCase):
    def test_roundtrip_and_rotation(self):
        import torch
        def trainer():
            model=torch.nn.Linear(2,1)
            adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                    precision="fp32",clear_cache=lambda:None)
            return PPOTrainer(adapter,PPOConfig(),1)
        with tempfile.TemporaryDirectory() as tmp:
            a=trainer()
            a.optimizer.zero_grad()
            a.model(torch.ones(1,2)).sum().backward()
            a.optimizer.step()
            a.updates=3
            a.trained_steps=768
            a.metrics={"actor_loss":.1}
            rng=np.random.default_rng(42)
            meta={"manifest":"test","architecture":{"pool":(4,4)}}
            cm=CheckpointManager(tmp,meta,keep=2)
            cm.save(a,rng,{"total_steps":800})
            cm.save(a,rng,{"total_steps":800})
            saved=cm.save(a,rng,{"total_steps":800})
            self.assertEqual(len(list(Path(tmp).glob("update-*.pt"))),2)
            expected=(random.random(),np.random.random(),rng.random(),a.rng.random(),torch.rand(1))
            b=trainer()
            other=np.random.default_rng(9)
            stats=cm.restore(saved,b,other)
            self.assertEqual(stats,{"total_steps":800})
            self.assertEqual((b.updates,b.trained_steps),(3,768))
            self.assertEqual(b.metrics,a.metrics)
            for x,y in zip(a.model.parameters(),b.model.parameters()):
                torch.testing.assert_close(x,y)
            for x,y in zip(a.optimizer.state.values(),b.optimizer.state.values()):
                for key in x:
                    torch.testing.assert_close(x[key],y[key])
            actual=(random.random(),np.random.random(),other.random(),b.rng.random(),torch.rand(1))
            self.assertEqual(expected[:4],actual[:4])
            torch.testing.assert_close(expected[4],actual[4])
            with self.assertRaises(ValueError):
                CheckpointManager(tmp,{"manifest":"different"}).restore(saved,b,other)


if __name__=="__main__":
    unittest.main()
