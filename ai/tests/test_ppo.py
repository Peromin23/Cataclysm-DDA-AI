"""PPO math and tiny synthetic optimizer test; never launches CDDA."""
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.ppo import PPOConfig, RolloutBuffer, PPOTrainer, advantages


def info(step,episode=1):
    return dict(instance_id="1",generation_id="g",episode_id=episode,
                capture_profile_id="p",step_id=step)


class MathTests(unittest.TestCase):
    def test_gae_boundaries_and_storage(self):
        b=RolloutBuffer()
        x=np.zeros((3,1,2,2),np.uint8)
        y=x.copy(); y[-1]=1
        z=y.copy(); z[:-1]=y[1:]; z[-1]=2
        b.add(0,x,info(0),(y,1,False,False,info(1)),0,0.,0.)
        b.add(0,y,info(1),(z,2,False,True,info(2)),0,0.,0.)
        b.add(0,x,info(0,2),(y,9,True,False,info(1,2)),0,0.,0.)
        b.add(1,x,info(0),(y,7,True,False,info(1)),0,0.,0.)
        a,r=advantages(b.rows,[0,3,100,100],.9,.8)
        np.testing.assert_allclose(a,[1+.72*4.7,4.7,9,7])
        np.testing.assert_allclose(a,r)
        self.assertEqual(len(b.frames),5)
        np.testing.assert_array_equal(b.pixels([b.rows[1].window])[0],y)
        self.assertEqual(b.rows[2].next_window,())
    def test_config(self):
        for args in (dict(gamma=0),dict(epochs=0),dict(microbatch=17),dict(clip=1)):
            with self.assertRaises(ValueError):
                PPOConfig(**args)


@unittest.skipUnless(importlib.util.find_spec("torch"),"optional torch")
class OptimizerTests(unittest.TestCase):
    def test_tiny_training(self):
        import torch
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.actor=torch.nn.Linear(12,2)
                self.critic=torch.nn.Linear(12,1)
            def forward(self,x):
                x=x.flatten(1)
                return self.actor(x),self.critic(x)
        torch.manual_seed(7)
        model=Net()
        adapter=SimpleNamespace(torch=torch,model=model,device=torch.device("cpu"),
                                precision="fp32",clear_cache=lambda:None)
        trainer=PPOTrainer(adapter,PPOConfig(horizon=2,epochs=2,minibatch=2),1)
        x=np.zeros((3,1,2,2),np.uint8)
        y=x.copy(); y[-1]=255
        z=y.copy(); z[:-1]=y[1:]; z[-1]=100
        for step,obs,nxt,reward,done in ((0,x,y,1,False),(1,y,z,-2,True)):
            with torch.no_grad():
                logits,v=model(torch.from_numpy(obs[None]).float()/255)
                lp=torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([0]))
            trainer.record(0,obs,info(step),(nxt,reward,done,False,info(step+1)),0,v.item(),lp.item())
        before=[v.detach().clone() for v in model.parameters()]
        self.assertTrue(trainer.due)
        metrics=trainer.update()
        self.assertEqual(trainer.updates,1)
        self.assertEqual(trainer.trained_steps,2)
        self.assertEqual(metrics["optimizer_steps"],2)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,model.parameters())))
        self.assertFalse(trainer.buffer.rows)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))


if __name__=="__main__":
    unittest.main()
