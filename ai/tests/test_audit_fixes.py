import unittest
from types import SimpleNamespace
import numpy as np
from environment.ppo import advantages, PPOConfig
from environment.replay import ReplayRecorder, load_replay
from environment.frame_buffer import FrameBuffer, observation_shape
from pathlib import Path
import tempfile

class AuditTests(unittest.TestCase):
    def test_time_discount(self):
        r=SimpleNamespace(terminated=False,truncated=True,game_seconds=10,reward=1,value=0,slot=0,key=(0,),next_key=(1,))
        a,_=advantages([r],[2],.9,.95,2)
        self.assertAlmostEqual(a[0],1+2*.9**5)
        self.assertAlmostEqual(advantages([r],[2],.9,.95)[0][0],2.8)
        with self.assertRaises(ValueError): PPOConfig(discount_seconds=-1)

    def test_background_hd_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            shape=observation_shape(720)
            fifo=FrameBuffer(shape)
            fifo.reset(bytes(1280*720*3))
            obs=fifo.snapshot()
            r=ReplayRecorder(d,frames=2,background=True)
            r.record(0,obs,(obs,30.,False,False,dict(step_id=1,episode_id=1,generation_id='g',capture_profile_id='human-ultimate-rgb1280x720-v1')),0,'A',1.)
            r.close()
            p=next(Path(d).glob('replay-*.npz'))
            frames,_=load_replay(p)
            self.assertEqual(frames.shape,(2,3,720,1280))
            self.assertFalse(np.any(frames))

    def test_multiscale_shapes(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        from cdda_agent import CDDAAgent
        net=CDDAAgent(num_actions=7,adaptive_pool_size=(4,4),multiscale=True)
        a,v,h=net.forward_step(torch.zeros(1,3,96,128))
        self.assertEqual(tuple(a.shape),(1,7))
        (a.sum()+v.sum()).backward()
        self.assertIsNotNone(net.cnn.detail_projection[0].weight.grad)

if __name__=="__main__":
    unittest.main()
