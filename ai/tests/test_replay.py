import tempfile
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.replay import ReplayRecorder, load_replay


class ReplayTests(unittest.TestCase):
    def test_terminal_and_retention(self):
        with tempfile.TemporaryDirectory() as directory:
            r=ReplayRecorder(directory,frames=2,keep=1)
            x=np.zeros((2,3,4,4),np.uint8)
            y=x.copy(); y[-1]=1
            base=dict(episode_id=1,generation_id="g",capture_profile_id="p")
            self.assertIsNone(r.record(0,x,(y,0,False,False,dict(base,step_id=1)),0,"A",1))
            p=r.record(0,y,(y,-100,True,False,dict(base,step_id=2,reason="crash",synthetic_terminal=True)),1,"B",1)
            frames,meta=load_replay(p)
            self.assertEqual(len(frames),2)
            self.assertIn("crash",meta["tags"])
            self.assertTrue(meta["events"][-1]["synthetic_terminal"])
            r.reset(0)
            p2=r.record(0,x,(y,-100,True,False,dict(base,step_id=1,reason="death")),0,"A",2)
            frames,meta=load_replay(p2)
            self.assertEqual(len(frames),2)
            self.assertTrue(meta["events"][-1]["observation_after_action"])
            self.assertEqual(len(list(Path(directory).glob("replay-*.npz"))),1)
