"""Test benchmark validation/report logic without starting the real game."""
import argparse
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import benchmark as b


def info(step=0):
    return dict(instance_id="15001",generation_id="g",episode_id=1,step_id=step,
                input_source="ai" if step else "initial",capture_profile_id="test",reward_version="v1",
                game_elapsed_seconds=1, reward_breakdown=dict(state=.25,change=0,event=0,survival=0))


class BenchmarkTests(unittest.TestCase):
    def test_fifo_and_breakdown(self):
        first=np.zeros(b.SHAPE,dtype=np.uint8)
        b.initial_check(first,info())
        new=first.copy()
        new[-1]=1
        b.transition_check(first,new,info(),info(1),.25)
        with self.assertRaises(AssertionError):
            b.transition_check(first,new,info(),info(1),1)
        new[0]=1
        with self.assertRaises(AssertionError):
            b.transition_check(first,new,info(),info(1),.25)

    def test_identity_validation(self):
        old=np.zeros(b.SHAPE,dtype=np.uint8)
        for key in ("episode_id","step_id","generation_id","instance_id","capture_profile_id"):
            i=info(1)
            i[key]="wrong"
            with self.assertRaises(AssertionError):
                b.transition_check(old,old,info(),i,.25)

    def test_report_and_statistics(self):
        self.assertIsNone(b.stats([]))
        self.assertEqual(b.stats([1,2,3])["median"],2)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"report.html"
            b.report(p,[dict(label="<script>",status="passed",steps=1,steps_per_sec=1,batch_ms=None,resources=[])])
            out=p.read_text(encoding="utf-8")
            self.assertIn("CDDA AI Benchmark",out)
            self.assertIn("\\u003cscript>",out)
            self.assertIn("timeline",out)

    def test_mock_trial(self):
        class Env:
            num_envs=1
            action_space=type("Space",(),{"n":136})()
            def reset(self):
                self.step_id=0
                self.batch=np.zeros((1,)+b.SHAPE,dtype=np.uint8)
                return self.batch.copy(),[info()]
            def step(self,actions):
                self.step_id+=1
                self.batch[:,:-1]=self.batch[:,1:]
                self.batch[:,-1]=self.step_id
                return self.batch.copy(),np.array([.25]),[False],[False],[info(self.step_id)]
        class Manager:
            def __init__(self,cfg): self.vector_env=Env()
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def snapshot(self): return [{"rss_bytes":1024,"cpu_percent":1}]
        with tempfile.TemporaryDirectory() as d, patch.object(b,"InstanceManager",Manager),patch.object(b,"gpu_sample",return_value=None):
            root=Path(d)
            p=root/"profile.json"
            p.write_text("{}")
            args=argparse.Namespace(profile="performance",steps=2,duration=None,action_seed=123,model=None)
            cfg=dict(instance_count=1,frame_source="ascii",offscreen=True,character_profile=p,reward_config=p)
            summary,_=b.trial(args,cfg,root/"trial","fake")
            self.assertEqual(summary["status"],"passed")
            self.assertEqual(summary["steps"],2)
            self.assertEqual(summary["checks"]["natural_death_or_truncation"],"not exercised")
            self.assertTrue((root/"trial"/"performance.csv").exists())


if __name__=="__main__":
    unittest.main()
