import tempfile
import zlib
from unittest.mock import patch
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.replay import ReplayRecorder, load_replay, write_highlight_npz


class ReplayTests(unittest.TestCase):
    def test_catalog_includes_legacy_sessions_and_experiments(self):
        from environment.replay import session_replays
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            frames=np.zeros((2,3,4,4),np.uint8)
            paths=[]
            for base in ("checkpoints", "checkpoints/session", "experiments/job/checkpoints/session"):
                recorder=ReplayRecorder(root/base/"replays")
                info=dict(episode_id=1,generation_id="g",capture_profile_id="p",step_id=2,
                          reason="death", replay_run_id=base, replay_global_step=37)
                paths.append(recorder.record(0,frames,(frames,-1,True,False,info),0,"A",1))
            (root/"checkpoints/session/replays/replay-broken.npz").write_bytes(b"partial")
            rows=session_replays(root/"checkpoints",root/"experiments")
            self.assertCountEqual([row["path"] for row in rows],paths)
            self.assertTrue(all(row["global_step"]==37 for row in rows))
            self.assertEqual(len(session_replays(root/"checkpoints")),2)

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

    def test_native_highlight_roundtrip_and_source_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            r=ReplayRecorder(directory,frames=4)
            x=np.zeros((2,3,4,4),np.uint8)
            base=dict(episode_id=1,generation_id="g",capture_profile_id="ascii-rgb640x480-experimental")
            def record(step,source,w,h,value,reward=0,terminal=False):
                raw=np.full((h,w,3),value,np.uint8)
                return r.record(0,x,(x,reward,terminal,False,dict(base,step_id=step)),0,"A",step,
                                highlight=(source,w,h,zlib.compress(raw.tobytes(),1)))
            record(1,"ascii",640,480,3)
            record(2,"human",1280,720,7)
            p=record(3,"human",1280,720,9,30)
            frames,meta=load_replay(p)
            self.assertEqual(frames.shape,(2,3,720,1280))
            self.assertEqual(meta["highlight_source"],"human")
            self.assertEqual(meta["resolution"],[1280,720])
            self.assertEqual([e["step"] for e in meta["events"]],[2,3])
            self.assertTrue(np.all(frames[0]==7))
            self.assertTrue(np.all(frames[1]==9))
            p=record(4,"ascii",640,480,11,30)
            frames,meta=load_replay(p)
            self.assertEqual(frames.shape,(1,3,480,640))
            self.assertEqual(meta["highlight_source"],"ascii")
            self.assertTrue(np.all(frames==11))

    def test_highlight_memory_bound_and_missing_terminal(self):
        with tempfile.TemporaryDirectory() as directory:
            r=ReplayRecorder(directory,frames=8)
            x=np.zeros((2,3,4,4),np.uint8)
            raw=zlib.compress(bytes(640*480*3),1)
            base=dict(episode_id=1,generation_id="g",capture_profile_id="p")
            with patch("environment.replay.HIGHLIGHT_RING_BYTES",len(raw)*2):
                for i in range(4):
                    r.record(i%2,x,(x,0,False,False,dict(base,step_id=i+1)),0,"A",1,
                             highlight=("ascii",640,480,raw))
                self.assertLessEqual(r.highlight_bytes,len(raw)*2)
                p=r.record(1,x,(x,-100,True,False,dict(base,step_id=5,synthetic_terminal=True,reason="crash")),0,"A",1)
                frames,meta=load_replay(p)
                self.assertTrue(meta["trigger_frame_missing"])
                self.assertTrue(meta["synthetic_terminal"])
                self.assertEqual(meta["events"][-1]["step"],4)
                r.reset(0)
                r.reset(1)
                self.assertEqual(r.highlight_bytes,0)

    def test_highlight_rejects_inflation_and_bad_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"bad.npz"
            meta=dict(format="cdda-replay-v3",highlight_source="human",resolution=[2,2],events=[{}])
            with p.open("wb") as stream:
                write_highlight_npz(stream,[zlib.compress(bytes(1000000),1)],meta)
            with self.assertRaises(ValueError):
                load_replay(p)
            meta["resolution"]=[1000000,1000000]
            with p.open("wb") as stream:
                write_highlight_npz(stream,[zlib.compress(bytes(12),1)],meta)
            with self.assertRaises(ValueError):
                load_replay(p)
