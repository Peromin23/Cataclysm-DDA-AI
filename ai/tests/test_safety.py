"""Regression tests for malicious/corrupt input and destructive operations.
No game, GUI or CUDA needed.
"""
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
import sys
import zipfile
import warnings
import importlib.util
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.safe_io import DataRootLease,atomic_json,load_npz,read_json
from environment.library import cleanup,cleanup_candidates,delete_demo,delete_world
from environment.experiment_queue import ExperimentQueue


class SafeIOTests(unittest.TestCase):
    def test_exclusive_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=DataRootLease(tmp)
            try:
                with self.assertRaises(RuntimeError):DataRootLease(tmp)
            finally:a.close()
            b=DataRootLease(tmp)
            b.close()

    def test_npz_header_checked_before_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bad.npz"
            stream=io.BytesIO()
            np.lib.format.write_array_header_1_0(stream,dict(descr="|u1",fortran_order=False,shape=(2**40,)))
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("x.npy",stream.getvalue())
            with self.assertRaises(ValueError):
                load_npz(p,{"x":lambda s,d:True},1024)
            np.savez_compressed(p,x=np.arange(12,dtype=np.int64).reshape(3,4),text=np.array("hello"))
            data=load_npz(p,{"x":lambda s,d:s==(3,4) and d==np.int64,
                             "text":lambda s,d:s==() and d.kind=="U"},4096)
            np.testing.assert_array_equal(data["x"],np.arange(12).reshape(3,4))
            self.assertEqual(data["text"].item(),"hello")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",UserWarning)
                with zipfile.ZipFile(p,"a") as z:z.writestr("x.npy",b"bad")
            with self.assertRaises(ValueError):load_npz(p,{"x":lambda s,d:True,"text":lambda s,d:True},4096)

    def test_json_and_linked_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=root/"data.json"
            atomic_json(p,{"n":1})
            self.assertEqual(read_json(p),{"n":1})
            p.write_text('{"n":NaN}',encoding="utf-8")
            with self.assertRaises(ValueError):read_json(p)
            p.write_text('{"n":1e999}',encoding="utf-8")
            with self.assertRaises(ValueError):read_json(p)
            p.write_text('{"n":1,"n":2}',encoding="utf-8")
            with self.assertRaises(ValueError):read_json(p)
            outside=root/"external";outside.mkdir()
            (outside/"keep.txt").write_text("protected")
            link=root/"demos"
            try:link.symlink_to(outside,target_is_directory=True)
            except OSError:self.skipTest("Symlinks not available on this runner")
            with self.assertRaises(ValueError):atomic_json(link/"bad.json",{})
            with self.assertRaises(ValueError):delete_demo(link/"keep.txt",root)
            self.assertTrue((outside/"keep.txt").is_file())
            self.assertFalse((outside/"bad.json").exists())

    def test_cleanup_preview_invalidated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            d=root/"checkpoints"/"run";d.mkdir(parents=True)
            files=[d/f"update-{i:012d}-aaaaaaaa.pt" for i in range(3)]
            import os
            for i,f in enumerate(files):
                f.write_bytes(b"x");os.utime(f,(100+i,100+i))
            plan=cleanup_candidates(root,keep=1)
            with self.assertRaises(ValueError):cleanup(root,keep=1,protected=[files[0]],expected=plan)
            self.assertTrue(all(f.exists() for f in files))

    def test_corrupt_queue_preserved_and_config_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            q=ExperimentQueue(root/"experiments")
            reward=root/"reward.json"
            atomic_json(reward,{"health":1})
            job=q.add("safe",{"config":{"reward_config":str(reward)}},1)
            atomic_json(reward,{"health":2})
            self.assertEqual(job["frozen_configs"]["reward_config"],{"health":1})
            bad=dict(job,id="../outside")
            atomic_json(q.path,[bad])
            old=q.path.read_bytes()
            q2=ExperimentQueue(q.root)
            self.assertTrue(q2.error)
            with self.assertRaises(RuntimeError):q2.add("new",{"config":{}},1)
            self.assertEqual(q.path.read_bytes(),old)


@unittest.skipUnless(importlib.util.find_spec("torch"),"optional torch")
class TensorSafetyTests(unittest.TestCase):
    def test_vulnerable_runtime_rejected_before_loading(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from environment.checkpoint import load_weights
        for version in ('2.7.1+cpu','2.9.1','2.10.0rc1'):
            fake=SimpleNamespace(__version__=version,load=Mock())
            with self.assertRaisesRegex(ValueError,'upgrade the runtime'):
                load_weights(fake,'not-opened.pt')
            fake.load.assert_not_called()

    def test_reject_nonfinite_and_nonzip(self):
        import torch
        from environment.checkpoint import validate_model_state,load_weights
        m=torch.nn.Linear(2,1)
        state={k:v.clone() for k,v in m.state_dict().items()}
        state["weight"][0,0]=float("nan")
        with self.assertRaises(ValueError):validate_model_state(torch,m,state)
        self.assertTrue(torch.isfinite(m.weight).all())
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"legacy.pt"
            torch.save(state,p,_use_new_zipfile_serialization=False)
            with self.assertRaises(ValueError):load_weights(torch,p)
            torch.save(m.state_dict(),p)
            validate_model_state(torch,m,load_weights(torch,p))


if __name__=="__main__":
    unittest.main()
