"""Performance contracts: no game launch or large allocation."""
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from environment.frame_archive import write_delta_npz,decode_delta_frames
from environment.frame_buffer import FRAME_BYTES
from environment.memory_budget import estimate_memory,check_memory
from environment.ppo import PPOConfig
from environment.safe_io import load_npz


class PerformanceTests(unittest.TestCase):
    def test_exact_delta_roundtrip_and_compression(self):
        rng=np.random.default_rng(42)
        image=rng.integers(0,256,(3,100,100),dtype=np.uint8)
        frames=[image.copy() for _ in range(8)]
        frames[4][:,50:55,30:35]=0
        data=np.stack(frames)
        raw=io.BytesIO()
        np.savez_compressed(raw,frames=data,actions=np.arange(len(frames)))
        encoded=io.BytesIO()
        write_delta_npz(encoded,frames,actions=np.arange(len(frames)))
        self.assertLess(len(encoded.getvalue()),len(raw.getvalue())/2)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"test.npz"
            p.write_bytes(encoded.getvalue())
            result=load_npz(p,{"frames":lambda s,d:s==data.shape and d==np.uint8,
                               "actions":lambda s,d:s==(len(frames),) and d==np.int64},
                            data.nbytes+65536)
            np.testing.assert_array_equal(decode_delta_frames(result["frames"]),data)
            np.testing.assert_array_equal(result["actions"],np.arange(len(frames)))

    def test_memory_forecast(self):
        model=SimpleNamespace(recurrent=True,model=None)
        budget=estimate_memory(4,PPOConfig(horizon=256),model,32)
        self.assertEqual(budget["transitions"],1024)
        self.assertEqual(budget["rollout_bytes"],1028*FRAME_BYTES)
        self.assertGreaterEqual(budget["upper_buffer_bytes"],budget["typical_bytes"])
        self.assertGreater(estimate_memory(8,PPOConfig(),model)["typical_bytes"],budget["typical_bytes"])
        try:
            import psutil
        except ImportError:
            self.skipTest("psutil missing")
        with patch.object(psutil,"virtual_memory",return_value=SimpleNamespace(available=100*1024**2)):
            with self.assertRaises(MemoryError):
                check_memory(budget)
        with patch.object(psutil,"virtual_memory",return_value=SimpleNamespace(available=32*1024**3)):
            self.assertEqual(check_memory(budget)["available_bytes"],32*1024**3)


if __name__=="__main__":
    unittest.main()
