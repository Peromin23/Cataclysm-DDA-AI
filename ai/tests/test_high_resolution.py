"""Native-size observation contract and lossless PPO storage."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from environment.frame_buffer import FrameBuffer,observation_shape
from environment.protocol import BridgeClient,BridgeError
from environment.ppo import PPOConfig,RolloutBuffer
from environment.memory_budget import estimate_memory


class HDTests(unittest.TestCase):
    def test_fifo_native_rgb_and_immutable_history(self):
        for h,w in ((480,640),(720,1280),(1080,1920)):
            with self.subTest(h=h):
                shape=observation_shape(h)
                fifo=FrameBuffer(shape)
                raw=bytes((17,34,51))*(w*h)
                fifo.reset(raw)
                before=fifo.snapshot()
                self.assertEqual(before.shape,shape)
                self.assertTrue(before.initial())
                self.assertEqual(before[-1][:,0,0].tolist(),[17,34,51])
                self.assertFalse(before[-1].flags.writeable)
                fifo.append(bytes(w*h*3))
                after=fifo.snapshot()
                self.assertTrue(after.follows(before))
                self.assertEqual(after[-1][:,0,0].tolist(),[0,0,0])
                with self.assertRaises(ValueError):
                    fifo.append(b"invalid")

    def test_protocol_and_reused_human_highlight(self):
        frame=bytes(1920*1080*3)
        header=dict(status="completed",frame_format="RGB24",frame_width=1920,frame_height=1080,
                    capture_profile_id="human-ultimate-rgb1920x1080-v1",highlight_source="human",
                    highlight_width=1920,highlight_height=1080,highlight_reuses_agent=True)
        client=BridgeClient.__new__(BridgeClient)
        client._request_fields=dict(command="step",highlight=True)
        client.socket=SimpleNamespace(recv_multipart=lambda:[json.dumps(header).encode(),frame])
        result,pixels=client.receive()
        self.assertIs(pixels,frame)
        self.assertIs(result["_highlight_payload"][3],frame)
        header["frame_width"]=1919
        with self.assertRaises(BridgeError):
            client.receive()

    def test_compressed_rollout_exact(self):
        rgb=np.zeros((3,1080,1920),dtype=np.uint8)
        rgb[:,500:550,900:950]=123
        b=RolloutBuffer(deduplicate=True,compress=True)
        first=b._frame(rgb)
        self.assertEqual(b._frame(rgb.copy()),first)
        self.assertLess(b.nbytes,rgb.nbytes//10)
        np.testing.assert_array_equal(b.latest_pixels([(first,)])[0],rgb)
        rgb.fill(45)
        self.assertEqual(int(b.latest_pixels([(first,)])[0,0,0,0]),0)

    def test_memory_forecast_scales_with_pixels(self):
        c=PPOConfig(horizon=128)
        low=estimate_memory(5,c,SimpleNamespace(recurrent=True,observation_shape=observation_shape(480)),0)
        high=estimate_memory(5,c,SimpleNamespace(recurrent=True,observation_shape=observation_shape(1080)),0)
        self.assertEqual(high["rollout_bytes"],int(low["rollout_bytes"]*6.75))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch optional")
    def test_native_full_hd_encoder_and_gru(self):
        from environment.model_adapter import ModelAdapter
        adapter=ModelAdapter("cdda_agent:create_model",136,"cpu",model_options={"adaptive_pool_size":(6,8)},max_frames=1)
        rgb=np.zeros((3,1080,1920),np.uint8)
        actions,values,log_probs=adapter.select_latest([rgb],deterministic=True)
        self.assertEqual(len(actions),1)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.isfinite(log_probs).all())


if __name__=="__main__":
    unittest.main()
