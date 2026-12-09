"""Independent tests of Python API; no actual game or simulated game claims."""
import sys
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment import CDDAEnv, VectorCDDAEnv, VectorError, BridgeError
from environment.env import load_manifest
from environment.frame_buffer import FrameBuffer, FRAME_BYTES, SHAPE
from environment.protocol import BridgeClient

ACTIONS, VERSION, HASH = load_manifest()


def pixels(value):
    return bytes([value]) * FRAME_BYTES


def header(port, episode, step, action=0, terminal=False, truncated=False):
    return dict(status="completed", instance_id=str(port), episode_id=episode,
                step_id=step, action_id=action, reward=0.25, terminated=terminal,
                truncated=truncated, capture_profile_id="test",
                info={"input_source": "initial" if step == 0 else "ai"})


class FakeClient:
    def __init__(self, port, **kwargs):
        self.owner = threading.get_ident()
        self.port = port
        self.episode = 1
        self.calls = []
        self.timeout_once = False
        self.terminal = False
        self.truncated = False
        self.closed = False
        self.bad_profile = False

    def request(self, command):
        assert threading.get_ident() == self.owner
        return dict(status="ok", protocol_version=0, frame_width=640,
                    frame_height=480, frame_format="RGB24", action_count=len(ACTIONS),
                    action_manifest_version=VERSION, action_manifest_hash=HASH,
                    managed_episodes=True), None

    def wait_initial(self, **kwargs):
        return header(self.port, self.episode, 0), pixels(self.port % 256)

    def reset(self, **kwargs):
        self.episode += 1
        self.terminal = self.truncated = False
        return self.wait_initial()

    def step(self, episode, step, action, **kwargs):
        assert threading.get_ident() == self.owner
        self.calls.append((episode, step, action))
        if self.timeout_once:
            self.timeout_once = False
            raise zmq.Again()
        h = header(self.port, episode, step, action, self.terminal, self.truncated)
        if self.bad_profile:
            h["capture_profile_id"] = "different"
        return h, pixels(step % 256)

    def frame(self):
        return pixels(99)

    def close(self):
        assert threading.get_ident() == self.owner
        self.closed = True


class BufferTests(unittest.TestCase):
    def test_order_and_snapshot(self):
        b = FrameBuffer()
        b.reset(pixels(0))
        initial = b.observation()
        for i in range(1, 16):
            b.append(pixels(i))
        out = b.observation()
        self.assertEqual(out.shape, SHAPE)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(out.flags.c_contiguous)
        np.testing.assert_array_equal(out[:, 0, 0, 0], np.arange(6, 16))
        self.assertFalse(initial.any())
        b.reset(pixels(77))
        self.assertEqual(int(b.observation().min()), 77)
        self.assertEqual(int(out[0, 0, 0, 0]), 6)

    def test_immutable_lazy_history_matches_array_api(self):
        from environment.frame_buffer import consecutive_history, initial_history, retain_frame
        b=FrameBuffer()
        b.reset(pixels(1))
        first=b.snapshot()
        self.assertTrue(initial_history(first))
        self.assertIs(first[0],first[-1])
        self.assertIs(retain_frame(first[-1]),first[-1])
        writable=first[-1].copy()
        self.assertIsNot(retain_frame(writable),writable)
        with self.assertRaises(ValueError):
            first[-1].setflags(write=True)
        for i in range(2,15):
            old=b.snapshot()
            b.append(pixels(i))
            new=b.snapshot()
            self.assertTrue(consecutive_history(old,new))
            self.assertIs(old[-1],new[-2])
        self.assertFalse(consecutive_history(first,new))
        np.testing.assert_array_equal(np.asarray(new),b.observation())
        full=np.asarray(new)
        full.fill(0)
        self.assertEqual(int(new[-1][0,0,0]),14)
        self.assertEqual(int(first[-1][0,0,0]),1)
        np.testing.assert_array_equal(np.stack([first,new])[1],np.asarray(new))

    def test_rgb_layout_and_invalid_length(self):
        b = FrameBuffer()
        b.reset(bytes([1, 2, 3]) * (FRAME_BYTES // 3))
        np.testing.assert_array_equal(b.observation()[0, :, 0, 0], [1, 2, 3])
        with self.assertRaises(ValueError):
            b.append(b"x")


class EnvTests(unittest.TestCase):
    def test_reset_step_timeout_render_terminal(self):
        with CDDAEnv(1, "test", client_factory=FakeClient) as env:
            first, info = env.reset()
            self.assertEqual(info["episode_id"], 1)
            env._client.timeout_once = True
            with self.assertRaises(zmq.Again):
                env.step(2)
            with self.assertRaises(BridgeError):
                env.step(3)
            with self.assertRaises(BridgeError):
                env.reset()
            obs, *_ = env.step(2)
            self.assertEqual(env._client.calls, [(1, 1, 2), (1, 1, 2)])
            self.assertEqual(env.next_step_id, 2)
            self.assertEqual(env.render()[0, 0, 0], 99)
            env._client.terminal = True
            last, reward, terminated, truncated, info = env.step(2)
            self.assertEqual(reward, 0.25)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            np.testing.assert_array_equal(last[:, 0, 0, 0], [1]*9+[2])
            with self.assertRaises(BridgeError):
                env.step(2)
            new, info = env.reset()
            self.assertEqual(info["episode_id"], 2)
            self.assertTrue((new == first).all())
            self.assertEqual(last[-1, 0, 0, 0], 2)
            self.assertEqual(obs[-1, 0, 0, 0], 1)

    def test_invalid_action_and_profile(self):
        with CDDAEnv(3, "test", client_factory=FakeClient) as env:
            with self.assertRaises(NotImplementedError):
                env.reset(seed=123)
            env.reset()
            for a in [-1, len(ACTIONS), 1.5, True]:
                with self.assertRaises(ValueError):
                    env.step(a)
            self.assertEqual(env._client.calls, [])
            env._client.bad_profile = True
            with self.assertRaises(BridgeError):
                env.step(0)
            self.assertEqual(env.next_step_id, 1)

    def test_truncation(self):
        with CDDAEnv(4, "test", client_factory=FakeClient) as env:
            env.reset()
            env._client.truncated = True
            _, _, terminated, truncated, _ = env.step(np.int64(1))
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            with self.assertRaises(BridgeError):
                env.step(0)


class VectorTests(unittest.TestCase):
    def test_direct_rows_preserve_slot_snapshots_and_partial_errors(self):
        with VectorCDDAEnv([(10, 'a'), (20, 'b')], client_factory=FakeClient) as vec:
            initial = vec.reset_rows()
            self.assertEqual(set(initial), {0, 1})
            saved = initial[0][0].copy()
            rows = vec.step_rows([1, 2])
            self.assertEqual([rows[i][-1]['step_id'] for i in range(2)], [1, 1])
            np.testing.assert_array_equal(initial[0][0], saved)
            self.assertFalse(np.shares_memory(initial[0][0], rows[0][0]))
            self.assertFalse(np.shares_memory(rows[0][0], rows[1][0]))
            vec._envs[1]._client.timeout_once = True
            with self.assertRaises(VectorError) as caught:
                vec.step_rows([1, 2])
            self.assertEqual(set(caught.exception.results), {0})
            self.assertEqual(set(caught.exception.errors), {1})
            self.assertEqual(caught.exception.results[0][-1]['step_id'], 2)

    def test_independent_workers_partial_failure(self):
        with VectorCDDAEnv([(10, "a"), (20, "b")], client_factory=FakeClient) as vec:
            obs, _ = vec.reset()
            self.assertEqual(obs.shape, (2,) + SHAPE)
            np.testing.assert_array_equal(obs[:, 0, 0, 0, 0], [10, 20])
            vec._envs[1]._client.timeout_once = True
            with self.assertRaises(VectorError) as caught:
                vec.step([1, 2])
            self.assertEqual(set(caught.exception.results), {0})
            self.assertEqual(set(caught.exception.errors), {1})
            with self.assertRaises(RuntimeError):
                vec.step([1, 2])
            result = vec.step_at(1, 2)
            self.assertEqual(result[-1]["step_id"], 1)
            vec.reset_at(0)
            _, _, _, _, info = vec.step([1, 2])
            self.assertEqual([x["episode_id"] for x in info], [2, 1])
            self.assertEqual([x["step_id"] for x in info], [1, 2])


class ProtocolTests(unittest.TestCase):
    def test_late_reply_is_drained_without_resend(self):
        client = BridgeClient.__new__(BridgeClient)
        client.socket = Mock()
        client.token = "test"
        client.outstanding = False
        client._request_fields = None
        client.socket.recv_multipart.side_effect = [zmq.Again(), [b'{"status":"ok"}']]
        with self.assertRaises(zmq.Again):
            client.request("status")
        with self.assertRaises(BridgeError):
            client.request("frame")
        self.assertEqual(client.request("status"), ({"status": "ok"}, None))
        self.assertEqual(client.socket.send_json.call_count, 1)
        self.assertFalse(client.outstanding)

    def test_step_polls_same_ids_after_timeout(self):
        client = BridgeClient.__new__(BridgeClient)
        client.socket = Mock()
        client.token = "test"
        client.outstanding = False
        client._request_fields = None
        import json
        h = dict(header(1, 1, 1, 7), frame_format="RGB24", frame_width=640, frame_height=480)
        client.socket.recv_multipart.side_effect = [
            zmq.Again(), [b'{"status":"accepted","episode_id":1,"step_id":1}'],
            [json.dumps(h).encode(), pixels(1)]]
        with self.assertRaises(zmq.Again):
            client.step(1, 1, 7)
        self.assertEqual(client.step(1, 1, 7)[0], h)
        self.assertEqual(client.socket.send_json.call_count, 2)
        self.assertEqual(client.socket.send_json.call_args_list[0],
                         client.socket.send_json.call_args_list[1])

    def test_step_deadline_reports_action_and_drains_diagnostic(self):
        from unittest.mock import patch
        client = BridgeClient.__new__(BridgeClient)
        client.socket = Mock()
        client.token = "test"
        client.outstanding = False
        client._request_fields = None
        client.socket.recv_multipart.side_effect = [
            [b'{"status":"in_progress","episode_id":1,"step_id":894}'],
            zmq.Again(),
            [b'{"status":"ok","phase":"executing"}'],
            [b'{"status":"in_progress","episode_id":1,"step_id":894}'],
            [b'{"status":"ok","phase":"executing"}']]
        with self.assertRaisesRegex(TimeoutError, "step=894 action=7"):
            client.step(1,894,7,timeout=0)
        self.assertTrue(client.outstanding)
        with self.assertRaisesRegex(TimeoutError, "executing"):
            client.step(1,894,7,timeout=0)
        self.assertFalse(client.outstanding)
        sent = client.socket.send_json.call_args_list
        self.assertEqual(len(sent),4)
        self.assertEqual(sent[0],sent[2])

    def test_initial_observe_timeout(self):
        import json
        client = BridgeClient.__new__(BridgeClient)
        client.socket = Mock()
        client.token = "test"
        client.outstanding = False
        client._request_fields = None
        h = dict(header(1, 1, 0), frame_format="RGB24", frame_width=640, frame_height=480)
        client.socket.recv_multipart.side_effect = [
            [b'{"status":"ok","ready":true}'], zmq.Again(),
            [json.dumps(h).encode(), pixels(0)]]
        with self.assertRaises(zmq.Again):
            client.wait_initial()
        self.assertEqual(client.wait_initial()[0], h)
        self.assertEqual(client.socket.send_json.call_count, 2)

    def test_reset_retry_preserves_request_id(self):
        import json
        client = BridgeClient.__new__(BridgeClient)
        client.socket = Mock()
        client.token = "test"
        client.outstanding = False
        client._request_fields = None
        client._pending_reset = None
        h = dict(header(1, 2, 0), frame_format="RGB24", frame_width=640, frame_height=480,
                 request_id="fixed")
        client.socket.recv_multipart.side_effect = [
            zmq.Again(), [b'{"status":"ok","episode_id":1}'],
            [b'{"status":"accepted","request_id":"fixed"}'], zmq.Again(),
            [json.dumps(h).encode(), pixels(0)]]
        with self.assertRaises(zmq.Again):
            client.reset(request_id="fixed")
        with self.assertRaises(zmq.Again):
            client.reset(request_id="fixed")
        self.assertEqual(client.reset()[0], h)
        sent = client.socket.send_json.call_args_list
        self.assertEqual(len(sent), 3)
        self.assertEqual(sent[1], sent[2])
        self.assertIsNone(client._pending_reset)

    def test_terminal_ack_timeout_keeps_terminal(self):
        import json
        from unittest.mock import patch
        client = BridgeClient.__new__(BridgeClient)
        client.socket = Mock()
        client.token = "test"
        client.outstanding = False
        client._request_fields = None
        client._pending_reset = None
        client._auto_ack_episode = None
        h = dict(header(1, 1, 1, 7, terminal=True), frame_format="RGB24",
                 frame_width=640, frame_height=480, auto_restart=True)
        initial = dict(header(1, 2, 0), frame_format="RGB24",
                       frame_width=640, frame_height=480, request_id="fixed")
        client.socket.recv_multipart.side_effect = [
            [json.dumps(h).encode(), pixels(1)], zmq.Again(),
            [b'{"status":"accepted","request_id":"fixed"}'],
            [json.dumps(initial).encode(), pixels(0)]]
        with patch("environment.protocol.secrets.token_hex", return_value="fixed"):
            with self.assertWarns(RuntimeWarning):
                terminal, frame = client.step(1, 1, 7)
        self.assertTrue(terminal["terminated"])
        self.assertEqual(frame, pixels(1))
        self.assertEqual(client.reset()[0], initial)
        self.assertEqual(client.socket.send_json.call_args_list[1],
                         client.socket.send_json.call_args_list[2])


if __name__ == "__main__":
    unittest.main()
