"""Single trusted CDDA environment; one owner thread per connection."""
from dataclasses import dataclass
import json
import math
import operator
import os
import time
from pathlib import Path

import numpy as np
import zmq

from .frame_buffer import FrameBuffer, SHAPE, rgb_array, observation_shape
from .protocol import BridgeClient, BridgeError


@dataclass(frozen=True)
class Discrete:
    n: int

    def sample(self):
        return int(np.random.default_rng().integers(self.n))

    def contains(self, value):
        try:
            return not isinstance(value, (bool, np.bool_)) and 0 <= operator.index(value) < self.n
        except TypeError:
            return False


@dataclass(frozen=True)
class ObservationSpace:
    shape: tuple = SHAPE
    dtype: object = np.dtype(np.uint8)
    low: int = 0
    high: int = 255

    def contains(self, value):
        return isinstance(value, np.ndarray) and value.shape == self.shape and value.dtype == self.dtype


def load_manifest(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "config/actions.json"
    raw = path.read_text(encoding="utf-8")
    manifest = json.loads(raw)
    actions = manifest["actions"]
    if not actions or [a["id"] for a in actions] != list(range(len(actions))):
        raise ValueError("Invalid action manifest")
    digest = 2166136261
    for byte in raw.encode("utf-8"):
        digest = ((digest ^ byte) * 16777619) & 0xFFFFFFFF
    return actions, manifest["version"], f"fnv1a32:{digest:08x}"


class CDDAEnv:
    """Gym-like API without a mandatory Gymnasium installation.

    Reset first; do not share the socket between threads. A timed-out step
    must be retried with the same action. No invented terminal transition.
    """
    def __init__(self, port, token=None, *, timeout_ms=3000, step_timeout=120,
                 reset_timeout=300, manifest_path=None, client_factory=BridgeClient, lazy_history=False, observation_height=480):
        self.port = port
        token = token if token is not None else os.environ.get("CDDA_AI_TOKEN")
        if not token:
            raise ValueError("CDDA_AI_TOKEN or explicit token is required")
        self.actions, self.manifest_version, self.manifest_hash = load_manifest(manifest_path)
        self.action_space = Discrete(len(self.actions))
        self.observation_space = ObservationSpace(observation_shape(observation_height))
        self._client = client_factory(port=port, token=token, timeout_ms=timeout_ms)
        self._fifo = FrameBuffer(self.observation_space.shape)
        self.lazy_history = lazy_history
        self._hello = None
        self._closed = False
        self._pending = None
        self._needs_reset = True
        self._resetting = False
        self._step_timeout = step_timeout
        self._reset_timeout = reset_timeout
        self.episode_id = None
        self.next_step_id = 1
        self.capture_profile_id = None
        self._last_step_header = None

    def _connect(self):
        if self._closed:
            raise BridgeError("Environment is closed")
        if self._hello is None:
            header, _ = self._client.request("hello")
            if (header.get("status") != "ok" or header.get("protocol_version") != 0
                    or header.get("frame_width") != self.observation_space.shape[-1] or header.get("frame_height") != self.observation_space.shape[-2]
                    or header.get("frame_format") != "RGB24"
                    or header.get("action_manifest_version") != self.manifest_version
                    or header.get("action_manifest_hash") != self.manifest_hash
                    or header.get("action_count") not in (0, self.action_space.n)):
                raise BridgeError("Incompatible bridge or action manifest: " + str(header))
            self._hello = header
        return self._hello

    def _command(self, command):
        self._connect()
        header, _ = self._client.request(command)
        if header.get("status") != "ok":
            raise BridgeError(str(header))
        return header

    def status(self):
        return self._command("status")

    def heartbeat(self):
        return self._command("heartbeat")

    def reconnect(self):
        """Reauthorize the same socket after lease expiry; resume explicitly."""
        if self._client.outstanding:
            raise BridgeError("Retry the outstanding request first")
        self._hello = None
        return self._connect()

    def pause(self):
        return self._command("pause")

    def resume(self):
        return self._command("resume")

    def _set_window(self, visible):
        """Operator command, not an action. Wait for SDL game-thread acknowledgement."""
        command = "show_window" if visible else "hide_window"
        header = self._command(command)
        deadline = time.monotonic() + 10
        while header.get("window_pending"):
            if time.monotonic() >= deadline:
                raise TimeoutError("SDL window change pending; check status before retry")
            time.sleep(.05)
            header = self.status()
        if header.get("window_error") or header.get("window_visible") is not visible:
            raise BridgeError("Window change failed: " + str(header))
        return header

    def show_window(self):
        return self._set_window(True)

    def hide_window(self):
        return self._set_window(False)

    def _check(self, header, pixels):
        if (header.get("status") != "completed" or pixels is None
                or header.get("instance_id") != str(self.port)):
            raise BridgeError("Invalid or foreign observation")
        for key in ("episode_id", "step_id"):
            if type(header.get(key)) is not int or header[key] < 0:
                raise BridgeError("Invalid " + key)
        if type(header.get("terminated")) is not bool or type(header.get("truncated")) is not bool:
            raise BridgeError("Invalid terminal flags")
        if not isinstance(header.get("info"), dict):
            raise BridgeError("Invalid observation info")
        reward = header.get("reward")
        if type(reward) not in (int, float) or not math.isfinite(reward):
            raise BridgeError("Invalid reward")
        if (header.get("frame_width",self.observation_space.shape[-1]),header.get("frame_height",self.observation_space.shape[-2])) != (self.observation_space.shape[-1],self.observation_space.shape[-2]):
            raise BridgeError("Observation resolution changed")
        rgb_array(pixels, self.observation_space.shape)

    def _info(self, header):
        extra = header.pop("_highlight_payload", None)
        result = dict(header["info"], instance_id=header["instance_id"],
                    episode_id=header["episode_id"], step_id=header["step_id"],
                    capture_profile_id=header.get("capture_profile_id", ""),
                    action_manifest_hash=self.manifest_hash)
        if extra is not None:
            source, w, h, pixels = extra
            if pixels is not None:
                # Run compression on the socket-owner worker, in parallel across slots.
                # Preserve exact RGB; optional recording must not break training.
                try:
                    import zlib
                    pixels = zlib.compress(pixels, 1)
                except Exception:
                    source, w, h, pixels = "unavailable", 0, 0, None
            result["_highlight"] = (source, w, h, pixels)
        return result

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            raise NotImplementedError("Set seed at game launch (--ai-episode-seed); wire v0 cannot set it")
        if options:
            raise ValueError("No reset options are supported by wire v0")
        if self._pending is not None:
            raise BridgeError("Retry the pending step before reset")
        hello = self._connect()
        self._needs_reset = True
        self._resetting = True
        try:
            if self.episode_id is None or not hello.get("managed_episodes"):
                header, pixels = self._client.wait_initial(timeout=self._reset_timeout)
            else:
                header, pixels = self._client.reset(timeout=self._reset_timeout)
            self._check(header, pixels)
            if (header["step_id"] != 0 or header["terminated"] or header["truncated"]
                    or header["episode_id"] == self.episode_id):
                raise BridgeError("Reset did not produce a new initial observation")
            self._fifo.reset(pixels)
            self._last_step_header = None
            self.episode_id = header["episode_id"]
            self.next_step_id = 1
            self.capture_profile_id = header.get("capture_profile_id", "")
            self._needs_reset = False
            self._resetting = False
            return self._observation(), self._info(header)
        except (TimeoutError, zmq.Again):
            # Preserve the reset identity and block actions until retried.
            raise
        except Exception:
            self._resetting = False
            raise

    def step(self, action_id):
        if self._closed or self._needs_reset or self._resetting:
            raise BridgeError("Reset required before step")
        if not self.action_space.contains(action_id):
            raise ValueError("Action outside manifest")
        action_id = operator.index(action_id)
        if self._pending is not None and action_id != self._pending:
            raise BridgeError("Retry the same action after timeout")
        self._pending = action_id
        timing = getattr(self,"diagnostic_timing",os.environ.get("CDDA_AI_TIMING") == "1")
        started = time.perf_counter() if timing else 0
        try:
            header, pixels = self._client.step(self.episode_id, self.next_step_id, action_id,
                                               timeout=self._step_timeout)
            self._check(header, pixels)
            if (header["episode_id"] != self.episode_id or header["step_id"] != self.next_step_id
                    or header.get("action_id") != action_id
                    or header.get("capture_profile_id", "") != self.capture_profile_id):
                raise BridgeError("Observation identity or capture profile changed")
            if header["info"].get("input_source") != "ai":
                raise BridgeError("Non-AI transition")
            received = time.perf_counter() if timing else 0
            self._fifo.append(pixels)
            self.next_step_id += 1
            self._pending = None
            self._needs_reset = header["terminated"] or header["truncated"]
            observation = self._observation()
            self._last_step_header = header
            info = self._info(header)
            if timing:
                info["timing"] = dict(info.get("timing", {}),
                                      client_ms=(received-started)*1000,
                                      fifo_ms=(time.perf_counter()-received)*1000)
            return (observation, float(header["reward"]),
                    header["terminated"], header["truncated"], info)
        except (TimeoutError, zmq.Again):
            raise
        except Exception:
            self._pending = None
            self._needs_reset = True
            raise

    def _observation(self):
        return self._fifo.snapshot() if self.lazy_history else self._fifo.observation()

    def verify_last_step(self):
        """Diagnostic duplicate: do not append another FIFO frame or advance IDs."""
        h = self._last_step_header
        if self._needs_reset or self._pending is not None or not h:
            raise BridgeError("Nonterminal completed step required")
        replay, pixels = self._client.request("step", episode_id=h["episode_id"],
                                              step_id=h["step_id"], action_id=h["action_id"])
        self._check(replay, pixels)
        replay.pop("_highlight_payload", None)
        expected = self._fifo.snapshot()[-1]
        fields = ("highlight_source", "highlight_width", "highlight_height", "highlight_reuses_agent")
        plain = lambda data: {k:v for k,v in data.items() if k not in fields}
        if plain(replay) != plain(h) or not np.array_equal(rgb_array(pixels, self.observation_space.shape).transpose(2, 0, 1), expected):
            raise BridgeError("Cached transition differs")
        return True

    def verify_disconnect(self):
        """Diagnostic explicit disconnect/reconnect; never execute another key."""
        if self._needs_reset or self._pending is not None:
            raise BridgeError("Idle active episode required")
        before = self.status()
        self._command("disconnect")
        self._hello = None
        after = self._connect()
        if after.get("mode") != "paused":
            raise BridgeError("Disconnect did not pause")
        if (before["episode_id"], before["next_step_id"]) != (after["episode_id"], after["next_step_id"]):
            raise BridgeError("Reconnect changed episode/step identity")
        self.resume()
        return True

    def render(self):
        self._connect()
        pixels = self._client.frame()
        return None if pixels is None else rgb_array(pixels, self.observation_space.shape).copy()

    def close(self):
        if not self._closed:
            self._closed = True
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
