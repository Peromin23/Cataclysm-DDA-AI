"""Trusted local bridge client (wire v0). Never expose its token to the policy."""
import json
import secrets
import time
import zmq


class BridgeError(RuntimeError):
    pass


class BridgeClient:
    def __init__(self, port, token, timeout_ms=3000):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.DEALER)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.IDENTITY, secrets.token_bytes(16))
        self.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.connect(f"tcp://127.0.0.1:{port}")
        self.token = token
        self.outstanding = False

    def request(self, command, **fields):
        # A timed-out receive still owns its outstanding request. Drain it
        # before sending anything else; never mistake an old reply for a new one.
        if self.outstanding:
            raise BridgeError("Previous request timed out; call receive() or reconnect.")
        self.socket.send_json({"command": command, "token": self.token, **fields})
        self.outstanding = True
        return self.receive()

    def receive(self):
        parts = self.socket.recv_multipart()
        self.outstanding = False
        if not 1 <= len(parts) <= 2:
            raise BridgeError("Invalid multipart reply")
        header = json.loads(parts[0])
        frame = parts[1] if len(parts) == 2 else None
        if frame is not None and (len(frame) != 921600 or
                                  header.get("frame_format") != "RGB24" or
                                  header.get("frame_width") != 640 or
                                  header.get("frame_height") != 480):
            raise BridgeError("Invalid RGB frame")
        return header, frame

    def frame(self):
        """Read the latest rendered RGB24 image; None until the first capture.
        No step, reward or quality metadata. Does not advance the game.
        """
        header, pixels = self.request("frame")
        if header.get("status") == "not_ready":
            return None
        if header.get("status") != "ok" or pixels is None:
            raise BridgeError(str(header))
        return pixels

    def step(self, episode_id, step_id, action_id, timeout=120):
        # Retransmit the exact numbered request while it is executing.
        # The next intentional press must use a NEW step_id.
        deadline = time.monotonic() + timeout
        fields = dict(episode_id=episode_id, step_id=step_id, action_id=action_id)
        while True:
            header, frame = self.request("step", **fields)
            state = header.get("status")
            if header.get("episode_id") != episode_id or header.get("step_id") != step_id:
                raise BridgeError(f"Unmatched step response: {header}")
            if state == "completed":
                if frame is None or header.get("action_id") != action_id:
                    raise BridgeError("Invalid completed response")
                return header, frame
            if state not in ("accepted", "in_progress"):
                raise BridgeError(str(header))
            if time.monotonic() >= deadline:
                raise TimeoutError("Step still pending; retry the same IDs, not a new step.")
            time.sleep(0.02)

    def close(self):
        self.socket.close()
        self.context.term()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
