"""Trusted local bridge client (wire v0). Never expose its token to the policy."""
import json
import secrets
import time
import warnings
import zmq


class BridgeError(RuntimeError):
    pass


class BridgeClient:
    def __init__(self, port, token, timeout_ms=3000):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.DEALER)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.MAXMSGSIZE, 12*1024**2)  # bounded 2560x1440 RGB24
        self.socket.setsockopt(zmq.RCVHWM, 8)
        self.socket.setsockopt(zmq.SNDHWM, 8)
        self.socket.setsockopt(zmq.IDENTITY, secrets.token_bytes(16))
        self.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.connect(f"tcp://127.0.0.1:{port}")
        self.token = token
        self.outstanding = False
        self._request_fields = None
        self._pending_reset = None
        self._auto_ack_episode = None
        self.step_wait_ms = 0
        self.highlight_enabled = False
        self.highlight_supported = False
        self._timeout_ms = timeout_ms

    def request(self, command, **fields):
        # A timed-out receive still owns its outstanding request. Drain it
        # before sending anything else; never mistake an old reply for a new one.
        payload = {"command": command, "token": self.token, **fields}
        if command in ("hello", "observe", "reset", "step"):
            if self.outstanding and (self._request_fields or {}).get("command") == command:
                if "highlight" in self._request_fields:
                    payload["highlight"] = self._request_fields["highlight"]
            elif getattr(self, "highlight_enabled", False):
                payload["highlight"] = True
        if self.outstanding:
            if payload != self._request_fields:
                raise BridgeError("A different request is outstanding; retry the original request.")
            return self.receive()
        self.socket.send_json(payload)
        self._request_fields = payload
        self.outstanding = True
        return self.receive()

    def receive(self):
        parts = self.socket.recv_multipart()
        request = self._request_fields or {}
        command = request.get('command')
        requested = request.get("highlight") is True
        self.outstanding = False
        self._request_fields = None
        if not 1 <= len(parts) <= (3 if requested else 2) or len(parts[0])>256*1024:
            raise BridgeError("Invalid multipart reply")
        try:
            header = json.loads(parts[0])
        except (ValueError, UnicodeError) as exc:
            raise BridgeError("Invalid JSON response") from exc
        if not isinstance(header, dict):
            raise BridgeError("Invalid JSON response object")
        frame = parts[1] if len(parts) >= 2 else None
        if frame is not None:
            w,h = header.get("frame_width"),header.get("frame_height")
            if (type(w) is not int or type(h) is not int or
                    (w,h) not in ((640,480),(1280,720),(1920,1080)) or
                    len(frame) != w*h*3 or header.get("frame_format") != "RGB24"):
                raise BridgeError("Invalid RGB frame")
        if requested and header.get("status") == "completed" and frame is not None:
            source = header.get("highlight_source")
            w, h = header.get("highlight_width"), header.get("highlight_height")
            reuse = header.get("highlight_reuses_agent")
            valid = (source in ("ascii", "human") and type(w) is int and type(h) is int
                     and 1 <= w <= 2560 and 1 <= h <= 1440
                     and (source != "ascii" or (w, h) == (640, 480)))
            if valid and reuse is True and len(parts) == 2 and len(frame)==w*h*3 and str(
                    header.get("capture_profile_id", "")).startswith(source+"-"):
                header["_highlight_payload"] = (source, w, h, frame)
            elif valid and reuse is False and len(parts) == 3 and len(parts[2]) == w*h*3:
                header["_highlight_payload"] = (source, w, h, parts[2])
            elif "highlight_source" in header or getattr(self, "highlight_supported", False) or len(parts) == 3:
                # A malformed optional frame cannot invalidate a numbered action.
                header["_highlight_payload"] = ("unavailable", 0, 0, None)
        elif len(parts) == 3:
            raise BridgeError("Unexpected highlight payload")
        if command == 'hello':
            self.highlight_supported = header.get("highlight_v1") is True
            offered = header.get('step_wait_ms', 0)
            self.step_wait_ms = min(20, offered, getattr(self, '_timeout_ms', 1000)//2) if type(offered) is int and offered > 0 else 0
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

    def wait_initial(self, timeout=300):
        """First managed world starts automatically; obtain observation 0."""
        deadline = time.monotonic() + timeout
        last_status = None
        while time.monotonic() < deadline:
            observing = self.outstanding and self._request_fields["command"] == "observe"
            if not observing:
                status, _ = self.request("status")
                last_status = status
                if status.get("status") != "ok" or status.get("generation_error"):
                    raise BridgeError(status.get("generation_error") or str(status))
                observing = status.get("ready")
            if observing:
                header, frame = self.request("observe")
                if (header.get("status") == "completed" and frame is not None
                        and header.get("step_id") == 0
                        and not header.get("terminated") and not header.get("truncated")):
                    return header, frame
                raise BridgeError("Initial observation unavailable; use reset() or a new segment")
            time.sleep(0.1)
        raise TimeoutError(f"Initial observation not ready; last bridge status: {last_status}")

    def reset(self, episode_id=None, request_id=None, timeout=300):
        """Explicitly reset a managed world, or await its auto-restart.
        After a timeout retry with the same request ID, not a new request.
        """
        if self._pending_reset is not None:
            if episode_id is not None and episode_id != self._pending_reset["episode_id"]:
                raise BridgeError("Another reset is already pending")
            if request_id is not None and request_id != self._pending_reset["request_id"]:
                raise BridgeError("Another reset is already pending")
            fields = self._pending_reset
        else:
            if episode_id is None:
                status, _ = self.request("status")
                if status.get("status") != "ok" or type(status.get("episode_id")) is not int:
                    raise BridgeError(str(status))
                episode_id = status["episode_id"]
            fields = dict(episode_id=episode_id, request_id=request_id or secrets.token_hex(16))
            self._pending_reset = fields
        deadline = time.monotonic() + timeout
        while True:
            header, frame = self.request("reset", **fields)
            state = header.get("status")
            if header.get("request_id") != fields["request_id"]:
                raise BridgeError(f"Unmatched reset response: {header}")
            if state == "completed":
                if frame is None or header.get("step_id") != 0 or header.get("terminated") or header.get("truncated"):
                    raise BridgeError("Invalid initial observation")
                self._pending_reset = None
                return header, frame
            if state not in ("accepted", "in_progress"):
                self._pending_reset = None
                raise BridgeError(str(header))
            if time.monotonic() >= deadline:
                raise TimeoutError("Reset still running; call reset() again with the same request")
            time.sleep(0.1)

    def acknowledge_terminal(self, header):
        """Start the next world after receiving a terminal transition.
        Call once the trainer has recorded the transition. reset() then
        retrieves the next initial frame using the same request.
        """
        if not header.get("terminated") or not header.get("auto_restart"):
            return False
        episode = header["episode_id"]
        if self._auto_ack_episode == episode:
            return True
        if self._pending_reset is not None:
            raise BridgeError("Another reset is already pending")
        fields = dict(episode_id=episode, request_id=secrets.token_hex(16))
        self._pending_reset = fields
        result, _ = self.request("reset", **fields)
        if (result.get("request_id") != fields["request_id"] or
                result.get("status") not in ("accepted", "in_progress", "completed")):
            self._pending_reset = None
            raise BridgeError(str(result))
        self._auto_ack_episode = episode
        return True

    def step(self, episode_id, step_id, action_id, timeout=120):
        # Retransmit the exact numbered request while it is executing.
        # The next intentional press must use a NEW step_id.
        deadline = time.monotonic() + timeout
        fields = dict(episode_id=episode_id, step_id=step_id, action_id=action_id)
        wait_ms = getattr(self, 'step_wait_ms', 0)
        if wait_ms:
            fields['wait_ms'] = wait_ms
        delay = .001
        if self.outstanding and self._request_fields["command"] == "status":
            self.request("status")
        while True:
            guard=getattr(self,'step_guard',None)
            if guard is not None:
                guard()
            header, frame = self.request("step", **fields)
            state = header.get("status")
            if header.get("episode_id") != episode_id or header.get("step_id") != step_id:
                raise BridgeError(f"Unmatched step response: {header}")
            if state == "completed":
                if frame is None or header.get("action_id") != action_id:
                    raise BridgeError("Invalid completed response")
                if header.get("terminated") and header.get("auto_restart"):
                    try:
                        self.acknowledge_terminal(header)
                    except (BridgeError, zmq.ZMQError) as exc:
                        # Do not lose the already-received terminal transition.
                        # The pending ID is available for reset() to retry.
                        warnings.warn(f"Automatic reset acknowledgment failed: {exc}", RuntimeWarning)
                return header, frame
            if state not in ("accepted", "in_progress"):
                raise BridgeError(str(header))
            if time.monotonic() >= deadline:
                # The last step reply was received, so no outstanding request
                # is being displaced. A read-only status query helps distinguish
                # queued vs executing vs paused, without replaying another key.
                diagnostic = {"last_step_reply": header}
                try:
                    status, _ = self.request("status")
                    diagnostic["bridge_status"] = status
                except zmq.Again:
                    # An optional diagnostic must not leave the caller with a
                    # different outstanding command. Its reply is drained by
                    # retrying status before the original step below.
                    diagnostic["status_error"] = "status receive timed out"
                except Exception as exc:
                    diagnostic["status_error"] = f"{type(exc).__name__}: {exc}"
                raise TimeoutError(
                    f"Step still pending; retry the same IDs, not a new step. "
                    f"episode={episode_id} step={step_id} action={action_id}; {diagnostic}")
            # New bridge waits on the completion condition; old bridge uses
            # short adaptive polling without changing action identity.
            time.sleep(.001 if wait_ms else delay)
            delay = min(.02, delay*2)

    def close(self):
        if not self.socket.closed:
            try:
                if not self.outstanding:
                    self.request("disconnect")
            except (BridgeError, zmq.ZMQError):
                pass
            finally:
                self.socket.close()
                self.context.term()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
