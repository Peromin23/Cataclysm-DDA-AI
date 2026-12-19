"""End-to-end test against a separately built synthetic C++ bridge harness.

Run: python ai/tests/test_protocol.py /path/to/bridge_harness[.exe]
This never starts the real game and never supplies fake data to it.
"""
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time

import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.protocol import BridgeClient


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def check_crash_recovery(harness):
    from environment.agent_session import AgentSession
    from environment.instance_manager import InstanceManager

    def launch(args, **kwargs):
        return subprocess.Popen([str(harness), args[args.index("--ai-port") + 1]], **kwargs)

    with tempfile.TemporaryDirectory() as tmp:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        session = AgentSession(manager_factory=lambda config: InstanceManager(config, popen=launch))
        try:
            session.start(dict(executable=str(harness), instance_count=1, base_port=port,
                               instances_directory=tmp, startup_timeout_sec=10,
                               step_timeout_sec=10), policy="random")
            session.step()
            generation = session.infos[0]["generation_id"]
            child = session.manager.slots[0].process
            child.kill()
            child.wait(timeout=5)
            row = session.step()[0]
            check(row[2] and row[-1]["reason"] == "crash", "crash terminal")
            check(session.ready and session.infos[0]["step_id"] == 0, "fresh initial frame")
            check(session.infos[0]["generation_id"] != generation, "new generation on same port")
            session.step()
            check(session.records[0]["crashes"] == 1 and session.total_steps == 3,
                  "one crash and one new action after restart")
        finally:
            session.close()
    print("bridge crash recovery passed")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    harness = Path(sys.argv[1]).resolve(strict=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = secrets.token_hex(32)
    process = subprocess.Popen([str(harness), str(port)],
                               env={**os.environ, "CDDA_AI_TOKEN": token})
    try:
        # Startup can take a moment. DEALER queues hello until connected.
        with BridgeClient(port, token, timeout_ms=10000) as client:
            hello, _ = client.request("hello")
            check(hello["status"] == "ok", "hello")
            for _ in range(100):
                if hello["ready"]:
                    break
                time.sleep(0.02)
                hello, _ = client.request("status")
            check(hello["ready"], "harness ready")
            pixels = client.frame()
            check(pixels == bytes([77]) * 921600, "live RGB without reward or step metadata")
            episode = hello["episode_id"]
            initial, frame = client.request("observe")
            check(initial["step_id"] == 0 and frame[0] == 0, "initial")
            first, rgb1 = client.step(episode, 1, 42)
            check(first["step_id"] == 1 and rgb1[0] == 1, "first press")
            replay, rgb_replay = client.request("step", episode_id=episode, step_id=1, action_id=42)
            check(replay == first and rgb_replay == rgb1, "same request gets same cached result")
            conflict, _ = client.request("step", episode_id=episode, step_id=1, action_id=43)
            check(conflict["status"] == "conflicting_step", "conflict rejected")
            second, rgb2 = client.step(episode, 2, 42)
            check(second["step_id"] == 2 and rgb2[0] == 2, "second intentional identical press")
            old, _ = client.request("step", episode_id=episode, step_id=1, action_id=42)
            check(old["status"] == "wrong_step", "stale request rejected")
            client.request("pause")
            paused, _ = client.request("step", episode_id=episode, step_id=3, action_id=42)
            check(paused["status"] == "paused", "paused")
            client.request("resume")
            third, rgb3 = client.step(episode, 3, 42)
            check(third["step_id"] == 3 and rgb3[0] == 3, "resumed")
            check(hello["highlight_v1"] is True, "optional capture capability")
            client.highlight_enabled = True
            fourth, rgb4 = client.step(episode, 4, 42)
            extra = fourth["_highlight_payload"]
            check(rgb4 == bytes([4])*921600, "agent shape unchanged")
            check(extra[:3] == ("human",1280,720) and extra[3] == bytes([73])*(1280*720*3),
                  "native highlight is independent and bound to step")
            duplicate, pixels = client.request("step", episode_id=episode, step_id=4, action_id=42)
            check(duplicate == fourth and pixels == rgb4, "cached highlight matches retried action")
            client.highlight_enabled = False
            fifth, rgb5 = client.step(episode, 5, 42)
            check("_highlight_payload" not in fifth and rgb5[0] == 5, "recording disabled")
            with BridgeClient(port, "invalid-token", timeout_ms=3000) as wrong:
                denied, _ = wrong.request("hello")
                check(denied["status"] == "unauthorized_or_invalid", "token required")
            client.request("disconnect")
        print("bridge wire tests passed")
    except zmq.ZMQError as exc:
        raise RuntimeError(f"Wire test failed; harness exit status={process.poll()}") from exc
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    check_crash_recovery(harness)


if __name__ == "__main__":
    main()
