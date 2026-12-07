"""Inspect a running bridge. No synthetic observations in the real game."""
import argparse
import getpass
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.protocol import BridgeClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=15001)
    parser.add_argument("--action", type=int, help="Send this action twice (experimental game control or synthetic harness)")
    args = parser.parse_args()
    token = os.environ.get("CDDA_AI_TOKEN") or getpass.getpass("Session token: ")
    with BridgeClient(args.port, token) as client:
        try:
            hello, _ = client.request("hello")
            print(json.dumps(hello, indent=2))
            if hello.get("status") != "ok":
                return 1
            if args.action is not None:
                # The human may still be creating/loading the character.
                import time
                deadline = time.monotonic() + 120
                while not hello["ready"] and time.monotonic() < deadline:
                    time.sleep(0.25)
                    hello, _ = client.request("status")
                if not hello["ready"]:
                    print("Providers not ready. No keyboard input was attempted.")
                    return 2
                if hello.get("mode") == "paused":
                    resumed, _ = client.request("resume")
                    if resumed.get("status") != "ok":
                        print(resumed)
                        return 2
                for offset in range(2):
                    result, frame = client.step(hello["episode_id"], hello["next_step_id"] + offset, args.action)
                    print(result, "frame bytes:", len(frame))
                    if result["terminated"] or result["truncated"]:
                        break
        finally:
            if not client.outstanding:
                try:
                    client.request("disconnect")
                except Exception:
                    pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
