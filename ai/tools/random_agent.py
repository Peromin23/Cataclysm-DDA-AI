"""Finite random-action smoke test against a real already launched CDDA instance."""
import argparse
import getpass
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment import CDDAEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=15001)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--action-seed", type=int, default=123)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    token = os.environ.get("CDDA_AI_TOKEN") or getpass.getpass("CDDA AI token: ")
    rng = np.random.default_rng(args.action_seed)
    with CDDAEnv(args.port, token) as env:
        obs, info = env.reset()
        print("Initial:", obs.shape, obs.dtype, info)
        start = time.monotonic()
        total_reward = 0.0
        completed = 0
        for i in range(args.steps):
            action = int(rng.integers(env.action_space.n))
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            completed += 1
            if terminated or truncated:
                print("Terminal:", info)
                if i + 1 < args.steps:
                    obs, info = env.reset()
        elapsed = time.monotonic() - start
        print(f"Completed {completed} steps, {completed / max(elapsed, 1e-9):.2f} steps/s, reward={total_reward:.4f}")


if __name__ == "__main__":
    main()
