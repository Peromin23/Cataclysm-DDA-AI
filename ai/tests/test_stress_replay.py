"""Regression fixture from the real reproducible stress timeout."""
from pathlib import Path
import sys
import unittest

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI/"tools"))
from replay_stress import load_replay


class ReplayFixtureTests(unittest.TestCase):
    def test_exact_recorded_action_streams(self):
        fixture, streams, actions = load_replay(AI/"tests/fixtures/stress_894.json")
        self.assertEqual(fixture["seed"],12345)
        self.assertEqual([len(s) for s in streams],[894,894])
        self.assertEqual([s[-1] for s in streams],[70,120])
        self.assertEqual([actions[s[-1]]["name"] for s in streams],["f","KP_0"])


if __name__ == "__main__":
    unittest.main()
