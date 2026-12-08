from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from environment.evaluation import EvaluationConfig, summarize, better


class EvaluationTests(unittest.TestCase):
    def test_censored_and_best(self):
        c=EvaluationConfig(steps=20)
        s=SimpleNamespace(episode_history=[dict(seconds=20),dict(seconds=30)],
            records=[dict(episode_steps=4,episode_game_seconds=40,max_episode_seconds=40,episodes=2,crashes=1,total_reward=-3)],
            total_steps=20,game_seconds=90)
        r=summarize(s,9,c)
        self.assertEqual(r["mean_observed_survival_seconds"],30)
        self.assertEqual(r["censored"],1)
        self.assertEqual(r["max_observed_survival_seconds"],40)
        self.assertTrue(better(r,None))
        self.assertFalse(better(dict(r,mean_observed_survival_seconds=20),r))
        self.assertTrue(better(dict(r,mean_observed_survival_seconds=31),r))
        self.assertTrue(better(dict(r,seed=9),r))
