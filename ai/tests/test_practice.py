"""Practice scheduling, real trainer gradients, terminal flags and survival isolation."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import sys
import tempfile
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.agent_session import AgentSession
from environment.practice import Practice, Curriculum, achievements
from environment.success_replay import SuccessReplay
from environment.ppo import PPOConfig, PPOTrainer, RolloutBuffer
from environment.safe_io import atomic_json, read_json
from environment.history import RunHistory, read_run, list_runs
from environment.analytics import summarize


def info(n, episode=1):
    return dict(instance_id="0", generation_id="g", episode_id=episode, capture_profile_id="p",
                step_id=n, input_source="ai" if n else "initial", game_elapsed_seconds=0)


class PracticeTests(unittest.TestCase):
    def test_assignment_rotation_and_resume(self):
        plan = Practice(enabled=True, successes=2, attempts=2)
        c = Curriculum(plan)
        self.assertEqual([c.assignment(i) for i in range(3)], [None] * 3)
        self.assertEqual([c.assignment(i)["skill"] for i in range(3, 8)],
                         ["drink", "medicine", "eat", "sleep", "drink"])
        c.finish(3, True, 0)
        c = Curriculum(plan, c.state())
        c.finish(3, True, 0)
        self.assertEqual(c.assignment(3)["skill"], "medicine")
        c.finish(3, False, 0)
        c.finish(3, False, 0)
        self.assertEqual(c.assignment(3)["skill"], "eat")
        for _ in range(4):
            c.finish(3, True, 0)
        self.assertEqual(c.assignment(3), dict(skill="drink", level=1))
        self.assertEqual(c.slots[3]["medicine"], 0)
        self.assertEqual(c.assignment(4)["skill"], "medicine")
        self.assertIsNone(Curriculum(Practice()).assignment(10))
        for kw in (dict(steps=-1), dict(normal_slots=True), dict(replay_coef=float("nan"))):
            with self.assertRaises(ValueError):
                Practice(**kw)

    def test_confirmation_and_no_credits_for_wrong_placement(self):
        c = Curriculum(Practice(enabled=True))
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            self.assertFalse(c.publish(1, path))
            self.assertTrue(c.publish(3, path))
            with self.assertRaises(RuntimeError):
                c.confirm(3, path)
            atomic_json(path/"practice-ready.json", dict(skill="drink", level=0, placed=1))
            self.assertEqual(c.confirm(3, path)["placed"], 1)
            c.finish(3, True, 1)
            self.assertEqual(c.slots[3]["drink"], 0)

    def test_only_confirmed_useful_events(self):
        previous = dict(needs=dict(alertness=20))
        after = dict(needs=dict(alertness=40), game_elapsed_seconds=60,
                     reward_events=[dict(type="gameplay.drink", amount=1),
                                    dict(type="gameplay.useful_drink", amount=.01)])
        self.assertFalse(achievements(after, previous))
        after["game_elapsed_seconds"] = 3600
        self.assertFalse(achievements(after, previous))
        after["reward_events"].append(dict(type="gameplay.useful_sleep", amount=.5))
        self.assertEqual(achievements(after, previous), {"sleep"})
        after["synthetic_terminal"] = True
        self.assertFalse(achievements(after, previous))

    def test_session_records_unmodified_action_and_real_task_end(self):
        for win in (True, False):
            with self.subTest(win=win), tempfile.TemporaryDirectory() as name:
                path = Path(name)
                session = AgentSession()
                session.policy = "training"
                session.curriculum = Curriculum(Practice(enabled=True, normal_slots=0,
                                                         successes=1, steps=32))
                session.manager = SimpleNamespace(slots=[SimpleNamespace(directory=path)])
                session.curriculum.publish(0, path)
                atomic_json(path/"practice-ready.json", dict(skill="drink", level=0, placed=0))
                session.records = [dict(steps=0, episodes=0, total_reward=0)]
                session.observations = [None]
                session.infos = [None]
                session.observation_shape = (3, 1, 2, 2)
                x = np.zeros(session.observation_shape, np.uint8)
                session._initial(0, x, info(0))
                recorded = []
                session.trainer = SimpleNamespace(record=lambda *args: recorded.append(args))
                for n in range(1, 33):
                    current = info(n)
                    if win and n == 32:
                        current["reward_events"] = [dict(type="gameplay.useful_drink", amount=1)]
                    end = session._transition(0, (x, .1, False, False, current), 7, .3, -.9)
                    self.assertEqual(end, n == 32)
                self.assertEqual(recorded[-1][3][2:4], (win, not win))
                self.assertEqual(recorded[-1][4:], (7, .3, -.9))
                self.assertEqual(read_json(path/"practice.json")["skill"], "medicine" if win else "drink")

    def test_practice_results_excluded_from_survival(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"stats.db"
            h = RunHistory(p, "training", {}, 0)
            for i, reason in enumerate(("death", "practice_death", "practice_success"), 1):
                h.episode(i, dict(slot=i, generation="g", episode=i, steps=1,
                                  seconds=i*100, reward=1, reason=reason), True, False)
            h.close()
            self.assertEqual(list_runs(p)[0]["mean_life"], 100)
            self.assertEqual(len(read_run(p, h.id)["survival"]), 1)
            self.assertEqual(summarize(p, h.id)["life"]["terminal"], 1)

    def test_replay_boundaries_and_budget(self):
        replay = SuccessReplay(Practice(replay_mib=16, replay_coef=.03))
        replay.limit = 512
        h = np.zeros((1, 4), np.float32)
        x = np.zeros((3, 1, 2, 2), np.uint8)
        b = RolloutBuffer()
        for ep in range(1, 20):
            for i in range(12):
                after = info(i+1, ep)
                if i == 11:
                    after["reward_events"] = [dict(type="gameplay.useful_medicine", amount=1)]
                b.add(0, x, info(i, ep), (x, 0, False, False, after), 0, 0., 0., (h, h))
                replay.observe(b, info(i, ep), after)
                self.assertLessEqual(replay.status()["bytes"], replay.limit)
            self.assertTrue(all(s.next_key[2] == ep for s in replay.clips[-1][1]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_real_gru_replay_does_not_inflate_ppo_steps(self):
        import torch
        from cdda_agent import CDDAAgent
        model = CDDAAgent(num_actions=2, cnn_feature_size=4, gru_hidden_size=4)
        model.cnn = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 4))
        h = np.zeros((1, 4), np.float32)
        adapter = SimpleNamespace(torch=torch, model=model, device=torch.device("cpu"),
                                  precision="fp32", clear_cache=lambda: None, recurrent=True,
                                  transition_memory=lambda _: (h, h))
        trainer = PPOTrainer(adapter, PPOConfig(horizon=3, epochs=1, minibatch=3), 1)
        trainer.success = SuccessReplay(Practice(replay_coef=.03))
        x = np.zeros((3, 1, 2, 2), np.uint8)
        for ep in (1, 2):
            for i in range(3):
                y = np.full_like(x, i+1)
                after = info(i+1, ep)
                if ep == 1 and i == 2:
                    after.update(reason="practice_success",
                                 reward_events=[dict(type="gameplay.useful_eat", amount=1)])
                trainer.record(0, x, info(i, ep), (y, 1., i == 2, False, after), 0, 0., -.6)
            metrics = trainer.update()
            self.assertTrue(np.isfinite(metrics["success_loss"]))
        self.assertEqual(trainer.trained_steps, 6)
        self.assertEqual(trainer.success.consumed, 2)
