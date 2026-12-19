"""Headless tests of the unified GUI's single-owner inference controller."""
import sys
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment.agent_session import AgentSession
from environment.env import Discrete
from environment.frame_buffer import SHAPE
from environment.vector_env import VectorError
from environment.instance_manager import InstanceLost


class FakeModel:
    device = "cpu"
    def __init__(self, factory, count, device, checkpoint, seed):
        self.count = count
        self.calls = 0
    def select(self, batch):
        assert batch.shape == (2,) + SHAPE
        self.calls += 1
        return np.array([1, 2]), np.array([.5, .6]), np.log([.25, .75])


class FakeManager:
    def __init__(self, config):
        self.vector_env = self
        self.action_space = Discrete(136)
        self.num_envs = 2
        self.obs = [None, None]
        self.ids = [0, 0]
        self.gens = [1, 1]
        self.steps = [0, 0]
        self.closed = False
        self.fail = None
        self.terminal = None
        self.crash = False
    def start(self): pass
    def close(self): self.closed = True
    def info(self, i):
        return dict(instance_id=str(15001+i), generation_id=f"{i}-{self.gens[i]}",
                    episode_id=self.ids[i], step_id=self.steps[i],
                    capture_profile_id="fake", input_source="ai" if self.steps[i] else "initial",
                    reward_breakdown={"state": .25})
    def reset_at(self, i):
        self.ids[i] += 1
        self.steps[i] = 0
        self.obs[i] = np.full(SHAPE, i+10*self.ids[i], dtype=np.uint8)
        return self.obs[i].copy(), self.info(i)
    def reset(self):
        rows = [self.reset_at(i) for i in range(self.num_envs)]
        return np.stack([r[0] for r in rows]), [r[1] for r in rows]
    def step(self, actions):
        rows = {}
        for i in range(self.num_envs):
            if i == self.fail:
                continue
            self.steps[i] += 1
            self.obs[i][:-1] = self.obs[i][1:].copy()
            self.obs[i][-1] = self.steps[i]
            rows[i] = (self.obs[i].copy(), .25, i == self.terminal, False, self.info(i))
        if self.fail is not None:
            error = (InstanceLost(self.fail, self.info(self.fail)["generation_id"], "process exited", 1)
                     if self.crash else RuntimeError("test crash"))
            raise VectorError(rows, {self.fail: error})
        return np.stack([r[0] for r in rows.values()]), *[[r[k] for r in rows.values()] for k in range(1,5)]
    def recover_at(self, i, force=False):
        self.gens[i] += 1
        self.fail = None
        return self.reset_at(i)
    def snapshot(self):
        return [dict(index=i, port=15001+i, state="running", generation_id=self.info(i)["generation_id"])
                for i in range(self.num_envs)]
    def call_at(self, i, cmd):
        self.window_request = (i, cmd)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.s = AgentSession(manager_factory=FakeManager, model_factory=FakeModel)
        self.s.start({}, policy="model")
        self.addCleanup(self.s.close)

    def test_reward_ledger_keeps_peak_across_reset_and_idle_steps(self):
        from unittest.mock import patch
        original_info = self.s.manager.info
        key = "activity.discover_new_tile"

        def detailed_info(i):
            info = original_info(i)
            info["needs"] = {"health": 100, "hydration": 75}
            if info["step_id"]:
                info["reward_details"] = {key: .25}
                info["reward_events"] = [{"type": key, "amount": 250, "reward": .25}]
                info["omitted_reward_events"] = 0
            return info

        with patch.object(self.s.manager, "info", side_effect=detailed_info):
            self.s.step()
            row = self.s.snapshot(include_frame=False)["rows"][0]
            self.assertEqual(row["needs"]["hydration"], 75)
            self.assertEqual(row["episode_reward_details"], {key: .25})
            self.assertEqual(row["peak_reward"]["details"], {key: .25})
            self.s.reset(0)
            row = self.s.snapshot(include_frame=False)["rows"][0]
            self.assertEqual(row["episode_reward_details"], {})
            self.assertIsNone(row["last_reward_step"])
            self.assertEqual(row["peak_reward"]["reward"], .25)
            self.assertEqual(len(row["recent_rewards"]), 1)

    def test_session_close_drains_replay_once_even_when_writer_failed(self):
        from unittest.mock import Mock
        writer=self.s.recorder=Mock()
        writer.close.side_effect=OSError("disk full")
        manager=self.s.manager
        self.s.stop_recording()
        writer.close.assert_not_called()
        self.s.close()
        self.s.close()
        writer.close.assert_called_once()
        self.assertTrue(manager.closed)
        self.assertTrue(any("disk full" in s for s in self.s.events))

    def test_failed_optimizer_stop_preserves_last_good_path(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior.pt"
            prior.write_bytes(b"previous")
            self.s.trainer=SimpleNamespace(failed=True)
            self.s.checkpoints=SimpleNamespace(metadata={},last_path=str(prior))
            result=self.s.stop()
            self.assertTrue(result["previous_checkpoint"])
            self.assertEqual(result["checkpoint"],str(prior))
            self.assertEqual(prior.read_bytes(),b"previous")

    def test_stop_returns_only_saved_checkpoint(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        self.s.trainer = SimpleNamespace(failed=False)
        self.s.checkpoints = SimpleNamespace(metadata={"rewards": {"death": -100}})
        with patch.object(self.s, "save_checkpoint", return_value="saved.pt"):
            result = self.s.stop()
        self.assertEqual(result, {"checkpoint": "saved.pt", "rewards": {"death": -100}})
        self.assertIsNone(self.s.manager)

    def test_direct_rows_session(self):
        class RowsManager(FakeManager):
            def reset_rows(self):
                return {i:self.reset_at(i) for i in range(self.num_envs)}
            def reset(self):
                raise AssertionError("Session must use direct reset rows")
            def step_rows(self, actions):
                batch,*columns=super().step(actions)
                return {i:(batch[i],*(column[i] for column in columns)) for i in range(self.num_envs)}
            def step(self, actions):
                raise AssertionError("Session must use direct step rows")
        self.s.close()
        self.s.manager_factory=RowsManager
        self.s.start({},policy="model")
        self.s.step()
        self.assertEqual(self.s.total_steps,2)
        self.assertEqual([x["step_id"] for x in self.s.infos],[1,1])
        self.assertEqual([x["previous_action"] for x in self.s.infos],[1,2])
        self.s.manager.fail=1
        with self.assertRaises(VectorError) as caught:
            self.s.step()
        self.assertEqual(set(caught.exception.results),{0})
        self.assertEqual(self.s.total_steps,3)

    def test_unknown_direct_rows_timeout_restarts_all_without_replay(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from environment.autonomy import Autonomy, AutonomyConfig
        self.s.autonomy=Autonomy(AutonomyConfig(min_disk_mib=0,min_ram_mib=0),0,0)
        old=[x["generation_id"] for x in self.s.infos]
        self.s.trainer=SimpleNamespace(updates=0,failed=False,discard=lambda:None)
        self.s.checkpoints=SimpleNamespace(directory=Path(__file__).parent)
        self.addCleanup(setattr,self.s,"trainer",None)
        with patch.object(self.s.manager,"step_rows",create=True,
                          side_effect=TimeoutError("unknown direct row")) as fault:
            self.assertEqual(self.s.supervised_step(),{})
            fault.assert_called_once()
        self.assertTrue(self.s.ready)
        self.assertEqual(self.s.total_steps,0)
        self.assertEqual(self.s.last_transitions,{})
        self.assertTrue(all(x["generation_id"]!=g and x["step_id"]==0
                            for x,g in zip(self.s.infos,old)))
        self.s.trainer=None
        self.s.checkpoints=None
        self.s.step()
        self.assertEqual(self.s.total_steps,2)

    def test_run_slice_cancels_at_completed_batch(self):
        from threading import Event
        cancel=Event()
        step=self.s.supervised_step
        def once():
            result=step()
            cancel.set()
            return result
        self.s.supervised_step=once
        self.s.run_slice(cancel,seconds=10)
        self.assertEqual(self.s.total_steps,2)
        self.s.run_slice(cancel,seconds=10)
        self.assertEqual(self.s.total_steps,2)
        self.assertIsNone(self.s.snapshot(include_frame=False)["rgb"])

    def test_persistent_session_history(self):
        from environment.history import list_runs,read_run
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"history.sqlite3"
            self.s.close()
            self.s.start({},policy="model",history_path=path)
            self.s.manager.terminal=0
            self.s.step()
            snap=self.s.snapshot()
            self.assertIsNotNone(snap["history_run"])
            self.s.reset(1)
            self.s.stop()
            row=list_runs(path)[0]
            self.assertEqual(row["status"],"stopped")
            self.assertEqual(row["latest_steps"],2)
            self.assertEqual(row["completed"],1)
            self.assertEqual(read_run(path,row["id"])["events"][0]["kind"],"reset")

    def test_manual_recording_and_crash_boundary(self):
        from unittest.mock import patch
        from environment.demonstrations import DemoWriter,list_demos,iter_chunks
        class One(FakeManager):
            def __init__(self,config):
                super().__init__(config)
                self.num_envs=1
        with tempfile.TemporaryDirectory() as tmp, patch("environment.agent_session.DemoWriter",
                side_effect=lambda *a,**k:DemoWriter(*a,**k,chunk_size=2,min_free_bytes=0)):
            self.s.close()
            self.s.manager_factory=One
            self.s.start({},policy="manual")
            self.assertIsNone(self.s.model)
            self.assertIsNone(self.s.trainer)
            with self.assertRaises(ValueError):
                self.s.step()
            self.s.manual_step(3)  # not recorded
            self.s.start_recording(tmp)
            self.s.manual_step(5)
            self.s.manual_step(5)
            self.s.manager.fail=0
            self.s.manager.crash=True
            self.s.manual_step(7)  # crash has no real next frame
            self.s.manual_step(9)  # new generation starts independent segment
            self.s.stop_recording()
            m=sorted(list_demos(tmp),key=lambda x:x["created"])
            self.assertEqual([x["steps"] for x in m],[2,1])
            self.assertEqual(m[0]["start_step"],1)
            self.assertEqual(m[0]["end_reason"],"crash")
            np.testing.assert_array_equal(next(iter_chunks(m[0]["path"]))["actions"],[5,5])
            np.testing.assert_array_equal(next(iter_chunks(m[1]["path"]))["actions"],[9])
            self.assertEqual(self.s.demo_count,3)
            self.s.stop()

    def test_manual_human_preview_keeps_ascii_observation(self):
        import zlib
        class One(FakeManager):
            def __init__(self,config):
                super().__init__(config)
                self.num_envs=1
            def info(self,i):
                info=super().info(i)
                info["capture_profile_id"]="ascii-rgb640x480-experimental"
                if self.steps[i]<2:
                    raw=bytes([90+self.steps[i]])*(8*6*3)
                    info["_highlight"]=("human",8,6,zlib.compress(raw))
                return info
        self.s.close()
        self.s.manager_factory=One
        self.s.start({},policy="manual")
        snap=self.s.snapshot()
        self.assertEqual(snap["manual_rgb"].shape,(6,8,3))
        self.assertTrue(np.all(snap["manual_rgb"]==90))
        self.assertTrue(np.all(snap["rgb"]==10))
        self.s.manual_step(3)
        snap=self.s.snapshot()
        self.assertTrue(np.all(snap["manual_rgb"]==91))
        self.assertTrue(np.all(snap["rgb"]==1))
        self.assertNotIn("_highlight",self.s.infos[0])
        self.s.manual_step(3)
        self.assertIsNone(self.s.snapshot()["manual_rgb"])
        self.assertTrue(np.all(self.s.snapshot()["rgb"]==2))

    def test_batch_and_preview(self):
        self.s.step()
        snap = self.s.snapshot(1,9)
        self.assertEqual(self.s.model.calls,1)
        self.assertEqual(snap["total_steps"],2)
        self.assertEqual(snap["rows"][1]["action"],2)
        self.assertAlmostEqual(snap["rows"][1]["probability"],.75)
        self.assertEqual(snap["rgb"].shape,(480,640,3))
        self.assertTrue((snap["rgb"] == 1).all())
        old = self.s.snapshot(1,0)["rgb"]
        self.assertTrue((old == 11).all())
        self.s.window(1, False)
        self.assertEqual(self.s.manager.window_request,(1,"hide_window"))

    def test_partial_failure_and_recovery(self):
        self.s.manager.fail = 0
        with self.assertRaises(VectorError):
            self.s.step()
        self.assertFalse(self.s.ready)
        self.assertEqual(self.s.total_steps,1)
        self.assertEqual(self.s.infos[1]["step_id"],1)
        with self.assertRaises(RuntimeError):
            self.s.step()
        self.s.recover(0,force=True)
        self.s.step()
        self.assertEqual([x["step_id"] for x in self.s.infos],[1,2])
        self.assertEqual(self.s.total_steps,3)

    def test_restart_failure_keeps_confirmed_transitions(self):
        from unittest.mock import Mock, patch
        self.s.manager.fail = 0
        self.s.manager.crash = True
        trainer = self.s.trainer = Mock(failed=False, success=None)
        self.addCleanup(setattr, self.s, "trainer", None)
        with patch.object(self.s.manager, "recover_at", side_effect=OSError("busy port")):
            with self.assertRaises(VectorError):
                self.s.step()
        self.assertEqual(self.s.records[0]["crashes"], 1)
        self.assertEqual(trainer.record.call_count, 2)
        trainer.discard.assert_not_called()
        self.assertEqual(self.s.faults, {0: "busy port"})

    def test_crash_penalty_and_automatic_recovery(self):
        self.s.manager.fail = 0
        self.s.manager.crash = True
        old_gen = self.s.infos[0]["generation_id"]
        rows = self.s.step()
        self.assertTrue(self.s.ready)
        self.assertEqual(self.s.total_steps, 2)
        self.assertEqual(self.s.records[0]["total_reward"], -100)
        self.assertEqual(self.s.records[0]["crashes"], 1)
        self.assertEqual(self.s.records[0]["episodes"], 1)
        self.assertTrue(rows[0][2])
        self.assertFalse(rows[0][3])
        self.assertEqual(rows[0][4]["reason"], "crash")
        self.assertTrue(rows[0][4]["synthetic_terminal"])
        self.assertNotEqual(self.s.infos[0]["generation_id"], old_gen)
        self.assertEqual([x["step_id"] for x in self.s.infos], [0, 1])
        self.s.step()
        self.assertEqual([x["step_id"] for x in self.s.infos], [1, 2])
        self.assertEqual(self.s.records[0]["crashes"], 1)
        stats = self.s.snapshot()["statistics"]
        self.assertEqual(sum(n for _, n in stats["actions"]), 4)
        self.assertEqual(stats["episodes"][0]["reason"], "crash")
        self.assertEqual(stats["episodes"][0]["diagnostic"]["exit_code"], 1)
        self.assertEqual(stats["episodes"][0]["diagnostic"]["exit_hex"], "0x00000001")
        self.assertTrue(stats["episodes"][0]["last_action"])
        self.assertEqual(stats["episodes"][0]["reward"], -100)
        self.assertEqual(stats["no_time_steps"], 3)

    def test_activity_statistics_ignore_synthetic_crash_and_count_capped_events(self):
        from unittest.mock import patch
        original_info = self.s.manager.info
        key = "activity.discover_new_tile"
        self.s.demo_settings["rewards"] = {"discover_new_tile": .001}

        def activity_info(i):
            info = original_info(i)
            if info["step_id"]:
                info["reward_details"] = {key: .3}
                info["reward_events"] = [{"type": key, "amount": 1, "reward": .001}]
                info["omitted_reward_events"] = 299
            return info

        with patch.object(self.s.manager, "info", side_effect=activity_info):
            self.s.step()
            self.assertEqual(self.s.activity_events[key], 600)
            self.s.manager.fail = 0
            self.s.manager.crash = True
            rows = self.s.step()
        self.assertEqual(self.s.activity_events[key], 900)
        self.assertAlmostEqual(self.s.activity_totals[key], .9)
        self.assertEqual(rows[0][4]["reward_details"], {"event.crash": -100})
        self.assertEqual(rows[0][4]["reward_events"], [])

    def test_crash_penalty_independent_of_death(self):
        for penalty in (0, -1000):
            with self.subTest(penalty=penalty), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "rewards.json"
                path.write_text(json.dumps({"death": -25, "crash": penalty}), encoding="utf-8")
                self.s.close()
                self.s.start({"reward_config": str(path)}, policy="model")
                self.s.manager.fail = 0
                self.s.manager.crash = True
                rows = self.s.step()
                self.assertEqual(rows[0][1], penalty)
                self.assertEqual(self.s.records[0]["total_reward"], penalty)
                self.assertEqual(self.s.records[0]["crashes"], 1)
                self.assertTrue(self.s.ready)

    def test_death_diagnostic_is_preserved(self):
        from unittest.mock import patch
        original_info = self.s.manager.info
        def info(i):
            data = original_info(i)
            if i == 0 and data["step_id"]:
                data.update(reason="death",death_cause="fatal_attack",death_detail="head: zombie")
            return data
        self.s.manager.terminal = 0
        with patch.object(self.s.manager,"info",side_effect=info):
            self.s.step()
        episode = self.s.snapshot()["statistics"]["episodes"][0]
        self.assertEqual(episode["reason"],"death")
        self.assertEqual(episode["cause"],"fatal_attack")
        self.assertEqual(episode["diagnostic"]["message"],"head: zombie")
        self.assertTrue(episode["last_action"])

    def test_terminal_and_explicit_reset(self):
        self.s.manager.terminal=0
        self.s.step()
        self.assertEqual([x["step_id"] for x in self.s.infos],[0,1])
        self.assertEqual(self.s.records[0]["episodes"],1)
        self.assertEqual(self.s.records[0]["total_reward"],.25)
        self.assertEqual(self.s.records[0]["episode_reward"],0)
        self.s.reset(1)
        self.assertEqual(self.s.infos[1]["step_id"],0)
        self.assertEqual(self.s.records[1]["total_reward"],.25)
        m=self.s.manager
        self.s.close()
        self.assertTrue(m.closed)
        self.assertFalse(self.s.ready)


if __name__ == "__main__":
    unittest.main()
