"""Process ownership, per-slot recovery and configuration regression tests."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment import InstanceManager, VectorError
from environment.env import Discrete, ObservationSpace
from environment.frame_buffer import SHAPE
from environment.instance_manager import check_port, load_config


class FakeProcess:
    next_pid = 200000000
    def __init__(self):
        FakeProcess.next_pid += 1
        self.pid = FakeProcess.next_pid
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("fake", timeout)
        return self.returncode


class FakeEnv:
    def __init__(self, slot, config):
        self.owner = threading.get_ident()
        self.index, self.generation_id = slot.index, slot.generation_id
        self.process = slot.process
        self.action_space = Discrete(136)
        self.observation_space = ObservationSpace()
        self.episodes = self.steps = self.pulses = 0
        self.closed = False

    def reset(self):
        assert self.owner == threading.get_ident()
        self.episodes += 1
        self.steps = 0
        return np.full(SHAPE, self.index, np.uint8), {"generation_id": self.generation_id,
                                                      "episode_id": self.episodes}

    def step(self, action):
        assert self.owner == threading.get_ident()
        if self.process.poll() is not None:
            raise RuntimeError("exited")
        self.steps += 1
        return np.full(SHAPE, self.index, np.uint8), 0.0, False, False, {
            "generation_id": self.generation_id, "step_id": self.steps}

    def idle_heartbeat(self):
        assert self.owner == threading.get_ident()
        self.pulses += 1

    def metrics(self):
        return {"episodes": self.episodes, "steps": self.steps}

    def close(self):
        assert self.owner == threading.get_ident()
        self.closed = True


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "game").touch()
        (self.root / "profile.json").write_text("{}")
        self.config = dict(executable="game", character_profile="profile.json",
                           instances_directory="instances", instance_count=2,
                           monitor_interval_sec=.01, heartbeat_interval_sec=.05,
                           restart_delays_sec=[.01,.02,.03])
        self.processes = []
        self.calls = []

    def popen(self, args, **kwargs):
        self.calls.append((args, kwargs))
        proc = FakeProcess()
        self.processes.append(proc)
        return proc

    def manager(self, **overrides):
        return InstanceManager({**self.config, **overrides}, root=self.root,
                               popen=self.popen, port_check=lambda port: None, env_factory=FakeEnv)

    def test_manual_preview_resolution_is_isolated(self):
        with self.manager(instance_count=1,offscreen=False,manual_preview_height=1080):
            self.assertEqual(self.calls[-1][1]["env"]["CDDA_AI_MANUAL_PREVIEW_HEIGHT"],"1080")
        with self.manager():
            self.assertNotIn("CDDA_AI_MANUAL_PREVIEW_HEIGHT",self.calls[-1][1]["env"])
        with self.assertRaisesRegex(ValueError,"Manual preview resolution"):
            self.manager(manual_preview_height=1440)
        with self.assertRaisesRegex(ValueError,"Invalid manual preview height"):
            self.manager(manual_preview_height=9000)

    def test_resize_preserves_survivors_and_reaps_removed(self):
        with self.manager() as m:
            vec = m.vector_env
            vec.reset_rows()
            vec.step_rows([1, 2])
            survivors = [s.process for s in m.slots]
            owners = list(m._vector._envs)
            rows = m.resize(4, lambda *args: None)
            self.assertEqual(set(rows), {2, 3})
            self.assertEqual(vec.num_envs, 4)
            self.assertEqual(m._vector._envs[:2], owners)
            self.assertEqual([s.process for s in m.slots[:2]], survivors)
            rows = vec.step_rows([1, 2, 3, 4])
            self.assertEqual([rows[i][-1]["step_id"] for i in range(4)], [2, 2, 1, 1])
            removed = m.slots[2:]
            m.resize(2, lambda *args: None)
            self.assertEqual(vec.num_envs, 2)
            self.assertTrue(all(s.process.poll() is not None for s in removed))
            self.assertEqual(m.config["instance_count"], 2)
            self.assertEqual(vec.step_rows([1, 2])[0][-1]["step_id"], 3)
            m.resize(3, lambda *args: None)
            self.assertNotEqual(m.slots[2].generation_id, removed[0].generation_id)
        self.assertTrue(all(p.poll() is not None for p in self.processes))

    def test_resize_rejects_bad_new_observation_without_resetting_survivors(self):
        with self.manager() as m:
            vec = m.vector_env
            vec.reset_rows()
            vec.step_rows([1, 2])
            peers = list(m.slots)
            def reject(*args):
                raise ValueError("invalid new observation")
            with self.assertRaisesRegex(ValueError, "invalid new observation"):
                m.resize(4, reject)
            self.assertEqual(m.slots, peers)
            self.assertEqual(vec.num_envs, 2)
            self.assertEqual(m.config["instance_count"], 2)
            self.assertTrue(all(p.poll() is not None for p in self.processes[2:]))
            self.assertEqual(vec.step_rows([1, 2])[1][-1]["step_id"], 2)

    def test_resize_rejects_occupied_port_before_spawn(self):
        with self.manager() as m:
            vec = m.vector_env
            vec.reset_rows()
            before = len(self.processes)
            def busy(port):
                if port == m.config["base_port"] + 3:
                    raise OSError("occupied")
            m._port_check = busy
            with self.assertRaisesRegex(OSError, "occupied"):
                m.resize(4, lambda *args: None)
            self.assertEqual(len(self.processes), before)
            self.assertEqual(vec.num_envs, 2)

    def test_session_live_settings_wait_for_empty_rollout_and_keep_optimizer(self):
        from types import SimpleNamespace
        from dataclasses import asdict
        from unittest.mock import patch
        from environment.agent_session import AgentSession
        from environment.ppo import PPOConfig
        from environment.autonomy import Autonomy, AutonomyConfig
        from environment.evaluation import EvaluationConfig

        class InitialEnv(FakeEnv):
            def reset(self):
                obs, info = super().reset()
                info.update(instance_id=str(self.index), capture_profile_id="fake",
                            step_id=0, input_source="initial")
                return obs, info

        rewards = self.root / "rewards.json"
        rewards.write_text("{}", encoding="utf-8")

        def factory(config):
            return InstanceManager(dict(self.config, reward_config=str(rewards)), root=self.root, popen=self.popen,
                                   port_check=lambda port: None, env_factory=InitialEnv)

        session = AgentSession(manager_factory=factory)
        session.start({}, policy="random")
        self.addCleanup(session.close)
        old_obs = list(session.observations)
        old_process = session.manager.slots[0].process
        optimizer = SimpleNamespace(param_groups=[{"lr": .0003}], state={"moments": object()})
        trainer = SimpleNamespace(config=PPOConfig(), slots=2, failed=False, updates=7,
                                  buffer=SimpleNamespace(rows=[object()]), optimizer=optimizer)
        session.trainer = trainer
        session.autonomy = Autonomy(AutonomyConfig(min_ram_mib=0), 0, 7)
        session.checkpoints = SimpleNamespace(metadata={"slots": 2}, keep=5)
        session.eval_config = EvaluationConfig()
        self.addCleanup(setattr, session, "trainer", None)
        config = asdict(PPOConfig(horizon=32, learning_rate=.001))
        with patch("environment.agent_session.check_memory", side_effect=lambda b,r:b), \
                patch.object(session, "save_checkpoint") as save:
            session.request_settings(count=3, ppo=config, checkpoint_interval=4,
                                     autonomy=asdict(AutonomyConfig(min_ram_mib=0, retries=8)))
            self.assertIsNotNone(session.pending_settings)
            self.assertEqual(len(session.records), 2)
            self.assertEqual(session.checkpoint_interval, 4)
            self.assertEqual(session.autonomy.config.retries, 8)
            self.assertEqual(optimizer.param_groups[0]["lr"], .0003)
            trainer.buffer.rows.clear()
            session._apply_pending_settings()
            self.assertIsNone(session.pending_settings)
            self.assertEqual(len(session.records), 3)
            self.assertEqual(trainer.slots, 3)
            self.assertEqual(trainer.config.horizon, 32)
            self.assertEqual(optimizer.param_groups[0]["lr"], .001)
            self.assertIs(trainer.optimizer, optimizer)
            self.assertIs(session.observations[0], old_obs[0])
            self.assertIs(session.manager.slots[0].process, old_process)
            self.assertEqual(trainer.updates, 7)
            save.assert_called_once()
            session.records[2]["steps"] = 5
            session.request_settings(count=2, ppo=config)
            self.assertEqual(session.archived_slot_totals["steps"], 5)
            self.assertEqual(len(session.records), 2)
            self.assertEqual(session.checkpoints.metadata["slots"], 2)

    def test_practice_resize_requires_ack_before_committing_new_slots(self):
        from environment.agent_session import AgentSession
        from environment.practice import Curriculum, Practice

        class InitialEnv(FakeEnv):
            def reset(self):
                obs, info = super().reset()
                info.update(instance_id=str(self.index), capture_profile_id="fake",
                            step_id=0, input_source="initial")
                return obs, info

        rewards = self.root / "rewards.json"
        rewards.write_text("{}", encoding="utf-8")
        def factory(config):
            return InstanceManager(dict(self.config, reward_config=str(rewards)), root=self.root,
                                   popen=self.popen, port_check=lambda port: None, env_factory=InitialEnv)
        session = AgentSession(manager_factory=factory)
        session.start({}, policy="random")
        self.addCleanup(session.close)
        manager = session.manager
        peers = list(manager.slots)
        session.curriculum = manager.curriculum = Curriculum(Practice(enabled=True, normal_slots=2))
        self.assertIn("не подтвердила", session.request_settings(count=3))
        self.assertEqual(manager.slots, peers)
        self.assertEqual(len(session.infos), 2)
        self.assertEqual(len(session.records), 2)
        self.assertTrue(session.ready)
        self.assertTrue(self.processes[-1].terminated)

        def acknowledge(args, **kwargs):
            directory = Path(args[args.index("--userdir")+1])
            (directory/"practice-ready.json").write_text(json.dumps(
                dict(skill="drink", level=0, placed=0)), encoding="utf-8")
            return self.popen(args, **kwargs)
        manager._popen = acknowledge
        session.request_settings(count=3)
        self.assertTrue(session.ready)
        self.assertEqual(session.records[2]["practice"]["skill"], "drink")
        self.assertEqual(manager.slots[:2], peers)

    def test_autoscale_hysteresis_and_bounds(self):
        from environment.autonomy import AutonomyConfig, scale_target
        mib = 1048576
        c = AutonomyConfig(autoscale=True, scale_min=1, scale_max=4,
                           min_ram_mib=512, scale_ram_margin_mib=1024,
                           scale_vram_margin_mib=512)
        def target(n, ram, gpu=None, rss=1000):
            return scale_target(c, n, ram*mib, 2000*mib, 3000*mib,
                                None if rss is None else rss*mib,
                                None if gpu is None else gpu*mib)
        self.assertEqual(target(2, 2000), 1)
        self.assertEqual(target(1, 2000), 1)
        self.assertEqual(target(2, 5000), 2)
        self.assertEqual(target(2, 9000), 3)
        self.assertEqual(target(4, 9000), 4)
        self.assertEqual(target(2, 9000, 100), 1)
        self.assertEqual(target(2, 9000, 800), 2)
        self.assertEqual(target(2, 9000, 2048), 3)
        self.assertEqual(target(2, 9000, rss=None), 2)
        self.assertEqual(scale_target(AutonomyConfig(), 2, 0, 0, 0, 0), 2)
        with self.assertRaises(ValueError):
            AutonomyConfig(autoscale=True, scale_min=5, scale_max=4)

    def test_random_worlds_and_fixed_zero(self):
        with self.manager() as manager:
            self.assertEqual([s.seed for s in manager.slots], [None, None])
            for args, _ in self.calls:
                self.assertNotIn("--ai-episode-seed", args)
        self.calls.clear()
        with self.manager(seed_mode="fixed", seed=0) as manager:
            for args, _ in self.calls:
                self.assertEqual(args[args.index("--ai-episode-seed")+1], "0")

    def test_isolated_launch_recovery_and_cleanup(self):
        with self.manager(seed_mode="sequence") as m:
            vec = m.vector_env
            batch, infos = vec.reset()
            self.assertEqual(batch.shape, (2,)+SHAPE)
            self.assertNotEqual(m.slots[0].directory,m.slots[1].directory)
            self.assertNotEqual(m.slots[0].token,m.slots[1].token)
            self.assertEqual([s.seed for s in m.slots],[12345,12346])
            for i, (args, kwargs) in enumerate(self.calls):
                self.assertIn(str(12345+i),args)
                self.assertIn("--ai-keep-worlds",args)
                self.assertIn("--ai-offscreen",args)
                self.assertIn("--ai-fixed-layout",args)
                self.assertIn("--ai-no-sound",args)
                self.assertFalse(kwargs["shell"])
                self.assertNotIn(kwargs["env"]["CDDA_AI_TOKEN"],args)
            _,_,_,_, old = vec.step([1,2])
            old_dir = m.slots[0].directory
            old_token = m.slots[0].token
            old_process = m.slots[0].process
            healthy = m.slots[1].process
            old_process.returncode = 9
            with self.assertRaises(VectorError) as caught:
                vec.step([1,2])
            self.assertEqual(set(caught.exception.errors), {0})
            self.assertEqual(set(caught.exception.results), {1})
            self.assertEqual(caught.exception.errors[0].exit_code, 9)
            self.assertEqual(caught.exception.errors[0].generation_id, old[0]["generation_id"])
            # Healthy index advances exactly once even in a partial batch.
            self.assertEqual(caught.exception.results[1][-1]["step_id"], 2)
            self.assertEqual(vec.step_at(1,2)[-1]["step_id"],3)
            deadline = time.monotonic()+2
            while m.slots[0].process is old_process and time.monotonic()<deadline:
                time.sleep(.01)
            _, new = m.recover_at(0)
            self.assertNotEqual(new["generation_id"],old[0]["generation_id"])
            self.assertNotEqual(m.slots[0].token,old_token)
            self.assertIs(m.slots[1].process,healthy)
            self.assertTrue(old_dir.exists())
            _,_,_,_, now = vec.step([1,2])
            self.assertEqual(now[0]["step_id"],1)
            self.assertEqual(now[1]["step_id"],4)
            self.assertEqual(len(m.snapshot()),2)
        self.assertTrue(all(p.poll() is not None for p in self.processes))

    def test_direct_rows_preserve_healthy_slots_after_crash(self):
        with self.manager() as m:
            vec = m.vector_env
            self.assertEqual(set(vec.reset_rows()), {0, 1})
            rows = vec.step_rows([1, 2])
            self.assertEqual([rows[i][-1]['step_id'] for i in range(2)], [1, 1])
            m.slots[0].process.returncode = 9
            with self.assertRaises(VectorError) as caught:
                vec.step_rows([1, 2])
            self.assertEqual(set(caught.exception.errors), {0})
            self.assertEqual(set(caught.exception.results), {1})
            self.assertEqual(caught.exception.results[1][-1]['step_id'], 2)

    def test_invalid_partial_batch_never_advances_healthy_peer(self):
        with self.manager() as m:
            vec=m.vector_env
            vec.reset_rows()
            m.slots[0].process.returncode=9
            peer=m._vector._envs[1]
            for method in (vec.step,vec.step_rows):
                for invalid in ([1],[-1,2],[1,999999]):
                    with self.assertRaises(ValueError):
                        method(invalid)
                    self.assertEqual(peer.steps,0)
            with self.assertRaises(VectorError) as caught:
                vec.step_rows([1,2])
            self.assertEqual(set(caught.exception.errors),{0})
            self.assertEqual(set(caught.exception.results),{1})
            self.assertEqual(peer.steps,1)

    def test_parallel_reset_rows(self):
        with self.manager() as m:
            vec=m.vector_env
            vec.reset_rows()
            rows=vec.reset_many([0,1])
            self.assertEqual(set(rows),{0,1})
            self.assertEqual([rows[i][1]["episode_id"] for i in range(2)],[2,2])
            with self.assertRaises(ValueError):
                vec.reset_many([0,0])
            m.slots[0].process.returncode=9
            with self.assertRaises(VectorError) as caught:
                vec.reset_many([0,1])
            self.assertEqual(set(caught.exception.errors),{0})
            self.assertEqual(caught.exception.results[1][1]["episode_id"],3)

    def test_peer_lease_renewed_during_single_slot_reset_and_recovery(self):
        class SlowEnv(FakeEnv):
            def reset(self):
                # Longer than several configured keepalive intervals.
                if self.index == 0:
                    time.sleep(.25)
                return super().reset()

        with InstanceManager(self.config, root=self.root, popen=self.popen,
                             port_check=lambda port: None, env_factory=SlowEnv) as m:
            vec = m.vector_env
            vec.reset()
            # Hold the supervisor lock to ensure only vector keepalive can pulse.
            with m._lock:
                peer = m._vector._envs[1]
                before = peer.pulses
                vec.reset_at(0)
                self.assertGreater(peer.pulses, before)
                before = peer.pulses
                generation = peer.generation_id
                m.slots[0].process.kill()
                m.recover_at(0)
                self.assertGreater(peer.pulses, before)
                self.assertEqual(peer.generation_id, generation)
                self.assertEqual(peer.steps, 0)
                _, _, _, _, infos = vec.step([1, 2])
                self.assertEqual([i["step_id"] for i in infos], [1, 1])

    def test_visible_launch_and_sound(self):
        with self.manager(offscreen=False, fixed_layout=True, sound=True):
            for args, _ in self.calls:
                self.assertNotIn("--ai-offscreen", args)
                self.assertIn("--ai-fixed-layout", args)
                self.assertNotIn("--ai-no-sound", args)
        with self.assertRaises(ValueError):
            self.manager(offscreen=True, fixed_layout=False)

    def test_disabled_restart_and_forced_recovery(self):
        with self.manager(restart_on_crash=False) as m:
            m.vector_env.reset()
            m.slots[0].process.returncode = 2
            with self.assertRaises(RuntimeError):
                m.recover_at(0)
            self.assertEqual(len(self.processes),2)
            m.recover_at(0,force=True)
            self.assertEqual(len(self.processes),3)

    def test_occupied_port_detected_before_launch(self):
        def reject(port):
            if port == 15002:
                raise OSError("occupied")
        m = InstanceManager(self.config, root=self.root, popen=self.popen,
                            port_check=reject, env_factory=FakeEnv)
        with self.assertRaises(OSError):
            m.start()
        self.assertEqual(self.processes,[])

    def test_partial_launch_cleanup(self):
        def fail_second(args, **kw):
            if self.processes:
                raise OSError("spawn failed")
            return self.popen(args,**kw)
        m = InstanceManager(self.config, root=self.root, popen=fail_second,
                            port_check=lambda p:None, env_factory=FakeEnv)
        with self.assertRaises(OSError):
            m.start()
        self.assertEqual(len(self.processes),1)
        self.assertTrue(self.processes[0].terminated)

    def test_restart_budget(self):
        with self.manager(max_restart_attempts=2, restart_delays_sec=[0]) as m:
            m.vector_env.reset()
            m._popen = lambda *a,**k: (_ for _ in ()).throw(OSError("failed"))
            m.slots[0].process.returncode = 1
            deadline=time.monotonic()+2
            while m.slots[0].attempts<2 and time.monotonic()<deadline:
                time.sleep(.01)
            self.assertEqual(m.slots[0].attempts,2)
            with self.assertRaises(RuntimeError):
                m.recover_at(0)

    def test_config_and_port(self):
        for change in ({"base_port":65535},{"seed_mode":"sequence","seed":0xffffffff},
                       {"frame_source":"bad"},{"heartbeat_interval_sec":30}):
            with self.assertRaises(ValueError):
                load_config({**self.config,**change},self.root)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            sock.listen()
            with self.assertRaises(OSError):
                check_port(sock.getsockname()[1])

    @unittest.skipIf(sys.platform == "win32", "Windows uses exclusive address binding")
    def test_port_reusable_after_server_closes_first(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            addr = listener.getsockname()
            with self.assertRaises(OSError):
                check_port(addr[1])
            with socket.create_connection(addr, timeout=2) as client:
                connection, _ = listener.accept()
                connection.close()
                self.assertEqual(client.recv(1), b"")
        check_port(addr[1])

    def test_real_owned_subprocesses_are_stopped(self):
        # A harmless sleeping Python child substitutes for the game executable.
        def real_popen(args,**kwargs):
            p = subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"],**kwargs)
            self.processes.append(p)
            return p
        with InstanceManager(self.config,root=self.root,popen=real_popen,
                             port_check=lambda p:None,env_factory=FakeEnv) as m:
            m.vector_env.reset()
            self.assertTrue(all(p.poll() is None for p in self.processes))
        self.assertTrue(all(p.poll() is not None for p in self.processes))


if __name__ == "__main__":
    unittest.main()
