"""Single-owner inference session used by the desktop operator GUI.

All methods are called on one application worker. InstanceManager keeps
each ZeroMQ socket on its own worker. Optional PPO on the same controller worker; no separate viewer socket.
"""
from collections import Counter, deque
import math
import json
from pathlib import Path
import os
import time

import numpy as np

from .env import load_manifest
from .frame_buffer import SHAPE
from .instance_manager import InstanceManager, InstanceLost
from .model_adapter import ModelAdapter
from .ppo import PPOConfig, PPOTrainer
from .vector_env import VectorError


class AgentSession:
    def __init__(self, manager_factory=InstanceManager, model_factory=ModelAdapter):
        self.manager_factory = manager_factory
        self.model_factory = model_factory
        self.manager = None
        self.model = None
        self.observations = []
        self.infos = []
        self.records = []
        self.faults = {}
        self.events = deque(maxlen=150)
        self.actions = load_manifest()[0]
        self.inference_ms = self.game_ms = 0.0
        self.policy = ""
        self.device = ""
        self.started = 0.0
        self.total_steps = 0
        self.rng = None
        self.last_attempt = []
        self.crash_penalty = -100.0
        self.auto_recover_crashes = True
        self.last_transitions = {}
        self.action_counts = Counter()
        self.reward_totals = Counter()
        self.episode_history = deque(maxlen=2000)
        self.no_time_steps = 0
        self.game_seconds = 0.0
        self.trainer = None

    def _event(self, message):
        self.events.append(f"{time.strftime('%H:%M:%S')}  {message}")

    def start(self, config, *, policy="model", device="auto", checkpoint=None, seed=123,
              factory="cdda_agent:create_model", inference_options=None, training_options=None):
        if self.manager is not None:
            raise RuntimeError("Session already started")
        if policy not in ("model", "random", "training"):
            raise ValueError("Invalid policy")
        self.faults.clear()
        self.events.clear()
        self.action_counts.clear()
        self.reward_totals.clear()
        self.episode_history.clear()
        self.no_time_steps = 0
        self.game_seconds = 0.0
        self.total_steps = 0
        self.last_attempt = []
        self.inference_ms = self.game_ms = 0.0
        self.rng = np.random.default_rng(seed)
        self.policy = policy
        self.trainer = None
        ppo_config = PPOConfig(**(training_options or {})) if policy == "training" else None
        # Load the model before launching games; avoid spending their lease on imports.
        self.model = self.model_factory(factory, len(self.actions), device, checkpoint, seed, **(inference_options or {})) if policy in ("model", "training") else None
        self.device = str(self.model.device) if self.model is not None else "random"
        try:
            manager = self.manager_factory(config)
            self.manager = manager
            cfg = getattr(manager, "config", config if isinstance(config, dict) else {})
            self.auto_recover_crashes = cfg.get("restart_on_crash", True)
            self.crash_penalty = -100.0
            if cfg.get("reward_config"):
                rewards = json.loads(Path(cfg["reward_config"]).read_text(encoding="utf-8"))
                penalty = rewards.get("crash", -100.0)
                if type(penalty) not in (int, float):
                    raise ValueError("Invalid crash penalty")
                self.crash_penalty = float(penalty)
            if not math.isfinite(self.crash_penalty) or self.crash_penalty > 0:
                raise ValueError("Invalid crash penalty")
            self.last_transitions = {}
            manager.start()
            env = manager.vector_env
            if env.action_space.n != len(self.actions):
                raise ValueError("Action manifest mismatch")
            n = env.num_envs
            if ppo_config is not None:
                self.trainer = PPOTrainer(self.model, ppo_config, n, seed)
            self.observations = [None] * n
            self.infos = [None] * n
            self.records = [dict(steps=0, episodes=0, crashes=0, total_reward=0.0) for _ in range(n)]
            batch, infos = env.reset()
            if batch.shape != (n,) + SHAPE or batch.dtype != np.uint8 or len(infos) != n:
                raise ValueError("Invalid initial batch")
            for i in range(n):
                self._initial(i, batch[i], infos[i])
            self.started = time.monotonic()
            self._event(f"Запущено экземпляров: {n}; режим: {self.device}")
        except BaseException:
            self.close()
            raise

    def _initial(self, i, obs, info):
        if (obs.shape != SHAPE or obs.dtype != np.uint8 or info["step_id"] != 0
                or info["input_source"] != "initial"
                or not all(np.array_equal(obs[0], frame) for frame in obs[1:])):
            raise ValueError("Invalid initial observation/FIFO")
        self.observations[i], self.infos[i] = obs, dict(info)
        self.records[i].update(episode_reward=0.0, reward=None, action=None,
                               value=None, probability=None, episode_steps=0, episode_game_seconds=0.0)
        self.faults.pop(i, None)

    @property
    def ready(self):
        return (self.manager is not None and bool(self.observations) and not self.faults
                and not (self.trainer is not None and self.trainer.failed))

    def _active(self):
        if self.manager is None:
            raise RuntimeError("Session not started")
        return self.manager.vector_env

    def _transition(self, i, row, action, value, log_prob):
        obs, reward, terminated, truncated, info = row
        old, prev = self.observations[i], self.infos[i]
        if (obs.shape != SHAPE or obs.dtype != np.uint8
                or not np.array_equal(old[1:], obs[:-1])
                or any(info[k] != prev[k] for k in ("instance_id", "generation_id", "episode_id", "capture_profile_id"))
                or info["step_id"] != prev["step_id"] + 1
                or info["input_source"] != "ai"
                or not math.isfinite(float(reward))
                or (terminated and truncated)):
            raise ValueError("Invalid completed transition")
        if self.trainer is not None:
            self.trainer.record(i, old, prev, row, action, value, log_prob)
        self.observations[i], self.infos[i] = obs, dict(info)
        record = self.records[i]
        record["steps"] += 1
        record["episode_steps"] += 1
        record["total_reward"] += float(reward)
        record["episode_reward"] += float(reward)
        record.update(reward=float(reward), action=int(action),
                      value=None if value is None else float(value),
                      probability=None if log_prob is None else math.exp(float(log_prob)))
        self.total_steps += 1
        self.action_counts[int(action)] += 1
        for key, amount in info.get("reward_breakdown", {}).items():
            self.reward_totals[key] += float(amount)
        elapsed = float(info.get("game_elapsed_seconds", 0.0))
        if not info.get("synthetic_terminal"):
            self.no_time_steps += int(elapsed == 0)
        self.game_seconds += elapsed
        record["episode_game_seconds"] += elapsed
        if terminated or truncated:
            record["episodes"] += 1
            self.episode_history.append(dict(slot=i+1, episode=info["episode_id"],
                generation=info["generation_id"], steps=record["episode_steps"],
                seconds=record["episode_game_seconds"], reward=record["episode_reward"],
                reason=info.get("reason") or ("terminated" if terminated else "truncated")))
            self._event(f"#{i+1}: эпизод завершён ({info.get('reason') or 'terminal'}), "
                        f"награда {record['episode_reward']:+.3f}")
            return True
        return False

    def _crash_transition(self, i, exc, action, value, log_prob):
        # No frame was received. Repeat the last known frame only as a terminal
        # placeholder; never bootstrap or present it as a new game capture.
        old = self.observations[i]
        obs = np.concatenate((old[1:], old[-1:]), axis=0)
        info = dict(self.infos[i], step_id=self.infos[i]["step_id"] + 1,
                    input_source="ai", reason="crash", crash_exit_code=exc.exit_code,
                    game_elapsed_seconds=0.0, synthetic_terminal=True,
                    reward_breakdown=dict(state=0.0, change=0.0, event=self.crash_penalty, survival=0.0))
        row = (obs, self.crash_penalty, True, False, info)
        self._transition(i, row, action, value, log_prob)
        self.records[i]["crashes"] += 1
        return row

    def step(self):
        env = self._active()
        self.last_transitions = {}
        if not self.ready:
            raise RuntimeError("Recover or restart failed slots before continuing")
        t = time.perf_counter()
        if self.model is not None:
            actions, values, probs = (self.model.select(np.stack(self.observations), self.infos)
                                      if isinstance(self.model, ModelAdapter) else self.model.select(np.stack(self.observations)))
        else:
            actions = self.rng.integers(env.action_space.n, size=env.num_envs)
            values = probs = [None] * env.num_envs
        self.inference_ms = (time.perf_counter() - t) * 1000
        self.last_attempt = [
            dict(slot=i, instance_id=info["instance_id"], generation_id=info["generation_id"],
                 episode_id=info["episode_id"], step_id=info["step_id"]+1,
                 action=int(actions[i]), action_name=self.actions[int(actions[i])]["name"])
            for i, info in enumerate(self.infos)
        ]
        t = time.perf_counter()
        failures = {}
        try:
            batch, rewards, terminated, truncated, infos = env.step(actions)
            rows = {i: (batch[i], rewards[i], terminated[i], truncated[i], infos[i])
                    for i in range(env.num_envs)}
        except VectorError as exc:
            rows, failures = exc.results, dict(exc.errors)
        self.game_ms = (time.perf_counter() - t) * 1000
        terminal_slots = []
        for i, row in rows.items():
            try:
                if self._transition(i, row, actions[i], values[i], probs[i]):
                    terminal_slots.append(i)
                self.last_transitions[i] = row
            except Exception as exc:
                failures[i] = exc
        for i in terminal_slots:
            try:
                self._initial(i, *env.reset_at(i))
            except Exception as exc:
                failures[i] = exc
        for i, exc in list(failures.items()):
            if (self.auto_recover_crashes and i not in rows and isinstance(exc, InstanceLost)
                    and exc.exit_code is not None and exc.exit_code != 0
                    and exc.generation_id == self.infos[i]["generation_id"]):
                try:
                    row = self._crash_transition(i, exc, actions[i], values[i], probs[i])
                    self.last_transitions[i] = row
                    self.recover(i, automatic=True)
                    del failures[i]
                except Exception as recovery_error:
                    failures[i] = recovery_error
        if failures:
            if self.trainer is not None:
                self.trainer.discard()
            for i, exc in failures.items():
                self.faults[i] = str(exc)
                self._event(f"#{i+1}: {type(exc).__name__}: {exc}")
            raise VectorError(self.last_transitions, failures)
        if self.trainer is not None and self.trainer.due:
            self.trainer.update()
            self._event(f"PPO #{self.trainer.updates}: обновление завершено")
        return self.last_transitions

    def reset(self, index):
        env = self._active()
        if index in self.faults:
            raise RuntimeError("Failed slot: use restart or recover")
        if self.trainer is not None:
            self.trainer.discard()
        try:
            self._initial(index, *env.reset_at(index))
            self._event(f"#{index+1}: новый эпизод")
        except Exception as exc:
            self.faults[index] = str(exc)
            raise

    def recover(self, index, force=False, automatic=False):
        self._active()
        if self.trainer is not None and not automatic:
            self.trainer.discard()
        try:
            self._initial(index, *self.manager.recover_at(index, force=force))
            self._event(f"#{index+1}: восстановлен новый экземпляр")
        except Exception as exc:
            self.faults[index] = str(exc)
            raise

    def window(self, index, visible):
        self._active().call_at(index, "show_window" if visible else "hide_window")

    def snapshot(self, index=0, history=9):
        self._active()
        rows = self.manager.snapshot()
        for i, row in enumerate(rows):
            info = self.infos[i]
            pending_crash = (self.auto_recover_crashes and row.get("crash_exit_code") not in (None, 0)
                             and row.get("crash_generation") == info["generation_id"])
            if not pending_crash and (row["state"] == "recovery_required" or row["generation_id"] != info["generation_id"]):
                self.faults.setdefault(i, row.get("failure") or "New initial observation required")
            rec = self.records[i]
            action = rec["action"]
            row.update(rec, episode_id=info["episode_id"], step_id=info["step_id"],
                       action_name="—" if action is None else self.actions[action]["name"],
                       fault=self.faults.get(i, ""), capture_profile=info["capture_profile_id"])
            # These are accepted agent observations, not an extra capture request.
            row["reward_breakdown"] = dict(info.get("reward_breakdown", {}))
        resources = dict(agent_rss_mib=None, cuda_allocated_mib=None,
                         cuda_reserved_mib=None, cuda_used_mib=None, cuda_total_mib=None)
        try:
            import psutil
            resources["agent_rss_mib"] = psutil.Process(os.getpid()).memory_info().rss / 1048576
        except (ImportError, OSError):
            pass
        if self.model is not None and self.device.startswith("cuda"):
            try:
                cuda = self.model.torch.cuda
                d = self.model.device
                free, total = cuda.mem_get_info(d)
                resources.update(cuda_allocated_mib=cuda.memory_allocated(d)/1048576,
                                 cuda_reserved_mib=cuda.memory_reserved(d)/1048576,
                                 cuda_used_mib=(total-free)/1048576, cuda_total_mib=total/1048576)
            except Exception:
                pass
        index = max(0, min(int(index), len(rows)-1))
        history = max(0, min(int(history), SHAPE[0]-1))
        rgb = self.observations[index][history].transpose(1, 2, 0).copy()
        return dict(rows=rows, selected=index, history=history, rgb=rgb,
                    ready=self.ready, total_steps=self.total_steps,
                    elapsed=time.monotonic()-self.started, policy=self.policy, device=self.device,
                    inference_ms=self.inference_ms, game_ms=self.game_ms,
                    events=list(self.events),
                    training=None if self.trainer is None else self.trainer.status(),
                    statistics=dict(actions=[(self.actions[i]["name"], n) for i,n in self.action_counts.most_common()],
                                    rewards=dict(self.reward_totals), episodes=list(self.episode_history),
                                    no_time_steps=self.no_time_steps, game_seconds=self.game_seconds), **resources)

    def close(self):
        m, self.manager = self.manager, None
        try:
            if m is not None:
                m.close()
        finally:
            self.trainer = None
            self.model = None
            self.observations.clear()
            self.infos.clear()
            self.records.clear()
            self.faults.clear()
