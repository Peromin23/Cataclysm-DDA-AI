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
import zlib

import numpy as np

from .env import load_manifest
from .frame_buffer import SHAPE, initial_history, consecutive_history, observation_shape
from .memory_budget import estimate_memory, check_memory
from .instance_manager import InstanceManager, InstanceLost, ROOT
from .model_adapter import ModelAdapter
from .ppo import PPOConfig, PPOTrainer
from .practice import Practice, Curriculum, achievements, LABELS
from .checkpoint import CheckpointManager, architecture, atomic_torch_save, compatibility
from .autonomy import Autonomy, AutonomyConfig, StopRequested, scale_target
from .replay import ReplayRecorder
from .evaluation import EvaluationConfig, summarize, better
from .history import SessionHistory
from .demonstrations import DemoWriter
from .safe_io import read_json
from datetime import datetime
from dataclasses import asdict
import uuid
from .vector_env import VectorError


class AgentSession:
    def __init__(self, manager_factory=InstanceManager, model_factory=ModelAdapter):
        self.manager_factory = manager_factory
        self.model_factory = model_factory
        self.manager = None
        self.model = None
        self.observation_shape = SHAPE
        self.observations = []
        self.infos = []
        self.records = []
        self.faults = {}
        self.events = deque(maxlen=150)
        self.actions = load_manifest()[0]
        self.inference_ms = self.game_ms = 0.0
        self.processing_ms = self.reset_ms = 0.0
        self.next_pressure_check=0.0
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
        self.session_reward = 0.0
        self.session_reward_details = Counter()
        self.activity_totals = Counter()
        self.activity_events = Counter()
        self.episode_history = deque(maxlen=2000)
        self.no_time_steps = 0
        self.game_seconds = 0.0
        self.trainer = None
        self.checkpoints = None
        self.checkpoint_error = ""
        self.memory_budget = None
        self.checkpoint_interval = 1
        self.pending_settings = None
        self.settings_status = ""
        self.autonomy = None
        self.recorder = None
        self.curriculum = None
        self.evaluation = None
        self.eval_config = None
        self.eval_history = deque(maxlen=2000)
        self.best_eval = None
        self.last_evaluated = 0
        self.eval_batches = 0
        self.deterministic_actions = False
        self.eval_model_options = {}
        self.eval_factory = ""
        self.archived_slot_totals = Counter()
        self.history = SessionHistory(self._event)
        self.demo_root=None
        self.demo_writer=None
        self.demo_count=0
        self.demo_error=''
        self.demo_last_path=None
        self.demo_settings={}
        self.demo_episode_seed=None
        self.manual_rgb=None
        self.progress = None
        self.stop_event = None

    def _notify(self, phase, **data):
        if self.progress is not None:
            self.progress(dict(phase=phase,**data))

    def _check_stop(self):
        if self.stop_event is not None and self.stop_event.is_set():
            raise StopRequested('Остановка запрошена')

    def _event(self, message):
        self.events.append(f"{time.strftime('%H:%M:%S')}  {message}")

    def start(self, config, *, policy="model", device="auto", checkpoint=None, seed=123,
              factory="cdda_agent:create_model", inference_options=None, training_options=None,
              resume=None, checkpoint_directory=None, checkpoint_interval=1, checkpoint_keep=5,
              autonomy_options=None, replay_options=None, evaluation_options=None,
              deterministic_actions=False, history_path=None, demonstration_paths=None,
              progress=None, stop_event=None, allow_reward_mismatch=False):
        if self.manager is not None:
            raise RuntimeError("Session already started")
        if policy not in ("model", "random", "training", "manual"):
            raise ValueError("Invalid policy")
        self.progress, self.stop_event = progress, stop_event
        self._check_stop()
        self.history.reset()
        self.pending_settings = None
        self.settings_status = ""
        self.faults.clear()
        self.events.clear()
        self.action_counts.clear()
        self.reward_totals.clear()
        self.session_reward = 0.0
        self.session_reward_details.clear()
        self.activity_totals.clear()
        self.activity_events.clear()
        self.episode_history.clear()
        self.no_time_steps = 0
        self.game_seconds = 0.0
        self.total_steps = 0
        self.last_attempt = []
        self.inference_ms = self.game_ms = 0.0
        self.processing_ms = self.reset_ms = 0.0
        self.next_pressure_check=0.0
        self.rng = np.random.default_rng(seed)
        self.policy = policy
        self.observation_shape = SHAPE
        self.model_card_metadata=dict(factory=factory,architecture=architecture(factory,(inference_options or {}).get("model_options")),manifest_hash=load_manifest()[2],observation_shape=list(SHAPE))
        self.initialized_from=str(resume or checkpoint) if resume or checkpoint else None
        self.expert_paths=list(demonstration_paths or [])
        self.demo_root=None
        self.demo_writer=None
        self.demo_count=0
        self.demo_error=""
        self.demo_last_path=None
        self.demo_settings={}
        self.demo_episode_seed=None
        self.manual_rgb=None
        self.trainer = None
        self.checkpoints = None
        self.autonomy = None
        self.recorder = None
        self.evaluation = None
        self.eval_history.clear()
        self.archived_slot_totals.clear()
        self.best_eval = None
        self.last_evaluated = 0
        self.eval_batches = 0
        self.deterministic_actions = deterministic_actions
        self.eval_config = EvaluationConfig(**(evaluation_options or {})) if policy == "training" else None
        self.eval_model_options = dict(inference_options or {})
        self.eval_factory = factory
        self.checkpoint_error = ""
        if resume and (policy != "training" or checkpoint):
            raise ValueError("Resume requires training mode and no separate weights file")
        if type(checkpoint_interval) is not int or checkpoint_interval < 1:
            raise ValueError("Invalid checkpoint interval")
        self.checkpoint_interval = checkpoint_interval
        ppo_config = PPOConfig(**(training_options or {})) if policy == "training" else None
        self.memory_budget = None
        # Load the model before launching games; avoid spending their lease on imports.
        try:
            self._notify('model')
            self.model = self.model_factory(factory, len(self.actions), device, checkpoint, seed, **(inference_options or {})) if policy in ('model','training') else None
            self.device = str(self.model.device) if self.model is not None else policy
            self._check_stop()
            self._notify('launch')
            manager = self.manager_factory(config)
            self.manager = manager
            cfg = getattr(manager, "config", config if isinstance(config, dict) else {})
            self.observation_shape = observation_shape(cfg.get("observation_height",480))
            self.model_card_metadata["observation_shape"] = list(self.observation_shape)
            if self.model is not None:
                self.model.observation_shape = self.observation_shape
            self.auto_recover_crashes = cfg.get("restart_on_crash", True)
            self.crash_penalty = -100.0
            rewards = {}
            if cfg.get("reward_config"):
                rewards = read_json(cfg['reward_config'])
                penalty = rewards.get("crash", -100.0)
                if type(penalty) not in (int, float):
                    raise ValueError("Invalid crash penalty")
                self.crash_penalty = float(penalty)
            if not math.isfinite(self.crash_penalty) or self.crash_penalty > 0:
                raise ValueError("Invalid crash penalty")
            self.last_transitions = {}
            practice = Practice(**cfg.get("practice", {})) if ppo_config else Practice()
            saved_practice = None
            saved_expert = None
            self.curriculum = None
            if resume and isinstance(self.model, ModelAdapter):
                payload = CheckpointManager.read(resume, self.model.torch)
                saved = payload["metadata"]
                saved_expert = saved.get("expert_dataset")
                saved_practice = payload["statistics"].get("practice")
                del payload
                expected=dict(factory=factory,architecture=architecture(factory,(inference_options or {}).get('model_options')),manifest_hash=load_manifest()[2],observation_shape=list(self.observation_shape),rewards=rewards)
                saved=compatibility(saved,True); expected=compatibility(expected,True)
                changed=[k for k,v in expected.items() if saved.get(k)!=v and not (k=='rewards' and allow_reward_mismatch)]
                profiles=saved.get('capture_profiles',[])
                if profiles and any(p.startswith('human-') != (cfg.get('frame_source','ascii')=='human') for p in profiles):
                    changed.append('capture_profiles')
                if changed:
                    raise ValueError('Checkpoint несовместим до запуска игр: '+', '.join(changed)+'. Выберите новую модель или совместимые веса.')
            if (self.eval_config and self.eval_config.interval and isinstance(manager, InstanceManager)
                    and cfg["base_port"] + len(manager.slots) + self.eval_config.slots - 1 > 65535):
                raise ValueError("Недостаточно портов для оценки поколений")
            if ppo_config and ppo_config.bc_coef and not self.expert_paths:
                raise ValueError("Для bc_coef > 0 выберите записи на вкладке «Демонстрации».")
            if practice.enabled:
                self.curriculum = Curriculum(practice, saved_practice)
                manager.curriculum = self.curriculum
            if practice.replay_coef and not getattr(self.model, "recurrent", False):
                raise ValueError("Повторы успехов требуют модель GRU")
            if ppo_config is not None and isinstance(manager, InstanceManager):
                self.model.success_bytes = practice.replay_mib * 1024**2 if practice.replay_coef else 0
                replay = replay_options or {}
                frames = replay.get("frames",32) if replay.get("enabled",True) else 0
                if type(frames) is not int or not 0<=frames<=256:
                    raise ValueError("Invalid replay frame count")
                self.memory_budget = check_memory(
                    estimate_memory(len(manager.slots),ppo_config,self.model,frames),
                    AutonomyConfig(**(autonomy_options or {})).min_ram_mib)
                b = self.memory_budget
                self._event(f"RAM: прогноз буферов PPO {b['typical_bytes']/1048576:.0f} МиБ; верхняя оценка {b['upper_buffer_bytes']/1048576:.0f} МиБ")
                if b["available_bytes"] is not None and b["upper_buffer_bytes"]+b["reserve_bytes"]>b["available_bytes"]:
                    self._event("RAM: короткие эпизоды могут превысить бюджет; снизьте horizon/число игр")
            if isinstance(manager, InstanceManager):
                manager.lazy_history = True
                manager.set_highlights(policy=="manual" or (ppo_config is not None and (replay_options or {}).get("enabled", True)))
            self._check_stop()
            manager.start()
            if isinstance(manager, InstanceManager):
                manager._vector.wait_callback=lambda method,slots,elapsed:self._notify('game_wait',method=method,slots=[i+1 for i in slots],seconds=elapsed)
            self._check_stop()
            self._notify('worlds')
            env = manager.vector_env
            if env.action_space.n != len(self.actions):
                raise ValueError("Action manifest mismatch")
            n = env.num_envs
            if policy=="manual" and n!=1:
                raise ValueError("Manual mode requires one instance")
            self.demo_settings=dict(rewards=rewards,frame_source=cfg.get("frame_source"),seed=cfg.get("seed"),
                                    seed_mode=cfg.get("seed_mode"),character_profile=str(cfg.get("character_profile","")),
                                    executable=str(cfg.get("executable","")))
            if ppo_config is not None:
                self.trainer = PPOTrainer(self.model, ppo_config, n, seed)
                if practice.replay_coef:
                    from .success_replay import SuccessReplay
                    self.trainer.success = SuccessReplay(practice)
            self.observations = [None] * n
            self.infos = [None] * n
            self.records = [dict(steps=0, episodes=0, crashes=0, total_reward=0.0, max_episode_seconds=0.0) for _ in range(n)]
            if callable(getattr(env, "reset_rows", None)):
                rows = env.reset_rows()
                if set(rows) != set(range(n)):
                    raise ValueError("Invalid initial slot set")
                for i in range(n):
                    self._initial(i, *rows[i])
            else:
                batch, infos = env.reset()
                if batch.shape != (n,) + self.observation_shape or batch.dtype != np.uint8 or len(infos) != n:
                    raise ValueError("Invalid initial batch")
                for i in range(n):
                    self._initial(i, batch[i], infos[i])
            self._check_stop()
            self._notify('prepare')
            if self.memory_budget is not None:
                self.memory_budget=check_memory(self.memory_budget,AutonomyConfig(**(autonomy_options or {})).min_ram_mib)
            self.model_card_metadata["capture_profiles"]=sorted(set(x["capture_profile_id"] for x in self.infos))
            self.model_card_metadata["frame_source"]=cfg.get("frame_source")
            self.model_card_metadata["action_input"]="previous-action-residual-v1" if getattr(self.model,"action_input",False) else None
            if self.trainer is not None:
                options = inference_options or {}
                metadata = dict(factory=factory, architecture=architecture(factory, options.get("model_options")),
                                precision=self.model.precision, device_type=self.model.device.type,
                                manifest_hash=load_manifest()[2], observation_shape=list(self.observation_shape),
                                capture_profiles=sorted(set(x["capture_profile_id"] for x in self.infos)),
                                rewards=rewards, slots=n)
                if getattr(self.model, 'recurrent', False):
                    metadata['memory_mode']='stateful-gru-bank-v1' if getattr(self.model,'bank_enabled',False) else 'stateful-gru-v1'
                if getattr(self.model,"action_input",False):
                    metadata["action_input"]="previous-action-residual-v1"
                expert=self.trainer.configure_expert(self.expert_paths,metadata["capture_profiles"])
                if expert:
                    if saved_expert:
                        # Reproduce the original expert order after selecting rows in a different
                        # order or relocating the recordings. Keep the new paths for future saves.
                        from .behavior_cloning import match_recordings
                        items, expert = match_recordings(self.trainer.expert_items, expert, saved_expert)
                        self.trainer.expert_items = items
                        self.expert_paths = [entry["path"] for entry in expert]
                    metadata["expert_dataset"]=expert
                if self.initialized_from:
                    # Lineage is provenance, not a resume compatibility requirement.
                    self.model_card_metadata["parent"]=self.initialized_from
                base = Path(checkpoint_directory or ROOT / "checkpoints").expanduser().resolve()
                run_dir = base / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
                self.checkpoints = CheckpointManager(run_dir, metadata, checkpoint_keep)
                self.checkpoints.initialized_from=self.initialized_from
                if resume:
                    statistics = self.checkpoints.restore(resume, self.trainer, self.rng, portable=True,
                                                          allow_reward_mismatch=allow_reward_mismatch)
                    self._restore_statistics(statistics)
                    if self.checkpoints.resume_rewards_changed:
                        # Old best rewards cannot rank policies under the new objective.
                        self.best_eval = None
                        self._event("ВНИМАНИЕ: Resume с изменёнными наградами; Adam и счётчики сохранены. "
                                    "Исторические награды несопоставимы; лучший evaluation сброшен.")
                    self._event("Resume: устройство/точность/слоты и PPO могут отличаться; новый rollout")
                    self._event(f"Checkpoint восстановлен: PPO #{self.trainer.updates}")
            if self.trainer is not None:
                self.autonomy = Autonomy(AutonomyConfig(**(autonomy_options or {})),
                                         self.total_steps, self.trainer.updates)
                ac = self.autonomy.config
                if ac.autoscale:
                    from .instance_manager import load_config
                    load_config(dict(self.manager.config, instance_count=ac.scale_max))
                    if not ac.scale_min <= n <= ac.scale_max:
                        raise ValueError("Initial count outside autoscaling range")
                    if self.eval_config.interval and self.manager.config["base_port"] + ac.scale_max + self.eval_config.slots - 1 > 65535:
                        raise ValueError("Invalid autoscaling / evaluation port range")
                self.autonomy.guard(self, force=True)
                # A known-good initial snapshot also permits recovery from the first update.
                self.save_checkpoint()
                replay = dict(replay_options or {})
                if replay.pop("enabled", True):
                    self.recorder = ReplayRecorder(self.checkpoints.directory / "replays", background=True, **replay)
            self.started = time.monotonic()
            if history_path:
                try:
                    metadata=dict(factory=factory,architecture=architecture(factory,(inference_options or {}).get("model_options")),
                                  device=self.device,inference_options=inference_options or {},
                                  ppo=None if ppo_config is None else asdict(ppo_config),
                                  practice=asdict(practice), rewards=rewards,seed=seed,slots=n,manifest_hash=load_manifest()[2],
                                  capture_profiles=sorted(set(x["capture_profile_id"] for x in self.infos)),
                                  environment={k:cfg.get(k) for k in ("frame_source","observation_height","seed_mode","seed","offscreen","fixed_layout","character_profile","keep_worlds")},
                                  resume=str(resume) if resume else None,weights=str(checkpoint) if checkpoint else None,
                                  resume_rewards_changed=bool(self.checkpoints and self.checkpoints.resume_rewards_changed),
                                  action_input=self.model_card_metadata["action_input"],
                                  expert_dataset=self.checkpoints.metadata.get("expert_dataset",[]) if self.checkpoints else [])
                    self.history.open(history_path,policy,metadata,self.total_steps)
                    self._history_sample(force=True)
                except Exception as exc:
                    self._history_fail(exc)
            self._check_stop()
            self._event(f"Запущено экземпляров: {n}; режим: {self.device}")
            self._notify('ready')
        except BaseException:
            self.close()
            raise

    @property
    def history_log(self):
        return self.history.log

    @property
    def history_error(self):
        return self.history.error

    @property
    def history_sample_at(self):
        return self.history.sample_at

    def _history_fail(self, exc):
        self.history.fail(exc)

    def _history_call(self, name, *args):
        self.history.call(name, *args)

    def _history_data(self, now, rate, resources, ram, memory):
        totals={k:sum(r[k] for r in self.records)+self.archived_slot_totals[k]
                for k in ("episodes","crashes","total_reward")}
        return dict(elapsed=now-self.started,game_seconds=self.game_seconds,no_time_steps=self.no_time_steps,
                    actions=dict((self.actions[i]["name"],n) for i,n in self.action_counts.items()),
                    rewards=dict(self.reward_totals),activity_rewards=dict(self.activity_totals),
                    activity_events=dict(self.activity_events),totals=totals,resources=resources,game_ram_mib=ram,
                    inference_ms=self.inference_ms,game_ms=self.game_ms,processing_ms=self.processing_ms,reset_ms=self.reset_ms,steps_per_second=rate,
                    training=None if self.trainer is None else self.trainer.status(),
                    memory=memory,gru=getattr(self.model,"gru_diagnostics",lambda:{})(),
                    needs=[dict(slot=i+1,step=info['step_id'],episode=info.get('episode_id'),generation=info.get('generation_id'),seconds=self.records[i].get('episode_game_seconds',0),values=info.get('needs',{}))
                           for i,info in enumerate(self.infos) if info and info.get('needs')])

    def _history_sample(self, force=False, resources=None, ram=None, memory=None):
        self.history.sample(self.total_steps,self._history_data,force=force,
                            resources=resources,ram=ram,memory=memory)

    def _checkpoint_statistics(self):
        return dict(practice=self.curriculum.state() if self.curriculum else None,
                    total_steps=self.total_steps, no_time_steps=self.no_time_steps,
                    game_seconds=self.game_seconds, action_counts=dict(self.action_counts),
                    reward_totals=dict(self.reward_totals), activity_totals=dict(self.activity_totals),
                    activity_events=dict(self.activity_events), episode_history=list(self.episode_history),
                    eval_history=list(self.eval_history), best_eval=self.best_eval, last_evaluated=self.last_evaluated,
                    archived_slot_totals=dict(self.archived_slot_totals),
                    records=[{k:r[k] for k in ("steps","episodes","crashes","total_reward")}
                             for r in self.records])

    def _restore_statistics(self, statistics):
        self.archived_slot_totals.update(statistics.get("archived_slot_totals",{}))
        self.total_steps = int(statistics["total_steps"])
        self.no_time_steps = int(statistics["no_time_steps"])
        self.game_seconds = float(statistics["game_seconds"])
        self.action_counts.update({int(k):v for k,v in statistics["action_counts"].items()})
        self.reward_totals.update(statistics["reward_totals"])
        self.activity_totals.update(statistics.get("activity_totals",{}))
        self.activity_events.update(statistics.get("activity_events",{}))
        self.episode_history.extend(statistics["episode_history"])
        self.eval_history.extend(statistics.get("eval_history",[]))
        self.best_eval = statistics.get("best_eval")
        self.last_evaluated = statistics.get("last_evaluated",0)
        if self.best_eval and not Path(self.best_eval.get("checkpoint","")).is_file():
            self.best_eval = None
        keys = ("steps","episodes","crashes","total_reward")
        if len(statistics["records"]) == len(self.records):
            for record, saved in zip(self.records, statistics["records"]):
                record.update({k:saved[k] for k in keys})
        else:
            for saved in statistics["records"]:
                self.archived_slot_totals.update({k:saved[k] for k in keys})
            self._event("Число слотов изменилось; старые послотовые итоги архивированы")

    def export_weights(self,path):
        if self.model is None or (self.trainer is not None and self.trainer.failed):
            raise RuntimeError("No consistent model to export")
        saved = atomic_torch_save(self.model.torch,self.model.model.state_dict(),path)
        from .library import write_model_card
        write_model_card(saved,self.model_card_metadata,kind="PPO weights" if self.trainer else "Weights",
                         parent=self.initialized_from,steps=self.trainer.trained_steps if self.trainer else self.total_steps,
                         updates=self.trainer.updates if self.trainer else 0)
        self._event("Веса: "+saved)
        return saved

    def save_checkpoint(self, path=None):
        if self.checkpoints is None or self.trainer is None:
            raise RuntimeError("Training checkpoint requires active training session")
        try:
            saved = self.checkpoints.save(self.trainer, self.rng, self._checkpoint_statistics(), path)
            self.checkpoint_error = ""
            self._event("Checkpoint: " + saved)
            return saved
        except Exception as exc:
            self.checkpoint_error = str(exc)
            self._event("Ошибка checkpoint: " + str(exc))
            raise

    def rollback(self, path=None):
        if self.trainer is None or self.checkpoints is None:
            raise RuntimeError("Rollback requires training")
        target = path or self.checkpoints.last_path
        if not target:
            raise RuntimeError("No valid checkpoint")
        prepared = self.checkpoints.prepare_restore(target, self.trainer, portable=True)
        # Rebuild Adam and the AMP scaler, but only retire the live trainer
        # once the external recordings have also passed validation.
        candidate = PPOTrainer(self.model, self.trainer.config, len(self.records))
        metadata = self.checkpoints.metadata
        expert = candidate.configure_expert(self.expert_paths, metadata["capture_profiles"])
        if expert or metadata.get("expert_dataset"):
            from .behavior_cloning import match_recordings
            candidate.expert_items, _ = match_recordings(candidate.expert_items, expert,
                                                          metadata.get("expert_dataset", []))
        self._close_evaluation()
        self.trainer.discard()
        success = getattr(self.trainer, "success", None)
        self.trainer = candidate
        if success is not None:
            for i in range(len(self.records)):
                success.reset(i)
            self.trainer.success = success
        if self.model.device.type == "cuda":
            self.model.torch.cuda.empty_cache()
        try:
            statistics = self.checkpoints.apply_restore(prepared, self.trainer, self.rng)
            self.last_evaluated = statistics.get("last_evaluated",0)
            # Worlds are not rolled back; discard hidden state of the old policy.
            if hasattr(self.model,"reset_memory"):
                self.model.reset_memory()
        except Exception:
            self.trainer.failed = True
            raise
        self.trainer.failed = False
        self.checkpoint_error = ""
        self._history_call("event",self.total_steps,"rollback",dict(update=self.trainer.updates,checkpoint=target))
        self._event(f"Откат PPO #{self.trainer.updates}: {target}")
        return target

    def _close_evaluation(self):
        e, self.evaluation = self.evaluation, None
        if e is not None:
            e.close()

    def _evaluation_due(self):
        c = self.eval_config
        return (c is not None and c.interval > 0 and self.trainer.updates > 0
                and self.trainer.updates % c.interval == 0
                and self.last_evaluated != self.trainer.updates)

    def _evaluation_step(self):
        c = self.eval_config
        update = self.trainer.updates
        try:
            if self.evaluation is None:
                cfg = dict(self.manager.config)
                cfg.update(practice={}, instance_count=c.slots, base_port=cfg["base_port"]+len(self.records),
                           instances_directory=Path(cfg["instances_directory"])/"evaluation",
                           seed_mode="sequence", seed=c.seed, keep_worlds=False)
                # Isolate evaluation worlds and policy. Model initialization seeds
                # torch globally; fork_rng restores the training RNG afterwards.
                e = AgentSession(self.manager_factory, self.model_factory)
                self.evaluation = e
                torch = self.model.torch
                devices = list(range(torch.cuda.device_count())) if self.model.device.type=="cuda" else []
                with torch.random.fork_rng(devices=devices):
                    e.start(cfg,policy="model",device=self.device,seed=c.seed,
                            factory=self.eval_factory,inference_options=self.eval_model_options,
                            deterministic_actions=True)
                    e.model.model.load_state_dict(self.model.model.state_dict(),strict=True)
                    e.model.clear_cache()
                self.eval_batches = 0
                self._notify('evaluation', update=update, steps=0, target=c.steps)
                self._event(f"Оценка PPO #{update}: начало")
                return {}
            self.evaluation.step()
            self.eval_batches += 1
            self._notify('evaluation',update=update,steps=self.eval_batches,target=c.steps)
            if self.eval_batches < c.steps:
                return {}
            result = summarize(self.evaluation,update,c)
            self._close_evaluation()
        except Exception as exc:
            self._event(f"Оценка PPO #{update} не завершена: {exc}")
            try:
                self._close_evaluation()
            except Exception as close_error:
                self._event("Ошибка завершения оценки: "+str(close_error))
            self.last_evaluated = update
            self.eval_history.append(dict(update=update,error=str(exc)))
            self._history_call("event",self.total_steps,"evaluation",self.eval_history[-1])
            return {}
        self.last_evaluated = update
        self.eval_history.append(result)
        self._history_call('event',self.total_steps,'evaluation',result)
        if better(result,self.best_eval):
            previous = self.best_eval
            best_path = str(self.checkpoints.directory / "best.pt")
            self.best_eval = dict(result,checkpoint=best_path)
            try:
                self.save_checkpoint(best_path)
            except Exception:
                self.best_eval = previous
                raise
            self._event(f"Лучшая модель PPO #{update}")
        # Persist evaluation history even when the regular interval is larger.
        self.save_checkpoint()
        self._event(f"Оценка PPO #{update}: {result['mean_observed_survival_seconds']:.1f} с")
        self._notify('rollout')
        return {}

    def request_settings(self, *, count, ppo=None, autonomy=None, replay=None,
                         evaluation=None, checkpoint_interval=None, checkpoint_keep=None,
                         inference=None):
        """Called only by the session owner, between worker operations.

        Validate the whole request first. Resource/recording settings take effect
        now; topology and policy configuration wait for an empty rollout.
        """
        self._active()
        if self.policy == "manual" or not isinstance(self.manager, InstanceManager):
            raise RuntimeError("Live settings require a managed non-manual session")
        from .instance_manager import load_config
        load_config(dict(self.manager.config, instance_count=count))
        training = self.trainer is not None
        cfg = PPOConfig(**ppo) if training and ppo is not None else (self.trainer.config if training else None)
        if training and cfg.bc_coef != self.trainer.config.bc_coef:
            raise ValueError("Changing BC coefficient requires restarting with the demonstration dataset")
        auto = AutonomyConfig(**autonomy) if training and autonomy is not None else None
        ev = EvaluationConfig(**evaluation) if training and evaluation is not None else None
        effective_eval = ev if ev is not None else self.eval_config
        if effective_eval is not None and effective_eval.interval and (effective_eval.slots > 128 or self.manager.config["base_port"] + count + effective_eval.slots - 1 > 65535):
            raise ValueError("Evaluation port range or instance count is invalid")
        for value in (checkpoint_interval, checkpoint_keep):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("Invalid checkpoint settings")
        recorder = self.recorder
        if training and replay is not None:
            options = dict(replay)
            enabled = options.pop("enabled", True)
            if type(enabled) is not bool:
                raise ValueError("Invalid replay switch")
            candidate = ReplayRecorder(self.checkpoints.directory / "replays", **options)
            if enabled:
                if recorder is not None:
                    candidate.transfer_from(recorder)
                recorder = candidate
            else:
                recorder = None
        inf = None
        if inference is not None and self.model is not None:
            inf = dict(inference)
            if set(inf) != {"cache", "deduplicate", "max_frames"} or any(
                    type(inf[k]) is not bool for k in ("cache", "deduplicate")) or (
                    type(inf["max_frames"]) is not int or inf["max_frames"] < 0):
                raise ValueError("Invalid inference settings")
            if not self.model.split and (inf["cache"] or inf["deduplicate"] or inf["max_frames"]):
                raise ValueError("Model does not support split encoder")
        if training:
            frames = recorder.frames if recorder is not None else 0
            reserve = auto.min_ram_mib if auto is not None else self.autonomy.config.min_ram_mib
            # At the boundary the partial rollout is released; check there again.
            if not self.trainer.buffer.rows and (count >= len(self.records) or cfg != self.trainer.config):
                check_memory(estimate_memory(count, cfg, self.model, frames), reserve)
        if auto is not None:
            if auto.autoscale:
                load_config(dict(self.manager.config, instance_count=auto.scale_max))
                if not auto.scale_min <= count <= auto.scale_max:
                    raise ValueError("Requested count outside autoscaling range")
                if effective_eval is not None and effective_eval.interval and self.manager.config["base_port"] + auto.scale_max + effective_eval.slots - 1 > 65535:
                    raise ValueError("Autoscaling and evaluation port ranges overlap the limit")
            self.autonomy.config = auto
            self.autonomy.next_check = 0.0
        if training:
            if self.recorder is not None and self.recorder is not recorder:
                self.recorder.close()
            if recorder is not None and recorder is not self.recorder:
                from concurrent.futures import ThreadPoolExecutor
                recorder.writer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='replay-writer')
            self.recorder = recorder
            self.manager.set_highlights(recorder is not None)
            if checkpoint_interval is not None:
                self.checkpoint_interval = checkpoint_interval
            if checkpoint_keep is not None:
                self.checkpoints.keep = checkpoint_keep
        if (count == len(self.records) and (not training or cfg == self.trainer.config)
                and (ev is None or ev == self.eval_config)
                and (inf is None or (inf["cache"] == self.model.cache
                    and inf["deduplicate"] == self.model.deduplicate
                    and inf["max_frames"] == self.model.max_frames))):
            self.pending_settings = None
            self.settings_status = "Настройки применены после текущей операции"
            self._history_call("event", self.total_steps, "live_settings_applied",
                               dict(slots=count, autonomy=autonomy, replay=replay,
                                    checkpoint_interval=checkpoint_interval, checkpoint_keep=checkpoint_keep))
            self._event(self.settings_status)
            return self.settings_status
        self.pending_settings = dict(count=count, ppo=cfg, evaluation=ev, inference=inf)
        self.settings_status = "Ожидает безопасной границы PPO / оценки"
        self._history_call("event", self.total_steps, "live_settings_requested",
                           dict(count=count, ppo=asdict(cfg) if cfg else None,
                                autonomy=autonomy, replay=replay, evaluation=evaluation,
                                inference=inf, checkpoint_interval=checkpoint_interval,
                                checkpoint_keep=checkpoint_keep))
        self._apply_pending_settings()
        return self.settings_status

    def _apply_pending_settings(self):
        p = self.pending_settings
        if p is None or not self.ready or self.evaluation is not None or self.checkpoint_error:
            return
        if self.trainer is not None and self.trainer.buffer.rows:
            return
        self.pending_settings = None
        count, cfg = p["count"], p["ppo"]
        old = len(self.records)
        try:
            if self.trainer is not None:
                frames = self.recorder.frames if self.recorder is not None else 0
                budget = estimate_memory(count, cfg, self.model, frames)
                reserve = self.autonomy.config.min_ram_mib
                if count < old and cfg == self.trainer.config:
                    # Permit reducing load even if RAM is already tight.
                    budget.update(available_bytes=None, reserve_bytes=reserve * 1048576)
                else:
                    budget = check_memory(budget, reserve)
            profiles = set(self.model_card_metadata.get("capture_profiles", []))
            confirmed = {}
            def validate(i, obs, info):
                if (obs.shape != self.observation_shape or obs.dtype != np.uint8 or info["step_id"] != 0
                        or info["input_source"] != "initial" or not initial_history(obs)
                        or info["capture_profile_id"] not in profiles):
                    raise ValueError("Invalid new initial observation or capture profile")
                # An older game may not acknowledge practice requests. Validate
                # while resize can still remove all new children atomically.
                if self.curriculum and self.curriculum.assignment(i):
                    confirmed[i] = self.curriculum.confirm(i, self.manager.slots[i].directory)
            if count != old:
                self._notify("worlds")
                rows = self.manager.resize(count, validate)
                if count < old:
                    for i, rec in enumerate(self.records[count:], count):
                        self.archived_slot_totals.update({k:rec[k] for k in
                            ("steps", "episodes", "crashes", "total_reward")})
                        if getattr(self.trainer, "success", None) is not None:
                            self.trainer.success.reset(i)
                        if self.recorder is not None:
                            self.recorder.reset(i)
                    del self.records[count:]
                    del self.observations[count:]
                    del self.infos[count:]
                    self.last_transitions = {i:r for i,r in self.last_transitions.items() if i < count}
                    self.last_attempt = [r for r in self.last_attempt if r["slot"] < count]
                else:
                    for i in range(old, count):
                        self.records.append(dict(steps=0, episodes=0, crashes=0,
                                                 total_reward=0.0, max_episode_seconds=0.0))
                        self.observations.append(None)
                        self.infos.append(None)
                        self._initial(i, *rows[i], confirmed_task=confirmed.get(i))
            if self.trainer is not None:
                self.trainer.slots = count
                if (cfg.microbatch, cfg.sequence_length, cfg.minibatch) != (
                        self.trainer.config.microbatch, self.trainer.config.sequence_length,
                        self.trainer.config.minibatch):
                    self.trainer.expert_stream = None
                self.trainer.config = cfg
                for group in self.trainer.optimizer.param_groups:
                    group["lr"] = cfg.learning_rate
                self.checkpoints.metadata["slots"] = count
                self.memory_budget = budget
                if p["evaluation"] is not None:
                    self.eval_config = p["evaluation"]
            if p["inference"] is not None:
                self.model.configure(precision=self.model.precision, **p["inference"])
                self.eval_model_options.update(p["inference"])
            if self.model is not None and getattr(self.model, "recurrent", False):
                # Remove retired episodes only; survivor hidden states are untouched.
                keys = {self.model._identity(info) for info in self.infos}
                self.model._memory = {k:v for k,v in self.model._memory.items() if k in keys}
                self.model._cpu_memory = {k:v for k,v in self.model._cpu_memory.items() if k in keys}
                self.model.clear_cache()
            self.settings_status = f"Применено: экземпляров {old} → {count}"
            self._history_call("event", self.total_steps, "live_settings_applied",
                               dict(old_slots=old, slots=count, ppo=asdict(cfg) if cfg else None))
            self._event(self.settings_status)
        except Exception as exc:
            self.settings_status = "Отложенные настройки отклонены: " + str(exc)
            self._event(self.settings_status)
            self._history_call("event", self.total_steps, "live_settings_rejected",
                               dict(error=str(exc)))
            # Shrink may have stopped a child before an OS error. Do not step
            # that slot on stale observations; ordinary recovery will replace it.
            for i, row in enumerate(self.manager.snapshot()):
                if row["state"] == "recovery_required" or row["generation_id"] != self.infos[i]["generation_id"]:
                    self.faults[i] = row.get("failure") or "Resize requires recovery"
            return
        finally:
            self._notify("rollout")
        if self.trainer is not None:
            try:
                self.save_checkpoint()
            except Exception:
                # The settings are already applied. Existing checkpoint-error
                # recovery will retry without advancing another policy step.
                pass

    def cancel_settings(self):
        self.pending_settings = None
        self.settings_status = "Отложенные настройки отменены"
        self._event(self.settings_status)

    def _maybe_autoscale(self):
        a = self.autonomy
        if (a is None or not a.config.autoscale or self.pending_settings is not None
                or not self.ready or self.checkpoint_error or self.evaluation is not None
                or self.trainer.buffer.rows or not isinstance(self.manager, InstanceManager)):
            return
        update = self.trainer.updates
        if update - a.last_scale_update < a.config.scale_every_updates:
            return
        a.last_scale_update = update
        try:
            import psutil
            available = psutil.virtual_memory().available
            n = len(self.records)
            rows = self.manager.snapshot()
            if any(r["state"] != "running" for r in rows):
                return
            rss = [r.get("rss_bytes") for r in rows]
            peer = max(rss) if rss and all(x is not None and x > 0 for x in rss) else None
            frames = self.recorder.frames if self.recorder is not None else 0
            current = estimate_memory(n, self.trainer.config, self.model, frames)["upper_buffer_bytes"]
            following = estimate_memory(n+1, self.trainer.config, self.model, frames)["upper_buffer_bytes"]
            gpu = None
            if self.model.device.type == "cuda":
                gpu, total = self.model.torch.cuda.mem_get_info(self.model.device)
                if a.config.max_vram_mib:
                    gpu = min(gpu, a.config.max_vram_mib * 1048576 - (total-gpu))
            target = scale_target(a.config, n, available, current, following, peer, gpu)
            if target != n:
                self._event(f"Автомасштабирование: {n} → {target}")
                self.request_settings(count=target)
        except Exception as exc:
            self._event("Автомасштабирование пропущено: " + str(exc))

    def supervised_step(self):
        """One GUI batch, or bounded recovery; never retry an uncertain action."""
        self._check_stop()
        self._apply_pending_settings()
        self._maybe_autoscale()
        if self.autonomy is None:
            return self.step()
        a = self.autonomy
        a.guard(self)
        try:
            if self.checkpoint_error:
                self.save_checkpoint()
                return {}
            elif self.trainer.failed:
                raise RuntimeError("Previous PPO update failed")
            elif self.faults:
                raise RuntimeError("Faulted slots require recovery")
            elif self.evaluation is not None or self._evaluation_due():
                return self._evaluation_step()
            else:
                result = self.step()
                a.note_update(self.trainer.updates)
                a.guard(self)
                return result
        except StopRequested:
            raise
        except Exception as exc:
            self._event(f"Автономный режим: {type(exc).__name__}: {exc}")
            if not a.attempt():
                raise StopRequested("Исчерпан бюджет автоматического восстановления") from exc
        # A failed checkpoint must be retried without advancing the policy.
        # Persistent storage errors stop rather than losing further training.
        if self.checkpoint_error:
            return {}
        if self.trainer.failed or not self.faults:
            self.rollback()
        if self.faults:
            for index in list(self.faults):
                try:
                    self.recover(index, force=True, automatic=True)
                except Exception as exc:
                    self._event(f"Повтор восстановления #{index+1}: {exc}")
        a.guard(self, force=True)
        return {}

    def run_slice(self, cancel, seconds=.25):
        """Continuous worker-side batches, interruptible at safe boundaries."""
        deadline = time.monotonic()+seconds
        while not cancel.is_set():
            self.supervised_step()
            if time.monotonic() >= deadline:
                break

    def stop(self):
        # GUI stop is distinct from startup-error cleanup. Return only a
        # successfully saved checkpoint, never a partial optimizer update.
        result = None
        try:
            if self.trainer is not None and not self.trainer.failed and self.checkpoints is not None:
                self._notify('checkpoint')
                saved = self.save_checkpoint()
                result = dict(checkpoint=saved, rewards=self.checkpoints.metadata.get("rewards", {}))
            elif self.trainer is not None and self.checkpoints is not None:
                saved = self.checkpoints.last_path
                if saved and Path(saved).is_file():
                    result = dict(checkpoint=saved, rewards=self.checkpoints.metadata.get("rewards", {}),
                                  previous_checkpoint=True)
        finally:
            self._notify('closing')
            self.close()
        return result

    def _manual_preview(self, obs, info, highlight):
        """Keep operator pixels separate from observations and recorded demonstrations."""
        if self.policy != "manual":
            return
        self.manual_rgb = None
        if highlight is not None:
            source, w, h, pixels = highlight
            if source == "human" and pixels is not None and 1 <= w <= 2560 and 1 <= h <= 1440:
                try:
                    decoder = zlib.decompressobj()
                    raw = decoder.decompress(pixels, w*h*3+1)
                    if len(raw) == w*h*3 and decoder.eof and not decoder.unused_data:
                        self.manual_rgb = np.frombuffer(raw, dtype=np.uint8).reshape(h,w,3)
                        return
                except (ValueError, zlib.error):
                    pass
        if str(info.get("capture_profile_id", "")).startswith("human-"):
            self.manual_rgb = obs[-1].transpose(1,2,0).copy()

    def _initial(self, i, obs, info, *, confirmed_task=None):
        # Initial capture is not an accepted action and does not enter the clip.
        highlight = info.pop("_highlight", None)
        self._finish_demo("new_episode")
        if self.policy=="manual":
            self.demo_episode_seed=info.get("seed")
        if self.recorder is not None:
            self.recorder.reset(i)
        if (obs.shape != self.observation_shape or obs.dtype != np.uint8 or info["step_id"] != 0
                or info["input_source"] != "initial"
                or not initial_history(obs)):
            raise ValueError("Invalid initial observation/FIFO")
        if getattr(self.trainer, "success", None) is not None:
            self.trainer.success.reset(i)
        task = None
        if self.curriculum and self.curriculum.assignment(i):
            task = confirmed_task or self.curriculum.confirm(i, self.manager.slots[i].directory)
            self._event(f"#{i+1} {LABELS[task['skill']]} · уровень {task['level']+1} · старт {task['placed']+1}")
        self.records[i]["practice"] = task
        self._manual_preview(obs, info, highlight)
        self.observations[i], self.infos[i] = obs, dict(info,previous_action=-1)
        self.records[i].update(episode_reward=0.0, reward=None, action=None,
                               value=None, probability=None, episode_steps=0, episode_game_seconds=0.0,
                               episode_reward_details={}, episode_actions={}, episode_no_time=0, episode_idle_streak=0, episode_idle_max=0, last_reward_details={}, last_reward_events=[],
                               last_reward_step=None, last_reward_game_seconds=0.0)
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
        highlight = info.pop("_highlight", None)
        old, prev = self.observations[i], self.infos[i]
        if (obs.shape != self.observation_shape or obs.dtype != np.uint8
                or not consecutive_history(old, obs)
                or any(info[k] != prev[k] for k in ("instance_id", "generation_id", "episode_id", "capture_profile_id"))
                or info["step_id"] != prev["step_id"] + 1
                or info["input_source"] != "ai"
                or not math.isfinite(float(reward))
                or (terminated and truncated)):
            raise ValueError("Invalid completed transition")
        if self.policy=="manual" and self.demo_root is not None and not info.get("synthetic_terminal"):
            self._record_demo(old[-1],prev,action,row)
        task = self.records[i].get("practice")
        success = False
        if task and not (terminated or truncated):
            success = task["skill"] in achievements(info, prev)
            if success or info["step_id"] >= self.curriculum.config.steps:
                # A true time limit bootstraps the final image. A solved task ends
                # at the goal without borrowing value from a different world.
                terminated, truncated = success, not success
                info["reason"] = "practice_success" if success else "practice_timeout"
                row = obs, reward, terminated, truncated, info
        if self.trainer is not None:
            self.trainer.record(i, old, prev, row, action, value, log_prob)
        if not info.get("synthetic_terminal"):
            self._manual_preview(obs, info, highlight)
        self.observations[i], self.infos[i] = obs, dict(info,previous_action=int(action))
        record = self.records[i]
        record["steps"] += 1
        record["episode_steps"] += 1
        record["total_reward"] += float(reward)
        record["session_reward"] = record.get("session_reward", 0.0) + float(reward)
        self.session_reward += float(reward)
        record["episode_reward"] += float(reward)
        record["last_timing"]=dict(info.get("timing",{}))
        record.update(reward=float(reward), action=int(action),
                      value=None if value is None else float(value),
                      probability=None if log_prob is None else math.exp(float(log_prob)))
        self.total_steps += 1
        self.action_counts[int(action)] += 1
        for key, amount in info.get("reward_breakdown", {}).items():
            self.reward_totals[key] += float(amount)
        # Keep the exact breakdown, including synthetic crash penalties, and
        # a bounded journal of notable transitions even after an episode reset.
        details = dict(info.get("reward_details", {}))
        if not details:
            details = dict(info.get("reward_breakdown", {}))
        self.session_reward_details.update(details)
        accumulated = dict(record.get("episode_reward_details", {}))
        session_details = dict(record.get("session_reward_details", {}))
        for key, amount in details.items():
            accumulated[key] = accumulated.get(key, 0.0) + float(amount)
            session_details[key] = session_details.get(key, 0.0) + float(amount)
        events = [dict(event) for event in info.get("reward_events", [])]
        record.update(episode_reward_details=accumulated, session_reward_details=session_details, last_reward_details=details,
                      last_reward_events=events, last_reward_step=info["step_id"],
                      last_reward_game_seconds=float(info.get("game_elapsed_seconds", 0.0)))
        # Do not let a stream of tiny idle penalties evict important events.
        significant = (abs(float(reward)) >= 0.1 or any(abs(float(v)) >= 0.1 for v in details.values())
                       or any(event.get("type") != "event.idle" and event.get("reward", 0) != 0
                              for event in events))
        if significant:
            entry = dict(episode=info["episode_id"], step=info["step_id"],
                         action=self.actions[int(action)]["name"], reward=float(reward),
                         seconds=record["last_reward_game_seconds"], details=details,
                         omitted=info.get("omitted_reward_events", 0))
            recent = list(record.get("recent_rewards", []))
            record["recent_rewards"] = (recent + [entry])[-20:]
            if reward > 0 and reward > (record.get("peak_reward") or {}).get("reward", 0):
                record["peak_reward"] = entry
        # Reward details remain complete even when the per-step event log is capped.
        if not info.get("synthetic_terminal"):
            coefficients = self.demo_settings.get("rewards", {})
            for key, amount in info.get("reward_details", {}).items():
                if key.startswith("activity."):
                    self.activity_totals[key] += float(amount)
                    coefficient = coefficients.get(key.removeprefix("activity."), 0)
                    if coefficient:
                        self.activity_events[key] += round(float(amount) / coefficient)
            # Older or external test bridges can omit reward config metadata.
            for event in info.get("reward_events", []):
                key = event["type"]
                if key.startswith("activity.") and not coefficients.get(key.removeprefix("activity."), 0):
                    self.activity_events[key] += event["amount"]
        elapsed = float(info.get("game_elapsed_seconds", 0.0))
        if not info.get("synthetic_terminal"):
            self.no_time_steps += int(elapsed == 0)
            action_name=self.actions[int(action)]["name"]
            counts=record.setdefault("episode_actions",{})
            counts[action_name]=counts.get(action_name,0)+1
            record["episode_no_time"]=record.get("episode_no_time",0)+int(elapsed==0)
            streak=record.get("episode_idle_streak",0)+1 if elapsed==0 else 0
            record["episode_idle_streak"]=streak
            record["episode_idle_max"]=max(record.get("episode_idle_max",0),streak)
        self.game_seconds += elapsed
        record["episode_game_seconds"] += elapsed
        record["max_episode_seconds"] = max(record.get("max_episode_seconds",0.0),record["episode_game_seconds"])
        if self.history.log is not None and not info.get("synthetic_terminal"):
            # Real game events and observed changes are deliberately separate.
            telemetry = [e for e in events if str(e.get("type","")).startswith(
                ("achievement.", "gameplay.", "activity.", "event.practical.", "event.theoretical."))
                or e.get("type") in ("event.damage", "event.healing", "survival.days")]
            before_needs, after_needs = prev.get("needs",{}), info.get("needs",{})
            for key in ("health","hydration","nutrition","alertness"):
                if key not in before_needs or key not in after_needs:
                    continue
                a,b=float(before_needs[key]),float(after_needs[key])
                if b-a>=0.5:
                    telemetry.append(dict(type="observed.recovery."+key,amount=b-a,reward=0))
                for threshold in (50,20):
                    if a>=threshold>b:
                        telemetry.append(dict(type=f"observed.below.{key}.{threshold}",amount=1,reward=0))
                    elif a<threshold<=b:
                        telemetry.append(dict(type=f"observed.above.{key}.{threshold}",amount=1,reward=0))
            if info.get("omitted_reward_events",0):
                telemetry.append(dict(type="telemetry.omitted",amount=info["omitted_reward_events"],reward=0))
            if telemetry:
                self._history_call("gameplay",self.total_steps,i+1,info["generation_id"],info["episode_id"],
                                   record["episode_game_seconds"],telemetry)
        if self.recorder is not None:
            try:
                finished=self.recorder.poll()
                if finished:
                    self._event('Replay: '+finished)
                replay_info=dict(info,practice=task,replay_run_id=self.history.log.id if self.history.log is not None else None,
                                 replay_global_step=self.total_steps)
                saved = self.recorder.record(i, old, (obs,reward,terminated,truncated,replay_info), action, self.actions[int(action)]["name"], record["episode_game_seconds"], highlight=highlight)
                if saved:
                    self._event("Replay: " + saved)
            except Exception as exc:
                self._event("Запись replay отключена: " + str(exc))
                try:
                    self.recorder.close()
                except Exception as close_error:
                    self._event('Replay writer: '+str(close_error))
                self.recorder = None
                if isinstance(self.manager, InstanceManager):
                    self.manager.set_highlights(False)
        if terminated or truncated:
            record["episodes"] += 1
            reason = info.get("reason") or ("terminated" if terminated else "truncated")
            diagnostic = dict(info.get("crash_diagnostic", {})) if reason == "crash" else {}
            if reason == "death":
                diagnostic = dict(cause=info.get("death_cause") or "unknown",
                                  message=info.get("death_detail") or "")
            if task:
                diagnostic["practice"] = dict(task, success=success)
                if reason != "crash":
                    if not reason.startswith("practice_"):
                        reason = "practice_" + reason
                    self.curriculum.finish(i, success, task["placed"])
                    self.curriculum.publish(i, self.manager.slots[i].directory)
            diagnostic.update(behavior=dict(actions=record.get("episode_actions",{}),
                                            no_time=record.get("episode_no_time",0),
                                            idle_max=record.get("episode_idle_max",0),
                                            rewards=record.get("episode_reward_details",{})))
            self.episode_history.append(dict(slot=i+1, episode=info["episode_id"],
                generation=info["generation_id"], steps=record["episode_steps"],
                seconds=record["episode_game_seconds"], reward=record["episode_reward"],
                reason=reason, cause=diagnostic.get("cause") or reason, diagnostic=diagnostic,
                last_action=self.actions[int(action)]["name"]))
            self._history_call("episode",self.total_steps,self.episode_history[-1],bool(terminated),bool(truncated))
            self._event(f"#{i+1}: эпизод завершён ({reason}: {diagnostic.get('cause', reason)}), "
                        f"награда {record['episode_reward']:+.3f}")
            return True
        return False

    def _crash_transition(self, i, exc, action, value, log_prob):
        # No frame was received. Repeat the last known frame only as a terminal
        # placeholder; never bootstrap or present it as a new game capture.
        old = self.observations[i]
        from .frame_buffer import FrameSnapshot
        obs = FrameSnapshot(old.frames[1:]+(old.frames[-1],)) if isinstance(old,FrameSnapshot) else np.concatenate((old[1:], old[-1:]), axis=0)
        info = dict(self.infos[i], step_id=self.infos[i]["step_id"] + 1,
                    input_source="ai", reason="crash", crash_exit_code=exc.exit_code,
                    crash_diagnostic=exc.diagnostic(),
                    game_elapsed_seconds=0.0, synthetic_terminal=True,
                    reward_details={"event.crash": self.crash_penalty}, reward_events=[], omitted_reward_events=0,
                    reward_breakdown=dict(state=0.0, change=0.0, event=self.crash_penalty, survival=0.0))
        row = (obs, self.crash_penalty, True, False, info)
        self._transition(i, row, action, value, log_prob)
        self.records[i]["crashes"] += 1
        return row

    def start_recording(self,root):
        self._active()
        if self.policy!="manual" or not self.ready:
            raise RuntimeError("Recording requires a ready manual session")
        if self.demo_root is not None:
            raise RuntimeError("Already recording")
        self.demo_root=Path(root).expanduser().resolve()
        self.demo_root.mkdir(parents=True,exist_ok=True)
        self.demo_count=0
        self.demo_error=""
        self.demo_last_path=None
        self._event("Запись демонстрации включена")

    def _finish_demo(self,reason):
        writer,self.demo_writer=self.demo_writer,None
        if writer is not None:
            try:
                writer.close(reason)
                self.demo_last_path=str(writer.path)
            except Exception as exc:
                self.demo_error=str(exc)
                self.demo_root=None
                self._event("Ошибка записи демонстрации: "+str(exc))

    def stop_recording(self):
        self._finish_demo("stopped")
        self.demo_root=None
        self._event("Запись демонстрации остановлена")

    def _record_demo(self,before,prev,action,row):
        try:
            if self.demo_writer is None:
                self.demo_writer=DemoWriter(self.demo_root,dict(prev,seed=self.demo_episode_seed),before,self.demo_settings)
                self.demo_last_path=str(self.demo_writer.path)
            self.demo_writer.append(before,prev,action,row)
            self.demo_count+=1
            if row[2] or row[3]:
                self._finish_demo(row[4].get("reason") or ("terminated" if row[2] else "truncated"))
        except Exception as exc:
            self.demo_error=str(exc)
            self.demo_root=None
            self._finish_demo("recording_error")
            self._event("Запись демонстрации отключена: "+str(exc))

    def manual_step(self,action):
        if self.policy!="manual":
            raise RuntimeError("Not in manual mode")
        return self.step(human_action=action)

    def step(self,human_action=None):
        env = self._active()
        self.last_transitions = {}
        if not self.ready:
            raise RuntimeError("Recover or restart failed slots before continuing")
        t = time.perf_counter()
        if self.policy=="manual":
            if human_action is None or not env.action_space.contains(human_action):
                raise ValueError("Manual mode requires a valid human action")
            actions,values,probs=[int(human_action)],[None],[None]
        elif human_action is not None:
            raise ValueError("Human action outside manual mode")
        elif self.model is not None:
            if isinstance(self.model, ModelAdapter):
                if self.model.recurrent:
                    actions,values,probs=self.model.select_latest([obs[-1] for obs in self.observations],self.infos,deterministic=self.deterministic_actions)
                else:
                    actions, values, probs = self.model.select(np.stack(self.observations), self.infos, deterministic=self.deterministic_actions)
            else:
                actions, values, probs = self.model.select(np.stack(self.observations))
        else:
            actions = self.rng.integers(env.action_space.n, size=env.num_envs)
            values = probs = [None] * env.num_envs
        if self.trainer is not None and callable(getattr(self.model,'prepare_transition_memory',None)):
            self.model.prepare_transition_memory(self.infos)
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
            if callable(getattr(env, "step_rows", None)):
                direct = env.step_rows(actions)
                if set(direct) != set(range(env.num_envs)):
                    raise ValueError("Invalid completed slot set")
                # Keep the existing successful batch reward precision.
                rows = {i: (obs, np.float32(reward), terminated, truncated, info)
                        for i, (obs, reward, terminated, truncated, info) in direct.items()}
            else:
                batch, rewards, terminated, truncated, infos = env.step(actions)
                rows = {i: (batch[i], rewards[i], terminated[i], truncated[i], infos[i])
                        for i in range(env.num_envs)}
        except VectorError as exc:
            rows, failures = exc.results, dict(exc.errors)
        except Exception as exc:
            # No trustworthy completed-transition set: abandon the outstanding
            # requests and require new initial observations before another action.
            if self.trainer is not None:
                self.trainer.discard()
            self._finish_demo("unknown_transition")
            self.faults.update({i:str(exc) for i in range(len(self.infos))})
            raise
        self.game_ms = (time.perf_counter() - t) * 1000
        processing_start=time.perf_counter()
        terminal_slots = []
        invalid_transition=False
        for i, row in rows.items():
            try:
                if self._transition(i, row, actions[i], values[i], probs[i]):
                    terminal_slots.append(i)
                if row[4].get("reason") in ("practice_success", "practice_timeout"):
                    solved = row[4]["reason"] == "practice_success"
                    row = row[0], row[1], solved, not solved, row[4]
                self.last_transitions[i] = row
            except Exception as exc:
                failures[i] = exc
                invalid_transition=True
        self.processing_ms=(time.perf_counter()-processing_start)*1000
        reset_start=time.perf_counter()
        if terminal_slots:
            self._notify('game_reset',slots=[i+1 for i in terminal_slots])
        if terminal_slots and callable(getattr(env,"reset_many",None)):
            try:
                resets = env.reset_many(terminal_slots)
                if set(resets) != set(terminal_slots):
                    raise ValueError("Invalid reset slot set")
            except VectorError as exc:
                resets = exc.results
                failures.update(exc.errors)
            except Exception as exc:
                resets = {}
                failures.update({i:exc for i in terminal_slots})
            for i, initial in resets.items():
                try:
                    self._initial(i,*initial)
                except Exception as exc:
                    failures[i]=exc
        else:
            for i in terminal_slots:
                try:
                    self._initial(i, *env.reset_at(i))
                except Exception as exc:
                    failures[i] = exc
        self.reset_ms=(time.perf_counter()-reset_start)*1000 if terminal_slots else 0.0
        for i, exc in list(failures.items()):
            if (self.auto_recover_crashes and i not in rows and isinstance(exc, InstanceLost)
                    and exc.exit_code is not None and exc.exit_code != 0
                    and exc.generation_id == self.infos[i]["generation_id"]):
                try:
                    self._finish_demo("crash")
                    row = self._crash_transition(i, exc, actions[i], values[i], probs[i])
                    self.last_transitions[i] = row
                except Exception as record_error:
                    failures[i] = record_error
                    invalid_transition=True
                    continue
                try:
                    self._notify("game_reset",slots=[i+1])
                    self.recover(i, automatic=True)
                    del failures[i]
                except Exception as recovery_error:
                    # The terminal and all peer transitions are already complete.
                    failures[i] = recovery_error
        if terminal_slots:
            self._notify('rollout')
        if max(self.game_ms,self.processing_ms,self.reset_ms)>=1000 or failures:
            timing=dict(game_ms=self.game_ms,processing_ms=self.processing_ms,reset_ms=self.reset_ms,actions=self.last_attempt,
                        slots={str(i+1):dict(row[-1].get('timing',{}),game_elapsed_seconds=row[-1].get('game_elapsed_seconds',0))
                               for i,row in self.last_transitions.items()},
                        failed={str(i+1):str(e)[:1000] for i,e in failures.items()})
            self._history_call('event',self.total_steps,'slow_batch',timing)
            self._event(f"Долгий/сбойный пакет: игра {self.game_ms:.0f} мс, обработка {self.processing_ms:.0f} мс, reset {self.reset_ms:.0f} мс")
            self._notify('rollout')
        if failures:
            self._finish_demo("unknown_transition")
            if self.trainer is not None and invalid_transition:
                self.trainer.discard()
            elif self.trainer is not None:
                self._event('Сохранены подтверждённые переходы; сбойные игры будут перезапущены')
            for i, exc in failures.items():
                self.faults[i] = str(exc)
                diagnostic = exc.diagnostic() if isinstance(exc, InstanceLost) else dict(
                    cause="timeout" if isinstance(exc, TimeoutError) else "environment_error",
                    message=str(exc)[:1000], error_type=type(exc).__name__)
                self._history_call("event", self.total_steps, "instance_fault", dict(slot=i+1, **diagnostic))
                self._event(f"#{i+1}: {type(exc).__name__}: {exc}")
            raise VectorError(self.last_transitions, failures)
        if self.trainer is not None and not self.trainer.due and self.autonomy is not None:
            now=time.monotonic()
            if now>=self.next_pressure_check:
                self.next_pressure_check=now+1.0
                try:
                    import psutil
                    available=psutil.virtual_memory().available
                    reserve=self.autonomy.config.min_ram_mib*1048576
                    frame_bytes=math.prod(self.observation_shape[1:])
                    # Leave headroom for staging and a few further game frames.
                    margin=max(256*1048576,frame_bytes*(len(self.records)*4+self.trainer.config.minibatch*2))
                    minimum=len(self.records)*min(16,self.trainer.config.horizon)
                    if reserve and available<reserve+margin and len(self.trainer.buffer.rows)>=minimum:
                        self.trainer.early_update=True
                        self._event(f"RAM: досрочный PPO, {len(self.trainer.buffer.rows)} переходов; свободно {available/1048576:.0f} МиБ")
                except (ImportError,OSError):
                    pass
        if self.trainer is not None and self.trainer.due:
            self.trainer.update(progress=self.progress, cancel=self.stop_event)
            if callable(getattr(self.model,'refresh_after_update',None)):
                self._notify('burn_in')
                self.model.refresh_after_update()
            self._notify('rollout')
            self._history_call("event",self.total_steps,"ppo",self.trainer.status())
            self._event(f"PPO #{self.trainer.updates}: обновление завершено")
            if self.trainer.updates % self.checkpoint_interval == 0:
                self._notify('checkpoint')
                self.save_checkpoint()
                self._notify('rollout')
        completed = self.last_transitions
        self._apply_pending_settings()
        return completed

    def reset(self, index):
        self._close_evaluation()
        env = self._active()
        if index in self.faults:
            raise RuntimeError("Failed slot: use restart or recover")
        if self.trainer is not None:
            self.trainer.discard()
        try:
            self._initial(index, *env.reset_at(index))
            self._history_call("event",self.total_steps,"reset",dict(slot=index+1))
            self._event(f"#{index+1}: новый эпизод")
        except Exception as exc:
            self.faults[index] = str(exc)
            raise

    def recover(self, index, force=False, automatic=False):
        self._active()
        if self.trainer is not None and not automatic:
            self._close_evaluation()
            self.trainer.discard()
        try:
            self._initial(index, *self.manager.recover_at(index, force=force))
            self._history_call("event",self.total_steps,"recover",dict(slot=index+1,automatic=automatic,force=force))
            self._event(f"#{index+1}: восстановлен новый экземпляр")
        except Exception as exc:
            self.faults[index] = str(exc)
            raise

    def window(self, index, visible):
        self._active().call_at(index, "show_window" if visible else "hide_window")
        if self.recorder is not None:
            self.recorder.reset(index)

    def snapshot(self, index=0, history=9, include_frame=True, include_memory=True):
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
                       seed=info.get("seed", row.get("seed")),
                       action_name="—" if action is None else self.actions[action]["name"],
                       fault=self.faults.get(i, ""), capture_profile=info["capture_profile_id"])
            # These are accepted agent observations, not an extra capture request.
            row["reward_breakdown"] = dict(info.get("reward_breakdown", {}))
            row["needs"] = dict(info.get("needs", {}))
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
        rgb = self.observations[index][history].transpose(1, 2, 0).copy() if include_frame else None
        mem=None
        summary=None
        if getattr(self.model,"bank_enabled",False):
            if include_memory:
                mem=self.model.memory_diagnostics(self.infos[index],include_cells=True)
            if self.history_log is not None and time.monotonic()-self.history_sample_at>=5:
                summary=[dict(slot=i+1,**d) for i,info in enumerate(self.infos)
                         if (d:=self.model.memory_diagnostics(info)) is not None]
        self._history_sample(resources=resources,ram=sum(r.get("rss_bytes") or 0 for r in rows)/1048576,memory=summary)
        return dict(demonstration=dict(recording=self.demo_root is not None,steps=self.demo_count,path=self.demo_last_path,error=self.demo_error),
                    memory=mem,memory_enabled=getattr(self.model,"bank_enabled",False),
                    history_run=None if self.history_log is None else self.history_log.id,history_error=self.history_error,rows=rows, selected=index, history=history, rgb=rgb,
                    manual_rgb=self.manual_rgb if self.policy=="manual" and include_frame else None,
                    ready=self.ready, total_steps=self.total_steps, memory_budget=self.memory_budget,
                    settings_status=self.settings_status, settings_pending=self.pending_settings is not None,
                    active_slots=len(self.records), autoscale=bool(self.autonomy and self.autonomy.config.autoscale),
                    elapsed=time.monotonic()-self.started, policy=self.policy, device=self.device,
                    session_reward=self.session_reward, session_reward_details=dict(self.session_reward_details),
                    inference_ms=self.inference_ms, game_ms=self.game_ms, processing_ms=self.processing_ms, reset_ms=self.reset_ms,
                    replay_dropped=0 if self.recorder is None else self.recorder.dropped,
                    events=list(self.events),
                    practice=self.curriculum.summary(len(rows)) if self.curriculum else [],
                    training=None if self.trainer is None else dict(self.trainer.status(),
                        checkpoint=None if self.checkpoints is None else self.checkpoints.last_path,
                        checkpoint_error=self.checkpoint_error,
                        evaluation=dict(active=self.evaluation is not None,batches=self.eval_batches,
                            target=self.eval_config.steps,history=list(self.eval_history),best=self.best_eval),
                        autonomy=None if self.autonomy is None else dict(enabled=self.autonomy.config.enabled,
                            failures=self.autonomy.failures, retries=self.autonomy.config.retries)),
                    statistics=dict(archived_slot_totals=dict(self.archived_slot_totals),
                                    actions=[(self.actions[i]["name"], n) for i,n in self.action_counts.most_common()],
                                    rewards=dict(self.reward_totals),activity_rewards=dict(self.activity_totals),
                                    activity_events=dict(self.activity_events), episodes=list(self.episode_history),
                                    no_time_steps=self.no_time_steps, game_seconds=self.game_seconds), **resources)

    def close(self):
        self.pending_settings = None
        self._finish_demo("stopped")
        self.demo_root=None
        # A background highlight may still be publishing its last archive.
        recorder, self.recorder = self.recorder, None
        if recorder is not None:
            try:
                recorder.close()
            except Exception as exc:
                self._event("Replay writer: " + str(exc))
                self._history_call("event", self.total_steps, "replay_error", {"error": str(exc)})
        self._history_sample(force=True)
        self.history.close('failed' if self.trainer is not None and self.trainer.failed else 'stopped')
        m, self.manager = self.manager, None
        try:
            try:
                self._close_evaluation()
            finally:
                if m is not None:
                    m.close()
        finally:
            self.trainer = None
            self.checkpoints = None
            self.autonomy = None
            self.recorder = None
            self.model = None
            self.manual_rgb = None
            self.observations.clear()
            self.infos.clear()
            self.records.clear()
            self.faults.clear()
