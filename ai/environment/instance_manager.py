"""Own CDDA subprocesses and supervise one independent vector slot per game."""
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time
import uuid

import zmq

from .env import CDDAEnv
from .protocol import BridgeError
from .vector_env import VectorCDDAEnv, VectorError
from .process_monitor import ProcessMonitor
from .safe_io import read_json

ROOT = Path(__file__).resolve().parents[2]


class InstanceLost(RuntimeError):
    def __init__(self, index, generation_id, reason, exit_code=None, directory=None):
        super().__init__(f"Instance {index} generation {generation_id}: {reason}")
        self.index, self.generation_id, self.reason = index, generation_id, reason
        self.exit_code = exit_code
        self.directory = Path(directory) if directory is not None else None

    def diagnostic(self):
        code = self.exit_code
        cause = "process_exit" if code is not None else "instance_unavailable"
        detail = dict(cause=cause, message=self.reason, generation=self.generation_id)
        if code is not None:
            detail.update(exit_code=code, exit_hex=f"0x{code & 0xffffffff:08X}")
            if os.name == "nt":
                detail["cause"] = {0xC0000005:"access_violation", 0xC00000FD:"stack_overflow",
                    0xC0000017:"no_memory", 0xC0000409:"fail_fast", 0xC000001D:"illegal_instruction",
                    0xC0000094:"integer_divide_by_zero", 0xC0000374:"heap_corruption"}.get(code & 0xffffffff, cause)
            elif code < 0:
                import signal
                try:
                    detail["signal"] = signal.Signals(-code).name
                    detail["cause"] = "process_signal"
                except ValueError:
                    pass
        if self.directory is not None:
            # Keep original generation paths even after automatic restart.
            detail["logs"] = {name: str(self.directory / path) for name, path in
                (("process", "logs/process.log"), ("debug", "config/debug.log"), ("crash", "config/crash.log"))}
        return detail


def load_config(config, root=ROOT):
    defaults = read_json(ROOT / 'ai/config/environment.json')
    data = dict(config) if isinstance(config,dict) else read_json(config)
    if not isinstance(data,dict):
        raise ValueError('Environment configuration must be a JSON object')
    unknown = set(data) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    c = {**defaults, **data}
    for key in ("instance_count", "base_port", "max_restart_attempts", "socket_timeout_ms",
                "unresponsive_heartbeats"):
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f"Invalid {key}")
    if c["instance_count"]>128:
        raise ValueError("At most 128 game instances per session")
    if c["base_port"] + c["instance_count"] - 1 > 65535:
        raise ValueError("Port range exceeds 65535")
    for key in ("auto_episode", "auto_restart_episode", "restart_on_crash",
                "keep_worlds", "restart_on_unresponsive", "offscreen", "fixed_layout", "sound", "diagnostic_timing"):
        if type(c[key]) is not bool:
            raise ValueError(f"Invalid {key}")
    if c["offscreen"] and not c["fixed_layout"]:
        raise ValueError("Offscreen mode requires fixed_layout")
    if not c["auto_episode"]:
        raise ValueError("InstanceManager requires managed episodes")
    if c["frame_source"] not in ("ascii", "human"):
        raise ValueError("Invalid frame source")
    if type(c["observation_height"]) is not int or c["observation_height"] not in (480,720,1080):
        raise ValueError("Invalid observation resolution")
    if c["observation_height"] != 480 and (c["frame_source"] != "human" or not c["fixed_layout"]):
        raise ValueError("720p/1080p require human graphics and fixed layout")
    if type(c["manual_preview_height"]) is not int or c["manual_preview_height"] not in (0,720,1080,1440):
        raise ValueError("Invalid manual preview height")
    if c["manual_preview_height"] and (c["offscreen"] or not c["fixed_layout"] or c["instance_count"] != 1):
        raise ValueError("Manual preview resolution requires one visible fixed-layout game")
    if c["seed_mode"] not in ("random", "fixed", "sequence"):
        raise ValueError("Invalid seed mode")
    if c["seed_mode"] != "random":
        seed = c["seed"]
        last = seed + (c["instance_count"] - 1 if c["seed_mode"] == "sequence" else 0) if type(seed) is int else -1
        if type(seed) is not int or not 0 <= seed <= last <= 0xffffffff:
            raise ValueError("Invalid seed range")
    for key in ("startup_timeout_sec", "step_timeout_sec", "monitor_interval_sec",
                "heartbeat_interval_sec", "stop_timeout_sec"):
        if type(c[key]) not in (int, float) or not 0 < c[key] < float("inf"):
            raise ValueError(f"Invalid {key}")
    if c["heartbeat_interval_sec"] >= 30:
        raise ValueError("Heartbeat must be shorter than bridge lease")
    delays = c["restart_delays_sec"]
    if not isinstance(delays, list) or not delays or any(type(d) not in (int, float) or not 0 <= d < float("inf") for d in delays):
        raise ValueError("Invalid restart delays")
    for key in ("executable", "character_profile", "instances_directory", "reward_config"):
        p = Path(c[key]).expanduser()
        c[key] = (root / p).resolve() if not p.is_absolute() else p.resolve()
    for key in ("executable", "character_profile"):
        if not c[key].is_file():
            raise FileNotFoundError(c[key])
    return c


def check_port(port):
    # Preflight only: another process can still bind between check and launch.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if os.name == "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            # Match the ZeroMQ listener when an exited child's connections
            # are still in TIME_WAIT. An active listener still blocks bind.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


@dataclass
class Slot:
    index: int
    port: int
    seed: object
    process: object = None
    token: str = field(default="", repr=False)
    generation_id: str = ""
    directory: object = None
    recovery_required: bool = False
    attempts: int = 0
    restarts: int = 0
    next_retry: float = 0
    failure: str = ""
    crash_exit_code: object = None
    crash_generation: str = ""
    crash_directory: object = None
    crash_reason: str = ""
    heartbeat_errors: int = 0
    telemetry: dict = field(default_factory=dict)


class ManagedEnv(CDDAEnv):
    def __init__(self, slot, config):
        self.slot_index, self.generation_id = slot.index, slot.generation_id
        self.process = slot.process
        self.directory = slot.directory
        self.startup_timeout = config["startup_timeout_sec"]
        super().__init__(slot.port, slot.token, timeout_ms=config["socket_timeout_ms"],
                         step_timeout=config["step_timeout_sec"], reset_timeout=self.startup_timeout,
                         observation_height=config["observation_height"])
        self.diagnostic_timing = config.get('diagnostic_timing',True)
        self._client.step_guard = self._alive
        self.last_action_ms = 0.0
        self.steps = self.episodes = 0
        self.action_seconds = self.game_seconds = 0.0
        self.character_seconds = 0.0
        self.started = time.monotonic()
        self.bridge_status = {}

    def _alive(self):
        code = self.process.poll()
        if code is not None:
            raise InstanceLost(self.slot_index, self.generation_id,
                               f"process exited: {code} (0x{code & 0xffffffff:08x})", exit_code=code, directory=self.directory)

    def _drain_heartbeat(self):
        if self._client.outstanding and self._client._request_fields["command"] == "heartbeat":
            self.heartbeat()

    def _info(self, header):
        return dict(super()._info(header), generation_id=self.generation_id,
                    instance_index=self.slot_index)

    def reset(self, **kwargs):
        self._alive()
        self._drain_heartbeat()
        deadline = time.monotonic() + self.startup_timeout
        while True:
            try:
                self._reset_timeout = max(0.001, deadline - time.monotonic())
                result = super().reset(**kwargs)
                self.episodes += 1
                self.character_seconds = 0.0
                return result
            except zmq.Again:
                self._alive()
                if self.episode_id is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
            except Exception:
                self._alive()
                raise

    def step(self, action):
        self._alive()
        self._drain_heartbeat()
        start = time.monotonic()
        try:
            result = super().step(action)
        except Exception:
            self._alive()
            raise
        self.steps += 1
        duration=time.monotonic()-start
        self.last_action_ms=duration*1000
        self.action_seconds += duration
        elapsed = float(result[-1].get("game_elapsed_seconds", 0))
        self.game_seconds += elapsed
        self.character_seconds += elapsed
        return result

    def idle_heartbeat(self):
        self._alive()
        if self._hello is None:
            return None
        if self._client.outstanding and self._client._request_fields["command"] != "heartbeat":
            return None
        self.bridge_status = self.heartbeat()
        return self.bridge_status

    def show_window(self):
        self._drain_heartbeat()
        self.bridge_status = super().show_window()
        return self.bridge_status

    def hide_window(self):
        self._drain_heartbeat()
        self.bridge_status = super().hide_window()
        return self.bridge_status

    def verify_last_step(self):
        self._drain_heartbeat()
        return super().verify_last_step()

    def verify_disconnect(self):
        self._drain_heartbeat()
        return super().verify_disconnect()

    def metrics(self):
        return dict(steps=self.steps, episodes=self.episodes,
                    mean_action_sec=self.action_seconds / max(1, self.steps), last_action_ms=self.last_action_ms,
                    steps_per_sec=self.steps / max(0.001, time.monotonic() - self.started),
                    game_seconds=self.game_seconds, character_seconds=self.character_seconds,
                    bridge_phase=self.bridge_status.get("phase"),
                    bridge_mode=self.bridge_status.get("mode"),
                    window_visible=self.bridge_status.get("window_visible"),
                    window_pending=self.bridge_status.get("window_pending"),
                    window_error=self.bridge_status.get("window_error"))


class ManagedVector:
    """Serialize trainer/operator calls and the idle supervisor."""
    def __init__(self, manager):
        self.manager = manager

    @property
    def num_envs(self):
        return len(self.manager.slots)

    @property
    def action_space(self):
        return self.manager._vector.action_space

    @property
    def observation_space(self):
        return self.manager._vector.observation_space

    def _call(self, method, *args):
        m = self.manager
        with m._lock:
            m._require_running()
            # Validate the entire action vector before dispatching even a healthy
            # subset; quarantine must never bypass the public action contract.
            if method in ("step", "step_rows"):
                actions=list(args[0])
                if len(actions)!=self.num_envs:
                    raise ValueError("One action per environment required")
                if not all(self.action_space.contains(a) for a in actions):
                    raise ValueError("Action outside manifest")
                args=(actions,)
            m._scan()
            if method == "reset_many":
                indices = [m._index(i) for i in args[0]]
                if len(indices)!=len(set(indices)):
                    raise ValueError("Duplicate reset slot")
            else:
                indices = range(self.num_envs) if method in ("reset", "reset_rows", "step", "step_rows", "heartbeat") else [m._index(args[0])]
            lost = {i: m._lost(m.slots[i]) for i in indices if m.slots[i].recovery_required}
            if lost:
                if method in ("step", "step_rows"):
                    # Preserve healthy peers even when a crash preceded the batch.
                    healthy = {i: (args[0][i],) for i in indices if i not in lost}
                    try:
                        rows = m._vector._batch("step", healthy)
                    except VectorError as exc:
                        rows = exc.results
                        lost.update(exc.errors)
                    finally:
                        m._scan()
                    raise VectorError(rows, lost)
                if method == "reset_many":
                    try:
                        rows = m._vector.reset_many(i for i in indices if i not in lost)
                    except VectorError as exc:
                        rows = exc.results
                        lost.update(exc.errors)
                    finally:
                        m._scan()
                    raise VectorError(rows,lost)
                raise VectorError({}, lost)
            try:
                return getattr(m._vector, method)(*args)
            finally:
                m._scan()

    def reset(self):
        return self._call("reset")

    def reset_rows(self):
        return self._call("reset_rows")

    def step_rows(self, actions):
        return self._call("step_rows", actions)

    def step(self, actions):
        return self._call("step", actions)

    def reset_many(self, indices):
        return self._call("reset_many", list(indices))

    def reset_at(self, index):
        return self._call("reset_at", index)

    def step_at(self, index, action):
        return self._call("step_at", index, action)

    def call_at(self, index, command):
        return self._call("call_at", index, command)

    def heartbeat(self):
        return self._call("heartbeat")

    def close(self):
        self.manager.close()


class InstanceManager:
    """One manager owns its processes, directories, sockets and supervisor.

    A restarted process is quarantined until recover_at returns its new
    observation. A process loss never produces a synthetic RL transition.
    """
    def __init__(self, config=None, *, root=ROOT, popen=subprocess.Popen,
                 port_check=check_port, env_factory=ManagedEnv):
        self.config = load_config(config if config is not None else {}, Path(root))
        c = self.config
        self.slots = [Slot(i, c["base_port"] + i,
                           None if c["seed_mode"] == "random" else
                           c["seed"] + (i if c["seed_mode"] == "sequence" else 0))
                      for i in range(c["instance_count"])]
        self.curriculum = None
        self._popen, self._port_check, self._env_factory = popen, port_check, env_factory
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._supervisor_error = ""
        self._thread = None
        self._vector = None
        self._monitor = ProcessMonitor()
        self._next_telemetry = 0.
        self._running = False
        self._closed = False
        self._retired = []
        self.vector_env = ManagedVector(self)
        self.lazy_history = False
        self.highlight_enabled = False

    def set_highlights(self, enabled):
        # Serialized with vector operations and supervision; no socket access here.
        with self._lock:
            self.highlight_enabled = bool(enabled)
            if self._vector is not None:
                for env in self._vector._envs:
                    if isinstance(env, ManagedEnv):
                        env._client.highlight_enabled = self.highlight_enabled

    def _index(self, index):
        if type(index) is not int or not 0 <= index < len(self.slots):
            raise IndexError(index)
        return index

    def _require_running(self):
        if not self._running or self._closed:
            raise RuntimeError("Instance manager is not running")

    def _new_env(self, port, token):
        slot = next(s for s in self.slots if s.port == port)
        if slot.token != token:
            raise RuntimeError("Stale endpoint")
        env = self._env_factory(slot, self.config)
        if isinstance(env, ManagedEnv):
            env.lazy_history = self.lazy_history
            env._client.highlight_enabled = self.highlight_enabled
        return env

    def _spawn(self, slot):
        c = self.config
        self._port_check(slot.port)
        generation = uuid.uuid4().hex
        directory = c["instances_directory"] / str(slot.port) / generation
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "logs").mkdir()
        # CDDA initializes debug output before its essential-directory check.
        (directory / "config").mkdir()
        token = secrets.token_hex(32)
        args = [str(c["executable"]), "--ai-port", str(slot.port),
                "--userdir", str(directory), "--ai-frame-source", c["frame_source"],
                "--ai-control", "--ai-auto-episode",
                "--ai-character-profile", str(c["character_profile"])]
        if c["offscreen"]:
            args.append("--ai-offscreen")
        if c["fixed_layout"]:
            args.append("--ai-fixed-layout")
        if not c["sound"]:
            args.append("--ai-no-sound")
        if not c["auto_restart_episode"]:
            args.append("--ai-no-restart")
        if c["keep_worlds"]:
            args.append("--ai-keep-worlds")
        if slot.seed is not None:
            args += ["--ai-episode-seed", str(slot.seed)]
        child_env = dict(os.environ, CDDA_AI_TOKEN=token, CDDA_AI_REWARDS=str(c["reward_config"]))
        child_env.pop("CDDA_AI_PRACTICE", None)
        if self.curriculum and self.curriculum.publish(slot.index, directory):
            child_env["CDDA_AI_PRACTICE"] = "1"
        child_env.pop("CDDA_AI_MANUAL_PREVIEW_HEIGHT", None)
        child_env["CDDA_AI_OBSERVATION_HEIGHT"] = str(c["observation_height"])
        child_env["CDDA_AI_TIMING"] = "1" if c["diagnostic_timing"] else "0"
        if c["manual_preview_height"]:
            child_env["CDDA_AI_MANUAL_PREVIEW_HEIGHT"] = str(c["manual_preview_height"])
        with (directory / "logs" / "process.log").open("ab") as log:
            process = self._popen(args, cwd=c["executable"].parent, env=child_env,
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  shell=False)
        slot.process, slot.generation_id, slot.directory, slot.token = process, generation, directory, token
        slot.heartbeat_errors = 0
        slot.telemetry = {}

    def start(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Closed manager cannot restart")
            if self._running:
                return self
            try:
                # Detect occupied ports before launching any child.
                for slot in self.slots:
                    self._port_check(slot.port)
                for slot in self.slots:
                    self._spawn(slot)
                self._vector = VectorCDDAEnv(
                    [(s.port, s.token) for s in self.slots], env_factory=self._new_env,
                    idle_keepalive_sec=self.config["heartbeat_interval_sec"])
                self._running = True
                self._thread = threading.Thread(target=self._supervise, name="CDDA-supervisor", daemon=True)
                self._thread.start()
                return self
            except BaseException:
                self.close()
                raise

    def resize(self, count, validate_initial):
        """Resize only the tail, under the same lock as steps and supervision.

        On failed expansion retain all original processes and connections.
        A failed termination during shrink leaves the old slot layout intact
        so normal recovery can handle any already stopped children.
        """
        with self._lock:
            self._require_running()
            old = len(self.slots)
            cfg = load_config(dict(self.config, instance_count=count))
            if count == old:
                return {}
            self._scan()
            if any(s.recovery_required for s in self.slots):
                raise RuntimeError("Recover failed slots before resizing")
            if count < old:
                for slot in reversed(self.slots[count:]):
                    self._kill(slot)
                self._vector.trim(count)
                del self.slots[count:]
                self.config["instance_count"] = count
                return {}
            added = [Slot(i, cfg["base_port"] + i,
                          None if cfg["seed_mode"] == "random" else
                          cfg["seed"] + (i if cfg["seed_mode"] == "sequence" else 0))
                     for i in range(old, count)]
            for slot in added:
                self._port_check(slot.port)
            try:
                for slot in added:
                    self._spawn(slot)
                    self.slots.append(slot)
                    self._vector.append_at(slot.port, slot.token)
                rows = self._vector.reset_many(range(old, count))
                if set(rows) != set(range(old, count)):
                    raise ValueError("Invalid new slot set")
                for i, row in rows.items():
                    validate_initial(i, *row)
            except BaseException:
                for slot in added:
                    try:
                        self._kill(slot)
                    except Exception:
                        # Keep ownership for close() even if OS termination fails.
                        self._retired.append(slot)
                self._vector.trim(old)
                del self.slots[old:]
                raise
            self.config["instance_count"] = count
            return rows

    def _lost(self, slot):
        return InstanceLost(slot.index, slot.crash_generation or slot.generation_id,
                            slot.crash_reason or slot.failure or "new initial observation required", slot.crash_exit_code,
                            slot.crash_directory or slot.directory)

    def _kill(self, slot):
        p = slot.process
        if p is None:
            return
        if p.poll() is None:
            try:
                p.terminate()
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=self.config["stop_timeout_sec"])
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=self.config["stop_timeout_sec"])
        else:
            p.wait()
        # Only a successfully reaped child is eligible for later world cleanup.
        if slot.directory is not None and Path(slot.directory).is_dir():
            try:
                from .demonstrations import atomic_json
                atomic_json(Path(slot.directory)/".cdda-ai-stopped.json",dict(format="cdda-ai-owned-world-v1",
                    generation=slot.generation_id,port=slot.port,keep_worlds=self.config["keep_worlds"],ended=time.time()))
            except (OSError,ValueError):
                pass  # failure to mark leaves the directory protected

    def _quarantine(self, slot, reason):
        if not slot.recovery_required:
            slot.attempts = 0
        slot.recovery_required = True
        slot.failure = reason
        self._vector.mark_failed(slot.index)
        delays = self.config["restart_delays_sec"]
        slot.next_retry = time.monotonic() + delays[min(slot.attempts, len(delays)-1)]

    def _scan(self):
        now = time.monotonic()
        sample = now >= self._next_telemetry
        if sample:
            self._next_telemetry = now+.5
        for slot in self.slots:
            if slot.process is not None and slot.process.poll() is not None:
                if not slot.recovery_required or slot.failure == "process replaced; call recover_at":
                    if not slot.recovery_required:
                        slot.crash_exit_code = slot.process.returncode
                        slot.crash_generation = slot.generation_id
                        slot.crash_directory = slot.directory
                        slot.crash_reason = f"process exited ({slot.process.returncode})"
                    self._quarantine(slot, f"process exited ({slot.process.returncode})")
            if sample or not slot.telemetry or (slot.process is not None and slot.process.poll() is not None):
                slot.telemetry = self._monitor.sample(slot)

    def _restart(self, slot):
        slot.attempts += 1
        try:
            self._kill(slot)
            self._spawn(slot)
            self._vector.replace_at(slot.index, slot.port, slot.token)
            slot.restarts += 1
            slot.failure = "process replaced; call recover_at"
            slot.next_retry = 0
            return True
        except Exception as exc:
            self._kill(slot)
            slot.failure = f"restart failed: {type(exc).__name__}: {exc}"
            delays = self.config["restart_delays_sec"]
            slot.next_retry = time.monotonic() + delays[min(slot.attempts, len(delays)-1)]
            return False

    def _supervise(self):
        next_heartbeat = 0.0
        while not self._stop.wait(self.config["monitor_interval_sec"]):
            if not self._lock.acquire(blocking=False):
                continue
            try:
                if not self._running:
                    return
                self._scan()
                now = time.monotonic()
                for s in self.slots:
                    if (s.recovery_required and (s.process is None or s.process.poll() is not None)
                            and self.config["restart_on_crash"] and s.attempts < self.config["max_restart_attempts"]
                            and now >= s.next_retry):
                        self._restart(s)
                if now >= next_heartbeat:
                    next_heartbeat = now + self.config["heartbeat_interval_sec"]
                    indices = {s.index: () for s in self.slots if not s.recovery_required}
                    try:
                        self._vector._batch("idle_heartbeat", indices)
                        failed = {}
                    except VectorError as exc:
                        failed = exc.errors
                    for i in indices:
                        s = self.slots[i]
                        s.heartbeat_errors = s.heartbeat_errors + 1 if i in failed else 0
                        if (self.config["restart_on_unresponsive"] and
                                s.heartbeat_errors >= self.config["unresponsive_heartbeats"]):
                            self._quarantine(s, "idle heartbeat failed")
                            self._kill(s)
            except Exception as exc:
                self._supervisor_error = f"{type(exc).__name__}: {exc}"
            finally:
                self._lock.release()

    def recover_at(self, index, *, force=False):
        """Accept a new process/initial state; trainer discards affected history."""
        with self._lock:
            self._require_running()
            s = self.slots[self._index(index)]
            self._scan()
            if force:
                self._quarantine(s, "operator requested restart")
                s.attempts = 0
                self._kill(s)
            if not s.recovery_required:
                raise ValueError("Instance is not quarantined; use reset_at for ordinary episodes")
            if s.process is None or s.process.poll() is not None:
                if not force and not self.config["restart_on_crash"]:
                    raise self._lost(s)
                if s.attempts >= self.config["max_restart_attempts"]:
                    raise self._lost(s)
                if not self._restart(s):
                    raise InstanceLost(s.index, s.crash_generation or s.generation_id,
                                       s.failure, s.crash_exit_code, s.crash_directory or s.directory)
            # If startup fails while process remains alive, do not pretend it
            # is ready; the operator may explicitly force a new process.
            try:
                result = self._vector.reset_at(index)
            except Exception:
                self._scan()
                raise
            s.recovery_required = False
            s.crash_exit_code = None
            s.crash_generation = ""
            s.crash_directory = None
            s.crash_reason = ""
            s.failure = ""
            s.attempts = 0
            return result

    def snapshot(self):
        with self._lock:
            self._require_running()
            self._scan()
            rows = []
            for s, env in zip(self.slots, self._vector._envs):
                state = ("recovery_required" if s.recovery_required else
                         "starting" if env is None or not env.episodes else "running")
                rows.append(dict(index=s.index, port=s.port, generation_id=s.generation_id,
                                 pid=s.process.pid if s.process is not None else None,
                                 state=state, failure=s.failure, restarts=s.restarts,
                                 crash_exit_code=s.crash_exit_code, crash_generation=s.crash_generation,
                                 seed=s.seed, directory=str(s.directory), heartbeat_errors=s.heartbeat_errors,
                                 supervisor_error=self._supervisor_error,
                                 **s.telemetry, **(env.metrics() if env is not None else {})))
            return rows

    def close(self):
        self._stop.set()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._running = False
            errors = []
            # Kill owned processes first so a stuck bridge cannot block cleanup.
            for s in self.slots + self._retired:
                try:
                    self._kill(s)
                except Exception as exc:
                    errors.append(exc)
            if self._vector is not None:
                try:
                    self._vector.close()
                except Exception as exc:
                    errors.append(exc)
        if self._thread is not None and self._thread is not threading.current_thread():
            if self._thread.ident is not None:
                self._thread.join()
        if errors:
            raise RuntimeError(f"Instance cleanup failed: {errors}")

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
