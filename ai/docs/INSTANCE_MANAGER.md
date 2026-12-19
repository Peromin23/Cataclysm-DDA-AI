# Instance Manager

## Configuration and launch

From repository root, install:
```sh
python -m pip install -r ai/requirements-environment.txt
python -m pip install Pillow
```
Pillow is optional, only for preview. psutil provides CPU and RSS telemetry
(no process resource caps). Set executable to the built AI-enabled SDL binary
in ai/config/environment.json. Relative paths resolve from repository root
(or the explicit root constructor parameter). JSON overrides merge with defaults.
Default selected configuration: four slots, loopback ports 15001–15004,
ASCII frames, auto managed episodes/restart, keep worlds and a random seed for
each world. To reproduce the earlier per-slot behavior use `"seed_mode": "sequence"`
with `"seed": 12345`. Slots 1–4 then use 12345–12348 and reuse those seeds on
reset and restart. Fixed mode uses the same seed for all slots. Studio honors
the random-world checkbox for manual play, training and queued experiments.
Evaluation always uses its configured seed. Defaults include offscreen=true,
fixed_layout=true and sound=false. See [OFFSCREEN.md](OFFSCREEN.md). Set offscreen=false to start
with visible windows. Fixed layout is required for runtime show/hide.

The manager exclusively owns its subprocesses, not all CDDA processes on the
computer. Each generation gets a fresh UUID directory:
```text
instances/<port>/<generation_id>/
    config/
    save/
    logs/process.log
    episodes.jsonl
```
CDDA creates its standard per-user directories from --userdir. No generated
world or config is deleted by InstanceManager; game-managed cleanup follows
keep_worlds. The manager does not reuse directories, copy external saves,
persist connection tokens, or expose them to the policy. Tokens are fresh
for every generation. Logs redirect stdout/stderr to disk (no blocked pipe).
Port availability is preflight checked, with final bind left to CDDA;
there is an unavoidable race between preflight and bind. Keep data storage
under observation if keep_worlds is enabled.

## Trainer integration

```python
from environment import InstanceManager, VectorError

with InstanceManager("ai/config/environment.json") as manager:
    env = manager.vector_env
    observations, infos = env.reset()
    # Agent generates action_ids from observations only.
    observations, rewards, terminated, truncated, infos = env.step(action_ids)
    for i in range(env.num_envs):
        if terminated[i] or truncated[i]:
            observations[i], infos[i] = env.reset_at(i)
```
Add ai to PYTHONPATH. Importing the low-level protocol still does not require
NumPy. start() is idempotent while running; entering a context starts the
children, reset waits for initial observations. Slots remain fixed during
training. Transition identity is (instance_index, generation_id, episode_id,
step_id). Never use generation_id or diagnostic info as model input.

Normal episode reset retains the process generation. Crash recovery discards
the affected uncompleted transition and old recurrent state/rollout segment.
No invented terminal or zero reward. If a batch raises VectorError, its
results contains only valid completed rows; errors contains failing indices.
If the error was detected before the batch started, results is empty and no
action was sent. For partial errors, retain completed rows and retry only
the affected indices if their processes still exist and the protocol permits.
A quarantined slot is recovered explicitly:

```python
observation, info = manager.recover_at(index)
observations[index] = observation
infos[index] = info
# discard the old slot rollout / recurrent state
```

Automatic process replacement occurs at a safe serialized boundary, including
when the trainer is idle; replacement is quarantined until recover_at accepts
its initial observation. No full vector reset is needed. A healthy slot can
still step_at while another is quarantined. recover_at(force=True) explicitly
kills and replaces that slot, including a live process, resetting its retry
budget. Do not retry successful rows of a partially completed batch.
Automatic restart attempts are bounded; background retries use configured
backoff. Explicit recover_at can attempt immediately within remaining budget.
If initial world generation fails with a live process, the trainer/operator
may force replacement. A process which exits during a batch is recognized
when the corresponding call returns/errors, or at the next safe boundary.

## Monitoring

Supervisor polls at idle boundaries (default 1 s) and renews existing client
leases every 5 s while idle. During long parallel batches, completed peers
receive heartbeat on their own workers. No second controlling connection.
An active socket is never used simultaneously by a supervisor. An outstanding
request is not overwritten; a delayed heartbeat is drained before a new step.
A heartbeat timeout alone does not kill a game by default. Optional
restart_on_unresponsive applies only to repeated idle heartbeat failures,
not active gameplay. Reconnect/resume remain explicit operator commands.
A synchronous step or reset can delay management operations until its timeout;
the GUI remains responsive on a separate control worker. No guarantee of
instant forced stop during an active call.

snapshot() returns PID, generation, state, exit/recovery reason, restarts,
steps, episodes, mean action duration, average step rate, game time since
reset, CPU and RSS where available. CPU uses psutil process percent (can exceed
100 for multiple cores); metrics are per generation. No VRAM measurement yet.

```sh
python ai/tools/instance_manager_gui.py --config ai/config/environment.json
```
Standalone manager GUI owns its games. It can start/reset all, run a random
smoke test, pause/resume, recover/restart the selected slot, stop all, and
preview actual frames through the existing worker. The graph samples actual
completed step counters. This is not a GUI for a separate concurrently
connected PPO trainer; trainers can integrate snapshot and call_at themselves.
Show/Hide selected window commands wait for actual SDL acknowledgement.

## Shutdown and checks

close() terminates only owned Popen objects, waits, then kills as fallback,
and closes sockets on their owning threads. Current C++ close command is
not implemented, so this is process termination, not a guaranteed graceful
game save. No orphan cleanup after manager itself is forcibly killed or
machine failure; no global PID/name kill. Existing game worlds and logs remain.

Tests:
```sh
python ai/tests/test_python_environment.py
python ai/tests/test_instance_manager.py
```
Manager tests use mock environments, mock process lifetimes, a real occupied
local TCP port, and harmless sleeping Python subprocesses. They do not prove
game loading, actual SDL input/rendering or Windows-specific game cleanup.
The local execution environment could not clone the repository; test results
are not yet confirmed. Actual Windows/SDL and GUI integration remain open.
