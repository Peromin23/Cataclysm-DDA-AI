# Python Environment API

Install from repository root:

```sh
python -m pip install -r ai/requirements-environment.txt
# optional:
python -m pip install gymnasium Pillow
```

Add ai to PYTHONPATH or run scripts from ai. Launch a game with AI control and
a managed episode; copy its token from launcher or use CDDA_AI_TOKEN.
The environment connects lazily on the first command and checks wire v0 and
the canonical action manifest hash. Example:

```python
from environment import CDDAEnv, VectorCDDAEnv, VectorError

with CDDAEnv(port=15001, token=token) as env:
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, info = env.reset()
```

Observation is a contiguous independent numpy uint8 snapshot with shape
(10,3,480,640), oldest to newest. Reset replicates first RGB frame ten times.
Every completed step appends exactly one image, even if identical. Ring
storage is preallocated; snapshots copy 8.79 MiB so old rollout observations
remain unchanged. render() returns the actual latest RGB HWC image or None
without changing history. No image quality classification or persistence.
Do not feed info into the policy. Action count comes from the manifest (136
at implementation); capture profile may not change within a segment.

The first reset attaches to an unconsumed initial observation. Later reset
creates a fresh managed world, or awaits a new externally started logical
segment in unmanaged mode. A manually interrupted segment requires reset.
Seed is selected at launch; reset(seed=...) explicitly raises
NotImplementedError. A manually created game that has already consumed
observation zero must be restarted/new segment before first attachment.
Reward is calculated in the game thread using reward-v1 (see REWARDS.md); diagnostics remain outside policy input. No automatic synthetic transition.

Transport: only one outstanding request; retry identical action on TimeoutError
or zmq.Again, keeping step ID unchanged. Any other error invalidates current
rollout; reset before another step. No invented reward/terminal flag for a
transport failure. If a reply is lost indefinitely, close/reconnect via the
instance manager or restart; there is no transparent recovery after all
server caches expire. Keep heartbeat() calls under the 30 s server lease
during PPO updates; reconnect()/resume() are explicit after expiry.
No hidden worker on single CDDAEnv; use from one thread.

```python
with VectorCDDAEnv([(15001, token1), (15002, token2)]) as vec:
    batch, infos = vec.reset()
    batch, rewards, terminated, truncated, infos = vec.step([1, 2])
    if terminated[0] or truncated[0]:
        obs0, info0 = vec.reset_at(0)
```

Vector API owns one worker/socket per environment, steps concurrently and
returns (B,10,3,480,640) plus per-environment arrays and info list in input order.
No autoreset: trainer explicitly resets the terminal index and replaces its
batch observation. Partial failure raises VectorError with successful
results and errors keyed by index. Full batches are blocked until failed
indices are recovered via step_at/reset_at; do not replay successful
transitions. On uncertainty discard affected rollout. call_at supports
operator status/heartbeat/reconnect/pause/resume/render. Controller calls
must be serialized by the caller. Process lifecycle is provided by InstanceManager; see INSTANCE_MANAGER.md.

Optional adapter: from environment.gym_adapter import GymCDDAEnv.
Actual Gymnasium spaces; wire v0 seed limitation remains, so full
Gymnasium checker compatibility is not claimed.

Preview (same client, not concurrent with trainer):

```sh
python ai/tools/environment_viewer.py --port 15001
```

Uses CDDA_AI_TOKEN or prompts for it. Live shows actual received images
without saving to disk; Reset/Step/Frame/Pause/Resume/Status controls.
Live is stopped after errors; retry the interrupted command before another.
Tk/Pillow and the real game preview need target-machine verification.

Tests: python ai/tests/test_python_environment.py.
Existing wire harness test remains separate. These tests use independent
fake bridge responses and mocked transport; they do not prove SDL rendering,
real world generation, or actual game input.

Random-action smoke test (requires an actual built game, not PPO):

```sh
python ai/tools/random_agent.py --port 15001 --steps 100
```

Verification: 11 independent Python unit tests passed using NumPy 2.3.5 and
pyzmq 27.1.0, with mocked responses and a synthetic 136-action manifest in
the test runtime. The six tested Python source/test files were verified
against repository Git blob SHAs. The canonical repository manifest was
separately verified: 136 actions, fnv1a32:6f2d43bb. No full checkout or actual
SDL game was available; Gymnasium/GUI and actual C++ transport integration
remain unverified on the target machine.

For automatically launched and supervised games, use InstanceManager (see [INSTANCE_MANAGER.md](INSTANCE_MANAGER.md)). Its vector wrapper adds generation_id to all transition info and explicit per-slot recovery.

Диагностика: call_at(index, "verify_last_step") проверяет точный кэш последнего нетерминального действия, без append и без изменения step_id; call_at(index, "verify_disconnect") проверяет disconnect/reconnect и resume на существующем эпизоде. Только для доверенного оператора. Инструменты испытаний: [BENCHMARK.md](BENCHMARK.md).
