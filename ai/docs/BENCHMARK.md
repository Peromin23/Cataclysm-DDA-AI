# Integration & Benchmark

> Current release results: [STATUS.md](STATUS.md) and [v0.2.2 matched CPU comparison](../research/results/2026-12-09-v022-cpu-comparison.json). Historical measurements below are retained for reproducibility.

Current status (2026-12-09): Windows build and [four-update CPU training smoke](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48063837541) passed (4096 transitions, checkpoint round-trip). CUDA and long-run policy quality are not verified. Historical run notes below preserve the order of earlier failures and fixes; they do not represent the current project status.

## Run on the target machine

Build an actual desktop game with CMake TILES=ON and CDDA_AI_BRIDGE=ON.
Set the executable path in ai/config/environment.json. Install:
```sh
python -m pip install -r ai/requirements-environment.txt
python ai/tools/benchmark_gui.py
python ai/tools/benchmark.py --profile smoke
```

The benchmark owns its processes, connections and world directories. Do not
run it against a separate training manager or occupied ports. It stops its
children on normal exit; GUI Stop requests shutdown at a batch boundary.
An operation in progress may delay stop. No forced orphan cleanup.

| Profile | Default | What is actually measured/tested |
|---|---|---|
| smoke | 1 instance, 30 batches | Initial/reset FIFO, identity, pause, disconnect/reconnect, show/hide, duplicate cached result, reward and step sequence |
| performance | configured count, 60 s | Throughput, latency, resource samples |
| scaling | 1,2,4,8 instances, 60 s each | Sequential independent trials; shared per-slot seed/action sequence |
| stress | configured count, 1800 s | Longer run, errors, resource trends, natural terminal/reset |
| recovery | configured count, 30 batches | Kill one owned process at idle; quarantine, explicit recovery, healthy slots retained |
| deterministic | 1 instance, 100 batches twice | Same seed/actions, visible vs hidden, exact initial/step/reset frame SHA and reward/time/terminal comparison |
| model | configured count, 60 s | Trusted external PyTorch factory, actual inference and action/value/log-prob collection |

```sh
python ai/tools/benchmark.py --profile scaling --counts 1 2 4 8 --duration 120
python ai/tools/benchmark.py --profile stress --instances 4 --duration 3600
python ai/tools/benchmark.py --profile deterministic --steps 100 --frame-source ascii
python ai/tools/benchmark.py --profile recovery --instances 4 --steps 30
```
For fixed steps, --steps counts batches per slot. If --steps and --duration
are both supplied, the first reached limit wins. Real elapsed time can exceed
the limit by one complete operation and cleanup. All runs use sequence seeds
from the configuration. Recovery enables restart; other profiles fail fast.
Deterministic runs use fixed step count and compare visible to hidden; exact
pixel equality is experimental and may fail due to UI/animation differences.
A mismatch is reported, not silently ignored.

## What results mean

A unique benchmarks/<UTC>-<nonce>/ directory contains configuration,
hardware (Git revision/dirty state if available, Python/NumPy, CPU/RAM),
action manifest, per-trial configuration and character/reward profiles,
performance.csv (completed transitions, timings, reward, action, flags,
model value/log-prob if supplied), episodes.csv (completed episodes only),
resources.jsonl, errors.jsonl if errors occur, summary.json and an interactive
local report.html. Process logs and worlds stay under that run's instances/.
No images are written; deterministic mode stores hashes only. Models and
checkpoints are not copied. Record the binary and model revision separately
if built outside the checkout; repository HEAD alone does not identify a
binary. No secrets/tokens are intentionally recorded.

The report has batch throughput, p50/mean/p95/p99/max wall latency, per-slot
completed step rates, startup/reset times, peak sampled RSS/CPU and global
GPU utilization/VRAM via nvidia-smi if present. GPU readings are for the
whole device, not a per-process allocation. Missing samples are null.
A fitted RSS slope is a diagnostic hint, not proof of leaks. The GUI
streams text progress and opens the generated interactive HTML; live
graphical resource plots remain in InstanceManager and the completed report.
The GUI does not expose all CLI settings (e.g. custom scaling counts).

Optional timing (default benchmark on; --no-timing disables):
- engine_ms: inclusive game-thread wall time from taking a key to finishing
  its observation; includes redraw, capture, reward, waits.
- ui_ms: inclusive outermost ui_adaptor redraw calls.
- capture_ms: selected capture-at-input call time; ASCII replay rasterization
  may be included in ui_ms, not capture_ms.
- client_ms: Python bridge step including protocol polling, transport,
  engine execution and validation, before FIFO.
- fifo_ms: append/snapshot and nearby Python bookkeeping.
- model_ms: input transfer/normalization, model inference, action sampling
  and results transfer.
These timers overlap; do not sum them or subtract them to invent a precise
simulation/IPC breakdown. Timing uses CDDA_AI_TIMING=1 for game and Python,
no changes to action manifest or observation. The benchmark includes
validation, report sampling and resets in measured throughput; not raw
training throughput. Pure simulation, network-only latency and shader-level
GPU profiling remain open.

Smoke checks idle episode/step identity; it does not prove that calendar
time never changes inside idle game. Natural death/truncation is only
marked observed if it occurred; deterministic forced death, adversarial
menu audit, complete UI parity, renderer recovery and actual long-run memory
behavior still require target integration. The synthetic wire fixture
covers exact cache replay, conflicting/stale requests, authentication and
pause. Unit tests are not real game results.

## External model integration

Install PyTorch separately for the desired CUDA/CPU platform. Supply a
trusted importable module with a factory accepting the action count:
```python
# my_agent.py (owned by the model developer)
def create_model(action_count):
    return CDDAAgent(action_count)
```

```sh
python ai/tools/benchmark.py --profile model --model my_agent:create_model --device cuda --checkpoint weights.pt
```

ModelAdapter converts the contiguous uint8 Bx10x3x480x640 batch to float32
[0,1] on the selected device. The model must return (logits BxN, value Bx1
or B); it samples Categorical(logits=...) and records value and log_prob.
The action count comes from the manifest, not hardcoded logits. No reward,
needs or metadata as model input. Optional checkpoint is a weights-only
state_dict. Importing the user's module executes its code, so use trusted
local code. No PPO update, optimizer, persistent GRU state or complete
training buffer implemented by this tool. Trainer retains terminal
observations before replacing individual slots and handles truncation
bootstrap; discard affected rollout history on process loss.

## CI, cost and Windows build

The repository is public as verified when this was added. Standard hosted
runners on public repos are free under GitHub's applicable limits. No paid
runners, billing/budget changes or automatic heavyweight builds. Quick CI
runs on development branch changes under ai/ and src/, cancels older runs,
and is limited to 15 minutes. It compiles autonomous C++ tests with
assertions enabled, runs Python regression tests and the actual local
ZeroMQ synthetic fixture. No full CDDA/SDL build in quick CI.

Windows build workflow is manually triggered; until it exists on master,
use a deliberate tag on the current development commit:
```sh
git fetch origin
git tag ai-build-001 origin/feature/ai-environment
git push origin ai-build-001
```
Use a fresh tag for each build. Alternatively, a push to feature/ai-environment whose head commit message contains [ai-build] explicitly requests one Windows build. Ordinary commits skip the heavy build job. This does not merge master. The job uses
standard windows-2022, pinned vcpkg baseline from the project, builds
CMake SDL AI-enabled Release, installs, checks the executable and uploads
the install tree for 3 days on success. Maximum job duration 180 minutes.
The workflow is not yet verified by an actual Windows build. The CI runner
does not represent the target RTX 4060 Ti GPU and cannot certify performance.
Check Actions logs for errors; do not assume an artifact exists before success.

## Historical integration status

Quick C++/Python/wire CI was verified successful on earlier commits in this
integration stage. Benchmark unit tests have been added, but no real game
benchmark, Windows SDL compilation, model inference test or graphical GUI
verification has been performed here. Full game integration remains an
acceptance gate before training.

Windows integration build 47801693430 successfully compiled and linked cataclysm-tiles.exe (including AI Bridge), then failed during CMake installation because data/help is no longer present in the repository. Removed that stale install entry, added installed data checks and an executable-only fallback artifact on packaging failure. A new complete build is required because the old runner was cleaned up. The executable-only artifact is not a standalone distribution. No real-game test has been performed yet.

Windows build 47808123667 completed successfully and published the install archive
for abe40dd5b583630f7abb5c0567e5c7cf9162c335. The same workflow has an opt-in
[ai-smoke] job which downloads that exact artifact (available for 3 days) and
runs real CDDA integration trials without rebuilding. The artifact reference
must be updated for newer binaries/after expiry. The test job checks ordinary
process/window startup, single visible ASCII steps, controls/reset/reconnect,
human frames, both hidden sources, four slots and recovery, conditional on
earlier readiness. It reports skipped and inconclusive checks explicitly.
No frame files or world saves are uploaded. An ordinary visible window does
not certify a working menu, and standard hosted runners cannot certify
target GPU throughput or actual external model behavior.

First real-game attempt reached the authenticated bridge but world initialization returned invalid session nonce. The nonce formatter is now locale-independent (explicit lowercase hexadecimal digits); ownership marker formatting is also locale-independent. Added a grouped-number locale regression test. Use --scripted to repeat a deterministic test key sequence without a trained model; CI smoke uses it. [ai-build] [ai-smoke] in one head commit requests a full build and tests its new artifact in the same workflow run. Runtime success is not yet confirmed.

Run 47820065724 completed with both visible capture sources timing out before world_loaded (false), episode_id 0. The debug log showed an error backtrace before the message, suggesting an unattended startup error/dialog, not a proven capture failure. Managed world startup now records each stage in ai-startup.log and generation_stage in bridge status; a startup debugmsg aborts that attempt with the original text instead of asking for a key. Fatal managed failures report for five seconds and exit nonzero without deleting the failed world. Frame retry watchdog: 15 seconds of missing fresh frames at a blocking input boundary, not idle/pause; no fake observation. This is cooperative and cannot interrupt a single stuck SDL call or arbitrary world generation. Python CI adds a separate 420-second per-trial wall-clock bound and stops the owned subprocess tree. Workflow job bound remains 30 minutes. New C++ changes require a fresh build; do not test against the previous artifact to validate these fixes. No heavyweight build was requested in these commits.

Run 47822249639 compiled, installed and published the new executable successfully. Both real-game capture trials reported the actual startup debug error immediately: options.cpp:4371 requested non-existing option GENERIC_PROFESSION_ID, stage save_world_options (also covered avatar reset). Character::Character calls profession::has_initialized(), which accesses the data-driven option when game::new_game is false. The managed path now explicitly sets new_game before reconstructing the avatar, both at creation and detachment, and traces activation/avatar reset separately. This preserves the existing profession initialization guard and does not invent a default option. Runtime confirmation pending.

Dedicated two-instance model integration: commit marker [ai-model-smoke] runs the same Windows workflow with the latest known successful binary (b0d3168e, run 47980573560). CPU PyTorch 2.7.1, mandatory model shape/adapter tests, two independent trials of 2 concurrent instances and 20 model-selected batches: hidden ASCII recovery, visible human control. Checks include unchanged state_dict SHA-256, actor/critic output, FIFO/reward/step identity, duplicate step, pause/reconnect, explicit reset, and healthy-peer lease/identity across reset and owned-process recovery. No training or image persistence. Fixed the vector keepalive omission for non-participating healthy peers during single-slot reset/recovery; regression test uses a slow fake reset with the supervisor lock held. Actual game verification is pending. Old binary artifact expires after three days; refresh reference or request a new build when necessary.

## Full-session performance benchmark

```powershell
python ai/tools/performance_benchmark.py --exe "C:\CDDA\cataclysm-tiles.exe" --output benchmarks/perf-4 --commit local --binary-commit local --slots 4 --transitions 160 --device cpu
```

By default: fresh deterministic initial weights (seed 123), fixed game seeds, stochastic model-selected actions, four offscreen ASCII games, 160 actual transitions, one recurrent PPO update (2 epochs, microbatch 4), no event replay/evaluation. Change --slots (1/2/4/8), --transitions (multiple of slots), --device, --checkpoint, --epochs, or use --inference-only. Each trial writes summary.json, sampled process RSS/resources.json and agent-frames.zip (up to 10 changed before/after PNG pairs, action labels and exact RGB hashes). The timer excludes game startup; both raw wall rate and rate excluding frame-selection overhead are reported. This is a short test, not a statistically significant long-run scaling study.

[Real matched CPU comparison, 2026-12-09](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48294106354): baseline dd15a06; optimized 8cc635e; same game executable 1942aa3. Both completed 160 transitions and one update. 3.139 -> 4.623 transitions/s (+47.3%); PPO 38.907 -> 22.937 s (-41.0%); FIFO mean 2.163 -> 0.694 ms; sampled peak agent RSS 849.5 -> 721.8 MiB. 74 rollout frame reuses, 135 recurrent training frame reuses. Same action counts, 91 changed observations, all 20 exported RGB hashes identical. The initial workflow failed only in the PowerShell comparison parser because action names have case-sensitive keys; both trial summaries and frame archives are valid. Parser now uses -AsHashtable. This run isolates Python changes; later immutable-frame sharing and device-resident bank tails, new C++ long poll and direct SDL capture require the next build/benchmark. GPU and long-run scaling not measured.

The Windows workflow marker [ai-performance] runs matched Python baseline/current trials using the same game executable; add [ai-build] to compile a fresh binary and run SDL reference capture tests before the real-game comparison. The previous binary artifact may expire, in which case a new build is required. Standard recurrent PPO with 4*256 transitions and 4 epochs has 4096 frame presentations before dedup (plus checkpoint recomputation, bootstrap and inference), not 40960 from the old window model. Asynchronous independent-slot scheduling is not implemented; parallel terminal resets and lower telemetry overhead preserve synchronous PPO semantics.
