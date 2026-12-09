# Cataclysm-DDA-AI

<img src="ai/docs/media/logo.svg" alt="CDDA AI logo" width="84" align="right" />

**Teaching a visual agent to survive the apocalypse.**

[Русский](README.ru.md) · [Documentation](ai/docs/README.md) · [Releases](https://github.com/Peromin23/Cataclysm-DDA-AI/releases) · [Changelog](CHANGELOG.md)

[![Tests](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/workflows/cdda-ai-tests.yml/badge.svg?branch=feature%2Fai-environment)](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/workflows/cdda-ai-tests.yml) [![Experimental releases](https://img.shields.io/badge/releases-experimental-orange)](https://github.com/Peromin23/Cataclysm-DDA-AI/releases) [![Python license](https://img.shields.io/badge/Python-AGPL--3.0--only-blue)](ai/LICENSE)

An independent experimental fork of [Cataclysm: Dark Days Ahead](https://github.com/CleverRaven/Cataclysm-DDA), providing a reinforcement learning environment and an integrated AI Studio. A CNN + stateful GRU actor-critic learns to select keyboard actions from RGB observations and its previous confirmed action. Hidden game state is used for rewards and diagnostics, not as model input. Ordinary gameplay remains available.

![Architecture](ai/docs/media/architecture.svg)

## Quick start (Windows)

1. Open [Releases](https://github.com/Peromin23/Cataclysm-DDA-AI/releases) and choose the newest **experimental** release with a successful qualification report, when available.
2. Download `CDDA-AI-Setup.exe`, choose an installation directory and CPU or a supported NVIDIA CUDA backend.
3. Install, open Studio, start the game instances, then start the agent. Try random mode first.

Python, Git and manual compilation are not needed for the installer. NVIDIA drivers are separate. The executable is unsigned; verify its origin. Keep the `data/` directory and back up your checkpoints before updates. See [installation and recovery](ai/docs/INSTALLATION.md). For now, the previously published v0.2.2 has an incomplete clean-install qualification.

## Features

- Parallel independent game worlds, local ZeroMQ bridge, ASCII or human-view RGB observations (640×480).
- Recurrent PPO, checkpoint/resume, evaluation, optional trainable memory bank.
- Manual play through Studio, recorded demonstrations, offline behavior cloning and optional expert loss.
- Experiment queue, resource management, session history, replay inspection and performance benchmarks.

## Results and limitations

The v0.2.2 recurrent agent completed 4,096 CPU transitions and four PPO updates. A matched 160-transition CPU benchmark on the release game binary improved throughput from 3.838 to 5.319 transitions/s (+38.6%). Recovery and crash-injection regressions remain open. These are engineering measurements, not evidence that the agent has learned to survive. CUDA throughput, long-run policy quality and interactive Windows validation are not established.

[Verification status](ai/docs/STATUS.md) · [Benchmark data](ai/research/results/2026-12-09-v022-cpu-comparison.json) · [Methodology](ai/docs/BENCHMARK.md)

## Documentation

[Installation](ai/docs/INSTALLATION.md) · [Studio](ai/docs/AGENT_GUI.md) · [First training](ai/docs/USER_GUIDE.md) · [Human demonstrations](ai/docs/HUMAN_TRAINING.md) · [Architecture](ai/docs/ARCHITECTURE.md) · [API](ai/docs/API.md) · [Roadmap](ai/docs/ROADMAP_CURRENT.md) · [All documents](ai/docs/README.md)

Development currently takes place in `feature/ai-environment`; `master` tracks upstream. See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## Licensing

Game, integrated C++ bridge and game-derived material: [CC BY-SA 3.0](LICENSE.txt), with upstream and third-party notices. Independent Python code and installer: [AGPL-3.0-only](ai/LICENSE), [attribution](ai/NOTICE.md). Project-distributed weights: [AGPL-3.0-only where applicable](ai/WEIGHTS-LICENSE.md). Commercial use is permitted on the applicable terms. No affiliation with or endorsement by the upstream team is implied.
