# Changelog

Dates UTC. Experimental releases; game, agent and installer versions are independent.

## Unreleased

## 0.2.12 — 2026-12-19 (experimental)
- Try the optional «Меньше меню» preset in Studio and preview the total idle charge for common action sequences. Existing reward files and profiles keep their original values until explicitly saved.
- Select initial weights separately from BC resume, train on one world with explicit confirmation and recover the original dataset split after moving demonstrations.
- Improve random world selection, viewport sizing, native HD frame diagnostics, event discovery and replay shutdown.
- Keep valid PPO updates through checkpoint retries and early cancellation. Preserve confirmed transitions on restart failures and reject unconfirmed practice worlds before committing a resize.

## 0.2.11 — 2026-12-18 (experimental)
- Studio keeps the first three training slots in ordinary worlds by default. Additional slots rotate through drinking, bandaging, eating and sleeping. The slot threshold, attempt limits and success targets are configurable.
- Resume restores progress for each practice slot. Evaluation uses ordinary worlds and survival statistics exclude practice outcomes.
- The training reward preset adds progressive idle penalties and bonuses for useful actions. Bounded self-imitation can reuse successful transitions without human demonstrations. The policy retains full control of Escape.
- Update the game and Studio together. See the [training guide](ai/docs/USER_GUIDE.md) and [Windows integration results](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/50242276099).

## 0.2.10 — 2026-12-17 (experimental)
- Replace dynamic analytics SQL assembly with fixed parameterized queries to satisfy the static security audit; reuse the exact compatible Windows binary from the preceding build.
- Prepare v0.2.10: scoped session/action/episode analytics, persistent gameplay events, achievement-linked replay catalog, native Full HD highlights and PPO/GRU diagnostics.
- Short release qualification: exact-revision Windows build, quick regression tests, clean installer check and one-action Full HD highlight smoke; no long PPO training run.

## Earlier changes
- Prepare v0.2.7 candidate: rebuild the game and qualify the exact revision before publishing.
- Studio: normalized checkpoint paths, startup error dialogs, and explicit opt-in resume with changed reward coefficients.
- Manual play: separate tiled preview, fullscreen toggle (Ctrl+F11), and selectable 720/1080/1440-line native rendering, preserving the observation shape.
- Optional activity rewards for combat, corpse pulping, exploration, crafting, useful pickups and missions; survival and dynamic gameplay presets. Defaults remain zero for legacy checkpoints.
- Episode death causes, fatal damage source, process exit diagnostics, last action and original-generation log paths in statistics and persistent history.
- Qualification requested: Windows build, real-game and GUI smoke, native highlight capture, performance comparison, four PPO updates, recovery and security audit, followed by candidate installation and release publication.
- Prepare v0.2.4 prerelease with exact-revision Windows build, SDL capture, visible/hidden highlight recording, real-game integration, CPU PPO, recovery and security qualification.
- Hot changes to instance count and PPO/runtime settings at safe rollout boundaries; optional RAM/VRAM-aware autoscaling.
- Optional event highlights use native tiled RGB when the game window is visible and the compact ASCII scene when hidden; compressed, bounded, and linked to accepted action IDs.
- Live highlight archive round-trip, inflation limits, memory bounds, and wire-cache identity regression tests.
- Release qualification now pins the exact Windows game artifact used by the current source revision and verifies it in real-game smoke tests.
- Align crash/recovery qualification with direct slot rows and partial-batch semantics; verify unknown actions never enter the rollout, exact peer advancement and actual optimizer fault injection.
- Validate complete action batches before dispatch to healthy peers during quarantine.
- Gate the planned prerelease on exact-revision CI and candidate installation.
- Repository landing page in English and Russian; indexed documentation, permanent benchmark summary and contributor/security guidance.
- Release notes and pre-publication qualification improvements are tracked in the source history.

## [0.2.2](https://github.com/Peromin23/Cataclysm-DDA-AI/releases/tag/ai-v0.2.2) — 2026-12-09
- Game 0.1.1, agent 0.2.2, installer 1.1.4.
- Recurrent model with previous-action input, optional trainable memory, human gameplay demonstrations and BC, experiment queue and model/resource management.
- PPO/FIFO performance improvements, direct SDL capture and bounded polling, compressed event/demo archives, Studio operator-interface improvements.
- Exact-release quick tests and four-update recurrent CPU training passed; clean-install qualification failed on console encoding. Crash-injection and recovery tests also failed. See [status](ai/docs/STATUS.md).

## [0.2.1](https://github.com/Peromin23/Cataclysm-DDA-AI/releases/tag/ai-v0.2.1) — 2026-12-09
- Game 0.1.0 reused; agent 0.2.1, installer 1.1.1.
- Explicit AGPL-3.0-only licensing and notices for independent Python and project-distributed weights.

## [0.2.0](https://github.com/Peromin23/Cataclysm-DDA-AI/releases/tag/ai-v0.2.0) — 2026-12-09
- Human-readable versioned game and agent archives, separate installer version and manifest.
- Legacy setup requires a one-time installer upgrade.

## Legacy technical package
- [Initial installer package](https://github.com/Peromin23/Cataclysm-DDA-AI/releases/tag/ai-package-768927ea676496371b58ff75b43a8b88c00e6d3c). Retain for compatibility; prefer versioned releases.
