# Verification status / Статус испытаний

Snapshot: 2026-12-09, release [v0.2.2](https://github.com/Peromin23/Cataclysm-DDA-AI/releases/tag/ai-v0.2.2), agent `1edc0856ec469b186103aa4ee1cdc253ac21b549`. This is a historical snapshot, not a live CI dashboard.

| Area | Evidence | Status |
| --- | --- | --- |
| Exact release quick tests | [48302528396](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48302528396) | Passed |
| Windows game v0.1.1 / SDL fixture | [48295801960](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48295801960) | Passed on game revision 8a071d6c5 |
| Historical CPU PPO, four updates | [48063837541](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48063837541) | Passed, older windowed model |
| Matched CPU benchmark | [48294106354](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48294106354) | Both trial summaries completed; comparison parser failed; see permanent summary |
| v0.2.2 installer build/UI smoke | [48302528429](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48302528429) | Passed |
| v0.2.2 clean installation | same run | Failed in console output encoding; installation not qualified |
| Current real-game regression | [48302528380](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48302528380) | Consult run for final result |
| Current full PPO | [48302528518](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48302528518) | Consult run for final result |
| CUDA, long-run survival, interactive high-DPI Windows, real human BC | — | Not qualified in this snapshot |

Component tests do not establish gameplay skill. See [benchmark methodology](BENCHMARK.md), [safety](SAFETY.md), [results](../research/results/README.md).
