# Contributing to Cataclysm-DDA-AI

This independent fork welcomes focused, reproducible improvements to AI Studio, the agent, learning environment and bridge. Target `feature/ai-environment`; do not change the upstream-tracking master for AI work. Discuss large architectural or protocol changes before implementation. Upstream game-only contributions should follow [upstream rules](https://github.com/CleverRaven/Cataclysm-DDA/blob/master/CONTRIBUTING.md).

Contributors must have the rights to submit their changes. Independent Python contributions are offered under [AGPL-3.0-only](ai/LICENSE) with [notices](ai/NOTICE.md); game-derived code and assets retain [upstream licensing](LICENSE.txt). AI-assisted contributions are allowed in this fork when the submitter reviews, understands and tests them, verifies provenance and discloses material AI assistance. Never submit invented test results or third-party secrets. This policy does not alter upstream rules.

## Development checks
- Python: `python -m compileall -q ai`, `python -m unittest discover -s ai/tests -p "test_*.py" -v`, `python -m unittest discover -s ai/installer -p "test_*.py" -v`.
- C++ bridge: see [BRIDGE](ai/docs/BRIDGE.md) and quick CI; changes require appropriate real-game regression.
- GUI: `python ai/tools/agent_gui.py --ui-check` plus relevant interaction tests.
- Performance: compare identical workload, seeds, revisions and hardware; attach results and limitations.
- Document changed contracts, migrations, safety constraints and user-visible changes. Update CHANGELOG Unreleased.

Use a focused PR with problem, solution, tests actually run and compatibility impact. Do not send private saves or credentials. See [issues](ISSUES.md), [security](SECURITY.md) and [code of conduct](CODE_OF_CONDUCT.md).
