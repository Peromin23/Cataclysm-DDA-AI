# Repository administration

The GitHub repository settings are maintained by the repository owner.

- Default branch: select `feature/ai-environment` so landing page, community files and normal clones point to the AI project. Keep `master` as upstream tracking; do not rename branches until workflow filters and external links are migrated.
- About: description: "A reinforcement learning environment for Cataclysm: Dark Days Ahead, with visual observations, recurrent PPO, human demonstrations and AI Studio."
- Website: https://github.com/Peromin23/Cataclysm-DDA-AI/releases
- Topics: reinforcement-learning, deep-learning, ppo, pytorch, imitation-learning, game-ai, roguelike, cataclysm-dda, python, cpp, zeromq.
- Enable Issues and private vulnerability reporting if available; disable unused Wiki. Discussions optional.
- Social preview: use the project's 1280×640 promotional image. The vector emblem is [logo.svg](media/logo.svg); use real Studio screenshots only for gameplay demonstrations.
- Review upstream Actions after switching the default branch. Preserve useful C++ checks and upstream source history; disable irrelevant upstream publishing, reviewer and issue automations rather than deleting them blindly. Four project-specific workflows use the `cdda-ai-` prefix.

See [release process](RELEASE.md) and [documentation index](README.md). These instructions do not imply that settings have already been changed.
