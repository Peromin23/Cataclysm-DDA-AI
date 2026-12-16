# Native HD observation profiles

Studio: choose human graphics and 720p or 1080p, or use the **Full HD · 5 агентов** launch preset. The preset selects CUDA FP16, 5 hidden games, horizon 128, microbatch 1, and a 6×8 spatial pooling grid. Select a fresh model if existing weights use a different architecture. Changing the capture profile requires restarting the session; PPO optimizer state must not be resumed across profiles.

The game renders natively at 1280×720 or 1920×1080 with UltimateCataclysm and a fixed UI grid (80×30 or 120×45, 16×24 pixels per cell). The RGB24 observation is read from the internal render target. It is not a stretched 640×480 frame or a desktop screenshot. The normal SDL renderer selection remains in effect; on Windows managed games prefer D3D11 unless explicitly overridden. Both visible and hidden windows can use the HD profile.

The bridge validates bounded dimensions and byte counts. Python stores native-size history, and PPO stores losslessly compressed frames when compression reduces the byte count; exact deduplication remains enabled. The memory forecast conservatively assumes uncompressed frames. Replay highlights reuse the existing human observation rather than triggering a second readback. Demonstration chunks are limited to approximately 64 MiB uncompressed during recording.

Compare equal numbers of games and steps using the same model factory:

```powershell
python ai/tools/benchmark.py --config ai/config/environment.json --profile model --model cdda_agent:create_model --device cuda --instances 5 --steps 20 --frame-source ascii --observation-height 480 --offscreen
python ai/tools/benchmark.py --config ai/config/environment.json --profile model --model cdda_agent:create_model --device cuda --instances 5 --steps 20 --frame-source human --observation-height 1080 --offscreen
```

The Windows CI benchmark uses CPU inference on the hosted runner; it cannot establish CUDA throughput on the user's GPU. The existing RAM budget rejects unsafe configurations instead of silently changing PPO hyperparameters. Select a smaller horizon or fewer games when necessary. The default 480p configuration is retained for existing automated tests and economy runs.

## Tileset packaging

The Windows game package composes UltimateCataclysm from [pinned tileset sources](https://github.com/I-am-Erk/CDDA-Tilesets/tree/967a92b08518d0ff6ca5ee1d474b87929e2c6b40/gfx/UltimateCataclysm), includes its attribution and license, and checks its generated texture files. Native HD capture rejects a missing UltimateCataclysm option rather than silently accepting an ASCII fallback. A 1920×1080 frame is not itself proof that graphical tiles are present.
