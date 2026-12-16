# Audit fixes: collection stalls and Full HD

The action catalogue and reward coefficients are unchanged. PPO's optional discount_seconds uses gamma**max(1, elapsed_seconds/discount_seconds); zero retains the per-action formula. The Full HD preset selects gamma .999 / lambda .98 and automatic device/precision.

Recurrent PPO transfers CPU uint8 chunks individually, including checkpoint recomputation. GRU-only policies replay eight recent frames after updating weights, anchored at the oldest available hidden state (approximate burn-in). The optional memory bank is not rebuilt.

Replay writes run on one worker with at most one outstanding clip. If another highlight arrives while the writer is occupied it is skipped and counted, rather than blocking training or growing memory. Stop drains the writer. Old synchronous recorder API remains for direct callers/tests. Fallback clip decoding accepts bounded HD archives.

During long game/reset waits Studio reports pending slots; slow batches are recorded in the history database as slow_batch, with game, processing and reset durations and attempted actions. The game timeout remains configurable and uncertain requests are not replayed. A live process can still be slow; synchronous vector barriers remain.

Full GPU benchmark, real-game failure injection, independent slot scheduling and multiscale vision experiments remain to be qualified separately.

Additional changes: optional multiscale average/max pooled CNN with a small channel bottleneck; Full HD preset enables it. A new architecture requires compatible weights. Confirmed rows survive isolated slot transport errors; invalid/unknown batches are still discarded. Low available RAM can trigger an earlier PPO update after a minimum 16 transitions/slot. A CI-only/Python-only release may explicitly pin a compatible earlier game binary with [ai-reuse-build] [ai-binary:<40 hex SHA>] after that binary's successful build; comparison checks native-source compatibility. The vector barrier still waits on all games and requires a separate asynchronous scheduling redesign.

Managed games enable existing native timing instrumentation by default (diagnostic_timing=false disables it). Slow-batch SQLite events include per-slot engine/UI/capture, transport/FIFO timing and actions. Timings are inclusive, not additive. Queued highlight frames are frozen at enqueue time. Ordinary quick tests and targeted audit regressions are required before release.
