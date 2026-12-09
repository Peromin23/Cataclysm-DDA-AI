# План реализации и порядок согласования

> Historical engineering log. See [current roadmap](ROADMAP_CURRENT.md) and [verification status](STATUS.md). Prior release procedure below is superseded by [RELEASE.md](RELEASE.md).

Актуализация 2026-12-09: базовая цепочка Windows CDDA → визуальное наблюдение → PPO → checkpoint проверена четырёхцикловым CPU CI ([run 48063837541](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48063837541)): 4096 переходов, 4 обновления, сохранение и восстановление. Это smoke-test новых весов, не доказательство освоения игры; CUDA, длительное обучение и качество всех кадров требуют проверки. Этот CPU smoke относится к прежней оконной модели; новая рекуррентная версия требует отдельной проверки.

Правило: обсуждать алгоритмы, интерфейсы, граничные условия и тесты с владельцем до реализации. Ветка feature/ai-environment, master не изменять. Агент получает только пиксели и выбирает клавишу; скрытые данные только для наград/диагностики.

| Этап | Текущая реализация и оставшиеся проверки |
|---|---|
| AI Bridge / Input | ZeroMQ, decision boundaries, повтор без повторного исполнения, 136 клавиш, ограничения операций, manual/pause. Проверять редкие меню/длительные действия. |
| Frame Capture | ASCII replay, human fallback, RGB24 640×480, скрытое окно, просмотр на стороне агента. Полнота и читаемость всех экранов не доказаны. |
| Episode / Instance Manager | Управляемый персонаж и мир, отдельные процессы/порты, reset, heartbeat, recovery. Длительная нагрузка и реальное исчерпание ресурсов требуют теста. |
| Python / модель | FIFO, vector env, CNN + GRU + Actor-Critic, опциональные cache/dedup/AMP и варианты архитектуры. |
| Reward v2 | Реализовано C++ ядро, конфигурация и breakdown; новые коэффициенты согласованы и применены. |
| PPO / Studio | Реализованы PPO, checkpoint/resume, автономное восстановление, replay событий, оценка и best.pt, GUI. |
| CI / поставка | Windows build, компонентные/интеграционные тесты, первый полный CPU training smoke, установщик/дистрибуция. GPU ещё не подтверждён. |

## Следующие этапы и решения 2026-12-09

По решению владельца: длительные игровые испытания/сборку и новые архитектурные эксперименты отложить. Реализованы диагностика памяти, синтетический delayed-recall benchmark и постоянный журнал SQLite. Ручное управление через Studio, запись человеческих демонстраций и offline BC реализованы; требуется испытание на реальной игре.

| Направление | Решение / статус |
|---|---|
| Долговременная память | Stateful GRU + recurrent PPO реализованы как единственный режим встроенной модели, segment length 16. Обучаемый банк воспоминаний реализован как опция (по умолчанию выключен); компонентная проверка и сравнение эффективности открыты. См. MODEL_VARIANTS.md. |
| Мелкие визуальные детали | Позже вернуться к pooling 6×8/8×8 или отдельным визуальным областям; текущую модель не менять. |
| 136 действий / демонстрации | Набор клавиш сохранить. Human recorder и behavioral cloning реализованы через Studio manual; DAgger отложен. См. HUMAN_TRAINING.md. |
| Reward v2 | Согласовано: новые negative, day_bonus и skill bonus; JSON и C++ defaults обновлены. Проверить качество обучения. |
| Crash penalty | Оставить -100: защита от поведения, способного вызвать вылет, включая долгие меню. Неизвестный сбой связи не превращать в выдуманный переход. |
| Gamma / GAE | Пока .99 на решение; вернуться после первых результатов. |
| Эффективность PPO | Позже: dedup внутри minibatch с градиентами, последовательности, target KL; измерять полное время rollout + update. |
| Оценка | Сохранить текущий smoke-evaluation; позже random baseline, несколько holdout seed, survival 1/7/30 суток, потребности, причины terminal, история экспериментов. |
| Curriculum / curiosity | Возможные будущие эксперименты, не обязательны и не согласованы к реализации. Безопасная стратегия выживания допустима. |
| Поддерживаемость | Позже разделить agent_session.py, добавить постоянный журнал метрик, headless training CLI, ограниченную ротацию owned worlds. |

## Обязательные проверки

Обычный режим игры не меняется. Ровно одна клавиша на принятый шаг, следующий кадр на decision boundary, отсутствие смешивания эпизодов. Terminal до reset; ручные действия вне PPO. ASCII/human — один мир, RGB без скрытых игровых данных; проверить фактическую читаемость, включая инвентарь, overmap, диалоги и модальные окна. Длительные тесты без утечек/зависаний, сравнение скорости и качества обучения на фиксированных протоколах. Не считать изменение весов доказательством роста интеллекта.

Документы: [архитектура](ARCHITECTURE.md), [кадры](FRAME_CAPTURE.md), [модель](MODEL_VARIANTS.md), [награды](REWARDS.md), [PPO](PPO_DESIGN.md), [обучение](TRAINING.md), [benchmark](BENCHMARK.md).

Диагностика: вкладка «Память» (occupancy/read/write/gates, residual и градиент), история SQLite (sessions/samples/episodes/events, сравнение до 4 сессий) и `ai/tools/memory_probe.py` (supervised feature recall, не PPO). Реальные показатели полезной памяти ещё не получены. [Проект человеческого обучения](HUMAN_TRAINING.md).

## Следующий пакет возможностей (реализовано)

Предыдущее принятое действие подаётся в GRU через embedding 32 + нулевую начальную residual projection в CNN features; один action на шаг, отдельное окно из 10 не нужно. PPO и BC восстанавливают правильный сдвиг; старые веса можно инициализировать, старый полный PPO resume несовместим. В Studio добавлены «Модели», «Ресурсы», «Эксперименты», импорт/экспорт/описание/теги демонстраций и BC resume. Опциональный bc_coef добавляет supervised CE к PPO loss на отдельном expert batch; default 0. Очередь последовательная, бюджет steps = updates × slots × horizon; отдельная детерминированная оценка. Автоочистка выключена, защищает пользовательские веса, best.pt, демонстрации, выбранные и ожидающие веса. Удалять только подтверждённо остановленные миры. Реальные SDL/Windows, CUDA и длительные очереди не проверены. Целые эпизоды агента не записываем (отклонено владельцем). См. AGENT_GUI.md и HUMAN_TRAINING.md.

## Стабилизация и оптимизация (2026-12-09)

Внесены безопасные оптимизации тракта кадров: unstacked rows для Studio, last-frame batch для рекуррентной модели, прямое извлечение последних кадров из PPO buffer. Публичный интерфейс FIFO, модель и награды не менялись. Управление журналом выделено в SessionHistory. Установщик 1.1.3 защищает active.json и общую конфигурацию системной блокировкой Studio, обычный quick CI включает тесты установщика; отдельный security job запускается вручную или маркером [ai-audit]. Следующие измерения: полный путь step/rollout/update, RAM/VRAM, 1/4/8 слотов, CPU/CUDA, долгий прогон. Не менять алгоритмы на основании теоретического выигрыша без замера. Остаются подпись релиза, lock-файлы зависимостей, Windows lifecycle и дальнейшее разделение AgentSession.

## Надёжность

Выполнен первичный hardening: exclusive data-root lease, строгая проверка NPZ/JSON, bounded tensor-only load и finite validation, защита от reparse points, preview очистки, validated/frozen experiment queue и bounded stall handling. См. [SAFETY.md](SAFETY.md). Проверить реальный Windows lifecycle, полный игровой прогон и CUDA перед релизом; компонентные тесты не заменяют аудит безопасности.

### Performance follow-up (2026-12-09)

Implemented exact recurrent rollout deduplication, per-segment shared CNN graph, device-side PPO statistics, batched GRU transfers and deferred bank tails; immutable lazy FIFO with shared frames; RAM preflight, parallel episode resets, bounded Studio run slices, throttled telemetry, negotiated 20 ms condition-variable long polling and direct SDL RGB conversion; v2 lossless temporal delta demo/replay archives. The matched 160-transition CPU experiment and frame exports are documented in BENCHMARK.md. The new Windows executable and SDL fixture must pass before claiming C++ performance/visual parity. Asynchronous independent-slot scheduling, GPU profiling and continuous background recording remain separate work; do not compromise rollout identities or weight consistency to obtain throughput.

### Studio operator interface (2026-12-09)

Studio now uses grouped navigation, compact live metrics, scrollable configuration forms, saved UI preferences and CPU/CUDA/manual presets. Managed game executable/config paths remain authoritative after launcher updates. Preflight RAM estimation uses known buffers plus an explicitly approximate game RSS estimate, including evaluation slots. The single-owner controller tracks operating phases and command permissions; latest-value progress mailboxes report PPO minibatches, startup and evaluation. Pause completes the current batch, Stop can cancel between optimizer minibatches and marks partial weights invalid (last valid checkpoint remains). Native game startup/IPC calls still complete or time out before shutdown; no unsafe thread termination. Read-only model/resource/demo/history scans and replay decoding use one bounded worker; visible plots and unchanged-frame caching reduce Tk work. Frame viewers support exact PNG export, nearest-neighbor zoom, playback and before/after comparison. The performance tab runs a separate, cancellable 160-transition test with the session stopped and saves reports and frame archives in benchmarks. Configuration/reward JSON uses strict readers and atomic writes. No change to network architecture, observation pixels or checkpoint format. Remaining: real Windows high-DPI/manual interaction validation, finer cancellation during native blocking operations, full installer redesign, richer history range/diagnostic export and optional one-action manual input queue. GUI smoke tests exercise grouped pages, read tasks, presets and a synthetic frame viewer; headless tests cover controller ownership, bounded mailboxes, settings and PPO interruption.

### Release qualification (2026-12-09)

Reuse the successful Windows game artifact from commit 8a071d6c52367528f8054ab769af3cc5a666331f, workflow run 48295801960 (direct SDL byte-equivalence and real-game benchmark passed). All intervening changes are in AI Python, documentation or workflows. The release-test marker pins this binary in packaging; publish as a prerelease, build the standalone installer, then validate a clean CPU installation, activation, GUI smoke and idempotent reinstall preserving user configuration. Run ordinary real-game integration, GUI/controller smoke, matched 160-transition performance comparison, 10,000 batches in two model-driven games, four actual PPO updates, recovery/fault injection, quick regression tests, dependency/static security audit and synthetic memory probe on the exact release source revision. Reports use distinct artifact paths. CUDA and interactive Windows DPI checks require separate hardware/operator validation; publication of a prerelease does not imply the qualification tests have passed.
