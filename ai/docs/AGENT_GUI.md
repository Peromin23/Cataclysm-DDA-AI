# CDDA AI — единое окно агента

Запуск из корня репозитория:

```sh
python -m pip install -r ai/requirements-environment.txt pillow
python ai/tools/agent_gui.py
```

Установите подходящую CPU/CUDA сборку PyTorch отдельно. Для random-режима PyTorch не требуется.
Укажите путь к EXE, число экземпляров (изначально 2), первый порт, ASCII/Human,
видимость игровых окон, сохранение миров, устройство и необязательный state_dict.
Остальные параметры читаются из выбранного JSON; GUI не переписывает его.
Пустой checkpoint означает случайные веса; совместимость по архитектуре и manifest
ответственность оператора. Используется встроенный cdda_agent:create_model.

«Запустить игры» загружает модель, запускает процессы и ждёт исходные наблюдения.
«Запустить агента» выполняет батчи до паузы; «Один батч» выполняет один шаг каждой игры.
Пауза прекращает выдачу новых действий после текущей операции, игры ждут в lockstep.
«Новый мир», «Восстановить», «Перезапустить», «Показать/Скрыть игру» относятся к выбранной строке.
При частичном сбое успешные переходы учитываются один раз, сессия останавливается
до восстановления/перезапуска проблемного слота. Перезапуск сохраняет отдельные
каталоги процесса. «Остановить всё» и закрытие окна ждут завершения текущей операции
(время ограничено настройками startup/step timeout); затем завершают только свои игры.
При долгой операции интерфейс остаётся отзывчивым, но не прерывает её посередине.

Просмотр показывает реальные принятые кадры FIFO выбранной игры (0 — старый, 9 — новый),
не выполняет дополнительный запрос frame и не сохраняет изображения на диск.
Последнее действие, P и V относятся к предшествующему наблюдению, новый кадр — к результату.
После reset выводится новое начальное окно. При сбое последнее принятое наблюдение помечено.
График — суммарная скорость завершённых переходов, включая операции GUI; это не чистый benchmark.
CPU и RSS — игровые процессы, отдельно RSS Python; CUDA allocated — память тензоров PyTorch,
used/total — всё выбранное устройство. При CPU или отсутствии CUDA значения VRAM не показываются.

GUI — исключительно inference, без PPO, оптимизатора и обучения. Существующий
instance_manager_gui.py остаётся доступен как отдельный диагностический инструмент.
Не запускайте второй менеджер на тех же портах. Тесты контроллера:
```sh
python -m unittest discover -s ai/tests -p test_agent_session.py -v
python ai/tools/agent_gui.py --ui-check
```

CI marker [ai-gui-smoke] uses the existing Windows workflow and previously built EXE. It checks GUI construction, controller regressions, and actual two-instance inference/reset/restart/visibility/cleanup, with a CPU PyTorch model. This is not a full interactive GUI acceptance test. No new C++ build is necessary.

Длительное испытание [ai-stress]: тот же AgentSession, 2 экземпляра, 1000 батчей (2000 завершённых переходов), CPU, скрытый ASCII, случайные веса без обучения. Проверка FIFO, идентификаторов, суммы и конечности награды, времени игры, выхода модели и неизменности весов. Записываются performance.csv, resources.jsonl каждые 25 батчей, промежуточный ci-summary.json. Не провоцируется смерть или искусственный сброс; если естественное завершение случится, контроллер должен самостоятельно получить начальный кадр нового эпизода. Отсутствие смерти не считается проверкой этой ветви. Замеры роста RSS диагностические, не доказательство отсутствия утечек. При ошибке тест останавливается, не скрывает её перезапуском. Лимит шага workflow 35 минут, всего задания 45 минут.

Стресс-запуск 47990934527: 1787 фактических переходов (893 и 894), отказ первого слота на 894-м действии, около 90 секунд ожидания. Внешнее исключение VectorError не сохранило вложенную причину; исходный action_id не записан для незавершённого шага. Журналы игры не показывают падения. За первые 875 шагов игровое время 0 и 33 с; вероятны меню/диалоги, но конкретный экран неизвестен. RSS двух игр снизился с максимума около 2711 МиБ до 452 МиБ на 875-м батче; это не доказывает освобождение памяти, возможно вытеснение рабочих наборов Windows. Добавлены идентификаторы попытки, вложенные исключения, состояние протокола при step timeout и контрольная сумма весов даже при неудаче. Не подменяем ошибку успешным переходом и не перезапускаем автоматически. Причина пока не подтверждена; повторяем тест.

Повторный стресс-запуск [47993331517](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/47993331517) воспроизвёл первый отказ точно: 893 перехода slot 0, 894 slot 1, 1787 суммарно. Попытка (episode=1, step=894, action=70, key=f) у первого слота; второй key=KP_0 (120) завершился. После 90 секунд step остаётся in_progress; bridge status connected=true, phase=executing, mode=ai, in_flight=true, next_step_id=894, world_loaded=true, generation_stage=ready, generation_error пусто. Transport отвечает, проблема после принятия действия или до завершения следующей границы ввода; конкретная функция/экран неизвестны. Веса совпали SHA-256 b12f31631f1aeeee089eb42114e5b0a0ef2b13547d348470274bbe8599bc620c. Логи обоих игр содержат предупреждение tileset_loader.cpp:482 об отсутствии unknown tile при старте, без нового сообщения при timeout. Это отдельная известная проблема ресурса, причинная связь не установлена. Для воспроизведения использовать записанную последовательность action_id из performance.csv (893 завершённых шага и f последним), исходный seed, тот же manifest/binary/capture; записать main-thread trace перед/после dispatch, polling/boundary и modal/dialog paths, без сохранения кадров. Точное состояние мира/экрана может отличаться; воспроизводимость короткого replay ещё не проверена. Не блокировать f или увеличивать timeout без локализации причины. Исправление пока не внесено.

Репродуктор stress_894.json сохраняет точные 894 действия обоих слотов из run 47993331517, включая незавершённое f. Запуск replay_stress.py использует два исходных seed, проверяет manifest, FIFO, reward/identity и завершает тест на первом отказе. PyTorch не требуется. Опциональная трасса CDDA_AI_TRACE_INPUT=1 фиксирует семантический контекст, стадии ввода и redraw в ai-input.log (дедупликация стадий в пределах шага; не полный stack trace). При timeout перечисляются окна проблемного процесса и, если установлен cdb, собираются только стеки потоков без дампа памяти. Маркер [ai-replay] использует старый бинарник; [ai-build] [ai-replay] — новый с C++ trace. В данном коммите поведение игры не меняется: требуется доказать место зависания перед исправлением. Не сохраняются кадры/скриншоты.

Replay 47997888012 (diagnostic binary 98d6fd2) reproduced the fault at slot 0, step 894, f, with 893/894 completed transitions and 0/33 game seconds. Last trace: input.dispatch 70, input.dispatched, context.action STRING_INPUT:ERROR, ui.redraw.enter, ui.callback.enter curses, ui.callback.exit curses. Windows showed Error (#32770) on the main thread; cdb stack includes CTaskDialog::Show and an exception dispatch with 0xC0000005 (access violation). This is a crash followed by a modal crash dialog, not a pure protocol hang. Exact faulting function is unknown because binary symbols were absent. Fixed managed crash reporting: suppress OS dialog, write crash log before backtrace, exit nonzero without waiting, avoid shared .core file; ordinary game retains modal reporting. This fixes failure reporting, not the underlying memory access. Added ImGui render stages and optional Release PDB build [ai-symbols]; [ai-renderer-compare] reruns the recorded trace with SDL_RENDER_DRIVER=direct3d11 after baseline failure, without treating alternative success as baseline success. No changes to the keyboard catalog or model. The alternative renderer is a diagnostic hypothesis, not a confirmed workaround.

Сборка 48003900726 остановилась на cataclysm-tiles-common.lib: LNK1248, image size 0x100D59F96 превышает 0xFFFFFFFF. Причина — встроенная в OBJ отладочная информация /Z7 увеличила промежуточную библиотеку до >4 ГиБ. Для [ai-symbols] заменены /Z7 на /Zi /FS (отдельные compiler PDB, сериализация доступа к PDB); /O2 /Ob2 /DNDEBUG и /DEBUG:FULL /OPT:REF /OPT:ICF /INCREMENTAL:NO сохранены. Сборка и replay требуют повторной проверки. Код игры в этом исправлении не меняется.

## Обучаемый банк воспоминаний (2026-12-09)

На вкладке «Нейросеть» доступен выключенный по умолчанию флаг, размер банка, вектора и количество голов чтения. Поля активны только при включённом банке и до запуска. Stateful GRU работает независимо от флага. Параметры фиксируются в checkpoint; базовые веса можно использовать при добавлении банка, resume требует совместимости. См. MODEL_VARIANTS.md A6.

## Память и история обучения

«Память» показывает банк выбранной игры на последнем обработанном наблюдении: мягкая занятость (active ≥0.05 — диагностический порог), эффективное чтение с gate, силу записи (полоски относительно максимума в текущем снимке), отношение нормы residual к hidden, среднюю L2 градиента банка до clipping в последнем PPO. Отображается только при включённом банке; это диагностика, не доказательство полезного recall. Снимки не добавляют входы в policy.

«История обучения» использует SQLite в CDDA_AI_DATA_DIR/training-history.sqlite3 (иначе ROOT/training-history.sqlite3). Автоматическая запись всех Studio-сессий, включая inference/random; отдельные оценки не создают новую сессию. Метаданные, каждые ~5 с при изменении числа шагов снимки, на старте и остановке, каждый завершённый эпизод, PPO, evaluation, rollback, reset/recover. Потребности сохраняются из доступного bridge info только для диагностики, не в модель. Сравнение до 4 сессий с выбором графика: скользящая средняя последних 20 терминальных эпизодов без crash, награда и игровое время с начала сессии, throughput/RAM/VRAM/inference, PPO KL/entropy, read/write/активная доля/градиент банка, четыре потребности. Ось X — шаги с начала сессии, последние 500 записей выбранного типа; без данных график пуст. Не считать незавершённые эпизоды погибшими. Список последних 200 сессий, JSON export последних 500 записей каждого типа, база не обрезается. Resume — новая сессия с base_steps, не дублирует старые эпизоды. Если процесс аварийно завершится, статус running может остаться; SQLite WAL сохраняет committed записи. Ошибка журнала не останавливает policy, отображается в статусе. Для headless AgentSession журнал опционален (history_path). Реальная Windows GUI ещё требует проверки.
