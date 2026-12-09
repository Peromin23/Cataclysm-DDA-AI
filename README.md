# Cataclysm-DDA-AI

Экспериментальная среда обучения визуального агента с подкреплением на базе [Cataclysm: Dark Days Ahead](https://github.com/CleverRaven/Cataclysm-DDA). Агент получает новый RGB-кадр 640×480 и предыдущее подтверждённое действие, сохраняет состояние GRU на протяжении эпизода и выбирает клавишу из manifest. FIFO из десяти кадров остаётся для просмотра в Studio. Состояние организма используется для расчёта наград, не передаётся модели. CNN + GRU + Actor-Critic, PPO на PyTorch, независимые экземпляры игры через локальный ZeroMQ.

Ветка разработки: `feature/ai-environment`. Обычный режим игры сохраняется. Реализованы управляемые миры, кадры ASCII/human, GUI, PPO, checkpoint, автоматическая оценка, запись событий и ограниченное автовосстановление. Компонентные тесты и [первый полный четырёхцикловый тест реального обучения на CPU](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48063837541) успешно пройдены: 4096 переходов, четыре обновления PPO, проверены сохранение и восстановление checkpoint. Этот прогон относится к прежней оконной модели; актуальная рекуррентная версия прошла [компонентные quick tests](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48271907659) на коммите `60a1c61`. Новый полный игровой прогон и обучение на CUDA ещё не подтверждены. Целевая машина: Windows 11, RTX 4060 Ti 8 GB, RAM 32 GB. Фактическая скорость и VRAM требуют измерений.

## Лицензии

- Оригинальная Cataclysm: DDA, её ресурсы, встроенный C++ AI Bridge и производные от игры компоненты: [CC BY-SA 3.0](LICENSE.txt), с сохранением оригинальных и сторонних лицензионных уведомлений.
- Самостоятельный Python-код (агент, нейросеть, обучение, Studio, установщик и Python-тесты): [AGPL-3.0-only](ai/LICENSE). Сохранение разумного указания авторства и источника проекта предусмотрено [NOTICE.md](ai/NOTICE.md) согласно разделу 7(b). Коммерческое использование разрешено на условиях AGPLv3.
- Публикуемые проектом веса и checkpoint: [AGPL-3.0-only](ai/WEIGHTS-LICENSE.md) в пределах принадлежащих проекту прав. Это не автоматически распространяется на самостоятельно обученные пользователем веса, сторонние данные или игровые кадры.

Репозиторий смешанного лицензирования: корневая лицензия игры остаётся неизменной. В архиве Python-агента, новых артефактах обучения и установщике включаются текст AGPL и уведомления. В описании релиза указываются точные ревизии исходников. Сведения об оригинальном проекте CDDA и его авторах сохранены.

## Установщик Windows (экспериментальный)

[GitHub Releases](https://github.com/Peromin23/Cataclysm-DDA-AI/releases) — скачайте `CDDA-AI-Setup.exe` из последнего опубликованного выпуска `CDDA AI vX.Y.Z` (тег `ai-vX.Y.Z`). Запустите EXE, выберите каталог установки и backend PyTorch (cu126 или cu130 для совместимого NVIDIA GPU, cpu для CPU; новый набор backend предусмотрен для следующего релиза), нажмите «Установить / обновить», затем «Запустить Studio». Git, ручное клонирование и заранее установленный Python не требуются. Пакеты Python/PyTorch закреплены на проверяемых версиях (первый выпуск Python 3.12.10 / torch 2.7.1; следующая версия пакета использует torch 2.14.1 после аудита); обновляются при изменении манифеста выпуска, а не произвольно до самой новой версии. Драйвер NVIDIA устанавливается отдельно. EXE без цифровой подписи проекта может вызывать SmartScreen.

Установщик получает отдельные ZIP игры и агента из постоянных GitHub Releases, проверяет SHA-256, создаёт изолированное окружение, запускает проверку GUI и активирует комплект через active.json. Повторно скачиваются только отсутствующие/изменившиеся компоненты. Для обычного запуска доступен автономный режим без сети. Обновление выполняется вручную кнопкой, без вмешательства в запущенное обучение; закрывайте Studio перед обновлением. Пользовательские данные лежат в `data/`: конфигурация, награды, профиль персонажа, checkpoint и игровые миры. Не удаляйте этот каталог. Старые версии сохраняются; очистка диска пока ручная. Начиная с установщика 1.1.3 при обновлении существующая конфигурация data/environment.json не переписывается; привязка к активному комплекту происходит при запуске Studio. Установка и подготовка запуска проверяют системную блокировку каталога данных. При ошибке до активации предыдущий active.json не заменяется. Создание новых пользовательских файлов и активация не образуют единую транзакцию; перед обновлением сохраните важные данные. SHA-256 проверяет архив по манифесту того же издателя; отдельной подписи манифеста нет. Полная чистая установка и CUDA требуют практической проверки.

Начиная с v0.2.0 файлы называются `CDDA-AI-Game-v0.1.0.zip`, `CDDA-AI-Agent-v0.2.0.zip`, `CDDA-AI-Setup.exe`. Полный SHA коммита и SHA-256 архива остаются в манифесте, версия установщика независима. Каждый выпуск повышает patch-версию агента и релиза, игры — только при замене бинарника, установщика — при изменении его константы VERSION. Старые архивы не удаляются. Установщик 1.0 читает только старый формат: один раз скачайте новый EXE 1.1.0; новый установщик умеет читать оба формата и переиспользует установленную игру по SHA.

Разработчик публикует новый выпуск через workflow **CDDA AI installer and distribution** (ручной запуск или маркер `[ai-package]` в коммите ветки разработки). Workflow проверяет совместимость C++ исходников с доступной собранной игрой, переиспользует постоянный пакет игры при отсутствии изменений C++, публикует отдельный агент и новый EXE. Если C++ изменён, сначала требуется новая сборка Windows. Для автоматического обновления самого установщика скачайте новый EXE из Releases.

## Быстрый запуск

### Загрузка игры и Python-части (рекомендуемый вариант)

Для работы с готовой сборкой не нужно скачивать весь репозиторий CDDA и его многолетнюю историю (полный clone может занимать порядка 10 ГБ и более).

1. Скачайте [готовую Windows-сборку с AI Bridge](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/runs/48053495041) из раздела Artifacts (`cdda-ai-windows-3fdede5f66e4705993dcc1086fbdef49b5795586`). Если архив уже истёк, используйте более свежую совместимую сборку из [Windows workflow](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/workflows/cdda-ai-windows.yml) или соберите игру согласно [BRIDGE.md](ai/docs/BRIDGE.md). Распакуйте архив целиком, включая данные, шрифты и DLL, в отдельный каталог. Обычная версия CDDA без AI Bridge не подходит.
2. Установите Git и скачайте только каталог `ai` и корневые файлы актуальной ветки. Выполняйте команды в PowerShell или CMD:

```powershell
git clone --depth 1 --filter=blob:none --sparse --single-branch -b feature/ai-environment https://github.com/Peromin23/Cataclysm-DDA-AI.git
cd Cataclysm-DDA-AI
git sparse-checkout set ai
```

`--depth 1` ограничивает историю одним коммитом, `--single-branch` — одной веткой, `--filter=blob:none` откладывает загрузку содержимого файлов до необходимости, `--sparse` и `git sparse-checkout set ai` исключают основную массу исходников и игровых ресурсов из рабочей копии. Python запускает игру из каталога указанного EXE, поэтому её ресурсы должны находиться рядом с EXE, а не обязательно внутри Git-репозитория.

Для обновления Python-части закройте Studio и выполните из каталога репозитория:

```powershell
git pull
```

При локальных правках конфигурации Git может попросить разрешить конфликт. Сохраните собственные настройки и checkpoint перед обновлением. Если изменились C++ исходники или протокол моста, проверьте совместимость сборки игры и при необходимости обновите её отдельно.

### Если нужны все исходники для самостоятельной сборки

Вместо sparse checkout можно загрузить актуальное дерево целиком, без полной истории:

```powershell
git clone --depth 1 --single-branch -b feature/ai-environment https://github.com/Peromin23/Cataclysm-DDA-AI.git
```

Этот вариант занимает больше места, но содержит исходники и игровые ресурсы. Инструкция по компиляции: [BRIDGE.md](ai/docs/BRIDGE.md).

### Если загрузка обрывается (early EOF)

Типичные сообщения Git:

```text
error: RPC failed
fatal: early EOF
fatal: fetch-pack: invalid index-pack output
```

Они означают, что поток данных не был получен полностью. Возможные причины: обрыв сети, VPN, прокси, тайм-аут, нехватка места или другая ошибка записи на диск. Проверьте свободное место и соединение. Для повторной загрузки используйте новый каталог либо предварительно удалите только заведомо ненужный остаток неудачного clone (не удаляйте рабочие данные и checkpoint). Попробуйте облегчённое клонирование с HTTP/1.1:

```powershell
git -c http.version=HTTP/1.1 clone --depth 1 --filter=blob:none --sparse --single-branch -b feature/ai-environment https://github.com/Peromin23/Cataclysm-DDA-AI.git
cd Cataclysm-DDA-AI
git sparse-checkout set ai
```

Настройка HTTP/1.1 действует только на эту команду; глобальная конфигурация Git не меняется. Если ошибка повторяется, проверьте точный текст ошибки и попробуйте другую сеть. Обычный полный clone для обучения не нужен.

### Установка зависимостей и запуск

В корне скачанного репозитория создайте отдельное Python-окружение (Python 3.12 проверяется CI):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ai/requirements-environment.txt
.\.venv\Scripts\python.exe -m pip install pillow
```

Установите PyTorch для своей видеокарты по инструкции [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). Для CPU-проверки используется `python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu` (в активированном окружении). Для CUDA 12.6/13.0 используйте соответственно индексы `https://download.pytorch.org/whl/cu126` и `https://download.pytorch.org/whl/cu130`. Старые cu118/cu128 не входят в новый манифест. Загрузка checkpoint в актуальном коде требует стабильный PyTorch не ниже 2.10.0 из-за GHSA-63cw-57p8-fm3p. Для GPU проверьте `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
Запустите Studio из корня репозитория:

```powershell
.\.venv\Scripts\python.exe ai/tools/agent_gui.py
```

Укажите путь к cataclysm-tiles.exe, количество экземпляров, первый порт, источник кадров и устройство. Рекомендуется скрытый ASCII, четыре экземпляра, порт 15001, device auto. Порты должны быть свободны, включая порты оценочных игр сразу после обучающих. Не запускайте несколько менеджеров на одном диапазоне портов. Проверка создания окна без запуска игры: `python ai/tools/agent_gui.py --ui-check`.

## Режимы работы

| Агент | Назначение |
|---|---|
| random | Случайные действия для проверки среды |
| model | Inference: веса не меняются |
| training | Сбор переходов и обновление весов PPO |
| manual | Ручная игра через Studio, необязательная запись демонстраций |

По умолчанию model. Пустое поле весов — случайная инициализация. Поле «Веса / checkpoint» принимает обычный state_dict или полный checkpoint (загружаются только веса, Adam и счётчики начинаются с нуля). Для продолжения обучения с Adam и счётчиками используется отдельное поле «Возобновить checkpoint». Экспорт чистого state_dict доступен во вкладке PPO, в том числе в режиме model. Нельзя одновременно указывать оба файла. Нажмите «Запустить игры», дождитесь начальных кадров, затем «Запустить агента». «Пауза» останавливает выдачу действий после текущей операции, «Один батч» выполняет по одному действию в каждом экземпляре (при достижении границы rollout может начаться обновление PPO). «Остановить всё» сохраняет исправное обучение и завершает принадлежащие приложению процессы. Обновление PPO/создание мира может задержать остановку; не закрывайте процесс принудительно без необходимости.

### Вкладки Studio

| Вкладка | Назначение |
|---|---|
| Экземпляры | Состояние каждого процесса, порт, эпизод, шаг, награда, кадр FIFO 0–9, reset/recover/restart/show/hide |
| Мониторинг | Скорость, накопленная награда, RAM |
| Награды | Редактор скалярных коэффициентов; сохраняет остальные поля JSON; применяется при следующем запуске |
| Статистика | Частота действий, завершённые эпизоды, игровые секунды, доля шагов без времени, JSON-экспорт |
| Нейросеть | CNN pooling, GRU hidden size, MLP heads, FP32/AMP, кэш CNN, дедупликация, лимит кадров микробатча |
| Обучение PPO | Параметры, прогресс rollout, loss/entropy/KL, checkpoint, ручной откат |
| Автономная работа | Автовосстановление, лимиты действий/обновлений/часов, RAM/VRAM/диска |
| Записи эпизодов | Буфер кадров до события, сохранение NPZ и покадровый просмотр |
| Оценка поколений | Отдельные тестовые миры, фиксированный seed, история и best.pt |
| Память | Диагностика опционального банка воспоминаний |
| История обучения | SQLite, метрики, эпизоды, сравнение сессий |
| Демонстрации | Ручной ввод, запись, импорт/экспорт, offline BC |
| Модели | Каталог весов, метаданные и возобновление |
| Ресурсы | Просмотр диска и подтверждаемая очистка |
| Эксперименты | Последовательная очередь обучающих заданий |

Настройки запуска блокируются во время активной сессии. Ручной reset/recover отбрасывает незавершённый rollout. Ручной ввод не является on-policy обучающим переходом.

## Первое обучение

Выберите training, оставьте базовую модель (4×4, Stateful GRU 256, обычные головы), четыре экземпляра. FIFO из 10 кадров используется для просмотра. Для начала используйте FP32, cache и dedup включены, CNN микробатч 4. AMP FP16/BF16 требует CUDA; параметры архитектуры должны совпадать с весами.

| PPO | Значение | Смысл |
|---|---:|---|
| horizon | 256 | Переходов на экземпляр за цикл |
| learning_rate | 0.0003 | Скорость изменения весов Adam |
| gamma | 0.99 | Дисконтирование за решение |
| gae_lambda | 0.95 | Горизонт оценки преимущества |
| clip | 0.2 | Ограничение PPO objective |
| epochs | 4 | Проходов по rollout |
| minibatch | 16 | Переходов на optimizer step |
| entropy_coef | 0.01 | Стимул исследования действий |
| value_coef | 0.5 | Вес ошибки Critic |
| max_grad_norm | 0.5 | Ограничение нормы градиента |
| microbatch | 1 | Размер CNN chunk для activation checkpointing |
| sequence_length | 16 | Максимальная длина последовательности TBPTT (не больше minibatch) |

На один цикл приходится 1024 перехода, при четырёх циклах — 4096 обучающих переходов и 1024 optimizer steps при полном rollout. Уникальные кадры одного rollout занимают около 0.9 GiB без накладных расходов. Игры ждут на время обновления весов, после него продолжают текущие эпизоды. Смерть/подтверждённый crash завершают эпизод; новый мир не наследует историю кадра. Неопределённый технический сбой отбрасывает rollout; фактическое количество действий может превысить число обученных переходов.

### Ночное обучение

На вкладке «Автономная работа» включите автовосстановление (по умолчанию включено), установите лимит часов или обновлений (0 — без ограничения). По умолчанию три попытки восстановления между успешными обновлениями, минимум 2048 МиБ свободного диска и 512 МиБ доступной RAM; VRAM-лимит отключён. Это проверки между операциями, не гарантированные жёсткие квоты. Отключите сон компьютера, обеспечьте место на диске и не выключайте Python. Автоматический перезапуск самого приложения/ОС намеренно не реализован. При повторном сбое или проблеме ресурсов приложение может остановиться; прошлые checkpoint сохраняются.

Отключите «Сохранять игровые миры», если они не нужны. При включённой опции следите за диском. Автоматическая ротация старых сессий/пользовательских миров не выполняется. Записи событий ограничены 50 файлами на сессию (32 кадра до события, порог большой награды +25 по умолчанию). В crash replay нет выдуманного нового кадра. Открыть запись можно из соответствующей вкладки.

### Checkpoint и восстановление

По умолчанию сохраняется начальный checkpoint, затем после каждого обновления PPO, а также при штатной остановке. Пять последних автоматических копий в отдельном подкаталоге `checkpoints/`; отдельные ручные файлы и best.pt не ротируются. Запись через временный файл и атомарную замену. При ошибке оптимизатора не сохраняется частично обновлённая политика.

Для продолжения выберите training, очистите обычное поле весов и выберите полный checkpoint. Архитектура, manifest действий, форма/профиль кадров и награды должны совпадать. CPU/CUDA, точность, число слотов и параметры PPO можно менять: новый learning_rate применяется к восстановленному Adam, rollout начинается с нуля. При смене числа слотов старые послотовые итоги архивируются, общие счётчики сохраняются. При переходе на FP16 без сохранённого scaler создаётся новый; при отсутствии совместимого CUDA RNG создаётся новый поток. Побитовая воспроизводимость при смене устройства не гарантируется. Если файл прежней лучшей модели отсутствует, выбор best начинается заново, история оценки сохраняется. Для смены наград (включая переход reward-v1 → reward-v2) или нового эксперимента на существующих весах используйте поле «Веса / checkpoint»; чистый state_dict не содержит manifest, поэтому проверяйте его происхождение. Восстанавливаются модель, Adam, AMP scaler, RNG, счётчики и статистика; незавершённый rollout и прежние миры не восстанавливаются. Ручной откат доступен в активной сессии. При автоматическом откате игровые миры не откатываются.

### Оценка

По умолчанию девять обновлений PPO, затем отдельный оценочный цикл: один дополнительный мир, 256 действий, seed 987654, выбор наиболее вероятного действия. Параметры настраиваемые, interval=0 отключает оценку. Тестовые переходы не участвуют в PPO. Лучший checkpoint best.pt хранится отдельно. Оценка сравнивает среднюю наблюдаемую продолжительность жизни, включая незавершённые эпизоды в конце бюджета; это прокси, не измерение полной средней жизни. Безопасное длительное выживание — допустимая стратегия.

## Тесты и benchmark

```powershell
python -m unittest discover -s ai/tests -p "test_*.py" -v
python ai/tools/benchmark_model.py --device cuda --instances 4 --steps 100
python ai/tools/ci_training.py --exe "C:\path\to\cataclysm-tiles.exe" --output build/training-test --device cuda --cycles 4
```

Последняя команда **действительно обучает новые случайно инициализированные веса** в отдельных тестовых мирах, использует стандартные PPO параметры и сохраняет результаты в указанном новом каталоге. Для CPU укажите --device cpu. Не запускайте одновременно с активной Studio на тех же портах. CI training использует CPU, не подтверждает GPU throughput; четырёхцикловый тест не достигает плановой оценки после девятого обновления.

## Документация проекта

[Решения и план развития на 2026-12-09](ai/docs/ROADMAP.md): Stateful GRU и recurrent PPO реализованы, обучаемый банк воспоминаний реализован опционально, reward-v2 согласован и применяется при следующем запуске; crash penalty -100 сохранён. Приоритет — измерить CUDA и получить первые результаты выживания базовой модели; ручная игра, запись демонстраций и offline BC реализованы; DAgger отложен. Реальные испытания новых функций остаются открытыми. 

[Архитектура](ai/docs/ARCHITECTURE.md) · [Bridge и сборка](ai/docs/BRIDGE.md) · [Кадры](ai/docs/FRAME_CAPTURE.md) · [Ввод](ai/docs/INPUT_CONTROLLER.md) · [Эпизоды](ai/docs/EPISODE_MANAGER.md) · [API](ai/docs/API.md) · [Награды](ai/docs/REWARDS.md) · [Модель](ai/docs/MODEL_VARIANTS.md) · [PPO и автономность](ai/docs/PPO_DESIGN.md) · [Benchmark](ai/docs/BENCHMARK.md) · [Дорожная карта](ai/docs/ROADMAP.md) · [Studio](ai/docs/AGENT_GUI.md) · [Обучение на человеке](ai/docs/HUMAN_TRAINING.md) · [Безопасность](ai/docs/SAFETY.md).

---

## Оригинальный проект CDDA

Ниже сохранён оригинальный README с информацией об игре, сборке, лицензиях, авторах и сообществе.

### Cataclysm: Dark Days Ahead

Cataclysm: Dark Days Ahead is a turn-based survival game set in a post-apocalyptic world. While some have described it as a "zombie game", there is far more to Cataclysm than that. Struggle to survive in a harsh, persistent, procedurally generated world. Scavenge the remnants of a dead civilization for food, equipment, or, if you are lucky, a vehicle with a full tank of gas to get you the hell out of Dodge. Fight to defeat or escape from a wide variety of powerful monstrosities, from zombies to giant insects to killer robots and things far stranger and deadlier, and against the others like yourself, who want what you have...

<p align="center">
    <img src="./data/screenshots/ultica-showcase-sep-2021.png" alt="Tileset: Ultica">
</p>

## Downloads

**Releases** - [Stable](https://cataclysmdda.org/releases/) | [Experimental](https://cataclysmdda.org/experimental/)

**Source** - The source can be downloaded as a [.zip archive](https://github.com/CleverRaven/Cataclysm-DDA/archive/master.zip), or cloned from our [GitHub repo](https://github.com/CleverRaven/Cataclysm-DDA/).

[![General build matrix](https://github.com/CleverRaven/Cataclysm-DDA/actions/workflows/matrix.yml/badge.svg)](https://github.com/CleverRaven/Cataclysm-DDA/actions/workflows/matrix.yml)
[![Coverage Status](https://coveralls.io/repos/github/CleverRaven/Cataclysm-DDA/badge.svg?branch=master)](https://coveralls.io/github/CleverRaven/Cataclysm-DDA?branch=master)
[![Open Source Helpers](https://www.codetriage.com/cleverraven/cataclysm-dda/badges/users.svg)](https://www.codetriage.com/cleverraven/cataclysm-dda)
[![Commit Activity](https://img.shields.io/github/commit-activity/m/CleverRaven/Cataclysm-DDA)](https://github.com/CleverRaven/Cataclysm-DDA/graphs/contributors)
[![TODOs](https://badgen.net/https/api.tickgit.com/badgen/github.com/CleverRaven/Cataclysm-DDA)](https://www.tickgit.com/browse?repo=github.com/CleverRaven/Cataclysm-DDA)

### Packaging status

We do not recommend installing cdda using a package manager or any other method to acquire the game that is not downloading a release from github (or compiling the game, if you wish to do so, though there is no reason to if you are not contributing).

## Compile

Please read [COMPILING.md](doc/c++/COMPILING.md) - it covers general information and more specific recipes for Linux, OS X, Windows and BSD. See [COMPILER_SUPPORT.md](doc/c++/COMPILER_SUPPORT.md) for details on which compilers we support. And you can always dig for more information in [doc/](https://github.com/CleverRaven/Cataclysm-DDA/tree/master/doc).

We also have the following build guides:
* Building on Windows with `MSYS2` at [COMPILING-MSYS.md](doc/c++/COMPILING-MSYS.md)
* Building on Windows with `vcpkg` at [COMPILING-VS-VCPKG.md](doc/c++/COMPILING-VS-VCPKG.md)
* Building with `cmake` at [COMPILING-CMAKE.md](doc/c++/COMPILING-CMAKE.md)  (*unofficial guide*)

## Contribute

Cataclysm: Dark Days Ahead is the result of contributions from over 1000 volunteers under the Creative Commons Attribution ShareAlike 3.0 license. The code and content of the game is free to use, modify, and redistribute for any purpose whatsoever. See https://creativecommons.org/licenses/by-sa/3.0/ for details.
Some code distributed with the project is not part of the project and is released under different software licenses; the files covered by different software licenses have their own license notices.

Please see [CONTRIBUTING.md](./CONTRIBUTING.md) for details.

Special thanks to the contributors, including but not limited to, people below:
<a href="https://github.com/cleverraven/cataclysm-dda/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=cleverraven/cataclysm-dda" />
</a>

Made with [contrib.rocks](https://contrib.rocks).

## Community

Forums:
https://discourse.cataclysmdda.org

GitHub repo:
https://github.com/CleverRaven/Cataclysm-DDA

IRC:
`#CataclysmDDA` on [Libera Chat](https://libera.chat), https://web.libera.chat/#CataclysmDDA

Official Discord:
https://discord.gg/jFEc7Yp

## Frequently Asked Questions

#### Is there a tutorial?

Yes, you can find the tutorial in the **Special** menu at the main menu (be aware that due to many code changes the tutorial may not function). You can also access documentation in-game via the `?` key.

#### How can I change the key bindings?

Press the `?` key, followed by the `1` key to see the full list of key commands. Press the `+` key to add a key binding, select which action with the corresponding letter key `a-w`, and then the key you wish to assign to that action.

#### How can I start a new world?

**World** on the main menu will generate a fresh world for you. Select **Create World**.

#### I've found a bug. What should I do?

Please submit an issue on [our GitHub page](https://github.com/CleverRaven/Cataclysm-DDA/issues/) using [bug report template](https://github.com/CleverRaven/Cataclysm-DDA/issues/new?template=bug_report.yaml). If you're not able to, send an email to `kevin.granade@gmail.com`.

#### I would like to make a suggestion. What should I do?

Please submit an issue on [our GitHub page](https://github.com/CleverRaven/Cataclysm-DDA/issues/) using [feature request template](https://github.com/CleverRaven/Cataclysm-DDA/issues/new?template=feature_request.yaml).


**Переход на Stateful GRU:** прежние совместимые веса можно загрузить как инициализацию, но полный resume старого checkpoint запрещён (memory_mode). Скрытое состояние сохраняется в обычных PPO updates, обнуляется при reset/потере последовательности/rollback. Старый CPU smoke проверял оконную версию; новая версия требует отдельного CI и CUDA теста.


**Опциональный обучаемый банк:** в Studio → «Нейросеть» включить «Обучаемый банк воспоминаний». По умолчанию выключено; при включении 512 ячеек, 256 признаков ключа/значения и одна голова чтения. Веса базовой CNN+GRU+Actor/Critic можно использовать для инициализации, полный resume требует ту же архитектуру банка. Банк очищается при новом эпизоде/rollback, состояние текущих миров не сохраняется в checkpoint. Подробнее: [MODEL_VARIANTS.md](ai/docs/MODEL_VARIANTS.md#а6-обучаемый-банк-воспоминаний-реализовано-отключён-по-умолчанию). Реальная эффективность обучения с банком пока не подтверждена.

**Диагностика и история:** вкладка «Память» показывает occupancy/read/write/gates, вклад воспоминаний и градиенты банка. «История обучения» автоматически записывает сессии в SQLite (`CDDA_AI_DATA_DIR/training-history.sqlite3`, иначе каталог проекта), позволяет сравнить до четырёх сессий. Синтетический тест: `python ai/tools/memory_probe.py --device auto --output memory-results.json --ablate`. Ручная игра и Behavior Cloning реализованы: [HUMAN_TRAINING.md](ai/docs/HUMAN_TRAINING.md).

**Ручная игра / BC:** выберите `manual` и запустите игру, затем на вкладке «Демонстрации» щёлкните по кадру и управляйте клавишами. Запись включается отдельной кнопкой. После остановки игры выберите записанные сегменты и «Обучить на выбранных записях». BC экспортирует чистые веса для inference или нового PPO. Игра в нативном окне не записывается; поддержан ввод Studio через bridge. Реальные Windows/game и CUDA испытания остаются открыты. [Инструкция](ai/docs/HUMAN_TRAINING.md).

**Управление экспериментами:** вкладки «Модели», «Ресурсы», «Эксперименты»; provenance, безопасная очистка, последовательная очередь, обмен демонстрациями ZIP и BC resume. Предыдущая подтверждённая клавиша — новый вход GRU (старые веса инициализируют модель, не полный resume). PPO опционально использует `bc_coef` (0 по умолчанию) на отдельном экспертном minibatch. Подробнее: [AGENT_GUI.md](ai/docs/AGENT_GUI.md), [HUMAN_TRAINING.md](ai/docs/HUMAN_TRAINING.md).

**Надёжность:** см. [SAFETY.md](ai/docs/SAFETY.md) — границы безопасности, защита файлов и очереди, проверка загружаемых данных и план реальных испытаний.
