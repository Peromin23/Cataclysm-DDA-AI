# Episode Manager — согласованный алгоритм и экспериментальная реализация

Дата: 2026-12-07. Алгоритм согласован владельцем и реализован в коде. Независимые тесты reset/storage и регрессии Bridge/Input Controller прошли, полная сборка CDDA и реальная генерация миров ещё не проверены. Уточняет ARCHITECTURE.md и экспериментальный Input Controller.

## Создание

Один процесс CDDA обслуживает последовательность независимых учебных миров. В launcher: автоматическое создание (предлагается включено), автоматический следующий эпизод после смерти (включено), random/fixed seed, сохранение завершённых учебных миров (выключено). Отдельный ручной режим сохраняется. Автоматический режим требует AI Bridge и AI control. Новый мир никогда не выбирается из имеющихся пользовательских сохранений.

Профиль ai/config/character.json: сценарий Evacuee, профессия Survivor (ID evacuee / unemployed проверены в data/json/scenarios.json и data/json/professions.json), STR/DEX/INT/PER=8, возраст 25, без дополнительных черт и хобби кроме обязательных сценария/профессии/default background, штатные предметы и навыки, случайная допустимая стартовая локация, только core mod dda, стандартные world options. Предложение: фиксировать пол/рост и остальные существенные параметры в конфиге, оставить косметику и штатные вариации предметов управляемыми seed. Не добавлять искусственные припасы и не вызывать randomize() для распределения характеристик.

Проверенные исходники: worldfactory::make_new_world(name, mods) создаёт мир без выбора через UI; WORLD(name) использует world defaults. main_menu.cpp использует set_active_world, game::setup, avatar::create, game::start_game. avatar::create(NOW) вызывает randomize(false,true), а randomize выбирает weighted_random_profession, поэтому для фиксированного профиля нужен отдельный неинтерактивный путь с штатной инициализацией тела, навыков, предметов и обязательного фона. scenario::generic()/profession::generic() читают GENERIC_SCENARIO_ID/GENERIC_PROFESSION_ID из options; явно валидировать выбранные ID, не подменять при ошибке случайными. game::start_game выбирает допустимую случайную локацию при random_start_location. Не эмулировать нажатия в главном меню.

## Последовательность

1. Оператор запускает экземпляр. Загрузка core data, проверка профиля, создание уникального мира в выделенном каталоге экземпляра. Подготовить RNG до любых случайных операций конкретного эпизода; rng_set_engine_seed(unsigned int) доступна. Случайные seeds генерировать независимым от игрового RNG источником; в фиксированном режиме использовать один и тот же seed при reset. Сохранять точное числовое значение, профиль и версию игры в статистике, а не в кадре агента. Фиксированный seed не гарантирует полной детерминированности движка без тестов.
2. set_active_world, сбросить avatar и штатные глобальные состояния, game::setup, подготовка фиксированного персонажа и штатная инициализация, game::start_game; проверить все return values и исключения. Не открывать интерактивный выбор мира/персонажа, deathcam или world-end query. При ошибке генерации разрешить ограниченное число попыток (предлагается 3 в random; fixed не заменять seed тайно). Ошибка сообщает trainer понятный error без фиктивного эпизода или награды.
3. Первый настоящий decision boundary: input_session.begin_world и bridge.begin_episode после захвата кадра; уникальный episode_id, step_id=0, next_step=1. Награда 0 до Reward System, новый FIFO из 10 копий кадра (Python). В ожидании агентского решения игровое время стоит.
4. На смерти зафиксировать последний transition, terminal observation, terminated=true до cleanup. Не передавать кадр нового мира вместо terminal. Пропустить интерактивные посмертные окна и выбор WORLD_END только в автоуправляемом учебном мире. Использовать штатную очистку (do_turn.cpp: MAPBUFFER, overmap_buffer, зоны, звук и прочее; game::setup сбрасывает NPC, миссии, события, global variables и т.д.). Сохранить терминальный результат доступным для retry до подтверждения тренером.
5. Предлагаемый протокол: Python API автоматически вызывает reset после обработки terminal результата, если автостарт включён; reset одновременно подтверждает получение последнего terminal и разрешает создание следующего мира. Пользователь ничего не нажимает. Повтор reset с тем же request_id не создаёт лишний мир. Пока создание идёт, сервер возвращает accepted/in_progress, по окончании initial observation нового episode_id. Не перезаписывать terminal результат до подтверждения. При disconnect оставить terminal доступным. Поддержать reset живого мира как отдельную явную truncation, только на безопасной границе, без награды смерти. Если автостарт отключён, ждать явного reset либо ручного управления. В обычной игре вне учебного мира reset не удаляет сохранения.
6. Ручной Ctrl+F10 продолжает текущий мир; новый логический сегмент AI не означает новый физический мир. Пауза не меняет ни мир, ни seed. После смерти вручную управляемого учебного персонажа рекомендуется тот же автоцикл, если включён автостарт; новый мир ждёт решения AI. Обсудить перед реализацией.

## Очистка и ошибки

Имена миров генерирует сама среда, например ai_<instance>_<sequence>_<nonce>, без путей из сетевых запросов. Удалять только созданный конкретным менеджером мир с проверкой ownership marker и канонического расположения внутри выделенного save root, не следовать ссылкам/junction; использовать штатное удаление worldfactory после освобождения ссылок и очистки кэшей. При сбое удаления не затрагивать соседние/пользовательские миры, сообщить оператору. Keep worlds оставляет завершённые миры для расследования, но не загружает их в следующий эпизод. Небольшой журнал seed/исход/число шагов/игровое время остаётся без изображений; награды позже.

Пока не вводить автоматический лимит длительности эпизода: естественная смерть либо явный reset. Позднее настраиваемый max_steps/time_limit с truncated=true. Падение процесса и ошибка генерации не являются смертью. Перезапуск процесса по сбою — задача Instance Manager.

## Проверки после согласования

Новый мир без UI, фиксированный профиль, 2 одинаковых seed и 2 разных seed, корректный initial frame, смерть и повтор terminal/step/reset, отсутствие старого кадра/команд, новый episode_id, ручной режим и пауза, два экземпляра без пересечения каталогов, отсутствие удаления чужих сохранений, ошибка генерации без зависания и потери терминального результата. Нагрузочный тест многократных reset и потребления памяти. Полная SDL сборка по-прежнему не подтверждена; реальная работа игрового адаптера ещё не подтверждена.


## Реализация

- src/ai_bridge/episode_manager.h/.cpp: управление мирами на главном игровом потоке, отдельный save root, загрузка character.json, RNG seed перед созданием мира, штатные worldfactory::make_new_world / game::setup / avatar::create_ai_character / game::start_game, цикл ожидания reset после финализации. При ошибке стартовой локации штатный интерактивный retry отключён в managed mode. Random до 3 попыток, fixed одна; invalid profile не пытается менять seed. RNG reseed использует rng_get_engine().seed(seed), в том числе seed=0 (обычный CDDA CLI helper игнорирует 0).
- ai/config/character.json: scenario=evacuee, profession=unemployed (Survivor), имя Survivor, STR/DEX/INT/PER=8, возраст 25, рост 175, male=true. Профиль проверяется до создания персонажа, включая permitted professions и штатные ограничения сценария/профессии. Родные обязательные черты, default background, навыки и предметы сохранены, косметика/кровь и игровые вариации по RNG. Мир core dda, world defaults, WORLD_END=keep (реальная очистка только менеджером). Фиксация seed сама по себе не подтверждает полную детерминированность всех систем CDDA.
- main.cpp, game.cpp, newcharacter.cpp, avatar.h, do_turn.cpp, sdltiles.cpp: opt-in native создание, skip interactive deathcam/bury/death screen/world disposition только для owned worlds; штатная очистка общих кэшей, событий и мира. Для live reset из безопасной точки ввода/начала игрового тика используется отдельный reset_world_signal, обрабатываемый на внешней границе игрового цикла после выхода из вложенных UI. До очистки публикуется terminal transition, при активном действии reset даёт truncated=true, reason=reset. Если активной клавиши нет, observe возвращает terminal notification с step_id=0 и input_source=none; это НЕ переход для PPO. При реальной смерти terminated=true; reward пока 0. При ручном Ctrl+F10 физический мир остаётся прежним, новый logical episode ID; world_steps учитывает все выполненные AI-клавиши в физическом мире.
- bridge.h / transport.cpp: reset_request mailbox, один запрос на генерацию, кэш исходного наблюдения reset, предыдущий terminal step сохраняется для retry через один физический reset. request_id (строка до 64 символов) привязан к прежнему episode_id. Повтор возвращает in_progress/completed/error, конфликт ID или другая генерация отклоняются. Пакеты старых эпизодов не исполняются. Пока генерация идёт, ready=false; новый episode_id появляется только при первом захвате кадра. Ошибки в generation_error/status и ответе reset, фатальная ошибка конфигурации/хранилища останавливает цикл генерации, endpoint остаётся доступен, окно можно закрыть. Seed передаётся тренеру в info.seed.
- episode_storage.h: корень создаётся эксклюзивно в текущем savedir, например instances/15001/save/ai_session_<случайный nonce>/ai_episode_1. Обычные существующие миры не сканируются как часть этого процесса. Ownership marker .cdda_ai_owner, сверка canonical paths, отказ при любой ссылке/Windows reparse point в дереве, проверка worldfactory path перед delete_world. Нет автоматического удаления после сбоя процесса: остаются только его каталоги; не переиспользовать их в следующем запуске. Защита рассчитана на отсутствие параллельного злонамеренного изменения файлов другим локальным процессом; TOCTOU и Windows junction paths требуют проверки на целевой ОС.
- При keep worlds=false учебный мир удаляется только после подтверждения reset и штатной очистки. При keep=true сохраняются карты/миссии погибшего мира и при принудительном reset выполняется попытка штатного save живого персонажа; сохранение погибшего персонажа как загружаемого героя не обещается. Сохранённые сессии доступны в отдельном save root. В instances/<port>/episodes.jsonl записи start/end/generation_error: session, номер мира, seed, сценарий, профессия, версия, количество действий, игровое время и причина окончания; reward=0 до Reward System. Start записывается до симуляции.
- Launcher: автоэпизод и автостарт после смерти включены по умолчанию, сохранение миров и fixed seed выключены; профиль JSON можно выбрать. Автоматический режим применяется только при включённом AI control, режим ручного создания сохраняется.

## Запуск (после успешной CMake SDL-сборки)

```powershell
$env:CDDA_AI_TOKEN = (python -c "import secrets; print(secrets.token_hex(32))")
.\cataclysm-tiles.exe --ai-port 15001 --ai-control --ai-auto-episode --ai-character-profile ai/config/character.json --userdir instances/15001
```

Опционально --ai-episode-seed 12345, --ai-keep-worlds, --ai-no-restart. Если профиль не указан, используются те же встроенные значения. --ai-auto-episode требует --ai-control и --ai-port. --ai-frame-source ascii|human по-прежнему поддерживается.

## Протокол Python

```python
with BridgeClient(port=15001, token=token) as client:
    client.request("hello")
    info, rgb = client.wait_initial()
    result, rgb = client.step(info["episode_id"], 1, 14)
    # При terminated=True и auto_restart=True step() подтверждает
    # получение terminal перед возвратом результата. reset() ожидает
    # уже запущенный запрос; terminal и initial различаются.
    if result["terminated"] or result["truncated"]:
        initial, rgb = client.reset()
```

В wire API тренер отправляет {"command":"reset","token":"...","episode_id":old_id,"request_id":"unique-id"} и опрашивает его до completed. Сырой клиент должен явно подтвердить terminal через reset; встроенный BridgeClient.step делает это автоматически при соответствующем checkbox. При ручной смерти без step использовать observe и acknowledge_terminal/reset. Timeout reset не меняет request_id; повтор вызова reset() использует тот же pending ID. Explicit reset возможен и при живом персонаже. Не использовать новый начальный кадр для terminal transition. При первом подключении использовать wait_initial, не reset. Если автостарт выключен, новый мир создаётся только явным reset.

## Проверки

Локальные тесты сверены по точным Git blob SHA: bridge.h 199a708cba57a045fb43d3eba2cff603feedd6eb, input_controller.h f71676d7cf83839d070ea59370a5b69738c02dcb, episode_storage.h 52cab6935a6c5539abe87fb16532edcfa5a788eb, test_episode_manager.cpp d25fe2d477e96686f73ed47cbc729bdde4ece20c, test_episode_storage.cpp 71b541f5f79a919caeb5a1b9ccd2ee9fac796d58. Все четыре теста episode_manager, episode_storage, bridge_core и input_controller скомпилированы g++ C++17 -Wall -Wextra -Wpedantic -Werror -pthread -O2 и успешно выполнены. Два новых теста также успешно выполнены с ASan/UBSan. Проверены reset/duplicate/conflict, сохранение terminal и seed=0, live reset без фиктивной клавиши, отказ генерации, ручные сегменты, независимые каталоги, marker и symlink. Тесты не создают реальный мир CDDA.

Полная сборка SDL3/SDL3_ttf/ZeroMQ, сетевой обмен, настоящий fixed-seed сценарий и многократное создание/удаление реальных миров НЕ проверены: SDK отсутствуют, git checkout в окружении недоступен из-за DNS. Проверка Windows reparse points не выполнялась. Не считать интеграцию гарантированно рабочей до реальной сборки и запуска. Следующие этапы — Python FIFO/Gymnasium API, Instance Manager и Reward System.
