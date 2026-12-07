# Контракт среды и API (v0, проект)

Статус: целевой API; низкоуровневый transport v0 реализован частично, см. BRIDGE.md (раздел «Реализация первого слоя»).

## Транспорт

Предлагается ZeroMQ multipart поверх TCP loopback, отдельный endpoint на процесс; управляющая часть JSON UTF-8, кадр отдельной бинарной частью (не Base64). Shared memory как последующая оптимизация без изменения Python API. Тип сокета, тайм-ауты и аутентификация оператора ещё не утверждены.

Один запрос step в полёте на экземпляр. Уникальные instance_id, episode_id и монотонный step_id позволяют проверить связь запроса и ответа, исключить устаревшие/дублированные действия. Два одинаковых action_id с разными step_id — два самостоятельных нажатия. Повторная доставка того же episode_id/step_id/action_id возвращает in_progress или кэшированный последний completed, не выдавая второй клавиши; конфликт action_id для того же step_id отклоняется. Ошибки транспорта не считаются смертью персонажа.

Предлагаемые команды: hello (версия, формат кадров, action manifest/hash), reset (seed/profile), step (action_id), observe (без продвижения мира или добавления дубликата в FIFO), status, set_mode, pause, resume, close. Служебные команды доступны доверенному менеджеру/человеку, модель получает только возможность выбрать action_id.

Пример step:
```json
{"command":"step","episode_id":15,"step_id":1240,"action_id":42}
```

Пример ответа (числа иллюстративные, не утверждённые коэффициенты):
```json
{
  "instance_id":"001",
  "episode_id":15,
  "step_id":1240,
  "reward":0.015,
  "terminated":false,
  "truncated":false,
  "frame_width":640,
  "frame_height":480,
  "frame_format":"RGB24",
  "info":{
    "game_elapsed_seconds":1,
    "input_source":"ai",
    "reward_breakdown":{"state":0.01,"change":0.005,"event":0.0,"survival":0.0},
    "reward_events":[]
  }
}
```

Следующая часть — 921600 байт RGB uint8, HWC, плотно упакованные строки сверху вниз, без alpha. Источник выбирается при запуске (ASCII по умолчанию или обычная графика); оба используют одинаковый формат RGB24 640×480. Порядок и формат фиксируются в hello. Расшифровка должна суммироваться в reward с учётом округления; подробности остаются в info тренера, а не наблюдении модели.

## Python API

Gymnasium-подобный интерфейс, без обязательной зависимости модели от Gymnasium:
```python
env = CDDAEnv(port=15001)
observation, info = env.reset(seed=123)
observation, reward, terminated, truncated, info = env.step(action_id)
```

Observation: numpy uint8, CHW, shape (10, 3, 480, 640), chronological oldest→newest. Менеджер преобразует HWC в CHW. При reset FIFO заполняется первым кадром 10 раз (предлагаемое решение); каждый новый завершённый step сдвигает историю на один кадр. Не смешивать миры, эпизоды и ручные действия. Векторный API выдаёт (B, 10, 3, 480, 640) для B экземпляров. Agent сам нормализует uint8 до [0,1] в float.

terminated — естественное завершение (смерть, в будущем цель учебного сценария). truncated — внешнее завершение/лимит/перехват, если применимо. Перед reset предоставить terminal observation и причину завершения; не подменять последний кадр начальным кадром нового мира. При сбое, когда последнего наблюдения нет, сообщать ошибку и не выдумывать переход для PPO. Автосброс менеджера возможен после получения терминального результата.

## Действия

Фиксированный дискретный список actions.json: почти вся игровая клавиатура, в т.ч. a..z/A..Z отдельно, цифры, знаки, стрелки, Enter/Escape/Tab/Space, функциональные и numpad-клавиши, поддерживаемые игровые модифицированные клавиши как отдельные элементы при необходимости. Одна клавиша/одно логическое событие, никаких удержаний, цепочек, макросов и системных комбинаций. NOOP не нужен; штатная клавиша ожидания остаётся доступной.

Точное число N и список индекс→событие определяются из keybindings и обработчиков текущей версии; 20 и 128 из обсуждений — примеры, не утверждённые размеры. Порядок стабилен для версии, изменения несовместимости требуют новой версии/хэша и проверки checkpoint. Не переставлять существующие ID. Контекст понимает модель визуально; фильтр безопасности не должен раскрывать скрытые игровые данные через вход сети. Политика отклонённых действий, неизвестных UI-контекстов и тайм-аутов будет согласована отдельно.


## Текущая версия wire v0

В каждом JSON запросе обязательно поле token, выдаваемое launcher (CDDA_AI_TOKEN). Первый запрос hello. Пример команды содержит поля command, token, episode_id, step_id, action_id; первый шаг = 1, наблюдение reset = 0. instance_id в ответе — строка порта. Ответы accepted/in_progress не содержат кадра; повторять точно тот же step до completed. Completed и observe содержат JSON status=completed и RGB24. Реализованы status, heartbeat, observe, step, pause/resume, set_mode(manual), disconnect на уровне моста. Экспериментальный игровой ввод и action manifest/hash реализованы; managed reset реализован; reward_events пока не готовы; Python FIFO и опциональный Gymnasium-адаптер реализованы (см. PYTHON_ENVIRONMENT.md). При ready=false реальные шаги запрещены. Низкоуровневый Python клиент: ai/environment/protocol.py. Синхронный step скрывает polling.

## Визуальный профиль

Completed/observe могут содержать capture_profile_id. При установленном нативном ASCII provider это cdda-ascii-rgb640x480-v1 (версия меняется при несовместимых визуальных изменениях). Пустой ID допустим для отдельного тестового harness, не для обучения на настоящей игре. См. FRAME_CAPTURE.md. При --ai-control готовность определяется первым реально захваченным кадром и началом сегмента, полнота UI не является условием.


## Получение текущего кадра (реализовано в коде)

Команда frame после авторизованного hello возвращает JSON {"status":"ok","frame_width":640,"frame_height":480,"frame_format":"RGB24"} (также обычный instance_id транспорта) и отдельную бинарную часть 921600 байт. До первого успешно полученного буфера — обычный ответ not_ready без пикселей. Нет классификации качества, списка ограничений, training_ready или partial_observation. Неполные изображения передаются в том же формате.

```python
with BridgeClient(port=15001, token=token) as client:
    client.request("hello")
    pixels = client.frame()  # bytes либо None до первого кадра
```

Получение кадра не является RL-переходом. В режиме ручного управления кадры обновляются на запросах игрового ввода; повторный frame может вернуть тот же последний кадр. Он доступен даже при ready=false. Observe и step сохраняют прежнюю семантику кэша завершённых шагов; экспериментальное реальное управление подключено, награда пока 0. Использовать текущий клиент агента, не второй управляющий сеанс на тот же порт. Просмотр принятого изображения — задача агента. Автоматического сохранения BMP/PNG/метаданных нет.

--ai-frame-source ascii (по умолчанию) или human. В human читается внутренний составной SDL display_buffer (как в штатном screenshot), масштабируется до 640×480; рабочий стол не захватывается. При смене режима требуется перезапуск процесса. Для обучения не смешивать источники в одной истории. Сборка SDL и сетевой тест пока не выполнены.


## Экспериментальное управление

Включить --ai-control или checkbox launcher; вручную загрузить персонажа. Hello/status сообщают ready, episode_id, next_step_id, action_count=136 после начала сегмента, action_manifest_version=1, action_manifest_hash=fnv1a32:6f2d43bb. ai/config/actions.json — canonical manifest. Первое observation через observe имеет step_id=0. Далее BridgeClient.step(episode_id, step_id, action_id) возвращает существующий JSON и RGB bytes, reward пока 0, game_elapsed_seconds берётся из игрового времени. Повтор того же action_id с новым step_id допустим. Ctrl+F10 переключает управление (возврат — новый segment/episode_id), Ctrl+F11 — pause/resume. Не смешивать ручные действия с on-policy rollout. После смерти terminal result доступен до следующего ручного запуска мира; в managed режиме доступен автоматический reset, см. ниже. SDL/ImGui/ZeroMQ интеграция не проверена на собранной игре, см. INPUT_CONTROLLER.md.


## Управляемые эпизоды

Включить --ai-auto-episode вместе с --ai-control и --ai-port. Начальный кадр: BridgeClient.wait_initial() после hello; в info.seed действительный seed мира. После step с terminated=true при auto_restart=true клиент отправляет подтверждение reset и возвращает оригинальный terminal результат. BridgeClient.reset() ожидает уже начатую генерацию либо инициирует новый reset; возвращает новый episode_id, step_id=0 и новый кадр. Если auto_restart=false, trainer явно вызывает reset после terminal. При reset живого мира активный переход помечается truncated=true; между шагами observe возвращает terminal notice (step_id=0/input_source=none, не переход). Сырой ZeroMQ клиент отправляет reset с прежним episode_id и уникальной строкой request_id, повторяет тот же запрос при accepted/in_progress, получает completed и RGB либо error. Повторный ID не создаёт лишний мир. Старая terminal команда может получить кэш после первого reset, но не исполняется повторно. Награда пока 0, автоматическое создание/SDL/ZeroMQ не проверены запуском игры. Подробности EPISODE_MANAGER.md.

## Реализованный Python API

См. [PYTHON_ENVIRONMENT.md](PYTHON_ENVIRONMENT.md): CDDAEnv, FrameBuffer, VectorCDDAEnv, опциональный GymCDDAEnv, GUI приёма кадров и регрессионные тесты. Первый reset присоединяется к начальному наблюдению, следующие reset создают новые managed worlds. Seed задаётся CLI (wire v0 не принимает seed в reset). Векторный API без autoreset, reset_at для отдельных экземпляров. Форма FIFO (10,3,480,640), независимый uint8 snapshot. Reward System и Instance Manager реализованы в коде; реальные SDL испытания остаются открытыми.

Reward v1: info.reward_version, info.needs, info.reward_details, info.reward_events, info.omitted_reward_events. reward_breakdown — суммы state/change/event/survival. См. [REWARDS.md](REWARDS.md). Диагностика не передаётся в Actor/Critic.

### Optional window control (desktop, fixed-layout managed AI)

Authenticated operator commands `show_window` and `hide_window` use the
existing connection. The response is the status snapshot, with
`window_control` (supported), `window_visible` (last confirmed shown state),
`window_pending` and `window_error`. An accepted command may still be pending;
poll status until the game thread confirms it. Concurrent requests return
busy. Hidden games cannot enter manual mode through the operator command;
show the window first. Neither command consumes an action or produces a
transition. No change to wire protocol version, manifest or frame shape.
See [OFFSCREEN.md](OFFSCREEN.md).
