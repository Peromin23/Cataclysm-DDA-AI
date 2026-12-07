# Cataclysm-DDA-AI

Экспериментальная среда обучения нейросети с подкреплением на базе [Cataclysm: Dark Days Ahead](https://github.com/CleverRaven/Cataclysm-DDA).

**Статус:** реализовано ядро AI Bridge, локальный ZeroMQ-транспорт, Python-клиент, графический launcher и opt-in подключение к жизненному циклу SDL-игры. Добавлен независимый SDL offscreen backend Frame Capture и тест формата RGB24. Тест ядра C++ и тест упаковки пикселей пройдены; SDL fixture, полная сборка CDDA и сетевой тест ещё не проверены. Добавлен диагностический native ASCII рендер реальной локальной карты и лога сообщений (сборка игры не проверена); независимый холст 80×40 протестирован. Добавлен составной ASCII UI и передача текущего RGB-кадра через команду frame, независимо от готовности игровых шагов. В launcher выбирается ASCII (по умолчанию) или обычная графика. Кадры не фильтруются по полноте интерфейса и не записываются на диск автоматически. Сборка и передача из настоящей SDL-игры пока не проверены. Добавлен экспериментальный Input Controller: --ai-control разрешает step после ручной загрузки персонажа, 136 фиксированных клавиш, Ctrl+F10 (manual/AI), Ctrl+F11 (пауза), временная reward=0. Тесты ядра Input Controller и manifest прошли, включая санитайзеры; полная сборка и управление в SDL/ImGui пока не подтверждены. Добавлен экспериментальный Episode Manager: автоматическое создание Evacuee/Survivor, новые миры после подтверждения смерти, seed random/fixed, отдельные save roots, JSONL статистика и idempotent reset. Тесты reset/storage и регрессии Bridge/Input Controller прошли; полная игровая интеграция не проверена. Каждый алгоритм обсуждается перед программированием.

## Концепция

Агент учится играть через обычный игровой интерфейс: получает 10 последних RGB-кадров и выбирает одну клавишу. Игра выполняет ввод внутренними средствами, обновляет состояние и возвращает новый кадр и награду. Внутренние характеристики персонажа доступны системе оценки и диагностике тренера, но не подаются в модель.

Предусмотрены два независимых представления одного игрового состояния:

| Человек | Нейросеть |
| --- | --- |
| Красивое окно CDDA с тайлами | ASCII-интерфейс в виде RGB-пикселей |
| Собственное разрешение и масштаб | 640×480 по умолчанию |
| Обычное ручное управление | Одна виртуальная клавиша на шаг |

Поддерживаются проектом: ручной перехват управления и пауза, изоляция от ОС, несколько независимых игровых процессов, автоматическое создание дефолтного персонажа и нового мира после смерти, настраиваемая награда с расшифровкой по компонентам. Часть возможностей реализована экспериментально; Reward System, векторизация и проверка безопасности/полной игры остаются открытыми.

Целевая модель — CNN + GRU + Actor-Critic, собственный PPO на PyTorch. Для обмена реализуется локальный API (ZeroMQ/TCP); Python хранит историю кадров и управляет экземплярами. Начальная конфигурация: Windows 11, RTX 4060 Ti 8 GB, RAM 32 GB, четыре игровых экземпляра (проверяется замерами).

## Документация проекта

| Документ | Содержание |
| --- | --- |
| [ARCHITECTURE.md](ai/docs/ARCHITECTURE.md) | Архитектура, независимая отрисовка, изоляция, режимы, жизненный цикл и структура каталогов |
| [BRIDGE.md](ai/docs/BRIDGE.md) | Алгоритм моста, текущая реализация, сборка, запуск и проверка |
| [FRAME_CAPTURE.md](ai/docs/FRAME_CAPTURE.md) | Независимый offscreen backend, формат RGB, нативная ASCII-интеграция и тесты |
| [INPUT_CONTROLLER.md](ai/docs/INPUT_CONTROLLER.md) | Каталог клавиш, игровой ввод, ручное управление, пауза, ограничения |
| [EPISODE_MANAGER.md](ai/docs/EPISODE_MANAGER.md) | Автоматическое создание мира и персонажа, reset, seed, очистка и журнал |
| [API.md](ai/docs/API.md) | Проект протокола и Python API, формат кадров, команды и клавиши |
| [REWARDS.md](ai/docs/REWARDS.md) | Прототип системы наград, события, расшифровка и тесты |
| [TRAINING.md](ai/docs/TRAINING.md) | Контракт модели, PPO, оборудование и оптимизация памяти |
| [ROADMAP.md](ai/docs/ROADMAP.md) | Этапы, порядок согласования и критерии приёмки |

Разработка ведётся в ветке `feature/ai-environment`. Обычный режим CDDA сохраняется. Следующий этап — Python FIFO/Gymnasium-адаптер, Instance Manager, Reward System и проверка сборки/транспорта. Автоматический режим включается через launcher или --ai-port 15001 --ai-control --ai-auto-episode; профиль ai/config/character.json. Для теста управления включить соответствующий checkbox в launcher либо --ai-control. Для получения текущих пикселей после hello использовать BridgeClient.frame(); оба источника имеют формат RGB24 640×480. Опциональный диагностический флаг --ai-dump-map описан в FRAME_CAPTURE.md. Числовые значения, помеченные в спецификациях как предложения, не являются окончательными.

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
