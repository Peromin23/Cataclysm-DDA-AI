# Cataclysm-DDA-AI

<img src="ai/docs/media/logo.svg" alt="CDDA AI logo" width="84" align="right" />

**Учимся выживать в постапокалипсисе с помощью визуального агента.**

[English](README.md) · [Документация](ai/docs/README.md) · [Релизы](https://github.com/Peromin23/Cataclysm-DDA-AI/releases) · [История изменений](CHANGELOG.md)

[![Tests](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/workflows/cdda-ai-tests.yml/badge.svg?branch=feature%2Fai-environment)](https://github.com/Peromin23/Cataclysm-DDA-AI/actions/workflows/cdda-ai-tests.yml) [![Experimental releases](https://img.shields.io/badge/releases-experimental-orange)](https://github.com/Peromin23/Cataclysm-DDA-AI/releases) [![Python license](https://img.shields.io/badge/Python-AGPL--3.0--only-blue)](ai/LICENSE)

Независимый экспериментальный форк [Cataclysm: Dark Days Ahead](https://github.com/CleverRaven/Cataclysm-DDA): среда обучения с подкреплением и интегрированная AI Studio. CNN + Stateful GRU Actor-Critic выбирает клавиши на основе RGB-кадра и предыдущего подтверждённого действия. Скрытое состояние игры используется для награды и диагностики, но не подаётся в модель. Обычная игра сохранена.

![Архитектура](ai/docs/media/architecture.svg)

## Быстрый запуск (Windows)

1. Откройте [Releases](https://github.com/Peromin23/Cataclysm-DDA-AI/releases), выберите последний экспериментальный выпуск с успешным отчётом квалификации, если он имеется.
2. Скачайте `CDDA-AI-Setup.exe`, выберите каталог и CPU либо совместимый NVIDIA CUDA backend.
3. Установите комплект, откройте Studio, запустите игры и агента. Начните с random.

Python, Git и самостоятельная сборка не нужны. Драйвер NVIDIA устанавливается отдельно. EXE не подписан: проверяйте источник. Сохраняйте каталог `data/` и резервные копии checkpoint перед обновлением. [Установка и восстановление](ai/docs/INSTALLATION.md). Проверка чистой установки ранее опубликованной v0.2.2 не завершена успешно.

## Возможности

- Независимые параллельные миры, локальный ZeroMQ, ASCII и human RGB 640×480.
- Рекуррентный PPO, checkpoint/resume, оценка и опциональный обучаемый банк памяти.
- Ручная игра через Studio, запись демонстраций, offline BC и дополнительный expert loss.
- Очередь экспериментов, ресурсы, история сессий, просмотр событий и benchmark.

## Результаты и ограничения

Рекуррентный агент v0.2.2 прошёл 4096 CPU-переходов и четыре обновления PPO. В сравнительном CPU-тесте на 160 переходах с одинаковым бинарником игры скорость выросла с 3,838 до 5,319 перехода/с (+38,6%). Тесты восстановления после сбоев требуют исправлений. Это инженерные измерения; полноценное выживание агента пока не доказано. Производительность CUDA, длительное обучение и интерактивная проверка Windows остаются открытыми.

[Статус проверки](ai/docs/STATUS.md) · [Данные benchmark](ai/research/results/2026-12-09-v022-cpu-comparison.json) · [Методика](ai/docs/BENCHMARK.md)

## Документация

[Установка](ai/docs/INSTALLATION.md) · [Studio](ai/docs/AGENT_GUI.md) · [Первое обучение](ai/docs/USER_GUIDE.md) · [Демонстрации](ai/docs/HUMAN_TRAINING.md) · [Архитектура](ai/docs/ARCHITECTURE.md) · [API](ai/docs/API.md) · [План](ai/docs/ROADMAP_CURRENT.md) · [Все документы](ai/docs/README.md)

Разработка ведётся в `feature/ai-environment`, `master` сохраняет upstream. См. [правила участия](CONTRIBUTING.md) и [безопасность](SECURITY.md).

## Лицензии

Игра, встроенный C++ мост и производные материалы игры: [CC BY-SA 3.0](LICENSE.txt) с оригинальными и сторонними уведомлениями. Самостоятельный Python-код и установщик: [AGPL-3.0-only](ai/LICENSE), [авторство](ai/NOTICE.md). Публикуемые проектом веса: [AGPL-3.0-only в применимых пределах](ai/WEIGHTS-LICENSE.md). Коммерческое использование разрешено на соответствующих условиях. Проект не является официальным продуктом команды CleverRaven.
