# Reward System v2 (active since 2026-12-09)

The game thread computes reward, diagnostics and needs. The policy and critic
still receive images only. The previous worst-need cap was explicitly rejected.
Each need contributes independently, with stronger penalties below 50.

State per hour: sum over needs of weight * (p-50)/50, multiplied by the
corresponding negative multiplier only when p < 50. Default weights:
health .35, hydration .30, nutrition .20, alertness .15.
Negative multipliers: 5, 7, 10, 14. Ideal state +1/hour. With every other
need at 100 and one at 0, state rates are respectively -1.10, -1.40, -1.20,
-1.25/hour. No max/min cap of the sum. All curves and weights are in
ai/config/rewards.json. Health is 50% aggregate main-body HP ratio and
50% weakest vital part ratio. Hydration uses actual thirst, nutrition uses
stored/healthy kcal, alertness uses sleepiness. Values clamp to curve endpoints.

State is integrated trapezoidally over game calendar seconds at turn and
input boundaries. Change is a signed delta of normalized hydration (.02),
nutrition (.02), alertness (.01) per percentage point. No health change
bonus (HP is handled by events). Zero game time yields no state/survival.
Change telescopes without discounting; PPO gamma can still incentivize cycles.
This is experimental, not a proof of absence of reward hacking.

Event: actual HP mutations through Character set/mod_part_hp_cur (-.5 per
lost HP, +.1 per gained HP), first new integer practical level +2, first
new theoretical level +1, death -100 once, blocked administrative action
-.1 once per key. Skill peaks initialized at segment start, sampled each
turn and at input boundaries plus practice hook. Existing levels and
regaining old levels do not pay. Ordinary navigation is not penalized until the consecutive idle grace is exceeded (100 steps; -.001 per subsequent zero-game-time step). Confirmed process crashes are handled by Python with a separate configurable -100 terminal penalty.
HP changes bypassing the hooked setters and a skill gain/loss entirely
between samples outside the practice hook may not be observed; audit in
real-game integration is required.

Survival: +.5 per game hour, +5 per complete 86400 seconds of AI segment
life, not calendar midnight. Human takeover starts a fresh logical AI
segment on return. World totals aggregate completed AI actions across
segments; no reward is accrued during manual play or initial generation.
No synthetic RL transition for a reset/death without an active action.
Truncation never adds death cost; cached step replies do not re-award.

Configuration loaded at AI-control startup from CDDA_AI_REWARDS path,
set by launcher and InstanceManager; direct CLI without variable uses
compiled defaults. Restart the process to change coefficients; update
version when changing experimental settings. Invalid configuration aborts
AI startup. Manager config reward_config selects file. No hot reload.
Healing coefficient may not exceed magnitude of damage penalty.

Wire info adds reward_version, needs, reward_details (per need and event),
reward_events (type, quantity, game calendar timestamp, reward), and
omitted_reward_events. Event log capped at 256 per step; omitted events
still contribute to exact aggregate reward. reward_breakdown contains
state/change/event/survival only, summing to reward. Managed-world journal
records total and category/detail sums at end. Process crash may lose
unflushed world-end statistics.

Standalone test:
```sh
g++ -std=c++17 -Wall -Wextra -pedantic ai/tests/test_reward_system.cpp -o reward_test
./reward_test
```

As of 2026-12-09 the full CPU training smoke passed; detailed long-action performance, direct HP mutation paths,
skill/reading behavior, config loading with real build and end-to-end wire
tests require integration verification. Reward-v2 weights are approved experimental values,
not empirically tuned. No additional reward for killing, exploration or
inventory collection.

Historical verification (2026-12-07): standalone reward core regression executable passed using g++
with C++17, -Wall -Wextra -Werror -pedantic. Local source and test Git
blob hashes matched the committed files (864b52c68bfaaca3f8ac54ec502d5c473697b59c,
2f8f0b6cb4d8694dc3a1f6c6aa58bdb9d0d3e3d1). The full repository could not
be cloned in the execution environment (DNS blocked); the real game hooks,
config parser, SDL build and transport integration were not compiled or run.
State penalties remain independent from Survival and Event. A single zero need now makes the continuous reward negative even with the hourly survival and daily bonus, assuming all other needs are 100 and no other events.

## Переход на reward-v2 (2026-12-09, согласовано владельцем)

Сохранить независимые аддитивные вклады, кривые нормализации, weights [.35,.30,.20,.15], change [0,.02,.02,.01], state_hour=1. Без ограничения суммы по худшей потребности. Утверждённые коэффициенты; сравнение с исторической v1:

| Параметр | v1 (прежняя) | v2 (действует) |
|---|---:|---:|
| negative health | 3 | 5 |
| negative hydration | 3.5 | 7 |
| negative nutrition | 5 | 10 |
| negative alertness | 7 | 14 |
| survival_hour | .5 | .5 |
| day_bonus | 25 | 5 |
| practical | 10 | 2 |
| theoretical | 5 | 1 |
| damage / healing | -.5 / .1 | -.5 / .1 |
| death / crash | -100 / -100 | -100 / -100 |
| blocked | -.1 | -.1 |
| idle_grace_steps / idle_penalty | 100 / -.001 | 100 / -.001 |

Расчёт при постоянных потребностях (остальные 100), без изменения потребностей, урона, навыков и смерти:

| Состояние | v1 / час | v2 / час | v1 / 24 ч | v2 / 24 ч |
|---|---:|---:|---:|---:|
| Все 100 | 1.5 | 1.5 | 61 | 41 |
| Health 0 | .10 | -.60 | 27.4 | -9.4 |
| Hydration 0 | .15 | -.90 | 28.6 | -16.6 |
| Nutrition 0 | .30 | -.70 | 32.2 | -11.8 |
| Alertness 0 | .30 | -.75 | 32.2 | -13 |

Суточные расчёты включают бонус за полные сутки, это математические иллюстрации, не физически возможная траектория при нулевом HP. В v1 критическая потребность не перекрывает награду за жизнь; v2 делает длительное пребывание при нулевой оценке отрицательным с учётом суточного бонуса. Уменьшение skill bonus ограничивает стимул к прокачке в ущерб выживанию. Не гарантируется отсутствие reward hacking: дискретные бонусы, циклы change при gamma < 1 и рискованное поведение требуют анализа. Сравнить reward breakdown, время жизни, потребности и частоту смерти по нескольким seed; не менять коэффициенты автоматически. Смена reward version требует нового эксперимента (можно инициализировать веса, не resume несовместимого checkpoint). ai/config/rewards.json и встроенные C++ defaults обновлены. Конфигурация применяется при следующем запуске. Для ранее собранного EXE передавать JSON через InstanceManager; встроенные defaults обновятся после пересборки.

Решение владельца: сохранять crash penalty -100 как защиту от действий, провоцирующих падение игры, включая слишком долгое блуждание по меню. Подтверждённый crash при действии — синтетический terminal без bootstrap; неизвестные ошибки связи не штрафуются выдуманным переходом. В перспективе различать игровые и инфраструктурные причины, когда доступна надёжная диагностика; пока не менять поведение. Штраф за 100+ действий без игрового времени сохраняется. Безопасное укрытие, сон и выживание допустимы; бонусы за исследование не утверждены.

### Профиль «Меньше меню»

Это дополнительный вариант для PPO при длительных сериях без хода игрового времени. Кнопка в Studio заполняет восемь полей. Конфигурация меняется после сохранения и применяется при следующем запуске игр. Ранее сохранённые профили остаются совместимыми.

| Параметр | Значение |
|---|---:|
| idle_grace_steps | 1 |
| idle_penalty | −0.03 |
| idle_limit | −0.05 |
| useful_bonus | 3 |
| damage / healing | −0.15 / +0.03 |
| death / crash | −50 / −50 |

После первого бесплатного действия шаги 2–71 стоят по 0.03, шаги 72–271 по 0.04, затем по 0.05. В серии из 49 таких действий и одного обычного хода доля действий без времени равна 98%, а сумма штрафов за простой равна −1.44. В десяти повторах последовательности из двух действий без времени, хода, одного действия без времени и хода эта доля равна 60%, а штраф равен −0.30 за те же 50 действий. Остальные составляющие награды здесь исключены. Действия без времени включают и полезную навигацию. Десять последовательных нажатий стоят 0.27 балла, полная премия за успешное полезное действие составляет 3.

Для проверки рекомендуются γ = 0.9995 и «Секунд на дисконт» = 0. Эти параметры PPO задаются отдельно. При таких условиях перенос единственного штрафа −50 на 49 шагов вперёд уменьшает его текущую стоимость примерно на 1.21. Приведённая стоимость штрафа за 49 нажатий составляет примерно 1.42. Этот частный расчёт проверяет стимул откладывать неизбежную смерть. В реальной игре влияют ещё урон, потребности и другие события. При γ = 0.99 результат примера меняется в пользу задержки.

Сравнивайте несколько запусков с одинаковыми начальными весами и наборами миров. Следите за долей действий без времени, временем жизни, смертями и успешными действиями по отдельным навыкам. Частые пропуски ходов или быстрая гибель тоже снижают долю действий без времени.

### Дополнительные поля профиля обучения

При отсутствии полей сохраняется прежний расчёт. Параметр idle_limit со значением 0 оставляет постоянный idle_penalty. Отрицательный предел включает ступени после idle_grace_steps. Первые 70 действий сверх порога получают idle_penalty, следующие 200 получают среднее арифметическое двух коэффициентов. Затем применяется idle_limit. Продвижение времени сбрасывает счётчик.

Поле useful_bonus от 0 до 10 задаёт максимальную премию за каждое из четырёх действий. Интервал между выплатами по каждому навыку составляет не менее игрового часа. События gameplay.useful_* доступны и при нулевом бонусе. Питьё учитывает фактически поступившую воду при жажде от 80 с поправкой на воду в желудке. Полная премия соответствует 250 мл. Еда учитывает поступившие килокалории при голоде от 40 или запасах ниже 95% и отсутствии полноценного приёма пищи в желудке. Полная премия соответствует 200 ккал. Испорченные продукты и предсказанная рвота исключаются. Медицина требует впервые наложить повязку на повреждённую часть собственного тела без действующей повязки. Для сна требуется наблюдение состояния сна и рост бодрости за действие минимум на 5 процентных пунктов, полная премия соответствует 20 пунктам. Для зачёта задания и повтора требуется минимум 20% полной порции или эквивалентный прогресс. Ни один бонус не подменяет выбранную агентом клавишу.
