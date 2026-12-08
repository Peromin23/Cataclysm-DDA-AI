# Варианты нейросети и оптимизации inference

Статус: предложения для будущих экспериментов, не утверждённые изменения. Базовая модель остаётся в [cdda_agent.py](../cdda_agent.py). Обучение и архитектуру пока не меняем. Все варианты получают только изображение; идентификаторы эпизодов используются обвязкой, а не как признаки модели.

## База A0

Одна CNN + GRU + Actor-Critic с общими весами для всех экземпляров. Наблюдение B×10×3×480×640, uint8 на CPU, float32 [0,1] на устройстве. После CNN получается B×10×256, после GRU — B×256, затем B×136 logits и B×1 value. Число действий определяется manifest.

| Компонент | Параметры |
|---|---:|
| CNN (3 свёртки и проекция) | 619328 |
| GRU 256→256, 1 слой | 394752 |
| Actor 256→136 | 34952 |
| Critic 256→1 | 257 |
| Всего | 1049289 |

FP32 веса: 4.00 МиБ, независимо от количества игр. Для одного кадра первая свёртка даёт 32×240×320 (9.375 МиБ FP32); после MaxPool — 32×120×160. Десять кадров на игру: 93.75 МиБ для выхода первой свёртки, вход 35.15625 МиБ. CNN (включая Linear) выполняет около 0.89263 GMAC на кадр, 8.9263 GMAC на окно. Это размеры отдельных тензоров и количество MAC, не замер пика VRAM/скорости; CUDA context, allocator, cuDNN workspace и рендереры требуют дополнительную память.

## P1. Разделить вычисление признаков и принятие решений (приоритет 1)

Сохраняются имена модулей, веса и интерфейс forward. Возможная замена методов CDDAAgent:

```python
def encode_frames(self, frames):
    return self.cnn(frames)

def predict_from_features(self, features):
    return self.actor_critic(self.temporal(features))

def forward(self, x):
    b, t, c, h, w = x.shape
    z = self.encode_frames(x.reshape(b*t, c, h, w))
    return self.predict_from_features(z.reshape(b, t, -1))
```

Во время inference хранить отдельное окно CNN-признаков на каждый слот. При начальном FIFO из десяти одинаковых кадров достаточно кодировать один кадр и повторить его признаки. При последовательном переходе кодировать только новый кадр; GRU всё ещё получает десять признаков с нулевым начальным состоянием.

```python
# Концептуальный фрагмент для последовательного окна; выполняется внутри
# torch.inference_mode() с model.eval(). Здесь x — uint8 Tensor на CPU.
x = new_frames.to(device=device, dtype=torch.float32).div_(255)
new_features = model.encode_frames(x)          # [B, 256]
feature_fifo = torch.cat(
    (feature_fifo[:, 1:, :], new_features[:, None, :]), dim=1
)
logits, value = model.predict_from_features(feature_fifo)
```

Реальный кэш ключуется по (instance_id, generation_id, episode_id, capture_profile_id, step_id, model_revision, precision, device). Допустимо сдвигать окно только при следующем принятом наблюдении того же сегмента; повторное наблюдение не сдвигает окно. Пропущенный шаг, новый эпизод/процесс, изменённый capture profile, параметры CNN/веса, режим precision/device — пересоздать из текущего реального FIFO. Не обновлять кэш до подтверждённого перехода. Частичный сбой обновляет только успешные слоты. Не подавать игровые метаданные самой нейросети. Кэш при FP32 занимает 10 КиБ на слот. Потенциальное сокращение CNN MAC в 10 раз на последовательных шагах, не гарантированное ускорение всего приложения в 10 раз.

При обучении end-to-end сохранять пиксели/индексы кадров и пересчитывать признаки с градиентами. Inference-кэш не использовать вместо графа обучения. Обновление CNN инвалидирует старые признаки. Для проверки эквивалентности сравнить logits/value обычного и кэшированного forward через torch.testing.assert_close; учитывать различия численных ядер при изменении батча. Сравнить reset, частичный сбой, повтор и пропуск шагов.

## P2. Precision и микробатчи (приоритет 2)

Настройки будущего GUI: precision FP32/AMP-FP16 (BF16 отдельно при поддержке), ограничение числа одновременно обрабатываемых кадров. Веса остаются FP32; выходы и Categorical считаются в FP32.

```python
with torch.inference_mode():
    x = torch.from_numpy(pixels).to(device, dtype=torch.float32).div_(255)
    with torch.autocast(device_type="cuda", dtype=torch.float16,
                        enabled=device.type == "cuda" and use_amp):
        logits, value = model(x)
    logits, value = logits.float(), value.float()
```

Для ограничения пика памяти делить CNN по кадрам, сохраняя порядок:

```python
# normalized_frames: [B*T, C, H, W]; при необходимости переносить
# каждый chunk с CPU отдельно, чтобы не хранить все FP32 входы на GPU.
z = torch.cat([model.encode_frames(chunk)
               for chunk in normalized_frames.split(max_frames)], dim=0)
logits, value = model.predict_from_features(z.reshape(B, T, -1))
```

В inference не накапливать граф. При обучении microbatch/gradient accumulation требуют отдельной реализации loss и корректной нормировки. Для сравнения: прогрев, torch.cuda.synchronize(), reset_peak_memory_stats(), max_memory_allocated(), max_memory_reserved(), global device VRAM, wall-clock inference/steps/s. Отдельно измерять CPU/GPU, 1/2/4/8 игр, фиксированные seed, identical observations, FP32 baseline; проверять finite outputs. Не обещать точный выигрыш до измерений.

## A1. Более детальная пространственная сетка

AdaptiveAvgPool2d 4×4 оставляет только 16 пространственных ячеек. Для ASCII, мелкого текста, HUD и меню проверить 6×8, 8×8. Начальные свёртки сохраняются. Передать adaptive_pool_size в конструктор CNNEncoder из CDDAAgent/factory, не менять базовый checkpoint.

```python
self.cnn = CNNEncoder(adaptive_pool_size=(6, 8), feature_size=256)
# внутри CNNEncoder автоматически создаётся Linear(128*6*8, 256)
```

| Pooling | Параметры всей модели |
|---|---:|
| 4×4 | 1049289 |
| 6×8 | 2097865 |
| 8×8 | 2622153 |

Сравнивать способность различать символы, текстовые меню, локальное положение объектов и итоговое обучение; размер исходной карты признаков 30×40. Увеличение сетки не восстанавливает детали, потерянные в ранних stride/pooling. Новый размер требует несовместимой проекции, обучения/явной миграции весов.

## A2. Независимые MLP-головы Actor/Critic

```python
self.actor = nn.Sequential(
    nn.Linear(input_size, 256), nn.ReLU(), nn.Linear(256, num_actions))
self.critic = nn.Sequential(
    nn.Linear(input_size, 256), nn.ReLU(), nn.Linear(256, 1))
nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
nn.init.zeros_(self.actor[-1].bias)
nn.init.zeros_(self.critic[-1].bias)
```

+131584 параметра к A0 при input_size=256. Инициализация выходов — гипотеза для PPO; не изменять существующие веса. Раздельные головы позволяют специализировать представления, но CNN/GRU остаются общими. Проверить качество и стабильность обучения на одинаковых seed. Новый state_dict несовместим с исходными именами выходных Linear.

## A3. Stateful GRU (отдельный эксперимент)

Вместо обработки перекрывающихся 10-кадровых окон с нулевым состоянием каждый раз можно передавать в GRU один новый вектор и переносить hidden:

```python
def step(self, features, hidden=None):
    output, hidden = self.gru(features.unsqueeze(1), hidden)
    return output[:, -1, :], hidden
```

Hidden [layers,B,256], 1 КиБ на слот для FP32 и одного слоя. Каждый кадр подаётся ровно один раз; начальный кадр обрабатывается один раз, не 10 дубликатов. Нельзя повторно подавать всё перекрывающееся окно с сохранённым hidden: это меняет временную последовательность. Обнулять состояние только соответствующего слота при новом логическом эпизоде/перезапуске; при truncation сначала вычислять bootstrap из terminal observation и корректного hidden, затем сброс. Сбой/пропуск наблюдения требует явного восстановления последовательности, не придумывать переходы.

Потребуется recurrent PPO (сегменты последовательностей, mask, сохранение начальных hidden, truncated BPTT, корректный bootstrap). Не включать в базовый вариант только ради ускорения. Проверить длительность полезной памяти и качество на одинаковых seed.

## A4/A5. Более сложные энкодеры (после базовых экспериментов)

Residual CNN: residual block с двумя Conv2d/нормализацией/активацией, skip connection; при изменении ширины или stride — projection 1×1. Проверить вариант с менее агрессивным ранним downsampling для текста. Нормализация не должна менять статистику inference при разных B (например, GroupNorm как кандидат).

Attention/Transformer: temporal attention по 10 CNN-векторам с позиционными признаками или пространственное внимание по сетке признаков. Сохранять визуальный интерфейс и Actor-Critic. Для temporal-варианта проверить, не хуже ли GRU при сопоставимом бюджете; для spatial-варианта проверить мелкие детали. Не начинать с full attention по RGB-пикселям. Выбирать ширину, число голов, глубину, dropout и формат positional encoding только после baseline.

## План экспериментов

P1 → P2 с неизменной A0: измерить эквивалентность, VRAM, throughput, latency, стабильность. Затем обучаемые A1 и A2 отдельно и совместно; сравнить с A0 при одинаковых rollout, seed, reward, action manifest и бюджете переходов. A3 и A4/A5 после проверки базового PPO. Все изменения — отдельные версии конфигурации, фиксировать architecture ID/параметры, capture profile, manifest hash, precision и версию весов в checkpoint. Не смешивать несовместимые наблюдения/модели. Метрики: средняя и распределение наград, survival/game time, доля действий с нулевым game time, terminal/truncation, steps/s, RAM/VRAM, качество распознавания меню. Взвешивать выигрыш по фактическим результатам; пока ни одна из предложенных оптимизаций не реализована.
