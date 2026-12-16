"""Визуальная модель CDDA: CNN + GRU + Actor-Critic.

Восстановлено из последней версии исходника в диалоге
«Обучение нейросети играм (2)». Архитектура и имена слоёв сохранены.
"""
import torch
import torch.nn as nn
from memory_bank import MemoryBank


class CNNEncoder(nn.Module):
    """Преобразует одно RGB-изображение в вектор признаков."""

    def __init__(
        self,
        input_channels=3,                  # RGB
        conv_channels=(32, 64, 128),       # Каналы трёх свёрток
        kernel_sizes=(5, 3, 3),            # Размеры ядер
        strides=(2, 1, 1),                 # Шаги свёрток
        pool_size=2,                      # Окно MaxPool2d
        adaptive_pool_size=(4, 4),         # Итоговый размер карт признаков
        feature_size=256,                  # Размер вектора признаков
        multiscale=False
    ):
        super().__init__()

        # Три свёрточных блока с общими весами для всех кадров.
        self.features = nn.Sequential(
            nn.Conv2d(
                input_channels, conv_channels[0],
                kernel_size=kernel_sizes[0], stride=strides[0],
                padding=kernel_sizes[0] // 2
            ),
            nn.ReLU(),
            nn.MaxPool2d(pool_size),

            nn.Conv2d(
                conv_channels[0], conv_channels[1],
                kernel_size=kernel_sizes[1], stride=strides[1],
                padding=kernel_sizes[1] // 2
            ),
            nn.ReLU(),
            nn.MaxPool2d(pool_size),

            nn.Conv2d(
                conv_channels[1], conv_channels[2],
                kernel_size=kernel_sizes[2], stride=strides[2],
                padding=kernel_sizes[2] // 2
            ),
            nn.ReLU(),
            nn.MaxPool2d(pool_size),

            nn.AdaptiveAvgPool2d(adaptive_pool_size)
        )

        # Преобразуем карты признаков в компактный вектор.
        self.multiscale = multiscale
        if multiscale:
            # Keep fine local maxima alongside global average features, using
            # a cheap channel bottleneck rather than a second full RGB encoder.
            detail_size=tuple(min(24,2*v) for v in adaptive_pool_size)
            self.detail_projection=nn.Sequential(nn.Conv2d(conv_channels[2],16,1),nn.ReLU(),
                nn.AdaptiveMaxPool2d(detail_size),nn.Flatten(),nn.Linear(16*detail_size[0]*detail_size[1],feature_size))
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                conv_channels[2] * adaptive_pool_size[0] * adaptive_pool_size[1],
                feature_size
            ),
            nn.ReLU()
        )

    def forward(self, x):
        if self.multiscale:
            for i in range(len(self.features)-1):
                x=self.features[i](x)
            return self.projection(self.features[-1](x))+self.detail_projection(x)
        return self.projection(self.features(x))


class TemporalEncoder(nn.Module):
    """Обрабатывает последовательность векторов признаков."""

    def __init__(self, input_size=256, hidden_size=256, num_layers=1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

    def forward(self, x):
        # [Batch, Sequence, Features] -> [Batch, Hidden].
        output, _ = self.sequence(x)
        return output[:, -1, :]

    def sequence(self, x, hidden=None):
        return self.gru(x, hidden)


class ActorCriticHead(nn.Module):
    """Actor оценивает действия, Critic оценивает состояние."""

    def __init__(self, input_size=256, num_actions=20):
        super().__init__()
        self.actor = nn.Linear(input_size, num_actions)
        self.critic = nn.Linear(input_size, 1)

    def forward(self, x):
        # Logits без Softmax: распределение строится снаружи модели.
        action_logits = self.actor(x)
        state_value = self.critic(x)
        return action_logits, state_value


class CDDAAgent(nn.Module):
    """Принимает последовательность кадров, возвращает logits и value."""

    def __init__(
        self,
        num_actions=20,
        cnn_feature_size=256,
        gru_hidden_size=256,
        gru_num_layers=1,
        adaptive_pool_size=(4, 4),
        mlp_heads=False,
        memory_enabled=False,
        memory_slots=512,
        memory_dimension=256,
        memory_read_heads=1,
        multiscale=False
    ):
        super().__init__()
        for name,value,maximum in (("num_actions",num_actions,1024),("cnn_feature_size",cnn_feature_size,1024),("gru_hidden_size",gru_hidden_size,2048),("gru_num_layers",gru_num_layers,4)):
            if type(value) is not int or not 1<=value<=maximum:
                raise ValueError("Invalid "+name)
        if not isinstance(adaptive_pool_size,(list,tuple)) or len(adaptive_pool_size)!=2 or any(type(x) is not int or not 1<=x<=32 for x in adaptive_pool_size) or adaptive_pool_size[0]*adaptive_pool_size[1]>256:
            raise ValueError("Invalid adaptive pooling dimensions")
        if type(mlp_heads) is not bool:
            raise ValueError("Invalid mlp_heads")
        if type(multiscale) is not bool:
            raise ValueError('Invalid multiscale switch')
        self.cnn = CNNEncoder(feature_size=cnn_feature_size, adaptive_pool_size=adaptive_pool_size, multiscale=multiscale)
        self.temporal = TemporalEncoder(
            input_size=cnn_feature_size,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers
        )
        self.actor_critic = ActorCriticHead(
            input_size=gru_hidden_size,
            num_actions=num_actions
        )
        if type(memory_enabled) is not bool:
            raise ValueError('memory_enabled must be boolean')
        self.memory_bank = MemoryBank(gru_hidden_size,memory_slots,memory_dimension,memory_read_heads) if memory_enabled else None
        # Preserve old GRU dimensions. Zero-initialized residual admits old weights.
        self.action_count=num_actions
        self.action_embedding=nn.Embedding(num_actions+1,32,padding_idx=num_actions)
        self.action_projection=nn.Linear(32,cnn_feature_size,bias=False)
        nn.init.zeros_(self.action_projection.weight)
        if mlp_heads:
            self.actor_critic.actor = nn.Sequential(nn.Linear(gru_hidden_size, 256), nn.ReLU(), nn.Linear(256, num_actions))
            self.actor_critic.critic = nn.Sequential(nn.Linear(gru_hidden_size, 256), nn.ReLU(), nn.Linear(256, 1))

    @property
    def deterministic_frame_encoder(self):
        # External encoders may contain stochastic or batch-dependent layers.
        return type(self.cnn) is CNNEncoder

    def encode_frames(self, frames):
        return self.cnn(frames)

    def predict_from_features(self, features):
        # Offline independent sequence helper, not the live policy.
        if self.memory_bank is not None:
            logits,value,_=self.recurrent_features(features)
            return logits[:,-1],value[:,-1]
        return self.actor_critic(self.temporal(features))

    def initial_hidden(self, batch_size):
        g = self.temporal.gru
        h=g.weight_hh_l0.new_zeros(g.num_layers,batch_size,g.hidden_size)
        return (h,self.memory_bank.initial(batch_size)) if self.memory_bank is not None else h

    def recurrent_features(self, features, hidden=None, previous_actions=None):
        if previous_actions is not None:
            if previous_actions.shape!=features.shape[:2]:
                raise ValueError('Previous-action sequence shape mismatch')
            ids=previous_actions.to(device=features.device,dtype=torch.long)
            ids=torch.where(ids<0,self.action_count,ids)
            features=features+self.action_projection(self.action_embedding(ids))
        if self.memory_bank is None:
            output, hidden = self.temporal.sequence(features, hidden)
            logits, value = self.actor_critic(output)
            return logits, value, hidden
        h,bank=self.initial_hidden(features.shape[0]) if hidden is None else hidden
        # The bank influences the heads; writes depend on the current GRU
        # and retrieved context. No future observation enters the current read.
        output,h=self.temporal.sequence(features,h)
        fused=[]
        for t in range(output.shape[1]):
            z,bank=self.memory_bank(output[:,t],bank)
            fused.append(z)
        logits,value=self.actor_critic(torch.stack(fused,dim=1))
        return logits,value,(h,bank)

    def forward_step(self, frame, hidden=None, previous_actions=None):
        prev=None if previous_actions is None else previous_actions.reshape(-1,1)
        logits, value, hidden = self.recurrent_features(self.encode_frames(frame).unsqueeze(1), hidden,prev)
        return logits[:, 0], value[:, 0], hidden

    def forward(self, x, previous_actions=None):
        # [Batch, Sequence, Channels, Height, Width], float RGB in [0, 1].
        batch_size, sequence_length, channels, height, width = x.shape
        # Один вызов CNN для всех кадров с общими весами.
        x = x.reshape(batch_size * sequence_length, channels, height, width)
        x = self.encode_frames(x)
        features=x.reshape(batch_size,sequence_length,-1)
        if previous_actions is not None:
            logits,values,_=self.recurrent_features(features,previous_actions=previous_actions)
            return logits[:,-1],values[:,-1]
        return self.predict_from_features(features)


def create_model(action_count, **kwargs):
    """Factory для ModelAdapter; число действий берётся из manifest среды."""
    return CDDAAgent(num_actions=action_count, **kwargs)


if __name__ == "__main__":
    # Исходная проверка из диалога, но без создания модели при импорте.
    model = CDDAAgent(num_actions=20).eval()
    with torch.inference_mode():
        action_logits, state_value = model(torch.rand(2, 10, 3, 480, 640))
    print("Action logits:", action_logits.shape)
    print("State value:", state_value.shape)
