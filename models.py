import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


class ImageEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, feature_dim: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Linear(256 * 4 * 4, feature_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: [batch, 3, 64, 64]
        x = self.conv(obs)  # [batch, 256, 4, 4]
        x = x.flatten(start_dim=1)  # [batch, 4096]
        x = self.proj(x)  # [batch, feature_dim]
        return x


class RSSM(nn.Module):
    def __init__(
        self,
        action_dim: int,
        deter_dim: int = 200,
        stoch_dim: int = 30,
        embed_dim: int = 256,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim

        self.gru = nn.GRUCell(stoch_dim + action_dim, deter_dim)
        self.prior_net = nn.Sequential(
            nn.Linear(deter_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * stoch_dim),
        )
        self.posterior_net = nn.Sequential(
            nn.Linear(deter_dim + embed_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * stoch_dim),
        )

    def init_state(self, batch_size: int, device: torch.device):
        h = torch.zeros(batch_size, self.deter_dim, device=device)  # [batch, deter_dim]
        z = torch.zeros(batch_size, self.stoch_dim, device=device)  # [batch, stoch_dim]
        return h, z

    def _normal_from_stats(self, stats: torch.Tensor):
        # stats: [batch, 2 * stoch_dim]
        mean, std_param = torch.chunk(stats, 2, dim=-1)
        std = F.softplus(std_param) + 1e-4
        return Normal(mean, std), mean, std

    def recurrent(self, z_prev: torch.Tensor, action: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        # z_prev: [batch, stoch_dim], action: [batch], h_prev: [batch, deter_dim]
        action_oh = F.one_hot(action.long(), num_classes=self.action_dim).float()  # [batch, action_dim]
        x = torch.cat([z_prev, action_oh], dim=-1)  # [batch, stoch_dim + action_dim]
        h = self.gru(x, h_prev)  # [batch, deter_dim]
        return h

    def prior(self, h: torch.Tensor):
        # h: [batch, deter_dim]
        stats = self.prior_net(h)  # [batch, 2 * stoch_dim]
        dist, mean, std = self._normal_from_stats(stats)
        return dist, mean, std

    def posterior(self, h: torch.Tensor, embed: torch.Tensor):
        # h: [batch, deter_dim], embed: [batch, embed_dim]
        x = torch.cat([h, embed], dim=-1)  # [batch, deter_dim + embed_dim]
        stats = self.posterior_net(x)  # [batch, 2 * stoch_dim]
        dist, mean, std = self._normal_from_stats(stats)
        return dist, mean, std


class Decoder(nn.Module):
    def __init__(self, deter_dim: int, stoch_dim: int):
        super().__init__()
        self.fc = nn.Linear(deter_dim + stoch_dim, 256 * 4 * 4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [batch, deter_dim + stoch_dim]
        x = self.fc(features)  # [batch, 4096]
        x = x.view(x.shape[0], 256, 4, 4)  # [batch, 256, 4, 4]
        x = self.deconv(x)  # [batch, 3, 64, 64]
        return torch.sigmoid(x)


class RewardModel(nn.Module):
    def __init__(self, deter_dim: int, stoch_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [batch, deter_dim + stoch_dim]
        return self.net(features)  # [batch, 1]


class Actor(nn.Module):
    def __init__(self, deter_dim: int, stoch_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, features: torch.Tensor) -> Categorical:
        # features: [batch, deter_dim + stoch_dim]
        logits = self.net(features)  # [batch, action_dim]
        return Categorical(logits=logits)


class Critic(nn.Module):
    def __init__(self, deter_dim: int, stoch_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(deter_dim + stoch_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [batch, deter_dim + stoch_dim]
        return self.net(features)  # [batch, 1]


class WorldModel(nn.Module):
    def __init__(self, action_dim: int, deter_dim: int = 200, stoch_dim: int = 30, embed_dim: int = 256):
        super().__init__()
        self.encoder = ImageEncoder(feature_dim=embed_dim)
        self.rssm = RSSM(action_dim=action_dim, deter_dim=deter_dim, stoch_dim=stoch_dim, embed_dim=embed_dim)
        self.decoder = Decoder(deter_dim=deter_dim, stoch_dim=stoch_dim)
        self.reward_model = RewardModel(deter_dim=deter_dim, stoch_dim=stoch_dim)

    @staticmethod
    def kl_divergence(post_mean, post_std, prior_mean, prior_std):
        post = Normal(post_mean, post_std)
        prior = Normal(prior_mean, prior_std)
        kl = torch.distributions.kl_divergence(post, prior).sum(dim=-1)
        return kl

    def observe_sequence(self, obs: torch.Tensor, actions: torch.Tensor, dones: torch.Tensor):
        # obs: [batch, time, 3, 64, 64], actions: [batch, time], dones: [batch, time]
        bsz, time, _, _, _ = obs.shape
        h, z = self.rssm.init_state(bsz, obs.device)

        h_seq, z_seq, feat_seq = [], [], []
        post_mean_seq, post_std_seq = [], []
        prior_mean_seq, prior_std_seq = [], []

        zero_action = torch.zeros(bsz, dtype=torch.long, device=obs.device)  # [batch]
        for t in range(time):
            if t > 0:
                reset_mask = (1.0 - dones[:, t - 1]).unsqueeze(-1)  # [batch, 1]
                h = h * reset_mask  # [batch, deter_dim]
                z = z * reset_mask  # [batch, stoch_dim]
            prev_action = actions[:, t - 1] if t > 0 else zero_action  # [batch]
            h = self.rssm.recurrent(z, prev_action, h)  # [batch, deter_dim]

            embed_t = self.encoder(obs[:, t])  # [batch, embed_dim]
            prior_dist, prior_mean, prior_std = self.rssm.prior(h)
            post_dist, post_mean, post_std = self.rssm.posterior(h, embed_t)
            z = post_dist.rsample()  # [batch, stoch_dim]

            features_t = torch.cat([h, z], dim=-1)  # [batch, deter_dim + stoch_dim]
            h_seq.append(h)
            z_seq.append(z)
            feat_seq.append(features_t)
            post_mean_seq.append(post_mean)
            post_std_seq.append(post_std)
            prior_mean_seq.append(prior_mean)
            prior_std_seq.append(prior_std)

        def stack_time(items):
            return torch.stack(items, dim=1)  # [batch, time, ...]

        return {
            "h": stack_time(h_seq),
            "z": stack_time(z_seq),
            "features": stack_time(feat_seq),
            "post_mean": stack_time(post_mean_seq),
            "post_std": stack_time(post_std_seq),
            "prior_mean": stack_time(prior_mean_seq),
            "prior_std": stack_time(prior_std_seq),
        }
