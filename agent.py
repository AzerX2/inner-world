from dataclasses import dataclass
from typing import Dict

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ReplayBatch:
    obs: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.obs = []
        self.actions = []
        self.rewards = []
        self.dones = []

    def __len__(self):
        return len(self.obs)

    def add(self, obs: np.ndarray, action: int, reward: float, done: bool):
        if len(self.obs) >= self.capacity:
            self.obs.pop(0)
            self.actions.pop(0)
            self.rewards.pop(0)
            self.dones.pop(0)
        self.obs.append(obs.astype(np.uint8))
        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))

    def sample_sequences(self, batch_size: int, seq_len: int) -> ReplayBatch:
        if len(self.obs) < seq_len:
            raise ValueError("Replay buffer does not contain enough data for the requested sequence length.")
        max_start = len(self.obs) - seq_len
        starts = np.random.randint(0, max_start + 1, size=batch_size)

        obs_batch, action_batch, reward_batch, done_batch = [], [], [], []
        for s in starts:
            e = s + seq_len
            obs_batch.append(np.stack(self.obs[s:e], axis=0))  # [time, H, W, C]
            action_batch.append(np.asarray(self.actions[s:e], dtype=np.int64))  # [time]
            reward_batch.append(np.asarray(self.rewards[s:e], dtype=np.float32))  # [time]
            done_batch.append(np.asarray(self.dones[s:e], dtype=np.float32))  # [time]

        return ReplayBatch(
            obs=np.stack(obs_batch, axis=0),  # [batch, time, H, W, C]
            actions=np.stack(action_batch, axis=0),  # [batch, time]
            rewards=np.stack(reward_batch, axis=0),  # [batch, time]
            dones=np.stack(done_batch, axis=0),  # [batch, time]
        )


class WorldModelAgent:
    def __init__(
        self,
        env_name: str,
        buffer_capacity: int,
        image_size: int,
        device: torch.device,
    ):
        self.env = gym.make(env_name, render_mode="rgb_array")
        if not isinstance(self.env.action_space, gym.spaces.Discrete):
            raise ValueError("This starter agent currently supports only discrete action spaces.")

        self.device = device
        self.image_size = image_size
        self.action_dim = self.env.action_space.n
        self.replay = ReplayBuffer(buffer_capacity)

        self.current_frame = None
        self.last_action = 0
        self.episode_return = 0.0
        self.episode_length = 0

        self.h = None
        self.z = None
        self._need_belief_init = True

        self._reset_env()

    def _reset_env(self):
        self.env.reset()
        frame = self.env.render()
        self.current_frame = self._process_frame_np(frame)
        self.episode_return = 0.0
        self.episode_length = 0
        self._need_belief_init = True

    def _process_frame_np(self, frame: np.ndarray) -> np.ndarray:
        # frame: [H, W, C]
        tensor = torch.from_numpy(frame).float().permute(2, 0, 1).unsqueeze(0) / 255.0  # [1, 3, H, W]
        tensor = F.interpolate(tensor, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        out = (tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)  # [64, 64, 3]
        return out

    def _frame_to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        # frame: [64, 64, 3]
        return torch.from_numpy(frame).float().permute(2, 0, 1).unsqueeze(0).to(self.device) / 255.0  # [1, 3, 64, 64]

    @torch.no_grad()
    def _init_belief_from_frame(self, world_model):
        self.h, self.z = world_model.rssm.init_state(1, self.device)
        zero_action = torch.zeros(1, dtype=torch.long, device=self.device)  # [1]
        self.h = world_model.rssm.recurrent(self.z, zero_action, self.h)  # [1, deter_dim]
        embed = world_model.encoder(self._frame_to_tensor(self.current_frame))  # [1, embed_dim]
        post_dist, _, _ = world_model.rssm.posterior(self.h, embed)
        self.z = post_dist.rsample()  # [1, stoch_dim]
        self._need_belief_init = False

    @torch.no_grad()
    def _update_belief_with_transition(self, world_model, action: int, next_frame: np.ndarray):
        action_t = torch.tensor([action], dtype=torch.long, device=self.device)  # [1]
        self.h = world_model.rssm.recurrent(self.z, action_t, self.h)  # [1, deter_dim]
        embed = world_model.encoder(self._frame_to_tensor(next_frame))  # [1, embed_dim]
        post_dist, _, _ = world_model.rssm.posterior(self.h, embed)
        self.z = post_dist.rsample()  # [1, stoch_dim]

    @torch.no_grad()
    def act_and_store(self, world_model, actor, random_action: bool = False) -> Dict[str, float]:
        if self._need_belief_init:
            self._init_belief_from_frame(world_model)

        if random_action:
            action = self.env.action_space.sample()
        else:
            features = torch.cat([self.h, self.z], dim=-1)  # [1, deter_dim + stoch_dim]
            action = int(actor(features).sample().item())

        _, reward, terminated, truncated, _ = self.env.step(action)
        done = bool(terminated or truncated)
        next_frame = self._process_frame_np(self.env.render())

        self.replay.add(self.current_frame, action, reward, done)

        self.episode_return += float(reward)
        self.episode_length += 1

        logs = {}
        if done:
            logs = {
                "episode/return": self.episode_return,
                "episode/length": self.episode_length,
            }
            self._reset_env()
            return logs

        self._update_belief_with_transition(world_model, action, next_frame)
        self.current_frame = next_frame
        return logs

    def imagine_rollout(self, world_model, actor, critic, start_h, start_z, horizon: int):
        # start_h: [batch, deter_dim], start_z: [batch, stoch_dim]
        h, z = start_h.detach(), start_z.detach()

        rewards, values, log_probs, entropies = [], [], [], []
        for _ in range(horizon):
            feat = torch.cat([h, z], dim=-1).detach()  # [batch, deter_dim + stoch_dim]
            dist = actor(feat)
            action = dist.sample()  # [batch]
            log_prob = dist.log_prob(action)  # [batch]
            entropy = dist.entropy()  # [batch]

            with torch.no_grad():
                h = world_model.rssm.recurrent(z, action, h)  # [batch, deter_dim]
                prior_dist, _, _ = world_model.rssm.prior(h)
                z = prior_dist.rsample()  # [batch, stoch_dim]

            next_feat = torch.cat([h, z], dim=-1)  # [batch, deter_dim + stoch_dim]
            with torch.no_grad():
                reward = world_model.reward_model(next_feat).squeeze(-1)  # [batch]
            value = critic(next_feat).squeeze(-1)  # [batch]

            rewards.append(reward)
            values.append(value)
            log_probs.append(log_prob)
            entropies.append(entropy)

        bootstrap = critic(torch.cat([h, z], dim=-1)).squeeze(-1)  # [batch]

        return {
            "rewards": torch.stack(rewards, dim=0),  # [horizon, batch]
            "values": torch.stack(values, dim=0),  # [horizon, batch]
            "log_probs": torch.stack(log_probs, dim=0),  # [horizon, batch]
            "entropies": torch.stack(entropies, dim=0),  # [horizon, batch]
            "bootstrap": bootstrap,  # [batch]
        }
