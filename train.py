import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from agent import WorldModelAgent
from models import Actor, Critic, WorldModel


def to_torch_obs(obs_np: np.ndarray, device: torch.device) -> torch.Tensor:
    # obs_np: [batch, time, 64, 64, 3]
    obs = torch.from_numpy(obs_np).float().to(device) / 255.0
    obs = obs.permute(0, 1, 4, 2, 3).contiguous()  # [batch, time, 3, 64, 64]
    return obs


def world_model_update(agent, world_model, optimizer, batch_size, seq_len, kl_scale, device):
    batch = agent.replay.sample_sequences(batch_size=batch_size, seq_len=seq_len)
    obs = to_torch_obs(batch.obs, device)  # [batch, time, 3, 64, 64]
    actions = torch.from_numpy(batch.actions).long().to(device)  # [batch, time]
    rewards = torch.from_numpy(batch.rewards).float().to(device)  # [batch, time]
    dones = torch.from_numpy(batch.dones).float().to(device)  # [batch, time]

    posterior = world_model.observe_sequence(obs, actions, dones)
    features = posterior["features"]  # [batch, time, deter_dim + stoch_dim]
    bsz, time, feat_dim = features.shape

    flat_features = features.view(bsz * time, feat_dim)  # [batch*time, feat_dim]
    recon = world_model.decoder(flat_features).view(bsz, time, 3, 64, 64)  # [batch, time, 3, 64, 64]
    reward_pred = world_model.reward_model(flat_features).view(bsz, time)  # [batch, time]

    recon_loss = F.mse_loss(recon, obs)
    reward_loss = F.mse_loss(reward_pred, rewards)
    kl_loss = world_model.kl_divergence(
        posterior["post_mean"], posterior["post_std"], posterior["prior_mean"], posterior["prior_std"]
    ).mean()

    loss = recon_loss + reward_loss + kl_scale * kl_loss

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(world_model.parameters(), max_norm=100.0)
    optimizer.step()

    sample_real = obs[0, -1].detach().cpu().permute(1, 2, 0).numpy()
    sample_recon = recon[0, -1].detach().cpu().permute(1, 2, 0).numpy()

    return {
        "loss/world_model": float(loss.item()),
        "loss/reconstruction": float(recon_loss.item()),
        "loss/reward": float(reward_loss.item()),
        "loss/kl": float(kl_loss.item()),
        "sample_real": sample_real,
        "sample_recon": sample_recon,
    }


def actor_critic_update(agent, world_model, actor, critic, actor_opt, critic_opt, batch_size, seq_len, horizon, gamma, ent_coef, device):
    batch = agent.replay.sample_sequences(batch_size=batch_size, seq_len=seq_len)
    obs = to_torch_obs(batch.obs, device)  # [batch, time, 3, 64, 64]
    actions = torch.from_numpy(batch.actions).long().to(device)  # [batch, time]
    dones = torch.from_numpy(batch.dones).float().to(device)  # [batch, time]

    with torch.no_grad():
        posterior = world_model.observe_sequence(obs, actions, dones)
        start_h = posterior["h"][:, -1].detach()  # [batch, deter_dim]
        start_z = posterior["z"][:, -1].detach()  # [batch, stoch_dim]

    rollout = agent.imagine_rollout(world_model, actor, critic, start_h, start_z, horizon=horizon)

    rewards = rollout["rewards"]  # [horizon, batch]
    values = rollout["values"]  # [horizon, batch]
    log_probs = rollout["log_probs"]  # [horizon, batch]
    entropies = rollout["entropies"]  # [horizon, batch]
    bootstrap = rollout["bootstrap"]  # [batch]

    returns = []
    running = bootstrap
    for t in reversed(range(horizon)):
        running = rewards[t] + gamma * running
        returns.append(running)
    returns = torch.stack(list(reversed(returns)), dim=0)  # [horizon, batch]

    advantage = returns.detach() - values.detach()  # [horizon, batch]
    actor_loss = -(log_probs * advantage).mean() - ent_coef * entropies.mean()
    critic_loss = F.mse_loss(values, returns.detach())

    actor_opt.zero_grad(set_to_none=True)
    actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=100.0)
    actor_opt.step()

    critic_opt.zero_grad(set_to_none=True)
    critic_loss.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=100.0)
    critic_opt.step()

    return {
        "loss/actor": float(actor_loss.item()),
        "loss/critic": float(critic_loss.item()),
        "stats/imagination_reward_mean": float(rewards.mean().item()),
    }


def log_real_vs_dream(writer: SummaryWriter, step: int, real_frame: np.ndarray, recon_frame: np.ndarray):
    # real_frame/recon_frame: [64, 64, 3] in [0, 1]
    side_by_side = np.concatenate([real_frame, recon_frame], axis=1)  # [64, 128, 3]
    side_by_side = np.clip(side_by_side, 0.0, 1.0)
    writer.add_image("visualization/real_vs_dream", side_by_side, global_step=step, dataformats="HWC")


def parse_args():
    parser = argparse.ArgumentParser(description="Dreamer-style RSSM starter training loop.")
    parser.add_argument("--env-name", type=str, default="CartPole-v1")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-env-steps", type=int, default=20_000)
    parser.add_argument("--prefill-steps", type=int, default=1_000)
    parser.add_argument("--train-every", type=int, default=50)
    parser.add_argument("--world-model-updates", type=int, default=10)
    parser.add_argument("--actor-critic-updates", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--imagine-horizon", type=int, default=8)
    parser.add_argument("--buffer-capacity", type=int, default=100_000)
    parser.add_argument("--model-lr", type=float, default=3e-4)
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--kl-scale", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--ent-coef", type=float, default=1e-3)
    parser.add_argument("--log-dir", type=str, default="runs/rssm_starter")
    return parser.parse_args()


def main():
    args = parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    agent = WorldModelAgent(
        env_name=args.env_name,
        buffer_capacity=args.buffer_capacity,
        image_size=args.image_size,
        device=device,
    )

    world_model = WorldModel(action_dim=agent.action_dim).to(device)
    actor = Actor(
        deter_dim=world_model.rssm.deter_dim,
        stoch_dim=world_model.rssm.stoch_dim,
        action_dim=agent.action_dim,
    ).to(device)
    critic = Critic(
        deter_dim=world_model.rssm.deter_dim,
        stoch_dim=world_model.rssm.stoch_dim,
    ).to(device)

    model_opt = torch.optim.Adam(world_model.parameters(), lr=args.model_lr)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=args.log_dir)

    global_step = 0
    while global_step < args.total_env_steps:
        use_random = global_step < args.prefill_steps
        episode_logs = agent.act_and_store(world_model, actor, random_action=use_random)

        if episode_logs:
            for k, v in episode_logs.items():
                writer.add_scalar(k, v, global_step=global_step)

        if len(agent.replay) >= max(args.prefill_steps, args.seq_len) and global_step % args.train_every == 0:
            for _ in range(args.world_model_updates):
                wm_logs = world_model_update(
                    agent,
                    world_model,
                    model_opt,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    kl_scale=args.kl_scale,
                    device=device,
                )
                writer.add_scalar("loss/world_model", wm_logs["loss/world_model"], global_step=global_step)
                writer.add_scalar("loss/reconstruction", wm_logs["loss/reconstruction"], global_step=global_step)
                writer.add_scalar("loss/reward", wm_logs["loss/reward"], global_step=global_step)
                writer.add_scalar("loss/kl", wm_logs["loss/kl"], global_step=global_step)

            for _ in range(args.actor_critic_updates):
                ac_logs = actor_critic_update(
                    agent,
                    world_model,
                    actor,
                    critic,
                    actor_opt,
                    critic_opt,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    horizon=args.imagine_horizon,
                    gamma=args.gamma,
                    ent_coef=args.ent_coef,
                    device=device,
                )
                writer.add_scalar("loss/actor", ac_logs["loss/actor"], global_step=global_step)
                writer.add_scalar("loss/critic", ac_logs["loss/critic"], global_step=global_step)
                writer.add_scalar("stats/imagination_reward_mean", ac_logs["stats/imagination_reward_mean"], global_step=global_step)

            log_real_vs_dream(writer, global_step, wm_logs["sample_real"], wm_logs["sample_recon"])

        global_step += 1

    writer.close()
    agent.env.close()


if __name__ == "__main__":
    main()
