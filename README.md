# InnerWorld

Dreamer-style RSSM starter codebase for a visual world-model agent in Gymnasium.

## Project layout
- `/home/runner/work/InnerWorld/InnerWorld/models.py` - Encoder, RSSM (recurrent + posterior/prior), Decoder, Reward Model, Actor, Critic.
- `/home/runner/work/InnerWorld/InnerWorld/agent.py` - Gym interaction, replay buffer, latent imagination rollout.
- `/home/runner/work/InnerWorld/InnerWorld/train.py` - Data collection, world-model training (recon + KL), actor-critic training in latent space, TensorBoard logging + real-vs-dream frames.
- `/home/runner/work/InnerWorld/InnerWorld/requirements.txt` - Runtime dependencies.

## Quick start
```bash
pip install -r requirements.txt
python train.py --env-name CartPole-v1
```

Open TensorBoard:
```bash
tensorboard --logdir runs/rssm_starter
```
