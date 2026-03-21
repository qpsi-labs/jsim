#!/usr/bin/env python3
"""Train a DQN policy for preemptive FH jammer avoidance.

This trains on a fast surrogate reward:
  reward = -fraction_of_transmitted_subcarriers_that_are_jammed

The learned policy outputs a discrete action corresponding to one of N patterns.
Full BER evaluation is done in `eval_fhop_dqn_policy.py`.
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import asdict
from typing import Tuple


class ReplayBuffer:
    def __init__(self, capacity: int, state_dim: int):
        import numpy as np

        self.capacity = int(capacity)
        self.state_dim = int(state_dim)

        self._states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._actions = np.zeros((self.capacity,), dtype=np.int64)
        self._rewards = np.zeros((self.capacity,), dtype=np.float32)
        self._dones = np.zeros((self.capacity,), dtype=np.float32)

        self._pos = 0
        self._size = 0

    def __len__(self) -> int:
        return int(self._size)

    def add(self, state, action: int, reward: float, next_state, done: bool) -> None:
        idx = self._pos
        self._states[idx] = state
        self._actions[idx] = int(action)
        self._rewards[idx] = float(reward)
        self._next_states[idx] = next_state
        self._dones[idx] = 1.0 if bool(done) else 0.0

        self._pos = (self._pos + 1) % self.capacity
        self._size = min(self.capacity, self._size + 1)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        import numpy as np

        idxs = np.random.randint(0, self._size, size=int(batch_size))
        return (
            self._states[idxs],
            self._actions[idxs],
            self._rewards[idxs],
            self._next_states[idxs],
            self._dones[idxs],
        )


def linear_epsilon(step: int, start: float, end: float, decay_steps: int) -> float:
    if decay_steps <= 0:
        return end
    t = min(1.0, max(0.0, step / float(decay_steps)))
    return float(start + t * (end - start))


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Train DQN for FH jammer avoidance")
    p.add_argument("--model_path", type=str, default="fhop_dqn_policy.pt")
    p.add_argument("--device", type=str, default="cpu")

    p.add_argument("--nfft", type=int, default=64)
    p.add_argument("--n_data", type=int, default=48)
    p.add_argument("--n_patterns", type=int, default=16)
    p.add_argument("--partial_frac", type=float, default=0.25)
    p.add_argument("--overlap_frac", type=float, default=0.5)
    p.add_argument("--hop_every_frames", type=int, default=5)

    p.add_argument("--history_len", type=int, default=4)
    p.add_argument("--episode_len", type=int, default=200)

    p.add_argument("--n_episodes", type=int, default=300)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--buffer_size", type=int, default=20000)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--target_update_steps", type=int, default=500)
    p.add_argument("--train_every_steps", type=int, default=1)

    p.add_argument("--epsilon_start", type=float, default=1.0)
    p.add_argument("--epsilon_end", type=float, default=0.05)
    p.add_argument("--epsilon_decay_steps", type=int, default=20000)

    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args(argv)

    random.seed(args.seed)

    # Lazily import torch to avoid sandbox OpenMP init issues at module load time.
    import torch
    import torch.nn as nn
    import torch.optim as optim

    torch.manual_seed(args.seed)

    # Import numpy + env only after torch.
    import numpy as np
    from fhop_rl_env import FhopEnvParams, FhopJammerEnv
    np.random.seed(args.seed)

    env_params = FhopEnvParams(
        nfft=args.nfft,
        n_data=args.n_data,
        n_patterns=args.n_patterns,
        partial_frac=args.partial_frac,
        overlap_frac=args.overlap_frac,
        hop_every_frames=args.hop_every_frames,
        history_len=args.history_len,
        episode_len=args.episode_len,
        seed=args.seed,
    )
    env = FhopJammerEnv(env_params)

    class QNetwork(nn.Module):
        def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, n_actions),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    device = torch.device(args.device)
    q = QNetwork(env.state_dim, env.n_actions, hidden=args.hidden).to(device)
    target = QNetwork(env.state_dim, env.n_actions, hidden=args.hidden).to(device)
    target.load_state_dict(q.state_dict())

    optimizer = optim.Adam(q.parameters(), lr=args.lr)
    replay = ReplayBuffer(args.buffer_size, env.state_dim)

    mse = nn.MSELoss()
    step = 0

    for ep in range(args.n_episodes):
        state = env.reset()
        done = False
        ep_reward = 0.0

        while not done:
            eps = linear_epsilon(step, args.epsilon_start, args.epsilon_end, args.epsilon_decay_steps)
            if random.random() < eps:
                action = random.randrange(env.n_actions)
            else:
                with torch.no_grad():
                    s = torch.from_numpy(state).float().unsqueeze(0).to(device)
                    qvals = q(s)
                    action = int(torch.argmax(qvals, dim=1).item())

            next_state, reward, done, info = env.step(action)
            replay.add(state, action, reward, next_state, done)

            state = next_state
            ep_reward += float(reward)
            step += 1

            if len(replay) >= args.warmup_steps and step % args.train_every_steps == 0:
                s_b, a_b, r_b, ns_b, d_b = replay.sample(args.batch_size)

                s_t = torch.from_numpy(s_b).float().to(device)
                a_t = torch.from_numpy(a_b).long().to(device)
                r_t = torch.from_numpy(r_b).float().to(device)
                ns_t = torch.from_numpy(ns_b).float().to(device)
                d_t = torch.from_numpy(d_b).float().to(device)

                q_sa = q(s_t).gather(1, a_t.view(-1, 1)).squeeze(1)

                with torch.no_grad():
                    next_max = target(ns_t).max(dim=1)[0]
                    target_q = r_t + args.gamma * (1.0 - d_t) * next_max

                loss = mse(q_sa, target_q)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if step % args.target_update_steps == 0:
                    target.load_state_dict(q.state_dict())

        if (ep + 1) % max(1, args.n_episodes // 10) == 0:
            print(f"Episode {ep+1}/{args.n_episodes} | ep_reward={ep_reward:.3f} | eps={linear_epsilon(step, args.epsilon_start, args.epsilon_end, args.epsilon_decay_steps):.3f}")

    ckpt = {
        "state_dict": q.state_dict(),
        "env_params": asdict(env_params),
        "n_actions": env.n_actions,
        "state_dim": env.state_dim,
        "hidden": args.hidden,
    }
    os.makedirs(os.path.dirname(args.model_path) or ".", exist_ok=True)
    torch.save(ckpt, args.model_path)
    print(f"Saved policy to {args.model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))

