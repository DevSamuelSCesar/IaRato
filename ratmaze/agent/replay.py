"""Replay buffer circular. Observações guardadas em uint8 (x255) para caber na memória."""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int, view_shape: tuple, vec_dim: int):
        self.capacity = int(capacity)
        self.view = np.zeros((self.capacity, *view_shape), dtype=np.uint8)
        self.next_view = np.zeros_like(self.view)
        self.vec = np.zeros((self.capacity, vec_dim), dtype=np.float32)
        self.next_vec = np.zeros_like(self.vec)
        self.action = np.zeros(self.capacity, dtype=np.int64)
        self.reward = np.zeros(self.capacity, dtype=np.float32)
        self.done = np.zeros(self.capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    @staticmethod
    def _q(view: np.ndarray) -> np.ndarray:
        return np.rint(view * 255.0).astype(np.uint8)

    def add(self, obs: dict, action: int, reward: float, next_obs: dict, done: bool) -> None:
        i = self.pos
        self.view[i] = self._q(obs["view"])
        self.vec[i] = obs["vec"]
        self.next_view[i] = self._q(next_obs["view"])
        self.next_vec[i] = next_obs["vec"]
        self.action[i] = action
        self.reward[i] = reward
        self.done[i] = float(done)
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator, device: torch.device) -> dict:
        idx = rng.integers(0, self.size, size=batch)

        def t(a, dtype=torch.float32):
            return torch.as_tensor(a[idx], device=device).to(dtype)

        return {
            "view": t(self.view) / 255.0,
            "vec": t(self.vec),
            "next_view": t(self.next_view) / 255.0,
            "next_vec": t(self.next_vec),
            "action": t(self.action, torch.int64),
            "reward": t(self.reward),
            "done": t(self.done),
        }

    def state_dict(self) -> dict:
        n = self.size
        return {
            "pos": self.pos,
            "size": n,
            **{
                k: torch.from_numpy(getattr(self, k)[:n].copy())
                for k in ("view", "next_view", "vec", "next_vec", "action", "reward", "done")
            },
        }

    def load_state_dict(self, d: dict) -> None:
        n = min(int(d["size"]), self.capacity)
        for k in ("view", "next_view", "vec", "next_vec", "action", "reward", "done"):
            getattr(self, k)[:n] = d[k][:n].numpy()
        self.size = n
        self.pos = int(d["pos"]) % self.capacity if n == self.capacity else n
