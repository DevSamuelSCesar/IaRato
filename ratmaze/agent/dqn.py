"""Double DQN com rede-alvo (soft update), perda Huber e exploração ε-greedy."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..config import N_ACTIONS, N_CHANNELS, VEC_DIM, Config
from .network import QNet
from .replay import ReplayBuffer


class DQNAgent:
    def __init__(self, cfg: Config, device: str | torch.device = "cpu", seed: int | None = None):
        self.cfg = cfg
        self.device = torch.device(device)
        r = cfg.view_radius
        self.view_shape = (N_CHANNELS, 3, 2 * r + 1, 2 * r + 1)
        if seed is not None:
            torch.manual_seed(seed)
        self.q = QNet(self.view_shape, VEC_DIM, N_ACTIONS, cfg.hidden).to(self.device)
        self.target = QNet(self.view_shape, VEC_DIM, N_ACTIONS, cfg.hidden).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, self.view_shape, VEC_DIM)
        self.rng = np.random.default_rng(seed)
        self.train_steps = 0  # transições de treino vistas (controla ε)
        self.updates = 0
        self.last_loss = float("nan")

    # ------------------------------------------------------------ política
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.train_steps / max(1, c.eps_decay_steps))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.no_grad()
    def q_values(self, obs: dict) -> np.ndarray:
        view = torch.as_tensor(obs["view"], device=self.device).unsqueeze(0)
        vec = torch.as_tensor(obs["vec"], device=self.device).unsqueeze(0)
        return self.q(view, vec)[0].cpu().numpy()

    def act(self, obs: dict, eps: float) -> int:
        if self.rng.random() < eps:
            return int(self.rng.integers(N_ACTIONS))
        return int(np.argmax(self.q_values(obs)))

    # ------------------------------------------------------------- treino
    def observe(self, obs: dict, action: int, reward: float, next_obs: dict, terminated: bool) -> float | None:
        """Guarda a transição e, se for a hora, faz um passo de gradiente. Retorna a perda ou None."""
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.train_steps += 1
        c = self.cfg
        if self.train_steps >= c.warmup and self.train_steps % c.train_every == 0 and len(self.buffer) >= c.batch_size:
            return self.update()
        return None

    def update(self) -> float:
        c = self.cfg
        b = self.buffer.sample(c.batch_size, self.rng, self.device)
        q = self.q(b["view"], b["vec"]).gather(1, b["action"].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_a = self.q(b["next_view"], b["next_vec"]).argmax(1, keepdim=True)
            next_q = self.target(b["next_view"], b["next_vec"]).gather(1, next_a).squeeze(1)
            target = b["reward"] + c.gamma * (1.0 - b["done"]) * next_q
        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        with torch.no_grad():
            for tp, p in zip(self.target.parameters(), self.q.parameters(), strict=True):
                tp.mul_(1.0 - c.tau).add_(p, alpha=c.tau)
        self.updates += 1
        self.last_loss = float(loss.item())
        return self.last_loss

    # -------------------------------------------------------- checkpoint
    def state_dict(self, with_buffer: bool = False) -> dict:
        d = {
            "q": self.q.state_dict(),
            "target": self.target.state_dict(),
            "opt": self.opt.state_dict(),
            "train_steps": self.train_steps,
            "updates": self.updates,
        }
        if with_buffer:
            d["buffer"] = self.buffer.state_dict()
        return d

    def load_state_dict(self, d: dict) -> None:
        self.q.load_state_dict(d["q"])
        self.target.load_state_dict(d["target"])
        self.opt.load_state_dict(d["opt"])
        self.train_steps = int(d["train_steps"])
        self.updates = int(d.get("updates", 0))
        if "buffer" in d:
            self.buffer.load_state_dict(d["buffer"])
