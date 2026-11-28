"""Loop de treino + currículo, sem nenhuma dependência de UI.

O mesmo Trainer é usado pelo script headless e pelo Worker da interface.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from ..agent.baselines import evaluate
from ..agent.dqn import DQNAgent
from ..config import Config
from ..env.maze_env import MazeEnv

CHECKPOINT_VERSION = 2  # v2: comida (6 canais, vetor de 15)


class Curriculum:
    """Sobe de nível quando a média passos/ótimo das últimas N salas do nível fica < limiar."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.level = 0
        self.recent: deque[float] = deque(maxlen=cfg.advance_window)

    @property
    def size(self) -> tuple[int, int, int]:
        return tuple(self.cfg.levels[self.level])

    def pick_level(self, rng: np.random.Generator) -> int:
        """Nível da próxima sala: 20% das vezes um nível já vencido (contra esquecimento)."""
        if self.level > 0 and rng.random() < self.cfg.old_level_frac:
            return int(rng.integers(0, self.level))
        return self.level

    def record(self, level: int, ratio: float) -> bool:
        """Registra uma sala. Retorna True se subiu de nível."""
        if level != self.level:
            return False
        self.recent.append(ratio)
        c = self.cfg
        if (
            len(self.recent) == c.advance_window
            and float(np.mean(self.recent)) < c.advance_ratio
            and self.level < len(c.levels) - 1
        ):
            self.level += 1
            self.recent.clear()
            return True
        return False

    def state_dict(self) -> dict:
        return {"level": self.level, "recent": list(self.recent)}

    def load_state_dict(self, d: dict) -> None:
        self.level = min(int(d["level"]), len(self.cfg.levels) - 1)
        self.recent = deque((float(x) for x in d.get("recent", [])), maxlen=self.cfg.advance_window)


class Trainer:
    def __init__(self, cfg: Config | None = None, seed: int | None = None, device: str = "cpu"):
        self.cfg = cfg or Config()
        seed = self.cfg.seed if seed is None else seed
        self.rng = np.random.default_rng(seed)
        self.env = MazeEnv(self.cfg)
        self.agent = DQNAgent(self.cfg, device=device, seed=seed)
        self.curriculum = Curriculum(self.cfg)
        self.mode = "train"  # "train" | "demo"
        self.history: list[dict] = []
        self.random_baseline: dict[tuple, float] = {}
        self.room = 0
        self._room_losses: list[float] = []
        self._env_seed = int(self.rng.integers(2**31))
        self.new_room()

    # ------------------------------------------------------------- salas
    def new_room(self) -> None:
        """Gera a próxima sala (descarta a atual sem registrar)."""
        self.room_level = self.curriculum.pick_level(self.rng)
        size = tuple(self.cfg.levels[self.room_level])
        self._env_seed += 1
        self.obs, self.info = self.env.reset(seed=self._env_seed, options={"size": size})
        self._room_losses = []
        self.room_id = self.room + 1
        self.room_started = time.perf_counter()

    def random_mean(self, size: tuple) -> float:
        size = tuple(size)
        if size not in self.random_baseline:
            r = evaluate("aleatorio", size, n_rooms=20, seed=1234, cfg=self.cfg)
            self.random_baseline[size] = r["mean_steps"]
        return self.random_baseline[size]

    # ------------------------------------------------------------- passo
    def step(self) -> dict:
        """Um passo do rato. Se a sala acabar, registra métricas e já gera a próxima."""
        obs = self.obs
        training = self.mode == "train"
        eps = self.agent.epsilon() if training else 0.0
        action = self.agent.act(obs, eps)
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        if training:
            loss = self.agent.observe(obs, action, reward, next_obs, terminated)
            if loss is not None:
                self._room_losses.append(loss)
        self.obs, self.info = next_obs, info
        out = {"action": action, "reward": reward, "info": info, "record": None, "level_up": False}
        if terminated or truncated:
            out["record"], out["level_up"] = self._finish_room(info)
            env = self.env  # retrato final, antes de gerar a próxima sala
            out["final"] = {"rat": env.rat, "button": env.button, "visits": env.visits.copy(),
                            "steps": env.steps, "food": list(env.food), "food_total": env.food_total}
            self.new_room()
        return out

    def _finish_room(self, info: dict) -> tuple[dict, bool]:
        self.room += 1
        size = tuple(info["size"])
        steps = info["steps"]
        optimal = max(1, info["optimal"])
        ratio = steps / optimal
        rec = {
            "room": self.room,
            "level": self.room_level,
            "current_level": self.curriculum.level,
            "size": list(size),
            "steps": steps,
            "optimal": optimal,
            "ratio": ratio,
            "success": bool(info["found"]),
            "food_total": info["food_total"],
            "food_eaten": info["food_total"] - info["food_left"],
            "epsilon": self.agent.epsilon() if self.mode == "train" else 0.0,
            "loss": float(np.mean(self._room_losses)) if self._room_losses else float("nan"),
            "reward": float(self.env.room_reward),
            "random_steps": self.random_mean(size),
            "mode": self.mode,
            "train_steps": self.agent.train_steps,
            "seconds": time.perf_counter() - self.room_started,
        }
        level_up = False
        if self.mode == "train":
            level_up = self.curriculum.record(self.room_level, ratio)
        self.history.append(rec)
        return rec, level_up

    def run_rooms(self, n: int, callback=None) -> None:
        target = self.room + n
        while self.room < target:
            out = self.step()
            if out["record"] is not None and callback is not None:
                callback(out["record"], out["level_up"])

    # ------------------------------------------------------- checkpoint
    def save(self, path: str | Path, with_buffer: bool | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with_buffer = self.cfg.save_buffer if with_buffer is None else with_buffer
        data = {
            "version": CHECKPOINT_VERSION,
            "config": self.cfg.to_dict(),
            "agent": self.agent.state_dict(with_buffer=with_buffer),
            "curriculum": self.curriculum.state_dict(),
            "room": self.room,
            "history": self.history,
            "random_baseline": [[list(k), v] for k, v in self.random_baseline.items()],
            "env_seed": self._env_seed,
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(data, tmp)
        tmp.replace(path)
        return path

    def load(self, path: str | Path) -> None:
        data = torch.load(Path(path), map_location=self.agent.device, weights_only=True)
        if data.get("version") != CHECKPOINT_VERSION:
            raise ValueError(f"checkpoint com versão incompatível: {data.get('version')}")
        smell = self.cfg.smell  # a escolha atual do usuário prevalece
        self.cfg.__dict__.update(Config.from_dict(data["config"]).__dict__)
        self.cfg.smell = smell
        self.agent.load_state_dict(data["agent"])
        self.curriculum.load_state_dict(data["curriculum"])
        self.room = int(data["room"])
        self.history = list(data["history"])
        self.random_baseline = {tuple(k): float(v) for k, v in data.get("random_baseline", [])}
        self._env_seed = int(data.get("env_seed", self._env_seed))
        self.new_room()

    # ----------------------------------------------------------- resumo
    def summary(self, last: int = 50, level: int | None = None) -> dict:
        recs = [r for r in self.history if r["mode"] == "train"]
        if level is not None:
            recs = [r for r in recs if r["level"] == level]
        recs = recs[-last:]
        if not recs:
            return {}
        return {
            "rooms": len(recs),
            "mean_steps": float(np.mean([r["steps"] for r in recs])),
            "mean_ratio": float(np.mean([r["ratio"] for r in recs])),
            "success": float(np.mean([r["success"] for r in recs])),
            "random_steps": float(np.mean([r["random_steps"] for r in recs])),
        }
