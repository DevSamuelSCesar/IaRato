"""Hiperparâmetros do projeto, num único dataclass."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

# (largura, profundidade, andares) em CÉLULAS de labirinto.
# Primeiro sobem os andares, depois largura e profundidade.
DEFAULT_LEVELS: tuple[tuple[int, int, int], ...] = (
    (7, 7, 1),
    (7, 7, 2),
    (7, 7, 3),
    (7, 7, 4),
    (9, 9, 4),
    (11, 11, 4),
    (15, 15, 4),
)


@dataclass
class Config:
    # --- labirinto ---
    braid: float = 0.1  # 0–0.3: fração de becos sem saída abertos (cria ciclos)
    vertical_weight: float = 0.35  # peso relativo de escolher vizinho de cima/baixo no DFS
    min_button_frac: float = 0.5  # botão a >= 50% da distância BFS máxima
    food_count: int | None = None  # None = 2 em 1 andar, 3 com vários andares
    min_food_detour: int = 4  # comida fica a >= 4 passos extras do melhor caminho rato->botão

    # --- observação ---
    view_radius: int = 3  # janela 7x7 (x3 andares)
    smell: bool = True
    smell_noise: float = 0.1
    visit_cap: int = 5  # contagem de visitas normalizada por este teto

    # --- recompensas ---
    r_button: float = 1.0
    r_food: float = 0.3
    r_step: float = -0.01
    r_new_cell: float = 0.02
    r_wall: float = -0.05
    step_limit_factor: int = 4  # limite = fator x nº de células abertas

    # --- agente ---
    lr: float = 1e-4
    gamma: float = 0.99
    tau: float = 0.005
    buffer_size: int = 100_000
    batch_size: int = 64
    train_every: int = 4
    warmup: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 50_000
    hidden: int = 256

    # --- currículo ---
    levels: tuple[tuple[int, int, int], ...] = DEFAULT_LEVELS
    advance_window: int = 20
    advance_ratio: float = 2.0
    old_level_frac: float = 0.2

    # --- persistência ---
    autosave_every: int = 25
    save_buffer: bool = False

    seed: int | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["levels"] = [list(lv) for lv in self.levels]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        names = {f.name for f in fields(cls)}
        clean = {k: v for k, v in d.items() if k in names}
        if "levels" in clean:
            clean["levels"] = tuple(tuple(int(x) for x in lv) for lv in clean["levels"])
        return cls(**clean)


N_ACTIONS = 6
ACTION_NAMES = ("norte", "sul", "leste", "oeste", "subir", "descer")
N_CHANNELS = 6  # parede, visitas, botão, escada-acima, escada-abaixo, comida
VEC_DIM = N_ACTIONS + 7 + 2  # última ação one-hot + olfato (atual + 6 vizinhas) + comida restante + botão liberado


def food_for_size(size: tuple[int, int, int]) -> int:
    return 2 if size[2] == 1 else 3


def default_save_path() -> Path:
    return Path.home() / ".ratmaze" / "brain.pt"
