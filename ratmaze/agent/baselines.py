"""Baselines sem aprendizado: agente aleatório e explorador DFS com memória.

Rodam direto sobre o `Maze` (sem construir observações), então são rápidos o bastante
para estimar a linha de referência de cada nível do currículo.
"""

from __future__ import annotations

import numpy as np

from ..config import Config, food_for_size
from ..maze.generator import MOVES, Maze, Pos, generate, place_food, place_rat_and_button, tour_length


def run_random(maze: Maze, rat: Pos, button: Pos, limit: int, rng: np.random.Generator,
               food: list[Pos] | None = None) -> tuple[int, bool]:
    p = rat
    left = set(food or [])
    actions = rng.integers(0, len(MOVES), size=limit)
    for i in range(limit):
        q = maze.move(p, int(actions[i]))
        if q is not None:
            p = q
        left.discard(p)
        if p == button and not left:
            return i + 1, True
    return limit, False


def run_dfs(maze: Maze, rat: Pos, button: Pos, limit: int, rng: np.random.Generator,
            food: list[Pos] | None = None) -> tuple[int, bool]:
    """Explora com memória (vizinho não visitado sorteado; senão volta). Depois de comer tudo,
    volta ao botão pelo caminho que já conhece."""
    left = set(food or [])
    p = rat
    visited = {p}
    stack = [p]
    steps = 0
    while steps < limit:
        left.discard(p)
        if not left:
            if p == button:
                return steps, True
            if button in visited:
                d = maze.bfs(button)
                while p != button and steps < limit:
                    p = next(q for _, q in maze.neighbors(p) if d[q] == d[p] - 1)
                    steps += 1
                return (steps, True) if p == button else (limit, False)
        nbrs = [q for _, q in maze.neighbors(p) if q not in visited]
        if nbrs:
            q = nbrs[int(rng.integers(len(nbrs)))]
            stack.append(q)
            visited.add(q)
        else:
            stack.pop()
            if not stack:
                return limit, False
            q = stack[-1]
        p = q
        steps += 1
    return limit, False


BASELINES = {"aleatorio": run_random, "dfs": run_dfs}


def evaluate(
    name: str,
    size: tuple[int, int, int],
    n_rooms: int = 30,
    seed: int = 0,
    cfg: Config | None = None,
) -> dict:
    """Média de passos (falhas contam como o limite), razão passos/ótimo e taxa de sucesso."""
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    fn = BASELINES[name]
    steps, ratios, wins = [], [], 0
    for _ in range(n_rooms):
        maze = generate(*size, rng, cfg.braid, cfg.vertical_weight)
        rat, button, _ = place_rat_and_button(maze, rng, cfg.min_button_frac)
        n_food = cfg.food_count if cfg.food_count is not None else food_for_size(size)
        food = place_food(maze, rat, button, n_food, rng, cfg.min_food_detour)
        opt = tour_length(maze, rat, food, button)
        limit = cfg.step_limit_factor * maze.n_open()
        s, ok = fn(maze, rat, button, limit, rng, food)
        steps.append(s)
        ratios.append(s / max(1, opt))
        wins += ok
    return {
        "agent": name,
        "size": tuple(size),
        "mean_steps": float(np.mean(steps)),
        "mean_ratio": float(np.mean(ratios)),
        "success": wins / n_rooms,
    }
