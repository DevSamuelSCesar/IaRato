"""Ambiente Gymnasium: o rato procura o botão num labirinto 3D.

Regra: há comidas espalhadas FORA do melhor caminho. O botão só funciona depois que o rato
comeu todas; pisar nele antes não faz nada.

Observação (Dict):
  view: float32 (6, 3, 7, 7) -> canais x (andar abaixo, atual, acima) x 7 x 7, centrado no rato
        canais: 0 parede, 1 visitas (normalizada), 2 botão (0,5 travado / 1 liberado),
                3 escada p/ cima, 4 escada p/ baixo, 5 comida
  vec:  float32 (15,) -> última ação one-hot (6) + olfato (7) + [comida restante, botão liberado]
        olfato[0] = intensidade na célula atual (1 no alvo, cai com a distância BFS)
        olfato[1+a] = quanto o cheiro aumenta indo pela ação a (+1 mais perto, -1 mais longe,
                      0 se bloqueada), com ruído. Zeros se o olfato estiver desligado.
        O alvo do cheiro é a comida mais próxima; sem comida, o botão.

Os canais 3 e 4 (escadas) complementam os 3 canais do plano: sem eles o rato não
enxergaria onde dá para subir/descer.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..config import N_ACTIONS, N_CHANNELS, VEC_DIM, Config, food_for_size
from ..maze.generator import Maze, Pos, generate, multi_bfs, place_food, place_rat_and_button, tour_length


class MazeEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        config: Config | None = None,
        size: tuple[int, int, int] = (7, 7, 1),
        render_mode: str | None = None,
    ):
        super().__init__()
        self.cfg = config or Config()
        self.size = tuple(size)
        self.render_mode = render_mode
        r = self.cfg.view_radius
        self.view_shape = (N_CHANNELS, 3, 2 * r + 1, 2 * r + 1)
        self.observation_space = spaces.Dict(
            {
                "view": spaces.Box(0.0, 1.0, self.view_shape, dtype=np.float32),
                "vec": spaces.Box(-1.0, 1.0, (VEC_DIM,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.maze: Maze | None = None

    # ------------------------------------------------------------------ API
    def set_size(self, size: tuple[int, int, int]) -> None:
        """Muda o tamanho do labirinto a partir do próximo reset."""
        self.size = tuple(size)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "size" in options:
            self.size = tuple(options["size"])
        w, d, f = self.size
        cfg = self.cfg
        self.maze = generate(w, d, f, self.np_random, cfg.braid, cfg.vertical_weight)
        self.rat, self.button, self.direct = place_rat_and_button(
            self.maze, self.np_random, cfg.min_button_frac
        )
        n_food = cfg.food_count if cfg.food_count is not None else food_for_size(self.size)
        self.food: list[Pos] = place_food(self.maze, self.rat, self.button, n_food, self.np_random,
                                          cfg.min_food_detour)
        self.food_total = len(self.food)
        self.optimal = tour_length(self.maze, self.rat, self.food, self.button)
        self.dist_to_button = self.maze.bfs(self.button)
        self._update_smell_target()
        self.step_limit = cfg.step_limit_factor * self.maze.n_open()
        self.steps = 0
        self.wall_hits = 0
        self.last_action = -1
        self.room_reward = 0.0
        self._build_padded()
        self._visit(self.rat)
        return self._obs(), self._info(found=False, hit_wall=False)

    def step(self, action: int):
        assert self.maze is not None, "chame reset() antes de step()"
        action = int(action)
        cfg = self.cfg
        self.steps += 1
        self.last_action = action
        reward = cfg.r_step
        target = self.maze.move(self.rat, action)
        hit_wall = target is None
        if hit_wall:
            reward += cfg.r_wall
            self.wall_hits += 1
        else:
            self.rat = target
            if self._visits_at(self.rat) == 0:
                reward += cfg.r_new_cell
            self._visit(self.rat)
        ate = self.rat in self.food
        if ate:
            self.food.remove(self.rat)
            reward += cfg.r_food
            z, y, x = np.asarray(self.rat) + self._off
            self._food_padded[z, y, x] = 0.0
            if not self.food:
                self._static[1] *= 2.0  # botão liberado: 0,5 -> 1
            self._update_smell_target()
        found = self.rat == self.button and not self.food
        if found:
            reward += cfg.r_button
        terminated = found
        truncated = (not found) and self.steps >= self.step_limit
        self.room_reward += reward
        return self._obs(), float(reward), terminated, truncated, self._info(found, hit_wall, ate)

    def render(self):
        if self.render_mode == "ansi":
            return self.ascii()
        return None

    # ------------------------------------------------------------ internals
    def _build_padded(self) -> None:
        r = self.cfg.view_radius
        g = self.maze.grid
        f, h, w = g.shape
        pad = ((1, 1), (r, r), (r, r))
        self._off = np.array([1, r, r])
        self._static = np.zeros((4, f + 2, h + 2 * r, w + 2 * r), dtype=np.float32)
        self._static[0] = np.pad(g, pad, constant_values=1)
        btn = np.zeros_like(g, dtype=np.float32)
        btn[self.button] = 1.0 if not self.food else 0.5
        food = np.zeros_like(g, dtype=np.float32)
        for f_ in self.food:
            food[f_] = 1.0
        self._food_padded = np.pad(food, pad)
        self._static[1] = np.pad(btn, pad)
        upf = self.maze.up.astype(np.float32)
        down = np.zeros_like(upf)
        down[1:] = upf[:-1]
        self._static[2] = np.pad(upf, pad)
        self._static[3] = np.pad(down, pad)
        self.visits_padded = np.zeros((f + 2, h + 2 * r, w + 2 * r), dtype=np.int32)

    @property
    def visits(self) -> np.ndarray:
        """Contagem de visitas sem o padding, shape (F, H, W)."""
        r = self.cfg.view_radius
        return self.visits_padded[1:-1, r:-r, r:-r]

    def _visits_at(self, p: Pos) -> int:
        z, y, x = np.asarray(p) + self._off
        return int(self.visits_padded[z, y, x])

    def _visit(self, p: Pos) -> None:
        z, y, x = np.asarray(p) + self._off
        self.visits_padded[z, y, x] += 1

    def _obs(self) -> dict:
        r = self.cfg.view_radius
        z, y, x = self.rat  # com offset (1, r, r), a janela começa em (z, y, x)
        sl = (slice(z, z + 3), slice(y, y + 2 * r + 1), slice(x, x + 2 * r + 1))
        view = np.empty(self.view_shape, dtype=np.float32)
        s = self._static
        view[0] = s[0][sl]
        view[1] = np.minimum(self.visits_padded[sl], self.cfg.visit_cap) / self.cfg.visit_cap
        view[2] = s[1][sl]
        view[3] = s[2][sl]
        view[4] = s[3][sl]
        view[5] = self._food_padded[sl]

        vec = np.zeros(VEC_DIM, dtype=np.float32)
        if self.last_action >= 0:
            vec[self.last_action] = 1.0
        if self.cfg.smell:
            vec[N_ACTIONS:N_ACTIONS + 7] = self._smell()
        vec[-2] = len(self.food) / max(1, self.food_total)
        vec[-1] = 0.0 if self.food else 1.0
        return {"view": view, "vec": vec}

    def _update_smell_target(self) -> None:
        self.smell_dist = multi_bfs(self.maze, self.food) if self.food else self.dist_to_button
        self.dmax = max(1, int(self.smell_dist.max()))

    def _smell(self) -> np.ndarray:
        d = self.smell_dist
        cur = int(d[self.rat])
        out = np.zeros(7, dtype=np.float32)
        out[0] = 1.0 - cur / (self.dmax + 1)
        for a in range(N_ACTIONS):
            q = self.maze.move(self.rat, a)
            if q is not None:
                out[1 + a] = float(cur - int(d[q]))
        noise = self.np_random.normal(0.0, self.cfg.smell_noise, size=7).astype(np.float32)
        return np.clip(out + noise, -1.0, 1.0)

    def _info(self, found: bool, hit_wall: bool, ate: bool = False) -> dict:
        return {
            "found": found,
            "hit_wall": hit_wall,
            "ate": ate,
            "food_left": len(self.food),
            "food_total": self.food_total,
            "steps": self.steps,
            "optimal": self.optimal,
            "step_limit": self.step_limit,
            "size": self.size,
        }

    def ascii(self) -> str:
        """Um bloco de texto por andar: # parede, . chão, R rato, B botão, ^ v escadas."""
        g = self.maze.grid
        up = self.maze.up
        blocks = []
        for z in range(g.shape[0]):
            lines = [f"andar {z}"]
            for y in range(g.shape[1]):
                row = []
                for x in range(g.shape[2]):
                    p = (z, y, x)
                    if p == self.rat:
                        ch = "R"
                    elif p == self.button:
                        ch = "B" if not self.food else "b"
                    elif p in self.food:
                        ch = "C"
                    elif g[p]:
                        ch = "#"
                    elif up[p] and z > 0 and up[z - 1, y, x]:
                        ch = "X"
                    elif up[p]:
                        ch = "^"
                    elif z > 0 and up[z - 1, y, x]:
                        ch = "v"
                    else:
                        ch = "."
                    row.append(ch)
                lines.append("".join(row))
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)
