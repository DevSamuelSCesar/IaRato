"""Gerador de labirinto 3D: recursive backtracker (DFS) + braid + BFS.

Representação:
  grid[z, y, x]  -> 1 parede, 0 chão. Shape (andares, 2*prof+1, 2*larg+1).
  up[z, y, x]    -> True se há passagem vertical (escada/poço) de (z,y,x) para (z+1,y,x).
Células do labirinto ficam nas coordenadas ímpares (2*cy+1, 2*cx+1).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

# Ações: 0 norte, 1 sul, 2 leste, 3 oeste, 4 subir, 5 descer  -> (dz, dy, dx)
MOVES: tuple[tuple[int, int, int], ...] = (
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (0, 0, -1),
    (1, 0, 0),
    (-1, 0, 0),
)

Pos = tuple[int, int, int]


@dataclass
class Maze:
    grid: np.ndarray  # (F, H, W) uint8
    up: np.ndarray  # (F, H, W) bool
    cells: tuple[int, int, int]  # (largura, profundidade, andares) em células

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.grid.shape  # type: ignore[return-value]

    def is_open(self, p: Pos) -> bool:
        z, y, x = p
        f, h, w = self.grid.shape
        return 0 <= z < f and 0 <= y < h and 0 <= x < w and self.grid[z, y, x] == 0

    def move(self, p: Pos, action: int) -> Pos | None:
        """Destino da ação, ou None se bloqueada (parede ou sem passagem vertical)."""
        z, y, x = p
        dz, dy, dx = MOVES[action]
        if dz == 1:
            return (z + 1, y, x) if self.up[z, y, x] else None
        if dz == -1:
            return (z - 1, y, x) if z > 0 and self.up[z - 1, y, x] else None
        q = (z, y + dy, x + dx)
        return q if self.is_open(q) else None

    def neighbors(self, p: Pos):
        for a in range(len(MOVES)):
            q = self.move(p, a)
            if q is not None:
                yield a, q

    def bfs(self, start: Pos) -> np.ndarray:
        """Distância em passos de `start` a toda célula aberta (-1 = inalcançável/parede)."""
        dist = np.full(self.grid.shape, -1, dtype=np.int32)
        dist[start] = 0
        dq = deque([start])
        while dq:
            p = dq.popleft()
            d = dist[p] + 1
            for _, q in self.neighbors(p):
                if dist[q] < 0:
                    dist[q] = d
                    dq.append(q)
        return dist

    def cell_centers(self) -> list[Pos]:
        f, h, w = self.grid.shape
        return [(z, y, x) for z in range(f) for y in range(1, h, 2) for x in range(1, w, 2)]

    def n_open(self) -> int:
        return int((self.grid == 0).sum())


def generate(
    width: int,
    depth: int,
    floors: int,
    rng: np.random.Generator,
    braid: float = 0.0,
    vertical_weight: float = 0.35,
) -> Maze:
    H, W = 2 * depth + 1, 2 * width + 1
    grid = np.ones((floors, H, W), dtype=np.uint8)
    up = np.zeros((floors, H, W), dtype=bool)
    visited = np.zeros((floors, depth, width), dtype=bool)

    def center(c: Pos) -> Pos:
        return (c[0], 2 * c[1] + 1, 2 * c[2] + 1)

    def carve(a: Pos, b: Pos) -> None:
        grid[center(b)] = 0
        if a[0] != b[0]:
            z = min(a[0], b[0])
            up[z, 2 * a[1] + 1, 2 * a[2] + 1] = True
        else:
            grid[a[0], a[1] + b[1] + 1, a[2] + b[2] + 1] = 0

    start = (int(rng.integers(floors)), int(rng.integers(depth)), int(rng.integers(width)))
    visited[start] = True
    grid[center(start)] = 0
    stack = [start]
    while stack:
        cz, cy, cx = stack[-1]
        opts: list[Pos] = []
        weights: list[float] = []
        for dz, dy, dx in MOVES:
            n = (cz + dz, cy + dy, cx + dx)
            if 0 <= n[0] < floors and 0 <= n[1] < depth and 0 <= n[2] < width and not visited[n]:
                opts.append(n)
                weights.append(vertical_weight if dz else 1.0)
        if not opts:
            stack.pop()
            continue
        p = np.asarray(weights) / sum(weights)
        nxt = opts[int(rng.choice(len(opts), p=p))]
        carve((cz, cy, cx), nxt)
        visited[nxt] = True
        stack.append(nxt)

    maze = Maze(grid, up, (width, depth, floors))
    if braid > 0:
        _braid(maze, rng, braid)
    return maze


def _braid(maze: Maze, rng: np.random.Generator, prob: float) -> None:
    """Abre parede em becos sem saída (com probabilidade `prob`) para criar ciclos."""
    grid = maze.grid
    f, h, w = grid.shape
    centers = maze.cell_centers()
    order = rng.permutation(len(centers))
    for i in order:
        p = centers[i]
        if sum(1 for _ in maze.neighbors(p)) != 1 or rng.random() >= prob:
            continue
        z, y, x = p
        walls = []
        for dy, dx in ((-1, 0), (1, 0), (0, 1), (0, -1)):
            wy, wx = y + dy, x + dx
            ny, nx = y + 2 * dy, x + 2 * dx
            if 0 < ny < h and 0 < nx < w and grid[z, wy, wx] == 1:
                walls.append((z, wy, wx))
        if walls:
            grid[walls[int(rng.integers(len(walls)))]] = 0


def multi_bfs(maze: Maze, sources) -> np.ndarray:
    """Distância de cada célula até a fonte mais próxima (BFS com várias origens)."""
    dist = np.full(maze.grid.shape, -1, dtype=np.int32)
    dq = deque()
    for s in sources:
        dist[s] = 0
        dq.append(s)
    while dq:
        p = dq.popleft()
        d = dist[p] + 1
        for _, q in maze.neighbors(p):
            if dist[q] < 0:
                dist[q] = d
                dq.append(q)
    return dist


def place_food(
    maze: Maze, rat: Pos, button: Pos, n: int, rng: np.random.Generator, min_detour: int = 4
) -> list[Pos]:
    """Sorteia `n` comidas em células FORA do melhor caminho rato->botão.

    Uma célula conta como fora do caminho se passar por ela custa >= `min_detour` passos a mais
    que o caminho ótimo. Se não houver células suficientes, o desvio mínimo vai diminuindo.
    """
    if n <= 0:
        return []
    d_r = maze.bfs(rat)
    d_b = maze.bfs(button)
    opt = int(d_r[button])
    centers = [c for c in maze.cell_centers() if c != rat and c != button]
    detour = np.array([d_r[c] + d_b[c] - opt for c in centers])
    need = min_detour
    while need > 0:
        cands = [c for c, dt in zip(centers, detour, strict=True) if dt >= need]
        if len(cands) >= n:
            break
        need -= 1
    else:
        cands = [c for c, dt in zip(centers, detour, strict=True) if dt > 0] or centers
    idx = rng.choice(len(cands), size=min(n, len(cands)), replace=False)
    return [cands[int(i)] for i in idx]


def tour_length(maze: Maze, rat: Pos, food: list[Pos], button: Pos) -> int:
    """Menor nº de passos para pegar todas as comidas (em qualquer ordem) e depois o botão."""
    from itertools import permutations

    pts = [rat, *food]
    dists = {p: maze.bfs(p) for p in pts}
    best = None
    for order in permutations(food):
        cur, total = rat, 0
        for f in order:
            total += int(dists[cur][f])
            cur = f
        total += int(dists[cur][button])
        best = total if best is None else min(best, total)
    return int(dists[rat][button]) if best is None else best


def place_rat_and_button(
    maze: Maze, rng: np.random.Generator, min_frac: float = 0.5
) -> tuple[Pos, Pos, int]:
    """Sorteia rato e botão (em centros de célula). Retorna (rato, botão, distância ótima)."""
    centers = maze.cell_centers()
    rat = centers[int(rng.integers(len(centers)))]
    dist = maze.bfs(rat)
    dists = np.array([dist[c] for c in centers])
    dmax = int(dists.max())
    if dmax == 0:  # labirinto de 1 célula
        return rat, rat, 0
    cands = [c for c, d in zip(centers, dists, strict=True) if d >= max(1, min_frac * dmax)]
    button = cands[int(rng.integers(len(cands)))]
    return rat, button, int(dist[button])
