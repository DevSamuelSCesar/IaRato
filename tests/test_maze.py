import numpy as np
import pytest

from ratmaze.maze import generate, place_rat_and_button

SIZES = [(7, 7, 1), (7, 7, 3), (5, 9, 4), (3, 3, 2)]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("braid", [0.0, 0.3])
def test_todo_chao_alcancavel(size, braid):
    rng = np.random.default_rng(1)
    for _ in range(5):
        maze = generate(*size, rng, braid=braid)
        start = maze.cell_centers()[0]
        dist = maze.bfs(start)
        floor = maze.grid == 0
        assert (dist[floor] >= 0).all(), "há chão inalcançável"
        assert (dist[~floor] == -1).all()


def test_multiandar_tem_escadas_e_alcanca_todos_andares():
    rng = np.random.default_rng(2)
    maze = generate(7, 7, 4, rng)
    assert maze.up[:-1].any()
    assert not maze.up[-1].any(), "não pode haver escada saindo do último andar"
    dist = maze.bfs(maze.cell_centers()[0])
    for z in range(4):
        assert (dist[z][maze.grid[z] == 0] >= 0).all()


def test_escadas_ligam_chao_a_chao():
    rng = np.random.default_rng(3)
    maze = generate(7, 7, 3, rng)
    zs, ys, xs = np.nonzero(maze.up)
    for z, y, x in zip(zs, ys, xs, strict=True):
        assert maze.grid[z, y, x] == 0 and maze.grid[z + 1, y, x] == 0


def test_mesma_seed_mesmo_labirinto():
    a = generate(9, 9, 3, np.random.default_rng(42), braid=0.2)
    b = generate(9, 9, 3, np.random.default_rng(42), braid=0.2)
    assert np.array_equal(a.grid, b.grid) and np.array_equal(a.up, b.up)
    c = generate(9, 9, 3, np.random.default_rng(43), braid=0.2)
    assert not (np.array_equal(a.grid, c.grid) and np.array_equal(a.up, c.up))


def test_braid_cria_ciclos():
    # mesma seed => mesmo DFS; o braid só pode abrir paredes a mais (ciclos)
    extra = 0
    for s in range(10):
        perfect = generate(9, 9, 1, np.random.default_rng(s), braid=0.0)
        braided = generate(9, 9, 1, np.random.default_rng(s), braid=0.3)
        diff = int((braided.grid == 0).sum() - (perfect.grid == 0).sum())
        assert diff >= 0
        extra += diff
    assert extra > 0


@pytest.mark.parametrize("size", SIZES)
def test_botao_em_chao_e_distancia_minima(size):
    rng = np.random.default_rng(7)
    for _ in range(10):
        maze = generate(*size, rng)
        rat, button, opt = place_rat_and_button(maze, rng, 0.5)
        assert maze.grid[button] == 0 and maze.grid[rat] == 0
        dist = maze.bfs(rat)
        dmax = max(dist[c] for c in maze.cell_centers())
        assert opt == dist[button]
        assert opt >= 0.5 * dmax and opt >= 1
