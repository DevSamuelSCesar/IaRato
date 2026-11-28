import numpy as np
from gymnasium.utils.env_checker import check_env

from ratmaze.agent.baselines import evaluate
from ratmaze.config import Config
from ratmaze.env import MazeEnv


def test_env_checker():
    check_env(MazeEnv(size=(5, 5, 2)), skip_render_check=True)


def _blocked_action(env, vertical=False):
    actions = (4, 5) if vertical else (0, 1, 2, 3)
    for a in actions:
        if env.maze.move(env.rat, a) is None:
            return a
    return None


def test_bater_na_parede_nao_move():
    env = MazeEnv(size=(7, 7, 1))
    for seed in range(20):
        env.reset(seed=seed)
        a = _blocked_action(env)
        if a is None:
            continue
        before = env.rat
        _, r, *_ , info = env.step(a)
        assert env.rat == before and info["hit_wall"]
        assert np.isclose(r, env.cfg.r_step + env.cfg.r_wall)
        return
    raise AssertionError("nenhuma parede encontrada")


def test_subir_sem_passagem_nao_move():
    env = MazeEnv(size=(5, 5, 3))
    env.reset(seed=0)
    a = _blocked_action(env, vertical=True)
    assert a is not None  # num andar só uma escada por célula; descer/subir costuma estar bloqueado
    before = env.rat
    *_, info = env.step(a)
    assert env.rat == before and info["hit_wall"]


def test_achar_botao_encerra_com_mais_um():
    env = MazeEnv(Config(food_count=0), size=(5, 5, 2))
    env.reset(seed=3)
    # segue o caminho ótimo usando a distância ao botão
    total = 0.0
    for _ in range(env.optimal):
        d = env.dist_to_button
        a = next(a for a, q in env.maze.neighbors(env.rat) if d[q] == d[env.rat] - 1)
        _, r, term, trunc, info = env.step(a)
        total += r
    assert term and not trunc and info["found"]
    assert r > 0.9
    assert env.steps == env.optimal


def test_limite_de_passos_trunca():
    env = MazeEnv(size=(3, 3, 1))
    env.reset(seed=0)
    a = _blocked_action(env)
    for _ in range(env.step_limit):
        *_, term, trunc, _ = env.step(a)
        if trunc:
            break
    assert trunc and not term


def test_olfato_aponta_para_o_botao_e_desliga():
    env = MazeEnv(Config(smell_noise=0.0), size=(7, 7, 2))
    obs, _ = env.reset(seed=1)
    smell = obs["vec"][6:13]
    best = int(np.argmax(smell[1:]))
    q = env.maze.move(env.rat, best)
    assert q is not None and env.smell_dist[q] < env.smell_dist[env.rat]
    env2 = MazeEnv(Config(smell=False), size=(7, 7, 2))
    obs2, _ = env2.reset(seed=1)
    assert not obs2["vec"][6:13].any()


def test_observacao_centrada_no_rato():
    env = MazeEnv(size=(7, 7, 2))
    obs, _ = env.reset(seed=4)
    v = obs["view"]
    assert v.shape == (6, 3, 7, 7)
    assert v[0, 1, 3, 3] == 0  # rato está em chão
    assert v[1, 1, 3, 3] > 0  # e já visitou a própria célula


def test_baselines_dfs_melhor_que_aleatorio():
    rnd = evaluate("aleatorio", (7, 7, 2), n_rooms=20, seed=0)
    dfs = evaluate("dfs", (7, 7, 2), n_rooms=20, seed=0)
    assert dfs["success"] == 1.0
    assert dfs["mean_steps"] < rnd["mean_steps"]


def _walk_to(env, target):
    """Anda pelo caminho mais curto até `target`. Retorna o último resultado de step."""
    d = env.maze.bfs(target)
    out = None
    while env.rat != target:
        a = next(a for a, q in env.maze.neighbors(env.rat) if d[q] == d[env.rat] - 1)
        out = env.step(a)
    return out


def test_comida_fora_do_melhor_caminho():
    env = MazeEnv(size=(7, 7, 2))
    for seed in range(15):
        env.reset(seed=seed)
        assert env.food_total == 3 and len(set(env.food)) == 3
        d_r, d_b = env.maze.bfs(env.rat), env.maze.bfs(env.button)
        for f in env.food:
            assert env.maze.grid[f] == 0 and f not in (env.rat, env.button)
            assert d_r[f] + d_b[f] > env.direct, "comida no melhor caminho"
        assert env.optimal >= env.direct


def test_botao_so_funciona_depois_de_comer_tudo():
    env = MazeEnv(size=(7, 7, 1))
    env.reset(seed=2)
    assert env.food_total == 2
    _, _, term, _, info = _walk_to(env, env.button)
    assert not term and not info["found"], "botão não pode funcionar com comida sobrando"
    while env.food:
        _, r, term, _, info = _walk_to(env, env.food[0])
        assert info["ate"] and not term and r > 0.2
    assert info["food_left"] == 0
    obs = env._obs()
    assert obs["vec"][-1] == 1.0 and obs["vec"][-2] == 0.0
    _, r, term, _, info = _walk_to(env, env.button)
    assert term and info["found"] and r > 0.9


def test_comida_aparece_na_observacao():
    env = MazeEnv(Config(view_radius=6), size=(3, 3, 1))  # janela 13x13 cobre a grade 7x7
    obs, _ = env.reset(seed=0)
    total = env.food_total
    assert obs["view"][5].sum() == 2
    assert obs["vec"][-2] == 1.0 and obs["vec"][-1] == 0.0
    assert total == 2
