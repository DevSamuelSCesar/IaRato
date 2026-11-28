import math

import numpy as np

from ratmaze.config import Config
from ratmaze.training.trainer import Curriculum, Trainer


def small_cfg(**kw):
    base = dict(buffer_size=2000, warmup=64, batch_size=16, eps_decay_steps=500)
    base.update(kw)
    return Config(**base)


def test_trainer_roda_e_treina():
    t = Trainer(small_cfg(levels=((3, 3, 1), (3, 3, 2))), seed=0)
    t.run_rooms(5)
    assert len(t.history) == 5
    assert t.agent.updates > 0
    assert all(r["optimal"] >= 1 for r in t.history)


def test_demo_nao_treina():
    t = Trainer(small_cfg(), seed=0)
    t.mode = "demo"
    for _ in range(50):
        t.step()
    assert t.agent.train_steps == 0 and len(t.agent.buffer) == 0


def test_curriculo_sobe_de_nivel():
    cfg = Config(advance_window=3, advance_ratio=2.0)
    c = Curriculum(cfg)
    assert not c.record(0, 1.5)
    assert not c.record(0, 1.5)
    assert c.record(0, 1.5)
    assert c.level == 1 and c.size == cfg.levels[1]
    assert not c.record(0, 1.0)  # sala de nível antigo não conta


def test_curriculo_sorteia_niveis_antigos():
    c = Curriculum(Config(old_level_frac=0.2))
    c.level = 3
    rng = np.random.default_rng(0)
    picks = [c.pick_level(rng) for _ in range(2000)]
    frac_old = np.mean([p < 3 for p in picks])
    assert 0.15 < frac_old < 0.25


def test_checkpoint_ida_e_volta(tmp_path):
    t = Trainer(small_cfg(), seed=0)
    t.run_rooms(3)
    t.curriculum.level = 2
    p = t.save(tmp_path / "brain.pt", with_buffer=True)
    t2 = Trainer(small_cfg(), seed=99)
    t2.load(p)
    assert t2.room == 3 and t2.curriculum.level == 2
    assert t2.agent.train_steps == t.agent.train_steps
    assert len(t2.agent.buffer) == len(t.agent.buffer)
    obs = t.obs
    assert np.allclose(t.agent.q_values(obs), t2.agent.q_values(obs))
    assert len(t2.history) == 3 and not math.isnan(t2.history[0]["ratio"])
