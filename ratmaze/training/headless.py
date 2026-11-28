"""Treino headless: loga CSV por sala, gera gráfico PNG e salva o cérebro."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np

from ..config import Config
from .trainer import Trainer

CSV_FIELDS = [
    "room", "level", "current_level", "size", "steps", "optimal", "ratio", "success",
    "epsilon", "loss", "reward", "random_steps", "mode", "train_steps", "seconds",
]


def plot_history(history: list[dict], out_png: Path, levels) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rooms = np.array([r["room"] for r in history])
    steps = np.array([r["steps"] for r in history], dtype=float)
    ratio = np.array([r["ratio"] for r in history], dtype=float)
    rand = np.array([r["random_steps"] for r in history], dtype=float)
    lvl = np.array([r["current_level"] for r in history])

    def mavg(a, n=20):
        if len(a) == 0:
            return a
        c = np.cumsum(np.insert(a, 0, 0.0))
        out = np.empty_like(a)
        for i in range(len(a)):
            j = max(0, i + 1 - n)
            out[i] = (c[i + 1] - c[j]) / (i + 1 - j)
        return out

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.scatter(rooms, steps, s=6, alpha=0.3, color="#6b7280", label="passos por sala")
    ax1.plot(rooms, mavg(steps), color="#2563eb", lw=2, label="média móvel (20)")
    ax1.plot(rooms, mavg(rand), color="#dc2626", lw=1.5, ls="--", label="agente aleatório")
    ax1.set_ylabel("passos até o botão")
    ax1.set_yscale("log")
    ax1.legend(loc="upper left")
    ax2.plot(rooms, mavg(ratio), color="#059669", lw=2, label="passos ÷ ótimo (média 20)")
    ax2.axhline(2.0, color="#9ca3af", ls=":", label="limiar do currículo")
    ax2.set_ylabel("razão")
    ax2.set_xlabel("sala")
    ax2.set_yscale("log")
    for i in np.nonzero(np.diff(lvl))[0]:
        for ax in (ax1, ax2):
            ax.axvline(rooms[i + 1], color="#f59e0b", alpha=0.6, lw=1)
        w, d, f = levels[lvl[i + 1]]
        ax2.text(rooms[i + 1], ax2.get_ylim()[1], f" {w}×{d}×{f}", va="top", fontsize=8, color="#b45309")
    ax2.legend(loc="upper right")
    fig.suptitle("Rato no labirinto 3D — aprendizado")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def train_headless(
    rooms: int,
    out_dir: Path,
    cfg: Config | None = None,
    seed: int | None = 0,
    resume: Path | None = None,
    save_path: Path | None = None,
    quiet: bool = False,
) -> Trainer:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t = Trainer(cfg, seed=seed)
    if resume and Path(resume).exists():
        t.load(resume)
        print(f"retomando de {resume} (sala {t.room}, nível {t.curriculum.level})")
    csv_path = out_dir / "history.csv"
    new_file = not csv_path.exists() or not resume
    f = open(csv_path, "w" if new_file else "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
    if new_file:
        writer.writeheader()
    t0 = time.perf_counter()

    def on_room(rec, level_up):
        row = dict(rec)
        row["size"] = "x".join(map(str, rec["size"]))
        writer.writerow(row)
        if level_up:
            w, d, fl = t.curriculum.size
            print(f"  >> sala {rec['room']}: subiu para o nível {t.curriculum.level} ({w}x{d}x{fl})")
        if not quiet and rec["room"] % 25 == 0:
            s = t.summary(last=25)
            loss = rec["loss"]
            print(
                f"sala {rec['room']:5d} | nível {t.curriculum.level} {t.curriculum.size} | "
                f"passos {s['mean_steps']:7.1f} (aleatório {s['random_steps']:7.1f}) | "
                f"razão {s['mean_ratio']:5.2f} | sucesso {s['success']:.0%} | "
                f"ε {t.agent.epsilon():.2f} | perda {loss if not math.isnan(loss) else 0:.4f} | "
                f"{time.perf_counter() - t0:6.0f}s",
                flush=True,
            )
            f.flush()
        if save_path and t.cfg.autosave_every and rec["room"] % t.cfg.autosave_every == 0:
            t.save(save_path)

    try:
        t.run_rooms(rooms, on_room)
    finally:
        f.close()
        if t.history:
            try:
                plot_history(t.history, out_dir / "learning.png", t.cfg.levels)
            except ImportError:
                print("matplotlib indisponível: gráfico PNG não gerado (o CSV foi salvo)")
        if save_path:
            t.save(save_path)
    return t
