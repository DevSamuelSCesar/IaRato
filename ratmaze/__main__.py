"""Linha de comando: `python -m ratmaze [app|train|baselines]`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config, default_save_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ratmaze",
        description="Rato no labirinto 3D que aprende por reforço (Double DQN) a achar o botão.",
    )
    sub = p.add_subparsers(dest="cmd")

    a = sub.add_parser("app", help="abre a janela 3D (padrão)")
    a.add_argument("--brain", type=Path, default=default_save_path(), help="arquivo do cérebro")
    a.add_argument("--no-3d", action="store_true", help="usa só a vista 2D (sem OpenGL)")
    a.add_argument("--no-smell", action="store_true", help="começa com o olfato desligado")

    t = sub.add_parser("train", help="treino headless com log CSV e gráfico PNG")
    t.add_argument("--rooms", type=int, default=500)
    t.add_argument("--out", type=Path, default=Path("runs/latest"))
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--no-smell", action="store_true")
    t.add_argument("--resume", type=Path, default=None, help="checkpoint para continuar")
    t.add_argument("--save", type=Path, default=None, help="onde salvar o cérebro (padrão: OUT/brain.pt)")
    t.add_argument("--levels", type=str, default=None,
                   help="níveis do currículo, ex.: 7x7x1,7x7x3")

    b = sub.add_parser("baselines", help="mede agente aleatório e explorador DFS")
    b.add_argument("--size", type=str, default="7x7x1")
    b.add_argument("--rooms", type=int, default=50)
    return p


def _size(s: str) -> tuple[int, int, int]:
    w, d, f = (int(v) for v in s.lower().split("x"))
    return w, d, f


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd = args.cmd or "app"

    if cmd == "train":
        from .training.headless import train_headless

        cfg = Config(smell=not args.no_smell)
        if args.levels:
            cfg.levels = tuple(_size(s) for s in args.levels.split(","))
        save = args.save or args.out / "brain.pt"
        t = train_headless(args.rooms, args.out, cfg, seed=args.seed, resume=args.resume, save_path=save)
        print("resumo últimas 50 salas:", t.summary(50))
        print(f"log: {args.out / 'history.csv'}  gráfico: {args.out / 'learning.png'}  cérebro: {save}")
        return 0

    if cmd == "baselines":
        from .agent.baselines import evaluate

        size = _size(args.size)
        for name in ("aleatorio", "dfs"):
            r = evaluate(name, size, n_rooms=args.rooms)
            print(f"{name:10s} {size}: passos {r['mean_steps']:8.1f}  razão {r['mean_ratio']:6.2f}  "
                  f"sucesso {r['success']:.0%}")
        return 0

    from .ui.app import run_app

    brain = getattr(args, "brain", default_save_path())
    return run_app(brain=brain, no_3d=getattr(args, "no_3d", False), smell=not getattr(args, "no_smell", False))


if __name__ == "__main__":
    sys.exit(main())
