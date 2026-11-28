"""QThread que roda o Trainer. A UI manda comandos por fila e recebe estado por sinais.

Nada de UI entra no núcleo: o worker é a única ponte.
"""

from __future__ import annotations

import logging
import queue
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, Signal, Slot

from ..config import Config
from ..training.trainer import Trainer

log = logging.getLogger(__name__)

# (rótulo, passos por segundo; None = turbo sem render)
SPEEDS: list[tuple[str, float | None]] = [
    ("Devagar", 2.5),
    ("Normal", 5),
    ("Rápido", 12),
    ("Muito rápido", 40),
]
DEFAULT_SPEED = 1
CELEBRATE_SECONDS = 1.7


def snapshot(trainer: Trainer, env=None, include_maze: bool = False) -> dict:
    env = env or trainer.env
    s = {
        "room_id": trainer.room_id,
        "rat": env.rat,
        "button": env.button,
        "visits": env.visits.copy(),
        "steps": env.steps,
        "optimal": env.optimal,
        "step_limit": env.step_limit,
        "size": env.size,
        "level": trainer.curriculum.level,
        "room_level": trainer.room_level,
        "epsilon": trainer.agent.epsilon() if trainer.mode == "train" else 0.0,
        "loss": trainer.agent.last_loss,
        "mode": trainer.mode,
        "rooms_done": trainer.room,
        "train_steps": trainer.agent.train_steps,
        "view_radius": trainer.cfg.view_radius,
        "food": list(env.food),
        "food_total": env.food_total,
        "levels": trainer.cfg.levels,
    }
    if include_maze:
        s["grid"] = env.maze.grid.copy()
        s["up"] = env.maze.up.copy()
    return s


class TrainerWorker(QObject):
    state = Signal(object)  # snapshot do passo
    room_done = Signal(object)  # registro da sala
    history_loaded = Signal(object)  # histórico inteiro (ao carregar cérebro)
    celebrate = Signal(object)  # sala resolvida (efeito visual)
    message = Signal(str)
    error = Signal(str)
    finished = Signal()

    def __init__(self, brain_path: Path, smell: bool = True, cfg: Config | None = None):
        super().__init__()
        self.brain_path = Path(brain_path)
        self.cfg = cfg or Config(smell=smell)
        self.cfg.smell = smell
        self.cmds: queue.Queue = queue.Queue()
        self.running = True
        self.paused = False
        self.speed = SPEEDS[DEFAULT_SPEED][1]
        self.trainer: Trainer | None = None

    # ------------------------------------------------------- comandos (thread da UI)
    def send(self, cmd: str, arg=None) -> None:
        self.cmds.put((cmd, arg))

    # -------------------------------------------------------------- loop
    @Slot()
    def run(self) -> None:
        try:
            self._run()
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            log.error(tb)
            self.error.emit(tb)
        finally:
            self.finished.emit()

    def _run(self) -> None:
        self.trainer = Trainer(self.cfg)
        t = self.trainer
        if self.brain_path.exists():
            try:
                t.load(self.brain_path)
                self.message.emit(f"Cérebro carregado: sala {t.room}, nível {t.curriculum.level + 1}")
            except Exception as e:  # noqa: BLE001
                self.message.emit(f"Não foi possível carregar o cérebro ({e}); começando do zero")
                log.exception("falha ao carregar %s", self.brain_path)
        self.history_loaded.emit(list(t.history))
        self.state.emit(snapshot(t, include_maze=True))

        next_step_at = time.perf_counter()
        while self.running:
            self._drain_commands()
            if not self.running:
                break
            if self.paused:
                time.sleep(0.03)
                continue
            now = time.perf_counter()
            if self.speed is not None and now < next_step_at:
                time.sleep(min(0.02, next_step_at - now))
                continue
            self._shown_room = t.room_id
            out = t.step()
            rec = out["record"]
            now = time.perf_counter()
            if self.speed is not None:
                next_step_at = max(next_step_at + 1.0 / self.speed, now - 0.1)

            if rec is not None:
                self.room_done.emit(rec)
                if out["level_up"]:
                    w, d, f = t.curriculum.size
                    self.message.emit(f"Subiu para o nível {t.curriculum.level + 1}: {w}×{d}×{f}")
                turbo = self.speed is None
                if rec["success"] and not turbo and self.speed <= 100:
                    final = snapshot(t)
                    final.update(out["final"])
                    final["room_id"] = self._shown_room  # mesma sala que está na tela
                    self.state.emit(final)
                    self.celebrate.emit(rec)
                    self._sleep_responsive(CELEBRATE_SECONDS)
                    next_step_at = time.perf_counter()
                self.state.emit(snapshot(t, include_maze=True))
                if t.cfg.autosave_every and t.room % t.cfg.autosave_every == 0 and t.mode == "train":
                    self._save(quiet=True)
                continue

            # cada passo vai para a tela (a animação percorre o trajeto inteiro, sem saltos)
            self.state.emit(snapshot(t))

        self._save(quiet=True)

    def _sleep_responsive(self, seconds: float) -> None:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end and self.running:
            time.sleep(0.02)

    def _drain_commands(self) -> None:
        t = self.trainer
        while True:
            try:
                cmd, arg = self.cmds.get_nowait()
            except queue.Empty:
                return
            try:
                if cmd == "pause":
                    self.paused = bool(arg)
                elif cmd == "speed":
                    self.speed = arg
                elif cmd == "mode":
                    t.mode = arg
                    t.new_room()
                    self.state.emit(snapshot(t, include_maze=True))
                elif cmd == "new_room":
                    t.new_room()
                    self.state.emit(snapshot(t, include_maze=True))
                elif cmd == "smell":
                    t.cfg.smell = bool(arg)
                    self.message.emit("Olfato " + ("ligado" if arg else "desligado"))
                elif cmd == "save":
                    if arg:
                        self.brain_path = Path(arg)
                    self._save()
                elif cmd == "load":
                    t.load(Path(arg))
                    self.brain_path = Path(arg)
                    self.history_loaded.emit(list(t.history))
                    self.state.emit(snapshot(t, include_maze=True))
                    self.message.emit(f"Cérebro carregado: sala {t.room}, nível {t.curriculum.level + 1}")
                elif cmd == "stop":
                    self.running = False
            except Exception as e:  # noqa: BLE001
                log.exception("comando %s falhou", cmd)
                self.message.emit(f"Erro em '{cmd}': {e}")

    def _save(self, quiet: bool = False) -> None:
        if self.trainer is None:
            return
        try:
            p = self.trainer.save(self.brain_path)
            if not quiet:
                self.message.emit(f"Cérebro salvo em {p}")
        except Exception as e:  # noqa: BLE001
            log.exception("falha ao salvar")
            self.message.emit(f"Falha ao salvar o cérebro: {e}")
