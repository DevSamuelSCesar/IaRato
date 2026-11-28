"""Janela principal: o hamster no labirinto 3D, um minimapa no canto e controles simples.

O aprendizado continua acontecendo em segundo plano, mas nada técnico aparece na tela:
quem assiste só vê o hamster procurando o botão e ficando melhor com o tempo.
"""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QAction, QGuiApplication, QIcon, QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QToolBar,
    QWidget,
)

from ..config import Config, default_save_path
from .floor_view import FloorView
from .worker import DEFAULT_SPEED, SPEEDS, TrainerWorker

log = logging.getLogger("ratmaze")

CAMERAS = [("Seguir o hamster", "seguir"), ("Em cima do hamster", "cima"), ("Labirinto inteiro", "geral")]

STYLE = """
QMainWindow, QWidget { background: #1c212e; color: #eef1f6; font-family: 'Segoe UI'; font-size: 13px; }
QToolBar { background: #232a3a; border: 0; spacing: 8px; padding: 6px 10px; }
QToolBar QLabel, QToolBar > QWidget { background: transparent; }
QToolButton { padding: 6px 14px; border-radius: 8px; background: #2d3547; }
QToolButton:hover { background: #3a4560; }
QToolButton:checked { background: #e8954a; color: #1c212e; }
QComboBox { background: #2d3547; border: 0; padding: 5px 12px; border-radius: 8px; min-width: 110px; }
QComboBox QAbstractItemView { background: #2d3547; selection-background-color: #e8954a; }
QStatusBar { background: #232a3a; }
"""


def setup_logging() -> Path:
    log_dir = default_save_path().parent
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "ratmaze.log"
    handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    return path


def opengl_available() -> bool:
    """Testa criar um contexto OpenGL antes de montar a vista 3D."""
    if os.environ.get("RATMAZE_NO_GL"):
        return False
    try:
        ctx = QOpenGLContext()
        if not ctx.create():
            return False
        surf = QOffscreenSurface()
        surf.create()
        ok = ctx.makeCurrent(surf)
        if ok:
            fmt = ctx.format()
            ok = (fmt.majorVersion(), fmt.minorVersion()) >= (2, 0)
            ctx.doneCurrent()
        return bool(ok)
    except Exception:  # noqa: BLE001
        log.exception("teste de OpenGL falhou")
        return False


class Stage(QWidget):
    """Vista principal com o minimapa e o aviso de 'achou!' por cima."""

    def __init__(self, main: QWidget, minimap: FloorView | None):
        super().__init__()
        self.main = main
        self.minimap = minimap
        main.setParent(self)
        if minimap is not None:
            minimap.setParent(self)
            minimap.raise_()
        self.banner = QLabel("", self)
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setStyleSheet("background: rgb(35,42,58); color: #ffd27a; border: 2px solid #e8954a;"
                                  "border-radius: 18px; padding: 12px 34px; font-size: 30px; font-weight: 700;")
        self.banner.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.banner.hide()

    def resizeEvent(self, _e) -> None:
        self.main.setGeometry(self.rect())
        if self.minimap is not None:
            side = max(170, min(280, int(min(self.width(), self.height()) * 0.30)))
            self.minimap.setGeometry(self.width() - side - 16, 16, side, side + 18)
        self._place_banner()

    def _place_banner(self) -> None:
        self.banner.adjustSize()
        self.banner.move((self.width() - self.banner.width()) // 2, int(self.height() * 0.12))

    def show_banner(self, text: str, ms: int) -> None:
        self.banner.setText(text)
        self._place_banner()
        self.banner.show()
        self.banner.raise_()
        QTimer.singleShot(ms, self.banner.hide)


class MainWindow(QMainWindow):
    def __init__(self, brain: Path, no_3d: bool = False, smell: bool = True):
        super().__init__()
        self.setWindowTitle("Hamster no Labirinto")
        self.resize(1400, 880)
        cfg = Config(smell=smell)
        self.found = 0

        self.view3d = None
        if not no_3d and opengl_available():
            try:
                from .maze_view3d import MazeView3D

                self.view3d = MazeView3D()
            except Exception:  # noqa: BLE001
                log.exception("vista 3D indisponível")
                self.view3d = None
        if self.view3d is not None:
            self.minimap = FloorView(overlay=True)
            self.stage = Stage(self.view3d, self.minimap)
        else:
            self.minimap = FloorView()
            self.stage = Stage(self.minimap, None)
        self.setCentralWidget(self.stage)

        self._build_toolbar()
        self.status = QLabel("Preparando o labirinto…")
        self.status.setStyleSheet("padding: 2px 8px; color: #c9d1e0;")
        self.statusBar().addWidget(self.status, 1)
        self.score = QLabel("")
        self.score.setStyleSheet("padding: 2px 8px; color: #ffd27a; font-weight: 600;")
        self.statusBar().addPermanentWidget(self.score)

        # ---- o aprendizado roda numa thread separada; a tela só recebe posições
        self.thread = QThread(self)
        self.worker = TrainerWorker(brain, smell=smell, cfg=cfg)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.state.connect(self.on_state)
        self.worker.celebrate.connect(self.on_celebrate)
        self.worker.history_loaded.connect(self.on_history)
        self.worker.error.connect(self.on_error)
        self.worker.finished.connect(self.thread.quit)
        self._pending_state = None
        self._unlock_shown = None
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._flush_state)
        self._ui_timer.start(33)
        self._flash_timer = QTimer(self)
        self._flash_timer.timeout.connect(self._flash_step)
        if self.view3d is not None:
            self.view3d.set_step_time(0.95 / SPEEDS[DEFAULT_SPEED][1])
        self.thread.start()

    # ------------------------------------------------------------- toolbar
    def _build_toolbar(self) -> None:
        tb = QToolBar("Controles")
        tb.setMovable(False)
        self.addToolBar(tb)

        self.act_play = QAction("⏸  Pausar", self)
        self.act_play.setCheckable(True)
        self.act_play.setShortcut("Space")
        self.act_play.toggled.connect(self.on_pause)
        tb.addAction(self.act_play)

        tb.addWidget(QLabel("  Velocidade"))
        self.speed = QComboBox()
        for label, _ in SPEEDS:
            self.speed.addItem(label)
        self.speed.setCurrentIndex(DEFAULT_SPEED)
        self.speed.currentIndexChanged.connect(self.on_speed)
        tb.addWidget(self.speed)

        act_new = QAction("🔄  Novo labirinto", self)
        act_new.setShortcut("N")
        act_new.triggered.connect(lambda: self.worker.send("new_room"))
        tb.addAction(act_new)

        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)

        if self.view3d is not None:
            tb.addWidget(QLabel("🎥  Câmera"))
            self.camera = QComboBox()
            for label, _ in CAMERAS:
                self.camera.addItem(label)
            self.camera.currentIndexChanged.connect(lambda i: self.view3d.set_camera_mode(CAMERAS[i][1]))
            tb.addWidget(self.camera)
            act_map = QAction("🗺  Mapa", self)
            act_map.setCheckable(True)
            act_map.setChecked(True)
            act_map.toggled.connect(self.minimap.setVisible)
            tb.addAction(act_map)

    # ------------------------------------------------------------ slots
    def on_speed(self, i: int) -> None:
        sps = SPEEDS[i][1]
        self.worker.send("speed", sps)
        if self.view3d is not None:
            self.view3d.set_step_time(0.95 / sps)

    def on_pause(self, paused: bool) -> None:
        self.act_play.setText("▶  Continuar" if paused else "⏸  Pausar")
        self.worker.send("pause", paused)
        self.status.setText("Pausado" if paused else "Procurando o botão…")

    def on_history(self, history: list) -> None:
        self.found = sum(1 for r in history if r.get("success"))
        self._update_score()

    def _update_score(self) -> None:
        self.score.setText(f"🔴 Botões encontrados: {self.found}" if self.found else "")

    def on_state(self, s: dict) -> None:
        # junta os passos que chegaram desde o último quadro: a animação percorre todos eles
        prev = self._pending_state
        if prev is not None and prev["room_id"] != s["room_id"]:
            self._flush_state()  # labirinto novo: desenha o anterior antes
            prev = None
        if prev is not None:
            if "grid" in prev and "grid" not in s:
                s = {**s, "grid": prev["grid"], "up": prev["up"]}
            s["path"] = prev["path"] + [s["rat"]]
        else:
            s["path"] = [s["rat"]]
        self._pending_state = s

    def _flush_state(self) -> None:
        s = self._pending_state
        if s is None:
            return
        self._pending_state = None
        if self.view3d is not None:
            self.view3d.update_state(s, s["path"])
        self.minimap.update_state(s)
        if not self.act_play.isChecked():
            floors = s["size"][2]
            where = f"Andar {s['rat'][0] + 1} de {floors} · " if floors > 1 else ""
            left = len(s.get("food", []))
            if left:
                what = f"Falta{'m' if left > 1 else ''} {left} comida{'s' if left > 1 else ''} antes do botão"
            else:
                what = "Comeu tudo! Agora é só apertar o botão"
            self.status.setText(f"{where}{what}")
            if left == 0 and s.get("food_total") and self._unlock_shown != s["room_id"]:
                self._unlock_shown = s["room_id"]
                self.stage.show_banner("🥕  Comeu tudo! Agora o botão", 1300)


    def on_celebrate(self, rec: dict) -> None:
        self._flush_state()
        self.found += 1
        self._update_score()
        if self.view3d is not None:
            self.view3d.celebrate()
        QTimer.singleShot(250, lambda: self.stage.show_banner("🎉  Achou o botão!", 1500))
        self.status.setText("Achou! Preparando o próximo labirinto…")
        self._flash_n = 0
        self._flash_timer.start(30)

    def _flash_step(self) -> None:
        self._flash_n += 1
        t = self._flash_n / 30
        self.minimap.flash = max(0.0, 1 - t) * (1 if self._flash_n % 6 < 3 else 0.3)
        self.minimap.update()
        if t >= 1:
            self._flash_timer.stop()
            self.minimap.flash = 0.0

    def on_error(self, tb: str) -> None:
        log.error(tb)
        QMessageBox.critical(self, "Ops", "Algo deu errado. Os detalhes estão em ~/.ratmaze/ratmaze.log")

    def closeEvent(self, event) -> None:
        self.worker.send("stop")
        self.thread.quit()
        if not self.thread.wait(15000):
            log.warning("worker não terminou a tempo")
        super().closeEvent(event)


def run_app(brain: Path | None = None, no_3d: bool = False, smell: bool = True) -> int:
    log_path = setup_logging()
    brain = Path(brain or default_save_path())
    fmt = QSurfaceFormat()
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Hamster no Labirinto")
    icon = Path(__file__).resolve().parents[1] / "assets" / "icon.png"
    if icon.exists():
        app.setWindowIcon(QIcon(str(icon)))
    app.setStyleSheet(STYLE)
    log.info("iniciando; cérebro=%s log=%s", brain, log_path)
    win = MainWindow(brain, no_3d=no_3d, smell=smell)
    win.show()
    return app.exec()
