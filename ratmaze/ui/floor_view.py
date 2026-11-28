"""Minimapa 2D do andar atual (QPainter). Também é a vista principal quando não há OpenGL."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

PANEL = QColor(22, 26, 38, 215)
WALL = QColor(107, 160, 178)
FLOOR = QColor(236, 222, 196)
TRAIL = QColor(255, 214, 140)
UP = QColor(120, 200, 255)
DOWN = QColor(120, 200, 255)
HAMSTER = QColor(150, 85, 35)
BUTTON = QColor(232, 34, 40)
BUTTON_LOCKED = QColor(140, 145, 160)
FOOD = QColor(255, 140, 30)


class FloorView(QWidget):
    def __init__(self, parent=None, overlay: bool = False):
        super().__init__(parent)
        self.overlay = overlay
        self.setMinimumSize(180, 180)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, overlay)
        self.grid = None
        self.up = None
        self.state = None
        self.room_id = None
        self.flash = 0.0

    def update_state(self, s: dict) -> None:
        if "grid" in s and (s["room_id"] != self.room_id or self.grid is None):
            self.grid, self.up = s["grid"], s["up"]
        self.room_id = s["room_id"]
        self.state = s
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        outer = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if self.overlay:
            path = QPainterPath()
            path.addRoundedRect(outer, 14, 14)
            p.fillPath(path, PANEL)
        else:
            p.fillRect(self.rect(), QColor(28, 33, 46))
        if self.grid is None or self.state is None:
            p.end()
            return
        s = self.state
        z = s["rat"][0]
        f, h, w = self.grid.shape
        top = 26
        pad = 10
        cell = min((self.width() - 2 * pad) / w, (self.height() - top - pad) / h)
        ox = (self.width() - cell * w) / 2
        oy = top + (self.height() - top - pad - cell * h) / 2

        p.setPen(QColor(225, 230, 240))
        p.setFont(QFont("Segoe UI", 10, QFont.DemiBold))
        title = f"Andar {z + 1} de {f}" if f > 1 else "Mapa"
        p.drawText(QRectF(0, 4, self.width(), 20), Qt.AlignCenter, title)

        g = self.grid[z]
        visits = s["visits"][z]
        p.setPen(Qt.NoPen)
        for y in range(h):
            for x in range(w):
                r = QRectF(ox + x * cell, oy + y * cell, cell + 0.6, cell + 0.6)
                if g[y, x]:
                    p.fillRect(r, WALL)
                else:
                    p.fillRect(r, TRAIL if visits[y, x] else FLOOR)
        k = cell * 0.30
        for yy, xx in zip(*np.nonzero(self.up[z]), strict=True):
            self._arrow(p, ox + (xx + 0.5) * cell, oy + (yy + 0.5) * cell, k, True)
        if z > 0:
            for yy, xx in zip(*np.nonzero(self.up[z - 1]), strict=True):
                self._arrow(p, ox + (xx + 0.5) * cell, oy + (yy + 0.5) * cell, k, False)
        for fz, fy, fx in s.get("food", []):
            if fz == z:
                cx, cy, k = ox + (fx + 0.5) * cell, oy + (fy + 0.5) * cell, cell * 0.36
                p.setBrush(FOOD)
                p.setPen(QPen(QColor(90, 140, 40), max(1.0, cell * 0.1)))
                p.drawPolygon(QPolygonF([QPointF(cx, cy - k), QPointF(cx + k, cy), QPointF(cx, cy + k),
                                         QPointF(cx - k, cy)]))
        bz, by, bx = s["button"]
        if bz == z:
            p.setBrush(BUTTON if not s.get("food") else BUTTON_LOCKED)
            p.setPen(QPen(QColor(255, 255, 255), 1.2))
            rr = cell * (0.45 + 0.35 * self.flash)
            p.drawEllipse(QPointF(ox + (bx + 0.5) * cell, oy + (by + 0.5) * cell), rr, rr)
        _, ry, rx = s["rat"]
        p.setBrush(HAMSTER)
        p.setPen(QPen(QColor(255, 255, 255), max(1.5, cell * 0.12)))
        p.drawEllipse(QPointF(ox + (rx + 0.5) * cell, oy + (ry + 0.5) * cell), cell * 0.42, cell * 0.42)
        p.end()

    @staticmethod
    def _arrow(p: QPainter, cx: float, cy: float, k: float, up: bool) -> None:
        dy = -k if up else k
        p.setBrush(UP if up else DOWN)
        p.setPen(Qt.NoPen)
        p.drawPolygon(QPolygonF([QPointF(cx, cy + dy), QPointF(cx - k, cy - dy), QPointF(cx + k, cy - dy)]))
