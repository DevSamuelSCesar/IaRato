"""Desenha o ícone do app (rosto de hamster sobre vidro azul) e salva:

  ratmaze/assets/icon.png   256 px (ícone da janela)
  ratmaze/assets/icon.ico   16, 20, 24, 32, 40, 48, 64, 128 e 256 px (exe, atalho, instalador)

Cada tamanho é desenhado separadamente (não é só reduzido): nos pequenos some o bigode, a boca e o
brilho, e os contornos ficam mais grossos, para o hamster continuar reconhecível na barra de tarefas.

Uso: python scripts/make_icon.py
"""

import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)

OUT = Path(__file__).resolve().parents[1] / "ratmaze" / "assets"
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)

FUR = QColor(240, 155, 70)
FUR_DARK = QColor(190, 105, 42)
CREAM = QColor(255, 241, 218)
PINK = QColor(250, 160, 172)
EYE = QColor(22, 16, 22)


def draw(size: int) -> QImage:
    small = size <= 32
    tiny = size <= 20
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size / 256.0, size / 256.0)

    # --- placa de vidro azul com brilho
    pad = 4 if small else 10
    radius = 60 if small else 54
    plate = QPainterPath()
    plate.addRoundedRect(QRectF(pad, pad, 256 - 2 * pad, 256 - 2 * pad), radius, radius)
    g = QRadialGradient(QPointF(96, 70), 250)
    g.setColorAt(0.0, QColor(130, 215, 250))
    g.setColorAt(0.55, QColor(55, 130, 200))
    g.setColorAt(1.0, QColor(22, 55, 110))
    p.fillPath(plate, QBrush(g))
    if not tiny:
        shine = QPainterPath()
        shine.addRoundedRect(QRectF(pad + 14, pad + 10, 256 - 2 * pad - 28, 92), 44, 44)
        sg = QLinearGradient(0, pad + 10, 0, pad + 102)
        sg.setColorAt(0, QColor(255, 255, 255, 90))
        sg.setColorAt(1, QColor(255, 255, 255, 0))
        p.fillPath(shine, QBrush(sg))
    p.setPen(QPen(QColor(210, 245, 255, 220), 14 if small else 6))
    p.setBrush(Qt.NoBrush)
    p.drawPath(plate)

    # --- hamster (maior nos tamanhos pequenos)
    p.save()
    if small:
        p.translate(128, 140)
        p.scale(1.12, 1.12)
        p.translate(-128, -140)
    p.setPen(QPen(QColor(90, 45, 15, 160), 10) if small else Qt.NoPen)
    for x in (70, 186):  # orelhas
        p.setBrush(FUR_DARK)
        p.drawEllipse(QPointF(x, 80), 31, 33)
    p.setPen(Qt.NoPen)
    for x in (70, 186):
        p.setBrush(PINK)
        p.drawEllipse(QPointF(x, 82), 17, 19)
    p.setPen(QPen(QColor(90, 45, 15, 170), 12) if small else Qt.NoPen)
    p.setBrush(FUR)
    p.drawEllipse(QPointF(128, 142), 94, 86)  # cabeça
    p.setPen(Qt.NoPen)
    p.setBrush(FUR_DARK)
    p.drawEllipse(QPointF(128, 82), 42, 22)  # testa
    p.setBrush(CREAM)  # bochechas e focinho
    p.drawEllipse(QPointF(78, 172), 46, 39)
    p.drawEllipse(QPointF(178, 172), 46, 39)
    p.drawEllipse(QPointF(128, 170), 36, 31)
    eye_r = 19 if small else 14
    for x in (90, 166):  # olhos
        p.setBrush(EYE)
        p.drawEllipse(QPointF(x, 128), eye_r, eye_r + 2)
        if not tiny:
            p.setBrush(Qt.white)
            p.drawEllipse(QPointF(x + 5, 121), 5.5, 5.5)
    p.setBrush(PINK)  # nariz
    p.drawEllipse(QPointF(128, 154), 14 if small else 11, 10 if small else 8)
    if not small:
        p.setPen(QPen(QColor(110, 60, 60), 4, Qt.SolidLine, Qt.RoundCap))  # boca
        p.drawLine(QPointF(128, 162), QPointF(128, 172))
        p.drawArc(QRectF(112, 162, 16, 16), 180 * 16, 180 * 16)
        p.drawArc(QRectF(128, 162, 16, 16), 180 * 16, 180 * 16)
        p.setPen(QPen(QColor(90, 60, 50, 200), 3, Qt.SolidLine, Qt.RoundCap))  # bigodes
        for dy in (-8, 4):
            p.drawLine(QPointF(104, 160 + dy), QPointF(40, 150 + dy * 2))
            p.drawLine(QPointF(152, 160 + dy), QPointF(216, 150 + dy * 2))
    p.restore()
    p.end()
    return img.convertToFormat(QImage.Format_ARGB32)


def png_bytes(img: QImage) -> bytes:
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(data)


def write_ico(path: Path, images: list[QImage]) -> None:
    """ICO com uma entrada PNG por tamanho (formato aceito desde o Windows Vista)."""
    pngs = [png_bytes(im) for im in images]
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries = b""
    for im, data in zip(images, pngs, strict=True):
        w = im.width() if im.width() < 256 else 0  # 0 significa 256
        entries += struct.pack("<BBBBHHII", w, w, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    path.write_bytes(header + entries + b"".join(pngs))


def main() -> int:
    QGuiApplication(sys.argv)
    OUT.mkdir(parents=True, exist_ok=True)
    images = [draw(s) for s in ICO_SIZES]
    images[-1].save(str(OUT / "icon.png"))
    write_ico(OUT / "icon.ico", images)
    # prévia lado a lado (para conferir os tamanhos pequenos)
    prev = QImage(sum(ICO_SIZES) + 10 * len(ICO_SIZES) + 10, 276, QImage.Format_ARGB32)
    prev.fill(QColor(240, 242, 246))
    p = QPainter(prev)
    x = 10
    for im in images:
        p.drawImage(x, 266 - im.height(), im)
        x += im.width() + 10
    p.end()
    prev.save(str(OUT / "icon_preview.png"))
    print("ícone salvo em", OUT, "tamanhos:", ICO_SIZES)
    return 0


if __name__ == "__main__":
    sys.exit(main())
