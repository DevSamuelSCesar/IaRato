"""Modelos 3D procedurais (hamster, comida, botão, tubos), sem arquivos externos.

Cada modelo é feito de elipsoides com normais analíticas; a luz fica "assada" nas cores dos
vértices, então tudo é desenhado sem shader (mais leve e com cores fiéis).
O hamster é dividido em partes (corpo, cabeça, 4 patas, bigodes) para poder ser animado.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyqtgraph.opengl as gl

_SPHERE_HI = gl.MeshData.sphere(rows=22, cols=30, radius=1.0)
_SPHERE_LO = gl.MeshData.sphere(rows=10, cols=14, radius=1.0)

LIGHT = np.array([0.35, -0.45, 0.82], dtype=np.float32)
LIGHT /= np.linalg.norm(LIGHT)


def _rot(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return mz @ my @ mx


def ell(scale, offset, color, rot=(0.0, 0.0, 0.0), hi: bool = True):
    """Elipsoide escalado/girado/deslocado. Normal ∝ ponto/escala², sempre para fora."""
    u = (_SPHERE_HI if hi else _SPHERE_LO).vertexes().astype(np.float32)
    f = (_SPHERE_HI if hi else _SPHERE_LO).faces().astype(np.int32)
    sc = np.asarray(scale, dtype=np.float32)
    v, n = u * sc, u / sc
    if any(rot):
        r = _rot(*rot).T
        v, n = v @ r, n @ r
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    v = v + np.asarray(offset, dtype=np.float32)
    col = np.tile(np.asarray(color, dtype=np.float32), (len(v), 1))
    return v, f, col, n


def merge(parts, ambient: float = 0.58, diffuse: float = 0.50) -> gl.MeshData:
    verts, faces, cols, norms = [], [], [], []
    n = 0
    for v, f, c, nr in parts:
        verts.append(v)
        faces.append(f + n)
        cols.append(c)
        norms.append(nr)
        n += len(v)
    nrm = np.concatenate(norms)
    col = np.concatenate(cols).copy()
    lam = np.clip(nrm @ LIGHT, 0, 1)
    rim = np.clip(nrm[:, 2], 0, 1) * 0.12
    col[:, :3] = np.clip(col[:, :3] * (ambient + diffuse * lam + rim)[:, None], 0, 1)
    return gl.MeshData(vertexes=np.concatenate(verts), faces=np.concatenate(faces), vertexColors=col)


# ----------------------------------------------------------------- hamster
FUR = (0.95, 0.62, 0.29, 1.0)
FUR_LIGHT = (0.98, 0.74, 0.44, 1.0)
FUR_DARK = (0.78, 0.45, 0.19, 1.0)
CREAM = (1.00, 0.94, 0.84, 1.0)
PINK = (0.98, 0.66, 0.70, 1.0)
PINK_DARK = (0.86, 0.45, 0.52, 1.0)
EYE = (0.05, 0.04, 0.05, 1.0)
WHITE = (1.0, 1.0, 1.0, 1.0)


@dataclass
class HamsterModel:
    body: gl.MeshData
    head: gl.MeshData
    leg_front: gl.MeshData
    leg_hind: gl.MeshData
    whiskers: np.ndarray  # segmentos (2N, 3) no referencial da cabeça
    neck: tuple = (0.36, 0.0, 0.56)
    hips: dict = field(default_factory=lambda: {
        "fl": (0.30, 0.20, 0.26), "fr": (0.30, -0.20, 0.26),
        "hl": (-0.34, 0.24, 0.26), "hr": (-0.34, -0.24, 0.26),
    })


def hamster_model() -> HamsterModel:
    """Hamster-sírio olhando para +x, patas em z=0, ~1,35 de comprimento."""
    body = merge([
        ell((0.60, 0.48, 0.43), (-0.06, 0, 0.47), FUR),            # tronco
        ell((0.44, 0.46, 0.41), (-0.33, 0, 0.44), FUR),            # traseiro redondo
        ell((0.46, 0.38, 0.22), (-0.16, 0, 0.74), FUR_DARK),       # mancha dorsal
        ell((0.30, 0.26, 0.12), (-0.38, 0, 0.72), FUR_DARK),
        ell((0.52, 0.40, 0.30), (-0.02, 0, 0.31), CREAM),          # barriga
        ell((0.22, 0.27, 0.28), (0.30, 0, 0.45), CREAM),           # peito
        ell((0.40, 0.07, 0.12), (-0.10, 0.44, 0.52), FUR_LIGHT),   # faixas laterais
        ell((0.40, 0.07, 0.12), (-0.10, -0.44, 0.52), FUR_LIGHT),
        ell((0.10, 0.08, 0.07), (-0.74, 0, 0.42), FUR_DARK),       # rabinho
        ell((0.05, 0.05, 0.04), (-0.80, 0, 0.43), PINK),
    ])
    head = [
        ell((0.37, 0.35, 0.33), (0.14, 0, 0.06), FUR),                       # crânio
        ell((0.22, 0.20, 0.11), (0.10, 0, 0.31), FUR_DARK),                  # testa
        ell((0.18, 0.17, 0.14), (0.41, 0, -0.04), CREAM),                    # focinho
        ell((0.06, 0.05, 0.035), (0.575, 0, 0.0), PINK),                     # nariz
        ell((0.02, 0.012, 0.012), (0.62, 0.018, 0.01), PINK_DARK, hi=False),  # narinas
        ell((0.02, 0.012, 0.012), (0.62, -0.018, 0.01), PINK_DARK, hi=False),
        ell((0.03, 0.07, 0.014), (0.545, 0, -0.085), (0.35, 0.22, 0.22, 1)),  # boca
        ell((0.012, 0.02, 0.035), (0.555, 0.013, -0.12), WHITE, hi=False),   # dentinhos
        ell((0.012, 0.02, 0.035), (0.555, -0.013, -0.12), WHITE, hi=False),
    ]
    for s in (-1, 1):
        head += [
            ell((0.19, 0.17, 0.15), (0.26, 0.21 * s, -0.07), CREAM),                  # bochecha
            ell((0.075, 0.07, 0.08), (0.36, 0.175 * s, 0.11), EYE),                   # olho
            ell((0.025, 0.022, 0.025), (0.425, 0.17 * s, 0.155), WHITE, hi=False),    # brilho
            ell((0.012, 0.012, 0.012), (0.43, 0.20 * s, 0.09), WHITE, hi=False),      # brilho 2
            ell((0.08, 0.15, 0.16), (0.01, 0.23 * s, 0.34), FUR_DARK, rot=(0.35 * s, 0.2, 0)),  # orelha
            ell((0.05, 0.10, 0.11), (0.05, 0.235 * s, 0.34), PINK, rot=(0.35 * s, 0.2, 0)),
        ]
    head = merge(head)

    def leg(scale_paw: float, upper=FUR):
        parts = [
            ell((0.10, 0.09, 0.14), (0.0, 0, -0.09), upper),
            ell((0.12 * scale_paw, 0.08 * scale_paw, 0.045), (0.05, 0, -0.215), PINK),
        ]
        for dy in (-0.045, 0.0, 0.045):
            parts.append(ell((0.03, 0.022, 0.022), (0.05 + 0.12 * scale_paw, dy * scale_paw, -0.225), PINK_DARK,
                             hi=False))
        return merge(parts)

    whiskers = []
    for s in (-1, 1):
        for i, (dy, dz) in enumerate(((0.34, 0.05), (0.40, -0.01), (0.36, -0.07))):
            a = np.array([0.52, 0.06 * s, -0.02 + 0.015 * (1 - i)])
            b = np.array([0.64 + 0.03 * i, dy * s, dz])
            whiskers += [a, b]
    return HamsterModel(body=body, head=head, leg_front=leg(1.0), leg_hind=leg(1.25),
                        whiskers=np.array(whiskers, dtype=np.float32))


# ------------------------------------------------------------------ comida
def carrot_mesh() -> gl.MeshData:
    o, od = (1.0, 0.50, 0.10, 1.0), (0.88, 0.40, 0.06, 1.0)
    g, gd = (0.35, 0.78, 0.30, 1.0), (0.22, 0.60, 0.20, 1.0)
    parts = [
        ell((0.26, 0.12, 0.12), (0.0, 0, 0), o),
        ell((0.20, 0.09, 0.09), (0.18, 0, 0), o),
        ell((0.12, 0.05, 0.05), (0.33, 0, 0), o),
        ell((0.015, 0.122, 0.122), (-0.10, 0, 0), od, hi=False),
        ell((0.015, 0.10, 0.10), (0.08, 0, 0), od, hi=False),
        ell((0.015, 0.075, 0.075), (0.24, 0, 0), od, hi=False),
    ]
    for ang, col in ((0.0, g), (0.55, gd), (-0.55, gd), (1.0, g), (-1.0, g)):
        parts.append(ell((0.20, 0.03, 0.05), (-0.36, 0.0, 0.0), col, rot=(ang, 0.0, ang * 0.5)))
    return merge(parts)


def seed_mesh() -> gl.MeshData:
    dark, light = (0.16, 0.16, 0.18, 1.0), (0.88, 0.87, 0.80, 1.0)
    parts = [ell((0.26, 0.13, 0.09), (0, 0, 0), dark)]
    for dy in (-0.07, 0.0, 0.07):
        w = 0.24 * np.sqrt(max(0.0, 1 - (dy / 0.13) ** 2))
        parts.append(ell((w, 0.014, 0.092), (0, dy, 0.002), light, hi=False))
    return merge(parts)


FOOD_MESHES = (carrot_mesh, seed_mesh)


# ------------------------------------------------------------------- botão
def button_meshes() -> tuple[gl.MeshData, gl.MeshData, gl.MeshData]:
    """Base + domo vermelho (liberado) + domo cinza (travado)."""
    base = gl.MeshData.cylinder(rows=1, cols=32, radius=[0.66, 0.58], length=0.2)
    v = base.vertexes().astype(np.float32)
    side_n = np.concatenate([v[:, :2], np.full((len(v), 1), 0.35, np.float32)], 1)
    side_n /= np.linalg.norm(side_n, axis=1, keepdims=True)
    side = (v, base.faces().astype(np.int32), np.tile(np.array([0.42, 0.45, 0.52, 1.0], np.float32), (len(v), 1)),
            side_n)
    base_md = merge([side, ell((0.59, 0.59, 0.012), (0, 0, 0.2), (0.62, 0.65, 0.72, 1.0))])

    def dome(c, shine):
        return merge([ell((0.42, 0.42, 0.28), (0, 0, 0.2), c), ell((0.11, 0.08, 0.045), (-0.13, 0.13, 0.43), shine)])

    return base_md, dome((0.95, 0.12, 0.15, 1.0), (1.0, 0.75, 0.75, 1.0)), dome((0.55, 0.57, 0.62, 1.0),
                                                                                 (0.85, 0.87, 0.9, 1.0))


def tube_mesh(radius: float, length: float) -> gl.MeshData:
    return gl.MeshData.cylinder(rows=1, cols=28, radius=[radius, radius], length=length)
