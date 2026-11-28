"""Vista 3D: labirinto de vidro, hamster animado, comidas e botão.

- Vidro: faces translúcidas sem escrita no depth buffer + arestas claras. Todos os andares
  aparecem; o andar do hamster fica nítido e os outros bem suaves.
- Movimento: cada passo do agente vira um trecho do trajeto, percorrido em velocidade constante
  (sem saltos), com virada suave, patas alternadas, corpo balançando e subida/descida pelos tubos.
- Arrastar gira a câmera, scroll dá zoom. Por padrão a câmera acompanha o hamster.
"""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL
from pyqtgraph.opengl import shaders
from pyqtgraph.opengl.GLGraphicsItem import GLGraphicsItem
from PySide6.QtCore import QTimer
from PySide6.QtGui import QMatrix4x4, QVector3D

from .models import FOOD_MESHES, button_meshes, hamster_model, tube_mesh

_DISC = gl.MeshData.sphere(rows=4, cols=28, radius=1.0)  # achatado em z pela transformação

CELL_W = 3.5  # largura do corredor: ~2,5 hamsters (o hamster mede ~1,4)
WALL_T = 0.30  # espessura das paredes de vidro
WALL_H = 1.25
PLATE_T = 0.12
FLOOR_H = 7.0  # andares bem separados para enxergar o que acontece em cada um
FOLLOW_DIST = 30.0
TOP_DIST = 20.0  # câmera em cima do hamster
CAMERA_MODES = ("seguir", "cima", "geral")

BG = (12, 16, 26)
GLASS = (0.62, 0.86, 1.00)
GLASS_EDGE = (0.80, 0.95, 1.00)
PLATE_GLASS = (0.50, 0.74, 0.95)
TUBE_GLASS = (0.70, 0.90, 1.00)
TRAIL = (1.00, 0.78, 0.30)
CONFETTI = np.array([
    [0.98, 0.33, 0.33, 1], [1.00, 0.78, 0.20, 1], [0.35, 0.80, 0.45, 1],
    [0.30, 0.60, 1.00, 1], [0.80, 0.45, 0.95, 1], [1.00, 0.55, 0.75, 1],
], dtype=np.float32)
CRUMBS = (np.array([[1.0, 0.55, 0.12, 1], [0.95, 0.45, 0.08, 1], [0.4, 0.8, 0.3, 1]], np.float32),
          np.array([[0.2, 0.2, 0.22, 1], [0.9, 0.88, 0.8, 1]], np.float32))

# vidro: mistura alfa, testa profundidade mas não escreve nela (camadas de vidro se somam).
# glColorMask(..., FALSE): NÃO escreve no canal alfa da imagem. O Qt compõe a vista 3D como alfa
# pré-multiplicado; alfa < 1 na imagem deixava partes transparentes e manchas amarelas/vermelhas.
GLASS_OPTS = {
    GL.GL_DEPTH_TEST: True,
    GL.GL_BLEND: True,
    GL.GL_CULL_FACE: False,
    "glBlendFunc": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA),
    "glDepthMask": (GL.GL_FALSE,),
    "glColorMask": (GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_FALSE),
}
# partículas: misturam cor mas escrevem profundidade
PARTICLE_OPTS = {**GLASS_OPTS, "glDepthMask": (GL.GL_TRUE,)}

# sólido: volta a escrever profundidade (o vidro desliga isso), senão o hamster fica "transparente"
SOLID_OPTS = {
    GL.GL_DEPTH_TEST: True,
    GL.GL_BLEND: False,
    GL.GL_CULL_FACE: False,
    "glDepthMask": (GL.GL_TRUE,),
    "glColorMask": (GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE),
}
# linhas sólidas com antialias (bigodes): o antialias mistura, então protegem o alfa também
SOLID_LINE_OPTS = {**SOLID_OPTS, "glColorMask": (GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_FALSE)}

# shader de vidro: Fresnel (bordas mais opacas e claras), brilho especular, faixas de reflexo
# e base fosca. O modelo do vidro está em coordenadas do mundo (sem transformação).
_GLASS_FRAG_CONSTS = {"FLOOR_H_VALUE": f"{FLOOR_H:.3f}", "WALL_H_VALUE": f"{WALL_H:.3f}"}
GLASS_SHADER = shaders.ShaderProgram("ratmaze_glass", [
    shaders.VertexShader("""
        uniform mat4 u_mvp;
        uniform mat3 u_normal;
        attribute vec4 a_position;
        attribute vec3 a_normal;
        attribute vec4 a_color;
        varying vec4 v_color;
        varying vec3 v_normal;
        varying vec3 v_pos;
        void main() {
            v_normal = normalize(u_normal * a_normal);
            v_color = a_color;
            v_pos = a_position.xyz;
            gl_Position = u_mvp * a_position;
        }
    """),
    shaders.FragmentShader("""
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying vec4 v_color;
        varying vec3 v_normal;
        varying vec3 v_pos;
        void main() {
            vec3 n = normalize(v_normal);
            float facing = clamp(abs(n.z), 0.0, 1.0);
            float fres = pow(max(1.0 - facing, 0.0), 2.2);  // max(): pow de negativo vira NaN
            vec3 L = normalize(vec3(0.45, 0.55, 0.70));
            vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
            float spec = pow(clamp(abs(dot(n, H)), 0.0, 1.0), 60.0) * 0.9;
            float diff = abs(dot(n, L));
            float h = clamp(mod(v_pos.z + 0.02, FLOOR_H) / WALL_H, 0.0, 1.0);
            float streak = smoothstep(0.90, 1.0, sin((v_pos.x + v_pos.y) * 0.8 + v_pos.z * 2.2)) * 0.20
                         + smoothstep(0.96, 1.0, sin((v_pos.x - v_pos.y) * 2.1 + 1.3)) * 0.10;
            float frost = (1.0 - smoothstep(0.0, 0.35, h)) * 0.5;
            vec3 tint = v_color.rgb * (0.70 + 0.35 * diff);
            vec3 rgb = tint + vec3(0.88, 0.96, 1.0) * (fres * 0.6 + spec + streak)
                     + vec3(0.6, 0.75, 0.85) * frost * 0.25;
            float a = v_color.a * (0.55 + 1.6 * fres + 0.9 * frost) + (spec + streak) * min(1.0, v_color.a * 3.0);
            gl_FragColor = vec4(min(rgb, vec3(1.0)), clamp(a, 0.0, 0.92));
        }
    """.replace("FLOOR_H", _GLASS_FRAG_CONSTS["FLOOR_H_VALUE"]).replace("WALL_H", _GLASS_FRAG_CONSTS["WALL_H_VALUE"])),
])

_CUBE_V = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32
)
_CUBE_F = np.array(
    [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
     [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]],
    dtype=np.int32,
)
_CUBE_E = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
                    [0, 4], [1, 5], [2, 6], [3, 7]], dtype=np.int32)
# ordem das faces: baixo, cima, -y, +y, +x, -x (2 triângulos cada)
_FACE_SHADE = np.repeat(np.array([0.45, 1.0, 0.72, 0.86, 0.80, 0.64], dtype=np.float32), 2)
_FACE_TOP = np.repeat(np.array([0, 1, 0, 0, 0, 0], dtype=bool), 2)


class _RestoreDepthMask(GLGraphicsItem):
    """Último item desenhado: devolve a escrita no depth buffer (senão o glClear não limpa)."""

    def __init__(self):
        super().__init__()
        self.setGLOptions({"glDepthMask": (GL.GL_TRUE,), "glColorMask": (GL.GL_TRUE,) * 4})
        self.setDepthValue(100_000)

    def paint(self):
        self.setupGLState()


def with_color(md: gl.MeshData, rgba) -> gl.MeshData:
    """Cópia do mesh com cor por vértice. Evita cor única: o pyqtgraph pode reaproveitar o buffer de cor
    do item desenhado antes, e aparecem manchas amarelas/vermelhas."""
    v = md.vertexes()
    return gl.MeshData(vertexes=v, faces=md.faces(), vertexColors=np.tile(np.asarray(rgba, np.float32), (len(v), 1)))


def set_rgba(item: gl.GLMeshItem, rgba) -> None:
    md = item.opts["meshdata"]
    md.setVertexColors(np.tile(np.asarray(rgba, np.float32), (len(md.vertexes()), 1)))
    item.setMeshData(meshdata=md)


def _boxes(mins, sizes):
    mins = np.asarray(mins, dtype=np.float32).reshape(-1, 3)
    sizes = np.broadcast_to(np.asarray(sizes, dtype=np.float32), mins.shape)
    corners = mins[:, None, :] + _CUBE_V[None] * sizes[:, None, :]  # (n, 8, 3)
    n = len(mins)
    faces = (_CUBE_F[None] + 8 * np.arange(n, dtype=np.int32)[:, None, None]).reshape(-1, 3)
    edges = corners[:, _CUBE_E.reshape(-1), :].reshape(-1, 3)
    return corners.reshape(-1, 3), faces, edges


def boxes_mesh(mins, sizes) -> gl.MeshData:
    v, f, _ = _boxes(mins, sizes)
    return gl.MeshData(vertexes=v, faces=f)


def glass_colors(n_boxes: int, rgb, a_side: float, a_top: float) -> np.ndarray:
    shade = np.tile(_FACE_SHADE, n_boxes)
    top = np.tile(_FACE_TOP, n_boxes)
    col = np.empty((len(shade), 4), dtype=np.float32)
    col[:, :3] = np.clip(np.asarray(rgb, np.float32)[None] * (0.55 + 0.45 * shade)[:, None], 0, 1)
    col[:, 3] = np.where(top, a_top, a_side)
    return col


def wall_runs(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Agrupa paredes em painéis retos: (y0, x0, y1, x1) inclusivos. Menos emendas no vidro."""
    h, w = mask.shape
    used = np.zeros_like(mask, dtype=bool)
    runs = []
    for y in range(h):
        x = 0
        while x < w:
            if mask[y, x]:
                x1 = x
                while x1 + 1 < w and mask[y, x1 + 1]:
                    x1 += 1
                if x1 > x:
                    runs.append((y, x, y, x1))
                    used[y, x:x1 + 1] = True
                x = x1 + 1
            else:
                x += 1
    rest = mask & ~used
    for x in range(w):
        y = 0
        while y < h:
            if rest[y, x]:
                y1 = y
                while y1 + 1 < h and rest[y1 + 1, x]:
                    y1 += 1
                runs.append((y, x, y1, x))
                y = y1 + 1
            else:
                y += 1
    return runs


def _axis(n: int) -> tuple[np.ndarray, np.ndarray]:
    sizes = np.where(np.arange(n) % 2 == 0, WALL_T, CELL_W).astype(np.float32)
    starts = np.concatenate([[0.0], np.cumsum(sizes)[:-1]]).astype(np.float32)
    return starts, sizes


def _lerp_angle(a: float, b: float, t: float) -> float:
    d = (b - a + 180) % 360 - 180
    return a + d * t


def _smooth(u: float) -> float:
    return u * u * (3 - 2 * u)


def _ease(u: float, ease_in: bool, ease_out: bool) -> float:
    """Velocidade contínua entre trechos: acelera só ao sair do repouso, freia só antes de parar."""
    if ease_in and ease_out:
        return _smooth(u)
    if ease_in:
        return 2 * u * u - u ** 3  # começa parado, termina na velocidade normal
    if ease_out:
        return u + u * u - u ** 3  # começa na velocidade normal, termina parado
    return u


class GlassBoxes:
    """Um conjunto de caixas de vidro (faces + arestas) com transparência ajustável."""

    def __init__(self, view: gl.GLViewWidget, mins, sizes, rgb, edge_rgb):
        v, f, e = _boxes(mins, sizes)
        self.n = len(np.asarray(mins).reshape(-1, 3))
        self.rgb, self.edge_rgb = rgb, edge_rgb
        self.md = gl.MeshData(vertexes=v, faces=f)
        self.faces = gl.GLMeshItem(meshdata=self.md, smooth=False, shader=GLASS_SHADER, glOptions=GLASS_OPTS)
        self.faces.setDepthValue(20)
        # cor POR VÉRTICE: com cor única o pyqtgraph pode herdar o buffer de cor do item anterior
        # (apareciam riscos amarelos/vermelhos nas arestas)
        self.n_edge_verts = len(e)
        self.edges = gl.GLLinePlotItem(pos=e, mode="lines", color=self._edge_colors(0.8), width=1.4,
                                       antialias=True, glOptions=GLASS_OPTS)
        self.edges.setDepthValue(21)
        view.addItem(self.faces)
        view.addItem(self.edges)
        self.view = view

    def _edge_colors(self, alpha: float) -> np.ndarray:
        return np.tile(np.array([*self.edge_rgb, alpha], dtype=np.float32), (self.n_edge_verts, 1))

    def set_alpha(self, a_side: float, a_top: float, a_edge: float) -> None:
        self.md.setFaceColors(glass_colors(self.n, self.rgb, a_side, a_top))
        self.faces.setMeshData(meshdata=self.md)
        self.edges.setData(color=self._edge_colors(a_edge))

    def set_visible(self, on: bool) -> None:
        self.faces.setVisible(on)
        self.edges.setVisible(on)

    def remove(self) -> None:
        self.view.removeItem(self.faces)
        self.view.removeItem(self.edges)


class Particles:
    """Confete e migalhas: partículas com gravidade, desenhadas num só mesh."""

    def __init__(self, view: gl.GLViewWidget):
        self.item = gl.GLMeshItem(meshdata=boxes_mesh([[0, 0, 0]], (0.01, 0.01, 0.01)), smooth=False, shader=None,
                                  glOptions=PARTICLE_OPTS)
        self.item.setDepthValue(5)
        self.item.setVisible(False)
        view.addItem(self.item)
        self.bursts: list[dict] = []

    def burst(self, at, n, colors, speed=(1.5, 4.0), up=(4, 8), size=0.16, life=1.6, floor_z=None):
        rng = np.random.default_rng()
        ang = rng.uniform(0, 2 * np.pi, n)
        sp = rng.uniform(*speed, n)
        self.bursts.append({
            "p": np.tile(np.asarray(at, float), (n, 1)),
            "v": np.stack([np.cos(ang) * sp, np.sin(ang) * sp, rng.uniform(*up, n)], 1),
            "c": colors[rng.integers(0, len(colors), n)],
            "t": 0.0, "life": life, "size": size,
            "floor": (at[2] - 0.4) if floor_z is None else floor_z,
        })

    def step(self, dt: float) -> None:
        if not self.bursts:
            return
        mins, sizes, cols = [], [], []
        alive = []
        for b in self.bursts:
            b["t"] += dt
            if b["t"] > b["life"]:
                continue
            alive.append(b)
            b["v"][:, 2] -= 9.8 * dt
            b["p"] += b["v"] * dt
            low = b["p"][:, 2] < b["floor"]
            b["p"][low, 2] = b["floor"]
            b["v"][low] *= [0.55, 0.55, 0]
            fade = max(0.0, 1 - max(0.0, b["t"] - b["life"] * 0.6) / (b["life"] * 0.4))
            c = b["c"].copy()
            c[:, 3] = fade
            s = b["size"]
            mins.append(b["p"] - s / 2)
            sizes.append(np.tile([s, s, s * 0.35], (len(c), 1)))
            cc = np.repeat(c, 12, axis=0)
            cc[:, :3] *= np.tile(_FACE_SHADE, len(c))[:, None]
            cols.append(cc)
        self.bursts = alive
        if not alive:
            self.item.setVisible(False)
            return
        v, f, _ = _boxes(np.concatenate(mins), np.concatenate(sizes))
        md = gl.MeshData(vertexes=v, faces=f)
        md.setFaceColors(np.clip(np.concatenate(cols), 0, 1))
        self.item.setMeshData(meshdata=md)
        self.item.setVisible(True)


class HamsterRig:
    """Hamster com partes articuladas: corpo, cabeça, 4 patas e bigodes."""

    def __init__(self, view: gl.GLViewWidget):
        m = hamster_model()
        self.model = m
        self.body = gl.GLMeshItem(meshdata=m.body, smooth=True, shader=None)
        self.head = gl.GLMeshItem(meshdata=m.head, smooth=True, shader=None)
        self.legs = {k: gl.GLMeshItem(meshdata=m.leg_front if k[0] == "f" else m.leg_hind, smooth=True, shader=None)
                     for k in m.hips}
        self.whiskers = gl.GLLinePlotItem(pos=m.whiskers, mode="lines", width=1.2, antialias=True,
                                          color=np.tile([0.25, 0.18, 0.15, 0.85], (len(m.whiskers), 1)))
        # desenhado depois do vidro (que não escreve profundidade): o hamster aparece sempre nítido
        for it in (self.body, self.head, *self.legs.values(), self.whiskers):
            it.setGLOptions(SOLID_LINE_OPTS if it is self.whiskers else SOLID_OPTS)
            it.setDepthValue(50)
            view.addItem(it)

    def pose(self, pos, yaw, pitch, *, gait=0.0, stride=0.0, bounce=0.0, roll=0.0, breathe=1.0,
             head_yaw=0.0, head_pitch=0.0, whisker=0.0, spin=0.0) -> None:
        root = QMatrix4x4()
        root.translate(float(pos[0]), float(pos[1]), float(pos[2] + bounce))
        root.rotate(yaw + spin, 0, 0, 1)
        root.rotate(pitch, 0, 1, 0)
        root.rotate(roll, 1, 0, 0)

        body = QMatrix4x4(root)
        body.translate(-0.06, 0, 0.45)
        body.scale(1.0, breathe, breathe)
        body.translate(0.06, 0, -0.45)
        self.body.setTransform(body)

        nx, ny, nz = self.model.neck
        head = QMatrix4x4(root)
        head.translate(nx, ny, nz)
        head.rotate(head_yaw, 0, 0, 1)
        head.rotate(head_pitch, 0, 1, 0)
        self.head.setTransform(head)
        wh = QMatrix4x4(head)
        wh.rotate(whisker, 1, 0, 0)
        self.whiskers.setTransform(wh)

        for k, (hx, hy, hz) in self.model.hips.items():
            phase = gait + (0.0 if k in ("fl", "hr") else math.pi)
            leg = QMatrix4x4(root)
            leg.translate(hx, hy, hz)
            lift = max(0.0, math.sin(phase + math.pi / 2)) * 0.05 * (stride / 38.0)
            leg.translate(0, 0, lift)
            leg.rotate(stride * math.sin(phase), 0, 1, 0)
            self.legs[k].setTransform(leg)


class MazeView3D(gl.GLViewWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackgroundColor(BG)
        self.setCameraPosition(distance=FOLLOW_DIST, elevation=50, azimuth=-75)
        self.grid = None
        self.room_id = None
        self.cur_floor = 0
        self.follow = True
        self.camera_mode = "seguir"
        self._cam_goal: tuple[float, float] | None = None  # (elevação, distância) em transição
        self.step_time = 0.2
        self.floors: list[dict] = []
        self.trail_item: gl.GLMeshItem | None = None
        self.food_items: dict[tuple, dict] = {}
        self.button_locked = True

        self.ground = gl.GLGridItem(color=(90, 120, 160, 40))
        self.ground.setSpacing(CELL_W, CELL_W)
        self.ground.setGLOptions(GLASS_OPTS)
        self.addItem(self.ground)

        self.rig = HamsterRig(self)
        base, red, gray = button_meshes()
        self.btn_base = gl.GLMeshItem(meshdata=base, smooth=True, shader=None)
        self.btn_red = gl.GLMeshItem(meshdata=red, smooth=True, shader=None)
        self.btn_gray = gl.GLMeshItem(meshdata=gray, smooth=True, shader=None)
        self.btn_glow = gl.GLMeshItem(meshdata=with_color(_DISC, (1.0, 0.35, 0.3, 0.4)), smooth=True, shader=None,
                                      glOptions=GLASS_OPTS)
        self.btn_glow.setDepthValue(19)
        for it in (self.btn_base, self.btn_red, self.btn_gray):
            it.setGLOptions(SOLID_OPTS)
        for it in (self.btn_base, self.btn_red, self.btn_gray, self.btn_glow):
            self.addItem(it)
        self.particles = Particles(self)
        self.addItem(_RestoreDepthMask())

        # estado da animação
        self.queue: deque = deque()
        self.seg = None  # (origem, destino, duração, acelerar_no_inicio, vertical)
        self.seg_u = 0.0
        self.pos = np.zeros(3)
        self.yaw = 0.0
        self.yaw_target = 0.0
        self.pitch = 0.0
        self.gait = 0.0
        self.stride = 0.0
        self.speed_now = 0.0
        self.button_pos = np.zeros(3)
        self._press = 0.0
        self._eat_t = -1.0
        self._hop_t = -1.0
        self._pending_celebrate = False
        self._t0 = time.perf_counter()
        self._last = self._t0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._animate)
        self._timer.start(16)

    # ------------------------------------------------------------ coords
    def _cell_center(self, p) -> np.ndarray:
        z, y, x = p
        return np.array([self.xs[x] + self.xw[x] / 2, self.total_y - (self.ys[y] + self.yw[y] / 2), z * FLOOR_H])

    # ------------------------------------------------------------- maze
    def _clear_maze(self) -> None:
        for fl in self.floors:
            for g in fl["glass"]:
                g.remove()
            for it in fl["tubes"]:
                self.removeItem(it)
        self.floors = []
        for f in self.food_items.values():
            self.removeItem(f["item"])
            self.removeItem(f["glow"])
        self.food_items = {}
        if self.trail_item is not None:
            self.removeItem(self.trail_item)
            self.trail_item = None

    def set_maze(self, grid: np.ndarray, up: np.ndarray) -> None:
        self._clear_maze()
        self.grid = grid
        f, h, w = grid.shape
        self.xs, self.xw = _axis(w)
        self.ys, self.yw = _axis(h)
        self.total_x = float(self.xs[-1] + self.xw[-1])
        self.total_y = float(self.ys[-1] + self.yw[-1])
        for z in range(f):
            base = z * FLOOR_H
            runs = np.array(wall_runs(grid[z].astype(bool)), dtype=np.int64)
            y0, x0, y1, x1 = runs.T
            x_lo, x_hi = self.xs[x0], self.xs[x1] + self.xw[x1]
            y_lo = self.total_y - (self.ys[y1] + self.yw[y1])
            y_hi = self.total_y - self.ys[y0]
            mins = np.stack([x_lo, y_lo, np.full(len(runs), base)], 1)
            sizes = np.stack([x_hi - x_lo, y_hi - y_lo, np.full(len(runs), WALL_H)], 1)
            walls = GlassBoxes(self, mins, sizes, GLASS, GLASS_EDGE)
            m = 0.5
            plate = GlassBoxes(self, [[-m, -m, base - PLATE_T]], (self.total_x + 2 * m, self.total_y + 2 * m, PLATE_T),
                               PLATE_GLASS, GLASS_EDGE)
            tubes = []
            for sy, sx in zip(*np.nonzero(up[z]), strict=True):
                c = self._cell_center((z, sy, sx))
                tube = gl.GLMeshItem(meshdata=with_color(tube_mesh(0.68, FLOOR_H), (*TUBE_GLASS, 0.10)), smooth=True,
                                     shader=GLASS_SHADER, glOptions=GLASS_OPTS)
                tube.translate(c[0], c[1], base)
                tube.setDepthValue(22)
                tubes.append(tube)
                for rz in (base + 0.02, base + FLOOR_H + 0.02):
                    ring = gl.GLMeshItem(meshdata=with_color(tube_mesh(0.74, 0.10), (*GLASS_EDGE, 0.55)), smooth=True,
                                         shader="shaded", glOptions=GLASS_OPTS)
                    ring.translate(c[0], c[1], rz)
                    ring.setDepthValue(22)
                    tubes.append(ring)
            for it in tubes:
                self.addItem(it)
            self.floors.append({"glass": [walls, plate], "walls": walls, "plate": plate, "tubes": tubes})
        self.ground.resetTransform()
        self.ground.setSize(self.total_x * 3, self.total_y * 3)
        self.ground.translate(self.total_x / 2, self.total_y / 2, -1.6)
        self._apply_floor_focus()
        if not self.follow:
            self.overview()

    def _apply_floor_focus(self) -> None:
        hide_above = self.camera_mode != "geral"  # andares de cima atrapalham a câmera que segue o hamster
        for z, fl in enumerate(self.floors):
            near = abs(z - self.cur_floor)
            visible = not (hide_above and z > self.cur_floor)
            fl["walls"].set_visible(visible)
            fl["plate"].set_visible(visible)
            if near == 0:
                fl["walls"].set_alpha(0.16, 0.50, 0.85)
                fl["plate"].set_alpha(0.10, 0.20, 0.55)
            elif near == 1:
                fl["walls"].set_alpha(0.05, 0.12, 0.28)
                fl["plate"].set_alpha(0.03, 0.07, 0.18)
            else:
                fl["walls"].set_alpha(0.02, 0.05, 0.12)
                fl["plate"].set_alpha(0.015, 0.03, 0.08)
            for it in fl["tubes"]:  # só os tubos que saem ou chegam no andar do hamster
                it.setVisible(z in (self.cur_floor, self.cur_floor - 1))

    def overview(self) -> None:
        if self.grid is None:
            return
        f = self.grid.shape[0]
        self.opts["center"] = QVector3D(self.total_x / 2, self.total_y / 2, self.cur_floor * FLOOR_H)
        self.opts["distance"] = max(self.total_x, self.total_y) * 1.25 + f * 2
        self.update()

    def set_follow(self, on: bool) -> None:
        self.set_camera_mode("seguir" if on else "geral")

    def set_camera_mode(self, mode: str) -> None:
        """seguir: acompanha de lado (dá para girar) · cima: logo acima do hamster · geral: labirinto inteiro."""
        if mode not in CAMERA_MODES:
            raise ValueError(mode)
        prev = self.camera_mode
        self.camera_mode = mode
        self.follow = mode != "geral"
        self._apply_floor_focus()
        if mode == "cima":
            if prev != "cima":
                self._saved_elev = self.opts["elevation"]
            self._cam_goal = (89.0, TOP_DIST)
        elif mode == "seguir":
            self._cam_goal = (getattr(self, "_saved_elev", 50) if prev == "cima" else max(35, min(70,
                              self.opts["elevation"])), FOLLOW_DIST)
        else:
            self._cam_goal = None
            self.overview()

    def set_step_time(self, seconds: float) -> None:
        self.step_time = float(np.clip(seconds, 0.03, 0.6))

    # ------------------------------------------------------------ state
    def update_state(self, s: dict, path: list | None = None) -> None:
        new_room = s["room_id"] != self.room_id
        if "grid" in s and (new_room or self.grid is None):
            self.cur_floor = s["rat"][0]
            self.set_maze(s["grid"], s["up"])
        if self.grid is None:
            return
        self.room_id = s["room_id"]
        if new_room:
            self.queue.clear()
            self.seg = None
            self.pos = self._cell_center(s["rat"])
            self.cur_floor = s["rat"][0]
            self._press = 0.0
            self._hop_t = -1.0
            self._pending_celebrate = False
            self._apply_floor_focus()
            self._build_food(s.get("food", []))
            if self.follow:
                self.opts["center"] = QVector3D(*self.pos)
        else:
            for p in path or [s["rat"]]:
                wp = self._cell_center(p)
                last = self.queue[-1] if self.queue else (self.seg[1] if self.seg else self.pos)
                if np.abs(wp - last).max() > 1e-6:
                    self.queue.append(wp)
            self._sync_food(s.get("food", []))
        self.button_pos = self._cell_center(s["button"])
        self.button_locked = bool(s.get("food"))
        self._place_button()
        self._update_trail(s["visits"])

    def _build_food(self, food) -> None:
        for f in self.food_items.values():
            self.removeItem(f["item"])
            self.removeItem(f["glow"])
        self.food_items = {}
        for i, p in enumerate(food):
            kind = i % len(FOOD_MESHES)
            item = gl.GLMeshItem(meshdata=FOOD_MESHES[kind](), smooth=True, shader=None, glOptions=SOLID_OPTS)
            glow = gl.GLMeshItem(meshdata=with_color(_DISC, (1.0, 0.85, 0.35, 0.4)), smooth=True, shader=None,
                                 glOptions=GLASS_OPTS)
            glow.setDepthValue(19)
            self.addItem(item)
            self.addItem(glow)
            self.food_items[tuple(p)] = {"item": item, "glow": glow, "pos": self._cell_center(p), "kind": kind,
                                         "phase": i * 1.7, "eaten": False, "eat_t": -1.0}

    def _sync_food(self, food) -> None:
        left = {tuple(p) for p in food}
        for key, f in self.food_items.items():
            if key not in left and not f["eaten"]:
                f["eaten"] = True  # a animação começa quando o hamster chegar lá

    def _place_button(self) -> None:
        b = self.button_pos
        for it in (self.btn_base, self.btn_red, self.btn_gray):
            it.resetTransform()
        self.btn_base.translate(*b)
        dome = self.btn_gray if self.button_locked else self.btn_red
        other = self.btn_red if self.button_locked else self.btn_gray
        dome.setVisible(True)
        other.setVisible(False)
        dome.translate(0, 0, -0.2)
        dome.scale(1, 1, 1 - 0.65 * self._press)
        dome.translate(b[0], b[1], b[2] + 0.2)

    def _update_trail(self, visits: np.ndarray) -> None:
        """Rastro contínuo: cada célula visitada vira um '+' cujos braços só vão até vizinhas visitadas."""
        if self.trail_item is not None:
            self.removeItem(self.trail_item)
            self.trail_item = None
        v = visits > 0
        zs, ys, xs = np.nonzero(v)
        if len(zs) == 0:
            return
        half = 0.28
        f, h, w = v.shape
        left = np.zeros_like(v)
        left[:, :, 1:] = v[:, :, :-1]
        right = np.zeros_like(v)
        right[:, :, :-1] = v[:, :, 1:]
        north = np.zeros_like(v)
        north[:, 1:, :] = v[:, :-1, :]
        south = np.zeros_like(v)
        south[:, :-1, :] = v[:, 1:, :]
        cx = self.xs[xs] + self.xw[xs] / 2
        cy = self.total_y - (self.ys[ys] + self.yw[ys] / 2)
        x_lo = np.where(left[zs, ys, xs], self.xs[xs], cx - half)
        x_hi = np.where(right[zs, ys, xs], self.xs[xs] + self.xw[xs], cx + half)
        y_hi = np.where(north[zs, ys, xs], self.total_y - self.ys[ys], cy + half)
        y_lo = np.where(south[zs, ys, xs], self.total_y - self.ys[ys] - self.yw[ys], cy - half)
        zz = zs * FLOOR_H + 0.01
        # dois retângulos por célula: barra horizontal e barra vertical
        rx0 = np.concatenate([x_lo, cx - half])
        rx1 = np.concatenate([x_hi, cx + half])
        ry0 = np.concatenate([cy - half, y_lo])
        ry1 = np.concatenate([cy + half, y_hi])
        rz = np.concatenate([zz, zz + 0.002])
        quads = np.stack([np.stack([rx0, ry0, rz], 1), np.stack([rx1, ry0, rz], 1),
                          np.stack([rx1, ry1, rz], 1), np.stack([rx0, ry1, rz], 1)], 1).reshape(-1, 3)
        n = len(rx0)
        base = 4 * np.arange(n, dtype=np.int32)[:, None]
        faces = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]], 1).reshape(-1, 3)
        zcat = np.concatenate([zs, zs])
        alpha = np.where(zcat == self.cur_floor, 0.30, 0.08)
        col = np.concatenate([np.tile(TRAIL, (n, 1)), alpha[:, None]], 1)
        md = gl.MeshData(vertexes=quads.astype(np.float32), faces=faces, faceColors=np.repeat(col, 2, axis=0))
        self.trail_item = gl.GLMeshItem(meshdata=md, smooth=False, shader=None, glOptions=GLASS_OPTS)
        self.trail_item.setDepthValue(18)
        self.addItem(self.trail_item)

    # --------------------------------------------------------- efeitos
    def celebrate(self) -> None:
        self._pending_celebrate = True  # começa quando o hamster chegar no botão

    def _start_celebration(self) -> None:
        self._pending_celebrate = False
        self._hop_t = 0.0
        self.particles.burst(self.button_pos + [0, 0, 0.6], 110, CONFETTI, floor_z=self.button_pos[2] + 0.02)

    # -------------------------------------------------------- animação
    def _next_segment(self) -> None:
        if not self.queue:
            self.seg = None
            return
        start = self.pos.copy()
        end = self.queue.popleft()
        vertical = abs(end[2] - start[2]) > 0.5
        dur = self.step_time * (3.0 if vertical else 1.0)
        backlog = len(self.queue)
        if backlog > 2:
            dur *= max(0.35, 1.0 - 0.12 * backlog)  # alcança o agente sem teleportar
        if backlog > 25:  # muito atrasado (ex.: janela minimizada): pula direto
            while len(self.queue) > 3:
                self.queue.popleft()
        was_idle = self.speed_now < 0.3
        self.seg = (start, end, max(dur, 0.03), was_idle, vertical)
        self.seg_u = 0.0
        d = end - start
        if not vertical and np.hypot(d[0], d[1]) > 1e-6:
            self.yaw_target = math.degrees(math.atan2(d[1], d[0]))

    def _animate(self) -> None:
        now = time.perf_counter()
        dt = min(0.05, now - self._last)
        self._last = now
        t = now - self._t0
        if self.grid is None:
            return

        # --- trajeto
        prev = self.pos.copy()
        if self.seg is None:
            self._next_segment()
        vertical = False
        if self.seg is not None:
            start, end, dur, ease_in, vertical = self.seg
            self.seg_u = min(1.0, self.seg_u + dt / dur)
            k = _ease(self.seg_u, ease_in, not self.queue)
            self.pos = start + (end - start) * k
            if self.seg_u >= 1.0:
                self.pos = end.copy()
                self._next_segment()
        vel = (self.pos - prev) / max(dt, 1e-4)
        self.speed_now = float(np.linalg.norm(vel))

        # --- andar atual (troca quando o hamster passa da metade do tubo)
        fl = int(round(self.pos[2] / FLOOR_H))
        if fl != self.cur_floor:
            self.cur_floor = fl
            self._apply_floor_focus()

        # --- orientação
        self.yaw = _lerp_angle(self.yaw, self.yaw_target, 1 - math.exp(-dt * 14))
        pitch_target = 0.0
        if vertical and self.seg is not None:
            pitch_target = -72.0 if self.seg[1][2] > self.seg[0][2] else 60.0
        self.pitch += (pitch_target - self.pitch) * (1 - math.exp(-dt * 10))

        # --- marcha
        horiz = math.hypot(vel[0], vel[1]) + (abs(vel[2]) if vertical else 0.0)
        self.gait += horiz * dt * 3.4
        stride_target = 38.0 * min(1.0, horiz / 3.0)
        self.stride += (stride_target - self.stride) * (1 - math.exp(-dt * 10))
        mf = self.stride / 38.0
        bounce = 0.06 * abs(math.sin(self.gait)) * mf
        roll = 4.0 * math.sin(self.gait) * mf
        idle = 1.0 - mf
        breathe = 1.0 + 0.025 * math.sin(t * 2.6) * idle
        head_yaw = 14.0 * math.sin(t * 1.1) * idle * (0.5 + 0.5 * math.sin(t * 0.37))
        head_pitch = -6.0 * math.sin(self.gait * 2) * mf
        whisker = 6.0 * math.sin(t * 9.0) * (0.3 + 0.7 * idle)

        # --- comer
        for f in self.food_items.values():
            if f["eaten"] and f["eat_t"] < 0 and np.linalg.norm(self.pos[:2] - f["pos"][:2]) < 0.6 \
                    and abs(self.pos[2] - f["pos"][2]) < 0.5:
                f["eat_t"] = 0.0
                self._eat_t = 0.0
                self.particles.burst(f["pos"] + [0, 0, 0.3], 28, CRUMBS[f["kind"]], speed=(0.6, 1.8), up=(1.5, 3.5),
                                     size=0.08, life=1.0, floor_z=f["pos"][2] + 0.01)
        if self._eat_t >= 0:
            self._eat_t += dt
            head_pitch += 22.0 * max(0.0, math.sin(self._eat_t * 26)) * (1 - self._eat_t / 0.8)
            if self._eat_t > 0.8:
                self._eat_t = -1

        # --- comemoração (pulinhos + giro)
        spin = 0.0
        if self._pending_celebrate and self.seg is None and np.linalg.norm(self.pos - self.button_pos) < 0.3:
            self._start_celebration()
        if self._hop_t >= 0:
            self._hop_t += dt
            ht = self._hop_t
            self._press = min(1.0, ht * 7) if ht < 0.5 else max(0.0, 1 - (ht - 0.5) * 4)
            if ht < 1.2:
                bounce += 0.55 * abs(math.sin(math.pi * ht / 0.6))
            spin = 360.0 * _smooth(min(1.0, ht / 1.2))
            self._place_button()
            if ht > 1.5:
                self._hop_t = -1

        self.rig.pose(self.pos, self.yaw, self.pitch, gait=self.gait, stride=self.stride, bounce=bounce, roll=roll,
                      breathe=breathe, head_yaw=head_yaw, head_pitch=head_pitch, whisker=whisker, spin=spin)

        # --- comidas: giram devagar e flutuam; somem encolhendo ao serem comidas
        hide_above = self.camera_mode != "geral"
        for f in self.food_items.values():
            above = hide_above and round(f["pos"][2] / FLOOR_H) > self.cur_floor
            if f["eat_t"] < 0:
                f["item"].setVisible(not above)
                f["glow"].setVisible(not above)
                if above:
                    continue
            if f["eat_t"] >= 0:
                f["eat_t"] += dt
                s = max(0.0, 1 - f["eat_t"] / 0.45)
                if s <= 0:
                    f["item"].setVisible(False)
                    f["glow"].setVisible(False)
                    continue
            else:
                s = 1.0
            p = f["pos"]
            item = f["item"]
            item.resetTransform()
            item.scale(1.6 * s, 1.6 * s, 1.6 * s)
            item.rotate(math.degrees(t * 0.8 + f["phase"]), 0, 0, 1)
            item.translate(p[0], p[1], p[2] + 0.35 + 0.08 * math.sin(t * 2.2 + f["phase"]))
            pulse = 0.5 + 0.5 * math.sin(t * 3 + f["phase"])
            r = 0.55 + 0.1 * pulse
            g = f["glow"]
            g.resetTransform()
            g.scale(r * s, r * s, 0.01)
            g.translate(p[0], p[1], p[2] + 0.012)
            set_rgba(g, (1.0, 0.85, 0.35, 0.22 + 0.2 * pulse))

        # --- botão (some se estiver num andar escondido) e brilho quando liberado
        btn_above = hide_above and round(self.button_pos[2] / FLOOR_H) > self.cur_floor
        self.btn_base.setVisible(not btn_above)
        (self.btn_gray if self.button_locked else self.btn_red).setVisible(not btn_above)
        if self.button_locked or btn_above:
            self.btn_glow.setVisible(False)
        else:
            pulse = 0.5 + 0.5 * math.sin(t * 4)
            self.btn_glow.setVisible(True)
            self.btn_glow.resetTransform()
            rr = 0.85 + 0.15 * pulse
            self.btn_glow.scale(rr, rr, 0.01)
            self.btn_glow.translate(self.button_pos[0], self.button_pos[1], self.button_pos[2] + 0.012)
            set_rgba(self.btn_glow, (1.0, 0.35, 0.3, 0.22 + 0.3 * pulse))

        self.particles.step(dt)

        # --- câmera
        if self._cam_goal is not None:
            ge, gd = self._cam_goal
            kc = 1 - math.exp(-dt * 4)
            self.opts["elevation"] += (ge - self.opts["elevation"]) * kc
            self.opts["distance"] += (gd - self.opts["distance"]) * kc
            if abs(ge - self.opts["elevation"]) < 0.3 and abs(gd - self.opts["distance"]) < 0.1:
                self._cam_goal = None
        elif self.camera_mode == "cima":
            self.opts["elevation"] = 89.0  # mantém a vista de cima (zoom e giro continuam livres)
        c = self.opts["center"]
        cur = np.array([c.x(), c.y(), c.z()])
        if self.follow:
            goal = self.pos.copy()
            k = 1 - math.exp(-dt * (5.0 if self.camera_mode == "cima" else 2.5))
        else:
            goal = np.array([cur[0], cur[1], self.cur_floor * FLOOR_H])
            k = 1 - math.exp(-dt * 4)
        self.opts["center"] = QVector3D(*(cur + (goal - cur) * k))
        self.update()
