"""Synthetic pictures of thin transparent film on a sheet, for the tests of thinfilm.py. No real pixels.

  * a white table (255) with a sheet on it; the layer is made of rows of coarse bright grain
  * attached film: the layer seen through the film, darker and slightly blurred
  * uncovered layer: the grain itself, saturated where the lamp is bright
  * creased film: ragged groups of saturated reflections with soft borders
  * uneven light, about a factor of 3 across the sheet
Bright spots, black objects and a border of the sheet can be added. The same seed gives the
same pixels. Rectangles are (x0, x1, y0, y1) in whole-picture pixels, x1 and y1 excluded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np

WIDTH, HEIGHT = 2448, 2048
BACKGROUND = 255
BLACK_GREY = 4.0
Rect = Tuple[int, int, int, int]

# ---- 料层纹理的参数（见 test_thinfilm.py 的标定测试）----
# 横带：沿 x 的 σ 60、沿 y 的 σ 8 的平滑噪声，取对数幅度 0.25（截在 ±2 个标准差）。
BAND_SIGMA = (60.0, 8.0)
BAND_AMP = 0.25
# 亮丝：沿 x 的 σ 2、沿 y 的 σ 0.7，对数幅度 0.18（截在 ±3）。
STREAK_SIGMA = (2.0, 0.7)
STREAK_AMP = 0.18
# 像素尺度的颗粒：σ 0.6，对数幅度 0.12（截在 ±3）。
FINE_SIGMA = 0.6
FINE_AMP = 0.12
# 膜贴着时：压暗的系数、虚的程度（高斯 σ，像素）。
FILM_SCALE = 0.57
FILM_BLUR = 1.3
# 传感器噪声的标准差（灰度）= clip(NOISE_BASE + NOISE_SLOPE × 亮度, 1, 3)。
NOISE_BASE = 1.5
NOISE_SLOPE = 0.02
GLARE_SIGMA = (48.0, 16.0 / 3.0)
# 反光条的边是碎的：大的平滑噪声上再叠一层 σ 3 的、幅度 0.5 的。
GLARE_FINE_SIGMA = 3.0
GLARE_FINE_AMP = 0.5
GLARE_SOFT = 0.35
GLARE_ADD = 450.0


@dataclass(frozen=True)
class ThinScene:
    """一个画面。没写的地方都是膜平贴着。"""

    seed: int = 0
    # 料片的范围；范围外是白背景。
    sheet: Rect = (250, 2250, 200, 1900)
    level: float = 150.0
    # 料片上最亮的地方和最暗的地方亮度之比，以及从亮到暗的方向（度，0 是从左往右变暗，90 是从上往下变暗）。
    light_ratio: float = 3.0
    light_angle: float = 0.0
    # 整体的亮度倍数（曝光、增益、灯有一点变化）。
    gain: float = 1.0
    film_scale: float = FILM_SCALE
    film_blur: float = FILM_BLUR
    # 料层露着的矩形。
    bare: Tuple[Rect, ...] = ()
    # 皱的膜（反光）的矩形，和其中拍满的大约占多少。
    glare: Tuple[Rect, ...] = ()
    glare_cover: float = 0.45
    # 小亮点：(圆心 x, 圆心 y, 半径)，像素。
    glints: Tuple[Tuple[float, float, float], ...] = ()
    # 成块、形状规整的拍满的东西（边软 1 个像素）：("disc", cx, cy, r)、("ring", cx, cy, 外半径, 内半径)、
    # ("rect", cx, cy, 宽, 高, 转角度数)。都是整图坐标，像素。
    solids: Tuple[tuple, ...] = ()
    # 黑的东西的矩形。
    black: Tuple[Rect, ...] = ()
    noise: bool = True
    # 范围外的背景：灰度在 background_low 到 255 之间均匀地乱跳（255 就是一片拍满，和以前一样，不多抽随机数）。
    background_low: int = 255


def _norm(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-9)


def _smooth_noise(rng: np.random.Generator, shape, sx: float, sy: float) -> np.ndarray:
    raw = rng.standard_normal(shape).astype(np.float32)
    return _norm(cv2.GaussianBlur(raw, (0, 0), sigmaX=sx, sigmaY=sy))


def layer_texture(rng: np.random.Generator, shape=(HEIGHT, WIDTH)) -> np.ndarray:
    """料层的纹理，中位数归一到 1。"""
    band = _smooth_noise(rng, shape, *BAND_SIGMA)
    streak = _smooth_noise(rng, shape, *STREAK_SIGMA)
    fine = _smooth_noise(rng, shape, FINE_SIGMA, FINE_SIGMA)
    t = np.exp(BAND_AMP * np.clip(band, -2, 2) + STREAK_AMP * np.clip(streak, -3, 3) + FINE_AMP * np.clip(fine, -3, 3))
    return (t / np.median(t)).astype(np.float32)


def illumination(s: ThinScene, shape=(HEIGHT, WIDTH)) -> np.ndarray:
    """灯的亮度，料片上从 1 变到 1 / light_ratio（按对数线性变化）。"""
    h, w = shape
    x0, x1, y0, y1 = s.sheet
    a = math.radians(s.light_angle)
    dx, dy = math.cos(a), math.sin(a)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    proj = xx * dx + yy * dy
    corners = [cx * dx + cy * dy for cx in (x0, x1) for cy in (y0, y1)]
    lo, hi = min(corners), max(corners)
    u = np.clip((proj - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    return (s.light_ratio ** (-u)).astype(np.float32)


def _mask(shape, rects) -> np.ndarray:
    m = np.zeros(shape, bool)
    for x0, x1, y0, y1 in rects:
        m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
    return m


def _solid_layer(shape, solids) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for sh in solids:
        kind = sh[0]
        if kind == "disc":
            cv2.circle(m, (int(round(sh[1])), int(round(sh[2]))), int(round(sh[3])), 1, -1)
        elif kind == "ring":
            ring = np.zeros(shape, np.uint8)
            cv2.circle(ring, (int(round(sh[1])), int(round(sh[2]))), int(round(sh[3])), 1, -1)
            cv2.circle(ring, (int(round(sh[1])), int(round(sh[2]))), int(round(sh[4])), 0, -1)
            m |= ring
        elif kind == "rect":
            pts = cv2.boxPoints(((float(sh[1]), float(sh[2])), (float(sh[3]), float(sh[4])), float(sh[5])))
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        else:
            raise ValueError(f"不认识的形状 {kind!r}")
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)


def render(s: ThinScene) -> np.ndarray:
    """画出一张 2448×2048 的 8 位灰度图。"""
    rng = np.random.default_rng(s.seed)
    shape = (HEIGHT, WIDTH)
    radiance = s.level * s.gain * illumination(s, shape) * layer_texture(rng, shape)
    # 膜贴着：压暗、虚一点（对没有截断的亮度做，拍满只在传感器上发生）
    out = cv2.GaussianBlur(s.film_scale * radiance, (0, 0), s.film_blur) if s.film_blur > 0 else s.film_scale * radiance
    bare = _mask(shape, s.bare)
    out[bare] = radiance[bare]
    if s.glare:
        g = _mask(shape, s.glare)
        m = _norm(_smooth_noise(rng, shape, *GLARE_SIGMA)
                  + GLARE_FINE_AMP * _smooth_noise(rng, shape, GLARE_FINE_SIGMA, GLARE_FINE_SIGMA))
        thr = float(np.quantile(m[g], 1.0 - s.glare_cover)) if g.any() else 0.0
        soft = np.clip((m - thr) / GLARE_SOFT + 0.5, 0.0, 1.0)
        out[g] += GLARE_ADD * soft[g]
    if s.glints:
        yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
        for cx, cy, r in s.glints:
            d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            out += GLARE_ADD * np.clip((r - d) / 2.0 + 0.5, 0.0, 1.0)
    if s.solids:
        out += GLARE_ADD * _solid_layer(shape, s.solids)
    blk = _mask(shape, s.black)
    out[blk] = BLACK_GREY
    if s.noise:
        sigma = np.clip(NOISE_BASE + NOISE_SLOPE * out, 1.0, 3.0)
        out = out + sigma * rng.standard_normal(shape).astype(np.float32)
    on_sheet = _mask(shape, [s.sheet])
    out[~on_sheet] = BACKGROUND
    if s.background_low < BACKGROUND:
        out[~on_sheet] = rng.integers(s.background_low, BACKGROUND + 1, int((~on_sheet).sum())).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
