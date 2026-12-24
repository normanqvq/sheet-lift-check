"""Synthetic pictures of a sheet corner with white film (2448x2048, 8-bit grey). No real pixels.

`Scene` describes one picture and `render()` draws it; `render_labels()` gives the class map.
All coordinates are whole-picture pixels.

    corner, tilt_left, tilt_top    where the sheet corner is and how its two edges lean
    band_left, band_top            how wide the film was pulled back along each edge (0 = attached)
    layer                          look of the uncovered layer: black, lit, mixed, dim, grey ...
    backdrop                       "white" or "dark", what lies behind the sheet
    paper_left, paper_top          grey level of paper outside the two edges; above 255 means
                                   overexposed, it is clipped at the very end
    shadow_px, shadow_k,           a shadow of the sheet on the paper: width, darkness, softness
      shadow_sigma(_left/_top)
    smear_x, smear_y, defocus      motion smear and defocus, applied before noise and clipping
    cover_*                        a dark object over the corner with hard, ramped or soft borders
    cup, arm ...                   out-of-focus parts between camera and sheet

Several of these exist to draw pictures that try to fool the check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.special import erf

WIDTH, HEIGHT = 2448, 2048
BAR_GREY = 6
PLATE_GREY = 235
EDGE_LINE_GREY = 40  # 料片边上的暗线
EDGE_LINE_PX = 8
# ---- 深色背景 ----
DARK_GREY = 4  # 料片后面的黑
PAD_GREY = 48
DARK_EDGE_LINE_GREY = 17
DARK_EDGE_LINE_PX = 4
# 类别图用的类别号，和 scripts/train/regions.py 的 CLASSES 下标相同：膜、有纹的料层、黑、虚的、白。
FILM, LIT, BLACK, BLUR, WHITE = 0, 1, 2, 3, 4
UNLABELLED = 255


@dataclass
class Scene:
    """一个画面。`tilt_left` / `tilt_top` 是两条边的倾角（度）：左边缘 x = tan(tilt_left)·y + 常数，上边缘 y = tan(tilt_top)·x + 常数。"""

    corner: Tuple[float, float] = (1150.0, 660.0)
    tilt_left: float = -1.5
    tilt_top: float = -2.0
    # 两条边上露出的宽度，和沿边露出多长（像素）。
    band_left: float = 0.0
    band_top: float = 0.0
    band_len: float = 700.0
    # 角上露出的三角形的直角边长（像素）。
    triangle: float = 0.0
    layer: str = "dark"
    film: int = 160
    # 膜靠左边 60 像素以内过曝成 255，边上的暗线也看不见。
    film_saturated: bool = False
    arm: Optional[str] = None
    hose_shift: float = 0.0
    cup: bool = False
    cup_offset: Tuple[float, float] = (90.0, 90.0)
    cup_radius: int = 75
    cup_grey: float = 47.0
    blur: float = 12.0
    # 料片的角被带着往里缩：沿两条边 `pull_len` 个像素以内，料片的轮廓向里弯，角上缩进 `pull_in` 个像素；膜仍然贴在料片上。
    pull_in: float = 0.0
    pull_len: float = 400.0
    sheet: bool = True
    seed: int = 0
    backdrop: str = "white"
    # arm="below" 时，虚的机械手盖住角下方这么多像素以下的全部（还有角右方 560 个像素以右）。
    arm_below: float = 170.0
    inner_band: float = 0.0
    inner_band_grey: float = 30.0
    teeth: float = 0.0
    # ---- 料片下面垫白纸----
    # 料片外面的灰度：上边缘以上（连同角的左上方）是 `paper_top`，左边缘以左、上边缘以下是 `paper_left`；None 照 backdrop 画。
    # 只换料片外面，料片、机械手照旧画在上面；纸上的噪声用单独的随机数，不占画面主体的那一串。
    paper_left: Optional[float] = None
    paper_top: Optional[float] = None
    # layer="grey" 时料层的灰度（均匀的深灰，起伏只有 1 个灰度左右）。
    layer_grey: float = 35.0
    # 料片边上暗线的宽度（像素）；0 照 backdrop 的默认（白色背景 8，深色背景 4）。
    line_px: int = 0
    line_grey: float = 0.0
    shadow_px: float = 0.0
    shadow_k: float = 1.0
    shadow_sigma: float = 0.0
    shadow_sigma_left: Optional[float] = None
    shadow_sigma_top: Optional[float] = None
    # ---- 拍的时候画面在动 ----
    smear_x: int = 0
    smear_y: int = 0
    # 整张画面不分方向的高斯虚化（σ，像素；失焦）。和拖影在同一步做（先拖影、再虚化，都在加噪声、截到 255 之前）。0 是不虚化。
    defocus: float = 0.0
    # ---- 盖在角上的暗东西 ----
    # 灰度 `cover_grey`（0 是不画）；离左边、上边的距离（向里为正）在 -cover_out 到 cover_in 之间、沿边 cover_len 以内的地方。
    # 左边（离左边缘的距离）两条边界：cover_ramp_left 大于 0 是这么宽的直坡，否则 cover_sigma_left 大于 0 是高斯，否则硬的；上边一样。
    cover_grey: float = 0.0
    cover_out: float = 0.0
    cover_in: float = 0.0
    cover_len: float = 700.0
    cover_ramp_left: float = 0.0
    cover_ramp_top: float = 0.0
    cover_sigma_left: float = 0.0
    cover_sigma_top: float = 0.0


def _dark_background(seed: int) -> np.ndarray:
    img = np.full((HEIGHT, WIDTH), float(DARK_GREY), np.float32)
    pad = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(pad, [np.array([[1150, 740], [1260, 850], [1150, 960], [1040, 850]], np.int32)], 1)
    grain = np.random.default_rng(seed + 1000).normal(0, 4, img.shape).astype(np.float32)
    img[pad == 1] = PAD_GREY + grain[pad == 1]
    cv2.line(img, (1030, 935), (1084, 992), 255.0, 9)
    return img


def _background() -> np.ndarray:
    img = np.full((HEIGHT, WIDTH), 255.0, np.float32)
    img[0:1100, 0:1900] = BAR_GREY
    img[480:540, 1350:1450] = 255
    img[0:1100, 1900:] = PLATE_GREY
    for y in (560, 640):
        img[y:y + 2, 2000:2440] = 200
    return img


def render(scene: Scene) -> np.ndarray:
    """画出这个画面，返回 2048×2448 的 uint8 灰度图。"""
    return _draw(scene)[0]


def render_labels(scene: Scene) -> np.ndarray:
    """这个画面每个像素是哪一类（uint8，和 `render` 同尺寸）；255 表示不标。"""
    return _draw(scene)[1]


def render_both(scene: Scene) -> Tuple[np.ndarray, np.ndarray]:
    """一次画出 (画面, 类别图)，比分两次调用省一半时间。"""
    return _draw(scene)


def _draw_inner_band(scene: Scene, img: np.ndarray, labels: np.ndarray, on: np.ndarray, dl: np.ndarray, dt: np.ndarray) -> None:
    """料片两条边里侧的暗带和它里沿伸出的齿（`Scene.inner_band`、`Scene.teeth`），直接画在 img、labels 上。"""
    w = scene.inner_band
    band = on & ((dl < w) | (dt < w))
    img[band] = scene.inner_band_grey
    labels[band] = UNLABELLED
    if scene.teeth <= 0:
        return
    rng = np.random.default_rng(scene.seed + 3000)

    def teeth_along(n: int) -> Tuple[np.ndarray, np.ndarray]:
        # 沿边每个位置上齿的长度（0 是没有齿）和灰度。齿沿边 1 到 2 个像素宽，所以起点的概率按平均宽度 1.5 折算；
        # 两个齿之间至少空 2 个像素：沿边 5 个像素平均的剖面上齿最多占 3 行，不会把暗带量宽（“零星的齿”）。
        length = np.zeros(n, np.float32)
        grey = np.zeros(n, np.float32)
        i = 0
        while i < n:
            if rng.random() < scene.teeth / 1.5:
                k = int(rng.integers(1, 3))
                length[i:i + k] = rng.uniform(8, 12)
                grey[i:i + k] = rng.uniform(20, 40)
                i += k + 2
            else:
                i += 1
        return length, grey

    yi, xi = np.mgrid[0:HEIGHT, 0:WIDTH]
    # 左边缘的齿按行（整图 y）排，上边缘的齿按列（整图 x）排；都从暗带的里沿往膜里伸。
    l_len, l_grey = teeth_along(HEIGHT)
    t_len, t_grey = teeth_along(WIDTH)
    left = on & (dl >= w) & (dl < w + l_len[yi]) & (dt >= w)
    top = on & (dt >= w) & (dt < w + t_len[xi]) & (dl >= w)
    img[left] = l_grey[yi][left]
    img[top] = t_grey[xi][top]
    labels[left | top] = UNLABELLED


def _draw_paper(scene: Scene, img: np.ndarray, labels: np.ndarray, dl: np.ndarray, dt: np.ndarray) -> None:
    """料片外面垫的东西（`Scene.paper_left`、`Scene.paper_top`），直接画在 img、labels 上。"""
    noise = np.random.default_rng(scene.seed + 4000).normal(0, 2, img.shape).astype(np.float32)
    for grey, where in ((scene.paper_top, dt < 0), (scene.paper_left, (dl < 0) & (dt >= 0))):
        if grey is None:
            continue
        img[where] = grey + noise[where]
        labels[where] = WHITE if grey >= 200 else (BLACK if grey < 20 else UNLABELLED)


def _draw(scene: Scene) -> Tuple[np.ndarray, np.ndarray]:
    """画面和它的类别图一起画，保证两者对得上。"""
    rng = np.random.default_rng(scene.seed)
    if scene.backdrop not in ("white", "dark"):
        raise ValueError(f"backdrop 只能是 white / dark，这里是 {scene.backdrop!r}")
    dark = scene.backdrop == "dark"
    img = _dark_background(scene.seed) if dark else _background()
    labels = np.full(img.shape, UNLABELLED, np.uint8)
    labels[img == 255] = WHITE
    labels[img == (DARK_GREY if dark else BAR_GREY)] = BLACK
    line_px, line_grey = (DARK_EDGE_LINE_PX, DARK_EDGE_LINE_GREY) if dark else (EDGE_LINE_PX, EDGE_LINE_GREY)
    if scene.line_px > 0:
        line_px = scene.line_px
    if scene.line_grey > 0:
        line_grey = scene.line_grey
    cx, cy = scene.corner
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    # 到左边缘的水平距离、到上边缘的竖直距离；都大于等于 0 才在料片上。
    dl = xx - (cx + math.tan(math.radians(scene.tilt_left)) * (yy - cy))
    dt = yy - (cy + math.tan(math.radians(scene.tilt_top)) * (xx - cx))
    if scene.pull_in > 0:
        # 轮廓从离角 pull_len 处开始往里偏，越靠近角缩进越多（直线变化），到角上缩进 pull_in。
        dl0, dt0 = dl, dt
        dl = dl0 - scene.pull_in * np.clip(1 - np.maximum(dt0, 0) / scene.pull_len, 0, 1)
        dt = dt0 - scene.pull_in * np.clip(1 - np.maximum(dl0, 0) / scene.pull_len, 0, 1)
    if scene.paper_left is not None or scene.paper_top is not None:
        _draw_paper(scene, img, labels, dl, dt)
    if scene.sheet:
        on = (dl >= 0) & (dt >= 0)
        film = scene.film + rng.normal(0, 3, img.shape).astype(np.float32)
        img[on] = film[on]
        labels[on] = FILM
        line = on & ((dl < line_px) | (dt < line_px))
        if scene.film_saturated:
            hot = on & (dl < 60)
            img[hot] = 255
            labels[hot] = WHITE
            line &= ~hot
        img[line] = line_grey
        labels[line] = UNLABELLED
        if scene.inner_band > 0:
            _draw_inner_band(scene, img, labels, on, dl, dt)
        bare = on & (
            ((dl < scene.band_left) & (dt < scene.band_len))
            | ((dt < scene.band_top) & (dl < scene.band_len))
            | (dl + dt < scene.triangle)
        )
        if scene.layer == "dark":
            layer = 5 + rng.normal(0, 1, img.shape)
        elif scene.layer == "lit":
            layer = 110 + 45 * np.sign(np.sin(xx * (math.pi / 3))) + rng.normal(0, 8, img.shape)
            layer = np.where(rng.random(img.shape) < 0.05, 210.0, layer)
        elif scene.layer == "mixed":
            layer = 25 + 15 * np.sign(np.sin(xx * (math.pi / 3))) + rng.normal(0, 6, img.shape)
            layer = np.where(rng.random(img.shape) < 0.05, 80.0, layer)
        elif scene.layer == "streaky":
            # 每一列有自己的亮度（竖向的细纹），再加逐像素的噪声。
            layer = 38 + np.repeat(rng.normal(0, 14, (1, WIDTH)), HEIGHT, axis=0) + rng.normal(0, 7, img.shape)
            band = np.clip(1.5 - np.abs(((xx + 20) % 64) - 32) / 8, 0, 1)
            wave = 0.5 + 0.5 * np.sin(yy * (2 * math.pi / 180) + np.floor((xx + 20) / 64) * 2.0)
            layer = layer + 110 * band * wave * (rng.random(img.shape) < 0.6)
            layer = np.where(rng.random(img.shape) < 0.03, 200.0, layer)
            layer = np.clip(layer, 3, 255)
        elif scene.layer == "bright":
            layer = 130 + 25 * np.sign(np.sin(xx * (math.pi / 3))) + rng.normal(0, 6, img.shape)
        elif scene.layer == "dim":
            field = cv2.GaussianBlur(np.random.default_rng(scene.seed + 2000).normal(0, 1, img.shape).astype(np.float32), (0, 0), 12)
            field /= float(field.std())
            glow = (2 * np.clip((field + 0.1) / 0.4, 0, 1) + 11 * np.clip((field - 0.45) / 0.65, 0, 1)
                    + 6 * np.clip((field - 1.05) / 0.6, 0, 1))
            layer = 5.5 + glow + np.repeat(rng.normal(0, 1.0, (1, WIDTH)), HEIGHT, axis=0) + rng.normal(0, 1.5, img.shape)
            layer = np.where(rng.random(img.shape) < 0.02, 28.0, layer)
            layer = np.clip(layer, 2, 255)
        elif scene.layer == "grey":
            layer = scene.layer_grey + rng.normal(0, 1.0, img.shape)
        else:
            raise ValueError(f"layer 只能是 dark / lit / mixed / streaky / bright / dim / grey，这里是 {scene.layer!r}")
        img[bare] = layer.astype(np.float32)[bare]
        labels[bare] = BLACK if scene.layer == "dark" else LIT
    if scene.cover_grey > 0:
        w = _cover_weight(scene, dl, dt)
        img = img * (1 - w) + scene.cover_grey * w
        labels[w >= 0.05] = UNLABELLED
    # 镜头本身的一点点模糊：在焦的边也不是一个像素就跳过去的。
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    # ---- 机械手：单独画在一层上，连同它的范围一起模糊，再盖上去 ----
    arm = np.zeros_like(img)
    mask = np.zeros_like(img)
    if scene.cup:
        c = (int(cx + scene.cup_offset[0]), int(cy + scene.cup_offset[1]))
        cv2.circle(arm, c, scene.cup_radius, float(scene.cup_grey), -1)
        cv2.circle(mask, c, scene.cup_radius, 1.0, -1)
    if scene.arm == "edge":
        p0, p1 = (int(cx - 60), int(cy + 200)), (int(cx + 140), int(cy + 350))
        cv2.rectangle(arm, p0, p1, 20.0, -1)
        cv2.rectangle(mask, p0, p1, 1.0, -1)
    elif scene.arm == "corner":
        p0, p1 = (int(cx - 400), int(cy - 400)), (int(cx + 400), int(cy + 400))
        cv2.rectangle(arm, p0, p1, 250.0, -1)
        cv2.circle(arm, (int(cx + 60), int(cy + 80)), 120, 30.0, -1)
        cv2.rectangle(mask, p0, p1, 1.0, -1)
    elif scene.arm == "hose":
        cv2.line(arm, (900, 1200), (1500, 1300), 10.0, 60)
        cv2.line(mask, (900, 1200), (1500, 1300), 1.0, 60)
    elif scene.arm == "hose_along":
        slope = math.tan(math.radians(scene.tilt_left))
        p0 = (int(cx + slope * 300 + scene.hose_shift), int(cy + 300))
        p1 = (int(cx + slope * (HEIGHT - cy) + scene.hose_shift), HEIGHT)
        cv2.line(arm, p0, p1, 10.0, 60)
        cv2.line(mask, p0, p1, 1.0, 60)
    elif scene.arm == "below":
        for p0, p1 in (((0, int(cy + scene.arm_below)), (WIDTH, HEIGHT)), ((int(cx + 560), 0), (WIDTH, HEIGHT))):
            cv2.rectangle(arm, p0, p1, 20.0, -1)
            cv2.rectangle(mask, p0, p1, 1.0, -1)
    elif scene.arm is not None:
        raise ValueError(f"arm 只能是 None / edge / corner / hose / hose_along / below，这里是 {scene.arm!r}")
    if mask.any():
        arm = cv2.GaussianBlur(arm, (0, 0), scene.blur)
        mask = cv2.GaussianBlur(mask, (0, 0), scene.blur)
        img = img * (1 - mask) + arm
        labels[mask >= 0.05] = UNLABELLED
        labels[mask >= 0.5] = BLUR
    noise = rng.normal(0, 1.5, img.shape).astype(np.float32)
    moving = max(scene.smear_x, scene.smear_y) > 1
    if moving or scene.defocus > 0:
        # 拖的是进相机的光（连同纸上的影子、拍满之前的真值），传感器的噪声在拖完之后才加；失焦也一样。
        if scene.shadow_px > 0:
            img *= 1 - _shadow_mask(scene, dl, dt) * (1 - scene.shadow_k)
        if moving:
            img = cv2.blur(img, (max(scene.smear_x, 1), max(scene.smear_y, 1)))
        if scene.defocus > 0:
            img = cv2.GaussianBlur(img, (0, 0), scene.defocus)
        img = img + noise
    else:
        # 不拖的画面照原来的先后画（先加噪声再乘影子），和加拖影这一项之前逐个像素相同。
        img += noise
        if scene.shadow_px > 0:
            img *= 1 - _shadow_mask(scene, dl, dt) * (1 - scene.shadow_k)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8), labels


def _cover_weight(scene: Scene, dl: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """盖在角上的暗东西的权重（0 到 1），见 `Scene.cover_grey`。"""

    def step(d: np.ndarray, ramp: float, sigma: float) -> np.ndarray:
        if ramp > 0:
            return np.clip(d / ramp + 0.5, 0.0, 1.0).astype(np.float32)
        if sigma > 0:
            return (0.5 * (1.0 + erf(d / (sigma * math.sqrt(2.0))))).astype(np.float32)
        return (d >= 0).astype(np.float32)

    left = (scene.cover_ramp_left, scene.cover_sigma_left)
    top = (scene.cover_ramp_top, scene.cover_sigma_top)
    outer = step(dl + scene.cover_out, *left) * step(dt + scene.cover_out, *top)
    inner = step(dl - scene.cover_in, *left) * step(dt - scene.cover_in, *top)
    return outer * (1 - inner) * ((dl < scene.cover_len) & (dt < scene.cover_len))


def _shadow_mask(scene: Scene, dl: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """影子的权重（0 到 1）：料片外面、离两条边都不到 `shadow_px` 的地方是 1，外缘按高斯虚化 `shadow_sigma` 个像素
    （左边、上边写了 `shadow_sigma_left` / `shadow_sigma_top` 的用各自的）。"""
    w = scene.shadow_px
    s_left = scene.shadow_sigma if scene.shadow_sigma_left is None else scene.shadow_sigma_left
    s_top = scene.shadow_sigma if scene.shadow_sigma_top is None else scene.shadow_sigma_top

    def step(d: np.ndarray, s: float) -> np.ndarray:
        if s <= 0:
            return (d >= 0).astype(np.float32)
        return (0.5 * (1.0 + erf(d / (s * math.sqrt(2.0))))).astype(np.float32)

    return step(dl + w, s_left) * step(dt + w, s_top) * ((dl < 0) | (dt < 0))
