"""A separate check for thin transparent film, from ONE picture taken after the pull.

White film is opaque, so `cornergap.py` can measure a gap between two edges. Through a thin
transparent film the layer underneath is visible even while the film is attached, so a gap
says nothing. What shows a separated film are creases: they reflect the lamp.

1. `region` in the configuration is a rectangle that lies completely on the sheet, near the
   peel corner, about 800 px wide. Only this part is read.
2. It is cut into cells. Every cell gets five readings (`cell_features`): share of saturated
   pixels, median grey, two measures of fine contrast, and crispness.
3. A cell is glare (saturated, in connected ragged groups; compact regular shapes do not
   count, see `_solid_mask`), bare layer (crisp, strong grain), or flat film (soft grain).
4. Checks that come first and give "unsure": the region leaves the picture, a border is
   mostly saturated (background came in), or too many black cells (something in the way).
5. Enough glare or bare cells: "success". Almost none of them and mostly flat film: "fail".
   Everything else: "unsure".

A small network can be added as a second key; it can only turn a success into "unsure".

*** A wrong "success" is the expensive error. `_BOUNDS` limits what a configuration may set, ***
*** so that no check can be switched off by a threshold. The thresholds were chosen by hand  ***
*** and have to be measured again for any new camera position.                               ***
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# ======== 常量 ======== #

# 和 lift_check.py 里的 VERSION 必须相同：lift_check.py 加载它时会核对。
VERSION = "1.10.0"
RESULTS = ("success", "fail", "unsure")
# 小格的边长（像素）。
CELL = 16
# 算滤波时范围四周多带进来的像素（照片够大时）：范围边上的小格不受这一块的边界影响。
MARGIN = 16


# 第二把钥匙（小网络）：类别号就是下标，和 scripts/train/thin_patches.py 的 CLASSES 一样。
MODEL_CLASSES = ("flat", "crease", "bare", "other")
# 算“起膜的”的类别号：crease（皱的膜）、bare（露出的料层）。
MODEL_LIFT = (1, 2)
# 不算“起膜的”的类别号：flat（平的膜）、other（别的东西）。
MODEL_REST = (0, 3)
# 网络的分数绝对值超过这个就当作算不出来：opencv 把 +无穷大截成 FLT_MAX（约 3.4e38），np.isfinite 看不出来。
MODEL_HUGE = 1e30
# 网络的输出每 MODEL_STRIDE 个像素一格；第 (i, j) 格的中心在送进去的那一块的像素 (MODEL_STRIDE·j, MODEL_STRIDE·i)。
MODEL_STRIDE = 4
# 送进网络的一块比判断的范围四周各多这么多像素（照片够大时）：一格看周围 41×41 个像素（半边 20），
# 多留 24 个，范围里的格和在整张照片上算出来的一样。
MODEL_MARGIN = 24


class ThinError(ValueError):
    """照片或者参数不对（不是判定结果）。"""


@dataclass(frozen=True)
class ThinSetup:
    """判断的范围。"""

    # (x0, x1, y0, y1)，整图坐标，像素，x1、y1 不含。宽和高不是 CELL 的整数倍时，从右边和下边往里收到整格（x0、y0 不动）。
    region: Tuple[int, int, int, int]


@dataclass(frozen=True)
class ThinLimits:
    """门限。小格的读数见 `cell_features`；“格”都是 CELL × CELL 的小格。"""

    # 灰度不低于这个算拍满。
    sat_level: int = 250
    # 反光的格：sat 不低于 glare_sat；连成 glare_blob 格以上（8 邻接）才算数；成块的反光格不少于 glare_min 判 success。
    glare_sat: float = 0.5
    glare_blob: int = 4
    glare_min: int = 100
    solid_area: int = 2048
    solid_min: float = 0.85
    solid_close: int = 13
    # 露着的格：crisp 不低于 bare_crisp、grain_rel 不低于 bare_grain、grain_iqr 不低于 bare_iqr、med 不低于 bare_med（而且不是反光的格）；
    # 不少于 bare_min 判 success。
    bare_crisp: float = 1.0
    bare_grain: float = 0.12
    bare_iqr: float = 0.08
    bare_min: int = 300
    bare_med: float = 35
    # 平的膜：sat 低于 flat_sat、crisp 低于 flat_crisp、med 在 flat_med 之间（含两头）；占 flat_frac 以上才能判 fail。
    flat_sat: float = 0.02
    flat_crisp: float = 0.9
    flat_med: Tuple[float, float] = (8, 200)
    flat_frac: float = 0.9
    # 判 fail 还要：反光的格（不要求成块）不超过 quiet_glare，露着的格不超过 quiet_bare。
    quiet_glare: int = 1
    quiet_bare: int = 8
    # 四条边上各取 2 格厚的一条：sat 不低于 edge_sat 的格超过 edge_white，就是背景进来了，判 unsure。
    edge_white: float = 0.6
    edge_sat: float = 0.98
    edge_glare: float = 0.8
    # med 低于 black_med 的格超过 black_frac，就是大片黑的（被挡住了），判 unsure。
    black_med: float = 8
    black_frac: float = 0.3
    # 范围至少要这么多格见方。
    min_cells: int = 20
    model_min: float = 0.55


@dataclass(frozen=True)
class ThinVerdict:
    """判定结果。格数都是 CELL × CELL 的小格。"""

    result: str
    reason: str
    # 成块的反光格（连成 glare_blob 格以上）、全部反光格（不要求成块）、露着的格。
    glare_cells: int
    glare_all: int
    bare_cells: int
    # 平的膜占判断的格的比例。
    flat_frac: float
    # 判断的格数（范围收到整格以后）；范围超出照片时是 0。
    cells: int
    # 成块的反光格和露着的格合起来的外接矩形，(x0, x1, y0, y1) 整图坐标，像素，x1、y1 不含；没有这两种格时是 None。
    box: Optional[Tuple[int, int, int, int]]
    # 成块的反光格和露着的格的面积（像素²）。
    area_px: int
    # 成块、形状规整、不计入反光的拍满的像素数（范围里）。
    solid_px: int
    # 0 到 1 的把握：success 是 min(1, max(反光 ÷ glare_min, 露着 ÷ bare_min) ÷ 3)，fail 是平的膜占的比例，unsure 是 0。
    confidence: float
    # 第二把钥匙：这一次小网络算出了读数没有，读数是判断的范围里认成褶或露着的料层的格占多少（0 到 1；没算是 None）。
    model_used: bool = False
    model_share: Optional[float] = None


# ======== 小格的读数 ======== #


def _cells(a: np.ndarray) -> np.ndarray:
    """(行数×CELL, 列数×CELL) 的数组变成 (行数, 列数, CELL×CELL)。"""
    r, c = a.shape[0] // CELL, a.shape[1] // CELL
    return a.reshape(r, CELL, c, CELL).transpose(0, 2, 1, 3).reshape(r, c, CELL * CELL)


def cell_features(grey: np.ndarray, sat_level: int = 250,
                  inner: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, np.ndarray]:
    """每个小格的五个读数，各是一个 (行数, 列数) 的 float32 数组。

    grey：8 位灰度的一块。滤波在整块上算，小格只从 inner 里切（框内坐标 x0, x1, y0, y1，不写就是整块）；
    inner 的宽和高必须是 CELL 的整数倍。读数（f 是这一块的灰度，浮点）：
      sat       = 这一格里灰度 ≥ sat_level 的像素占多少
      med       = 这一格的中位灰度
      grain_rel = 这一格里 f − 5×5 平均 的标准差 ÷ (med + 5)
      grain_iqr = 这一格里 f − 5×5 平均 的 (第 75 百分位 − 第 25 百分位) ÷ 1.349 ÷ (med + 5)
      crisp     = 这一格里 f − G1 的标准差 ÷ (G1 − G3 的标准差 + 1)，G1、G3 是 σ 为 1、3 个像素的高斯平滑
    """
    if grey.ndim != 2 or grey.dtype != np.uint8:
        raise ThinError("cell_features 要 8 位的灰度图")
    h, w = grey.shape
    x0, x1, y0, y1 = (0, w, 0, h) if inner is None else inner
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h) or (x1 - x0) % CELL or (y1 - y0) % CELL:
        raise ThinError(f"切小格的范围要在这一块里面，宽和高是 {CELL} 的整数倍，这里块是 {w}×{h}，范围是 {(x0, x1, y0, y1)}")
    f = grey.astype(np.float32)
    fine = f - cv2.blur(f, (5, 5))
    g1 = cv2.GaussianBlur(f, (0, 0), 1.0)
    g3 = cv2.GaussianBlur(f, (0, 0), 3.0)
    cut = (slice(y0, y1), slice(x0, x1))
    med = np.median(_cells(f[cut]), axis=-1).astype(np.float32)
    q25, q75 = np.percentile(_cells(fine[cut]), [25, 75], axis=-1)
    return {
        "sat": _cells((grey[cut] >= sat_level).astype(np.float32)).mean(axis=-1).astype(np.float32),
        "med": med,
        "grain_rel": (_cells(fine[cut]).std(axis=-1) / (med + 5.0)).astype(np.float32),
        "grain_iqr": ((q75 - q25) / 1.349 / (med + 5.0)).astype(np.float32),
        "crisp": (_cells((f - g1)[cut]).std(axis=-1) / (_cells((g1 - g3)[cut]).std(axis=-1) + 1.0)).astype(np.float32),
    }


# ======== 判 ======== #


def _grey(img: np.ndarray) -> np.ndarray:
    if not isinstance(img, np.ndarray) or img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] != 3):
        raise ThinError("照片不是二维灰度图或三通道彩色图")
    if img.dtype != np.uint8:
        raise ThinError("照片必须是 8 位的")
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _check_region(region) -> Tuple[int, int, int, int]:
    if not isinstance(region, (tuple, list)) or len(region) != 4 \
            or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in region):
        raise ThinError(f"region 应该是 4 个整数 [x0, x1, y0, y1]，这里是 {region!r}")
    x0, x1, y0, y1 = (int(v) for v in region)
    if not (x0 < x1 and y0 < y1):
        raise ThinError(f"region 应该是 [x0, x1, y0, y1]，并且 x0 < x1、y0 < y1，这里是 {list(region)}")
    return x0, x1, y0, y1


def _verdict(result, reason, cells=0, glare=0, glare_all=0, bare=0, flat=0.0, box=None, solid=0, conf=0.0) -> ThinVerdict:
    if result == "unsure" and solid > 0:
        reason += f"；有成块、形状规整的拍满区域 {solid} 像素，不像膜上的褶，不算反光"
    return ThinVerdict(result=result, reason=reason, glare_cells=int(glare), glare_all=int(glare_all), bare_cells=int(bare),
                       flat_frac=float(flat), cells=int(cells), box=box, area_px=int(glare + bare) * CELL * CELL,
                       solid_px=int(solid), confidence=float(conf))


def _solid_components(mask: np.ndarray, solid_area: int, solid_min: float) -> np.ndarray:
    """mask（uint8，0 / 1）里“成块、形状规整”的 8 邻接的块的全部像素（布尔）。

    块不小于 solid_area 个像素时，算 外轮廓围住的面积（洞填上，圆环和圆盘一样）÷ 凸包面积，不低于 solid_min 的算。
    凸包面积不到 1 个像素²（一条一个像素宽的直线）也算。
    """
    solid = np.zeros(mask.shape, bool)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < solid_area:
            continue
        x, y = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        part = labels[y:y + bh, x:x + bw] == i
        # OpenCV 3 返回三个值、OpenCV 4 返回两个值，轮廓都在倒数第二个
        contours = cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        hull = cv2.contourArea(cv2.convexHull(np.concatenate(contours)))
        filled = sum(cv2.contourArea(c) for c in contours)
        if hull < 1.0 or filled / hull >= solid_min:
            solid[y:y + bh, x:x + bw] |= part
    return solid


def _solid_mask(sat_px: np.ndarray, solid_area: int, solid_min: float, solid_close: int = 0) -> np.ndarray:
    """拍满的像素（布尔，框内坐标）里，属于“成块、形状规整”的那些。"""
    mask = sat_px.astype(np.uint8)
    solid = _solid_components(mask, solid_area, solid_min)
    if solid_close >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (solid_close, solid_close))
        solid = solid | _solid_components(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), solid_area, solid_min)
    return solid & sat_px


def _region_features(grey: np.ndarray, region: Tuple[int, int, int, int], sat_level: int) -> Dict[str, np.ndarray]:
    """范围里每格的读数。region 是整图坐标、已经收到整格并且在照片里；滤波在四周多带 MARGIN 个像素的一块上算（照片够大时）。"""
    x0, x1, y0, y1 = region
    h, w = grey.shape
    bx0, bx1, by0, by1 = max(x0 - MARGIN, 0), min(x1 + MARGIN, w), max(y0 - MARGIN, 0), min(y1 + MARGIN, h)
    return cell_features(grey[by0:by1, bx0:bx1], sat_level, (x0 - bx0, x1 - bx0, y0 - by0, y1 - by0))


def judge_thin(img: np.ndarray, setup: ThinSetup, limits: ThinLimits = ThinLimits()) -> ThinVerdict:
    """判一张吸后图。照片是 8 位灰度或 BGR；照片、region 写法不对抛 ThinError（是 ValueError）。"""
    grey = _grey(img)
    x0, x1, y0, y1 = _check_region(setup.region)
    lim = limits
    h, w = grey.shape
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return _verdict("unsure", f"范围 {[x0, x1, y0, y1]} 超出照片（{w}×{h}），判不了")
    cols, rows = (x1 - x0) // CELL, (y1 - y0) // CELL
    if cols < lim.min_cells or rows < lim.min_cells:
        return _verdict("unsure", f"范围只有 {cols}×{rows} 格，不到 {lim.min_cells}×{lim.min_cells} 格，判不了")
    # 收到整格：x0、y0 不动，右边和下边去掉不到一格的零头
    x1, y1 = x0 + cols * CELL, y0 + rows * CELL
    f = _region_features(grey, (x0, x1, y0, y1), lim.sat_level)
    sat, med, grain, crisp = f["sat"], f["med"], f["grain_rel"], f["crisp"]
    n = rows * cols
    # 成块、形状规整的拍满的像素只从“成块的反光格”里去掉；其余的读数（glare_all、平的膜、露着、边、黑）照样用全部拍满的像素，
    # 所以这样的东西帮不了 success，却照样挡住 fail
    sat_px = grey[y0:y1, x0:x1] >= lim.sat_level
    solid = _solid_mask(sat_px, lim.solid_area, lim.solid_min, lim.solid_close)
    solid_px = int(solid.sum())
    sat_glare = _cells((sat_px & ~solid).astype(np.float32)).mean(axis=-1) if solid_px else sat

    # ---- 小格分类 ----
    glare_any = sat >= lim.glare_sat
    count, labels, stats, _ = cv2.connectedComponentsWithStats((sat_glare >= lim.glare_sat).astype(np.uint8), connectivity=8)
    big = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= lim.glare_blob]
    glare = np.isin(labels, big)
    bare = (~glare_any & (crisp >= lim.bare_crisp) & (grain >= lim.bare_grain) & (f["grain_iqr"] >= lim.bare_iqr)
            & (med >= lim.bare_med))
    flat = (sat < lim.flat_sat) & (crisp < lim.flat_crisp) & (med >= lim.flat_med[0]) & (med <= lim.flat_med[1])
    g, g_all, b, fl = int(glare.sum()), int(glare_any.sum()), int(bare.sum()), float(flat.mean())
    box = None
    ev = glare | bare
    if ev.any():
        rr, cc = np.nonzero(ev)
        box = (x0 + int(cc.min()) * CELL, x0 + (int(cc.max()) + 1) * CELL, y0 + int(rr.min()) * CELL, y0 + (int(rr.max()) + 1) * CELL)
    counts = dict(cells=n, glare=g, glare_all=g_all, bare=b, flat=fl, box=box, solid=solid_px)

    # ---- 这一块能不能判 ----
    white = sat >= lim.edge_sat
    sides = (("上", np.s_[:2, :], np.s_[0, :]), ("下", np.s_[-2:, :], np.s_[-1, :]),
             ("左", np.s_[:, :2], np.s_[:, 0]), ("右", np.s_[:, -2:], np.s_[:, -1]))
    for name, strip, ring in sides:
        frac = float(white[strip].mean())
        if frac > lim.edge_white:
            # *** 白背景和反光一样是拍满的，一格一格分不开，只能靠“贴着一条边、占了大半条” ***
            return _verdict("unsure", f"范围{name}边那一条有 {frac:.0%} 的格是拍满的：白背景进来了，或者范围没有对在料片上", **counts)
        # 最外一圈：反光的格和 glare_all 是同一个定义，背景只要在边上造得出反光的格就数得到
        frac = float(glare_any[ring].mean())
        if frac > lim.edge_glare:
            return _verdict("unsure", f"范围{name}边最外一圈格子有 {frac:.0%} 是反光的格：白背景进来了，或者料片的边落在范围里", **counts)
    black = float((med < lim.black_med).mean())
    if black > lim.black_frac:
        return _verdict("unsure", f"范围里 {black:.0%} 的格是黑的（中位灰度低于 {lim.black_med:g}），可能被挡住了", **counts)

    # ---- 判 ----
    if g >= lim.glare_min or b >= lim.bare_min:
        parts = []
        if g >= lim.glare_min:
            parts.append(f"膜上有反光的褶（成块的反光格 {g} 个，门限 {lim.glare_min}）")
        if b >= lim.bare_min:
            parts.append(f"露出了料层（露着的格 {b} 个，门限 {lim.bare_min}）")
        conf = min(1.0, max(g / lim.glare_min, b / lim.bare_min) / 3.0)
        return _verdict("success", "，".join(parts) + "：膜分离了", conf=conf, **counts)
    if g_all <= lim.quiet_glare and b <= lim.quiet_bare and fl >= lim.flat_frac:
        return _verdict("fail", f"膜平贴着，没有反光的褶，也没有露出的料层（平的膜占 {fl:.0%}）", conf=fl, **counts)
    return _verdict("unsure", f"拿不准：成块的反光格 {g} 个、露着的格 {b} 个，不够判起来；"
                              f"反光格共 {g_all} 个、平的膜占 {fl:.0%}，也不够判没起来", **counts)


# ======== 第二把钥匙：小网络 ======== #


def _check_numbers(out: np.ndarray) -> None:
    """网络的分数里有 NaN、无穷大、或者绝对值超过 MODEL_HUGE 的，抛 ThinError。"""
    if not np.isfinite(out).all():
        raise ThinError("模型算出来的不是数（NaN 或无穷大）")
    # *** opencv 把 +无穷大截成 FLT_MAX：只看 isfinite 会把这样的模型当成能用的 ***
    if out.size and float(np.abs(out).max()) > MODEL_HUGE:
        raise ThinError(f"模型算出来的数太大了（绝对值超过 {MODEL_HUGE:g}），当作算不出来")


class ThinModel:
    """薄膜的小网络（ONNX 文件，scripts/train/thin_patches.py 导出），用 opencv 读。读不了、不是约定的那种网络，都抛 ThinError。

    约定：输入 [1, 1, 高, 宽]（灰度 ÷ 255，float32），高和宽是 MODEL_STRIDE 的整数倍；输出 [1, 4, 高/4, 宽/4]，
    四类是 MODEL_CLASSES（flat、crease、bare、other）。
    """

    def __init__(self, source):
        """`source` 是文件的路径，或者已经读进来的文件内容（bytes）。"""
        if isinstance(source, (bytes, bytearray)):
            data = np.frombuffer(bytes(source), np.uint8)
        else:
            try:
                # 整个文件读进内存再交给 opencv：路径里有中文时，opencv 自己在 Windows 上打不开文件。
                data = np.fromfile(str(source), np.uint8)
            except (OSError, ValueError) as err:
                raise ThinError(f"模型文件读不了（{type(err).__name__}）") from err
        if data.size == 0:
            raise ThinError("模型文件是空的")
        try:
            self._net = cv2.dnn.readNetFromONNX(data)
        except Exception as err:  # opencv 对坏文件抛的异常种类不固定
            raise ThinError(f"模型文件不是 opencv 能读的 ONNX（{type(err).__name__}）") from err
        # 先算一小块：类别数、缩小的倍数不对，或者算出来不是数，现在就说，不等到判图的时候。
        self.classes(np.zeros((64, 64), np.uint8))

    def scores(self, grey: np.ndarray) -> np.ndarray:
        """一块 8 位灰度图（高和宽是 MODEL_STRIDE 的整数倍，不小于 16）-> 四类的分数（float32，[4, 高/4, 宽/4]）。"""
        s = MODEL_STRIDE
        if not isinstance(grey, np.ndarray) or grey.ndim != 2 or grey.dtype != np.uint8 \
                or min(grey.shape) < 4 * s or grey.shape[0] % s or grey.shape[1] % s:
            raise ThinError(f"送给模型的必须是一块 8 位灰度图，高和宽是 {s} 的整数倍、不小于 {4 * s} 个像素")
        h, w = grey.shape
        blob = np.ascontiguousarray(grey, np.float32)[None, None] / 255.0
        try:
            self._net.setInput(blob)
            out = self._net.forward()
        except Exception as err:
            raise ThinError(f"模型算不出来（{type(err).__name__}）") from err
        want = (1, len(MODEL_CLASSES), h // s, w // s)
        if tuple(out.shape) != want:
            raise ThinError(f"模型的输出应该是 {want}（{len(MODEL_CLASSES)} 类、每 {s} 个像素一格），这里是 {tuple(out.shape)}")
        _check_numbers(out)
        return out[0].astype(np.float32, copy=False)

    def classes(self, grey: np.ndarray) -> np.ndarray:
        """一块 8 位灰度图 -> 类别图（uint8，[高/4, 宽/4]，值是 MODEL_CLASSES 的下标）。

        *** 平手时 argmax 取下标小的那一类；第二把钥匙数格子不用它，用 `model_cells` 里的严格比较（平手不算起膜）***
        """
        return self.scores(grey).argmax(axis=0).astype(np.uint8)


def load_model(path, sha256: str) -> ThinModel:
    """读模型文件、核对 sha256（64 位十六进制，大小写都行），再交给 opencv。哪一步不行都抛 ThinError（原因里有文件的路径）。"""
    import hashlib

    # 原因里写完整的路径（人要知道程序去哪里找的）；路径里万一有换行之类的字符，换成 ?，免得一条原因断成几行。
    shown = "".join(ch if ch.isprintable() else "?" for ch in str(path))
    try:
        with open(str(path), "rb") as fh:
            data = fh.read()
    except Exception as err:  # 不存在、是个文件夹、没有权限、名字不合法，都在这里
        raise ThinError(f"模型文件 {shown} 读不了（{type(err).__name__}）") from err
    found = hashlib.sha256(data).hexdigest()
    want = str(sha256).strip().lower()
    if found != want:
        # *** 文件被换过（旧的、别的工位的、白膜的），或者配置是给别的模型写的：不能用一个没核对过的模型 ***
        raise ThinError(f"模型文件 {shown} 的 sha256 是 {found[:12]}…，和配置里写的 {want[:12]}… 不一样")
    try:
        return ThinModel(data)
    except ThinError as err:
        raise ThinError(f"模型文件 {shown} 不能用：{err}") from err


def judged_region(region) -> Tuple[int, int, int, int]:
    """判断的范围：和 `judge_thin` 一样，宽和高从右边和下边往里收到 CELL 的整数倍（x0、y0 不动）。整图坐标，像素。"""
    x0, x1, y0, y1 = _check_region(region)
    return x0, x0 + (x1 - x0) // CELL * CELL, y0, y0 + (y1 - y0) // CELL * CELL


def model_block(region, shape) -> Tuple[int, int, int, int]:
    """送进网络的那一块 (x0, x1, y0, y1)，整图坐标，像素，x1、y1 不含。shape 是照片的 (高, 宽)。

    范围四周各多 MODEL_MARGIN 个像素；左上角往外取成 MODEL_STRIDE 的整数倍；出了照片就截到照片的边；
    宽和高往外补成 MODEL_STRIDE 的整数倍，补出了照片就往里收。
    """
    x0, x1, y0, y1 = _check_region(region)
    h, w = int(shape[0]), int(shape[1])
    s = MODEL_STRIDE

    def side(lo, hi, size):
        b0 = max(0, (lo - MODEL_MARGIN) // s * s)
        n = -(-(hi + MODEL_MARGIN - b0) // s) * s
        if b0 + n > size:
            n = (size - b0) // s * s
        return b0, b0 + n

    bx0, bx1 = side(x0, x1, w)
    by0, by1 = side(y0, y1, h)
    return bx0, bx1, by0, by1


def model_cells(img: np.ndarray, region, model) -> Tuple[int, int]:
    """小网络在 region（整图坐标）里的读数：(认成 crease 或 bare 的格数, 数了的格数)。

    只数中心落在 region 里的格（中心见 MODEL_STRIDE 的说明）。model 要有 `scores(灰度的一块)`（`ThinModel`），
    给出 [4, 高/4, 宽/4] 的分数。一格算“起膜的”：crease、bare 里大的那个分数严格大于 flat、other 里大的那个。
    *** 平手（包括四类一样高）不算起膜：argmax 平手取下标小的，crease 和 other 平手就会算成起膜 ***
    region 出了照片、一格都没数到、网络给的分数形状不对、有 NaN / 无穷大 / 大得不像话的数，都抛 ThinError。
    """
    grey = _grey(img)
    x0, x1, y0, y1 = _check_region(region)
    h, w = grey.shape
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        raise ThinError(f"范围 {[x0, x1, y0, y1]} 超出照片（{w}×{h}）")
    bx0, bx1, by0, by1 = model_block((x0, x1, y0, y1), grey.shape)
    s = MODEL_STRIDE
    sc = np.asarray(model.scores(np.ascontiguousarray(grey[by0:by1, bx0:bx1])))
    want = (len(MODEL_CLASSES), (by1 - by0) // s, (bx1 - bx0) // s)
    if sc.shape != want:
        raise ThinError(f"模型给的分数是 {sc.shape}，应该是 {want}（{len(MODEL_CLASSES)} 类、每 {s} 个像素一格）")
    _check_numbers(sc)
    # 一格算起膜的：起膜的两类里大的那个严格大于另两类里大的那个（平手不算）
    lifted = sc[list(MODEL_LIFT)].max(axis=0) > sc[list(MODEL_REST)].max(axis=0)
    cy = by0 + s * np.arange(want[1])
    cx = bx0 + s * np.arange(want[2])
    inside = lifted[np.ix_((cy >= y0) & (cy < y1), (cx >= x0) & (cx < x1))]
    if inside.size == 0:
        raise ThinError(f"范围 {[x0, x1, y0, y1]} 里一格都没有")
    return int(inside.sum()), int(inside.size)


def _one_line(text) -> str:
    return "".join(ch if ch.isprintable() else "?" for ch in str(text))[:300]


def model_unusable(rules: ThinVerdict, why: str) -> ThinVerdict:
    """配置里写了模型、模型却用不了时：规则的 success 改成 unsure（原因里写明），别的结果不变。"""
    if rules.result != "success":
        return rules
    # *** 绝不退回成只用规则的 OK：这里的模型是用来拦 OK 的 ***
    return replace(rules, result="unsure", confidence=0.0, model_used=False, model_share=None,
                   reason=f"规则判为起来了（{rules.reason}），但第二把钥匙（小网络）用不了：{_one_line(why)}；"
                          "配置里写了 model，模型用不了就不给 OK，按拿不准处理")


def with_model(rules: ThinVerdict, img: np.ndarray, setup: ThinSetup, limits: ThinLimits, model) -> ThinVerdict:
    """规则判完以后过第二把钥匙。rules 不是 success 时原样返回，不算模型。

    算的是 `judged_region(setup.region)` 里的读数；不低于 limits.model_min 留 success，低于改成 unsure。
    算的时候出什么错都当作模型用不了（`model_unusable`），不抛异常。
    limits.model_min 不是 _BOUNDS 里能写的范围之内的数（程序里直接写的 ThinLimits 不经过 `limits_from_dict`）：也当作用不了。
    """
    if rules.result != "success":
        return rules
    bad = _bad_model_min(limits)
    if bad:
        # *** 门限写成 0 或者 NaN 等于把第二把钥匙关掉：不能相信，按用不了处理 ***
        return model_unusable(rules, bad)
    try:
        lift, n = model_cells(img, judged_region(setup.region), model)
    except Exception as err:
        return model_unusable(rules, str(err) if isinstance(err, ThinError) else f"算的时候出错（{type(err).__name__}）")
    share = lift / n
    said = f"认成褶或露着的料层的格 {lift}/{n} = {share:.3f}"
    if share >= limits.model_min:
        return replace(rules, model_used=True, model_share=share,
                       reason=f"{rules.reason}；第二把钥匙（小网络）：{said}，不低于门限 {limits.model_min:g}")
    return replace(rules, result="unsure", confidence=0.0, model_used=True, model_share=share,
                   reason=f"规则判为起来了（{rules.reason}），但第二把钥匙（小网络）在范围里{said}，"
                          f"低于门限 {limits.model_min:g}，按拿不准处理")


def _bad_model_min(limits) -> str:
    """limits.model_min 能不能用：能用返回空字符串，不能用返回原因。"""
    lo, hi = _BOUNDS["model_min"]
    try:
        v = limits.model_min
        ok = not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.integer, np.floating)) \
            and math.isfinite(float(v)) and lo <= float(v) <= hi
    except Exception:
        v, ok = "（读不出来）", False
    if ok:
        return ""
    return f"门限 model_min 是 {_one_line(repr(v))[:40]}，不在能写的范围 {lo} 到 {hi} 之内（或者不是数）"


def judge_thin_keyed(img: np.ndarray, setup: ThinSetup, limits: ThinLimits, model) -> Tuple[ThinVerdict, Optional[float], ThinVerdict]:
    """规则加第二把钥匙，返回 (规则的判定, 小网络的读数或 None, 最后的判定)。"""
    rules = judge_thin(img, setup, limits)
    final = with_model(rules, img, setup, limits, model)
    return rules, final.model_share, final


# ======== 从配置里读 ======== #


def _num(value, what: str) -> float:
    # True / False 在 Python 里也算数，这里不认。特别大的整数（10 ** 400）转不成浮点数，也当作写错了。
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ThinError(f"{what} 应该是一个数，这里是 {value!r}")
    try:
        v = float(value)
    except (OverflowError, ValueError):
        raise ThinError(f"{what} 这个数太大了：{str(value)[:20]}…")
    if not math.isfinite(v):
        raise ThinError(f"{what} 应该是一个有限的数，这里是 {value!r}")
    return v


def _int(value, what: str) -> int:
    v = _num(value, what)
    if not v.is_integer():
        raise ThinError(f"{what} 应该是一个整数，这里是 {value!r}")
    return int(v)


def setup_from_dict(d: dict) -> ThinSetup:
    """配置里的 setup：只有 region 一项，必须写。有不认识的名字、不是整数、范围写反，都抛 ThinError。"""
    if not isinstance(d, dict):
        raise ThinError("setup 应该是一个 {...}")
    odd = sorted(set(d) - {"region"})
    if odd:
        # *** 拼错的名字不能悄悄忽略：那样程序会用默认值运行，而人以为改过了 ***
        raise ThinError(f"setup 里有不认识的名字 {odd}，可用的名字是 ['region']")
    if "region" not in d:
        raise ThinError("setup 里要写 region：[x0, x1, y0, y1]，整图坐标，像素")
    r = d["region"]
    if not isinstance(r, (list, tuple)) or len(r) != 4:
        raise ThinError(f"setup.region 应该是 4 个整数 [x0, x1, y0, y1]，这里是 {r!r}")
    region = tuple(_int(v, "setup.region") for v in r)
    if region[0] < 0 or region[2] < 0:
        raise ThinError(f"setup.region 不能有负数，这里是 {list(r)}")
    return ThinSetup(region=_check_region(region))


_INT_LIMITS = ("sat_level", "glare_blob", "glare_min", "solid_area", "solid_close", "bare_min", "quiet_glare", "quiet_bare",
               "min_cells")
# 每个门限能写的范围（两头都含；None 是那一头不限）。*** 范围收到写什么都关不掉任何一道检查 ***
# flat_crisp 的上限另外是 bare_crisp；solid_close 还必须是奇数。往“更难判 success”的方向（glare_min、bare_* 往大）不限。
_BOUNDS = {
    "sat_level": (200, 255), "glare_sat": (0.3, 0.9), "glare_blob": (2, 64), "glare_min": (50, None),
    "solid_area": (256, 8192), "solid_min": (0.6, 0.95), "solid_close": (3, 21),
    "bare_crisp": (0.8, None), "bare_grain": (0.08, None), "bare_iqr": (0.05, None), "bare_min": (150, None),
    "bare_med": (20, 120), "flat_sat": (0, 0.1), "flat_crisp": (0.5, None), "flat_frac": (0.5, 1),
    "quiet_glare": (0, 20), "quiet_bare": (0, 50), "edge_white": (0.2, 0.9), "edge_sat": (0.9, 1),
    "edge_glare": (0.5, 0.95), "black_med": (1, 40), "black_frac": (0.05, 0.5), "min_cells": (10, 200),
    "model_min": (0.3, 0.95),
}


def limits_from_dict(d: dict) -> ThinLimits:
    """配置里只写要改的门限，其余用默认值。有不认识的名字、不是数、超出能写的范围，都抛 ThinError。"""
    if not isinstance(d, dict):
        raise ThinError("limits 应该是一个 {...}")
    known = [f.name for f in fields(ThinLimits)]
    odd = sorted(set(d) - set(known))
    if odd:
        raise ThinError(f"limits 里有不认识的名字 {odd}，可用的名字是 {sorted(known)}")
    vals = {}
    for k, v in d.items():
        if k == "flat_med":
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                raise ThinError(f"limits.flat_med 应该是 [低, 高] 两个数，这里是 {v!r}")
            vals[k] = (_num(v[0], "limits.flat_med"), _num(v[1], "limits.flat_med"))
        elif k in _INT_LIMITS:
            vals[k] = _int(v, f"limits.{k}")
        else:
            vals[k] = _num(v, f"limits.{k}")
    lim = ThinLimits(**vals)
    for k, (lo, hi) in _BOUNDS.items():
        v = getattr(lim, k)
        if v < lo or (hi is not None and v > hi):
            raise ThinError(f"limits.{k} 要在 {lo} 到 {hi if hi is not None else '不限'} 之间（写别的会关掉一道检查），这里是 {v}")
    if lim.solid_close % 2 == 0:
        raise ThinError(f"limits.solid_close 要是奇数（闭运算用的圆的直径，像素），这里是 {lim.solid_close}")
    if lim.flat_crisp > lim.bare_crisp:
        # *** 颗粒清楚到算露着的格不能同时算平的膜 ***
        raise ThinError(f"要满足 flat_crisp <= bare_crisp，这里 flat_crisp = {lim.flat_crisp}，bare_crisp = {lim.bare_crisp}")
    lo, hi = lim.flat_med
    if not 0 <= lo < hi <= 255:
        raise ThinError(f"flat_med 要满足 0 <= 低 < 高 <= 255，这里是 {list(lim.flat_med)}")
    if not (lim.quiet_glare < lim.glare_min and lim.quiet_bare < lim.bare_min):
        raise ThinError("要满足 quiet_glare < glare_min、quiet_bare < bare_min")
    return lim
