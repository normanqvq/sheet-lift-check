"""Decide from ONE picture (after the pull) whether the film corner was pulled open.

When the film is lifted, the darker sheet layer underneath shows at the corner. What is
measured is the gap between two contours: the straight edge of the sheet itself (outside)
and the edge of the film (inside), in pixels. All coordinates are whole-picture pixels.

1. `fit_left_edge()` / `fit_top_edge()` fit the two straight sheet edges.
2. `gap_profiles()` walks along both edges and measures how wide the uncovered band is.
   A blurred inner border counts as "unknown", never as a gap.
3. `judge()` returns "success" only if the gaps are wide and long enough on both edges (or on
   one, if limits.one_width allows it) AND can be confirmed to be the sheet layer: fine texture,
   an unlit layer with the sheet edge still visible, or with limits.paper_level an even grey
   band against white paper. Two edges that are clearly seen without a gap are "fail".
   Everything else is "unsure".

The backdrop matters. `Setup.backdrop` "white" expects a bright background behind part of
the left edge; "dark" expects a dark one, where the
layer has to be told apart from the background. Options that exist only for the dark backdrop, all off by default:

    setup.search_box      the corner may be anywhere in this box; many placements are judged
                          and combined (`placements`, `_judge_at`, `_combine`)
    limits.one_width      accept a pull that opened only one edge (`_one_side`)
    limits.paper_level    white paper lies under the sheet: a uniform grey band between white
                          paper and a clear film edge also counts (`_paper_backed`)
    limits.paper_smear    the same when the picture is smeared in one direction
    limits.paper_reach    a success on the paper route may absorb a "fail" inside the sheet

Two small networks can help; both are read with OpenCV, no PyTorch needed:

    FilmModel    fills in the gap width where the layer is lit and not dark. Its reading must
                 still pass the rules, and it can never produce "no gap". If it cannot be
                 read, the rules decide alone.
    PaperModel   a second key for the white-paper route. It can only turn a success into
                 "unsure". If it cannot be read, that success is refused.

*** A wrong "success" is the expensive error, so weak evidence always gives "unsure". ***

*** Known cases that one picture cannot separate (all give a wrong "success"; many are   ***
*** pinned as xfail tests):                                                              ***
***   an in-focus dark, textured object that lies exactly on the corner and both edges;  ***
***   a hard-edged shadow on the corner that darkens the film by more than half;         ***
***   a second bare sheet underneath that sticks out along the edges;                    ***
***   with one_width: film that was already too short on one side before the pull        ***
***     (compare with the picture from before the pull, `same_as_before`);               ***
***   with paper_level: a hard-edged uniform dark band directly outside the sheet, or on ***
***     the film starting at both edges; paper lying next to the sheet, not under it;    ***
***   with paper_smear: the same bands with one softer border.                           ***
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import List, Optional, Tuple

import cv2
import numpy as np

# ======== 常量 ======== #

# 和 lift_check.py、peelcheck.py 里的 VERSION 必须相同：三个文件要一起换，入口程序启动时会核对。
VERSION = "1.10.0"
RESULTS = ("success", "fail", "unsure")
# 一个量测点从边向里最多看多远（像素）。深色一直延续到这里还没结束，就不当作量到了宽度。
RUN_MAX = 520
# 离角太近的地方两条边的误差叠在一起：量测点从离角这么多个像素的地方开始。
ALONG_START = 12
# 量测点在边的外侧多留的像素：拟合出来的直线会有几个像素的误差。
LEAD = 8
# 深色段必须在离直线这么近的范围内开始（从外侧 LEAD 个像素算起）。
START_SPAN = 20
# 连续这么多个深色像素才算深色段开始；连续这么多个亮像素才算结束（压掉料层上的亮斑）。
START_RUN = 4
END_RUN = 8
# 判断“边的内侧是不是平的膜”时看多宽的一小条（像素）。
FLAT_SPAN = 30
FLAT_LOW = 5
FLAT_LOW_DARK = 20
# 沿边每隔几个像素量一次，最多隔这么多。
MAX_STEP = 8
LIT_TRIM = 16
# ---- 深色背景的工位（setup.backdrop == "dark"）找边用的量 ----
BACKDROPS = ("white", "dark")
DARK_GRAD = 1.0
DARK_STEP = 3.5
DARK_TILT = 10.0
# 一条线至少要有窗口里这么大比例的列支持（每 4 个像素一列），而且不少于 DARK_SUPPORT_MIN 列；其中连续的列数不少于支持数的一半。
DARK_SUPPORT = 0.35
DARK_SUPPORT_MIN = 18
# 向料片外侧找平行线时：离现在这条线多远（像素）、倾角最多差多少（度）。
DARK_OUTER = (3.0, 200.0)
DARK_PARALLEL = 2.0
FINE_MEDIAN = 9
FINE_CELL = 8
FINE_MIN = 4.0
FINE_REL = 0.2
FINE_CELLS_MIN = 8
CELL_TRIM = 6
SEARCH_STEP = 20
# search_box 的范围里没有一个位置看到角时，在整张照片上另找（`places_elsewhere`，setup.search_all）：
# 粗找时窗口一次挪 (x, y) 这么多个像素，只找两条边、算出交点；交点离这个窗口的 corner_box 不超过 WIDE_NEAR 才算一个候选的角；
# 候选的角周围再按 SEARCH_STEP 细判：corner_box 碰得到“角往左上 WIDE_NEAR、往右下 WIDE_REACH + WIDE_NEAR”这一块的位置都要
# （右下那 WIDE_REACH 是给膜自己的角留的：只拉开一条边、料片外面的线被当成边的时候，真的角在候选的角的右下方，
# 要有位置单独看到它，见 `_held_back`）。细判的位置超过 WIDE_MAX_PLACES 个就不另找了（画面里到处是像角的东西）。
WIDE_STEP = (80, 120)
WIDE_NEAR = 30
WIDE_REACH = 200
WIDE_MAX_PLACES = 800
# 另找到的角判成 success 时，吸前图里同一个地方要看得到“膜贴着的料片的角”（`attached_before`）；两张图上角相差不超过这么多个像素算同一个地方
WIDE_SAME = 25.0
# 候选的角上先判一次筛一遍：corner_box 的正中对到角上的那个位置，和它四周这几个（平移量，像素）
WIDE_PROBE = ((0, 0), (-40, 0), (40, 0), (0, -40), (0, 40), (-40, -40), (40, 40), (-40, 40), (40, -40))
# 同一条边在不同的位置上找出来会差几个像素（合成图上最多 8 个）：比较两个位置的角时容许这么多。
SEARCH_SAME = 12
# 膜的两条边和料片的两条边差不多平行（度）：找边时“向外换成料片的边”要求的是 2 度以内，这里稍放宽一点。
FILM_PARALLEL = 3.0
EDGE_TOL = 3.0
EDGE_SPAN = 120
EDGE_REACH = 12
EDGE_SHARP = 0.14
FILM_CLEAR = 0.7
# ---- 料片下面垫白纸时确认料层的另一条路 ----
PAPER_OUT = (6, 18)
PAPER_EDGE = 0.8
PAPER_TAIL = 2.0
# ---- 画面沿一个方向拖影时 ----
PAPER_SMEAR_MAX = 4.0
PAPER_SMEAR_SAME = 0.75
PAPER_SMEAR_FILM = 0.5
PAPER_SMEAR_EVEN = 0.75
# 量得了的量测点（读数小于 EDGE_REACH）至少要占这么大比例（正好算够），而且至少 6 个，才算得出上面那个数；不够就算不匀。
PAPER_SMEAR_MEASURED = 0.75
PAPER_SMEAR_FRONT = (0.25, 0.65)
PAPER_SMEAR_STEEP = 0.22
PAPER_SMEAR_RAMP = 0.44
PAPER_BLACK = 0.5
ONE_CROSS = 0.5
ONE_BEYOND = 0.5
ONE_REF_MARGIN = 8
ONE_REF_LEVEL = 0.25
ONE_REF_FINE = 0.5
# limits.one_width 写了（大于 0）时的下限：`_edge_seen` 要 32 个像素，加上第 4、5 条那一段两头各让开的 2 个像素。
# 角上那一块量到的不到这么宽，第 4 条一定是 0；one_width 写得更小，实际的门限还是这个数。
ONE_WIDTH_MIN = 36.0
UNEVEN_TRIM = 14
UNEVEN_STEP = 4.0
# ---- 小模型（FilmModel）的约定，和 scripts/train 里训练、导出时用的一致 ----
# 输出每一格对应输入的 4 个像素，第 (i, j) 格的中心在输入的像素 (4j, 4i)；每一格看到周围 17×17 个像素。
MODEL_CELL = 4
# 类别号：0 膜，1 有纹的料层，2 黑（没有纹理），3 虚的（机械手），4 白。其中 1 和 2 算料层。
MODEL_CLASSES = 5
LAYER_CLASSES = (1, 2)
# 送给模型的那一块在量测范围之外多留的像素（不小于一格看到的半径）。
MODEL_MARGIN = 16
MODEL_WINDOW = 16
MODEL_TRIM = (24, 16)
# 模型认出的料层中间夹着不超过这么多格别的类别时，当作连着的（亮条的边、零星的亮斑常被认成别的）。
MODEL_GAP = 2
# ---- 垫白纸那条路的第二把钥匙 ----
# 类别号就是下标，和 scripts/train/paper_patches.py 的 CLASSES 一样：0 膜，1 露出来的料层，2 白纸，3 别的暗东西，4 别的。
# 输出每 MODEL_CELL 个像素一格，第 (i, j) 格的中心在送进去的那一块的像素 (4j, 4i)；每一格看周围 41×41 个像素（半边 20）。
PAPER_KEY_CLASSES = ("film", "layer", "paper", "dark", "other")
PAPER_KEY_LAYER = 1
# 带往里收的像素（四周各收这么多：13×13 的方块腐蚀，照片外面当 0）。量门限的时候就是这样收的，改了读数就对不上。
PAPER_KEY_TRIM = 6
# 送进网络的一块比收过的带的外接矩形四周各多这么多像素（照片够大时）：带里的格和在整张照片上算出来的一样。
PAPER_KEY_MARGIN = 24
# 数到的格少于这么多就不下结论（带太小，钥匙看不了），按拿不准处理。
PAPER_KEY_MIN_CELLS = 50
PAPER_KEY_RUN_MAX = 140
# limits.paper_model_min 能写的范围。
PAPER_KEY_MIN_RANGE = (0.2, 0.9)
# 网络的分数绝对值超过这个就当作算不出来：opencv 把 +无穷大截成 FLT_MAX（约 3.4e38），np.isfinite 看不出来（同 thinfilm.MODEL_HUGE）。
PAPER_KEY_HUGE = 1e30


@dataclass(frozen=True)
class Setup:
    """和工位有关的量。相机、夹具、灯都不动时只需要定一次。"""

    # 左边缘背后是白色背景的行范围 [y0, y1)，和找“白色结束”时扫描的列范围 [x0, x1)。
    left_rows: Tuple[int, int] = (1140, 1400)
    left_cols: Tuple[int, int] = (1000, 1500)
    # 灰度不低于这个值算白色背景。
    white: int = 245
    # 找上边缘的窗口：列 [x0, x1)，行 [y0, y1)。
    top_cols: Tuple[int, int] = (1150, 2440)
    top_rows: Tuple[int, int] = (450, 900)
    # 料片的角允许出现的范围 (x0, x1, y0, y1)。算出来的角在这之外就不判。
    corner_box: Tuple[int, int, int, int] = (1040, 1270, 530, 830)
    # 灰度低于这个值算深色。
    dark: int = 90
    # 沿边量多长（从角算起，像素），每隔多少像素量一次。
    length: int = 480
    step: int = 4
    backdrop: str = "white"
    search_box: Optional[Tuple[int, int, int, int]] = None
    search_all: bool = False


@dataclass(frozen=True)
class Limits:
    """判定用的门限。数值是看着图定的，不是拟合出来的。"""

    # 间隔不小于 ok_width 才算露出；不大于 ng_width 算没有间隔。单位像素。
    ok_width: float = 40.0
    ng_width: float = 15.0
    # 一条边上连续这么长（像素）都够宽，才算这条边有间隔。
    min_len: float = 120.0
    # 判 fail 时只看离角这么近的一段，而且其中看得清的量测点要占到这个比例。
    near: float = 300.0
    min_valid: float = 0.5
    # 内侧边界每像素灰度变化不到这个值，就当作是虚的（机械手），这个量测点不算数。
    sharp: float = 7.0
    rise: float = 10.0
    # ---- 确认间隔里是料层，不是料片后面的黑色夹具（白色背景的工位：两条满足一条；深色背景的工位见 fine_frac） ----
    lit_level: float = 20.0
    lit_frac: float = 0.08
    # 或者：左边的间隔在背后是白色背景的那一段（setup.left_rows）上也连续这么长（像素）。
    white_len: float = 60.0
    fine_frac: float = 0.12
    grey_frac: float = 0.3
    edge_frac: float = 0.5
    uneven: float = 0.15
    flat_range: float = 40.0
    # ---- 只在传了模型时用 ----
    texture: float = 20.0
    # ---- 只在写了 setup.search_box 时用 ----
    film_reach: float = 200.0
    # ---- 只在深色背景的工位用：只拉开一条边 ----
    one_width: float = 0.0
    one_alone: bool = False
    # ---- 只在深色背景的工位用：料片下面垫白纸时确认料层的另一条路（`_paper_backed` 的五条） ----
    paper_level: float = 0.0
    paper_width: float = 30.0
    paper_reach: float = 0.0
    paper_smear: bool = False
    paper_model_min: float = 0.4


class GapError(ValueError):
    """照片或者参数不对（不是判定结果）。"""


# ======== 小模型 ======== #


class FilmModel:
    """训练好的小模型（ONNX 文件），用 opencv 读。文件读不了、不是约定的那种模型，都抛 GapError。

    文件由 scripts/train/export_onnx.py 导出：输入 [1, 1, 高, 宽]（灰度除以 255），输出 [1, 5, 高/4, 宽/4]。
    """

    def __init__(self, source):
        """`source` 是文件的路径，或者已经读进来的文件内容（bytes）。"""
        if isinstance(source, (bytes, bytearray)):
            data = np.frombuffer(bytes(source), np.uint8)
        else:
            try:
                # 整个文件读进内存再交给 opencv：路径里有中文时，opencv 自己在 Windows 上打不开文件。
                data = np.fromfile(str(source), np.uint8)
            except OSError as err:
                raise GapError(f"模型文件读不了：{err}") from err
        if data.size == 0:
            raise GapError("模型文件是空的")
        try:
            self._net = cv2.dnn.readNetFromONNX(data)
        except Exception as err:  # opencv 对坏文件抛的异常种类不固定
            raise GapError(f"模型文件不是 opencv 能读的 ONNX（{type(err).__name__}）") from err
        # 先算一小块：通道数、缩小的倍数不对，或者算出来不是数，现在就说，不等到判图的时候。
        self.classes(np.zeros((64, 64), np.uint8))

    def classes(self, grey: np.ndarray) -> np.ndarray:
        """一块 8 位灰度图 -> 类别图（uint8，高和宽各是输入的四分之一，向上取整）。"""
        return self.scores(grey).argmax(axis=0).astype(np.uint8)

    def scores(self, grey: np.ndarray) -> np.ndarray:
        """一块 8 位灰度图 -> 五类的分数（float32，[5, 高/4, 宽/4]）。自检用它和随程序带的参考数比对。"""
        if not isinstance(grey, np.ndarray) or grey.ndim != 2 or grey.dtype != np.uint8 or min(grey.shape) < 4 * MODEL_CELL:
            raise GapError("送给模型的必须是一块 8 位灰度图，边长不小于 16 个像素")
        h, w = grey.shape
        blob = np.ascontiguousarray(grey, np.float32)[None, None] / 255.0
        try:
            self._net.setInput(blob)
            scores = self._net.forward()
        except Exception as err:
            raise GapError(f"模型算不出来（{type(err).__name__}）") from err
        want = (1, MODEL_CLASSES, -(-h // MODEL_CELL), -(-w // MODEL_CELL))
        if scores.shape != want:
            raise GapError(f"模型的输出应该是 {want}（{MODEL_CLASSES} 类、每 {MODEL_CELL} 个像素一格），这里是 {scores.shape}")
        if not np.isfinite(scores).all():
            raise GapError("模型算出来的不是数（NaN 或无穷大）")
        return scores[0]


# ======== 直线 ======== #


@dataclass(frozen=True)
class Line:
    """一条直线。左边缘写成 x = slope * y + offset；上边缘写成 y = slope * x + offset。"""

    slope: float
    offset: float
    # 支持这条线的点数，和一共找到的点数。（深色背景的工位：支持这条线的列数，和窗口一共有多少列；每 4 个像素一列。）
    support: int
    total: int

    def at(self, t: float) -> float:
        return self.slope * t + self.offset


class _Ready:
    """一张照片上只用做一次的东西（转置、模糊），在 search_box 的范围里挪着找时各个位置共用。

    每一样都是第一次用到时才算，算法和不共用时一模一样（同一个函数、同一张输入），所以结果逐位相同。
    """

    def __init__(self, img: np.ndarray):
        self.grey = _grey(img)
        self._turned: Optional[np.ndarray] = None
        self._soft: Optional[np.ndarray] = None
        self._soft_turned: Optional[np.ndarray] = None
        self._median: Optional[np.ndarray] = None

    @property
    def turned(self) -> np.ndarray:
        """转置过的灰度图（找左边缘用）。"""
        if self._turned is None:
            self._turned = np.ascontiguousarray(self.grey.T)
        return self._turned

    def soft(self, g: np.ndarray) -> Optional[np.ndarray]:
        """`g` 是这张照片的灰度图或它的转置时，返回 `_edge_points` 要用的模糊图；别的图返回 None（让它自己算）。"""
        if g is self.grey:
            if self._soft is None:
                self._soft = _soften(g)
            return self._soft
        if g is self._turned:
            if self._soft_turned is None:
                self._soft_turned = _soften(g)
            return self._soft_turned
        return None

    @property
    def median(self) -> np.ndarray:
        """3x3 中值滤波之后的图（float32），量间隔用。"""
        if self._median is None:
            self._median = cv2.medianBlur(self.grey, 3).astype(np.float32)
        return self._median


def _soften(g: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(g, (0, 0), 1.5).astype(np.float32)


def _grey(img: np.ndarray) -> np.ndarray:
    if img is None or img.ndim not in (2, 3):
        raise GapError("照片不是二维灰度图或三通道彩色图")
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.dtype != np.uint8:
        raise GapError("照片必须是 8 位的")
    return g


def _first_run(mask: np.ndarray, n: int) -> int:
    """`mask` 里第一段连续 n 个 True 的起点；没有就返回 -1。"""
    if mask.size < n:
        return -1
    c = np.convolve(mask.astype(np.int32), np.ones(n, np.int32), "valid") == n
    return int(np.argmax(c)) if c.any() else -1


def fit_left_edge(img: np.ndarray, setup: Setup = Setup(), tol: float = 3.0, ready: Optional[_Ready] = None) -> Optional[Line]:
    """找料片的左边缘。找不到（被挡住、不够直）返回 None。

    在 `setup.left_rows` 这一段，料片左边是白色背景。逐行从左向右找“白色结束”的位置，
    这些位置应该排成一条直线；用两两连线投票的办法挑出最多点支持的那条，再对支持它的点做最小二乘。
    深色背景的工位（`setup.backdrop == "dark"`）没有白色背景：改用 `_outer_line()` 在 left_rows / left_cols 这个窗口里找，`tol` 不用。
    直接调用这个函数时 `setup` 不会被检查（`judge()` 和读配置时才查）：backdrop 写成别的值会当成白色背景。
    `ready` 是这张照片的 `_Ready`（在一个范围里挪着找时传，省得每个位置都把整张图再转置、模糊一遍）；不传结果一样。
    """
    if setup.backdrop == "dark":
        # 把图转置：左边缘就成了一条近水平的线，“外侧”（左）成了“上方”，和上边缘用同一个找法。
        turned = ready.turned if ready is not None else np.ascontiguousarray(_grey(img).T)
        return _outer_line(turned, setup.left_rows, setup.left_cols, "left_rows / left_cols", ready)
    g = cv2.medianBlur(_grey(img), 3)
    y0, y1 = setup.left_rows
    x0, x1 = setup.left_cols
    if not (0 <= y0 < y1 <= g.shape[0] and 0 <= x0 < x1 <= g.shape[1]):
        raise GapError("left_rows / left_cols 超出了照片")
    ys: List[float] = []
    xs: List[float] = []
    rows = range(y0, y1, 2)
    for y in rows:
        i = _first_run(g[y, x0:x1] < setup.white, 6)
        if i > 0:
            ys.append(float(y))
            xs.append(float(x0 + i))
    total = len(rows)
    if len(ys) < max(20, total // 2):
        return None
    py, px = np.array(ys), np.array(xs)
    best: Optional[np.ndarray] = None
    # 每隔一个点取一个来连线，足够了；连线的两个点至少隔 40 行，斜率才稳。
    idx = np.arange(0, len(py), 2)
    for a in idx:
        for b in idx:
            if py[b] - py[a] < 40:
                continue
            s = (px[b] - px[a]) / (py[b] - py[a])
            inl = np.abs(px - (s * (py - py[a]) + px[a])) < tol
            if best is None or inl.sum() > best.sum():
                best = inl
    if best is None or best.sum() < total // 2:
        return None
    s, o = np.polyfit(py[best], px[best], 1)
    # 料片的边不会歪到 10 度以上；歪成那样说明拟合到了别的东西。
    if abs(math.degrees(math.atan(s))) > 10.0:
        return None
    return Line(float(s), float(o), int(best.sum()), total)


def _edge_points(
    g: np.ndarray, cols: Tuple[int, int], rows: Tuple[int, int], grad_min: float, step_min: float, per_col: int = 3,
    ready: Optional[_Ready] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """窗口（列 `cols`、行 `rows`）里竖直方向上的“台阶”点，返回 (列坐标, 行坐标)。"""
    x0, x1 = cols
    y0, y1 = rows
    b = ready.soft(g) if ready is not None else None
    if b is None:
        b = _soften(g)
    lo, hi = y0 - 10, y1 + 10
    win = b[lo:hi, x0:x1:4]
    gy = np.zeros_like(win)
    gy[1:-1] = np.abs(win[2:] - win[:-2]) / 2.0
    # 累加和用来算上下两侧的平均灰度：第 i 行上侧取 [i-10, i-2)，下侧取 [i+3, i+11)。
    c = np.vstack([np.zeros((1, win.shape[1]), np.float32), np.cumsum(win, axis=0)])
    n = win.shape[0]
    step = np.zeros_like(win)
    i = np.arange(10, n - 11)
    step[i] = np.abs((c[i + 11] - c[i + 3]) - (c[i - 2] - c[i - 10])) / 8.0
    peak = (gy >= grad_min) & (step >= step_min)
    peak[1:-1] &= (gy[1:-1] >= gy[:-2]) & (gy[1:-1] > gy[2:])
    # 只留窗口以内的行（上下各多取的 10 行只是为了算两侧的平均）。
    peak[:10] = False
    peak[n - 11:] = False
    out_x: List[int] = []
    out_y: List[int] = []
    for j in range(win.shape[1]):
        r = np.flatnonzero(peak[:, j])
        if r.size > per_col:
            r = r[np.argsort(-gy[r, j])[:per_col]]
        out_x.extend([x0 + 4 * j] * r.size)
        out_y.extend((lo + r).tolist())
    return np.array(out_x, np.float64), np.array(out_y, np.float64)


def _vote_line(
    px: np.ndarray, py: np.ndarray, x0: int, y_lo: float, y_hi: float, degs: np.ndarray, min_support: int
) -> Optional[Tuple[float, float, int, int]]:
    """在给定的倾角里投票，找支持的列数最多的那条近水平线。

    返回 (斜率, x0 处的行坐标, 支持的列数, 其中最长连续了多少列)；没有一条线达到 `min_support` 就返回 None。
    容许上下各 1 个像素的误差；同一列有几个点也只算一列。
    """
    if px.size == 0:
        return None
    col = ((px - x0) // 4).astype(np.int64)
    n_col = int(col.max()) + 1
    # 线在 x0 处的行坐标可能落在窗口上下方各 300 个像素之内（线是斜的）。
    base = int(math.floor(y_lo)) - 300
    n_bin = int(math.ceil(y_hi)) + 300 - base
    best: Optional[Tuple[int, float, int]] = None
    for deg in degs:
        s = math.tan(math.radians(float(deg)))
        r = np.rint(py - s * (px - x0)).astype(np.int64) - base
        ok = (r >= 1) & (r < n_bin - 1)
        hit = np.zeros((n_bin, n_col), bool)
        hit[r[ok], col[ok]] = True
        sup = (hit[:-2] | hit[1:-1] | hit[2:]).sum(axis=1)
        k = int(np.argmax(sup))
        if best is None or int(sup[k]) > best[0]:
            best = (int(sup[k]), s, k + 1 + base)
    if best is None or best[0] < min_support:
        return None
    support, s, row = best
    near = np.abs(py - (row + s * (px - x0))) <= 1.5
    on = np.zeros(n_col, bool)
    on[col[near]] = True
    # 最长连续了多少列：零散的点碰巧排成一线时，支持的列数可以不少，但连不起来。
    run = longest = 0
    for v in on:
        run = run + 1 if v else 0
        longest = max(longest, run)
    return s, float(row), int(on.sum()), longest


def fit_top_edge(
    img: np.ndarray,
    setup: Setup = Setup(),
    grad_min: float = 10.0,
    step_min: float = 25.0,
    min_support: int = 50,
    tilt: Tuple[float, float] = (-7.0, 2.0),
    ready: Optional[_Ready] = None,
) -> Optional[Line]:
    """找料片的上边缘。"""
    g = ready.grey if ready is not None else _grey(img)
    if setup.backdrop == "dark":
        return _outer_line(g, setup.top_cols, setup.top_rows, "top_rows / top_cols", ready)
    x0, x1 = setup.top_cols
    y0, y1 = setup.top_rows
    if not (10 <= y0 < y1 <= g.shape[0] - 11 and 0 <= x0 < x1 <= g.shape[1]):
        raise GapError("top_rows / top_cols 超出了照片")
    px, py = _edge_points(g, setup.top_cols, setup.top_rows, grad_min, step_min)
    first = _vote_line(px, py, x0, y0, y1, np.arange(tilt[0], tilt[1] + 1e-9, 0.1), min_support)
    if first is None:
        return None
    s, row, _, _ = first
    above = py < (row + s * (px - x0)) - 15.0
    above &= py > (row + s * (px - x0)) - 350.0
    deg = math.degrees(math.atan(s))
    upper = _vote_line(px[above], py[above], x0, y0 - 350, y1, np.arange(deg - 2.0, deg + 2.0 + 1e-9, 0.1), 40)
    if upper is not None and upper[3] >= 25:
        s, row = upper[0], upper[1]
    near = np.abs(py - (row + s * (px - x0))) <= 2.0
    cols = np.unique(((px[near] - x0) // 4).astype(np.int64))
    if cols.size < 40:
        return None
    # 料片的边上常有一条几个像素宽的暗线，上面选中的往往是暗线靠膜的那一侧（那里的台阶最大）。
    # 料片真正的外沿是暗线的另一侧，台阶小一些：放宽条件，在上方 3 到 16 个像素里找一条同样斜率的线，
    # 选中的那些列里有一半以上都有，就改用它。左边缘找的也是外沿，两条边这样才一致。
    wx, wy = _edge_points(g, setup.top_cols, setup.top_rows, grad_min * 0.4, step_min * 0.6, per_col=6)
    up = np.rint((row + s * (wx - x0)) - wy).astype(np.int64)
    wcol = ((wx - x0) // 4).astype(np.int64)
    keep = np.isin(wcol, cols) & (up >= 2) & (up <= 17)
    if keep.any():
        hit = np.zeros((20, int(wcol.max()) + 1), bool)
        hit[up[keep], wcol[keep]] = True
        sup = (hit[:-2] | hit[1:-1] | hit[2:]).sum(axis=1)  # sup[k] 对应上移 k+1 个像素，容许上下各 1
        k = int(np.argmax(sup[2:16])) + 2
        if sup[k] >= 0.5 * cols.size:
            row -= k + 1
            px, py = wx, wy
            near = np.abs(py - (row + s * (px - x0))) <= 2.0
            cols = np.unique(((px[near] - x0) // 4).astype(np.int64))
    s2, o2 = np.polyfit(px[near], py[near], 1)
    return Line(float(s2), float(o2), int(cols.size), int(math.ceil((x1 - x0) / 4.0)))


def _outer_line(
    g: np.ndarray, cols: Tuple[int, int], rows: Tuple[int, int], what: str, ready: Optional[_Ready] = None
) -> Optional[Line]:
    """深色背景的工位：窗口（列 `cols`、行 `rows`）里料片最外侧的那条近水平的边，y = slope * x + offset。找不到返回 None。

    膜贴着时，料片的边就是膜和黑背景之间那条很强的台阶。膜被拉开之后，料片真正的边是料层和黑背景之间的一条弱台阶，
    膜退回去的那条边反而强得多。所以：先在所有台阶点（条件放得很松）里找支持的列数最多的一条直线，
    再向外侧（行坐标小的一侧）找大致平行、支持和连续都够的线，有就换成靠外的那条，直到再也找不到。
    找左边缘时传进来的是转置过的图，这时“行”是原图的列，返回的线就是 x = slope * y + offset。
    """
    x0, x1 = cols
    y0, y1 = rows
    if not (10 <= y0 < y1 <= g.shape[0] - 11 and 0 <= x0 < x1 <= g.shape[1]):
        raise GapError(f"{what} 超出了照片")
    px, py = _edge_points(g, cols, rows, DARK_GRAD, DARK_STEP, per_col=6, ready=ready)
    if px.size == 0:
        return None
    n_col = int(math.ceil((x1 - x0) / 4.0))
    min_support = max(DARK_SUPPORT_MIN, int(math.ceil(DARK_SUPPORT * n_col)))
    min_run = min_support // 2
    col = ((px - x0) // 4).astype(np.int64)
    # 线在 x0 处的行坐标可能落在窗口上下方各这么多像素之内（线是斜的）。
    reach = int(math.ceil(math.tan(math.radians(DARK_TILT)) * (x1 - x0))) + 2
    base = y0 - reach
    n_bin = y1 + reach - base
    span = float(x1 - x0)
    # 候选：(斜率, x0 处的行坐标, 支持的列数, 最长连续的列数)
    found: List[Tuple[float, int, int, int]] = []
    for deg in np.arange(-DARK_TILT, DARK_TILT + 1e-9, 0.2):
        s = math.tan(math.radians(float(deg)))
        r = np.rint(py - s * (px - x0)).astype(np.int64) - base
        ok = (r >= 1) & (r < n_bin - 1)
        hit = np.zeros((n_bin, n_col), bool)
        hit[r[ok], col[ok]] = True
        near = hit[:-2] | hit[1:-1] | hit[2:]
        sup = near.sum(axis=1)
        for k in np.flatnonzero(sup >= min_support):
            run = longest = 0
            for v in near[k]:
                run = run + 1 if v else 0
                longest = max(longest, run)
            if longest >= min_run:
                found.append((s, k + 1 + base, int(sup[k]), longest))
    if not found:
        return None
    cur = max(found, key=lambda f: (f[2], f[3]))
    while True:
        deg = math.degrees(math.atan(cur[0]))
        # *** “靠外”要在窗口的两头都靠外 ***：只比中间那一点的话，一条和现在这条线交叉的斜线
        # （左半截沾着这条边、右半截沾着另一条台阶）也会被当成外侧的线。
        outer = [f for f in found
                 if DARK_OUTER[0] <= cur[1] - f[1] <= DARK_OUTER[1]
                 and DARK_OUTER[0] <= (cur[1] + cur[0] * span) - (f[1] + f[0] * span) <= DARK_OUTER[1]
                 and abs(math.degrees(math.atan(f[0])) - deg) <= DARK_PARALLEL]
        if not outer:
            break
        cur = max(outer, key=lambda f: (f[2], f[3]))
    s, row, support, _ = cur
    on = np.abs(py - (row + s * (px - x0))) <= 2.0
    if np.unique(col[on]).size < 2:
        return None
    s2, o2 = np.polyfit(px[on], py[on], 1)
    return Line(float(s2), float(o2), support, n_col)


def corner_of(left: Line, top: Line) -> Tuple[float, float]:
    """左边缘和上边缘的交点 (x, y)。"""
    d = 1.0 - left.slope * top.slope
    if abs(d) < 1e-6:
        raise GapError("两条边几乎平行，交不出角")
    x = (left.slope * top.offset + left.offset) / d
    return float(x), float(top.at(x))


# ======== 沿边量间隔 ======== #


@dataclass(frozen=True)
class Sample:
    """一个量测点。`along` 是离角多远，`width` 是间隔，`valid` 表示这个点看得清、可以算数。"""

    along: float
    width: float
    valid: bool
    sharp: float


def _measure(block: np.ndarray, dark: int, limits: Limits, flat_low: float = FLAT_LOW) -> Tuple[float, bool, float]:
    """量一个点。返回 (间隔, 是否算数, 边界的清晰程度)。

    `block` 是 5 × n 的一小块灰度：每一行都是垂直于边、从外侧 LEAD 个像素处向里的一条剖面，5 行沿边排开。
    `flat_low` 是看“平不平”时低的一头取的百分位：白色背景 FLAT_LOW，深色背景 FLAT_LOW_DARK（调用的地方按 setup.backdrop 传）。
    """
    profile = block.mean(axis=0)
    d = profile < dark
    st = _first_run(d[:START_SPAN + START_RUN], START_RUN)
    if st < 0 or st >= START_SPAN:
        # 边上没有深色：边本身要看得清（直线附近有一个清楚的台阶），才谈得上“这里没有间隔”。
        end = LEAD
        sharp = float(np.max(np.abs(np.diff(profile[:START_SPAN]))))
        ok = sharp >= max(limits.sharp, 10.0)
    else:
        e = _first_run(~d[st:], END_RUN)
        if e < 0:
            return float(RUN_MAX), False, 0.0
        end = st + e
        sharp = float(np.max(np.abs(np.diff(profile[max(end - 6, 0):end + 7]))))
        # 边界有多宽 = 两侧的灰度差 ÷ 最陡处每像素的变化。在焦的边只有几个像素宽，机械手和吸盘的边有十几个像素以上。
        low = float(np.median(profile[max(end - 14, 0):max(end - 4, 1)]))
        # 深色段在剖面的最后十几个像素才结束时，后面没有可比的像素：这个点不算数（不这样写 numpy 会往标准错误里打印警告）。
        inner = profile[end + 8:end + 20]
        high = float(np.median(inner)) if inner.size else float("inf")
        ok = sharp >= limits.sharp and (high - low) <= limits.rise * sharp
    width = float(max(end - LEAD, 0))
    if ok and width <= limits.ng_width:
        # *** “没有间隔”还要再过一关：深色结束之后的那一小条必须是平的膜。***
        # 被灯照亮的料层不黑（所以上面量不到宽度），但它有细纹和亮斑；把它当成平的膜就会把起来了的判成没起来。
        # 这里用没有平均过的像素：细纹顺着边的方向时，平均之后就看不出来了。
        # 低的一头深色背景取第 20 百分位（FLAT_LOW_DARK）：拍满的膜边上暗带零星的齿不能让整个点“不算数”。
        p_low, p95 = np.percentile(block[:, end + 3:end + 3 + FLAT_SPAN], [flat_low, 95])
        ok = float(p95 - p_low) <= limits.flat_range
    return width, ok, sharp


def gap_profiles(
    img: np.ndarray, left: Line, top: Line, setup: Setup = Setup(), limits: Limits = Limits()
) -> Tuple[List[Sample], List[Sample]]:
    """沿左边缘和上边缘各量一串间隔，返回 (左边的量测点, 上边的量测点)。"""
    return _profiles(cv2.medianBlur(_grey(img), 3).astype(np.float32), left, top, setup, limits)


def _sample_points(g: np.ndarray, left: Line, top: Line, setup: Setup):
    """沿两条边依次给出量测点：(哪条边, 离角多远, 边上的 x, 边上的 y, 5 × n 的一小块灰度)。

    那一小块的每一行都是垂直于边、从外侧 LEAD 个像素处向里的一条剖面。
    """
    h, w = g.shape
    cx, cy = corner_of(left, top)
    # 离角太近的地方两条边的误差叠在一起，从 ALONG_START 个像素以外开始量。
    # 深色背景的工位：左边缘只在 left_rows 这一段看得见，再往下是机械手，不量。
    left_end = setup.left_rows[1] if setup.backdrop == "dark" else h
    for a in range(ALONG_START, setup.length, setup.step):
        y = int(round(cy + a))
        x = int(round(left.at(y)))
        if 2 <= y < min(h - 2, left_end) and x - LEAD >= 0 and x + RUN_MAX < w:
            yield "left", float(a), x, y, g[y - 2:y + 3, x - LEAD:x + RUN_MAX]
        x = int(round(cx + a))
        y = int(round(top.at(x)))
        if 2 <= x < w - 2 and y - LEAD >= 0 and y + RUN_MAX < h:
            yield "top", float(a), x, y, g[y - LEAD:y + RUN_MAX, x - 2:x + 3].T


def _flat_low(setup: Setup) -> float:
    return FLAT_LOW_DARK if setup.backdrop == "dark" else FLAT_LOW


def _profiles(g: np.ndarray, left: Line, top: Line, setup: Setup, limits: Limits) -> Tuple[List[Sample], List[Sample]]:
    left_s: List[Sample] = []
    top_s: List[Sample] = []
    for side, along, _, _, block in _sample_points(g, left, top, setup):
        (left_s if side == "left" else top_s).append(Sample(along, *_measure(block, setup.dark, limits, _flat_low(setup))))
    return left_s, top_s


# ======== 用小模型补量（可选） ======== #


def _model_reading(cells: np.ndarray, block: np.ndarray, fine: np.ndarray, dark: int, limits: Limits) -> Optional[float]:
    """一个量测点上，模型说“从边向里连续是料层”的那一段有多宽（像素）；规则核对不过、或者不够宽，返回 None。

    `cells` 是沿剖面每 MODEL_CELL 个像素一个类别号，第 0 个在边上；`block` 和 `_measure` 用的是同一块；
    `fine` 是同一块位置上“灰度减去周围 15×15 的平均”（只剩细的起伏）。
    返回的是间隔的下限：这一段后面接的是膜还是机械手都不要紧，露出来的料层至少有这么宽。
    """
    layer = np.isin(cells, LAYER_CLASSES)
    found = np.nonzero(layer)[0]
    for k in np.nonzero((np.diff(found) > 1) & (np.diff(found) <= MODEL_GAP + 1))[0]:
        layer[found[k]:found[k + 1]] = True
    # 在离边 START_SPAN 以内开始的那些连续段里取伸得最远的一段。不能只看第一段：边上那条暗线模型常常认成别的，
    # 它外面的夹具又是“黑”，第一段往往只有一两格。
    end, i, n = 0, 0, len(layer)
    while i <= START_SPAN // MODEL_CELL and i < n:
        if layer[i]:
            j = i
            while j < n and layer[j]:
                j += 1
            end, i = max(end, MODEL_CELL * j), j
        else:
            i += 1
    if end == 0:
        return None
    # *** 下面三条都是规则，不看模型的输出：模型认错了，也得这一段自己像料层才算数。***
    # (1) 这一段只能伸到“还有深色”的地方为止：一列 5 个像素里至少 2 个是深色才算深色的列，
    #     连续 MODEL_WINDOW 列都不是深色，料层就到那里为止（后面是膜或者白色），不管模型怎么说。
    #     *** 逐列查，而且查到模型说的尽头之外：不然模型在一条窄黑边外面多认几格，就能把宽度凑够 ***
    dark_cols = (block[:, LEAD:LEAD + end + MODEL_WINDOW] < dark).mean(axis=0) >= 0.4
    stop = _first_run(~dark_cols, min(MODEL_WINDOW, dark_cols.size))
    if stop >= 0:
        end = min(end, stop)
    if end < limits.ok_width:
        return None
    a, b = LEAD + MODEL_TRIM[0], LEAD + end - MODEL_TRIM[1]
    if b - a < 8:
        return None
    # (2) 这一段要偏暗：至少四分之一的像素是深色。
    if np.percentile(block[:, a:b], 25) >= dark:
        return None
    # (3) 这一段要有细纹：夹具、虚的吸盘和机械手、背光处的膜都是平滑的。缓慢的变化已经减掉了，虚影的斜坡不算纹理。
    #     细纹是顺着一个方向的，所以“周围的平均”取二维的一块，不能只沿剖面取：剖面顺着细纹走时沿剖面看不出起伏。
    #     只在离这一段的尽头 MODEL_TRIM[1] 个像素以外的地方量：尽头可能是从暗到亮的台阶，减去周围的平均之后台阶两侧会有一圈假的起伏。
    p5, p95 = np.percentile(fine[:, a:b], [5, 95])
    if float(p95 - p5) < limits.texture:
        return None
    return float(min(end, RUN_MAX - MODEL_CELL))


def _model_samples(
    g: np.ndarray, grey: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample],
    setup: Setup, limits: Limits, model,
) -> Tuple[List[Sample], List[Sample], int]:
    """规则没有量到“够宽”的那些点，再问一次模型。返回 (左边的量测点, 上边的量测点, 有几个点改用了模型的读数)。

    模型给出的东西不对时抛 GapError。
    """
    points = list(_sample_points(g, left, top, setup))
    if not points:
        return left_s, top_s, 0
    h, w = g.shape
    # 所有剖面的外接矩形，四周多留 MODEL_MARGIN；宽和高凑成 MODEL_CELL 的整数倍，格子和像素才对得上。
    x0 = min(x - (LEAD if side == "left" else 2) for side, _, x, _, _ in points) - MODEL_MARGIN
    y0 = min(y - (LEAD if side == "top" else 2) for side, _, _, y, _ in points) - MODEL_MARGIN
    x1 = max(x + (RUN_MAX if side == "left" else 3) for side, _, x, _, _ in points) + MODEL_MARGIN
    y1 = max(y + (RUN_MAX if side == "top" else 3) for side, _, _, y, _ in points) + MODEL_MARGIN
    x0, y0 = max(x0, 0), max(y0, 0)
    x1 = x0 + (min(x1, w) - x0) // MODEL_CELL * MODEL_CELL
    y1 = y0 + (min(y1, h) - y0) // MODEL_CELL * MODEL_CELL
    cmap = model.classes(grey[y0:y1, x0:x1])
    rows, cols = (y1 - y0) // MODEL_CELL, (x1 - x0) // MODEL_CELL
    if (not isinstance(cmap, np.ndarray) or cmap.shape != (rows, cols) or cmap.dtype.kind not in "ui"
            or int(cmap.max()) >= MODEL_CLASSES):
        raise GapError(f"模型给出的类别图不对：应该是 {(rows, cols)} 的整数数组，类别号小于 {MODEL_CLASSES}")
    steps = np.arange(RUN_MAX // MODEL_CELL) * MODEL_CELL
    out = {"left": list(left_s), "top": list(top_s)}
    index = {"left": 0, "top": 0}
    used = 0
    fine_points = _sample_points(g - cv2.blur(g, (15, 15)), left, top, setup)
    for (side, along, x, y, block), (_, _, _, _, fine) in zip(points, fine_points):
        i = index[side]
        index[side] += 1
        sample = out[side][i]
        if (sample.valid and sample.width >= limits.ok_width) or along < MODEL_TRIM[0]:
            continue
        if side == "left":
            ix, iy = (x + steps - x0 + MODEL_CELL // 2) // MODEL_CELL, np.full(len(steps), (y - y0 + MODEL_CELL // 2) // MODEL_CELL)
        else:
            ix, iy = np.full(len(steps), (x - x0 + MODEL_CELL // 2) // MODEL_CELL), (y + steps - y0 + MODEL_CELL // 2) // MODEL_CELL
        inside = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
        cells = np.where(inside, cmap[np.clip(iy, 0, rows - 1), np.clip(ix, 0, cols - 1)], 255)
        width = _model_reading(cells, block, fine, setup.dark, limits)
        if width is not None:
            out[side][i] = Sample(along, width, True, 0.0)
            used += 1
    return out["left"], out["top"], used


def _gap_mask(
    shape: Tuple[int, int], left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], setup: Setup, limits: Limits,
    run_max: float = RUN_MAX,
) -> np.ndarray:
    """够宽的那些间隔合起来的那一块：和照片一样大的 0 / 1 图。每个算数的、够宽的量测点占从边到膜边的一小条。

    只画 ok_width ≤ 宽 < run_max（像素）的量测点；规则都用默认的 RUN_MAX，只有第二把钥匙的带用 PAPER_KEY_RUN_MAX。
    """
    cx, cy = corner_of(left, top)
    mask = np.zeros(shape, np.uint8)
    half = setup.step // 2
    for s in left_s:
        if s.valid and limits.ok_width <= s.width < run_max:
            y = int(round(cy + s.along))
            x = int(round(left.at(y)))
            mask[max(y - half, 0):y + half + 1, max(x, 0):x + int(s.width)] = 1
    for s in top_s:
        if s.valid and limits.ok_width <= s.width < run_max:
            x = int(round(cx + s.along))
            y = int(round(top.at(x)))
            mask[max(y, 0):y + int(s.width), max(x - half, 0):x + half + 1] = 1
    return mask


def _gap_core(
    g: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], setup: Setup, limits: Limits
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """够宽的那些间隔合起来的那一块：返回 (外接矩形里的灰度, 同样大小的真假图：往里收过之后还剩哪些像素)。"""
    h, w = g.shape
    mask = _gap_mask((h, w), left, top, left_s, top_s, setup, limits)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    # 只在这一块的外接矩形里做，省时间；四周各留 LIT_TRIM 个像素的空白，收的时候边上才收得进来。
    y0, y1 = max(int(ys.min()) - LIT_TRIM, 0), min(int(ys.max()) + LIT_TRIM + 1, h)
    x0, x1 = max(int(xs.min()) - LIT_TRIM, 0), min(int(xs.max()) + LIT_TRIM + 1, w)
    core = cv2.erode(mask[y0:y1, x0:x1], np.ones((2 * LIT_TRIM + 1, 2 * LIT_TRIM + 1), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if not core.any():
        return None
    return g[y0:y1, x0:x1], core


def _lit_fraction(
    g: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], setup: Setup, limits: Limits
) -> float:
    """够宽的那些间隔合起来的那一块里（往里收过，见 `_gap_core`），灰度不低于 limits.lit_level 的像素占多大比例。"""
    found = _gap_core(g, left, top, left_s, top_s, setup, limits)
    if found is None:
        return 0.0
    region, core = found
    return float((region[core] >= limits.lit_level).sum()) / int(core.sum())


def _gap_cells(
    g: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], setup: Setup, limits: Limits
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """深色背景的工位：够宽的那些间隔里取 FINE_CELL × FINE_CELL 个像素的小格。

    返回 (每个小格的灰度, 每个小格减去 FINE_MEDIAN × FINE_MEDIAN 的中值之后剩下的起伏, 每个小格是不是在间隔的深处)，
    前两个是 N × FINE_CELL² 的数组，第三个是长 N 的真假数组；小格不到 FINE_CELLS_MIN 个返回 None。
    小格贴着每个算数的、够宽的量测点沿垂直于边的方向排；只留四周各扩 CELL_TRIM 个像素之后仍然整个在
    间隔那一块（`_gap_mask`）里的。“深处”是扩 UNEVEN_TRIM 个像素之后还在里面。
    *** 要用那一块来筛，不能只按量测点自己的宽度排：靠角的量测点顺着另一条边的间隔看过去时，它那一排小格贴着另一条边的膜边 ***
    相邻量测点的小格沿边的方向会重叠，不影响比例。
    """
    cx, cy = corner_of(left, top)
    h, w = g.shape
    n = FINE_CELL
    xs: List[int] = []
    ys: List[int] = []
    for side, samples in (("left", left_s), ("top", top_s)):
        for s in samples:
            if not (s.valid and limits.ok_width <= s.width < RUN_MAX):
                continue
            for d in range(CELL_TRIM, int(s.width) - CELL_TRIM - n + 1, n):
                if side == "left":
                    y = int(round(cy + s.along))
                    xs.append(int(round(left.at(y))) + d)
                    ys.append(y - n // 2)
                else:
                    x = int(round(cx + s.along))
                    xs.append(x - n // 2)
                    ys.append(int(round(top.at(x))) + d)
    if len(xs) < FINE_CELLS_MIN:
        return None
    # 积分图：一个矩形里那一块占了多少个像素，四个角一减就出来。
    total = cv2.integral(_gap_mask((h, w), left, top, left_s, top_s, setup, limits))
    px, py = np.array(xs), np.array(ys)

    def inside(margin: int) -> np.ndarray:
        x0, y0, x1, y1 = px - margin, py - margin, px + n + margin, py + n + margin
        ok = (x0 >= 0) & (y0 >= 0) & (x1 <= w) & (y1 <= h)
        x0, y0, x1, y1 = (np.clip(v, 0, m) for v, m in ((x0, w), (y0, h), (x1, w), (y1, h)))
        return ok & (total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0] == (n + 2 * margin) ** 2)

    keep = inside(CELL_TRIM)
    if int(keep.sum()) < FINE_CELLS_MIN:
        return None
    deep = inside(UNEVEN_TRIM)[keep]
    px, py = px[keep], py[keep]
    # 只在这些小格的外接矩形里算中值，省时间；四周多留 FINE_MEDIAN 个像素，边上的中值才不受图像边界的影响。
    bx0, by0 = max(int(px.min()) - FINE_MEDIAN, 0), max(int(py.min()) - FINE_MEDIAN, 0)
    bx1, by1 = min(int(px.max()) + n + FINE_MEDIAN, w), min(int(py.max()) + n + FINE_MEDIAN, h)
    region = g[by0:by1, bx0:bx1]
    # 大窗口的中值只有 8 位图才能算；`g` 本来就是 8 位灰度过了 3×3 中值之后的整数。
    smooth = cv2.medianBlur(np.clip(np.rint(region), 0, 255).astype(np.uint8), FINE_MEDIAN).astype(np.float32)
    k = np.arange(n)
    iy = (py - by0)[:, None, None] + k[None, :, None]
    ix = (px - bx0)[:, None, None] + k[None, None, :]
    cells = region[iy, ix].reshape(len(px), n * n)
    return cells, cells - smooth[iy, ix].reshape(len(px), n * n), deep


def _cell_kinds(cells: np.ndarray, rest: np.ndarray, lit_level: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每个小格是哪一种：返回 (有细纹的, 暗的, 每格的亮度)。前两个是真假数组，两个都不是的就是“均匀的灰”。

    “有细纹”的定义见 FINE_MEDIAN。每格的亮度是这一格灰度的第 90 百分位。
    暗的：亮度低于 `lit_level`（和夹具、黑背景一样暗；没有被灯照到的料层大部分也是这样）。
    """
    lo, hi = np.percentile(rest, [10, 90], axis=1)
    top = np.percentile(cells, 90, axis=1)
    dark = top < lit_level
    return ((hi - lo) >= np.maximum(FINE_MIN, FINE_REL * top)) & ~dark, dark, top


def _clear_step(profile: np.ndarray) -> np.ndarray:
    """每一行是垂直跨过一个台阶的剖面（2 × EDGE_REACH + 1 个像素，平滑之后）：这个台阶清不清楚（见 EDGE_SHARP）。"""
    steepest = np.abs(profile[:, 2:] - profile[:, :-2]).max(axis=1) / 2.0
    return steepest >= EDGE_SHARP * (profile.max(axis=1) - profile.min(axis=1))


def _film_edge_clear(g: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], limits: Limits) -> float:
    """够宽的、算数的量测点里，间隔里侧的边界（膜的边）清楚的占多大比例；这样的点不到 FINE_CELLS_MIN 个返回 0。"""
    cx, cy = corner_of(left, top)
    b = cv2.GaussianBlur(g, (0, 0), 1.5)
    h, w = b.shape
    rows: List[np.ndarray] = []
    for upright, line, samples, origin in ((True, left, left_s, cy), (False, top, top_s, cx)):
        for s in samples:
            if not (s.valid and limits.ok_width <= s.width < RUN_MAX):
                continue
            # 和 `_gap_mask` 一样的取整：t 沿着边，e 是膜的边在垂直方向上的位置。
            t = int(round(origin + s.along))
            e = int(round(line.at(t))) + int(s.width)
            across, along = (w, h) if upright else (h, w)
            if not (0 <= t < along and EDGE_REACH <= e < across - EDGE_REACH):
                continue
            rows.append(b[t, e - EDGE_REACH:e + EDGE_REACH + 1] if upright else b[e - EDGE_REACH:e + EDGE_REACH + 1, t])
    if len(rows) < FINE_CELLS_MIN:
        return 0.0
    return float(_clear_step(np.array(rows)).mean())


def _edge_seen(g: np.ndarray, line: Line, start: float, length: float, upright: bool) -> float:
    """沿直线从 `start` 起 `length` 个像素这一段，看得见一条清楚的边的列占多大比例（每 4 个像素一列）。

    “看得见”是指直线两侧 EDGE_TOL 个像素之内有台阶点（条件和深色背景的工位找边时一样松），
    而且这个台阶是清楚的（见 EDGE_SHARP）：料片自己的边在焦内，虚的东西的边不算。
    `upright` 为真表示这条线是 x = slope * y + offset（左边缘），`start` 是行坐标；否则是上边缘，`start` 是列坐标。
    这一段有一部分在照片外面时只看里面的部分；剩下不到 8 列就返回 0。
    """
    if upright:
        g = np.ascontiguousarray(g.T)
    h, w = g.shape
    t0, t1 = max(int(round(start)), 0), min(int(round(start + length)), w)
    if t1 - t0 < 32:
        return 0.0
    ends = (line.at(t0), line.at(t1))
    r0, r1 = int(math.floor(min(ends))) - 12, int(math.ceil(max(ends))) + 13
    if r0 < EDGE_REACH or r1 > h - EDGE_REACH - 1:
        return 0.0
    px, py = _edge_points(g, (t0, t1), (r0, r1), DARK_GRAD, DARK_STEP, per_col=6)
    on = np.abs(py - (line.slope * px + line.offset)) <= EDGE_TOL
    if not on.any():
        return 0.0
    x, y = px[on].astype(np.int64), py[on].astype(np.int64)
    # 和 `_edge_points` 用同样的平滑；每个点取垂直于边的一条剖面。
    b = cv2.GaussianBlur(g, (0, 0), 1.5)
    profile = b[y[:, None] + np.arange(-EDGE_REACH, EDGE_REACH + 1)[None, :], x[:, None]]
    return float(np.unique((x[_clear_step(profile)] - t0) // 4).size) / math.ceil((t1 - t0) / 4.0)


def _paper_side(g: np.ndarray, line: Line, start: float, length: float, upright: bool) -> float:
    """沿直线从 `start` 起 `length` 个像素这一段，直线外侧 PAPER_OUT 那一条里每一列最暗的像素，取这些数的第 5 百分位（8 位灰度）；量不了返回 -1。

    *** “外侧”是坐标小的那一边（同 `_fine_beyond`）：上边缘的外侧是上方，左边缘的外侧是左方 ***
    `upright`、`start` 的意思同 `_edge_seen`。这一段在照片里的部分不到 32 列、或者那一条有一部分在照片外面，返回 -1（算不白）。
    """
    along, across = (g.shape[0], g.shape[1]) if upright else (g.shape[1], g.shape[0])
    t0, t1 = max(int(round(start)), 0), min(int(round(start + length)), along)
    if t1 - t0 < 32:
        return -1.0
    t = np.arange(t0, t1)
    e = np.rint(line.slope * t + line.offset).astype(np.int64)
    # 每一列取的是 e - 17 到 e - 6（直线外侧第 6 到第 17 个像素）
    near, far = PAPER_OUT
    if int(e.min()) - (far - 1) < 0 or int(e.max()) - near >= across:
        return -1.0
    rows = e[:, None] - np.arange(near, far)[None, :]
    # 不转置整张图：左边缘按行取（行 t、列 e - 17 到 e - 6），上边缘按列取
    strip = g[t[:, None], rows] if upright else g[rows, t[:, None]]
    return float(np.percentile(strip.min(axis=1), 5))


def _edge_tail(g: np.ndarray, line: Line, start: float, length: float, upright: bool) -> float:
    """沿直线从 `start` 起 `length` 个像素这一段，料片的边暗的那一半落到底要走几个像素（各列的中位数）；量不了返回 EDGE_REACH。

    `upright`、`start` 的意思同 `_edge_seen`；“外侧”是坐标小的那一边（同 `_paper_side`），外侧亮、里侧暗。
    每一列取垂直跨过直线的剖面（直线外侧 EDGE_REACH 个像素到里侧 EDGE_REACH 个像素，外侧在前，不再平滑）：
    亮的一侧取头 5 个的中位数，暗的一侧取直线里侧第 4 到第 12 个像素的中位数，两者之差是落差；
    从暗的一侧算起落差的 0.5 和 0.1 两个高度，剖面第一次落到它以下的亚像素位置之差，就是这一列的读数。
    *** 为什么不只看 `_edge_seen`：拍满的白纸把台阶亮的一半截掉了，最陡处 / 落差 那个比值会偏大；只看暗的那一半，基本不受纸有多亮影响 ***
    落差不到 40 个灰度、找不到落下去的地方、或者一开始就已经落下去了的列，读成 EDGE_REACH。
    这一段在照片里的部分不到 32 列、或者有一列的剖面出了照片，返回 EDGE_REACH（算不清楚）。
    """
    p = _edge_profiles(g, line, start, length, upright)
    if p is None:
        return float(EDGE_REACH)
    return float(np.median(_tail_rows(p)))


def _edge_profiles(g: np.ndarray, line: Line, start: float, length: float, upright: bool) -> Optional[np.ndarray]:
    """`_edge_tail` 用的剖面：这一段每一列一行（float64，直线外侧 EDGE_REACH 个像素到里侧 EDGE_REACH 个像素，外侧在前，不再平滑）。

    这一段在照片里的部分不到 32 列、或者有一列的剖面出了照片，返回 None。`_edge_tail` 和 `_edge_ramp` 共用。
    """
    along, across = (g.shape[0], g.shape[1]) if upright else (g.shape[1], g.shape[0])
    t0, t1 = max(int(round(start)), 0), min(int(round(start + length)), along)
    if t1 - t0 < 32:
        return None
    t = np.arange(t0, t1)
    e = np.rint(line.slope * t + line.offset).astype(np.int64)
    if int(e.min()) - EDGE_REACH < 0 or int(e.max()) + EDGE_REACH >= across:
        return None
    rows = e[:, None] + np.arange(-EDGE_REACH, EDGE_REACH + 1)[None, :]
    # 不转置整张图：左边缘按行取（行 t、列 e ± 12），上边缘按列取
    return (g[t[:, None], rows] if upright else g[rows, t[:, None]]).astype(np.float64)


def _edge_ramp(g: np.ndarray, line: Line, start: float, length: float, upright: bool) -> Tuple[float, float]:
    """拖影那一侧料片的边：(0.5 到 0.3 那一段占 0.5 到 0.1 那一段的比例, 最陡处 / 落差)，都是算数的列的中位数；量不了返回 (-1, 1)。

    剖面和 `_edge_tail` 一样（`_edge_profiles`），每一列的读数见 `_ramp_rows`；算数的列不到 32 列也返回 (-1, 1)。
    *** 最陡处 / 落差只取算数的列（和膜的边的 `_ramp_steep` 不同：那里取落差不小于 40 的所有行）。 ***
    """
    p = _edge_profiles(g, line, start, length, upright)
    if p is None:
        return -1.0, 1.0
    _, good, ratio, steep = _ramp_rows(p)
    if good.sum() < 32:
        return -1.0, 1.0
    return float(np.median(ratio[good])), float(np.median(steep[good]))


def _crossings(p: np.ndarray, fracs: Tuple[float, ...]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """每一行是一条 2 × EDGE_REACH + 1 个像素的剖面（亮的一侧在前，float64）：返回 (落差, 每个比例一列落到那个高度的位置)。

    亮的一侧取头 5 个的中位数，暗的一侧取第 EDGE_REACH + 4 个起到末尾的中位数，两者之差是落差。
    从暗的一侧算起落差的 `fracs` 那几个高度，剖面第一次落到它以下（含等于）的亚像素位置（前一个像素和这个像素之间按直线插值，
    单位像素、从剖面的第 0 个算起）；找不到落下去的地方、或者一开始就已经落下去了的行是 nan。落差不在这里筛。
    """
    hi = np.median(p[:, :5], axis=1)
    lo = np.median(p[:, EDGE_REACH + 4:], axis=1)
    fall = hi - lo
    idx = np.arange(p.shape[0])
    pos = []
    for frac in fracs:
        level = lo + frac * fall
        below = p <= level[:, None]
        k = below.argmax(axis=1)
        ok = below.any(axis=1) & (k > 0)
        k = np.maximum(k, 1)
        before, after = p[idx, k - 1], p[idx, k]
        pos.append(np.where(ok, k - 1 + (before - level) / np.maximum(before - after, 1e-6), np.nan))
    return fall, pos


def _tail_rows(p: np.ndarray) -> np.ndarray:
    """每一行是一条 2 × EDGE_REACH + 1 个像素的剖面（亮的一侧在前，float64）：暗的那一半落到底要走几个像素，每行一个读数。

    落差和位置的量法见 `_crossings`：落差的 0.5 和 0.1 两个高度，剖面第一次落到它以下的亚像素位置之差就是读数。
    落差不到 40 个灰度、找不到落下去的地方、或者一开始就已经落下去了的行，读成 EDGE_REACH。
    `_edge_tail`（料片的边）和 `_film_tail`、`_ramp_spread`（膜的边，剖面倒过来以后）共用。
    """
    fall, (half, tenth) = _crossings(p, (0.5, 0.1))
    tail = tenth - half
    return np.where((fall >= 40) & np.isfinite(tail), tail, float(EDGE_REACH))


def _film_profiles(
    g: np.ndarray, line: Line, samples: List[Sample], origin: float, upright: bool, span: float, limits: Limits
) -> Optional[np.ndarray]:
    """垂直跨过间隔里侧那条膜的边的剖面，每个算数的量测点一行（float64，膜一侧在前、料层一侧在后）；不到 6 行返回 None。

    只用这条边上算数的量测点：`valid`、ok_width ≤ 宽度 < RUN_MAX、离角不超过 ALONG_START + `span` 个像素。
    `origin` 是角在沿边方向上的坐标（左边缘是角的行坐标 cy，上边缘是列坐标 cx），`upright` 的意思同 `_edge_seen`。
    每个点在膜的边上（和 `_film_edge_clear` 一样的取整：沿边 int(round(origin + along))，垂直方向 int(round(直线)) + int(宽度)）
    取垂直跨过它的剖面，两侧各 EDGE_REACH 个像素，不再平滑；倒过来成“膜一侧在前、料层一侧在后”。剖面出了照片的点不算。
    `_film_tail` 和 `_film_ramp` 共用。
    """
    h, w = g.shape
    across, along = (w, h) if upright else (h, w)
    rows: List[np.ndarray] = []
    for s in samples:
        if not (s.valid and limits.ok_width <= s.width < RUN_MAX) or s.along > ALONG_START + span:
            continue
        t = int(round(origin + s.along))
        e = int(round(line.at(t))) + int(s.width)
        if not (0 <= t < along and EDGE_REACH <= e < across - EDGE_REACH):
            continue
        # 左边缘按行取（行 t、列 e ± 12），上边缘按列取；倒过来以后膜（亮的）在前
        rows.append((g[t, e - EDGE_REACH:e + EDGE_REACH + 1] if upright else g[e - EDGE_REACH:e + EDGE_REACH + 1, t])[::-1])
    if len(rows) < 6:
        return None
    return np.array(rows, dtype=np.float64)


def _film_tail(g: np.ndarray, line: Line, samples: List[Sample], origin: float, upright: bool, span: float, limits: Limits) -> float:
    """间隔里侧那条膜的边，从料层一侧起落差的一成到一半要走几个像素（和 `_edge_tail` 镜像的量法，各量测点的中位数）；量不了返回 EDGE_REACH。"""
    p = _film_profiles(g, line, samples, origin, upright, span, limits)
    if p is None:
        return float(EDGE_REACH)
    return float(np.median(_tail_rows(p)))


def _ramp_spread(p: np.ndarray) -> float:
    """各行 `_tail_rows` 读数的离散：量得了的那些（小于 EDGE_REACH）的第 75 减第 25 百分位（像素，numpy 默认的插值）。

    量得了的行不到 6 行、或者不到全部的 PAPER_SMEAR_MEASURED（四分之三，正好算够）时返回 EDGE_REACH（算不匀）。
    """
    tails = _tail_rows(p)
    fine = tails[tails < EDGE_REACH]
    if len(fine) < 6 or len(fine) < PAPER_SMEAR_MEASURED * len(tails):
        return float(EDGE_REACH)
    return float(np.percentile(fine, 75) - np.percentile(fine, 25))


def _ramp_rows(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """每一行是一条剖面（亮的一侧在前，float64）：返回 (落差, 算数的行, 每行的比例, 每行的最陡处 / 落差)。

    比例：从落差的 0.5 落到 0.3 那一段，占 0.5 落到 0.1 那一段的多少（位置的量法见 `_crossings`）。
    直坡 0.5、高斯的边 0.41；两级一个像素就跳过去的台阶接近 0 或者接近 1。
    最陡处 / 落差：整条剖面上相邻两个像素之差（绝对值）里最大的那个除以落差。一个像素就跳过去的台阶是 1，n 个像素的直坡是 1 / n。
    算数的行：落差不小于 40、三个位置都找得到、0.1 的位置在 0.5 的后面。不算数的行比例是 nan 或者没有意义，只按算数的行取。
    """
    fall, (half, third, tenth) = _crossings(p, (0.5, 0.3, 0.1))
    total = tenth - half
    good = (fall >= 40) & np.isfinite(third) & np.isfinite(total) & (total > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (third - half) / total
        steep = np.abs(np.diff(p, axis=1)).max(axis=1) / np.maximum(fall, 1e-6)
    return fall, good, ratio, steep


def _ramp_front(p: np.ndarray) -> float:
    """膜的边：各算数的行的比例（`_ramp_rows`）的中位数；算数的行不到 6 行返回 -1。"""
    _, good, ratio, _ = _ramp_rows(p)
    if good.sum() < 6:
        return -1.0
    return float(np.median(ratio[good]))


def _ramp_steep(p: np.ndarray) -> float:
    """膜的边：落差不小于 40 的各行最陡处 / 落差（`_ramp_rows`）的中位数；这样的行不到 6 行返回 1（算不虚）。"""
    fall, _, _, steep = _ramp_rows(p)
    strong = fall >= 40
    if strong.sum() < 6:
        return 1.0
    return float(np.median(steep[strong]))


def _film_ramp(
    g: np.ndarray, line: Line, samples: List[Sample], origin: float, upright: bool, span: float, limits: Limits
) -> Tuple[float, float, float]:
    """拖影那一侧膜的边：(各量测点读数的离散 `_ramp_spread`, 0.5 到 0.3 那一段的比例 `_ramp_front`, 最陡处 / 落差 `_ramp_steep`)。

    剖面和 `_film_tail` 一样（`_film_profiles`）；算数的点不到 6 个返回 (EDGE_REACH, -1, 1)。
    """
    p = _film_profiles(g, line, samples, origin, upright, span, limits)
    if p is None:
        return float(EDGE_REACH), -1.0, 1.0
    return _ramp_spread(p), _ramp_front(p), _ramp_steep(p)


def _white_backed_gap(g: np.ndarray, left: Line, setup: Setup, limits: Limits) -> float:
    """左边缘背后是白色背景的那一段上，够宽的间隔最长连了多长（像素）。那里的深色不可能是料片后面的夹具。"""
    h, w = g.shape
    samples: List[Sample] = []
    for y in range(max(setup.left_rows[0], 2), min(setup.left_rows[1], h - 2), setup.step):
        x = int(round(left.at(y)))
        if x - LEAD >= 0 and x + RUN_MAX < w:
            samples.append(Sample(float(y), *_measure(g[y - 2:y + 3, x - LEAD:x + RUN_MAX], setup.dark, limits, _flat_low(setup))))
    return _longest_wide(samples, limits.ok_width, setup.step)


def _longest_wide(samples: List[Sample], width: float, step: float) -> float:
    """连续的、算数的、间隔不小于 `width` 的量测点最长连了多长（像素）。"""
    best = cur = 0
    prev = None
    for s in samples:
        if s.valid and s.width >= width and (prev is None or s.along - prev <= step * 1.5):
            cur += 1
        elif s.valid and s.width >= width:
            cur = 1
        else:
            cur = 0
        prev = s.along if (s.valid and s.width >= width) else None
        best = max(best, cur)
    return best * step


def _corner_width(samples: List[Sample], width: float, step: float) -> float:
    """这条边紧挨着角的那一段间隔有多宽（像素）；说不出来就是 0。

    从角往外一个一个量测点走：每个点都必须“从边上起就是深色、至少 `width` 宽”（算不算数都行：
    靠角的几个点常常顺着另一条边的间隔看过去，到不了膜的边）。走到第一次连续三个算数的点为止，
    取一路走过的点（算数的和不算数的）里最窄的：前面有虚的窄读数时，后面再宽也不能按宽的算。
    中途遇到一个不够宽的点（膜贴着边）、或者量测点断了，就是 0：远处的间隔不算紧挨着角。
    """
    prev: Optional[float] = None
    run = 0
    low = float("inf")
    for s in samples:
        if s.width < width or s.along - (ALONG_START - step if prev is None else prev) > step * 1.5:
            return 0.0
        prev = s.along
        low = min(low, s.width)
        run = run + 1 if s.valid else 0
        if run == 3:
            return float(low)
    return 0.0


def _exposed(samples: List[Sample], other: List[Sample], limits: Limits, step: float) -> float:
    """深色背景的工位：这条边上料层露出了多长（像素）。"""
    own = _longest_wide(samples, limits.ok_width, step)
    cover = _corner_width(other, limits.ok_width, step)
    if cover <= 0:
        return own
    n = 0
    prev = ALONG_START - step
    for s in samples:
        if s.width < limits.ok_width or s.along - prev > step * 1.5 or (not s.valid and s.along > cover + step):
            break
        prev = s.along
        n += 1
    return max(own, n * step)


def _clear_and_flat(samples: List[Sample], limits: Limits) -> bool:
    """角附近这一段是不是看得清、而且没有间隔。"""
    near = [s for s in samples if s.along <= limits.near]
    if not near:
        return False
    ok = [s for s in near if s.valid]
    if len(ok) < limits.min_valid * len(near):
        return False
    return all(s.width <= limits.ng_width for s in ok)


# ======== 判定 ======== #


@dataclass(frozen=True)
class Verdict:
    """判定结果。`left_len` / `top_len` 是两条边上够宽的间隔各连了多长（像素）。"""

    result: str
    reason: str
    corner: Optional[Tuple[float, float]] = None
    left_len: float = 0.0
    top_len: float = 0.0
    left: Optional[Line] = None
    top: Optional[Line] = None
    # 两条边都有间隔时才算：间隔里比夹具亮的像素比例，和左边的间隔在白色背景那一段上连了多长（像素）。
    lit: float = 0.0
    white_len: float = 0.0
    # 只在深色背景的工位算：间隔里有细纹的小格占的比例；“不暗、又没有细纹”的小格占的比例；
    # 下面两个只在间隔里没有细纹、要靠它们确认时才算：比最暗的小格明显亮一些的小格占的比例；
    # 紧挨着角的那一段看得见料片自己的边的比例（两条边里高的那个）。
    # 只拉开一条边放行的：fine、plain 是拉开的那一条里的，edge 是 `_one_side` 第 4 条的读数（跨过角上那一块看得见边的比例）。
    fine: float = 0.0
    plain: float = 0.0
    uneven: float = 0.0
    edge: float = 0.0
    # 有没有量测点用了模型的读数；模型传了却没用上时，为什么（没出问题就是空的）。
    model_used: bool = False
    model_note: str = ""
    # 这个 success 是不是“只拉开一条边”那条规则放行的。只给 `_combine` 用：这样的 success 不吸收别的位置的 fail。
    one_edge: bool = False
    paper: float = 0.0
    paper_band: Optional[Tuple[Tuple[Tuple[float, float, bool], ...], Tuple[Tuple[float, float, bool], ...], int]] = None
    # 第二把钥匙的读数（认成料层的格的比例，0 到 1）。只有 `paper_key` 算出了读数时才有，别的都是 None。
    paper_p: Optional[float] = None


def shifted(setup: Setup, dx: int, dy: int) -> Setup:
    """把和位置有关的五个范围一起平移 (dx, dy) 个像素（整图坐标，x 向右、y 向下）；返回的 Setup 不带 search_box。"""
    (ly0, ly1), (lx0, lx1), (tx0, tx1), (ty0, ty1) = setup.left_rows, setup.left_cols, setup.top_cols, setup.top_rows
    bx0, bx1, by0, by1 = setup.corner_box
    return replace(setup, left_rows=(ly0 + dy, ly1 + dy), left_cols=(lx0 + dx, lx1 + dx), top_cols=(tx0 + dx, tx1 + dx),
                   top_rows=(ty0 + dy, ty1 + dy), corner_box=(bx0 + dx, bx1 + dx, by0 + dy, by1 + dy), search_box=None)


def _offsets(lo: int, hi: int) -> List[int]:
    """从 lo 到 hi（lo <= 0 <= hi）每 SEARCH_STEP 一个平移量：一定有 0 和两头。"""
    return sorted(set(range(0, hi + 1, SEARCH_STEP)) | set(range(0, lo - 1, -SEARCH_STEP)) | {lo, hi})


def placements(setup: Setup) -> List[Tuple[int, int]]:
    """要试的平移量 (dx, dy)，离配置里写的位置近的在前；没写 search_box 就只有 (0, 0)。"""
    if setup.search_box is None:
        return [(0, 0)]
    bx0, bx1, by0, by1 = setup.corner_box
    sx0, sx1, sy0, sy1 = setup.search_box
    out = [(dx, dy) for dx in _offsets(sx0 - bx0, sx1 - bx1) for dy in _offsets(sy0 - by0, sy1 - by1)]
    return sorted(out, key=lambda d: (d[0] * d[0] + d[1] * d[1], d[1], d[0]))


def shift_limits(setup: Setup, w: int, h: int) -> Tuple[int, int, int, int]:
    """五个范围一起平移时，找边的窗口不出照片的平移量范围 (dx 最小, dx 最大, dy 最小, dy 最大)；和 `judge_places` 里查的是同一组条件。"""
    (ly0, ly1), (lx0, lx1), (tx0, tx1), (ty0, ty1) = setup.left_rows, setup.left_cols, setup.top_cols, setup.top_rows
    return (max(10 - lx0, -tx0), min(w - 11 - lx1, w - tx1), max(-ly0, 10 - ty0), min(h - ly1, h - 11 - ty1))


def _lattice(lo: int, hi: int, step: int) -> List[int]:
    """lo 到 hi 之间 step 的整数倍（平移量，和 `_offsets` 落在同一组格点上）。"""
    return list(range(-((-lo) // step) * step, hi + 1, step))


def _probe_places(setup: Setup, corner: Tuple[float, float], lim: Tuple[int, int, int, int]) -> List[Tuple[int, int]]:
    """把 corner_box 的正中对到 `corner` 上的那个平移量（最近的格点），和它四周 WIDE_PROBE 那几个；出了 `lim`（`shift_limits`）的不要。"""
    bx0, bx1, by0, by1 = setup.corner_box
    px = int(round((corner[0] - (bx0 + bx1) / 2) / SEARCH_STEP)) * SEARCH_STEP
    py = int(round((corner[1] - (by0 + by1) / 2) / SEARCH_STEP)) * SEARCH_STEP
    return [(px + ox, py + oy) for ox, oy in WIDE_PROBE if lim[0] <= px + ox <= lim[1] and lim[2] <= py + oy <= lim[3]]


def attached_before(before_img: Optional[np.ndarray], setup: Setup, limits: Limits, corner: Optional[Tuple[float, float]]) -> bool:
    """吸前图里 `corner` 这个地方，是不是一片膜贴着的料片的角：规则判 fail（两条边都看得清、膜的边和料片的边贴在一起），
    角和 `corner` 相差不超过 WIDE_SAME 个像素。只看 `corner` 周围 `_probe_places` 那几个位置。

    给在整张照片上另找到的 success 用（`lift_check.py`）：吸前图是这片料第一次吸之前拍的，膜贴着，同一个机位。
    真的料片：吸前图里同一个角判 fail。画面别处不动的东西（带细纹的方块、垫在下面的板）被判成 success 的：
    吸前图里它还是那个样子，不是 fail，这里返回 False。吸前图没有、读出来不是 8 位的图：False。
    """
    if before_img is None or corner is None or setup.backdrop != "dark":
        return False
    try:
        ready = _Ready(before_img)
    except GapError:
        return False
    h, w = ready.grey.shape
    for qx, qy in _probe_places(setup, corner, shift_limits(setup, w, h)):
        v, stage = _judge_at(before_img, shifted(setup, qx, qy), limits, None, ready)
        if (stage == 3 and v.result == "fail" and v.corner is not None
                and math.hypot(v.corner[0] - corner[0], v.corner[1] - corner[1]) <= WIDE_SAME):
            return True
    return False


def places_elsewhere(img: np.ndarray, setup: Setup, limits: Limits = Limits(), ready: Optional[_Ready] = None) -> List[Tuple[int, int]]:
    """在整张照片上另找料片的角，返回它周围要细判的平移量（给 `judge_places` 的 `places`）。"""
    validate_setup(setup)
    if setup.backdrop != "dark":
        return []
    ready = ready if ready is not None else _Ready(img)
    h, w = ready.grey.shape
    dx_lo, dx_hi, dy_lo, dy_hi = shift_limits(setup, w, h)
    if not _lattice(dx_lo, dx_hi, SEARCH_STEP) or not _lattice(dy_lo, dy_hi, SEARCH_STEP):
        # 窗口在这张照片里一个格点都挪不了
        return []
    bx0, bx1, by0, by1 = setup.corner_box
    corners: List[Tuple[float, float]] = []
    probed = {}
    for dx in sorted(set(_lattice(dx_lo, dx_hi, WIDE_STEP[0])) | {dx_lo, dx_hi}):
        for dy in sorted(set(_lattice(dy_lo, dy_hi, WIDE_STEP[1])) | {dy_lo, dy_hi}):
            at = shifted(setup, dx, dy)
            left = fit_left_edge(img, at, ready=ready)
            if left is None:
                continue
            top = fit_top_edge(img, at, ready=ready)
            if top is None:
                continue
            cx, cy = corner_of(left, top)
            if not (bx0 + dx - WIDE_NEAR <= cx <= bx1 + dx + WIDE_NEAR and by0 + dy - WIDE_NEAR <= cy <= by1 + dy + WIDE_NEAR
                    and 0 <= cx < w and 0 <= cy < h):
                continue
            for qx, qy in _probe_places(setup, (cx, cy), (dx_lo, dx_hi, dy_lo, dy_hi)):
                if (qx, qy) not in probed:
                    probed[(qx, qy)] = _judge_at(img, shifted(setup, qx, qy), limits, None, ready)
                v, stage = probed[(qx, qy)]
                if stage == 3 and v.result in ("success", "fail"):
                    corners.append(v.corner)
                    break
    out = set()
    for cx, cy in corners:
        # corner_box 平移 (dx, dy) 之后和 [cx - NEAR, cx + REACH + NEAR] x [cy - NEAR, cy + REACH + NEAR] 有重叠
        xs = _lattice(max(dx_lo, math.ceil(cx - WIDE_NEAR - bx1)), min(dx_hi, math.floor(cx + WIDE_REACH + WIDE_NEAR - bx0)), SEARCH_STEP)
        ys = _lattice(max(dy_lo, math.ceil(cy - WIDE_NEAR - by1)), min(dy_hi, math.floor(cy + WIDE_REACH + WIDE_NEAR - by0)), SEARCH_STEP)
        out.update((dx, dy) for dx in xs for dy in ys)
        if len(out) > WIDE_MAX_PLACES:
            return []
    if not corners:
        return []
    ax, ay = min(corners, key=lambda c: c[0] + c[1])
    ax, ay = ax - (bx0 + bx1) / 2, ay - (by0 + by1) / 2
    return sorted(out, key=lambda d: ((d[0] - ax) ** 2 + (d[1] - ay) ** 2, d[1], d[0]))


def judge(img: np.ndarray, setup: Setup = Setup(), limits: Limits = Limits(), model=None) -> Verdict:
    """一张吸后图 -> success / fail / unsure。"""
    return judge_places(img, setup, limits, model)[0]


def judge_places(
    img: np.ndarray, setup: Setup = Setup(), limits: Limits = Limits(), model=None,
    before: Optional[List[Tuple[Verdict, int]]] = None, places: Optional[List[Tuple[int, int]]] = None,
) -> Tuple[Verdict, List[Tuple[Verdict, int]]]:
    """和 `judge` 一样，另外把每个位置各自的结果也返回：(判定, [(这个位置的判定, 走到了哪一步), ...])，顺序同 `placements`。

    `places` 不传就是 `placements(setup)`。传了（`places_elsewhere` 给的那一串平移量）就只判这些位置、顺序照它，
    怎么判、怎么合都一样；`before` 要是同一串位置上的结果。

    `before` 是同一张图、同样的 setup 和 limits、不带模型时得到的那个列表。传了它，只在“规则判过了、但不是 success”的
    位置上带着模型重判，别的位置直接用规则的结果（那些位置上模型本来也不会被问到，所以结果和从头带着模型判一遍相同）。
    不带模型先判一次、带模型再判一次的调用方用它，免得把几百个位置从头再找一遍。
    """
    if not (0 < limits.ng_width < limits.ok_width):
        raise GapError("门限必须满足 0 < ng_width < ok_width")
    validate_setup(setup)
    ready = _Ready(img)
    h, w = ready.grey.shape
    if setup.search_box is not None:
        # *** 先看范围在不在照片里，再去列位置：多打了几个零的时候，位置能有几千万个 ***
        if setup.search_box[1] > w or setup.search_box[3] > h:
            raise GapError(f"setup.search_box 超出了照片（{w}x{h}）：{list(setup.search_box)}")
    given = places is not None
    places = list(places) if given else placements(setup)
    if given and not places:
        raise GapError("places 是空的：没有位置可判")
    if before is not None and len(before) != len(places):
        raise GapError(f"before 里有 {len(before)} 个位置的结果，现在的 setup 是 {len(places)} 个位置：不是同一个配置算出来的")
    if setup.search_box is None and not given:
        if before is not None and (model is None or before[0][1] < 3 or before[0][0].result == "success"):
            return before[0][0], list(before)
        one = _judge_at(img, setup, limits, model)
        return one[0], [one]
    for dx, dy in places:
        at = shifted(setup, dx, dy)
        # *** 窗口挪出了照片是配置的错：不能悄悄少找几个位置，那样角落在那里时永远是“找不到” ***
        if not (0 <= at.left_rows[0] and at.left_rows[1] <= h and 10 <= at.left_cols[0] and at.left_cols[1] <= w - 11
                and 0 <= at.top_cols[0] and at.top_cols[1] <= w and 10 <= at.top_rows[0] and at.top_rows[1] <= h - 11):
            raise GapError(f"{'places 里的位置' if given else 'setup.search_box'} 太大：平移 ({dx}, {dy}) 之后找边的窗口超出了照片（{w}x{h}）")
    if model is not None and before is None:
        # 先只用规则把每个位置判一遍。合起来已经是 success 就不问模型：和只判一个位置时一样，
        # 规则说了算的图，模型出什么问题、认出了什么都不该改它（包括报出来的角）。
        before = [_judge_at(img, shifted(setup, dx, dy), limits, None, ready) for dx, dy in places]
        rules = _combine(before, limits)
        if rules.result == "success":
            return rules, before
    # *** 规则那一遍里只拉开一条边的 success 该让开的（有位置判 fail）：模型把那个位置改掉了，***
    # *** 它们（没有被重新问过）也还是不参加合 ***
    held = _held_back(before) if model is not None and before is not None else ""
    found: List[Tuple[Verdict, int]] = []
    for i, (dx, dy) in enumerate(places):
        if before is not None and (model is None or before[i][1] < 3 or before[i][0].result == "success"):
            found.append(before[i])
        else:
            found.append(_judge_at(img, shifted(setup, dx, dy), limits, model, ready))
    return _combine(found, limits, held), found


def _film_corner_of(fail: Verdict, win: Verdict, limits: Limits) -> bool:
    """`fail` 找到的角，是不是 `win` 那片料片上膜退回去之后的那个角。

    膜被拉开之后，膜自己的两条边还是直的、还交成一个角，就在料片的角的右下方（隔着露出的料层）。
    窗口挪到正好把料片的边关在外面、把膜的边关在里面时，这个角会被当成“膜贴着的料片的角”判成 fail。
    按 `win` 找到的料片的两条边来量（不按照片的横竖：料片是斜的，只拉开一条边时膜的角会落在料片角的斜上方）：
      到左边那条线、到上边那条线的距离都在 -SEARCH_SAME 到 limits.film_reach 之间（在料片里面，或者就在边上）；
      至少有一个不小于 ok_width（真有间隔的那一侧，间隔至少这么宽；两个都很小就是同一个角上结论相反。
      ok_width 写得比 SEARCH_SAME 还小的工位，按 SEARCH_SAME 多一个像素算）；
      两条线各自和料片的那条边差不多平行（FILM_PARALLEL）。
    """
    if limits.film_reach <= 0 or fail.corner is None or None in (fail.left, fail.top, win.left, win.top):
        return False
    fx, fy = fail.corner
    d_left, d_top = fx - win.left.at(fy), fy - win.top.at(fx)

    def parallel(a: Line, b: Line) -> bool:
        return abs(math.degrees(math.atan(a.slope)) - math.degrees(math.atan(b.slope))) <= FILM_PARALLEL

    return (-SEARCH_SAME <= d_left <= limits.film_reach and -SEARCH_SAME <= d_top <= limits.film_reach
            and max(d_left, d_top) >= max(limits.ok_width, SEARCH_SAME + 1)
            and parallel(fail.left, win.left) and parallel(fail.top, win.top))


def _film_corner_on_paper(fail: Verdict, win: Verdict, limits: Limits) -> bool:
    """垫白纸那条路放行的 `win`（paper 大于 0）能不能吸收 `fail`：limits.paper_reach 写了（大于 0），而且 `fail` 的角在 `win` 的料片里面，
    到 `win` 的左边那条线、上边那条线的距离（和 `_film_corner_of` 一样，按料片的两条边量，不按照片的横竖）都不小于 paper_width、
    都不超过 paper_reach。"""
    if limits.paper_reach <= 0 or fail.corner is None or None in (win.left, win.top):
        return False
    fx, fy = fail.corner
    d_left, d_top = fx - win.left.at(fy), fy - win.top.at(fx)
    return min(d_left, d_top) >= limits.paper_width and max(d_left, d_top) <= limits.paper_reach


def _outermost(wins: List[Verdict]) -> Verdict:
    """最靠左上的那个 success（x + y 最小）；和它相差不到 SEARCH_SAME 个像素的算同一个角，取排在最前面（离配置里写的位置最近）的。"""
    far = min(wins, key=lambda v: v.corner[0] + v.corner[1]).corner
    return next(v for v in wins if abs(v.corner[0] - far[0]) < SEARCH_SAME and abs(v.corner[1] - far[1]) < SEARCH_SAME)


def _held_back(found: List[Tuple[Verdict, int]]) -> str:
    """只拉开一条边放行的 success 该不该让开。"""
    return "fail" if any(v.result == "fail" for v, _ in found) else ""


def _combine(found: List[Tuple[Verdict, int]], limits: Limits = Limits(), held: str = "") -> Verdict:
    """把各个位置的结果合成一个。"""
    wins = [v for v, _ in found if v.result == "success"]
    fails = [v for v, _ in found if v.result == "fail"]
    why = _held_back(found) or held
    ones = [v for v in wins if v.one_edge] if why else []
    if ones:
        wins = [v for v in wins if not v.one_edge]
    if wins:
        out = _outermost(wins)
        absorbed = _film_corner_on_paper if out.paper > 0 else _film_corner_of
        if not all(absorbed(f, out, limits) for f in fails):
            out = Verdict("unsure", "画面里不同的位置结论不一样：一处两条边都露出了料层，另一处膜的边和料片的边贴在一起",
                          out.corner, out.left_len, out.top_len, out.left, out.top,
                          model_used=any(v.model_used for v in wins + fails))
    elif ones:
        out = _outermost(ones)
        out = Verdict("unsure", "画面里不同的位置结论不一样：一处只有一条边露出了料层，另一处膜的边和料片的边贴在一起",
                      out.corner, out.left_len, out.top_len, out.left, out.top,
                      # 规则那一遍里该让开、模型把那个位置改掉了的时候：改它的那个位置也要算进来
                      model_used=any(v.model_used for v in ones + fails) or (bool(held) and any(v.model_used for v, _ in found)))
    elif fails:
        out = fails[0]
    else:
        # 都拿不准：取走得最远的；一样远的取两条边露出得多的；再一样就取排在最前面的（max 取第一个；写了 search_box 时是离配置里
        # 写的位置最近的，位置是 `places_elsewhere` 给的时是离找到的角最近的）。
        out, stage = max(found, key=lambda f: (f[1], min(f[0].left_len, f[0].top_len), f[0].left_len + f[0].top_len))
        if stage < 3:
            out = replace(out, reason=out.reason + f"（在 search_box 的范围里试了 {len(found)} 个位置）")
    # 模型在哪个位置上出了问题都要让调用方知道，不管最后采用的是哪个位置的结果。
    note = next((v.model_note for v, _ in found if v.model_note), "")
    return replace(out, model_note=note) if note and not out.model_note else out


def _opened_patch(g: np.ndarray, verdict: Verdict, limits: Limits, extra: int = 0) -> Optional[np.ndarray]:
    """只拉开一条边的 success：紧挨着角、拉开的那一块（沿上边 top_len、沿左边 left_len 的长方形），四周各缩
    ONE_REF_MARGIN 个像素，按料片的两条边摆正了取出来（浮点灰度）。太小就返回 None。

    两个长度里短的那个就是拉开的宽度；它读成 0 的时候（那一侧的量测点不算数）按 one_width 算。长的那个最多取 200 个像素。
    """
    cx, cy = verdict.corner
    along_top, along_left = verdict.top_len, verdict.left_len
    if not (math.isfinite(along_top) and math.isfinite(along_left)):
        return None
    if along_top >= along_left:
        along_top, along_left = min(along_top, 200.0), min(max(along_left, limits.one_width), 200.0)
    else:
        along_top, along_left = min(max(along_top, limits.one_width), 200.0), min(along_left, 200.0)
    m = ONE_REF_MARGIN
    if along_top - 2 * m < 16 or along_left - 2 * m < 16:
        return None
    uu, vv = np.meshgrid(np.arange(m, along_top - m, dtype=np.float32), np.arange(m, along_left - m, dtype=np.float32))
    # 沿上边走 u、沿左边走 v：左边是 x = slope * y + offset，上边是 y = slope * x + offset（整图坐标）
    xs = (cx + uu + verdict.left.slope * vv).astype(np.float32)
    ys = (cy + verdict.top.slope * uu + vv).astype(np.float32)
    h, w = g.shape[:2]
    if xs.min() < 0 or ys.min() < 0 or xs.max() > w - 1 or ys.max() > h - 1:
        return None
    return cv2.remap(g, xs, ys, cv2.INTER_LINEAR)


def _level_and_fine(patch: np.ndarray) -> Tuple[float, float]:
    """一小块的 (平均灰度, 细纹的强弱：和自己模糊之后相差多少的平均值)。"""
    return float(patch.mean()), float(np.abs(patch - cv2.GaussianBlur(patch, (0, 0), 2.0)).mean())


def same_as_before(before_img: Optional[np.ndarray], img: np.ndarray, verdict: Verdict, limits: Limits = Limits()) -> Optional[bool]:
    """只拉开一条边判出来的 success：拉开的那一块，吸前图里是不是就已经是这个样子。True 是，False 不是，None 是没法比。

    真拉开的那一块，吸前是膜（亮、平），吸后是料层（暗、有细纹）。料片外面带细纹的东西（被当成了拉开的料层）吸前吸后是同一个样子。
    没法比：不是只拉开一条边的 success、吸前图没有、尺寸不一样、那一块太小或者出了画面。
    *** 两张图不是同一个机位时比出来的没有意义（那一块在吸前图里落在别的东西上，多半是 False）：这一步就不起作用 ***
    比的是摆正之后那一块的平均灰度和细纹的强弱（不逐个像素比：料片在两张图之间差几个像素、相机抖一点都不影响）。
    """
    if verdict.result != "success" or not verdict.one_edge or before_img is None or verdict.corner is None:
        return None
    if before_img.shape[:2] != img.shape[:2] or verdict.left is None or verdict.top is None:
        return None
    try:
        now = _opened_patch(cv2.medianBlur(_grey(img), 3).astype(np.float32), verdict, limits)
        then = _opened_patch(cv2.medianBlur(_grey(before_img), 3).astype(np.float32), verdict, limits)
    except (GapError, cv2.error):
        # 吸前图不是 8 位的灰度图或彩色图：没法比
        return None
    if now is None or then is None:
        return None
    (level, fine), (level0, fine0) = _level_and_fine(now), _level_and_fine(then)
    same_level = abs(level - level0) <= ONE_REF_LEVEL * max(level, level0, 16.0)
    return bool(same_level and fine0 >= ONE_REF_FINE * fine)


def recheck_with_before(before_img: Optional[np.ndarray], img: np.ndarray, verdict: Verdict, limits: Limits = Limits()) -> Verdict:
    """只拉开一条边判出来的 success，和吸前图对一下（`same_as_before`）：吸之前那一块就是这个样子，就不是这一次拉开的，改成 unsure。

    *** 只会把 success 改成 unsure，别的判定、两条边都露出的 success 原样返回；没法比的时候也原样返回 ***
    （`lift_check.py` 更严：没法比的时候它不给 OK；只有配置写了 limits.one_alone、调用方又没有给吸前图时它才不比就给。）
    """
    if not same_as_before(before_img, img, verdict, limits):
        return verdict
    return Verdict("unsure", "一条边像是露出了料层，但吸之前那里就是这个样子：不是这一次拉开的（可能是料片外面的东西）",
                   verdict.corner, verdict.left_len, verdict.top_len, verdict.left, verdict.top,
                   model_used=verdict.model_used, model_note=verdict.model_note)


def _judge_at(img: np.ndarray, setup: Setup, limits: Limits, model, ready: Optional[_Ready] = None) -> Tuple[Verdict, int]:
    """在 setup 写的这一个位置判。返回 (判定, 走到了哪一步)：0 没找到左边缘，1 没找到上边缘，2 角不在范围里，3 判过了。

    `ready` 是这张照片的 `_Ready`，在一个范围里挪着找时传；不传结果一样，只是每次都从头算。
    """
    left = fit_left_edge(img, setup, ready=ready)
    if left is None:
        return Verdict("unsure", "找不到料片的左边缘（可能被挡住了）"), 0
    top = fit_top_edge(img, setup, ready=ready)
    if top is None:
        return Verdict("unsure", "找不到料片的上边缘", left=left), 1
    cx, cy = corner_of(left, top)
    bx0, bx1, by0, by1 = setup.corner_box
    if not (bx0 <= cx <= bx1 and by0 <= cy <= by1):
        return Verdict("unsure", "算出来的角不在料片应该在的范围里", (cx, cy), left=left, top=top), 2
    grey = _grey(img)
    g = ready.median if ready is not None else cv2.medianBlur(grey, 3).astype(np.float32)
    left_s, top_s = _profiles(g, left, top, setup, limits)
    verdict = _decide(g, left, top, left_s, top_s, setup, limits)
    if model is None or verdict.result == "success":
        return verdict, 3
    try:
        left_m, top_m, used = _model_samples(g, grey, left, top, left_s, top_s, setup, limits, model)
        with_model = _decide(g, left, top, left_m, top_m, setup, limits)
    except Exception as err:  # *** 模型出什么问题都不能影响判定：退回只用规则的结果 ***
        return replace(verdict, model_note=f"模型没有用上（{type(err).__name__}：{str(err)[:120]}）"), 3
    if used == 0:
        return verdict, 3
    return replace(with_model, model_used=True, reason=with_model.reason + "；其中一部分间隔是模型认出来的料层"), 3


def _decide(
    g: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], setup: Setup, limits: Limits
) -> Verdict:
    """量测点 -> 判定。只用规则和只用规则加模型补量，走的都是这一个函数。

    深色背景的工位写了 limits.one_width 时，本来要判 unsure 的再看一次是不是只拉开了一条边（`_one_edge`）；
    已经是 success 或者 fail 的不碰。这样放行的 success 带 `one_edge=True`：写了 search_box 时，
    只在没有一个位置判 fail 的画面上才会因为这条规则判 success（见 `_combine`）。
    """
    verdict = _decide_both(g, left, top, left_s, top_s, setup, limits)
    if verdict.result == "success" and verdict.paper > 0:
        return replace(verdict, paper_band=(_band_of(left_s), _band_of(top_s), int(setup.step)))
    if verdict.result != "unsure" or setup.backdrop != "dark" or limits.one_width <= 0:
        return verdict
    one = _one_edge(g, left, top, left_s, top_s, setup, limits)
    if one is None:
        return verdict
    return Verdict("success", "一条边露出了料层，另一条边贴着（间隔里有料层的细纹）", verdict.corner,
                   verdict.left_len, verdict.top_len, left, top, fine=one[1], plain=one[2], edge=one[3], one_edge=True)


def _one_edge(
    g: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], setup: Setup, limits: Limits
) -> Optional[Tuple[float, float, float, float]]:
    """深色背景的工位：是不是只拉开了一条边。是的话返回 (拉开的宽度, 有细纹的小格比例, 均匀的灰的比例, 跨过角上那一块看得见边的比例)，不是返回 None。

    两条边轮流当“拉开的那条”，每条边按 `_one_side` 的五条判；两条边都满足时取拉开的宽度（wide）大的那条。
    """
    best = None
    for is_left, own, other in ((True, left_s, top_s), (False, top_s, left_s)):
        stop, r = _one_side(g, left, top, own, other, is_left, setup, limits)
        if stop is None and (best is None or r["wide"] > best[0]):
            best = (r["wide"], r["fine"], r["plain"], r["cross"])
    return best


def _one_side(
    g: np.ndarray, left: Line, top: Line, own: List[Sample], other: List[Sample], is_left: bool, setup: Setup, limits: Limits
) -> Tuple[Optional[str], dict]:
    """深色背景的工位：`own` 这条边（`is_left` 为真是左边）是不是拉开了、`other` 那条边是不是贴着。"""
    r: dict = {}
    need = max(int(round(limits.min_len / setup.step)), 1)
    r["wide"] = _open_run(own, setup.step, need)
    if r["wide"] < limits.one_width:
        return "1a", r
    r["wmax"] = max(s.width for s in own if s.valid and s.width < RUN_MAX)
    if not _other_attached(other, r["wmax"], limits):
        return "2", r
    found = _gap_cells(g, left, top, own if is_left else [], [] if is_left else own, setup, limits)
    if found is None:
        return "3", r
    is_fine, is_dark, _ = _cell_kinds(found[0], found[1], limits.lit_level)
    r["fine"], r["plain"] = float(is_fine.mean()), float((~is_fine & ~is_dark).mean())
    if r["fine"] < limits.fine_frac:
        return "3", r
    r["wide0"] = _corner_open(own, setup.step, limits.one_width)
    if r["wide0"] < limits.one_width:
        return "1b", r
    # 拉开的是左边，就沿上边那条线从角往右看；拉开的是上边，就沿左边那条线从角往下看。
    cx, cy = corner_of(left, top)
    line, upright, start = (top, False, cx + 2) if is_left else (left, True, cy + 2)
    r["cross"] = float(_edge_seen(g, line, start, r["wide0"] - 4, upright))
    if r["cross"] < ONE_CROSS:
        return "4", r
    r["beyond"] = _fine_beyond(g, line, start, r["wide0"] - 4, upright, limits.lit_level)
    if r["beyond"] is None or r["beyond"] >= ONE_BEYOND * r["fine"]:
        return "5", r
    return None, r


def _open_run(samples: List[Sample], step: float, count: int, first_max: Optional[float] = None) -> float:
    """连着的 `count` 个量测点组成的窗口里，每个窗口取最窄的那个点，返回其中最宽的（像素）；一个窗口都没有返回 0。"""
    w = [s.width if (s.valid and s.width < RUN_MAX) else 0.0 for s in samples]
    best = 0.0
    for i in range(len(samples) - count + 1):
        run = samples[i:i + count]
        if first_max is not None and run[0].along > first_max:
            continue
        if any(b.along - a.along > 1.5 * step for a, b in zip(run, run[1:])):
            continue
        best = max(best, min(w[i:i + count]))
    return best


def _corner_open(samples: List[Sample], step: float, one_width: float) -> float:
    """角上那一块拉开了多宽（像素）：从离角 ALONG_START + 2 × step 以内开始、连着 ceil(one_width / step) 个点的 `_open_run`。

    点数取 ceil（向上取整）：角上至少要有 one_width 见方的一块是拉开的。
    """
    k = max(int(math.ceil(one_width / step)), 1)
    return _open_run(samples, step, k, ALONG_START + 2 * step)


def _other_attached(other: List[Sample], wmax: float, limits: Limits) -> bool:
    """只拉开一条边时，那条边是不是贴着：离角 wmax + 8 到 wmax + 8 + near 个像素的量测点里，

    算数的至少 5 个、至少占 min_valid，而且每个算数的都不超过 ng_width。`wmax` 是拉开的那条边上算数的点里最宽的（像素）：
    离角比它近的那一段落在拉开的那一条里面，看不到膜；多让 8 个像素是直线和膜边的误差。
    """
    far = [s for s in other if wmax + 8 < s.along <= wmax + 8 + limits.near]
    ok = [s for s in far if s.valid]
    return len(ok) >= 5 and len(ok) >= limits.min_valid * len(far) and all(s.width <= limits.ng_width for s in ok)


def _fine_beyond(g: np.ndarray, line: Line, start: float, length: float, upright: bool, lit_level: float) -> Optional[float]:
    """沿直线从 `start` 起 `length` 个像素这一段，直线外侧 9 到 24 个像素那一条里，有细纹的小格占多大比例；取不到返回 None。

    *** “外侧”是坐标小的那一边：判的是料片的左上角，上边缘的外侧是上方，左边缘的外侧是左方 ***
    小格和 `_gap_cells` 一样大（FINE_CELL 见方），沿直线每 4 个像素一格、垂直方向两排，只取整格都落在这一段里的；
    “有细纹”的判法同 `_cell_kinds`。头 8 个像素让开料片的边和它的虚边（直线常在料片的边里面三四个像素处）。
    `upright`、`start` 的意思同 `_edge_seen`。小格不到 FINE_CELLS_MIN 个、或者那一条（连同算中值要多留的 FINE_MEDIAN 个像素）
    有一部分在照片外面，返回 None。
    """
    if upright:
        g = np.ascontiguousarray(g.T)
    h, w = g.shape
    n, m = FINE_CELL, FINE_MEDIAN
    t0, t1 = max(int(round(start)), 0), min(int(round(start + length)), w)
    px: List[int] = []
    py: List[int] = []
    for x in range(t0, t1 - n + 1, 4):
        r = int(round(line.at(x + n / 2)))
        for k in range(2):
            px.append(x)
            py.append(r - 8 - n * (k + 1))
    if len(px) < FINE_CELLS_MIN:
        return None
    ax, ay = np.array(px), np.array(py)
    x0, y0, x1, y1 = int(ax.min()) - m, int(ay.min()) - m, int(ax.max()) + n + m, int(ay.max()) + n + m
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    region = g[y0:y1, x0:x1]
    # 和 `_gap_cells` 一样：大窗口的中值只有 8 位图才能算。
    smooth = cv2.medianBlur(np.clip(np.rint(region), 0, 255).astype(np.uint8), m).astype(np.float32)
    k = np.arange(n)
    iy = (ay - y0)[:, None, None] + k[None, :, None]
    ix = (ax - x0)[:, None, None] + k[None, None, :]
    cells = region[iy, ix].reshape(len(px), n * n)
    return float(_cell_kinds(cells, cells - smooth[iy, ix].reshape(len(px), n * n), lit_level)[0].mean())


def _decide_both(
    g: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], setup: Setup, limits: Limits
) -> Verdict:
    cx, cy = corner_of(left, top)
    if setup.backdrop == "dark":
        ll = _exposed(left_s, top_s, limits, setup.step)
        tl = _exposed(top_s, left_s, limits, setup.step)
    else:
        ll = _longest_wide(left_s, limits.ok_width, setup.step)
        tl = _longest_wide(top_s, limits.ok_width, setup.step)
    base = dict(corner=(cx, cy), left_len=ll, top_len=tl, left=left, top=top)
    # *** 两条边都要有：膜从角上被拉开时，两条边在角附近一定同时露出来。***
    # 只有一条边有间隔，更可能是料片被带歪了、直线延长得不准，或者把夹具当成了料层。
    if ll >= limits.min_len and tl >= limits.min_len:
        # *** 还要确认间隔里是料层：料片后面的夹具和背光的料层一样黑。***
        if setup.backdrop == "dark":
            return _confirm_dark(g, left, top, left_s, top_s, setup, limits, base)
        lit = _lit_fraction(g, left, top, left_s, top_s, setup, limits)
        white = _white_backed_gap(g, left, setup, limits)
        base.update(lit=lit, white_len=white)
        if lit >= limits.lit_frac:
            return Verdict("success", "两条边在角附近都露出了料层（间隔里有料层的反光）", **base)
        if white >= limits.white_len:
            return Verdict("success", "两条边在角附近都露出了料层（左边一直露到白色背景那一段）", **base)
        return Verdict("unsure", "两条边都有深色的间隔，但间隔里是纯黑的、也没有延伸到白色背景那一段："
                                 "不能确认是料层，也可能是料片移位后露出的背景", **base)
    if _clear_and_flat(left_s, limits) and _clear_and_flat(top_s, limits):
        return Verdict("fail", "两条边都看得清，膜的边和料片的边贴在一起", **base)
    if ll >= limits.min_len or tl >= limits.min_len:
        return Verdict("unsure", "只有一条边露出了料层", **base)
    return Verdict("unsure", "角附近看不清，或者间隔介于两个门限之间", **base)


def _confirm_dark(
    g: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], setup: Setup, limits: Limits, base: dict
) -> Verdict:
    """深色背景的工位：两条边都露出够长之后，确认间隔里是料层。"""
    found = _gap_cells(g, left, top, left_s, top_s, setup, limits)
    if found is None:
        return Verdict("unsure", "两条边都有深色的间隔，但间隔太窄，没法看里面是不是料层", **base)
    cells, rest, deep = found
    is_fine, is_dark, level = _cell_kinds(cells, rest, limits.lit_level)
    fine = float(is_fine.mean())
    base.update(lit=float((cells >= limits.lit_level).mean()), fine=fine, plain=float((~is_fine & ~is_dark).mean()))
    if fine >= limits.fine_frac:
        return Verdict("success", "两条边在角附近都露出了料层（间隔里有料层的细纹）", **base)
    if limits.paper_level > 0:
        stop, r = _paper_backed(g, left, top, left_s, top_s, setup, limits, base, is_dark)
        if stop is None:
            why = ("料片外面是白纸：间隔是暗的；画面沿一个方向拖影，料片的边和膜的边一样虚" if r["smear"]
                   else "料片外面是白纸：间隔是暗的，料片自己的边和膜的边都清楚")
            return Verdict("success", f"两条边在角附近都露出了料层（{why}）", **base, paper=r["paper"], edge=r["edge"])
    if base["plain"] > limits.grey_frac:
        return Verdict("unsure", "两条边都有深色的间隔，间隔里不是纯黑的，但看不出料层那样的细纹："
                                 "可能是料片后面的东西、偏暗的膜或者别的东西", **base)
    inner = level[is_dark & deep]
    if inner.size < FINE_CELLS_MIN:
        # 深处的小格要间隔有 FINE_CELL + 2 × UNEVEN_TRIM = 36 个像素宽才放得下：没有细纹的暗间隔窄于这个数就看不了。
        return Verdict("unsure", "两条边都有深色的间隔，间隔里是暗的、没有细纹，间隔又太窄，看不出里面深浅是不是不匀："
                                 "不能确认是料层", **base)
    base.update(uneven=float((inner >= np.percentile(inner, 5) + UNEVEN_STEP).mean()))
    if base["uneven"] < limits.uneven:
        return Verdict("unsure", "两条边都有深色的间隔，间隔里是一片均匀的暗色（纯黑或者深灰）、没有细纹："
                                 "不能确认是料层，也可能是料片后面的背景或者盖在上面的东西", **base)
    cx, cy = corner_of(left, top)
    # 只看紧挨着角的那一段（算作露出的长度以内，最多 EDGE_SPAN 个像素）：角缩进去的话，没有料片的就是这一段。
    # 不看更远的地方：没照亮的料层在黑背景前面只差几个灰度，远处看不见边是常事，不说明什么。
    base.update(edge=max(
        _edge_seen(g, left, cy + ALONG_START, min(base["left_len"], EDGE_SPAN), True),
        _edge_seen(g, top, cx + ALONG_START, min(base["top_len"], EDGE_SPAN), False),
    ))
    if base["edge"] < limits.edge_frac:
        return Verdict("unsure", "两条边都有深色的间隔，间隔里是暗的、没有细纹，沿着这两条线又看不见料片自己那条清楚的边："
                                 "不能确认是料层，也可能是料片的角缩进去之后露出的黑背景，或者料片外面一个虚的东西", **base)
    if _film_edge_clear(g, left, top, left_s, top_s, limits) < FILM_CLEAR:
        return Verdict("unsure", "两条边都有深色的间隔，间隔里是暗的、没有细纹，间隔里侧那条膜的边又是虚的："
                                 "不能确认是料层，也可能是压在膜上的阴影", **base)
    return Verdict("success", "两条边在角附近都露出了料层（料层没有被照亮：间隔里是暗的、深浅不匀，料片自己的边看得见）", **base)


def _paper_backed(
    g: np.ndarray, left: Line, top: Line, left_s: List[Sample], top_s: List[Sample], setup: Setup, limits: Limits,
    base: dict, is_dark: np.ndarray,
) -> Tuple[Optional[str], dict]:
    """深色背景的工位、写了 limits.paper_level：间隔里没有细纹时，凭“料片外面是白纸”确认间隔里是料层。"""
    r = dict(black=float(is_dark.mean()), paper=-1.0, tail=float(EDGE_REACH), edge=0.0, smear=0)
    if r["black"] > PAPER_BLACK:
        return "1", r
    wide = replace(limits, ok_width=max(limits.paper_width, limits.ok_width))
    if min(_exposed(left_s, top_s, wide, setup.step), _exposed(top_s, left_s, wide, setup.step)) < limits.min_len:
        return "2", r
    cx, cy = corner_of(left, top)
    # 和没照亮的料层那一路一样，只看紧挨着角的那一段（算作露出的长度以内，最多 EDGE_SPAN 个像素）。
    left_span, top_span = min(base["left_len"], EDGE_SPAN), min(base["top_len"], EDGE_SPAN)
    r["paper"] = min(_paper_side(g, left, cy + ALONG_START, left_span, True),
                     _paper_side(g, top, cx + ALONG_START, top_span, False))
    if r["paper"] < limits.paper_level:
        return "3", r
    sides = ((left, cy, left_span, True, left_s), (top, cx, top_span, False, top_s))
    tails = [_edge_tail(g, line, origin + ALONG_START, span, upright) for line, origin, span, upright, _ in sides]
    r["tail"] = max(tails)
    if r["tail"] > (PAPER_SMEAR_MAX if limits.paper_smear else PAPER_TAIL):
        return "4", r
    smear = [t > PAPER_TAIL for t in tails]
    r["smear"] = sum(smear)
    if all(smear):
        return "4", r
    for (line, origin, span, upright, samples), t, smeared in zip(sides, tails, smear):
        if smeared:
            film = _film_tail(g, line, samples, origin, upright, span, limits)
            # *** 膜的边自己也要虚（不小于 PAPER_TAIL）：影子的里面那条（贴着膜的料片的边）是锐的 ***
            if film < PAPER_TAIL or abs(film - t) > PAPER_SMEAR_SAME:
                return "4", r
            # 料片的边要是一条直坡、不陡：虚的影子外缘（再拖影也一样）是钟形的坡
            sheet_front, sheet_steep = _edge_ramp(g, line, origin + ALONG_START, span, upright)
            if sheet_front < PAPER_SMEAR_RAMP or sheet_steep > PAPER_SMEAR_STEEP:
                return "4", r
            # 同一侧膜的边各点一样虚、是一段连续的坡、而且真的虚：`_film_tail` 只读落差的一半到一成走了几个像素，
            # 两级台阶、斜着跨过另一条边界的剖面也读得出差不多的数
            spread, front, steep = _film_ramp(g, line, samples, origin, upright, span, limits)
            if (spread > PAPER_SMEAR_EVEN or not PAPER_SMEAR_FRONT[0] <= front <= PAPER_SMEAR_FRONT[1]
                    or steep > PAPER_SMEAR_STEEP):
                return "4", r
    # 清楚的边（没有拖影时两条，有拖影时另一条）再看 `_edge_seen`
    r["edge"] = min(_edge_seen(g, line, origin + ALONG_START, span, upright)
                    for (line, origin, span, upright, _), smeared in zip(sides, smear) if not smeared)
    if r["edge"] < PAPER_EDGE:
        return "4", r
    # 第 5 条：两条边都清楚时和原来一样，两条边的量测点一起算；有拖影的边时，拖影的那一侧上面已经比过了，
    # 另一条清楚的边只用它自己的量测点算，门限是 PAPER_SMEAR_FILM（只看一条边时左边常常不到 FILM_CLEAR）。
    if not any(smear):
        if _film_edge_clear(g, left, top, left_s, top_s, limits) < FILM_CLEAR:
            return "5", r
    elif smear[1] and _film_edge_clear(g, left, top, left_s, [], limits) < PAPER_SMEAR_FILM:
        return "5", r
    elif smear[0] and _film_edge_clear(g, left, top, [], top_s, limits) < PAPER_SMEAR_FILM:
        return "5", r
    return None, r


# ======== 垫白纸那条路的第二把钥匙 ======== #


def _band_of(samples: List[Sample]) -> Tuple[Tuple[float, float, bool], ...]:
    """量测点存成 (along, width, valid) 的元组：Verdict 是不可变的，里面不放列表。"""
    return tuple((float(s.along), float(s.width), bool(s.valid)) for s in samples)


def _printable(text) -> str:
    """原因里写的东西只留一行能显示的字符（路径里万一有换行，换成 ?，免得一条原因断成几行），最长 300 个字。"""
    return "".join(ch if ch.isprintable() else "?" for ch in str(text))[:300]


class PaperModel(FilmModel):
    """垫白纸那条路的第二把钥匙用的小网络（ONNX，scripts/train/paper_patches.py export 导出），用 opencv 读。

    约定和 FilmModel 一样：输入 [1, 1, 高, 宽]（灰度 ÷ 255），输出 [1, 5, 高/4, 宽/4]，五类是 PAPER_KEY_CLASSES。
    读不了、不是这种网络、算出来不是数（包括被 opencv 截成 FLT_MAX 的无穷大）都抛 GapError。
    *** 读文件、算分数和 FilmModel 共用；用不了时怎么办不共用：FilmModel 用不了就退回只用规则（少认出料层，只会少放 OK），***
    *** 这把钥匙用不了就把白纸那条路的 success 改成 unsure（`paper_unusable`），绝不退回成规则的 OK。                    ***
    """

    def scores(self, grey: np.ndarray) -> np.ndarray:
        """一块 8 位灰度图 -> 五类的分数（float32，[5, 高/4, 宽/4]，向上取整）。"""
        out = super().scores(grey)
        # *** opencv 把 +无穷大截成 FLT_MAX：只看 isfinite 会把这样的网络当成能用的 ***
        if out.size and float(np.abs(out).max()) > PAPER_KEY_HUGE:
            raise GapError(f"模型算出来的数太大了（绝对值超过 {PAPER_KEY_HUGE:g}），当作算不出来")
        return out


def load_paper_model(path, sha256: str) -> PaperModel:
    """读模型文件、核对 sha256（64 位十六进制，大小写都行），再交给 opencv。哪一步不行都抛 GapError（原因里有文件的路径）。"""
    import hashlib

    shown = _printable(path)
    try:
        # Python 自己打开文件：路径里有中文时 opencv 在 Windows 上打不开，这里读成字节再交给它。
        with open(str(path), "rb") as fh:
            data = fh.read()
    except Exception as err:  # 不存在、是个文件夹、没有权限、名字不合法，都在这里
        raise GapError(f"模型文件 {shown} 读不了（{type(err).__name__}）") from err
    found = hashlib.sha256(data).hexdigest()
    want = str(sha256).strip().lower()
    if found != want:
        # *** 文件被换过（旧的、别的工位的、film.onnx），或者配置是给别的模型写的：不能用一个没核对过的模型 ***
        raise GapError(f"模型文件 {shown} 的 sha256 是 {found[:12]}…，和配置里写的 {want[:12]}… 不一样")
    try:
        return PaperModel(data)
    except GapError as err:
        raise GapError(f"模型文件 {shown} 不能用：{err}") from err


def _key_block(x0: int, x1: int, y0: int, y1: int, h: int, w: int) -> Tuple[int, int, int, int]:
    """送进网络的那一块 (x0, x1, y0, y1)，整图坐标，像素，x1、y1 不含；照片是 h × w。

    范围 [x0, x1) × [y0, y1) 四周各多 PAPER_KEY_MARGIN 个像素；左上角往外取成 MODEL_CELL 的整数倍（格的中心才和整张照片上的对齐）；
    宽和高往外补成 MODEL_CELL 的整数倍，补出了照片就截到照片的边（这时最后一格不满 4 个像素，网络照样给一格，和整张照片上算一样）。
    """
    s = MODEL_CELL

    def side(lo: int, hi: int, size: int) -> Tuple[int, int]:
        b0 = max(0, (lo - PAPER_KEY_MARGIN) // s * s)
        return b0, min(size, b0 + -(-(hi + PAPER_KEY_MARGIN - b0) // s) * s)

    bx0, bx1 = side(x0, x1, w)
    by0, by1 = side(y0, y1, h)
    return bx0, bx1, by0, by1


def paper_band_mask(shape: Tuple[int, int], verdict: Verdict, limits: Limits) -> Tuple[np.ndarray, np.ndarray]:
    """第二把钥匙看的那条带：返回 (没收过的带, 收过的带)，都是和照片一样大的 0 / 1 图（uint8）。

    带 = `_gap_mask` 按 verdict 的两条边和 verdict.paper_band 里的两串量测点画（limits.ok_width ≤ 宽 < PAPER_KEY_RUN_MAX，
    *** 不是规则的 RUN_MAX ***）；收 = 13×13 的方块腐蚀（四周各收 PAPER_KEY_TRIM 个像素，照片外面当 0）；
    收完一个像素不剩就用没收过的带（量门限的时候也是这样）。
    没有带的数据、照规则的 RUN_MAX 画带也是空的抛 GapError；只是宽的点都在 PAPER_KEY_RUN_MAX 以上（拉得很宽）时返回两张全 0 的图，
    由 `paper_key` 按“带太小”（0 格）处理。
    """
    band = verdict.paper_band
    if band is None or verdict.left is None or verdict.top is None:
        # *** 白纸那条路的 success 却没有带的数据：有哪一处把 Verdict 重新造了一个。不能当作“看过了” ***
        raise GapError("这个结论没有带着画带用的量测点，钥匙没法看")
    left_raw, top_raw, step = band
    left_s = [Sample(float(a), float(wd), bool(ok), 0.0) for a, wd, ok in left_raw]
    top_s = [Sample(float(a), float(wd), bool(ok), 0.0) for a, wd, ok in top_raw]
    # `_gap_mask` 只用 setup.step：用判这个 success 时那个位置的 step
    at = Setup(step=int(step))
    mask = _gap_mask(shape, verdict.left, verdict.top, left_s, top_s, at, limits, PAPER_KEY_RUN_MAX)
    if not mask.any():
        if not _gap_mask(shape, verdict.left, verdict.top, left_s, top_s, at, limits).any():
            raise GapError("带是空的（没有一个够宽、算数的量测点落在照片里），钥匙没法看")
        # 带都比 PAPER_KEY_RUN_MAX 宽：钥匙一格都数不到，交给 `paper_key` 按带太小处理（不是用不了）
        return mask, mask
    k = 2 * PAPER_KEY_TRIM + 1
    core = cv2.erode(mask, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask, (core if core.any() else mask)


def paper_layer(scores: np.ndarray) -> np.ndarray:
    """五类的分数 [5, 行, 列] -> 每一格算不算料层（真假图）：layer 的分数严格大于另外四类里最大的那个，平手不算。"""
    others = [c for c in range(len(PAPER_KEY_CLASSES)) if c != PAPER_KEY_LAYER]
    return scores[PAPER_KEY_LAYER] > scores[others].max(axis=0)


def paper_cells(img: np.ndarray, verdict: Verdict, limits: Limits, model) -> Tuple[int, int]:
    """第二把钥匙在 verdict 那条带上的读数：(认成料层的格数, 数了的格数)。

    只数中心落在收过的带里的格（`paper_band_mask`；格的中心见 PAPER_KEY_CLASSES 上面的说明）。
    一格算料层：layer 的分数严格大于另外四类里最大的那个（*** 平手不算料层 ***；几个网络取平均时分数是概率，也一样比）。
    model 要有 `scores(8 位灰度的一块) -> [5, 高/4, 宽/4]`（`PaperModel`）。
    没有带的数据、带是空的、分数的形状不对、有 NaN / 无穷大 / 大得不像话的数，都抛 GapError。
    """
    grey = _grey(img)
    h, w = grey.shape
    _, core = paper_band_mask((h, w), verdict, limits)
    if not core.any():
        # 带都比 PAPER_KEY_RUN_MAX 宽（见 `paper_band_mask`）：0 格，不问模型
        return 0, 0
    ys, xs = np.nonzero(core)
    bx0, bx1, by0, by1 = _key_block(int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1, h, w)
    s = MODEL_CELL
    sc = np.asarray(model.scores(np.ascontiguousarray(grey[by0:by1, bx0:bx1])))
    want = (len(PAPER_KEY_CLASSES), -(-(by1 - by0) // s), -(-(bx1 - bx0) // s))
    if sc.shape != want:
        raise GapError(f"模型给的分数形状不对：是 {sc.shape}，应该是 {want}（{len(PAPER_KEY_CLASSES)} 类、每 {s} 个像素一格）")
    if not np.isfinite(sc).all() or (sc.size and float(np.abs(sc).max()) > PAPER_KEY_HUGE):
        raise GapError("模型算出来的不是数（NaN、无穷大，或者大得不像话）")
    layer = paper_layer(sc)
    cy = by0 + s * np.arange(want[1])
    cx = bx0 + s * np.arange(want[2])
    counted = core[np.ix_(cy, cx)] > 0
    return int((layer & counted).sum()), int(counted.sum())


def paper_unusable(verdict: Verdict, why: str) -> Verdict:
    """写了钥匙、钥匙却用不了时：白纸那条路的 success 改成 unsure（原因里写明），别的结果原样返回。"""
    if verdict.result != "success" or not verdict.paper > 0:
        return verdict
    # *** 绝不退回成只用规则的 OK：这把钥匙是用来拦 OK 的，用不了还给 OK 就等于悄悄没装 ***
    return replace(verdict, result="unsure", paper_p=None,
                   reason=f"规则判为起来了（{verdict.reason}），但第二把钥匙（白纸的小网络）用不了：{_printable(why)}；"
                          "配置里写了 paper_model，钥匙用不了就不给 OK，按拿不准处理")


def _bad_paper_min(limits) -> str:
    """limits.paper_model_min 能不能用：能用返回空字符串，不能用返回原因。"""
    lo, hi = PAPER_KEY_MIN_RANGE
    try:
        v = limits.paper_model_min
        ok = (not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.integer, np.floating))
              and math.isfinite(float(v)) and lo <= float(v) <= hi)
    except Exception:
        v, ok = "（读不出来）", False
    if ok:
        return ""
    return f"门限 paper_model_min 是 {_printable(repr(v))[:40]}，不在能写的范围 {lo} 到 {hi} 之内（或者不是数）"


def paper_key(img: np.ndarray, verdict: Verdict, setup: Setup, limits: Limits, model) -> Verdict:
    """垫白纸那条路的第二把钥匙：最后的结论出来以后问一次。返回最后的判定；读数在返回值的 paper_p 里。

    verdict 不是 success、或者不是垫白纸那条路放行的（paper 不大于 0）：原样返回，不碰 model（连它的任何东西都不读）。
    否则在露出来的带上数格（`paper_cells`）：数到的不到 PAPER_KEY_MIN_CELLS 格，或者认成料层的比例低于 limits.paper_model_min，
    改成 unsure（NG，多拉一次），原因里写读数、门限和格数；不低于门限留 success，原因后面加一句读数。
    *** 算的时候出任何错（没有带的数据、模型抛异常、形状不对、不是数、门限不在 0.2 到 0.9 之间、step 和带里记的不一样）***
    *** 都当作用不了（`paper_unusable`，改成 unsure），不抛异常、不退回 success。***
    setup 只用来核对 step：带里记的 step 和它不一样，说明不是同一个配置判的。
    """
    if verdict.result != "success" or not verdict.paper > 0:
        return verdict
    bad = _bad_paper_min(limits)
    if bad:
        # *** 门限写成 0 或者 NaN 等于把钥匙关掉：不能相信，按用不了处理 ***
        return paper_unusable(verdict, bad)
    try:
        if verdict.paper_band is not None and int(verdict.paper_band[2]) != int(setup.step):
            raise GapError(f"带里记的 step 是 {verdict.paper_band[2]}，配置里是 {setup.step}：不是同一个配置判的")
        lay, n = paper_cells(img, verdict, limits, model)
    except Exception as err:
        return paper_unusable(verdict, str(err) if isinstance(err, GapError) else f"算的时候出错（{type(err).__name__}）")
    if n < PAPER_KEY_MIN_CELLS:
        return replace(verdict, result="unsure", paper_p=None,
                       reason=f"规则判为起来了（{verdict.reason}），但露出来的带太小，第二把钥匙（白纸的小网络）看不了："
                              f"带里只数到 {n} 格（至少要 {PAPER_KEY_MIN_CELLS} 格），按拿不准处理")
    share = lay / n
    # 4 位小数，和记录里的 paper_p 一样（3 位会把 0.3999 写成 0.400，看着不低于门限）
    said = f"认成料层的格 {lay}/{n} = {share:.4f}"
    if share >= limits.paper_model_min:
        return replace(verdict, paper_p=share,
                       reason=f"{verdict.reason}；第二把钥匙（白纸的小网络）：露出来的带上{said}，不低于门限 {limits.paper_model_min:g}")
    return replace(verdict, result="unsure", paper_p=share,
                   reason=f"规则判为起来了（{verdict.reason}），但第二把钥匙（白纸的小网络）在露出来的带上{said}，"
                          f"低于门限 {limits.paper_model_min:g}，按拿不准处理")


# ======== 从配置里读 ======== #

_PAIRS = ("left_rows", "left_cols", "top_cols", "top_rows")
_INTS = ("white", "dark", "length", "step")


def _num(value, what: str) -> float:
    # True / False 在 Python 里也算数，这里不认。
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GapError(f"{what} 应该是一个数，这里是 {value!r}")
    return float(value)


def _ints(value, n: int, what: str) -> Tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise GapError(f"{what} 应该是 {n} 个数，这里是 {value!r}")
    return tuple(int(round(_num(v, what))) for v in value)


def validate_setup(s: Setup) -> Setup:
    """检查一个 Setup 是不是说得通，说不通抛 GapError；没问题就原样返回。"""
    for k in _PAIRS:
        pair = getattr(s, k)
        if len(pair) != 2 or not 0 <= pair[0] < pair[1]:
            raise GapError(f"setup.{k} 应该是 [小, 大] 两个不为负的数，这里是 {list(pair)}")
    if len(s.corner_box) != 4:
        raise GapError(f"setup.corner_box 应该是 4 个数，这里是 {list(s.corner_box)}")
    x0, x1, y0, y1 = s.corner_box
    if not (0 <= x0 < x1 and 0 <= y0 < y1):
        raise GapError(f"setup.corner_box 应该是 [x0, x1, y0, y1]，并且 x0 < x1、y0 < y1，这里是 {list(s.corner_box)}")
    if not isinstance(s.backdrop, str) or s.backdrop not in BACKDROPS:
        raise GapError(f"setup.backdrop 只能是 {' / '.join(BACKDROPS)}，这里是 {s.backdrop!r}")
    if s.backdrop == "dark":
        # 找边时每 4 个像素算一列，一条线至少要 DARK_SUPPORT_MIN 列支持：窗口沿边的方向比这短，就永远找不到边。
        need = 4 * DARK_SUPPORT_MIN
        for k in ("left_rows", "top_cols"):
            lo, hi = getattr(s, k)
            if hi - lo < need:
                raise GapError(f"setup.{k} 太短：深色背景的工位找边，沿边的方向至少要 {need} 个像素，这里是 {hi - lo}")
    if s.search_box is not None:
        if s.backdrop != "dark":
            raise GapError("setup.search_box 只有 backdrop 是 dark 的工位能写")
        if len(s.search_box) != 4:
            raise GapError(f"setup.search_box 应该是 4 个数，这里是 {list(s.search_box)}")
        sx0, sx1, sy0, sy1 = s.search_box
        if not (0 <= sx0 <= x0 and x1 <= sx1 and 0 <= sy0 <= y0 and y1 <= sy1):
            raise GapError(f"setup.search_box 应该是 [x0, x1, y0, y1]，并且把 corner_box 整个包在里面，"
                           f"这里 search_box 是 {list(s.search_box)}，corner_box 是 {list(s.corner_box)}")
        if x1 - x0 < SEARCH_STEP or y1 - y0 < SEARCH_STEP:
            # 窗口一次挪 SEARCH_STEP 个像素：corner_box 比这还窄，挪过去中间就漏掉一条。
            raise GapError(f"写了 setup.search_box 时，corner_box 的宽和高都不能小于 {SEARCH_STEP} 个像素，这里是 {list(s.corner_box)}")
    if s.search_all and s.search_box is None:
        raise GapError("setup.search_all 要和 search_box 一起写：先在 search_box 里找，找不到角才在整张照片上另找")
    if not 0 < s.dark < s.white <= 255:
        raise GapError(f"要满足 0 < dark < white <= 255，这里 dark = {s.dark}，white = {s.white}")
    # *** step 不能大：判定要求“连续这么长都够宽”，长度是“个数 × step”。step 很大时一两个点就凑够了长度。***
    if not 1 <= s.step <= MAX_STEP or s.length <= 12:
        raise GapError(f"要满足 1 <= step <= {MAX_STEP}、length > 12，这里 step = {s.step}，length = {s.length}")
    return s


def setup_from_dict(d: dict) -> Setup:
    """配置里只写要改的项，其余用默认值。有不认识的名字、不是数、范围写反，都抛 GapError。"""
    if not isinstance(d, dict):
        raise GapError("setup 应该是一个 {...}")
    known = _PAIRS + _INTS + ("corner_box", "backdrop", "search_box", "search_all")
    odd = sorted(set(d) - set(known))
    if odd:
        # *** 拼错的名字不能悄悄忽略：那样程序会用默认值运行，而人以为改过了 ***
        raise GapError(f"setup 里有不认识的名字 {odd}，可用的名字是 {sorted(known)}")
    vals = {}
    for k, v in d.items():
        if k in _PAIRS:
            vals[k] = _ints(v, 2, f"setup.{k}")
        elif k in ("corner_box", "search_box"):
            vals[k] = _ints(v, 4, f"setup.{k}")
        elif k == "backdrop":
            vals[k] = v  # 是不是两个值之一，由 validate_setup 查
        elif k == "search_all":
            if v not in (0, 1, True, False):
                raise GapError(f"setup.search_all 只能写 0 或 1，这里是 {v!r}")
            vals[k] = bool(v)
        else:
            vals[k] = int(round(_num(v, f"setup.{k}")))
    return validate_setup(Setup(**vals))


def limits_from_dict(d: dict) -> Limits:
    """配置里只写要改的门限，其余用默认值。有不认识的名字、不是数、数值不合理，都抛 GapError。"""
    if not isinstance(d, dict):
        raise GapError("limits 应该是一个 {...}")
    known = tuple(Limits.__dataclass_fields__)
    odd = sorted(set(d) - set(known))
    if odd:
        raise GapError(f"limits 里有不认识的名字 {odd}，可用的名字是 {sorted(known)}")
    # one_alone 是开关，只认 0 和 1（true / false、别的数都不认），别的名字都是数
    alone = d.get("one_alone", 0)
    if isinstance(alone, bool) or alone not in (0, 1):
        raise GapError(f"limits.one_alone 只能写 0 或 1，这里是 {alone!r}")
    smear = d.get("paper_smear", 0)
    if isinstance(smear, bool) or smear not in (0, 1):
        raise GapError(f"limits.paper_smear 只能写 0 或 1，这里是 {smear!r}")
    lim = Limits(**{k: _num(v, f"limits.{k}") for k, v in d.items() if k not in ("one_alone", "paper_smear")},
                 one_alone=bool(alone), paper_smear=bool(smear))
    if not (0 < lim.lit_level < 255 and 0 < lim.lit_frac <= 1 and lim.white_len > 0):
        raise GapError("要满足 0 < lit_level < 255、0 < lit_frac <= 1、white_len > 0")
    if not (0 < lim.fine_frac <= 1 and 0 < lim.grey_frac <= 1 and 0 < lim.edge_frac <= 1 and 0 < lim.uneven <= 1):
        raise GapError("fine_frac、grey_frac、edge_frac、uneven 都要在 0 到 1 之间（不含 0）")
    if not 0 < lim.ng_width < lim.ok_width:
        raise GapError(f"要满足 0 < ng_width < ok_width，这里 ng_width = {lim.ng_width}，ok_width = {lim.ok_width}")
    if not (lim.min_len > 0 and lim.near > 0 and lim.sharp > 0 and lim.rise > 0 and lim.flat_range > 0
            and lim.texture > 0 and 0 < lim.min_valid <= 1):
        raise GapError("min_len、near、sharp、rise、flat_range、texture 都要大于 0，min_valid 要在 0 到 1 之间（不含 0）")
    if not 0 <= lim.film_reach <= 400:
        raise GapError(f"film_reach 要在 0 到 400 个像素之间（0 是不放过任何 fail），这里是 {lim.film_reach}")
    if lim.one_width < 0 or 0 < lim.one_width < max(lim.ok_width, ONE_WIDTH_MIN):
        raise GapError(f"one_width 写 0（不开），或者不小于 ok_width 和 {ONE_WIDTH_MIN:g}（再小也不起作用：角上那一块不到 {ONE_WIDTH_MIN:g} 宽的一定放行不了），"
                       f"这里 one_width = {lim.one_width}，ok_width = {lim.ok_width}")
    if lim.one_alone and lim.one_width <= 0:
        raise GapError("limits.one_alone 写了 1，但 one_width 是 0（“只拉开一条边”那条规则没有开）：写了也不起作用，把 one_width 写上或者把 one_alone 去掉")
    if lim.paper_level != 0 and not 100 <= lim.paper_level <= 255:
        raise GapError(f"paper_level 写 0（不开），或者在 100 到 255 之间（8 位灰度；再低，灰块和白纸分不开），这里是 {lim.paper_level}")
    if lim.paper_width <= 0:
        raise GapError(f"paper_width 要大于 0（像素），这里是 {lim.paper_width}")
    if lim.paper_level > 0 and lim.paper_width < lim.ok_width:
        raise GapError(f"写了 paper_level 时 paper_width 不能小于 ok_width（垫白纸那条路只能比平常要求更宽的间隔），"
                       f"这里 paper_width = {lim.paper_width}，ok_width = {lim.ok_width}")
    if not 0 <= lim.paper_reach <= 400:
        raise GapError(f"paper_reach 写 0（不开），或者大于 0、不超过 400 个像素（同 film_reach），这里是 {lim.paper_reach}")
    if lim.paper_smear and lim.paper_level <= 0:
        raise GapError("limits.paper_smear 写了 1，但 paper_level 是 0（垫白纸那条路没有开）：写了也不起作用，把 paper_level 写上或者把 paper_smear 去掉")
    if lim.paper_reach > 0 and lim.paper_level <= 0:
        raise GapError("limits.paper_reach 写了，但 paper_level 是 0（垫白纸那条路没有开）：写了也不起作用，把 paper_level 写上或者把 paper_reach 去掉")
    if lim.paper_reach > 0 and lim.paper_reach < lim.paper_width:
        raise GapError(f"paper_reach 不能小于 paper_width（fail 的角离两条边都要在 paper_width 到 paper_reach 之间，再小什么都吸收不了），"
                       f"这里 paper_reach = {lim.paper_reach}，paper_width = {lim.paper_width}")
    if not PAPER_KEY_MIN_RANGE[0] <= lim.paper_model_min <= PAPER_KEY_MIN_RANGE[1]:
        raise GapError(f"paper_model_min 要在 {PAPER_KEY_MIN_RANGE[0]} 到 {PAPER_KEY_MIN_RANGE[1]} 之间（第二把钥匙的门限，认成料层的格的比例），"
                       f"这里是 {lim.paper_model_min}")
    return lim
