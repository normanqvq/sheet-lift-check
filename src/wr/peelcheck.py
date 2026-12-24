"""Decide whether the film corner lifted by comparing a picture from before and one from after.

The camera is fixed and the sheet does not move between the two. Only a small box (ROI)
around the corner is read. Grey and colour (BGR) pictures both work.

1. `features()`    how much changed inside the box: area, strength, position, compactness.
2. `decide()`      "success" / "fail" / "unsure" from these features and a `Limits` object.
3. `fit_limits()`  sets the limits from labelled pairs instead of by eye;
   `fit_logreg()`  trains a small classifier on the same features. Used together with the
                   rules, both have to agree before the result is a success.

Second mode (`band_score()`): the picture is taken while the tool still holds the film, and
the box looks at the film between the tool parts. A film under tension shows a straight dark
band there; a film that fell back shows only curved creases. The amount of change cannot
separate the two, the straight band can.

Nothing here talks to a camera; pictures come in as numpy arrays.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

# ======== 常量 ======== #

# 和 lift_check.py 里的 VERSION 必须相同：两个文件要一起换，入口程序启动时会核对。
VERSION = "1.10.0"
RESULTS = ("success", "fail", "unsure")
FEATURE_NAMES = ("changed_frac", "mean_delta", "compactness", "corner_dist")

# 估计光照变化时用作参考的像素要满足三点：足够亮，才带有信号；没有过曝；数量足够多。
# GAIN_REF_MIN / GAIN_REF_MAX 是灰度值，GAIN_MIN_PIXELS 是像素个数。
GAIN_REF_MIN = 30
GAIN_REF_MAX = 245
GAIN_MIN_PIXELS = 500
# 统计哪个方向的变化：any = 变亮变暗都算；brighter = 只算变亮；darker = 只算变暗。
DIRECTIONS = ("any", "brighter", "darker")
# 直带比两侧暗（dark）还是比两侧亮（bright）。
BAND_KINDS = ("dark", "bright")

# ======== 数据结构 ======== #

class PeelCheckError(ValueError):
    pass


@dataclass(frozen=True)
class Roi:
    """角附近的框和角点本身，都是整图坐标，单位为像素。"""

    x: int
    y: int
    w: int
    h: int
    corner_x: float
    corner_y: float

    def cut(self, img: np.ndarray) -> np.ndarray:
        H, W = img.shape[:2]
        if self.w <= 0 or self.h <= 0 or self.x < 0 or self.y < 0 or self.x + self.w > W or self.y + self.h > H:
            raise PeelCheckError(f"框 {self} 超出了 {W}x{H} 的照片范围")
        return img[self.y : self.y + self.h, self.x : self.x + self.w]


@dataclass(frozen=True)
class Band:
    """量直带用的参数，按工位写在配置里。角度单位度，长度单位像素（框内）。

    角度是带的走向：从水平向右算起，朝下为正，0 到 180。35 到 80 是从左上斜向右下，两端都包含；
    实际的走向离两端最好留出几度。角度写整数度（每 1 度试一次）。
    """

    angle_min: float = 35.0
    angle_max: float = 80.0
    min_len: int = 220
    # 带的宽度范围（像素）
    width_min: int = 8
    width_max: int = 70
    # 带比两侧暗（dark）还是亮（bright）
    kind: str = "dark"


def band_to_dict(band: Band) -> dict:
    """直带参数写成配置文件里的样子（写配置、核对 calib 时都用它）。"""
    return {"angle_min": float(band.angle_min), "angle_max": float(band.angle_max), "min_len": int(band.min_len),
            "width_min": int(band.width_min), "width_max": int(band.width_max), "kind": band.kind}


def _band_angles(band: Band) -> np.ndarray:
    """要试的走向，每 1 度一个，两端都包含。"""
    return np.arange(float(band.angle_min), float(band.angle_max) + 0.5, 1.0)


def validate_band(band: Band, roi: Roi) -> Band:
    """检查直带参数是不是合理、在这个框里量不量得出；不合理就抛 PeelCheckError。返回原对象。"""
    for name in ("angle_min", "angle_max", "min_len", "width_min", "width_max"):
        v = getattr(band, name)
        try:
            fine = not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and abs(v) < 1e9
        except OverflowError:
            # 写了一个大到转不成浮点数的整数
            fine = False
        if not fine:
            raise PeelCheckError(f"band.{name} = {v!r} 应该是一个大小合理的数")
        if name in ("min_len", "width_min", "width_max") and v != int(v):
            # *** 不悄悄取整：配置里写 220.6，程序按 221 算，人却以为是自己写的那个数 ***
            raise PeelCheckError(f"band.{name} = {v!r} 应该是整数（像素）")
    if band.kind not in BAND_KINDS:
        raise PeelCheckError(f"band.kind 只能是 {BAND_KINDS} 之一，收到的是 {band.kind!r}")
    if not (0.0 <= band.angle_min and band.angle_min + 1.0 <= band.angle_max <= 180.0):
        raise PeelCheckError(f"band 的角度范围 {band.angle_min} 到 {band.angle_max} 不合理：应在 0 到 180 之间，并且至少相差 1 度")
    if not (2 <= band.width_min < band.width_max <= min(roi.w, roi.h)):
        raise PeelCheckError(f"band 的宽度范围 {band.width_min} 到 {band.width_max} 不合理：应不小于 2、前小后大、不超过框的短边")
    # 框里沿这些方向最长能放下多长的线：比 min_len 短的话永远量不出带，分数恒为 0
    longest = 0.0
    for ang in _band_angles(band):
        cos_a, sin_a = abs(math.cos(math.radians(ang))), abs(math.sin(math.radians(ang)))
        longest = max(longest, min(roi.w / max(cos_a, 1e-9), roi.h / max(sin_a, 1e-9)))
    if not (20 <= band.min_len <= longest):
        raise PeelCheckError(f"band.min_len = {band.min_len} 不合理：应不小于 20，并且不超过这个框里沿这些方向能放下的最长的线（{longest:.0f} 像素）")
    return band


@dataclass(frozen=True)
class Features:
    changed_frac: float  # 框内发生变化的像素所占比例，0..1
    mean_delta: float  # 这些变化像素的平均变化量（灰度图为灰度级，彩色图为 Lab 距离）
    compactness: float  # 最大变化连通区域的面积 / 全部变化面积，0..1（1 表示只有一个连通区域）
    corner_dist: float  # 角点到该连通区域最近变化像素的距离，除以框的对角线长度
    glare_frac: float  # 框内新变成过曝的像素所占比例（前图里没有过曝）
    gain: float  # 在框外一圈测得的亮度比，后图 / 前图（测不出时为 1.0）
    blind_frac: float = 0.0  # 两张照片里都过曝的像素所占比例：这些地方什么也看不出
    gain_known: bool = True  # 框外一圈可用像素太少、无法测量光照时为 False
    # 最大的变化连通区域，整图坐标，单位像素（没有任何变化时全为 0）
    blob_area_px: int = 0
    blob_cx: float = 0.0
    blob_cy: float = 0.0
    blob_x: int = 0
    blob_y: int = 0
    blob_w: int = 0
    blob_h: int = 0
    # 这一块里面离它的边缘最远的一点（整图坐标，像素）。和中心不同：这一点保证落在这一块上，
    # 弯的、L 形的一块，中心可能落在它外面（比如落在吸嘴上）。
    # 离边缘差不多一样远的点有很多时（细长的一条），取其中离中心最近的，免得在长度方向上来回跳。
    blob_ix: float = 0.0
    blob_iy: float = 0.0
    # 只统计一个方向时：朝反方向明显变化的像素占比（多半被吸嘴挡住，看不到膜）。direction="any" 时为 0。
    hidden_frac: float = 0.0
    # ---- 直带（只在 features() 传了 band 时才量；没量时 band_measured 为 False，其余为 0）----
    band_measured: bool = False
    # 吸后图框内直带的分数：带的两条边上亮度的平均相对变化，百分比每像素
    band_score: float = 0.0
    # 吸前图同一个框里的直带分数：应当很低，高了说明框里本来就有直的东西
    band_before: float = 0.0
    # 带的走向（度）和宽度（像素）
    band_angle: float = 0.0
    band_width: int = 0
    # 带的中线在框内那一段的中点，整图坐标，像素
    band_cx: float = 0.0
    band_cy: float = 0.0

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in FEATURE_NAMES], dtype=float)

# ======== 图像转换 ======== #

def _grey(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    raise PeelCheckError(f"需要灰度图或 BGR 彩色图，收到的形状是 {img.shape}")


def _to_metric(img: np.ndarray) -> np.ndarray:
    """灰度图保持灰度（转成浮点数）；彩色图转到 Lab 空间，使距离大小对应肉眼可见的差别。"""
    if img.ndim == 2:
        return img.astype(np.float32)[..., None]
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    raise PeelCheckError(f"需要灰度图或 BGR 彩色图，收到的形状是 {img.shape}")

# ======== 光照估计 ======== #

def _gain(before: np.ndarray, after: np.ndarray, roi: Roi) -> tuple[float, bool]:
    """估计两次拍摄之间的光照变化，返回（亮度比 后图/前图，是否测得出）。

    在框外的一圈里逐像素求比值，再取中位数。手臂、手或者起来的膜伸进这一圈的一部分时，
    中位数不受影响；如果用总和或平均值，就会被它带偏，让整个框看起来都变了。
    这一圈可用像素太少时返回 (1.0, False)。
    """
    gb, ga = _grey(before), _grey(after)
    H, W = gb.shape
    m = max(roi.w, roi.h) // 2
    y0, y1 = max(0, roi.y - m), min(H, roi.y + roi.h + m)
    x0, x1 = max(0, roi.x - m), min(W, roi.x + roi.w + m)
    rb = gb[y0:y1, x0:x1].astype(np.float32)
    ra = ga[y0:y1, x0:x1].astype(np.float32)
    use = np.ones(rb.shape, dtype=bool)
    use[roi.y - y0 : roi.y - y0 + roi.h, roi.x - x0 : roi.x - x0 + roi.w] = False
    # 暗像素的比值会因为一个灰度级的噪声就大幅跳动，过曝像素又会掩盖光照变化：
    # 两者都不能当参考。
    use &= (rb >= GAIN_REF_MIN) & (rb <= GAIN_REF_MAX) & (ra <= GAIN_REF_MAX)
    if int(use.sum()) < GAIN_MIN_PIXELS:
        return 1.0, False
    return float(np.median(ra[use] / rb[use])), True

# ======== 直带 ======== #

def band_score(grey: np.ndarray, band: Band = Band(), saturated: int = 250) -> tuple[float, float, float, int]:
    """在灰度小图里找一条两边都很直的带，返回 (分数, 走向角度, 位置, 宽度)。"""
    g = np.asarray(grey)
    if g.ndim != 2 or g.dtype != np.uint8:
        raise PeelCheckError("band_score 需要 uint8 的单通道灰度图")
    h, w = g.shape
    sat = cv2.dilate((g >= saturated).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # 取对数：同样的明暗对比在亮处和暗处得到差不多的分数，整幅画面变亮变暗时分数基本不变
    # （合成图上亮度减半分数低 8%，减到四分之一低 21%）。
    lg = np.log(cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5) + 8.0)
    gx = cv2.Sobel(lg, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(lg, cv2.CV_32F, 0, 1, ksize=3) / 8
    yy, xx = np.mgrid[0:h, 0:w]
    sign = 1.0 if band.kind == "dark" else -1.0
    best = (0.0, 0.0, 0.0, 0)
    for ang in _band_angles(band):
        t = math.radians(float(ang))
        nx, ny = -math.sin(t), math.cos(t)
        # 沿带的法线方向的亮度变化：进入深色带时为负，离开时为正。
        gn = gx * nx + gy * ny
        gn[sat] = 0.0
        rho = np.round(xx * nx + yy * ny).astype(np.int64)
        r0 = int(rho.min())
        rho -= r0
        n = int(rho.max()) + 1
        tot = np.bincount(rho.ravel(), minlength=n).astype(np.float64)
        mean = np.where(tot >= band.min_len, np.bincount(rho.ravel(), weights=gn.ravel(), minlength=n) / np.maximum(tot, 1.0), 0.0)
        for wd in range(int(band.width_min), min(int(band.width_max), n - 1) + 1, 2):
            pair = np.minimum(-sign * mean[:-wd], sign * mean[wd:])
            k = int(pair.argmax())
            if pair[k] > best[0]:
                best = (float(pair[k]), float(ang), float(k + r0), wd)
    return best[0] * 100.0, best[1], best[2], best[3]


def _band_fields(before_box: np.ndarray, after_box: np.ndarray, roi: Roi, band: Band, saturated: int) -> dict:
    """量吸后图和吸前图框内的直带，返回 Features 里 band_* 那几项。"""
    validate_band(band, roi)
    score, ang, rho, wd = band_score(_grey(after_box), band, saturated)
    out = {"band_measured": True, "band_score": score, "band_before": band_score(_grey(before_box), band, saturated)[0]}
    if score > 0.0:
        t = math.radians(ang)
        yy, xx = np.mgrid[0 : roi.h, 0 : roi.w]
        # 带的中线：到两条边距离相等的那条线；取它落在框内那一段的中点。
        on = np.abs(-xx * math.sin(t) + yy * math.cos(t) - (rho + wd / 2.0)) < 1.0
        if on.any():
            out.update(band_angle=ang, band_width=wd, band_cx=float(xx[on].mean()) + roi.x, band_cy=float(yy[on].mean()) + roi.y)
    return out

# ======== 特征计算 ======== #

def features(
    before: np.ndarray,
    after: np.ndarray,
    roi: Roi,
    delta_min: float = 12.0,
    saturated: int = 250,
    fix_gain: bool = True,
    direction: str = "any",
    band: Band | None = None,
) -> Features:
    """测量框内的变化。

    delta_min：像素差超过这个值才算变化（灰度图按灰度级，彩色图按 Lab 距离）。
    direction：统计哪个方向的变化，取 DIRECTIONS 之一。起膜后的照片里有吸嘴时，
    用 "brighter"（样品被提起的地方变亮）或 "darker"，把吸嘴造成的反方向变化排除掉。
    这时 Roi 里的 corner_x / corner_y 应填吸嘴尖端的位置（整图坐标，像素）。
    band：给了就另外量框内的直带（吸后图和吸前图各量一次），结果在 band_* 几项里；
    这时不做光照补偿（gain 记为 1.0），原因见下面的说明。
    """
    if direction not in DIRECTIONS:
        raise PeelCheckError(f"direction 只能是 {DIRECTIONS} 之一，收到的是 {direction!r}")
    if before.shape != after.shape or before.dtype != np.uint8 or after.dtype != np.uint8:
        raise PeelCheckError("起膜前和起膜后的照片必须是 uint8 类型且尺寸相同")

    # *** 量直带时不做光照补偿：吸后图里机械手就在框的四周，从那一圈量出来的“光照变化”是机械手造成的
    #     ，拿它去换算，没变的膜也会整片算成变了。这种方式下灯和曝光必须固定。 ***
    # 这时 gain 记为 1.0、gain_known 记为 False（意思是没有量，也没有补偿）。
    g, known = _gain(before, after, roi) if band is None and fix_gain else (1.0, band is None)
    b = roi.cut(before)
    a = roi.cut(after)
    top = lambda im: im if im.ndim == 2 else im.max(axis=2)
    sat_b = top(b) >= saturated
    sat_a = top(a) >= saturated
    bk = _band_fields(b, a, roi, band, saturated) if band is not None else {}

    # ---- 带符号的亮度变化 sd（灰度级，按后图的亮度尺度）：已经扣掉了光照本身造成的变化 ----
    gb = _grey(b).astype(np.float32)
    ga = _grey(a).astype(np.float32)
    # 光照变了 g 倍之后，前图的每个像素“本该”读到的值；超过 255 的部分相机读不出来。
    expected = np.minimum(gb * g, 255.0)
    sd = ga - expected
    # *** 过曝的像素只能证明一个方向的变化，另一个方向必须按“没变”处理 ***
    # 两张都过曝：没有任何信息。
    sd[sat_a & sat_b] = 0.0
    # 只有后图过曝：真实亮度至少是 255，只能说明“变亮了”；如果光照本身就足以让它过曝，那就不算变化。
    only_a = sat_a & ~sat_b
    sd[only_a] = np.where(gb[only_a] * g >= saturated, 0.0, np.maximum(sd[only_a], 0.0))
    # 只有前图过曝：前图真实亮度未知（不低于 255），只能说明“变暗了”，不能说明变亮。
    only_b = sat_b & ~sat_a
    sd[only_b] = np.minimum(sd[only_b], 0.0)

    if b.ndim == 2:
        delta = np.abs(sd)
    else:
        # 彩色图：没有过曝的像素用 Lab 距离（颜色变了也算），涉及过曝的像素用上面的亮度差。
        a_fixed = a
        if abs(g - 1.0) > 1e-3:
            a_fixed = np.clip(a.astype(np.float32) / g, 0, 255).astype(np.uint8)
        delta = np.linalg.norm(_to_metric(a_fixed) - _to_metric(b), axis=2)
        any_sat = sat_a | sat_b
        delta[any_sat] = np.abs(sd[any_sat])

    hidden = 0.0
    if direction != "any":
        # *** 只统计一个方向的变化：深色的吸嘴进入画面是“变暗”，被提起的膜反光是“变亮” ***
        # 两种变化混在一起算，吸嘴本身就会被当成起膜；分开算，吸嘴和它的影子自然被排除。
        # 方向按亮度判断：彩色图里只变颜色、不变亮度的像素不计入。
        wrong_way = (sd <= 0) if direction == "brighter" else (sd >= 0)
        # 朝反方向明显变化的像素（多半是被吸嘴挡住了）：这些地方看不到膜，单独记下占比。
        hidden = float((wrong_way & (np.abs(sd) > delta_min)).mean())
        # 变化的大小也按亮度算（对灰度图本来就是这样）。彩色图如果还用 Lab 距离，
        # 一块只变了颜色、亮度只动了一点点的区域就会被整块算进来。
        delta = np.abs(sd)
        delta[wrong_way] = 0.0
    changed = delta > delta_min
    # 去掉单个像素的噪声，并填上小的空洞。
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    n_changed = int(mask.sum())
    area = roi.w * roi.h
    # 两张照片里都是白色的膜不算反光；原来不白、后来变白的地方才算反光
    # （起来的膜边缘把光反射过来了）。
    glare = float((sat_a & ~sat_b).mean())
    blind = float((sat_a & sat_b).mean())

    if n_changed == 0:
        return Features(0.0, 0.0, 0.0, 1.0, glare, g, blind, known, hidden_frac=hidden, **bk)

    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = labels == big
    ys, xs = np.nonzero(blob)
    d = np.hypot(xs + roi.x - roi.corner_x, ys + roi.y - roi.corner_y).min()
    # 四周补一圈 0 再算：贴着框边的那一块，框边也当作它的边缘。
    inner = cv2.distanceTransform(cv2.copyMakeBorder(blob.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                  cv2.DIST_L2, 5)[1:-1, 1:-1]
    # 候选点：离边缘的距离和最大值相差不到 1 像素、并且在这一块上的点。
    cys, cxs = np.nonzero(blob & (inner >= inner.max() - 1.0))
    pick = int(np.argmin((cxs - cents[big][0]) ** 2 + (cys - cents[big][1]) ** 2))
    iy, ix = int(cys[pick]), int(cxs[pick])
    return Features(
        changed_frac=n_changed / area,
        mean_delta=float(delta[mask.astype(bool)].mean()),
        compactness=float(blob.sum()) / n_changed,
        corner_dist=float(d) / float(np.hypot(roi.w, roi.h)),
        glare_frac=glare,
        gain=g,
        blind_frac=blind,
        gain_known=known,
        hidden_frac=hidden,
        blob_area_px=int(stats[big, cv2.CC_STAT_AREA]),
        blob_cx=float(cents[big][0]) + roi.x,
        blob_cy=float(cents[big][1]) + roi.y,
        blob_x=int(stats[big, cv2.CC_STAT_LEFT]) + roi.x,
        blob_y=int(stats[big, cv2.CC_STAT_TOP]) + roi.y,
        blob_w=int(stats[big, cv2.CC_STAT_WIDTH]),
        blob_h=int(stats[big, cv2.CC_STAT_HEIGHT]),
        blob_ix=float(ix) + roi.x,
        blob_iy=float(iy) + roi.y,
        **bk,
    )

# ======== 判断规则 ======== #

# 按直带判断时，吸前图的直带分数达到门限的这个比例就不下结论。
# 留出余量：同一条静止的直线，两次拍摄的分数会因为噪声差一点，不能让它一次在门限下、一次在门限上。
BAND_BEFORE_FRAC = 0.6
# 定直带门限时，成功样本（低端）和“没成功样本、吸前图”的最高分之间至少要隔开这么大的比例。
BAND_MIN_GAP = 0.2
# 按直带判断时，“没分离”和“脱落”之间的变化面积分界最多定到这么高。
BAND_MAX_FAIL_AREA = 0.10

@dataclass(frozen=True)
class Limits:
    """判断用的门限：所有 `ok_*` 门限都满足才算 success；fail 只根据面积判定。
    （`ok_band_score` 大于 0 时换成按直带判断，下面这一段不适用，见 `_decide_band`。）

    介于两者之间的都是 "unsure"。方法无法判断的照片对也归为 "unsure"：反光太多；
    光照变化太大；几乎整个框都变了（那是光照变化或有东西进入画面，而不是起膜）；
    或者框在两张照片里大部分都是白的、而且没有变化（膜虽然起来了但仍盖着料片时，
    看起来完全一样，所以不能断定 "fail"）。
    """

    ok_changed_frac: float = 0.15
    ok_mean_delta: float = 25.0
    ok_compactness: float = 0.80
    ok_corner_dist: float = 0.10  # 这是上限：变化连通区域必须延伸到角点
    fail_changed_frac: float = 0.03
    max_glare_frac: float = 0.05
    max_gain_dev: float = 0.25
    max_changed_frac: float = 0.85
    max_hidden_frac: float = 0.60  # 框内被吸嘴等挡住的部分超过这个比例，就不下结论
    allow_unknown_gain: float = 0.0
    max_blind_frac: float = 0.50  # 一旦确认角起来后一定会露出料片，就改成 1.0
    # ---- 按直带判断（见 decide）：ok_band_score 大于 0 时启用，等于 0 时完全按上面的门限判断 ----
    # 吸后图的直带分数不低于它才算 success
    ok_band_score: float = 0.0
    # 吸后图框内过曝的比例超过它就不下结论：带可能正好被过曝盖住
    max_band_sat: float = 0.60

    def to_dict(self) -> dict:
        return asdict(self)


# 每个门限允许的取值范围（含两端）。超出范围的值多半是写错了，而且会让某一道保护失效。
LIMIT_RANGES = {
    "ok_changed_frac": (1e-4, 1.0),
    "ok_mean_delta": (1.0, 255.0),
    "ok_compactness": (0.0, 1.0),
    "ok_corner_dist": (0.0, 1.0),
    "fail_changed_frac": (0.0, 1.0),
    "max_glare_frac": (0.0, 1.0),
    "max_gain_dev": (0.0, 1.0),
    "max_changed_frac": (1e-4, 1.0),
    "max_hidden_frac": (0.0, 1.0),
    "max_blind_frac": (0.0, 1.0),
    "allow_unknown_gain": (0.0, 1.0),
    "ok_band_score": (0.0, 100.0),
    "max_band_sat": (0.0, 1.0),
}


def validate_limits(lim: Limits) -> Limits:
    """检查门限是不是合理的数；不合理就抛 PeelCheckError。返回原对象，方便连着写。

    *** 门限来自人手写的配置文件：NaN、无穷大、负数会让比较永远为假，等于悄悄关掉一道保护 ***
    """
    for name, (lo, hi) in LIMIT_RANGES.items():
        v = getattr(lim, name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise PeelCheckError(f"门限 {name} = {v!r} 不合理，应是 {lo} 到 {hi} 之间的数")
    if lim.allow_unknown_gain not in (0, 1):
        raise PeelCheckError(f"门限 allow_unknown_gain = {lim.allow_unknown_gain!r} 只能是 0 或 1")
    if lim.fail_changed_frac > lim.ok_changed_frac:
        raise PeelCheckError(
            f"fail_changed_frac（{lim.fail_changed_frac}）不能大于 ok_changed_frac（{lim.ok_changed_frac}）"
        )
    return lim


def _decide_band(f: Features, lim: Limits) -> tuple[str, str]:
    """按直带判断：吸后图里有直带才算 success；没有直带时，按有没有变化分成“脱落”和“没分离”，都是 fail。

    这里不用光照、遮挡、整框变化这几道保护：吸后图里机械手本来就在，框周围量不出光照，
    而直带的分数用的是明暗的比例，不随整体亮度变化。

    *** 吸前图里框内过曝时，“吸前图里就有直带”这道保护看不见东西（过曝的地方量不出边）。
        没有机械手遮挡时框里大片过曝是常见情况，所以这里不因此拒绝；
        框里本来就有的直的东西，要靠定门限时的样本来发现（它会让没成功的样本也得高分）。 ***
    """
    thr = lim.ok_band_score
    if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not math.isfinite(thr) or thr <= 0:
        # *** 写坏了的门限（NaN、负数）不能悄悄退回到按变化面积判断 ***
        raise PeelCheckError(f"门限 ok_band_score = {thr!r} 不合理，应是大于 0 的数")
    if not f.band_measured:
        # *** 门限要求直带、测量时却没量：不能把“没量”当成“没有带” ***
        raise PeelCheckError("门限里 ok_band_score 大于 0，但这次测量没有量直带（features() 没有传 band）")
    # 下面两道保护都写成 not (...)：测量值万一是 NaN，也落在“不下结论”这一边。
    sat = f.glare_frac + f.blind_frac
    if not (sat <= lim.max_band_sat):
        return "unsure", f"吸后图框内过曝 {sat:.3f} > {lim.max_band_sat}：直带可能被过曝盖住"
    if not (f.band_before < BAND_BEFORE_FRAC * thr):
        return "unsure", (f"吸前图里就有直带（分数 {f.band_before:.2f}，门限的 {BAND_BEFORE_FRAC} 倍是 {BAND_BEFORE_FRAC * thr:.2f}）："
                          "框里本来就有直的东西，或者两张图的顺序反了")
    if f.band_score >= thr:
        return "success", f"有拉紧的直带（分数 {f.band_score:.2f} >= {lim.ok_band_score:.2f}）"
    if f.changed_frac <= lim.fail_changed_frac:
        return "fail", f"没有直带（分数 {f.band_score:.2f}），和吸前图相比也没有变化（{f.changed_frac:.3f}）：没分离"
    return "fail", f"没有直带（分数 {f.band_score:.2f} < {lim.ok_band_score:.2f}），但有变化（{f.changed_frac:.3f}）：膜脱落了或没有拉紧"


def decide(f: Features, lim: Limits = Limits()) -> tuple[str, str]:
    """返回 (result, reason)。reason 写明起决定作用的第一个门限。"""
    # 写成 != 0：NaN 和负数也走直带这一支，在那里报错，而不是悄悄按变化面积判断。
    if lim.ok_band_score != 0:
        return _decide_band(f, lim)
    if f.glare_frac > lim.max_glare_frac:
        return "unsure", f"反光 {f.glare_frac:.3f} > {lim.max_glare_frac}"
    if abs(f.gain - 1.0) > lim.max_gain_dev:
        return "unsure", f"光照变化 {f.gain:.2f} 倍"
    if f.hidden_frac > lim.max_hidden_frac:
        return "unsure", f"框的大部分被挡住了（{f.hidden_frac:.3f}）：吸嘴或别的东西遮住了膜"
    # 整框判断按“看得见的部分”算：被吸嘴挡住的那部分不能用来冲淡比例。
    visible = max(1e-6, 1.0 - f.hidden_frac)
    if f.changed_frac / visible > lim.max_changed_frac:
        return "unsure", f"整个框都变了（{f.changed_frac:.3f}）：是光照变化或有东西进入画面"
    if f.changed_frac <= lim.fail_changed_frac:
        if f.blind_frac > lim.max_blind_frac:
            return "unsure", f"框内前后两张都是白的（{f.blind_frac:.3f}）：膜起来但仍盖着料片时看不出来"
        return "fail", f"变化面积 {f.changed_frac:.3f} <= {lim.fail_changed_frac}"
    checks = (
        ("变化面积", f.changed_frac >= lim.ok_changed_frac, f.changed_frac, lim.ok_changed_frac),
        ("变化强度", f.mean_delta >= lim.ok_mean_delta, f.mean_delta, lim.ok_mean_delta),
        ("连成一块的程度", f.compactness >= lim.ok_compactness, f.compactness, lim.ok_compactness),
        ("离角点的距离", f.corner_dist <= lim.ok_corner_dist, f.corner_dist, lim.ok_corner_dist),
    )
    for name, ok, value, limit in checks:
        if not ok:
            return "unsure", f"{name} {value:.3f} 不满足门限 {limit}"
    if not f.gain_known and lim.allow_unknown_gain < 0.5:
        # *** 量不出光照变化时不能判成功：灯变亮本身就会让一块浅色区域“变了” ***
        return "unsure", "框周围太暗或太亮，量不出光照变化，无法排除是灯变了（确认灯固定后可设 allow_unknown_gain = 1）"
    return "success", "全部门限都满足"

# ======== 由样本确定门限 ======== #

def suspect_labels(rows: list[Features], labels: list[bool], base: Limits = Limits()) -> list[int]:
    """找出标签与照片直观表现相矛盾的样本，返回它们的下标。

    标为 "success" 却几乎没有变化面积的，或者标为非 success 却通过了所有默认门限的，
    多半是按错了键，而不是真实情况。把它们报出来让人去看，并且应当从 `fit_limits` 中排除。
    """
    out = []
    for i, (f, y) in enumerate(zip(rows, labels)):
        res = decide(f, base)[0]
        if (y and f.changed_frac <= base.fail_changed_frac) or (not y and res == "success"):
            out.append(i)
    return out


def fit_limits(
    rows: list[Features],
    labels: list[bool],
    keep: float = 0.98,
    base: Limits = Limits(),
    hard_fail: list[bool] | None = None,
    slack: float = 0.1,
) -> Limits:
    """用已标注的样本确定门限（True 表示起膜确实成功了）。

    success 门限：先放在能让比例为 `keep` 的真实成功样本通过的位置，再按 `slack` 放宽一些，
    免得门限正好卡在最差的那个样本上。之后逐个检查所有标为非 success 的样本：如果有一个
    会被放过，就把面积门限提高到它之上。标为非 success 的样本绝不能通过。

    fail 门限：只用标为 `hard_fail` 的行（完全没有起来）来定。部分起来的属于非 success，
    但不能用来定义“肯定失败”，它们应归入 "unsure"。至少需要 10 个 hard fail，否则保留默认值。

    成功样本或非成功样本少于 20 个时拒绝拟合：用寥寥几个样本定出的门限比默认值还差。
    """
    if len(rows) != len(labels):
        raise PeelCheckError("样本数和标签数不一致")
    if hard_fail is None:
        hard_fail = [not y for y in labels]
    if len(hard_fail) != len(rows):
        raise PeelCheckError("样本数和 hard_fail 的长度不一致")
    ok = [r for r, y in zip(rows, labels) if y]
    bad = [r for r, y in zip(rows, labels) if not y]
    if len(ok) < 20 or len(bad) < 20:
        raise PeelCheckError(f"每类至少要 20 个样本，现在成功 {len(ok)} 个、非成功 {len(bad)} 个")
    lo = 100.0 * (1.0 - keep)
    hi = 100.0 * keep
    ok_area = float(np.percentile([r.changed_frac for r in ok], lo)) * (1.0 - slack)
    ok_delta = float(np.percentile([r.mean_delta for r in ok], lo)) * (1.0 - slack)
    ok_compact = max(0.0, float(np.percentile([r.compactness for r in ok], lo)) - slack / 2)
    ok_dist = float(np.percentile([r.corner_dist for r in ok], hi)) + slack / 2

    # 加上余量之后可能略微超出允许的范围，收回到范围之内。
    ok_delta = min(max(ok_delta, LIMIT_RANGES["ok_mean_delta"][0]), LIMIT_RANGES["ok_mean_delta"][1])
    ok_compact = min(ok_compact, 1.0)
    ok_dist = min(max(ok_dist, 0.0), 1.0)

    hard = [r.changed_frac for r, y, h in zip(rows, labels, hard_fail) if h and not y]
    fail_area = float(np.percentile(hard, hi)) if len(hard) >= 10 else base.fail_changed_frac

    def build(area: float) -> Limits:
        return Limits(
            ok_changed_frac=area,
            ok_mean_delta=ok_delta,
            ok_compactness=ok_compact,
            ok_corner_dist=ok_dist,
            fail_changed_frac=min(fail_area, area),
            max_glare_frac=base.max_glare_frac,
            max_gain_dev=base.max_gain_dev,
            max_changed_frac=base.max_changed_frac,
            max_blind_frac=base.max_blind_frac,
            max_hidden_frac=base.max_hidden_frac,
            allow_unknown_gain=base.allow_unknown_gain,
            ok_band_score=base.ok_band_score,
            max_band_sat=base.max_band_sat,
        )

    lim = build(ok_area)
    # *** 标为非 success 的样本绝不能被判为 success：有一个会通过，就把面积门限提高到它之上 ***
    passed = [r.changed_frac for r in bad if decide(r, lim)[0] == "success"]
    if passed:
        lim = build(float(np.nextafter(max(passed), 1.0)))
    # *** 定出来的门限必须是 validate_limits 认可的：否则贴进配置文件后，每次调用都会被拒绝 ***
    # 样本本身有问题时（比如很多“起来了”的照片其实没有变化）这里会抛 PeelCheckError，
    # 意思是这批样本定不出可用的门限，而不是悄悄给出一组不能用的数。
    return validate_limits(lim)


def fit_band_limit(
    rows: list[Features],
    labels: list[bool],
    keep: float = 0.98,
    base: Limits = Limits(),
    hard_fail: list[bool] | None = None,
    slack: float = 0.1,
) -> Limits:
    """用已标注的样本确定直带分数的门限 ok_band_score（True 表示吸嘴确实拉着膜）。

    先找两个数：成功样本里偏低的分数（比例为 `keep` 的成功样本不低于它），记作“低端”；
    没成功样本的最高分、以及所有吸前图的分数折算后的最高值，取大的，记作“高端”。
    低端必须比高端高出至少 BAND_MIN_GAP（20%），否则抛 PeelCheckError：两类挨得太近，
    硬定一个门限的话，下一张稍微高一点的脱落样本就会被放过去。
    门限取“低端按 `slack` 放低”和“两端的中点”里较大的一个：既不贴着最高的失败样本，也尽量少误判成功样本。

    fail_changed_frac（区分“没分离”和“脱落”，只影响原因的文字）只用标为 `hard_fail` 的行来定，至少 10 个，否则保留 base 的值；
    定出来的值不低于 base 的值，不高于 BAND_MAX_FAIL_AREA。
    成功样本少于 20 个时拒绝。没成功的样本里，“脱落”的（没标 `hard_fail` 的）也至少要 20 个：
    *** 没分离的膜直带分数本来就接近 0，只靠它们定出来的门限拦不住脱落的膜；
        合成图上只用“成功 + 没分离”定门限，新的脱落样本有一半被判成了成功 ***
    其余门限照抄 base。
    """
    if len(rows) != len(labels):
        raise PeelCheckError("样本数和标签数不一致")
    if hard_fail is None:
        hard_fail = [False] * len(rows)
    if len(hard_fail) != len(rows):
        raise PeelCheckError("样本数和 hard_fail 的长度不一致")
    if not all(r.band_measured for r in rows):
        raise PeelCheckError("有样本没有量直带：features() 要传 band")
    ok = [r.band_score for r, y in zip(rows, labels) if y]
    bad = [r.band_score for r, y in zip(rows, labels) if not y]
    dropped = sum(1 for y, h in zip(labels, hard_fail) if not y and not h)
    if len(ok) < 20 or dropped < 20:
        raise PeelCheckError(
            f"成功的样本和脱落的样本（膜分离过又脱落的，标“一点”/ partial）各至少要 20 个，"
            f"现在成功 {len(ok)} 个、脱落 {dropped} 个（另有没分离的 {len(bad) - dropped} 个，它们不能代替脱落的样本）")
    if not all(math.isfinite(r.band_score) and math.isfinite(r.band_before) for r in rows):
        raise PeelCheckError("有样本的直带分数不是有效的数")
    low = float(np.percentile(ok, 100.0 * (1.0 - keep)))
    # *** 没成功的样本必须在门限之下；吸前图的分数必须在门限的 BAND_BEFORE_FRAC 倍之下（否则那一对会被判 unsure） ***
    top_bad = float(max(bad))
    top_before = float(max(r.band_before for r in rows))
    floor = max(top_bad, top_before / BAND_BEFORE_FRAC)
    if not (low >= floor * (1.0 + BAND_MIN_GAP) and low > 0):
        raise PeelCheckError(
            f"直带分数分不开两类：成功样本的低端是 {low:.2f}，没成功样本的最高分是 {top_bad:.2f}，"
            f"吸前图的最高分是 {top_before:.2f}（折算后 {top_before / BAND_BEFORE_FRAC:.2f}）；"
            f"低端至少要比后两者高 {BAND_MIN_GAP:.0%}。请核对分数最低的成功样本和分数最高的没成功样本的标签，"
            "再看框的位置和 band 的参数")
    thr = max(low * (1.0 - slack), (low + floor) / 2.0)
    # fail_changed_frac 在这里只决定原因写“没分离”还是“脱落”，不影响 OK / NG。
    # 不低于 base 的值（否则没分离的膜要一个像素都不变才算），不高于 BAND_MAX_FAIL_AREA
    # （标成没分离的样本里变化很大，多半是把脱落标成了没分离，不能照着它定）。
    hard = [r.changed_frac for r, y, h in zip(rows, labels, hard_fail) if h and not y]
    fail_area = base.fail_changed_frac
    if len(hard) >= 10:
        fail_area = min(max(float(np.percentile(hard, 100.0 * keep)), base.fail_changed_frac), max(BAND_MAX_FAIL_AREA, base.fail_changed_frac))
    return validate_limits(replace(base, ok_band_score=thr, fail_changed_frac=fail_area))


def score(rows: list[Features], labels: list[bool], lim: Limits) -> dict:
    """统计各种结果。`false_success` 代价最大：一次失败的起膜被放过去了。"""
    out = {"n": len(rows), "n_success": int(sum(labels)), "n_fail": int(len(labels) - sum(labels))}
    c = {(t, r): 0 for t in (True, False) for r in RESULTS}
    for f, y in zip(rows, labels):
        c[(bool(y), decide(f, lim)[0])] += 1
    out["false_success"] = c[(False, "success")]
    out["false_fail"] = c[(True, "fail")]
    out["unsure_on_success"] = c[(True, "unsure")]
    out["unsure_on_fail"] = c[(False, "unsure")]
    out["correct"] = c[(True, "success")] + c[(False, "fail")]
    return out

# ======== 小分类器（与规则用同样的特征） ======== #

@dataclass(frozen=True)
class LogReg:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    b: float

    def prob(self, rows: list[Features]) -> np.ndarray:
        x = (np.stack([r.vector() for r in rows]) - self.mean) / self.std
        return 1.0 / (1.0 + np.exp(-(x @ self.w + self.b)))


def fit_logreg(rows: list[Features], labels: list[bool], l2: float = 1e-2, steps: int = 3000, lr: float = 0.2) -> LogReg:
    """在标准化后的特征上，用普通梯度下降训练逻辑回归。"""
    x = np.stack([r.vector() for r in rows])
    y = np.asarray(labels, dtype=float)
    if len(set(labels)) < 2:
        raise PeelCheckError("训练需要成功和失败两类样本")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-9] = 1.0
    z = (x - mean) / std
    w = np.zeros(z.shape[1])
    b = 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
        w -= lr * (z.T @ (p - y) / len(y) + l2 * w)
        b -= lr * float((p - y).mean())
    return LogReg(mean, std, w, b)

# ======== 分类器与规则一起用：分数门限、写进配置、从配置读回 ======== #

MODEL_KEYS = ("type", "features", "direction", "roi", "mean", "std", "w", "b", "threshold")
# 未成功样本的最高分超过这个数时不定门限：门限会被顶到几乎为 1，真正起来的也过不了。
MAX_TOP_BAD_SCORE = 0.95


def roi_key(roi: Roi) -> list:
    """框和参考点写成一串数 [x, y, w, h, corner_x, corner_y]，用来核对配置是不是标定时的那一个。"""
    return [int(roi.x), int(roi.y), int(roi.w), int(roi.h), float(roi.corner_x), float(roi.corner_y)]


def pick_threshold(probs, labels: list[bool], margin: float = 0.5) -> float:
    """由样本的分数确定分数门限：比所有未成功样本的最高分再高一截，并且不低于 0.5。

    `margin` 是从最高分到 1.0 之间取多少，0 <= margin < 1；取 0 时门限也比最高分高一点点。
    未成功样本里有分数超过 MAX_TOP_BAD_SCORE 的就抛 PeelCheckError：多半是标签标错了，
    或者这几个特征分不开这两类；这时硬定一个门限，结果是真正起来的也几乎全被否决。
    *** 分数应当是这些样本没参与训练时得到的（交叉验证）：用训练时见过的样本定门限会偏低 ***
    """
    p = np.asarray(probs, dtype=float)
    if len(p) != len(labels):
        raise PeelCheckError("分数的个数和标签数不一致")
    bad = [float(v) for v, y in zip(p, labels) if not y]
    if not bad or not all(math.isfinite(v) for v in p):
        raise PeelCheckError("定分数门限需要未成功的样本，并且分数都必须是有效的数")
    if not 0.0 <= margin < 1.0:
        raise PeelCheckError(f"margin = {margin!r} 应大于等于 0、小于 1")
    top = max(bad)
    if top > MAX_TOP_BAD_SCORE:
        raise PeelCheckError(f"有未成功的样本得分 {top:.4f}，超过 {MAX_TOP_BAD_SCORE}：请核对标签；分类器分不开这两类时不要用它")
    return float(max(0.5, top + margin * (1.0 - top), np.nextafter(top, 1.0)))


def logreg_to_dict(model: LogReg, threshold: float, direction: str, roi: Roi) -> dict:
    """把分类器变成可以写进配置文件 "model" 一项的内容。数值不舍入。

    同时记下训练时用的方向和框：换了方向或重新标了框，特征的分布就变了，旧的分类器不能再用。
    """
    return {"type": "logreg", "features": list(FEATURE_NAMES), "direction": direction,
            "roi": roi_key(roi), "mean": [float(v) for v in model.mean],
            "std": [float(v) for v in model.std], "w": [float(v) for v in model.w], "b": float(model.b),
            "threshold": float(threshold)}


def logreg_from_dict(d, direction: str, roi: Roi) -> tuple[LogReg, float]:
    """从配置里的 "model" 读回（分类器，分数门限）；任何不对的地方都抛 PeelCheckError。

    `direction` 和 `roi` 是配置里现在写的方向和框，必须和训练分类器时的一样。

    *** 配置是人手粘贴的：少一个数、多一个数、特征顺序和程序不一致，算出来的分数都没有意义，
        所以逐项检查，不猜 ***
    """
    if not isinstance(d, dict) or sorted(d) != sorted(MODEL_KEYS):
        raise PeelCheckError(f"model 应该是一个 {{...}}，正好包含 {list(MODEL_KEYS)}")
    if d["type"] != "logreg":
        raise PeelCheckError(f"model.type 只能是 'logreg'，配置里写的是 {d['type']!r}")
    if d["features"] != list(FEATURE_NAMES):
        raise PeelCheckError(f"model.features 是 {d['features']!r}，而这一版程序用的特征是 {list(FEATURE_NAMES)}：需要重新训练")

    if d["direction"] != direction:
        raise PeelCheckError(f"model 是在 direction = {d['direction']!r} 下训练的，配置里现在是 {direction!r}：需要重新训练")
    if d["roi"] != roi_key(roi):
        raise PeelCheckError(f"model 训练时的框和参考点是 {d['roi']!r}，配置里现在是 {roi_key(roi)}：需要重新训练")

    def num(v, what):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise PeelCheckError(f"model.{what} 应该是一个数，配置里写的是 {v!r}")
        return float(v)

    n = len(FEATURE_NAMES)
    vec = {}
    for name in ("mean", "std", "w"):
        if not isinstance(d[name], list) or len(d[name]) != n:
            raise PeelCheckError(f"model.{name} 应该是 {n} 个数")
        vec[name] = np.array([num(v, name) for v in d[name]], dtype=float)
    if not (vec["std"] > 0).all():
        raise PeelCheckError("model.std 里的数必须都大于 0")
    thr = num(d["threshold"], "threshold")
    # 低于 0.5 的门限等于把分类器关掉；run_folder.py 给出的门限从不低于 0.5。
    if not 0.5 <= thr < 1.0:
        raise PeelCheckError(f"model.threshold = {thr} 应大于等于 0.5、小于 1")
    return LogReg(vec["mean"], vec["std"], vec["w"], num(d["b"], "b")), thr
