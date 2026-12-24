"""薄膜那一套（thinfilm）：只用合成画面的测试，画面见 thin_world.py。

误判成 success 的代价最大：没起来的画面（膜平贴着，灯、噪声、小亮点有变化）一张都不能判成 success。
"""

import functools
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from thin_world import ThinScene, render
from wr import thinfilm as tf

ROOT = Path(__file__).resolve().parents[1]
# 靠着料片左下角的一块 800×800（50×50 格）
REGION = (400, 1200, 900, 1700)
SETUP = tf.ThinSetup(region=REGION)


@functools.lru_cache(maxsize=None)
def img(scene: ThinScene) -> np.ndarray:
    out = render(scene)
    out.setflags(write=False)
    return out


def feats(scene: ThinScene, box):
    x0, x1, y0, y1 = box
    return tf.cell_features(img(scene)[y0:y1, x0:x1])


def judge(scene: ThinScene, region=REGION, limits=tf.ThinLimits()):
    return tf.judge_thin(img(scene), tf.ThinSetup(region=region), limits)


# 料片里面、离料片的边 64 个像素以上的一大块（x 304 到 2192，y 256 到 1840）
INNER = (304, 2192, 256, 1840)


def test_flat_film_readings_stay_in_the_expected_range_flat():
    f = feats(ThinScene(seed=1), INNER)
    assert (f["sat"] > 0).mean() < 0.001
    assert 0.04 <= np.median(f["grain_rel"]) <= 0.09
    assert 0.55 <= np.median(f["crisp"]) <= 0.80
    assert np.percentile(f["crisp"], 99) < 0.95


def test_bare_layer_readings_stay_in_the_expected_range_layer():
    f = feats(ThinScene(seed=2, bare=(ThinScene().sheet,)), INNER)
    assert 0.11 <= np.median(f["grain_rel"]) <= 0.18
    assert 0.95 <= np.median(f["crisp"]) <= 1.25
    assert np.percentile(f["crisp"], 5) > 0.70
    # 灯从左往右变暗：左边三分之一是亮的那一档
    bright = f["sat"][:, : f["sat"].shape[1] // 3]
    assert 0.05 <= np.percentile(bright, 95) <= 0.5


def test_wrinkled_film_has_a_quarter_of_its_cells_mostly_saturated():
    f = feats(ThinScene(seed=3, glare=(REGION,)), REGION)
    assert (f["sat"] >= 0.7).mean() >= 0.25


def test_flat_film_stays_unsaturated_at_gain_1_2():
    assert (feats(ThinScene(seed=4, gain=1.2), INNER)["sat"] >= 0.02).sum() == 0


def test_the_generator_is_deterministic():
    a, b = render(ThinScene(seed=5, glare=((500, 700, 1000, 1200),))), render(ThinScene(seed=5, glare=((500, 700, 1000, 1200),)))
    assert np.array_equal(a, b)


# ======== cell_features 本身 ======== #


def test_cell_features_shapes_and_simple_values():
    g = np.full((64, 96), 100, np.uint8)
    g[:16, :16] = 255
    f = tf.cell_features(g)
    for k in ("sat", "med", "grain_rel", "grain_iqr", "crisp"):
        assert f[k].shape == (4, 6) and f[k].dtype == np.float32
    assert f["sat"][0, 0] == 1.0 and f["sat"][1, 1] == 0.0
    assert f["med"][2, 3] == 100.0
    assert f["grain_rel"][3, 5] == 0.0 and f["crisp"][3, 5] == 0.0 and f["grain_iqr"][3, 5] == 0.0


def test_cell_features_sat_level_is_an_argument():
    g = np.full((32, 32), 240, np.uint8)
    assert tf.cell_features(g)["sat"].max() == 0.0
    assert tf.cell_features(g, sat_level=240)["sat"].min() == 1.0


@pytest.mark.parametrize("shape", [(30, 32), (32, 40)])
def test_cell_features_rejects_sides_that_are_not_whole_cells(shape):
    with pytest.raises(ValueError):
        tf.cell_features(np.zeros(shape, np.uint8))


# ======== 判 ======== #


def test_flat_film_everywhere_is_fail():
    v = judge(ThinScene(seed=10))
    assert v.result == "fail"
    assert v.glare_all == 0 and v.glare_cells == 0 and v.bare_cells == 0
    assert v.flat_frac >= 0.9 and v.confidence == pytest.approx(v.flat_frac)
    assert v.cells == 2500 and v.box is None and v.area_px == 0
    assert "平贴" in v.reason


def test_a_large_wrinkle_glare_area_is_success_with_counts_and_box():
    patch = (500, 900, 1000, 1400)
    v = judge(ThinScene(seed=11, glare=(patch,)))
    assert v.result == "success"
    assert v.glare_cells >= 100 and v.glare_all >= v.glare_cells
    assert "反光" in v.reason
    assert v.area_px == (v.glare_cells + v.bare_cells) * tf.CELL ** 2
    x0, x1, y0, y1 = v.box
    assert patch[0] - 16 <= x0 and x1 <= patch[1] + 16 and patch[2] - 16 <= y0 and y1 <= patch[3] + 16
    assert x1 - x0 >= 300 and y1 - y0 >= 300
    assert 0 < v.confidence <= 1
    assert v.confidence == pytest.approx(min(1.0, max(v.glare_cells / 100, v.bare_cells / 300) / 3))


def test_a_large_bare_layer_area_is_success():
    v = judge(ThinScene(seed=12, bare=((450, 1150, 950, 1650),)))
    assert v.result == "success"
    assert v.bare_cells >= 300 and v.glare_cells < 100
    assert "料层" in v.reason


def test_bare_area_just_under_the_threshold_is_unsure():
    v = judge(ThinScene(seed=13, bare=((450, 750, 1000, 1240),)))
    assert 100 <= v.bare_cells < 300
    assert v.glare_cells < 100
    assert v.result == "unsure" and v.confidence == 0.0


def test_glare_just_under_the_threshold_is_unsure():
    v = judge(ThinScene(seed=14, glare=((600, 820, 1100, 1320),)))
    assert 30 <= v.glare_cells < 100
    assert v.bare_cells < 300
    assert v.result == "unsure"


@pytest.mark.parametrize("radius", [6, 20, 40])
def test_a_single_glint_on_flat_film_is_not_success(radius):
    v = judge(ThinScene(seed=15, glints=((800.0, 1300.0, float(radius)),)))
    assert v.result != "success"
    assert v.glare_cells < 100


def test_isolated_glare_cells_count_in_glare_all_but_not_in_blobs():
    glints = tuple((float(x), float(y), 9.0) for x in range(520, 1100, 120) for y in range(1020, 1600, 120))
    # 圆心都在小格的正中，半径 9：每个亮点只让一格过半拍满
    v = judge(ThinScene(seed=16, glints=glints))
    assert v.glare_cells == 0 and v.glare_all > 0
    assert v.result == "unsure"


@pytest.mark.parametrize("side,sheet", [
    ("左", (500, 2250, 200, 1900)),
    ("右", (250, 1100, 200, 1900)),
    ("上", (250, 2250, 1000, 1900)),
    ("下", (250, 2250, 200, 1600)),
])
def test_background_along_one_side_is_unsure(side, sheet):
    v = judge(ThinScene(seed=17, sheet=sheet, glare=((600, 1000, 1100, 1500),)))
    assert v.result == "unsure"
    assert side in v.reason and "背景" in v.reason


def test_mostly_black_region_is_unsure():
    v = judge(ThinScene(seed=18, black=((400, 1000, 900, 1700),), bare=((1000, 1200, 900, 1700),)))
    assert v.result == "unsure"
    assert "黑" in v.reason


@pytest.mark.parametrize("region", [(2000, 2800, 900, 1700), (-10, 790, 900, 1700), (400, 1200, 1500, 2300)])
def test_region_outside_the_image_is_unsure(region):
    v = judge(ThinScene(seed=10), region=region)
    assert v.result == "unsure" and "超出" in v.reason
    assert v.cells == 0 and v.box is None


def test_region_smaller_than_20_by_20_cells_is_unsure():
    v = judge(ThinScene(seed=10), region=(400, 719, 900, 1700))
    assert v.result == "unsure" and "格" in v.reason
    assert judge(ThinScene(seed=10), region=(400, 720, 900, 1220)).result == "fail"


def test_region_is_snapped_inward_to_whole_cells():
    v = judge(ThinScene(seed=10), region=(400, 1215, 900, 1710))
    assert v.cells == 50 * 50


def test_bgr_input_gives_the_same_verdict_as_grey():
    s = ThinScene(seed=11, glare=((500, 900, 1000, 1400),))
    grey = img(s)
    bgr = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    assert tf.judge_thin(bgr, SETUP) == tf.judge_thin(grey, SETUP)


@pytest.mark.parametrize("dx,dy", [(7, 13), (-37, 21), (150, -100), (-80, 40)])
def test_shifted_regions_keep_their_verdicts(dx, dy):
    r = (REGION[0] + dx, REGION[1] + dx, REGION[2] + dy, REGION[3] + dy)
    assert judge(ThinScene(seed=10), region=r).result == "fail"
    g = judge(ThinScene(seed=11, glare=((500, 900, 1000, 1400),)), region=r)
    assert g.result == "success"


def test_box_is_in_whole_image_coordinates():
    patch = (900, 1100, 1300, 1600)
    s = ThinScene(seed=19, glare=(patch,))
    a = judge(s, region=(400, 1200, 900, 1700))
    b = judge(s, region=(600, 1400, 1000, 1800))
    for v in (a, b):
        x0, x1, y0, y1 = v.box
        # 反光是沿 x 的一条一条、拍满的只占 45%：矩形的上下边离那一块的边可以差几十个像素
        assert abs(x0 - patch[0]) <= 64 and abs(y0 - patch[2]) <= 64
        assert abs(min(x1, 1200) - min(patch[1], 1200)) <= 64 and abs(y1 - patch[3]) <= 64


def test_same_image_gives_identical_verdict():
    s = ThinScene(seed=20, glare=((500, 700, 1000, 1200),), bare=((800, 1000, 1300, 1500),))
    assert tf.judge_thin(img(s).copy(), SETUP) == tf.judge_thin(img(s).copy(), SETUP)


@pytest.mark.parametrize("bad", [np.zeros((100, 100), np.float32), np.zeros((100,), np.uint8),
                                 np.zeros((10, 10, 10, 3), np.uint8), np.zeros((100, 100, 3), np.uint16)])
def test_wrong_picture_type_raises(bad):
    with pytest.raises(ValueError):
        tf.judge_thin(bad, SETUP)


def test_a_malformed_setup_raises():
    with pytest.raises(ValueError):
        tf.judge_thin(img(ThinScene(seed=10)), tf.ThinSetup(region=(1200, 400, 900, 1700)))


def test_confidence_of_a_moderate_bare_area():
    v = judge(ThinScene(seed=13, bare=((450, 850, 1000, 1300),)))
    assert v.result == "success" and 300 <= v.bare_cells < 900
    assert v.confidence == pytest.approx(v.bare_cells / 900)


def test_a_few_bare_cells_block_fail():
    v = judge(ThinScene(seed=21, bare=((600, 700, 1200, 1300),)))
    assert 8 < v.bare_cells < 300 and v.flat_frac >= 0.9
    assert v.result == "unsure"


def _plain(level: float, noise: float, blur: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = rng.standard_normal((2048, 2448)).astype(np.float32)
    if blur > 0:
        n = cv2.GaussianBlur(n, (0, 0), blur)
        n /= n.std()
    return np.clip(np.rint(level + noise * n), 0, 255).astype(np.uint8)


def test_flat_film_must_cover_most_of_the_region():
    # 一条很亮、平滑的东西占 20%（中位灰度 225，不算平的膜）：没有反光、没有露着，但平的膜不到九成
    g = img(ThinScene(seed=22)).copy()
    g[900:1700, 400:560] = _plain(225, 3, 1.5)[900:1700, 400:560]
    v = tf.judge_thin(g, SETUP)
    assert v.glare_all == 0 and v.bare_cells == 0 and v.flat_frac < 0.9
    assert v.result == "unsure"


def test_a_smooth_surface_with_sensor_noise_is_not_bare_layer():
    # 白噪声的颗粒很清楚（crisp 高），但起伏只有亮度的百分之一二
    v = tf.judge_thin(_plain(150, 3, 0), SETUP)
    assert v.bare_cells == 0 and v.result != "success"


def test_a_very_bright_smooth_surface_is_not_flat_film():
    v = tf.judge_thin(_plain(225, 3, 1.5), SETUP)
    assert v.glare_all == 0 and v.bare_cells == 0 and v.flat_frac == 0.0
    assert v.result == "unsure"


def test_half_saturated_grainy_cells_are_glare_not_bare():
    rng = np.random.default_rng(23)
    g = _plain(150, 2, 1.5)
    x0, x1, y0, y1 = REGION
    patch = rng.integers(20, 120, (y1 - y0, x1 - x0)).astype(np.uint8)
    patch[rng.random(patch.shape) < 0.6] = 255
    g[y0:y1, x0:x1] = patch
    # 随机撒满整个范围的拍满像素连成一整块、外形是范围本身（规整），这里关掉“形状规整”那一关，只看反光和露着分不分得开
    # 最外一圈也全是反光的格，edge_glare 那一条也关掉（只在这里，配置里写不出来）
    v = tf.judge_thin(g, SETUP, tf.ThinLimits(solid_area=10 ** 9, edge_glare=1.0))
    # 随机撒的 60%，偶尔有一格不到一半拍满；拍满过半的格一个都不能再算成露着的
    assert v.glare_all >= v.cells - 5 and v.bare_cells <= v.cells - v.glare_all
    assert v.result == "success"


def test_cells_at_the_region_border_do_not_see_the_block_border():
    g = img(ThinScene(seed=12, bare=((300, 1300, 800, 1800),)))
    small = tf._region_features(g, REGION, 250)
    big = tf._region_features(g, (336, 1264, 836, 1764), 250)
    for k in small:
        assert np.array_equal(small[k], big[k][4:54, 4:54]), k


def test_a_thin_strip_of_background_along_an_edge_is_not_success():
    # 白背景沿下边进来 24 个像素：边上 2 格厚的那一条只有 50% 拍满（不到 edge_white）；
    # 最外一圈格子全是反光的格（edge_glare 那一条）先挡住；它也是规整的长方形，不算反光
    v = judge(ThinScene(seed=10, sheet=(250, 2250, 200, 1700 - 24)))
    assert v.result == "unsure"
    assert v.glare_cells == 0 and v.solid_px > 0
    assert "下边最外一圈" in v.reason and "规整" in v.reason


def test_a_dark_object_under_black_frac_is_not_success():
    # 黑的东西（灰度 4、噪声 1.5 左右）占范围的 25%：噪声 ÷ (中位灰度 + 5) 过得了 bare_grain，但暗到不可能是露着的料层
    v = judge(ThinScene(seed=22, black=((400, 600, 900, 1700),)))
    assert v.result != "success" and v.bare_cells == 0


def test_a_dim_noisy_object_is_not_bare_layer():
    # 灰度 15、噪声 2.5 的东西占范围的 28%
    rng = np.random.default_rng(24)
    g = img(ThinScene(seed=22)).copy()
    patch = 15 + 2.5 * rng.standard_normal((800, 224))
    g[900:1700, 400:624] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
    v = tf.judge_thin(g, SETUP)
    assert v.result != "success" and v.bare_cells == 0


def test_bare_cells_need_bare_med():
    g = img(ThinScene(seed=12, bare=((450, 1150, 950, 1650),)))
    assert tf.judge_thin(g, SETUP).result == "success"
    v = tf.judge_thin(g, SETUP, tf.ThinLimits(bare_med=250))
    assert v.bare_cells == 0 and v.result != "success"


# ======== 成块、形状规整的拍满的东西不算反光 ======== #


def _solidities(mask: np.ndarray, min_area: int, close: int = 0):
    """和模块无关地算一遍：每个 8 邻接的块（不小于 min_area 个像素）的外轮廓面积 ÷ 凸包面积。close > 0 时先用这么大的圆做闭运算。"""
    if close:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        cs = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]
        hull = cv2.convexHull(np.concatenate(cs))
        out.append((int(stats[i, cv2.CC_STAT_AREA]), sum(cv2.contourArea(c) for c in cs) / cv2.contourArea(hull)))
    return out


@pytest.mark.parametrize("seed", [3, 11, 19, 25, 29, 33, 41, 57])
def test_wrinkle_glare_blobs_are_irregular(seed):
    x0, x1, y0, y1 = REGION
    g = img(ThinScene(seed=seed, glare=(REGION,)))[y0:y1, x0:x1]
    big = [s for a, s in _solidities(g >= 250, 4000)]
    assert big and max(big) < 0.80, big
    closed = [s for a, s in _solidities(g >= 250, 4000, close=13)]
    assert closed and max(closed) < 0.80, closed


SOLIDS = {
    "disc 95": (("disc", 800, 1300, 95),),
    "disc 200": (("disc", 800, 1300, 200),),
    "ring 150/80": (("ring", 800, 1300, 150, 80),),
    "rect tilted 10": (("rect", 800, 1300, 420, 260, 10),),
    "band 12 along the bottom": (("rect", 800, 1700 - 6, 800, 12, 0),),
    "band 12 along the left": (("rect", 400 + 6, 1300, 12, 800, 0),),
}


@pytest.mark.parametrize("name", sorted(SOLIDS))
def test_a_solid_bright_object_is_neither_success_nor_fail(name):
    v = judge(ThinScene(seed=26, solids=SOLIDS[name]))
    assert v.result == "unsure", v
    assert v.glare_cells == 0 and v.glare_all > v.solid_px // 256 // 2 and v.solid_px > 0
    assert "规整" in v.reason


def test_a_solid_object_does_not_hide_real_glare():
    v = judge(ThinScene(seed=11, glare=((500, 900, 1000, 1400),), solids=(("disc", 1050, 1550, 90),)))
    assert v.result == "success" and v.glare_cells >= 100 and v.solid_px > 0


def test_solid_limits_switch_the_gate():
    s = ThinScene(seed=26, solids=SOLIDS["disc 200"])
    # 门限放到 1 以上没法写；把 solid_area 写得比这个圆盘大，就不再去掉它
    assert judge(s, limits=tf.ThinLimits(solid_area=200000)).result == "success"
    assert judge(s, limits=tf.ThinLimits(solid_min=0.999)).result == "success"


def test_a_one_pixel_line_is_solid():
    # 一个像素宽的直线凸包面积是 0，也算规整（不分开就成了“十”字，那不规整）
    g = _plain(120, 2, 1.5)
    g[1300, 400:1200] = 255
    g[900:1250, 700] = 255
    v = tf.judge_thin(g, SETUP, tf.ThinLimits(solid_area=300))
    assert v.solid_px == 800 + 350 and v.glare_cells == 0


def test_cells_under_glare_sat_are_not_counted_in_glare_all():
    # 半径 5.5 的亮点放在小格正中：这一格四成左右拍满，不到 glare_sat
    glints = tuple((float(x), float(y), 5.5) for x in range(520, 1100, 120) for y in range(1020, 1600, 120))
    v = judge(ThinScene(seed=16, glints=glints))
    assert v.glare_all == 0


def _bright(g: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = g.copy()
    out[mask] = 255
    return out


def test_known_limit_an_irregular_bright_shape_with_a_hole_counts_as_glare():
    m = np.zeros((2048, 2448), bool)
    m[1000:1160, 500:920] = True
    m[1000:1420, 500:660] = True
    yy, xx = np.mgrid[0:2048, 0:2448]
    m[(xx - 580) ** 2 + (yy - 1080) ** 2 <= 70 ** 2] = False
    v = tf.judge_thin(_bright(img(ThinScene(seed=27)), m), SETUP)
    assert v.solid_px == 0 and v.result == "success"


def test_known_limit_two_squares_touching_at_a_corner_are_one_block():
    # 8 邻接：只在一个角上碰着的两个实心方块是一整块，凸包是六边形，外轮廓面积 ÷ 凸包面积约 0.67，算反光
    m = np.zeros((2048, 2448), bool)
    m[1000:1200, 500:700] = True
    m[1200:1400, 700:900] = True
    v = tf.judge_thin(_bright(img(ThinScene(seed=27)), m), SETUP)
    assert v.solid_px == 0 and v.glare_cells >= 100


# ======== 没起来的画面怎么变都不能判成 success ======== #


def _not_lifted(seed: int):
    rng = np.random.default_rng(1000 + seed)
    w, h = int(rng.integers(640, 960)), int(rng.integers(640, 960))
    x0, y0 = int(rng.integers(260, 2240 - w)), int(rng.integers(210, 1890 - h))
    glints = tuple((float(rng.uniform(x0, x0 + w)), float(rng.uniform(y0, y0 + h)), float(rng.uniform(3, 25)))
                   for _ in range(int(rng.integers(0, 3))))
    solids = ()
    if seed >= 12:
        size = float(rng.uniform(20, 250))
        cx, cy = float(rng.uniform(x0, x0 + w)), float(rng.uniform(y0, y0 + h))
        if seed % 2:
            solids = (("disc", cx, cy, size),)
        else:
            solids = (("rect", cx, cy, 2 * size, 2 * float(rng.uniform(20, 250)), float(rng.uniform(0, 90))),)
    scene = ThinScene(seed=seed, gain=float(rng.uniform(0.8, 1.2)), light_angle=float(rng.uniform(0, 360)),
                      light_ratio=float(rng.uniform(2.5, 3.5)), film_scale=float(rng.uniform(0.5, 0.65)),
                      film_blur=float(rng.uniform(1.0, 1.6)), glints=glints, solids=solids)
    return scene, (x0, x0 + w, y0, y0 + h)


@pytest.mark.parametrize("seed", range(28))
def test_randomized_not_lifted_scenes_are_never_success(seed):
    scene, region = _not_lifted(seed)
    v = tf.judge_thin(render(scene), tf.ThinSetup(region=region))
    assert v.result != "success", (scene, region, v)
    # 半径 25 以内的小亮点最多连成十几格，离 glare_min 很远
    assert v.glare_cells <= 16 and v.bare_cells <= 8
    if not scene.glints and not scene.solids:
        assert v.result == "fail", (scene, region, v)


# ======== 从配置里读 ======== #


def test_setup_from_dict_reads_a_region():
    assert tf.setup_from_dict({"region": [400, 1200, 900, 1700]}) == SETUP


@pytest.mark.parametrize("d", [
    [400, 1200, 900, 1700], {}, {"region": [400, 1200, 900]}, {"region": [1200, 400, 900, 1700]},
    {"region": [400, 1200, 900, 900]}, {"region": [400.5, 1200, 900, 1700]}, {"region": [True, 1200, 900, 1700]},
    {"region": "400,1200,900,1700"}, {"region": [-1, 1200, 900, 1700]}, {"region": [400, 1200, 900, 1700], "regoin": 1},
])
def test_setup_from_dict_rejects_bad_input(d):
    with pytest.raises(tf.ThinError):
        tf.setup_from_dict(d)


def test_limits_from_dict_defaults_and_overrides():
    assert tf.limits_from_dict({}) == tf.ThinLimits()
    lim = tf.limits_from_dict({"glare_min": 150, "bare_grain": 0.13, "flat_med": [10, 190]})
    assert lim.glare_min == 150 and lim.bare_grain == 0.13 and lim.flat_med == (10.0, 190.0)
    assert lim.bare_min == 300


@pytest.mark.parametrize("d", [
    [], {"glare_mn": 100}, {"glare_min": "100"}, {"glare_min": True}, {"glare_min": 0}, {"glare_min": 100.5},
    {"glare_sat": 1.5}, {"glare_sat": 0}, {"flat_med": [200, 8]}, {"flat_med": [8]}, {"flat_frac": 0},
    {"edge_white": 1.2}, {"black_frac": -0.1}, {"min_cells": 2}, {"sat_level": 256}, {"quiet_glare": -1},
    {"bare_crisp": float("nan")}, {"flat_sat": 0.6}, {"solid_area": 0}, {"solid_area": 10.5}, {"solid_min": 0},
    {"solid_min": 1.2}, {"bare_med": -1}, {"bare_med": 256}, {"glare_min": 10 ** 400}, {"bare_crisp": 10 ** 400},
    {"region": 1}, {"solid_close": 13.5}, {"solid_close": float("inf")},
])
def test_limits_from_dict_rejects_bad_input(d):
    with pytest.raises(tf.ThinError):
        tf.limits_from_dict(d)


BOUNDS = {
    "sat_level": (200, 255), "glare_sat": (0.3, 0.9), "glare_blob": (2, 64), "glare_min": (50, None),
    "bare_crisp": (0.8, None), "bare_grain": (0.08, None), "bare_iqr": (0.05, None), "bare_min": (150, None),
    "bare_med": (20, 120), "flat_sat": (0, 0.1), "flat_crisp": (0.5, 1.0), "flat_frac": (0.5, 1),
    "quiet_glare": (0, 20), "quiet_bare": (0, 50), "edge_white": (0.2, 0.9), "edge_sat": (0.9, 1),
    "edge_glare": (0.5, 0.95), "black_med": (1, 40), "black_frac": (0.05, 0.5), "min_cells": (10, 200),
    "solid_area": (256, 8192), "solid_min": (0.6, 0.95), "solid_close": (3, 21),
    # 第二把钥匙（小网络）的门限：配置里写了 model 才用
    "model_min": (0.3, 0.95),
}
INTS = {"sat_level", "glare_blob", "glare_min", "bare_min", "quiet_glare", "quiet_bare", "min_cells", "solid_area", "solid_close"}


def test_every_limit_has_bounds_and_the_defaults_pass_them():
    from dataclasses import asdict, fields

    names = {f.name for f in fields(tf.ThinLimits)} - {"flat_med"}
    assert names == set(BOUNDS)
    d = asdict(tf.ThinLimits())
    d["flat_med"] = list(d["flat_med"])
    assert tf.limits_from_dict(d) == tf.ThinLimits()
    for k, (lo, hi) in BOUNDS.items():
        # bare_crisp 写到下限时 flat_crisp 也要跟着降（flat_crisp <= bare_crisp）
        extra = {"flat_crisp": 0.8} if k == "bare_crisp" else {}
        if lo is not None:
            tf.limits_from_dict({k: lo, **extra})
        if hi is not None:
            tf.limits_from_dict({k: hi, **extra})


def _outside(k, lo, hi):
    step = 1 if k in INTS else 0.001
    out = [lo - step]
    if hi is not None:
        out.append(hi + step)
    return out


@pytest.mark.parametrize("k,v", [(k, v) for k, (lo, hi) in sorted(BOUNDS.items()) for v in _outside(k, lo, hi)]
                         + [("solid_close", 12), ("solid_close", 14), ("solid_close", 23), ("solid_close", 31), ("flat_crisp", 0.95)])
def test_limits_just_outside_their_bounds_are_rejected(k, v):
    extra = {"bare_crisp": 0.9} if (k, v) == ("flat_crisp", 0.95) else {}
    with pytest.raises(tf.ThinError):
        tf.limits_from_dict({k: v, **extra})


def _l_scene(size: int, arm: int, seed: int = 50, **kw):
    """范围是 size 见方，料片的角落在范围里面：白背景沿左边和下边呈 L 形进来，每条臂 arm 个像素宽。"""
    x0, y1 = 400, 1700
    region = (x0, x0 + size, y1 - size, y1)
    return ThinScene(seed=seed, sheet=(x0 + arm, 2250, 200, y1 - arm), **kw), region


@pytest.mark.parametrize("size", [320, 800, 960, 1200])
@pytest.mark.parametrize("arm", [8, 13, 19, 24, 31])
def test_an_l_shaped_background_is_never_success(size, arm):
    scene, region = _l_scene(size, arm)
    v = tf.judge_thin(img(scene), tf.ThinSetup(region=region))
    assert v.result == "unsure", v
    assert "最外一圈" in v.reason or "背景" in v.reason


@pytest.mark.parametrize("size", [320, 800, 1200])
@pytest.mark.parametrize("arm", [8, 20, 31])
def test_an_l_shaped_noisy_background_is_never_success(size, arm):
    scene, region = _l_scene(size, arm, background_low=240)
    v = tf.judge_thin(img(scene), tf.ThinSetup(region=region))
    assert v.result != "success", v


@pytest.mark.parametrize("width", [8, 12, 20, 31, 50, 100, 200])
def test_a_background_band_along_one_side_is_never_success(width):
    v = judge(ThinScene(seed=51, sheet=(400 + width, 2250, 200, 1900)))
    assert v.result == "unsure", v


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_an_8_px_background_band_is_caught_by_the_outermost_ring_on_every_side(side):
    # 8 个像素：最外一圈格子正好一半拍满（是反光的格），往里第二圈一点都没有：必须看的是最外一圈
    x0, x1, y0, y1 = REGION
    sheet = {"left": (x0 + 8, 2250, 200, 1900), "right": (250, x1 - 8, 200, 1900),
             "top": (250, 2250, y0 + 8, 1900), "bottom": (250, 2250, 200, y1 - 8)}[side]
    v = judge(ThinScene(seed=61, sheet=sheet))
    assert v.result == "unsure" and "最外一圈" in v.reason, v


def test_wrinkle_glare_touching_most_of_one_side_is_still_success():
    v = judge(ThinScene(seed=52, glare=((400, 800, 1000, 1480),)))
    assert v.result == "success", v


def _with(g: np.ndarray, patch: np.ndarray, x0: int, y0: int) -> np.ndarray:
    out = g.copy()
    h, w = patch.shape
    keep = patch >= 0
    out[y0:y0 + h, x0:x0 + w][keep] = patch[keep]
    return out


FILM = ThinScene(seed=53)


@pytest.mark.parametrize("line,pitch", [(1, 25), (2, 33), (3, 46), (1, 46), (3, 25)])
def test_a_bright_rectangle_cut_by_thin_dark_lines_is_neither_success_nor_fail(line, pitch):
    patch = np.full((300, 420), 255, np.int32)
    for t in range(pitch, 300, pitch):
        patch[t:t + line, :] = 100
    for t in range(pitch, 420, pitch):
        patch[:, t:t + line] = 100
    v = tf.judge_thin(_with(img(FILM), patch, 600, 1150), SETUP)
    assert v.result == "unsure" and v.solid_px > 0, v
    assert v.solid_px == int((patch == 255).sum()), v


DISCS_XFAIL = pytest.mark.xfail(strict=True, reason="做不到（solid_close 13）：13 个像素的圆闭运算连不上 10 个像素的缝，"
                                                     "半径 12 到 18 的小圆之间隔 10 个像素时还是一个个分开的小块（每个不到 solid_area），算反光")


@pytest.mark.parametrize("r,gap", [(12, 2), (12, 6), (12, 9), (18, 6), (24, 2), (24, 10), pytest.param(12, 10, marks=DISCS_XFAIL),
                                   pytest.param(14, 10, marks=DISCS_XFAIL), pytest.param(18, 10, marks=DISCS_XFAIL)])
def test_a_cluster_of_small_bright_discs_is_neither_success_nor_fail(r, gap):
    patch = np.full((420, 420), -1, np.int32)
    step = 2 * r + gap
    for cy in range(r, 420 - r, step):
        for cx in range(r, 420 - r, step):
            cv2.circle(patch, (cx, cy), r, 255, -1)
    v = tf.judge_thin(_with(img(FILM), patch, 590, 1090), SETUP)
    assert v.result == "unsure" and v.solid_px > 0, v


@pytest.mark.parametrize("mean,sigma", [(247, 5), (248, 4), (249, 4), (250, 5), (251, 4), (251, 5)])
def test_a_large_disc_just_at_saturation_with_noise_is_neither_success_nor_fail(mean, sigma):
    rng = np.random.default_rng(54)
    g = img(FILM).copy()
    yy, xx = np.mgrid[0:2048, 0:2448]
    disc = (xx - 800) ** 2 + (yy - 1300) ** 2 <= 200 ** 2
    g[disc] = np.clip(np.rint(mean + sigma * rng.standard_normal(int(disc.sum()))), 0, 255).astype(np.uint8)
    v = tf.judge_thin(g, SETUP)
    assert v.result == "unsure" and v.solid_px > 0, v


@pytest.mark.parametrize("mean", [250, 251])
def test_a_one_sided_textured_band_at_saturation_is_not_success(mean):
    rng = np.random.default_rng(55)
    g = img(FILM).copy()
    band = cv2.GaussianBlur(rng.standard_normal((800, 100)).astype(np.float32), (0, 0), 1.0)
    band = mean + 2.0 * band / band.std()
    g[900:1700, 400:500] = np.clip(np.rint(band), 0, 255).astype(np.uint8)
    v = tf.judge_thin(g, SETUP)
    assert v.result == "unsure", v
    # 边上的反光格（edge_glare）先挡住；不靠它时规整亮块那一关也挡得住
    assert "左边最外一圈" in v.reason
    w = tf.judge_thin(g, SETUP, tf.ThinLimits(edge_glare=1.0))
    assert w.result == "unsure" and w.solid_px > 0, w


@pytest.mark.parametrize("seed", [3, 11, 19, 25])
def test_known_limit_very_dense_wrinkle_glare_is_unsure_not_fail(seed):
    v = judge(ThinScene(seed=seed, glare=((500, 900, 1000, 1400),), glare_cover=0.75))
    assert v.result == "unsure" and v.solid_px > 0 and v.glare_all > 100, v


def _sat(g: np.ndarray, draw) -> np.ndarray:
    """在 g 上画拍满的东西：draw(layer) 往一张 uint8 的空图上画 1。"""
    layer = np.zeros(g.shape, np.uint8)
    draw(layer)
    out = g.copy()
    out[layer > 0] = 255
    return out


def _neither(v):
    assert v.result == "unsure" and v.solid_px > 0, v


@pytest.mark.parametrize("r,line,gap", [(90, 1, 2), (90, 3, 12), (140, 2, 6), (200, 1, 12), (200, 3, 2)])
def test_a_disc_with_a_thin_line_nearby_is_neither_success_nor_fail(r, line, gap):
    def draw(m):
        cv2.circle(m, (800, 1300), r, 1, -1)
        x = 800 + r + gap
        m[920:1680, x:x + line] = 1
    _neither(tf.judge_thin(_sat(img(FILM), draw), SETUP))


@pytest.mark.parametrize("gap", [2, 6, 11])
def test_a_rotated_rectangle_with_a_parallel_line_is_neither_success_nor_fail(gap):
    def draw(m):
        box = ((780.0, 1300.0), (300.0, 160.0), 20.0)
        cv2.fillPoly(m, [np.round(cv2.boxPoints(box)).astype(np.int32)], 1)
        # 和长边平行、隔 gap 个像素的一条 2 个像素宽的线
        far = ((780.0, 1300.0), (300.0, 160.0 + 2 * (gap + 1)), 20.0)
        p = np.round(cv2.boxPoints(far)).astype(np.int32)
        cv2.line(m, tuple(int(v) for v in p[0]), tuple(int(v) for v in p[1]), 1, 2)
    _neither(tf.judge_thin(_sat(img(FILM), draw), SETUP))


@pytest.mark.parametrize("gap", [2, 4, 6])
def test_three_discs_in_an_l_are_neither_success_nor_fail(gap):
    r = 95

    def draw(m):
        step = 2 * r + gap
        for cx, cy in ((650, 1150), (650, 1150 + step), (650 + step, 1150 + step)):
            cv2.circle(m, (cx, cy), r, 1, -1)
    _neither(tf.judge_thin(_sat(img(FILM), draw), SETUP))


@pytest.mark.parametrize("n,gap", [(12, 3), (18, 8), (24, 5)])
def test_a_disc_ringed_by_small_glints_is_neither_success_nor_fail(n, gap):
    r = 150

    def draw(m):
        cv2.circle(m, (800, 1300), r, 1, -1)
        for k in range(n):
            a = 2 * np.pi * k / n
            d = r + gap + 4
            cv2.circle(m, (int(round(800 + d * np.cos(a))), int(round(1300 + d * np.sin(a)))), 4, 1, -1)
    _neither(tf.judge_thin(_sat(img(FILM), draw), SETUP))


def _regular_scene(seed: int) -> np.ndarray:
    """平的膜 + 1 到 3 个规整的亮东西（圆盘、转过的长方形）+ 0 到 3 个挨着它们的小亮东西（细线、小亮点）。"""
    rng = np.random.default_rng(4000 + seed)
    def draw(m):
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = int(rng.integers(560, 1040)), int(rng.integers(1060, 1540))
            if rng.random() < 0.5:
                r = int(rng.integers(40, 160))
                cv2.circle(m, (cx, cy), r, 1, -1)
                reach = r
            else:
                w, h = int(rng.integers(80, 300)), int(rng.integers(60, 200))
                box = ((float(cx), float(cy)), (float(w), float(h)), float(rng.uniform(0, 90)))
                cv2.fillPoly(m, [np.round(cv2.boxPoints(box)).astype(np.int32)], 1)
                reach = max(w, h) // 2
            for _ in range(int(rng.integers(0, 4))):
                a, d = rng.uniform(0, 2 * np.pi), reach + int(rng.integers(2, 14))
                px, py = int(cx + d * np.cos(a)), int(cy + d * np.sin(a))
                if rng.random() < 0.5:
                    cv2.circle(m, (px, py), int(rng.integers(2, 7)), 1, -1)
                else:
                    cv2.line(m, (px - 60, py), (px + 60, py), 1, int(rng.integers(1, 4)))
    return _sat(img(ThinScene(seed=seed % 4 + 70)), draw)


@pytest.mark.parametrize("seed", range(24))
def test_the_union_of_raw_and_closed_solid_blobs_excludes_at_least_as_much_as_either(seed):
    g = _regular_scene(seed)
    union = tf.judge_thin(g, SETUP)
    raw = tf.judge_thin(g, SETUP, tf.ThinLimits(solid_close=0))
    x0, x1, y0, y1 = REGION
    sat_px = g[y0:y1, x0:x1] >= 250
    closed = cv2.morphologyEx(sat_px.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    closed_only = int((tf._solid_components(closed, 2048, 0.85) & sat_px).sum())
    assert union.solid_px >= raw.solid_px and union.solid_px >= closed_only
    assert union.glare_cells <= raw.glare_cells
    # 亮东西互相压着、或者线插进亮东西里时，两种看法都会判 success（已知的极限，见“压在一起的两个方块”）；
    # 这里只要求并集不比只看原图多出 success
    assert union.result != "success" or raw.result == "success", union


def _lines(g: np.ndarray, rows, delta: int, vertical=()) -> np.ndarray:
    out = g.astype(np.int32)
    x0, x1, y0, y1 = REGION
    for y in rows:
        out[y, x0:x1] += delta
    for x in vertical:
        out[y0:y1, x] += delta
    return np.clip(out, 0, 255).astype(np.uint8)


LINES_XFAIL = pytest.mark.xfail(strict=True, reason="做不到：减去 5×5 平均以后，一条线上下各 2 行是 −Δ/5 的晕，占一格像素的 25%，"
                                            "正好挪得动第 25 百分位；线上的格 grain_iqr 中位 0.083 到 0.135，过得了 0.08")


@pytest.mark.parametrize("n,delta", [(5, 120), (5, -120), (8, 80), (8, -80), pytest.param(12, 50, marks=LINES_XFAIL),
                                     pytest.param(12, 120, marks=LINES_XFAIL), pytest.param(12, -50, marks=LINES_XFAIL)])
def test_full_length_thin_lines_on_flat_film_are_not_bare_layer(n, delta):
    rng = np.random.default_rng(56 + n)
    rows = sorted(int(r) for r in rng.choice(np.arange(905, 1695), n, replace=False))
    v = tf.judge_thin(_lines(img(FILM), rows, delta), SETUP)
    assert v.result != "success" and v.bare_cells < 300, v


@LINES_XFAIL
@pytest.mark.parametrize("delta", [70, -70, 120])
def test_a_grid_of_thin_lines_on_flat_film_is_not_bare_layer(delta):
    v = tf.judge_thin(_lines(img(FILM), range(930, 1700, 70), delta, vertical=range(430, 1200, 70)), SETUP)
    assert v.result != "success" and v.bare_cells < 300, v


@LINES_XFAIL
@pytest.mark.parametrize("seed", [57, 58, 59])
def test_random_scratches_on_flat_film_are_not_bare_layer(seed):
    rng = np.random.default_rng(seed)
    g = img(FILM).astype(np.int32)
    layer = np.zeros_like(g)
    for _ in range(40):
        x, y = int(rng.integers(400, 1200)), int(rng.integers(900, 1700))
        a, n = rng.uniform(0, np.pi), int(rng.integers(100, 400))
        cv2.line(layer, (x, y), (int(x + n * np.cos(a)), int(y + n * np.sin(a))), int(rng.choice([-1, 1]) * rng.integers(50, 121)), 1)
    v = tf.judge_thin(np.clip(g + layer, 0, 255).astype(np.uint8), SETUP)
    assert v.result != "success" and v.bare_cells < 300, v


def test_bare_iqr_costs_at_most_3_percent_of_the_bare_cells():
    g = img(ThinScene(seed=12, bare=((450, 1150, 950, 1650),)))
    without = tf.judge_thin(g, SETUP, tf.ThinLimits(bare_iqr=0.0))
    with_iqr = tf.judge_thin(g, SETUP)
    assert with_iqr.result == "success"
    assert with_iqr.bare_cells >= 0.97 * without.bare_cells, (with_iqr.bare_cells, without.bare_cells)


def test_bare_med_default_is_35():
    assert tf.ThinLimits().bare_med == 35
    # 灯很暗的料层（中位灰度 25 到 35 之间）：默认不算露着，bare_med 写 25 时算
    g = img(ThinScene(seed=60, level=30, light_ratio=1.0, bare=(REGION,)))
    x0, x1, y0, y1 = REGION
    med = tf.cell_features(g[y0:y1, x0:x1])["med"]
    assert 25 <= np.median(med) < 35
    assert tf.judge_thin(g, SETUP).bare_cells < tf.judge_thin(g, SETUP, tf.ThinLimits(bare_med=25)).bare_cells


def test_onsite_thinfilm_is_an_identical_copy():
    src = (ROOT / "src" / "wr" / "thinfilm.py").read_bytes()
    assert (ROOT / "scripts" / "onsite" / "thinfilm.py").read_bytes() == src
