"""Dark backdrop: borderline lifts that a person counts as lifted. Synthetic pictures and hand-written
measuring points only.

Two edges with some twenty pixels of gap count; so does film pulled askew, with a wide gap at the top,
a narrow one on the left and an almost black layer.
"""

import math

import cv2
import numpy as np
import pytest

import corner_world
from corner_world import Scene, render
from wr import cornergap as cg

DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
SETUP = cg.Setup(backdrop="dark", left_rows=(900, 1090), left_cols=(1030, 1140), top_cols=(1100, 1560), top_rows=(800, 960),
                 corner_box=(1030, 1140, 840, 970), length=440)
# 这个工位的门限（示例配置里写的）：间隔 15 个像素以上算露出，11 以下算没有；每条边要露出 80 个像素长。
LIMITS = cg.Limits(min_len=80.0, ok_width=15.0, ng_width=11.0, one_width=40.0)
YY, XX = np.mgrid[0:2048, 0:2448].astype(np.float32)


def scene(**kw):
    return Scene(**{**DARK, **kw})


def samples(text, start=12, step=4):
    out = []
    for i, word in enumerate(text.split()):
        valid = not word.endswith("x")
        out.append(cg.Sample(float(start + i * step), float(word.rstrip("x")), valid, 0.0))
    return out


@pytest.fixture(scope="module")
def model(film_onnx):
    return cg.FilmModel(film_onnx)


# ======== 每条边露出了多长：靠角的那一段在另一条边的间隔里 ======== #

# Invented readings: a number is a gap width in pixels, "x" marks a point that does not count.
RAMP = [f"{w}x" for w in range(320, 30, -15)]
LEFT_ASKEW = " ".join(["520x"] * 3 + RAMP + ["20"] * 14 + ["520x"] * 3)
TOP_ASKEW = " ".join(["280x"] * 4 + [str(110 - i) for i in range(28)])
LEFT_OFF = " ".join(["520x"] * 2 + RAMP + ["18x"] + ["1"] * 14 + ["520x"] * 3)  # the edge line is off, its own gap cannot be measured
LEFT_NARROW = " ".join(["190x", "160x", "130x", "90x", "45x"] + ["30"] * 30 + ["520x"])  # some thirty pixels on both edges
TOP_NARROW = " ".join(["310x"] * 5 + ["33"] * 30)
LEFT_FLAT = " ".join(["2"] * 30 + ["10x"] + ["2"] * 5 + ["30x", "60x", "90x", "120x", "150x"] + ["520x"] * 6)
TOP_FLAT = " ".join(["9"] * 6 + ["5"] * 12 + ["1"] * 20 + ["200", "210", "220"])


def exposed(a, b):
    return cg._exposed(samples(a), samples(b), LIMITS, 4)


def test_narrow_left_gap_below_a_wide_top_gap_counts_from_the_corner():
    assert exposed(LEFT_ASKEW, TOP_ASKEW) >= 140   # 从角一直到左边间隔的尽头
    assert exposed(TOP_ASKEW, LEFT_ASKEW) >= 100


def test_left_edge_inside_a_wide_top_gap_counts_even_when_its_own_gap_is_not_measured():
    assert 80 <= exposed(LEFT_OFF, TOP_ASKEW) <= 100   # 只有上边间隔盖住的那一段


def test_gaps_of_thirty_pixels_on_both_edges_are_long_enough():
    assert exposed(LEFT_NARROW, TOP_NARROW) >= 120 and exposed(TOP_NARROW, LEFT_NARROW) >= 100


def test_film_at_the_edge_near_the_corner_is_not_bridged_by_far_away_readings():
    # 靠角的量测点明明白白是“没有间隔”：远处再宽的读数也不能算成从角开始露出。
    assert exposed(LEFT_FLAT, TOP_FLAT) <= 12 and exposed(TOP_FLAT, LEFT_FLAT) <= 12


def test_a_top_gap_narrower_than_min_len_does_not_cover_enough_of_the_left_edge():
    top = " ".join(["60"] * 40)
    left = " ".join(["300x"] * 12 + ["2"] * 30)
    assert exposed(left, top) < LIMITS.min_len


def test_cover_stops_at_the_first_narrow_reading_from_the_corner():
    assert cg._corner_width(samples("10 40 40 40 40"), 15.0, 4) == 0.0
    assert cg._corner_width(samples("520x 40 40 40"), 15.0, 4) == 40.0


def test_cover_is_no_wider_than_any_reading_on_the_way_to_it():
    # 靠角的读数是虚的二十个像素，后面才有三个又宽又算数的：盖住的宽度按窄的算。
    assert cg._corner_width(samples("20x 20x 20x 300 300 300"), 15.0, 4) == 20.0


def test_readings_that_do_not_count_are_only_accepted_inside_the_other_gap():
    # 上边的间隔在角附近 40 个像素宽；左边的读数全是“深色一直没有结束”：只有上边间隔盖住的那一段算露出。
    left = " ".join(["520x"] * 40)
    assert exposed(left, "40 40 40 40 40 40") == 36   # 12、16 … 44：九个量测点


# ======== 整张图 ======== #


@pytest.mark.parametrize("layer", ["mixed", "streaky"])
@pytest.mark.parametrize("band", [20, 27, 34])
def test_small_lift_with_a_visible_layer_is_success(band, layer):
    v = cg.judge(render(scene(band_left=band, band_top=band, layer=layer)), SETUP, LIMITS)
    assert v.result == "success" and "细纹" in v.reason, (v.reason, v.left_len, v.top_len, v.fine)


def test_skewed_pull_with_an_unlit_layer_is_success():
    v = cg.judge(render(scene(band_left=20, band_top=110, band_len=300, layer="dim")), SETUP, LIMITS)
    assert v.result == "success" and "没有被照亮" in v.reason, (v.reason, v.left_len, v.top_len, v.fine, v.plain, v.edge)
    assert v.fine < LIMITS.fine_frac and v.plain <= LIMITS.grey_frac and v.edge >= LIMITS.edge_frac
    assert v.uneven >= LIMITS.uneven


def test_unlit_layer_in_gaps_too_narrow_to_compare_is_unsure_and_says_so():
    # 深浅不匀要在离间隔四周 14 个像素以上的小格里看：两条边都只有三十个像素宽时一格也放不下。
    v = cg.judge(render(scene(band_left=30, band_top=30, band_len=300, layer="dim", seed=1)), SETUP, LIMITS)
    assert v.result == "unsure" and "太窄" in v.reason and "深浅" in v.reason and "均匀" not in v.reason, v.reason


def test_flat_film_is_fail_with_the_station_limits(model):
    for kw in ({}, {"corner": (1062.0, 912.0), "tilt_left": 0.5, "tilt_top": -1.5}, {"corner": (1100.0, 880.0), "tilt_left": 3.5, "tilt_top": -6.5}):
        img = render(scene(**kw))
        assert cg.judge(img, SETUP, LIMITS).result == "fail"
        assert cg.judge(img, SETUP, LIMITS, model=model).result == "fail"


def test_top_gap_alone_needs_to_be_wider_than_min_len(model):
    from dataclasses import replace
    off = replace(LIMITS, one_width=0.0)
    for layer in ("mixed", "dim"):
        img = render(scene(band_left=0, band_top=60, band_len=300, layer=layer))
        assert cg.judge(img, SETUP, off).result != "success"
        assert cg.judge(img, SETUP, off, model=model).result != "success"
    img = render(scene(band_left=0, band_top=60, band_len=300, layer="dim"))
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    assert cg.judge(img, SETUP, LIMITS, model=model).result != "success"


# ======== 暗的间隔：要看得见料片自己的边一直到角上 ======== #


@pytest.mark.parametrize("kw", [
    dict(corner=(1060.0, 875.0), arm_below=210.0, pull_in=150.0, pull_len=150.0),
    dict(corner=(1075.0, 865.0), arm_below=210.0, pull_in=120.0, pull_len=150.0),
    dict(corner=(1058.0, 884.0), tilt_left=3.4, tilt_top=-5.7, arm_below=191.0, pull_in=132.5, pull_len=142.0, seed=94),
])
def test_corner_pulled_in_over_a_black_background_is_not_success(monkeypatch, model, kw):
    monkeypatch.setattr(corner_world, "PAD_GREY", corner_world.DARK_GREY)
    img = render(scene(**kw))
    for m in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=m)
        assert v.result != "success", (v.reason, v.left_len, v.top_len, v.fine, v.plain, v.edge)


@pytest.mark.parametrize("grey", [10, 30])
def test_plain_object_in_focus_over_the_corner_is_not_success(model, grey):
    s = scene(corner=(1080.0, 890.0), arm_below=200.0)
    disc = np.zeros((2048, 2448), np.float32)
    cv2.circle(disc, (1130, 940), 90, 1.0, -1)
    m = cv2.GaussianBlur(disc, (0, 0), 3.0)
    img = np.clip(np.rint(render(s).astype(np.float32) * (1 - m) + grey * m), 0, 255).astype(np.uint8)
    for mdl in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=mdl)
        assert v.result != "success", (v.reason, v.fine, v.plain, v.edge)


# ======== 暗的间隔：深浅要不匀 ======== #


def sheet_distances(s):
    """每个像素离料片左边缘、上边缘多远（像素，向里为正）。"""
    dl = XX - (s.corner[0] + math.tan(math.radians(s.tilt_left)) * (YY - s.corner[1]))
    dt = YY - (s.corner[1] + math.tan(math.radians(s.tilt_top)) * (XX - s.corner[0]))
    return dl, dt


@pytest.mark.parametrize("grey", [5, 12, 18])
def test_even_dark_plate_behind_the_sheet_with_parallel_edges_is_not_success(model, grey):
    # 料片后面有一个暗的东西，两条边都和料片的边平行、在外侧 45 个像素：找边会找到它的边上。
    s = scene()
    dl, dt = sheet_distances(s)
    img = np.where(((dl >= -45) & (dt >= -45)) & ((dl < 0) | (dt < 0)), np.uint8(grey), render(s))
    for m in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=m)
        assert v.result != "success", (v.reason, v.fine, v.plain, v.edge, v.uneven)


@pytest.mark.parametrize("grey", [5, 8, 12, 18])
@pytest.mark.parametrize("noise", [0.0, 2.5])
def test_even_dark_block_in_focus_over_the_corner_is_not_success(model, grey, noise):
    # 一个边界清楚的暗色方块压在角上，两条边和料片的边平行、伸到料片外面 30 个像素。带不带相机那样的噪声都一样。
    s = scene()
    dl, dt = sheet_distances(s)
    block = np.clip(grey + np.random.default_rng(1).normal(0, noise, XX.shape), 0, 255).astype(np.uint8)
    img = np.where((dl >= -30) & (dt >= -30) & (dl < 170) & (dt < 170), block, render(s))
    for m in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=m)
        assert v.result != "success", (v.reason, v.fine, v.plain, v.edge, v.uneven)


def test_even_dark_gap_says_so():
    s = scene()
    dl, dt = sheet_distances(s)
    v = cg.judge(np.where((dl >= -30) & (dt >= -30) & (dl < 170) & (dt < 170), np.uint8(12), render(s)), SETUP, LIMITS)
    assert v.left_len >= LIMITS.min_len and v.top_len >= LIMITS.min_len   # 走到了“确认是料层”这一步
    assert v.result == "unsure" and "均匀" in v.reason and v.uneven < LIMITS.uneven, (v.reason, v.uneven)


# ======== 料片外面紧贴着别的东西 ======== #


@pytest.mark.parametrize("d_left,d_top,grey,sigma", [
    (18, 18, 250, 0), (18, 18, 120, 2), (24, 18, 250, 0), (30, 24, 120, 2), (30, 20, 50, 0),
    (45, 30, 250, 6), (60, 20, 250, 6), (45, 45, 50, 6), (60, 30, 250, 0),
    (45, 30, 250, 8), (60, 30, 120, 12), (60, 45, 120, 16), (75, 45, 250, 10),
])
def test_bright_thing_just_outside_both_edges_is_not_success(model, d_left, d_top, grey, sigma):
    s = scene()
    m = ((XX < s.corner[0] - d_left) | (YY < s.corner[1] - d_top)).astype(np.float32)
    if sigma:
        m = cv2.GaussianBlur(m, (0, 0), sigma)
    img = np.clip(np.rint(render(s).astype(np.float32) * (1 - m) + grey * m), 0, 255).astype(np.uint8)
    for mdl in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=mdl)
        assert v.result != "success", (v.reason, v.left_len, v.top_len, v.fine, v.plain, v.uneven, v.edge)


# ======== 压在角上的阴影 ======== #


@pytest.mark.parametrize("sigma", [3, 4])
def test_dark_uneven_shadow_with_a_soft_border_over_the_corner_is_not_success(model, sigma):
    # 膜平着，角上压着一块两百个像素见方的阴影：只剩 8% 的光、深浅不匀，阴影的边界有几个像素虚。
    # 料片自己的边看得见（清楚），阴影里是暗的、深浅不匀；只有“膜的边”（其实是阴影的边界）是虚的。
    s = scene()
    d_left = XX - (s.corner[0] + math.tan(math.radians(s.tilt_left)) * (YY - s.corner[1]))
    d_top = YY - (s.corner[1] + math.tan(math.radians(s.tilt_top)) * (XX - s.corner[0]))
    field = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, XX.shape).astype(np.float32), (0, 0), 25.0)
    light = np.clip(0.08 * (1 + 0.4 * field / float(field.std())), 0, 1)
    m = cv2.GaussianBlur(((d_left < 200) & (d_top < 200)).astype(np.float32), (0, 0), sigma)
    img = np.clip(np.rint(render(s).astype(np.float32) * (1 - m * (1 - light))), 0, 255).astype(np.uint8)
    for mdl in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=mdl)
        assert v.result != "success", (v.reason, v.left_len, v.top_len, v.fine, v.plain, v.uneven, v.edge)
    if sigma == 3:
        # 边界再虚一点，量测点本身就不算数了，到不了这一步。
        assert "膜的边又是虚的" in cg.judge(img, SETUP, LIMITS).reason


# ======== 间隔里的小格、确认的每一条：手工摆的间隔 ======== #

# 左边缘 x = 1000，上边缘 y = 900，角在 (1000, 900)；两条边上各四十个量测点。


def handmade(left_w, top_w, n=40):
    left, top = cg.Line(0.0, 1000.0, 50, 50), cg.Line(0.0, 900.0, 50, 50)
    left_s = [cg.Sample(12.0 + 4 * i, float(left_w), True, 30.0) for i in range(n)]
    top_s = [cg.Sample(12.0 + 4 * i, float(top_w), True, 30.0) for i in range(n)]
    return left, top, left_s, top_s


def confirm(g, left, top, left_s, top_s):
    base = dict(corner=(1000.0, 900.0), left_len=160.0, top_len=160.0, left=left, top=top)
    return cg._confirm_dark(g.astype(np.float32), left, top, left_s, top_s, SETUP, LIMITS, base)


def ripple():
    """暗的、深浅不匀、没有细纹的一片（8 到 18）；两条边各 60 个像素的间隔里面是膜（150）。"""
    g = np.float32(13) + 2.5 * np.sin(XX / 9.0) + 2.5 * np.sin(YY / 7.0)
    g[(XX >= 1060) & (YY >= 960)] = 150.0
    return g


def test_gap_cells_keep_their_distance_from_every_boundary_of_the_gap():
    left, top, left_s, top_s = handmade(24, 60)
    mask = cg._gap_mask((2048, 2448), left, top, left_s, top_s, SETUP, LIMITS)

    def far_from_the_boundary(trim):
        return cv2.erode(mask, np.ones((2 * trim + 1, 2 * trim + 1), np.uint8)) == 1

    # 离间隔那一块的边界不到 CELL_TRIM 的像素涂成 100：留下来的小格里一个也不能有。
    g = np.where(far_from_the_boundary(cg.CELL_TRIM), 0, 100).astype(np.float32)
    cells, _, deep = cg._gap_cells(g, left, top, left_s, top_s, SETUP, LIMITS)
    assert len(cells) > 100 and cells.max() == 0
    # “深处”的小格离边界至少 UNEVEN_TRIM；别的小格都有像素比这近。
    g = np.where(far_from_the_boundary(cg.UNEVEN_TRIM), 0, 100).astype(np.float32)
    cells, _, deep = cg._gap_cells(g, left, top, left_s, top_s, SETUP, LIMITS)
    assert deep.sum() >= 20 and (~deep).sum() >= 20
    assert cells[deep].max() == 0 and (cells[~deep].max(axis=1) == 100).all()


def test_dark_cell_with_a_little_noise_is_not_a_fine_line():
    cells = np.full((1, 64), 5.0, np.float32)
    cells[0, :16] = 12.0
    is_fine, is_dark, level = cg._cell_kinds(cells, cells - 5.0, LIMITS.lit_level)
    assert not is_fine[0] and is_dark[0] and level[0] == 12.0


def test_plain_grey_inside_an_even_black_gap_does_not_count_as_uneven():
    left, top, left_s, top_s = handmade(60, 60)
    g = np.full((2048, 2448), 5.0, np.float32)
    g[:, 1130:] = 50.0
    v = confirm(g, left, top, left_s, top_s)
    assert 0.05 < v.plain <= LIMITS.grey_frac, v.plain
    assert v.result == "unsure" and "均匀" in v.reason and v.uneven == 0.0, (v.reason, v.uneven)


def test_sheet_edge_seen_on_the_left_line_alone_is_enough():
    left, top, left_s, top_s = handmade(60, 60)
    g = ripple()
    g[:, :1000] = 40.0
    v = confirm(g, left, top, left_s, top_s)
    assert v.result == "success" and "没有被照亮" in v.reason and v.edge >= 0.9, (v.reason, v.uneven, v.edge)
    assert cg._edge_seen(g, left, 912.0, 120.0, True) >= 0.9
    assert cg._edge_seen(g, top, 1012.0, 120.0, False) == 0.0
    # 线放偏十个像素就看不见了。
    assert cg._edge_seen(g, cg.Line(0.0, 1010.0, 50, 50), 912.0, 120.0, True) == 0.0


@pytest.mark.parametrize("sigma", [4, 8, 12])
def test_blurred_edge_on_the_line_is_not_the_sheet_edge(sigma):
    # 同一张画面，线外面那块灰的边是虚的：料片自己的边在焦内，虚的不算。
    left, top, left_s, top_s = handmade(60, 60)
    step = cv2.GaussianBlur((XX < 1000).astype(np.float32), (0, 0), sigma)
    g = ripple() * (1 - step) + 120.0 * step
    assert cg._edge_seen(g.astype(np.float32), left, 912.0, 120.0, True) <= 0.1
    v = confirm(g, left, top, left_s, top_s)
    assert v.result == "unsure" and "看不见料片自己那条清楚的边" in v.reason, v.reason


@pytest.mark.parametrize("sigma,ok", [(0, True), (1.5, True), (3, False), (6, False)])
def test_film_boundary_of_the_gap_has_to_be_crisp_too(sigma, ok):
    # 料片的边清楚、间隔里暗而不匀，只有间隔里侧那条“膜的边”虚实不同：虚的更像压在膜上的阴影。
    left, top, left_s, top_s = handmade(60, 60)
    g = ripple()
    film = ((XX >= 1060) & (YY >= 960)).astype(np.float32)
    film = cv2.GaussianBlur(film, (0, 0), sigma) if sigma else film
    g = (np.float32(13) + 2.5 * np.sin(XX / 9.0) + 2.5 * np.sin(YY / 7.0)) * (1 - film) + 150.0 * film
    g[:, :1000] = 40.0
    v = confirm(g, left, top, left_s, top_s)
    assert (v.result == "success") == ok, (v.reason, v.uneven, v.edge)
    assert ok or "膜的边又是虚的" in v.reason


def test_limits_for_the_new_checks_are_validated():
    for bad in (dict(grey_frac=0.0), dict(grey_frac=1.5), dict(edge_frac=0.0), dict(edge_frac=1.2), dict(uneven=0.0), dict(uneven=1.5)):
        with pytest.raises(cg.GapError):
            cg.limits_from_dict(bad)
    lim = cg.limits_from_dict({"grey_frac": 0.3, "edge_frac": 0.4, "uneven": 0.2})
    assert (lim.grey_frac, lim.edge_frac, lim.uneven) == (0.3, 0.4, 0.2)
