"""Dark backdrop: is the gap really the sheet layer? Either it shows fine texture, or it is dark and the
sheet's own edge is visible. Synthetic pictures only.

In these scenes the film did not lift, but a rule that only asks "is something in the gap brighter
than the background" would accept them.
"""

import math

import cv2
import numpy as np
import pytest

from corner_world import FILM, Scene, render, render_labels
from wr import cornergap as cg

DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
SETUP = cg.Setup(backdrop="dark", left_rows=(900, 1090), left_cols=(1030, 1140), top_cols=(1100, 1560), top_rows=(800, 960),
                 corner_box=(1030, 1140, 840, 970), length=440)
LIMITS = cg.Limits(min_len=80.0, ok_width=15.0, ng_width=11.0, one_width=40.0)
YY, XX = np.mgrid[0:2048, 0:2448].astype(np.float32)


def scene(**kw):
    return Scene(**{**DARK, **kw})


def u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def paste(img, mask, grey, sigma):
    """在画面上盖一个灰度均匀的不透明物体，边界是 sigma 个像素的虚边。"""
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma) if sigma > 0 else mask.astype(np.float32)
    return u8(img.astype(np.float32) * (1 - m) + grey * m)


def inside(s):
    """每个像素离料片左边缘、上边缘多远（像素，向里为正）。"""
    dl = XX - (s.corner[0] + math.tan(math.radians(s.tilt_left)) * (YY - s.corner[1]))
    dt = YY - (s.corner[1] + math.tan(math.radians(s.tilt_top)) * (XX - s.corner[0]))
    return dl, dt


@pytest.fixture(scope="module")
def model(film_onnx):
    return cg.FilmModel(film_onnx)


def not_success(img, model):
    for m in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=m)
        assert v.result != "success", (v.reason, v.left_len, v.top_len, v.lit, v.fine)


# ======== 膜没有起来，间隔里是别的东西 ======== #


@pytest.mark.parametrize("kw", [
    dict(corner=(1060.0, 875.0), arm_below=210.0, pull_in=150.0, pull_len=150.0),
    dict(corner=(1075.0, 865.0), arm_below=210.0, pull_in=120.0, pull_len=150.0),
    dict(corner=(1058.0, 884.0), tilt_left=3.4, tilt_top=-5.7, arm_below=191.0, pull_in=132.5, pull_len=142.0, seed=94),
])
def test_corner_pulled_in_shows_the_pad_not_the_layer(model, kw):
    not_success(render(scene(**kw)), model)


def test_corner_cut_off_diagonally_shows_the_pad_not_the_layer(model):
    s = scene(corner=(1075.0, 865.0), arm_below=200.0)
    dl, dt = inside(s)
    bare = render(Scene(**{**s.__dict__, "sheet": False}))
    not_success(np.where((dl >= 0) & (dt >= 0) & (dl + dt < 145), bare, render(s)), model)


@pytest.mark.parametrize("grey", [24, 40])
def test_plain_plate_with_edges_parallel_to_the_sheet_is_not_the_layer(model, grey):
    # 料片后面有一块灰色的板，它的两条边和料片的边平行、在外侧 45 个像素：找边会找到板的边上去。
    s = scene()
    dl, dt = inside(s)
    img = render(s)
    not_success(np.where(((dl >= -45) & (dt >= -45)) & ((dl < 0) | (dt < 0)), np.uint8(grey), img), model)


def test_film_darker_than_the_dark_limit_is_not_the_layer(model):
    # 膜比 setup.dark 还暗时，整片膜都算“深色”；一个边界清楚的浅色物体让深色段有了尽头。
    s = scene(corner=(1075.0, 890.0), tilt_top=-4.0, arm_below=200.0, film=80)
    block = np.zeros((2048, 2448), np.uint8)
    cv2.rectangle(block, (1305, 990), (1505, 1150), 1, -1)
    not_success(paste(render(s), block, 150.0, 3.0), model)


def test_dark_film_with_a_bright_crease_is_not_the_layer(model):
    s = scene(film=80)
    crease = np.zeros((2048, 2448), np.float32)
    cv2.line(crease, (1290, 920), (1090, 1120), 1.0, 6)
    img = render(s).astype(np.float32)
    not_success(u8(np.where(render_labels(s) == FILM, img + 60 * cv2.GaussianBlur(crease, (0, 0), 1.0), img)), model)


def test_plain_grey_object_in_focus_over_the_corner_is_not_the_layer(model):
    s = scene(corner=(1080.0, 890.0), arm_below=200.0)
    disc = np.zeros((2048, 2448), np.uint8)
    cv2.circle(disc, (1130, 940), 90, 1, -1)
    not_success(paste(render(s), disc, 30.0, 3.0), model)


def test_blurred_things_outside_both_edges_are_not_the_layer(model):
    s = scene()
    not_success(paste(render(s), ((XX < 1090 - 60) | (YY < 920 - 60)).astype(np.uint8), 150.0, 12.0), model)


def test_blurred_arm_higher_than_usual_with_a_sharp_block_is_not_the_layer(model):
    s = scene(corner=(1080.0, 900.0), arm_below=90.0)
    img = paste(render(s), (XX > 1080 + 300).astype(np.uint8), 20.0, 12.0)
    block = np.zeros((2048, 2448), np.uint8)
    cv2.rectangle(block, (1310, 920), (1510, 1080), 1, -1)
    not_success(paste(img, block, 150.0, 2.0), model)


# ======== 已知分不开的情况（写成必须失败的测试：哪天分得开了，它会提醒把说明里的这几条改掉） ======== #


@pytest.mark.xfail(strict=True, reason="已知的局限：叠了两片料、下面一片没有膜并且从左上方露出几十个像素，找边会找到下面那片的边上，间隔里是真的料层")
def test_known_limit_bare_sheet_sticking_out_under_a_covered_one(model):
    top = scene()
    under = scene(corner=(1045.0, 875.0), arm_below=215.0, band_left=3000, band_top=3000, band_len=3000, layer="mixed")
    dl, dt = inside(top)
    not_success(np.where((dl >= 0) & (dt >= 0), render(top), render(under)), model)


@pytest.mark.xfail(strict=True, reason="已知的局限（只在带模型时）：膜比 setup.dark 还暗而且颗粒很粗，模型和规则都会把它当成料层")
def test_known_limit_dim_coarse_grained_film_with_the_model(model):
    s = scene(film=76)
    rng = np.random.default_rng(0)
    grain = cv2.resize(rng.normal(0, 1, (2048 // 3 + 1, 2448 // 3 + 1)).astype(np.float32), (2448, 2048),
                       interpolation=cv2.INTER_CUBIC)
    img = render(s).astype(np.float32)
    img = u8(np.where(render_labels(s) == FILM, img + 15 * grain, img))
    assert cg.judge(img, SETUP, LIMITS).result != "success"  # 只用规则不会
    assert cg.judge(img, SETUP, LIMITS, model=model).result != "success"


# ======== 判定里的每一条路都走得到 ======== #


def lines_of(**kw):
    img = render(scene(**kw))
    return cg.fit_left_edge(img, SETUP), cg.fit_top_edge(img, SETUP)


def decide(img, left, top, limits=LIMITS):
    g = cv2.medianBlur(img, 3).astype(np.float32)
    left_s, top_s = cg.gap_profiles(img, left, top, SETUP, limits)
    return cg._decide(g, left, top, left_s, top_s, SETUP, limits)


def test_layer_with_fine_lines_is_confirmed_and_reports_how_much():
    v = cg.judge(render(scene(band_left=60, band_top=60, layer="mixed")), SETUP, LIMITS)
    assert v.result == "success" and "细纹" in v.reason
    assert v.lit >= LIMITS.lit_frac and v.fine >= LIMITS.fine_frac


def test_evenly_black_gap_between_found_edges_is_unsure_and_says_so():
    left, top = lines_of(band_left=60, band_top=60, layer="mixed")
    v = decide(render(scene(band_left=60, band_top=60, layer="dark")), left, top)
    assert v.left_len >= LIMITS.min_len and v.top_len >= LIMITS.min_len
    assert v.result == "unsure" and "均匀" in v.reason and "纯黑" in v.reason and v.uneven < LIMITS.uneven


def test_unlit_layer_inside_a_visible_sheet_outline_is_confirmed():
    left, top = lines_of(band_left=60, band_top=60, layer="mixed")
    v = decide(render(scene(band_left=60, band_top=60, layer="dim", seed=1)), left, top)
    assert v.result == "success" and "没有被照亮" in v.reason
    assert v.fine < LIMITS.fine_frac and v.plain <= LIMITS.grey_frac and v.uneven >= LIMITS.uneven and v.edge >= LIMITS.edge_frac


def test_unlit_gap_without_a_visible_sheet_edge_is_unsure_and_says_so():
    from dataclasses import replace
    left, top = lines_of(band_left=60, band_top=60, layer="mixed")
    left, top = replace(left, offset=left.offset - 10), replace(top, offset=top.offset - 10)
    v = decide(render(scene(band_left=60, band_top=60, layer="dim", seed=1)), left, top)
    assert v.left_len >= LIMITS.min_len and v.top_len >= LIMITS.min_len
    assert v.result == "unsure" and "看不见料片自己那条清楚的边" in v.reason and v.edge < LIMITS.edge_frac


def test_grey_gap_without_fine_lines_is_unsure_and_says_so():
    left, top = lines_of(band_left=60, band_top=60, layer="mixed")
    s = scene(band_left=60, band_top=60, layer="dark")
    dl, dt = inside(s)
    band = ((dl >= 0) & (dt >= 0)) & ((dl < 60) | (dt < 60)) & (dl < 700) & (dt < 700)
    v = decide(np.where(band, np.uint8(48), render(s)), left, top)
    assert v.left_len >= LIMITS.min_len and v.top_len >= LIMITS.min_len
    assert v.result == "unsure" and "细纹" in v.reason
    assert v.lit >= LIMITS.lit_frac and v.fine < LIMITS.fine_frac and v.plain > LIMITS.grey_frac


def test_gap_too_narrow_to_look_inside_says_so():
    # 间隔刚过 ok_width、不到 2 × CELL_TRIM + FINE_CELL 个像素宽时放不下一个小格：原因写“太窄”，不说里面是什么。
    v = cg.judge(render(scene(band_left=16, band_top=16, layer="mixed")), SETUP, LIMITS)
    assert v.left_len >= LIMITS.min_len and v.top_len >= LIMITS.min_len
    assert v.result == "unsure" and "太窄" in v.reason


# ======== 只有上边露出 ======== #


def test_top_band_narrower_than_min_len_alone_is_not_success(model):
    from dataclasses import replace
    off = replace(LIMITS, one_width=0.0)
    for layer in ("mixed", "streaky"):
        img = render(scene(band_left=0, band_top=60, band_len=300, layer=layer))
        for m in (None, model):
            v = cg.judge(img, SETUP, off, model=m)
            assert v.result != "success", v.reason


def test_top_band_wider_than_min_len_counts_for_the_left_edge_too():
    v = cg.judge(render(scene(band_left=18, band_top=100, band_len=300, layer="mixed")), SETUP, LIMITS)
    assert v.result == "success" and v.left_len >= LIMITS.min_len


# ======== 配置 ======== #


@pytest.mark.parametrize("kw", [dict(left_rows=(1040, 1090)), dict(top_cols=(1100, 1160))])
def test_dark_windows_too_short_to_hold_an_edge_are_an_error(kw):
    from dataclasses import replace
    with pytest.raises(cg.GapError, match="太短"):
        cg.validate_setup(replace(SETUP, **kw))


def test_dark_judge_is_fast_enough():
    import time
    img = render(scene(band_left=60, band_top=60, layer="mixed"))
    cg.judge(img, SETUP, LIMITS)
    t = time.perf_counter()
    for _ in range(5):
        cg.judge(img, SETUP, LIMITS)
    assert (time.perf_counter() - t) / 5 < 0.5
