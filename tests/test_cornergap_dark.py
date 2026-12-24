"""Corner check on a dark backdrop: both sheet edges are searched against black. Synthetic pictures only.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from corner_world import Scene, render
from wr import cornergap as cg

DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
SETUP = cg.Setup(backdrop="dark", left_rows=(900, 1090), left_cols=(1030, 1140), top_cols=(1100, 1560), top_rows=(800, 960),
                 corner_box=(1030, 1140, 840, 970), length=440)
LIMITS = cg.Limits(min_len=80.0, ok_width=15.0, ng_width=11.0, one_width=40.0)


def scene(**kw):
    return Scene(**{**DARK, **kw})


def true_left(y, s):
    return s.corner[0] + math.tan(math.radians(s.tilt_left)) * (y - s.corner[1])


def true_top(x, s):
    return s.corner[1] + math.tan(math.radians(s.tilt_top)) * (x - s.corner[0])


@pytest.fixture(scope="module")
def model(film_onnx):
    return cg.FilmModel(film_onnx)


# ======== 找边 ======== #


@pytest.mark.parametrize("kw", [{}, {"corner": (1062.0, 912.0), "tilt_left": 0.5, "tilt_top": -1.5},
                                {"corner": (1100.0, 880.0), "tilt_left": 3.5, "tilt_top": -6.5, "arm_below": 160.0}])
def test_edges_of_a_flat_film_are_found_on_the_dark_backdrop(kw):
    s = scene(**kw)
    img = render(s)
    left, top = cg.fit_left_edge(img, SETUP), cg.fit_top_edge(img, SETUP)
    assert left is not None and top is not None
    # 膜贴着时找到的是“开始变亮”的地方，也就是料片边上那条 4 个像素宽的暗线靠膜的一侧；
    # 暗线和黑背景只差十几个灰度，又紧挨着膜，单独分不出来。所以允许往里偏一条暗线的宽度，不允许往外偏。
    for y in (s.corner[1] + 30, s.corner[1] + 140):
        assert -2 <= left.at(y) - true_left(y, s) <= 6
    for x in (1150, 1300, 1500):
        assert -2 <= top.at(x) - true_top(x, s) <= 6


def test_edges_are_the_sheet_edges_not_the_film_edges_when_the_layer_shows():
    s = scene(band_left=60, band_top=60, layer="mixed")
    img = render(s)
    left, top = cg.fit_left_edge(img, SETUP), cg.fit_top_edge(img, SETUP)
    assert abs(left.at(1000) - true_left(1000, s)) <= 4
    assert abs(top.at(1300) - true_top(1300, s)) <= 4


def test_no_sheet_gives_no_edges():
    img = render(scene(sheet=False))
    assert cg.fit_left_edge(img, SETUP) is None or cg.fit_top_edge(img, SETUP) is None
    assert cg.judge(img, SETUP, LIMITS).result == "unsure"


def test_windows_outside_the_picture_are_an_error():
    img = render(scene())
    with pytest.raises(cg.GapError):
        cg.fit_left_edge(img, replace(SETUP, left_rows=(900, 3000)))
    with pytest.raises(cg.GapError):
        cg.fit_top_edge(img, replace(SETUP, top_cols=(1100, 3000)))


# ======== 判定 ======== #


def test_flat_film_is_fail():
    v = cg.judge(render(scene()), SETUP, LIMITS)
    assert v.result == "fail", v.reason


def test_lit_band_on_both_edges_is_success_with_the_model(model):
    # 120 个像素宽、带亮条的料层：亮条比 setup.dark 亮，规则在左边量不出够长的一段，要靠模型补量。
    img = render(scene(band_left=120, band_top=120, layer="streaky"))
    assert cg.judge(img, SETUP, LIMITS).result == "unsure"
    v = cg.judge(img, SETUP, LIMITS, model=model)
    assert v.result == "success" and v.model_used, v.reason
    assert v.fine >= LIMITS.fine_frac


def test_dark_textured_band_on_both_edges_is_success_by_rules_alone():
    v = cg.judge(render(scene(band_left=60, band_top=60, layer="mixed")), SETUP, LIMITS)
    assert v.result == "success", v.reason
    assert v.white_len == 0  # 这种工位没有白色背景那一段，确认只靠间隔里的反光


def test_pure_black_gap_cannot_be_confirmed(model):
    # 料层和背景一样黑、连料片自己的边都看不出来：找边时找到的是膜的边，量不到间隔，不会是 success。
    img = render(scene(band_left=60, band_top=60, layer="dark"))
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    assert cg.judge(img, SETUP, LIMITS, model=model).result != "success"


def test_corner_outside_the_box_is_unsure():
    v = cg.judge(render(scene(corner=(1090.0, 1000.0))), replace(SETUP, top_rows=(840, 1040)), LIMITS)
    assert v.result == "unsure"


@pytest.mark.parametrize("pull", [30.0, 60.0, 100.0])
def test_sheet_pulled_in_with_the_film_still_on_is_not_success(model, pull):
    # 膜没脱开，料片的角被带着往里缩：露出来的是料片后面的黑，不是料层。
    img = render(scene(pull_in=pull, pull_len=300.0))
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    assert cg.judge(img, SETUP, LIMITS, model=model).result != "success"


@pytest.mark.parametrize("offset", [(60.0, 60.0), (20.0, 90.0), (200.0, 10.0)])
def test_blurred_cup_over_a_flat_film_is_not_success(model, offset):
    img = render(scene(cup=True, cup_offset=offset, cup_grey=20.0))
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    assert cg.judge(img, SETUP, LIMITS, model=model).result != "success"


def test_left_samples_stop_where_the_arm_begins():
    img = render(scene())
    left, top = cg.fit_left_edge(img, SETUP), cg.fit_top_edge(img, SETUP)
    left_s, top_s = cg.gap_profiles(img, left, top, SETUP, LIMITS)
    cy = cg.corner_of(left, top)[1]
    assert left_s and max(s.along for s in left_s) < SETUP.left_rows[1] - cy
    assert max(s.along for s in top_s) > 400  # 上边不受这个限制


# ======== 配置 ======== #


def test_backdrop_is_read_from_the_config_and_checked():
    assert cg.setup_from_dict({}).backdrop == "white"
    assert cg.setup_from_dict({"backdrop": "dark"}).backdrop == "dark"
    for bad in ("grey", "Dark", "", 1, None, ["dark"]):
        with pytest.raises(cg.GapError):
            cg.setup_from_dict({"backdrop": bad})
    with pytest.raises(cg.GapError):
        cg.judge(np.zeros((2048, 2448), np.uint8), replace(SETUP, backdrop="grey"))


def test_white_backdrop_setup_does_not_use_the_dark_edge_finder():
    assert cg.judge(render(scene())).result == "unsure"
