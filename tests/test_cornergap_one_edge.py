"""Dark backdrop, only one edge opened (limits.one_width). Synthetic pictures only.

The danger is a line parallel to the sheet, outside it, that is mistaken for the sheet edge: in
geometry that is the same thing as one open edge. The tests about such lines matter most here.
"""

import functools
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from corner_world import DARK_EDGE_LINE_PX, Scene, render
from test_cornergap_search import move  # noqa: E402
from wr import cornergap as cg

DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
SETUP = cg.Setup(backdrop="dark", left_rows=(900, 1090), left_cols=(1030, 1140), top_cols=(1100, 1560), top_rows=(800, 960),
                 corner_box=(1030, 1140, 840, 970), length=440)
# corner_dark_example.json 里的门限（test_lift_check_dark.py 核对两边一致）。
LIMITS = cg.Limits(min_len=80.0, ok_width=15.0, ng_width=11.0, one_width=40.0)
OFF = replace(LIMITS, one_width=0.0)
YY, XX = np.mgrid[0:2048, 0:2448].astype(np.float32)
REASON = "一条边露出了料层，另一条边贴着"
SEARCH = replace(SETUP, search_box=(960, 1200, 760, 1470))
# 示例配置里写的那一个范围（和 test_cornergap_search.py 的 DELIVERED 一样，那一个由 test_lift_check_dark.py 和示例文件核对）。
DELIVERED = replace(SETUP, search_box=(960, 1200, 760, 1470))
ROOT = Path(__file__).resolve().parents[1]


def scene(**kw):
    return Scene(**{**DARK, **kw})


def u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def inside(s):
    """每个像素离料片左边缘、上边缘多远（像素，向里为正）。"""
    dl = XX - (s.corner[0] + math.tan(math.radians(s.tilt_left)) * (YY - s.corner[1]))
    dt = YY - (s.corner[1] + math.tan(math.radians(s.tilt_top)) * (XX - s.corner[0]))
    return dl, dt


KINDS = ("vert", "diag", "horiz", "blotch", "grain", "streaky")


def textured(seed, kind="vert"):
    """有细纹的暗底子（整张图大小）。"""
    if kind is True or kind is False:
        kind = "diag" if kind else "vert"
    rng = np.random.default_rng(seed)
    if kind in ("vert", "diag", "horiz"):
        ph = {"vert": XX, "diag": XX + YY, "horiz": YY}[kind]
        t = 25 + 15 * np.sign(np.sin(ph * (math.pi / 3))) + rng.normal(0, 6, XX.shape)
        return np.where(rng.random(XX.shape) < 0.05, 80.0, t)
    if kind == "blotch":  # 竖的细纹，明暗按十几个像素大小的斑块变
        f = cv2.GaussianBlur(rng.normal(0, 1, XX.shape).astype(np.float32), (0, 0), 6)
        f /= float(f.std())
        t = (30 + 22 * np.clip(f, -1.2, 2.5)) * (1 + 0.5 * np.sign(np.sin(XX * (math.pi / 3)))) + rng.normal(0, 5, XX.shape)
        return np.clip(t, 3, 255)
    if kind == "grain":  # 均匀的颗粒
        f = cv2.GaussianBlur(rng.normal(0, 1, XX.shape).astype(np.float32), (0, 0), 2.0)
        f /= float(f.std())
        return np.clip(35 + 22 * f + rng.normal(0, 5, XX.shape), 3, 255)
    if kind == "streaky":  # 和 corner_world 的 "streaky" 料层同一个式子
        layer = 38 + np.repeat(rng.normal(0, 14, (1, XX.shape[1])), XX.shape[0], axis=0) + rng.normal(0, 7, XX.shape)
        band = np.clip(1.5 - np.abs(((XX + 20) % 64) - 32) / 8, 0, 1)
        wave = 0.5 + 0.5 * np.sin(YY * (2 * math.pi / 180) + np.floor((XX + 20) / 64) * 2.0)
        layer = layer + 110 * band * wave * (rng.random(XX.shape) < 0.6)
        layer = np.where(rng.random(XX.shape) < 0.03, 200.0, layer)
        return np.clip(layer, 3, 255)
    raise ValueError(kind)


def fill_image(fill, seed):
    """`open_band` 露出来的东西（整张图大小）：六种细纹、"fine"（= "diag"）、"grey"（均匀的 30）、"black"（5 加一点噪声）、
    "dim"（没照亮的料层：corner_world 的 "dim" 料层整张画出来）。"""
    if fill == "fine":
        return textured(seed, "diag")
    if fill in KINDS:
        return textured(seed, fill)
    if fill == "grey":
        return 30.0
    if fill == "black":
        return 5 + np.random.default_rng(seed + 7).normal(0, 1, XX.shape)
    if fill == "dim":
        whole = Scene(corner=(0, 0), tilt_left=0, tilt_top=0, band_left=1e5, band_top=1e5, band_len=1e5, layer="dim",
                      backdrop="dark", seed=seed)
        return render(whole).astype(np.float32)
    raise ValueError(fill)


def band_mask(s, side, width, start=0, length=300):
    """料片的一条边上、从离角 `start` 起 `length` 长、`width` 宽的一条（料片边上那条暗线不算在里面）。"""
    dl, dt = inside(s)
    e = DARK_EDGE_LINE_PX
    across, along = (dl, dt) if side == "left" else (dt, dl)
    return (across >= e) & (along >= max(e, start)) & (across < width) & (along < start + length)


def finish(img):
    return u8(cv2.GaussianBlur(u8(img).astype(np.float32), (0, 0), 0.8))


def band_raw(side, width, fill="fine", seed=3, length=300, start=0):
    """`open_band` 没有做最后那一下模糊的样子（浮点），给要再往上画东西的测试用。"""
    s = scene(seed=seed)
    img = render(s).astype(np.float32)
    return s, np.where(band_mask(s, side, width, start, length), fill_image(fill, seed), img)


def open_band(side, width, fill="fine", seed=3, length=300, start=0):
    """膜贴着的料片，只在一条边上拉开 `width` 个像素宽、沿边 `length` 长的一条，露出来的是 `fill`（见 `fill_image`）。"""
    return finish(band_raw(side, width, fill, seed, length, start)[1])


@pytest.fixture(scope="module")
def model(film_onnx):
    return cg.FilmModel(film_onnx)


# ======== 只拉开一条边：放行 ======== #


@pytest.mark.parametrize("side", ["left", "top"])
def test_one_edge_pulled_open_with_fine_lines_is_success(side):
    v = cg.judge(open_band(side, 60), SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason, v.reason
    assert v.fine >= LIMITS.fine_frac and v.edge >= cg.ONE_CROSS


def test_top_edge_pulled_open_with_the_station_layer_is_success():
    # corner_world 自己的料层（竖直的细纹）：上边拉开时沿左边那条线跨过去，每一行都碰得到亮的细纹。
    v = cg.judge(render(scene(layer="mixed", band_top=60, band_len=300)), SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason, v.reason


@pytest.mark.parametrize("side", ["left", "top"])
def test_rule_is_off_by_default(side):
    v = cg.judge(open_band(side, 60), SETUP, OFF)
    assert v.result == "unsure", v.reason
    assert cg.Limits().one_width == 0


@pytest.mark.parametrize("width", [30, 38])
@pytest.mark.parametrize("side", ["left", "top"])
def test_band_narrower_than_one_width_is_not_success(side, width):
    # 38 个像素宽的那一条，其余三条都过得了（门限写成 ok_width 时会放行）。
    v = cg.judge(open_band(side, width), SETUP, LIMITS)
    assert v.result != "success", v.reason


# ======== 露出来的不像照亮的料层：不放行 ======== #


@pytest.mark.parametrize("layer", ["dark", "dim"])
@pytest.mark.parametrize("side", ["band_left", "band_top"])
def test_band_without_fine_lines_is_not_success(model, layer, side):
    img = render(scene(layer=layer, band_len=300, **{side: 60}))
    for m in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=m)
        assert v.result != "success", v.reason


@pytest.mark.parametrize("side", ["left", "top"])
def test_band_of_even_grey_is_not_success(side):
    v = cg.judge(open_band(side, 60, fill="grey"), SETUP, LIMITS)
    assert v.result != "success", v.reason


# ======== 料片外面一条平行的线被当成料片的边：不放行 ======== #


def outside_raw(side, dist, seed=5, kind="vert", reach=150, diagonal=False, fade=None):
    """`outside_line` 没有做最后那一下模糊的样子（浮点）。"""
    if diagonal:
        kind = "diag"
    s = scene(seed=seed)
    dl, dt = inside(s)
    img = render(s).astype(np.float32)
    if side == "left":
        strip = (dl < 0) & (dl >= -dist) & (dt >= -reach) & (dt < 600)
        line = (dl < -dist) & (dl >= -dist - 3) & (dt >= -reach) & (dt < 600)
    else:
        strip = (dt < 0) & (dt >= -dist) & (dl >= -reach) & (dl < 700)
        line = (dt < -dist) & (dt >= -dist - 3) & (dl >= -reach) & (dl < 700)
    if fade is None:
        img = np.where(strip, textured(seed, kind), img)
    else:
        # 细纹沿另一条边的方向淡进来：离另一条边的延长线 fade[0] 个像素（向里为正）处是 0，fade[1] 处是 1。
        other = dt if side == "left" else dl
        w = np.clip((other - fade[0]) / (fade[1] - fade[0]), 0, 1)
        img = np.where(strip, img * (1 - w) + textured(seed, kind) * w, img)
    # 亮线不淡。
    return np.where(line, 200.0, img)


def outside_line(side, dist, seed=5, kind="vert", reach=150, diagonal=False, fade=None):
    """膜贴着的料片；料片的一条边外面 `dist` 个像素处有一条清楚的平行的亮线，线和料片之间的背景带细纹（`kind`）。"""
    return finish(outside_raw(side, dist, seed, kind, reach, diagonal, fade))


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("dist", [45, 60])
@pytest.mark.parametrize("side", ["left", "top"])
def test_line_outside_the_sheet_is_not_an_open_edge(model, side, dist, diagonal):
    img = outside_line(side, dist, diagonal=diagonal)
    for m in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=m)
        assert v.result != "success", (v.reason, v.left_len, v.top_len, v.fine, v.edge)


# ======== 另一条边看不清：不放行 ======== #


@pytest.mark.parametrize("side", ["left", "top"])
def test_other_edge_hidden_by_a_blurred_thing_is_not_success(side):
    clean = open_band(side, 60)
    assert cg._one_edge(*parts(clean), SETUP, LIMITS) is not None
    dl, dt = inside(scene())
    # 一个虚的灰东西盖住那条边离角 70 到 260 个像素那一段（机械手、吸盘）。
    cover = ((dl > 70) & (dl < 260) & (dt < 120)) if side == "left" else ((dt > 70) & (dt < 260) & (dl < 120))
    m = cv2.GaussianBlur(cover.astype(np.float32), (0, 0), 12.0)
    img = u8(clean.astype(np.float32) * (1 - m) + 60.0 * m)
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result != "success", v.reason
    assert cg._one_edge(*parts(img), SETUP, LIMITS) is None
    assert stage(img, side)[0] == "2"


@pytest.mark.parametrize("side", ["left", "top"])
def test_other_edge_with_a_narrow_strip_is_left_to_the_two_edge_rule(side):
    s = scene(seed=3)
    dl, dt = inside(s)
    other = (dl >= DARK_EDGE_LINE_PX) & (dt >= DARK_EDGE_LINE_PX) & (((dt < 14) & (dl < 300)) if side == "left" else ((dl < 14) & (dt < 300)))
    v = cg.judge(u8(np.where(other, textured(3, True), open_band(side, 60))), SETUP, LIMITS)
    assert v.result == "unsure", v.reason


# ======== 直接喂量测点：一串要连着、深色没有尽头的点不算 ======== #


def parts(img):
    left, top = cg.fit_left_edge(img, SETUP), cg.fit_top_edge(img, SETUP)
    g = cv2.medianBlur(img, 3).astype(np.float32)
    left_s, top_s = cg.gap_profiles(img, left, top, SETUP, LIMITS)
    return g, left, top, left_s, top_s


def stage(img, side, limits=LIMITS):
    """只看 `side` 这条边当“拉开的那条”：返回 (停在第几条, 读数)。停在哪一条是 "1a" / "2" / "3" / "1b" / "4" / "5"，都过是 None。"""
    g, left, top, left_s, top_s = parts(img)
    own, other = (left_s, top_s) if side == "left" else (top_s, left_s)
    return cg._one_side(g, left, top, own, other, side == "left", SETUP, limits)


def test_samples_with_holes_do_not_make_a_run():
    g, left, top, left_s, top_s = parts(open_band("left", 60))
    assert cg._one_edge(g, left, top, left_s, top_s, SETUP, LIMITS) is not None
    holes = [s for s in left_s if not (60 <= s.along <= 68 or 116 <= s.along <= 124)]
    assert max(s.along for s in holes) < 12 + 3 * LIMITS.min_len
    assert cg._one_edge(g, left, top, holes, top_s, SETUP, LIMITS) is None


def test_a_sample_dark_without_end_does_not_count_as_the_widest():
    # 一个算数的、深色一直没有尽头（RUN_MAX）的点：不能当成这条边上最宽的，不然另一条边要看的那一段被推到 RUN_MAX 以外，什么都看不到。
    g, left, top, left_s, top_s = parts(open_band("left", 60))
    odd = left_s[:-1] + [cg.Sample(left_s[-1].along, float(cg.RUN_MAX), True, left_s[-1].sharp)]
    assert cg._one_edge(g, left, top, odd, top_s, SETUP, LIMITS) is not None


def test_white_backdrop_never_uses_the_rule():
    img = render(Scene(band_left=60, layer="mixed"))
    v = cg.judge(img, cg.Setup(), cg.Limits(one_width=40.0))
    assert v.result == "unsure" and REASON not in v.reason, v.reason


# ======== 配置 ======== #


def test_one_width_is_read_and_checked():
    assert cg.limits_from_dict({}).one_width == 0
    assert cg.limits_from_dict({"ok_width": 15, "ng_width": 11, "one_width": 40}).one_width == 40
    # 小于 36 时第 4、5 条看的那一段不到 32 个像素，`_edge_seen` 一律是 0：写了等于永远不放行，所以报错。
    for bad in (-1, 10, 14.9, 15, 20, 35.9):
        with pytest.raises(cg.GapError, match="one_width"):
            cg.limits_from_dict({"ok_width": 15, "ng_width": 11, "one_width": bad})
    assert cg.limits_from_dict({"ok_width": 15, "ng_width": 11, "one_width": 36}).one_width == 36


def test_one_alone_is_read_and_checked():
    base = {"ok_width": 15, "ng_width": 11, "one_width": 40}
    assert cg.Limits().one_alone is False and cg.limits_from_dict({}).one_alone is False
    assert cg.limits_from_dict({**base, "one_alone": 1}).one_alone is True
    assert cg.limits_from_dict({**base, "one_alone": 0}).one_alone is False
    assert cg.limits_from_dict({"one_alone": 0}).one_alone is False
    for bad in (2, -1, 0.5, "1", None, [1], True, False):
        with pytest.raises(cg.GapError, match="one_alone"):
            cg.limits_from_dict({**base, "one_alone": bad})
    with pytest.raises(cg.GapError, match="one_alone"):
        cg.limits_from_dict({"ok_width": 15, "ng_width": 11, "one_alone": 1})
    with pytest.raises(cg.GapError, match="one_alone"):
        cg.limits_from_dict({**base, "one_width": 0, "one_alone": 1})


def test_judge_does_not_look_at_one_alone():
    # one_alone 是给 lift_check.py 用的（没有吸前图时要不要放行）；`judge` 判出来的东西和它无关。
    on, off = replace(LIMITS, one_alone=True), replace(LIMITS, one_alone=False)
    for img in (open_band("top", 60), open_band("left", 110), STATIC_NOT_LIFTED["spot-top"](), finish(render(scene(seed=3)).astype(np.float32))):
        a, b = cg.judge(img, DELIVERED, on), cg.judge(img, DELIVERED, off)
        assert (a.result, a.one_edge, a.reason, a.corner) == (b.result, b.one_edge, b.reason, b.corner)


def test_example_config_has_the_rule_on_and_is_strict():
    cfg = json.loads((ROOT / "scripts" / "onsite" / "corner_dark_example.json").read_text(encoding="utf-8-sig"))
    limits = cg.limits_from_dict(cfg["corner"]["limits"])
    assert limits.one_width == 40 and limits.film_reach == 0
    assert limits.one_alone is True
    for side in ("left", "top"):
        v = cg.judge(open_band(side, 60), DELIVERED, limits)
        assert (v.result, v.one_edge) == ("success", True), (side, v.reason)
        v = cg.judge(open_band(side, 110), DELIVERED, limits)
        assert (v.result, v.one_edge) == ("success", False), (side, v.reason)
        assert cg.judge(open_band(side, 110), DELIVERED, replace(limits, one_width=0.0)).result == "success"
    fake = outside_line("left", 40, seed=5, kind="horiz", reach=0)
    assert cg.judge(fake, DELIVERED, limits).result == "unsure"
    assert cg.judge(fake, DELIVERED, replace(limits, one_width=0.0)).result == "fail"


OUTSIDE_PASSED_BY_V1 = [
    ("top", 42, 5, "vert"), ("top", 42, 6, "vert"), ("top", 46, 5, "vert"), ("top", 50, 5, "vert"),
    ("top", 54, 5, "vert"), ("top", 58, 5, "vert"), ("top", 66, 5, "vert"),
    ("top", 50, 5, "grain"), ("left", 50, 6, "grain"), ("left", 60, 5, "grain"),
    ("top", 50, 5, "blotch"), ("top", 50, 5, "streaky"), ("left", 60, 7, "horiz"),
]


@pytest.mark.parametrize("side,dist,seed,kind", OUTSIDE_PASSED_BY_V1)
def test_textured_strip_outside_the_sheet_is_stopped_by_rule_5(side, dist, seed, kind):
    img = outside_line(side, dist, seed=seed, kind=kind)
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result != "success", (v.reason, v.fine, v.edge)
    stop, r = stage(img, side)
    assert stop == "5", (stop, r)
    assert r["beyond"] >= cg.ONE_BEYOND * r["fine"]


@pytest.mark.parametrize("side,dist,seed,kind", [("top", 50, 5, "vert"), ("left", 50, 6, "grain")])
def test_textured_strip_outside_the_sheet_with_the_search_box(side, dist, seed, kind):
    v = cg.judge(outside_line(side, dist, seed=seed, kind=kind), SEARCH, LIMITS)
    assert v.result != "success", v.reason


def test_textured_strip_outside_the_sheet_at_any_distance():
    passed = []
    for dist in range(40, 81, 2):
        for seed in (5, 6, 7):
            if cg._one_edge(*parts(outside_line("top", dist, seed=seed)), SETUP, LIMITS) is not None:
                passed.append((dist, seed))
    assert passed == []


@pytest.mark.parametrize("side,kind", [("left", "vert"), ("left", "streaky"), ("top", "grain"), ("top", "streaky")])
def test_same_textures_really_pulled_open_are_success(side, kind):
    v = cg.judge(open_band(side, 60, fill=kind, seed=3), SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason, v.reason
    assert stage(open_band(side, 60, fill=kind, seed=3), side)[0] is None


def test_rule_5_is_what_stops_the_textured_strip(monkeypatch):
    # 挡住它的确实是第 5 条。
    img = outside_line("top", 50, seed=5)
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    monkeypatch.setattr(cg, "ONE_BEYOND", 10.0)
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason, v.reason


def test_rule_4_is_what_stops_a_strip_ending_at_the_other_edge(monkeypatch):
    img = outside_line("top", 50, seed=5, kind="diag", reach=0)
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    assert stage(img, "top")[0] == "4"
    monkeypatch.setattr(cg, "ONE_CROSS", 0.0)
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason, v.reason


def half_fine_band(side="left"):
    """拉开 60 宽，露出来的料层沿边每 16 个像素换一次：斜的细纹、均匀的灰（30）交替。有细纹的小格大约一半。"""
    s, img = band_raw(side, 60)
    dl, dt = inside(s)
    along = dt if side == "left" else dl
    grey = band_mask(s, side, 60) & ((np.floor(along / 16) % 2) == 1)
    return finish(np.where(grey, 30.0, img))


def test_rule_5_compares_with_the_fine_fraction_inside(monkeypatch):
    # “× fine”那一半。里面有细纹的小格只有三到六成时，线外 0.4 已经算“和里面差不多”，0.1 才算“没有”。
    img = half_fine_band()
    stop, r = stage(img, "left")
    assert stop is None and 0.3 <= r["fine"] <= 0.6, (stop, r)
    monkeypatch.setattr(cg, "_fine_beyond", lambda *a, **k: 0.4)
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    assert stage(img, "left")[0] == "5"
    monkeypatch.setattr(cg, "_fine_beyond", lambda *a, **k: 0.1)
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason, v.reason


@pytest.mark.parametrize("side", ["left", "top"])
def test_fine_beyond_reads_the_strip_outside_the_line(side):
    # 线外是同样的细纹时接近 1，线外是背景时接近 0，那一条有一部分出了照片时是 None。
    # outside_line(side) 是“把 side 外面那条线当成了边”：沿另一条边的直线、线外是同一种细纹。
    g_out, left, top, _, _ = parts(outside_line(side, 50, seed=5, kind="diag"))
    g_open, l2, t2, _, _ = parts(open_band(side, 60))
    cx, cy = cg.corner_of(l2, t2)
    # 拉开的是 side，第 5 条沿那条边的直线看。
    line, upright, start = (t2, False, cx + 2) if side == "left" else (l2, True, cy + 2)
    assert cg._fine_beyond(g_open, line, start, 56, upright, LIMITS.lit_level) < 0.1
    # 料片外面带细纹的那一条越过延长线：沿那条线、在那一条里面量，线外也是细纹。
    ox, oy = cg.corner_of(left, top)
    oline, oup, ostart = (top, False, ox + 2) if side == "left" else (left, True, oy + 2)
    assert cg._fine_beyond(g_out, oline, ostart, 46, oup, LIMITS.lit_level) > 0.8
    # 直线外侧那一条出了照片：取不到。
    far = cg.Line(0.0, 20.0, 0, 0)
    assert cg._fine_beyond(g_out, far, ostart, 46, oup, LIMITS.lit_level) is None


@pytest.mark.parametrize("start", [32, 60, 80])
@pytest.mark.parametrize("side", ["left", "top"])
def test_dark_thing_away_from_the_corner_is_not_success(side, start):
    # 膜贴着，一条边上离角 start 个像素处开始有一块 60 宽、200 长的带斜纹的暗东西（膜破口、碎屑）。
    img = open_band(side, 60, fill="diag", start=start, length=200)
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result != "success", v.reason
    stop, r = stage(img, side)
    assert stop == "1b" and r["wide0"] < LIMITS.one_width, (stop, r)


def test_dark_thing_away_from_the_corner_with_the_search_box():
    v = cg.judge(open_band("left", 60, fill="diag", start=60, length=200), SEARCH, LIMITS)
    assert v.result != "success", v.reason


def test_bright_stripe_across_the_layer_away_from_the_corner_is_still_success():
    s, img = band_raw("top", 60, fill="diag")
    img = finish(np.where(band_mask(s, "top", 60, start=56, length=32), 200.0, img))
    g, left, top, left_s, top_s = parts(img)
    need = int(round(LIMITS.min_len / SETUP.step))
    assert cg._open_run(top_s, SETUP.step, need, cg.ALONG_START + 2 * SETUP.step) < LIMITS.one_width
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason, v.reason


@pytest.mark.parametrize("side", ["left", "top"])
def test_narrow_at_the_corner_wide_further_on_is_not_success(side):
    # 靠角 60 个像素只拉开 30 宽，再往后 60 宽。
    s, img = band_raw(side, 60, fill="diag", start=60, length=240)
    img = finish(np.where(band_mask(s, side, 30, start=0, length=60), textured(3, "diag"), img))
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result != "success", v.reason
    stop, r = stage(img, side)
    assert stop == "1b" and r["wide0"] < LIMITS.one_width <= r["wide"], (stop, r)


def S(along, width, valid=True):
    return cg.Sample(float(along), float(width), valid, 1.0)


def samples(open_from, n, width=50.0, narrow=5.0, upto=440, drop=()):
    """沿边每 4 个像素一个算数的量测点（从 ALONG_START 起）；从 `open_from` 起连着 `n` 个是 `width` 宽，其余 `narrow`。"""
    out = []
    for a in range(cg.ALONG_START, upto, SETUP.step):
        if a in drop:
            continue
        out.append(S(a, width if open_from <= a < open_from + n * SETUP.step else narrow))
    return out


def test_open_run_counts_only_runs_starting_near_the_corner():
    # 第一个点离角不超过 ALONG_START + 2 × step（20 个像素）的才算。
    first = cg.ALONG_START + 2 * SETUP.step
    assert cg._open_run(samples(first, 10), SETUP.step, 10, first) == 50
    assert cg._open_run(samples(first + SETUP.step, 10), SETUP.step, 10, first) < LIMITS.one_width
    # 不给 first_max：在边上哪里都行。
    assert cg._open_run(samples(200, 10), SETUP.step, 10) == 50
    # 不够 count 个点：一个窗口都没有。
    assert cg._open_run(samples(first, 10)[:9], SETUP.step, 10) == 0


def test_open_run_needs_the_points_to_be_connected():
    first = cg.ALONG_START + 2 * SETUP.step
    assert cg._open_run(samples(first, 12, drop=(36,)), SETUP.step, 10, first) < LIMITS.one_width
    odd = samples(first, 10)
    odd[5] = S(odd[5].along, 50.0, valid=False)
    assert cg._open_run(odd, SETUP.step, 10, first) == 0
    odd[5] = S(odd[5].along, float(cg.RUN_MAX))
    assert cg._open_run(odd, SETUP.step, 10, first) == 0


def test_corner_stretch_is_ceil_of_one_width_points():
    # one_width 41、step 4：要 ceil(41 / 4) = 11 个点（四舍五入是 10 个，分得出来）。
    first = cg.ALONG_START
    assert cg._corner_open(samples(first, 11), SETUP.step, 41.0) == 50
    assert cg._corner_open(samples(first, 10), SETUP.step, 41.0) < 41
    assert cg._corner_open(samples(first, 10), SETUP.step, 40.0) == 50


def test_rules_4_and_5_look_at_the_corner_block_not_the_far_part():
    s = scene(seed=5)
    dl, dt = inside(s)
    img = outside_raw("left", 45)
    img = finish(np.where((dl >= 4) & (dl < 100) & (dt >= 60) & (dt < 400), textured(5, "vert"), img))
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result != "success", v.reason
    stop, r = stage(img, "left")
    assert stop == "4" and r["cross"] == 0, (stop, r)
    assert r["wide"] > 120 and 40 <= r["wide0"] < 70, r


@pytest.mark.parametrize("fill", ["black", "dim"])
@pytest.mark.parametrize("side", ["left", "top"])
def test_dark_or_unlit_layer_open_on_one_edge_stops_at_rule_3(model, side, fill):
    # 料片边上那条暗线留着，两条边都找得到，第 1、2 条都过；露出来的没有细纹，停在第 3 条。
    img = open_band(side, 60, fill=fill)
    for m in (None, model):
        v = cg.judge(img, SETUP, LIMITS, model=m)
        assert v.result != "success", v.reason
    stop, r = stage(img, side)
    assert stop == "3" and r["wide"] >= LIMITS.one_width, (stop, r)


def test_other_edge_attached_needs_five_counted_points():
    # 那条边远处（wmax + 8 到 wmax + 8 + near）算数的点只剩 4 个不算、5 个算。
    near = [a for a in range(cg.ALONG_START, 440, 4) if 68 < a <= 368]
    def other(n_valid):
        keep = set(near[:n_valid])
        return [S(a, 3.0) for a in range(cg.ALONG_START, 440, 4) if not (68 < a <= 368) or a in keep]
    assert not cg._other_attached(other(4), 60.0, LIMITS)
    assert cg._other_attached(other(5), 60.0, LIMITS)


def test_other_edge_attached_needs_min_valid_of_the_points():
    # 远处有一半以上的点不算数（算数的仍有 5 个以上）不算、正好一半算。窗口里本来 75 个点，拿掉一个凑成偶数。
    near = [a for a in range(cg.ALONG_START, 440, 4) if 68 < a <= 368][:-1]
    assert len(near) % 2 == 0
    def other(n_invalid):
        bad = set(near[:n_invalid])
        return [S(a, 3.0, valid=a not in bad) for a in range(cg.ALONG_START, 440, 4) if a != 368]
    assert cg._other_attached(other(len(near) // 2), 60.0, LIMITS)
    assert not cg._other_attached(other(len(near) // 2 + 1), 60.0, LIMITS)
    # 远处有一个算数的点宽过 ng_width：不贴着。
    wide_one = [S(a, 12.0 if a == 200 else 3.0) for a in range(cg.ALONG_START, 440, 4)]
    assert not cg._other_attached(wide_one, 60.0, LIMITS)
    # 离角不到 wmax + 8 的那一段（在拉开的那一条里面）不看。
    near_wide = [S(a, 30.0 if a <= 68 else 3.0) for a in range(cg.ALONG_START, 440, 4)]
    assert cg._other_attached(near_wide, 60.0, LIMITS)


def test_other_edge_window_starts_after_the_widest_point_not_after_wide():
    # 这条边远处有一个更宽的算数的点（120），wide 还是 60 左右；那条边离角 76 到 124 的点 30 宽。
    # 窗口从 wmax + 8 = 128 起，这些点不在里面：放行。从 wide 算起就会被挡（钉住现在的定义）。
    g, left, top, left_s, top_s = parts(open_band("left", 60))
    i = len(left_s) - 10
    odd = left_s[:i] + [S(left_s[i].along, 120.0)] + left_s[i + 1:]
    other = [S(s.along, 30.0) if 76 <= s.along <= 124 else s for s in top_s]
    stop, r = cg._one_side(g, left, top, odd, other, True, SETUP, LIMITS)
    assert r["wmax"] == 120 and r["wide"] < 76, r
    assert stop is None, (stop, r)


def test_decide_does_not_touch_pictures_already_decided(monkeypatch):
    # 把 `_one_edge` 换成永远放行：膜贴着的还是 fail，两条边都露出的还是原来那句。
    flat = render(scene())
    both = render(scene(layer="mixed", band_left=60, band_top=60, band_len=300))
    before = cg.judge(flat, SETUP, LIMITS), cg.judge(both, SETUP, LIMITS)
    assert before[0].result == "fail" and before[1].result == "success" and REASON not in before[1].reason
    monkeypatch.setattr(cg, "_one_edge", lambda *a, **k: (60.0, 0.5, 0.1, 1.0))
    assert cg.judge(flat, SETUP, LIMITS).result == "fail"
    after = cg.judge(both, SETUP, LIMITS)
    assert after.result == "success" and after.reason == before[1].reason


@pytest.mark.xfail(strict=True, reason="已知的局限：料片外面带细纹的东西正好停在另一条边的延长线上、那里又有一条清楚的直边，第 4、5 条都看不出")
@pytest.mark.parametrize("side,kind", [("left", "horiz"), ("top", "vert")])
def test_textured_strip_ending_exactly_at_the_other_edge(side, kind):
    v = cg.judge(outside_line(side, 50, seed=5, kind=kind, reach=0), SETUP, LIMITS)
    assert v.result != "success", v.reason


@pytest.mark.xfail(strict=True, reason="已知的局限：下面压着第二片没有膜的料、只从一条边露出来、另一条边对齐，一张图上和“拉开了一条边”一样")
def test_second_sheet_showing_on_one_edge_only():
    # 第二片料比上面这片往上多出 60 个像素，左边对齐；露出来的是带细纹的料层（竖纹，和工位的料层一样），外面是黑背景。
    # （斜纹时沿左边那条线一半的行碰到的是暗的一半，第 4 条只有 0.33，碰巧不放行：不能当成挡得住。）
    s = scene(seed=3)
    dl, dt = inside(s)
    img = render(s).astype(np.float32)
    img = np.where((dt < 0) & (dt >= -60) & (dl >= 0) & (dl < 700), textured(3, "vert"), img)
    v = cg.judge(finish(img), SETUP, LIMITS)
    assert v.result != "success", v.reason


def blurred_along_the_other_edge():
    """料片上边外面 60 个像素一条竖纹（越过左边的延长线 150 个像素），一个虚的灰东西（35）盖住左边那条线外面 6 个像素以外的全部。"""
    raw = outside_raw("top", 60, seed=5, kind="vert")
    dl, dt = inside(scene(seed=5))
    m = cv2.GaussianBlur((dl < -6).astype(np.float32), (0, 0), 8)
    return finish(u8(raw) * (1 - m) + 35.0 * m)


def two_widths(side, w0, len0, w1, fill="diag"):
    """离角 `len0` 个像素以内拉开 `w0` 宽，再往后拉开 `w1` 宽（一直到离角 300 个像素）。"""
    s, img = band_raw(side, w1, fill=fill, start=len0, length=300 - len0)
    return finish(np.where(band_mask(s, side, w0, start=0, length=len0), textured(3, fill), img))


def test_rule_5_reads_the_corner_block_only():
    # 第 5 条的长度用 wide0，不是 wide：左边靠角 60 宽、再往后 150 宽；料片外面（上边缘的上方）离角 70 到 160 个像素处另有一块带细纹的东西。
    # 角上那一块外面是背景，放行；第 5 条的长度换成 wide（148），就把那一块数进去了。
    s, img = band_raw("left", 150, start=60, length=240)
    img = np.where(band_mask(s, "left", 60, 0, 60), textured(3, "diag"), img)
    dl, dt = inside(s)
    img = finish(np.where((dt < 0) & (dt >= -40) & (dl >= 70) & (dl < 160), textured(4, "vert"), img))
    stop, r = stage(img, "left")
    assert stop is None and r["wide"] > 120 and r["wide0"] < 70, (stop, r)
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason, v.reason


def test_rule_5_without_a_reading_is_not_success(monkeypatch):
    # 线外那一条取不到（出了照片）：不算，停在第 5 条。
    img = open_band("left", 60)
    monkeypatch.setattr(cg, "_fine_beyond", lambda *a, **k: None)
    assert stage(img, "left")[0] == "5"
    assert cg.judge(img, SETUP, LIMITS).result != "success"


def flat_with_rows(rows, upright):
    """一张平的暗图（20），只在直线外侧 `rows`（离直线的像素数，一组）那几排画上竖的细纹；直线是 x 或 y = 1000。"""
    g = np.full((2048, 2448), 20.0, np.float32)
    tex = textured(5, "horiz" if upright else "vert")
    for d in rows:
        if upright:
            g[:, 1000 - d] = tex[:, 1000 - d]
        else:
            g[1000 - d, :] = tex[1000 - d, :]
    return g


@pytest.mark.parametrize("upright", [False, True])
def test_fine_beyond_looks_9_to_24_pixels_outside(upright):
    # 第 5 条看的是直线外侧 9 到 24 个像素：两排小格各占一半。再近（头 8 个像素）、再远（25 个以外）都不看。
    line = cg.Line(0.0, 1000.0, 0, 0)
    read = lambda rows: cg._fine_beyond(flat_with_rows(rows, upright), line, 900, 56, upright, LIMITS.lit_level)
    assert read(range(9, 25)) > 0.9
    assert 0.4 <= read(range(9, 17)) <= 0.6
    assert 0.4 <= read(range(17, 25)) <= 0.6
    assert read(range(1, 9)) < 0.1
    assert read(range(25, 60)) < 0.1


def test_fine_beyond_needs_enough_cells():
    # 那一段太短、小格不到 FINE_CELLS_MIN 个：取不到。16 个像素长只放得下 3 个位置、6 格；20 个像素 4 个位置、8 格。
    g = flat_with_rows(range(9, 25), False)
    line = cg.Line(0.0, 1000.0, 0, 0)
    assert cg._fine_beyond(g, line, 900, 16, False, LIMITS.lit_level) is None
    assert cg._fine_beyond(g, line, 900, 20, False, LIMITS.lit_level) is not None


@pytest.mark.parametrize("side", ["left", "top"])
def test_long_run_narrower_than_one_width_is_not_success(side):
    img = two_widths(side, 60, 60, 30)
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    stop, r = stage(img, side)
    assert stop == "1a" and LIMITS.ok_width <= r["wide"] < LIMITS.one_width, (stop, r)


@pytest.mark.parametrize("side,w0", [("left", 40), ("top", 38)])
def test_corner_block_just_under_one_width_is_not_success(side, w0):
    img = two_widths(side, w0, 60, 60)
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    stop, r = stage(img, side)
    assert stop == "1b" and 36 <= r["wide0"] < LIMITS.one_width, (stop, r)


def test_corner_stretch_starts_within_20_pixels_of_the_corner():
    # `_corner_open` 自己的起点：离角 20 个像素（ALONG_START + 2 × step）开始的算，24 个像素开始的不算。
    assert cg._corner_open(samples(20, 10), SETUP.step, 40.0) == 50
    assert cg._corner_open(samples(24, 10), SETUP.step, 40.0) < 40


def test_other_edge_at_exactly_ng_width_is_attached():
    # 第 2 条“不超过 ng_width”含等号：远处的点正好 11 宽也算贴着，12 宽不算。
    at = lambda w: [S(a, w if a == 200 else 3.0) for a in range(cg.ALONG_START, 440, 4)]
    assert cg._other_attached(at(11.0), 60.0, LIMITS)
    assert not cg._other_attached(at(12.0), 60.0, LIMITS)


def test_any_unsure_reason_is_retried(monkeypatch):
    img = open_band("left", 60)
    real = cg._decide_both
    def other_reason(*a, **k):
        v = real(*a, **k)
        return replace(v, reason="两条边都有深色的间隔，但不能确认是料层") if v.result == "unsure" else v
    monkeypatch.setattr(cg, "_decide_both", other_reason)
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason, v.reason


@pytest.mark.parametrize("side", ["left", "top"])
@pytest.mark.parametrize("setup", [SEARCH, DELIVERED], ids=["big", "delivered"])
def test_one_edge_pulled_open_with_the_search_box_is_success(side, setup):
    # 带 search_box（测试用的大范围、示例配置的范围）：只拉开一条边照样放行。
    v, found = cg.judge_places(open_band(side, 60), setup, LIMITS)
    assert v.result == "success" and REASON in v.reason and v.one_edge, v.reason
    assert not [f for f, _ in found if f.result == "fail"]


# ======== 和吸前图对一下 ======== #

SAME = "吸之前那里就是这个样子"


def marked(side, dist, kind, mark, fade=None):
    """`outside_raw` 那样的画面（外面的东西正好到另一条边的延长线为止），膜上再加一块黑的：贴着有外面那条线的这条边，
    从边往里 `mark[0]` 个像素深、沿着边从离角 `mark[2]` 个像素起 `mark[1]` 个像素长（框内坐标，灰度 5）。"""
    raw = outside_raw(side, dist, seed=5, kind=kind, reach=0, fade=fade)
    depth, length, along = mark
    dl, dt = inside(scene(seed=5))
    across, al = (dl, dt) if side == "left" else (dt, dl)
    return finish(np.where((across >= 0) & (across < depth) & (al >= along) & (al < along + length), 5.0, raw))


def two_lines(near, far=70):
    """料片上边外面 `far` 个像素一条亮线、中间是颗粒，都到左边的延长线为止；离上边 `near` 个像素再有一条亮线（0 是没有）。"""
    s = scene(seed=7)
    dl, dt = inside(s)
    img = render(s).astype(np.float32)
    img = np.where((dt < 0) & (dt >= -far) & (dl >= 0) & (dl < 700), textured(7, "grain"), img)
    for d in ((near, far) if near else (far,)):
        img = np.where((dt < -d) & (dt >= -d - 3) & (dl >= 0) & (dl < 700), 200.0, img)
    return finish(img)


# 膜贴着、没起来，只凭吸后这一张图现在判 success 的画面（各个位置里没有一个 fail）。都是料片外面不动的东西。
STATIC_NOT_LIFTED = {
    "spot-left": lambda: marked("left", 40, "horiz", (20, 16, 100)),
    "spot-top": lambda: marked("top", 72, "grain", (20, 16, 100)),
    "spot-left-fade": lambda: marked("left", 58, "horiz", (20, 16, 100), fade=(0, 20)),
    # 膜在有外面那条线的一侧退了 12、13 个像素（在 ng_width 11 和 ok_width 15 之间），沿着边将近 300 个像素
    "retreat-12-left": lambda: marked("left", 40, "horiz", (12, 296, 4)),
    "retreat-13-top": lambda: marked("top", 72, "grain", (13, 296, 4)),
    "second-line": lambda: two_lines(34),
    "second-line-moved": lambda: move(two_lines(34), -14, -4),
    # 够不着：料片的角太靠 search_box 的右边（x 1130）或者下边（y 1420），没有位置能单独看到真的角
    "out-of-reach-right": lambda: move(outside_line("left", 40, seed=5, kind="horiz", reach=0), 40, 0),
    "out-of-reach-down": lambda: move(outside_line("top", 72, seed=5, kind="grain", reach=0), 0, 500),
    # 虚的东西贴着料片的另一条边，真的角判不出
    "blurred-along-other-edge": lambda: blurred_along_the_other_edge(),
}


def on_film_patch(side, width, length, fill="fine", seed=3):
    """膜贴着；膜上紧挨着角、沿一条边有一块暗的带细纹的东西（脏东西、胶带、膜短了一截）：从边上那条暗线往里 `width` 宽、沿着边 `length` 长。"""
    s = scene(seed=seed)
    dl, dt = inside(s)
    across, along = (dl, dt) if side == "left" else (dt, dl)
    e = DARK_EDGE_LINE_PX
    where = (across >= e) & (along >= e) & (across < e + width) & (along < length)
    return finish(np.where(where, fill_image(fill, seed), render(s).astype(np.float32)))


def spotted(raw, side, seed):
    """`raw`（浮点）上再加 `marked` 那样的小黑点：贴着 `side` 这条边，20 x 16 个像素，离角 100 个像素。"""
    dl, dt = inside(scene(seed=seed))
    across, along = (dl, dt) if side == "left" else (dt, dl)
    return finish(np.where((across >= 0) & (across < 20) & (along >= 100) & (along < 116), 5.0, raw))


def edge_shadow(side, width, sigma, depth=0.85, length=300, seed=3):
    """膜贴着；一块边缘锐利的影子把一条边里侧 `width` 个像素和这条边外面都压暗到 15%，再加标准差 `sigma` 的噪声。"""
    s = scene(seed=seed)
    dl, dt = inside(s)
    across, along = (dl, dt) if side == "left" else (dt, dl)
    dark = finish(render(s).astype(np.float32) * (1 - depth * ((across < width) & (along < length))))
    return u8(dark.astype(np.float32) + np.random.default_rng(21).normal(0, sigma, dark.shape))


MORE_NOT_LIFTED = {
    "patch-top-44x90": lambda: on_film_patch("top", 44, 90),
    "patch-left-60x100": lambda: on_film_patch("left", 60, 100),
    "scratches-crossing-spot": lambda: spotted(scratched_strip().astype(np.float32), "left", 6),
    "soft-shadow-crossing-spot": lambda: spotted(soft_shadow().astype(np.float32), "left", 5),
    "shadow-top-60-noise5": lambda: edge_shadow("top", 60, 5.0),
    "top-strip-alone": lambda: outside_line("top", 36, seed=5, kind="streaky", reach=0),
    "top-strip-low-position": lambda: move(outside_line("top", 40, seed=5, kind="grain", reach=0), 0, 450),
}


def shot_again(img, seed=11):
    """同一个画面再拍一张的样子：整张挪 (3, -2) 个像素，亮 5%，加标准差 2 的噪声。"""
    rng = np.random.default_rng(seed)
    return u8(move(img, 3, -2).astype(np.float32) * 1.05 + rng.normal(0, 2.0, img.shape))


@functools.lru_cache(maxsize=None)
def static_run(name):
    img = STATIC_NOT_LIFTED[name]()
    v, found = cg.judge_places(img, SEARCH, LIMITS)
    return img, v, found


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="已知的局限：只凭吸后一张图，这些画面和“真的只拉开一条边”分不开（各个位置里没有一个 fail）；"
                          "要靠吸前图（下一个测试）")
@pytest.mark.parametrize("name", list(STATIC_NOT_LIFTED))
def test_static_look_alike_from_the_after_picture_alone(name):
    # （前提“各个位置里没有 fail、是只拉开一条边放行的”在下一个测试里断言：放在这里的话它不成立也算预期失败）
    _, v, _ = static_run(name)
    assert v.result != "success", v.reason


@pytest.mark.parametrize("name", list(STATIC_NOT_LIFTED))
def test_static_look_alike_is_not_success_with_the_before_picture(name):
    img, v, found = static_run(name)
    assert v.result == "success" and v.one_edge, (v.result, v.reason)
    assert not [f for f, _ in found if f.result == "fail"]
    # 吸前图就是同一个画面（膜一直贴着，外面的东西没有动）：原样的一张，和重新拍的一张（挪了几个像素、亮一点、有噪声）
    # 还有稍微虚一点的一张（σ 0.6）：ONE_REF_FINE 定得太高的话这一张就认不出了
    for before in (img, shot_again(img), u8(cv2.GaussianBlur(img, (0, 0), 0.6))):
        out = cg.recheck_with_before(before, img, v, LIMITS)
        assert out.result == "unsure" and SAME in out.reason, (out.result, out.reason)
        assert (out.corner, out.left_len, out.top_len) == (v.corner, v.left_len, v.top_len)


@pytest.mark.parametrize("side,width,fill", [("left", 60, "fine"), ("top", 60, "fine"), ("top", 80, "grain"), ("left", 44, "fine"),
                                             ("top", 44, "fine")])
def test_one_edge_really_pulled_open_stays_success_with_the_before_picture(side, width, fill):
    img = open_band(side, width, fill=fill)
    v = cg.judge(img, SEARCH, LIMITS)
    assert v.result == "success" and v.one_edge, (v.result, v.reason)
    # 吸前图：同一片料，膜贴着（原样的一张，和重新拍的一张）
    attached = finish(render(scene(seed=3)).astype(np.float32))
    for before in (attached, shot_again(attached)):
        assert cg.recheck_with_before(before, img, v, LIMITS) is v


def test_recheck_with_before_leaves_everything_else_alone():
    img = open_band("top", 60)
    v = cg.judge(img, SEARCH, LIMITS)
    assert v.one_edge
    # 没有吸前图、尺寸不一样：不比
    assert cg.recheck_with_before(None, img, v, LIMITS) is v
    assert cg.recheck_with_before(img[:1000], img, v, LIMITS) is v
    # 两条边都露出的 success、fail、unsure：和吸前图一样也不改（这一步只管只拉开一条边放行的）
    for other in (replace(v, one_edge=False), replace(v, result="fail"), replace(v, result="unsure")):
        assert cg.recheck_with_before(img, img, other, LIMITS) is other
    # 那一块太小（缩进去之后不到 16 个像素）：不比
    small = replace(v, left_len=20.0, top_len=20.0)
    assert cg.recheck_with_before(img, img, replace(small), replace(LIMITS, one_width=20.0)).result == "success"
    # `same_as_before`：没法比是 None，不是 False（`lift_check.py` 靠这个区别不给 OK）
    assert cg.same_as_before(None, img, v, LIMITS) is None and cg.same_as_before(img[:1000], img, v, LIMITS) is None
    assert cg.same_as_before(img, img, replace(v, one_edge=False), LIMITS) is None
    assert cg.same_as_before(img, img, small, replace(LIMITS, one_width=20.0)) is None
    assert cg.same_as_before(img, img, v, LIMITS) is True
    assert cg.same_as_before(finish(render(scene(seed=3)).astype(np.float32)), img, v, LIMITS) is False
    # 用了模型的要带过去
    out = cg.recheck_with_before(img, img, replace(v, model_used=True, model_note="x"), LIMITS)
    assert out.result == "unsure" and out.model_used and out.model_note == "x"


@pytest.mark.parametrize("side", ["top", "left"])
def test_the_patch_compared_with_the_before_picture_lies_inside_the_opened_band(side):
    # 取的那一块要整个落在拉开的那一条里（两张图在同一个地方取，位置取错了别的测试看不出来）：
    # 拿“每个像素是不是在那一条里”当图去取，取出来应该全是 1。
    img = open_band(side, 60)
    v = cg.judge(img, SEARCH, LIMITS)
    assert v.one_edge
    band = band_mask(scene(seed=3), side, 60).astype(np.float32)
    patch = cg._opened_patch(band, v, LIMITS)
    assert patch is not None and min(patch.shape) >= 16 and max(patch.shape) >= 100
    assert patch.min() > 0.99, (patch.shape, float(patch.mean()))


def test_a_narrow_pull_is_still_compared_with_the_before_picture():
    # 拉开 40 宽时窄的那个长度读出来不到 32 个像素；这时按 one_width 取那一块，不能因为“太小”就悄悄不比。
    img = open_band("top", 40)
    v = cg.judge(img, SEARCH, LIMITS)
    assert v.result == "success" and v.one_edge and min(v.left_len, v.top_len) < 32, (v.result, v.left_len, v.top_len)
    assert cg.same_as_before(img, img, v, LIMITS) is True
    assert cg.same_as_before(finish(render(scene(seed=3)).astype(np.float32)), img, v, LIMITS) is False
    # 左边拉开的那一侧也一样（合成的画面里窄的那个长度读不到 32 以下，所以把读数改小了试）
    img = open_band("left", 44)
    v = replace(cg.judge(img, SEARCH, LIMITS), top_len=20.0)
    assert v.one_edge and v.left_len > 100 and cg.same_as_before(img, img, v, LIMITS) is True


def test_same_as_before_never_takes_a_huge_or_odd_patch():
    img = open_band("top", 60)
    v = cg.judge(img, SEARCH, LIMITS)
    # 读数再怪也不出错、不取一块巨大的图：两边都封顶 200
    for odd in (replace(v, left_len=1e9, top_len=1e9), replace(v, left_len=float("nan")), replace(v, top_len=float("inf"))):
        assert cg.same_as_before(img, img, odd, LIMITS) in (None, True)
    assert max(cg._opened_patch(img.astype(np.float32), replace(v, left_len=1e9, top_len=1e9), LIMITS).shape) <= 200
    # 吸前图不是 8 位的图：没法比，不出错
    assert cg.same_as_before(img.astype(np.uint16), img, v, LIMITS) is None
    assert cg.same_as_before(img.astype(np.float32), img, v, LIMITS) is None


def test_recheck_with_before_needs_both_the_level_and_the_texture_to_match():
    img = open_band("top", 60)
    v = cg.judge(img, SEARCH, LIMITS)
    # 吸前那里一样暗、但是平的（没有细纹）：不算同一个样子
    assert cg.recheck_with_before(u8(cv2.GaussianBlur(img, (0, 0), 6)), img, v, LIMITS) is v
    # 吸前那里有同样的细纹、但亮得多（差 25% 以上）：不算
    assert cg.recheck_with_before(u8(img.astype(np.float32) * 1.6 + 30), img, v, LIMITS) is v
    # 亮度只差一成：算；差四成（相对差 0.29，线是 0.25）：不算
    assert cg.recheck_with_before(u8(img.astype(np.float32) * 1.1), img, v, LIMITS).result == "unsure"
    assert cg.recheck_with_before(u8(img.astype(np.float32) * 1.4), img, v, LIMITS) is v
    # 吸前图稍微虚一点（σ 0.6，细纹还剩一半以上）：还算同一个样子
    assert cg.recheck_with_before(u8(cv2.GaussianBlur(img, (0, 0), 0.6)), img, v, LIMITS).result == "unsure"


def test_one_width_below_ok_width_is_refused_when_ok_width_is_large():
    # ok_width 比 36 大的配置：one_width 还要不小于 ok_width。
    with pytest.raises(cg.GapError, match="one_width"):
        cg.limits_from_dict({"ok_width": 40, "ng_width": 15, "one_width": 38})
    assert cg.limits_from_dict({"ok_width": 40, "ng_width": 15, "one_width": 40}).one_width == 40


def scratched_strip():
    s = scene(seed=6)
    dl, dt = inside(s)
    img = render(s).astype(np.float32)
    rng = np.random.default_rng(906)
    t = 22 + rng.normal(0, 2.5, XX.shape)
    on = rng.random(2448) < 1 / 12
    strip = (dl < 0) & (dl >= -44) & (dt >= -150) & (dt < 600)
    line = (dl < -44) & (dl >= -47) & (dt >= -150) & (dt < 600)
    img = np.where(strip, np.where(on[YY.astype(int)], 70.0, t), img)
    return finish(np.where(line, 200.0, img))


def soft_shadow():
    raw = outside_raw("left", 60, seed=5, kind="horiz")
    dl, dt = inside(scene(seed=5))
    m = cv2.GaussianBlur((dt < 0).astype(np.float32), (0, 0), 6)
    return finish(u8(raw) * (1 - 0.65 * m))


NOT_LIFTED = {
    "kind4-left40-horiz": lambda: outside_line("left", 40, seed=5, kind="horiz", reach=0),
    "kind4-left50-grain": lambda: outside_line("left", 50, seed=5, kind="grain", reach=8),
    "kind4-top72-grain": lambda: outside_line("top", 72, seed=5, kind="grain", reach=0),
    "kind4-top80-vert": lambda: outside_line("top", 80, seed=5, kind="vert", reach=0),
    # G.2 第 2 种：细纹在延长线前后慢慢淡掉。(28 / 15) (30 / 12)
    "kind2-left58-fade": lambda: outside_line("left", 58, seed=5, kind="horiz", reach=0, fade=(0, 20)),
    "kind2-top60-fade": lambda: outside_line("top", 60, seed=5, kind="vert", reach=150, fade=(-10, 20)),
    "kind1-scratches": scratched_strip,
    # G.4 第 3 种：软影子。(31 / 17)
    "kind3-soft-shadow": soft_shadow,
}
# G.5 代价：真的只拉开了一条边，有的位置把膜自己的角判成 fail。(28 / 12) (35 / 4)
PULLED_ONE_EDGE = {
    "left80-grain": lambda: open_band("left", 80, fill="grain"),
    "top60-grain-seed7": lambda: open_band("top", 60, fill="grain", seed=7),
}
# G.8 另加的：膜贴着的、两条边都拉开的，各挪两个位置。
MOVED = {
    "flat-moved-left-down": lambda: move(render(scene()), -20, 300),
    "flat-moved-right-down": lambda: move(render(scene()), 40, 200),
    "lifted-moved-left-down": lambda: move(render(scene(band_left=60, band_top=60, layer="mixed")), -20, 300),
    "lifted-moved-right-down": lambda: move(render(scene(band_left=60, band_top=60, layer="mixed")), 40, 200),
}
SCENES = {**NOT_LIFTED, **PULLED_ONE_EDGE, **MOVED}
# 新的那一句 unsure 原因里的字。
ONE_FAIL = "只有一条边"


@functools.lru_cache(maxsize=None)
def searched(name):
    """`name` 这张画面带 SEARCH 判（一张只判一次，几个测试共用）：(LIMITS 的判定, 各个位置的结果, OFF 的判定)。"""
    img = SCENES[name]()
    v, found = cg.judge_places(img, SEARCH, LIMITS)
    return v, found, cg.judge(img, SEARCH, OFF)


def assert_one_edge_does_not_absorb(name):
    """结论是新的那一句 unsure；各个位置里确实既有只拉开一条边的 success、又有 fail（走到了新写的那一句）；关掉 one_width 是 fail。"""
    v, found, off = searched(name)
    assert v.result == "unsure" and ONE_FAIL in v.reason, v.reason
    ones = [f for f, _ in found if f.result == "success" and f.one_edge]
    fails = [f for f, _ in found if f.result == "fail"]
    assert ones and fails, (len(ones), len(fails))
    # 新的 unsure 报的是最靠左上的那个只拉开一条边的 success 的角。
    assert v.corner == cg._outermost(ones).corner
    assert off.result == "fail", off.reason


@pytest.mark.parametrize("name", list(NOT_LIFTED))
def test_one_edge_success_does_not_let_a_fail_elsewhere_through(name):
    assert_one_edge_does_not_absorb(name)


@pytest.mark.parametrize("name", list(PULLED_ONE_EDGE))
def test_one_edge_really_pulled_with_a_film_corner_judged_fail_is_unsure(name):
    # 钉住代价。真的只拉开了一条边，有的位置把膜自己的角判成 fail：不是 success，也不是 fail，是 unsure（多吸一次）。
    assert_one_edge_does_not_absorb(name)


def test_with_a_fail_somewhere_the_rule_only_turns_fail_into_unsure():
    checked = 0
    for name in SCENES:
        v, found, off = searched(name)
        if not any(f.result == "fail" for f, _ in found):
            continue
        checked += 1
        assert v.result == off.result or (off.result == "fail" and v.result == "unsure"), (name, v.reason, off.reason)
        if v.result == "success":
            assert v.corner == off.corner, name
    assert checked >= len(NOT_LIFTED) + len(PULLED_ONE_EDGE) + 2


def test_decide_marks_only_the_one_edge_success():
    # `_decide` 靠只拉开一条边放行时 one_edge 是真；两条边都露出的 success、fail、unsure 都是假。
    v = cg.judge(open_band("left", 60), SETUP, LIMITS)
    assert v.result == "success" and REASON in v.reason and v.one_edge, v.reason
    both = cg.judge(render(scene(layer="mixed", band_left=60, band_top=60, band_len=300)), SETUP, LIMITS)
    flat = cg.judge(render(scene()), SETUP, LIMITS)
    unsure = cg.judge(open_band("left", 60), SETUP, OFF)
    assert (both.result, flat.result, unsure.result) == ("success", "fail", "unsure")
    assert not (both.one_edge or flat.one_edge or unsure.one_edge)


HOT = dict(DARK, film=255, inner_band=6.0, teeth=0.3)
STRICT = replace(LIMITS, film_reach=0.0)


def test_hot_film_with_a_strip_outside_is_held_by_the_new_fail(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "DARK", HOT)
    img = NOT_LIFTED["kind4-top80-vert"]()
    v, found = cg.judge_places(img, SEARCH, STRICT)
    assert v.result == "unsure" and any(f.result == "fail" for f, _ in found), v.reason
    monkeypatch.setattr(cg, "FLAT_LOW_DARK", cg.FLAT_LOW)
    old = cg.judge(img, SEARCH, STRICT)
    assert old.result == "success" and not old.one_edge, old.reason


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="已知的局限：膜拍满、边上有暗带时，料片外面七十多个像素宽的带细纹的东西读成 80，"
                          "两条边都算露出；真的角判不出，没有一个位置判 fail，也不走吸前图那一关")
@pytest.mark.parametrize("name", ["retreat-13-top", "blurred-along-other-edge"])
def test_hot_film_look_alike_with_a_strip_at_min_len(name, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "DARK", HOT)
    v = cg.judge(STATIC_NOT_LIFTED[name](), SEARCH, STRICT)
    assert v.result != "success", v.reason


@pytest.mark.parametrize("name", ["retreat-13-top", "blurred-along-other-edge"])
def test_hot_film_look_alike_with_a_strip_at_min_len_is_a_two_edge_success(name, monkeypatch):
    # 上一个测试的前提：是两条边都露出的 success、没有一个位置判 fail（所以吸前图那一关管不着它，one_width 写多少都一样）。
    monkeypatch.setattr(sys.modules[__name__], "DARK", HOT)
    img = STATIC_NOT_LIFTED[name]()
    assert STRICT.one_width == 40
    for limits in (STRICT, replace(STRICT, one_width=0.0)):
        v, found = cg.judge_places(img, SEARCH, limits)
        assert v.result == "success" and not v.one_edge, v.reason
        assert not any(f.result == "fail" for f, _ in found)
