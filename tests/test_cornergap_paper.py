"""White paper under the sheet: the second way to confirm that a gap is the sheet layer
(limits.paper_level). Synthetic pictures only.

In a bright picture the layer turns into an even dark grey without readable texture. With white paper
below, other evidence is available: the gap is not black, wide enough, white outside both edges, and both
the sheet edge and the film edge are sharp.
"""

import math
from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest

from corner_world import Scene, render
from wr import cornergap as cg

DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
SETUP = cg.Setup(backdrop="dark", left_rows=(900, 1090), left_cols=(1030, 1140), top_cols=(1100, 1560), top_rows=(800, 960),
                 corner_box=(1030, 1140, 840, 970), length=440)
SEARCH = replace(SETUP, search_box=(960, 1200, 760, 1470))
PAPER = cg.Limits(min_len=80.0, ok_width=15.0, ng_width=11.0, film_reach=0.0, one_width=40.0, one_alone=True,
                  paper_level=120.0, paper_width=30.0, paper_smear=True)
OFF = replace(PAPER, paper_level=0.0)
REASON = "料片外面是白纸"
GREY_REASON = "看不出料层那样的细纹"
WHITE = 230.0
PAD = 50.0
YY, XX = np.mgrid[0:2048, 0:2448].astype(np.float32)


def scene(**kw):
    return Scene(**{**DARK, **kw})


def lifted(**kw):
    """起来了：两条边外面都是白纸，两条边各露出 60 个像素宽的一片均匀的深灰（没有细纹）。"""
    return scene(**{**dict(band_left=60, band_top=60, layer="grey", paper_left=WHITE, paper_top=WHITE), **kw})


def u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def inside(s):
    """每个像素离料片左边缘、上边缘多远（像素，向里为正）。"""
    dl = XX - (s.corner[0] + math.tan(math.radians(s.tilt_left)) * (YY - s.corner[1]))
    dt = YY - (s.corner[1] + math.tan(math.radians(s.tilt_top)) * (XX - s.corner[0]))
    return dl, dt


def blend(under, over, mask, sigma):
    """mask 里的地方用 over，别处用 under；两者的交界虚化 sigma 个像素（只虚化这一条交界）。"""
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma) if sigma > 0 else mask.astype(np.float32)
    return u8(under.astype(np.float32) * (1 - m) + over.astype(np.float32) * m)


@pytest.fixture
def stops(monkeypatch):
    """记下每次 `_paper_backed` 停在哪一条（None 是五条都过了）。"""
    seen = []
    orig = cg._paper_backed

    def spy(*a, **k):
        r = orig(*a, **k)
        seen.append(r[0])
        return r

    monkeypatch.setattr(cg, "_paper_backed", spy)
    return seen


# ======== 起来了的 ======== #


def test_lifted_on_white_paper_with_a_plain_grey_layer_is_success():
    v = cg.judge(render(lifted()), SETUP, PAPER)
    assert v.result == "success" and REASON in v.reason, v.reason
    assert v.paper >= PAPER.paper_level and v.edge >= cg.PAPER_EDGE
    # 细纹读不出来：走的确实是新路，不是“有细纹”那一路
    assert v.fine < PAPER.fine_frac and v.plain > PAPER.grey_frac
    assert not v.one_edge


def test_without_paper_level_the_same_picture_is_unsure():
    v = cg.judge(render(lifted()), SETUP, OFF)
    assert v.result == "unsure" and GREY_REASON in v.reason and v.paper == 0.0
    assert v.fine < OFF.fine_frac and v.plain > OFF.grey_frac


def test_a_failed_attempt_leaves_every_field_as_without_paper_level(monkeypatch):
    # 新路没走通（这里让第 3 条量不了）时，判定的每一项都和不写 paper_level 时一样：新路不能改动别的读数。
    img = render(lifted())
    off = cg.judge(img, SETUP, OFF)
    monkeypatch.setattr(cg, "_paper_side", lambda *a, **k: -1.0)
    assert asdict(cg.judge(img, SETUP, PAPER)) == asdict(off)


@pytest.mark.parametrize("kw", [
    dict(band_left=20, band_top=20),            # 第 2 条
    dict(paper_left=PAD, paper_top=PAD),        # 第 3 条
    dict(layer_grey=8.0),                       # 第 1 条
])
def test_failed_attempts_on_other_pictures_also_leave_every_field_as_without_paper_level(kw):
    img = render(lifted(**kw))
    assert asdict(cg.judge(img, SETUP, PAPER)) == asdict(cg.judge(img, SETUP, OFF))


def test_lifted_with_the_search_box_is_success():
    img = render(lifted())
    v, found = cg.judge_places(img, SEARCH, PAPER)
    assert v.result == "success" and REASON in v.reason and v.paper >= PAPER.paper_level, v.reason
    assert not any(f.result == "fail" for f, _ in found)
    assert cg.judge(img, SEARCH, OFF).result != "success"


@pytest.mark.parametrize("dx,dy", [(-20, 0), (20, 0), (0, -20), (0, 20), (-20, -20), (20, 20)])
def test_lifted_shifted_a_little_is_still_success(dx, dy):
    v = cg.judge(render(lifted(corner=(1090.0 + dx, 920.0 + dy))), SETUP, PAPER)
    assert v.result == "success" and REASON in v.reason, (dx, dy, v.reason)


@pytest.mark.parametrize("gain", [0.8, 1.2])
def test_lifted_a_little_darker_or_brighter_is_still_success(gain):
    v = cg.judge(u8(render(lifted()).astype(np.float32) * gain), SETUP, PAPER)
    assert v.result == "success" and REASON in v.reason, (gain, v.reason)


# ======== 五条里任何一条不满足，都不走新路 ======== #


def test_rule_1_black_gap_is_not_success(stops):
    # 间隔是黑的（灰度 8，像夹具）：这种光下的料层是深灰，黑的是夹具或者黑背景。
    v = cg.judge(render(lifted(layer_grey=8.0)), SETUP, PAPER)
    assert v.result != "success" and stops == ["1"], (v.reason, stops)


def test_rule_2_gap_narrower_than_paper_width_is_not_success(stops):
    # 两条边都露出 20 个像素（够 ok_width 15，不够 paper_width 30）：白纸上没有细纹的窄间隔判 NG，多拉一次。
    v = cg.judge(render(lifted(band_left=20, band_top=20)), SETUP, PAPER)
    assert v.left_len >= PAPER.min_len and v.top_len >= PAPER.min_len
    assert v.result != "success" and stops == ["2"], (v.reason, stops)


@pytest.mark.parametrize("left,top", [(PAD, PAD), (PAD, WHITE), (WHITE, PAD)])
def test_rule_3_not_white_outside_both_edges_is_not_success(stops, left, top):
    v = cg.judge(render(lifted(paper_left=left, paper_top=top)), SETUP, PAPER)
    assert v.result != "success" and stops == ["3"], (left, top, v.reason, stops)


def test_rule_4_soft_outer_edge_is_not_success(stops):
    # 暗带的外缘（白纸和暗带的交界）虚化 σ 4：翘起来的料角投在白纸上的影子，外缘是虚的。
    # 底下那一张料片外面也是同样的深灰，上面那一张整片是白纸：交界两侧都是连续的，虚化之后没有残留的硬台阶。
    s = lifted()
    dl, dt = inside(s)
    under = render(lifted(paper_left=35.0, paper_top=35.0))
    white = WHITE + np.random.default_rng(9).normal(0, 2, (2048, 2448)).astype(np.float32)
    img = blend(under, white, (dl < 0) | (dt < 0), 4.0)
    v = cg.judge(img, SETUP, PAPER)
    assert v.result != "success" and stops == ["4"], (v.reason, stops)


def test_rule_4_or_5_whole_picture_blurred_is_not_success(stops):
    v = cg.judge(cv2.GaussianBlur(render(lifted()), (0, 0), 4.0), SETUP, PAPER)
    assert v.result != "success" and stops in ([], ["4"], ["5"]), (v.reason, stops)


@pytest.mark.parametrize("sigma,expect", [(3.0, (["5"],)), (4.0, ([], ["5"]))])
def test_rule_5_soft_film_edge_is_not_success(stops, sigma, expect):
    # 膜的边（间隔里侧的边界）虚化：压在膜上的影子，里侧的边是虚的。σ 3 时量测点照样算数，挡住它的是第 5 条；
    # σ 4 时左边有一部分量测点已经不算数（露出不到 min_len），根本走不到这条路。
    # 底下那一张整片料片都是露出的深灰，上面那一张膜整片贴着：交界两侧都是连续的，虚化之后没有残留的硬台阶。
    s = lifted()
    dl, dt = inside(s)
    film = (dl >= 60) & (dt >= 60)
    img = blend(render(replace(s, band_left=3000, band_top=3000, band_len=3000)), render(replace(s, band_left=0, band_top=0)), film, sigma)
    v = cg.judge(img, SETUP, PAPER)
    assert v.result != "success" and stops in expect, (v.reason, stops)


# ======== 白纸拍满：亮的一半被截掉，虚的影子外缘看上去也清楚（第 4 条的 `_edge_tail`） ======== #


def attached_shadow(paper, sigma, grey=60.0, px=40.0, **kw):
    """膜贴着；料片在纸上投下 `px` 个像素宽的影子（亮度 `grey`），外缘虚化 `sigma`。`paper` 是拍满之前的真值，可以超过 255。"""
    return render(scene(**{**dict(paper_left=paper, paper_top=paper, shadow_px=px, shadow_k=grey / paper,
                                  shadow_sigma=sigma), **kw}))


def test_clipped_paper_with_a_soft_shadow_stops_at_rule_4(stops):
    v = cg.judge(attached_shadow(400.0, 3.5, seed=1), SETUP, PAPER)
    assert v.result != "success" and stops == ["4"], (v.reason, stops)


@pytest.mark.parametrize("paper", [280.0, 400.0, 600.0])
@pytest.mark.parametrize("sigma", [3.0, 4.0])
def test_clipped_paper_with_a_soft_shadow_is_not_success(stops, paper, sigma):
    v = cg.judge(attached_shadow(paper, sigma), SETUP, PAPER)
    assert v.result != "success" and stops == ["4"], (paper, sigma, v.reason, stops)


def test_unclipped_paper_with_a_sigma_2_5_shadow_is_not_success(stops):
    v = cg.judge(attached_shadow(WHITE, 2.5), SETUP, PAPER)
    assert v.result != "success" and stops == ["4"], (v.reason, stops)


@pytest.mark.parametrize("paper", [255.0, 400.0])
@pytest.mark.parametrize("change", [None, (-20, -20), (20, 20), (20, -20), 0.8, 1.2])
def test_lifted_on_saturated_paper_is_still_success(stops, paper, change):
    # 起来了、纸拍满（画成 255，或者真值 400 截到 255）：料片自己的边在焦内，暗的一半一两个像素就落到底，照样过。
    kw = dict(paper_left=paper, paper_top=paper)
    if isinstance(change, tuple):
        kw["corner"] = (1090.0 + change[0], 920.0 + change[1])
    img = render(lifted(**kw))
    if isinstance(change, float):
        img = u8(img.astype(np.float32) * change)
    v = cg.judge(img, SETUP, PAPER)
    assert v.result == "success" and REASON in v.reason and stops == [None], (paper, change, v.reason, stops)


def test_lifted_on_saturated_paper_with_the_search_box_is_success():
    v, found = cg.judge_places(render(lifted(paper_left=400.0, paper_top=400.0)), SEARCH, PAPER)
    assert v.result == "success" and REASON in v.reason, v.reason
    assert not any(f.result == "fail" for f, _ in found)


def _step(sigma, hi=230.0, lo=30.0, clip=255.0, upright=False, size=300, at=150.0):
    """一条直的台阶：直线外侧（坐标小的那边）是 hi，里侧是 lo，按高斯虚化 sigma；最后截到 clip。返回 (画面, 直线)。"""
    from scipy.special import erf
    d = np.arange(size, dtype=np.float64) - at
    prof = lo + (hi - lo) * 0.5 * (1 - erf(d / (max(sigma, 1e-6) * math.sqrt(2))))
    g = np.repeat(np.minimum(prof, clip)[:, None], size, axis=1).astype(np.float32)
    return (np.ascontiguousarray(g.T) if upright else g), cg.Line(0.0, at, 0, 0)


@pytest.mark.parametrize("upright", [False, True])
def test_edge_tail_on_a_plain_step(upright):
    tail = lambda g, line, start=60, length=120: cg._edge_tail(g, line, start, length, upright)
    assert tail(*_step(1.0, upright=upright)) < cg.PAPER_TAIL
    assert tail(*_step(3.0, upright=upright)) > cg.PAPER_TAIL
    # 真值 400 截到 255：亮的一半没了，σ 3 照样挡得住（最陡处 / 落差 那个比值这时是过得了的）
    assert tail(*_step(3.0, hi=400.0, upright=upright)) > cg.PAPER_TAIL
    # 和纸有多亮基本无关
    assert abs(tail(*_step(1.5, hi=230.0, upright=upright)) - tail(*_step(1.5, hi=180.0, upright=upright))) < 0.2
    # 量不了：太短、剖面出了画面、落差不到 40
    assert tail(*_step(1.0, upright=upright), length=20) == float(cg.EDGE_REACH)
    g, _ = _step(1.0, upright=upright)
    assert tail(g, cg.Line(0.0, 5.0, 0, 0)) == float(cg.EDGE_REACH)
    assert tail(g, cg.Line(0.0, 295.0, 0, 0)) == float(cg.EDGE_REACH)
    assert tail(*_step(1.0, hi=60.0, lo=30.0, upright=upright)) == float(cg.EDGE_REACH)


# ======== 白纸上没起来的 ======== #


def test_film_attached_on_white_paper_is_never_success():
    img = render(scene(paper_left=WHITE, paper_top=WHITE, line_px=6))
    for setup in (SETUP, SEARCH):
        assert cg.judge(img, setup, PAPER).result in ("fail", "unsure")


@pytest.mark.parametrize("kw", [
    dict(corner=(1060.0, 875.0), arm_below=210.0, pull_in=150.0, pull_len=150.0),
    dict(corner=(1075.0, 865.0), arm_below=210.0, pull_in=120.0, pull_len=150.0),
])
def test_corner_pulled_in_on_white_paper_is_not_success(kw):
    # 料片的角被膜带着缩进去，原来是角的地方露出白纸。
    img = render(scene(paper_left=WHITE, paper_top=WHITE, **kw))
    for setup in (SETUP, SEARCH):
        assert cg.judge(img, setup, PAPER).result != "success"


def test_white_backdrop_station_never_uses_the_route():
    # 白色背景的工位（backdrop white）没有这条路：paper_level 写了也和不写一样。
    from corner_world import Scene as S
    img = render(S(band_left=60, band_top=60, layer="dark"))
    white_setup, white_limits = cg.Setup(), cg.Limits()
    a = cg.judge(img, white_setup, white_limits)
    b = cg.judge(img, white_setup, replace(white_limits, paper_level=120.0))
    assert asdict(a) == asdict(b)


def pasted(grey, where, seed):
    """白纸上膜贴着的画面，`where` 那里换成一片硬边的 `grey`（带一点噪声）。"""
    s = scene(paper_left=WHITE, paper_top=WHITE)
    flat = np.full((2048, 2448), grey, np.float32) + np.random.default_rng(seed).normal(0, 1.5 if grey < 40 else 4, (2048, 2448)).astype(np.float32)
    dl, dt = inside(s)
    return blend(render(s), flat, where(dl, dt), 0)


def top_band_90(dl, dt):
    return (dt >= -90) & (dt < 0) & (dl >= 0)


def pad_strip_40(dl, dt):
    # 料片和白纸之间，两条边外面都有一条 40 个像素宽的灰块（50，有颗粒）：纸在料片旁边，没有垫在下面
    return ((dl >= -40) & (dt >= -40)) & ((dl < 0) | (dt < 0))


@pytest.mark.parametrize("reach", [0.0, 200.0])
def test_one_sided_wide_band_with_the_search_box_is_not_success(reach):
    # 别的位置看到的是膜贴着的角（fail）：垫白纸那条路放行的 success 不能吸收它，不管 film_reach 写多少。
    v = cg.judge(pasted(35.0, top_band_90, 5), SEARCH, replace(PAPER, film_reach=reach))
    assert v.result != "success", (reach, v.reason)


def test_pad_strip_with_the_search_box_and_film_reach_is_not_success():
    v = cg.judge(pasted(50.0, pad_strip_40, 6), SEARCH, replace(PAPER, film_reach=200.0))
    assert v.result != "success", v.reason


def test_lifted_with_the_search_box_and_film_reach_is_still_success():
    v, found = cg.judge_places(render(lifted()), SEARCH, replace(PAPER, film_reach=200.0))
    assert v.result == "success" and REASON in v.reason, v.reason
    assert not any(f.result == "fail" for f, _ in found)


def shadow_beside_a_thick_line():
    """膜贴着；料片边上的暗线 12 个像素宽，外面紧挨着一条 18 个像素宽、外缘很锐（σ 1）的影子：从直线量起一共 30 个像素暗。"""
    return render(scene(paper_left=WHITE, paper_top=WHITE, line_px=12, shadow_px=18, shadow_k=0.15, shadow_sigma=1.0, seed=2))


def test_shadow_beside_a_thick_line_is_not_success_with_paper_width_45():
    v = cg.judge(shadow_beside_a_thick_line(), SETUP, replace(PAPER, paper_width=45.0))
    assert v.result != "success", v.reason


# ======== 已知分不开的（写成必须失败的测试：哪天分得开了，它会提醒把说明里的这几条改掉） ======== #


@pytest.mark.xfail(strict=True, reason="已知的局限：膜贴着的料片外面紧挨着一条边界很硬、40 个像素宽的深灰带"
                                       "（光源小、翘得低时的锐影子），和起来了的样子一样：白 | 清楚的直边 | 深灰的带 | 清楚的膜边")
def test_known_limit_sharp_dark_band_outside_a_covered_sheet():
    s = scene(paper_left=WHITE, paper_top=WHITE)
    dl, dt = inside(s)
    band = ((dl >= -40) & (dt >= -40)) & ((dl < 0) | (dt < 0)) & (dl < 700) & (dt < 700)
    img = blend(render(s), np.full((2048, 2448), 35.0, np.float32), band, 0)
    assert cg.judge(img, SETUP, PAPER).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：膜上压着一块边界很硬的深灰东西，正好从两条边起 50 个像素宽，"
                                       "和起来了的样子一样")
def test_known_limit_sharp_dark_patch_on_the_film_at_the_corner():
    s = scene(paper_left=WHITE, paper_top=WHITE)
    dl, dt = inside(s)
    patch = ((dl >= 0) & (dt >= 0)) & ((dl < 50) | (dt < 50)) & (dl < 300) & (dt < 300)
    img = blend(render(s), np.full((2048, 2448), 35.0, np.float32), patch, 0)
    assert cg.judge(img, SETUP, PAPER).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：纸在料片旁边、中间两条边外面都露出一条灰块时，"
                                       "纸的边被当成了料片的边，第 3 条实际量的是“直线外面是白的”，五条都过")
def test_known_limit_pad_strip_on_both_edges_at_one_position():
    assert cg.judge(pasted(50.0, pad_strip_40, 6), SETUP, PAPER).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：paper_width 量的是从直线起整个暗的宽度，料片自己边上的暗线也算在里面；"
                                       "暗线 12 加一条 18 宽的锐影子，paper_width 30 就过了")
def test_known_limit_sharp_shadow_beside_a_thick_edge_line():
    assert cg.judge(shadow_beside_a_thick_line(), SETUP, PAPER).result != "success"


# ======== 量法 ======== #


def test_paper_side_reads_the_strip_outside_the_line():
    s = lifted()
    img = render(s)
    g = cv2.medianBlur(img, 3).astype(np.float32)
    left, top = cg.fit_left_edge(img, SETUP), cg.fit_top_edge(img, SETUP)
    cx, cy = cg.corner_of(left, top)
    a = cg._paper_side(g, left, cy + cg.ALONG_START, 120, True)
    b = cg._paper_side(g, top, cx + cg.ALONG_START, 120, False)
    assert a >= 200 and b >= 200
    # 换成灰块：读的是那一条里最暗的那些
    img = render(lifted(paper_left=PAD))
    g = cv2.medianBlur(img, 3).astype(np.float32)
    assert cg._paper_side(g, left, cy + cg.ALONG_START, 120, True) < 60
    # 太短、出了画面：量不了
    assert cg._paper_side(g, left, cy + cg.ALONG_START, 20, True) == -1.0
    assert cg._paper_side(g, cg.Line(0.0, 10.0, 0, 0), 500, 120, True) == -1.0
    assert cg._paper_side(g, cg.Line(0.0, 10.0, 0, 0), 500, 120, False) == -1.0


def test_paper_side_takes_the_darkest_pixel_of_each_column():
    # 每一列取最暗的像素：白纸上一条 1 个像素宽的暗线（料片外面的阴影边、一根黑线）贴在那一条里，整条都不算白。
    g = np.full((400, 400), 230.0, np.float32)
    g[188, :] = 30.0   # 上边缘的直线 y = 200，外侧第 12 个像素
    top = cg.Line(0.0, 200.0, 0, 0)
    assert cg._paper_side(g, top, 100, 120, False) == pytest.approx(30.0)
    g[188, :] = 230.0
    g[194:200, :] = 30.0   # 外侧第 1 到第 6 个像素：第 6 个算在那一条里
    assert cg._paper_side(g, top, 100, 120, False) == pytest.approx(30.0)
    g[195:200, :] = 30.0
    g[194, :] = 230.0      # 外侧第 1 到第 5 个像素：不在那一条里（直线常在料片的边里面几个像素处）
    assert cg._paper_side(g, top, 100, 120, False) == pytest.approx(230.0)
    g[183, :] = 30.0       # 外侧第 17 个像素：在那一条里
    assert cg._paper_side(g, top, 100, 120, False) == pytest.approx(30.0)
    g[183, :] = 230.0
    g[182, :] = 30.0       # 外侧第 18 个像素：不在
    assert cg._paper_side(g, top, 100, 120, False) == pytest.approx(230.0)


@pytest.mark.parametrize("upright", [False, True])
def test_paper_side_without_the_transpose_reads_as_before(upright):
    # 不再转置整张图（省时间）：结果和转置以后照原来那样算的一样。
    rng = np.random.default_rng(11)
    g = rng.uniform(0, 255, (700, 900)).astype(np.float32)
    for line, start, length in ((cg.Line(0.07, 300.0, 0, 0), 100, 200), (cg.Line(-0.05, 250.0, 0, 0), 30, 400),
                                (cg.Line(0.0, 20.0, 0, 0), 100, 200), (cg.Line(0.0, 300.0, 0, 0), 680, 200)):
        gt = np.ascontiguousarray(g.T) if upright else g
        h, w = gt.shape
        t0, t1 = max(int(round(start)), 0), min(int(round(start + length)), w)
        t = np.arange(t0, t1)
        e = np.rint(line.slope * t + line.offset).astype(np.int64)
        near, far = cg.PAPER_OUT
        if t1 - t0 < 32 or int(e.min()) - (far - 1) < 0 or int(e.max()) - near >= h:
            ref = -1.0
        else:
            rows = e[:, None] - np.arange(near, far)[None, :]
            ref = float(np.percentile(gt[rows, t[:, None]].min(axis=1), 5))
        assert cg._paper_side(g, line, start, length, upright) == ref, (line, start, length)


# ======== 门限正好在边上、量法的细节 ======== #


@pytest.fixture
def route(monkeypatch):
    """lifted() 走到 `_paper_backed` 时传进去的参数（五条都过）。换掉其中一个读数，再直接调 `_paper_backed` 看停在哪一条。"""
    seen = []
    orig = cg._paper_backed
    monkeypatch.setattr(cg, "_paper_backed", lambda *a, **k: seen.append(a) or orig(*a, **k))
    cg.judge(render(lifted()), SETUP, PAPER)
    monkeypatch.setattr(cg, "_paper_backed", orig)
    assert len(seen) == 1 and orig(*seen[0])[0] is None
    return seen[0]


def stop_with(monkeypatch, args, black=None, exposed=None, side=None, tail=None, seen=None, film=None, film_tail=None, ramp=None,
              sheet=None):
    """把 `_paper_backed` 用到的读数换成给定的数，返回停在哪一条（None 是五条都过了）。"""
    args = list(args)
    if black is not None:
        args[-1] = np.arange(1000) < round(black * 1000)
    # 换掉的读数只在这一次里算数
    with monkeypatch.context() as m:
        if exposed is not None:
            a, b = exposed if isinstance(exposed, tuple) else (exposed, exposed)
            # 第一个参数是左边缘的量测点时量的是左边
            m.setattr(cg, "_exposed", lambda samples, other, limits, step, a=a, b=b, left_s=args[3]: a if samples is left_s else b)
        for name, val in (("_paper_side", side), ("_edge_tail", tail), ("_edge_seen", seen)):
            if val is not None:
                a, b = val if isinstance(val, tuple) else (val, val)
                # 左边缘是 upright（按行取），上边缘不是
                m.setattr(cg, name, lambda g, line, start, length, upright, a=a, b=b: a if upright else b)
        if film_tail is not None:
            a, b = film_tail if isinstance(film_tail, tuple) else (film_tail, film_tail)
            m.setattr(cg, "_film_tail", lambda g, line, samples, origin, upright, span, limits, a=a, b=b: a if upright else b)
        if ramp is not None:
            m.setattr(cg, "_film_ramp", lambda g, line, samples, origin, upright, span, limits: ramp)
        if sheet is not None:
            m.setattr(cg, "_edge_ramp", lambda g, line, start, length, upright: sheet)
        if film is not None:
            m.setattr(cg, "_film_edge_clear", lambda *a, **k: film)
        return cg._paper_backed(*args)[0]


def test_each_rule_passes_exactly_at_its_limit(monkeypatch, route):
    # 门限写成数字（不用 cg 里的常量）：常量被改了这里会发现。正好等于门限的算过，差一点就停在那一条。
    assert stop_with(monkeypatch, route, black=0.5) is None
    assert stop_with(monkeypatch, route, black=0.501) == "1"
    assert stop_with(monkeypatch, route, exposed=80.0) is None
    assert stop_with(monkeypatch, route, exposed=79.9) == "2"
    assert stop_with(monkeypatch, route, side=120.0) is None
    assert stop_with(monkeypatch, route, side=119.9) == "3"
    assert stop_with(monkeypatch, route, tail=2.0) is None
    assert stop_with(monkeypatch, route, tail=2.01) == "4"
    assert stop_with(monkeypatch, route, seen=0.8) is None
    assert stop_with(monkeypatch, route, seen=0.79) == "4"
    assert stop_with(monkeypatch, route, film=0.7) is None
    assert stop_with(monkeypatch, route, film=0.69) == "5"


@pytest.mark.parametrize("left_good", [True, False])
def test_each_rule_needs_both_edges(monkeypatch, route, left_good):
    # 两条边里只要有一条不白、不清楚，就停：白取两条里小的，`_edge_tail` 取大的，`_edge_seen` 取小的。
    pick = lambda good, bad: (good, bad) if left_good else (bad, good)  # noqa: E731
    assert stop_with(monkeypatch, route, exposed=pick(200.0, 60.0)) == "2"
    assert stop_with(monkeypatch, route, side=pick(200.0, 110.0)) == "3"
    assert stop_with(monkeypatch, route, side=200.0, tail=pick(1.0, 3.0)) == "4"
    assert stop_with(monkeypatch, route, side=200.0, tail=1.0, seen=pick(1.0, 0.5)) == "4"


def test_the_route_reads_both_edges_next_to_the_corner(monkeypatch, route):
    # 三个量法都从角起 ALONG_START 个像素量，长度是算作露出的长度、最多 120 个像素（EDGE_SPAN）；左边缘 upright，上边缘不是。
    g, left, top, left_s, top_s, setup, limits, base, is_dark = route
    cx, cy = cg.corner_of(left, top)
    # 换成一条比 120 长、一条比 120 短的，好看出取的是哪一个
    base = {**base, "left_len": 300.0, "top_len": 100.0}
    calls = []
    for name, val in (("_paper_side", 200.0), ("_edge_tail", 1.0), ("_edge_seen", 1.0)):
        monkeypatch.setattr(cg, name, lambda g, line, start, length, upright, name=name, val=val:
                            calls.append((name, line, start, length, upright)) or val)
    assert cg._paper_backed(g, left, top, left_s, top_s, setup, limits, base, is_dark)[0] is None
    for name in ("_paper_side", "_edge_tail", "_edge_seen"):
        assert [c[1:] for c in calls if c[0] == name] == [(left, cy + cg.ALONG_START, 120.0, True),
                                                          (top, cx + cg.ALONG_START, 100.0, False)], name


def test_paper_side_at_the_limits_of_what_it_can_read():
    g = np.full((400, 500), 230.0, np.float32)
    top = cg.Line(0.0, 200.0, 0, 0)
    # 32 列正好够、31 列不够
    assert cg._paper_side(g, top, 100, 32, False) == 230.0
    assert cg._paper_side(g, top, 100, 31, False) == -1.0
    # 那一条（直线外侧第 6 到第 17 个像素）正好贴着照片的边还量得了，再出去一个像素就量不了
    assert cg._paper_side(g, cg.Line(0.0, 17.0, 0, 0), 100, 120, False) == 230.0
    assert cg._paper_side(g, cg.Line(0.0, 16.0, 0, 0), 100, 120, False) == -1.0
    assert cg._paper_side(g, cg.Line(0.0, 405.0, 0, 0), 100, 120, False) == 230.0
    assert cg._paper_side(g, cg.Line(0.0, 406.0, 0, 0), 100, 120, False) == -1.0


# 一条跨过料片边的剖面：直线外侧第 12 个像素到里侧第 12 个像素（25 个数，外侧在前）。
# 亮的一侧头 5 个（外侧第 12 到第 8 个）的中位数 230，暗的一侧（里侧第 4 到第 12 个）的中位数 10，落差 220。
# 0.5 的高度 120：里侧第 1 个（150）和第 2 个（90）之间，1.5；0.1 的高度 32：第 3 个（50）和第 4 个（10）之间，3.45。读数 1.95。
# 每一段都故意不平：头 5 个、暗的一侧取多取少、0.5 和 0.1 换成别的、不插值，读数都不是 1.95。
PROFILE = [250, 250, 230, 210, 210] + [200] * 8 + [150, 90, 50] + [10] * 5 + [20] * 4


def profile_picture(columns, height=100, at=50, upright=False):
    """每一列放一条剖面（直线在第 `at` 行，剖面以外接着两头的值），`columns` 是每一列用的剖面；upright 时转置成左边缘的样子。"""
    g = np.zeros((height, len(columns)), np.float32)
    for j, prof in enumerate(columns):
        g[:at - 12, j] = prof[0]
        g[at - 12:at + 13, j] = prof
        g[at + 13:, j] = prof[-1]
    return np.ascontiguousarray(g.T) if upright else g


@pytest.mark.parametrize("upright", [False, True])
def test_edge_tail_reads_a_known_profile(upright):
    tail = lambda g, at=50, start=200, length=100: cg._edge_tail(g, cg.Line(0.0, at, 0, 0), start, length, upright)  # noqa: E731
    flat = [120] * 25
    g = profile_picture([PROFILE] * 400, upright=upright)
    assert tail(g) == pytest.approx(1.95)
    # 32 列正好够、31 列不够
    assert tail(g, length=32) == pytest.approx(1.95)
    assert tail(g, length=31) == float(cg.EDGE_REACH)
    # 剖面正好贴着照片的边还量得了，再出去一个像素就量不了
    assert tail(profile_picture([PROFILE] * 400, at=12, upright=upright), at=12) == pytest.approx(1.95)
    assert tail(profile_picture([PROFILE] * 400, at=12, upright=upright), at=11) == float(cg.EDGE_REACH)
    assert tail(profile_picture([PROFILE] * 400, at=87, upright=upright), at=87) == pytest.approx(1.95)
    assert tail(profile_picture([PROFILE] * 400, at=87, upright=upright), at=88) == float(cg.EDGE_REACH)
    # 落差正好 40 的算，39 的不算
    assert tail(profile_picture([[70] * 13 + [50] + [30] * 11] * 400, upright=upright)) < cg.EDGE_REACH
    assert tail(profile_picture([[69] * 13 + [50] + [30] * 11] * 400, upright=upright)) == float(cg.EDGE_REACH)
    # 一开始就已经落下去了的列（外侧第 12 个像素就是暗的）：量不了
    assert tail(profile_picture([[5] + PROFILE[1:]] * 400, upright=upright)) == float(cg.EDGE_REACH)
    # 正好等于高度的点算“落到了”：0.5 的高度 120 有两个像素正好等于它，取第一个（13）；0.1 的高度 32 在第 15 个，读数 2
    # （只算比高度低的点会取到 14，读数 1）
    level_plateau = [230] * 13 + [120, 120, 32] + [10] * 9
    assert tail(profile_picture([level_plateau] * 400, upright=upright)) == pytest.approx(2.0)
    # 各列取中位数：一大半量得了，其余量不了，读数是量得了的那些
    cols = ([PROFILE] * 3 + [flat] * 2) * 80
    assert tail(profile_picture(cols, upright=upright)) == pytest.approx(1.95)
    # 只看 start 起 length 列：第 200 到 215 列量得了、216 到 231 列量不了，第 232 列（范围外）量得了，中位数在两者正中间
    cols = [flat] * 200 + [PROFILE] * 16 + [flat] * 16 + [PROFILE] * 168
    assert tail(profile_picture(cols, upright=upright), length=32) == pytest.approx((1.95 + cg.EDGE_REACH) / 2)


def test_rule_2_one_edge_narrower_than_paper_width_is_not_success(stops):
    # 左边露出 60、上边只露出 20（够 ok_width 15，不够 paper_width 30）：两条边都要按 paper_width 量够长，只有一条够不行。
    v = cg.judge(render(lifted(band_left=60, band_top=20)), SETUP, PAPER)
    assert v.result != "success" and stops == ["2"], (v.reason, stops)


def test_combine_keeps_film_reach_for_other_successes():
    from test_cornergap_search import LIMITS, WIN, verdict
    at_the_film_corner = (verdict("fail", (1060.0, 960.0)), 3)
    assert WIN[0].paper == 0.0 and LIMITS.film_reach > 0
    assert cg._combine([WIN, at_the_film_corner], LIMITS) is WIN[0]
    paper_win = (replace(WIN[0], paper=150.0), WIN[1])
    assert cg._combine([paper_win, at_the_film_corner], LIMITS).result == "unsure"


# ---- paper_reach ----


def paper_combine(*fails, reach=200.0, win_paper=150.0, **kw):
    """一个 success（角 (1000, 900)，两条边横平竖直；win_paper 大于 0 是垫白纸那条路放行的）加上这些 fail，合起来的结果。"""
    from test_cornergap_search import LIMITS, WIN
    win = (replace(WIN[0], paper=win_paper), WIN[1])
    lim = replace(LIMITS, paper_level=120.0, paper_width=30.0, paper_reach=reach, **kw)
    return cg._combine([win] + [(f, 3) for f in fails], lim), win[0]


def fail_at(x, y, tilt=(0.0, 0.0)):
    from test_cornergap_search import verdict
    return verdict("fail", (x, y), tilt=tilt)


def test_paper_reach_absorbs_a_fail_well_inside_the_sheet():
    # 膜斜着揭开，膜自己的角和料片的边差 10 度左右（原来的 `_film_corner_of` 要平行，认不出）
    tilted = fail_at(1060.0, 960.0, tilt=(0.18, -0.18))
    for f in (fail_at(1060.0, 960.0), tilted):
        out, win = paper_combine(f)
        assert out is win, out.reason
    # 不开（默认 0）：和原来一样，任何 fail 都挡
    out, _ = paper_combine(tilted, reach=0.0)
    assert out.result == "unsure"
    # 和 film_reach 无关：film_reach 写 0 也吸收
    out, win = paper_combine(tilted, film_reach=0.0)
    assert out is win


def test_paper_reach_needs_both_distances_between_paper_width_and_paper_reach():
    # 到左边那条线（x 1000）、到上边那条线（y 900）的距离都要在 paper_width（30）到 paper_reach（200）之间，两头都算
    for x, y, ok in ((1030.0, 1030.0, True), (1029.9, 1060.0, False), (1060.0, 929.9, False),
                     (1200.0, 1100.0, True), (1200.1, 1060.0, False), (1060.0, 1100.1, False),
                     (990.0, 960.0, False), (1060.0, 890.0, False)):
        out, win = paper_combine(fail_at(x, y))
        assert (out is win) == ok, (x, y, out.reason)


def test_paper_reach_never_absorbs_a_fail_outside_the_sheet():
    for x, y in ((960.0, 960.0), (1060.0, 860.0), (960.0, 860.0), (800.0, 1100.0), (1100.0, 700.0)):
        out, win = paper_combine(fail_at(x, y))
        assert out.result == "unsure", (x, y)


def test_paper_reach_measures_from_the_sheet_edges_not_the_picture_axes():
    # success 的两条边是斜的：左边 x = 0.1 * (y - 900) + 1000。fail 在 (1035, 1000)：横着离左边那条线 25，不够 30
    from test_cornergap_search import LIMITS, verdict
    win = replace(verdict("success", (1000.0, 900.0), 120.0, 200.0, tilt=(0.1, 0.0)), paper=150.0)
    lim = replace(LIMITS, paper_level=120.0, paper_width=30.0, paper_reach=200.0)
    assert cg._combine([(win, 3), (fail_at(1035.0, 1000.0), 3)], lim).result == "unsure"
    assert cg._combine([(win, 3), (fail_at(1045.0, 1000.0), 3)], lim) is win
    assert cg._combine([(win, 3), (fail_at(1042.0, 1000.0), 3)], lim) is win
    # 上边那条线斜的时候按 fail 的列算：上边 y = -0.1 * (x - 1000) + 900，(1100, 935) 离 y 890 是 45，算够
    # （按它的行 935 去算是 906.5，只差 28.5）
    win = replace(verdict("success", (1000.0, 900.0), 120.0, 200.0, tilt=(0.0, -0.1)), paper=150.0)
    assert cg._combine([(win, 3), (fail_at(1100.0, 935.0), 3)], lim) is win
    assert cg._combine([(win, 3), (fail_at(1100.0, 915.0), 3)], lim).result == "unsure"


def test_paper_reach_every_fail_has_to_be_absorbed():
    out, _ = paper_combine(fail_at(1060.0, 960.0), fail_at(1010.0, 960.0))
    assert out.result == "unsure"
    # 没有角的 fail 不吸收
    from test_cornergap_search import verdict
    out, _ = paper_combine(fail_at(1060.0, 960.0), verdict("fail"))
    assert out.result == "unsure"


def test_paper_reach_leaves_other_successes_as_they_were():
    # 不是垫白纸那条路放行的 success（paper 0）：只看 film_reach（`_film_corner_of`），paper_reach 写多少都一样
    tilted = fail_at(1060.0, 960.0, tilt=(0.18, -0.18))
    for reach in (0.0, 200.0):
        out, win = paper_combine(tilted, reach=reach, win_paper=0.0)
        assert out.result == "unsure"
        out, win = paper_combine(fail_at(1060.0, 960.0), reach=reach, win_paper=0.0)
        assert out is win
        out, win = paper_combine(fail_at(1060.0, 960.0), reach=reach, win_paper=0.0, film_reach=0.0)
        assert out.result == "unsure"


def test_paper_reach_on_a_lifted_picture_with_the_search_box_changes_nothing():
    img = render(lifted(smear_y=7))
    a = cg.judge(img, SEARCH, PAPER)
    b = cg.judge(img, SEARCH, replace(PAPER, paper_reach=200.0))
    assert asdict(a) == asdict(b) and a.result == "success"


@pytest.mark.xfail(strict=True, reason="paper_reach 的代价：纸在料片旁边、中间两条边外面露出 40 宽的灰块，"
                                       "别的位置看到真的角（离纸的边 40 个像素）判 fail，开了 paper_reach 就被当成膜自己的角吸收掉了")
def test_paper_reach_cost_pad_strip_with_the_search_box():
    assert cg.judge(pasted(50.0, pad_strip_40, 6), SEARCH, replace(PAPER, paper_reach=200.0)).result != "success"


@pytest.mark.xfail(strict=True, reason="paper_reach 的代价：膜贴着、纸上 50 宽的硬边影子（没有拖影），"
                                       "别的位置看到真的角（离影子的外缘 50 个像素，在 paper_width 到 paper_reach 之间）判 fail，"
                                       "开了 paper_reach 就被当成膜自己的角吸收掉了：不只是纸在料片旁边的那一种")
def test_paper_reach_cost_sharp_shadow_with_the_search_box():
    assert cg.judge(attached_shadow(WHITE, 0.0, px=50.0), SEARCH, replace(P45, paper_reach=200.0)).result != "success"


def test_sharp_shadow_with_the_search_box_without_paper_reach_is_not_success():
    # 上面那一张不开 paper_reach：看到真的角的位置判 fail，挡住
    v, found = cg.judge_places(attached_shadow(WHITE, 0.0, px=50.0), SEARCH, P45)
    assert v.result != "success" and any(f.result == "fail" for f, _ in found), v.reason


# ======== 画面沿一个方向拖影 ======== #

SMEAR_REASON = "两条边在角附近都露出了料层（料片外面是白纸：间隔是暗的；画面沿一个方向拖影，料片的边和膜的边一样虚）"
SHARP_REASON = "两条边在角附近都露出了料层（料片外面是白纸：间隔是暗的，料片自己的边和膜的边都清楚）"


@pytest.fixture
def readings(monkeypatch):
    """记下每次 `_paper_backed` 的 (停在哪一条, 读数)。"""
    seen = []
    orig = cg._paper_backed

    def spy(*a, **k):
        r = orig(*a, **k)
        seen.append(r)
        return r

    monkeypatch.setattr(cg, "_paper_backed", spy)
    return seen


@pytest.mark.parametrize("kw", [
    dict(smear_y=5), dict(smear_y=7),     # 上下方向拖影：上边缘虚
    dict(smear_x=5), dict(smear_x=7),     # 左右方向拖影：左边缘虚
])
@pytest.mark.parametrize("width", [30.0, 45.0])
def test_lifted_on_paper_230_smeared_5_or_7_is_success_with_the_smear_reason(readings, kw, width):
    v = cg.judge(render(lifted(**kw)), SETUP, replace(PAPER, paper_width=width))
    assert v.result == "success" and v.reason == SMEAR_REASON, (kw, v.reason)
    assert len(readings) == 1 and readings[0][0] is None and readings[0][1]["smear"] == 1, (kw, readings)
    assert v.paper >= PAPER.paper_level and not v.one_edge


@pytest.mark.parametrize("kw", [dict(smear_x=5, smear_y=5), dict(smear_x=7, smear_y=7), dict(defocus=2.0), dict(defocus=2.5)])
def test_lifted_but_soft_in_both_directions_is_a_missed_lift(readings, kw):
    img = render(lifted(**kw))
    v = cg.judge(img, SETUP, PAPER)
    assert v.result == "unsure" and SMEAR_REASON not in v.reason, (kw, v.reason)
    assert [(stop, r["smear"]) for stop, r in readings] == [("4", 2)], (kw, readings)
    assert asdict(v) == asdict(cg.judge(img, SETUP, OFF))


@pytest.mark.parametrize("kw", [dict(smear_y=7), dict(smear_x=7), dict(smear_y=5, corner=(1110.0, 900.0))])
def test_lifted_and_smeared_with_the_search_box_is_success(kw):
    v, found = cg.judge_places(render(lifted(**kw)), SEARCH, PAPER)
    assert v.result == "success" and v.reason == SMEAR_REASON, (kw, v.reason)
    assert not any(f.result == "fail" for f, _ in found)


def test_smear_option_of_the_scene_is_off_by_default():
    # corner_world 的拖影：不写、写 0 或 1 都是不拖，画面逐个像素相同；写了才变
    s = lifted()
    assert (s.smear_x, s.smear_y) == (0, 0)
    img = render(s)
    assert np.array_equal(render(replace(s, smear_x=1, smear_y=1)), img)
    assert not np.array_equal(render(replace(s, smear_y=5)), img)


def test_review_options_of_the_scene_are_off_by_default():
    s = scene(paper_left=WHITE, paper_top=WHITE, shadow_px=50.0, shadow_k=60.0 / WHITE, shadow_sigma=1.5, smear_y=5)
    assert (s.line_grey, s.shadow_sigma_left, s.shadow_sigma_top, s.defocus) == (0.0, None, None, 0.0)
    img = render(s)
    assert np.array_equal(render(replace(s, line_grey=17.0, shadow_sigma_left=1.5, shadow_sigma_top=1.5, defocus=0.0)), img)
    for kw in (dict(line_grey=45.0), dict(shadow_sigma_left=3.0), dict(shadow_sigma_top=3.0), dict(defocus=1.0)):
        assert not np.array_equal(render(replace(s, **kw)), img), kw


def test_without_smear_the_reason_is_the_old_sentence(readings):
    v = cg.judge(render(lifted()), SETUP, PAPER)
    assert v.result == "success" and v.reason == SHARP_REASON
    assert readings[0][1]["smear"] == 0


def test_smeared_too_much_stops_at_rule_4(stops):
    # 竖着取 10 个像素平均：上边缘的读数刚过 PAPER_SMEAR_MAX（4.0）
    v = cg.judge(render(lifted(smear_y=10)), SETUP, PAPER)
    assert v.result != "success" and stops == ["4"], (v.reason, stops)


@pytest.mark.parametrize("kw", [dict(smear_y=13), dict(smear_x=13)])
def test_smeared_13_px_is_not_success(stops, kw):
    # 13 个像素时膜的边从暗到亮超过 rise（10），那条边的量测点不算数，根本走不到这条路；
    # 把 rise 放宽到 20 让它走到，停在第 4 条（读数 5 以上）。
    img = render(lifted(**kw))
    v = cg.judge(img, SETUP, PAPER)
    assert v.result != "success" and stops == [], (kw, v.reason, stops)
    v = cg.judge(img, SETUP, replace(PAPER, rise=20.0))
    assert v.result != "success" and stops == ["4"], (kw, v.reason, stops)


@pytest.mark.parametrize("paper", [WHITE, 400.0])
@pytest.mark.parametrize("smear", [0, 5, 7])
@pytest.mark.parametrize("axis", ["smear_x", "smear_y"])
def test_sigma_3_shadow_unsmeared_or_smeared_up_to_7_is_not_success(stops, paper, smear, axis):
    # 膜贴着，纸上的影子外缘虚化 σ 3：加了拖影，料片的边更虚，膜的边还是清楚的，两个读数差得多（或者超过 4.0）。
    v = cg.judge(attached_shadow(paper, 3.0, **{axis: smear}), SETUP, PAPER)
    assert v.result != "success" and stops == ["4"], (paper, smear, axis, v.reason, stops)


@pytest.mark.parametrize("sigma", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("axis", ["smear_x", "smear_y"])
def test_sharp_shadow_with_a_light_smear_is_not_success(stops, sigma, axis):
    # 50 宽的影子，外缘 σ 0 到 2，加 5 个像素的拖影：料片的边读数刚过 2.0，膜的边还锐，差得多
    v = cg.judge(attached_shadow(WHITE, sigma, px=50.0, **{axis: 5}), SETUP, PAPER)
    assert v.result != "success" and stops == ["4"], (sigma, axis, v.reason, stops)


@pytest.mark.parametrize("axis", ["smear_x", "smear_y"])
def test_soft_sharp_shadow_with_a_heavier_smear_is_not_success(stops, axis):
    v = cg.judge(attached_shadow(WHITE, 2.0, px=50.0, **{axis: 7}), SETUP, PAPER)
    assert v.result != "success" and stops == ["4"], (axis, v.reason, stops)


@pytest.mark.parametrize("kw", [dict(smear_y=10), dict(smear_y=13), dict(smear_x=7), dict(smear_x=5, smear_y=5)])
def test_without_paper_level_smeared_pictures_never_reach_the_route(monkeypatch, kw):
    calls = []
    for name in ("_paper_backed", "_film_tail", "_film_ramp", "_edge_ramp"):
        monkeypatch.setattr(cg, name, lambda *a, name=name, **k: calls.append(name))
    v = cg.judge(render(lifted(**kw)), SETUP, OFF)
    assert calls == [] and v.result != "success", (kw, v.reason)


@pytest.mark.parametrize("kw", [dict(smear_y=10), dict(smear_y=13), dict(smear_x=13)])
def test_failed_attempts_on_smeared_pictures_leave_every_field_as_without_paper_smear(kw):
    img = render(lifted(**kw))
    assert asdict(cg.judge(img, SETUP, PAPER)) == asdict(cg.judge(img, SETUP, OFF))


def test_failed_attempt_on_a_smeared_soft_shadow_leaves_every_field_as_without_paper_smear():
    img = attached_shadow(400.0, 3.0, smear_y=7)
    assert asdict(cg.judge(img, SETUP, PAPER)) == asdict(cg.judge(img, SETUP, OFF))


# ---- 原来就挡不住的那几种，加了一个方向的拖影以后照样挡不住（单看一个位置） ----


def smeared(img, sx=1, sy=1):
    """整张画面沿水平 / 竖直方向取 sx / sy 个像素的平均（画好之后再拖，噪声跟着拖：只给已知局限的那几张用）。"""
    return u8(cv2.blur(img.astype(np.float32), (sx, sy)))


def sharp_band_40():
    s = scene(paper_left=WHITE, paper_top=WHITE)
    dl, dt = inside(s)
    band = ((dl >= -40) & (dt >= -40)) & ((dl < 0) | (dt < 0)) & (dl < 700) & (dt < 700)
    return blend(render(s), np.full((2048, 2448), 35.0, np.float32), band, 0)


def sharp_patch_50():
    s = scene(paper_left=WHITE, paper_top=WHITE)
    dl, dt = inside(s)
    patch = ((dl >= 0) & (dt >= 0)) & ((dl < 50) | (dt < 50)) & (dl < 300) & (dt < 300)
    return blend(render(s), np.full((2048, 2448), 35.0, np.float32), patch, 0)


@pytest.mark.xfail(strict=True, reason="已知的局限：边界很硬的影子（σ 0 / 1、50 宽）加 7 个像素的拖影，"
                                       "料片的边和膜的边一起虚，和起来了又拖影的样子一样")
@pytest.mark.parametrize("sigma", [0.0, 1.0])
@pytest.mark.parametrize("axis", ["smear_x", "smear_y"])
def test_known_limit_sharp_shadow_smeared_7(sigma, axis):
    assert cg.judge(attached_shadow(WHITE, sigma, px=50.0, **{axis: 7}), SETUP, PAPER).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限加拖影：40 宽的硬边深灰带，拖 5 或 7 个像素以后照样过")
@pytest.mark.parametrize("sx,sy", [(1, 5), (5, 1), (1, 7), (7, 1)])
def test_known_limit_sharp_dark_band_smeared(sx, sy):
    assert cg.judge(smeared(sharp_band_40(), sx, sy), SETUP, PAPER).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限加拖影：膜上压着一块硬边的深灰东西，拖 5 或 7 个像素以后照样过")
@pytest.mark.parametrize("sx,sy", [(1, 5), (5, 1), (1, 7), (7, 1)])
def test_known_limit_sharp_dark_patch_smeared(sx, sy):
    assert cg.judge(smeared(sharp_patch_50(), sx, sy), SETUP, PAPER).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限加拖影、写了示例的 search_box：膜上压着一块硬边的深灰东西，"
                                       "没有一个位置看到真的角、判 fail（不拖影时也一样），拖 7 个像素以后照样判 success")
@pytest.mark.parametrize("sx,sy", [(1, 7), (7, 1)])
def test_known_limit_sharp_dark_patch_smeared_with_the_example_search_box(sx, sy):
    assert cg.judge(smeared(sharp_patch_50(), sx, sy), SEARCH, P45).result != "success"


def dark_cover(**kw):
    """膜贴着，角上盖着一块深灰东西（灰度 60）：从料片外面 45 个像素盖到里面 20 个像素、沿边 300 个像素；纸 150，画面没动。"""
    return render(scene(paper_left=150.0, paper_top=150.0, cover_grey=60.0, cover_out=45.0, cover_in=20.0, cover_len=300.0, **kw))


@pytest.mark.xfail(strict=True, reason="已知的局限：盖在角上的暗东西，左边硬、上边两条边界都是 8 个像素宽的直坡，"
                                       "画面没动；没有位置看到真的角，写了示例的 search_box 整套判 success（拖影那一支之前 unsure）")
def test_known_limit_dark_cover_with_straight_ramp_boundaries_with_the_example_search_box():
    assert cg.judge(dark_cover(cover_ramp_top=8.0), SEARCH, P45).result != "success"


def test_dark_cover_with_gaussian_boundaries_is_not_success():
    # 同一块东西，上边两条边界换成高斯 σ 2.5（钟形的坡）：挡得住
    assert cg.judge(dark_cover(cover_sigma_top=2.5), SEARCH, P45).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：同上那块东西换成左边两条边界是 8 个像素宽的直坡、上边硬，"
                                       "写了示例的 search_box 整套判 success")
def test_known_limit_dark_cover_with_straight_ramps_on_the_left():
    assert cg.judge(dark_cover(cover_ramp_left=8.0), SEARCH, P45).result != "success"


@pytest.mark.parametrize("kw", [dict(cover_ramp_top=10.0), dict(cover_ramp_left=10.0)])
def test_dark_cover_with_straight_ramps_10_wide_is_not_success(kw):
    # 直坡 9 个像素宽还过（上面那一种），10 个像素宽时料片的边读数超过 PAPER_SMEAR_MAX，挡住
    assert cg.judge(dark_cover(**kw), SEARCH, P45).result != "success", kw


CUP = dict(cup=True, cup_offset=(90.0, 90.0), cup_radius=75)


@pytest.mark.xfail(strict=True, reason="已知的局限：膜贴着，影子左边 σ 1、上边 σ 1.5，上下拖 9 个像素，"
                                       "真的角被吸盘盖住，写了示例的 search_box 也没有位置看到真的角，整套判 success")
def test_known_limit_shadow_smeared_with_the_true_corner_under_the_cup():
    img = attached_shadow(230.0, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=1.5, smear_y=9, **CUP)
    assert cg.judge(img, SEARCH, P45).result != "success"


def test_shadow_smeared_with_the_true_corner_under_the_cup_without_paper_smear_is_unsure():
    # 上面那一种和上边 σ 1、拖 7 个像素的：拖影那一支不开时 unsure；开着时判 success（第二种也是，记在这里）
    for top, k in ((1.5, 9), (1.0, 7)):
        img = attached_shadow(230.0, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=top, smear_y=k, **CUP)
        assert cg.judge(img, SEARCH, replace(P45, paper_smear=False)).result == "unsure", (top, k)
        assert cg.judge(img, SEARCH, P45).result == "success", (top, k)


@pytest.mark.xfail(strict=True, reason="已知的局限加拖影：纸在料片旁边、两条边外面露出灰块，拖 7 个像素以后照样过")
@pytest.mark.parametrize("sx,sy", [(1, 7), (7, 1)])
def test_known_limit_pad_strip_smeared_7(sx, sy):
    assert cg.judge(smeared(pasted(50.0, pad_strip_40, 6), sx, sy), SETUP, PAPER).result != "success"


@pytest.mark.parametrize("sx,sy", [(1, 5), (5, 1)])
def test_pad_strip_smeared_5_is_not_success(sx, sy):
    # 拖 5 个像素：纸的边读数刚过 2.0，灰块和膜之间那条边还锐，两个读数差得多，停在第 4 条
    assert cg.judge(smeared(pasted(50.0, pad_strip_40, 6), sx, sy), SETUP, PAPER).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限加拖影：暗线 12 加 18 宽的锐影子，paper_width 30 时拖 5 个像素照样过")
@pytest.mark.parametrize("axis", ["smear_x", "smear_y"])
def test_known_limit_sharp_shadow_beside_a_thick_edge_line_smeared(axis):
    img = render(scene(paper_left=WHITE, paper_top=WHITE, line_px=12, shadow_px=18, shadow_k=0.15, shadow_sigma=1.0, seed=2, **{axis: 5}))
    assert cg.judge(img, SETUP, PAPER).result != "success"


@pytest.mark.parametrize("axis", ["smear_x", "smear_y"])
@pytest.mark.parametrize("k", [5, 7])
def test_thick_line_shadow_smeared_does_not_take_the_route_with_paper_width_45(stops, axis, k):
    # 示例配置的 paper_width 45：拖影以后照样停在第 2 条（够宽的那一段不够长）
    img = render(scene(paper_left=WHITE, paper_top=WHITE, line_px=12, shadow_px=18, shadow_k=0.15, shadow_sigma=1.0, seed=2, **{axis: k}))
    cg.judge(img, SETUP, replace(PAPER, paper_width=45.0))
    assert None not in stops, (axis, k, stops)


P45 = replace(PAPER, paper_width=45.0)


@pytest.mark.parametrize("limits", [PAPER, P45])
@pytest.mark.parametrize("line_grey,line_px,sigma", [(45.0, 3, 2.5), (60.0, 3, 2.5), (45.0, 4, 3.0)])
def test_soft_shadow_beside_a_light_edge_line_is_not_success(stops, limits, line_grey, line_px, sigma):
    # 膜贴着、没有拖影：纸上 50 宽的影子（30）外缘虚，料片自己边上的暗线（45 / 60）比影子浅。膜的边那一侧是
    # “膜 | 暗线 | 影子”两级台阶，`_film_tail` 读成暗线的宽度，和虚的外缘差不多：原来两条边都走拖影那一支，判 success。
    img = attached_shadow(WHITE, sigma, grey=30.0, px=50.0, line_px=line_px, line_grey=line_grey)
    v = cg.judge(img, SETUP, limits)
    assert v.result != "success" and stops == ["4"], (v.reason, stops)


@pytest.mark.parametrize("limits", [PAPER, P45])
@pytest.mark.parametrize("paper,sigma,kw", [
    (330.0, 2.5, dict(smear_x=7, smear_y=7)),     # 外缘虚的影子，两个方向都拖影
    (400.0, 2.0, dict(defocus=2.5)),              # 外缘虚的影子，整张失焦
    (WHITE, 1.0, dict(smear_x=9, smear_y=9)),     # 边界硬的影子，两个方向都拖 9 个像素
])
def test_soft_in_both_directions_is_not_success(stops, limits, paper, sigma, kw):
    # 膜贴着、纸上 50 宽的影子，整张图两个方向都虚：原来两条边都走拖影那一支、方向也不看，判 success（还写“沿一个方向拖影”）。
    v = cg.judge(attached_shadow(paper, sigma, px=50.0, **kw), SETUP, limits)
    assert v.result != "success" and stops == ["4"], (v.reason, stops)


@pytest.mark.parametrize("limits", [PAPER, P45])
def test_wide_shadow_at_a_grazing_angle_is_not_success(stops, limits):
    # 膜贴着、没有拖影：上边缘斜 -8 度，纸上 100 宽的影子，左边外缘 σ 2、上边 σ 1。左边那一侧离角近的量测点，
    # 膜的边的剖面斜着跨过另一条边界，读数跟着变虚：原来左边走拖影那一支，判 success。
    img = attached_shadow(WHITE, 0.0, px=100.0, corner=(1150.0, 980.0), tilt_top=-8.0, shadow_sigma_left=2.0, shadow_sigma_top=1.0)
    v = cg.judge(img, SETUP, limits)
    assert v.result != "success" and stops == ["4"], (v.reason, stops)


@pytest.mark.parametrize("limits", [PAPER, P45])
def test_shadow_soft_on_one_edge_beside_a_light_edge_line_is_not_success(stops, limits):
    # 膜贴着、没有拖影：纸上 50 宽的影子（30）左边硬（σ 1）上边虚（σ 2.5），料片边上的暗线（45、3 个像素）比影子浅。
    # 只有上边虚，上边那一侧膜的边是“膜 | 暗线 | 影子”两级台阶、被画面本身的那一点模糊磨圆，
    # 读数一样虚、各点一样匀、比例也在坡的范围里（只看这三样时过）；挡住它的是两条边的形状（直坡、没有陡的台阶）。
    img = attached_shadow(WHITE, 0.0, grey=30.0, px=50.0, line_px=3, line_grey=45.0, shadow_sigma_left=1.0, shadow_sigma_top=2.5)
    v = cg.judge(img, SETUP, limits)
    assert v.result != "success" and stops == ["4"], (v.reason, stops)


def test_smeared_shadow_soft_on_the_smeared_edge_beside_a_light_edge_line_is_not_success(stops):
    # 真的沿上下拖了 5 个像素，影子左边硬（σ 1）、上边虚（σ 2.5），料片边上的暗线（60、3 个像素）比影子（30）浅：
    # 拖影以后膜的边真的虚了；挡住它的是料片的边那一侧不是一条直坡（虚的外缘再拖影）。
    img = attached_shadow(WHITE, 0.0, grey=30.0, px=50.0, line_px=3, line_grey=60.0, shadow_sigma_left=1.0, shadow_sigma_top=2.5, smear_y=5)
    v = cg.judge(img, SETUP, P45)
    assert v.result != "success" and stops == ["4"], (v.reason, stops)


def test_sharp_shadow_smeared_both_ways_with_the_example_search_box_is_not_success():
    # 示例配置（paper_width 45、search_box）：膜贴着、纸上 50 宽的硬边影子（σ 1），两个方向都拖 9 个像素：原来判 success
    v = cg.judge(attached_shadow(WHITE, 1.0, px=50.0, smear_x=9, smear_y=9), SEARCH, P45)
    assert v.result != "success", v.reason


def hard_band_beside_a_thick_line(k):
    """膜贴着、料片边上 8 个像素的暗线、外面紧挨着 45 宽的硬边影子（35，σ 0），整张上下拖 k 个像素。"""
    return attached_shadow(WHITE, 0.0, grey=35.0, px=45.0, line_px=8, smear_y=k)


@pytest.mark.xfail(strict=True, reason="已知的局限：至少 paper_width 宽的硬边暗带单看一个位置本来就过；写了 search_box 时只靠"
                                       "看到真的角的位置挡住，整张上下拖 7 个像素以后这样的位置没有了，判 success（拖影那一支之前是 unsure）")
def test_known_limit_hard_band_smeared_7_with_the_example_search_box():
    assert cg.judge(hard_band_beside_a_thick_line(7), SEARCH, P45).result != "success"


def test_hard_band_smeared_5_with_the_example_search_box_is_not_success():
    v, found = cg.judge_places(hard_band_beside_a_thick_line(5), SEARCH, P45)
    assert v.result != "success" and any(f.result == "fail" for f, _ in found), v.reason


def test_sharp_shadow_smeared_7_beside_the_default_edge_line_with_the_example_search_box_is_not_success():
    img = attached_shadow(WHITE, 1.0, px=50.0, smear_y=7)
    assert cg.judge(img, SETUP, P45).result == "success"
    v, found = cg.judge_places(img, SEARCH, P45)
    assert v.result != "success" and any(f.result == "fail" for f, _ in found), v.reason


@pytest.mark.xfail(strict=True, reason="已知的局限：膜贴着、纸上 50 宽的影子左边硬（σ 1）、上边只虚一点（σ 1.5），"
                                       "再上下拖 9 个像素：料片的边读成一条直坡（比例 0.456），单看一个位置判 success")
def test_known_limit_shadow_nearly_hard_on_the_smeared_edge():
    img = attached_shadow(WHITE, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=1.5, smear_y=9)
    assert cg.judge(img, SETUP, P45).result != "success"


def test_shadow_nearly_hard_on_one_edge_without_smear_or_with_the_search_box_is_not_success(stops):
    # 上面那一种：不拖影时停在第 4 条（上边读数 2.0 多一点、膜的边锐）；写了示例的 search_box 时还有 2 个位置看到真的角、判 fail
    img = attached_shadow(WHITE, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=1.5)
    assert cg.judge(img, SETUP, P45).result != "success" and stops == ["4"], stops
    v, found = cg.judge_places(attached_shadow(WHITE, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=1.5, smear_y=9), SEARCH, P45)
    assert v.result != "success" and any(f.result == "fail" for f, _ in found), v.reason


@pytest.mark.parametrize("k", [8, 9, 10, 11])
def test_shadow_sigma_2_on_the_smeared_edge_is_not_success(stops, k):
    # 上边虚到 σ 2 时，拖 8 到 11 个像素都挡住（第 4 条）
    img = attached_shadow(WHITE, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=2.0, smear_y=k)
    assert cg.judge(img, SETUP, P45).result != "success" and stops == ["4"], (k, stops)


@pytest.mark.parametrize("paper", [230.0, 300.0])
@pytest.mark.parametrize("k", [8, 9, 10, 11])
def test_shadow_sigma_1_9_on_the_smeared_edge_is_not_success(stops, paper, k):
    # σ 1.9 是试过的图里第一个都挡得住的（纸拍满、真值 300 时 σ 1.8 拖 10 个像素还过，见下面），中间没有余量
    img = attached_shadow(paper, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=1.9, smear_y=k)
    assert cg.judge(img, SETUP, P45).result != "success" and stops == ["4"], (paper, k, stops)


@pytest.mark.xfail(strict=True, reason="已知的局限：纸拍满（真值 300），影子左边 σ 1、上边 σ 1.8，"
                                       "上下拖 10 个像素，单看一个位置判 success")
def test_known_limit_shadow_sigma_1_8_on_overexposed_paper_smeared_10():
    img = attached_shadow(300.0, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=1.8, smear_y=10)
    assert cg.judge(img, SETUP, P45).result != "success"


@pytest.mark.parametrize("paper,kw", [(180.0, dict(smear_y=7)), (255.0, dict(smear_y=9)), (260.0, dict(smear_x=5)), (150.0, dict(smear_y=5))])
def test_lifted_and_smeared_on_other_paper_levels_is_success_with_the_smear_reason(paper, kw):
    v = cg.judge(render(lifted(paper_left=paper, paper_top=paper, **kw)), SETUP, P45)
    assert v.result == "success" and v.reason == SMEAR_REASON, (paper, kw, v.reason)


@pytest.mark.parametrize("kw", [
    dict(paper_left=280.0, paper_top=280.0, smear_y=5),     # 纸拍满一点、轻的拖影：料片的边最陡处 / 落差刚过 0.22
    dict(paper_left=330.0, paper_top=330.0, smear_y=9),     # 纸拍满、拖得重
    dict(paper_left=400.0, paper_top=400.0, smear_y=7),
    dict(paper_left=400.0, paper_top=400.0, smear_y=9),
    dict(defocus=1.5, smear_y=7),                           # 画面本身就有点虚、再拖影
])
def test_lifted_smeared_but_held_back_is_a_missed_lift(kw):
    assert cg.judge(render(lifted(**kw)), SETUP, P45).result == "unsure", kw


def test_lifted_with_a_light_smear_and_more_noise_is_a_missed_lift():
    # 拖 5 个像素没有余量：噪声加到 5 个灰度，料片的边最陡处 / 落差 0.221 到 0.223，刚过 0.22
    img = render(lifted(smear_y=5)).astype(np.float32)
    assert cg.judge(render(lifted(smear_y=5)), SETUP, P45).result == "success"
    for seed in (1, 2, 3):
        noisy = u8(img + np.random.default_rng(seed).normal(0, 5, img.shape))
        assert cg.judge(noisy, SETUP, P45).result == "unsure", seed


def film_band(sigma, k=1, grey=35.0, width=50.0, film=160):
    """膜贴着，膜上压着一条从料片的两条边起 `width` 宽的深灰带（`grey`）：外侧就是料片自己的边（硬的），
    里侧（膜那一侧）的边界按高斯虚化 `sigma`；整张画好以后再上下拖 k 个像素（噪声跟着拖）。

    `film` 超过 255 时是膜拍满之前的真值：画出来的膜是 255，带和膜之间的虚边按真值算、最后才截到 255。
    """
    from scipy.special import erf
    s = scene(paper_left=WHITE, paper_top=WHITE, film=film)
    dl, dt = inside(s)
    soft = lambda d: 0.5 * (1.0 + erf(d / (sigma * math.sqrt(2.0))))  # noqa: E731
    w = ((dl >= 0) & (dt >= 0) & (dl < 300) & (dt < 300)) * (1.0 - soft(dl - width) * soft(dt - width))
    base = render(s).astype(np.float32)
    if film > 255:
        # 膜上的像素全截成了 255（真值 film 加噪声）：换回真值，再和带混
        base[base == 255] = film
    return smeared(u8(base * (1 - w) + grey * w), 1, k)


@pytest.mark.xfail(strict=True, reason="已知的局限：膜上压着一条从两条边起 50 宽的深灰带，"
                                       "里侧的边虚化 σ 2（不到 σ 3，第 5 条挡不住），判 success")
def test_known_limit_band_on_the_film_with_a_slightly_soft_inner_side():
    assert cg.judge(film_band(2.0), SETUP, P45).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：同上那一条带，整张上下拖 9 个像素以后照样判 success（走拖影那一支）")
def test_known_limit_band_on_the_film_with_a_slightly_soft_inner_side_smeared_9():
    assert cg.judge(film_band(2.0, k=9), SETUP, P45).result != "success"


@pytest.mark.parametrize("sigma,k", [(2.0, 5), (2.0, 6), (2.0, 7), (2.0, 8), (2.5, 1), (2.5, 7), (2.5, 9), (3.0, 1), (3.0, 9)])
def test_band_on_the_film_sigma_2_smeared_5_to_8_or_sigma_2_5_and_more_is_not_success(sigma, k):
    assert cg.judge(film_band(sigma, k=k), SETUP, P45).result != "success", (sigma, k)


@pytest.mark.xfail(strict=True, reason="已知的局限：膜上那条带里侧 σ 1.5，"
                                       "上下拖 7 个像素以后走拖影那一支判 success（不拖影时走清楚那一支本来就过）")
def test_known_limit_band_on_the_film_sigma_1_5_smeared_7():
    assert cg.judge(film_band(1.5, k=7), SETUP, P45).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：膜拍满（真值超过 255）时，"
                                       "膜上那条带的里侧虚到 σ 3 也过第 5 条（`_film_edge_clear` 只看亮的那一半，拍满把它截掉了）")
@pytest.mark.parametrize("film,sigma,k", [(400, 3.0, 1), (600, 4.0, 1), (600, 3.0, 7)])
def test_known_limit_band_on_an_overexposed_film(film, sigma, k):
    assert cg.judge(film_band(sigma, k=k, film=film), SETUP, P45).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：膜的真值 280，膜上那条带的里侧 σ 2.5，不拖影也过第 5 条")
def test_known_limit_band_on_a_film_just_above_the_sensor_with_sigma_2_5():
    assert cg.judge(film_band(2.5, film=280), SETUP, P45).result != "success"


def test_band_on_a_film_just_above_the_sensor_with_sigma_3_is_not_success():
    # 真值 280：里侧 σ 3 不拖影还挡得住（第 5 条）；σ 2.5 时已经过了（上面那一种）
    assert cg.judge(film_band(3.0, film=280), SETUP, P45).result != "success"


@pytest.mark.parametrize("limits", [PAPER, P45])
@pytest.mark.parametrize("top,k", [(2.0, 7), (2.5, 7), (3.0, 9)])
def test_saturated_paper_shadow_soft_on_one_edge_smeared_is_not_success(stops, limits, top, k):
    # 纸拍满（真值 400）、影子左边硬（σ 1）上边虚，再上下拖：截掉亮的一半以后虚的外缘读数变短，和拖影的膜的边对得上，
    # 原来判 success。挡住它的是料片的边那一侧：虚的外缘再拖影不是一条直坡（比例低于 0.44）。
    img = attached_shadow(400.0, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=top, smear_y=k)
    v = cg.judge(img, SETUP, limits)
    assert v.result != "success" and stops == ["4"], (top, k, v.reason, stops)


def test_saturated_paper_shadow_soft_on_one_edge_smeared_with_the_search_box_is_not_success():
    # 上面那一种（上边 σ 2.5、拖 7 个像素），写了示例的 search_box
    img = attached_shadow(400.0, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=2.5, smear_y=7)
    assert cg.judge(img, SEARCH, P45).result != "success"


# ---- `_film_tail`：在手写的剖面上 ----

# 膜的边：间隔（料层，暗）在坐标小的一边，膜（亮）在坐标大的一边。倒过来（膜一侧在前）就是上面的 PROFILE，读数 1.95。
FILM_PROFILE = PROFILE[::-1]
FILM_LIMITS = cg.Limits(ok_width=20.0, ng_width=11.0)


def film_picture(columns, across=100, along=400, upright=False):
    """`columns` 是 {列: (膜的边的位置, 剖面)}：在那一列上以膜的边为中心放这条剖面（两侧各 12 个像素），其余是 0。upright 时转置成左边缘的样子。"""
    g = np.zeros((across, along), np.float32)
    for t, (e, prof) in columns.items():
        # 出了照片的部分不画
        lo, hi = max(e - 12, 0), min(e + 13, across)
        if 0 <= t < along and lo < hi:
            g[lo:hi, t] = np.asarray(prof, np.float32)[lo - (e - 12):hi - (e - 12)]
    return np.ascontiguousarray(g.T) if upright else g


def film_tail(g, samples, origin=100.0, offset=30.0, span=120.0, upright=False, limits=FILM_LIMITS):
    return cg._film_tail(g, cg.Line(0.0, offset, 0, 0), samples, origin, upright, span, limits)


def good(n, start=12, width=20.0):
    """离角 start、start + 4、…… 的 n 个算数的量测点，间隔都是 width。"""
    return [cg.Sample(float(start + 4 * i), width, True, 10.0) for i in range(n)]


def placed(samples, prof=FILM_PROFILE, origin=100, offset=30):
    """每个量测点那一列、膜的边上放一条剖面。"""
    return {int(round(origin + s.along)): (int(round(offset)) + int(s.width), prof) for s in samples}


@pytest.mark.parametrize("upright", [False, True])
def test_film_tail_reads_a_known_profile(upright):
    s = good(10)
    assert film_tail(film_picture(placed(s), upright=upright), s, upright=upright) == pytest.approx(1.95)
    # 剖面没有倒过来（料层在前）：一开始就已经落下去了，量不了
    assert film_tail(film_picture(placed(s, prof=PROFILE), upright=upright), s, upright=upright) == float(cg.EDGE_REACH)
    # 6 个点正好够，5 个不够
    assert film_tail(film_picture(placed(s[:6]), upright=upright), s[:6], upright=upright) == pytest.approx(1.95)
    assert film_tail(film_picture(placed(s[:5]), upright=upright), s[:5], upright=upright) == float(cg.EDGE_REACH)
    # 落差正好 40 的算，39 的不算（倒过来之后膜一侧 70 / 69，料层一侧 30）
    for hi, ok in ((70, True), (69, False)):
        prof = ([hi] * 13 + [50] + [30] * 11)[::-1]
        r = film_tail(film_picture(placed(s, prof=prof), upright=upright), s, upright=upright)
        assert (r < cg.EDGE_REACH) == ok, (hi, r)
    # 各点取中位数：一大半量得了，其余量不了
    cols = {**placed(s), **placed(s[::3], prof=[120] * 25)}
    assert film_tail(film_picture(cols, upright=upright), s, upright=upright) == pytest.approx(1.95)


def one_more(extra, upright=False, across=100, origin=100.0, offset=30.0, span=120.0, limits=FILM_LIMITS):
    """离角 12 到 28 的 5 个算数的点加上 `extra`（每个都放了剖面）：`extra` 算数时一共 6 个，读数 1.95；不算时不到 6 个，读数 EDGE_REACH。"""
    s = good(5)
    cols = {**placed(s, origin=origin, offset=offset), **placed(extra, origin=origin, offset=offset)}
    return film_tail(film_picture(cols, across=across, upright=upright), s + extra, origin=origin, offset=offset, span=span,
                     upright=upright, limits=limits)


@pytest.mark.parametrize("upright", [False, True])
def test_film_tail_uses_only_samples_that_count(upright):
    reach = float(cg.EDGE_REACH)
    on = lambda along=40.0, width=20.0, valid=True, **kw: one_more([cg.Sample(along, width, valid, 10.0)], upright=upright, **kw)  # noqa: E731
    assert on() == pytest.approx(1.95)
    # 不算数的点
    assert on(valid=False) == reach
    # 间隔正好 ok_width 的算，窄一点的不算
    assert on(width=20.0) == pytest.approx(1.95)
    assert on(width=19.9) == reach
    # 太宽：RUN_MAX 以上不算（画面放宽到膜的边进得去）
    assert on(width=cg.RUN_MAX - 1.0, across=600) == pytest.approx(1.95)
    assert on(width=float(cg.RUN_MAX), across=600) == reach
    # 离角超过 ALONG_START + span 的不算（span 是算作露出的长度，最多 EDGE_SPAN）
    assert on(along=12.0 + 60.0, span=60.0) == pytest.approx(1.95)
    assert on(along=12.0 + 60.5, span=60.0) == reach


@pytest.mark.parametrize("upright", [False, True])
def test_film_tail_at_the_picture_border(upright):
    reach = float(cg.EDGE_REACH)
    on = lambda width, along=40.0, **kw: one_more([cg.Sample(along, width, True, 10.0)], upright=upright, **kw)  # noqa: E731
    # 直线在 30，膜的边在 30 + int(宽度)；剖面两侧各 12 个像素都要在照片里（照片垂直方向 100 个像素）
    assert on(float(87 - 30)) == pytest.approx(1.95)
    assert on(float(88 - 30)) == reach
    # 靠照片起点的那一头：直线在 -8 时宽度 20 的膜的边在 12，正好还量得了；宽度 19 时在 11，量不了
    wide_open = replace(FILM_LIMITS, ok_width=10.0)
    assert on(19.0, offset=-8.0, limits=wide_open) == reach
    assert on(20.0, offset=-8.0, limits=wide_open) == pytest.approx(1.95)
    # 沿边方向出了照片（沿边 400 个像素，角在 100：离角 299 是最后一列）
    assert on(20.0, along=299.0, span=400.0) == pytest.approx(1.95)
    assert on(20.0, along=300.0, span=400.0) == reach


def test_film_tail_rounds_like_film_edge_clear():
    # 沿边 int(round(origin + along))，垂直方向 int(round(直线)) + int(宽度)：origin 100.4、直线 30.6、宽度 20.9 时读的是 (112, 51)
    s = [cg.Sample(12.0 + 4 * i, 20.9, True, 10.0) for i in range(8)]
    cols = {int(round(100.4 + x.along)): (31 + 20, FILM_PROFILE) for x in s}
    assert film_tail(film_picture(cols), s, origin=100.4, offset=30.6) == pytest.approx(1.95)
    cols = {int(round(100.4 + x.along)): (31 + 21, FILM_PROFILE) for x in s}
    assert film_tail(film_picture(cols), s, origin=100.4, offset=30.6) != pytest.approx(1.95)
    # 沿边也是四舍五入，不是截掉小数：origin 100.6 时读的是第 113、117、…… 列，第 112、116、…… 列是空的
    cols = {int(round(100.6 + x.along)): (31 + 20, FILM_PROFILE) for x in s}
    assert film_tail(film_picture(cols), s, origin=100.6, offset=30.6) == pytest.approx(1.95)
    cols = {int(100.6 + x.along): (31 + 20, FILM_PROFILE) for x in s}
    assert film_tail(film_picture(cols), s, origin=100.6, offset=30.6) == float(cg.EDGE_REACH)


# ---- 第 4、5 条的门限正好在边上（读数换成给定的数） ----


def test_smear_branch_limits(monkeypatch, route):
    def stop(**kw):
        return stop_with(monkeypatch, route, **{**dict(side=200.0, seen=1.0, film=1.0, ramp=(0.0, 0.5, 0.1), sheet=(0.5, 0.1)), **kw})

    for side in (0, 1):
        # 两条边里拖影的是哪一条：(左边, 上边)
        one = (lambda t: (t, 1.0)) if side == 0 else (lambda t: (1.0, t))
        # 正好 2.0 还是清楚的那一支：不看膜的边
        assert stop(tail=one(2.0), film_tail=0.0) is None
        # 2.01 走拖影那一支：同一侧膜的边要不小于 2.0
        assert stop(tail=one(2.01), film_tail=2.0) is None
        assert stop(tail=one(2.01), film_tail=1.99) == "4"
        # 两个读数相差正好 0.75 算过，0.76 不过，膜的边比料片的边虚、锐都一样
        assert stop(tail=one(3.0), film_tail=2.25) is None
        assert stop(tail=one(3.0), film_tail=3.75) is None
        assert stop(tail=one(3.0), film_tail=2.24) == "4"
        assert stop(tail=one(3.0), film_tail=3.76) == "4"
        # 拖影的那一侧最多 4.0
        assert stop(tail=one(4.0), film_tail=4.0) is None
        assert stop(tail=one(4.01), film_tail=4.01) == "4"
        # 另一条清楚的边照样要 `_edge_seen` 够
        assert stop(tail=one(3.0), film_tail=3.0, seen=0.8) is None
        assert stop(tail=one(3.0), film_tail=3.0, seen=0.79) == "4"
        # 第 5 条：清楚的那一条单独看膜的边，0.5 过、0.49 不过；两条边一起的 0.7（FILM_CLEAR）这时不看
        assert stop(tail=one(3.0), film_tail=3.0, film=0.5) is None
        assert stop(tail=one(3.0), film_tail=3.0, film=0.69) is None
        assert stop(tail=one(3.0), film_tail=3.0, film=0.49) == "5"
        # 拖影那一侧膜的边要匀（各点读数第 75 减第 25 百分位不超过 0.75）、是一段连续的坡（比例在 0.25 到 0.65 之间，两头都算）
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.75, 0.5, 0.1)) is None
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.76, 0.5, 0.1)) == "4"
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.0, 0.25, 0.1)) is None
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.0, 0.65, 0.1)) is None
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.0, 0.24, 0.1)) == "4"
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.0, 0.66, 0.1)) == "4"
        # 膜的边真的虚：最陡处 / 落差的中位数不超过 0.22（正好算过）
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.0, 0.5, 0.22)) is None
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.0, 0.5, 0.221)) == "4"
        # 同一侧料片的边也要像拖出来的：比例不小于 0.44（正好算过；高斯的边 0.41）、最陡处 / 落差不超过 0.22
        assert stop(tail=one(3.0), film_tail=3.0, sheet=(0.44, 0.1)) is None
        assert stop(tail=one(3.0), film_tail=3.0, sheet=(0.439, 0.1)) == "4"
        assert stop(tail=one(3.0), film_tail=3.0, sheet=(0.9, 0.1)) is None
        assert stop(tail=one(3.0), film_tail=3.0, sheet=(0.5, 0.22)) is None
        assert stop(tail=one(3.0), film_tail=3.0, sheet=(0.5, 0.221)) == "4"
        assert stop(tail=one(3.0), film_tail=3.0, sheet=(-1.0, 1.0)) == "4"
        # 量不了（`_film_ramp` 读成 (EDGE_REACH, -1, 1)）
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(float(cg.EDGE_REACH), -1.0, 1.0)) == "4"
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.0, -1.0, 0.1)) == "4"
        assert stop(tail=one(3.0), film_tail=3.0, ramp=(0.0, 0.5, 1.0)) == "4"
        # 清楚的那一支不看这几个
        assert stop(tail=one(2.0), film_tail=0.0, ramp=(float(cg.EDGE_REACH), -1.0, 1.0), sheet=(-1.0, 1.0)) is None
    assert stop(tail=3.0, film_tail=3.0, film=1.0, seen=1.0) == "4"
    assert stop(tail=(2.01, 2.01), film_tail=2.01) == "4"
    assert stop(tail=(3.0, 4.01), film_tail=3.0) == "4"
    # 两条边都清楚：和原来一样，两条边一起看膜的边（0.7）
    assert stop(tail=1.0, film=0.69) == "5"


def test_smear_branch_reads_the_right_edge(monkeypatch, route):
    # 拖影的是上边：`_film_tail` 只量上边（上边缘的量测点、cx、不是 upright、上边算作露出的长度）；
    # 第 5 条只用左边的量测点算 `_film_edge_clear`；`_edge_seen` 只量左边。
    g, left, top, left_s, top_s, setup, limits, base, is_dark = route
    cx, cy = cg.corner_of(left, top)
    base = {**base, "left_len": 300.0, "top_len": 100.0}
    calls = []
    monkeypatch.setattr(cg, "_edge_tail", lambda g, line, start, length, upright: 1.0 if upright else 3.0)
    monkeypatch.setattr(cg, "_edge_seen", lambda g, line, start, length, upright: calls.append(("seen", line, upright)) or 1.0)
    monkeypatch.setattr(cg, "_film_tail", lambda g, line, samples, origin, upright, span, limits:
                        calls.append(("film_tail", line, samples, origin, upright, span)) or 3.0)
    monkeypatch.setattr(cg, "_film_ramp", lambda g, line, samples, origin, upright, span, lim:
                        calls.append(("ramp", line, samples, origin, upright, span, lim)) or (0.0, 0.5, 0.1))
    monkeypatch.setattr(cg, "_edge_ramp", lambda g, line, start, length, upright:
                        calls.append(("sheet", line, start, length, upright)) or (0.5, 0.1))
    monkeypatch.setattr(cg, "_film_edge_clear", lambda g, l, t, ls, ts, lim: calls.append(("clear", ls, ts)) or 1.0)
    monkeypatch.setattr(cg, "_paper_side", lambda *a: 200.0)
    stop, r = cg._paper_backed(g, left, top, left_s, top_s, setup, limits, base, is_dark)
    assert stop is None and r["smear"] == 1 and r["tail"] == 3.0 and r["edge"] == 1.0
    assert calls == [("film_tail", top, top_s, cx, False, 100.0), ("sheet", top, cx + cg.ALONG_START, 100.0, False),
                     ("ramp", top, top_s, cx, False, 100.0, limits), ("seen", left, True), ("clear", left_s, [])]
    # 换成左边拖影
    calls.clear()
    monkeypatch.setattr(cg, "_edge_tail", lambda g, line, start, length, upright: 3.0 if upright else 1.0)
    stop, r = cg._paper_backed(g, left, top, left_s, top_s, setup, limits, base, is_dark)
    assert stop is None and r["smear"] == 1
    assert calls == [("film_tail", left, left_s, cy, True, 120.0), ("sheet", left, cy + cg.ALONG_START, 120.0, True),
                     ("ramp", left, left_s, cy, True, 120.0, limits), ("seen", top, False), ("clear", [], top_s)]
    calls.clear()
    monkeypatch.setattr(cg, "_edge_tail", lambda *a: 3.0)
    stop, r = cg._paper_backed(g, left, top, left_s, top_s, setup, limits, base, is_dark)
    assert stop == "4" and r["smear"] == 2 and r["edge"] == 0.0 and r["tail"] == 3.0
    assert calls == []


def test_smear_branch_film_tail_counts_samples_from_ok_width(monkeypatch, route):
    # `_film_tail` 拿配置里的门限（ok_width 15），不是第 2 条换过的那一份（ok_width 换成 paper_width 30）：
    # 间隔 15 到 30 宽的量测点在膜的边上也算数
    g, left, top, left_s, top_s, setup, limits, base, is_dark = route
    assert (limits.ok_width, limits.paper_width) == (15.0, 30.0)
    got = []
    monkeypatch.setattr(cg, "_edge_tail", lambda g, line, start, length, upright: 1.0 if upright else 3.0)
    monkeypatch.setattr(cg, "_film_tail", lambda g, line, samples, origin, upright, span, lim: got.append(lim) or 3.0)
    monkeypatch.setattr(cg, "_film_ramp", lambda g, line, samples, origin, upright, span, lim: got.append(lim) or (0.0, 0.5, 0.1))
    monkeypatch.setattr(cg, "_edge_ramp", lambda *a: (0.5, 0.1))
    monkeypatch.setattr(cg, "_paper_side", lambda *a: 200.0)
    assert cg._paper_backed(g, left, top, left_s, top_s, setup, limits, base, is_dark)[0] is None
    assert got == [limits, limits] and got[0].ok_width == 15.0


def test_smear_branch_is_not_entered_when_an_edge_is_beyond_the_max(monkeypatch, route):
    # 便宜的先看：有一条边超过 4.0，`_film_tail`、`_edge_seen` 都不用算
    calls = []
    monkeypatch.setattr(cg, "_edge_tail", lambda g, line, start, length, upright: 4.5 if upright else 1.0)
    for name in ("_film_tail", "_film_ramp", "_edge_ramp", "_edge_seen", "_film_edge_clear"):
        monkeypatch.setattr(cg, name, lambda *a, name=name: calls.append(name) or 1.0)
    stop, r = cg._paper_backed(*route)
    assert stop == "4" and calls == [] and r["tail"] == 4.5


def test_film_tail_shares_the_reading_with_edge_tail():
    # `_edge_tail` 的读数和拆出 `_tail_rows` 之前逐位相同：照原来那样逐列算一遍对比
    rng = np.random.default_rng(3)
    g = rng.uniform(0, 255, (300, 400)).astype(np.float32)
    g[:150] += 120
    for line, upright in ((cg.Line(0.02, 150.0, 0, 0), False), (cg.Line(-0.03, 160.0, 0, 0), False),
                          (cg.Line(0.02, 150.0, 0, 0), True)):
        pic = np.ascontiguousarray(g.T) if upright else g
        got = cg._edge_tail(pic, line, 50, 200, upright)
        t = np.arange(50, 250)
        e = np.rint(line.slope * t + line.offset).astype(np.int64)
        ref = []
        for ti, ei in zip(t, e):
            p = (pic[ti, ei - 12:ei + 13] if upright else pic[ei - 12:ei + 13, ti]).astype(np.float64)
            hi, lo = np.median(p[:5]), np.median(p[16:])
            fall = hi - lo
            pos = []
            for frac in (0.5, 0.1):
                level = lo + frac * fall
                below = p <= level
                k = int(below.argmax())
                if not below.any() or k == 0:
                    break
                pos.append(k - 1 + (p[k - 1] - level) / max(p[k - 1] - p[k], 1e-6))
            ref.append(float(pos[1] - pos[0]) if len(pos) == 2 and fall >= 40 else 12.0)
        assert got == float(np.median(ref)), (line, got)


@pytest.mark.parametrize("upright", [False, True])
def test_film_tail_reads_as_before_the_shared_profiles(upright):
    # `_film_tail` 的读数和拆出取剖面的那一段之前逐位相同：照原来那样逐个量测点取剖面、逐行算一遍对比
    rng = np.random.default_rng(5)
    g = rng.uniform(0, 255, (300, 400)).astype(np.float32)
    g[:, :] += np.where(np.arange(300)[:, None] > 60, 120, 0)
    line = cg.Line(0.03, 30.0, 0, 0)
    s = [cg.Sample(12.0 + 3.7 * i, 20.0 + 1.3 * (i % 7), i % 5 != 0, 10.0) for i in range(40)]
    pic = np.ascontiguousarray(g.T) if upright else g
    lim = FILM_LIMITS
    ref = []
    for x in s:
        if not (x.valid and lim.ok_width <= x.width < cg.RUN_MAX) or x.along > cg.ALONG_START + 100.0:
            continue
        t = int(round(100.0 + x.along))
        e = int(round(line.at(t))) + int(x.width)
        p = (pic[t, e - 12:e + 13] if upright else pic[e - 12:e + 13, t])[::-1].astype(np.float64)
        hi, lo = np.median(p[:5]), np.median(p[16:])
        fall = hi - lo
        pos = []
        for frac in (0.5, 0.1):
            level = lo + frac * fall
            below = p <= level
            k = int(below.argmax())
            if not below.any() or k == 0:
                break
            pos.append(k - 1 + (p[k - 1] - level) / max(p[k - 1] - p[k], 1e-6))
        ref.append(float(pos[1] - pos[0]) if len(pos) == 2 and fall >= 40 else 12.0)
    assert len(ref) >= 6
    assert cg._film_tail(pic, line, s, 100.0, upright, 100.0, lim) == float(np.median(ref))


# ---- 拖影那一侧膜的边 ----
# 剖面是膜一侧在前（亮）、料层一侧在后（暗），25 个像素，和 `_film_tail` 倒过来以后一样。


def ramp(start, step, hi=200.0, lo=40.0):
    """从第 `start` 个像素起每个像素降 `step`，从 hi 一直降到 lo 的直坡。"""
    return np.clip(hi - step * (np.arange(25) - start), lo, hi)


def two_steps(line_grey, width=3, at=10, film=160.0, gap=30.0):
    """膜 | `width` 个像素的暗线（`line_grey`）| 间隔：两级都是一个像素就跳过去的台阶。"""
    p = np.full(25, gap)
    p[:at] = film
    p[at:at + width] = line_grey
    return p


def test_ramp_front_on_known_profiles():
    rows = lambda p, n=8: np.repeat(np.asarray(p, np.float64)[None, :], n, axis=0)  # noqa: E731
    # 直坡：0.5 在 12、0.3 在 13.6、0.1 在 15.2，比例 0.5；陡一点的直坡也是 0.5
    assert cg._ramp_front(rows(ramp(8, 20.0))) == pytest.approx(0.5)
    assert cg._ramp_front(rows(ramp(8, 40.0))) == pytest.approx(0.5)
    # 两级台阶相隔 3 个像素：0.5 和 0.3 都落在第一级（暗线 60）上，比例接近 0；暗线 80 时 0.5 在第一级、0.3 和 0.1 在第二级，接近 1
    # （暗线 60：0.5 在 9.65、0.3 在 9.91、0.1 在 12 + 17 / 30）
    assert cg._ramp_front(rows(two_steps(60.0))) == pytest.approx(0.26 / (12.0 + 17.0 / 30.0 - 9.65))
    assert cg._ramp_front(rows(two_steps(60.0))) < 0.25
    assert cg._ramp_front(rows(two_steps(80.0))) > 0.65
    # 坡中间停一段（80 的平台，在 0.3 和 0.1 的高度之间）：0.3 到 0.1 之间多走 3 个像素，比例变小
    # （0.5 在 12、0.3 在 13.6、0.1 在 18.2）
    plateau = np.concatenate([ramp(8, 20.0)[:14], [80.0] * 3, ramp(8, 20.0)[14:22]])
    assert cg._ramp_front(rows(plateau)) == pytest.approx((13.6 - 12.0) / (18.2 - 12.0))
    # 平台正好在某个高度上（等于 0.3 的高度 88）：“落到它以下”含等于，落在平台的第一个像素
    flat88 = np.array([200.0] * 10 + [120.0, 88.0, 88.0, 88.0, 56.0] + [40.0] * 10)
    assert cg._ramp_front(rows(flat88)) == pytest.approx((11.0 - 10.0) / (14.0 - 10.0))
    # 落差不到 40 的行、一开始就已经落下去的行不算；算数的行不到 6 个读成 -1
    flat = np.full(25, 120.0)
    low_first = ramp(8, 20.0)[::-1]
    assert cg._ramp_front(np.vstack([rows(ramp(8, 20.0), 6), rows(flat, 10), rows(low_first, 10)])) == pytest.approx(0.5)
    assert cg._ramp_front(np.vstack([rows(ramp(8, 20.0), 5), rows(flat, 10)])) == -1.0
    small = np.clip(ramp(8, 5.0, hi=79.0, lo=40.0), 40.0, 79.0)
    assert cg._ramp_front(rows(small)) == -1.0
    # 落差正好 40 的行算（80 每像素降 10 到 40 的直坡，比例 0.5）
    assert cg._ramp_front(rows(ramp(8, 10.0, hi=80.0), 6)) == pytest.approx(0.5)
    # 取各行的中位数
    mixed = np.vstack([rows(ramp(8, 20.0), 5), rows(two_steps(60.0), 2), rows(two_steps(80.0), 2)])
    assert cg._ramp_front(mixed) == pytest.approx(0.5)


def test_ramp_spread_on_known_profiles():
    rows = lambda p, n: np.repeat(np.asarray(p, np.float64)[None, :], n, axis=0)  # noqa: E731
    # 一样的行：0；一半读数 1.6（每像素降 40）、一半 3.2（每像素降 20）：第 75 减第 25 百分位 = 1.6
    assert cg._ramp_spread(rows(ramp(8, 20.0), 8)) == pytest.approx(0.0)
    assert cg._ramp_spread(np.vstack([rows(ramp(8, 40.0), 4), rows(ramp(8, 20.0), 4)])) == pytest.approx(1.6)
    # 量得了的行要占四分之三（正好四分之三算）、而且至少 6 行；不够读成 EDGE_REACH
    flat = np.full(25, 120.0)
    assert cg._ramp_spread(np.vstack([rows(ramp(8, 20.0), 9), rows(flat, 3)])) == pytest.approx(0.0)
    assert cg._ramp_spread(np.vstack([rows(ramp(8, 20.0), 8), rows(flat, 4)])) == float(cg.EDGE_REACH)
    assert cg._ramp_spread(np.vstack([rows(ramp(8, 20.0), 6), rows(flat, 2)])) == pytest.approx(0.0)
    assert cg._ramp_spread(np.vstack([rows(ramp(8, 20.0), 6), rows(flat, 3)])) == float(cg.EDGE_REACH)
    assert cg._ramp_spread(rows(ramp(8, 20.0), 6)) == pytest.approx(0.0)
    assert cg._ramp_spread(rows(ramp(8, 20.0), 5)) == float(cg.EDGE_REACH)
    # 门限写成数字：量得了的占 0.7、0.74 都不够，0.75 正好够
    assert cg._ramp_spread(np.vstack([rows(ramp(8, 20.0), 7), rows(flat, 3)])) == float(cg.EDGE_REACH)
    assert cg._ramp_spread(np.vstack([rows(ramp(8, 20.0), 74), rows(flat, 26)])) == float(cg.EDGE_REACH)
    assert cg._ramp_spread(np.vstack([rows(ramp(8, 20.0), 75), rows(flat, 25)])) == pytest.approx(0.0)
    # 百分位用 numpy 默认的插值：读数 2、2.5、3、4、5、6 各一行（直坡每像素降 64 / 读数），第 25 / 75 百分位是 2.625 / 4.75
    k = np.array([2.0, 2.5, 3.0, 4.0, 5.0, 6.0])
    graded = np.vstack([ramp(3, 64.0 / x) for x in k])
    assert cg._tail_rows(graded) == pytest.approx(k)
    assert cg._ramp_spread(graded) == pytest.approx(4.75 - 2.625)


@pytest.mark.parametrize("upright", [False, True])
def test_edge_ramp_on_known_profiles(upright):
    # 料片的边（外侧亮、在前）：和 `_edge_tail` 同一段、同样的剖面；直坡比例 0.5，最陡处 / 落差 = 每像素降多少 / 落差
    sheet = lambda g, at=50, start=200, length=100: cg._edge_ramp(g, cg.Line(0.0, at, 0, 0), start, length, upright)  # noqa: E731
    slope = ramp(8, 160.0 / 7.0)
    g = profile_picture([slope] * 400, upright=upright)
    assert sheet(g) == pytest.approx((0.5, 1.0 / 7.0))
    # 两级台阶：比例接近 0，最陡处 / 落差 100 / 130
    assert sheet(profile_picture([two_steps(60.0)] * 400, upright=upright)) == pytest.approx(
        (0.26 / (12.0 + 17.0 / 30.0 - 9.65), 100.0 / 130.0))
    # 32 列正好够、31 列不够；剖面出了照片量不了
    assert sheet(g, length=32) == pytest.approx((0.5, 1.0 / 7.0))
    assert sheet(g, length=31) == (-1.0, 1.0)
    assert sheet(profile_picture([slope] * 400, at=12, upright=upright), at=11) == (-1.0, 1.0)
    # 算数的列要有 32 列：每 3 列一列直坡、其余平的照样量，最陡处 / 落差只取算数的列；31 列不够
    flat = [120.0] * 25
    g = profile_picture([slope if j % 3 == 0 else flat for j in range(400)], upright=upright)
    assert sum(1 for j in range(200, 296) if j % 3 == 0) == 32
    assert sheet(g, length=96) == pytest.approx((0.5, 1.0 / 7.0))
    assert sum(1 for j in range(202, 295) if j % 3 == 0) == 31
    assert sheet(g, start=202, length=93) == (-1.0, 1.0)
    # 各列取中位数：五列里三列直坡、一列比例接近 0、一列接近 1 的两级台阶，读数是直坡的
    cols = [[slope, slope, two_steps(60.0), slope, two_steps(80.0)][j % 5] for j in range(400)]
    assert sheet(profile_picture(cols, upright=upright)) == pytest.approx((0.5, 1.0 / 7.0))


@pytest.mark.parametrize("upright", [False, True])
def test_edge_tail_reads_as_before_the_shared_profiles(upright):
    # `_edge_tail` 拆出取剖面的那一段以后读数不变：手写的 PROFILE 1.95，量不了的地方 EDGE_REACH
    g = profile_picture([PROFILE] * 400, upright=upright)
    assert cg._edge_tail(g, cg.Line(0.0, 50, 0, 0), 200, 100, upright) == pytest.approx(1.95)
    assert cg._edge_tail(g, cg.Line(0.0, 50, 0, 0), 200, 31, upright) == float(cg.EDGE_REACH)


def test_ramp_steep_on_known_profiles():
    rows = lambda p, n=8: np.repeat(np.asarray(p, np.float64)[None, :], n, axis=0)  # noqa: E731
    # 7 个像素的直坡（200 降到 40，每像素降 160 / 7）：最陡处 / 落差 = 1 / 7，约 0.14，过
    assert cg._ramp_steep(rows(ramp(8, 160.0 / 7.0))) == pytest.approx(1.0 / 7.0)
    # 一个像素就跳过去的台阶：1；两级台阶（膜 160 | 暗线 60 | 30）：100 / 130
    assert cg._ramp_steep(rows(ramp(8, 160.0))) == pytest.approx(1.0)
    assert cg._ramp_steep(rows(two_steps(60.0))) == pytest.approx(100.0 / 130.0)
    # 4 个像素的直坡正好 0.25；取的是整条剖面上相邻两个像素之差的绝对值里最大的（往回升的也算）
    assert cg._ramp_steep(rows(ramp(8, 40.0))) == pytest.approx(0.25)
    bump = ramp(8, 160.0 / 7.0)
    bump[20] = 40.0 + 0.3 * 160.0
    assert cg._ramp_steep(rows(bump)) == pytest.approx(0.3)
    # 只往回升、不再落下去（最后一个像素升上去）也算
    rise = ramp(8, 160.0 / 7.0)
    rise[24] = 40.0 + 0.3 * 160.0
    assert cg._ramp_steep(rows(rise)) == pytest.approx(0.3)
    # 落差不到 40 的行不算；算数的行不到 6 行读成 1
    flat = np.full(25, 120.0)
    assert cg._ramp_steep(np.vstack([rows(ramp(8, 160.0 / 7.0), 6), rows(flat, 10)])) == pytest.approx(1.0 / 7.0)
    assert cg._ramp_steep(np.vstack([rows(ramp(8, 160.0 / 7.0), 5), rows(flat, 10)])) == 1.0
    # 落差正好 40 的行算（80 每像素降 10 到 40：10 / 40）
    assert cg._ramp_steep(np.vstack([rows(ramp(8, 10.0, hi=80.0), 6), rows(flat, 10)])) == pytest.approx(0.25)
    # 除的是落差（头 5 个的中位数 230 减暗的一侧的中位数 10），不是剖面两头之差（250 - 20）：PROFILE 最陡一步 60，60 / 220
    assert cg._ramp_steep(rows(PROFILE)) == pytest.approx(60.0 / 220.0)
    # 取各行的中位数
    assert cg._ramp_steep(np.vstack([rows(ramp(8, 40.0), 5), rows(ramp(8, 160.0), 4)])) == pytest.approx(0.25)


def test_film_ramp_reads_the_same_profiles_as_film_tail():
    # `_film_ramp` 用和 `_film_tail` 同样的量测点、同样的取整、同样倒过来的剖面；不到 6 个点读成 (EDGE_REACH, -1, 1)
    s = good(10)
    for upright in (False, True):
        g = film_picture(placed(s), upright=upright)
        # 倒过来以后（膜一侧在前）就是 PROFILE
        rows = np.repeat(np.asarray(PROFILE, np.float64)[None, :], 10, axis=0)
        assert cg._film_ramp(g, cg.Line(0.0, 30.0, 0, 0), s, 100.0, upright, 120.0, FILM_LIMITS) == \
            (cg._ramp_spread(rows), cg._ramp_front(rows), cg._ramp_steep(rows))
        g = film_picture(placed(s[:5]), upright=upright)
        assert cg._film_ramp(g, cg.Line(0.0, 30.0, 0, 0), s[:5], 100.0, upright, 120.0, FILM_LIMITS) == (float(cg.EDGE_REACH), -1.0, 1.0)
    # 同 `test_film_tail_rounds_like_film_edge_clear`：沿边四舍五入、垂直方向 int(round(直线)) + int(宽度)
    s = [cg.Sample(12.0 + 4 * i, 20.9, True, 10.0) for i in range(8)]
    rows = np.repeat(np.asarray(PROFILE, np.float64)[None, :], 8, axis=0)
    want = (cg._ramp_spread(rows), cg._ramp_front(rows), cg._ramp_steep(rows))
    for along, across, ok in ((round, 31 + 20, True), (round, 31 + 21, False), (int, 31 + 20, False)):
        cols = {int(along(100.6 + x.along)): (across, FILM_PROFILE) for x in s}
        got = cg._film_ramp(film_picture(cols), cg.Line(0.0, 30.6, 0, 0), s, 100.6, False, 120.0, FILM_LIMITS)
        assert (got == want) == ok, (along, across, got)


# ======== 配置 ======== #


# ---- paper_smear ----


def test_paper_smear_is_off_by_default():
    assert cg.Limits().paper_smear is False and cg.limits_from_dict({}).paper_smear is False


def test_paper_smear_is_read_and_checked():
    site = dict(ok_width=15.0, ng_width=11.0, paper_level=120.0, paper_width=45.0)
    assert cg.limits_from_dict(dict(paper_smear=1, **site)).paper_smear is True
    assert cg.limits_from_dict(dict(paper_smear=0, **site)).paper_smear is False
    assert cg.limits_from_dict(dict(paper_smear=0, ok_width=15.0, ng_width=11.0)).paper_smear is False
    # 和 one_alone 一样只认 0 和 1
    for bad in (2, -1, 0.5, True, False, "1", None):
        with pytest.raises(cg.GapError, match="paper_smear"):
            cg.limits_from_dict(dict(paper_smear=bad, **site))
    # 垫白纸那条路没开时写 1 不起作用，算配置出错
    with pytest.raises(cg.GapError, match="paper_smear"):
        cg.limits_from_dict(dict(paper_smear=1, ok_width=15.0, ng_width=11.0))


def test_without_paper_smear_rule_4_stops_just_above_2(monkeypatch, route):
    # paper_smear 不写时第 4 条的门限是 2.0（PAPER_TAIL），写成数字：正好 2.0 过，2.01 停；
    # 拖影那一支的读数再好也不看（`_film_tail` 等都不调用），写 1 时同样的读数过
    off = list(route)
    off[6] = replace(off[6], paper_smear=False)
    good = dict(side=200.0, seen=1.0, film=1.0, ramp=(0.0, 0.5, 0.1), sheet=(0.5, 0.1))
    assert stop_with(monkeypatch, off, tail=2.0, film_tail=2.0, **good) is None
    for t in (2.01, 4.0):
        for tail in ((t, 1.0), (1.0, t)):
            assert stop_with(monkeypatch, off, tail=tail, film_tail=t, **good) == "4", tail
            assert stop_with(monkeypatch, route, tail=tail, film_tail=t, **good) is None, tail
    calls = []
    for name in ("_film_tail", "_film_ramp", "_edge_ramp"):
        monkeypatch.setattr(cg, name, lambda *a, name=name: calls.append(name))
    assert stop_with(monkeypatch, off, tail=(2.01, 1.0), side=200.0) == "4" and calls == []


def _no_smear_branch(monkeypatch, img, setup, limits):
    with monkeypatch.context() as m:
        m.setattr(cg, "PAPER_SMEAR_MAX", cg.PAPER_TAIL)
        return cg.judge(img, setup, replace(limits, paper_smear=True))


@pytest.mark.parametrize("name,make", [
    ("lifted", lambda: render(lifted())),
    ("lifted smear_y 7", lambda: render(lifted(smear_y=7))),
    ("lifted smear_x 5", lambda: render(lifted(smear_x=5))),
    ("lifted paper 330 smear_y 8", lambda: render(lifted(paper_left=330.0, paper_top=330.0, smear_y=8))),
    ("sharp shadow", lambda: attached_shadow(WHITE, 0.0, px=50.0)),
    ("nearly hard shadow smear_y 9", lambda: attached_shadow(WHITE, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=1.5, smear_y=9)),
    ("band on the film sigma 2 smear 9", lambda: film_band(2.0, k=9)),
    ("dark cover with straight ramps", lambda: dark_cover(cover_ramp_top=8.0)),
])
def test_without_paper_smear_the_verdict_is_the_one_without_the_smear_branch(monkeypatch, name, make):
    # paper_smear 不写时，判定的每一项都和拖影那一支短路掉时一样（单看一个位置）
    img = make()
    lim = replace(P45, paper_smear=False)
    assert cg.judge(img, SETUP, lim) == _no_smear_branch(monkeypatch, img, SETUP, lim), name


@pytest.mark.parametrize("name,make,setup", [
    ("lifted smear_y 7", lambda: render(lifted(smear_y=7)), SETUP),
    ("lifted smear_x 7", lambda: render(lifted(smear_x=7)), SETUP),
    ("nearly hard shadow smear_y 9", lambda: attached_shadow(WHITE, 0.0, px=50.0, shadow_sigma_left=1.0, shadow_sigma_top=1.5, smear_y=9), SETUP),
    ("band on the film sigma 2 smear 9", lambda: film_band(2.0, k=9), SETUP),
    ("dark cover with straight ramps", lambda: dark_cover(cover_ramp_top=8.0), SEARCH),
])
def test_without_paper_smear_smear_branch_successes_are_unsure_with_the_ordinary_reason(name, make, setup):
    img = make()
    assert cg.judge(img, setup, P45).result == "success", name
    v = cg.judge(img, setup, replace(P45, paper_smear=False))
    assert v.result == "unsure" and "拖影" not in v.reason and v.paper == 0, (name, v.reason)


def test_paper_level_is_off_by_default():
    assert cg.Limits().paper_level == 0.0 and cg.Limits().paper_width == 30.0
    assert cg.limits_from_dict({}).paper_level == 0.0


def test_paper_reach_is_off_by_default_and_checked():
    assert cg.Limits().paper_reach == 0.0 and cg.limits_from_dict({}).paper_reach == 0.0
    site = dict(ok_width=15.0, ng_width=11.0, paper_level=120.0, paper_width=45.0)
    assert cg.limits_from_dict(dict(paper_reach=200.0, **site)).paper_reach == 200.0
    # 正好等于 paper_width 可以
    assert cg.limits_from_dict(dict(paper_reach=45.0, **site)).paper_reach == 45.0
    assert cg.limits_from_dict(dict(paper_reach=0, **site)).paper_reach == 0.0
    assert cg.limits_from_dict(dict(paper_reach=400.0, **site)).paper_reach == 400.0
    for bad in (dict(paper_reach=-1.0, **site), dict(paper_reach=44.9, **site), dict(paper_reach=401.0, **site),
                dict(paper_reach=200.0, ok_width=15.0, ng_width=11.0)):
        with pytest.raises(cg.GapError, match="paper_reach"):
            cg.limits_from_dict(bad)


@pytest.mark.parametrize("d", [
    dict(paper_level=50.0),
    dict(paper_level=99.9),
    dict(paper_level=300.0),
    dict(paper_level=-1.0),
    dict(paper_level=120.0, paper_width=0.0),
    dict(paper_level=120.0, paper_width=10.0, ok_width=15.0, ng_width=11.0),
    dict(paper_width=-5.0),
    dict(paper_width=0.0),
])
def test_paper_limits_out_of_range_are_an_error(d):
    with pytest.raises(cg.GapError):
        cg.limits_from_dict(d)


def test_paper_limits_are_read():
    site = dict(ok_width=15.0, ng_width=11.0)
    lim = cg.limits_from_dict(dict(paper_level=120.0, **site))
    assert (lim.paper_level, lim.paper_width) == (120.0, 30.0)
    lim = cg.limits_from_dict(dict(paper_level=255, paper_width=15.0, **site))
    assert (lim.paper_level, lim.paper_width) == (255.0, 15.0)
    assert cg.limits_from_dict(dict(paper_level=100, **site)).paper_level == 100.0
    assert cg.limits_from_dict(dict(paper_level=120.0, paper_width=40.0)).paper_width == 40.0
    with pytest.raises(cg.GapError, match="paper_width"):
        cg.limits_from_dict(dict(paper_level=120.0))
    # 不开的时候 paper_width 不必和 ok_width 比
    assert cg.limits_from_dict(dict(paper_width=10.0)).paper_width == 10.0
    with pytest.raises(cg.GapError, match="不认识"):
        cg.limits_from_dict(dict(paper=120.0))


def test_versions_agree():
    from pathlib import Path

    from wr import peelcheck
    text = (Path(__file__).resolve().parents[1] / "scripts" / "onsite" / "lift_check.py").read_text(encoding="utf-8")
    assert cg.VERSION == peelcheck.VERSION == "1.10.0"
    assert f'VERSION = "{cg.VERSION}"' in text
