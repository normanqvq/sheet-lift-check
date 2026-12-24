"""The corner may be anywhere: with setup.search_box set, the windows are moved around in that area.
Synthetic pictures only.
"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from corner_world import Scene, render
from wr import cornergap as cg

DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
SETUP = cg.Setup(backdrop="dark", left_rows=(900, 1090), left_cols=(1030, 1140), top_cols=(1100, 1560), top_rows=(800, 960),
                 corner_box=(1030, 1140, 840, 970), length=440)
SEARCH = replace(SETUP, search_box=(960, 1200, 760, 1470))
# 示例配置 corner_dark_example.json 里写的那一个（test_lift_check_dark.py 核对两边一致）。
DELIVERED = replace(SETUP, search_box=(960, 1200, 760, 1470))
LIMITS = cg.Limits(min_len=80.0, ok_width=15.0, ng_width=11.0, one_width=40.0)


def scene(**kw):
    return Scene(**{**DARK, **kw})


def move(img, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)


@pytest.fixture(scope="module")
def lifted():
    return render(scene(band_left=60, band_top=60, layer="mixed"))


@pytest.fixture(scope="module")
def flat():
    return render(scene())


@pytest.fixture(scope="module")
def model(film_onnx):
    return cg.FilmModel(film_onnx)


# ======== 位置怎么铺 ======== #


def test_no_search_box_means_one_position():
    assert SETUP.search_box is None and cg.placements(SETUP) == [(0, 0)]


def test_positions_cover_the_search_box_and_start_where_the_config_says():
    p = cg.placements(SEARCH)
    assert p[0] == (0, 0) and len(p) == len(set(p)) == 8 * 30
    xs, ys = sorted({dx for dx, _ in p}), sorted({dy for _, dy in p})
    # corner_box 的左上角挪到 search_box 的左上角，右下角挪到右下角。
    assert (xs[0], xs[-1], ys[0], ys[-1]) == (960 - 1030, 1200 - 1140, 760 - 840, 1470 - 970)
    assert max(np.diff(xs)) <= cg.SEARCH_STEP and max(np.diff(ys)) <= cg.SEARCH_STEP
    # 离配置里写的位置近的先试。
    far = [dx * dx + dy * dy for dx, dy in p]
    assert far == sorted(far)


def test_shifted_moves_every_window_and_drops_the_search_box():
    s = cg.shifted(SEARCH, 30, -40)
    assert s.left_rows == (860, 1050) and s.left_cols == (1060, 1170)
    assert s.top_cols == (1130, 1590) and s.top_rows == (760, 920)
    assert s.corner_box == (1060, 1170, 800, 930) and s.search_box is None
    assert (s.length, s.step, s.dark, s.backdrop) == (SEARCH.length, SEARCH.step, SEARCH.dark, "dark")


# ======== 整张图 ======== #


def test_corner_at_the_configured_position_gives_the_same_verdict_as_without_searching(lifted, flat):
    for img in (lifted, flat):
        assert cg.judge(img, SEARCH, LIMITS) == cg.judge(img, SETUP, LIMITS)


@pytest.mark.parametrize("dx,dy", [(0, 450), (40, 200), (60, 500), (30, -40), (-20, 300), (-50, -60), (-70, -80)])
def test_lifted_sheet_anywhere_in_the_search_box_is_success(lifted, dx, dy):
    base = cg.judge(lifted, SETUP, LIMITS)
    v = cg.judge(move(lifted, dx, dy), SEARCH, LIMITS)
    assert v.result == "success" and "细纹" in v.reason, v.reason
    # 报的是最靠左上的那个 success：料片自己的角，不是膜的边和料片的边交出来的那个点。
    assert abs(v.corner[0] - base.corner[0] - dx) <= 10 and abs(v.corner[1] - base.corner[1] - dy) <= 10
    assert v.left_len >= LIMITS.min_len and v.top_len >= LIMITS.min_len


STRICT = replace(LIMITS, film_reach=0.0)


def test_film_corner_of_a_lifted_sheet_is_not_a_second_sheet(lifted):
    # 料片比配置里写的位置偏左一点：有的位置正好把料片的边关在窗口外面、把膜的边关在里面，
    # 把膜退回去之后的那个角当成“膜贴着的料片的角”判成 fail。这不是矛盾，是同一片料片。
    for dx, dy in ((-20, 300), (-50, -60)):
        img = move(lifted, dx, dy)
        v, found = cg.judge_places(img, SEARCH, LIMITS)
        fails = [f for f, _ in found if f.result == "fail"]
        assert fails and v.result == "success", v.reason
        assert all(30 < f.corner[0] - v.corner[0] < 80 and 30 < f.corner[1] - v.corner[1] < 80 for f in fails)
        # limits.film_reach 写 0：只要有一个位置判 fail 就不给 OK。
        strict = cg.judge(img, SEARCH, STRICT)
        assert strict.result == "unsure" and "不一样" in strict.reason
        assert strict.corner == v.corner


def test_one_edge_pulled_on_a_tilted_sheet_is_success():
    img = move(render(scene(layer="mixed", band_left=150, band_top=0)), -100, 0)
    one = cg.judge(img, cg.shifted(SETUP, -100, 0), LIMITS)
    v, found = cg.judge_places(img, SEARCH, LIMITS)
    fails = [f for f, _ in found if f.result == "fail"]
    assert one.result == "success" and fails and min(f.corner[1] - one.corner[1] for f in fails) < -8
    assert v.result == "success", v.reason


@pytest.mark.xfail(strict=True, reason="已知的局限：膜贴着的料片垫在一块更大的、"
                   "带料层那样纹理的板上，或者压着第二片没有膜的料，和膜拉开了的料片逐个像素都一样。limits.film_reach 写 0 只能减少、"
                   "不能都挡住（这一张就挡不住：没有一个位置判 fail）")
def test_sheet_with_film_on_a_larger_textured_plate_is_not_success():
    assert cg.judge(plate_under_the_sheet(), SEARCH, LIMITS).result != "success"


def test_film_reach_zero_does_not_help_when_no_position_says_fail():
    # 上面那张图：板的上边在找上边缘的窗口里一直看得见，没有一个位置把膜的角判成 fail，film_reach 写 0 也是 success。
    v, found = cg.judge_places(plate_under_the_sheet(), SEARCH, STRICT)
    assert v.result == "success" and not [f for f, _ in found if f.result == "fail"]


def plate_under_the_sheet():
    """膜贴着的料片的角在配置里写的位置，下面垫着的板（或者第二片没有膜的料）往左、往上各露出 100 个像素。"""
    return move(render(scene(band_left=100, band_top=100, band_len=1500, layer="mixed")), -100, -100)


def test_a_plate_whose_edges_are_not_parallel_to_the_sheet_is_not_success():
    # 垫着的东西的边和料片的边差了 5 度：不是同一片料片上膜的角。
    under = render(scene(band_left=100, band_top=100, band_len=1500, layer="mixed", tilt_left=7.5, tilt_top=-10.0))
    top = render(scene())
    # 把膜贴着的料片（不斜的那张里料片的部分）盖到斜的那张上，两张的角对在一起。
    sheet = top > 100
    img = move(under, -100, -100)
    img[sheet] = top[sheet]
    assert cg.judge(img, SETUP, LIMITS).result != "success"
    assert any(f.result == "success" for f, _ in cg.judge_places(img, SEARCH, LIMITS)[1])
    v = cg.judge(img, SEARCH, LIMITS)
    assert v.result != "success", v.reason


def test_reported_corner_is_the_sheet_corner_not_where_a_film_edge_crosses():
    # 料片在配置里写的位置的左边时，离得最近的那个判 success 的位置，窗口里看不到料片的左边，
    # 用膜的边当了其中一条线：报出来的角会偏一个间隔的宽度。要报最靠左上的那个。
    img = move(render(scene(band_left=120, band_top=100, band_len=400, layer="mixed")), -88, 27)
    true = cg.judge(img, cg.shifted(SETUP, -88, 27), LIMITS)
    assert true.result == "success"
    v, found = cg.judge_places(img, SEARCH, LIMITS)
    wins = [w for w, _ in found if w.result == "success"]
    assert max(w.corner[0] for w in wins) - min(w.corner[0] for w in wins) > 60
    assert v.result == "success"
    assert abs(v.corner[0] - true.corner[0]) <= 10 and abs(v.corner[1] - true.corner[1]) <= 10
    assert abs(v.left_len - true.left_len) <= 24 and abs(v.top_len - true.top_len) <= 24


def test_lifted_sheet_far_from_the_configured_position_needs_the_search_box(lifted):
    assert cg.judge(move(lifted, 0, 450), SETUP, LIMITS).result == "unsure"


def test_unlit_skewed_pull_moved_down_is_success():
    img = move(render(scene(band_left=20, band_top=110, band_len=300, layer="dim")), 0, 450)
    v = cg.judge(img, SEARCH, LIMITS)
    assert v.result == "success" and "没有被照亮" in v.reason, v.reason


@pytest.mark.parametrize("dx,dy", [(0, 0), (0, 450), (40, 200), (-50, -60), (60, 500)])
def test_flat_film_anywhere_in_the_search_box_is_fail(flat, model, dx, dy):
    img = move(flat, dx, dy)
    for mdl in (None, model):
        v = cg.judge(img, SEARCH, LIMITS, model=mdl)
        assert v.result == "fail", v.reason


def test_layer_too_bright_for_the_rules_is_found_by_the_model_at_a_moved_position(model):
    img = move(render(scene(band_left=120, band_top=120, layer="streaky")), 20, 300)
    assert cg.judge(img, SEARCH, LIMITS).result != "success"
    v = cg.judge(img, SEARCH, LIMITS, model=model)
    assert v.result == "success" and v.model_used, v.reason


def test_success_at_one_position_and_fail_at_another_is_unsure(lifted, flat):
    # 上半张是膜平着的料片，下半张是另一片起来了的（低 450 个像素）：两处都像料片的角，结论不一样。
    img = flat.copy()
    img[1250:] = move(lifted, 0, 450)[1250:]
    assert cg.judge(img, SETUP, LIMITS).result == "fail"
    assert cg.judge(img, cg.shifted(SETUP, 0, 450), LIMITS).result == "success"
    v = cg.judge(img, SEARCH, LIMITS)
    assert v.result == "unsure" and "不一样" in v.reason, v.reason


def test_nothing_anywhere_is_unsure_and_says_how_many_positions_were_tried():
    v = cg.judge(np.full((2048, 2448), 5, np.uint8), SEARCH, LIMITS)
    assert v.result == "unsure" and "找不到料片的" in v.reason and "240 个位置" in v.reason, v.reason


def test_pulled_in_corner_moved_down_is_not_success(model):
    img = move(render(scene(pull_in=150.0, pull_len=150.0)), 0, 450)
    for mdl in (None, model):
        assert cg.judge(img, SEARCH, LIMITS, model=mdl).result != "success"


# ======== 各个位置的结果怎么合 ======== #


def verdict(result, corner=None, left_len=0.0, top_len=0.0, reason="", tilt=(0.0, 0.0), one_edge=False):
    """一个位置的结果。给了角就带上过这个角的两条线：左边 x = slope * y + offset，上边 y = slope * x + offset（tilt 是两条线的斜率）。

    `one_edge` 为真：这个 success 是“只拉开一条边”那条规则放行的。
    """
    left = top = None
    if corner is not None:
        left = cg.Line(tilt[0], corner[0] - tilt[0] * corner[1], 10, 10)
        top = cg.Line(tilt[1], corner[1] - tilt[1] * corner[0], 10, 10)
    return cg.Verdict(result, reason or result, corner, left_len, top_len, left, top, one_edge=one_edge)


WIN = (verdict("success", (1000.0, 900.0), 120.0, 200.0), 3)


def test_combine_reports_the_success_furthest_to_the_upper_left():
    near = (verdict("success", (1080.0, 905.0), 100.0, 100.0), 3)
    same = (verdict("success", (1008.0, 899.0), 90.0, 90.0), 3)
    assert cg._combine([(verdict("unsure"), 0), near, WIN], LIMITS) is WIN[0]
    assert cg._combine([WIN, near], LIMITS) is WIN[0]
    # 和最靠左上的那个差不到 SEARCH_SAME 的算同一个角：取排在前面（离配置里写的位置近）的那个。
    assert cg._combine([near, same, WIN], LIMITS) is same[0]
    assert cg._combine([near, WIN, same], LIMITS) is WIN[0]


@pytest.mark.parametrize("corner,ok", [
    ((1060.0, 960.0), True),     # 右下方六十个像素：膜的角
    ((1020.0, 1010.0), True),    # 斜着拉开：左边二十、上边一百一
    ((1060.0, 902.0), True),     # 只拉开了左边
    ((1002.0, 1090.0), True),    # 只拉开了上边，露得很宽
    ((1195.0, 1095.0), True),    # 两边都接近 film_reach
    ((1014.0, 914.0), False),    # 同一个角（两边都不到 ok_width），结论相反
    ((1003.0, 898.0), False),
    ((940.0, 840.0), False),     # 在左上方
    ((940.0, 960.0), False),     # 在左边线的外面
    ((1060.0, 840.0), False),    # 在上边线的外面
    ((1000.0, 1350.0), False),   # 远处另有一个膜贴着的角
    ((1250.0, 960.0), False),    # 右边太远
    ((1060.0, 1110.0), False),   # 下边太远
])
def test_combine_lets_a_fail_through_only_at_the_film_corner_of_the_same_sheet(corner, ok):
    v = cg._combine([WIN, (verdict("fail", corner), 3), (verdict("unsure"), 1)], LIMITS)
    assert (v is WIN[0]) == ok
    if not ok:
        assert v.result == "unsure" and "不一样" in v.reason
        assert (v.corner, v.left_len, v.top_len) == (WIN[0].corner, WIN[0].left_len, WIN[0].top_len)
    # film_reach 写 0：一个也不放过。
    assert cg._combine([WIN, (verdict("fail", corner), 3)], STRICT).result == "unsure"


def test_film_corner_is_measured_from_the_edges_of_the_sheet_not_along_the_picture():
    # 料片的上边向右上斜 5 度：沿着上边往右 140 个像素、贴着上边的那个点，在照片里比料片的角高 12 个像素。
    slope = -0.0875
    win = (verdict("success", (1000.0, 900.0), 120.0, 200.0, tilt=(0.04, slope)), 3)
    on_the_top_edge = (verdict("fail", (1140.0, 900.0 + 140 * slope + 1.0), tilt=(0.04, slope)), 3)
    assert on_the_top_edge[0].corner[1] < 900.0 - 10
    assert cg._combine([win, on_the_top_edge], LIMITS) is win[0]
    # 同一个点，如果料片不是斜的，它就在上边线外面十几个像素：不是这片料片上的。
    assert cg._combine([WIN, (verdict("fail", (1140.0, 886.0)), 3)], LIMITS).result == "unsure"


def test_film_corner_has_to_be_parallel_to_the_sheet():
    turned = (verdict("fail", (1060.0, 960.0), tilt=(0.0, 0.09)), 3)      # 上边那条线差了 5 度
    assert cg._combine([WIN, turned], LIMITS).result == "unsure"
    nearly = (verdict("fail", (1060.0, 960.0), tilt=(0.03, -0.03)), 3)    # 各差不到 2 度
    assert cg._combine([WIN, nearly], LIMITS) is WIN[0]
    # 界限是 3 度：2.5 度算平行，3.5 度不算（左边、上边各试一次）。
    for ok, slope in ((True, 0.0437), (False, 0.0612)):
        for tilt in ((slope, 0.0), (0.0, -slope)):
            v = cg._combine([WIN, (verdict("fail", (1060.0, 960.0), tilt=tilt), 3)], LIMITS)
            assert (v is WIN[0]) == ok, (slope, tilt)


def test_one_fail_that_is_the_film_corner_does_not_let_another_fail_through():
    film, other = (verdict("fail", (1060.0, 960.0)), 3), (verdict("fail", (1000.0, 1350.0)), 3)
    assert cg._combine([WIN, film], LIMITS) is WIN[0]
    assert cg._combine([WIN, film, other], LIMITS).result == "unsure"
    assert cg._combine([WIN, other, film], LIMITS).result == "unsure"


def test_distance_to_the_left_edge_is_taken_at_the_row_of_the_fail():
    # 角在照片的右上部（x 比 y 大得多），左边向右下斜：只拉开了上边、露得很宽，膜的角贴着左边线、在角下面 180 个像素。
    win = (verdict("success", (1400.0, 300.0), 120.0, 200.0, tilt=(0.05, 0.0)), 3)
    film = (verdict("fail", (1411.0, 480.0), tilt=(0.05, 0.0)), 3)
    assert cg._combine([win, film], LIMITS) is win[0]
    # 同一行上在左边线外面 30 个像素：不是这片料片上的。
    assert cg._combine([win, (verdict("fail", (1379.0, 480.0), tilt=(0.05, 0.0)), 3)], LIMITS).result == "unsure"


def test_the_sheet_corner_is_the_success_furthest_up_and_left_together():
    # 另一个 success 在料片的角下面 60 个像素、还偏左 5 个像素（膜的边和料片的左边交出来的点）：料片的角是上面那个。
    lower = (verdict("success", (995.0, 960.0), 100.0, 100.0), 3)
    film = (verdict("fail", (1060.0, 930.0)), 3)
    assert cg._combine([lower, WIN, film], LIMITS) is WIN[0]
    assert cg._combine([lower, WIN], LIMITS) is WIN[0]


def test_same_corner_with_the_opposite_result_is_unsure_whatever_ok_width_is():
    # ok_width 写得比“同一个角”的容许量还小的工位：离 success 的角 9 个像素的 fail 仍然是同一个角。
    small = replace(LIMITS, ok_width=8.0, ng_width=5.0)
    assert cg._combine([WIN, (verdict("fail", (1009.0, 909.0)), 3)], small).result == "unsure"
    assert cg._combine([WIN, (verdict("fail", (1014.0, 902.0)), 3)], small) is WIN[0]


def test_every_fail_is_measured_against_the_outermost_success():
    # 两个 success，一个在料片的角上，一个在膜的边和料片的边交出来的点上（偏右 80）：
    # fail 在后一个的右下方、却在料片的上边线外面，不能借后一个放过去。
    pseudo = (verdict("success", (1080.0, 900.0), 100.0, 100.0), 3)
    assert cg._combine([pseudo, WIN, (verdict("fail", (1150.0, 880.0)), 3)], LIMITS).result == "unsure"
    assert cg._combine([pseudo, WIN, (verdict("fail", (1150.0, 960.0)), 3)], LIMITS) is WIN[0]


def test_combine_keeps_what_the_model_did():
    from dataclasses import replace as rep
    by_model = (rep(WIN[0], model_used=True), 3)
    v = cg._combine([by_model, (verdict("fail", (1000.0, 1350.0)), 3)], LIMITS)
    assert v.result == "unsure" and v.model_used
    # 模型在某个位置上出了问题：原因要带出来，不管最后采用的是哪个位置。
    broken = (rep(verdict("unsure", (990.0, 880.0), 100.0, 0.0), model_note="模型没有用上（X）"), 3)
    assert cg._combine([broken, (verdict("fail", (1000.0, 900.0)), 3)], LIMITS).model_note == "模型没有用上（X）"
    assert cg._combine([WIN, broken], LIMITS).model_note == "模型没有用上（X）"
    assert cg._combine([WIN], LIMITS) is WIN[0]


def test_film_reach_is_a_limit_that_can_be_written_in_the_config():
    assert cg.limits_from_dict({"film_reach": 0}).film_reach == 0 and cg.Limits().film_reach == 200
    for bad in (-1, 401, "far"):
        with pytest.raises(cg.GapError, match="film_reach"):
            cg.limits_from_dict({"film_reach": bad})


def test_combine_without_a_success_is_fail_if_any_position_says_so():
    fail = (verdict("fail", (1000.0, 900.0)), 3)
    assert cg._combine([(verdict("unsure", (990.0, 880.0), 100.0, 0.0), 3), fail, (verdict("unsure"), 0)]) is fail[0]


def test_combine_of_unsure_results_takes_the_one_that_got_furthest():
    no_left, no_top = (verdict("unsure", reason="左"), 0), (verdict("unsure", reason="上"), 1)
    off = (verdict("unsure", (1.0, 1.0), reason="范围"), 2)
    one_edge = (verdict("unsure", (1.0, 1.0), 100.0, 0.0, "一条边"), 3)
    both_short = (verdict("unsure", (1.0, 1.0), 40.0, 30.0, "不够长"), 3)
    assert cg._combine([no_left, no_top]).reason == "上（在 search_box 的范围里试了 2 个位置）"
    assert cg._combine([no_left, off, no_top]).reason == "范围（在 search_box 的范围里试了 3 个位置）"
    assert cg._combine([no_left, one_edge, off, both_short]) is both_short[0]
    assert cg._combine([one_edge, off]) is one_edge[0]


# 只拉开一条边放行的 success：和 WIN 同一个角；ONE2 更靠左上。FILM 是 WIN 吸收得了的那个 fail（膜的角）。
ONE = (verdict("success", (1000.0, 900.0), 120.0, 200.0, one_edge=True), 3)
ONE2 = (verdict("success", (980.0, 890.0), 110.0, 0.0, one_edge=True), 3)
FILM = (verdict("fail", (1060.0, 960.0)), 3)
ONE_FAIL = "只有一条边"


def test_one_edge_success_does_not_absorb_a_fail():
    # 只有只拉开一条边的 success 和一个 fail：unsure（新的那一句），角和两条边的长度是那个 success 的。先后不影响。
    assert cg._combine([WIN, FILM], LIMITS) is WIN[0]
    for found in ([ONE, FILM], [FILM, ONE]):
        v = cg._combine(found, LIMITS)
        assert v.result == "unsure" and ONE_FAIL in v.reason, v.reason
        assert (v.corner, v.left_len, v.top_len, v.left, v.top) == (ONE[0].corner, 120.0, 200.0, ONE[0].left, ONE[0].top)
    # 有两个只拉开一条边的：报最靠左上的那个，不是排在最前面的那个。
    first = (verdict("success", (1030.0, 930.0), 100.0, 0.0, one_edge=True), 3)
    v = cg._combine([first, ONE2, FILM], LIMITS)
    assert v.result == "unsure" and v.corner == (980.0, 890.0) and v.left_len == 110.0, v.reason


def test_one_edge_success_stays_out_and_the_two_edge_success_absorbs_as_before():
    assert cg._combine([ONE2, WIN, FILM], LIMITS) is WIN[0]


def test_a_fail_the_two_edge_success_cannot_absorb_is_still_the_old_unsure():
    # 再加一个 WIN 吸收不了的 fail（远处另一个膜贴着的角）：原来那一句（两条边都露出）。
    v = cg._combine([ONE2, WIN, FILM, (verdict("fail", (1000.0, 1350.0)), 3)], LIMITS)
    assert v.result == "unsure" and "两条边都露出" in v.reason and ONE_FAIL not in v.reason, v.reason
    assert v.corner == WIN[0].corner


def test_without_a_fail_one_edge_successes_take_part_as_in_the_second_version():
    # 没有 fail 时不变。*** 必须用 is：把“只在有 fail 时才拿掉”改坏以后第二句返回 WIN，也是 success ***
    assert cg._combine([ONE], LIMITS) is ONE[0]
    assert cg._combine([ONE2, WIN], LIMITS) is ONE2[0]


def test_the_new_unsure_keeps_what_the_model_did():
    # 新的 unsure 带着 model_used（只有 ONE 用了模型、只有 fail 用了模型，各算一次）和 model_note。
    from dataclasses import replace as rep
    assert not cg._combine([ONE, FILM], LIMITS).model_used
    for found in ([(rep(ONE[0], model_used=True), 3), FILM], [ONE, (rep(FILM[0], model_used=True), 3)]):
        v = cg._combine(found, LIMITS)
        assert v.result == "unsure" and ONE_FAIL in v.reason and v.model_used, v.reason
    broken = (rep(verdict("unsure", (990.0, 880.0), 100.0, 0.0), model_note="模型没有用上（X）"), 3)
    v = cg._combine([broken, ONE, FILM], LIMITS)
    assert ONE_FAIL in v.reason and v.model_note == "模型没有用上（X）"


def test_film_reach_zero_gives_the_same_new_unsure():
    # film_reach 写 0 时也是新的那一句（只拉开一条边的本来就不吸收，film_reach 管不到它）。
    v = cg._combine([ONE, FILM], STRICT)
    assert v.result == "unsure" and ONE_FAIL in v.reason, v.reason


def test_known_unwanted_with_a_model_a_one_edge_success_hides_the_model_success_that_would_absorb_a_fail(monkeypatch):
    box = SEARCH.corner_box

    def fake(img, setup, limits, model, ready=None):
        at = (setup.corner_box[0] - box[0], setup.corner_box[2] - box[2])
        if at == (0, 0):
            if model is not None:
                return verdict("success", (1000.0, 900.0), 120.0, 200.0), 3
            if limits.one_width > 0:
                return verdict("success", (1000.0, 900.0), 120.0, 0.0, one_edge=True), 3
            return verdict("unsure", (1000.0, 900.0), 120.0, 0.0), 3
        if at == (20, 20):
            return FILM[0], 3
        return verdict("unsure"), 0

    monkeypatch.setattr(cg, "_judge_at", fake)
    img = np.zeros((2048, 2448), np.uint8)
    assert (20, 20) in cg.placements(SEARCH)
    off = cg.judge_places(img, SEARCH, replace(LIMITS, one_width=0.0), model=object())[0]
    assert off.result == "success", off.reason
    v = cg.judge_places(img, SEARCH, LIMITS, model=object())[0]
    assert v.result == "unsure" and ONE_FAIL in v.reason, v.reason


def test_a_fail_the_model_takes_away_still_keeps_the_one_edge_successes_out(monkeypatch):
    box = SEARCH.corner_box

    def fake(img, setup, limits, model, ready=None):
        at = (setup.corner_box[0] - box[0], setup.corner_box[2] - box[2])
        if at == (0, 0):
            if limits.one_width > 0:
                return verdict("success", (1000.0, 900.0), 120.0, 0.0, one_edge=True), 3
            return verdict("unsure", (1000.0, 900.0), 120.0, 0.0), 3
        if at == (20, 20):
            return (replace(verdict("unsure", (1060.0, 960.0)), model_used=True), 3) if model is not None else FILM
        return verdict("unsure"), 0

    monkeypatch.setattr(cg, "_judge_at", fake)
    img = np.zeros((2048, 2448), np.uint8)
    rules, found = cg.judge_places(img, SEARCH, LIMITS)
    assert rules.result == "unsure" and ONE_FAIL in rules.reason, rules.reason
    # 两条路都要：直接带着模型判，和 lift_check 那样把规则那一遍的结果交回来（before）
    for v in (cg.judge_places(img, SEARCH, LIMITS, model=object())[0],
              cg.judge_places(img, SEARCH, LIMITS, model=object(), before=found)[0]):
        assert v.result == "unsure" and ONE_FAIL in v.reason, (v.result, v.reason)
        # 把 fail 改掉的是模型：调用方要看得出模型参与了
        assert v.model_used
    off = replace(LIMITS, one_width=0.0)
    assert cg.judge_places(img, SEARCH, off, model=object())[0].result != "success"


def test_combine_rule_fail_only_matters_for_one_edge_successes():
    # 规则那一遍里有位置判过 fail（`rule_fail`），现在一个 fail 也不剩：两条边都露出的 success 照旧，只拉开一条边的不参加。
    assert cg._combine([WIN], LIMITS, held="fail") is WIN[0]
    assert cg._combine([ONE2, WIN], LIMITS, held="fail") is WIN[0]
    v = cg._combine([ONE2, ONE], LIMITS, held="fail")
    assert v.result == "unsure" and ONE_FAIL in v.reason and v.corner == ONE2[0].corner, v
    assert cg._combine([ONE2, ONE], LIMITS) is ONE2[0]


# ======== 各个位置的结果：留着给模型那一步用；算得快的那条路和一个一个算的一样 ======== #


def test_judge_places_gives_the_verdict_of_judge_and_one_result_per_position(lifted, flat):
    for img in (move(lifted, 40, 200), flat):
        v, found = cg.judge_places(img, SEARCH, LIMITS)
        assert v == cg.judge(img, SEARCH, LIMITS) and len(found) == 240
    v, found = cg.judge_places(lifted, SETUP, LIMITS)
    assert v == cg.judge(lifted, SETUP, LIMITS) and found == [(v, 3)]


def test_every_position_is_judged_exactly_as_it_would_be_alone(lifted):
    # 搜的时候整张图只模糊、转置一次，各个位置共用；结果必须和每个位置各自从头算一样。
    for img in (move(lifted, -50, -60), move(render(scene(band_left=20, band_top=110, band_len=300, layer="dim")), 40, 200)):
        found = cg.judge_places(img, SEARCH, LIMITS)[1]
        alone = [cg._judge_at(img, cg.shifted(SEARCH, dx, dy), LIMITS, None) for dx, dy in cg.placements(SEARCH)]
        assert found == alone
        assert {stage for _, stage in found} >= {0, 3}


def test_the_model_is_only_asked_where_the_rules_judged_and_did_not_say_success(model, monkeypatch):
    img = move(render(scene(band_left=120, band_top=120, layer="streaky")), 20, 300)
    rules, found = cg.judge_places(img, SEARCH, LIMITS)
    assert rules.result != "success"
    todo = sum(1 for v, stage in found if stage == 3 and v.result != "success")
    assert 0 < todo < 80
    full = cg.judge(img, SEARCH, LIMITS, model=model)
    calls = []
    real = cg._judge_at
    monkeypatch.setattr(cg, "_judge_at", lambda *a, **k: calls.append(1) or real(*a, **k))
    again, found_again = cg.judge_places(img, SEARCH, LIMITS, model=model, before=found)
    assert again == full and again.result == "success" and again.model_used
    assert len(calls) == todo and len(found_again) == 240


def test_positions_where_the_rules_said_fail_are_asked_again_with_the_model(flat, model, monkeypatch):
    img = move(flat, 40, 200)
    rules, found = cg.judge_places(img, SEARCH, LIMITS)
    todo = sum(1 for v, stage in found if stage == 3 and v.result != "success")
    assert rules.result == "fail" and sum(1 for v, _ in found if v.result == "fail") >= 10 and todo < 80
    full = cg.judge(img, SEARCH, LIMITS, model=model)
    calls = []
    real = cg._judge_at
    monkeypatch.setattr(cg, "_judge_at", lambda *a, **k: calls.append(1) or real(*a, **k))
    again = cg.judge_places(img, SEARCH, LIMITS, model=model, before=found)[0]
    assert again == full and again.result == "fail" and len(calls) == todo


class Counting:
    """记下被问了几次的“模型”：什么都不认。"""

    def __init__(self):
        self.calls = 0

    def classes(self, grey):
        self.calls += 1
        return np.zeros(grey.shape, np.uint8)


def test_the_model_is_not_asked_at_all_when_the_rules_already_say_success(lifted, flat):
    # 写了 search_box 也一样：规则合起来已经是 success，就不问模型（它只会让报出来的角换到别的位置上）。
    img = move(lifted, -20, 300)
    counting = Counting()
    rules = cg.judge(img, SEARCH, LIMITS)
    assert rules.result == "success" and cg.judge(img, SEARCH, LIMITS, model=counting) == rules and counting.calls == 0
    # 规则没有判成 success 时会问。
    assert cg.judge(move(flat, 40, 200), SEARCH, LIMITS, model=counting).result == "fail" and counting.calls > 0


def test_results_from_another_setup_cannot_be_reused(lifted, model):
    found = cg.judge_places(lifted, SETUP, LIMITS)[1]
    with pytest.raises(cg.GapError, match="before"):
        cg.judge_places(lifted, SEARCH, LIMITS, model=model, before=found)


# ======== 配置 ======== #


def test_search_box_is_read_from_the_config():
    d = dict(backdrop="dark", left_rows=[900, 1090], left_cols=[1030, 1140], top_cols=[1100, 1560], top_rows=[800, 960],
             corner_box=[1030, 1140, 840, 970], length=440, search_box=[960, 1200, 760, 1470])
    assert cg.setup_from_dict(d) == SEARCH


@pytest.mark.parametrize("box", [
    (1040, 1200, 760, 1470),   # 左边没有包住 corner_box
    (960, 1130, 760, 1470),    # 右边
    (960, 1200, 850, 1470),    # 上边
    (960, 1200, 760, 960),     # 下边
    (960, 1200, 760),          # 少一个数
])
def test_search_box_must_contain_the_corner_box(box):
    with pytest.raises(cg.GapError, match="search_box"):
        cg.validate_setup(replace(SETUP, search_box=box))


def test_corner_box_must_be_at_least_one_step_wide_when_searching():
    # corner_box 比步长还窄时，一步一步挪过去中间会漏掉一条。
    narrow = replace(SETUP, corner_box=(1085, 1095, 840, 970), search_box=(960, 1200, 760, 1470))
    with pytest.raises(cg.GapError, match="corner_box"):
        cg.validate_setup(narrow)
    cg.validate_setup(replace(narrow, search_box=None))
    with pytest.raises(cg.GapError, match="corner_box"):
        cg.validate_setup(replace(SETUP, corner_box=(1030, 1140, 900, 915), search_box=(960, 1200, 760, 1470)))
    cg.validate_setup(replace(SETUP, corner_box=(1080, 1100, 900, 920), search_box=(960, 1200, 760, 1470)))


def test_search_box_outside_the_picture_is_refused_before_any_position_is_listed(lifted, monkeypatch):
    # 多打了几个零：不能先去列几千万个位置（会把内存用光、卡住），要先看范围在不在照片里。
    monkeypatch.setattr(cg, "placements", lambda setup: pytest.fail("不应该先列位置"))
    for box in ((960, 60000000, 760, 1470), (960, 1200, 760, 2049), (960, 2449, 760, 1470)):
        with pytest.raises(cg.GapError, match="search_box.*照片"):
            cg.judge(lifted, replace(SETUP, search_box=box), LIMITS)


def test_a_picture_that_is_not_a_picture_is_the_same_error_with_and_without_searching():
    for setup in (SETUP, SEARCH):
        with pytest.raises(cg.GapError, match="照片"):
            cg.judge(None, setup, LIMITS)


def test_search_box_is_only_for_the_dark_station():
    with pytest.raises(cg.GapError, match="search_box"):
        cg.validate_setup(cg.Setup(search_box=(1000, 1300, 500, 900)))


def test_windows_pushed_out_of_the_picture_are_an_error_not_a_verdict(lifted):
    # 范围大到窗口挪出了照片：这是配置的错，不能悄悄少找几个位置。
    with pytest.raises(cg.GapError, match="超出了照片"):
        cg.judge(lifted, replace(SETUP, search_box=(960, 1200, 760, 2040)), LIMITS)


# ======== 配置的范围里没看到角 ======== #

FAR = [(500, 300), (-600, -300), (700, -500), (-900, 500), (-1000, -700), (800, 600)]


@pytest.fixture(scope="module")
def attached():
    return render(scene())


def elsewhere(img, limits=LIMITS):
    places = cg.places_elsewhere(img, DELIVERED, limits)
    return (cg.judge_places(img, DELIVERED, limits, places=places)[0] if places else None), places


@pytest.mark.parametrize("mv", FAR)
def test_a_sheet_far_from_the_configured_place_is_found_and_judged(attached, lifted, mv):
    for img, want in ((attached, "fail"), (lifted, "success")):
        far = move(img, *mv)
        # 配置的范围里：没有一个位置看到角
        v, found = cg.judge_places(far, DELIVERED, LIMITS)
        assert v.result == "unsure" and max(stage for _, stage in found) < 3
        # 另找：找到了，结论和料片在原位时一样，报的角也跟着挪了过去
        home = cg.judge_places(img, DELIVERED, LIMITS)[0]
        got, places = elsewhere(far)
        assert got is not None and (got.result, home.result) == (want, want), (got.result, got.reason)
        assert abs(got.corner[0] - home.corner[0] - mv[0]) <= 6 and abs(got.corner[1] - home.corner[1] - mv[1]) <= 6
        assert 50 <= len(places) <= cg.WIDE_MAX_PLACES


def test_searching_elsewhere_gives_the_same_answer_wherever_the_sheet_is(lifted):
    # 料片在画面里哪里，另找出来的结论都一样（位置是按找到的角排的，不是按配置的位置排的）
    import test_cornergap_one_edge as one
    strict = replace(LIMITS, film_reach=0.0)
    for img, limits, want in ((lifted, LIMITS, "success"), (one.open_band("top", 60), strict, "success"),
                              # *** 代价（多吸一次的方向）：膜的边又直又整齐时，角周围多出来的位置会单独看到膜自己的角、判成 fail。***
                              # film_reach 写 0 时两条边都拉开 60 的是 unsure；只拉开左边的也是 unsure（配置的范围里往右只多看 60 个像素，所以那里是 success）
                              (lifted, strict, "unsure"), (one.open_band("left", 60), strict, "unsure")):
        got = {mv: elsewhere(move(img, *mv), limits)[0].result for mv in [(0, 0)] + FAR[:4]}
        assert set(got.values()) == {want}, got


def test_a_fixture_like_corner_is_not_followed_up():
    # 只有判得出（success / fail）的角才细判：一个深色的直角物体（判出来是拿不准）不算
    img = np.full((2048, 2448), 20, np.uint8)
    img[600:1400, 700:1700] = 60
    assert cg.places_elsewhere(img, DELIVERED, LIMITS) == []


def test_places_elsewhere_gives_nothing_when_there_is_no_corner():
    flat = np.full((2048, 2448), 20, np.uint8)
    assert cg.places_elsewhere(flat, DELIVERED, LIMITS) == []
    # 白色背景的工位不另找
    assert cg.places_elsewhere(flat, cg.Setup()) == []


def test_places_elsewhere_stays_on_the_lattice_and_inside_the_picture(attached):
    far = move(attached, 800, 600)
    places = cg.places_elsewhere(far, DELIVERED, LIMITS)
    lo_x, hi_x, lo_y, hi_y = cg.shift_limits(DELIVERED, 2448, 2048)
    assert places and all(dx % cg.SEARCH_STEP == 0 and dy % cg.SEARCH_STEP == 0 for dx, dy in places)
    assert all(lo_x <= dx <= hi_x and lo_y <= dy <= hi_y for dx, dy in places)
    # 不重复；离找到的角近的在前（第一个位置的 corner_box 就罩着角）
    assert len(set(places)) == len(places)
    bx0, bx1, by0, by1 = DELIVERED.corner_box
    assert bx0 + places[0][0] <= 1090 + 800 <= bx1 + places[0][0] and by0 + places[0][1] <= 920 + 600 <= by1 + places[0][1]
    # 每个位置都判得了（窗口没有出照片），而且真的有位置看到了角
    v, found = cg.judge_places(far, DELIVERED, LIMITS, places=places)
    assert len(found) == len(places) and max(stage for _, stage in found) == 3


def test_places_elsewhere_covers_every_window_that_can_see_the_corner(attached):
    # 角周围、corner_box 能罩住角的那些位置都在里面，往右下还多出 WIDE_REACH（给膜自己的角留的）
    mv = (500, 300)
    cx, cy = 1090 + mv[0], 920 + mv[1]
    places = set(cg.places_elsewhere(move(attached, *mv), DELIVERED, LIMITS))
    bx0, bx1, by0, by1 = DELIVERED.corner_box
    for dx in range(-2000, 2000, cg.SEARCH_STEP):
        for dy in range(-2000, 2000, cg.SEARCH_STEP):
            sees = bx0 + dx <= cx <= bx1 + dx and by0 + dy <= cy <= by1 + dy
            sees_inner = bx0 + dx <= cx + 150 <= bx1 + dx and by0 + dy <= cy + 150 <= by1 + dy
            if sees or sees_inner:
                assert (dx, dy) in places, (dx, dy)
    # 离得远的位置不在里面
    assert all(abs(dx - mv[0]) <= 400 and abs(dy - mv[1]) <= 400 for dx, dy in places)


def test_too_many_corner_like_things_means_no_search_elsewhere(attached, monkeypatch):
    monkeypatch.setattr(cg, "WIDE_MAX_PLACES", 100)
    assert cg.places_elsewhere(move(attached, 500, 300), DELIVERED, LIMITS) == []


def test_judge_places_with_given_places_is_the_same_judging(lifted):
    # places 给的就是 placements(setup) 时，结果和不给一模一样
    a = cg.judge_places(lifted, DELIVERED, LIMITS)
    b = cg.judge_places(lifted, DELIVERED, LIMITS, places=cg.placements(DELIVERED))
    assert a == b
    with pytest.raises(cg.GapError, match="空的"):
        cg.judge_places(lifted, DELIVERED, LIMITS, places=[])
    with pytest.raises(cg.GapError, match="超出了照片"):
        cg.judge_places(lifted, DELIVERED, LIMITS, places=[(0, 0), (5000, 0)])
    with pytest.raises(cg.GapError, match="before"):
        cg.judge_places(lifted, DELIVERED, LIMITS, places=[(0, 0)], before=a[1])


def test_search_all_is_read_from_the_config_and_needs_a_search_box():
    base = dict(backdrop="dark", left_rows=[900, 1090], left_cols=[1030, 1140], top_cols=[1100, 1560], top_rows=[800, 960],
                corner_box=[1030, 1140, 840, 970], length=440)
    assert cg.setup_from_dict({**base, "search_box": [960, 1200, 760, 1470], "search_all": 1}).search_all is True
    assert cg.setup_from_dict({**base, "search_box": [960, 1200, 760, 1470], "search_all": 0}).search_all is False
    assert cg.setup_from_dict({**base, "search_box": [960, 1200, 760, 1470]}).search_all is False
    with pytest.raises(cg.GapError, match="search_box 一起写"):
        cg.setup_from_dict({**base, "search_all": 1})
    for odd in (2, "yes", 0.5, None):
        with pytest.raises(cg.GapError, match="只能写 0 或 1"):
            cg.setup_from_dict({**base, "search_box": [960, 1200, 760, 1470], "search_all": odd})
    # `judge` 自己不看 search_all：开不开，范围里的结果一样
    assert cg.shift_limits(DELIVERED, 2448, 2048) == (-1020, 888, -790, 958)


def test_attached_before_wants_an_attached_corner_at_the_same_place(attached, lifted):
    # 另找到的 success 要吸前图确认：同一个地方是膜贴着的料片的角（规则判 fail，角相差不超过 WIDE_SAME）
    mv = (500, 300)
    far, far_before = move(lifted, *mv), move(attached, *mv)
    v = elsewhere(far)[0]
    assert v.result == "success"
    assert cg.attached_before(far_before, DELIVERED, LIMITS, v.corner) is True
    # 吸前图就是吸后图那个样子（不动的东西）、吸前图里料片在别处（差 60 个像素）、没有吸前图、不是 8 位的图：都不算
    assert cg.attached_before(far, DELIVERED, LIMITS, v.corner) is False
    assert cg.attached_before(move(attached, mv[0] + 60, mv[1]), DELIVERED, LIMITS, v.corner) is False
    assert cg.attached_before(move(attached, mv[0], mv[1] + 60), DELIVERED, LIMITS, v.corner) is False
    assert cg.attached_before(None, DELIVERED, LIMITS, v.corner) is False
    assert cg.attached_before(far_before.astype(np.float32), DELIVERED, LIMITS, v.corner) is False
    assert cg.attached_before(far_before, DELIVERED, LIMITS, None) is False
    # 料片挪了几个像素还算同一个地方
    assert cg.attached_before(move(attached, mv[0] + 6, mv[1] - 6), DELIVERED, LIMITS, v.corner) is True
    assert cg.WIDE_SAME == 25 and cg.WIDE_MAX_PLACES == 800

