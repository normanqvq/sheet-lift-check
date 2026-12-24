"""按角上的间隔判膜角（cornergap）：在合成画面上的测试，画面见 corner_world.py。"""

import time

import cv2
import numpy as np
import pytest

from corner_world import Scene, render
from wr import cornergap as cg

# ======== 找两条边和角 ======== #


@pytest.mark.parametrize(
    "corner,tl,tt",
    [((1150, 660), -1.5, -2.0), ((1100, 590), 0.7, -3.0), ((1200, 765), -3.0, 0.5), ((1130, 720), -2.8, -1.0)],
)
def test_corner_is_found_within_3_px(corner, tl, tt):
    img = render(Scene(corner=corner, tilt_left=tl, tilt_top=tt))
    x, y = cg.corner_of(cg.fit_left_edge(img), cg.fit_top_edge(img))
    assert abs(x - corner[0]) <= 3 and abs(y - corner[1]) <= 3


def test_top_edge_is_the_sheet_edge_not_the_retreated_film_edge():
    img = render(Scene(band_left=70, band_top=70))
    x, y = cg.corner_of(cg.fit_left_edge(img), cg.fit_top_edge(img))
    assert abs(y - 660) <= 4


def test_scratches_on_the_plate_are_not_taken_for_the_top_edge():
    img = render(Scene(corner=(1150, 760)))
    assert abs(cg.corner_of(cg.fit_left_edge(img), cg.fit_top_edge(img))[1] - 760) <= 3


def test_hose_across_the_fitting_rows_does_not_bend_the_line():
    left = cg.fit_left_edge(render(Scene(arm="hose")))
    assert left is None or abs(left.at(700) - cg.fit_left_edge(render(Scene())).at(700)) <= 3


def test_no_sheet_gives_no_edges():
    assert cg.fit_left_edge(render(Scene(sheet=False))) is None


def test_bad_pictures_are_rejected():
    with pytest.raises(cg.GapError):
        cg.fit_left_edge(np.zeros((2048, 2448), np.uint16))
    with pytest.raises(cg.GapError):
        cg.fit_left_edge(np.zeros((600, 800), np.uint8))  # 比配置里的窗口小
    bgr = cv2.cvtColor(render(Scene()), cv2.COLOR_GRAY2BGR)
    assert cg.fit_left_edge(bgr) is not None  # 彩色图先转灰度


def test_version_is_the_release_this_module_ships_with():
    assert cg.VERSION == "1.10.0"


# ======== 沿边量间隔 ======== #


def profiles(scene):
    img = render(scene)
    return cg.gap_profiles(img, cg.fit_left_edge(img), cg.fit_top_edge(img))


def test_flat_film_reads_at_most_the_shadow_line():
    ls, ts = profiles(Scene())
    assert all(s.width <= 15 for s in ls + ts if s.valid)
    assert sum(s.valid for s in ls) >= 0.8 * len(ls)


def test_band_width_is_measured_within_4_px():
    ls, ts = profiles(Scene(band_left=80, band_top=60))
    assert np.median([s.width for s in ls if s.valid and 50 < s.along < 300]) == pytest.approx(80, abs=4)
    assert np.median([s.width for s in ts if s.valid and 50 < s.along < 300]) == pytest.approx(60, abs=4)


def test_blurred_arm_on_the_edge_is_unknown_not_dark():
    ls, _ = profiles(Scene(arm="edge"))
    assert not any(s.valid and s.width >= 40 for s in ls if 200 <= s.along <= 350)


def test_lit_layer_is_unknown_not_flat():
    ls, _ = profiles(Scene(band_left=80, band_top=60, layer="lit"))
    assert not any(s.valid and s.width <= 15 for s in ls if 50 < s.along < 300)


def test_lit_layer_along_the_top_edge_is_unknown_too():
    _, ts = profiles(Scene(band_left=80, band_top=60, layer="lit"))  # 竖向的细纹沿上边平均之后就看不出来了
    assert not any(s.valid and s.width <= 15 for s in ts if 50 < s.along < 300)


# ======== 判定和配置 ======== #


@pytest.mark.parametrize(
    "scene,want",
    [
        (Scene(), "fail"),
        (Scene(band_left=80, band_top=60), "success"),
        (Scene(triangle=260, layer="mixed"), "success"),  # 角上的三角，料层上有反光
        (Scene(triangle=260), "unsure"),  # 同样的三角但是纯黑：它只在黑色夹具前面，分不出是料层还是夹具
        (Scene(band_left=80, band_top=60, band_len=300), "unsure"),  # 纯黑的带没有延伸到白色背景那一段
        (Scene(band_left=80, band_top=60, band_len=300, layer="mixed"), "success"),
        (Scene(corner=(1190, 742), tilt_left=0.7, tilt_top=-0.2), "fail"),  # 整片料被带动，膜是平的
        (Scene(band_left=80, band_top=0), "unsure"),  # 只有一条边
        (Scene(band_left=25, band_top=25), "unsure"),  # 介于两个门限之间
        (Scene(arm="corner"), "unsure"),
        (Scene(sheet=False), "unsure"),
        (Scene(corner=(1500, 660)), "unsure"),  # 相机动过：角不在范围里
    ],
)
def test_verdicts(scene, want):
    assert cg.judge(render(scene)).result == want


def test_cup_on_a_flat_corner_is_never_success():
    assert cg.judge(render(Scene(cup=True))).result != "success"


def test_blur_and_noise_never_turn_a_flat_sheet_into_success():
    for seed in range(20):
        for arm in (None, "edge", "hose"):
            for cup in (False, True):
                assert cg.judge(render(Scene(seed=seed, arm=arm, cup=cup))).result != "success"


def test_film_burnt_out_at_the_edge_is_not_misjudged():
    # 膜靠左边过曝、和白色背景连成一片时，左边缘会被找到里面去：平的不能判成起来了，起来了的不能判成没起来。
    assert cg.judge(render(Scene(film_saturated=True))).result != "success"
    assert cg.judge(render(Scene(band_left=50, band_top=50, band_len=350, film_saturated=True))).result != "fail"


def test_lit_layer_is_not_judged_flat():
    assert cg.judge(render(Scene(band_left=80, band_top=60, layer="lit"))).result != "fail"


def test_moved_camera_reason_names_the_corner():
    assert "角" in cg.judge(render(Scene(corner=(1500, 660)))).reason


def test_judging_one_picture_is_fast():
    img = render(Scene(band_left=80, band_top=60))
    cg.judge(img)
    t = time.perf_counter()
    cg.judge(img)
    assert time.perf_counter() - t < 0.5


def test_config_dicts_reject_what_they_do_not_know():
    assert cg.setup_from_dict({"dark": 80}).dark == 80
    assert cg.setup_from_dict({"left_rows": [1100, 1300]}).left_rows == (1100, 1300)
    assert cg.limits_from_dict({"ok_width": 50}).ok_width == 50.0
    for bad in ({"drak": 80}, {"dark": "x"}, {"left_rows": [1400, 1140]}, {"left_rows": [1140]}, {"corner_box": [1, 2, 3]}):
        with pytest.raises(cg.GapError):
            cg.setup_from_dict(bad)
    for bad in ({"ok_width": 10, "ng_width": 15}, {"okwidth": 1}, {"sharp": None}, {"min_valid": 1.5}):
        with pytest.raises(cg.GapError):
            cg.limits_from_dict(bad)


@pytest.mark.parametrize("blur", [6, 8, 10, 12])
@pytest.mark.parametrize("grey,film", [(47, 160), (47, 182), (10, 160), (10, 182)])
def test_a_dark_object_over_the_corner_is_never_success(blur, grey, film):
    # 深色的东西（吸盘、机械手）盖在角上、和两条边都重叠。它是虚的：从暗到亮要十几个像素以上，不管它有多黑。
    scene = Scene(film=film, cup=True, cup_offset=(60, 60), cup_radius=200, cup_grey=grey, blur=blur)
    assert cg.judge(render(scene)).result != "success"


def test_how_wide_the_inner_boundary_is_decides_not_how_steep():
    # 同样的模糊，对比越强坡越陡。算数不算数要看边界有多宽（像素），不能看坡有多陡（灰度每像素）。
    soft = np.full((5, 600), 5.0, np.float32)
    soft[:, 88:] = 250.0
    soft = cv2.GaussianBlur(soft, (0, 0), 8).astype(np.float32)  # 很黑的虚影压在很亮的膜上
    crisp = np.full((5, 600), 5.0, np.float32)
    crisp[:, 88:] = 140.0
    crisp = cv2.GaussianBlur(crisp, (0, 0), 1.5).astype(np.float32)  # 清楚的边，对比小一些
    assert cg._measure(soft, 90, cg.Limits())[1] is False
    width, ok, _ = cg._measure(crisp, 90, cg.Limits())
    assert ok and width == pytest.approx(80, abs=3)


@pytest.mark.parametrize("step", [9, 130])
def test_a_coarse_step_cannot_stand_in_for_length(step):
    with pytest.raises(cg.GapError):
        cg.setup_from_dict({"step": step})
    with pytest.raises(cg.GapError):
        cg.judge(render(Scene()), cg.Setup(step=step))


def test_a_hose_lying_along_the_left_edge_is_never_success():
    for shift in (-60, -30, 0, 30, 60):
        for blur in (4, 12):
            for seed in (0, 1):
                scene = Scene(arm="hose_along", hose_shift=shift, blur=blur, seed=seed)
                assert cg.judge(render(scene)).result != "success"


@pytest.mark.parametrize("pull_in,pull_len", [(50, 400), (70, 400), (120, 600), (200, 900)])
def test_sheet_corner_pulled_inward_with_the_film_still_on_is_not_success(pull_in, pull_len):
    # 料片的角被带着往里缩，膜没有脱开：角后面露出的是黑色的夹具，不是料层。
    assert cg.judge(render(Scene(pull_in=pull_in, pull_len=pull_len))).result != "success"


def _on_default_sheet(corner):
    yy, xx = np.mgrid[0:2048, 0:2448].astype(np.float32)
    left = corner[0] + np.tan(np.radians(-1.5)) * (yy - corner[1])
    top = corner[1] + np.tan(np.radians(-2.0)) * (xx - corner[0])
    return (xx >= left) & (yy >= top)


@pytest.mark.parametrize("lower", [(1050, 882), (1330, 602)])
def test_two_sheets_one_sticking_out_under_the_other_is_not_success(lower):
    upper = render(Scene(corner=(1190, 742)))
    img = np.where(_on_default_sheet((1190, 742)), upper, render(Scene(corner=lower, seed=1)))
    assert cg.judge(img).result != "success"


@pytest.mark.parametrize("x", [1070, 1085, 1100, 1120])
def test_a_blurred_hose_hanging_in_the_white_strip_is_not_success(x):
    img = render(Scene(corner=(1190, 742))).astype(np.float32)
    m = np.zeros_like(img)
    cv2.line(m, (x, 1120), (x, 2047), 1.0, 30)
    m = cv2.GaussianBlur(m, (0, 0), 12.0)
    img = np.clip(np.rint(img * (1 - m) + 10.0 * m), 0, 255).astype(np.uint8)
    assert cg.judge(img).result != "success"


def test_sensor_noise_on_the_black_fixture_is_not_taken_for_glints():
    rng = np.random.default_rng(5)
    img = render(Scene(pull_in=70, pull_len=400)).astype(np.float32) + rng.normal(0, 8, (2048, 2448))
    assert cg.judge(np.clip(np.rint(img), 0, 255).astype(np.uint8)).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：在焦的深色物体盖在角上，和露出的料层分不开（真实的吸盘是虚的）")
def test_an_in_focus_dark_object_over_the_corner_is_not_success():
    scene = Scene(cup=True, cup_radius=130, cup_offset=(60, 60), blur=3.0)
    assert cg.judge(render(scene)).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：边界很硬、把膜压暗一半以上的影子，和露出的料层分不开")
def test_a_hard_edged_deep_shadow_on_the_film_is_not_success():
    img = render(Scene()).astype(np.float32)
    m = np.zeros_like(img)
    cv2.circle(m, (1230, 740), 220, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), 3.0)
    img = np.where(img >= 250, 255.0, img * (1 - 0.45 * m))
    assert cg.judge(np.clip(np.rint(img), 0, 255).astype(np.uint8)).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：整片被照亮、纹理又弱的料层会被当成平的膜，判成 fail；要靠训练的那一步解决")
def test_a_softly_lit_layer_is_not_judged_flat():
    img = cv2.GaussianBlur(render(Scene(band_left=80, band_top=60, layer="lit")), (0, 0), 1.0)
    assert cg.judge(img).result != "fail"


@pytest.mark.xfail(strict=True, reason="已知的局限：料片的角被带着缩进去一大截、"
                                      "虚的吸盘又正好盖在露出的夹具上时，吸盘的灰度被当成了料层的反光")
def test_a_blurred_cup_over_the_gap_of_a_pulled_in_corner_is_not_success():
    scene = Scene(pull_in=120, pull_len=600, cup=True, cup_offset=(20, 20), cup_radius=60, cup_grey=47, blur=12)
    assert cg.judge(render(scene)).result != "success"


def test_module_text_does_not_claim_to_be_an_unwired_prototype():
    assert "还没有接进" not in (cg.__doc__ or "")


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_onsite_cornergap_is_an_identical_copy():
    src = (ROOT / "src" / "wr" / "cornergap.py").read_bytes()
    assert (ROOT / "scripts" / "onsite" / "cornergap.py").read_bytes() == src


def test_cornergap_imports_only_numpy_and_opencv_and_parses_on_python_38():
    import ast
    import sys

    text = (ROOT / "src" / "wr" / "cornergap.py").read_text(encoding="utf-8")
    tree = ast.parse(text, feature_version=(3, 8))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    third_party = {n for n in names if n not in sys.stdlib_module_names and n != "__future__"}
    assert third_party == {"numpy", "cv2"}
