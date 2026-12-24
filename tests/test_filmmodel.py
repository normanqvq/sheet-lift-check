"""小模型导出成 ONNX、用 opencv 读、接进按角判断。模型只用合成画面训练（见 conftest.py）。"""

import hashlib
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))

import export_onnx  # noqa: E402
import train_patches as tp  # noqa: E402
from corner_world import Scene, render  # noqa: E402
from wr import cornergap as cg  # noqa: E402

FILM, LIT, BLACK, BLUR, WHITE = range(5)
LIT_BAND = Scene(band_left=110, band_top=90, layer="streaky")
# 整片都很亮的料层（最不利的情况）：规则完全量不出来。
BRIGHT_BAND = Scene(band_left=80, band_top=60, layer="lit")


@pytest.fixture(scope="module")
def model(film_onnx):
    return cg.FilmModel(film_onnx)


class Fake:
    """假的模型：整张类别图都是同一类，或者一调用就出错。用来确认判定不会只听模型的。"""

    def __init__(self, cls=None, error=None, shape=None):
        self.cls, self.error, self.shape, self.calls = cls, error, shape, 0

    def classes(self, roi):
        self.calls += 1
        if self.error:
            raise cg.GapError(self.error)
        h, w = self.shape or ((roi.shape[0] + 3) // 4, (roi.shape[1] + 3) // 4)
        return np.full((h, w), self.cls, np.uint8)


# ======== 导出 ======== #


def test_exported_file_gives_the_same_scores_as_pytorch(film_net, film_onnx):
    assert film_onnx.stat().st_size < 1_000_000
    net = cv2.dnn.readNetFromONNX(str(film_onnx))
    rng = np.random.default_rng(0)
    for h, w in ((64, 64), (128, 200), (600, 620)):
        x = rng.random((1, 1, h, w), dtype=np.float32)
        net.setInput(x)
        got = net.forward()
        want = film_net(torch.from_numpy(x)).detach().numpy()
        assert got.shape == want.shape == (1, 5, h // 4, w // 4)
        assert float(np.abs(got - want).max()) <= 1e-4


def test_export_names_the_input_and_output(film_onnx):
    import onnx

    graph = onnx.load(str(film_onnx)).graph
    assert [i.name for i in graph.input] == ["grey"]
    assert [o.name for o in graph.output] == ["scores"]
    assert {n.op_type for n in graph.node} <= {"Conv", "Relu"}


def test_export_command_line_prints_size_and_sha256(film_net, tmp_path, capsys):
    pt, out = tmp_path / "film.pt", tmp_path / "导出" / "film.onnx"
    torch.save(film_net.state_dict(), pt)
    assert export_onnx.main([str(pt), str(out)]) == 0
    text = capsys.readouterr().out
    assert hashlib.sha256(out.read_bytes()).hexdigest() in text
    assert str(out.stat().st_size) in text


def test_export_command_line_rejects_a_file_that_is_not_this_net(tmp_path, capsys):
    pt = tmp_path / "other.pt"
    torch.save(torch.nn.Linear(3, 2).state_dict(), pt)
    assert export_onnx.main([str(pt), str(tmp_path / "x.onnx")]) == 2
    assert not (tmp_path / "x.onnx").exists()
    (tmp_path / "junk.pt").write_bytes(b"not a model")
    assert export_onnx.main([str(tmp_path / "junk.pt"), str(tmp_path / "x.onnx")]) == 2
    assert export_onnx.main([str(tmp_path / "missing.pt"), str(tmp_path / "x.onnx")]) == 2
    assert "出错" in capsys.readouterr().err


# ======== 用 opencv 读模型 ======== #


def test_class_map_is_one_cell_per_four_pixels(model):
    got = model.classes(render(Scene())[600:840, 1100:1400])
    assert got.shape == (60, 75) and got.dtype == np.uint8 and got.max() < 5


def test_class_map_agrees_with_pytorch(model, film_net):
    roi = render(BRIGHT_BAND)[560:1160, 1040:1640]
    assert (model.classes(roi) == tp.class_map(film_net, roi)).mean() > 0.999


def test_class_map_names_the_obvious_materials(model):
    scene = Scene(band_left=80, band_top=60, layer="lit")
    cmap = model.classes(render(scene)[560:1160, 1040:1640])  # 第 (i, j) 格的中心在整图 (1040 + 4j, 560 + 4i)
    assert (cmap[100:140, 100:140] == FILM).mean() > 0.9  # 整图 (1440..1600, 960..1120)：膜
    assert (cmap[5:20, 5:15] == BLACK).mean() > 0.9  # 整图 (1060..1100, 580..640)：夹具
    assert (cmap[70:120, 32:42] == LIT).mean() > 0.9  # 整图 x 1168..1208：左边露出的料层


def test_model_file_in_a_folder_with_a_chinese_name(film_onnx, tmp_path):
    folder = tmp_path / "模型 文件夹"
    folder.mkdir()
    (folder / "film.onnx").write_bytes(film_onnx.read_bytes())
    assert cg.FilmModel(folder / "film.onnx").classes(np.zeros((64, 64), np.uint8)).shape == (16, 16)


def test_broken_model_files_are_rejected(film_onnx, tmp_path):
    raw = film_onnx.read_bytes()
    (tmp_path / "empty.onnx").write_bytes(b"")
    (tmp_path / "cut.onnx").write_bytes(raw[: len(raw) // 2])
    (tmp_path / "text.onnx").write_text("这不是模型", encoding="utf-8")
    for name in ("empty.onnx", "cut.onnx", "text.onnx", "missing.onnx"):
        with pytest.raises(cg.GapError):
            cg.FilmModel(tmp_path / name)


def test_a_model_with_the_wrong_number_of_classes_is_rejected(tmp_path):
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, stride=4, padding=1)).eval()
    path = tmp_path / "four.onnx"
    export_onnx.export(net, path)
    with pytest.raises(cg.GapError) as err:
        cg.FilmModel(path)
    assert "5" in str(err.value)


def test_a_model_with_the_wrong_stride_is_rejected(tmp_path):
    net = torch.nn.Sequential(torch.nn.Conv2d(1, 5, 3, stride=2, padding=1)).eval()
    path = tmp_path / "half.onnx"
    export_onnx.export(net, path)
    with pytest.raises(cg.GapError):
        cg.FilmModel(path)


def test_a_model_that_gives_nan_is_rejected(tmp_path):
    net = tp.build_net()
    with torch.no_grad():
        for p in net.parameters():
            p.fill_(float("nan"))
    path = tmp_path / "nan.onnx"
    export_onnx.export(net.eval(), path)
    with pytest.raises(cg.GapError):
        cg.FilmModel(path)


def test_classes_rejects_what_is_not_a_grey_picture(model):
    for bad in (np.zeros((8, 8), np.uint8), np.zeros((64, 64, 3), np.uint8), np.zeros((64, 64), np.float32)):
        with pytest.raises(cg.GapError):
            model.classes(bad)


# ======== 接进判定 ======== #


def test_a_lit_layer_is_recognised_with_the_model(model):
    img = render(LIT_BAND)
    assert cg.judge(img).result == "unsure"
    assert cg.judge(render(BRIGHT_BAND)).result == "unsure"
    assert cg.judge(render(BRIGHT_BAND), model=model).result != "fail"
    verdict = cg.judge(img, model=model)
    assert verdict.result == "success"
    assert verdict.model_used is True
    assert verdict.left_len >= 120 and verdict.top_len >= 120


@pytest.mark.parametrize("corner,tl,tt", [((1100, 590), 0.7, -3.0), ((1200, 765), -3.0, 0.5), ((1130, 720), -2.8, -1.0)])
def test_a_lit_layer_is_recognised_wherever_the_sheet_lies(model, corner, tl, tt):
    scene = Scene(corner=corner, tilt_left=tl, tilt_top=tt, band_left=110, band_top=90, layer="streaky")
    assert cg.judge(render(scene), model=model).result == "success"


def test_a_softly_lit_layer_is_not_judged_flat_with_the_model(model):
    # 不带模型时这是已知的局限（test_cornergap.py 里标了预期失败）。
    img = cv2.GaussianBlur(render(BRIGHT_BAND), (0, 0), 1.0)
    assert cg.judge(img, model=model).result != "fail"


def test_without_a_model_nothing_changes():
    for scene in (Scene(), Scene(band_left=80, band_top=60), LIT_BAND, Scene(cup=True), Scene(arm="corner")):
        img = render(scene)
        a, b = cg.judge(img), cg.judge(img, model=None)
        assert a == b
        assert a.model_used is False and a.model_note == ""


def test_the_model_is_not_asked_when_the_rules_already_say_success():
    fake = Fake(cls=FILM)
    verdict = cg.judge(render(Scene(band_left=80, band_top=60)), model=fake)
    assert verdict.result == "success" and fake.calls == 0 and verdict.model_used is False


NEVER_SUCCESS = (
    [Scene(seed=s, arm=a, cup=c) for s in range(6) for a in (None, "edge", "hose") for c in (False, True)]
    + [Scene(film=f, cup=True, cup_offset=(60, 60), cup_radius=200, cup_grey=g, blur=b)
       for b in (6, 8, 10, 12) for g, f in ((47, 160), (47, 182), (10, 160), (10, 182))]
    + [Scene(arm="hose_along", hose_shift=s, blur=b) for s in (-60, -30, 0, 30, 60) for b in (4, 12)]
    + [Scene(pull_in=p, pull_len=n) for p, n in ((50, 400), (70, 400), (120, 600), (200, 900))]
    + [Scene(film_saturated=True), Scene(arm="corner"), Scene(sheet=False), Scene(corner=(1500, 660)),
       Scene(band_left=80, band_top=0), Scene(band_left=80, band_top=0, layer="lit"),
       Scene(band_left=0, band_top=80, layer="lit"), Scene(band_left=25, band_top=25, layer="lit"),
       Scene(band_left=110, band_top=0, layer="streaky"), Scene(band_left=0, band_top=110, layer="streaky"),
       Scene(band_left=25, band_top=25, layer="streaky"), Scene(band_left=110, band_top=90, band_len=90, layer="streaky"),
       Scene(corner=(1190, 742), tilt_left=0.7, tilt_top=-0.2), Scene(film=182), Scene(film=136)]
)


@pytest.mark.parametrize("k", range(len(NEVER_SUCCESS)))
def test_the_model_never_turns_these_into_success(model, k):
    assert cg.judge(render(NEVER_SUCCESS[k]), model=model).result != "success"


def test_flat_film_stays_fail_with_the_model(model):
    for scene in (Scene(), Scene(film=182), Scene(corner=(1190, 742), tilt_left=0.7, tilt_top=-0.2)):
        assert cg.judge(render(scene), model=model).result == "fail"


def test_rule_results_that_were_success_stay_success_with_the_model(model):
    for scene in (Scene(band_left=80, band_top=60), Scene(triangle=260, layer="mixed"),
                  Scene(band_left=80, band_top=60, band_len=300, layer="mixed")):
        assert cg.judge(render(scene), model=model).result == "success"


# ---- 模型不能单独决定结果 ----


@pytest.mark.parametrize("cls", [LIT, BLACK])
def test_a_model_that_calls_everything_layer_cannot_make_a_success(cls):
    # 规则那一边还要确认：那一段确实偏暗、而且有细纹。平的膜是亮的，虚的吸盘没有细纹，夹具没有细纹。
    scenes = [Scene(), Scene(film=136), Scene(cup=True), Scene(arm="edge"), Scene(arm="hose"),
              Scene(pull_in=120, pull_len=600), Scene(film_saturated=True), Scene(arm="hose_along"),
              Scene(cup=True, cup_offset=(60, 60), cup_radius=200, cup_grey=47, blur=10),
              Scene(cup=True, cup_offset=(60, 60), cup_radius=200, cup_grey=10, blur=10)]
    for scene in scenes:
        assert cg.judge(render(scene), model=Fake(cls=cls)).result != "success", scene


@pytest.mark.parametrize("cls", [FILM, BLUR, WHITE])
def test_a_model_that_sees_no_layer_changes_nothing(cls):
    for scene in (Scene(), LIT_BAND, Scene(band_left=80, band_top=60), Scene(cup=True), Scene(band_left=25, band_top=25)):
        img = render(scene)
        a, b = cg.judge(img), cg.judge(img, model=Fake(cls=cls))
        assert (a.result, a.left_len, a.top_len) == (b.result, b.left_len, b.top_len)
        assert b.model_used is False


def test_a_model_that_fails_while_judging_falls_back_to_the_rules():
    img = render(LIT_BAND)
    plain = cg.judge(img)
    for fake in (Fake(error="读不了"), Fake(cls=LIT, shape=(3, 3)), Fake(cls=9)):
        verdict = cg.judge(img, model=fake)
        assert (verdict.result, verdict.left_len, verdict.top_len) == (plain.result, plain.left_len, plain.top_len)
        assert verdict.model_used is False
        assert verdict.model_note != ""


def test_a_model_that_returns_garbage_falls_back_to_the_rules():
    class Garbage:
        def classes(self, roi):
            return "不是数组"

    verdict = cg.judge(render(LIT_BAND), model=Garbage())
    assert verdict.result == "unsure" and verdict.model_used is False and verdict.model_note != ""


def test_the_reason_says_when_the_model_helped(model):
    assert "模型" in cg.judge(render(LIT_BAND), model=model).reason
    assert "模型" not in cg.judge(render(Scene(band_left=80, band_top=60)), model=model).reason


def test_judging_with_the_model_is_fast(model):
    img = render(LIT_BAND)
    cg.judge(img, model=model)
    t = time.perf_counter()
    cg.judge(img, model=model)
    assert time.perf_counter() - t < 0.5


def test_loading_and_judging_once_is_fast(film_onnx):
    img = render(LIT_BAND)
    t = time.perf_counter()
    cg.judge(img, model=cg.FilmModel(film_onnx))
    assert time.perf_counter() - t < 0.5


def test_texture_limit_is_validated():
    assert cg.limits_from_dict({"texture": 30}).texture == 30.0
    for bad in ({"texture": 0}, {"texture": -5}, {"texture": "x"}):
        with pytest.raises(cg.GapError):
            cg.limits_from_dict(bad)


# 整张图都是同一类的假模型，量出来的长度总是 16 的整数倍，正好被“整窗都亮就停”那一条截掉，查不出下面这些情况。


def _profile(dark_px, layer="black", total=cg.RUN_MAX, film=160.0, seed=0):
    """一条合成的剖面：边外 LEAD 个像素是黑的，往里先是 dark_px 个像素的料层（或夹具），再往里是平的膜。

    返回 (`_measure` 用的那一块, 同一块的细纹)，和 `_model_samples` 里送给 `_model_reading` 的一样。
    """
    rng = np.random.default_rng(seed)
    rows = np.full((41, cg.LEAD + total), film, np.float32) + rng.normal(0, 3, (41, cg.LEAD + total)).astype(np.float32)
    if layer == "black":
        rows[:, :cg.LEAD + dark_px] = 5 + rng.normal(0, 1, (41, cg.LEAD + dark_px))
    else:  # 有纹的料层：每一列有自己的亮度
        rows[:, :cg.LEAD] = 5
        rows[:, cg.LEAD:cg.LEAD + dark_px] = np.clip(40 + rng.normal(0, 16, (1, dark_px)) + rng.normal(0, 6, (41, dark_px)), 3, 255)
    g = cv2.medianBlur(np.clip(rows, 0, 255).astype(np.uint8), 3).astype(np.float32)
    fine = g - cv2.blur(g, (15, 15))
    return g[18:23], fine[18:23]


def _cells(n_layer):
    cells = np.full(cg.RUN_MAX // cg.MODEL_CELL, FILM, np.uint8)
    cells[:n_layer] = BLACK
    return cells


@pytest.mark.parametrize("dark_px", [16, 20, 24, 30, 36])
def test_a_narrow_black_rim_cannot_be_stretched_by_the_model(dark_px):
    # 边上只有十几二十几个像素是黑的（没有纹理），再往里是膜。模型不管多认几格，都不能读成够宽的料层。
    block, fine = _profile(dark_px)
    for n in range(1, 131):
        assert cg._model_reading(_cells(n), block, fine, 90, cg.Limits()) is None, n


@pytest.mark.parametrize("dark_px", [44, 60, 100, 200])
def test_a_wide_textureless_black_gap_is_not_a_model_reading(dark_px):
    # 够宽、但是没有纹理的黑（料片缩进去之后露出的夹具）：模型认多认少都不算数，这种间隔只能由规则自己去量、去确认。
    block, fine = _profile(dark_px)
    for n in range(1, 131):
        assert cg._model_reading(_cells(n), block, fine, 90, cg.Limits()) is None, n


@pytest.mark.parametrize("dark_px", [60, 100, 200])
def test_a_textured_layer_is_read_no_wider_than_it_is(dark_px):
    block, fine = _profile(dark_px, layer="lit")
    for n in range(1, 131):
        got = cg._model_reading(_cells(n), block, fine, 90, cg.Limits())
        if got is not None:
            assert 40 <= got <= min(4 * n, dark_px + 4), n
    assert cg._model_reading(_cells(130), block, fine, 90, cg.Limits()) == pytest.approx(dark_px, abs=4)


class NearEdges:
    """假模型：离料片两条边 `reach` 个像素以内都说是料层，别处是膜。它知道画面是怎么画的，专门往边上多认。"""

    def __init__(self, scene, reach, labels=None):
        self.img, self.scene, self.reach, self.labels = render(scene), scene, reach, labels

    def _offset(self, roi):
        # 在整图里找到这一块的位置（画面有噪声，一小块就能唯一定位）。
        patch = roi[100:148, 100:148]
        _, _, where, _ = cv2.minMaxLoc(cv2.matchTemplate(self.img, patch, cv2.TM_SQDIFF))
        return where[0] - 100, where[1] - 100

    def classes(self, roi):
        x0, y0 = self._offset(roi)
        ys, xs = np.mgrid[0:roi.shape[0]:4, 0:roi.shape[1]:4]
        ys, xs = ys + y0, xs + x0
        if self.labels is not None:
            return self.labels[np.clip(ys, 0, 2047), np.clip(xs, 0, 2447)]
        cx, cy = self.scene.corner
        dl = xs - (cx + np.tan(np.radians(self.scene.tilt_left)) * (ys - cy))
        dt = ys - (cy + np.tan(np.radians(self.scene.tilt_top)) * (xs - cx))
        return np.where(np.minimum(dl, dt) < self.reach, BLACK, FILM).astype(np.uint8)


RIM_SCENES = [Scene(band_left=20, band_top=20), Scene(band_left=24, band_top=18), Scene(pull_in=50, pull_len=400),
              Scene(pull_in=70, pull_len=400), Scene(pull_in=120, pull_len=600), Scene(), Scene(cup=True)]


@pytest.mark.parametrize("k", range(len(RIM_SCENES)))
def test_a_model_that_overcalls_layer_along_the_edges_cannot_make_a_success(k):
    scene = RIM_SCENES[k]
    assert cg.judge(render(scene)).result != "success"
    for reach in (40, 42, 44, 48, 56, 64, 80):
        assert cg.judge(render(scene), model=NearEdges(scene, reach)).result != "success", reach


@pytest.mark.parametrize("pull", [(50, 400), (70, 400), (120, 600)])
def test_true_labels_that_bleed_past_the_fixture_cannot_make_a_success(pull):
    from corner_world import render_labels

    scene = Scene(pull_in=pull[0], pull_len=pull[1])
    labels = render_labels(scene)
    for bleed in (8, 20, 32):
        grown = labels.copy()
        black = cv2.dilate((labels == BLACK).astype(np.uint8), np.ones((2 * bleed + 1, 2 * bleed + 1), np.uint8)) > 0
        grown[black] = BLACK
        grown[grown == 255] = BLUR
        assert cg.judge(render(scene), model=NearEdges(scene, 0, grown)).result != "success", bleed


def test_the_real_synthetic_model_does_not_help_on_stacked_sheets_or_a_hose(model):
    from test_cornergap import _on_default_sheet

    for lower in ((1050, 882), (1330, 602)):
        upper = render(Scene(corner=(1190, 742)))
        img = np.where(_on_default_sheet((1190, 742)), upper, render(Scene(corner=lower, seed=1)))
        assert cg.judge(img, model=model).result != "success"
    for x in (1070, 1085, 1100, 1120):
        img = render(Scene(corner=(1190, 742))).astype(np.float32)
        m = np.zeros_like(img)
        cv2.line(m, (x, 1120), (x, 2047), 1.0, 30)
        m = cv2.GaussianBlur(m, (0, 0), 12.0)
        img = np.clip(np.rint(img * (1 - m) + 10.0 * m), 0, 255).astype(np.uint8)
        assert cg.judge(img, model=model).result != "success"


import math  # noqa: E402

import corner_world  # noqa: E402

_YY, _XX = np.mgrid[0:2048, 0:2448].astype(np.float32)
_SL, _ST = math.tan(math.radians(-1.5)), math.tan(math.radians(-2.0))
_DL = _XX - (1150 + _SL * (_YY - 660))  # 默认画面里，离左边缘、上边缘多少像素（在料片上为正）
_DT = _YY - (660 + _ST * (_XX - 1150))


def _u8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def _shadow_band(width, depth, sigma):
    """平的膜，沿两条边有一条软的影子（比如一个和料片平行的框的影子）。"""
    flat = render(Scene()).astype(np.float32)
    m = ((_DL >= 0) & (_DT >= 0) & ((_DL < width) | (_DT < width))).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), sigma)
    return _u8(np.where(flat >= 250, flat, flat * (1 - depth * m)))


def _two_hoses(thick, offset, grey, sigma):
    flat = render(Scene()).astype(np.float32)
    m = np.zeros_like(flat)
    cv2.line(m, (int(1150 + _SL * -200 + offset), 460), (int(1150 + _SL * 400 + offset), 1060), 1.0, thick)
    cv2.line(m, (950, int(660 + _ST * -200 + offset)), (1550, int(660 + _ST * 400 + offset)), 1.0, thick)
    m = cv2.GaussianBlur(m, (0, 0), sigma)
    return _u8(flat * (1 - m) + grey * m)


@pytest.mark.parametrize("width,depth,sigma", [(70, 0.5, 16), (60, 0.5, 12), (90, 0.45, 20), (80, 0.55, 10), (120, 0.5, 16),
                                                (50, 0.6, 8), (70, 0.4, 6), (100, 0.7, 14)])
def test_a_soft_shadow_along_both_edges_is_not_success_with_the_model(model, width, depth, sigma):
    img = _shadow_band(width, depth, sigma)
    if cg.judge(img).result != "success":  # 影子的边很硬时规则自己就会错，那是已经写明的局限，不归这里管
        assert cg.judge(img, model=model).result != "success"
        for cls in (LIT, BLACK):
            assert cg.judge(img, model=Fake(cls=cls)).result != "success"


@pytest.mark.parametrize("thick,offset,grey,sigma", [(30, 30, 10, 12), (20, 20, 10, 8), (40, 30, 30, 16), (50, 40, 10, 20),
                                                     (30, 10, 30, 12), (20, 40, 10, 16)])
def test_two_blurred_hoses_along_the_edges_are_not_success_with_the_model(model, thick, offset, grey, sigma):
    img = _two_hoses(thick, offset, grey, sigma)
    assert cg.judge(img).result != "success"
    assert cg.judge(img, model=model).result != "success"
    for cls in (LIT, BLACK):
        assert cg.judge(img, model=Fake(cls=cls)).result != "success"


@pytest.mark.parametrize("line", [10, 12, 14])
def test_a_wide_edge_line_on_a_pulled_in_corner_is_not_success_with_any_model(model, line, monkeypatch):
    monkeypatch.setattr(corner_world, "EDGE_LINE_PX", line)
    for pull_in in (24, 32, 40, 50, 70):
        img = render(Scene(pull_in=pull_in, pull_len=400))
        if cg.judge(img).result != "success":
            for m in (Fake(cls=LIT), Fake(cls=BLACK), model):
                assert cg.judge(img, model=m).result != "success", pull_in


@pytest.mark.parametrize("line", [8, 12, 14])
def test_flat_film_with_a_wide_edge_line_stays_fail_with_the_model(model, line, monkeypatch):
    # 离角很近的量测点顺着另一条边的暗线走；那条暗线不能被当成料层的细纹。
    monkeypatch.setattr(corner_world, "EDGE_LINE_PX", line)
    for seed in range(4):
        img = render(Scene(seed=seed))
        plain = cg.judge(img).result  # 暗线 8、12 像素宽时是 fail；14 像素宽时规则自己就拿不准
        assert plain == ("unsure" if line == 14 else "fail")
        assert cg.judge(img, model=model).result == plain
        assert cg.judge(img, model=Fake(cls=LIT)).result == plain


def _soft_shadow(img, centre, radius, depth, sigma):
    m = np.zeros(img.shape, np.float32)
    cv2.circle(m, centre, radius, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), sigma)
    f = img.astype(np.float32)
    return _u8(np.where(f >= 250, 255.0, f * (1 - depth * m)))


@pytest.mark.xfail(strict=True, reason="已知的局限：叠了两片料、角上又有一块软的影子时，上面那片料的边线落在算细纹的范围里，"
                                      "模型把影子里的膜认成料层，就会判成 success（只用规则是 unsure）")
def test_stacked_sheets_under_a_soft_shadow_are_not_success_with_the_model(model):
    on_upper = (_XX >= 1180 + _SL * (_YY - 690)) & (_YY >= 690 + _ST * (_XX - 1180))
    img = np.where(on_upper, render(Scene(corner=(1180, 690))), render(Scene(seed=1)))
    img = _soft_shadow(img, (1160, 670), 160, 0.55, 15)
    assert cg.judge(img).result == "unsure"
    assert cg.judge(img, model=model).result != "success"


@pytest.mark.xfail(strict=True, reason="已知的局限：一个只是稍微有点虚（模糊 σ 4 像素以内）、身上有细条纹的深色物体盖在角上，"
                                      "带模型时会判成 success；真实的机械手虚得多（σ 5 到 8），那时不会")
def test_a_slightly_blurred_striped_dark_object_is_not_success_with_the_model(model):
    flat = render(Scene()).astype(np.float32)
    u = _XX * math.cos(math.radians(60)) + _YY * math.sin(math.radians(60))
    m = np.zeros_like(flat)
    cv2.circle(m, (1230, 740), 220, 1.0, -1)
    body = np.clip(45 + 60 * np.sign(np.sin(u * (2 * math.pi / 16))), 0, 255) * m
    img = _u8(flat * (1 - cv2.GaussianBlur(m, (0, 0), 4)) + cv2.GaussianBlur(body, (0, 0), 4))
    assert cg.judge(img).result == "unsure"
    assert cg.judge(img, model=model).result != "success"


def test_the_same_striped_object_as_blurred_as_the_real_arm_is_not_success(model):
    flat = render(Scene()).astype(np.float32)
    u = _XX * math.cos(math.radians(60)) + _YY * math.sin(math.radians(60))
    m = np.zeros_like(flat)
    cv2.circle(m, (1230, 740), 220, 1.0, -1)
    body = np.clip(45 + 60 * np.sign(np.sin(u * (2 * math.pi / 16))), 0, 255) * m
    for sigma in (8, 12):
        img = _u8(flat * (1 - cv2.GaussianBlur(m, (0, 0), sigma)) + cv2.GaussianBlur(body, (0, 0), sigma))
        for mdl in (model, Fake(cls=LIT), Fake(cls=BLACK)):
            assert cg.judge(img, model=mdl).result != "success"
