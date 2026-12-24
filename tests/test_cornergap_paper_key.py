"""Second key of the white-paper path, the half that lives in cornergap (`paper_key`, `paper_cells`,
`PaperModel`). Synthetic pictures and fake small networks only.

It can only veto: it looks at a success that came through the white-paper path and may turn it into
unsure. If the key cannot be used the answer is unsure too, never the rules' OK.
"""

import hashlib
import math
from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest

import paper_nets
from corner_world import render
from test_cornergap_paper import OFF, PAPER, SEARCH, SETUP, lifted, scene
from wr import cornergap as cg

KEY = "第二把钥匙"
STEP = SETUP.step
H, W = 1400, 1600
BG, LAYER_GREY = 220, 40


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ======== 手画的带：两条直线、宽度已知 ======== #


def straight(cx, cy):
    """左边 x = cx（竖直），上边 y = cy（水平）：角在 (cx, cy)。"""
    return cg.Line(0.0, float(cx), 0, 0), cg.Line(0.0, float(cy), 0, 0)


def samples(alongs, width=60.0, valid=True):
    return tuple((float(a), float(width), valid) for a in alongs)


def l_shape(cx, cy, alongs, width=60, shape=(H, W), step=STEP):
    """测试自己画的带（和 `_gap_mask` 分开写的）：每个量测点占从边起 width 宽、沿边 step + 1 个像素的一条。"""
    m = np.zeros(shape, np.uint8)
    half = step // 2
    for a in alongs:
        m[max(cy + a - half, 0):cy + a + half + 1, max(cx, 0):cx + width] = 1
        m[max(cy, 0):cy + width, max(cx + a - half, 0):cx + a + half + 1] = 1
    return m


def erode(mask, trim):
    k = 2 * trim + 1
    return cv2.erode(mask, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def grid_count(mask):
    """mask 里落在 4 的整数倍上的像素（格的中心）有多少个。"""
    return int(mask[::4, ::4].sum())


def picture(layer_mask, shape=(H, W)):
    img = np.full(shape, BG, np.uint8)
    img[layer_mask > 0] = LAYER_GREY
    return img


def paper_win(cx, cy, left=None, top=None, step=STEP, paper=150.0):
    """一个垫白纸那条路放行的 success（手造的，带着画带用的量测点）。"""
    lline, tline = straight(cx, cy)
    alongs = range(12, 440, step)
    return cg.Verdict("success", "两条边在角附近都露出了料层（料片外面是白纸）", (float(cx), float(cy)), 400.0, 400.0,
                      lline, tline, paper=paper,
                      paper_band=(samples(alongs) if left is None else left, samples(alongs) if top is None else top, step))


LIM = replace(PAPER, ok_width=15.0)
ALONGS = list(range(12, 440, STEP))


@pytest.fixture(scope="module")
def onnx(tmp_path_factory):
    d = tmp_path_factory.mktemp("白纸 模型")
    made = {"dark_layer": paper_nets.dark_layer_net(128.0), "layer": paper_nets.const_net(paper_nets.LAYER),
            "paper": paper_nets.const_net(paper_nets.PAPER), "four": paper_nets.wrong_channels_net(),
            "stride2": paper_nets.wrong_stride_net(), "nan": paper_nets.nan_net(), "inf_pos": paper_nets.inf_net(1.0),
            "inf_neg": paper_nets.inf_net(-1.0), "tie": paper_nets.tie_net(paper_nets.LAYER, paper_nets.DARK),
            "real": paper_nets.real_net(0)}
    paths = {}
    for k, net in made.items():
        paths[k] = d / f"{k}.onnx"
        paper_nets.export(net, paths[k])
    return paths


def model_of(path):
    data = path.read_bytes()
    return cg.load_paper_model(path, digest(data))


# ======== 带的位置 ======== #


@pytest.mark.parametrize("dx,dy", [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3), (1, 2), (3, 3)])
def test_only_the_trimmed_band_is_layer_reads_1_at_every_shift(onnx, dx, dy):
    # 料层只在收过 6 个像素的带里、带外全是白纸：读数是 1；整张挪 1、2、3 个像素还是 1（格的中心和像素对得上）
    cx, cy = 1000 + dx, 800 + dy
    core = erode(l_shape(cx, cy, ALONGS), 6)
    lay, n = cg.paper_cells(picture(core), paper_win(cx, cy), LIM, model_of(onnx["dark_layer"]))
    assert n == grid_count(core) and n > 1000
    assert lay == n


@pytest.mark.parametrize("dx,dy", [(0, 0), (2, 0), (3, 3), (2, 3)])
def test_the_band_is_trimmed_by_exactly_6_pixels(onnx, dx, dy):
    # 料层只画到收 7 个像素的地方：收 6 个像素那一圈上的格读成白纸，读数不到 1（数的格比收 7 个的多；
    # 挪的量选在那一圈上正好有格的中心的地方）
    cx, cy = 1000 + dx, 800 + dy
    band = l_shape(cx, cy, ALONGS)
    lay, n = cg.paper_cells(picture(erode(band, 7)), paper_win(cx, cy), LIM, model_of(onnx["dark_layer"]))
    assert n == grid_count(erode(band, 6)) and n > grid_count(erode(band, 7))
    assert lay == grid_count(erode(band, 7)) < n


def test_band_mask_is_the_gap_mask_and_its_6_pixel_erosion():
    band = l_shape(1000, 800, ALONGS)
    mask, core = cg.paper_band_mask((H, W), paper_win(1000, 800), LIM)
    assert np.array_equal(mask, band) and np.array_equal(core, erode(band, 6))
    assert cg.PAPER_KEY_TRIM == 6


@pytest.mark.parametrize("step", [3, 6])
def test_band_is_drawn_with_the_step_it_was_judged_with(step):
    alongs = list(range(12, 440, step))
    win = paper_win(1000, 800, left=samples(alongs), top=samples(alongs), step=step)
    mask, core = cg.paper_band_mask((H, W), win, LIM)
    assert np.array_equal(mask, l_shape(1000, 800, alongs, step=step))


@pytest.mark.parametrize("cx,cy", [(2, 300), (300, 3), (0, 0)])
def test_outside_the_picture_counts_as_not_band_when_trimming(cx, cy):
    # 带贴着照片的边：照片外面当 0，贴边的那 6 个像素也收掉（opencv 腐蚀默认是不收照片的边的）
    band = l_shape(cx, cy, ALONGS)
    mask, core = cg.paper_band_mask((H, W), paper_win(cx, cy), LIM)
    assert np.array_equal(mask, band) and np.array_equal(core, erode(band, 6))
    assert not core[:, :6].any() and not core[:6, :].any()


def test_a_band_with_nothing_left_after_trimming_uses_the_untrimmed_band(onnx):
    # 量测点隔开（每个只占 5 行）：收 6 个像素以后一个像素不剩，就数没收过的带（量的时候也是这样）
    alongs = list(range(12, 440, 16))
    win = paper_win(1000, 800, left=samples(alongs), top=samples(alongs))
    band = l_shape(1000, 800, alongs)
    assert not erode(band, 6).any()
    lay, n = cg.paper_cells(picture(band), win, LIM, model_of(onnx["dark_layer"]))
    assert n == grid_count(band) > cg.PAPER_KEY_MIN_CELLS and lay == n


def test_points_that_are_not_counted_do_not_draw_the_band():
    # 不算数的、不够宽的（< ok_width）、一直没结束的（RUN_MAX）量测点都不画进带里，和 `_gap_mask` 一样
    odd = samples(range(12, 100, 4), width=200.0, valid=False) + samples(range(100, 200, 4), width=10.0) \
        + samples(range(200, 300, 4), width=float(cg.RUN_MAX)) + samples(range(300, 440, 4))
    mask, _ = cg.paper_band_mask((H, W), paper_win(1000, 800, left=odd, top=samples(ALONGS)), LIM)
    want = l_shape(1000, 800, [])
    half = STEP // 2
    for a in range(300, 440, 4):
        want[800 + a - half:800 + a + half + 1, 1000:1060] = 1
    for a in ALONGS:
        want[800:860, 1000 + a - half:1000 + a + half + 1] = 1
    assert np.array_equal(mask, want)


# ======== 带只画到 140 个像素（PAPER_KEY_RUN_MAX，和量门限的时候一样） ======== #


def test_key_band_cut_off_is_140():
    assert cg.PAPER_KEY_RUN_MAX == 140 and cg.RUN_MAX == 520


@pytest.mark.parametrize("width,drawn", [(139.0, True), (139.9, True), (140.0, False), (141.0, False), (300.0, False),
                                         (519.0, False), (60.0, True), (15.0, True)])
def test_key_band_only_takes_points_narrower_than_140(width, drawn):
    # 左边一串宽 width 的点、上边一串宽 60 的点：宽 140 到 520 的点不画进钥匙的带里（规则那边照旧算它们）
    win = paper_win(1000, 800, left=samples(ALONGS, width=width), top=samples(ALONGS))
    mask, _ = cg.paper_band_mask((H, W), win, LIM)
    left_part = mask[800 + 70:, :]
    assert bool(left_part.any()) == drawn
    if drawn:
        want = np.zeros((H, W), np.uint8)
        for a in ALONGS:
            want[800 + a - STEP // 2:800 + a + STEP // 2 + 1, 1000:1000 + int(width)] = 1
        assert np.array_equal(left_part, want[800 + 70:, :])


@pytest.mark.parametrize("width,drawn", [(139.0, True), (140.0, False), (300.0, False)])
def test_key_band_on_the_top_edge_too(width, drawn):
    # 上边那一串也一样：宽 140 以上不画
    win = paper_win(1000, 800, left=samples(ALONGS), top=samples(ALONGS, width=width))
    mask, _ = cg.paper_band_mask((H, W), win, LIM)
    top_part = mask[:, 1000 + 70:]
    assert bool(top_part.any()) == drawn


def test_the_rules_gap_mask_still_takes_points_up_to_run_max():
    # 规则用的 `_gap_mask` 不写上限时照旧到 RUN_MAX：宽 300 的点画进去
    lline, tline = straight(1000, 800)
    pts = [cg.Sample(float(a), 300.0, True, 0.0) for a in ALONGS]
    mask = cg._gap_mask((H, W), lline, tline, pts, [], SETUP, LIM)
    assert mask[900, 1000:1300].all() and not mask[900, 1300:].any() and not mask[900, :1000].any()
    cut = cg._gap_mask((H, W), lline, tline, pts, pts, SETUP, LIM, cg.PAPER_KEY_RUN_MAX)
    assert not cut.any()


def test_a_band_wider_than_140_everywhere_is_too_small_for_the_key(onnx):
    # 规则的带不是空的（宽 150 到 300），钥匙的带一格都没有：按“带太小”处理（0 格），不是“用不了”；模型不碰
    wide = paper_win(1000, 800, left=samples(ALONGS, width=150.0), top=samples(ALONGS, width=300.0))
    TOUCHED.clear()
    v = cg.paper_key(np.zeros((H, W), np.uint8), wide, SETUP, LIM, Untouchable())
    assert v.result == "unsure" and "带太小" in v.reason and "只数到 0 格" in v.reason and "用不了" not in v.reason, v.reason
    assert v.paper_p is None and TOUCHED == []


def test_a_few_points_under_140_are_still_too_small(onnx):
    # 只有一个点宽 60、别的都宽 200：钥匙只数到那一小条（不到 50 格），带太小
    left = samples(ALONGS[:1]) + samples(ALONGS[1:], width=200.0)
    win = paper_win(1000, 800, left=left, top=samples(ALONGS, width=200.0))
    band = l_shape(1000, 800, [])
    band[800 + 12 - STEP // 2:800 + 12 + STEP // 2 + 1, 1000:1060] = 1
    v = cg.paper_key(picture(band), win, SETUP, LIM, model_of(onnx["dark_layer"]))
    assert v.result == "unsure" and "带太小" in v.reason and f"只数到 {grid_count(band)} 格" in v.reason
    assert 0 < grid_count(band) < cg.PAPER_KEY_MIN_CELLS


def test_a_wide_pull_on_white_paper_is_ng_from_the_key(onnx):
    # 合成画面：两条边各露出 150 个像素宽的深灰。规则走白纸那条路判 success，钥匙的带里一格都没有：unsure（带太小）
    img = render(lifted(band_left=150, band_top=150))
    rules = cg.judge(img, SETUP, PAPER)
    assert rules.result == "success" and rules.paper > 0
    v = cg.paper_key(img, rules, SETUP, PAPER, model_of(onnx["layer"]))
    assert v.result == "unsure" and "带太小" in v.reason, v.reason
    # 露出 100 个像素宽的照样数得到格
    img = render(lifted(band_left=100, band_top=100))
    v = cg.paper_key(img, cg.judge(img, SETUP, PAPER), SETUP, PAPER, model_of(onnx["layer"]))
    assert v.result == "success" and v.paper_p == 1.0


@pytest.mark.parametrize("cx,cy,shape", [(1000, 800, (1400, 1600)), (8, 30, (1003, 1101)), (700, 600, (1003, 1101)),
                                          (1050, 960, (1003, 1101))])
def test_the_block_gives_the_same_cells_as_the_whole_picture(onnx, cx, cy, shape):
    # 真的那种结构（七层 3×3 卷积，参数随机）：送一块进去和整张照片一起算，带里的格一样（四周多留 24 个像素够了；
    # 带贴着照片的边、照片的宽和高不是 4 的整数倍时也一样）
    rng = np.random.default_rng(cx + cy)
    img = rng.integers(0, 256, shape).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    model = model_of(onnx["real"])
    win = paper_win(cx, cy)
    lay, n = cg.paper_cells(img, win, LIM, model)
    _, core = cg.paper_band_mask(shape, win, LIM)
    sc = model.scores(img)
    layer = sc[1] > np.delete(sc, 1, axis=0).max(axis=0)
    counted = core[::4, ::4] > 0
    assert counted.shape == layer.shape
    assert (lay, n) == (int((layer & counted).sum()), int(counted.sum()))
    assert 0 < lay < n


def test_ties_are_not_layer(onnx):
    # layer 和 dark 分数一样高：平手不算料层（argmax 会取下标小的 layer）
    core = erode(l_shape(1000, 800, ALONGS), 6)
    lay, n = cg.paper_cells(picture(core), paper_win(1000, 800), LIM, model_of(onnx["tie"]))
    assert lay == 0 and n > 0


# ======== 读数和门限（第 4、5 条） ======== #


@pytest.mark.parametrize("cells,result", [((40, 100), "success"), ((39, 100), "unsure"), ((0, 100), "unsure"),
                                          ((100, 100), "success"), ((20, 50), "success"), ((19, 50), "unsure")])
def test_threshold_is_inclusive_at_0_4(monkeypatch, cells, result):
    monkeypatch.setattr(cg, "paper_cells", lambda *a, **k: cells)
    win = paper_win(1000, 800)
    v = cg.paper_key(np.zeros((H, W), np.uint8), win, SETUP, LIM, object())
    assert v.result == result and v.paper_p == pytest.approx(cells[0] / cells[1])
    assert f"{cells[0]}/{cells[1]}" in v.reason and "0.4" in v.reason and KEY in v.reason
    # 别的每一项都不动
    assert asdict(replace(v, result=win.result, reason=win.reason, paper_p=None)) == asdict(win)


@pytest.mark.parametrize("cells,said,result", [((3999, 10000), "= 0.3999", "unsure"), ((4000, 10000), "= 0.4000", "success"),
                                               ((200, 300), "= 0.6667", "success")])
def test_the_reading_is_written_with_4_decimals(monkeypatch, cells, said, result):
    # 和记录里的 paper_p 一样写 4 位小数：0.3999 不能写成 0.400（看着像不低于门限，结论却是 NG）
    monkeypatch.setattr(cg, "paper_cells", lambda *a, **k: cells)
    v = cg.paper_key(np.zeros((H, W), np.uint8), paper_win(1000, 800), SETUP, LIM, object())
    assert v.result == result and said in v.reason, v.reason


@pytest.mark.parametrize("n", [0, 1, 49])
def test_fewer_than_50_cells_is_unsure_even_when_all_are_layer(monkeypatch, n):
    monkeypatch.setattr(cg, "paper_cells", lambda *a, **k: (n, n))
    v = cg.paper_key(np.zeros((H, W), np.uint8), paper_win(1000, 800), SETUP, LIM, object())
    assert v.result == "unsure" and "带太小" in v.reason and f"{n} 格" in v.reason and v.paper_p is None


def test_50_cells_are_enough(monkeypatch):
    monkeypatch.setattr(cg, "paper_cells", lambda *a, **k: (50, 50))
    assert cg.paper_key(np.zeros((H, W), np.uint8), paper_win(1000, 800), SETUP, LIM, object()).result == "success"


@pytest.mark.parametrize("level", [0.2, 0.9, 0.55])
def test_written_threshold_is_used(monkeypatch, level):
    monkeypatch.setattr(cg, "paper_cells", lambda *a, **k: (int(round(level * 100)) - 1, 100))
    v = cg.paper_key(np.zeros((H, W), np.uint8), paper_win(1000, 800), SETUP, replace(LIM, paper_model_min=level), object())
    assert v.result == "unsure"


# ======== 只管垫白纸那条路的 success ======== #


TOUCHED = []


class Untouchable:
    """一碰就出错的模型：证明不该问钥匙的时候连它的任何东西都没有读（出错会被钥匙接住，所以另外记下来）。"""

    def __getattribute__(self, name):
        TOUCHED.append(name)
        raise AssertionError(f"不该碰模型（{name}）")


@pytest.mark.parametrize("v", [
    cg.Verdict("fail", "贴着"), cg.Verdict("unsure", "看不清", paper=150.0),
    cg.Verdict("success", "细纹", paper=0.0), cg.Verdict("success", "一条边", one_edge=True),
    cg.Verdict("success", "NaN", paper=float("nan")), cg.Verdict("success", "负的", paper=-1.0),
    # 带着画带的数据、paper 却是 0 的（不该有，有了也不问）
    replace(paper_win(1000, 800), paper=0.0), replace(paper_win(1000, 800), result="unsure"),
])
def test_other_results_are_returned_untouched_without_reading_the_model(v):
    TOUCHED.clear()
    assert cg.paper_key(np.zeros((H, W), np.uint8), v, SETUP, LIM, Untouchable()) is v
    assert TOUCHED == []


def test_unusable_leaves_other_results_untouched():
    for v in (cg.Verdict("fail", "贴着"), cg.Verdict("success", "细纹")):
        assert cg.paper_unusable(v, "坏了") is v


# ======== 用不了的每一种：一律 unsure，原因里有话 ======== #


class Fake:
    def __init__(self, make):
        self.make = make

    def scores(self, grey):
        return self.make(grey)


def _cells(grey):
    return (5, -(-grey.shape[0] // 4), -(-grey.shape[1] // 4))


@pytest.mark.parametrize("make,word", [
    (lambda g: np.zeros((4,) + _cells(g)[1:], np.float32), "形状"),
    (lambda g: np.zeros((5, 3, 3), np.float32), "形状"),
    (lambda g: np.full(_cells(g), np.nan, np.float32), "不是数"),
    (lambda g: np.full(_cells(g), np.inf, np.float32), "不是数"),
    (lambda g: np.full(_cells(g), 3.4e38, np.float32), "不是数"),
    (lambda g: (_ for _ in ()).throw(cg.GapError("模型算不出来（假的）")), "算不出来"),
    (lambda g: (_ for _ in ()).throw(RuntimeError("别的错")), "RuntimeError"),
    (lambda g: (_ for _ in ()).throw(MemoryError()), "MemoryError"),
])
def test_every_broken_model_turns_the_success_into_unsure(make, word):
    v = cg.paper_key(np.zeros((H, W), np.uint8), paper_win(1000, 800), SETUP, LIM, Fake(make))
    assert v.result == "unsure" and KEY in v.reason and "用不了" in v.reason and word in v.reason, v.reason
    assert v.paper_p is None


@pytest.mark.parametrize("level", [0.0, 0.1, 0.19, 0.91, 1.0, float("nan"), float("inf"), True, "0.4", None])
def test_threshold_out_of_range_is_unusable(level):
    v = cg.paper_key(np.zeros((H, W), np.uint8), paper_win(1000, 800), SETUP, replace(LIM, paper_model_min=level), Untouchable())
    assert v.result == "unsure" and "paper_model_min" in v.reason and "用不了" in v.reason


def test_a_paper_success_without_band_data_is_unsure():
    # 有哪一处把 Verdict 重新造了一个、没带上量测点：不能当作“看过了”
    v = cg.paper_key(np.zeros((H, W), np.uint8), replace(paper_win(1000, 800), paper_band=None), SETUP, LIM, Fake(np.zeros))
    assert v.result == "unsure" and "量测点" in v.reason
    v = cg.paper_key(np.zeros((H, W), np.uint8), replace(paper_win(1000, 800), left=None), SETUP, LIM, Fake(np.zeros))
    assert v.result == "unsure"


def test_an_empty_band_is_unsure():
    v = cg.paper_key(np.zeros((H, W), np.uint8), paper_win(1000, 800, left=(), top=samples(ALONGS, width=5.0)), SETUP, LIM,
                     Fake(np.zeros))
    assert v.result == "unsure" and "带是空的" in v.reason


def test_step_other_than_the_setup_is_unsure(monkeypatch):
    monkeypatch.setattr(cg, "paper_cells", lambda *a, **k: (100, 100))
    v = cg.paper_key(np.zeros((H, W), np.uint8), paper_win(1000, 800, step=8), SETUP, LIM, object())
    assert v.result == "unsure" and "step" in v.reason


def test_a_picture_that_is_not_8_bit_is_unsure():
    v = cg.paper_key(np.zeros((H, W), np.float32), paper_win(1000, 800), SETUP, LIM, Fake(np.zeros))
    assert v.result == "unsure" and KEY in v.reason


# ======== 读模型文件 ======== #


def test_load_checks_the_sha256_before_opencv(onnx, tmp_path):
    data = onnx["layer"].read_bytes()
    assert isinstance(cg.load_paper_model(onnx["layer"], digest(data).upper()), cg.PaperModel)
    with pytest.raises(cg.GapError, match="sha256"):
        cg.load_paper_model(onnx["layer"], "0" * 64)
    with pytest.raises(cg.GapError, match="读不了"):
        cg.load_paper_model(tmp_path / "没有.onnx", "0" * 64)
    with pytest.raises(cg.GapError, match="读不了"):
        cg.load_paper_model(tmp_path, "0" * 64)
    bad = tmp_path / "坏的.onnx"
    bad.write_bytes(b"not a model at all")
    with pytest.raises(cg.GapError, match="不能用"):
        cg.load_paper_model(bad, digest(bad.read_bytes()))
    empty = tmp_path / "空的.onnx"
    empty.write_bytes(b"")
    with pytest.raises(cg.GapError, match="空的"):
        cg.load_paper_model(empty, digest(b""))


@pytest.mark.parametrize("name,word", [("four", "输出"), ("stride2", "输出"), ("nan", "不是数"), ("inf_pos", "太大"),
                                       ("inf_neg", "不是数")])
def test_load_rejects_models_of_the_wrong_kind(onnx, name, word):
    with pytest.raises(cg.GapError, match=word):
        model_of(onnx[name])


def test_film_model_still_accepts_what_it_accepted():
    # PaperModel 多查的“大得不像话”不改 FilmModel
    assert "PAPER_KEY_HUGE" not in cg.FilmModel.scores.__code__.co_names


# ======== 规则那一边：只有白纸那条路的 success 带着画带用的量测点 ======== #


@pytest.fixture(scope="module")
def lifted_img():
    return render(lifted())


def test_paper_success_carries_its_band(lifted_img):
    v = cg.judge(lifted_img, SETUP, PAPER)
    assert v.result == "success" and v.paper > 0 and v.paper_band is not None and v.paper_p is None
    left, top, step = v.paper_band
    assert step == SETUP.step and len(left) > 20 and len(top) > 20
    assert all(isinstance(t, tuple) and len(t) == 3 for t in left + top)
    # 带就在角上（紧挨着角、斜穿过另一条带的点宽 140 以上，不画，所以离角四五十个像素才开始）
    mask, core = cg.paper_band_mask(lifted_img.shape, v, PAPER)
    ys, xs = np.nonzero(core)
    assert np.hypot(xs - v.corner[0], ys - v.corner[1]).min() < 60 and core.sum() > 5000
    hash(v)  # Verdict 照旧可以当字典的键


def test_without_paper_level_nothing_carries_a_band(lifted_img):
    assert cg.judge(lifted_img, SETUP, OFF).paper_band is None


@pytest.mark.parametrize("kw", [dict(), dict(band_left=60, band_top=60, layer="mixed")])
def test_other_results_carry_no_band(kw):
    v = cg.judge(render(scene(**kw)), SETUP, PAPER)
    assert v.paper == 0 and v.paper_band is None


def test_paper_success_with_the_search_box_carries_its_band(lifted_img):
    v = cg.judge(lifted_img, SEARCH, PAPER)
    assert v.result == "success" and v.paper > 0 and v.paper_band is not None


def test_band_is_the_samples_decide_was_given(monkeypatch):
    # 带着 film.onnx 补量时，记的是补量过的那两串（`_decide` 拿到什么就记什么）
    win = cg.Verdict("success", "白纸", (1000.0, 800.0), 100.0, 100.0, *straight(1000, 800), paper=150.0)
    monkeypatch.setattr(cg, "_decide_both", lambda *a, **k: win)
    left = [cg.Sample(12.0, 33.0, True, 1.0), cg.Sample(16.0, 520.0, False, 0.0)]
    top = [cg.Sample(12.0, 44.5, True, 0.0)]
    v = cg._decide(None, win.left, win.top, left, top, replace(SETUP, step=3), PAPER)
    assert v.paper_band == (((12.0, 33.0, True), (16.0, 520.0, False)), ((12.0, 44.5, True),), 3)
    assert asdict(replace(v, paper_band=None)) == asdict(win)


def test_judge_at_with_the_film_model_records_the_model_samples(monkeypatch, lifted_img):
    marked = ([cg.Sample(12.0, 77.0, True, 0.0)], [cg.Sample(12.0, 88.0, True, 0.0)])

    def decide_both(g, left, top, left_s, top_s, setup, limits):
        if left_s is marked[0]:
            return cg.Verdict("success", "白纸（补量）", (1000.0, 800.0), 100.0, 100.0, left, top, paper=150.0)
        return cg.Verdict("unsure", "规则没量出来")

    monkeypatch.setattr(cg, "_decide_both", decide_both)
    monkeypatch.setattr(cg, "_model_samples", lambda *a, **k: (marked[0], marked[1], 1))
    v, stage = cg._judge_at(lifted_img, SETUP, PAPER, object())
    assert v.result == "success" and v.model_used and v.paper_band == (((12.0, 77.0, True),), ((12.0, 88.0, True),), SETUP.step)


# ======== 在合成画面上从头走一遍 ======== #


def test_key_on_a_lifted_picture(onnx, lifted_img):
    rules = cg.judge(lifted_img, SETUP, PAPER)
    # 料层灰度 35 低于 128 认成料层、白纸认成 paper：带里全是料层
    keep = cg.paper_key(lifted_img, rules, SETUP, PAPER, model_of(onnx["dark_layer"]))
    assert keep.result == "success" and keep.paper_p > 0.95 and KEY in keep.reason and rules.reason in keep.reason
    assert keep.corner == rules.corner and keep.paper == rules.paper
    stop = cg.paper_key(lifted_img, rules, SETUP, PAPER, model_of(onnx["paper"]))
    assert stop.result == "unsure" and stop.paper_p == 0.0 and "低于门限 0.4" in stop.reason
    assert cg.paper_key(lifted_img, rules, SETUP, PAPER, model_of(onnx["layer"])).paper_p == 1.0


def test_limits_from_dict_reads_paper_model_min():
    assert cg.Limits().paper_model_min == 0.4
    assert cg.limits_from_dict({}).paper_model_min == 0.4
    for ok in (0.2, 0.9, 0.55, 1 / 3):
        assert cg.limits_from_dict({"paper_model_min": ok}).paper_model_min == ok
    for bad in (0.19, 0.91, 0.0, 1.0, -0.4, float("nan"), True, "0.4"):
        with pytest.raises(cg.GapError, match="paper_model_min"):
            cg.limits_from_dict({"paper_model_min": bad})


def test_onsite_copy_is_the_same_file():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assert (root / "src" / "wr" / "cornergap.py").read_bytes() == (root / "scripts" / "onsite" / "cornergap.py").read_bytes()
    assert math.isclose(cg.PAPER_KEY_MIN_RANGE[0], 0.2) and math.isclose(cg.PAPER_KEY_MIN_RANGE[1], 0.9)
