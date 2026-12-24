"""Second key of thinfilm (a small network). Small synthetic pictures and fake networks only.

A success of the rules stays only if the network sees creases or uncovered layer in at least model_min of
the cells of the judged area; otherwise, or if the network cannot be used, the answer is unsure. The
network never turns unsure or fail into success.
"""

import hashlib
import math
from dataclasses import replace

import numpy as np
import pytest

import thin_nets
from thin_world import ThinScene, render
from wr import thinfilm as tf

# 200×200 的小图，范围 80×80（5×5 个 16 像素的格，judged_region 不收）
REGION = (40, 120, 40, 120)
SETUP = tf.ThinSetup(region=REGION)


def rules(result="success", reason="规则的原因", conf=0.4):
    return tf.ThinVerdict(result=result, reason=reason, glare_cells=120, glare_all=130, bare_cells=0, flat_frac=0.2,
                          cells=25, box=(40, 120, 40, 120), area_px=120 * 256, solid_px=0, confidence=conf)


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    """各种假网络的 ONNX 文件，{名字: 路径}。"""
    d = tmp_path_factory.mktemp("thin_nets")
    made = {
        "flat": thin_nets.const_net(0), "crease": thin_nets.const_net(1), "bare": thin_nets.const_net(2),
        "other": thin_nets.const_net(3), "bright": thin_nets.bright_net(128.0), "five": thin_nets.wrong_channels_net(),
        "stride2": thin_nets.wrong_stride_net(), "nan": thin_nets.nan_net(), "real": thin_nets.real_net(),
        "bright_crease": thin_nets.bright_net(128.0, bright=1, dark=3),
        "bright_other": thin_nets.bright_net(128.0, bright=3, dark=0),
        "inf_pos": thin_nets.inf_net(1.0), "inf_neg": thin_nets.inf_net(-1.0),
        "tie0123": thin_nets.tie_net(0, 1, 2, 3),
    }
    for a in range(4):
        for b in range(a + 1, 4):
            made[f"tie{a}{b}"] = thin_nets.tie_net(a, b)
    out = {}
    for name, net in made.items():
        thin_nets.export(net, d / f"{name}.onnx")
        out[name] = d / f"{name}.onnx"
    return out


def model(nets, name):
    return tf.ThinModel(nets[name].read_bytes())


def dark(h=200, w=200):
    return np.full((h, w), 60, np.uint8)


# ======== 读模型 ======== #


def test_model_reads_from_bytes_and_from_a_path_with_chinese(nets, tmp_path):
    p = tmp_path / "薄膜 模型" / "网络.onnx"
    p.parent.mkdir()
    p.write_bytes(nets["bare"].read_bytes())
    for m in (tf.ThinModel(p), tf.ThinModel(p.read_bytes())):
        assert m.classes(dark(64, 96)).shape == (16, 24)
        assert (m.classes(dark(64, 96)) == 2).all()


def test_real_architecture_gives_the_agreed_shape(nets):
    m = model(nets, "real")
    s = m.scores(dark(136, 200))
    assert s.shape == (4, 34, 50) and s.dtype == np.float32


@pytest.mark.parametrize("name", ["five", "stride2", "nan"])
def test_models_that_break_the_contract_are_refused(nets, name):
    with pytest.raises(tf.ThinError):
        model(nets, name)


@pytest.mark.parametrize("data", [b"", b"not an onnx file", b"\x08\x07" * 100])
def test_files_that_are_not_onnx_are_refused(data):
    with pytest.raises(tf.ThinError):
        tf.ThinModel(data)


def test_scores_refuses_blocks_that_are_not_whole_cells(nets):
    m = model(nets, "flat")
    for grey in (dark(66, 64), dark(64, 63), dark(8, 8), np.zeros((64, 64), np.float32), np.zeros((64, 64, 3), np.uint8)):
        with pytest.raises(tf.ThinError):
            m.scores(grey)


def test_load_model_checks_the_sha256(nets, tmp_path):
    data = nets["bare"].read_bytes()
    good = hashlib.sha256(data).hexdigest()
    assert (tf.load_model(nets["bare"], good).classes(dark(64, 64)) == 2).all()
    assert (tf.load_model(nets["bare"], good.upper()).classes(dark(64, 64)) == 2).all()
    with pytest.raises(tf.ThinError, match="sha256"):
        tf.load_model(nets["bare"], "0" * 64)
    with pytest.raises(tf.ThinError, match="sha256"):
        tf.load_model(nets["bare"], hashlib.sha256(nets["flat"].read_bytes()).hexdigest())
    with pytest.raises(tf.ThinError, match="读不了"):
        tf.load_model(tmp_path / "没有.onnx", good)
    with pytest.raises(tf.ThinError, match="读不了"):
        tf.load_model(tmp_path, good)


def test_load_model_does_not_open_the_file_with_opencv(nets, monkeypatch):
    # opencv 打不开带中文的 Windows 路径：只能把字节交给它
    import cv2

    seen = []
    real = cv2.dnn.readNetFromONNX

    def spy(arg, *a):
        seen.append(type(arg))
        return real(arg, *a)

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", spy)
    tf.load_model(nets["bare"], hashlib.sha256(nets["bare"].read_bytes()).hexdigest())
    assert seen and all(t is np.ndarray for t in seen)


# ======== 取哪一块、数哪些格 ======== #


@pytest.mark.parametrize("region,shape,block", [
    ((40, 120, 40, 120), (200, 200), (16, 144, 16, 144)),
    # 左上角取成 4 的整数倍（往外）；宽和高补成 4 的整数倍（往外）
    ((41, 123, 43, 121), (200, 200), (16, 148, 16, 148)),
    ((45, 123, 46, 121), (200, 200), (20, 148, 20, 148)),
    # 贴着照片的边：截到照片里，宽和高往里收成 4 的整数倍
    ((0, 80, 10, 90), (200, 203), (0, 104, 0, 116)),
    ((120, 203, 100, 200), (200, 203), (96, 200, 76, 200)),
    ((1232, 2032, 1040, 1840), (2048, 2448), (1208, 2056, 1016, 1864)),
])
def test_model_block(region, shape, block):
    got = tf.model_block(region, shape)
    assert got == block
    bx0, bx1, by0, by1 = got
    assert bx0 % 4 == 0 and by0 % 4 == 0 and (bx1 - bx0) % 4 == 0 and (by1 - by0) % 4 == 0
    assert 0 <= bx0 and bx1 <= shape[1] and 0 <= by0 and by1 <= shape[0]


def test_block_keeps_at_least_the_margin_inside_the_picture():
    rng = np.random.default_rng(5)
    for _ in range(500):
        h, w = int(rng.integers(100, 400)), int(rng.integers(100, 400))
        x0, y0 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        x1, y1 = int(rng.integers(x0 + 20, w + 1)), int(rng.integers(y0 + 20, h + 1))
        bx0, bx1, by0, by1 = tf.model_block((x0, x1, y0, y1), (h, w))
        assert bx0 <= x0 - 24 or bx0 == 0
        assert by0 <= y0 - 24 or by0 == 0
        assert bx1 >= x1 + 24 or bx1 > w - 4
        assert by1 >= y1 + 24 or by1 > h - 4
        assert bx1 - bx0 < x1 + 24 - bx0 + 4 and by1 - by0 < y1 + 24 - by0 + 4


def test_the_model_sees_exactly_the_block(nets):
    # 送进网络的是整图上 model_block 那一块（不是范围本身，也不是整张图）
    grey = (np.arange(200 * 200) % 251).astype(np.uint8).reshape(200, 200)
    seen = []

    class Spy:
        def scores(self, g):
            seen.append(g.copy())
            return np.zeros((4, g.shape[0] // 4, g.shape[1] // 4), np.float32)

    tf.model_cells(grey, (41, 123, 43, 121), Spy())
    bx0, bx1, by0, by1 = tf.model_block((41, 123, 43, 121), grey.shape)
    assert np.array_equal(seen[0], grey[by0:by1, bx0:bx1])


def test_cells_counted_are_those_whose_centre_is_inside_the_region(nets):
    m = model(nets, "bare")
    # 范围 [40, 120)：格的中心 40, 44, …, 116，各 20 个
    assert tf.model_cells(dark(), REGION, m) == (400, 400)
    # 不是 4 的整数倍：[41, 123) 里的中心 44 … 120（20 个），[43, 121) 里的 44 … 120（20 个）
    assert tf.model_cells(dark(), (41, 123, 43, 121), m) == (400, 400)
    assert tf.model_cells(dark(), (41, 124, 43, 121), m) == (400, 400)
    assert tf.model_cells(dark(), (41, 125, 43, 121), m) == (420, 420)
    assert tf.model_cells(dark(), (40, 121, 40, 120), m) == (420, 420)


def test_a_model_that_marks_only_cells_outside_the_region_gives_share_zero(nets):
    m = model(nets, "bright")
    g = np.full((200, 200), 250, np.uint8)
    g[REGION[2]:REGION[3], REGION[0]:REGION[1]] = 60
    assert tf.model_cells(g, REGION, m) == (0, 400)


@pytest.mark.parametrize("cols,rows,lift", [
    # 只有一列 / 一行像素是亮的：正好落在格的中心上才数到
    ((40, 41), None, 20), ((116, 117), None, 20), ((120, 121), None, 0), ((39, 40), None, 0), ((41, 44), None, 0),
    (None, (40, 41), 20), (None, (116, 117), 20), (None, (120, 121), 0), (None, (39, 40), 0),
])
def test_single_bright_lines_hit_exactly_the_cells_they_should(nets, cols, rows, lift):
    m = model(nets, "bright")
    g = dark()
    if cols:
        g[:, cols[0]:cols[1]] = 250
    if rows:
        g[rows[0]:rows[1], :] = 250
    assert tf.model_cells(g, REGION, m) == (lift, 400)


@pytest.mark.parametrize("name,lift", [("flat", 0), ("crease", 400), ("bare", 400), ("other", 0)])
def test_only_crease_and_bare_count_as_lift(nets, name, lift):
    assert tf.model_cells(dark(), REGION, model(nets, name)) == (lift, 400)


def test_region_touching_the_picture_border(nets):
    m = model(nets, "bare")
    for region in ((0, 80, 0, 80), (120, 200, 120, 200), (0, 200, 0, 200)):
        lift, n = tf.model_cells(dark(), region, m)
        assert lift == n == ((region[1] - region[0]) // 4) * ((region[3] - region[2]) // 4)
    # 宽不是 4 的整数倍的照片：最右边不到一格的零头没有格
    lift, n = tf.model_cells(dark(200, 203), (120, 203, 0, 80), m)
    assert lift == n == 20 * 20


def test_rows_and_columns_are_not_swapped(nets):
    # 范围不是正方形、亮的地方也不对称：行和列弄反了数出来就不一样
    g = np.full((300, 200), 60, np.uint8)
    g[:, 40:60] = 250  # x 40 到 56 的中心：5 列
    region = (40, 120, 40, 200)  # 20 列 × 40 行
    assert tf.model_cells(g, region, model(nets, "bright")) == (5 * 40, 20 * 40)
    g = np.full((300, 200), 60, np.uint8)
    g[40:60, :] = 250  # y 40 到 56 的中心：5 行
    assert tf.model_cells(g, region, model(nets, "bright")) == (5 * 20, 20 * 40)


def test_a_region_without_any_cell_centre_is_an_error_and_never_ok(nets):
    # [41, 43) 里没有 4 的整数倍的中心（块从 16 开始，中心 40、44）
    with pytest.raises(tf.ThinError, match="一格都没有"):
        tf.model_cells(dark(), (41, 43, 41, 43), model(nets, "bare"))
    # 这么小的范围收到整格以后是空的：也只能是拿不准
    v = tf.with_model(rules(), dark(), tf.ThinSetup(region=(41, 43, 41, 43)), tf.ThinLimits(), model(nets, "bare"))
    assert v.result == "unsure" and "用不了" in v.reason


def test_model_cells_refuses_regions_outside_the_picture(nets):
    m = model(nets, "bare")
    for region in ((-4, 80, 0, 80), (0, 204, 0, 80), (0, 80, 0, 201)):
        with pytest.raises(tf.ThinError):
            tf.model_cells(dark(), region, m)


def test_model_cells_takes_colour_pictures(nets):
    g = dark()
    g[:, 40:80] = 250
    colour = np.dstack([g, g, g])
    assert tf.model_cells(colour, REGION, model(nets, "bright")) == tf.model_cells(g, REGION, model(nets, "bright")) == (200, 400)


class Fake:
    """假的模型：每一格的四类分数都是 values（flat、crease、bare、other），或者 make(高/4, 宽/4) 给的整个分数数组。"""

    def __init__(self, values=None, make=None):
        self.values, self.make = values, make

    def scores(self, g):
        h, w = g.shape[0] // 4, g.shape[1] // 4
        if self.make is not None:
            return self.make(h, w)
        return np.broadcast_to(np.asarray(self.values, np.float32)[:, None, None], (4, h, w)).copy()


def test_a_wrong_score_array_from_the_model_is_an_error():
    bad = [
        lambda h, w: np.zeros((4, h - 1, w), np.float32),  # 格数不对
        lambda h, w: np.zeros((4, h, w + 1), np.float32),
        lambda h, w: np.zeros((5, h, w), np.float32),  # 类别数不对（白膜那种模型）
        lambda h, w: np.zeros((3, h, w), np.float32),
        lambda h, w: np.zeros((h, w), np.float32),  # 只给了类别图
        lambda h, w: np.zeros((1, 4, h, w), np.float32),  # 没去掉第一维
    ]
    for make in bad:
        with pytest.raises(tf.ThinError):
            tf.model_cells(dark(), REGION, Fake(make=make))
        v = tf.with_model(rules(), dark(), SETUP, tf.ThinLimits(), Fake(make=make))
        assert v.result == "unsure" and "用不了" in v.reason


# ======== 算出来的不是数、或者大得不像话（opencv 把 +无穷大截成 FLT_MAX） ======== #


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 3.4028235e38, -3.4028235e38, 1.0001e30, -1.0001e30])
def test_scores_that_are_not_numbers_or_huge_are_unusable(value):
    for cls in range(4):
        vals = [0.0, 0.0, 0.0, 0.0]
        vals[cls] = value
        with pytest.raises(tf.ThinError):
            tf.model_cells(dark(), REGION, Fake(vals))
        v = tf.with_model(rules(), dark(), SETUP, tf.ThinLimits(), Fake(vals))
        assert v.result == "unsure" and not v.model_used and v.model_share is None and "用不了" in v.reason
    # 只有一格大得不像话也一样
    def one(h, w):
        a = np.zeros((4, h, w), np.float32)
        a[1, h // 2, w // 2] = value
        return a

    assert tf.with_model(rules(), dark(), SETUP, tf.ThinLimits(), Fake(make=one)).result == "unsure"


@pytest.mark.parametrize("value", [9.99e29, -9.99e29, 1e29])
def test_large_but_not_huge_scores_are_still_numbers(value):
    # 门限是“绝对值超过 1e30”（float32 的 1e30 已经略大于 1e30，所以试 9.99e29）
    assert tf.model_cells(dark(), REGION, Fake([0.0, value, 0.0, 0.0]))[1] == 400


def _raw(nets, name):
    """不经过 ThinModel 读进来时的那一次试算，直接拿 opencv 读的网络做一个 ThinModel。"""
    import cv2

    m = tf.ThinModel.__new__(tf.ThinModel)
    m._net = cv2.dnn.readNetFromONNX(np.frombuffer(nets[name].read_bytes(), np.uint8))
    return m


@pytest.mark.parametrize("name", ["inf_pos", "inf_neg"])
def test_a_network_with_an_infinite_bias_is_unusable(nets, name):
    # +无穷大的偏置 opencv 算出来是 3.4e38（np.isfinite 过得了），-无穷大还是 -inf：两种都不能当成能用的模型
    with pytest.raises(tf.ThinError, match="不是数|太大"):
        tf.ThinModel(nets[name].read_bytes())
    with pytest.raises(tf.ThinError, match="不是数|太大"):
        _raw(nets, name).scores(dark(64, 64))
    v = tf.with_model(rules(), dark(), SETUP, tf.ThinLimits(), _raw(nets, name))
    assert v.result == "unsure" and not v.model_used and v.model_share is None and "用不了" in v.reason


def test_scores_refuse_huge_values_even_when_model_cells_is_not_asked():
    # ThinModel.scores 自己就拦：别的地方直接用 scores 也拿不到 3.4e38
    class Net:
        def __init__(self, value):
            self.value = value

        def setInput(self, blob):
            self.shape = blob.shape

        def forward(self):
            out = np.zeros((1, 4, self.shape[2] // 4, self.shape[3] // 4), np.float32)
            out[0, 2] = self.value
            return out

    for value, ok in ((3.4e38, False), (-3.4e38, False), (2e30, False), (9.99e29, True), (-9.99e29, True), (5.0, True)):
        m = tf.ThinModel.__new__(tf.ThinModel)
        m._net = Net(value)
        if ok:
            assert m.scores(dark(64, 64)).shape == (4, 16, 16)
        else:
            with pytest.raises(tf.ThinError, match="太大"):
                m.scores(dark(64, 64))


# ======== 平手不算起膜 ======== #

# 一格算“起膜的”：crease、bare 里大的那个，严格大于 flat、other 里大的那个。平手（包括四类一样高）都不算。
TIES = [
    ((5, 5, 0, 0), 0), ((5, 0, 5, 0), 0), ((0, 5, 0, 5), 0), ((0, 0, 5, 5), 0), ((5, 0, 0, 5), 0),
    ((5, 5, 5, 5), 0), ((0, 0, 0, 0), 0), ((-3, -3, -3, -3), 0), ((5, 5, 5, 0), 0), ((0, 5, 5, 5), 0),
    ((5, 5, 0, 5), 0), ((5, 0, 5, 5), 0),
    # 两类起膜的分数一样、比另两类都高：两种看法都是起膜的，算起膜
    ((0, 5, 5, 0), 400),
    # 严格赢
    ((0, 5.0001, 0, 5), 400), ((5, 0, 5.0001, 0), 400), ((0, 1, 0, 0), 400), ((0, 0, 1, 0), 400), ((0, 1, -1, 0), 400),
    ((-1, 0, -5, -1), 400), ((0, -5, 0.5, 0.25), 400),
    # 严格输
    ((5.0001, 5, 0, 0), 0), ((0, 0, 5, 5.0001), 0), ((1, 0, 0, 0), 0), ((0, 0, 0, 1), 0),
]


@pytest.mark.parametrize("values,lift", TIES)
def test_a_cell_counts_as_lift_only_when_crease_or_bare_strictly_wins(values, lift):
    assert tf.model_cells(dark(), REGION, Fake(values)) == (lift, 400)


def test_ties_never_keep_success():
    for values, lift in TIES:
        v = tf.with_model(rules(), dark(), SETUP, tf.ThinLimits(model_min=0.3), Fake(values))
        assert v.result == ("success" if lift else "unsure"), values
        assert v.model_used and v.model_share == lift / 400


@pytest.mark.parametrize("tied,lift", [("tie01", 0), ("tie02", 0), ("tie03", 0), ("tie13", 0), ("tie23", 0),
                                       ("tie0123", 0), ("tie12", 400)])
def test_tied_onnx_networks(nets, tied, lift):
    m = model(nets, tied)
    assert tf.model_cells(dark(), REGION, m) == (lift, 400)
    v = tf.with_model(rules(), dark(), SETUP, tf.ThinLimits(), m)
    assert v.result == ("success" if lift else "unsure") and v.model_share == lift / 400


def test_mixed_cells_count_one_by_one():
    # 一半的格 crease 严格赢，另一半 crease 和 other 平手：只数前一半
    def make(h, w):
        a = np.zeros((4, h, w), np.float32)
        a[1] = 5.0
        a[3, :, : w // 2] = 5.0
        return a

    g = dark()
    bx0, bx1, by0, by1 = tf.model_block(REGION, g.shape)
    lift, n = tf.model_cells(g, REGION, Fake(make=make))
    cx = bx0 + 4 * np.arange((bx1 - bx0) // 4)
    inside = (cx >= REGION[0]) & (cx < REGION[1])
    tied_cols = int((inside & (np.arange(len(cx)) < len(cx) // 2)).sum())
    assert n == 400 and lift == 400 - 20 * tied_cols and 0 < lift < 400


# ======== 第二把钥匙 ======== #


def half(level=250):
    """左半边（x 40 到 80，10 列格）亮：占比正好 0.5。"""
    g = dark()
    g[:, 40:80] = level
    return g


def test_share_at_or_above_model_min_keeps_success(nets):
    m = model(nets, "bright")
    for lim in (tf.ThinLimits(model_min=0.5), tf.ThinLimits(model_min=0.3)):
        v = tf.with_model(rules(), half(), SETUP, lim, m)
        assert v.result == "success" and v.model_used and v.model_share == 0.5
        assert v.reason.startswith("规则的原因") and "200/400" in v.reason and "0.500" in v.reason
        assert v.confidence == 0.4 and v.glare_cells == 120 and v.box == (40, 120, 40, 120)


def test_share_below_model_min_is_unsure_with_share_and_threshold_in_the_reason(nets):
    m = model(nets, "bright")
    v = tf.with_model(rules(), half(), SETUP, tf.ThinLimits(model_min=0.501), m)
    assert v.result == "unsure" and v.model_used and v.model_share == 0.5 and v.confidence == 0.0
    assert "200/400" in v.reason and "0.500" in v.reason and "0.501" in v.reason and "规则的原因" in v.reason
    v = tf.with_model(rules(), half(), SETUP, tf.ThinLimits(), m)
    assert v.result == "unsure" and "0.55" in v.reason


def test_share_exactly_at_the_default_threshold_is_success(nets):
    g = dark()
    g[:, 40:84] = 250
    v = tf.with_model(rules(), g, SETUP, tf.ThinLimits(), model(nets, "bright"))
    assert (v.result, v.model_share) == ("success", 0.55)
    g[:, 80:84] = 60
    assert tf.with_model(rules(), g, SETUP, tf.ThinLimits(), model(nets, "bright")).result == "unsure"


@pytest.mark.parametrize("result", ["unsure", "fail"])
def test_the_model_never_touches_unsure_or_fail(nets, result):
    class Boom:
        def scores(self, g):
            raise AssertionError("不该算模型")

        def classes(self, g):
            raise AssertionError("不该算模型")

    for m in (Boom(), model(nets, "bare")):
        r = rules(result)
        v = tf.with_model(r, half(), SETUP, tf.ThinLimits(), m)
        assert v == r and not v.model_used and v.model_share is None
    assert tf.model_unusable(rules(result), "坏了") == rules(result)


def test_crease_counts_like_bare_and_other_like_flat(nets):
    assert tf.with_model(rules(), half(), SETUP, tf.ThinLimits(model_min=0.5), model(nets, "bright_crease")).result == "success"
    # 亮的是 other、暗的是 flat：一格起膜的都没有
    v = tf.with_model(rules(), half(), SETUP, tf.ThinLimits(model_min=0.3), model(nets, "bright_other"))
    assert (v.result, v.model_share) == ("unsure", 0.0)


def test_any_error_while_computing_is_unsure_never_success():
    class Boom:
        def scores(self, g):
            raise RuntimeError("算不出来")

    class Nan:
        def scores(self, g):
            raise tf.ThinError("模型算出来的不是数")

    class OnlyClasses:
        # 只有类别图、没有分数的东西：判不了平手，不能用
        def classes(self, g):
            return np.full((g.shape[0] // 4, g.shape[1] // 4), 2, np.uint8)

    for m in (Boom(), Nan(), OnlyClasses(), None, object()):
        v = tf.with_model(rules(), half(), SETUP, tf.ThinLimits(), m)
        assert v.result == "unsure" and not v.model_used and v.model_share is None
        assert "用不了" in v.reason and "规则的原因" in v.reason


def test_model_unusable_turns_success_into_unsure():
    v = tf.model_unusable(rules(), "模型文件 x 读不了")
    assert v.result == "unsure" and v.confidence == 0.0 and not v.model_used and v.model_share is None
    assert "模型文件 x 读不了" in v.reason and "用不了" in v.reason and "规则的原因" in v.reason
    # 原因里的换行换掉：一条原因不能断成几行
    assert "\n" not in tf.model_unusable(rules(), "第一行\n第二行").reason


def test_judged_region_is_trimmed_to_whole_cells():
    assert tf.judged_region((40, 120, 40, 120)) == (40, 120, 40, 120)
    assert tf.judged_region((41, 140, 43, 100)) == (41, 137, 43, 91)


def test_with_model_uses_the_judged_region(nets):
    # 范围 [40, 135)：判断的是 [40, 120)（收到整格），x 120 到 135 亮也不算
    g = dark()
    g[:, 120:] = 250
    v = tf.with_model(rules(), g, tf.ThinSetup(region=(40, 135, 40, 120)), tf.ThinLimits(model_min=0.3), model(nets, "bright"))
    assert v.model_share == 0.0 and v.result == "unsure"


def test_judge_thin_keyed_on_a_rendered_scene(nets):
    scene = render(ThinScene(seed=40, glare=((1400, 1800, 1200, 1600),)))
    flat = render(ThinScene(seed=41))
    setup = tf.ThinSetup(region=(1232, 2032, 1040, 1840))
    r, share, final = tf.judge_thin_keyed(scene, setup, tf.ThinLimits(), model(nets, "bare"))
    assert (r.result, share, final.result) == ("success", 1.0, "success") and final.model_used
    assert r == tf.judge_thin(scene, setup)
    r, share, final = tf.judge_thin_keyed(scene, setup, tf.ThinLimits(), model(nets, "flat"))
    assert (r.result, share, final.result) == ("success", 0.0, "unsure")
    r, share, final = tf.judge_thin_keyed(flat, setup, tf.ThinLimits(), model(nets, "bare"))
    assert (r.result, share, final.result) == ("fail", None, "fail") and final == r


def test_without_a_model_the_verdict_fields_are_unchanged():
    v = rules()
    assert v.model_used is False and v.model_share is None


# ======== 门限 ======== #


@pytest.mark.parametrize("v", [0.3, 0.55, 0.95, 0.5])
def test_model_min_within_bounds(v):
    assert tf.limits_from_dict({"model_min": v}).model_min == v


@pytest.mark.parametrize("v", [0.299, 0.951, 0, 1, -1, True, "0.5", None, math.nan, math.inf])
def test_model_min_outside_bounds_is_refused(v):
    with pytest.raises(tf.ThinError):
        tf.limits_from_dict({"model_min": v})


@pytest.mark.parametrize("v", [0.0, -1.0, 0.29, 0.2999, 0.96, 0.9501, 1.0, math.nan, math.inf, -math.inf, None, "0.5", True, [0.5]])
def test_with_model_refuses_a_model_min_outside_its_bounds(nets, v):
    # ThinLimits 是程序里直接写的（不经过 limits_from_dict）时，with_model 自己也要核对：写错了不给 OK
    lim = replace(tf.ThinLimits(), model_min=v)
    for name in ("bare", "flat", "bright"):
        out = tf.with_model(rules(), half(), SETUP, lim, model(nets, name))
        assert out.result == "unsure" and not out.model_used and out.model_share is None and out.confidence == 0.0
        assert "用不了" in out.reason and "model_min" in out.reason and "0.3 到 0.95" in out.reason
    # 规则不是 success 时照样原样返回
    assert tf.with_model(rules("fail"), half(), SETUP, lim, model(nets, "bare")) == rules("fail")
    scene = render(ThinScene(seed=40, glare=((1400, 1800, 1200, 1600),)))
    r, share, final = tf.judge_thin_keyed(scene, tf.ThinSetup(region=(1232, 2032, 1040, 1840)), lim, model(nets, "bare"))
    assert (r.result, share, final.result) == ("success", None, "unsure") and "model_min" in final.reason


@pytest.mark.parametrize("v,want", [(0.3, "success"), (0.95, "unsure"), (0.5, "success"), (0.501, "unsure"),
                                    (np.float64(0.5), "success"), (np.float32(0.5), "success")])
def test_with_model_accepts_model_min_at_and_inside_its_bounds(nets, v, want):
    out = tf.with_model(rules(), half(), SETUP, replace(tf.ThinLimits(), model_min=v), model(nets, "bright"))
    assert (out.result, out.model_used, out.model_share) == (want, True, 0.5)
    full = tf.with_model(rules(), dark(), SETUP, replace(tf.ThinLimits(), model_min=v), model(nets, "bare"))
    assert (full.result, full.model_share) == ("success", 1.0)


def test_default_model_min():
    assert tf.ThinLimits().model_min == 0.55
    assert replace(tf.ThinLimits(), model_min=0.6).model_min == 0.6


def test_rules_do_not_depend_on_model_min():
    scene = render(ThinScene(seed=40, glare=((1400, 1800, 1200, 1600),)))
    setup = tf.ThinSetup(region=(1232, 2032, 1040, 1840))
    assert tf.judge_thin(scene, setup, tf.ThinLimits(model_min=0.3)) == tf.judge_thin(scene, setup, tf.ThinLimits(model_min=0.95))
