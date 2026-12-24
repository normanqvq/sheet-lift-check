"""lift_check.py with the second key of the white-paper path (corner.paper_model).

Synthetic pictures (corner_world.py) and fake small networks (paper_nets.py) only. The key can only veto:
every OK with the key is also an OK without it, and an unusable key turns the white-paper OKs into NG.
That is the opposite direction to film.onnx.
"""

import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ONSITE = ROOT / "scripts" / "onsite"
sys.path.insert(0, str(ONSITE))
sys.path.insert(0, str(ROOT / "tests"))
import cornergap  # noqa: E402
import lift_check  # noqa: E402
import paper_nets  # noqa: E402
from corner_world import Scene, render  # noqa: E402
from test_cornergap_paper import WHITE, blend, inside, pasted, scene  # noqa: E402
from test_lift_check import run, write  # noqa: E402

DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
EXAMPLE = ONSITE / "corner_dark_example.json"
KEY = "第二把钥匙"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hard_dark(where, width):
    """白纸上膜贴着的画面，`where` 那里换成一片硬边的深灰（35）：料片外面紧挨着两条边的一条带（out），或者膜上从两条边起的一块（on）。"""
    s = scene(paper_left=WHITE, paper_top=WHITE)
    dl, dt = inside(s)
    if where == "out":
        m = ((dl >= -width) & (dt >= -width)) & ((dl < 0) | (dt < 0)) & (dl < 700) & (dt < 700)
    else:
        m = ((dl >= 0) & (dt >= 0)) & ((dl < width) | (dt < width)) & (dl < 300) & (dt < 300)
    return blend(render(s), np.full((2048, 2448), 35.0, np.float32), m, 0)


def pad_strip(width):
    """纸在料片旁边，两条边外面都露出一条 width 宽的灰块（50，有颗粒）。"""
    return pasted(50.0, lambda dl, dt: ((dl >= -width) & (dt >= -width)) & ((dl < 0) | (dt < 0)), 6)


# 画面（文件名 -> 画法）。合成画面，示例配置的门限（paper_width 45）
PICTURES = {
    "白纸.png": lambda: render(Scene(band_left=60, band_top=60, layer="grey", paper_left=230.0, paper_top=230.0, **DARK)),
    "白纸拖影.png": lambda: render(Scene(band_left=60, band_top=60, layer="grey", paper_left=230.0, paper_top=230.0, smear_y=7, **DARK)),
    "白纸没起.png": lambda: render(Scene(paper_left=230.0, paper_top=230.0, line_px=6, **DARK)),
    "细纹.png": lambda: render(Scene(band_left=60, band_top=60, layer="mixed", **DARK)),
    "没起.png": lambda: render(Scene(**DARK)),
    "一点.png": lambda: render(Scene(band_left=27, band_top=27, layer="mixed", **DARK)),
    # 已知错放的几种（白纸上硬边的暗带、膜上硬边的暗块、纸在料片旁边露出灰块，都是 50 宽）：规则走白纸那条路判 OK
    "硬边带.png": lambda: hard_dark("out", 50),
    "硬边块.png": lambda: hard_dark("on", 50),
    "灰块.png": lambda: pad_strip(50),
}


@pytest.fixture(scope="module")
def pictures(tmp_path_factory):
    d = tmp_path_factory.mktemp("pics")
    for name, make in PICTURES.items():
        write(d / name, make())
    return d


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    d = tmp_path_factory.mktemp("nets")
    made = {"band": paper_nets.band_layer_net(), "layer": paper_nets.const_net(paper_nets.LAYER),
            "paper": paper_nets.const_net(paper_nets.PAPER), "dark": paper_nets.const_net(paper_nets.DARK),
            "dark_layer": paper_nets.dark_layer_net(128.0), "four": paper_nets.wrong_channels_net(),
            "stride2": paper_nets.wrong_stride_net(), "nan": paper_nets.nan_net(), "inf": paper_nets.inf_net(1.0),
            "tie": paper_nets.tie_net(paper_nets.LAYER, paper_nets.PAPER),
            # 自检用：只把 27 到 33 认成料层（离自检的灰度 20、40 都远，加了噪声也碰不到）——能过自检的网络
            "narrow": paper_nets.band_layer_net(26.0, 34.0),
            # 只把中间的灰（101 到 159）认成料层：只有全黑、全白两块时能骗过自检
            "mid": paper_nets.band_layer_net(100.0, 160.0),
            # 只把 21 到 23 认成料层：平块都不是，灰度 20 加了噪声的那一块三成左右是
            "near20": paper_nets.band_layer_net(20.5, 23.5)}
    return {k: paper_nets.export(v, d / f"{k}.onnx") for k, v in made.items()}


def _example(one_place=True):
    cfg = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    if one_place:
        # 只判配置里写的那一个位置（快）；写了 search_box 的在后面单独试
        del cfg["corner"]["setup"]["search_box"], cfg["corner"]["setup"]["search_all"]
    return cfg


@pytest.fixture
def station(tmp_path, pictures, nets):
    """工位文件夹（路径里有中文和空格）：画面、模型文件 <名字>.onnx、不带钥匙的配置 R.json（一个位置）和 S.json（示例，带 search_box）。"""
    d = tmp_path / "工位 白纸"
    d.mkdir()
    for p in pictures.iterdir():
        shutil.copy(p, d / p.name)
    for k, data in nets.items():
        (d / f"{k}.onnx").write_bytes(data)
    (d / "R.json").write_text(json.dumps(_example()), encoding="utf-8")
    (d / "S.json").write_text(json.dumps(_example(False)), encoding="utf-8")
    return d


def config(station, net=None, model=None, name="K.json", one_place=True, limits=None):
    """带钥匙的配置。net 是 nets 里的名字（file 和 sha256 照它写）；model 直接给就照写。"""
    if net is not None:
        model = {"file": f"{net}.onnx", "sha256": digest((station / f"{net}.onnx").read_bytes())}
    cfg = _example(one_place)
    if model is not None:
        cfg["corner"]["paper_model"] = model
    cfg["corner"]["limits"].update(limits or {})
    (station / name).write_text(json.dumps(cfg), encoding="utf-8")
    return station / name


def judge(station, picture, cfg):
    return lift_check.check(station / "没有吸前图.png", station / picture, cfg)


@pytest.fixture
def fake_reading(monkeypatch):
    """钥匙的读数换成 (k, n)；记下每次问钥匙的是哪个结论。"""
    asked = []

    def set_to(k, n=100):
        def cells(img, verdict, limits, model):
            asked.append(verdict)
            return k, n
        monkeypatch.setattr(cornergap, "paper_cells", cells)
        return asked

    return set_to


# ======== 不写钥匙：和以前一样 ======== #


def test_rules_alone_on_the_pictures(station):
    # 先确认合成画面走的是想要的路：白纸那条路放行的 OK 有 5 张（其中 3 张是已知的错放），别的路的 OK 2 张，其余 NG
    got = {}
    for name in PICTURES:
        _, d = judge(station, name, station / "R.json")
        got[name] = d["decision"], "料片外面是白纸" in d["reason"], d["paper_p"]
    assert got == {"白纸.png": ("success", True, ""), "白纸拖影.png": ("success", True, ""), "白纸没起.png": ("fail", False, ""),
                   "细纹.png": ("success", False, ""), "没起.png": ("fail", False, ""), "一点.png": ("success", False, ""),
                   "硬边带.png": ("success", True, ""), "硬边块.png": ("success", True, ""), "灰块.png": ("success", True, "")}


# ======== 只会少不会多 ======== #


@pytest.mark.parametrize("k", [0, 39, 40, 100])
def test_with_the_key_ok_only_ever_becomes_ng(station, fake_reading, k):
    # 假钥匙读 0、0.39、0.4、1：带钥匙的结论要么和不带时一样，要么是“不带时白纸那条路的 success、带了变 unsure”，没有第三种
    asked = fake_reading(k)
    cfg = config(station, net="layer")
    for name in PICTURES:
        r0, d0 = judge(station, name, station / "R.json")
        r1, d1 = judge(station, name, cfg)
        paper_route = d0["decision"] == "success" and "料片外面是白纸" in d0["reason"]
        if paper_route and k < 40:
            assert (r1, d1["decision"]) == ("NG", "unsure") and KEY in d1["reason"] and d1["paper_p"] == round(k / 100, 4), name
        else:
            assert (r1, d1["decision"]) == (r0, d0["decision"]), name
            same = {f: d1[f] for f in lift_check.LOG_FIELDS if f not in ("time", "elapsed_ms", "config", "reason", "paper_p")}
            assert same == {f: d0[f] for f in same}, name
            if paper_route:
                assert d1["reason"].startswith(d0["reason"]) and KEY in d1["reason"] and d1["paper_p"] == round(k / 100, 4)
            else:
                assert d1["reason"] == d0["reason"] and d1["paper_p"] == "", name
    # 只在白纸那条路的 success 上问了钥匙（5 张）
    assert len(asked) == 5 and all(v.result == "success" and v.paper > 0 for v in asked)


@pytest.mark.parametrize("k", [0, 39, 40, 100])
def test_with_the_search_box_ok_only_ever_becomes_ng(station, fake_reading, k):
    # 写了 search_box：硬边带那张有位置看到真的角（fail），本来就是 NG，钥匙不用问
    asked = fake_reading(k)
    cfg = config(station, net="layer", one_place=False)
    routes = 0
    for name in ("白纸.png", "白纸拖影.png", "硬边带.png", "硬边块.png", "白纸没起.png", "细纹.png"):
        r0, d0 = judge(station, name, station / "S.json")
        r1, d1 = judge(station, name, cfg)
        paper_route = d0["decision"] == "success" and "料片外面是白纸" in d0["reason"]
        routes += paper_route
        if paper_route and k < 40:
            assert (r1, d1["decision"]) == ("NG", "unsure"), name
        else:
            assert (r1, d1["decision"]) == (r0, d0["decision"]) and d1["corner_x"] == d0["corner_x"], name
    assert len(asked) == routes >= 3


def test_with_a_real_onnx_key_on_the_pictures(station):
    # 真的走一遍 opencv：料层（深灰 35）认成料层的网络留下白纸那条路的 OK，认成白纸的网络把它们全挡掉；别的结论不变
    keep, stop = config(station, net="band", name="keep.json"), config(station, net="paper", name="stop.json")
    for name in PICTURES:
        r0, d0 = judge(station, name, station / "R.json")
        rk, dk = judge(station, name, keep)
        rs, ds = judge(station, name, stop)
        if d0["decision"] == "success" and "料片外面是白纸" in d0["reason"]:
            assert rk == "OK" and dk["paper_p"] > 0.9, (name, dk["reason"])
            assert (rs, ds["decision"], ds["paper_p"]) == ("NG", "unsure", 0.0) and "低于门限 0.4" in ds["reason"], name
        else:
            assert (rk, dk["decision"], rs, ds["decision"]) == (r0, d0["decision"], r0, d0["decision"]), name
            assert dk["paper_p"] == ds["paper_p"] == "", name


def test_ties_between_layer_and_paper_do_not_count(station):
    r, d = judge(station, "白纸.png", config(station, net="tie"))
    assert (r, d["decision"], d["paper_p"]) == ("NG", "unsure", 0.0)


# ======== 只在白纸那条路的 success 上读模型文件 ======== #


def test_the_model_file_is_not_read_for_other_results(station, monkeypatch):
    # 配置里写的钥匙文件不存在：不该问钥匙的图结论和不写钥匙时一字不差（连文件都没有去读），白纸那条路的 OK 变成 NG
    touched = []
    real_load = cornergap.load_paper_model
    monkeypatch.setattr(cornergap, "load_paper_model", lambda *a, **k: touched.append(a) or real_load(*a, **k))
    cfg = config(station, model={"file": "不存在.onnx", "sha256": "0" * 64})
    for name in PICTURES:
        touched.clear()
        r0, d0 = judge(station, name, station / "R.json")
        r1, d1 = judge(station, name, cfg)
        if d0["decision"] == "success" and "料片外面是白纸" in d0["reason"]:
            assert (r1, d1["decision"]) == ("NG", "unsure") and "用不了" in d1["reason"] and "读不了" in d1["reason"], name
            assert len(touched) == 1
        else:
            assert touched == [] and (r1, d1["decision"], d1["reason"]) == (r0, d0["decision"], d0["reason"]), name


def test_the_key_is_asked_after_everything_else(station, monkeypatch):
    # 钥匙看的是最后的结论：在它之前的每一步（规则、film.onnx、另找、和吸前图对）都已经走完
    order = []
    for name in ("judge_places", "paper_key"):
        real = getattr(cornergap, name)
        monkeypatch.setattr(cornergap, name, (lambda n, f: lambda *a, **k: order.append(n) or f(*a, **k))(name, real))
    judge(station, "白纸.png", config(station, net="band"))
    assert order == ["judge_places", "paper_key"]


# ======== 用不了的每一种：白纸那条路的 OK 变成 NG（拿不准），原因里写明 ======== #


def _damage(station, how):
    good = station / "band.onnx"
    if how == "missing":
        return {"file": "没有这个.onnx", "sha256": digest(good.read_bytes())}
    if how == "sha":
        return {"file": "band.onnx", "sha256": digest(b"another model")}
    if how == "garbage":
        (station / "坏的.onnx").write_bytes(b"\x08\x01garbage that is not a model")
        return {"file": "坏的.onnx", "sha256": digest((station / "坏的.onnx").read_bytes())}
    if how == "folder":
        (station / "文件夹.onnx").mkdir()
        return {"file": "文件夹.onnx", "sha256": "0" * 64}
    return {"file": f"{how}.onnx", "sha256": digest((station / f"{how}.onnx").read_bytes())}


@pytest.mark.parametrize("how,word", [("missing", "读不了"), ("sha", "sha256"), ("garbage", "不能用"), ("folder", "读不了"),
                                      ("four", "输出"), ("stride2", "输出"), ("nan", "不是数"), ("inf", "太大")])
def test_every_unusable_model_turns_the_paper_ok_into_ng(station, how, word):
    cfg = config(station, model=_damage(station, how))
    r, d = judge(station, "白纸.png", cfg)
    assert (r, d["decision"]) == ("NG", "unsure") and KEY in d["reason"] and "用不了" in d["reason"] and word in d["reason"], d["reason"]
    assert d["paper_p"] == "" and "料片外面是白纸" in d["reason"]
    # 别的 OK 不受影响
    assert judge(station, "细纹.png", cfg)[0] == "OK"


@pytest.mark.parametrize("error", [RuntimeError("boom"), cornergap.GapError("算不出来（假的）"), MemoryError()])
def test_an_error_while_computing_is_unusable(station, monkeypatch, error):
    def broken(*a, **k):
        raise error
    monkeypatch.setattr(cornergap, "paper_cells", broken)
    r, d = judge(station, "白纸.png", config(station, net="band"))
    assert (r, d["decision"]) == ("NG", "unsure") and "用不了" in d["reason"] and d["paper_p"] == ""


def test_an_error_while_loading_is_unusable(station, monkeypatch):
    monkeypatch.setattr(cornergap, "load_paper_model", lambda *a, **k: 1 / 0)
    r, d = judge(station, "白纸.png", config(station, net="band"))
    assert (r, d["decision"]) == ("NG", "unsure") and "ZeroDivisionError" in d["reason"]


def test_fewer_than_50_cells_is_ng(station, fake_reading):
    fake_reading(49, 49)
    r, d = judge(station, "白纸.png", config(station, net="band"))
    assert (r, d["decision"], d["paper_p"]) == ("NG", "unsure", "") and "带太小" in d["reason"]


def test_the_key_has_its_own_time_limit(station, monkeypatch):
    real = cornergap.load_paper_model

    def slow(*a, **k):
        time.sleep(0.6)
        return real(*a, **k)

    monkeypatch.setattr(cornergap, "load_paper_model", slow)
    monkeypatch.setattr(lift_check, "PAPER_KEY_LIMIT_S", 0.2)
    t0 = time.perf_counter()
    r, d = judge(station, "白纸.png", config(station, net="band"))
    assert (r, d["decision"]) == ("NG", "unsure") and "0.2 秒内没有算完" in d["reason"] and d["paper_p"] == ""
    assert time.perf_counter() - t0 < 5


@pytest.mark.parametrize("error", [SystemExit(3), GeneratorExit()])
def test_a_key_thread_that_dies_is_an_error_not_a_timeout(station, monkeypatch, error):
    # 算钥匙的线程没给结果就停了（不是 Exception 的那几种）：照样 NG，原因说是出错停下的，不说没有算完
    def dies(*a, **k):
        raise error
    monkeypatch.setattr(cornergap, "paper_key", dies)
    t0 = time.perf_counter()
    r, d = judge(station, "白纸.png", config(station, net="band"))
    assert (r, d["decision"], d["paper_p"]) == ("NG", "unsure", "")
    assert "用不了" in d["reason"] and "没有算完" not in d["reason"] and "出错停下" in d["reason"], d["reason"]
    assert type(error).__name__ in d["reason"]
    assert time.perf_counter() - t0 < 5


def test_the_key_slice_is_an_eighth_of_timeout_s(station, monkeypatch):
    real = cornergap.load_paper_model

    def slow(*a, **k):
        time.sleep(0.4)
        return real(*a, **k)

    monkeypatch.setattr(cornergap, "load_paper_model", slow)
    cfg = config(station, net="band")
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data["timeout_s"] = 2.0
    cfg.write_text(json.dumps(data), encoding="utf-8")
    r, d = judge(station, "白纸.png", cfg)
    assert (r, d["decision"]) == ("NG", "unsure") and "0.25 秒内没有算完" in d["reason"]
    # 另找 1/4、film.onnx 1/2、钥匙 1/8：加起来不到 timeout_s，剩下的留给规则
    assert 1 / 4 + 1 / 2 + 1 / lift_check.PAPER_KEY_SHARE < 1 and lift_check.PAPER_KEY_LIMIT_S <= 3


# ======== 配置 ======== #


def test_config_returns_the_key_entry(station):
    cfg = config(station, net="band", limits={"paper_model_min": 0.55})
    setup, limits, size, timeout, model, key = lift_check.load_corner_config(cfg)
    assert key == (station / "band.onnx", digest((station / "band.onnx").read_bytes())) and model is None
    assert limits.paper_model_min == 0.55
    assert lift_check.load_corner_config(station / "R.json")[5] is None


@pytest.mark.parametrize("model,limits,word", [
    (None, {"paper_model_min": 0.4}, "paper_model_min"),                    # 写了门限却没写钥匙
    ("band", {"paper_level": None}, "paper_level"),                         # 写了钥匙，白纸那条路没开
    ({"file": "band.onnx"}, {}, "paper_model"),                             # 缺 sha256
    ({"file": "band.onnx", "sha256": "abc"}, {}, "paper_model.sha256"),     # sha256 不对
    ({"file": "band.onnx", "sha256": "0" * 64, "x": 1}, {}, "paper_model"), # 多一项
    ({"file": "", "sha256": "0" * 64}, {}, "paper_model.file"),
    ("band.onnx", {}, "paper_model"),                                       # 不是 {...}
    ("band", {"paper_model_min": 0.1}, "paper_model_min"),                  # 门限不在 0.2 到 0.9
    ("band", {"paper_model_min": 0.95}, "paper_model_min"),
    ("band", {"paper_model_min": "0.4"}, "paper_model_min"),
])
def test_config_errors(station, model, limits, word):
    cfg = _example()
    if model == "band":
        cfg["corner"]["paper_model"] = {"file": "band.onnx", "sha256": digest((station / "band.onnx").read_bytes())}
    elif model is not None:
        cfg["corner"]["paper_model"] = model
    for k, v in limits.items():
        if v is None:
            cfg["corner"]["limits"].pop(k)
            cfg["corner"]["limits"].pop("paper_smear", None)  # paper_smear 要和 paper_level 一起写，一起去掉
        else:
            cfg["corner"]["limits"][k] = v
    (station / "E.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=word):
        lift_check.load_corner_config(station / "E.json")
    r, d = judge(station, "白纸.png", station / "E.json")
    assert (r, d["decision"]) == ("NG", "error")
    assert run("--config", station / "E.json", station / "x.png", station / "白纸.png")[:2] == (2, "NG")


@pytest.mark.parametrize("film", ["band.onnx", "子/../band.onnx"])
def test_the_same_file_with_another_sha256_written_is_a_config_error(station, film):
    # 同一个文件（写法可以不一样），两处写的 sha256 不一样（总有一处是错的）：在读配置时就停下，不等到判图
    (station / "子").mkdir(exist_ok=True)
    cfg = _example()
    cfg["corner"]["model"] = {"file": film, "sha256": "1" * 64}
    cfg["corner"]["paper_model"] = {"file": "band.onnx", "sha256": digest((station / "band.onnx").read_bytes())}
    (station / "F.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="paper.onnx"):
        lift_check.load_corner_config(station / "F.json")


@pytest.mark.parametrize("film,paper,upper", [
    ("band.onnx", "band.onnx", False),        # 同一个文件名
    ("./band.onnx", "band.onnx", False),      # 写法不一样，是同一个文件
    ("film.onnx", "band.onnx", False),        # 名字不一样，sha256 一样（拷了一份）
    ("film.onnx", "band.onnx", True),         # sha256 大小写不一样
])
def test_the_film_model_as_the_paper_key_is_a_config_error(station, film, paper, upper):
    # *** film.onnx 当白纸的钥匙：它的类别不是这五类，读数没有意义 ***
    shutil.copy(station / "band.onnx", station / "film.onnx")
    sha = digest((station / "band.onnx").read_bytes())
    cfg = _example()
    cfg["corner"]["model"] = {"file": film, "sha256": sha.upper() if upper else sha}
    cfg["corner"]["paper_model"] = {"file": paper, "sha256": sha}
    (station / "F.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="paper.onnx"):
        lift_check.load_corner_config(station / "F.json")
    assert run("--config", station / "F.json", station / "x.png", station / "白纸.png")[:2] == (2, "NG")


def test_a_film_model_and_a_different_paper_key_are_fine(station):
    cfg = _example()
    cfg["corner"]["model"] = {"file": "paper.onnx", "sha256": digest((station / "paper.onnx").read_bytes())}
    cfg["corner"]["paper_model"] = {"file": "band.onnx", "sha256": digest((station / "band.onnx").read_bytes())}
    (station / "G.json").write_text(json.dumps(cfg), encoding="utf-8")
    model, key = lift_check.load_corner_config(station / "G.json")[4:]
    assert model[0].name == "paper.onnx" and key[0].name == "band.onnx"


def test_paper_model_on_a_white_backdrop_station_is_an_error(station):
    cfg = {"corner": {"image": [2448, 2048], "paper_model": {"file": "band.onnx", "sha256": "0" * 64}}}
    (station / "W.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="paper_level"):
        lift_check.load_corner_config(station / "W.json")


# ======== 记录 ======== #


def test_log_column_paper_p(station, nets):
    assert lift_check.LOG_FIELDS[-1] == "paper_p" and lift_check.LOG_FIELDS[-2] == "model_used"
    keep, stop = config(station, net="band", name="keep.json"), config(station, net="paper", name="stop.json")
    broken = config(station, model=_damage(station, "missing"), name="broken.json")
    cases = [(station / "R.json", "白纸.png"), (keep, "白纸.png"), (stop, "白纸.png"), (broken, "白纸.png"), (keep, "细纹.png"),
             (keep, "白纸没起.png")]
    for cfg, picture in cases:
        _, d = judge(station, picture, cfg)
        assert list(d) == lift_check.LOG_FIELDS
        assert lift_check.write_log(station / "A.json", d)
    with open(next(station.glob("lift_log_*.csv")), encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    got = [(r["result"], r["decision"], r["paper_p"]) for r in rows]
    assert got == [("OK", "success", ""), ("OK", "success", "1.0"), ("NG", "unsure", "0.0"), ("NG", "unsure", ""),
                   ("OK", "success", ""), ("NG", "fail", "")]


def test_end_to_end_through_the_command_line(station):
    cfg = config(station, net="paper")
    code, out, err = run("--config", cfg, station / "x.png", station / "白纸.png")
    assert (code, out) == (1, "NG") and KEY in err and "低于门限" in err
    assert run("--config", config(station, net="band", name="K2.json"), station / "x.png", station / "白纸.png")[:2] == (0, "OK")


# ======== 自检 ======== #


def selftest(cfg):
    return run("--selftest", "--config", cfg)


def test_selftest_passes_with_a_usable_key(station):
    code, out, err = selftest(config(station, net="narrow"))
    assert (code, out) == (0, "SELFTEST PASS"), err
    assert "白纸的钥匙" in err and "可以用" in err and "28 块" in err and "最大" in err, err
    # 这台电脑上算一块判图那么大的图用了多少毫秒
    assert "560×560" in err and "毫秒" in err


def test_selftest_blocks():
    assert lift_check.PAPER_SELFTEST_LEVELS == tuple(range(0, 241, 20)) + (255,)
    blocks = lift_check._paper_selftest_blocks()
    assert len(blocks) == 28 and len({name for name, _ in blocks}) == 28
    for name, b in blocks:
        assert b.dtype == np.uint8 and b.shape == (lift_check.PAPER_SELFTEST_SIDE,) * 2
    flat = [b for name, b in blocks if "噪声" not in name]
    noisy = [b for name, b in blocks if "噪声" in name]
    assert [int(b[0, 0]) for b in flat] == list(lift_check.PAPER_SELFTEST_LEVELS) and all(b.std() == 0 for b in flat)
    for level, b in zip(lift_check.PAPER_SELFTEST_LEVELS, noisy):
        # 噪声 σ 3（夹在 0 到 255 里）：每次都一样
        assert abs(float(b.astype(float).mean()) - level) < 1.5 and (2.5 < b.std() < 3.5 or level in (0, 255))
    again = lift_check._paper_selftest_blocks()
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(blocks, again))


@pytest.mark.parametrize("net,word", [("layer", "认成料层"), ("dark_layer", "灰度 0"), ("four", "用不了"), ("nan", "用不了"),
                                      ("band", "灰度 20"), ("mid", "灰度 100 加噪声")])
def test_selftest_fails_for_a_key_that_lets_everything_through_or_does_not_work(station, net, word):
    code, out, err = selftest(config(station, net=net))
    assert (code, out) == (2, "SELFTEST FAIL") and word in err, err


@pytest.mark.parametrize("how", ["missing", "sha"])
def test_selftest_fails_for_a_missing_or_changed_file(station, how):
    code, out, err = selftest(config(station, model=_damage(station, how)))
    assert (code, out) == (2, "SELFTEST FAIL") and "白纸的钥匙" in err and "只会输出 NG" in err


def test_selftest_uses_the_written_threshold(station):
    # 每一块都读 0 左右：门限写多少都过；全是料层的读 1：门限写到 0.9 也不过
    assert selftest(config(station, net="narrow", limits={"paper_model_min": 0.2}))[:2] == (0, "SELFTEST PASS")
    assert selftest(config(station, net="layer", limits={"paper_model_min": 0.9}))[:2] == (2, "SELFTEST FAIL")


def test_selftest_looks_at_the_noisy_blocks(station):
    # 只有灰度 20 加了噪声的那一块读三成左右：门限 0.4 时过，0.2 时不过，原因里点出是哪一块
    assert selftest(config(station, net="near20"))[:2] == (0, "SELFTEST PASS")
    code, out, err = selftest(config(station, net="near20", limits={"paper_model_min": 0.2}))
    assert (code, out) == (2, "SELFTEST FAIL") and "灰度 20" in err and "噪声" in err, err


def test_selftest_without_a_key_says_nothing_to_check(station):
    code, out, err = selftest(station / "R.json")
    assert (code, out) == (0, "SELFTEST PASS") and "没有可核对的" in err


# ======== 说明 ======== #


class _FakeKeyModule:
    """只给 `_paper_key_check` 用的假 cornergap：每一块的读数 = 这一块的平均灰度 ÷ 255 × top。"""

    GapError = cornergap.GapError

    def __init__(self, top):
        self.top = top

    def load_paper_model(self, *spec):
        return self

    def scores(self, grey):
        return grey

    def paper_layer(self, grey):
        # 1000 格里前 k 格算料层：k ÷ 1000 正好是想要的读数
        k = int(round(float(grey.mean()) / 255.0 * self.top * 1000))
        return np.arange(1000) < k


@pytest.mark.parametrize("top,ok", [(0.4, False), (0.399, True), (0.2, True)])
def test_selftest_threshold_is_strict_and_the_largest_reading_is_named(capsys, top, ok):
    # 读数正好等于门限也不过；过的时候打印的是 28 块里最大的那个读数，和是哪一块
    assert lift_check._paper_key_check(_FakeKeyModule(top), ("假.onnx", "0" * 64), (640, 640), cornergap.Limits()) is ok
    err = capsys.readouterr().err
    if ok:
        assert f"最大是 {top:.4f}（灰度 255 的平块）" in err, err
    else:
        assert "灰度 255 的平块" in err and "不低于门限 0.4" in err, err
