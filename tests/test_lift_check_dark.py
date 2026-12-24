"""lift_check.py on a dark backdrop (setup.backdrop "dark"), corner anywhere in setup.search_box:
end to end, configuration checks, example configuration, self-test.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ONSITE = ROOT / "scripts" / "onsite"
sys.path.insert(0, str(ONSITE))
sys.path.insert(0, str(ROOT / "tests"))
import cornergap  # noqa: E402
import lift_check  # noqa: E402
from corner_world import Scene, render  # noqa: E402
from test_cornergap_search import move  # noqa: E402
from test_lift_check import run, write  # noqa: E402

DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
EXAMPLE = ONSITE / "corner_dark_example.json"


@pytest.fixture
def station(tmp_path):
    """深色背景的工位文件夹（路径里有中文）：配置用随程序带的示例，三张合成图。"""
    d = tmp_path / "深色工位"
    d.mkdir()
    (d / "S.json").write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    write(d / "拉开.png", render(Scene(band_left=60, band_top=60, layer="mixed", **DARK)))
    write(d / "没起.png", render(Scene(**DARK)))
    write(d / "一点.png", render(Scene(band_left=27, band_top=27, layer="mixed", **DARK)))
    write(d / "斜着.png", render(Scene(band_left=20, band_top=110, band_len=300, layer="dim", **DARK)))
    write(d / "太少.png", render(Scene(band_left=14, band_top=14, layer="mixed", **DARK)))
    return d


def test_example_config_for_the_dark_station_loads():
    setup, limits, size, timeout, model, key = lift_check.load_corner_config(EXAMPLE)
    assert setup.backdrop == "dark" and size == (2448, 2048) and model is None and key is None
    # 只用规则的示例不写白纸的钥匙；门限是默认的 0.4
    assert limits.paper_model_min == 0.4
    assert (setup.left_rows, setup.left_cols) == ((900, 1090), (1030, 1140))
    assert (setup.top_cols, setup.top_rows) == ((1100, 1560), (800, 960))
    assert setup.corner_box == (1030, 1140, 840, 970) and setup.length == 440
    assert (limits.min_len, limits.ok_width, limits.ng_width) == (80, 15, 11)
    # 合成画面的测试用的就是这一组门限：示例改了，那边也要跟着改。
    # （那边用的是 src/wr 里的那一份 cornergap，类不是同一个，所以按内容比。）
    from dataclasses import asdict
    import test_cornergap_dark, test_cornergap_dark_confirm, test_cornergap_dark_labelled, test_cornergap_search
    assert setup.search_box == (960, 1200, 760, 1470)
    # 示例里还开了 search_all（范围里没看到角就在整张照片上另找）；合成画面的测试不开，`judge` 自己也不看它
    assert setup.search_all is True
    assert asdict(test_cornergap_search.SEARCH) == {**asdict(setup), "search_all": False} == asdict(test_cornergap_search.DELIVERED)
    assert limits.one_width == 40 and limits.film_reach == 0
    assert limits.one_alone is True
    assert (limits.paper_level, limits.paper_width) == (120, 45)
    assert limits.paper_smear is True
    same = lambda lim: {**asdict(lim), "film_reach": 0.0, "one_alone": True, "paper_level": 120.0, "paper_width": 45.0,  # noqa: E731
                        "paper_smear": True}
    assert same(test_cornergap_search.LIMITS) == asdict(limits)
    one_place = {**asdict(setup), "search_box": None, "search_all": False}
    for module in (test_cornergap_dark, test_cornergap_dark_confirm, test_cornergap_dark_labelled):
        assert same(module.LIMITS) == asdict(limits) and asdict(module.SETUP) == one_place, module.__name__


def test_dark_station_end_to_end(station):
    assert run("--config", station / "S.json", station / "没起.png", station / "拉开.png")[:2] == (0, "OK")
    assert run("--config", station / "S.json", station / "没起.png", station / "没起.png")[:2] == (1, "NG")
    result, detail = lift_check.check(station / "x.png", station / "没起.png", station / "S.json")
    assert (result, detail["decision"]) == ("NG", "fail")
    for name in ("一点.png", "斜着.png"):
        result, detail = lift_check.check(station / "x.png", station / name, station / "S.json")
        assert (result, detail["decision"]) == ("OK", "success"), name
    result, detail = lift_check.check(station / "x.png", station / "太少.png", station / "S.json")
    assert (result, detail["decision"]) == ("NG", "unsure")


def test_corner_somewhere_else_in_the_search_box_end_to_end(station):
    write(station / "低处拉开.png", move(render(Scene(band_left=60, band_top=60, layer="mixed", **DARK)), 0, 450))
    write(station / "低处没起.png", move(render(Scene(**DARK)), 0, 450))
    assert run("--config", station / "S.json", station / "没起.png", station / "低处拉开.png")[:2] == (0, "OK")
    result, detail = lift_check.check(station / "x.png", station / "低处拉开.png", station / "S.json")
    assert (result, detail["decision"]) == ("OK", "success") and abs(detail["corner_y"] - 1370) <= 10
    result, detail = lift_check.check(station / "x.png", station / "低处没起.png", station / "S.json")
    assert (result, detail["decision"]) == ("NG", "fail") and abs(detail["corner_y"] - 1370) <= 10
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["setup"]["search_box"][3] = 1130
    cfg["corner"]["setup"]["search_all"] = 0
    (station / "小范围.json").write_text(json.dumps(cfg), encoding="utf-8")
    result, detail = lift_check.check(station / "x.png", station / "低处拉开.png", station / "小范围.json")
    assert (result, detail["decision"]) == ("NG", "unsure") and "104 个位置" in detail["reason"], detail["reason"]
    cfg["corner"]["setup"]["search_all"] = 1
    (station / "小范围另找.json").write_text(json.dumps(cfg), encoding="utf-8")
    result, detail = lift_check.check(station / "低处没起.png", station / "低处拉开.png", station / "小范围另找.json")
    assert (result, detail["decision"]) == ("OK", "success") and abs(detail["corner_y"] - 1370) <= 10 and "另找到的" in detail["reason"]
    # 不写 search_box 就只在配置里写的那一个位置找：低处的认不出来。
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    del cfg["corner"]["setup"]["search_box"]
    # search_all 要和 search_box 一起写：只删 search_box 是配置错误（退出码 2），说得出原因
    (station / "一处.json").write_text(json.dumps(cfg), encoding="utf-8")
    result, detail = lift_check.check(station / "x.png", station / "低处拉开.png", station / "一处.json")
    assert detail["decision"] == "error" and "search_all 要和 search_box 一起写" in detail["reason"]
    del cfg["corner"]["setup"]["search_all"]
    (station / "一处.json").write_text(json.dumps(cfg), encoding="utf-8")
    result, detail = lift_check.check(station / "x.png", station / "低处拉开.png", station / "一处.json")
    assert (result, detail["decision"]) == ("NG", "unsure")
    assert run("--config", station / "一处.json", station / "没起.png", station / "拉开.png")[:2] == (0, "OK")


@pytest.mark.parametrize("box, word", [
    ([960, 1200, 760, 2040], "search_box"),     # 往下挪到头，找左边缘的窗口出了照片
    ([960, 2200, 760, 1470], "search_box"),     # 往右挪到头
    ([1040, 1200, 760, 1470], "corner_box"),    # 没有包住 corner_box
    ([960, 1200, 760], "search_box"),
    ("everywhere", "search_box"),
])
def test_search_box_that_cannot_work_is_a_config_error(station, box, word):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["setup"]["search_box"] = box
    (station / "S.json").write_text(json.dumps(cfg), encoding="utf-8")
    code, out, err = run("--config", station / "S.json", station / "没起.png", station / "拉开.png")
    assert (code, out) == (2, "NG") and word in err and "search_box" in err


def with_setup(station, name="T.json", timeout=None, **setup):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["setup"].update(setup)
    if timeout is not None:
        cfg["timeout_s"] = timeout
    (station / name).write_text(json.dumps(cfg), encoding="utf-8")
    return station / name


def with_limits(station, name="T.json", **limits):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["limits"].update(limits)
    (station / name).write_text(json.dumps(cfg), encoding="utf-8")
    return station / name


def test_paper_level_only_on_a_dark_station(station):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["setup"] = {}
    cfg["corner"]["limits"] = {"paper_level": 120.0, "paper_width": 40.0}
    (station / "W.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="paper_level"):
        lift_check.load_corner_config(station / "W.json")
    assert run("--config", station / "W.json", station / "没起.png", station / "拉开.png")[:2] == (2, "NG")
    cfg["corner"]["limits"] = {"paper_width": 40.0}
    (station / "W.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert lift_check.load_corner_config(station / "W.json")[1].paper_level == 0
    # 深色背景的工位上写错了范围也是出错
    for bad in (dict(paper_level=50.0), dict(paper_level=300.0), dict(paper_width=10.0)):
        with pytest.raises(ValueError, match="paper_"):
            lift_check.load_corner_config(with_limits(station, **bad))


def test_paper_route_end_to_end(station):
    write(station / "白纸.png", render(Scene(band_left=60, band_top=60, layer="grey", paper_left=230.0, paper_top=230.0, **DARK)))
    write(station / "白纸没起.png", render(Scene(paper_left=230.0, paper_top=230.0, line_px=6, **DARK)))
    assert run("--config", station / "S.json", station / "x.png", station / "白纸.png")[:2] == (0, "OK")
    assert run("--config", station / "S.json", station / "x.png", station / "白纸没起.png")[:2] == (1, "NG")
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    del cfg["corner"]["limits"]["paper_level"]
    (station / "half.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert run("--config", station / "half.json", station / "x.png", station / "白纸.png")[0] == 2
    del cfg["corner"]["limits"]["paper_smear"]
    (station / "off.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert run("--config", station / "off.json", station / "x.png", station / "白纸.png")[:2] == (1, "NG")


@pytest.mark.parametrize("box, window", [
    ([960, 1200, 760, 2040], "left_rows"),     # 往下
    ([960, 2200, 760, 1470], "top_cols"),      # 往右
    ([5, 1200, 760, 1470], "left_cols"),       # 往左：找左边缘的窗口离照片左边不到 10 个像素
    ([960, 1200, 40, 1470], "top_rows"),       # 往上
])
def test_windows_leaving_the_picture_are_found_when_the_config_is_read(station, box, window):
    # 读配置的时候就要查出来（带 --config 的自检靠的是这一步），不能等到判图。
    with pytest.raises(ValueError, match="search_box 太大") as err:
        lift_check.load_corner_config(with_setup(station, search_box=box))
    assert window in str(err.value)


def test_search_box_outside_the_picture_is_refused_without_listing_positions(station, monkeypatch):
    monkeypatch.setattr(cornergap, "placements", lambda setup: pytest.fail("不应该先列位置"))
    for box in ([1030, 60000000, 840, 970], [960, 1200, 760, 2049]):
        with pytest.raises(ValueError, match="search_box.*照片"):
            lift_check.load_corner_config(with_setup(station, search_box=box))


def needs_before(station):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["limits"]["one_alone"] = 0
    (station / "S_before.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return station / "S_before.json"


ALONE = "没有吸前图，没有和吸前图对过"


def test_example_config_passes_one_edge_pulls_without_a_before_picture(station):
    import test_cornergap_one_edge as one
    cfg = station / "S.json"
    write(station / "吸前贴着.png", one.finish(render(one.scene(seed=3)).astype(np.float32)))
    write(station / "只拉开上边.png", one.open_band("top", 60))
    write(station / "只拉开左边.png", one.open_band("left", 60))
    (station / "坏的.png").write_bytes(b"not a picture")
    write(station / "小的.png", np.zeros((100, 100), np.uint8))
    with_before = lift_check.check(station / "吸前贴着.png", station / "只拉开上边.png", cfg)[1]
    # “没有吸前图”只认两种：那个路径上没有文件，或者给的就是吸后图那个文件。量出来的数和给了真的吸前图时一样。
    for first in ("没有这张.png", "只拉开上边.png", ""):
        result, detail = lift_check.check(station / first if first else "", station / "只拉开上边.png", cfg)
        assert (result, detail["decision"]) == ("OK", "success"), (first, detail["reason"])
        assert detail["reason"] == with_before["reason"] + "（" + ALONE + "）", (first, detail["reason"])
        assert all(detail[k] == with_before[k] for k in ("gap_left", "gap_top", "corner_x", "corner_y", "model_used")), first
    # *** 路径上有文件、但读不了或者尺寸不对：调用方是想给吸前图的，出了问题不猜，照旧 NG（拿不准），多吸一次 ***
    for first in ("坏的.png", "小的.png"):
        result, detail = lift_check.check(station / first, station / "只拉开上边.png", cfg)
        assert (result, detail["decision"]) == ("NG", "unsure"), (first, detail["reason"])
        assert "要和吸前图对过才给 OK" in detail["reason"] and ALONE not in detail["reason"], (first, detail["reason"])
    assert lift_check.check(station / "没有这张.png", station / "只拉开左边.png", cfg)[0] == "OK"
    assert run("--config", cfg, station / "没有这张.png", station / "只拉开上边.png")[:2] == (0, "OK")
    # 给了真的吸前图：照旧对过才给 OK，原因里没有那一句
    result, detail = lift_check.check(station / "吸前贴着.png", station / "只拉开上边.png", cfg)
    assert (result, detail["decision"]) == ("OK", "success") and ALONE not in detail["reason"], detail["reason"]
    # 两条边都露出的 OK、没起来的 NG：和这个开关无关，原因里也没有那一句
    for name, want in (("拉开.png", ("OK", "success")), ("没起.png", ("NG", "fail"))):
        result, detail = lift_check.check(station / "没有这张.png", station / name, cfg)
        assert (result, detail["decision"]) == want and ALONE not in detail["reason"], (name, detail["reason"])
    result, detail = lift_check.check(station / "没有这张.png", station / "只拉开上边.png", needs_before(station))
    assert (result, detail["decision"]) == ("NG", "unsure") and "要和吸前图对过才给 OK" in detail["reason"], detail["reason"]
    off = json.loads((station / "S.json").read_text(encoding="utf-8"))
    off["corner"]["limits"].update(one_width=0, one_alone=0)
    (station / "S0.json").write_text(json.dumps(off, ensure_ascii=False), encoding="utf-8")
    result, detail = lift_check.check(station / "吸前贴着.png", station / "只拉开上边.png", station / "S0.json")
    assert (result, detail["decision"]) == ("NG", "unsure"), detail["reason"]


def test_no_before_means_no_file_or_the_after_picture_itself(station):
    # `_no_before`：路径上没有文件（不存在、空的路径、是个文件夹），或者就是吸后图那个文件。有文件（哪怕是坏的）不算。查的时候出错也不算。
    (station / "坏的.png").write_bytes(b"not a picture")
    after = station / "拉开.png"
    for first, want in (("没有这张.png", True), ("", True), (str(station), True), (after, True), (str(after), True),
                        (station / "坏的.png", False), (station / "没起.png", False)):
        assert lift_check._no_before(first if isinstance(first, str) else str(first), after) is want, first

    class Broken:
        def __str__(self):
            raise RuntimeError("坏了")
    assert lift_check._no_before(Broken(), after) is False


def test_one_alone_does_not_override_a_readable_before_picture(station):
    # *** 开关开着，但调用方给了能读的吸前图：照旧对两条，吸前图说不行就是 NG，不能因为开关放行 ***
    import test_cornergap_one_edge as one
    cfg = station / "S.json"
    fake = one.STATIC_NOT_LIFTED["spot-left"]()
    write(station / "外面有线.png", fake)
    write(station / "外面有线原样.png", fake)
    write(station / "外面有线又拍一张.png", one.shot_again(fake))
    write(station / "灰.png", np.full((2048, 2448), 20, np.uint8))
    for first, why in (("外面有线原样.png", "吸之前那里就是这个样子"), ("外面有线又拍一张.png", "吸之前那里就是这个样子"),
                       ("灰.png", "同一个地方看到膜贴着")):
        result, detail = lift_check.check(station / first, station / "外面有线.png", cfg)
        assert (result, detail["decision"]) == ("NG", "unsure") and why in detail["reason"], (first, detail["reason"])
        assert ALONE not in detail["reason"]
    # 吸前图能读、但那一块比不了（`same_as_before` 返回 None）：不算“没有吸前图”，仍然 NG
    write(station / "只拉开上边.png", one.open_band("top", 60))
    write(station / "吸前贴着.png", one.finish(render(one.scene(seed=3)).astype(np.float32)))
    cg = lift_check._corner_module()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(cg, "same_as_before", lambda *a, **k: None)
        result, detail = lift_check.check(station / "吸前贴着.png", station / "只拉开上边.png", cfg)
        assert (result, detail["decision"]) == ("NG", "unsure") and ALONE not in detail["reason"], detail["reason"]
    # 整张照片上另找到的角（search_all）不归这个开关管：没有吸前图时仍然 NG。先整条路走一遍（只拉开上边的料片在画面里低了 450 个像素、
    # search_box 写小了够不着），再直接看 `_confirm_elsewhere`
    small = json.loads(cfg.read_text(encoding="utf-8"))
    small["corner"]["setup"]["search_box"][3] = 1130
    (station / "小范围另找.json").write_text(json.dumps(small, ensure_ascii=False), encoding="utf-8")
    write(station / "低处只拉开上边.png", move(one.open_band("top", 60), 0, 450))
    result, detail = lift_check.check(station / "没有这张.png", station / "低处只拉开上边.png", station / "小范围另找.json")
    assert (result, detail["decision"]) == ("NG", "unsure") and ALONE not in detail["reason"], detail["reason"]
    assert "另找到的" in detail["reason"], detail["reason"]
    # 给了真的吸前图：另找到的、只拉开一条边的，两样都对过，OK
    write(station / "低处吸前贴着.png", move(lift_check.imread(station / "吸前贴着.png"), 0, 450))
    result, detail = lift_check.check(station / "低处吸前贴着.png", station / "低处只拉开上边.png", station / "小范围另找.json")
    assert (result, detail["decision"]) == ("OK", "success") and ALONE not in detail["reason"], detail["reason"]
    # 另找到的那一步读到了吸前图、轮到“只拉开一条边”这一步时读不出来了（文件正被别人写）：不是“没有吸前图”，不能放行
    real, calls = lift_check._read_before, []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(lift_check, "_read_before", lambda *a: (calls.append(1), real(*a) if len(calls) == 1 else None)[1])
        result, detail = lift_check.check(station / "低处吸前贴着.png", station / "低处只拉开上边.png", station / "小范围另找.json")
    assert len(calls) == 2 and (result, detail["decision"]) == ("NG", "unsure") and ALONE not in detail["reason"], detail["reason"]
    v = cg.Verdict("success", "x", (500.0, 500.0))
    setup, limits = lift_check.load_corner_config(cfg)[:2]
    assert limits.one_alone is True
    after = lift_check.imread(station / "只拉开上边.png")
    assert lift_check._confirm_elsewhere(cg, station / "没有这张.png", station / "只拉开上边.png", after, v, setup, limits).result == "unsure"


STATIC_LOOK_ALIKES = ["spot-left", "spot-top", "spot-left-fade", "retreat-12-left", "retreat-13-top", "second-line", "second-line-moved",
                      "out-of-reach-right", "out-of-reach-down", "blurred-along-other-edge"]


MORE_LOOK_ALIKES = ["patch-top-44x90", "patch-left-60x100", "scratches-crossing-spot", "soft-shadow-crossing-spot", "shadow-top-60-noise5",
                    "top-strip-alone", "top-strip-low-position"]


def look_alike(name):
    import test_cornergap_one_edge as one
    return (one.STATIC_NOT_LIFTED.get(name) or one.MORE_NOT_LIFTED[name])()


def test_all_static_look_alikes_are_listed():
    import test_cornergap_one_edge as one
    assert sorted(STATIC_LOOK_ALIKES) == sorted(one.STATIC_NOT_LIFTED) and sorted(MORE_LOOK_ALIKES) == sorted(one.MORE_NOT_LIFTED)


@pytest.mark.parametrize("name", STATIC_LOOK_ALIKES + MORE_LOOK_ALIKES)
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="已知局限：膜贴着，一条边上紧挨着角有一条四十个像素以上宽的暗的带细纹的东西（料片外面的、"
                   "膜上的，或者影子加噪声），只凭吸后一张图和真的只拉开一条边分不开；没有吸前图又开了 one_alone 时判成 OK。")
def test_static_look_alike_without_a_before_picture_should_be_ng(station, name):
    write(station / "假的.png", look_alike(name))
    assert lift_check.check(station / "没有这张.png", station / "假的.png", station / "S.json")[0] == "NG"


@pytest.mark.parametrize("name", STATIC_LOOK_ALIKES + MORE_LOOK_ALIKES)
def test_static_look_alike_is_ng_when_before_pictures_are_required(station, name):
    # 上一个测试的对照：one_alone 写 0 时同样的画面、没有吸前图，是 NG（拿不准）。
    write(station / "假的.png", look_alike(name))
    result, detail = lift_check.check(station / "没有这张.png", station / "假的.png", needs_before(station))
    assert (result, detail["decision"]) == ("NG", "unsure"), detail["reason"]


def test_model_made_one_edge_success_stands_without_a_before_picture(station):
    import hashlib
    import test_cornergap_one_edge as one
    s = one.scene(seed=3)
    dl, dt = one.inside(s)
    band = (dl >= 4) & (dt >= 4) & (dl < 74) & (dt < 300)
    write(station / "左边一条.png", one.finish(np.where(band, one.textured(3, "streaky"), render(s).astype(np.float32))))
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    del cfg["corner"]["setup"]["search_box"], cfg["corner"]["setup"]["search_all"]
    (station / "一个位置.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    model = EXAMPLE.parent / "selftest_film.onnx"
    for alone, want in ((1, ("OK", "success", 1)), (0, ("NG", "unsure", 1))):
        cfg["corner"]["limits"]["one_alone"] = alone
        cfg["corner"]["model"] = {"file": str(model), "sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
        (station / "一个位置带模型.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        result, detail = lift_check.check(station / "没有这张.png", station / "左边一条.png", station / "一个位置带模型.json")
        assert (result, detail["decision"], detail["model_used"]) == want and (ALONE in detail["reason"]) == bool(alone), detail["reason"]
    result, detail = lift_check.check(station / "没有这张.png", station / "左边一条.png", station / "一个位置.json")
    assert (result, detail["decision"]) == ("NG", "unsure"), detail["reason"]


def test_one_edge_success_needs_attached_film_in_the_before_picture(station):
    import test_cornergap_one_edge as one
    cfg = station / "S.json"
    write(station / "假的.png", one.STATIC_NOT_LIFTED["spot-top"]())
    write(station / "灰.png", np.full((2048, 2448), 20, np.uint8))
    write(station / "黑.png", np.zeros((2048, 2448), np.uint8))
    write(station / "别的画面.png", one.finish(render(one.scene(seed=5)).astype(np.float32)))
    for first in ("灰.png", "黑.png", "别的画面.png"):
        result, detail = lift_check.check(station / first, station / "假的.png", cfg)
        assert (result, detail["decision"]) == ("NG", "unsure"), (first, detail["reason"])
        if first != "别的画面.png":
            assert "同一个地方看到膜贴着" in detail["reason"], (first, detail["reason"])
    # 真拉开的：吸前图是膜贴着的那一张（原样、重新拍的一张），还是 OK；给的是灰的占位图就是 NG
    write(station / "吸前贴着.png", one.finish(render(one.scene(seed=3)).astype(np.float32)))
    write(station / "吸前又拍一张.png", one.shot_again(lift_check.imread(station / "吸前贴着.png")))
    write(station / "只拉开上边.png", one.open_band("top", 60))
    for first in ("吸前贴着.png", "吸前又拍一张.png"):
        result, detail = lift_check.check(station / first, station / "只拉开上边.png", cfg)
        assert (result, detail["decision"]) == ("OK", "success"), (first, detail["reason"])
    result, detail = lift_check.check(station / "灰.png", station / "只拉开上边.png", cfg)
    assert (result, detail["decision"]) == ("NG", "unsure") and "同一个地方看到膜贴着" in detail["reason"]


def test_one_edge_gate_error_in_the_attached_check_is_not_ok(station, monkeypatch):
    # 吸前图那一关里“膜贴着的角”这一步出了错：当作不是，NG（拿不准），不是出错（退出码 2），更不是 OK。
    import test_cornergap_one_edge as one
    cfg = station / "S.json"
    write(station / "吸前贴着.png", one.finish(render(one.scene(seed=3)).astype(np.float32)))
    write(station / "只拉开上边.png", one.open_band("top", 60))
    assert lift_check.check(station / "吸前贴着.png", station / "只拉开上边.png", cfg)[0] == "OK"

    def broken(*a, **k):
        raise RuntimeError("坏了")
    monkeypatch.setattr(lift_check._corner_module(), "attached_before", broken)
    result, detail = lift_check.check(station / "吸前贴着.png", station / "只拉开上边.png", cfg)
    assert (result, detail["decision"]) == ("NG", "unsure") and "同一个地方看到膜贴着" in detail["reason"], detail["reason"]


def test_one_edge_success_is_checked_against_the_before_picture(station):
    import test_cornergap_one_edge as one
    cfg = needs_before(station)
    write(station / "吸前贴着.png", one.finish(render(one.scene(seed=3)).astype(np.float32)))
    write(station / "只拉开上边.png", one.open_band("top", 60))
    fake = one.STATIC_NOT_LIFTED["spot-left"]()
    write(station / "外面有线.png", fake)
    write(station / "外面有线又拍一张.png", one.shot_again(fake))
    # 真拉开的：吸前是膜贴着的那一张，OK
    result, detail = lift_check.check(station / "吸前贴着.png", station / "只拉开上边.png", cfg)
    assert (result, detail["decision"]) == ("OK", "success") and "一条边露出了料层" in detail["reason"]
    # *** 没法比的时候不给 OK：吸前图不存在、读不了、尺寸不一样、给的就是吸后图那个文件。是 NG（拿不准），不是出错 ***
    (station / "坏的.png").write_bytes(b"not a picture")
    write(station / "小的.png", np.zeros((100, 100), np.uint8))
    for first in ("没有这张.png", "坏的.png", "小的.png", "只拉开上边.png"):
        result, detail = lift_check.check(station / first, station / "只拉开上边.png", cfg)
        assert (result, detail["decision"]) == ("NG", "unsure") and "要和吸前图对过才给 OK" in detail["reason"], (first, detail["reason"])
        assert (detail["gap_left"], detail["gap_top"]) != ("", "") and detail["corner_x"] != ""
    assert run("--config", cfg, station / "没有这张.png", station / "只拉开上边.png")[:2] == (1, "NG")
    # 假的（膜贴着，料片外面有不动的东西）：吸前图就是同一个画面（原样的另一个文件、重新拍的一张），NG；没有吸前图也是 NG
    write(station / "外面有线原样.png", fake)
    for first, why in (("外面有线原样.png", "吸之前那里就是这个样子"), ("外面有线又拍一张.png", "吸之前那里就是这个样子"),
                       ("没有这张.png", "要和吸前图对过才给 OK")):
        result, detail = lift_check.check(station / first, station / "外面有线.png", cfg)
        assert (result, detail["decision"]) == ("NG", "unsure") and why in detail["reason"], detail["reason"]
    assert run("--config", cfg, station / "外面有线又拍一张.png", station / "外面有线.png")[:2] == (1, "NG")
    # 两条边都露出的 OK 不看吸前图：吸前图和吸后图是同一个画面、吸前图不存在，都还是 OK
    write(station / "拉开又拍一张.png", one.shot_again(lift_check.imread(station / "拉开.png")))
    for first in ("拉开又拍一张.png", "拉开.png", "没有这张.png"):
        assert lift_check.check(station / first, station / "拉开.png", cfg)[0] == "OK"


def test_sheet_outside_the_search_box_is_found_when_search_all_is_on(station, monkeypatch):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    assert cfg["corner"]["setup"]["search_all"] == 1
    cfg["corner"]["setup"]["search_all"] = 0
    (station / "不另找.json").write_text(json.dumps(cfg), encoding="utf-8")
    write(station / "远处拉开.png", move(render(Scene(band_left=120, band_top=120, layer="mixed", **DARK)), 600, -300))
    write(station / "远处没起.png", move(render(Scene(**DARK)), 600, -300))
    result, detail = lift_check.check(station / "x.png", station / "远处拉开.png", station / "不另找.json")
    assert (result, detail["decision"]) == ("NG", "unsure") and "240 个位置" in detail["reason"] and "另找" not in detail["reason"]
    # 开了：判得出，原因里注明是另找到的，角报的是它实际在的地方。吸前图是同一片料膜贴着的那一张。
    result, detail = lift_check.check(station / "远处没起.png", station / "远处拉开.png", station / "S.json")
    assert (result, detail["decision"]) == ("OK", "success") and "在整张照片上另找到的" in detail["reason"], detail["reason"]
    assert abs(detail["corner_x"] - 1690) <= 10 and abs(detail["corner_y"] - 620) <= 10
    result, detail = lift_check.check(station / "x.png", station / "远处没起.png", station / "S.json")
    assert (result, detail["decision"]) == ("NG", "fail") and "在整张照片上另找到的" in detail["reason"]
    assert run("--config", station / "S.json", station / "远处没起.png", station / "远处拉开.png")[:2] == (0, "OK")
    # *** 另找到的 OK 要吸前图确认：吸前图的同一个地方得是膜贴着的料片的角。***
    # 没有吸前图、吸前图就是吸后图那个画面（不动的东西）、吸前图里料片在别处：都是 NG（拿不准），不是出错
    write(station / "远处拉开又一张.png", lift_check.imread(station / "远处拉开.png"))
    for first, why in (("x.png", "吸前图不存在"), ("远处拉开.png", "吸前图不存在"), ("远处拉开又一张.png", "不是膜贴着的料片的角"),
                       ("没起.png", "不是膜贴着的料片的角")):
        result, detail = lift_check.check(station / first, station / "远处拉开.png", station / "S.json")
        assert (result, detail["decision"]) == ("NG", "unsure") and "要在吸前图的同一个地方看到膜贴着的料片才给 OK" in detail["reason"], first
        assert why in detail["reason"] and abs(detail["corner_x"] - 1690) <= 10
    assert lift_check.check(station / "x.png", station / "拉开.png", station / "S.json")[0] == "OK"
    # 画面里什么都没有：NG（拿不准），说明也另找过
    write(station / "空的.png", np.full((2048, 2448), 20, np.uint8))
    result, detail = lift_check.check(station / "x.png", station / "空的.png", station / "S.json")
    assert (result, detail["decision"]) == ("NG", "unsure") and "也没有找到料片的角" in detail["reason"]
    # 范围里看得到角的图：不另找（原因里没有那句话），结果和不开时一样
    for name in ("拉开.png", "没起.png"):
        a = lift_check.check(station / "x.png", station / name, station / "S.json")[1]
        b = lift_check.check(station / "x.png", station / name, station / "不另找.json")[1]
        assert "另找" not in a["reason"] and (a["decision"], a["reason"], a["corner_x"]) == (b["decision"], b["reason"], b["corner_x"])
    # *** 另找出错、或者在时限里没算完：不算出错（退出码 2），还是范围里的那个 NG（拿不准）***
    cg = lift_check._corner_module()
    monkeypatch.setattr(cg, "places_elsewhere", lambda *a, **k: 1 / 0)
    result, detail = lift_check.check(station / "x.png", station / "远处拉开.png", station / "S.json")
    assert (result, detail["decision"]) == ("NG", "unsure") and "另找的时候出错（ZeroDivisionError）" in detail["reason"]
    import time as _time
    monkeypatch.setattr(cg, "places_elsewhere", lambda *a, **k: _time.sleep(1.0) or [])
    monkeypatch.setattr(lift_check, "WIDE_LIMIT_S", 0.2)
    result, detail = lift_check.check(station / "x.png", station / "远处拉开.png", station / "S.json")
    assert (result, detail["decision"]) == ("NG", "unsure") and "0.2 秒内没有算完" in detail["reason"]


def test_number_of_positions_is_limited_by_the_time_allowed(station):
    # 位置太多，在时限里算不完的配置：读配置时就说，不能让每一张图都超时。
    assert len(cornergap.placements(lift_check.load_corner_config(station / "S.json")[0])) == 240
    lift_check.load_corner_config(with_setup(station, timeout=8))
    with pytest.raises(ValueError, match="timeout_s") as err:
        lift_check.load_corner_config(with_setup(station, timeout=7))
    assert "240" in str(err.value) and "search_box" in str(err.value)
    # 铺得很大的范围，在默认的 20 秒里算不完。
    with pytest.raises(ValueError, match="timeout_s"):
        lift_check.load_corner_config(with_setup(station, search_box=[640, 1650, 520, 1880]))
    code, out, err = run("--selftest", "--config", with_setup(station, search_box=[640, 1650, 520, 1880]))
    assert code == 2 and "SELFTEST FAIL" in out and "search_box" in err


def test_search_box_at_a_white_backdrop_station_is_a_config_error(station):
    cfg = json.loads((ONSITE / "corner_example.json").read_text(encoding="utf-8-sig"))
    x0, x1, y0, y1 = cfg["corner"].get("setup", {}).get("corner_box", [1040, 1270, 530, 830])
    cfg["corner"].setdefault("setup", {})["search_box"] = [x0 - 20, x1 + 20, y0 - 20, y1 + 20]
    (station / "W.json").write_text(json.dumps(cfg), encoding="utf-8")
    code, out, err = run("--config", station / "W.json", station / "没起.png", station / "拉开.png")
    assert (code, out) == (2, "NG") and "search_box" in err and "dark" in err


def test_a_picture_from_the_other_kind_of_station_is_ng(station):
    write(station / "别的.png", render(Scene(band_left=80, band_top=60)))
    assert run("--config", station / "S.json", station / "没起.png", station / "别的.png")[:2] == (1, "NG")


@pytest.mark.parametrize("bad", ["grey", "", 1, None])
def test_wrong_backdrop_is_a_config_error(station, bad):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["setup"]["backdrop"] = bad
    (station / "S.json").write_text(json.dumps(cfg), encoding="utf-8")
    code, out, err = run("--config", station / "S.json", station / "没起.png", station / "拉开.png")
    assert (code, out) == (2, "NG") and "backdrop" in err


def test_dark_station_windows_must_keep_clear_of_the_picture_border(station):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["setup"]["left_cols"] = [0, 140]  # 找左边缘的窗口贴着照片的左边：算不了两侧的平均
    (station / "S.json").write_text(json.dumps(cfg), encoding="utf-8")
    code, out, err = run("--config", station / "S.json", station / "没起.png", station / "拉开.png")
    # 这句话只有配置检查会说；没有这一步检查，要到判图时才出错，说的是另一句。
    assert (code, out) == (2, "NG") and "left_cols" in err and "各留 10 个像素" in err


@pytest.mark.parametrize("key, value, word", [
    ("left_rows", [1040, 1090], "太短"),      # 沿边不到 72 个像素，永远找不到边
    ("top_cols", [1100, 1160], "太短"),
    ("length", 100000000, "length"),          # 沿边量一亿个像素：算不完，只会超时
    ("length", 2449, "length"),
])
def test_dark_station_settings_that_can_never_work_are_config_errors(station, key, value, word):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["setup"][key] = value
    (station / "S.json").write_text(json.dumps(cfg), encoding="utf-8")
    code, out, err = run("--config", station / "S.json", station / "没起.png", station / "拉开.png")
    assert (code, out) == (2, "NG") and word in err and "超过" not in err


def test_error_for_a_window_outside_the_picture_names_the_window(station):
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["setup"]["top_cols"] = [1100, 2449]
    (station / "S.json").write_text(json.dumps(cfg), encoding="utf-8")
    code, out, err = run("--config", station / "S.json", station / "没起.png", station / "拉开.png")
    assert (code, out) == (2, "NG") and "top_cols" in err and "left_rows" not in err


def test_station_selftest_reads_a_dark_station_config(station):
    code, out, err = run("--selftest", "--config", station / "S.json")
    assert code == 0 and "SELFTEST PASS" in out
    cfg = json.loads((station / "S.json").read_text(encoding="utf-8"))
    cfg["corner"]["setup"]["backdorp"] = "dark"  # 拼错
    (station / "S.json").write_text(json.dumps(cfg), encoding="utf-8")
    code, out, err = run("--selftest", "--config", station / "S.json")
    assert code == 2 and "SELFTEST FAIL" in out and "backdorp" in err


def test_selftest_fails_when_the_dark_station_group_fails(monkeypatch, capsys):
    # 深色背景那一组判不出 OK 时，自检必须不通过（别的几组都还是好的）。
    import numpy as np
    monkeypatch.setattr(cornergap, "_cell_kinds", lambda cells, rest, lit: (np.zeros(len(cells), bool), np.zeros(len(cells), bool), np.full(len(cells), 30.0)))
    assert lift_check.selftest() is False
    assert "深色背景" in capsys.readouterr().err


def test_selftest_includes_the_dark_station():
    code, out, err = run("--selftest")
    assert code == 0 and "SELFTEST PASS" in out
    assert "深色背景" in err and "角不在配置里写的位置" in err


def test_selftest_fails_when_searching_for_the_corner_is_broken(monkeypatch, capsys):
    # 只在配置里写的那一个位置找：角挪了位置的那两张判不对，自检必须不通过。
    monkeypatch.setattr(cornergap, "placements", lambda setup: [(0, 0)])
    assert lift_check.selftest() is False
    assert "角不在配置里写的位置" in capsys.readouterr().err


