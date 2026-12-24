"""lift_check.py with the second key for thin film (thin.model).

Synthetic pictures (thin_world.py) and fake small networks (thin_nets.py) only. If the configured
network cannot be used, a success of the rules becomes NG, never an OK by rules alone.
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ONSITE = ROOT / "scripts" / "onsite"
sys.path.insert(0, str(ONSITE))
sys.path.insert(0, str(ROOT / "tests"))
import lift_check  # noqa: E402
import thin_nets  # noqa: E402
from test_lift_check import run, write  # noqa: E402
from thin_world import ThinScene, render  # noqa: E402

EXAMPLE = ONSITE / "thin_example.json"
MODEL_EXAMPLE = ONSITE / "thin_model_example.json"
REGION = [1232, 2032, 1040, 1840]
# 800×800 的范围，每 4 个像素一格
CELLS = 200 * 200


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def pictures(tmp_path_factory):
    """三张吸后图：皱的膜反光（规则 success）、膜平贴着（fail）、一个实心的亮东西（unsure）。"""
    d = tmp_path_factory.mktemp("pics")
    write(d / "皱.png", render(ThinScene(seed=40, glare=((1400, 1800, 1200, 1600),))))
    write(d / "平.png", render(ThinScene(seed=41)))
    write(d / "亮块.png", render(ThinScene(seed=42, solids=(("disc", 1630, 1440, 150),))))
    return d


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    d = tmp_path_factory.mktemp("nets")
    made = {"flat": thin_nets.const_net(0), "crease": thin_nets.const_net(1), "bare": thin_nets.const_net(2),
            "other": thin_nets.const_net(3), "five": thin_nets.wrong_channels_net(), "stride2": thin_nets.wrong_stride_net(),
            "nan": thin_nets.nan_net(), "real": thin_nets.real_net(), "inf_pos": thin_nets.inf_net(1.0),
            "inf_neg": thin_nets.inf_net(-1.0), "tie13": thin_nets.tie_net(1, 3), "tie12": thin_nets.tie_net(1, 2),
            "bright": thin_nets.bright_net(128.0),
            # 暗的（灰度 80 以下）是皱的膜、亮的是平的：合成的皱的膜（中位灰度 42）认成起来了，自检那一块（灰度 110）认成平的
            "dark_crease": thin_nets.bright_net(80.0, bright=0, dark=1)}
    return {k: thin_nets.export(v, d / f"{k}.onnx") for k, v in made.items()}


@pytest.fixture
def station(tmp_path, pictures, nets):
    """工位文件夹（路径里有中文和空格）：三张图、不带模型的配置 T.json、模型文件 <名字>.onnx。"""
    d = tmp_path / "工位 薄膜"
    d.mkdir()
    for p in pictures.iterdir():
        shutil.copy(p, d / p.name)
    for k, data in nets.items():
        (d / f"{k}.onnx").write_bytes(data)
    (d / "T.json").write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    return d


def config(station, model=None, net=None, name="M.json", limits=None, **thin):
    """写一份带模型的配置。net 是 nets 里的名字（file 和 sha256 照它写）；model 直接给就照写。"""
    if net is not None:
        model = {"file": f"{net}.onnx", "sha256": digest((station / f"{net}.onnx").read_bytes())}
    cfg = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    if model is not None:
        cfg["thin"]["model"] = model
    cfg["thin"].update(thin)
    if limits is not None:
        cfg["thin_limits"] = limits
    path = station / name
    path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return path


def judge(station, picture, cfg):
    return lift_check.check(station / "不存在.png", station / picture, cfg)


def cli(station, picture, cfg):
    return run("--config", cfg, station / "不存在.png", station / picture)


# ======== 三种结果：留下、拦下、用不了 ======== #


@pytest.mark.parametrize("net", ["bare", "crease"])
def test_share_above_the_threshold_keeps_ok(station, net):
    cfg = config(station, net=net)
    result, d = judge(station, "皱.png", cfg)
    assert (result, d["decision"], d["model_used"], d["model_p"]) == ("OK", "success", 1, 1.0)
    assert d["reason"].startswith("薄膜：") and "把握" in d["reason"]
    assert f"{CELLS}/{CELLS} = 1.000" in d["reason"] and "不低于门限 0.55" in d["reason"]
    assert cli(station, "皱.png", cfg)[:2] == (0, "OK")


@pytest.mark.parametrize("net", ["flat", "other"])
def test_share_below_the_threshold_blocks_ok(station, net):
    cfg = config(station, net=net)
    result, d = judge(station, "皱.png", cfg)
    assert (result, d["decision"], d["model_used"], d["model_p"]) == ("NG", "unsure", 1, 0.0)
    assert d["reason"].startswith("薄膜：规则判为起来了（") and f"0/{CELLS} = 0.000" in d["reason"]
    assert "低于门限 0.55" in d["reason"] and "拿不准" in d["reason"]
    assert cli(station, "皱.png", cfg)[:2] == (1, "NG")


def test_the_threshold_comes_from_thin_limits(station, monkeypatch):
    import thinfilm

    # 占比正好 0.6：门限 0.6 留下，0.601 拦下
    monkeypatch.setattr(thinfilm, "model_cells", lambda img, region, model: (24000, 40000))
    assert judge(station, "皱.png", config(station, net="flat", limits={"model_min": 0.6}))[0] == "OK"
    _, d = judge(station, "皱.png", config(station, net="flat", limits={"model_min": 0.601}))
    assert d["decision"] == "unsure" and "0.601" in d["reason"] and d["model_p"] == 0.6


def test_the_real_architecture_runs_through_check(station):
    _, d = judge(station, "皱.png", config(station, net="real"))
    assert d["model_used"] == 1 and 0.0 <= d["model_p"] <= 1.0
    assert d["decision"] == ("success" if d["model_p"] >= 0.55 else "unsure")


# ======== 规则不是 success：不读模型 ======== #


@pytest.mark.parametrize("picture,decision", [("平.png", "fail"), ("亮块.png", "unsure")])
def test_rules_not_success_never_loads_the_model(station, monkeypatch, picture, decision):
    import thinfilm

    calls = []
    monkeypatch.setattr(thinfilm, "load_model", lambda *a: calls.append(a))
    plain = judge(station, picture, station / "T.json")[1]
    # 模型文件根本不存在也一样：没有报错，结果和不写模型时一字不差
    result, d = judge(station, picture, config(station, model={"file": "没有这个.onnx", "sha256": "0" * 64}))
    assert calls == []
    assert (result, d["decision"], d["reason"]) == ("NG", decision, plain["reason"])
    assert (d["model_used"], d["model_p"]) == (0, "")
    assert cli(station, picture, station / "M.json")[:2] == (1, "NG")


# ======== 模型用不了：success 一律变成拿不准 ======== #


def _damage(station, how):
    good = (station / "bare.onnx").read_bytes()
    if how == "missing":
        return {"file": "没有这个.onnx", "sha256": digest(good)}
    if how == "sha_mismatch":
        return {"file": "bare.onnx", "sha256": "0" * 64}
    if how == "another_model":
        return {"file": "bare.onnx", "sha256": digest((station / "flat.onnx").read_bytes())}
    if how == "garbage":
        (station / "坏.onnx").write_bytes(b"not an onnx file" * 10)
        return {"file": "坏.onnx", "sha256": digest(b"not an onnx file" * 10)}
    if how == "half":
        (station / "坏.onnx").write_bytes(good[: len(good) // 2])
        return {"file": "坏.onnx", "sha256": digest(good[: len(good) // 2])}
    if how == "empty":
        (station / "坏.onnx").write_bytes(b"")
        return {"file": "坏.onnx", "sha256": digest(b"")}
    if how == "folder":
        (station / "目录.onnx").mkdir()
        return {"file": "目录.onnx", "sha256": digest(good)}
    if how in ("five", "stride2", "nan", "inf_pos", "inf_neg"):
        return {"file": f"{how}.onnx", "sha256": digest((station / f"{how}.onnx").read_bytes())}
    raise AssertionError(how)


UNUSABLE = ["missing", "sha_mismatch", "another_model", "garbage", "half", "empty", "folder", "five", "stride2", "nan",
            "inf_pos", "inf_neg"]


@pytest.mark.parametrize("how", UNUSABLE)
def test_an_unusable_model_turns_ok_into_unsure(station, how):
    cfg = config(station, model=_damage(station, how))
    result, d = judge(station, "皱.png", cfg)
    assert (result, d["decision"], d["model_used"], d["model_p"]) == ("NG", "unsure", 0, "")
    assert "第二把钥匙（小网络）用不了" in d["reason"] and "不给 OK" in d["reason"]
    assert "\n" not in d["reason"] and "\r" not in d["reason"]
    if how in ("missing", "sha_mismatch", "garbage", "five", "inf_pos"):
        assert cli(station, "皱.png", cfg)[:2] == (1, "NG")


def test_an_infinite_bias_clamped_by_opencv_is_unusable(station):
    # +无穷大的偏置 opencv 算成 3.4e38：不是 NaN、不是无穷大，照样不能用
    _, d = judge(station, "皱.png", config(station, model=_damage(station, "inf_pos")))
    assert "太大" in d["reason"] and (d["decision"], d["model_used"]) == ("unsure", 0)


@pytest.mark.parametrize("net,want", [("tie13", ("NG", "unsure", 1, 0.0)), ("tie12", ("OK", "success", 1, 1.0))])
def test_ties_between_lift_and_not_lift_never_give_ok(station, net, want):
    # crease 和 other 平手：不算起膜；crease 和 bare 平手（都比另两类高）：算起膜
    cfg = config(station, net=net)
    result, d = judge(station, "皱.png", cfg)
    assert (result, d["decision"], d["model_used"], d["model_p"]) == want
    assert cli(station, "皱.png", cfg)[:2] == ((0, "OK") if want[0] == "OK" else (1, "NG"))


def test_the_reason_names_the_file_and_the_sha(station):
    _, d = judge(station, "皱.png", config(station, model=_damage(station, "sha_mismatch")))
    assert str(station / "bare.onnx") in d["reason"] and "sha256" in d["reason"] and "000000000000" in d["reason"]
    _, d = judge(station, "皱.png", config(station, model=_damage(station, "missing")))
    assert str(station / "没有这个.onnx") in d["reason"]


def test_any_exception_while_using_the_model_is_unsure(station, monkeypatch):
    import thinfilm

    def boom(*a, **k):
        raise RuntimeError("内部坏了")

    for name in ("load_model", "model_cells", "with_model"):
        with monkeypatch.context() as m:
            m.setattr(thinfilm, name, boom)
            result, d = judge(station, "皱.png", config(station, net="bare"))
            assert (result, d["decision"], d["model_used"]) == ("NG", "unsure", 0), name
            assert "用不了" in d["reason"]


def test_a_model_that_is_too_slow_is_unsure(station, monkeypatch):
    import thinfilm

    real = thinfilm.load_model

    def slow(*a):
        time.sleep(3)
        return real(*a)

    monkeypatch.setattr(lift_check, "MODEL_LIMIT_S", 0.3)
    monkeypatch.setattr(thinfilm, "load_model", slow)
    t0 = time.perf_counter()
    result, d = judge(station, "皱.png", config(station, net="bare"))
    assert time.perf_counter() - t0 < 2.5
    assert (result, d["decision"], d["model_used"]) == ("NG", "unsure", 0)
    assert "0.3 秒内没有算完" in d["reason"] and "用不了" in d["reason"]


def test_the_model_time_limit_is_half_the_whole_limit_when_that_is_shorter(station, monkeypatch):
    import thinfilm

    monkeypatch.setattr(thinfilm, "load_model", lambda *a: time.sleep(3))
    t0 = time.perf_counter()
    _, d = judge(station, "皱.png", _with_timeout(station, 1))
    assert time.perf_counter() - t0 < 2.5 and "0.5 秒内没有算完" in d["reason"]


def _with_timeout(station, seconds):
    cfg = json.loads(config(station, net="bare").read_text(encoding="utf-8"))
    cfg["timeout_s"] = seconds
    path = station / "短.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on this system")
def test_a_model_file_that_never_finishes_reading_does_not_stop_the_line(station):
    os.mkfifo(station / "卡住.onnx")  # 读它会一直卡住，像网络盘卡住一样
    cfg = _with_timeout(station, 4)
    data = json.loads(cfg.read_text(encoding="utf-8"))
    data["thin"]["model"] = {"file": "卡住.onnx", "sha256": "0" * 64}
    cfg.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    t0 = time.perf_counter()
    code, out, err = cli(station, "皱.png", cfg)
    assert (code, out) == (1, "NG") and time.perf_counter() - t0 < 10
    assert "2 秒内没有算完" in err


# ======== 配置 ======== #


def test_load_thin_config_returns_the_model_entry(station):
    cfg = config(station, net="bare")
    setup, limits, timeout, size, model = lift_check.load_thin_config(cfg)
    assert model == (station / "bare.onnx", digest((station / "bare.onnx").read_bytes()))
    assert setup.region == tuple(REGION) and limits.model_min == 0.55 and size == (2448, 2048)
    assert lift_check.load_thin_config(station / "T.json")[4] is None


def test_an_absolute_model_path_and_an_upper_case_digest_work(station):
    data = (station / "bare.onnx").read_bytes()
    cfg = config(station, model={"file": str(station / "bare.onnx"), "sha256": " " + digest(data).upper() + " "})
    assert lift_check.load_thin_config(cfg)[4] == (station / "bare.onnx", digest(data))
    assert judge(station, "皱.png", cfg)[0] == "OK"


def test_the_model_file_is_looked_up_next_to_the_config(station, monkeypatch, tmp_path):
    cfg = config(station, net="bare")
    monkeypatch.chdir(tmp_path)
    assert judge(station, "皱.png", cfg)[0] == "OK"


@pytest.mark.parametrize("model", [
    "bare.onnx", {"file": "bare.onnx"}, {"sha256": "0" * 64}, {"file": "", "sha256": "0" * 64}, {"file": 3, "sha256": "0" * 64},
    {"file": "bare.onnx", "sha256": "abc"}, {"file": "bare.onnx", "sha256": "g" * 64}, {"file": "bare.onnx", "sha256": 5},
    {"file": "bare.onnx", "sha256": "0" * 64, "threshold": 0.5}, {"file": "bare.onnx", "sha256": "0" * 64, "model_min": 0.5},
    None, [], {},
])
def test_a_model_entry_that_is_written_wrongly_is_a_config_error(station, model):
    cfg = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    cfg["thin"]["model"] = model
    (station / "坏.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="thin.model|thin 里的 model"):
        lift_check.load_thin_config(station / "坏.json")
    result, d = judge(station, "皱.png", station / "坏.json")
    assert (result, d["decision"]) == ("NG", "error")
    assert cli(station, "皱.png", station / "坏.json")[:2] == (2, "NG")


@pytest.mark.parametrize("v", [0.29, 0.951, 0, 1, "0.5", True, None])
def test_model_min_outside_its_bounds_is_a_config_error(station, v):
    cfg = config(station, net="bare", limits={"model_min": v})
    with pytest.raises(ValueError, match="model_min"):
        lift_check.load_thin_config(cfg)
    assert cli(station, "皱.png", cfg)[:2] == (2, "NG")


@pytest.mark.parametrize("v", [0.3, 0.95])
def test_model_min_at_its_bounds_is_accepted(station, v):
    assert lift_check.load_thin_config(config(station, net="bare", limits={"model_min": v}))[1].model_min == v


def test_model_min_without_a_model_is_a_config_error(station):
    # 写了门限却没有模型：人以为第二把钥匙开着
    cfg = config(station, limits={"model_min": 0.6})
    with pytest.raises(ValueError, match="model_min"):
        lift_check.load_thin_config(cfg)
    assert cli(station, "皱.png", cfg)[:2] == (2, "NG")


def test_model_min_inside_thin_is_a_config_error(station):
    with pytest.raises(ValueError):
        lift_check.load_thin_config(config(station, net="bare", model_min=0.6))


@pytest.mark.parametrize("top", [{"model": {"file": "bare.onnx", "sha256": "0" * 64}}, {"corner": {"image": [2448, 2048]}},
                                 {"limits": {}}, {"model_min": 0.6}])
def test_thin_with_a_model_still_refuses_white_film_keys(station, top):
    cfg = json.loads(config(station, net="bare").read_text(encoding="utf-8"))
    cfg.update(top)
    (station / "混.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="thin"):
        lift_check.load_thin_config(station / "混.json")


def test_the_model_example_config(tmp_path):
    shutil.copy(MODEL_EXAMPLE, tmp_path / "S.json")
    setup, limits, timeout, size, model = lift_check.load_thin_config(tmp_path / "S.json")
    plain = lift_check.load_thin_config(EXAMPLE)
    assert (setup, size, timeout) == (plain[0], plain[3], plain[2])
    assert model == (tmp_path / "thin.onnx", "0" * 64) and limits.model_min == 0.55
    text = MODEL_EXAMPLE.read_text(encoding="utf-8")
    assert "sha256" in text and "thin.onnx" in text


def test_the_model_example_without_its_model_never_gives_ok(station):
    # 例子配置原样拿去用（模型文件没放、sha256 是 64 个 0）：起来了的也只能是 NG（拿不准）
    shutil.copy(MODEL_EXAMPLE, station / "例子.json")
    result, d = judge(station, "皱.png", station / "例子.json")
    assert (result, d["decision"]) == ("NG", "unsure") and "用不了" in d["reason"]


# ======== 记录 ======== #


def test_the_log_shows_whether_the_model_was_consulted_and_the_share(station):
    rows = []
    for cfg, picture in ((config(station, net="bare", name="A1.json"), "皱.png"), (config(station, net="flat", name="A2.json"), "皱.png"),
                         (config(station, model=_damage(station, "missing"), name="A3.json"), "皱.png"),
                         (config(station, net="bare", name="A4.json"), "平.png"), (station / "T.json", "皱.png")):
        _, d = judge(station, picture, cfg)
        assert list(d) == lift_check.LOG_FIELDS
        assert lift_check.write_log(station / "A.json", d)
    with open(next(station.glob("lift_log_*.csv")), encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    got = [(r["result"], r["decision"], r["model_used"], r["model_p"]) for r in rows]
    assert got == [("OK", "success", "1", "1.0"), ("NG", "unsure", "1", "0.0"), ("NG", "unsure", "0", ""),
                   ("NG", "fail", "0", ""), ("OK", "success", "", "")]


def test_log_columns_are_unchanged():
    assert lift_check.LOG_FIELDS[-2:] == ["model_used", "paper_p"] and len(lift_check.LOG_FIELDS) == 35
    assert lift_check.LOG_FIELDS.index("model_p") == lift_check.LOG_FIELDS.index("pos_y") + 1


# ======== 自检 ======== #


def _selftest(cfg):
    return run("--selftest", "--config", cfg)


def test_selftest_with_a_thin_model_config_checks_the_model(station):
    code, out, err = _selftest(config(station, net="flat"))
    assert (code, out) == (0, "SELFTEST PASS")
    assert "自检（薄膜的小网络）" in err and "flat.onnx" in err and "可以用" in err
    assert "自检（薄膜）" in err


@pytest.mark.parametrize("net", ["flat", "other", "bright", "tie13", "dark_crease"])
def test_selftest_passes_with_models_that_can_say_not_lifted(station, net):
    code, out, err = _selftest(config(station, net=net))
    assert (code, out) == (0, "SELFTEST PASS"), err
    assert "可以用" in err and "0.000" in err and "门限 0.55" in err


@pytest.mark.parametrize("net", ["bare", "crease", "tie12"])
def test_selftest_fails_when_the_model_calls_the_flat_block_lifted(station, net):
    # 把平的一块也认成起来了的模型什么都放过去：第二把钥匙等于没有
    code, out, err = _selftest(config(station, net=net))
    assert (code, out) == (2, "SELFTEST FAIL")
    assert "自检（薄膜的小网络）" in err and "平的一块" in err and "第二把钥匙不起作用" in err and "***" in err
    assert "1.000" in err and "0.55" in err


def test_a_model_that_tells_flat_from_lifted_gives_ok_and_passes_the_selftest(station):
    cfg = config(station, net="dark_crease")
    result, d = judge(station, "皱.png", cfg)
    assert (result, d["decision"], d["model_used"]) == ("OK", "success", 1) and d["model_p"] > 0.8
    assert _selftest(cfg)[:2] == (0, "SELFTEST PASS")


def test_selftest_uses_model_min_from_the_config(station, monkeypatch):
    # 平的一块上读数正好 0.6：门限 0.6 时（读数不低于门限，规则 OK 会留下）自检不通过，0.601 时通过
    def fake(img, region, model):
        return 6, 10

    monkeypatch.setattr(lift_check, "_say", lambda text: said.append(text))
    import thinfilm

    monkeypatch.setattr(thinfilm, "model_cells", fake)
    said = []
    assert lift_check.station_thin_check(config(station, net="flat", limits={"model_min": 0.6})) is False
    assert any("第二把钥匙不起作用" in t for t in said)
    said.clear()
    assert lift_check.station_thin_check(config(station, net="flat", limits={"model_min": 0.601})) is True
    assert any("0.600" in t and "0.601" in t for t in said)


@pytest.mark.parametrize("how", ["missing", "sha_mismatch", "garbage", "five", "stride2", "nan", "inf_pos", "inf_neg"])
def test_selftest_with_a_broken_thin_model_fails(station, how):
    code, out, err = _selftest(config(station, model=_damage(station, how)))
    assert (code, out) == (2, "SELFTEST FAIL") and "自检（薄膜的小网络）" in err and "***" in err


def test_selftest_without_a_thin_model_says_nothing_about_it():
    code, out, err = _selftest(EXAMPLE)
    assert (code, out) == (0, "SELFTEST PASS") and "小网络" not in err


def test_runs_from_a_delivered_folder(tmp_path, station):
    d = tmp_path / "交付"
    d.mkdir()
    for n in ("lift_check.py", "peelcheck.py", "thinfilm.py"):
        shutil.copy(ONSITE / n, d / n)
    shutil.copy(station / "dark_crease.onnx", d / "thin.onnx")
    cfg = json.loads(MODEL_EXAMPLE.read_text(encoding="utf-8"))
    cfg["thin"]["model"]["sha256"] = digest((d / "thin.onnx").read_bytes())
    (d / "S.json").write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    r = subprocess.run([sys.executable, str(d / "lift_check.py"), "--config", str(d / "S.json"),
                        str(d / "不存在.png"), str(station / "皱.png")], capture_output=True)
    assert (r.returncode, r.stdout.decode().strip()) == (0, "OK")
    r = subprocess.run([sys.executable, str(d / "lift_check.py"), "--selftest", "--config", str(d / "S.json")], capture_output=True)
    assert (r.returncode, r.stdout.decode().strip()) == (0, "SELFTEST PASS")


