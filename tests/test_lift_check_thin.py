"""lift_check.py 里的薄膜那一套（配置里写 thin）：端到端、配置检查、示例配置、出错时的去向。只用合成画面（thin_world.py）。"""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ONSITE = ROOT / "scripts" / "onsite"
sys.path.insert(0, str(ONSITE))
sys.path.insert(0, str(ROOT / "tests"))
import lift_check  # noqa: E402
from corner_world import Scene, render as render_corner  # noqa: E402
from test_lift_check import run, write  # noqa: E402
from thin_world import ThinScene, render  # noqa: E402

EXAMPLE = ONSITE / "thin_example.json"
REGION = (1232, 2032, 1040, 1840)


@pytest.fixture(scope="module")
def pictures(tmp_path_factory):
    """三张吸后图（范围是示例配置里的那一块）：皱的膜反光、膜平贴着、一个实心的亮东西。"""
    d = tmp_path_factory.mktemp("pics") / "薄膜"
    d.mkdir()
    write(d / "皱.png", render(ThinScene(seed=40, glare=((1400, 1800, 1200, 1600),))))
    write(d / "平.png", render(ThinScene(seed=41)))
    write(d / "亮块.png", render(ThinScene(seed=42, solids=(("disc", 1630, 1440, 150),))))
    return d


@pytest.fixture
def station(tmp_path, pictures):
    d = tmp_path / "工位 薄膜"
    d.mkdir()
    (d / "T.json").write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    for p in pictures.iterdir():
        shutil.copy(p, d / p.name)
    return d


def cfg_with(station, **top):
    cfg = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    cfg.update(top)
    path = station / "改过.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


# ======== 示例配置 ======== #


def test_example_config_loads_with_default_limits():
    import thinfilm

    setup, limits, timeout, size, model = lift_check.load_thin_config(EXAMPLE)
    assert setup.region == REGION and limits == thinfilm.ThinLimits() and timeout == 20 and size == (2448, 2048) and model is None


def test_configs_without_thin_are_not_thin_configs():
    assert lift_check.load_thin_config(ONSITE / "corner_example.json") is None
    assert lift_check.load_thin_config(ONSITE / "corner_dark_example.json") is None


# ======== 三种结果 ======== #


def test_three_results_through_check(station):
    cfg = station / "T.json"
    ok = lift_check.check(station / "不存在.png", station / "皱.png", cfg)
    ng = lift_check.check(station / "不存在.png", station / "平.png", cfg)
    unsure = lift_check.check(station / "不存在.png", station / "亮块.png", cfg)
    assert (ok[0], ok[1]["decision"]) == ("OK", "success")
    assert (ng[0], ng[1]["decision"]) == ("NG", "fail")
    assert (unsure[0], unsure[1]["decision"]) == ("NG", "unsure")
    for _, d in (ok, ng, unsure):
        assert d["reason"].startswith("薄膜：") and "把握" in d["reason"]
        assert d["direction"] == "thin" and list(d) == lift_check.LOG_FIELDS
        # 白膜那几套才有的列留空
        assert d["gap_left"] == d["gap_top"] == d["corner_x"] == d["model_used"] == d["pos_x"] == d["changed_frac"] == ""
    assert "规整" in unsure[1]["reason"]


def test_box_goes_into_the_blob_columns(station):
    _, d = lift_check.check(station / "不存在.png", station / "皱.png", station / "T.json")
    assert d["blob_area_px"] > 0 and d["blob_w"] > 0 and d["blob_h"] > 0
    assert 1400 - 32 <= d["blob_x"] and d["blob_x"] + d["blob_w"] <= 1800 + 32
    assert 1200 - 32 <= d["blob_y"] and d["blob_y"] + d["blob_h"] <= 1600 + 32
    _, flat = lift_check.check(station / "不存在.png", station / "平.png", station / "T.json")
    assert flat["blob_area_px"] == flat["blob_x"] == flat["blob_w"] == ""


def test_command_line_codes_and_position(station):
    cfg = station / "T.json"
    assert run("--config", cfg, station / "不存在.png", station / "皱.png")[:2] == (0, "OK")
    assert run("--config", cfg, station / "不存在.png", station / "平.png")[:2] == (1, "NG")
    assert run("--config", cfg, station / "不存在.png", station / "亮块.png")[:2] == (1, "NG")
    # 这一套不提供位置：加了 --position 也只输出 OK
    assert run("--position", "--config", cfg, station / "不存在.png", station / "皱.png")[:2] == (0, "OK")


def test_the_log_line_has_the_usual_columns(station):
    _, d = lift_check.check(station / "不存在.png", station / "皱.png", station / "T.json")
    assert lift_check.write_log(station / "T.json", d)
    rows = list(csv.DictReader(open(next(station.glob("lift_log_*.csv")), encoding="utf-8-sig", newline="")))
    assert rows[-1]["direction"] == "thin" and rows[-1]["decision"] == "success" and rows[-1]["reason"].startswith("薄膜：")


# ======== 吸前图不读 ======== #


def test_the_before_picture_is_never_opened(station, monkeypatch):
    seen = []
    real = lift_check.imread
    monkeypatch.setattr(lift_check, "imread", lambda p: seen.append(Path(str(p)).name) or real(p))
    for before in ("不存在.png", "平.png", "皱.png"):
        lift_check.check(station / before, station / "皱.png", station / "T.json")
    assert seen == ["皱.png"] * 3


# ======== 出错 ======== #


def test_an_exception_inside_judge_thin_is_unsure(station, monkeypatch):
    import thinfilm

    def boom(*a, **k):
        raise RuntimeError("坏了")

    monkeypatch.setattr(thinfilm, "judge_thin", boom)
    result, d = lift_check.check(station / "不存在.png", station / "皱.png", station / "T.json")
    assert (result, d["decision"]) == ("NG", "unsure")
    assert d["reason"].startswith("薄膜：") and "坏了" in d["reason"]


@pytest.mark.parametrize("after", ["没有这张.png", "坏的.png"])
def test_an_unreadable_after_picture_is_an_error(station, after):
    (station / "坏的.png").write_bytes(b"not a picture")
    result, d = lift_check.check(station / "不存在.png", station / after, station / "T.json")
    assert (result, d["decision"]) == ("NG", "error")
    assert run("--config", station / "T.json", station / "不存在.png", station / after)[:2] == (2, "NG")


def test_an_after_picture_of_another_size_is_an_error(station):
    write(station / "小.png", render(ThinScene(seed=41))[:1024, :1224])
    result, d = lift_check.check(station / "不存在.png", station / "小.png", station / "T.json")
    assert (result, d["decision"]) == ("NG", "error") and "2448x2048" in d["reason"] and "thin.image" in d["reason"]
    assert run("--config", station / "T.json", station / "不存在.png", station / "小.png")[:2] == (2, "NG")


@pytest.mark.parametrize("region", [[1232, 2449, 1040, 1840], [1232, 2032, 1040, 2049], [2200, 2600, 1040, 1840]])
def test_region_outside_the_image_is_a_config_error(station, region):
    cfg = cfg_with(station, thin={"image": [2448, 2048], "region": region})
    with pytest.raises(ValueError, match="thin.region"):
        lift_check.load_thin_config(cfg)
    assert run("--config", cfg, station / "不存在.png", station / "皱.png")[:2] == (2, "NG")


@pytest.mark.parametrize("top", [
    {"roi": {"x": 1, "y": 1, "w": 10, "h": 10, "corner_x": 1, "corner_y": 1}}, {"direction": "any"}, {"limits": {}},
    {"model": {}}, {"band": {}}, {"calib": {}}, {"corner": {"image": [2448, 2048]}},
])
def test_thin_with_a_white_film_section_is_a_config_error(station, top):
    cfg = cfg_with(station, **top)
    with pytest.raises(ValueError, match="thin"):
        lift_check.load_thin_config(cfg)
    result, d = lift_check.check(station / "不存在.png", station / "皱.png", cfg)
    assert (result, d["decision"]) == ("NG", "error") and "thin" in d["reason"]


@pytest.mark.parametrize("bad", [
    {"thin": {"image": [2448, 2048], "region": [1232, 2032, 1040]}}, {"thin": {"image": [2448, 2048], "region": [2032, 1232, 1040, 1840]}},
    {"thin": {"image": [2448, 2048]}}, {"thin": {"image": [2448, 2048], "region": REGION, "regoin": 1}}, {"thin": [1232, 2032, 1040, 1840]},
    {"thin": {"region": REGION}}, {"thin": {"image": [2448], "region": REGION}}, {"thin": {"image": "2448x2048", "region": REGION}},
    {"thin": {"image": [0, 2048], "region": REGION}}, {"thin": {"image": [2448, True], "region": REGION}},
    {"thin_limits": {"glare_mn": 1}}, {"thin_limits": {"solid_min": 2}}, {"thin_limits": {"edge_glare": 1.0}},
    {"thin_limits": {"bare_iqr": 0}}, {"thin_limits": {"glare_min": 10 ** 400}},
    {"thin": {"image": [2448, 2048], "region": [1232, 1500, 1040, 1840]}}, {"thin": {"image": [2448, 2048], "region": [1232, 2032, 1040, 1300]}},
    {"timeout_s": 0},
])
def test_bad_thin_configs_are_errors(station, bad):
    cfg = cfg_with(station, **bad)
    with pytest.raises(ValueError):
        lift_check.load_thin_config(cfg)
    assert run("--config", cfg, station / "不存在.png", station / "皱.png")[:2] == (2, "NG")


def test_thin_limits_are_passed_on(station):
    # glare_min 写得比这一片反光大：不再是 OK
    cfg = cfg_with(station, thin_limits={"glare_min": 2000})
    assert lift_check.check(station / "不存在.png", station / "皱.png", cfg)[0] == "NG"


# ======== 白膜那几套不受影响 ======== #


def test_white_film_corner_example_still_judges_as_before(tmp_path):
    d = tmp_path / "白膜"
    d.mkdir()
    (d / "C.json").write_text((ONSITE / "corner_example.json").read_text(encoding="utf-8"), encoding="utf-8")
    write(d / "拉开.png", render_corner(Scene(band_left=80, band_top=60)))
    write(d / "没起.png", render_corner(Scene()))
    ok = lift_check.check(d / "没起.png", d / "拉开.png", d / "C.json")
    ng = lift_check.check(d / "拉开.png", d / "没起.png", d / "C.json")
    assert (ok[0], ok[1]["decision"], ok[1]["direction"]) == ("OK", "success", "corner")
    assert (ng[0], ng[1]["decision"], ng[1]["direction"]) == ("NG", "fail", "corner")
    assert not ok[1]["reason"].startswith("薄膜")


def _folder(tmp_path, names):
    d = tmp_path / "交付"
    d.mkdir()
    for n in names:
        shutil.copy(ONSITE / n, d / n)
    return d


def test_runs_from_a_folder_with_thinfilm_next_to_it(tmp_path, pictures):
    d = _folder(tmp_path, ["lift_check.py", "peelcheck.py", "thinfilm.py", "thin_example.json"])
    r = subprocess.run([sys.executable, str(d / "lift_check.py"), "--config", str(d / "thin_example.json"),
                        str(d / "不存在.png"), str(pictures / "皱.png")], capture_output=True)
    assert (r.returncode, r.stdout.decode().strip()) == (0, "OK")


def test_thin_config_without_thinfilm_is_an_error(tmp_path, pictures):
    d = _folder(tmp_path, ["lift_check.py", "peelcheck.py", "cornergap.py", "thin_example.json"])
    r = subprocess.run([sys.executable, str(d / "lift_check.py"), "--config", str(d / "thin_example.json"),
                        str(d / "不存在.png"), str(pictures / "皱.png")], capture_output=True)
    assert (r.returncode, r.stdout.decode().strip()) == (2, "NG")
    assert "thinfilm.py" in r.stderr.decode("utf-8", "replace")


def test_selftest_still_passes_with_thinfilm_present():
    code, out, err = run("--selftest")
    assert code == 0 and "SELFTEST PASS" in out
    # 不带薄膜的配置时不走薄膜那一套
    assert "薄膜" not in err


def test_selftest_with_a_thin_config_runs_the_thin_check():
    code, out, err = run("--selftest", "--config", EXAMPLE)
    assert (code, out) == (0, "SELFTEST PASS")
    assert "自检（薄膜）" in err and "通过" in err
    # 平的一块要正好走到 fail（不只是“不是 success”），有反光的一块是 success；用的是默认门限
    assert "平的一块 -> fail（" in err and "-> success（" in err and "默认门限" in err


def test_selftest_with_a_thin_config_fails_when_the_fail_path_is_broken(tmp_path):
    # 平的一块判成 unsure 也不算通过：自检要把 fail 那条路走到
    d = _folder(tmp_path, ["lift_check.py", "peelcheck.py", "cornergap.py", "thin_example.json"])
    text = (ONSITE / "thinfilm.py").read_text(encoding="utf-8")
    rule = "    if g_all <= lim.quiet_glare and b <= lim.quiet_bare and fl >= lim.flat_frac:"
    assert text.count(rule) == 1
    (d / "thinfilm.py").write_text(text.replace(rule, "    if False:"), encoding="utf-8")
    code, out, err = _selftest_in(d, d / "thin_example.json")
    assert (code, out) == (2, "SELFTEST FAIL") and "平的一块 -> unsure" in err and "不对" in err


def _selftest_in(folder, cfg):
    r = subprocess.run([sys.executable, str(folder / "lift_check.py"), "--selftest", "--config", str(cfg)], capture_output=True)
    return r.returncode, r.stdout.decode().strip(), r.stderr.decode("utf-8", "replace")


def test_selftest_with_a_thin_config_fails_without_thinfilm(tmp_path):
    d = _folder(tmp_path, ["lift_check.py", "peelcheck.py", "cornergap.py", "thin_example.json"])
    code, out, err = _selftest_in(d, d / "thin_example.json")
    assert (code, out) == (2, "SELFTEST FAIL") and "thinfilm.py" in err


def test_selftest_with_a_thin_config_fails_with_another_thinfilm_version(tmp_path):
    d = _folder(tmp_path, ["lift_check.py", "peelcheck.py", "cornergap.py", "thin_example.json"])
    text = (ONSITE / "thinfilm.py").read_text(encoding="utf-8")
    (d / "thinfilm.py").write_text(text.replace(f'VERSION = "{lift_check.VERSION}"', 'VERSION = "1.8.9"'), encoding="utf-8")
    code, out, err = _selftest_in(d, d / "thin_example.json")
    assert (code, out) == (2, "SELFTEST FAIL") and "1.8.9" in err
    r = subprocess.run([sys.executable, str(d / "lift_check.py"), "--config", str(d / "thin_example.json"),
                        str(d / "不存在.png"), str(d / "thin_example.json")], capture_output=True)
    assert (r.returncode, r.stdout.decode().strip()) == (2, "NG") and "1.8.9" in r.stderr.decode("utf-8", "replace")


@pytest.mark.parametrize("broken", ["always_success", "never_success"])
def test_selftest_with_a_thin_config_fails_when_thinfilm_judges_wrongly(tmp_path, broken):
    # 同一版、能加载，但判错了：自检要真的看两块图的结果
    d = _folder(tmp_path, ["lift_check.py", "peelcheck.py", "cornergap.py", "thin_example.json"])
    text = (ONSITE / "thinfilm.py").read_text(encoding="utf-8")
    rule = "    if g >= lim.glare_min or b >= lim.bare_min:"
    assert text.count(rule) == 1
    text = text.replace(rule, "    if True:" if broken == "always_success" else "    if False:")
    (d / "thinfilm.py").write_text(text, encoding="utf-8")
    code, out, err = _selftest_in(d, d / "thin_example.json")
    assert (code, out) == (2, "SELFTEST FAIL") and "不对" in err


def test_version_mismatch_is_an_error(station, monkeypatch):
    import thinfilm

    monkeypatch.setattr(thinfilm, "VERSION", "0.0.1")
    result, d = lift_check.check(station / "不存在.png", station / "皱.png", station / "T.json")
    assert (result, d["decision"]) == ("NG", "error") and "0.0.1" in d["reason"]


def test_version_is_the_same_in_all_four_files():
    import cornergap
    import peelcheck
    import thinfilm

    assert lift_check.VERSION == peelcheck.VERSION == cornergap.VERSION == thinfilm.VERSION == "1.10.0"


def test_thin_timeout_is_honoured_by_main(station):
    import os as _os

    if not hasattr(_os, "mkfifo"):
        pytest.skip("no named pipes on this system")
    fifo = station / "stuck.png"
    _os.mkfifo(fifo)  # 读它会一直卡住，像网络盘卡住一样
    cfg = cfg_with(station, timeout_s=1)
    t0 = __import__("time").perf_counter()
    r = subprocess.run([sys.executable, str(ONSITE / "lift_check.py"), "--config", str(cfg), str(station / "不存在.png"), str(fifo)],
                       capture_output=True, timeout=20)
    took = __import__("time").perf_counter() - t0
    assert r.returncode == 2 and r.stdout.strip() == b"NG" and "超过 1 秒".encode() in r.stderr
    # 按配置里的 1 秒，不是默认的 20 秒
    assert took < 10


# ======== 范围贴着料片的边、角：没起来的怎么都不能是 OK ======== #


def _edge_scene(seed: int):
    rng = np.random.default_rng(3000 + seed)
    size = int(rng.integers(400, 900))
    x0, y0 = int(rng.integers(200, 2448 - size - 200)), int(rng.integers(200, 2048 - size - 200))
    region = (x0, x0 + size, y0, y0 + size)
    # 料片的边落在范围外面一点到范围里面一点（-40 到 +40 个像素），一条边或者两条边（角）
    sx0, sx1, sy0, sy1 = 0, 2448, 0, 2048
    sides = rng.choice(["left", "right", "top", "bottom"], size=int(rng.integers(1, 3)), replace=False)
    for side in sides:
        d = int(rng.integers(-40, 41))
        if side == "left":
            sx0 = x0 + d
        elif side == "right":
            sx1 = x0 + size - d
        elif side == "top":
            sy0 = y0 + d
        else:
            sy1 = y0 + size - d
    scene = ThinScene(seed=seed, sheet=(sx0, sx1, sy0, sy1), gain=float(rng.uniform(0.8, 1.2)),
                      light_angle=float(rng.uniform(0, 360)), background_low=int(rng.choice([255, 245, 235])))
    return scene, region, list(sides)


@pytest.mark.parametrize("seed", range(16))
def test_regions_touching_the_sheet_edge_are_never_ok(tmp_path, seed):
    scene, region, sides = _edge_scene(seed)
    write(tmp_path / "后.png", render(scene))
    (tmp_path / "C.json").write_text(json.dumps({"thin": {"image": [2448, 2048], "region": list(region)}}), encoding="utf-8")
    result, d = lift_check.check(tmp_path / "前.png", tmp_path / "后.png", tmp_path / "C.json")
    assert result == "NG", (scene, region, sides, d["reason"])


