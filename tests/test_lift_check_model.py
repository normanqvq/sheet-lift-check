"""lift_check.py 按角判断时用小模型：配置、模型文件的各种坏法、记录、自检。"""

import csv
import hashlib
import json
import os
import re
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
from corner_world import Scene, render  # noqa: E402
from test_lift_check import run, write  # noqa: E402

PICTURES = ("照亮.png", "拉开.png", "没起.png")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def set_model(station, **model):
    cfg = station / "Bm.json"
    cfg.write_text(json.dumps({"corner": {"image": [2448, 2048], "model": model}}), encoding="utf-8")
    return cfg


@pytest.fixture
def station(tmp_path, film_onnx):
    """按角判断的工位文件夹（路径里有中文）：三张图、不带模型的配置 B.json、带模型的配置 Bm.json、模型文件。"""
    d = tmp_path / "工位乙"
    d.mkdir()
    write(d / "拉开.png", render(Scene(band_left=80, band_top=60)))
    write(d / "没起.png", render(Scene()))
    write(d / "照亮.png", render(Scene(band_left=110, band_top=90, layer="streaky")))
    (d / "B.json").write_text(json.dumps({"corner": {"image": [2448, 2048]}}), encoding="utf-8")
    data = film_onnx.read_bytes()
    (d / "film.onnx").write_bytes(data)
    set_model(d, file="film.onnx", sha256=digest(data))
    return d


def judge(station, picture, config="Bm.json"):
    return lift_check.check(station / "没有这张.png", station / picture, station / config)


# ======== 有模型时的结果 ======== #


def test_the_model_turns_a_lit_layer_into_ok(station):
    assert judge(station, "照亮.png", "B.json")[1]["decision"] == "unsure"
    result, detail = judge(station, "照亮.png")
    assert (result, detail["decision"], detail["model_used"]) == ("OK", "success", 1)
    assert "模型" in detail["reason"]
    assert run("--config", station / "Bm.json", station / "没起.png", station / "照亮.png")[:2] == (0, "OK")


def test_with_a_search_range_the_model_step_does_not_search_again(station, film_onnx, monkeypatch):
    import cornergap
    from test_cornergap_search import move
    dark = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
    write(station / "低处照亮.png", move(render(Scene(band_left=120, band_top=120, layer="streaky", **dark)), 20, 300))
    cfg = json.loads((ONSITE / "corner_dark_example.json").read_text(encoding="utf-8-sig"))
    (station / "D.json").write_text(json.dumps(cfg), encoding="utf-8")
    cfg["corner"]["model"] = {"file": "film.onnx", "sha256": digest(film_onnx.read_bytes())}
    (station / "Dm.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert judge(station, "低处照亮.png", "D.json")[1]["decision"] != "success"
    calls = []
    real = cornergap._judge_at
    monkeypatch.setattr(cornergap, "_judge_at", lambda *a, **k: calls.append(1) or real(*a, **k))
    result, detail = judge(station, "低处照亮.png", "Dm.json")
    assert (result, detail["decision"], detail["model_used"]) == ("OK", "success", 1)
    assert abs(detail["corner_y"] - 1220) <= 10
    # 示例配置 240 个位置：规则那一遍 240 次，模型那一步只补其中判过了、不是 success 的
    assert 240 < len(calls) < 240 + 80


def test_reason_does_not_say_rules_only_when_the_model_decided_at_another_position(station, film_onnx, monkeypatch):
    # 模型在有的位置上出了问题、在别的位置上认出了料层：结果是模型给的，原因里不能说“这一次只用了规则”。
    import cornergap
    from dataclasses import replace
    from test_cornergap_search import move
    dark = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
    write(station / "低处照亮.png", move(render(Scene(band_left=120, band_top=120, layer="streaky", **dark)), 20, 300))
    cfg = json.loads((ONSITE / "corner_dark_example.json").read_text(encoding="utf-8-sig"))
    cfg["corner"]["model"] = {"file": "film.onnx", "sha256": digest(film_onnx.read_bytes())}
    (station / "Dm.json").write_text(json.dumps(cfg), encoding="utf-8")
    real = cornergap.judge_places

    def noted(img, setup, limits, model=None, before=None, places=None):
        v, found = real(img, setup, limits, model, before, places)
        return (replace(v, model_note="模型没有用上（X：坏了）") if model is not None else v), found

    monkeypatch.setattr(cornergap, "judge_places", noted)
    result, detail = judge(station, "低处照亮.png", "Dm.json")
    assert (result, detail["model_used"]) == ("OK", 1)
    assert "有的位置上模型没有用上（X：坏了）" in detail["reason"] and "只用了规则" not in detail["reason"]


def test_the_model_does_not_change_what_the_rules_already_decide(station):
    result, detail = judge(station, "拉开.png")
    assert (result, detail["decision"], detail["model_used"]) == ("OK", "success", 0)
    result, detail = judge(station, "没起.png")
    assert (result, detail["decision"], detail["model_used"]) == ("NG", "fail", 0)


def test_the_model_file_is_looked_up_next_to_the_config(station, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert judge(station, "照亮.png")[0] == "OK"


def test_an_absolute_model_path_and_upper_case_digest_work(station):
    data = (station / "film.onnx").read_bytes()
    set_model(station, file=str(station / "film.onnx"), sha256=digest(data).upper())
    assert judge(station, "照亮.png")[0] == "OK"


# ======== 模型文件坏了：不是出错，退回只用规则 ======== #


def damage(station, how):
    path = station / "film.onnx"
    good = path.read_bytes()
    if how == "missing":
        path.unlink()
    elif how == "another file":
        path.write_bytes(good + b"\0")  # 文件被换过，配置里的 sha256 还是原来的
    elif how == "cut":
        path.write_bytes(good[: len(good) // 2])
        set_model(station, file="film.onnx", sha256=digest(good[: len(good) // 2]))  # sha256 对得上，但文件读不了
    elif how == "empty":
        path.write_bytes(b"")
        set_model(station, file="film.onnx", sha256=digest(b""))
    elif how == "a folder":
        path.unlink()
        path.mkdir()
    else:
        raise AssertionError(how)


@pytest.mark.parametrize("how", ["missing", "another file", "cut", "empty", "a folder"])
def test_a_bad_model_file_falls_back_to_the_rules(station, how):
    damage(station, how)
    for picture in PICTURES:
        plain, with_model = judge(station, picture, "B.json")[1], judge(station, picture)[1]
        for key in ("result", "decision", "gap_left", "gap_top", "corner_x", "corner_y"):
            assert with_model[key] == plain[key], (picture, key)
        assert with_model["decision"] != "error"
        assert with_model["model_used"] == 0
        if plain["decision"] == "success":
            # 规则已经判成 OK 的图根本不去读模型文件：模型坏了不该拖累它。
            assert with_model["reason"] == plain["reason"]
        else:
            assert "模型" in with_model["reason"] and "只用了规则" in with_model["reason"]
            assert with_model["reason"].startswith(plain["reason"])


def test_a_swapped_model_file_is_named_as_such(station):
    damage(station, "another file")
    assert "sha256" in judge(station, "没起.png")[1]["reason"]
    damage(station, "missing")
    assert "film.onnx" in judge(station, "没起.png")[1]["reason"]


def test_a_bad_model_never_gives_ok_from_the_command_line(station):
    damage(station, "cut")
    assert run("--config", station / "Bm.json", station / "没起.png", station / "照亮.png")[:2] == (1, "NG")
    assert run("--config", station / "Bm.json", station / "没起.png", station / "拉开.png")[:2] == (0, "OK")


# ======== 配置写错了：是出错 ======== #


@pytest.mark.parametrize(
    "model",
    [
        "film.onnx",
        {"file": "film.onnx"},
        {"sha256": "0" * 64},
        {"file": "", "sha256": "0" * 64},
        {"file": 3, "sha256": "0" * 64},
        {"file": "film.onnx", "sha256": "abc"},
        {"file": "film.onnx", "sha256": "g" * 64},
        {"file": "film.onnx", "sha256": 5},
        {"file": "film.onnx", "sha256": "0" * 64, "threshold": 0.5},
        None,
    ],
)
def test_a_model_entry_that_is_written_wrongly_is_an_error(station, model):
    cfg = station / "Bm.json"
    cfg.write_text(json.dumps({"corner": {"image": [2448, 2048], "model": model}}), encoding="utf-8")
    result, detail = judge(station, "拉开.png")
    assert result == "NG" and detail["decision"] == "error" and "model" in detail["reason"]


def test_load_corner_config_returns_the_model_entry(station):
    setup, limits, size, timeout, model, key = lift_check.load_corner_config(station / "Bm.json")
    assert key is None
    assert model == (station / "film.onnx", digest((station / "film.onnx").read_bytes()))
    assert lift_check.load_corner_config(station / "B.json")[4] is None


# ======== 记录 ======== #


def test_log_has_model_used_as_the_last_column(station):
    assert lift_check.LOG_FIELDS[-2:] == ["model_used", "paper_p"]
    assert lift_check.LOG_FIELDS[-6:-2] == ["corner_x", "corner_y", "gap_left", "gap_top"]  # 旧的列没有动
    assert run("--config", station / "Bm.json", station / "没起.png", station / "照亮.png")[:2] == (0, "OK")
    assert run("--config", station / "B.json", station / "没起.png", station / "拉开.png")[:2] == (0, "OK")
    logs = list(station.glob("lift_log_*.csv"))
    assert len(logs) == 1
    rows = list(csv.DictReader(logs[0].open(encoding="utf-8-sig")))
    assert [r["model_used"] for r in rows] == ["1", "0"]


def test_pair_mode_leaves_model_used_empty(tmp_path):
    import numpy as np

    before = np.full((240, 320), 150, np.uint8)
    write(tmp_path / "a.png", before)
    (tmp_path / "c.json").write_text(json.dumps({"roi": {"x": 100, "y": 60, "w": 80, "h": 80, "corner_x": 145, "corner_y": 100},
                                                 "direction": "any"}), encoding="utf-8")
    _, detail = lift_check.check(tmp_path / "a.png", tmp_path / "a2.png", tmp_path / "c.json")
    assert detail["model_used"] == ""


# ======== 版本和自检 ======== #


def test_version_is_this_release_in_all_three_files():
    import cornergap
    import peelcheck

    assert lift_check.VERSION == peelcheck.VERSION == cornergap.VERSION == "1.10.0"


def copy_program(folder, with_model=True):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("lift_check.py", "peelcheck.py", "cornergap.py"):
        shutil.copy(ONSITE / name, folder / name)
    if with_model:
        shutil.copy(ONSITE / "selftest_film.onnx", folder / "selftest_film.onnx")
    return folder / "lift_check.py"


def selftest(script):
    r = subprocess.run([sys.executable, str(script), "--selftest"], capture_output=True)
    return r.returncode, r.stdout.decode("utf-8", "replace").strip(), r.stderr.decode("utf-8", "replace")


def test_selftest_runs_the_shipped_model_and_compares_with_the_reference():
    assert (ONSITE / "selftest_film.onnx").stat().st_size < 1_000_000
    code, out, err = selftest(ONSITE / "lift_check.py")
    assert (code, out) == (0, "SELFTEST PASS")
    assert "自检（模型）" in err and "相差" in err


def test_selftest_fails_when_a_reference_number_is_wrong(tmp_path):
    script = copy_program(tmp_path / "程序")
    text = script.read_text(encoding="utf-8")
    block = re.search(r"MODEL_SELFTEST = \((.*?)\n\)", text, re.S)
    first = re.search(r"-?\d+\.\d+", block.group(1))
    changed = block.group(1)[: first.start()] + f"{float(first.group()) + 0.5:.4f}" + block.group(1)[first.end():]
    script.write_text(text.replace(block.group(1), changed), encoding="utf-8")
    code, out, err = selftest(script)
    assert (code, out) == (2, "SELFTEST FAIL")
    assert "自检（模型）" in err and "相差" in err


def test_selftest_without_the_model_file_passes_and_says_it_was_skipped(tmp_path):
    code, out, err = selftest(copy_program(tmp_path / "程序", with_model=False))
    assert (code, out) == (0, "SELFTEST PASS")
    assert "自检（模型）：没有做" in err


def test_selftest_with_a_damaged_model_file_fails(tmp_path):
    script = copy_program(tmp_path / "程序")
    data = (tmp_path / "程序" / "selftest_film.onnx").read_bytes()
    (tmp_path / "程序" / "selftest_film.onnx").write_bytes(data[: len(data) // 2])
    code, out, err = selftest(script)
    assert (code, out) == (2, "SELFTEST FAIL") and "自检（模型）" in err


def test_selftest_model_check_is_skipped_for_a_station_without_cornergap(tmp_path):
    script = copy_program(tmp_path / "程序")
    (tmp_path / "程序" / "cornergap.py").unlink()
    code, out, err = selftest(script)
    assert (code, out) == (0, "SELFTEST PASS")


def test_a_model_name_that_cannot_be_a_file_name_falls_back_to_the_rules(station):
    set_model(station, file="film\u0000.onnx".encode().decode("unicode_escape"), sha256="0" * 64)
    result, detail = judge(station, "照亮.png")
    assert detail["decision"] == "unsure" and "只用了规则" in detail["reason"]
    assert judge(station, "拉开.png")[0] == "OK"


def test_the_reason_names_the_folder_the_model_was_looked_for_in(station):
    damage(station, "missing")
    reason = judge(station, "没起.png")[1]["reason"]
    assert str(station) in reason and "\n" not in reason


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="这台电脑上造不出读不动的文件")
def test_a_model_file_that_cannot_be_read_in_time_does_not_stop_the_line(station, monkeypatch):
    # 模型文件所在的磁盘读不动（这里用一个没有人往里写的管道来模拟）：
    # 规则判成 OK 的图照常是 OK，而且不等；别的图等到模型自己的时限为止，给出规则的结果，不是“出错”。
    (station / "film.onnx").unlink()
    os.mkfifo(station / "film.onnx")
    monkeypatch.setattr(lift_check, "MODEL_LIMIT_S", 0.5)
    t = time.perf_counter()
    result, detail = judge(station, "拉开.png")
    assert result == "OK" and time.perf_counter() - t < 0.45
    plain = judge(station, "照亮.png", "B.json")[1]
    t = time.perf_counter()
    result, detail = judge(station, "照亮.png")
    assert 0.4 < time.perf_counter() - t < 3
    assert (result, detail["decision"], detail["model_used"]) == ("NG", plain["decision"], 0)
    assert "没有算完" in detail["reason"] and "只用了规则" in detail["reason"]
    assert detail["gap_left"] == plain["gap_left"]


def test_the_model_time_limit_is_shorter_than_the_whole_time_limit():
    assert 0 < lift_check.MODEL_LIMIT_S <= lift_check.DEFAULT_TIMEOUT_S / 2


def test_opencv_chatter_does_not_reach_standard_output(station):
    env = dict(os.environ, OPENCV_LOG_LEVEL="INFO")
    r = subprocess.run([sys.executable, str(ONSITE / "lift_check.py"), "--config", str(station / "Bm.json"),
                        str(station / "没起.png"), str(station / "照亮.png")], capture_output=True, env=env)
    assert r.stdout in (b"OK\n", b"OK\r\n")


# ---- 自检时顺便核对工位自己的模型：--selftest --config 配置文件 ----


def station_selftest(config):
    r = subprocess.run([sys.executable, str(ONSITE / "lift_check.py"), "--selftest", "--config", str(config)], capture_output=True)
    return r.returncode, r.stdout.decode("utf-8", "replace").strip(), r.stderr.decode("utf-8", "replace")


def test_selftest_with_a_config_checks_that_stations_model(station):
    code, out, err = station_selftest(station / "Bm.json")
    assert (code, out) == (0, "SELFTEST PASS")
    assert "自检（工位的模型）" in err and "film.onnx" in err and "可以用" in err
    r = subprocess.run([sys.executable, str(ONSITE / "lift_check.py"), "--config", str(station / "Bm.json"), "--selftest"],
                       capture_output=True)
    assert r.stdout.strip() == b"SELFTEST PASS"  # 两个选项的先后不要紧


@pytest.mark.parametrize("how", ["missing", "another file", "cut", "empty"])
def test_selftest_with_a_config_fails_when_that_stations_model_is_unusable(station, how):
    damage(station, how)
    code, out, err = station_selftest(station / "Bm.json")
    assert (code, out) == (2, "SELFTEST FAIL")
    assert "自检（工位的模型）" in err and "film.onnx" in err


def test_selftest_with_a_config_that_names_no_model_says_so(station):
    code, out, err = station_selftest(station / "B.json")
    assert (code, out) == (0, "SELFTEST PASS")
    assert "自检（工位的模型）" in err and "没有写 model" in err


def test_selftest_with_a_broken_config_fails(station):
    (station / "坏.json").write_text("{", encoding="utf-8")
    code, out, err = station_selftest(station / "坏.json")
    assert (code, out) == (2, "SELFTEST FAIL") and "自检（工位的模型）" in err


def test_model_step_after_the_search_elsewhere_judges_the_same_places(station, film_onnx):
    from test_cornergap_search import move
    dark = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
    write(station / "远处没起.png", move(render(Scene(**dark)), 600, -300))
    cfg = json.loads((ONSITE / "corner_dark_example.json").read_text(encoding="utf-8-sig"))
    cfg["corner"]["model"] = {"file": "film.onnx", "sha256": digest(film_onnx.read_bytes())}
    (station / "Dm.json").write_text(json.dumps(cfg), encoding="utf-8")
    result, detail = judge(station, "远处没起.png", "Dm.json")
    assert (result, detail["decision"]) == ("NG", "fail") and "另找到的" in detail["reason"]
    assert "出错" not in detail["reason"] and "只用了规则" not in detail["reason"], detail["reason"]

