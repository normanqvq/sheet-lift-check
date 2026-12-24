"""The single-call entry point: two pictures in, OK or NG out."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "onsite"))
sys.path.insert(0, str(ROOT / "tests"))
import lift_check  # noqa: E402
from test_peelcheck import ROI, nozzle_scene, scene  # noqa: E402

SCRIPT = str(ROOT / "scripts" / "onsite" / "lift_check.py")


def write(path, img):
    cv2.imencode(path.suffix, img)[1].tofile(str(path))


@pytest.fixture
def station(tmp_path):
    """A station folder with a config and pictures, under a path with Chinese characters."""
    d = tmp_path / "工位甲"
    d.mkdir()
    rng = np.random.default_rng(0)
    b, lifted = scene(rng, peeled_px=70)
    _, flat = scene(rng, peeled_px=0)
    _, small = scene(rng, peeled_px=30)
    for name, img in (("吸前.png", b), ("起来.png", lifted), ("没起.bmp", flat), ("一点.png", small)):
        write(d / name, img)
    cfg = {"roi": dict(x=ROI.x, y=ROI.y, w=ROI.w, h=ROI.h, corner_x=ROI.corner_x, corner_y=ROI.corner_y),
           "direction": "any"}
    (d / "A.json").write_text(json.dumps(cfg), encoding="utf-8")
    return d


def run(*args):
    r = subprocess.run([sys.executable, SCRIPT, *map(str, args)], capture_output=True)
    return r.returncode, r.stdout.decode("utf-8", "replace").strip(), r.stderr.decode("utf-8", "replace")


def test_lifted_is_ok_and_everything_else_is_ng(station):
    cfg = station / "A.json"
    assert run("--config", cfg, station / "吸前.png", station / "起来.png")[:2] == (0, "OK")
    assert run("--config", cfg, station / "吸前.png", station / "没起.bmp")[:2] == (1, "NG")
    assert run("--config", cfg, station / "吸前.png", station / "一点.png")[:2] == (1, "NG")  # unsure counts as NG


def test_stdout_is_exactly_one_line(station):
    for after in ("起来.png", "没起.bmp", "不存在.png"):
        r = subprocess.run([sys.executable, SCRIPT, "--config", str(station / "A.json"), str(station / "吸前.png"),
                            str(station / after)], capture_output=True)
        assert r.stdout in (b"OK\n", b"NG\n", b"OK\r\n", b"NG\r\n")


@pytest.mark.parametrize("breakage", ["missing_after", "empty_after", "garbage_after", "missing_config", "bad_json",
                                      "no_roi", "roi_outside", "size_mismatch", "unknown_limit", "bad_direction"])
def test_every_failure_is_ng_with_a_reason(station, breakage):
    cfg, before, after = station / "A.json", station / "吸前.png", station / "起来.png"
    if breakage == "missing_after":
        after = station / "nope.png"
    elif breakage == "empty_after":
        after = station / "empty.png"
        after.write_bytes(b"")
    elif breakage == "garbage_after":
        after = station / "bad.png"
        after.write_bytes(b"not a picture")
    elif breakage == "missing_config":
        cfg = station / "nope.json"
    elif breakage == "bad_json":
        cfg.write_text("{", encoding="utf-8")
    elif breakage == "no_roi":
        cfg.write_text("{}", encoding="utf-8")
    elif breakage == "roi_outside":
        cfg.write_text(json.dumps({"roi": dict(x=300, y=200, w=80, h=80, corner_x=300, corner_y=200)}), encoding="utf-8")
    elif breakage == "size_mismatch":
        after = station / "big.png"
        write(after, np.zeros((480, 640), np.uint8))
    elif breakage == "unknown_limit":
        c = json.loads(cfg.read_text(encoding="utf-8"))
        c["limits"] = {"ok_changed_fraction": 0.01}  # misspelt: must not run silently with defaults
        cfg.write_text(json.dumps(c), encoding="utf-8")
    elif breakage == "bad_direction":
        c = json.loads(cfg.read_text(encoding="utf-8"))
        c["direction"] = "up"
        cfg.write_text(json.dumps(c), encoding="utf-8")
    code, out, err = run("--config", cfg, before, after)
    assert (code, out) == (2, "NG")  # 2 = the program could not judge; retrying will not help
    assert err.strip() and "Traceback" not in err
    result, detail = lift_check.check(before, after, cfg)
    assert result == "NG" and detail["decision"] == "error" and detail["reason"]


@pytest.mark.parametrize("argv", [[], ["a.png"], ["a.png", "b.png"], ["--config"], ["--config", "c.json", "a.png"],
                                  ["--config", "c.json", "a.png", "b.png", "c.png"]])
def test_wrong_usage_is_ng_not_a_traceback(argv):
    code, out, err = run(*argv)
    assert (code, out) == (2, "NG") and "用法" in err and "Traceback" not in err


def test_config_limits_and_direction_are_applied(station):
    cfg = station / "A.json"
    c = json.loads(cfg.read_text(encoding="utf-8"))
    before, small = station / "吸前.png", station / "一点.png"
    c["limits"] = {"ok_changed_frac": 0.05}  # loosened: the small lift now passes
    cfg.write_text(json.dumps(c), encoding="utf-8")
    assert lift_check.check(before, small, cfg)[0] == "OK"
    c["direction"] = "brighter"  # the lifted corner is darker than the film: nothing gets brighter
    cfg.write_text(json.dumps(c), encoding="utf-8")
    result, detail = lift_check.check(before, station / "起来.png", cfg)
    assert result == "NG" and detail["direction"] == "brighter" and detail["changed_frac"] == 0.0


def test_brighter_config_accepts_a_bright_fold_next_to_the_nozzle(tmp_path):
    rng = np.random.default_rng(5)
    b, tent = nozzle_scene(rng, tent=True)
    _, plain = nozzle_scene(rng, tent=False)
    for name, img in (("b.png", b), ("tent.png", tent), ("plain.png", plain)):
        write(tmp_path / name, img)
    cfg = tmp_path / "B.json"
    cfg.write_text(json.dumps({"roi": dict(x=100, y=60, w=80, h=80, corner_x=145, corner_y=100), "direction": "brighter",
                               "limits": {"ok_changed_frac": 0.03, "ok_compactness": 0.5}}), encoding="utf-8")
    assert lift_check.check(tmp_path / "b.png", tmp_path / "tent.png", cfg)[0] == "OK"
    assert lift_check.check(tmp_path / "b.png", tmp_path / "plain.png", cfg)[0] == "NG"


def test_each_call_appends_one_log_row(station):
    cfg = station / "A.json"
    run("--config", cfg, station / "吸前.png", station / "起来.png")
    run("--config", cfg, station / "吸前.png", station / "没起.bmp")
    run("--config", cfg, station / "吸前.png", station / "nope.png")
    logs = sorted(station.glob("lift_log_*.csv"))
    assert len(logs) == 1 and logs[0].name[9:15].isdigit()  # one file per month
    rows = list(csv.DictReader(open(logs[0], encoding="utf-8-sig", newline="")))
    assert [r["result"] for r in rows] == ["OK", "NG", "NG"]
    assert [r["decision"] for r in rows] == ["success", "fail", "error"]
    assert rows[0]["after"] == "起来.png" and float(rows[0]["changed_frac"]) > 0.2 and int(rows[0]["blob_area_px"]) > 2000
    assert rows[2]["reason"] and rows[2]["changed_frac"] == ""
    assert {r["config"] for r in rows} == {"A.json"} and all(r["version"] == lift_check.VERSION for r in rows)
    assert all(r["elapsed_ms"].isdigit() for r in rows) and rows[0]["gain_known"] == "1"


def month_log(folder, suffix=""):
    import datetime

    return folder / f"lift_log_{datetime.datetime.now():%Y%m}{suffix}.csv"


def test_result_survives_a_log_that_cannot_be_written(station):
    month_log(station).mkdir()  # a folder where the log file should be: like a file locked by Excel
    args = ("--config", station / "A.json", station / "吸前.png", station / "起来.png")
    assert run(*args)[:2] == (0, "OK")
    rows = list(csv.DictReader(open(month_log(station, "_b"), encoding="utf-8-sig", newline="")))
    assert [r["result"] for r in rows] == ["OK"]  # the row went to the second file instead of being lost
    month_log(station, "_b").unlink()
    month_log(station, "_b").mkdir()
    for tail in ("_v2", "_v2_b", "_v3", "_v3_b", "_v4", "_v4_b", "_v5", "_v5_b", "_v6", "_v6_b"):
        month_log(station, tail).mkdir()  # all twelve unusable
    code, out, err = run(*args)
    assert (code, out) == (0, "OK") and "没有写进" in err


def test_pick_roi_output_can_be_used_as_the_roi(station):
    roi = dict(x=100.0, y=60.0, w=80.0, h=80.0, corner_x=100.0, corner_y=60.0, image_w=320, image_h=240, channels=1)
    (station / "A.json").write_text(json.dumps({"roi": roi, "direction": "any"}), encoding="utf-8-sig")  # floats, extra keys, BOM
    assert lift_check.check(station / "吸前.png", station / "起来.png", station / "A.json")[0] == "OK"


# --- more cases ---------------------------------------------------------


def set_cfg(station, **change):
    cfg = station / "A.json"
    c = json.loads(cfg.read_text(encoding="utf-8"))
    c.update(change)
    cfg.write_text(json.dumps(c), encoding="utf-8")
    return cfg


@pytest.mark.parametrize("change", [
    {"directon": "brighter"}, {"Direction": "brighter"}, {"limit": {"ok_changed_frac": 0.5}}, {"limits": []},
    {"limits": {"max_glare_frac": float("nan")}}, {"limits": {"max_gain_dev": float("inf")}},
    {"limits": {"max_changed_frac": True}}, {"limits": {"max_hidden_frac": "nan"}},
    {"limits": {"ok_changed_frac": -1, "fail_changed_frac": -1}}, {"limits": {"ok_corner_dist": 99}},
    {"limits": {"ok_changed_frac": 0.01}}, {"timeout_s": 0}, {"timeout_s": "20"}, {"roi": [1, 2, 3, 4]},
    {"roi": {"x": float("nan"), "y": 60, "w": 80, "h": 80, "corner_x": 100, "corner_y": 60}},
])
def test_config_mistakes_are_refused_never_run_with_defaults(station, change):
    cfg = set_cfg(station, **change)
    for after in ("起来.png", "没起.bmp"):
        code, out, err = run("--config", cfg, station / "吸前.png", station / after)
        assert (code, out) == (2, "NG") and err.strip()


def test_misspelt_direction_cannot_let_the_nozzle_pass(tmp_path):
    rng = np.random.default_rng(6)
    b, plain = nozzle_scene(rng, tent=False)
    write(tmp_path / "b.png", b)
    write(tmp_path / "plain.png", plain)
    roi = dict(x=100, y=60, w=80, h=80, corner_x=145, corner_y=100)
    cfg = tmp_path / "B.json"
    cfg.write_text(json.dumps({"roi": roi, "directon": "brighter"}), encoding="utf-8")
    assert lift_check.check(tmp_path / "b.png", tmp_path / "plain.png", cfg) [0] == "NG"
    cfg.write_text(json.dumps({"roi": roi}), encoding="utf-8")  # direction left out: refused as well, never "any" by default
    result, detail = lift_check.check(tmp_path / "b.png", tmp_path / "plain.png", cfg)
    assert result == "NG" and detail["decision"] == "error" and "direction" in detail["reason"]
    cfg.write_text(json.dumps({"roi": roi, "direction": "any"}), encoding="utf-8")  # why: counted both ways the nozzle passes
    assert lift_check.check(tmp_path / "b.png", tmp_path / "plain.png", cfg)[0] == "OK"


def test_same_file_twice_is_an_error(station):
    code, out, err = run("--config", station / "A.json", station / "起来.png", station / "起来.png")
    assert (code, out) == (2, "NG") and "同一个文件" in err


def test_lighting_that_cannot_be_measured_is_ng_and_logged(tmp_path):
    before = np.full((240, 320), 12, np.uint8)
    before[60:100, 100:140] = 120
    after = before.copy()
    after[60:100, 100:140] = 150
    write(tmp_path / "b.png", before)
    write(tmp_path / "a.png", after)
    cfg = tmp_path / "A.json"
    cfg.write_text(json.dumps({"roi": dict(x=ROI.x, y=ROI.y, w=ROI.w, h=ROI.h, corner_x=100, corner_y=60),
                               "direction": "any", "limits": {"ok_changed_frac": 0.2}}), encoding="utf-8")
    code, out, err = run("--config", cfg, tmp_path / "b.png", tmp_path / "a.png")
    assert (code, out) == (1, "NG") and "光照" in err
    row = list(csv.DictReader(open(month_log(tmp_path), encoding="utf-8-sig", newline="")))[0]
    assert row["gain_known"] == "0" and row["decision"] == "unsure"


def test_closed_stderr_does_not_change_the_result(station):
    code = ("import sys, runpy; sys.stderr = None; sys.argv = %r; runpy.run_path(%r, run_name='__main__')"
            % (["lift_check.py", "--config", str(station / "A.json"), str(station / "吸前.png"), str(station / "起来.png")], SCRIPT))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert r.returncode == 0 and r.stdout.strip() == b"OK"


def test_missing_libraries_still_give_one_ng_line(station, tmp_path):
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "lift_check.py").write_bytes(Path(SCRIPT).read_bytes())  # no peelcheck.py next to it
    r = subprocess.run([sys.executable, str(lone / "lift_check.py"), "--config", str(station / "A.json"),
                        str(station / "吸前.png"), str(station / "起来.png")], capture_output=True)
    assert r.returncode == 2 and r.stdout.strip() == b"NG" and b"peelcheck" in r.stderr


def test_a_picture_that_never_arrives_times_out_with_ng(station):
    import os as _os

    if not hasattr(_os, "mkfifo"):
        pytest.skip("no named pipes on this system")
    fifo = station / "stuck.png"
    _os.mkfifo(fifo)  # reading it blocks for ever, like a stalled network share
    cfg = set_cfg(station, timeout_s=1)
    r = subprocess.run([sys.executable, SCRIPT, "--config", str(cfg), str(station / "吸前.png"), str(fifo)],
                       capture_output=True, timeout=20)
    assert r.returncode == 2 and r.stdout.strip() == b"NG" and "超过".encode() in r.stderr


def test_picture_still_being_written_is_retried(station, monkeypatch):
    target = station / "late.png"
    good = (station / "起来.png").read_bytes()
    calls = {"n": 0}
    cv2_, np_, _ = lift_check._modules()
    real = np_.fromfile

    def flaky(path, dtype):
        if str(path) == str(target):
            calls["n"] += 1
            if calls["n"] < 3:
                return np_.frombuffer(good[: len(good) // 2], dtype=dtype)  # half a file
            return np_.frombuffer(good, dtype=dtype)
        return real(path, dtype=dtype)

    monkeypatch.setattr(np_, "fromfile", flaky)
    monkeypatch.setattr(lift_check, "READ_WAIT_S", 0.01)
    target.write_bytes(good)
    assert lift_check.check(station / "吸前.png", target, station / "A.json")[0] == "OK" and calls["n"] == 3


def test_only_one_result_line_even_if_something_fails_after_it(station, monkeypatch, capsys):
    monkeypatch.setattr(lift_check, "_SENT", {"line": None, "code": 2})
    monkeypatch.setattr(lift_check, "_log_in_background", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    monkeypatch.setattr(sys, "argv", ["lift_check.py", "--config", str(station / "A.json"), str(station / "吸前.png"),
                                      str(station / "起来.png")])
    assert lift_check.run() == 0  # the OK that was already sent stands, with its exit code
    assert capsys.readouterr().out == "OK\n"


def test_two_first_writers_leave_one_header(tmp_path):
    import threading

    cfg = tmp_path / "A.json"
    cfg.write_text("{}")
    for trial in range(40):  # the race is rare: repeat it
        log = month_log(tmp_path)
        if log.exists():
            log.unlink()
        rows = [dict.fromkeys(lift_check.LOG_FIELDS, "x") for _ in range(8)]
        ts = [threading.Thread(target=lift_check.write_log, args=(cfg, r)) for r in rows]
        [t.start() for t in ts]
        [t.join() for t in ts]
        text = log.read_text(encoding="utf-8-sig")
        assert text.startswith("time,version,config") and text.count("time,version,config") == 1, trial
        assert len(text.splitlines()) == 9, trial  # no row lost under the header
        assert not list(tmp_path.glob("*.tmp")), trial


def test_version_and_selftest():
    assert run("--version")[:2] == (0, lift_check.VERSION)
    code, out, err = run("--selftest")
    assert (code, out) == (0, "SELFTEST PASS") and "自检" in err


def test_error_detail_has_every_field(station):
    _, detail = lift_check.check(station / "吸前.png", station / "nope.png", station / "A.json")
    assert list(detail) == lift_check.LOG_FIELDS and detail["direction"] == "any" and detail["changed_frac"] == ""


def test_pictures_of_another_size_than_the_box_was_marked_on_are_an_error(station):
    roi = dict(x=ROI.x, y=ROI.y, w=ROI.w, h=ROI.h, corner_x=100, corner_y=60, image_w=640, image_h=480)
    cfg = set_cfg(station, roi=roi)  # the 320x240 pictures still contain the box, so only the size check can catch it
    code, out, err = run("--config", cfg, station / "吸前.png", station / "起来.png")
    assert (code, out) == (2, "NG") and "640x480" in err
    roi.update(image_w=320, image_h=240)
    assert run("--config", set_cfg(station, roi=roi), station / "吸前.png", station / "起来.png")[:2] == (0, "OK")


def test_a_config_that_never_arrives_times_out_with_ng(station):
    import os as _os

    if not hasattr(_os, "mkfifo"):
        pytest.skip("no named pipes on this system")
    fifo = station / "stuck.json"
    _os.mkfifo(fifo)
    lone = station / "fast"
    lone.mkdir()
    src = Path(SCRIPT).read_text(encoding="utf-8").replace("DEFAULT_TIMEOUT_S = 20.0", "DEFAULT_TIMEOUT_S = 1.0")
    (lone / "lift_check.py").write_text(src, encoding="utf-8")
    (lone / "peelcheck.py").write_bytes((Path(SCRIPT).parent / "peelcheck.py").read_bytes())
    r = subprocess.run([sys.executable, str(lone / "lift_check.py"), "--config", str(fifo), str(station / "吸前.png"),
                        str(station / "起来.png")], capture_output=True, timeout=20)
    assert r.returncode == 2 and r.stdout.strip() == b"NG"


def test_many_processes_appending_at_once_lose_no_row(station):
    cfg = station / "A.json"
    cmd = [sys.executable, SCRIPT, "--config", str(cfg), str(station / "吸前.png"), str(station / "起来.png")]
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) for _ in range(12)]
    assert all(p.communicate()[0].strip() == b"OK" for p in procs)
    rows = list(csv.DictReader(open(month_log(station), encoding="utf-8-sig", newline="")))
    assert len(rows) == 12 and all(r["result"] == "OK" and r["after"] == "起来.png" for r in rows)


def model_cfg(station, threshold, w=(0.0, 0.0, 0.0, 0.0), b=0.0, **change):
    cfg = json.loads((station / "A.json").read_text(encoding="utf-8"))
    cfg["model"] = {"type": "logreg", "features": list(lift_check._modules()[2].FEATURE_NAMES), "direction": "any",
                    "roi": [ROI.x, ROI.y, ROI.w, ROI.h, float(ROI.corner_x), float(ROI.corner_y)], "mean": [0, 0, 0, 0],
                    "std": [1, 1, 1, 1], "w": list(w), "b": b, "threshold": threshold}
    cfg["model"].update(change)
    out = station / "Am.json"
    out.write_text(json.dumps(cfg), encoding="utf-8")
    return out


def test_default_output_is_unchanged_and_position_is_opt_in(station):
    cfg = station / "A.json"
    assert run("--config", cfg, station / "吸前.png", station / "起来.png")[:2] == (0, "OK")
    code, out, _ = run("--position", "--config", cfg, station / "吸前.png", station / "起来.png")
    word, x, y = out.split()
    assert code == 0 and word == "OK"
    assert ROI.x <= float(x) <= ROI.x + ROI.w and ROI.y <= float(y) <= ROI.y + ROI.h
    # the flag may stand anywhere; NG stays a bare NG
    assert run("--config", cfg, station / "吸前.png", station / "没起.bmp", "--position")[:2] == (1, "NG")


def test_position_is_a_point_on_the_lifted_area(station):
    _, d = lift_check.check(station / "吸前.png", station / "起来.png", station / "A.json")
    assert d["blob_x"] <= d["pos_x"] <= d["blob_x"] + d["blob_w"] and d["blob_y"] <= d["pos_y"] <= d["blob_y"] + d["blob_h"]
    # an L-shaped fold: its centroid lies off the fold, the reported point must not
    pc = lift_check._modules()[2]
    b = np.full((240, 320), 60, np.uint8)
    b[:40] = 150  # a brighter band outside the box so the lighting can be measured
    a = b.copy()
    a[90:100, 110:170] = 230
    a[90:150, 110:120] = 230
    roi = pc.Roi(100, 80, 80, 80, 140.0, 120.0)
    f = pc.features(b, a, roi, direction="brighter")
    assert a[int(round(f.blob_cy)), int(round(f.blob_cx))] != 230  # the centroid is not on the fold
    assert a[int(f.blob_iy), int(f.blob_ix)] == 230
    assert roi.x <= f.blob_ix < roi.x + roi.w and roi.y <= f.blob_iy < roi.y + roi.h
    _, d = lift_check.check(station / "吸前.png", station / "nope.png", station / "A.json")
    assert d["pos_x"] == "" and d["model_p"] == ""


def test_classifier_can_veto_a_rule_success_but_never_grant_one(station):
    # score 0.5 everywhere: above a 0.4 threshold, below a 0.9 threshold
    passes, vetoes = model_cfg(station, 0.5), None
    assert run("--config", passes, station / "吸前.png", station / "起来.png")[:2] == (0, "OK")
    vetoes = model_cfg(station, 0.9)
    code, out, err = run("--config", vetoes, station / "吸前.png", station / "起来.png")
    assert (code, out) == (1, "NG") and "分类器" in err
    # a classifier that says yes to everything does not turn a flat film into OK
    yes = model_cfg(station, 0.5, b=50.0)
    assert run("--config", yes, station / "吸前.png", station / "没起.bmp")[:2] == (1, "NG")
    assert run("--config", yes, station / "吸前.png", station / "一点.png")[1] == "NG"
    with open(next(station.glob("lift_log_*.csv")), encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["model_p"] for r in rows[:2]] == ["0.5", "0.5"] and rows[0]["pos_x"] != ""


@pytest.mark.parametrize("change", [{"threshold": 0}, {"threshold": 1}, {"threshold": "0.5"}, {"w": [0, 0, 0]},
                                    {"threshold": 0.3}, {"direction": "brighter"}, {"roi": [ROI.x + 1, ROI.y, ROI.w, ROI.h, float(ROI.corner_x), float(ROI.corner_y)]},
                                    {"roi": [ROI.x, ROI.y, ROI.w, ROI.h, float(ROI.corner_x) + 1, float(ROI.corner_y)]},
                                    {"std": [1, 1, 0, 1]}, {"type": "cnn"}, {"features": ["changed_frac"]},
                                    {"b": float("nan")}, {"extra": 1}, {"mean": None}])
def test_a_broken_model_is_refused_not_ignored(station, change):
    change = dict(change)
    cfg = model_cfg(station, change.pop("threshold", 0.6), **change)
    code, out, err = run("--config", cfg, station / "吸前.png", station / "起来.png")
    assert (code, out) == (2, "NG") and "model" in err


def test_model_written_by_peelcheck_round_trips(station):
    pc = lift_check._modules()[2]
    rng = np.random.default_rng(5)
    rows, labels = [], []
    for i in range(30):
        b, a = scene(rng, peeled_px=70 if i % 2 else 0)
        rows.append(pc.features(b, a, ROI))
        labels.append(bool(i % 2))
    m = pc.fit_logreg(rows, labels)
    p = m.prob(rows)
    thr = pc.pick_threshold(p, labels)
    assert thr >= 0.5 and thr > max(q for q, y in zip(p, labels) if not y)
    d = json.loads(json.dumps(pc.logreg_to_dict(m, thr, "any", ROI)))
    m2, thr2 = pc.logreg_from_dict(d, "any", ROI)
    assert thr2 == thr and np.allclose(m2.prob(rows), p)
    with pytest.raises(pc.PeelCheckError):
        pc.pick_threshold(p[:3], [True, True, True])


def test_a_log_file_made_by_the_older_version_is_left_alone(station):
    old = month_log(station)
    old_head = ",".join(lift_check.LOG_FIELDS[:-6])
    old.write_bytes((old_head + "\r\n").encode("utf-8-sig") + b"an old row\r\n")
    before = old.read_bytes()
    args = ("--config", station / "A.json", station / "吸前.png", station / "起来.png")
    assert run(*args)[:2] == (0, "OK")
    assert run(*args)[:2] == (0, "OK")
    assert old.read_bytes() == before  # no 29-field rows under a 24-column header
    with open(month_log(station, "_v2"), encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2 and None not in rows[0] and rows[0]["pos_x"] != ""
    assert not month_log(station, "_b").exists()


def test_threshold_is_refused_when_a_non_success_scores_like_a_success():
    pc = lift_check._modules()[2]
    with pytest.raises(pc.PeelCheckError):
        pc.pick_threshold([0.9, 0.99, 0.2], [True, False, False])
    assert pc.pick_threshold([0.9, 0.6, 0.2], [True, False, False], margin=0) > 0.6
    assert pc.pick_threshold([0.9, 0.1], [True, False]) == 0.55


def test_stale_or_misplaced_config_parts_stop_the_line(station):
    cfg = json.loads((station / "A.json").read_text(encoding="utf-8"))
    key = [ROI.x, ROI.y, ROI.w, ROI.h, float(ROI.corner_x), float(ROI.corner_y)]
    args = (station / "吸前.png", station / "起来.png")

    def write_cfg(c, raw=None):
        (station / "T.json").write_bytes(raw if raw is not None else json.dumps(c, ensure_ascii=False).encode("utf-8"))
        return run("--config", station / "T.json", *args)

    assert write_cfg({**cfg, "calib": {"direction": "any", "roi": key}})[:2] == (0, "OK")
    code, out, err = write_cfg({**cfg, "calib": {"direction": "brighter", "roi": key}})
    assert (code, out) == (2, "NG") and "run_folder" in err
    assert write_cfg({**cfg, "calib": {"direction": "any", "roi": key[:4] + [key[4] + 2, key[5]]}})[:2] == (2, "NG")
    assert write_cfg({**cfg, "calib": {"direction": "any"}})[:2] == (2, "NG")
    # limits or model pasted inside the roi braces must not be silently dropped
    code, out, err = write_cfg({**cfg, "roi": {**cfg["roi"], "limits": {"ok_changed_frac": 0.9}}})
    assert (code, out) == (2, "NG") and "roi" in err
    assert write_cfg({**cfg, "roi": {**cfg["roi"], "image_w": 320, "image_h": 240, "channels": 1}})[:2] == (0, "OK")
    # saved by Notepad as GBK: a readable reason, not a codec traceback
    code, out, err = write_cfg(None, raw=json.dumps({**cfg, "note": "工位甲 白膜"}, ensure_ascii=False).encode("gbk"))
    assert (code, out) == (2, "NG") and "UTF-8" in err and "codec" not in err


def test_the_two_program_files_must_be_the_same_version(station, tmp_path):
    import shutil

    mixed = tmp_path / "mixed"
    mixed.mkdir()
    shutil.copy(SCRIPT, mixed / "lift_check.py")
    text = (ROOT / "scripts" / "onsite" / "peelcheck.py").read_text(encoding="utf-8")
    (mixed / "peelcheck.py").write_text(text.replace(f'VERSION = "{lift_check.VERSION}"', 'VERSION = "0.9.0"'), encoding="utf-8")
    r = subprocess.run([sys.executable, str(mixed / "lift_check.py"), "--config", str(station / "A.json"),
                        str(station / "吸前.png"), str(station / "起来.png")], capture_output=True)
    assert (r.returncode, r.stdout.strip()) == (2, b"NG") and "同一版" in r.stderr.decode("utf-8", "replace")
    assert lift_check._modules()[2].VERSION == lift_check.VERSION


def test_position_on_a_long_thin_fold_is_near_its_middle_and_steady():
    pc = lift_check._modules()[2]
    rng = np.random.default_rng(1)
    roi = pc.Roi(60, 60, 200, 120, 160.0, 120.0)
    xs = []
    for _ in range(8):
        b = np.clip(60 + rng.normal(0, 2, (240, 320)), 0, 255).astype(np.uint8)
        b[:40] = 150
        a = np.clip(b.astype(float) + rng.normal(0, 2, b.shape), 0, 255).astype(np.uint8)
        a[100:108, 90:230] = 230  # a crease 140 px long and 8 px wide
        f = pc.features(b, a, roi, direction="brighter")
        assert a[int(f.blob_iy), int(f.blob_ix)] == 230
        xs.append(f.blob_ix)
    assert max(xs) - min(xs) <= 6 and abs(np.mean(xs) - 160) <= 6


def test_repeated_names_in_the_config_are_refused(station):
    text = (station / "A.json").read_text(encoding="utf-8")
    (station / "D.json").write_text(text[:-1] + ', "limits": {"ok_changed_frac": 0.9}, "limits": {}}', encoding="utf-8")
    code, out, err = run("--config", station / "D.json", station / "吸前.png", station / "起来.png")
    assert (code, out) == (2, "NG") and "写了两次" in err


def test_selftest_with_mismatched_files_says_why(tmp_path):
    import shutil

    shutil.copy(SCRIPT, tmp_path / "lift_check.py")
    text = (ROOT / "scripts" / "onsite" / "peelcheck.py").read_text(encoding="utf-8")
    (tmp_path / "peelcheck.py").write_text(text.replace(f'VERSION = "{lift_check.VERSION}"', 'VERSION = "0.9.0"'), encoding="utf-8")
    r = subprocess.run([sys.executable, str(tmp_path / "lift_check.py"), "--selftest"], capture_output=True)
    assert (r.returncode, r.stdout.strip()) == (2, b"SELFTEST FAIL") and "同一版" in r.stderr.decode("utf-8", "replace")


from corner_world import Scene, render  # noqa: E402


@pytest.fixture
def corner_station(tmp_path):
    """A station folder for the single-picture check, under a path with Chinese characters."""
    d = tmp_path / "工位乙"
    d.mkdir()
    write(d / "拉开.png", render(Scene(band_left=80, band_top=60)))
    write(d / "没起.png", render(Scene()))
    (d / "B.json").write_text(json.dumps({"corner": {"image": [2448, 2048]}, "note": "备注"}), encoding="utf-8")
    return d


def corner_cfg(station, **corner):
    cfg = station / "B.json"
    cfg.write_text(json.dumps({"corner": {"image": [2448, 2048], **corner}}), encoding="utf-8")
    return cfg


def test_corner_config_ok_and_ng(corner_station):
    cfg = corner_station / "B.json"
    ok = lift_check.check(corner_station / "没起.png", corner_station / "拉开.png", cfg)
    ng = lift_check.check(corner_station / "拉开.png", corner_station / "没起.png", cfg)
    assert (ok[0], ok[1]["decision"]) == ("OK", "success")
    assert (ng[0], ng[1]["decision"]) == ("NG", "fail")
    assert run("--config", cfg, corner_station / "没起.png", corner_station / "拉开.png")[:2] == (0, "OK")
    assert run("--config", cfg, corner_station / "拉开.png", corner_station / "没起.png")[:2] == (1, "NG")


def test_corner_config_ignores_the_before_picture(corner_station):
    cfg, after = corner_station / "B.json", corner_station / "拉开.png"
    assert lift_check.check(corner_station / "不存在.png", after, cfg)[0] == "OK"
    assert lift_check.check(after, after, cfg)[0] == "OK"


def test_corner_config_wrong_image_size_is_an_error(corner_station):
    small = corner_station / "小.png"
    write(small, render(Scene(band_left=80, band_top=60))[:1024, :1224])
    result, detail = lift_check.check(small, small, corner_station / "B.json")
    assert (result, detail["decision"]) == ("NG", "error") and "2448" in detail["reason"]
    assert run("--config", corner_station / "B.json", small, small)[:2] == (2, "NG")


def test_corner_config_cannot_be_mixed_with_roi(corner_station):
    cfg = corner_station / "B.json"
    cfg.write_text(json.dumps({"corner": {"image": [2448, 2048]}, "direction": "any"}), encoding="utf-8")
    result, detail = lift_check.check(corner_station / "没起.png", corner_station / "拉开.png", cfg)
    assert (result, detail["decision"]) == ("NG", "error") and "corner" in detail["reason"]


@pytest.mark.parametrize("corner", [{"imgae": [2448, 2048]}, {"setup": {"drak": 80}}, {"limits": {"okwidth": 50}},
                                    {"setup": {"left_rows": [1140, 9000]}}, {"image": [2448]}])
def test_corner_config_mistakes_are_errors(corner_station, corner):
    cfg = corner_station / "B.json"
    cfg.write_text(json.dumps({"corner": {"image": [2448, 2048], **corner}}), encoding="utf-8")
    result, detail = lift_check.check(corner_station / "没起.png", corner_station / "拉开.png", cfg)
    assert (result, detail["decision"]) == ("NG", "error")


def test_corner_config_without_image_size_is_an_error(corner_station):
    cfg = corner_station / "B.json"
    cfg.write_text(json.dumps({"corner": {}}), encoding="utf-8")
    assert lift_check.check(corner_station / "没起.png", corner_station / "拉开.png", cfg)[1]["decision"] == "error"


def test_corner_limits_from_the_config_are_used(corner_station):
    cfg = corner_cfg(corner_station, limits={"ok_width": 200, "ng_width": 100})  # an 80 px band is now "no gap"
    assert lift_check.check(corner_station / "没起.png", corner_station / "拉开.png", cfg)[0] == "NG"


def test_corner_log_row_has_the_new_columns(corner_station):
    cfg = corner_station / "B.json"
    assert run("--config", cfg, corner_station / "没起.png", corner_station / "拉开.png")[:2] == (0, "OK")
    logs = list(corner_station.glob("lift_log_*.csv"))
    assert len(logs) == 1
    rows = list(csv.DictReader(logs[0].open(encoding="utf-8-sig")))
    row = rows[-1]
    assert row["result"] == "OK" and row["decision"] == "success" and row["direction"] == "corner"
    assert abs(float(row["corner_x"]) - 1150) <= 3 and abs(float(row["corner_y"]) - 660) <= 3
    assert float(row["gap_left"]) >= 120 and float(row["gap_top"]) >= 120
    assert lift_check.LOG_FIELDS[-6:-2] == ["corner_x", "corner_y", "gap_left", "gap_top"]
    assert lift_check.LOG_FIELDS.index("band_before") == len(lift_check.LOG_FIELDS) - 7  # the old columns did not move


def test_corner_position_flag_prints_plain_ok(corner_station):
    out = run("--position", "--config", corner_station / "B.json", corner_station / "没起.png", corner_station / "拉开.png")
    assert out[:2] == (0, "OK")


def test_missing_cornergap_file_is_reported(corner_station, tmp_path):
    lone = tmp_path / "two_files"
    lone.mkdir()
    for name in ("lift_check.py", "peelcheck.py"):
        (lone / name).write_bytes((Path(SCRIPT).parent / name).read_bytes())
    r = subprocess.run([sys.executable, str(lone / "lift_check.py"), "--config", str(corner_station / "B.json"),
                        str(corner_station / "没起.png"), str(corner_station / "拉开.png")], capture_output=True)
    assert (r.returncode, r.stdout.strip()) == (2, b"NG") and "cornergap" in r.stderr.decode("utf-8", "replace")


def test_the_pair_check_still_runs_without_the_cornergap_file(station, tmp_path):
    lone = tmp_path / "two_files"
    lone.mkdir()
    for name in ("lift_check.py", "peelcheck.py"):
        (lone / name).write_bytes((Path(SCRIPT).parent / name).read_bytes())
    r = subprocess.run([sys.executable, str(lone / "lift_check.py"), "--config", str(station / "A.json"),
                        str(station / "吸前.png"), str(station / "起来.png")], capture_output=True)
    assert (r.returncode, r.stdout.strip()) == (0, b"OK")


def test_cornergap_must_be_the_same_version(corner_station, tmp_path):
    import shutil

    mixed = tmp_path / "mixed3"
    mixed.mkdir()
    for name in ("lift_check.py", "peelcheck.py"):
        shutil.copy(Path(SCRIPT).parent / name, mixed / name)
    text = (Path(SCRIPT).parent / "cornergap.py").read_text(encoding="utf-8")
    (mixed / "cornergap.py").write_text(text.replace(f'VERSION = "{lift_check.VERSION}"', 'VERSION = "0.9.0"'), encoding="utf-8")
    r = subprocess.run([sys.executable, str(mixed / "lift_check.py"), "--config", str(corner_station / "B.json"),
                        str(corner_station / "没起.png"), str(corner_station / "拉开.png")], capture_output=True)
    assert (r.returncode, r.stdout.strip()) == (2, b"NG") and "同一版" in r.stderr.decode("utf-8", "replace")


def test_run_folder_style_loading_rejects_a_corner_config(corner_station):
    with pytest.raises(ValueError, match="corner"):
        lift_check.load_config(corner_station / "B.json")


def test_corner_timeout_from_the_config_is_read(corner_station):
    cfg = corner_station / "B.json"
    cfg.write_text(json.dumps({"corner": {"image": [2448, 2048]}, "timeout_s": 7}), encoding="utf-8")
    assert lift_check.load_corner_config(cfg)[3] == 7.0
    cfg.write_text(json.dumps({"corner": {"image": [2448, 2048]}, "timeout_s": 500}), encoding="utf-8")
    assert lift_check.check(corner_station / "没起.png", corner_station / "拉开.png", cfg)[1]["decision"] == "error"


def test_selftest_passes_and_prints_versions():
    code, out, err = run("--selftest")
    assert (code, out) == (0, "SELFTEST PASS")
    assert "Python" in err and "numpy" in err and "opencv" in err and "按角" in err


def test_version_is_the_same_in_all_three_files():
    import cornergap
    import peelcheck

    assert lift_check.VERSION == peelcheck.VERSION == cornergap.VERSION


def test_corner_example_config_loads_and_equals_the_defaults():
    import cornergap

    setup, limits, size, timeout, model, key = lift_check.load_corner_config(ROOT / "scripts" / "onsite" / "corner_example.json")
    assert setup == cornergap.Setup() and limits == cornergap.Limits() and model is None and key is None
    assert size == (2448, 2048) and timeout == lift_check.DEFAULT_TIMEOUT_S


def test_selftest_in_a_two_file_folder_passes_and_says_what_it_skipped(tmp_path):
    lone = tmp_path / "两个文件"
    lone.mkdir()
    for name in ("lift_check.py", "peelcheck.py"):
        (lone / name).write_bytes((Path(SCRIPT).parent / name).read_bytes())
    r = subprocess.run([sys.executable, str(lone / "lift_check.py"), "--selftest"], capture_output=True)
    err = r.stderr.decode("utf-8", "replace")
    assert (r.returncode, r.stdout.strip()) == (0, b"SELFTEST PASS")
    assert "cornergap.py" in err and "没有做" in err


def test_selftest_fails_when_cornergap_is_there_but_is_another_version(tmp_path):
    mixed = tmp_path / "三个文件"
    mixed.mkdir()
    for name in ("lift_check.py", "peelcheck.py"):
        (mixed / name).write_bytes((Path(SCRIPT).parent / name).read_bytes())
    text = (Path(SCRIPT).parent / "cornergap.py").read_text(encoding="utf-8")
    (mixed / "cornergap.py").write_text(text.replace(f'VERSION = "{lift_check.VERSION}"', 'VERSION = "0.9.0"'), encoding="utf-8")
    r = subprocess.run([sys.executable, str(mixed / "lift_check.py"), "--selftest"], capture_output=True)
    assert (r.returncode, r.stdout.strip()) == (2, b"SELFTEST FAIL")


def test_log_moves_to_v6_when_five_older_versions_own_the_first_five(corner_station):
    from datetime import datetime

    month = datetime.now().strftime("%Y%m")
    old = {"": lift_check.LOG_FIELDS[:-11], "_v2": lift_check.LOG_FIELDS[:-8], "_v3": lift_check.LOG_FIELDS[:-6],
           "_v4": lift_check.LOG_FIELDS[:-2], "_v5": lift_check.LOG_FIELDS[:-1]}
    for tail, cols in old.items():
        (corner_station / f"lift_log_{month}{tail}.csv").write_bytes((",".join(cols) + "\r\n").encode("utf-8-sig"))
    assert run("--config", corner_station / "B.json", corner_station / "没起.png", corner_station / "拉开.png")[:2] == (0, "OK")
    rows = list(csv.DictReader(open(corner_station / f"lift_log_{month}_v6.csv", encoding="utf-8-sig", newline="")))
    assert len(rows) == 1 and rows[0]["decision"] == "success" and rows[0]["gap_left"] != "" and rows[0]["model_used"] == "0"
    assert rows[0]["paper_p"] == ""
    for tail in old:
        assert (corner_station / f"lift_log_{month}{tail}.csv").read_bytes().count(b"\n") == 1  # older files untouched


