# -*- coding: utf-8 -*-
"""按直带判断：膜被吸嘴拉着 = 有直的深色带 = success；脱落贴回 = 只有弯的折痕 = fail。

合成图：横向条纹的膜面；taut 画一条直的深色带，dropped 画一条弯的折痕加几块亮的皱面，flat 不变。
"""

import csv
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "onsite"))
import lift_check  # noqa: E402
import peelcheck as pc  # noqa: E402

H = W = 400
ROI = pc.Roi(x=70, y=50, w=260, h=300, corner_x=200.0, corner_y=200.0)
BAND = pc.Band()
LIM = pc.Limits(ok_band_score=8.0)
YY, XX = np.mgrid[0:H, 0:W]


def film(rng, level=100.0):
    return level + rng.normal(0, 18, (H, 1)) + np.zeros((H, W))


def shot(base, rng, kind, gain=1.0):
    """一张照片。kind: flat / taut / dropped。"""
    img = base.copy()
    if kind != "flat":
        t = np.radians(rng.uniform(50, 70))
        across = -(XX - 200) * np.sin(t) + (YY - 200) * np.cos(t) - rng.uniform(-40, 40)
        along = (XX - 200) * np.cos(t) + (YY - 200) * np.sin(t)
        half = rng.uniform(8, 20)
        if kind == "taut":
            img[np.abs(across) < half] *= 0.35
        else:
            img[np.abs(across + rng.uniform(14, 20) * np.sin(along / rng.uniform(12, 18))) < half] *= 0.35
            for _ in range(6):  # 皱起的亮面
                cx, cy = rng.uniform(100, 300, 2)
                img[(XX - cx) ** 2 + (YY - cy) ** 2 < rng.uniform(8, 20) ** 2] *= 1.8
    img = img * gain + rng.normal(0, 1.8, (H, W))
    return np.clip(img, 0, 255).astype(np.uint8)


def pair(rng, kind, gain=1.0):
    base = film(rng)
    return shot(base, rng, "flat"), shot(base, rng, kind, gain)


def feats(rng, kind, **kw):
    b, a = pair(rng, kind, **kw)
    return pc.features(b, a, ROI, band=BAND)


def write(path, img):
    cv2.imencode(path.suffix, img)[1].tofile(str(path))


# ---- peelcheck ----

def test_three_states_give_success_dropped_and_not_separated():
    rng = np.random.default_rng(0)
    for _ in range(10):
        res, why = pc.decide(feats(rng, "taut"), LIM)
        assert res == "success" and "直带" in why
        res, why = pc.decide(feats(rng, "dropped"), LIM)
        assert res == "fail" and "脱落" in why
        res, why = pc.decide(feats(rng, "flat"), LIM)
        assert res == "fail" and "没分离" in why


def test_dropped_film_changes_as_much_as_a_held_one():
    """这正是改判断方式的原因：只看变化量，脱落和成功分不开。"""
    rng = np.random.default_rng(1)
    dropped = [feats(rng, "dropped").changed_frac for _ in range(10)]
    taut = [feats(rng, "taut").changed_frac for _ in range(10)]
    assert np.median(dropped) > 0.5 * np.median(taut) > 0.01


def test_default_limits_ignore_the_band_completely():
    rng = np.random.default_rng(2)
    b, a = pair(rng, "taut")
    with_band = pc.features(b, a, ROI, band=BAND)
    without = pc.features(b, a, ROI)
    assert not without.band_measured and without.band_score == 0.0
    # 量直带时不做光照补偿，并且如实记成“没有量光照”
    assert with_band.gain == 1.0 and with_band.gain_known is False and without.gain_known is True
    assert pc.decide(with_band) == pc.decide(without)
    same = dict(gain=1.0, gain_known=True)
    plain = pc.features(b, a, ROI, fix_gain=False)
    assert dataclasses.replace(with_band, band_measured=False, band_score=0.0, band_before=0.0, band_angle=0.0,
                               band_width=0, band_cx=0.0, band_cy=0.0, **same) == dataclasses.replace(plain, **same)


def test_band_limit_without_a_band_measurement_is_an_error_not_a_fail():
    rng = np.random.default_rng(3)
    b, a = pair(rng, "taut")
    with pytest.raises(pc.PeelCheckError):
        pc.decide(pc.features(b, a, ROI), LIM)


def test_band_already_in_the_before_picture_is_unsure():
    rng = np.random.default_rng(4)
    base = film(rng)
    taut = shot(base, rng, "taut")
    res, why = pc.decide(pc.features(taut, taut.copy(), ROI, band=BAND), LIM)
    assert res == "unsure" and "吸前图" in why
    # 顺序反了：吸前图是有带的那张
    res, _ = pc.decide(pc.features(taut, shot(base, rng, "flat"), ROI, band=BAND), LIM)
    assert res == "unsure"


def test_mostly_burnt_out_after_picture_is_unsure():
    rng = np.random.default_rng(5)
    b, a = pair(rng, "taut")
    a[ROI.y : ROI.y + 220, ROI.x : ROI.x + ROI.w] = 255
    res, why = pc.decide(pc.features(b, a, ROI, band=BAND), LIM)
    assert res == "unsure" and "过曝" in why


@pytest.mark.parametrize("gain", [0.6, 1.5])
def test_overall_brightness_does_not_change_the_result(gain):
    rng = np.random.default_rng(6)
    assert pc.decide(feats(rng, "taut", gain=gain), LIM)[0] == "success"
    assert pc.decide(feats(rng, "dropped", gain=gain), LIM)[0] == "fail"


def test_reported_point_lies_on_the_band():
    rng = np.random.default_rng(7)
    for _ in range(10):
        base = film(rng)
        b, a = shot(base, rng, "flat"), shot(base, rng, "taut")
        f = pc.features(b, a, ROI, band=BAND)
        x, y = int(round(f.band_cx)), int(round(f.band_cy))
        assert ROI.x <= x < ROI.x + ROI.w and ROI.y <= y < ROI.y + ROI.h
        assert a[y, x] < 0.6 * b[y, x]  # 这一点在深色带上


@pytest.mark.parametrize("bad", [
    dict(kind="grey"), dict(angle_min=80, angle_max=35), dict(angle_min=-5), dict(angle_max=200),
    dict(width_min=1), dict(width_min=50, width_max=40), dict(width_max=500), dict(min_len=10), dict(min_len=2000),
    dict(min_len=float("nan")), dict(angle_min=True),
])
def test_unreasonable_band_settings_are_refused(bad):
    with pytest.raises(pc.PeelCheckError):
        pc.validate_band(pc.Band(**bad), ROI)


def test_line_longer_than_the_box_allows_is_refused():
    small = pc.Roi(0, 0, 100, 100, 50.0, 50.0)
    with pytest.raises(pc.PeelCheckError):
        pc.validate_band(pc.Band(), small)  # 默认要 220 像素，100x100 的框里放不下
    pc.validate_band(pc.Band(min_len=100, width_max=40), small)


def labelled(rng, n=25):
    rows, labels, hard = [], [], []
    for _ in range(n):
        for kind in ("taut", "dropped", "flat"):
            rows.append(feats(rng, kind))
            labels.append(kind == "taut")
            hard.append(kind == "flat")
    return rows, labels, hard


def test_fitted_band_limit_lets_no_failure_through():
    rng = np.random.default_rng(8)
    rows, labels, hard = labelled(rng)
    lim = pc.fit_band_limit(rows, labels, hard_fail=hard)
    assert lim.ok_band_score > max(r.band_score for r, y in zip(rows, labels) if not y)
    assert lim.ok_band_score > max(r.band_before for r in rows)
    s = pc.score(rows, labels, lim)
    assert s["false_success"] == 0 and s["correct"] >= 0.95 * len(rows)
    # 新的一批
    new, new_labels, _ = labelled(rng, n=15)
    assert pc.score(new, new_labels, lim)["false_success"] == 0
    # 其余门限照抄 base
    assert lim.max_band_sat == pc.Limits().max_band_sat and lim.ok_mean_delta == pc.Limits().ok_mean_delta


def test_band_limit_fit_refuses_when_it_cannot_be_trusted():
    rng = np.random.default_rng(9)
    rows, labels, hard = labelled(rng)
    with pytest.raises(pc.PeelCheckError):  # 样本太少
        pc.fit_band_limit(rows[:30], labels[:30])
    # *** 只有“成功 + 没分离”、没有脱落的样本：不能定门限（没分离的分数接近 0，定出来的门限拦不住脱落的） ***
    no_drop = [i for i in range(len(rows)) if labels[i] or hard[i]]
    with pytest.raises(pc.PeelCheckError, match="脱落"):
        pc.fit_band_limit([rows[i] for i in no_drop], [labels[i] for i in no_drop], hard_fail=[hard[i] for i in no_drop])
    with pytest.raises(pc.PeelCheckError):  # 分数是 NaN
        pc.fit_band_limit(rows[:-1] + [dataclasses.replace(rows[-1], band_score=float("nan"))], labels)
    with pytest.raises(pc.PeelCheckError):  # 标签反了：分不开
        pc.fit_band_limit(rows, [not y for y in labels])
    with pytest.raises(pc.PeelCheckError):  # 没量直带
        b, a = pair(rng, "taut")
        pc.fit_band_limit(rows[:-1] + [pc.features(b, a, ROI)], labels)


def test_fit_limits_keeps_the_band_limits_of_its_base():
    rng = np.random.default_rng(10)
    rows, labels, hard = labelled(rng)
    lim = pc.fit_limits(rows, labels, base=pc.Limits(max_band_sat=0.4), hard_fail=hard)
    assert lim.max_band_sat == 0.4 and lim.ok_band_score == 0.0


# ---- lift_check ----

def config(extra=None, **limits):
    cfg = {"roi": dict(x=ROI.x, y=ROI.y, w=ROI.w, h=ROI.h, corner_x=ROI.corner_x, corner_y=ROI.corner_y),
           "direction": "any", "band": {"angle_min": 35, "angle_max": 80}, "limits": {"ok_band_score": 8.0, **limits}}
    cfg.update(extra or {})
    return cfg


@pytest.fixture
def station(tmp_path):
    d = tmp_path / "工位乙"
    d.mkdir()
    rng = np.random.default_rng(11)
    base = film(rng)
    for name, kind in (("吸前.png", "flat"), ("拉着.png", "taut"), ("脱落.png", "dropped"), ("没动.png", "flat")):
        write(d / name, shot(base, rng, kind))
    (d / "B.json").write_text(json.dumps(config()), encoding="utf-8")
    return d


def test_entry_point_says_ok_only_for_the_held_film(station):
    cfg = station / "B.json"
    res, d = lift_check.check(station / "吸前.png", station / "拉着.png", cfg)
    assert res == "OK" and d["decision"] == "success" and d["band_score"] >= 8.0 and d["band_before"] < 8.0
    a = cv2.imdecode(np.fromfile(str(station / "拉着.png"), np.uint8), 0)
    b = cv2.imdecode(np.fromfile(str(station / "吸前.png"), np.uint8), 0)
    assert a[int(round(d["pos_y"])), int(round(d["pos_x"]))] < 0.6 * b[int(round(d["pos_y"])), int(round(d["pos_x"]))]
    for name, word in (("脱落.png", "脱落"), ("没动.png", "没分离")):
        res, d = lift_check.check(station / "吸前.png", station / name, cfg)
        assert res == "NG" and d["decision"] == "fail" and word in d["reason"] and d["pos_x"] == ""


def test_command_line_exit_codes_in_band_mode(station):
    run = lambda after: subprocess.run([sys.executable, str(ROOT / "scripts/onsite/lift_check.py"), "--config",
                                        str(station / "B.json"), str(station / "吸前.png"), str(station / after)],
                                       capture_output=True)
    assert (run("拉着.png").returncode, run("拉着.png").stdout.strip()) == (0, b"OK")
    assert (run("脱落.png").returncode, run("脱落.png").stdout.strip()) == (1, b"NG")
    rows = list(csv.DictReader(open(next(station.glob("lift_log_*.csv")), encoding="utf-8-sig", newline="")))
    assert len(rows) == 4
    for r in rows:
        held = r["after"] == "拉着.png"
        assert (float(r["band_score"]) >= 8.0) == held and float(r["band_before"]) < 8.0 * pc.BAND_BEFORE_FRAC
        assert (r["pos_x"] != "") == held


@pytest.mark.parametrize("change, word", [
    (lambda c: c["limits"].pop("ok_band_score"), "ok_band_score"),
    (lambda c: c.pop("band"), "band"),
    (lambda c: c["band"].update(angle=3), "不认识"),
    (lambda c: c["band"].update(kind="grey"), "kind"),
    (lambda c: c["band"].update(min_len=5000), "min_len"),
    (lambda c: c.update(band=[35, 80]), "band"),
    (lambda c: c.update(calib={"direction": "any", "roi": pc.roi_key(ROI)}), "calib"),
    (lambda c: c.update(calib={"direction": "any", "roi": pc.roi_key(ROI),
                               "band": pc.band_to_dict(pc.Band(angle_min=40))}), "重新"),
    (lambda c: c.update(model={}), "model"),
])
def test_wrong_band_configs_are_errors_not_silent_fallbacks(station, change, word):
    cfg = config()
    change(cfg)
    (station / "bad.json").write_text(json.dumps(cfg), encoding="utf-8")
    res, d = lift_check.check(station / "吸前.png", station / "拉着.png", station / "bad.json")
    assert res == "NG" and d["decision"] == "error" and word in d["reason"]


def test_calib_with_the_same_band_is_accepted(station):
    cfg = config({"calib": {"direction": "any", "roi": pc.roi_key(ROI), "band": pc.band_to_dict(pc.Band())}})
    (station / "ok.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert lift_check.check(station / "吸前.png", station / "拉着.png", station / "ok.json")[0] == "OK"


def test_selftest_passes():
    assert lift_check.selftest()


# ---- run_folder ----

def make_folder(tmp_path, n=64):
    d = tmp_path / "raw"
    d.mkdir()
    rng = np.random.default_rng(12)
    labels = []
    for i in range(1, n + 1):
        base = film(rng)
        write(d / f"{i:02d}_0.png", shot(base, rng, "flat"))
        kinds = [("dropped", "一点"), ("taut", "起来")] if i % 2 else [("flat", "没起"), ("taut", "起来")]
        for k, (kind, word) in enumerate(kinds, 1):
            write(d / f"{i:02d}_{k}_{word}.png", shot(base, rng, kind))
    (d / "roi.json").write_text(json.dumps(dict(x=ROI.x, y=ROI.y, w=ROI.w, h=ROI.h, corner_x=ROI.corner_x,
                                               corner_y=ROI.corner_y, image_w=W, image_h=H)), encoding="utf-8")
    return d


def run_folder(d, *opt):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/onsite/run_folder.py"), str(d), *opt], capture_output=True)
    return r.returncode, (d.parent / f"{d.name}_report.txt").read_text(encoding="utf-8-sig") if r.returncode == 0 else \
        r.stderr.decode("utf-8", "replace")


def test_calibration_in_band_mode_writes_a_config_the_entry_point_uses(tmp_path):
    d = make_folder(tmp_path)
    code, text = run_folder(d, "--band")
    assert code == 0 and "ok_band_score" in text and "暂定" in text
    assert "不用分类器" in text and "没有给出分类器" not in text and "默认门限" not in text
    assert "直带分数最低的几对" in text and "变化面积最小的几对" not in text
    cfg_file = tmp_path / "raw_config_any_band.json"
    assert not (tmp_path / "raw_config_any.json").exists()
    assert cfg_file.exists(), text
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert cfg["band"] == cfg["calib"]["band"] == pc.band_to_dict(pc.Band()) and "model" not in cfg
    assert cfg["limits"]["ok_band_score"] > 0
    # 没参与定门限的那一行：没有未成功的被判成成功
    held = [ln for ln in text.splitlines() if "没参与定门限的照片上的结果" in ln]
    assert held and "把未成功判成成功 0" in held[0] and "判对 38" in held[0]
    assert "脱落的样本（标“一点”的）：定门限用了" in text and "只能说明误放率大约不超过" in text
    # 新的一片料，用写出来的配置判断
    rng = np.random.default_rng(13)
    base = film(rng)
    for name, kind in (("b.png", "flat"), ("taut.png", "taut"), ("dropped.png", "dropped")):
        write(tmp_path / name, shot(base, rng, kind))
    assert lift_check.check(tmp_path / "b.png", tmp_path / "taut.png", cfg_file)[0] == "OK"
    assert lift_check.check(tmp_path / "b.png", tmp_path / "dropped.png", cfg_file)[0] == "NG"


def test_band_options_that_do_not_fit_the_box_stop_with_a_plain_message(tmp_path):
    d = make_folder(tmp_path, n=2)
    code, text = run_folder(d, "--band-len", "5000")
    assert code != 0 and "直带的参数不可用" in text


def test_without_band_option_the_report_is_the_old_one(tmp_path):
    d = make_folder(tmp_path, n=4)
    code, text = run_folder(d)
    assert code == 0 and "直带" not in text


# ---- 检查之后补的 ----

def test_bad_band_limit_is_an_error_not_a_fallback_to_the_area_rule():
    rng = np.random.default_rng(20)
    f = feats(rng, "dropped")
    for bad in (float("nan"), -1.0, float("inf")):
        with pytest.raises(pc.PeelCheckError):
            pc.decide(f, pc.Limits(ok_band_score=bad))


def test_nan_measurements_never_give_success():
    rng = np.random.default_rng(21)
    f = feats(rng, "taut")
    for field in ("band_before", "glare_frac", "band_score"):
        assert pc.decide(dataclasses.replace(f, **{field: float("nan")}), LIM)[0] != "success"


def test_static_straight_line_near_the_limit_is_never_success():
    """框里本来就有一条直线，两张图只差噪声：分数在门限上下跳，也不能判成功。"""
    rng = np.random.default_rng(22)
    base = film(rng)
    line = shot(base, rng, "taut").astype(np.float64)
    for _ in range(20):
        b = np.clip(line + rng.normal(0, 1.8, line.shape), 0, 255).astype(np.uint8)
        a = np.clip(line + rng.normal(0, 1.8, line.shape), 0, 255).astype(np.uint8)
        f = pc.features(b, a, ROI, band=BAND)
        assert pc.decide(f, pc.Limits(ok_band_score=f.band_score))[0] == "unsure"


def test_end_angle_is_included():
    rng = np.random.default_rng(23)
    yy, xx = np.mgrid[0:300, 0:260]
    img = 100 + rng.normal(0, 18, (300, 1)) + np.zeros((300, 260))
    t = np.radians(80.0)
    img[np.abs(-(xx - 130) * np.sin(t) + (yy - 150) * np.cos(t)) < 12] *= 0.35
    img = np.clip(img, 0, 255).astype(np.uint8)
    assert pc.band_score(img, pc.Band(angle_min=60, angle_max=80))[1] == 80.0


def test_fractional_pixel_settings_are_refused_not_rounded():
    with pytest.raises(pc.PeelCheckError):
        pc.validate_band(pc.Band(min_len=220.6), ROI)
    pc.validate_band(pc.Band(min_len=220.0), ROI)


def near(rows, labels, scale):
    """把成功样本的直带分数整体缩小，让两类挨近。"""
    return [dataclasses.replace(r, band_score=r.band_score * scale) if y else r for r, y in zip(rows, labels)]


def test_fit_refuses_classes_that_nearly_touch_and_keeps_a_real_margin():
    rng = np.random.default_rng(24)
    rows, labels, hard = labelled(rng)
    top_bad = max(r.band_score for r, y in zip(rows, labels) if not y)
    low_ok = float(np.percentile([r.band_score for r, y in zip(rows, labels) if y], 2.0))
    with pytest.raises(pc.PeelCheckError):  # 成功样本的低端只比最高的失败样本高 10%
        pc.fit_band_limit(near(rows, labels, 1.10 * top_bad / low_ok), labels)
    lim = pc.fit_band_limit(near(rows, labels, 1.30 * top_bad / low_ok), labels)
    assert lim.ok_band_score >= 1.14 * top_bad  # 门限不贴着最高的失败样本
    # 两类刚好隔开 22% 时门限取中点（比“低端放低一成”高）
    lim = pc.fit_band_limit(near(rows, labels, 1.22 * top_bad / low_ok), labels)
    assert lim.ok_band_score == pytest.approx(1.11 * top_bad, rel=1e-3)


def test_fit_refuses_when_before_pictures_already_score_high():
    rng = np.random.default_rng(25)
    rows, labels, hard = labelled(rng)
    low_ok = float(np.percentile([r.band_score for r, y in zip(rows, labels) if y], 2.0))
    rows[0] = dataclasses.replace(rows[0], band_before=0.9 * low_ok * pc.BAND_BEFORE_FRAC)
    with pytest.raises(pc.PeelCheckError):
        pc.fit_band_limit(rows, labels)


def test_fitted_area_limit_for_the_reason_text_stays_in_a_sane_range():
    rng = np.random.default_rng(26)
    rows, labels, hard = labelled(rng)
    assert pc.fit_band_limit(rows, labels, hard_fail=hard).fail_changed_frac == pc.Limits().fail_changed_frac
    # 把脱落的错标成“没分离”：分界不能被顶到很高
    wrong = [(not y) and i % 2 == 0 for i, y in enumerate(labels)]
    lim = pc.fit_band_limit(rows + rows, labels + labels, hard_fail=wrong + wrong)
    assert pc.Limits().fail_changed_frac <= lim.fail_changed_frac <= pc.BAND_MAX_FAIL_AREA


def test_any_band_option_turns_band_mode_on_and_bad_values_stop(tmp_path):
    d = make_folder(tmp_path, n=2)
    code, text = run_folder(d, "--band-score", "5")
    assert code == 0 and "按直带判断" in text and "暂定的直带门限 5.0" in text
    for opt in (("--band-len", "0"), ("--band-score", "0"), ("--band-score", "nan"), ("--band-width", "0", "5")):
        code, text = run_folder(d, *opt)
        assert code != 0 and "直带的参数不可用" in text


def test_configs_of_the_two_modes_do_not_replace_each_other(tmp_path):
    d = make_folder(tmp_path)
    old = tmp_path / "raw_config_any.json"
    old.write_text("{}", encoding="utf-8")
    assert run_folder(d, "--band")[0] == 0
    band_cfg = tmp_path / "raw_config_any_band.json"
    assert band_cfg.exists() and old.read_text(encoding="utf-8") == "{}"
    # 参数写错的一次运行不删掉已有的配置
    assert run_folder(d, "--band-score", "0")[0] != 0 and band_cfg.exists()
    # 不带 --band 的运行不动直带的配置
    assert run_folder(d)[0] == 0 and band_cfg.exists()


def test_log_columns_are_empty_without_band_and_on_errors(station):
    cfg = config()
    cfg.pop("band")
    cfg["limits"].pop("ok_band_score")
    (station / "old.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert lift_check.check(station / "吸前.png", station / "拉着.png", station / "old.json")[1]["band_score"] == ""
    res, d = lift_check.check(station / "吸前.png", station / "不存在.png", station / "B.json")
    assert res == "NG" and d["decision"] == "error" and d["band_score"] == "" and d["band_before"] == ""


def test_position_on_the_command_line_in_band_mode(station):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/onsite/lift_check.py"), "--position", "--config",
                        str(station / "B.json"), str(station / "吸前.png"), str(station / "拉着.png")], capture_output=True)
    word, x, y = r.stdout.decode().split()
    assert r.returncode == 0 and word == "OK"
    assert ROI.x <= float(x) < ROI.x + ROI.w and ROI.y <= float(y) < ROI.y + ROI.h


def test_bright_band_goes_through_the_whole_check(station):
    rng = np.random.default_rng(27)
    base = film(rng, level=60.0)
    t = np.radians(60.0)
    lit = base.copy()
    lit[np.abs(-(XX - 200) * np.sin(t) + (YY - 200) * np.cos(t)) < 12] *= 2.5
    write(station / "b2.png", shot(base, rng, "flat"))
    write(station / "bright.png", np.clip(lit + rng.normal(0, 1.8, lit.shape), 0, 255).astype(np.uint8))
    cfg = config()
    (station / "dark.json").write_text(json.dumps(cfg), encoding="utf-8")
    cfg["band"]["kind"] = "bright"
    (station / "bright.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert lift_check.check(station / "b2.png", station / "bright.png", station / "bright.json")[0] == "OK"
    assert lift_check.check(station / "b2.png", station / "bright.png", station / "dark.json")[0] == "NG"


def test_log_moves_to_v3_when_older_versions_own_the_first_two(station):
    from datetime import datetime

    month = datetime.now().strftime("%Y%m")
    (station / f"lift_log_{month}.csv").write_text("time,version\r\n", encoding="utf-8-sig")
    (station / f"lift_log_{month}_v2.csv").write_bytes(
        (",".join(lift_check.LOG_FIELDS[:-3]) + "\r\n").encode("utf-8-sig"))
    _, d = lift_check.check(station / "吸前.png", station / "拉着.png", station / "B.json")
    assert lift_check.write_log(station / "B.json", d)
    rows = list(csv.DictReader(open(station / f"lift_log_{month}_v3.csv", encoding="utf-8-sig", newline="")))
    assert len(rows) == 1 and float(rows[0]["band_score"]) >= 8.0
    assert (station / f"lift_log_{month}_v2.csv").read_bytes().count(b"\n") == 1


def test_only_held_and_not_separated_pairs_leave_no_config(tmp_path):
    """没有脱落的样本时，标定不能给出配置：这样的门限在合成图上把一半新的脱落样本判成了成功。"""
    d = make_folder(tmp_path)
    for f in d.glob("*_一点.png"):
        f.unlink()
    code, text = run_folder(d, "--band")
    assert code == 0 and "没有定门限" in text and "脱落" in text
    assert not (tmp_path / "raw_config_any_band.json").exists()


def test_tool_darkening_the_ring_does_not_count_as_change():
    rng = np.random.default_rng(30)
    base = film(rng)
    b, a = shot(base, rng, "flat"), shot(base, rng, "flat")
    ring = np.ones(a.shape, bool)
    ring[ROI.y : ROI.y + ROI.h, ROI.x : ROI.x + ROI.w] = False
    a[ring] = (a[ring] * 0.6).astype(np.uint8)
    f = pc.features(b, a, ROI, band=BAND)
    assert f.changed_frac < 0.01 and "没分离" in pc.decide(f, LIM)[1]
    assert pc.features(b, a, ROI).changed_frac > 0.5  # 不量直带时照旧按那一圈补偿


def test_min_len_and_saturation_mask_are_really_applied():
    rng = np.random.default_rng(31)
    base = film(rng)
    taut = shot(base, rng, "taut")[ROI.y : ROI.y + ROI.h, ROI.x : ROI.x + ROI.w]
    assert pc.band_score(taut)[0] > 8.0
    assert pc.band_score(taut, pc.Band(min_len=5000))[0] == 0.0  # 没有一条线够长：不量
    # 两侧都过曝的一条暗带：边界落在过曝区的边上，不算数
    white = np.full((300, 260), 255, np.uint8)
    yy, xx = np.mgrid[0:300, 0:260]
    t = np.radians(60.0)
    white[np.abs(-(xx - 130) * np.sin(t) + (yy - 150) * np.cos(t)) < 12] = 60
    assert pc.band_score(white)[0] < 3.0


def test_tapered_band_loses_score_known_limit():
    """两条边不平行时分数下降：轻微的（半宽变化 2 像素）还在，这是已知的局限，不是保证。"""
    rng = np.random.default_rng(32)
    yy, xx = np.mgrid[0:300, 0:260]
    img = 100 + rng.normal(0, 18, (300, 1)) + np.zeros((300, 260))
    t = np.radians(60.0)
    across = -(xx - 130) * np.sin(t) + (yy - 150) * np.cos(t)
    along = (xx - 130) * np.cos(t) + (yy - 150) * np.sin(t)
    def band(taper):
        out = img.copy()
        out[np.abs(across) < 14 + taper * along / 150.0] *= 0.35
        return np.clip(out, 0, 255).astype(np.uint8)
    straight, slight, strong = (pc.band_score(band(v))[0] for v in (0.0, 2.0, 10.0))
    assert slight > 0.75 * straight and strong < 0.5 * straight


def test_absurdly_large_setting_is_a_plain_refusal():
    with pytest.raises(pc.PeelCheckError):
        pc.validate_band(pc.Band(min_len=10 ** 400), ROI)
