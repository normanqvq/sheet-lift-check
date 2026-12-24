"""run_folder.py and pick_roi.py on synthetic folders."""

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
from test_peelcheck import ROI, scene  # noqa: E402


# --- folder report ----------------------------------------------------------


def write(path, img):
    cv2.imencode(path.suffix, img)[1].tofile(str(path))


def make_folder(tmp_path, n=80, name="raw"):
    d = tmp_path / name
    d.mkdir()
    rng = np.random.default_rng(0)
    labels = []
    for i in range(1, n + 1):
        ok = i % 2 == 0
        px = int(rng.integers(55, 78)) if ok else int(rng.integers(0, 12))
        b, a = scene(rng, peeled_px=px)
        write(d / f"{i:02d}_before.png", b)
        write(d / f"{i:02d}_after.png", a)
        labels.append(f"{i:02d} {'ok' if ok else 'fail'}")
    (d / "labels.txt").write_text("\n".join(labels) + "\n")
    (d / "roi.json").write_text(json.dumps(dict(x=ROI.x, y=ROI.y, w=ROI.w, h=ROI.h, corner_x=ROI.corner_x,
                                                corner_y=ROI.corner_y, image_w=320, image_h=240, channels=1)))
    return d


def report(d):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/onsite/run_folder.py"), str(d)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return (d.parent / f"{d.name}_report.txt").read_text(encoding="utf-8-sig")


def test_damaged_and_wrong_size_pictures_are_skipped_not_fatal(tmp_path):
    d = make_folder(tmp_path)
    (d / "07_after.png").write_bytes(b"")  # killed while writing
    (d / "09_before.png").write_bytes(b"not a picture")
    big = np.zeros((480, 640), np.uint8)
    write(d / "11_before.png", big)
    write(d / "11_after.png", big)
    text = report(d)
    for key in ("07", "09", "11"):
        line = next(x for x in text.splitlines() if x.strip().startswith(key))
        assert "跳过" in line
    assert "请重新运行 pick_roi.py" in text
    assert "定出的门限" in text  # the other pairs still gave a full report


def test_outputs_are_per_folder_and_crops_are_cleared(tmp_path):
    a = make_folder(tmp_path, n=6, name="raw")
    b = make_folder(tmp_path, n=2, name="day2")
    report(a)
    report(b)
    assert (tmp_path / "raw_report.txt").exists() and (tmp_path / "day2_report.txt").exists()
    assert len(list((tmp_path / "raw_crops").glob("*.png"))) == 12
    assert len(list((tmp_path / "day2_crops").glob("*.png"))) == 4
    (a / "05_before.png").unlink()
    (a / "05_after.png").unlink()
    report(a)
    assert len(list((tmp_path / "raw_crops").glob("*.png"))) == 10  # no stale crops left behind


def test_partials_and_wrong_keys_in_the_report(tmp_path):
    d = make_folder(tmp_path)
    rng = np.random.default_rng(5)
    lines = (d / "labels.txt").read_text().splitlines()
    # partials go in early pair numbers so they fall in the part used for fitting
    for i, px in zip(range(1, 17, 2), (35, 38, 41, 44, 36, 39, 42, 45)):
        b, a = scene(rng, peeled_px=px)
        write(d / f"{i:02d}_before.png", b)
        write(d / f"{i:02d}_after.png", a)
        lines[i - 1] = f"{i:02d} partial"
    lines[16] = "17 ok"  # pair 17 shows no change: wrong key
    (d / "labels.txt").write_text("\n".join(lines) + "\n")
    text = report(d)
    assert "请核对这些标签" in text and "'17'" in text
    line = next(x for x in text.splitlines() if "定出的门限" in x)
    fitted = json.loads(line[line.index("{"):].replace("'", '"'))
    assert fitted["fail_changed_frac"] < 0.05  # partials did not drag the certain-fail limit up
    assert fitted["ok_changed_frac"] > 0.2  # the wrong key did not drag the success limit down


def test_report_scores_pairs_the_fit_never_saw(tmp_path):
    d = make_folder(tmp_path)
    text = report(d)
    assert "由前 56 对有标签的照片定出的门限" in text
    held = next(x for x in text.splitlines() if "没参与定门限" in x)
    assert "最后 24 对" in held and "把未成功判成成功 0" in held and "共 24 对" in held


def test_unclear_pairs_are_measured_but_not_used(tmp_path):
    d = make_folder(tmp_path)
    lines = (d / "labels.txt").read_text().splitlines()
    lines[3] = "04 unclear"
    (d / "labels.txt").write_text("\n".join(lines) + "\n")
    text = report(d)
    row = next(x for x in text.splitlines() if x.strip().startswith("04"))
    assert "看不出来" in row and "跳过" not in row
    assert "起来了 39，未成功 40" in text


def test_bad_roi_file_gives_a_plain_message(tmp_path):
    d = make_folder(tmp_path, n=2)
    (d / "roi.json").write_text('{"x": 1}')
    r = subprocess.run([sys.executable, str(ROOT / "scripts/onsite/run_folder.py"), str(d)], capture_output=True, text=True)
    assert r.returncode != 0 and "请重新运行 pick_roi.py" in r.stderr and "Traceback" not in r.stderr


def test_many_disagreeing_labels_are_reported_not_hidden(tmp_path):
    d = make_folder(tmp_path)
    lines = [x.replace(" fail", " ok") if i < 30 else x for i, x in enumerate((d / "labels.txt").read_text().splitlines())]
    (d / "labels.txt").write_text("\n".join(lines) + "\n")  # operator says lifted, pictures show no change
    text = report(d)
    assert "不像是按错键" in text and "没有被排除" in text


# --- camera safety -------------------------------------------


# --- attempt-style file names -----------------------------------------------


def test_attempt_names_pair_every_try_with_the_untouched_picture(tmp_path):
    d = tmp_path / "样品"
    d.mkdir()
    rng = np.random.default_rng(3)
    b, _ = scene(rng, peeled_px=0)
    write(d / "01_0.png", b)
    write(d / "01_1_没起.png", scene(rng, peeled_px=0)[1])
    write(d / "01_2_一点.png", scene(rng, peeled_px=30)[1])
    write(d / "01_3_起来.png", scene(rng, peeled_px=70)[1])
    write(d / "02_0.png", b)
    write(d / "02_1_好像行.png", scene(rng, peeled_px=70)[1])  # unknown word
    write(d / "03_1_起来.png", b)  # no untouched picture for sheet 03
    write(d / "04_before.png", b)  # old naming still works next to it
    write(d / "04_after.png", scene(rng, peeled_px=70)[1])
    (d / "labels.txt").write_text("04 ok\n")
    (d / "roi.json").write_text(json.dumps(dict(x=ROI.x, y=ROI.y, w=ROI.w, h=ROI.h, corner_x=100, corner_y=60,
                                                image_w=320, image_h=240)))
    text = report(d)
    row = lambda k: next(x for x in text.splitlines() if x.strip().startswith(k + " "))
    assert "没起来" in row("01_1") and "失败" in row("01_1")
    assert "只起来一点" in row("01_2") and "不确定" in row("01_2")
    assert "起来了" in row("01_3") and "成功" in row("01_3")
    assert "成功" in row("02_1") and "02_1_好像行.png" in text and "不认识" in text
    assert "起来了" in row("04") and "成功" in row("04")
    assert "缺一张的 ['03']" in text
    assert "起来了 2，未成功 2" in text  # 01_3 and 04 against 01_1 and 01_2; 02_1 has no usable label


def test_direction_option_is_passed_through(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    b = np.full((240, 320), 150, np.uint8)
    b[60:140, 100:180] = 70
    a = b.copy()
    a[100:140, 140:180] = 10  # nozzle only
    write(d / "01_0.png", b)
    write(d / "01_1_没起.png", a)
    (d / "roi.json").write_text(json.dumps(dict(x=100, y=60, w=80, h=80, corner_x=145, corner_y=100, image_w=320, image_h=240)))
    run = lambda *opt: subprocess.run([sys.executable, str(ROOT / "scripts/onsite/run_folder.py"), str(d), *opt],
                                      capture_output=True, text=True)
    assert run().returncode == 0
    both = (tmp_path / "raw_report.txt").read_text(encoding="utf-8-sig")
    assert run("--direction", "brighter").returncode == 0
    bright = (tmp_path / "raw_report.txt").read_text(encoding="utf-8-sig")
    row = lambda text: next(x for x in text.splitlines() if x.strip().startswith("01_1 "))
    assert "失败" not in row(both)  # the nozzle is taken for a change
    assert "失败" in row(bright) and "--direction brighter" in bright


# --- pairing collisions, order, split by sheet ----------------

sys.path.insert(0, str(ROOT / "scripts" / "onsite"))
import run_folder  # noqa: E402


def touch(d, *names):
    for n in names:
        (d / n).write_bytes(b"x")


def test_duplicates_and_collisions_are_reported_not_silently_resolved(tmp_path):
    touch(tmp_path, "01_0.png", "01_0.bmp", "01_1_没起.png", "01_1_起来.png", "1_2_起来.png",
          "02_1_before.png", "02_1_after.png", "02_0.png", "02_1_起来.png", "02_2_没起.png")
    f = run_folder.find_pairs(tmp_path)
    names = [n for n, _ in f["dropped"]]
    assert len(names) == 3 and "02_1_起来.png" in names
    assert ("01_0.png" in names) != ("01_0.bmp" in names)  # one of the two K=0 files is used, the other reported
    assert ("01_1_没起.png" in names) != ("01_1_起来.png" in names)
    assert "01_2" in f["pairs"]  # "1_2" belongs to sheet 01
    assert f["pairs"]["02_1"]["before"].name == "02_1_before.png"  # the old-style pair keeps its id


def test_pairs_come_out_in_sheet_then_attempt_order(tmp_path):
    touch(tmp_path, "10_0.png", "10_1_起来.png", "2_0.png", "2_1_没起.png", "2_10_起来.png", "2_2_没起.png",
          "03_before.png", "03_after.png", "x_before.png", "x_after.png")
    assert list(run_folder.find_pairs(tmp_path)["pairs"]) == ["02_1", "02_2", "02_10", "03", "10_1", "x"]


def test_hold_out_never_shares_a_sheet_with_the_fit(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    rng = np.random.default_rng(8)
    for s in range(1, 31):  # 30 sheets, 3 tries each: two misses then a lift
        b, _ = scene(rng, peeled_px=0)
        write(d / f"{s:02d}_0.png", b)
        write(d / f"{s:02d}_1_没起.png", scene(rng, peeled_px=0)[1])
        write(d / f"{s:02d}_2_没起.png", scene(rng, peeled_px=int(rng.integers(0, 10)))[1])
        write(d / f"{s:02d}_3_起来.png", scene(rng, peeled_px=int(rng.integers(55, 78)))[1])
    (d / "roi.json").write_text(json.dumps(dict(x=ROI.x, y=ROI.y, w=ROI.w, h=ROI.h, corner_x=100, corner_y=60,
                                                image_w=320, image_h=240)))
    text = report(d)
    assert "由前 63 对有标签的照片定出的门限（21 片料）" in text
    held = next(x for x in text.splitlines() if "没参与定门限" in x)
    assert "最后 27 对" in held and "9 片料" in held and "把未成功判成成功 0" in held


def test_no_argument_and_bad_option_answer_in_chinese(tmp_path):
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts/onsite/run_folder.py"), *a], capture_output=True,
                                    text=True, encoding="utf-8", env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    r = run()
    assert r.returncode == 1 and "python run_folder.py" in r.stderr and "usage:" not in r.stderr
    r = run(str(tmp_path), "--direction", "up")
    assert r.returncode != 0 and "参数不对" in r.stderr
    r = run(str(tmp_path), "--direction", "darker")
    assert "roi.json" in r.stderr  # option accepted, stops at the missing box file


# --- report honesty --------------------------


def test_labels_file_accepts_chinese_words_and_loose_numbers_and_reports_the_rest(tmp_path):
    d = make_folder(tmp_path, n=6)
    (d / "labels.txt").write_text("1 起来\n02 没起\n03 NG\n4 ok\n05 fail\n9 ok\n", encoding="utf-8")
    text = report(d)
    row = lambda k: next(x for x in text.splitlines() if x.strip().startswith(k + " "))
    assert "起来了" in row("01") and "没起来" in row("02") and "起来了" in row("04")
    assert "03 NG" in text and "不认识" in text  # unknown word: listed, not silently dropped
    assert "['9']" in text and "找不到对应的照片对" in text


def test_hold_out_keeps_the_pairs_whose_label_looks_wrong(tmp_path):
    d = make_folder(tmp_path)  # 80 pairs: odd ids not lifted, even ids lifted
    rng = np.random.default_rng(12)
    b, a = scene(rng, peeled_px=70)  # pair 75 is in the hold-out part: clearly lifted, but labelled "fail"
    write(d / "75_before.png", b)
    write(d / "75_after.png", a)
    text = report(d)
    assert "请核对这些标签" in text and "'75'" in text
    held = next(x for x in text.splitlines() if "没参与定门限" in x)
    assert "把未成功判成成功 1" in held  # counted, not hidden
    assert "['75'] 也算在这一行里" in text


def test_pasted_limits_are_not_rounded(tmp_path):
    d = make_folder(tmp_path)
    text = report(d)
    line = next(x for x in text.splitlines() if "粘贴到配置文件用" in x)
    pasted = json.loads(line[line.index("{"):])
    shown = next(x for x in text.splitlines() if "定出的门限" in x)
    fitted = json.loads(shown[shown.index("{"):].replace("'", '"'))
    assert pasted == fitted  # exactly the fitted values, no digits cut off


def test_pick_roi_wrong_path_gives_the_chinese_message(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/onsite/pick_roi.py"), str(tmp_path / "01_befor.png")],
                       capture_output=True)
    err = r.stderr.decode("utf-8", "replace")
    assert r.returncode != 0 and "读不了这张图" in err and "Traceback" not in err


# --- rules + classifier in the folder report ---------------------------------

pc = run_folder.pc


def test_report_model_line_is_accepted_by_the_entry_point(tmp_path):
    import lift_check

    d = make_folder(tmp_path)
    text = report(d)
    line = next(x for x in text.splitlines() if '"model": ' in x)
    model = json.loads(line[line.index('"model": ') + 9:])
    limits_line = next(x for x in text.splitlines() if '"limits": ' in x)
    limits = json.loads(limits_line[limits_line.index('"limits": ') + 10:])
    both = next(x for x in text.splitlines() if "规则 + 分类器（两者都通过才算成功）" in x)
    assert "没起来却判成功 0" in both
    roi = dict(x=ROI.x, y=ROI.y, w=ROI.w, h=ROI.h, corner_x=ROI.corner_x, corner_y=ROI.corner_y)
    cfg = tmp_path / "S.json"
    cfg.write_text(json.dumps({"roi": roi, "direction": "any", "limits": limits, "model": model}), encoding="utf-8")
    assert lift_check.check(d / "02_before.png", d / "02_after.png", cfg)[0] == "OK"
    assert lift_check.check(d / "01_before.png", d / "01_after.png", cfg)[0] == "NG"
    # the same model under another direction or box is refused, not used
    cfg.write_text(json.dumps({"roi": roi, "direction": "brighter", "limits": limits, "model": model}), encoding="utf-8")
    res, detail = lift_check.check(d / "02_before.png", d / "02_after.png", cfg)
    assert res == "NG" and detail["decision"] == "error" and "重新训练" in detail["reason"]


def _rows(n, seed=0):
    rng = np.random.default_rng(seed)
    rows, truth = [], []
    for i in range(n):
        ok = i % 2 == 0
        b, a = scene(rng, peeled_px=int(rng.integers(55, 78)) if ok else int(rng.integers(0, 12)))
        rows.append(pc.features(b, a, ROI))
        truth.append(ok)
    return rows, truth


def test_cross_validation_never_splits_a_sheet(monkeypatch):
    rows, truth = _rows(40)
    sheets = [f"{i // 4:02d}" for i in range(40)]  # four pairs per sheet
    seen = []
    real = pc.fit_logreg
    monkeypatch.setattr(pc, "fit_logreg", lambda r, t, **kw: (seen.append({id(x) for x in r}), real(r, t, **kw))[1])
    model = run_folder.fit_model(rows, truth, sheets, "any", ROI)
    assert model["threshold"] >= 0.5 and model["direction"] == "any"
    by_sheet = {}
    for row, name in zip(rows, sheets):
        by_sheet.setdefault(name, set()).add(id(row))
    assert len(seen) == 6  # five folds and the final fit on everything
    for train in seen:
        assert all(ids <= train or not (ids & train) for ids in by_sheet.values())


def test_classifier_is_withheld_when_it_cannot_be_trusted():
    rows, truth = _rows(40)
    with pytest.raises(pc.PeelCheckError):  # one sheet: nothing to cross-validate against
        run_folder.fit_model(rows, truth, ["01"] * 40, "any", ROI)
    # clearly lifted pairs labelled as not lifted: no threshold separates the classes
    wrong = [y and i >= 8 for i, y in enumerate(truth)]
    with pytest.raises(pc.PeelCheckError):
        run_folder.fit_model(rows, wrong, [f"{i:02d}" for i in range(40)], "any", ROI)


def test_ready_made_config_is_written_and_tied_to_direction_and_box(tmp_path):
    import lift_check

    d = make_folder(tmp_path)
    text = report(d)
    out = tmp_path / "raw_config_any.json"
    assert "raw_config_any.json" in text and "可以直接拿去当这个工位的配置文件" in text
    cfg = json.loads(out.read_text(encoding="utf-8"))
    assert cfg["calib"] == {"direction": "any", "roi": pc.roi_key(ROI)} and "model" in cfg
    assert lift_check.check(d / "02_before.png", d / "02_after.png", out)[0] == "OK"
    assert lift_check.check(d / "01_before.png", d / "01_after.png", out)[0] == "NG"
    cfg["roi"]["x"] += 5  # the box was picked again, the limits were not fitted again
    out.write_text(json.dumps(cfg), encoding="utf-8")
    res, detail = lift_check.check(d / "02_before.png", d / "02_after.png", out)
    assert res == "NG" and detail["decision"] == "error"


def test_too_few_pairs_leave_no_config_and_say_what_to_do(tmp_path):
    d = make_folder(tmp_path, n=80)
    report(d)
    assert (tmp_path / "raw_config_any.json").exists()
    for i in range(31, 81):  # 15 pairs per class are left
        (d / f"{i:02d}_before.png").unlink()
        (d / f"{i:02d}_after.png").unlink()
    (d / "labels.txt").write_text("\n".join(f"{i:02d} {'ok' if i % 2 == 0 else 'fail'}" for i in range(1, 31)) + "\n")
    text = report(d)
    assert "*** 没有定门限" in text and "约 30 对" in text
    assert not (tmp_path / "raw_config_any.json").exists()  # the earlier run's config is not left behind


def test_lifted_pairs_labelled_as_failed_are_called_out(tmp_path):
    d = make_folder(tmp_path)
    lines = (d / "labels.txt").read_text().splitlines()
    for i in (2, 4, 6, 8, 10, 12):  # clearly lifted, typed as not lifted; too many to be dropped as typos
        lines[i - 1] = f"{i:02d} partial"
    (d / "labels.txt").write_text("\n".join(lines) + "\n")
    text = report(d)
    assert "*** 这组门限会让很多起来了的也判 NG" in text or "*** 没有定门限" in text
    assert "可以直接拿去当这个工位的配置文件" not in text


def test_no_config_file_when_the_hold_out_shows_a_false_accept(tmp_path):
    d = make_folder(tmp_path)
    lines = (d / "labels.txt").read_text().splitlines()
    for i in (62, 66, 70, 74, 78):  # lifted in the picture, labelled as failed, all in the held-out part
        lines[i - 1] = f"{i:02d} fail"
    (d / "labels.txt").write_text("\n".join(lines) + "\n")
    text = report(d)
    assert "有未成功的被判成了成功" in text and "没有生成配置文件" in text
    assert not (tmp_path / "raw_config_any.json").exists()


def test_config_file_carries_only_what_the_entry_point_accepts(tmp_path):
    import lift_check

    d = make_folder(tmp_path)
    roi = json.loads((d / "roi.json").read_text())
    roi["note"] = "picked on the second sheet"
    (d / "roi.json").write_text(json.dumps(roi))
    report(d)
    out = tmp_path / "raw_config_any.json"
    assert "note" not in json.loads(out.read_text(encoding="utf-8"))["roi"]
    lift_check.load_config(out)
    # a later run that cannot even read the box leaves no config behind
    (d / "roi.json").write_text("{")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/onsite/run_folder.py"), str(d)], capture_output=True, text=True)
    assert r.returncode != 0 and not out.exists()
