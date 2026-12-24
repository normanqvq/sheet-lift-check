"""Training and evaluation scripts (scripts/train), on synthetic pictures only."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
sys.path.insert(0, str(ROOT / "tests"))
import dataset as ds  # noqa: E402
import evaluate  # noqa: E402
import make_synth_index  # noqa: E402
import specular_world as sw  # noqa: E402


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    folder = tmp_path_factory.mktemp("训练") / "合成 数据"
    return make_synth_index.make(folder, n_sheets=18, seed=3)


def test_index_and_input_shapes(synth):
    rows = ds.read_index(synth)
    roi = ds.read_roi(synth.parent / "roi.json")
    assert len(rows) >= 18 and {r["label"] for r in rows} <= {"ok", "fail", "partial"}
    assert Path(rows[0]["before"]).is_absolute()
    crops = ds.load_crops(rows[:3], roi)
    assert crops[0].shape == (2, 224 + 2 * ds.MARGIN, 224 + 2 * ds.MARGIN)  # the same whatever the box size
    x = ds.to_input(crops[0])
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    assert 0.0 <= x[:2].min() and x[:2].max() <= 1.0 + 1e-5
    np.testing.assert_allclose(x[2], x[1] - x[0], atol=1e-6)
    with pytest.raises(ValueError):
        ds.to_input(crops[0], dx=ds.MARGIN + 1)


def test_shift_moves_the_window_by_whole_pixels():
    crop = np.zeros((2, 60, 60), np.float32)
    crop[:, 30, 30] = 255
    a = ds.to_input(crop, 0, 0, margin=10, size=40)
    b = ds.to_input(crop, 3, -2, margin=10, size=40)
    ya, xa = np.unravel_index(a[0].argmax(), a[0].shape)
    yb, xb = np.unravel_index(b[0].argmax(), b[0].shape)
    assert (xa - xb, ya - yb) == (3, -2)


@pytest.mark.parametrize("gain", [0.8, 1.15])
def test_gain_is_removed_from_the_after_picture(gain):
    s = sw.Sheet(np.random.default_rng(0), surround=30.0)
    before, after = s.picture(), s.picture(gain=gain)
    crop = ds.cut_pair(before, after, sw.ROI)
    mid = (crop[0] > 40) & (crop[0] < 200)
    assert abs(float(np.median(crop[1][mid] - crop[0][mid]))) < 3.0
    # pixels that the brighter light alone pushed into saturation must not show up as a difference
    band = (crop[0] >= 250 / max(gain, 1.0)) & (crop[0] < 250)
    if gain > 1:
        assert band.sum() > 100
        # before the fix the median here was +22 grey levels; now only camera noise is left
        assert float(np.median(np.abs(crop[1][band] - crop[0][band]))) < 3.0
        assert float(np.abs(crop[1][band] - crop[0][band]).max()) < 12.0
    # nothing lifted, so nowhere may the compensated picture differ much from the before picture
    assert float(np.percentile(np.abs(crop[1] - crop[0]), 99)) < 12.0


def test_unclear_rows_are_dropped_and_bad_labels_refused(tmp_path):
    head = ",".join(ds.COLUMNS)
    p = tmp_path / "i.csv"
    p.write_text(head + "\na,A,1,1,b.png,a.png,unclear,x,x,2026-12-05\nb,A,1,2,b.png,c.png,ok,x,x,2026-12-05\n", encoding="utf-8")
    assert [r["pair_id"] for r in ds.read_index(p)] == ["b"]
    p.write_text(head + "\na,A,1,1,b.png,a.png,good,x,x,2026-12-05\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ds.read_index(p)
    p.write_text(head + "\na,A,1,1,b.png,a.png,ok,x,x,2026-12-05\na,A,1,2,b.png,c.png,ok,x,x,2026-12-05\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pair_id"):
        ds.read_index(p)
    p.write_text(head + "\na,A,1,1,b.png,a.png,ok,x,x\n", encoding="utf-8")  # last column missing
    with pytest.raises(ValueError, match="date"):
        ds.read_index(p)


def test_splits_never_put_one_sheet_on_both_sides(synth):
    rows = ds.read_index(synth)
    groups = ds.sheet_groups(rows)
    assert len(set(groups)) == len({ds.sheet_key(r) for r in rows})
    seen = []
    for tr, va in ds.group_kfold(groups, 4, seed=1):
        assert not {groups[i] for i in tr} & {groups[i] for i in va}
        assert not {rows[i]["before"] for i in tr} & {rows[i]["before"] for i in va}
        assert sorted(tr + va) == list(range(len(rows)))
        seen += va
    assert sorted(seen) == list(range(len(rows)))  # every pair is validated exactly once
    train, test = ds.split_by_date(rows, 1)
    assert train and test and not set(train) & set(test)
    assert max(rows[i]["date"] for i in train) < min(rows[i]["date"] for i in test)
    assert not {rows[i]["before"] for i in train} & {rows[i]["before"] for i in test}
    with pytest.raises(ValueError):
        ds.split_by_date(rows, 3)  # all three days as test leaves nothing to train on
    with pytest.raises(ValueError):
        ds.group_kfold(["a", "a", "b"], 3)


def row(pid, sheet, before, after, date, label="ok", station="A"):
    return dict(pair_id=pid, station=station, sheet_id=sheet, attempt="1", before=before, after=after,
                label=label, label_source="x", batch="x", date=date)


def test_shared_before_picture_is_one_group_whatever_the_index_says():
    rows = [row("a", "1", "/p/b1.bmp", "/p/a1.bmp", "2026-12-05"),
            row("b", "2", "/p/b1.bmp", "/p/a2.bmp", "2026-12-05"),      # other sheet id, same before picture
            row("c", "3", "/p/b3.bmp", "/p/a3.bmp", "2026-12-05"),
            row("d", "4", "/p/x/../b3.bmp", "/p/a4.bmp", "2026-12-05"),  # same file written differently
            row("e", "5", "/p/b5.bmp", "/p/a5.bmp", "2026-12-05")]
    g = ds.sheet_groups(rows)
    assert g[0] == g[1] and g[2] == g[3] and len({g[0], g[2], g[4]}) == 3
    for tr, va in ds.group_kfold(g, 3):
        assert not {g[i] for i in tr} & {g[i] for i in va}


def test_sheet_that_crosses_midnight_is_refused_not_split():
    rows = [row("a", "1", "/p/b1.bmp", "/p/a1.bmp", "2026-12-05", "fail"),
            row("b", "1", "/p/b1.bmp", "/p/a2.bmp", "2026-12-06"),      # second attempt after midnight
            row("c", "2", "/p/b2.bmp", "/p/a3.bmp", "2026-12-06")]
    with pytest.raises(ValueError, match="同时出现在训练集和测试集"):
        ds.split_by_date(rows, 1)
    rows[1]["date"] = "2026-12-05"
    assert ds.split_by_date(rows, 1) == ([0, 1], [2])


@pytest.mark.parametrize("date", ["12-05-2026", "", "2026-13-01", "26-12-05", "2026.12.05", "20261205"])
def test_dates_that_would_sort_wrongly_are_refused(tmp_path, date):
    p = tmp_path / "i.csv"
    p.write_text(",".join(ds.COLUMNS) + f"\na,A,1,1,b.png,a.png,ok,x,x,{date}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="date"):
        ds.read_index(p)


def test_two_stations_in_one_index_are_refused(tmp_path):
    p = tmp_path / "i.csv"
    p.write_text(",".join(ds.COLUMNS) + "\na,A,1,1,b.png,a.png,ok,x,x,2026-12-05\nb,B,1,1,c.png,d.png,ok,x,x,2026-12-05\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="工位"):
        ds.read_index(p)


def test_missing_class_is_found_before_training():
    labels = [True, False, True, True, False, True]
    ds.check_classes(labels, [0, 1, 2, 3], [4, 5], [([0, 1], [2, 3]), ([1, 2], [0, 3])])
    with pytest.raises(ValueError, match="测试集"):
        ds.check_classes(labels, [0, 1, 2, 4], [3, 5], [([0, 1], [2, 3])])
    with pytest.raises(ValueError, match="第 2 折"):
        ds.check_classes(labels, [0, 1, 2, 3], [4, 5], [([0, 1], [2, 3]), ([2, 3], [0, 1])])


def test_tally_and_upper_bound_on_hand_made_results():
    ids = [f"p{i}" for i in range(8)]
    lifted = [True, True, True, False, False, False, False, False]
    t = evaluate.tally(ids, lifted, ["ok", "ng", "unsure", "ng", "ng", "unsure", "ng", "ng"])
    assert (t["n"], t["n_lifted"], t["n_not_lifted"]) == (8, 3, 5)
    assert (t["false_accept"], t["missed"], t["unsure"]) == (0, 2, 2)
    assert t["missed_ids"] == ["p1", "p2"]
    assert t["upper_bound"] == pytest.approx(1 - 0.05 ** (1 / 5))
    t = evaluate.tally(ids, lifted, ["ok", "ok", "ok", "ok", "ng", "ng", "ng", "ng"])
    assert t["false_accept"] == 1 and t["false_accept_ids"] == ["p3"] and t["upper_bound"] is None
    assert evaluate.upper_bound(30) == pytest.approx(0.095, abs=0.001)
    assert evaluate.upper_bound(100) == pytest.approx(0.0295, abs=0.001)
    assert evaluate.by_threshold([0.2, 0.7, 0.9], 0.7) == ["ng", "ok", "ok"]
    with pytest.raises(ValueError):
        evaluate.tally(ids, lifted, ["yes"] * 8)
    with pytest.raises(ValueError):
        evaluate.upper_bound(0)


@pytest.fixture(scope="module")
def synth_big(tmp_path_factory):
    # enough pairs for fit_limits and for a logistic-regression threshold
    return make_synth_index.make(tmp_path_factory.mktemp("big") / "data", n_sheets=150, seed=5)


def table_row(text, name):
    """The numbers of one method in the report table: [false accepts, missed, unsure]."""
    for line in text.splitlines():
        if line.startswith(name + " ") and "没有结果" not in line and not line.startswith("["):
            return [int(v) for v in line[len(name):].split()[:3]]
    raise AssertionError(f"no table row for {name!r}")


def test_evaluate_without_a_network_writes_a_report(synth_big, tmp_path):
    out = evaluate.main(["--index", str(synth_big), "--roi", str(synth_big.parent / "roi.json"),
                         "--out", str(tmp_path / "报告.txt"), "--test-days", "1", "--folds", "5", "--direction", "any"])
    raw = out.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    assert "门限由训练集确定" in text and "默认门限" not in text  # limits were really fitted
    rules, lr, both = table_row(text, "规则"), table_row(text, "逻辑回归"), table_row(text, "规则+逻辑回归")
    assert rules[0] == 0 and both[0] == 0
    assert both[1] >= max(rules[1], lr[1])  # needing both to agree can only miss more
    assert "按料片数算" in text and "还没有做" in text


def test_method_without_a_threshold_is_named_in_the_report(synth, tmp_path):
    # 18 sheets: the logistic regression cannot get a threshold here; the report must say so
    rows = ds.read_index(synth)
    train, test = ds.split_by_date(rows, 1)
    ids, lifted = [r["pair_id"] for r in rows], [ds.is_lifted(r) for r in rows]
    cv = {ids[i]: (0.9 if lifted[i] else 0.1) for i in train}
    cv[next(ids[i] for i in train if not lifted[i])] = 0.99  # one over-confident not-lifted pair
    bad = tmp_path / "net.json"
    bad.write_text(json.dumps({"method": "net", "fingerprint": FP(synth, rows), "train_cv": cv, "test": {ids[i]: 0.5 for i in test}}), encoding="utf-8")
    out = evaluate.main(["--index", str(synth), "--roi", str(synth.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
                         "--test-days", "1", "--folds", "3", "--direction", "any", "--scores", str(bad)])
    text = out.read_text(encoding="utf-8-sig")
    assert [l for l in text.splitlines() if l.startswith("net") and "没有结果" in l]


def test_scores_are_judged_with_and_without_the_guards(synth, tmp_path):
    rows = ds.read_index(synth)
    train, test = ds.split_by_date(rows, 1)
    ids, lifted = [r["pair_id"] for r in rows], [ds.is_lifted(r) for r in rows]
    perfect = tmp_path / "net.json"
    perfect.write_text(json.dumps({"method": "net", "fingerprint": FP(synth, rows), "train_cv": {ids[i]: (0.9 if lifted[i] else 0.1) for i in train},
                                   "test": {ids[i]: (0.9 if lifted[i] else 0.1) for i in test}}), encoding="utf-8")
    out = evaluate.main(["--index", str(synth), "--roi", str(synth.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
                         "--test-days", "1", "--folds", "3", "--direction", "any", "--scores", str(perfect)])
    text = out.read_text(encoding="utf-8-sig")
    assert table_row(text, "net") == [0, 0, 0]
    g = table_row(text, "保护+net")
    assert g[0] == 0 and g[1] <= g[2]  # the guards can only turn an answer into "unsure"


def test_guards_block_glare_but_not_an_ordinary_pair():
    s = sw.Sheet(np.random.default_rng(1), surround=30.0)
    before = s.picture()
    plain = pc_features(before, s.picture(lifted=90))
    assert not evaluate.blocked_by_guards(plain, evaluate.pc.Limits())
    still = pc_features(before, s.picture())
    assert not evaluate.blocked_by_guards(still, evaluate.pc.Limits())
    tool = pc_features(before, s.picture(tool=True))
    assert evaluate.blocked_by_guards(tool, evaluate.pc.Limits())


def pc_features(b, a):
    return evaluate.pc.features(b, a, sw.ROI)


def FP(index, rows):
    return ds.fingerprint(rows, ds.read_roi(index.parent / "roi.json"))


@pytest.mark.parametrize("side", ["train", "test", "labels", "roi", "cut short"])
def test_scores_that_do_not_belong_to_this_index_are_refused(synth, tmp_path, side):
    rows = ds.read_index(synth)
    train, test = ds.split_by_date(rows, 1)
    ids = [r["pair_id"] for r in rows]
    tr, te = (train[1:], test) if side == "train" else (train, test[1:]) if side == "test" else (train, test)
    d = {"method": "x", "fingerprint": FP(synth, rows), "train_cv": {ids[i]: 0.1 for i in tr}, "test": {ids[i]: 0.1 for i in te}}
    if side == "cut short":
        del d["fingerprint"]
    bad = tmp_path / "s.json"
    bad.write_text(json.dumps(d), encoding="utf-8")
    fp = FP(synth, rows)
    if side == "labels":  # one label corrected after training
        changed = [dict(r) for r in rows]
        changed[0]["label"] = "fail" if changed[0]["label"] == "ok" else "ok"
        fp = FP(synth, changed)
    if side == "roi":
        roi = ds.read_roi(synth.parent / "roi.json")
        fp = ds.fingerprint(rows, evaluate.pc.Roi(roi.x + 1, roi.y, roi.w, roi.h, roi.corner_x, roi.corner_y))
    args = ([ids[i] for i in train], [False] * len(train), [ids[i] for i in test])
    with pytest.raises(ValueError):
        evaluate.scores_method(bad, *args, fp)
    if side == "labels":
        assert evaluate.scores_method(bad, *args, FP(synth, rows))[0] == "x"  # the untouched index is accepted


def test_brighter_direction_uses_the_same_base_limits_as_the_calibration_tool():
    assert evaluate.base_limits("brighter").max_glare_frac == 1.0
    assert evaluate.base_limits("any") == evaluate.pc.Limits()
    # a lift whose flap burns out: with "brighter" the glare guard must not block it
    s = sw.Sheet(np.random.default_rng(2), surround=30.0)
    f = evaluate.pc.features(s.picture(), s.picture(lifted=90, flap=255.0), sw.ROI, direction="brighter")
    assert evaluate.blocked_by_guards(f, evaluate.pc.Limits())
    assert not evaluate.blocked_by_guards(f, evaluate.base_limits("brighter"))


def test_a_speck_of_change_is_not_blocked_by_the_guards():
    before = np.full((240, 320), 120, np.uint8)
    after = before.copy()
    after[100:104, 150:154] = 200  # 16 px in an 80 x 80 box
    roi = evaluate.pc.Roi(100, 60, 80, 80, 100, 60)
    f = evaluate.pc.features(before, after, roi)
    assert 0 < f.changed_frac < 0.01
    assert evaluate.pc.decide(f)[0] == "fail" and not evaluate.blocked_by_guards(f, evaluate.pc.Limits())
    far = evaluate.pc.features(before, after, evaluate.pc.Roi(100, 60, 80, 80, 900, 900))  # reference point far outside
    assert not evaluate.blocked_by_guards(far, evaluate.pc.Limits())


def test_frozen_stage_changes_only_the_last_layer_and_runs_repeat():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import train_cnn

    rng = np.random.default_rng(0)
    crops = [rng.uniform(0, 255, (2, 60, 60)).astype(np.float32) for _ in range(8)]
    labels = [True, False] * 4
    args = train_cnn.parse(["--index", "x", "--roi", "x", "--out", "x", "--batch", "4", "--no-pretrained",
                            "--epochs-head", "1", "--epochs-full", "0"])
    torch.manual_seed(7)
    start = train_cnn.build_model(False).state_dict()
    start = {k: v.clone() for k, v in start.items()}
    head = train_cnn.train_one(crops, labels, args, torch.device("cpu"), seed=7).state_dict()
    changed = {k for k in start if not torch.equal(start[k], head[k])}
    assert changed == {"fc.weight", "fc.bias"}  # backbone weights and BatchNorm statistics untouched

    args.epochs_full = 1
    m1 = train_cnn.train_one(crops, labels, args, torch.device("cpu"), seed=7)
    m2 = train_cnn.train_one(crops, labels, args, torch.device("cpu"), seed=7)
    m3 = train_cnn.train_one(crops, labels, args, torch.device("cpu"), seed=8)
    p1, p2, p3 = (train_cnn.predict(m, crops, torch.device("cpu")) for m in (m1, m2, m3))
    assert p1 == p2 and p1 != p3                       # the seed decides the run
    assert p1 == train_cnn.predict(m1, crops, torch.device("cpu"))  # no augmentation when scoring


def test_tiny_training_run_end_to_end(synth, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import train_cnn

    rows = ds.read_index(synth)
    train, test = ds.split_by_date(rows, 1)
    path = train_cnn.main(["--index", str(synth), "--roi", str(synth.parent / "roi.json"), "--out", str(tmp_path / "运行"),
                           "--test-days", "1", "--folds", "2", "--epochs-head", "1", "--epochs-full", "1",
                           "--batch", "8", "--device", "cpu", "--no-pretrained"])
    d = json.loads(path.read_text(encoding="utf-8"))
    assert set(d["train_cv"]) == {rows[i]["pair_id"] for i in train}
    assert set(d["test"]) == {rows[i]["pair_id"] for i in test}
    assert all(0.0 <= v <= 1.0 for v in list(d["train_cv"].values()) + list(d["test"].values()))
    assert d["pretrained"] is False and (path.parent / "cnn_seed0.pt").stat().st_size > 1_000_000
    # the scores file is accepted by the report (one epoch from scratch: the numbers themselves mean nothing)
    out = evaluate.main(["--index", str(synth), "--roi", str(synth.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
                         "--test-days", "1", "--folds", "3", "--direction", "any", "--scores", str(path)])
    text = out.read_text(encoding="utf-8-sig")
    assert [l for l in text.splitlines() if l.startswith("cnn_seed0 ")]  # in the table, or named as having no result
    assert d["fingerprint"] == FP(synth, rows)


def copy_rows(index, tmp_path, edit):
    """A copy of the synthetic index next to the original pictures, with rows changed by edit(rows)."""
    import csv

    with open(index, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["before"], r["after"] = str(index.parent / r["before"]), str(index.parent / r["after"])
    rows = edit(rows) or rows
    out = tmp_path / "index.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ds.COLUMNS))
        w.writeheader()
        w.writerows(rows)
    return out


def test_copy_of_a_test_picture_under_another_name_is_not_accepted_into_training(synth, tmp_path):
    import shutil

    def edit(rows):
        last = max(r["date"] for r in rows)
        victim = next(r for r in rows if r["date"] == last)
        b, a = tmp_path / "copy_b.png", tmp_path / "copy_a.png"
        shutil.copyfile(victim["before"], b)
        shutil.copyfile(victim["after"], a)
        first = min(r["date"] for r in rows)
        rows.append(dict(victim, pair_id="leak", sheet_id="999", before=str(b), after=str(a), date=first))

    with pytest.raises(ValueError):
        ds.split_by_date(ds.read_index(copy_rows(synth, tmp_path, edit)), 1)


def test_rows_that_cannot_be_judged_wrongly_are_refused(synth, tmp_path):
    def same_picture_twice(rows):
        rows.append(dict(rows[0], pair_id="same", after=rows[0]["before"], label="fail"))

    with pytest.raises(ValueError, match="同一张照片"):
        ds.split_by_date(ds.read_index(copy_rows(synth, tmp_path, same_picture_twice)), 1)

    def repeated(rows):
        rows.append(dict(rows[-1], pair_id="again"))

    with pytest.raises(ValueError, match="同一对照片"):
        ds.split_by_date(ds.read_index(copy_rows(synth, tmp_path, repeated)), 1)


def test_fingerprint_follows_the_picture_content_not_the_file_name(synth, tmp_path):
    import shutil

    rows = ds.read_index(synth)
    roi = ds.read_roi(synth.parent / "roi.json")
    other = tmp_path / "other"
    shutil.copytree(synth.parent, other)
    same = ds.read_index(other / synth.name)
    assert ds.fingerprint(same, roi) == ds.fingerprint(rows, roi)  # moved to another folder: still the same data
    target = Path(same[0]["after"])
    target.write_bytes(Path(same[1]["after"]).read_bytes())          # one picture overwritten, name unchanged
    assert ds.fingerprint(ds.read_index(other / synth.name), roi) != ds.fingerprint(rows, roi)


def test_unclear_rows_are_counted_in_the_report(synth, tmp_path):
    def edit(rows):
        last = max(r["date"] for r in rows)
        hit = [r for r in rows if r["date"] == last and r["label"] != "ok"][:1] + [r for r in rows if r["date"] != last][:2]
        for r in hit:
            r["label"] = "unclear"

    idx = copy_rows(synth, tmp_path, edit)
    out = evaluate.main(["--index", str(idx), "--roi", str(synth.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
                         "--test-days", "1", "--folds", "3", "--direction", "any"])
    assert "有 3 对标成了 unclear" in out.read_text(encoding="utf-8-sig")
    assert "训练日期 2 对，测试日期 1 对" in out.read_text(encoding="utf-8-sig")


@pytest.mark.parametrize("value", [float("nan"), 1.5, -0.1, "0.5", None])
def test_scores_that_are_not_probabilities_are_refused(synth, tmp_path, value):
    rows = ds.read_index(synth)
    train, test = ds.split_by_date(rows, 1)
    ids = [r["pair_id"] for r in rows]
    d = {"method": "x", "fingerprint": FP(synth, rows), "train_cv": {ids[i]: 0.1 for i in train}, "test": {ids[i]: 0.1 for i in test}}
    d["test"][ids[test[0]]] = value
    bad = tmp_path / "s.json"
    bad.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="分数"):
        evaluate.scores_method(bad, [ids[i] for i in train], [False] * len(train), [ids[i] for i in test], FP(synth, rows))


def test_dates_rewritten_by_excel_are_normalised(tmp_path):
    p = tmp_path / "i.csv"
    p.write_text(",".join(ds.COLUMNS) + "\na,A,1,1,b.png,a.png,ok,x,x,2026/12/5\nb,A,2,1,c.png,d.png,ok,x,x,2026-12-10\n"
                 ",,,,,,,,,\n", encoding="utf-8")  # plus an empty row as Excel leaves it
    assert [r["date"] for r in ds.read_index(p)] == ["2026-12-05", "2026-12-10"]


def test_index_saved_by_excel_as_gbk_is_read(tmp_path):
    p = tmp_path / "i.csv"
    p.write_bytes((",".join(ds.COLUMNS) + "\r\na,A,1,1,图\\b.png,图\\a.png,ok,人工看过,x,2026-12-05\r\n").encode("gbk"))
    rows = ds.read_index(p)
    assert rows[0]["label_source"] == "人工看过"
    p.write_bytes(b"\xff\xfe" + "pair_id".encode("utf-16-le"))  # "Unicode text" from Excel
    with pytest.raises(ValueError, match="UTF-8"):
        ds.read_index(p)


def test_picture_problems_name_the_pair(synth, tmp_path):
    import cv2

    rows = ds.read_index(synth)
    roi_path = synth.parent / "roi.json"
    assert ds.roi_image_size(roi_path) == (sw.W, sw.H)
    ds.read_pair(rows[0], ds.roi_image_size(roi_path))
    with pytest.raises(ValueError, match=rows[0]["pair_id"] + ".*选框时"):
        ds.read_pair(rows[0], (2448, 2048))  # both pictures have another size than the box was chosen on
    colour = tmp_path / "c.png"
    cv2.imwrite(str(colour), np.zeros((sw.H, sw.W, 3), np.uint8))
    with pytest.raises(ValueError, match="彩色"):
        ds.read_pair(dict(rows[0], after=str(colour)))
    bad = tmp_path / "roi.json"
    bad.write_text('{"x": 1, "y": 2, "w": 3, "h": 4}', encoding="utf-8")
    with pytest.raises(ValueError, match="框文件"):
        ds.read_roi(bad)


def test_augmentation_strength_does_not_depend_on_the_box_size():
    # the same scene at 1x and 4x resolution must give the same network input size and shift range
    s = sw.Sheet(np.random.default_rng(0), surround=30.0)
    b, a = s.picture(), s.picture(lifted=90)
    import cv2

    big = lambda im: cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    r = sw.ROI
    roi4 = evaluate.pc.Roi(r.x * 4, r.y * 4, r.w * 4, r.h * 4, r.corner_x * 4, r.corner_y * 4)
    c1, c4 = ds.cut_pair(b, a, r), ds.cut_pair(big(b), big(a), roi4)
    assert c1.shape == c4.shape
    assert float(np.abs(ds.to_input(c1) - ds.to_input(c4)).mean()) < 0.02


def test_direction_has_to_be_given(synth, tmp_path):
    with pytest.raises(SystemExit):
        evaluate.main(["--index", str(synth), "--roi", str(synth.parent / "roi.json"), "--out", str(tmp_path / "r.txt")])


import csv  # noqa: E402

import cv2  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
import test_band_mode as bm  # noqa: E402


def band_index(folder, n_sheets=70, seed=0, sources=("onsite",), with_before=True):
    """Sheets with a taut band (ok), a wavy fold (partial) or nothing (fail); two days."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_sheets):
        base = bm.film(rng)
        bm.write(folder / f"{i:03d}_0.png", bm.shot(base, rng, "flat"))
        first = ("dropped", "partial") if i % 2 else ("flat", "fail")
        for k, (kind, label) in enumerate([first, ("taut", "ok")], 1):
            bm.write(folder / f"{i:03d}_{k}.png", bm.shot(base, rng, kind))
            rows.append(dict(pair_id=f"{i:03d}_{k}", station="B", sheet_id=f"{i:03d}", attempt=str(k),
                             before=f"{i:03d}_0.png" if with_before else "", after=f"{i:03d}_{k}.png", label=label,
                             label_source=sources[i % len(sources)], batch="b1",
                             date="2026-12-05" if i < n_sheets * 0.6 else "2026-12-06"))
    with open(folder / "index.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ds.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    r = bm.ROI
    (folder / "roi.json").write_text(json.dumps(dict(x=r.x, y=r.y, w=r.w, h=r.h, corner_x=r.corner_x, corner_y=r.corner_y,
                                                    image_w=bm.W, image_h=bm.H)), encoding="utf-8")
    return folder / "index.csv"


def table(text, name):
    """The numbers of one method's row in the report: (false accepts, missed, unsure)."""
    line = next(l for l in text.splitlines() if l.startswith(name + " "))
    return tuple(int(v) for v in line[len(name):].split()[:3])


def test_band_report_separates_dropped_from_held_and_change_features_do_not(tmp_path):
    idx = band_index(tmp_path / "直带")
    out = evaluate.main(["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
                         "--test-days", "1", "--direction", "any", "--band", "--no-gain"])
    text = out.read_text(encoding="utf-8-sig")
    assert table(text, "规则（直带）") == (0, 0, 0)
    assert "规则+逻辑回归" not in text and "按直带判断" in text and "吸前+吸后输入的图像网络不做光照补偿" in text
    assert "脱落或只起一点（partial） 14 对" in text and "没分离（fail） 14 对" in text
    assert "onsite 84 / 56" in text and "不能对外引用" not in text and "成功的 28 对，没成功的 28 对" in text
    # the delivered area rule (no band in the config) on the same pictures: it cannot be trusted with dropped film
    old = evaluate.main(["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--out", str(tmp_path / "old.txt"),
                         "--test-days", "1", "--direction", "any", "--no-gain"])
    fa, missed, _ = table(old.read_text(encoding="utf-8-sig"), "规则")
    assert fa + missed >= 8


def test_band_needs_no_gain_and_a_band_that_fits_the_box(tmp_path):
    idx = band_index(tmp_path / "d", n_sheets=6)
    common = ["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
              "--test-days", "1", "--direction", "any"]
    with pytest.raises(SystemExit, match="--no-gain"):
        evaluate.main(common + ["--band"])
    with pytest.raises(SystemExit, match="直带的参数不可用"):
        evaluate.main(common + ["--band-len", "5000", "--no-gain"])


def test_band_rule_without_enough_pairs_is_named_as_having_no_result(tmp_path):
    idx = band_index(tmp_path / "d", n_sheets=10)
    out = evaluate.main(["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
                         "--test-days", "1", "--direction", "any", "--band", "--no-gain"])
    line = next(l for l in out.read_text(encoding="utf-8-sig").splitlines() if l.startswith("规则（直带）"))
    assert "没有结果" in line and "至少要 20 个" in line and "脱落" in line


def test_false_accepts_are_counted_by_kind():
    t = evaluate.tally(["a", "b", "c", "d"], [False, False, False, True], ["ok", "ok", "ng", "ok"])
    text = evaluate.report_text([], [("m", t, "")], kinds={"a": "partial", "b": "fail", "c": "partial", "d": "ok"})
    assert "脱落或只起一点（partial） 1，没分离（fail） 1" in text
    assert "误放按标签分" not in evaluate.report_text([], [("m", evaluate.tally(["d"], [True], ["ok"]), "")], kinds={"d": "ok"})


def test_label_sources_can_be_restricted_and_photo_labels_are_flagged(tmp_path):
    idx = band_index(tmp_path / "d", sources=("onsite", "sequence", "photo"))
    assert {r["label_source"] for r in ds.read_index(idx, sources=["onsite", "sequence"])} == {"onsite", "sequence"}
    with pytest.raises(ValueError):
        ds.read_index(idx, sources=["nobody"])
    common = ["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--test-days", "1", "--direction", "any",
              "--band", "--no-gain"]
    text = evaluate.main(common + ["--out", str(tmp_path / "all.txt")]).read_text(encoding="utf-8-sig")
    assert "不能对外引用" in text and "['photo']" in text and "只用了这些标签来源" not in text
    assert "按拍摄顺序推出来的标签（sequence）" in text
    text = evaluate.main(common + ["--out", str(tmp_path / "some.txt"), "--sources", " Onsite, sequence,"]).read_text(encoding="utf-8-sig")
    assert "不能对外引用" not in text and "只用了这些标签来源（--sources）：onsite, sequence" in text
    n_photo = sum(1 for r in ds.read_index(idx) if r["label_source"] == "photo")
    assert f"没有用的有 {n_photo} 对" in text and n_photo > 0


def test_label_source_spelling_is_normalised_and_unknown_sources_are_flagged(tmp_path):
    idx = band_index(tmp_path / "d", sources=("onsite", " Onsite ", "PHOTO", "看照片", ""))
    rows = ds.read_index(idx)
    assert {r["label_source"] for r in rows} == {"onsite", "photo", "看照片", ""}
    assert len(ds.read_index(idx, sources=ds.parse_sources("ONSITE"))) == sum(1 for r in rows if r["label_source"] == "onsite")
    with pytest.raises(ValueError):
        ds.parse_sources(" , ")
    text = evaluate.main(["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--test-days", "1", "--direction", "any",
                          "--band", "--no-gain", "--out", str(tmp_path / "r.txt")]).read_text(encoding="utf-8-sig")
    assert "不能对外引用" in text and "看照片" in text and "（空）" in text


def test_unclear_and_excluded_rows_are_counted_with_normalised_dates(tmp_path):
    idx = band_index(tmp_path / "d", sources=("onsite", "photo"))
    lines = idx.read_text(encoding="utf-8").splitlines()
    head, body = lines[0], lines[1:]
    cols = head.split(",")
    li, di, si = cols.index("label"), cols.index("date"), cols.index("label_source")
    changed = []
    for k, line in enumerate(body):
        c = line.split(",")
        c[di] = c[di].replace("-", "/")                       # Excel style
        if k in (len(body) - 1, len(body) - 3):                # two rows of the last day become unclear
            c[li] = "unclear"
        changed.append(",".join(c))
    idx.write_text("\n".join([head] + changed) + "\n", encoding="utf-8")
    unclear, excluded = [], []
    ds.read_index(idx, dropped=unclear, sources=["onsite"], excluded=excluded)
    assert all(r["date"] == "2026-12-06" for r in unclear + [r for r in excluded if r["label"] == "unclear"])
    assert len(unclear) + sum(1 for r in excluded if r["label"] == "unclear") == 2
    assert excluded and all(r["label_source"] == "photo" for r in excluded)


def test_no_gain_leaves_the_after_picture_alone_and_changes_the_fingerprint(tmp_path):
    rng = np.random.default_rng(1)
    base = bm.film(rng)
    b, a = bm.shot(base, rng, "flat"), bm.shot(base, rng, "flat", gain=0.7)
    fixed, raw = ds.cut_pair(b, a, bm.ROI), ds.cut_pair(b, a, bm.ROI, fix_gain=False)
    assert abs(float(np.median(fixed[1] - fixed[0]))) < 3.0       # compensated: looks unchanged
    # not compensated: layer 1 is the after picture itself, only cut and shrunk
    plain = ds.cut_pair(a, a, bm.ROI, fix_gain=False)[0]
    np.testing.assert_allclose(raw[1], plain, atol=1e-3)
    assert float(np.median(raw[0] - raw[1])) > 15.0
    idx = band_index(tmp_path / "d", n_sheets=4)
    rows, roi = ds.read_index(idx), ds.read_roi(idx.parent / "roi.json")
    assert ds.fingerprint(rows, roi) != ds.fingerprint(rows, roi, fix_gain=False)


def test_tool_around_the_box_does_not_turn_an_unchanged_film_into_a_change():
    """With the tool all around the box the ring gives a false light change; band mode must not use it."""
    rng = np.random.default_rng(2)
    base = bm.film(rng)
    b = bm.shot(base, rng, "flat")
    a = bm.shot(base, rng, "flat")
    r = bm.ROI
    tool = np.ones(a.shape, bool)
    tool[r.y : r.y + r.h, r.x : r.x + r.w] = False
    a[tool] = (a[tool] * 0.6).astype(np.uint8)                     # the tool darkens everything outside the box
    assert bm.pc.features(b, a, r).changed_frac > 0.5
    f = bm.pc.features(b, a, r, band=bm.BAND)
    assert f.changed_frac < 0.01 and f.gain == 1.0
    assert "没分离" in bm.pc.decide(f, bm.LIM)[1]


def test_training_and_report_agree_on_no_gain(tmp_path):
    pytest.importorskip("torch")
    import train_cnn

    idx = band_index(tmp_path / "d", n_sheets=30)
    base = ["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--test-days", "1"]
    path = train_cnn.main(base + ["--out", str(tmp_path / "run"), "--folds", "2", "--epochs-head", "1", "--epochs-full", "1",
                                  "--batch", "8", "--device", "cpu", "--no-pretrained", "--no-gain"])
    assert json.loads(path.read_text(encoding="utf-8"))["settings"]["no_gain"] is True
    seen = {}
    real_crops, real_index = ds.load_crops, ds.read_index
    try:
        ds.load_crops = lambda *a, **k: seen.update(crops=k) or real_crops(*a, **k)
        ds.read_index = lambda *a, **k: seen.update(index=k) or real_index(*a, **k)
        train_cnn.main(base + ["--out", str(tmp_path / "run2"), "--folds", "2", "--epochs-head", "1", "--epochs-full", "0",
                               "--batch", "8", "--device", "cpu", "--no-pretrained", "--no-gain", "--sources", "onsite"])
    finally:
        ds.load_crops, ds.read_index = real_crops, real_index
    assert seen["crops"]["fix_gain"] is False and seen["index"]["sources"] == ["onsite"]
    rep = base + ["--out", str(tmp_path / "r.txt"), "--direction", "any", "--scores", str(path)]
    text = evaluate.main(rep + ["--band", "--no-gain"]).read_text(encoding="utf-8-sig")
    assert [l for l in text.splitlines() if l.startswith("cnn_seed0 ")]
    with pytest.raises(ValueError, match="no-gain"):
        evaluate.main(rep)


def test_band_mode_guards_block_what_the_delivered_check_would_not_judge():
    rng = np.random.default_rng(3)
    base = bm.film(rng)
    taut = bm.shot(base, rng, "taut")
    lim = bm.LIM
    held = bm.pc.features(bm.shot(base, rng, "flat"), taut, bm.ROI, band=bm.BAND)
    already = bm.pc.features(taut, taut.copy(), bm.ROI, band=bm.BAND)          # band already in the before picture
    burnt = taut.copy()
    burnt[bm.ROI.y : bm.ROI.y + 220, bm.ROI.x : bm.ROI.x + bm.ROI.w] = 255
    blind = bm.pc.features(bm.shot(base, rng, "flat"), burnt, bm.ROI, band=bm.BAND)
    assert [evaluate.blocked_by_guards(f, lim) for f in (held, already, blind)] == [False, True, True]


def test_rule_rows_use_the_delivered_call_whatever_no_gain_says(tmp_path, monkeypatch):
    idx = band_index(tmp_path / "d", n_sheets=6)
    calls = []
    real = evaluate.pc.features
    monkeypatch.setattr(evaluate.pc, "features", lambda *a, **k: calls.append(k) or real(*a, **k))
    try:
        evaluate.main(["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
                       "--test-days", "1", "--direction", "any", "--no-gain"])
    except SystemExit:
        pass
    assert calls and all("fix_gain" not in k and k["band"] is None for k in calls)


# ---- one after picture as the input; the before picture is optional ----

import shutil  # noqa: E402
import subprocess  # noqa: E402


def test_after_only_input_is_three_copies_of_the_after_layer():
    crop = np.zeros((2, 60, 60), np.float32)
    crop[0] = 200.0
    crop[1, 20:40, 20:40] = 100.0
    x = ds.to_input(crop, margin=10, size=40, mode="after")
    assert x.shape == (3, 40, 40) and np.array_equal(x[0], x[1]) and np.array_equal(x[1], x[2])
    assert x.max() == pytest.approx(100 / 255) and not np.isclose(x, 200 / 255).any()   # nothing of the before layer
    pair = ds.to_input(crop, margin=10, size=40)
    assert np.isclose(pair[0], 200 / 255).all() and np.array_equal(pair[1], x[0])
    with pytest.raises(ValueError):
        ds.to_input(crop, margin=10, size=40, mode="both")


def test_rows_without_a_before_picture_are_read_grouped_and_checked(tmp_path):
    idx = band_index(tmp_path / "d", n_sheets=6, with_before=False)
    rows, roi = ds.read_index(idx), ds.read_roi(tmp_path / "d" / "roi.json")
    assert all(r["before"] == "" for r in rows) and all(Path(r["after"]).is_absolute() for r in rows)
    assert len(set(ds.sheet_groups(rows))) == 6                    # one group per sheet, not one big group
    ds.check_pairs(rows)
    assert ds.fingerprint(rows, roi, fix_gain=False) != ds.fingerprint(rows[:-1], roi, fix_gain=False)
    b, a = ds.read_pair(rows[0], use_before=False)
    assert b is None and a.ndim == 2
    with pytest.raises(ValueError, match="吸前图"):
        ds.read_pair(rows[0])
    with pytest.raises(ValueError):
        ds.load_crops(rows[:1], roi)
    with pytest.raises(ValueError):
        ds.load_crops(rows[:1], roi, use_before=False)             # ... so it must be switched off explicitly
    crop = ds.load_crops(rows[:1], roi, fix_gain=False, use_before=False)[0]
    np.testing.assert_array_equal(crop[0], crop[1])
    plain = ds.cut_pair(a, a, roi, fix_gain=False)
    np.testing.assert_allclose(crop[1], plain[1], atol=1e-3)


def test_same_after_picture_twice_and_missing_after_are_refused(tmp_path):
    idx = band_index(tmp_path / "d", n_sheets=4)
    lines = idx.read_text(encoding="utf-8").splitlines()
    ai = lines[0].split(",").index("after")
    first, other = lines[1].split(","), lines[3].split(",")                   # attempts of two different sheets
    shutil.copy(tmp_path / "d" / first[ai], tmp_path / "d" / "copy.png")      # same content under another name
    other[ai] = "copy.png"
    write = lambda row: idx.write_text("\n".join(lines[:3] + [",".join(row)] + lines[4:]) + "\n", encoding="utf-8")
    write(other)
    with pytest.raises(ValueError, match="同一张吸后图"):                      # other before picture, same after picture
        ds.check_pairs(ds.read_index(idx))
    other[ai] = ""
    write(other)
    with pytest.raises(ValueError, match="没有填吸后图"):
        ds.read_index(idx)


FAST = ["--folds", "2", "--epochs-head", "1", "--epochs-full", "1", "--batch", "8", "--device", "cpu", "--no-pretrained"]


def test_after_only_training_without_before_pictures_and_what_the_report_says(tmp_path):
    pytest.importorskip("torch")
    import train_cnn

    idx = band_index(tmp_path / "d", n_sheets=30, with_before=False)
    base = ["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--test-days", "1"]
    with pytest.raises(SystemExit, match="--input after"):
        train_cnn.main(base + ["--out", str(tmp_path / "run0")] + FAST)            # the pair input needs before pictures
    path = train_cnn.main(base + ["--out", str(tmp_path / "run")] + FAST + ["--input", "after"])
    d = json.loads(path.read_text(encoding="utf-8"))
    assert path.name == "cnn_after_seed0_scores.json" and (path.parent / "cnn_after_seed0.pt").exists()
    assert d["method"] == "cnn_after_seed0" and d["input"] == "after" and d["settings"]["no_gain"] is True
    rep = base + ["--out", str(tmp_path / "r.txt"), "--direction", "any", "--scores", str(path)]
    plain = evaluate.main(rep).read_text(encoding="utf-8-sig")                      # accepted with or without --no-gain:
    text = evaluate.main(rep + ["--no-gain"]).read_text(encoding="utf-8-sig")       # the after input is never compensated
    assert table(plain, "cnn_after_seed0") == table(text, "cnn_after_seed0")
    for name in ("规则", "逻辑回归", "规则+逻辑回归", "保护+cnn_after_seed0"):
        line = next(l for l in text.splitlines() if l.startswith(name + " "))
        assert "没有结果" in line and "吸前图" in line
    note = next(l for l in text.splitlines() if l.startswith("[cnn_after_seed0]"))
    assert "只看吸后一张图" in note                                                  # in the method's own note
    head = text.split("\n方法")[0]                                                  # everything above the table
    assert "规则、逻辑回归和保护判断在这份清单上没有结果" in head and "只靠料片编号" in head
    assert "平均每片料：训练集 2.0 对，测试集 2.0 对" in head and "拍的是同一张料片" in text


def test_after_only_scores_do_not_depend_on_the_before_pictures(tmp_path):
    pytest.importorskip("torch")
    import train_cnn

    idx = band_index(tmp_path / "a", n_sheets=30, seed=5)
    shutil.copytree(tmp_path / "a", tmp_path / "b")
    rng = np.random.default_rng(6)
    for f in (tmp_path / "b").glob("*_0.png"):                                      # other before pictures, same after pictures
        bm.write(f, rng.integers(0, 255, (bm.H, bm.W)).astype(np.uint8))

    def scores(folder, mode):
        args = ["--index", str(tmp_path / folder / "index.csv"), "--roi", str(tmp_path / folder / "roi.json"),
                "--test-days", "1", "--out", str(tmp_path / f"run_{folder}_{mode}"), "--input", mode] + FAST
        d = json.loads(train_cnn.main(args + (["--no-gain"] if mode == "pair" else [])).read_text(encoding="utf-8"))
        return d["test"], d["train_cv"], d["fingerprint"]

    ta, ca, fa = scores("a", "after")
    tb, cb, fb = scores("b", "after")
    assert ta == tb and ca == cb and fa != fb                                       # not one bit of the before pictures gets in
    assert scores("a", "pair")[0] != scores("b", "pair")[0]                         # the pair input does use them


# ---- more cases ----

def test_fingerprint_follows_sheet_ids_and_dates(tmp_path):
    idx = band_index(tmp_path / "d", n_sheets=4, with_before=False)
    rows, roi = ds.read_index(idx), ds.read_roi(tmp_path / "d" / "roi.json")
    fp = ds.fingerprint(rows, roi, fix_gain=False)
    for key, value in (("sheet_id", "999"), ("date", "2026-12-09"), ("station", "C")):
        changed = [dict(r) for r in rows]
        changed[0][key] = value
        assert ds.fingerprint(changed, roi, fix_gain=False) != fp, key           # regrouping after training is noticed


def test_rows_without_before_group_by_sheet_id_whatever_the_date():
    r = lambda pid, sheet, date, before="": row(pid, sheet, before, f"/p/{pid}.bmp", date)
    rows = [r("a", "7", "2026-12-05"), r("b", "7", "2026-12-06"), r("c", "8", "2026-12-06")]
    g = ds.sheet_groups(rows)
    assert g[0] == g[1] != g[2]                                                  # same sheet id on two days: one sheet
    with pytest.raises(ValueError, match="不能在不同的日期重复使用"):
        ds.split_by_date(rows, 1)
    with_before = [r("a", "7", "2026-12-05", "/p/x.bmp"), r("b", "7", "2026-12-06", "/p/y.bmp")]
    g = ds.sheet_groups(with_before)
    assert g[0] != g[1]                                                          # with before pictures ids may restart every day


def test_a_picture_used_as_before_and_as_after_ties_the_rows_together():
    rows = [row("fresh", "1", "", "/p/0.bmp", "2026-12-05"),                     # the fresh-sheet picture as its own sample
            row("held", "2", "/p/0.bmp", "/p/1.bmp", "2026-12-05"),              # ... and as the before picture of another row
            row("same", "3", "/p/9.bmp", "/p/1.bmp", "2026-12-05"),              # same after picture under another sheet id
            row("other", "4", "", "/p/5.bmp", "2026-12-05")]
    g = ds.sheet_groups(rows)
    assert g[0] == g[1] == g[2] != g[3]


def test_before_placeholders_count_as_no_picture_and_staged_labels_are_trusted(tmp_path):
    idx = band_index(tmp_path / "d", n_sheets=30, with_before=False, sources=("staged",))
    text = idx.read_text(encoding="utf-8").replace(",,", ",-,", 1)
    idx.write_text(text, encoding="utf-8")
    rows = ds.read_index(idx)
    assert all(r["before"] == "" for r in rows)
    out = evaluate.main(["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
                         "--test-days", "1", "--direction", "any"]).read_text(encoding="utf-8-sig")
    assert "不能对外引用" not in out and "按固定顺序有意做出来的状态（staged）" in out
    assert "用 --scores 给出它的分数文件" in out


def test_mixed_index_gives_no_rule_rows_rather_than_rows_on_a_subset(tmp_path):
    idx = band_index(tmp_path / "d", n_sheets=30)
    lines = idx.read_text(encoding="utf-8").splitlines()
    bi = lines[0].split(",").index("before")
    cells = lines[-1].split(",")
    cells[bi] = ""                                                               # one row of the test day loses its before picture
    idx.write_text("\n".join(lines[:-1] + [",".join(cells)]) + "\n", encoding="utf-8")
    out = evaluate.main(["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--out", str(tmp_path / "r.txt"),
                         "--test-days", "1", "--direction", "any", "--band", "--no-gain"]).read_text(encoding="utf-8-sig")
    for name in ("规则（直带）", "逻辑回归（变化量）"):
        line = next(l for l in out.splitlines() if l.startswith(name + " "))
        assert "没有结果" in line and "1 行没有吸前图" in line


def test_after_input_is_centred_and_used_for_training_and_for_scoring(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import train_cnn

    crop = np.full((2, 60, 60), 127.5, np.float32)
    crop[0] = 10.0                                                               # the before layer must not show up
    x, _ = train_cnn.PairSet([crop], [1], augment=False, mode="after")[0]
    assert x.shape == (3, 60 - 2 * ds.MARGIN, 60 - 2 * ds.MARGIN) or x.shape[0] == 3
    assert abs(float(x.mean())) < 1e-5 and float(x.std()) < 1e-5                 # mid grey becomes 0
    modes = []
    real = ds.to_input
    monkeypatch.setattr(ds, "to_input", lambda *a, **k: modes.append(k.get("mode", "pair")) or real(*a, **k))
    idx = band_index(tmp_path / "d", n_sheets=12, with_before=False)
    train_cnn.main(["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--test-days", "1",
                    "--out", str(tmp_path / "run"), "--input", "after"] + FAST)
    assert modes and set(modes) == {"after"}                                     # cross-validation, final training and scoring


def test_after_only_crop_is_the_after_picture_and_sizes_are_still_checked(tmp_path):
    rng = np.random.default_rng(8)
    a = bm.shot(bm.film(rng), rng, "taut")
    r, m, size = bm.ROI, ds.MARGIN, ds.INPUT_SIZE
    mx, my = int(np.ceil(m * r.w / size)), int(np.ceil(m * r.h / size))
    padded = cv2.copyMakeBorder(a, my, my, mx, mx, cv2.BORDER_REPLICATE)
    want = cv2.resize(padded[r.y : r.y + r.h + 2 * my, r.x : r.x + r.w + 2 * mx].astype(np.float32),
                      (size + 2 * m, size + 2 * m), interpolation=cv2.INTER_AREA)
    got = ds.cut_pair(None, a, r, fix_gain=False)
    np.testing.assert_allclose(got[1], want, atol=1e-3)                          # computed here, not by cut_pair again
    np.testing.assert_array_equal(got[0], got[1])
    idx = band_index(tmp_path / "d", n_sheets=2, with_before=False)
    one = ds.read_index(idx)[0]
    with pytest.raises(ValueError, match="选框时的照片"):
        ds.read_pair(one, size=(bm.W + 2, bm.H), use_before=False)


def test_pair_and_after_models_share_one_table_and_rules_can_have_their_own_box(tmp_path):
    pytest.importorskip("torch")
    import train_cnn

    idx = band_index(tmp_path / "d", n_sheets=30)
    base = ["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--test-days", "1"]
    pair = train_cnn.main(base + ["--out", str(tmp_path / "run")] + FAST)                       # compensated
    after = train_cnn.main(base + ["--out", str(tmp_path / "run")] + FAST + ["--input", "after"])
    small = dict(json.loads((idx.parent / "roi.json").read_text(encoding="utf-8")), x=bm.ROI.x + 20, w=bm.ROI.w - 40)
    (tmp_path / "rule.json").write_text(json.dumps(small), encoding="utf-8")
    text = evaluate.main(base + ["--out", str(tmp_path / "r.txt"), "--direction", "any", "--scores", str(pair),
                                 "--scores", str(after), "--rule-roi", str(tmp_path / "rule.json")]).read_text(encoding="utf-8-sig")
    assert table(text, "cnn_seed0") and table(text, "cnn_after_seed0") and table(text, "规则")
    assert f"图像网络 {[bm.ROI.x, bm.ROI.y, bm.ROI.w, bm.ROI.h]}" in text
    assert f"规则、逻辑回归、保护判断 {[bm.ROI.x + 20, bm.ROI.y, bm.ROI.w - 40, bm.ROI.h]}" in text and "两个框不同" in text
    with pytest.raises(ValueError, match="no-gain"):                                            # the pair model was compensated
        evaluate.main(base + ["--out", str(tmp_path / "r2.txt"), "--direction", "any", "--no-gain", "--scores", str(pair)])


def test_command_line_says_the_reason_without_a_traceback(tmp_path):
    idx = band_index(tmp_path / "d", n_sheets=4)
    lines = idx.read_text(encoding="utf-8").splitlines()
    ai = lines[0].split(",").index("after")
    cells = lines[2].split(",")
    cells[ai] = ""
    idx.write_text("\n".join(lines[:2] + [",".join(cells)] + lines[3:]) + "\n", encoding="utf-8")
    for script, extra in (("evaluate.py", ["--out", str(tmp_path / "r.txt"), "--direction", "any"]),
                          ("train_cnn.py", ["--out", str(tmp_path / "run"), "--no-pretrained"])):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train" / script), "--index", str(idx),
                            "--roi", str(idx.parent / "roi.json")] + extra, capture_output=True)
        err = r.stderr.decode("utf-8", "replace")
        assert r.returncode != 0 and "没有填吸后图" in err and "Traceback" not in err
