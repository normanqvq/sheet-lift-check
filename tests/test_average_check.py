"""average_check.py：几次训练的折模型在留出的小块上取平均。只用合成的小块和随机初始化 / 手工设好参数的网络。"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))

import average_check as ac  # noqa: E402
import regions as rg  # noqa: E402
import train_patches as tp  # noqa: E402

FILM, LIT, BLACK, BLUR, WHITE = range(5)
KINDS = ("blur0.5", "blur1.0", "dim0.8")

# ======== 造网络 ======== #


def _random_net(seed):
    torch.manual_seed(seed)
    net = tp.build_net()
    with torch.no_grad():
        net[-1].weight.mul_(40.0)
    return net.eval()


def _constant_net(scores):
    """每一格输出同样五个分数的网络（前面几层全是 0，最后一层的偏置就是分数）。"""
    net = tp.build_net()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net[-1].bias.copy_(torch.tensor(scores, dtype=torch.float32))
    return net.eval()


def _says(cls):
    """不管输入是什么，都认成 cls 这一类。"""
    scores = [0.0] * 5
    scores[cls] = 5.0
    return _constant_net(scores)


# 概率取平均 -> 1 类；分数取平均、只用第一个 -> 0 类；只用最后一个 -> 2 类（见 test_export_average.py）。
TRICK = ([30.0, 0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0, 0.0], [0.0, 2.5, 2.6, 0.0, 0.0])
# 三个网络各认成 0、1、4 类，取平均以后是 2 类（三个都把 2 类排第二）。
SPLIT = ([3.0, 0.0, 2.5, 0.0, 0.0], [0.0, 3.0, 2.5, 0.0, 0.0], [0.0, 0.0, 2.5, 0.0, 3.0])


def _patches(n=40, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 32, 32), dtype=np.uint8)


# ======== 取平均 ======== #


def test_predict_probs_matches_predict_and_sums_to_one():
    net, patches = _random_net(1), _patches()
    probs = tp.predict_probs(net, patches)
    assert probs.shape == (len(patches), 5)
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-5)
    assert (probs.argmax(axis=1) == tp.predict(net, patches)).all()
    assert tp.predict_probs(net, patches[:0]).shape == (0, 5)


def test_identical_nets_average_to_the_single_net():
    net, patches = _random_net(2), _patches()
    assert (ac.predict_average([net, net, net], patches) == tp.predict(net, patches)).all()
    assert np.allclose(ac.average_probs([net, net], patches), tp.predict_probs(net, patches), atol=1e-6)


def test_average_is_of_probabilities_and_uses_every_net():
    nets = [_constant_net(s) for s in TRICK]
    patches = _patches(10)
    assert (ac.predict_average(nets, patches) == 1).all()
    # 对照：分数取平均、只用第一个都会是 0 类，只用最后一个是 2 类。
    assert (tp.predict(nets[0], patches) == 0).all() and (tp.predict(nets[-1], patches) == 2).all()
    probs = ac.average_probs(nets, patches)
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-5)


def test_the_average_can_be_an_answer_no_single_net_gives():
    nets = [_constant_net(s) for s in SPLIT]
    patches = _patches(10)
    assert [int(tp.predict(n, patches)[0]) for n in nets] == [0, 1, 4]
    assert (ac.predict_average(nets, patches) == 2).all()


def test_average_needs_two_nets():
    with pytest.raises(ValueError):
        ac.average_probs([_random_net(1)], _patches())


def test_average_uses_only_the_centre_cells():
    # 小块四周换成别的灰度，正中 2×2 格（看到的范围是中间 8×8 像素加上一圈）不变时，结果不变。
    nets = [_random_net(3), _random_net(4)]
    patches = _patches(20)
    changed = patches.copy()
    changed[:, :4], changed[:, -4:], changed[:, :, :4], changed[:, :, -4:] = 0, 0, 0, 0
    assert np.allclose(ac.average_probs(nets, patches), ac.average_probs(nets, changed), atol=1e-6)


# ======== 按组留出取平均 ======== #


def _scene(name, seed, classes):
    rng = np.random.default_rng(seed)
    classes = np.asarray(classes, np.int64)
    return (name, rng.integers(0, 256, (len(classes), 32, 32), dtype=np.uint8), classes)


ALL5 = [c for c in range(5) for _ in range(4)]


def _three_scenes():
    return [_scene("a1", 1, ALL5), _scene("a2", 2, ALL5[:12]), _scene("b", 3, ALL5)]


GROUP_OF = {"a1": "grp_A", "a2": "grp_A", "b": "b"}


def test_each_held_group_is_judged_by_the_nets_that_did_not_see_it():
    scenes = _three_scenes()
    # 每个文件夹里：没见过 grp_A 的网络都说 lit，没见过 b 的都说 white。
    runs = [{"grp_A": _says(LIT), "b": _says(WHITE)}, {"grp_A": _says(LIT), "b": _says(WHITE)}]
    got = ac.check_average(scenes, GROUP_OF, ["grp_A", "b"], runs)
    assert [f["group"] for f in got["folds"]] == ["grp_A", "b"]
    assert [f["scenes"] for f in got["folds"]] == [["a1", "a2"], ["b"]]
    a, b = (np.asarray(f["average"]) for f in got["folds"])
    assert a[:, LIT].sum() == len(ALL5) + 12 and a.sum() == a[:, LIT].sum()
    assert b[:, WHITE].sum() == len(ALL5) and b.sum() == b[:, WHITE].sum()
    assert np.asarray(got["total"]).tolist() == (a + b).tolist()


def test_check_average_sums_folds_and_keeps_each_single_net():
    scenes = _three_scenes()
    runs = [{"grp_A": _random_net(1), "b": _random_net(2)}, {"grp_A": _random_net(3), "b": _random_net(4)},
            {"grp_A": _random_net(5), "b": _random_net(6)}]
    got = ac.check_average(scenes, GROUP_OF, ["grp_A", "b"], runs)
    by_name = {s[0]: s for s in scenes}
    want_total = np.zeros((5, 5), np.int64)
    want_single = [np.zeros((5, 5), np.int64) for _ in runs]
    for fold in got["folds"]:
        g = fold["group"]
        nets = [r[g] for r in runs]
        want = sum(tp.confusion_of(by_name[s][2], ac.predict_average(nets, by_name[s][1])) for s in fold["scenes"])
        assert np.asarray(fold["average"]).tolist() == want.tolist()
        want_total += want
        for i, net in enumerate(nets):
            single = sum(tp.confusion_of(by_name[s][2], tp.predict(net, by_name[s][1])) for s in fold["scenes"])
            assert np.asarray(fold["single"][i]).tolist() == single.tolist()
            want_single[i] += single
    assert np.asarray(got["total"]).tolist() == want_total.tolist()
    assert [np.asarray(m).tolist() for m in got["total_single"]] == [m.tolist() for m in want_single]
    assert "total_baseline" not in got and "total_stress" not in got


def test_check_average_with_baseline_and_stress():
    scenes = _three_scenes()
    runs = [{"grp_A": _random_net(1), "b": _random_net(2)}, {"grp_A": _random_net(3), "b": _random_net(4)}]
    old = _random_net(7)
    got = ac.check_average(scenes, GROUP_OF, ["grp_A", "b"], runs, baseline=old, stress=True)
    base = sum(tp.confusion_of(c, tp.predict(old, p)) for _, p, c in scenes)
    assert np.asarray(got["total_baseline"]).tolist() == base.tolist()
    for kind in KINDS:
        want = np.zeros((5, 5), np.int64)
        for fold in got["folds"]:
            nets = [r[fold["group"]] for r in runs]
            for _, p, c in (s for s in scenes if s[0] in fold["scenes"]):
                want += tp.confusion_of(c, ac.predict_average(nets, tp.perturb(p, kind)))
        assert np.asarray(got["total_stress"][kind]).tolist() == want.tolist()


def test_only_the_held_groups_are_checked():
    scenes = _three_scenes()
    runs = [{"b": _says(WHITE)}, {"b": _says(WHITE)}]
    got = ac.check_average(scenes, GROUP_OF, ["b"], runs)
    assert [f["group"] for f in got["folds"]] == ["b"]
    assert np.asarray(got["total"]).sum() == len(ALL5)


# ======== 报告：各行各列的位置 ======== #


def _matrix(film_layer=0, blur_layer=0, white_layer=0, layer_film=0, blur_film=0, lit_ok=90):
    """每类 100 个小块；参数是认错的个数（lit_ok 是照亮的料层认成 lit 的个数）。"""
    m = np.zeros((5, 5), np.int64)
    m[FILM, LIT], m[FILM, FILM] = film_layer, 100 - film_layer
    m[BLUR, BLACK], m[BLUR, FILM], m[BLUR, BLUR] = blur_layer, blur_film, 100 - blur_layer - blur_film
    m[WHITE, BLACK], m[WHITE, WHITE] = white_layer, 100 - white_layer
    m[LIT, LIT], m[LIT, FILM], m[LIT, BLUR] = lit_ok, layer_film, 100 - lit_ok - layer_film
    m[BLACK, BLACK] = 100
    return m


def _fabricated(baseline=True, stress=False):
    avg = _matrix(film_layer=1, blur_layer=2, white_layer=3, layer_film=4, blur_film=6, lit_ok=81)
    singles = [_matrix(film_layer=7, blur_layer=8, white_layer=9, layer_film=11, blur_film=12, lit_ok=82),
               _matrix(film_layer=13, blur_layer=14, white_layer=15, layer_film=16, blur_film=17, lit_ok=83),
               _matrix(film_layer=10, blur_layer=10, white_layer=10, layer_film=10, blur_film=10, lit_ok=60)]
    fold = {"group": "grp_A", "scenes": ["a1", "a2"], "average": avg.tolist(), "single": [m.tolist() for m in singles]}
    result = {"folds": [fold], "total": avg.tolist(), "total_single": [m.tolist() for m in singles]}
    if baseline:
        old = _matrix(film_layer=0, blur_layer=5, white_layer=0, layer_film=18, blur_film=19, lit_ok=84)
        fold["baseline"] = old.tolist()
        result["total_baseline"] = old.tolist()
    if stress:
        fold["stress"] = {k: avg.tolist() for k in KINDS}
        result["total_stress"] = {k: avg.tolist() for k in KINDS}
    return result


def _row(text, name):
    rows = [line.split() for line in text.splitlines() if line.split() and line.split()[0] == name]
    assert len(rows) == 1, (name, rows)
    return rows[0][1:]


def test_report_table_rows_and_columns():
    text = ac.report_text(_fabricated(), ["头一行"])
    header = _row(text, "项目")
    assert header[:4] == ["取平均", "单个模型最小", "单个模型最大", "旧模型"]
    # 取平均 | 单个最小 | 单个最大 | 旧模型
    assert _row(text, "膜被认成料层或黑")[:4] == ["1.0%", "7.0%", "13.0%", "0.0%"]
    assert _row(text, "虚的被认成料层或黑")[:4] == ["2.0%", "8.0%", "14.0%", "5.0%"]
    assert _row(text, "白被认成料层或黑")[:4] == ["3.0%", "9.0%", "15.0%", "0.0%"]
    assert _row(text, "料层或黑被认成膜")[:4] == ["2.0%", "5.0%", "8.0%", "9.0%"]
    assert _row(text, "虚的被认成膜")[:4] == ["6.0%", "10.0%", "17.0%", "19.0%"]
    assert _row(text, "照亮的料层认出率")[:4] == ["81.0%", "60.0%", "83.0%", "84.0%"]
    assert "头一行" in text


def test_report_says_the_holdout_cannot_be_checked_in_the_first_paragraph():
    text = ac.report_text(_fabricated(), [])
    first = text.split("\n\n")[0]
    assert "没见过" in first and "分组文件" in first and "保证" in first


def test_report_gives_gates_and_comparison_verdicts_with_reasons():
    text = ac.report_text(_fabricated(), [])
    # 合计：取平均的结果过了 gates()（各项都在线内），和旧模型比没过（膜 1.0% 比旧模型 0.0% 差得不到 1 个百分点，
    # 白 3.0% 比旧模型 0.0% 差 1 个百分点以上；照亮的料层认出率 81% 低于旧模型 84%）。
    assert "通过的条件（取平均）：都满足" in text
    line = next(l for l in text.splitlines() if l.strip().startswith("和旧模型比（取平均）"))
    assert "没有过" in line and "白被认成料层或黑" in line and "照亮的料层认出率" in line
    assert "膜被认成料层或黑" not in line


def test_report_gives_the_reasons_when_the_gates_fail():
    result = _fabricated(baseline=False)
    bad = _matrix(film_layer=6, blur_layer=2, white_layer=3, layer_film=4, blur_film=6, lit_ok=81)
    result["total"] = bad.tolist()
    text = ac.report_text(result, [])
    line = next(l for l in text.splitlines() if l.strip().startswith("通过的条件（取平均）"))
    assert "没有全部满足" in line and "膜被认成料层或黑 6.0%" in line


def test_report_has_one_line_per_fold_and_says_folds_are_only_listed():
    result = _fabricated()
    second = dict(result["folds"][0], group="b", scenes=["b"])
    second["average"] = _matrix(film_layer=2, blur_layer=4, white_layer=1).tolist()
    second["baseline"] = _matrix().tolist()
    result["folds"].append(second)
    text = ac.report_text(result, [])
    assert "每一折只列出来，通过条件按合计" in text
    lines = [l for l in text.splitlines() if l.strip().startswith("留出 ")]
    assert len(lines) == 2
    assert "grp_A（画面 a1、a2）" in lines[0] and "白被认成料层或黑 3.0%" in lines[0] and "没有过" in lines[0]
    assert lines[1].strip().startswith("留出 b：") and "虚的被认成料层或黑 4.0%" in lines[1]
    assert "没有过" in lines[1]  # 虚的 4.0% 比旧模型 0.0% 差 1 个百分点以上


def test_report_without_baseline_or_stress_has_neither():
    text = ac.report_text(_fabricated(baseline=False), [])
    assert "旧模型" not in _row(text, "项目")
    assert len(_row(text, "膜被认成料层或黑")) == len(_row(text, "项目"))
    assert "和旧模型比（取平均）" not in text and "【小变动】" not in text


def test_report_with_stress_has_one_line_per_kind():
    text = ac.report_text(_fabricated(stress=True), [])
    part = text.split("【小变动】")[1]
    for kind in KINDS:
        assert sum(1 for l in part.splitlines() if l.strip().startswith(kind)) == 1
    assert "只报" in part


# ======== 命令行 ======== #


def _write_scene(notes, pictures, name, seed):
    """一张 96×400 的图，五条竖带（每条 80 个像素宽）各是一类；标注是五个矩形。"""
    rng = np.random.default_rng(seed)
    img = np.zeros((96, 400), np.uint8)
    regions = []
    for c, (label, grey) in enumerate(zip(rg.CLASSES, (130, 70, 8, 100, 245))):
        img[:, 80 * c : 80 * c + 80] = np.clip(grey + rng.normal(0, 6, (96, 80)), 0, 255).astype(np.uint8)
        x0, x1 = 80 * c + 2, 80 * c + 77
        regions.append({"label": label, "polygon": [[x0, 2], [x1, 2], [x1, 93], [x0, 93]]})
    cv2.imencode(".png", img)[1].tofile(str(pictures / f"{name}.png"))
    data = {"image": f"{name}.png", "by": "first", "regions": regions}
    (notes / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture()
def world(tmp_path):
    """三个画面（s1、s2 一组 dark_a，s3 自己一组），两次训练的输出文件夹，各有两个折模型。"""
    notes, pictures = tmp_path / "标注", tmp_path / "图片"
    notes.mkdir(), pictures.mkdir()
    for k, name in enumerate(("s1", "s2", "s3")):
        _write_scene(notes, pictures, name, k)
    groups = tmp_path / "分组.csv"
    groups.write_text("scene,group\ns1,dark_a\ns2,dark_a\n", encoding="utf-8-sig")
    runs = []
    for r in range(2):
        run = tmp_path / f"种子{r}"
        run.mkdir()
        torch.save(_random_net(10 + r).state_dict(), run / "fold_dark_a.pt")
        torch.save(_random_net(20 + r).state_dict(), run / "fold_s3.pt")
        runs.append(run)
    return {"notes": notes, "pictures": pictures, "groups": groups, "runs": runs, "root": tmp_path}


def _run(world, *extra, runs=None, out=None):
    runs = world["runs"] if runs is None else runs
    out = world["root"] / "报告.txt" if out is None else out
    argv = [str(world["notes"]), str(world["pictures"]), "--groups", str(world["groups"]),
            "--runs", *map(str, runs), "--out", str(out), "--per-class", "20", *map(str, extra)]
    return ac.main(argv)


def _report(world):
    raw = (world["root"] / "报告.txt").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    return raw.decode("utf-8-sig")


def test_cli_writes_the_report(world, capsys):
    assert _run(world) == 0
    out = capsys.readouterr().out
    assert "报告.txt" in out
    assert "通过的条件" in out and "旧模型" in out
    text = _report(world)
    for run in world["runs"]:
        assert str(run) in text
    assert "dark_a（画面 s1、s2）" in text and "留出 s3" in text
    assert "每一折只列出来，通过条件按合计" in text
    assert "旧模型" not in _row(text, "项目") and "【小变动】" not in text


def test_cli_numbers_are_the_average_of_the_fold_models(world):
    assert _run(world) == 0
    scenes = tp.load_scenes(world["notes"], world["pictures"], 20, 0)
    group_of = {"s1": "dark_a", "s2": "dark_a", "s3": "s3"}
    runs = [{g: tp.load_net(r / f"fold_{g}.pt") for g in ("dark_a", "s3")} for r in world["runs"]]
    want = ac.check_average(scenes, group_of, ["dark_a", "s3"], runs)
    g = tp.gates(want["total"])
    assert _row(_report(world), "膜被认成料层或黑")[0] == tp._percent(g["film_as_layer"])


def test_cli_sample_seed_and_per_class_are_used(world, monkeypatch):
    seen = []
    real = tp.load_scenes

    def spy(notes, pictures, per_class, seed):
        seen.append((per_class, seed))
        return real(notes, pictures, per_class, seed)

    monkeypatch.setattr(tp, "load_scenes", spy)
    assert _run(world, "--sample-seed", "3") == 0
    assert seen == [(20, 3)]


def test_cli_baseline_and_stress(world):
    old = world["root"] / "old.pt"
    torch.save(_random_net(99).state_dict(), old)
    assert _run(world, "--baseline", old, "--stress") == 0
    text = _report(world)
    assert "旧模型" in _row(text, "项目")
    assert "和旧模型比（取平均）" in text and str(old) in text
    part = text.split("【小变动】")[1]
    for kind in KINDS:
        assert kind in part


def test_cli_holdout_only_needs_only_those_fold_models(world):
    for run in world["runs"]:
        (run / "fold_s3.pt").unlink()
    assert _run(world, "--holdout-only", "dark") == 0
    text = _report(world)
    assert "dark_a（画面 s1、s2）" in text and "留出 s3" not in text
    assert "dark" in text


def _error(world, capsys, *extra, word=None, **kw):
    assert _run(world, *extra, **kw) == 2
    err = capsys.readouterr().err
    assert "出错" in err
    if word is not None:
        assert word in err, err
    assert not (world["root"] / "报告.txt").exists()
    return err


def test_cli_missing_fold_models_are_listed(world, capsys):
    (world["runs"][1] / "fold_s3.pt").unlink()
    (world["runs"][0] / "fold_dark_a.pt").unlink()
    err = _error(world, capsys, word="fold_s3.pt")
    assert "fold_dark_a.pt" in err and str(world["runs"][1]) in err and str(world["runs"][0]) in err


def test_cli_needs_two_run_folders(world, capsys):
    _error(world, capsys, runs=world["runs"][:1], word="--runs")


def test_cli_rejects_the_same_run_folder_twice(world, capsys):
    run = world["runs"][0]
    _error(world, capsys, runs=[run, run], word="--runs")
    _error(world, capsys, runs=[run, run.parent / "x" / ".." / run.name], word="--runs")


def test_cli_rejects_a_run_folder_that_does_not_exist(world, capsys):
    _error(world, capsys, runs=[world["runs"][0], world["root"] / "nosuch"], word="nosuch")


@pytest.mark.parametrize("problem", ["garbage", "other_net"])
def test_cli_rejects_an_unreadable_fold_model(world, capsys, problem):
    path = world["runs"][1] / "fold_s3.pt"
    if problem == "garbage":
        path.write_bytes(b"not a model")
    else:
        torch.save(torch.nn.Linear(3, 2).state_dict(), path)
    _error(world, capsys, word="fold_s3.pt")


def test_cli_rejects_an_unreadable_baseline(world, capsys):
    bad = world["root"] / "old.pt"
    bad.write_bytes(b"junk")
    _error(world, capsys, "--baseline", bad, word="old.pt")


@pytest.mark.parametrize("option", ["--groups", "--holdout-only", "--baseline"])
def test_cli_rejects_an_empty_option_value(world, capsys, option):
    if option == "--groups":
        argv = [str(world["notes"]), str(world["pictures"]), "--groups", " ", "--runs", *map(str, world["runs"]),
                "--out", str(world["root"] / "报告.txt")]
        assert ac.main(argv) == 2
        assert option in capsys.readouterr().err
        return
    _error(world, capsys, option, "", word=option)


def test_cli_holdout_only_matching_no_group(world, capsys):
    _error(world, capsys, "--holdout-only", "nothing", word="nothing")


def test_cli_bad_groups_file(world, capsys):
    world["groups"].write_text("scene,group\ns1,dark_a\ns9,dark_a\n", encoding="utf-8")
    _error(world, capsys, word="s9")


# ======== --out 不能写到输入上 ======== #


def _snapshot(root):
    return {p: p.read_bytes() for p in sorted(Path(root).rglob("*")) if p.is_file()}


@pytest.mark.parametrize("where", ["groups", "groups_other_spelling", "groups_hardlink", "baseline", "run_report",
                                   "run_fold", "run_subfolder", "notes", "pictures_file", "pictures_new"])
def test_cli_out_must_not_be_an_input(world, capsys, where):
    import os

    old = world["root"] / "old.pt"
    torch.save(_random_net(99).state_dict(), old)
    # 硬链接：路径不同、是同一个文件（解析路径比不出来，要按 samefile 比）。
    link = world["root"] / "分组的硬链接.csv"
    os.link(world["groups"], link)
    run = world["runs"][1]
    (run / "report.txt").write_text("单次训练的报告", encoding="utf-8")
    out = {
        "groups": world["groups"],
        "groups_other_spelling": world["notes"] / ".." / world["groups"].name,
        "groups_hardlink": link,
        "baseline": old,
        "run_report": run / "report.txt",
        "run_fold": run / "fold_s3.pt",
        "run_subfolder": run / "新" / "avg.txt",
        "notes": world["notes"] / "s1.json",
        "pictures_file": world["pictures"] / "s1.png",
        "pictures_new": world["pictures"] / "avg.txt",
    }[where]
    before = _snapshot(world["root"])
    assert _run(world, "--baseline", old, out=out) == 2
    err = capsys.readouterr().err
    assert "出错" in err and "--out" in err
    assert _snapshot(world["root"]) == before
    assert not (run / "新").exists()


def test_cli_out_that_is_a_folder(world, capsys):
    folder = world["root"] / "报告文件夹"
    folder.mkdir()
    before = _snapshot(world["root"])
    assert _run(world, out=folder) == 2
    err = capsys.readouterr().err
    assert "出错" in err and "--out" in err and "文件夹" in err
    assert _snapshot(world["root"]) == before


def test_cli_out_next_to_the_inputs_is_fine(world):
    out = world["root"] / "结果" / "avg.txt"
    assert _run(world, out=out) == 0
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")


# ======== 内容相同的折模型 ======== #


def test_cli_rejects_a_copied_run_folder(world, capsys):
    import shutil

    copy = world["root"] / "种子0的副本"
    shutil.copytree(world["runs"][0], copy)
    err = _error(world, capsys, runs=[world["runs"][0], world["runs"][1], copy], word="种子0的副本")
    assert str(world["runs"][0] / "fold_dark_a.pt") in err and str(copy / "fold_dark_a.pt") in err


def test_cli_rejects_the_same_seed_run_twice(world, capsys):
    # 同一个种子跑两次：两个文件夹里同一组的折模型一模一样（只有一组这样也算）。
    first, second = world["runs"]
    (second / "fold_s3.pt").write_bytes((first / "fold_s3.pt").read_bytes())
    err = _error(world, capsys, word="内容相同")
    assert str(first / "fold_s3.pt") in err and str(second / "fold_s3.pt") in err


def test_cli_rejects_two_groups_with_the_same_fold_model(world, capsys):
    run = world["runs"][1]
    (run / "fold_s3.pt").write_bytes((run / "fold_dark_a.pt").read_bytes())
    err = _error(world, capsys, word="内容相同")
    assert str(run / "fold_s3.pt") in err and str(run / "fold_dark_a.pt") in err


def test_cli_rejects_group_names_that_differ_only_in_letter_case(world, capsys):
    # 大小写不分的文件系统（Windows、macOS）上 fold_dark_a.pt 和 fold_Dark_a.pt 是同一个文件：
    # 留出 Dark_a 的那一折会用到见过 Dark_a 的网络。大小写分的文件系统上这里写成同样的内容来模拟。
    world["groups"].write_text("scene,group\ns1,dark_a\ns2,dark_a\ns3,Dark_a\n", encoding="utf-8-sig")
    for run in world["runs"]:
        data = (run / "fold_dark_a.pt").read_bytes()
        (run / "fold_s3.pt").unlink()
        (run / "fold_Dark_a.pt").write_bytes(data)
    _error(world, capsys, word="内容相同")


# ======== --runs 写了几次 ======== #


def test_cli_repeated_runs_options_use_every_folder(world):
    third = world["root"] / "种子2"
    third.mkdir()
    torch.save(_random_net(12).state_dict(), third / "fold_dark_a.pt")
    torch.save(_random_net(22).state_dict(), third / "fold_s3.pt")
    first, second = world["runs"]
    argv = [str(world["notes"]), str(world["pictures"]), "--groups", str(world["groups"]),
            "--runs", str(first), "--out", str(world["root"] / "报告.txt"), "--runs", str(second), str(third),
            "--per-class", "20"]
    assert ac.main(argv) == 0
    text = _report(world)
    assert "用了 3 个训练输出文件夹" in text
    for k, run in enumerate((first, second, third), start=1):
        assert f"  {k}. {run}" in text


def test_cli_repeated_runs_still_rejects_the_same_folder_twice(world, capsys):
    first, second = world["runs"]
    argv = [str(world["notes"]), str(world["pictures"]), "--groups", str(world["groups"]),
            "--runs", str(first), str(second), "--runs", str(first), "--out", str(world["root"] / "报告.txt")]
    assert ac.main(argv) == 2
    assert "--runs" in capsys.readouterr().err
    assert not (world["root"] / "报告.txt").exists()


# ======== 说明文字 ======== #


def test_report_says_single_columns_differ_from_each_runs_own_report():
    text = ac.report_text(_fabricated(), [])
    head = text.split("【合计】")[0]
    assert "report.txt" in head and "--sample-seed" in head and "--seed" in head


# ======== 补上的测试：每一组用对了网络、小变动真的变了、各行的数 ======== #


def _says_by(cls, strength):
    """不管输入是什么都认成 cls；strength 不同，文件内容就不同（同样内容的折模型会被拒绝）。"""
    scores = [0.0] * 5
    scores[cls] = strength
    return _constant_net(scores)


def _bright_net(threshold):
    """看亮度的网络：正中附近的平均灰度（0 到 1）高于 threshold 认成 film，低于认成 lit。

    每一层只用第 0 个通道，3×3 的权重都是 1/9（取平均）；最后一层 film 的分数是平均灰度，lit 的分数是 threshold。
    合成画面里膜那一条的灰度是 130（约 0.51），亮度 ×0.8 以后约 0.41：threshold 取 0.45 左右时 dim0.8 会把膜认成 lit。
    """
    net = tp.build_net()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net[0].weight[0, 0] = 1.0 / 9
        net[2].weight[0, 0] = 1.0 / 9
        net[4].weight[0, 0] = 1.0 / 9
        net[6].weight[FILM, 0] = 1.0 / 9
        net[6].bias[LIT] = threshold
    return net.eval()


def _set_folds(world, nets_by_group):
    """nets_by_group：{组: [每个文件夹一个网络]}，写成各个文件夹里的 fold_<组>.pt。"""
    for g, nets in nets_by_group.items():
        for run, net in zip(world["runs"], nets):
            torch.save(net.state_dict(), run / f"fold_{g}.pt")


def _fold_lines(text):
    return [l.strip() for l in text.splitlines() if l.strip().startswith("留出 ") and "：" in l]


def test_cli_each_group_is_judged_by_its_own_fold_models(world):
    # 没见过 dark_a 的网络都说 lit，没见过 s3 的都说 film：每一折的数不同，换错了组就看得出来。
    _set_folds(world, {"dark_a": [_says_by(LIT, 5.0), _says_by(LIT, 5.1)],
                       "s3": [_says_by(FILM, 5.2), _says_by(FILM, 5.3)]})
    assert _run(world) == 0
    text = _report(world)
    lines = _fold_lines(text)
    assert lines == ["留出 dark_a（画面 s1、s2）：朝 OK 错最高的一项是 膜被认成料层或黑 100.0%",
                     "留出 s3：朝 OK 错最高的一项是 膜被认成料层或黑 0.0%"]
    # 合计：膜的小块里来自 s1、s2 的那部分被认成料层。
    scenes = {name: classes for name, _, classes in tp.load_scenes(world["notes"], world["pictures"], 20, 0)}
    film = {name: int((c == FILM).sum()) for name, c in scenes.items()}
    share = (film["s1"] + film["s2"]) / sum(film.values())
    assert _row(text, "膜被认成料层或黑")[0] == tp._percent(share)


def test_cli_stress_lines_use_the_perturbed_patches(world):
    _set_folds(world, {"dark_a": [_bright_net(0.45), _bright_net(0.452)],
                       "s3": [_bright_net(0.454), _bright_net(0.456)]})
    assert _run(world, "--stress") == 0
    text = _report(world)
    scenes = tp.load_scenes(world["notes"], world["pictures"], 20, 0)
    group_of = {"s1": "dark_a", "s2": "dark_a", "s3": "s3"}
    nets = {g: [tp.load_net(r / f"fold_{g}.pt") for r in world["runs"]] for g in ("dark_a", "s3")}

    def confusion(kind):
        m = np.zeros((5, 5), np.int64)
        for name, p, c in scenes:
            q = p if kind is None else tp.perturb(p, kind)
            probs = np.mean([tp.predict_probs(n, q) for n in nets[group_of[name]]], axis=0)
            m += tp.confusion_of(c, probs.argmax(axis=1))
        return m

    plain = tp._short_line(confusion(None))
    dim = tp._short_line(confusion("dim0.8"))
    # 先确认这几个网络在 dim0.8 下真的认得不一样。
    assert dim != plain
    part = text.split("【小变动】")[1]
    assert f"dim0.8（{tp.STRESS_NAMES['dim0.8']}）：{dim}" in part
    for kind in ("blur0.5", "blur1.0"):
        assert f"{kind}（{tp.STRESS_NAMES[kind]}）：{tp._short_line(confusion(kind))}" in part


def test_report_fold_line_gives_the_worst_towards_ok_of_the_average():
    # 取平均：膜 1%、虚的 2%、白 3% -> 最高的是白 3.0%；最低的是膜 1.0%；第一个单个模型是白 9.0%。
    # 只看“；”前面那一段：后面和旧模型比的原因里也有“白被认成料层或黑 3.0%”。
    text = ac.report_text(_fabricated(), [])
    line = _fold_lines(text)[0]
    assert line.split("；")[0] == "留出 grp_A（画面 a1、a2）：朝 OK 错最高的一项是 白被认成料层或黑 3.0%"


def test_report_counts_the_single_models_that_pass():
    result = _fabricated(baseline=False)
    singles = [_matrix(film_layer=7), _matrix(), _matrix(blur_film=11)]
    result["total_single"] = [m.tolist() for m in singles]
    assert [tp.gates(m)["passed"] for m in singles] == [False, True, False]
    text = ac.report_text(result, [])
    assert "单个模型过了条件的：1 / 3 个" in text


@pytest.mark.parametrize("average_says, old_says, gates_line, compare_line", [
    (BLACK, WHITE, "取平均的结果：通过的条件没有全部满足，见报告", "和旧模型比：没有过，见报告"),
    (WHITE, BLACK, "取平均的结果：通过的条件都满足", "和旧模型比：过了"),
])
def test_cli_prints_both_verdicts(world, capsys, average_says, old_says, gates_line, compare_line):
    # 认成 black：膜被认成料层或黑 100%，没过；认成 white：五项都是 0，过了。
    # 两种情况下新旧对调以后和旧模型比的结论正好相反。
    _set_folds(world, {"dark_a": [_says_by(average_says, 5.0), _says_by(average_says, 5.1)],
                       "s3": [_says_by(average_says, 5.2), _says_by(average_says, 5.3)]})
    old = world["root"] / "old.pt"
    torch.save(_says_by(old_says, 5.4).state_dict(), old)
    assert _run(world, "--baseline", old) == 0
    printed = capsys.readouterr().out.splitlines()
    assert gates_line in printed and compare_line in printed


def test_cli_holdout_only_is_a_prefix_not_a_substring(world, capsys):
    # dark_a 里有 a 但不以 a 开头。
    _error(world, capsys, "--holdout-only", "a", word="'a'")
    assert _run(world, "--holdout-only", "s") == 0
    lines = _fold_lines(_report(world))
    assert len(lines) == 1 and lines[0].startswith("留出 s3：")
