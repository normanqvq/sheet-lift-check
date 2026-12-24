"""白纸的小网络（scripts/train/paper_patches.py）：画面表、类别图、取小块、单方向模糊、训练时的变动、整组留出、锁着的组、命令行。只用合成画面。"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))

import paper_patches as pp  # noqa: E402

FILM, LAYER, PAPER, DARK, OTHER = range(5)


def _scene(seed, size=240):
    """一块合成的“角附近”：左边白纸（亮、平）、中间一条暗带（料层：深灰加细纹 / 别的暗东西：深灰、平）、右边膜（中灰、粗颗粒）。"""
    rng = np.random.default_rng(seed)
    img = np.empty((size, size), np.float32)
    lab = np.full((size, size), pp.IGNORE, np.uint8)
    img[:, :80] = 235 + rng.normal(0, 2, (size, 80))
    lab[:, :74] = PAPER
    band = seed % 2 == 0
    if band:  # 料层：深灰，细纹
        img[:, 80:150] = 70 + 30 * np.sin(np.arange(70)[None, :] * 0.8) * np.sin(np.arange(size)[:, None] * 0.6) + rng.normal(0, 3, (size, 70))
        lab[:, 86:144] = LAYER
    else:     # 影子：深灰，平
        img[:, 80:150] = 70 + rng.normal(0, 1, (size, 70))
        lab[:, 86:144] = DARK
    img[:, 150:] = cv2.GaussianBlur(rng.normal(150, 20, (size, size - 150)).astype(np.float32), (0, 0), 2)
    lab[:, 156:] = FILM
    return np.clip(img, 0, 255).astype(np.uint8), lab


def _write(folder, rows):
    """rows: [(scene, group, backing, source, seed)]。"""
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["scene,group,backing,source"]
    for scene, group, backing, source, seed in rows:
        img, lab = _scene(seed)
        cv2.imwrite(str(folder / f"{scene}.png"), img)
        cv2.imwrite(str(folder / f"{scene}.labels.png"), lab)
        lines.append(f"{scene},{group},{backing},{source}")
    (folder / "scenes.csv").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return folder


ROWS = [("a1", "ga", "paper", "real", 0), ("a2", "ga", "paper", "sub", 1), ("b1", "gb", "paper", "real", 2),
        ("b2", "gb", "dark", "sub", 3), ("c1", "gc", "paper", "real", 4), ("c2", "gc", "paper", "sub", 5),
        ("k1", "lock", "paper", "real", 6), ("k2", "lock", "paper", "sub", 7)]


# ======== 画面表、类别图 ======== #


def test_read_table_and_scene(tmp_path):
    folder = _write(tmp_path / "s", ROWS)
    table = pp.read_table(folder)
    assert table["b2"] == {"group": "gb", "backing": "dark", "source": "sub"}
    img, lab = pp.read_scene(folder, "a1")
    assert img.shape == lab.shape == (240, 240)


@pytest.mark.parametrize("text, what", [
    ("scene,group,backing\na,g,paper\n", "第一行"),
    ("scene,group,backing,source\na,g,paper,real\na,g,paper,real\n", "写了两次"),
    ("scene,group,backing,source\na,,paper,real\n", "不能空着"),
    ("scene,group,backing,source\na,g,white,real\n", "backing"),
    ("scene,group,backing,source\na,g,paper,fake\n", "source"),
    ("scene,group,backing,source\na,g/h,paper,real\n", "文件名"),
])
def test_read_table_rejects(tmp_path, text, what):
    (tmp_path / "scenes.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=what):
        pp.read_table(tmp_path)


def test_read_scene_rejects_bad_labels(tmp_path):
    folder = _write(tmp_path / "s", ROWS[:1])
    lab = cv2.imread(str(folder / "a1.labels.png"), cv2.IMREAD_UNCHANGED)
    lab[0, 0] = 7
    cv2.imwrite(str(folder / "a1.labels.png"), lab)
    with pytest.raises(ValueError, match="不认识的类别号"):
        pp.read_scene(folder, "a1")
    cv2.imwrite(str(folder / "a1.labels.png"), lab[:100])
    with pytest.raises(ValueError, match="尺寸不一样"):
        pp.read_scene(folder, "a1")
    with pytest.raises(ValueError, match="不存在"):
        pp.read_scene(folder, "nope")


# ======== 取小块 ======== #


def test_sample_patches_purity_and_bounds():
    img, lab = _scene(0)
    patches, classes = pp.sample_patches(img, lab, per_class=50, seed=1)
    assert patches.shape[1:] == (pp.SOURCE, pp.SOURCE) and patches.dtype == np.uint8
    # 每一类都取到了；数不超过 per_class
    for c in (FILM, LAYER, PAPER):
        assert 0 < (classes == c).sum() <= 50
    assert not (classes == DARK).any() and not (classes == OTHER).any()


def test_sample_patches_centre_purity():
    """中心 PURE×PURE 里不够纯的地方不取：一条只有 10 个像素宽的类别带一个都取不到。"""
    img = np.full((200, 200), 100, np.uint8)
    lab = np.full((200, 200), pp.IGNORE, np.uint8)
    lab[:, 95:105] = LAYER
    patches, classes = pp.sample_patches(img, lab, per_class=50)
    assert len(classes) == 0
    lab[:, 80:120] = LAYER
    patches, classes = pp.sample_patches(img, lab, per_class=50)
    assert len(classes) > 0


def test_sample_patches_same_seed_same_result():
    img, lab = _scene(2)
    a = pp.sample_patches(img, lab, 30, seed=3)
    b = pp.sample_patches(img, lab, 30, seed=3)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


# ======== 单方向模糊、训练时的变动 ======== #


def test_motion_blur_is_directional_and_keeps_mean():
    x = torch.zeros(2, 41, 41)
    x[:, 20, 20] = 900.0
    out = pp.motion_blur(x, torch.tensor([9.0, 9.0]), torch.tensor([0.0, math.pi / 2]))
    # 横着拖：亮的只在第 20 行，宽 9 个像素；竖着拖：只在第 20 列
    assert out[0, 20].gt(1).sum() == 9 and out[0, :, 20].gt(1).sum() == 1
    assert out[1, :, 20].gt(1).sum() == 9 and out[1, 20].gt(1).sum() == 1
    assert torch.allclose(out.sum(dim=(1, 2)), torch.tensor([900.0, 900.0]), atol=1e-3)


def test_motion_blur_length_one_is_identity():
    x = torch.rand(3, 30, 30) * 255
    out = pp.motion_blur(x, torch.tensor([0.0, 1.0, 0.5]), torch.tensor([0.3, 1.0, 2.0]))
    assert torch.allclose(out, x, atol=1e-4)


def test_motion_blur_flat_stays_flat():
    """边上按最近的像素补：一片均匀的灰拖完还是那个灰。"""
    x = torch.full((1, 30, 30), 123.0)
    out = pp.motion_blur(x, torch.tensor([7.0]), torch.tensor([0.7]))
    assert torch.allclose(out, x, atol=1e-3)


def test_augment_shape_range_and_seed():
    img, lab = _scene(0)
    patches, _ = pp.sample_patches(img, lab, 10, seed=0)
    x = torch.from_numpy(patches.astype(np.float32))
    a = pp.augment(x, torch.Generator().manual_seed(5))
    b = pp.augment(x, torch.Generator().manual_seed(5))
    assert a.shape == (len(x), pp.PATCH, pp.PATCH)
    assert torch.equal(a, b)
    assert float(a.min()) >= 0 and float(a.max()) <= 255


def test_augment_can_saturate_paper():
    """亮度乘到 1.8 时白纸拍满（截在 255）：一批白纸里有拍满的。"""
    x = torch.full((200, pp.SOURCE, pp.SOURCE), 235.0)
    out = pp.augment(x, torch.Generator().manual_seed(0))
    assert (out.mean(dim=(1, 2)) > 250).any() and (out.mean(dim=(1, 2)) < 200).any()


# ======== 训练、留出、锁着的组 ======== #


def test_train_rejects_bad_input():
    with pytest.raises(ValueError):
        pp.train(np.zeros((0, pp.SOURCE, pp.SOURCE), np.uint8), np.zeros(0, np.int64))
    with pytest.raises(ValueError):
        pp.train(np.zeros((2, 64, 64), np.uint8), np.zeros(2, np.int64))
    with pytest.raises(ValueError, match="epochs"):
        pp.train(np.zeros((2, pp.SOURCE, pp.SOURCE), np.uint8), np.zeros(2, np.int64), epochs=0)


def test_fold_groups():
    table = {"a": dict(group="g1"), "b": dict(group="g2"), "c": dict(group="L")}
    assert pp.fold_groups(table, "L") == ["g1", "g2"]
    with pytest.raises(ValueError, match="没有"):
        pp.fold_groups(table, "X")
    with pytest.raises(ValueError, match="至少要两个"):
        pp.fold_groups({"a": dict(group="g1"), "c": dict(group="L")}, "L")
    with pytest.raises(ValueError, match="大小写"):
        pp.fold_groups({"a": dict(group="G"), "b": dict(group="g")}, None)


def test_held_out_never_trains_on_locked_or_held_group(tmp_path, monkeypatch):
    folder = _write(tmp_path / "s", ROWS)
    table = pp.read_table(folder)
    scenes = pp.load_scenes(folder, table, 20, 10, 0)
    seen = []
    real_train = pp.train

    def spy(patches, classes, **kw):
        seen.append(len(patches))
        return real_train(patches, classes, **kw)

    monkeypatch.setattr(pp, "train", spy)
    res = pp.held_out(scenes, table, "lock", epochs=1, seed=0, device="cpu")
    assert sorted(res["nets"]) == ["ga", "gb", "gc"]
    for g, names in res["trained_on"].items():
        assert not any(table[n]["group"] == "lock" for n in names)
        if g != "final":
            assert not any(table[n]["group"] == g for n in names)
    assert sorted(res["trained_on"]["final"]) == sorted(n for n, v in table.items() if v["group"] != "lock")
    # 每一折训练的小块数 = 不锁、不留出的那几组的小块数
    size = {n: len(c) for n, _, c in scenes}
    for g, n in zip(["ga", "gb", "gc"], seen):
        assert n == sum(size[s] for s in res["trained_on"][g])
    total_real = sum(int(m.sum()) for (src, _), m in res["confusion"].items() if src == "real")
    assert total_real == size["a1"] + size["b1"] + size["c1"]
    assert ("sub", "dark") in res["confusion"]


def test_learns_film_and_paper_on_easy_scenes(monkeypatch):
    """不做训练时的变动（只取正中），亮的白纸、中灰的膜、暗带几百步就认得出来：只说明训练这条路（损失、权重、取中间格）是通的，
    不是准确率。带着亮度变动时白纸和膜只能靠纹理分，要几千步，这里不测。"""
    monkeypatch.setattr(pp, "BATCH", 32)
    monkeypatch.setattr(pp, "augment", lambda x, gen: x[:, 8:8 + pp.PATCH, 8:8 + pp.PATCH])
    pairs = [_scene(s) for s in range(6)]
    xs, ys = zip(*(pp.sample_patches(i, l, 60, seed=k) for k, (i, l) in enumerate(pairs)))
    net = pp.train(np.concatenate(xs), np.concatenate(ys), epochs=12, seed=0)
    for s in (10, 11):
        img, lab = _scene(s)
        p, c = pp.sample_patches(img, lab, 40, seed=9)
        got = pp.predict([net], pp.th.centre_crop(p, pp.PATCH))
        assert (got[c == PAPER] == PAPER).mean() > 0.8 and (got[c == FILM] == FILM).mean() > 0.8
        assert np.isin(got[(c == LAYER) | (c == DARK)], [LAYER, DARK]).mean() > 0.8


def test_prob_map_shape_and_average():
    torch.manual_seed(0)
    a, b = pp.build_net().eval(), pp.build_net().eval()
    grey = np.random.default_rng(0).integers(0, 255, (64, 96)).astype(np.uint8)
    m = pp.prob_map([a, b], grey)
    assert m.shape == (pp.N_CLASSES, 16, 24)
    assert np.allclose(m.sum(axis=0), 1.0, atol=1e-5)
    assert np.allclose(m, (pp.prob_map([a], grey) + pp.prob_map([b], grey)) / 2, atol=1e-6)


def test_confusion_lines_lists_towards_ok():
    m = np.zeros((5, 5), np.int64)
    m[DARK, LAYER], m[DARK, DARK], m[LAYER, LAYER], m[LAYER, DARK] = 3, 7, 9, 1
    text = "\n".join(pp.confusion_lines(m))
    assert "dark→layer 3/10" in text and "layer 认成 dark：1/10" in text


# ======== 命令行 ======== #


def test_cli_train_and_locked(tmp_path):
    folder = _write(tmp_path / "s", ROWS)
    out = tmp_path / "run"
    assert pp.main(["train", str(folder), "--out", str(out), "--locked", "lock", "--per-class", "15", "--sub-per-class", "8",
                    "--epochs", "1"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["final.pt", "fold_ga.pt", "fold_gb.pt", "fold_gc.pt", "report.txt", "run.json"]
    report = (out / "report.txt").read_text(encoding="utf-8-sig")
    assert "锁着的组 lock" in report and "lock / " not in report
    assert "真实照片，backing=paper" in report and "拼的（替身，不是真数），backing=dark" in report
    # 输出文件夹已经有东西：拒绝
    assert pp.main(["train", str(folder), "--out", str(out), "--epochs", "1"]) == 2
    rep = tmp_path / "locked.txt"
    assert pp.main(["locked", str(folder), str(out / "final.pt"), str(out / "final.pt"), "--locked", "lock", "--out", str(rep),
                    "--per-class", "15", "--sub-per-class", "8"]) == 0
    assert "锁着的组 lock：2 个画面，2 个网络" in rep.read_text(encoding="utf-8-sig")
    assert pp.main(["locked", str(folder), str(out / "final.pt"), "--locked", "nope", "--out", str(rep)]) == 2
    assert pp.main(["locked", str(folder), str(out / "report.txt"), "--locked", "lock", "--out", str(rep)]) == 2


def test_cli_rejects_unknown_locked_and_device(tmp_path):
    folder = _write(tmp_path / "s", ROWS)
    assert pp.main(["train", str(folder), "--out", str(tmp_path / "o1"), "--locked", "nope", "--epochs", "1"]) == 2
    assert pp.main(["train", str(folder), "--out", str(tmp_path / "o2"), "--device", "tpu", "--epochs", "1"]) == 2
    assert pp.main(["train", str(folder), "--out", str(tmp_path / "o3"), "--per-class", "0"]) == 2


def test_locked_refuses_nets_from_a_run_that_did_not_lock_that_group(tmp_path):
    folder = _write(tmp_path / "s", ROWS)
    run = tmp_path / "run_nolock"
    assert pp.main(["train", str(folder), "--out", str(run), "--per-class", "10", "--sub-per-class", "5", "--epochs", "1"]) == 0
    rep = tmp_path / "l.txt"
    assert pp.main(["locked", str(folder), str(run / "final.pt"), "--locked", "lock", "--out", str(rep)]) == 2
    assert pp.main(["locked", str(folder), str(run / "fold_lock.pt"), "--locked", "lock", "--out", str(rep)]) == 2
    assert not rep.exists()
    good = tmp_path / "run_lock"
    assert pp.main(["train", str(folder), "--out", str(good), "--locked", "lock", "--per-class", "10", "--sub-per-class", "5",
                    "--epochs", "1"]) == 0
    # 锁着的组对，但拿的是 fold 网络：也不行（只认 final.pt）
    assert pp.main(["locked", str(folder), str(good / "fold_ga.pt"), "--locked", "lock", "--out", str(rep)]) == 2
    # 一个 .pt 旁边没有 run.json：不行
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "final.pt").write_bytes((good / "final.pt").read_bytes())
    assert pp.main(["locked", str(folder), str(lone / "final.pt"), "--locked", "lock", "--out", str(rep)]) == 2
    assert pp.main(["locked", str(folder), str(good / "final.pt"), "--locked", "lock", "--out", str(rep)]) == 0


def test_train_does_not_read_locked_scenes(tmp_path):
    """train 连锁着的组的图都不读：把它的类别图弄坏，train 照样跑完，报告里的画面数不算它。"""
    folder = _write(tmp_path / "s", ROWS)
    (folder / "k1.labels.png").write_bytes(b"broken")
    out = tmp_path / "run"
    assert pp.main(["train", str(folder), "--out", str(out), "--locked", "lock", "--per-class", "10", "--sub-per-class", "5",
                    "--epochs", "1"]) == 0
    assert "6 个画面" in (out / "report.txt").read_text(encoding="utf-8-sig")


def test_sampling_does_not_depend_on_which_scenes_are_loaded(tmp_path):
    folder = _write(tmp_path / "s", ROWS)
    table = pp.read_table(folder)
    full = {n: (p, c) for n, p, c in pp.load_scenes(folder, table, 20, 10, 3)}
    part = {n: (p, c) for n, p, c in pp.load_scenes(folder, {k: v for k, v in table.items() if v["group"] == "lock"}, 20, 10, 3)}
    for n in part:
        assert np.array_equal(full[n][0], part[n][0]) and np.array_equal(full[n][1], part[n][1])


def test_rescale_keeps_centre_inside_purity_window():
    """缩放时小块的中心最多挪 MAX_SHIFT 个像素（原图的像素），比 PURE 的一半小：纯度是在中心 PURE×PURE 里查的。"""
    assert pp.MAX_SHIFT < pp.PURE / 2
    ramp = np.arange(pp.SOURCE, dtype=np.float32)
    x = torch.from_numpy(np.broadcast_to(ramp[None, :], (pp.SOURCE, pp.SOURCE)).copy())[None].repeat(4000, 1, 1)
    y = x.transpose(1, 2).contiguous()
    gen = torch.Generator().manual_seed(0)
    ox = pp.rescale(x, gen)[:, pp.PATCH // 2 - 1: pp.PATCH // 2 + 1, pp.PATCH // 2 - 1: pp.PATCH // 2 + 1].mean(dim=(1, 2))
    gen = torch.Generator().manual_seed(0)
    oy = pp.rescale(y, gen)[:, pp.PATCH // 2 - 1: pp.PATCH // 2 + 1, pp.PATCH // 2 - 1: pp.PATCH // 2 + 1].mean(dim=(1, 2))
    centre = (pp.SOURCE - 1) / 2
    assert float((ox - centre).abs().max()) <= pp.MAX_SHIFT + 1.0
    assert float((oy - centre).abs().max()) <= pp.MAX_SHIFT + 1.0
    assert float((ox - centre).abs().max()) > 1.0  # 确实在挪


def test_read_table_rejects_extra_fields(tmp_path):
    for text in ("scene,group,backing,source\nx,g,paper,real,EXTRA\n",
                 "scene,group,backing,source\nx,g,paper,real\ny,g,paper,real,EXTRA\n"):
        (tmp_path / "scenes.csv").write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="列"):
            pp.read_table(tmp_path)


@pytest.mark.parametrize("scene", ["../x", "a/b", "a\\b", ".."])
def test_read_table_rejects_path_like_scene_names(tmp_path, scene):
    (tmp_path / "scenes.csv").write_text(f"scene,group,backing,source\n{scene},g,paper,real\n", encoding="utf-8")
    with pytest.raises(ValueError, match="画面名"):
        pp.read_table(tmp_path)


def test_locked_out_errors_and_never_overwrites(tmp_path):
    folder = _write(tmp_path / "s", ROWS)
    run = tmp_path / "run"
    assert pp.main(["train", str(folder), "--out", str(run), "--locked", "lock", "--per-class", "10", "--sub-per-class", "5",
                    "--epochs", "1"]) == 0
    net = str(run / "final.pt")
    assert pp.main(["locked", str(folder), net, "--locked", "lock", "--out", str(tmp_path / "missing" / "l.txt")]) == 2
    assert pp.main(["locked", str(folder), net, "--locked", "lock", "--out", str(tmp_path)]) == 2
    rep = tmp_path / "l.txt"
    rep.write_text("old", encoding="utf-8")
    assert pp.main(["locked", str(folder), net, "--locked", "lock", "--out", str(rep)]) == 2
    assert rep.read_text(encoding="utf-8") == "old"


def test_report_lists_groups_without_patches(tmp_path):
    rows = ROWS + [("e1", "gempty", "paper", "real", 8)]
    folder = _write(tmp_path / "s", rows)
    cv2.imwrite(str(folder / "e1.labels.png"), np.full((240, 240), pp.IGNORE, np.uint8))
    out = tmp_path / "run"
    assert pp.main(["train", str(folder), "--out", str(out), "--locked", "lock", "--per-class", "10", "--sub-per-class", "5",
                    "--epochs", "1"]) == 0
    assert "gempty" in (out / "report.txt").read_text(encoding="utf-8-sig")


def test_motion_blur_diagonal():
    x = torch.zeros(1, 41, 41)
    x[0, 20, 20] = 900.0
    out = pp.motion_blur(x, torch.tensor([9.0]), torch.tensor([math.pi / 4]))[0]
    ys, xs = np.nonzero(out.numpy() > 1)
    # 沿 45° 的对角线（y − x 接近 0），两头各伸出约 (9 − 1)/2 · cos45° ≈ 2.8 个像素
    assert np.abs(ys - xs).max() <= 1 and (xs - 20).min() <= -2 and (xs - 20).max() >= 2
    assert abs(float(out.sum()) - 900.0) < 1e-2


# ======== 导出 ======== #


def _paper_nets(tmp_path, seeds):
    paths = []
    for seed in seeds:
        torch.manual_seed(seed)
        path = tmp_path / f"run_s{seed}" / "final.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pp.build_net().state_dict(), path)
        paths.append(path)
    return paths


def test_export_three_nets_is_the_mean_of_the_softmaxes_and_cornergap_reads_it(tmp_path, capsys):
    paths = _paper_nets(tmp_path, [0, 1, 2])
    out = tmp_path / "输出 文件夹" / "paper.onnx"  # 路径里有中文和空格
    assert pp.main(["export", str(out), *map(str, paths)]) == 0
    printed = capsys.readouterr().out
    data = out.read_bytes()
    import hashlib

    assert f"sha256 {hashlib.sha256(data).hexdigest()}" in printed and f"大小 {len(data)} 字节" in printed and "最大相差" in printed
    dnn = cv2.dnn.readNetFromONNX(np.fromfile(str(out), np.uint8))
    grey = np.random.default_rng(3).integers(0, 256, (200, 240)).astype(np.float32) / 255.0
    dnn.setInput(grey[None, None])
    got = dnn.forward()[0]
    with torch.no_grad():
        want = np.mean([torch.softmax(pp.load_net(p)(torch.from_numpy(grey)[None, None]), dim=1)[0].numpy() for p in paths], axis=0)
    assert got.shape == (5, 50, 60) and np.abs(got - want).max() <= 1e-4
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from wr import cornergap as cg

    model = cg.load_paper_model(out, hashlib.sha256(data).hexdigest())
    assert model.scores(np.zeros((64, 96), np.uint8)).shape == (5, 16, 24)


def test_export_one_net(tmp_path):
    (path,) = _paper_nets(tmp_path, [4])
    size, digest, worst = pp.export([path], tmp_path / "one.onnx")
    assert size == (tmp_path / "one.onnx").stat().st_size and len(digest) == 64 and worst <= 1e-4


def test_export_refuses_other_nets_and_bad_arguments(tmp_path, capsys):
    import thin_patches as th

    a, b = _paper_nets(tmp_path, [1, 2])
    thin = tmp_path / "thin.pt"
    torch.save(th.build_net().state_dict(), thin)
    for args in (["export", str(tmp_path / "x.onnx"), str(thin)],             # 薄膜的网络（4 类）
                 ["export", str(tmp_path / "x.onnx"), str(a), str(a)],         # 同一个给两次
                 ["export", str(tmp_path / "x.bin"), str(a)],                  # 输出不是 .onnx
                 ["export", str(tmp_path / "x.onnx"), str(tmp_path / "没有.pt")]):
        assert pp.main(args) == 2, args
    assert "出错" in capsys.readouterr().err
    assert not (tmp_path / "x.onnx").exists() and not (tmp_path / "x.bin").exists()
    assert pp.main(["export", str(tmp_path / "x.onnx"), str(a), str(b)]) == 0
