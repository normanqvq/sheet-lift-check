"""DINOv2 分割实验（scripts/train/seg_compare.py）：画面表、取窗和读数的尺寸、255 不算、判成起来了、窄的部分、按天留出、
锁着的那一组、续跑、报告里的几条线、导出。只用合成的画面；DINOv2 换成一个小的假底子，ResNet-18 不用预训练权重，不上网。"""

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))

import seg_compare as sc  # noqa: E402


# ======== 假底子、小设置、合成画面 ======== #


class TinyBackbone(torch.nn.Module):
    """假的 DINOv2：14 像素一格，返回 (CLS, 第 6 层, 第 12 层)，形状和真的一样，只是每格 6 维。记下每次输入的形状。"""

    patch = 14
    dim = 6

    def __init__(self):
        super().__init__()
        self.c6 = torch.nn.Conv2d(3, self.dim, 14, stride=14)
        self.c12 = torch.nn.Conv2d(self.dim, self.dim, 1)
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
                p.requires_grad_(False)
        self.shapes = []

    def forward(self, x):
        self.shapes.append(tuple(x.shape))
        f6 = self.c6(x)
        f12 = self.c12(torch.relu(f6))
        return f12.mean(dim=(2, 3)), f6, f12


MADE = []


def fake_backbone(device, img_size=None):
    b = TinyBackbone().to(device).eval()
    MADE.append((b, img_size))
    return b


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """底子换成假的；ResNet-18 要预训练权重就失败（测试里不能下载）。"""
    MADE.clear()
    monkeypatch.setattr(sc, "make_backbone", fake_backbone)
    real = sc.make_resnet

    def resnet(pretrained):
        assert not pretrained, "测试里不能下载 ImageNet 权重"
        return real(False)

    monkeypatch.setattr(sc, "make_resnet", resnet)


def tiny(steps=2):
    plan = {k: dict(v) for k, v in sc.PLAN.items()}
    for k, p in plan.items():
        p["batch"] = 2
        if "steps" in p:
            p["steps"] = steps
        else:
            p["epochs"] = 1
    # 裁块 128：窗 56、步长 24，每个方向 4 个窗正好盖满；窗放大 2 倍是 112 = 8 格；整张缩放到 126 = 9 格
    return sc.Settings(crop=128, window=56, stride=24, up=2, full_side=126, res_side=64, small_window=64, pretrained=False, plan=plan)


CROP = 128


def make_scene(seed, lifted, crop=CROP):
    """合成的裁块：中灰带噪声的底；起来了的有一条竖着的亮带（料层），带的两边各 3 个像素是 255。"""
    rng = np.random.default_rng(seed)
    img = 120 + rng.normal(0, 5, (crop, crop))
    truth = np.zeros((crop, crop), np.uint8)
    if lifted:
        x0, w = 30 + seed % 20, 22 + seed % 10
        img[:, x0:x0 + w] = 210 + rng.normal(0, 5, (crop, w))
        truth[:, x0:x0 + w] = 1
        truth[:, x0 - 3:x0 + 3] = 255
        truth[:, x0 + w - 3:x0 + w + 3] = 255
    return np.clip(img, 0, 255).astype(np.uint8), truth


# (画面, 天, 起来了, 锁着, note)
ROWS = [("a1", "d1", 1, 0, "prog_ng"), ("a2", "d1", 1, 0, ""), ("a3", "d1", 0, 0, "before"),
        ("b1", "d2", 1, 0, ""), ("b2", "d2", 1, 0, ""), ("b3", "d2", 0, 0, ""),
        ("c1", "d3", 1, 0, ""), ("c2", "d3", 0, 0, "before"), ("c3", "d3", 1, 0, ""),
        ("k1", "d3", 1, 1, ""), ("k2", "d3", 0, 1, "before")]


def write_folder(folder, rows=ROWS, program=True):
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["scene,day,lifted,locked,note"]
    prog = ["scene,verdict,area,cx,cy"]
    for i, (scene, day, lifted, locked, note) in enumerate(rows):
        img, truth = make_scene(i, lifted)
        cv2.imwrite(str(folder / f"{scene}.png"), img)
        cv2.imwrite(str(folder / f"{scene}.truth.png"), truth)
        lines.append(f"{scene},{day},{lifted},{locked},{note}")
        prog.append(f"{scene},{'NG' if 'prog_ng' in note or not lifted else 'OK'},,,")
    (folder / "scenes.csv").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    if program:
        (folder / "program.csv").write_text("\n".join(prog) + "\n", encoding="utf-8")
    return folder


def break_locked(folder):
    """锁着的图的文件弄坏：谁读了它就会出错。"""
    for scene, _, _, locked, _ in ROWS:
        if locked:
            (folder / f"{scene}.png").write_bytes(b"broken")
            (folder / f"{scene}.truth.png").write_bytes(b"broken")


def mend_locked(folder):
    for i, (scene, _, lifted, locked, _) in enumerate(ROWS):
        if locked:
            img, truth = make_scene(i, lifted)
            cv2.imwrite(str(folder / f"{scene}.png"), img)
            cv2.imwrite(str(folder / f"{scene}.truth.png"), truth)


# ======== 画面表、真值、程序的判定 ======== #


def test_read_table_keeps_notes(tmp_path):
    table = sc.read_table(write_folder(tmp_path / "s"))
    assert table["a1"]["prog_ng"] and not table["a2"]["prog_ng"]
    assert table["a3"]["note"] == "before" and not table["a3"]["prog_ng"]
    assert table["k1"]["locked"] == 1 and table["b3"]["lifted"] == 0


@pytest.mark.parametrize("text, what", [
    ("scene,day,lifted,locked\na,d,1,0\n", "第一行"),
    ("scene,day,lifted,locked,note\na,d,1,0,\na,d,1,0,\n", "写了两次"),
    ("scene,day,lifted,locked,note\na,d,2,0,\n", "lifted"),
    ("scene,day,lifted,locked,note\na,d,1,x,\n", "locked"),
    ("scene,day,lifted,locked,note\na,d,0,0,prog_ng\n", "prog_ng"),
    ("scene,day,lifted,locked,note\na/b,d,1,0,\n", "文件名"),
    ("scene,day,lifted,locked,note\na,d/e,1,0,\n", "文件名"),
    ("scene,day,lifted,locked,note\na,d,1,0,,extra\n", "多了"),
])
def test_read_table_rejects(tmp_path, text, what):
    (tmp_path / "scenes.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=what):
        sc.read_table(tmp_path)


def test_plan_folds_from_table():
    t = lambda day, locked: dict(day=day, locked=locked)  # noqa: E731
    assert sc.plan_folds({"a": t("x", 0), "b": t("y", 0), "c": t("z", 0), "k": t("y", 1)}) == (["x", "y", "z"], "y")
    assert sc.plan_folds({"a": t("x", 0), "b": t("y", 0)}) == (["x", "y"], None)
    with pytest.raises(ValueError, match="两天"):
        sc.plan_folds({"a": t("x", 0), "k": t("y", 1)})
    with pytest.raises(ValueError, match="同一天"):
        sc.plan_folds({"a": t("x", 0), "b": t("y", 0), "k": t("x", 1), "m": t("y", 1)})
    with pytest.raises(ValueError, match="没有不锁的图"):
        sc.plan_folds({"a": t("x", 0), "b": t("y", 0), "k": t("z", 1)})


def test_read_scene_and_truth_checks(tmp_path):
    folder = write_folder(tmp_path / "s")
    img, truth = sc.read_scene(folder, "a1", CROP)
    assert img.shape == truth.shape == (CROP, CROP) and set(np.unique(truth)) <= {0, 1, 255}
    with pytest.raises(ValueError, match="要 64"):
        sc.read_scene(folder, "a1", 64)
    bad = truth.copy()
    bad[0, 0] = 7
    cv2.imwrite(str(folder / "a1.truth.png"), bad)
    with pytest.raises(ValueError, match="只能是"):
        sc.read_scene(folder, "a1", CROP)
    table = sc.read_table(folder)
    # 没起来的真值里有料层：不对
    cv2.imwrite(str(folder / "a3.truth.png"), truth)
    with pytest.raises(ValueError, match="没起来的"):
        sc.load_scenes(folder, table, ["a3"], CROP)


def test_read_program_ok_ng_and_empty_columns(tmp_path):
    folder = write_folder(tmp_path / "s")
    prog = sc.read_program(folder)
    assert prog["a1"] == dict(judged=0, area=None, cx=None, cy=None)
    assert prog["a2"]["judged"] == 1 and prog["a3"]["judged"] == 0
    (folder / "program.csv").write_text("scene,verdict,area,cx,cy\na1,maybe,,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="OK 或 NG"):
        sc.read_program(folder)
    (folder / "program.csv").unlink()
    assert sc.read_program(folder) is None


# ======== 窗、尺寸 ======== #


def test_default_windows_cover_800_exactly():
    s = sc.Settings()
    s.check()
    starts = sc.window_starts(s.crop, s.window, s.stride)
    assert starts == [0, 178, 356, 534] and starts[-1] + s.window == 800
    with pytest.raises(ValueError):
        sc.window_starts(800, 266, 177)


class CountingModel:
    """假的分割模型：第 i 个窗（按读的顺序）整窗的料层概率是 (i + 1) / 20。"""

    def __init__(self):
        self.i = 0

    def __call__(self, x, backbone=None):
        n, _, h, w = x.shape
        p = torch.tensor([(self.i + k + 1) / 20 for k in range(n)]).view(n, 1, 1, 1).expand(n, 1, h, w)
        self.i += n
        return torch.cat([torch.zeros_like(p), torch.log(p / (1 - p))], dim=1)


def test_overlapping_windows_are_averaged():
    s = sc.Settings()
    img = np.zeros((800, 800), np.uint8)
    prob = sc.layer_prob("dino_seg", CountingModel(), None, img, s, "cpu", chunk=5)
    p = [(i + 1) / 20 for i in range(16)]  # 窗按行读：第 0 行是窗 0 到 3
    assert prob[0, 0] == pytest.approx(p[0], abs=1e-6)
    assert prob[0, 200] == pytest.approx((p[0] + p[1]) / 2, abs=1e-6)             # 横着两个窗重叠
    assert prob[200, 200] == pytest.approx((p[0] + p[1] + p[4] + p[5]) / 4, abs=1e-6)  # 四个窗重叠
    assert prob[799, 799] == pytest.approx(p[15], abs=1e-6)


def test_token_grids_and_raw_branch_at_plan_sizes():
    s = sc.Settings()
    b = TinyBackbone()
    seg = sc.SegModel("dino_seg", b.dim, s).eval()
    with torch.no_grad():
        out = seg(torch.zeros(2, 1, 266, 266), b)
        assert out.shape == (2, 2, 266, 266)
        assert b.shapes[-1] == (2, 3, 532, 532)
        assert b(torch.zeros(1, 3, 532, 532))[2].shape[-2:] == (38, 38)
        assert seg.head.raw(torch.zeros(1, 1, 266, 266)).shape[-2:] == (133, 133)
        lin7 = sc.SegModel("dino_lin7", b.dim, s).eval()
        lin7(torch.zeros(1, 1, 266, 266), b)
        assert b.shapes[-1] == (1, 3, 532, 532)
        lin14 = sc.SegModel("dino_lin14", b.dim, s).eval()
        assert lin14(torch.zeros(1, 1, 800, 800), b).shape == (1, 2, 800, 800)
        assert b.shapes[-1] == (1, 3, 812, 812)
        assert b(torch.zeros(1, 3, 812, 812))[2].shape[-2:] == (58, 58)
        small = sc.SegModel("small", 0, s).eval()
        assert small.head(torch.zeros(1, 1, 256, 256)).shape == (1, 2, 64, 64)
    # 整张裁块用 dino_seg 读：16 个窗，每个都放大到 532
    b.shapes.clear()
    sc.layer_prob("dino_seg", seg, b, np.zeros((800, 800), np.uint8), s, "cpu")
    assert sum(sh[0] for sh in b.shapes) == 16 and all(sh[2:] == (532, 532) for sh in b.shapes)


def test_small_is_paper_net_with_two_classes():
    import paper_patches as pp

    a, b = sc.build_small(), pp.build_net()
    assert len(a) == len(b) and a[-1].out_channels == 2
    assert [type(m) for m in a] == [type(m) for m in b]


# ======== 255 不算、判成起来了、窄的部分 ======== #


def test_seg_loss_ignores_255():
    torch.manual_seed(0)
    logits = torch.randn(1, 2, 8, 8)
    target = torch.zeros(1, 8, 8, dtype=torch.long)
    target[0, :, 4:] = 1
    target[0, 2, :] = 255
    other = logits.clone()
    other[0, :, 2, :] = torch.randn(2, 8) * 50  # 255 那一行的分数随便改
    assert sc.seg_loss(logits, target, 3.0).item() == pytest.approx(sc.seg_loss(other, target, 3.0).item(), rel=1e-6)
    assert sc.seg_loss(logits, torch.full((1, 8, 8), 255, dtype=torch.long), 3.0).item() == 0.0


def test_layer_weight_ignores_255_and_caps():
    t = np.zeros((10, 10), np.uint8)
    t[:, :2] = 1      # 20 个料层
    t[:, 2:6] = 255   # 40 个不算
    assert sc.layer_weight([t]) == pytest.approx(40 / 20)
    t2 = np.zeros((100, 100), np.uint8)
    t2[0, 0] = 1
    assert sc.layer_weight([t2]) == sc.WEIGHT_CAP
    assert sc.layer_weight([np.zeros((5, 5), np.uint8)]) == 1.0


def test_judged_uses_largest_8_connected_component_including_255():
    truth = np.full((100, 100), 255, np.uint8)
    prob = np.zeros((100, 100), np.float32)
    prob[10:25, 10:30] = 1.0  # 15 × 20 = 300，整块落在 255 上
    m = sc.seg_metrics(prob, truth)
    assert m["judged"] == 1 and m["largest"] == 300
    # *** 255 不进面积、IoU：圈出来的全在 255 上，面积是 0、算“没圈出东西” ***
    assert m["pred_area"] == 0 and m["empty"] == 1 and math.isnan(m["centre_dist"])
    prob[10, 10] = 0.0
    assert sc.seg_metrics(prob, truth)["judged"] == 0  # 299
    # 斜着挨着的两块算一块（8 连通）
    prob[:] = 0
    prob[0:10, 0:20] = 1.0   # 200
    prob[10:20, 20:30] = 1.0  # 100，和上一块只在一个角上挨着
    m = sc.seg_metrics(prob, truth)
    assert m["largest"] == 300 and m["judged"] == 1


def test_iou_area_and_centre_skip_255():
    truth = np.zeros((50, 50), np.uint8)
    truth[:, 10:20] = 1
    truth[:, 20:24] = 255
    prob = np.zeros((50, 50), np.float32)
    prob[:, 10:24] = 1.0  # 料层全圈上，再多圈了 255 那四列
    m = sc.seg_metrics(prob, truth)
    assert m["iou"] == pytest.approx(1.0) and m["pred_area"] == m["truth_area"] == 500
    assert m["area_err"] == pytest.approx(0.0) and m["centre_dist"] == pytest.approx(0.0, abs=1e-9)
    prob[:, 20:30] = 1.0
    m = sc.seg_metrics(prob, truth)
    assert m["iou"] == pytest.approx(500 / 800) and m["area_err"] == pytest.approx(0.6)
    assert sc.seg_metrics(np.zeros((50, 50), np.float32), truth)["empty"] == 1


def test_narrow_part_by_openings():
    t = np.zeros((200, 300), np.uint8)
    t[:, 20:50] = 1    # 30 宽：窄
    t[:, 100:190] = 1  # 90 宽：不窄
    t[:, 250:258] = 1  # 8 宽：比 15 还窄，不算
    n = sc.narrow_part(t)
    # 带的两头碰到裁块的上下边（外面算不是料层），开运算把方角磨圆：只看中间那一段
    assert n[10:190, 20:50].all() and not n[30:170, 100:190].any() and not n[:, 250:258].any()
    # 255 算“不是料层”：60 宽的带中间一条 255 劈成两条 28 宽的，就是窄的
    t2 = np.zeros((200, 100), np.uint8)
    t2[:, 20:80] = 1
    assert not sc.narrow_part(t2)[30:170].any()
    t2[:, 48:52] = 255
    assert sc.narrow_part(t2)[10:190, 20:48].all()
    prob = np.zeros((200, 300), np.float32)
    prob[:, 20:35] = 1.0
    m = sc.seg_metrics(prob, t)
    nar = sc.narrow_part(t)
    assert m["narrow_px"] == int(nar.sum()) > 190 * 30 and m["narrow_hit"] == int(nar[:, 20:35].sum())
    assert 25 < sc.band_width(t2) < 40  # 宽度只是给人看的一列


def test_train_holds_out_days_and_never_reads_locked(tmp_path, monkeypatch):
    folder = write_folder(tmp_path / "s")
    break_locked(folder)
    read, trained, scored = [], [], []
    real_read, real_train, real_score = sc.read_scene, sc.train_model, sc.score_scenes

    def spy_read(f, scene, crop):
        read.append(scene)
        return real_read(f, scene, crop)

    def spy_train(kind, scenes, settings, seed, device, backbone=None, **kw):
        trained.append((kind, seed, {s.day for s in scenes}, {s.name for s in scenes}))
        return real_train(kind, scenes, settings, seed, device, backbone, **kw)

    def spy_score(kind, model, backbone, scenes, settings, device, seed, fold):
        # *** 打分的图那一天不在刚训练的那个模型的训练图里 ***
        assert trained[-1][0] == kind and not ({s.day for s in scenes} & trained[-1][2])
        scored.extend(s.name for s in scenes)
        return real_score(kind, model, backbone, scenes, settings, device, seed, fold)

    monkeypatch.setattr(sc, "read_scene", spy_read)
    monkeypatch.setattr(sc, "train_model", spy_train)
    monkeypatch.setattr(sc, "score_scenes", spy_score)
    out = tmp_path / "run"
    assert sc.run_train(folder, out, seeds=[0, 1], settings=tiny()) == 0
    assert not {"k1", "k2"} & set(read)
    for _, _, _, names in trained:
        assert not {"k1", "k2"} & names
    assert len(trained) == 6 * 2 * 3
    rows = sc.read_rows(out / sc.ROWS_FILE)
    # 每个模型、每个种子，每张不锁的图正好一行；prog 一套
    assert len(rows) == (6 * 2 + 1) * 9
    for r in rows:
        assert r["fold"] == r["day"] and r["scene"] not in ("k1", "k2")
    run = sc.read_run(out)
    assert run["locked_scenes"] == ["k1", "k2"] and run["locked_day"] == "d3" and run["folds"] == ["d1", "d2", "d3"]
    for key, entry in run["runs"].items():
        fold = key.rsplit("/", 1)[1]
        assert all(run["scenes"][n]["day"] != fold for n in entry["trained_on"])
    seg = [r for r in rows if r["model"] == "dino_seg" and r["lifted"] == "1"]
    assert all(int(r["narrow_px"]) > 0 for r in seg)


def test_same_seed_same_result_on_cpu(tmp_path):
    folder = write_folder(tmp_path / "s")
    for name in ("r1", "r2"):
        assert sc.run_train(folder, tmp_path / name, models=["small"], seeds=[3], settings=tiny(steps=3)) == 0
    a = (tmp_path / "r1" / sc.ROWS_FILE).read_text(encoding="utf-8")
    assert a == (tmp_path / "r2" / sc.ROWS_FILE).read_text(encoding="utf-8")
    for f in ("d1", "d2", "d3"):
        x = torch.load(sc.model_path(tmp_path / "r1", "small", 3, f), weights_only=True)
        y = torch.load(sc.model_path(tmp_path / "r2", "small", 3, f), weights_only=True)
        assert all(torch.equal(x[k], y[k]) for k in x)
    assert sc.run_train(folder, tmp_path / "r3", models=["small"], seeds=[4], settings=tiny(steps=3)) == 0
    assert (tmp_path / "r3" / sc.ROWS_FILE).read_text(encoding="utf-8").replace(",4,", ",3,") != a


def test_resume_skips_done_and_refuses_changes(tmp_path, monkeypatch):
    folder = write_folder(tmp_path / "s")
    out = tmp_path / "run"
    assert sc.run_train(folder, out, models=["small", "dino_cls"], seeds=[0], settings=tiny()) == 0
    calls = []
    real = sc.train_model
    monkeypatch.setattr(sc, "train_model", lambda kind, scenes, *a, **k: calls.append((kind, scenes[0].day)) or real(kind, scenes, *a, **k))
    assert sc.run_train(folder, out, models=["small", "dino_cls"], seeds=[0], settings=tiny()) == 0
    assert calls == []
    # 去掉一折的行：只重算那一折
    path = out / sc.ROWS_FILE
    rows = sc.read_rows(path)
    keep = [r for r in rows if not (r["model"] == "small" and r["fold"] == "d2")]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sc.ROW_COLUMNS)
        w.writeheader()
        w.writerows(keep)
    assert sc.run_train(folder, out, models=["small", "dino_cls"], seeds=[0], settings=tiny()) == 0
    assert len(calls) == 1 and calls[0][0] == "small"
    assert len(sc.read_rows(path)) == len(rows)
    # 写到一半的一折：拒绝
    with open(path, "a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=sc.ROW_COLUMNS).writerow(dict(keep[-1], model="dino_lin7", seed="0", fold="d1"))
    with pytest.raises(ValueError, match="写到一半"):
        sc.run_train(folder, out, models=["small"], seeds=[0], settings=tiny())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sc.ROW_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    # 步数改了、画面表改了：拒绝续跑
    with pytest.raises(ValueError, match="settings"):
        sc.run_train(folder, out, models=["small"], seeds=[0], settings=tiny(steps=3))
    text = (folder / "scenes.csv").read_text(encoding="utf-8-sig").replace("b3,d2,0,0,", "b3,d2,0,0,before")
    (folder / "scenes.csv").write_text(text, encoding="utf-8-sig")
    with pytest.raises(ValueError, match="scenes_sha256"):
        sc.run_train(folder, out, models=["small"], seeds=[0], settings=tiny())


def test_train_refuses_used_folder(tmp_path):
    folder = write_folder(tmp_path / "s")
    out = tmp_path / "used"
    out.mkdir()
    (out / "x.txt").write_text("x")
    with pytest.raises(ValueError, match="已经有东西"):
        sc.run_train(folder, out, models=["small"], seeds=[0], settings=tiny())


def test_locked_uses_the_fold_of_its_own_day_and_runs_once(tmp_path, monkeypatch):
    folder = write_folder(tmp_path / "s")
    break_locked(folder)
    out = tmp_path / "run"
    models = ["small", "res18", "dino_seg"]
    assert sc.run_train(folder, out, models=["prog"] + models, seeds=[0], settings=tiny()) == 0
    mend_locked(folder)
    loaded = []
    real = sc.load_model
    monkeypatch.setattr(sc, "load_model", lambda kind, path, *a: loaded.append(Path(path).name) or real(kind, path, *a))
    # 要的模型缺（默认三个种子）：拒绝，什么都不写
    with pytest.raises(ValueError, match="缺这几个模型"):
        sc.run_locked(folder, out, models=models)
    assert not (out / sc.LOCKED_FILE).exists() and loaded == []
    assert sc.run_locked(folder, out, models=models, seeds=[0]) == 0
    assert sorted(loaded) == sorted(f"{m}_s0_d3.pt" for m in models)
    rows = sc.read_rows(out / sc.LOCKED_FILE)
    assert {r["scene"] for r in rows} == {"k1", "k2"} and all(r["fold"] == "d3" for r in rows)
    assert {r["model"] for r in rows} == {"prog"} | set(models)
    with pytest.raises(ValueError, match="只跑一次"):
        sc.run_locked(folder, out, models=models, seeds=[0])
    text = sc.run_report(out)
    assert "七、锁着的那一组" in text and "没起来 1 张、起来了 1 张" in text


def test_locked_refuses_models_not_trained_with_this_group_locked(tmp_path):
    folder = write_folder(tmp_path / "s")
    out = tmp_path / "run"
    assert sc.run_train(folder, out, models=["small"], seeds=[0], settings=tiny()) == 0
    run = sc.read_run(out)
    run["runs"]["small/0/d3"]["locked_scenes"] = ["k1"]
    sc.write_run(out, run)
    with pytest.raises(ValueError, match="没写明"):
        sc.run_locked(folder, out, models=["small"], seeds=[0])
    run["runs"]["small/0/d3"]["locked_scenes"] = ["k1", "k2"]
    run["runs"]["small/0/d3"]["trained_on"].append("k2")
    sc.write_run(out, run)
    with pytest.raises(ValueError, match="用过锁着的图"):
        sc.run_locked(folder, out, models=["small"], seeds=[0])
    run["runs"]["small/0/d3"]["trained_on"] = run["runs"]["small/0/d3"]["trained_on"][:-1] + ["c1"]
    sc.write_run(out, run)
    with pytest.raises(ValueError, match="用过锁着的图或者 d3"):
        sc.run_locked(folder, out, models=["small"], seeds=[0])
    run["locked_scenes"] = ["k1"]
    sc.write_run(out, run)
    with pytest.raises(ValueError, match="不一样"):
        sc.run_locked(folder, out, models=["small"], seeds=[0])
    assert not (out / sc.LOCKED_FILE).exists()


# ======== 报告、几条线 ======== #


def _row(model, seed, scene, info, judged=0, largest=0, iou=0.5, narrow_px=0, narrow_hit=0):
    return dict(model=model, seed=str(seed), fold=info["day"], scene=scene, day=info["day"], lifted=str(info["lifted"]),
                prog_ng=str(int(info["prog_ng"])), note=info["note"], judged=str(judged), prob="", largest=str(largest),
                lc_x="10", lc_y="20", iou=str(iou), pred_area="", truth_area="", area_err="", centre_dist="", empty="0",
                narrow_px=str(narrow_px), narrow_hit=str(narrow_hit), width="")


def _info(n_not=4, n_lifted=6):
    info = {}
    for i in range(n_not):
        info[f"n{i}"] = dict(day=f"x{i % 2}", lifted=0, prog_ng=False, note="before" if i < 2 else "")
    for i in range(n_lifted):
        info[f"l{i}"] = dict(day=f"x{i % 2}", lifted=1, prog_ng=i < 2, note="prog_ng" if i < 2 else "")
    return info


def _results(info, spec):
    """spec: {模型: 函数(种子, 画面, info) -> _row 的关键字}。"""
    rows = []
    for model, fn in spec.items():
        for s in sc.REQUIRED_SEEDS:
            for n, v in info.items():
                rows.append(_row(model, s, n, v, **fn(s, n, v)))
    return sc.Results(info, rows)


def test_k_of_n_bound():
    assert sc.k_of_n(0, 26, bound=True) == "26 张里 0 张（大约不超过 3 ÷ 26 = 12%）"
    assert sc.k_of_n(2, 26, bound=True) == "26 张里 2 张"
    assert sc.k_of_n(0, 26) == "26 张里 0 张"


def test_line_a_counts_from_data_and_lists_wrong_ones():
    info = _info()
    ok = _results(info, {"dino_seg": lambda s, n, v: dict(judged=v["lifted"], largest=500 * v["lifted"])})
    verdict, lines = sc.line_a(ok)
    assert verdict is True and "没起来的 4 张" in lines[0] and "4 张里 0 张（大约不超过 3 ÷ 4 = 75%）" in "\n".join(lines)
    bad = _results(info, {"dino_seg": lambda s, n, v: dict(judged=int(v["lifted"] or (n == "n3" and s == "1")),
                                                           largest=400 if (v["lifted"] or (n == "n3" and s == "1")) else 0)})
    verdict, lines = sc.line_a(bad)
    assert verdict is False and "种子 1 n3：最大一块 400 平方像素，中心 (10, 20)" in "\n".join(lines)
    # 少一个种子：不下结论
    part = sc.Results(info, [r for (m, s), got in bad.by.items() for r in got.values() if s != "2"])
    verdict, lines = sc.line_a(part)
    assert verdict is None and "缺 dino_seg 种子 2" in lines[-1]


def test_line_b_mean_of_seed_medians_and_per_day():
    info = _info()
    good = _results(info, {"dino_seg": lambda s, n, v: dict(iou=0.8), "small": lambda s, n, v: dict(iou=0.7)})
    assert sc.line_b(good)[0] is True
    close = _results(info, {"dino_seg": lambda s, n, v: dict(iou=0.74), "small": lambda s, n, v: dict(iou=0.7)})
    assert sc.line_b(close)[0] is False
    # 总的高 0.1，但 x1 那一天低 0.1：不过
    day = _results(info, {"dino_seg": lambda s, n, v: dict(iou=0.9 if v["day"] == "x0" else 0.6),
                          "small": lambda s, n, v: dict(iou=0.5 if v["day"] == "x0" else 0.7)})
    verdict, lines = sc.line_b(day)
    assert verdict is False and "x1 低" in lines[-1]
    assert sc.line_b(_results(info, {"dino_seg": lambda s, n, v: dict(iou=0.8)}))[0] is None


def test_line_c_half_of_prog_ng_per_seed():
    info = _info()  # prog_ng 的是 l0、l1
    half = _results(info, {"dino_seg": lambda s, n, v: dict(judged=int(n == "l0"))})
    assert sc.line_c(half)[0] is True
    one_seed = _results(info, {"dino_seg": lambda s, n, v: dict(judged=int(n == "l0" and s != "2"))})
    assert sc.line_c(one_seed)[0] is False


def test_line_d_per_pixel_recall_and_small_sample():
    info = _info()
    big = lambda hit: lambda s, n, v: dict(narrow_px=1000 * v["lifted"], narrow_hit=int(hit * 1000) * v["lifted"])  # noqa: E731
    verdict, lines = sc.line_d(_results(info, {"dino_lin7": big(0.8), "dino_lin14": big(0.6)}))
    assert verdict is True and lines[-1].strip() == "14 像素一格不够，以后放大 2 倍" and "6000 个像素，在 6 张图上" in "\n".join(lines)
    verdict, lines = sc.line_d(_results(info, {"dino_lin7": big(0.65), "dino_lin14": big(0.6)}))
    assert verdict is False and lines[-1].strip() == "这批图上看不出差别"
    few = lambda s, n, v: dict(narrow_px=300 * v["lifted"], narrow_hit=300 * v["lifted"] * (n != "l0"))  # noqa: E731
    verdict, lines = sc.line_d(_results(info, {"dino_lin7": few, "dino_lin14": lambda s, n, v: dict(narrow_px=300 * v["lifted"])}))
    assert verdict is None and "样本太少，定不了" in lines[-1]


def test_report_end_to_end(tmp_path):
    folder = write_folder(tmp_path / "s")
    out = tmp_path / "run"
    assert sc.run_train(folder, out, seeds=[0], settings=tiny()) == 0
    assert sc.main(["report", str(out)]) == 0
    raw = (out / "report.txt").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    # 张数都从 scenes.csv 来：不锁的没起来 3 张（before 2、空着 1），起来了 6 张，3 折
    assert "按天分 3 折" in text and "没起来 3" in text
    first = text.index("一、错的方向")
    assert first < text.index("二、") < text.index("三、") < text.index("六、")
    assert "3 张里" in text[first:text.index("二、")]
    assert "note=before（2 张）" in text and "note 空着（1 张）" in text
    assert sc.PROG_NOTE in text and sc.BEFORE_NOTE in text and sc.FINAL_NOTE in text
    assert "≥300" in text and "≥3000" in text
    assert "缺 dino_seg 种子 1" in text  # 只跑了种子 0：A 不下结论
    assert "七、锁着的那一组" in text and "还没跑" in text
    assert "prog" in text[first:text.index("二、")]
    assert "prog" not in text[text.index("三、"):text.index("四、")].replace("prog 不出图", "")


# ======== time、export、命令行 ======== #


def test_time_does_not_score_or_read_locked(tmp_path, monkeypatch):
    folder = write_folder(tmp_path / "s")
    break_locked(folder)
    monkeypatch.setattr(sc, "score_scenes", lambda *a, **k: pytest.fail("time 不打分"))
    text = sc.run_time(folder, tmp_path / "t", steps=3, settings=tiny())
    assert text.count("每步") == 6 and "底子：126×126 的输入 → 9×9 格" in text and "112×112 的输入 → 8×8 格" in text
    assert (tmp_path / "t" / "time.txt").read_bytes().startswith(b"\xef\xbb\xbf")


def _trained_seg(tmp_path):
    folder = write_folder(tmp_path / "s")
    out = tmp_path / "run"
    assert sc.run_train(folder, out, models=["dino_seg"], seeds=[0], settings=tiny()) == 0
    return out


def test_export_reports_opencv_and_onnxruntime(tmp_path, capsys):
    out = _trained_seg(tmp_path)
    assert sc.main(["export", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "opencv" in printed and "onnxruntime" in printed and "毫秒" in printed and "字节" in printed
    assert (out / "export" / "dino_seg_s0_d1.onnx").is_file()
    # 导出用的是固定输入大小的底子（窗 56 放大 2 倍）
    assert any(size == 112 for _, size in MADE)


def test_export_when_opencv_cannot_read_is_a_result(tmp_path, monkeypatch, capsys):
    out = _trained_seg(tmp_path)

    def refuse(*a, **k):
        raise cv2.error("不认识的算子")

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", refuse)
    assert sc.main(["export", str(out), "--fold", "d2"]) == 0
    assert "读不了或者算不了" in capsys.readouterr().out
    assert sc.main(["export", str(out), "--fold", "nope"]) == 2


def test_cli_rejects_device_and_uses_settings(tmp_path, monkeypatch):
    folder = write_folder(tmp_path / "s")
    monkeypatch.setattr(sc, "default_settings", lambda pretrained=True: tiny())
    assert sc.main(["train", str(folder), "--out", str(tmp_path / "o1"), "--device", "tpu"]) == 2
    assert sc.main(["train", str(folder), "--out", str(tmp_path / "o2"), "--seeds", "0", "0"]) == 2
    assert sc.main(["train", str(folder), "--out", str(tmp_path / "o3"), "--models", "small", "--seeds", "0"]) == 0
    assert sc.main(["locked", str(folder), "--out", str(tmp_path / "o3"), "--models", "small", "--seeds", "0"]) == 0
    assert sc.main(["locked", str(folder), "--out", str(tmp_path / "o3"), "--models", "small", "--seeds", "0"]) == 2
    assert sc.main(["report", str(tmp_path / "nothing")]) == 2
    assert json.loads((tmp_path / "o3" / "run.json").read_text(encoding="utf-8"))["settings"]["crop"] == CROP


def test_edge_band_counts_like_inner_band():
    """裁块外面算“不是料层”：贴着边的带和往里挪一点的带，窄的部分和宽度一样。"""
    edge = np.zeros((800, 800), np.uint8)
    edge[200:600, 0:30] = 1
    inner = np.zeros((800, 800), np.uint8)
    inner[200:600, 3:33] = 1
    assert int(sc.narrow_part(edge).sum()) == int(sc.narrow_part(inner).sum())
    assert sc.band_width(edge) == pytest.approx(sc.band_width(inner))
    for t in (edge.T.copy(), edge[:, ::-1].copy(), edge.T[::-1].copy()):
        assert int(sc.narrow_part(t).sum()) == int(sc.narrow_part(inner).sum())


def test_resume_refuses_changed_device_program_or_data(tmp_path, monkeypatch):
    folder = write_folder(tmp_path / "s")
    out = tmp_path / "run"
    assert sc.run_train(folder, out, models=["prog", "small"], seeds=[0], settings=tiny()) == 0
    run = sc.read_run(out)
    assert run["device"] == "cpu" and len(run["program_sha256"]) == 64
    # 设备换了
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(ValueError, match="device"):
        sc.run_train(folder, out, models=["small"], seeds=[0], device="mps", settings=tiny())
    # program.csv 改了
    text = (folder / "program.csv").read_text(encoding="utf-8").replace("a2,OK", "a2,NG")
    (folder / "program.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="program_sha256"):
        sc.run_train(folder, out, models=["small"], seeds=[0], settings=tiny())
    # 不锁的一张图改了
    out2 = tmp_path / "run2"
    assert sc.run_train(folder, out2, models=["small"], seeds=[0], settings=tiny()) == 0
    img, _ = make_scene(99, 1)
    cv2.imwrite(str(folder / "b1.png"), img)
    with pytest.raises(ValueError, match="data_sha256"):
        sc.run_train(folder, out2, models=["small"], seeds=[0], settings=tiny())


def test_locked_refuses_program_without_locked_scenes_and_says_when_missing(tmp_path, capsys):
    folder = write_folder(tmp_path / "s")
    out = tmp_path / "run"
    assert sc.run_train(folder, out, models=["prog", "small"], seeds=[0], settings=tiny()) == 0
    text = (folder / "program.csv").read_text(encoding="utf-8")
    (folder / "program.csv").write_text("\n".join(l for l in text.splitlines() if not l.startswith("k2,")) + "\n", encoding="utf-8")
    assert sc.main(["locked", str(folder), "--out", str(out), "--models", "small", "--seeds", "0"]) == 2
    assert "program.csv" in capsys.readouterr().err and not (out / sc.LOCKED_FILE).exists()
    (folder / "program.csv").unlink()
    assert sc.main(["locked", str(folder), "--out", str(out), "--models", "small", "--seeds", "0"]) == 0
    assert "没有 program.csv" in capsys.readouterr().out
    assert "没有 program.csv" in sc.run_report(out).split("七、")[1]


def test_train_never_opens_locked_files(tmp_path):
    """锁着的图的文件打不开（权限 000）：train 照样跑完，算 sha256 也不碰它们。"""
    folder = write_folder(tmp_path / "s")
    paths = [folder / f"{s}{ext}" for s, _, _, locked, _ in ROWS if locked for ext in (".png", ".truth.png")]
    try:
        for p in paths:
            p.chmod(0)
        assert sc.run_train(folder, tmp_path / "run", models=["small"], seeds=[0], settings=tiny()) == 0
        assert sc.run_time(folder, tmp_path / "t", models=["small"], steps=2, settings=tiny())
    finally:
        for p in paths:
            p.chmod(0o644)


def test_locked_uses_own_day_when_it_is_not_the_last_fold(tmp_path, monkeypatch):
    rows = [(s, day, lifted, locked, note) if not locked else (s, "d1", lifted, locked, note) for s, day, lifted, locked, note in ROWS]
    folder = write_folder(tmp_path / "s", rows)
    out = tmp_path / "run"
    assert sc.run_train(folder, out, models=["small"], seeds=[0], settings=tiny()) == 0
    assert sc.read_run(out)["locked_day"] == "d1"
    loaded = []
    real = sc.load_model
    monkeypatch.setattr(sc, "load_model", lambda kind, path, *a: loaded.append(Path(path).name) or real(kind, path, *a))
    assert sc.run_locked(folder, out, models=["small"], seeds=[0]) == 0
    assert loaded == ["small_s0_d1.pt"]
    assert {r["fold"] for r in sc.read_rows(out / sc.LOCKED_FILE)} == {"d1"}


def test_half_of_windows_on_lifted_pictures_are_centred_on_layer():
    img, truth = make_scene(0, 1)
    truth[:] = 0
    truth[60:64, 60:64] = 1  # 小小一块料层，离边远：窗中心落在它上面不会被边截
    scene = sc.Scene("x", "d", 1, False, "", img, truth, np.flatnonzero(truth == 1))
    rng = np.random.default_rng(0)
    size, n = 32, 4000
    on = 0
    for _ in range(n):
        _, t = sc.sample_window(scene, size, rng)
        on += t[size // 2 - 2:size // 2 + 2, size // 2 - 2:size // 2 + 2].any() and t[size // 2, size // 2] == 1
    # 随机的窗中心碰巧落在 4×4 上的机会很小（约 16 ÷ 97²）
    assert 0.46 < on / n < 0.54
    nolift = scene._replace(lifted=0, truth=np.zeros_like(truth), layer=np.zeros(0, np.int64))
    assert all(sc.sample_window(nolift, size, rng)[0].shape == (size, size) for _ in range(50))


def test_dino_cls_standardisation_is_training_fold_population_stats():
    """标准化用训练那一折的图（不做变动）的均值和总体标准差（除以 N，不是 N − 1）。"""
    b = TinyBackbone()
    s = tiny()
    scenes = [sc.Scene(f"x{i}", "d", i % 2, False, "", *make_scene(i, i % 2), np.zeros(0, np.int64)) for i in range(5)]
    model = sc.ClsModel("dino_cls", b.dim, False)
    sc._set_stats(model, scenes, s, b, "cpu")
    with torch.no_grad():
        x = np.stack([sc._cls_input(sc_.img, s.full_side) for sc_ in scenes])[:, None]
        v = model.vector(torch.from_numpy(x), b)
    assert torch.allclose(model.mean, v.mean(dim=0), atol=1e-6)
    assert torch.allclose(model.std, v.std(dim=0, unbiased=False).clamp(min=1e-6), atol=1e-6)
    assert not torch.allclose(model.std, v.std(dim=0, unbiased=True), atol=1e-6)


@pytest.mark.parametrize("kind", ["res18", "dino_cls", "dino_lin14"])
def test_whole_crop_models_get_the_shift(kind, monkeypatch):
    calls = []
    real = sc.shift_crop
    monkeypatch.setattr(sc, "shift_crop", lambda img, truth, rng: calls.append(truth is not None) or real(img, truth, rng))
    scenes = [sc.Scene(f"x{i}", "d", i % 2, False, "", *make_scene(i, i % 2), None) for i in range(4)]
    scenes = [s._replace(layer=np.flatnonzero(s.truth == 1)) for s in scenes]
    s = tiny(steps=3)
    sc.train_model(kind, scenes, s, 0, "cpu", TinyBackbone(), steps=3)
    batch = s.plan[kind]["batch"]
    assert len(calls) == 3 * batch
    assert all(calls) if kind == "dino_lin14" else not any(calls)


def test_shift_crop_range_and_truth_fill():
    rng = np.random.default_rng(0)
    img = np.arange(64 * 64, dtype=np.int64).reshape(64, 64) % 251
    img = img.astype(np.uint8)
    truth = np.zeros((64, 64), np.uint8)
    seen = set()
    for _ in range(400):
        moved, t = sc.shift_crop(img, truth, rng)
        # 找出挪了多少：t 里 255 的行列就是移进来的
        dx = int((t[32] == 255)[:32].sum()) - int((t[32] == 255)[32:].sum())
        dy = int((t[:, 32] == 255)[:32].sum()) - int((t[:, 32] == 255)[32:].sum())
        seen.add((dx, dy))
        assert abs(dx) <= sc.SHIFT and abs(dy) <= sc.SHIFT
        assert np.array_equal(moved[8:56, 8:56], img[8 - dy:56 - dy, 8 - dx:56 - dx])
    assert {d for d, _ in seen} == set(range(-sc.SHIFT, sc.SHIFT + 1))


# ======== 第二轮：final（全部画面训练）、score（新图只打一次分） ======== #


import hashlib  # noqa: E402
import shutil  # noqa: E402

PLAN_A2_FAIL = "A2 没过：按面积判这条路停下。DINOv2 以后只当量大小、位置的工具，不当判定。"
PLAN_C2_FAIL = "A2 过、C2 没过：不错放，但也不比规则省重拉，没有换的理由，停。"
PLAN_BOTH = "A2、C2 都过：值得往下做（写成判断逻辑的方案、走完整的检查）；*** 仍然不部署 ***，而且 N0a 小的时候要等更多拉过以后没起来的图。"

AREA = 600  # 测试里的面积线（裁块只有 128×128）

# (画面, 起来了, note, 程序的判定, 亮块的面积 平方像素)
NEW_ROWS = [("n_a1", 0, "after", "NG", 0), ("n_a2", 0, "after", "NG", 0), ("n_b1", 0, "before", "NG", 0),
            ("l_a1", 1, "after", "OK", 900), ("l_a2", 1, "after prog_ng", "NG", 700), ("l_b1", 1, "before", "OK", 1200),
            ("o_1", 0, "other", "NG", 0), ("o_2", 1, "other", "OK", 800)]


def bright_block(area, seed=0, crop=CROP):
    """中灰带噪声的底（不会超过 200），左上起一块面积正好 area 的亮块（220）：40 宽，按行填满，最后一行填一部分（连在一起）。"""
    rng = np.random.default_rng(seed)
    img = np.clip(120 + rng.normal(0, 5, (crop, crop)), 0, 200).astype(np.uint8)
    rows, rem = divmod(area, 40)
    img[10:10 + rows, 20:60] = 220
    img[10 + rows, 20:20 + rem] = 220
    return img


def write_sha(folder, prefix=False):
    lines = []
    for p in sorted(folder.iterdir()):
        if p.is_file():
            name = f"{folder.name}/{p.name}" if prefix else p.name
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {name}")
    (folder.parent / sc.NEW_SCENES_SHA).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_new_folder(root, rows=NEW_ROWS, no_crop=(), locked=(), prefix=False, extra_prog=()):
    """新画面文件夹 root/scenes_new：scenes.csv、<scene>.png、program.csv，没有真值图；sha256 写在 root/new.sha256。"""
    folder = root / "scenes_new"
    folder.mkdir(parents=True)
    lines, prog = ["scene,day,lifted,locked,note"], ["scene,verdict,area,cx,cy"]
    for i, (scene, lifted, note, verdict, area) in enumerate(rows):
        lines.append(f"{scene},d9,{lifted},{int(scene in locked)},{note + ' no_crop' if scene in no_crop else note}")
        prog.append(f"{scene},{verdict},,,")
        if scene not in no_crop:
            cv2.imwrite(str(folder / f"{scene}.png"), bright_block(area, seed=i))
    prog += [f"{n},NG,,," for n in extra_prog]
    (folder / "scenes.csv").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    (folder / "program.csv").write_text("\n".join(prog) + "\n", encoding="utf-8")
    write_sha(folder, prefix)
    return folder


@pytest.fixture
def stub_judging(monkeypatch):
    """模型读数换成看图：亮的像素（> 200）就是料层；分类模型的概率是“亮块 ≥ AREA”。"""
    monkeypatch.setattr(sc, "default_settings", lambda pretrained=True: tiny())
    monkeypatch.setattr(sc, "layer_prob", lambda kind, model, backbone, img, settings, device, chunk=8: (img > 200).astype(np.float32))
    monkeypatch.setattr(sc, "cls_prob", lambda kind, model, backbone, img, settings, device: float((img > 200).sum() >= AREA))


_FINAL = {}


@pytest.fixture
def final_out(tmp_path, tmp_path_factory):
    """四种模型 × 三个种子都训练好的 final 输出（第一次真训练，以后每个测试复制一份）。"""
    if "out" not in _FINAL:
        base = tmp_path_factory.mktemp("final_cache")
        assert sc.run_final(write_folder(base / "s"), base / "final", settings=tiny()) == 0
        _FINAL["out"] = base / "final"
    out = tmp_path / "final"
    shutil.copytree(_FINAL["out"], out)
    return out


def spy_loads(monkeypatch):
    loaded = []
    real = sc.load_model
    monkeypatch.setattr(sc, "load_model", lambda kind, path, *a: loaded.append(Path(path).name) or real(kind, path, *a))
    return loaded


def test_final_trains_every_kind_and_seed_on_all_scenes_including_locked(tmp_path, monkeypatch):
    folder = write_folder(tmp_path / "s")
    trained = []
    real = sc.train_model
    monkeypatch.setattr(sc, "train_model", lambda kind, scenes, settings, seed, *a, **k:
                        trained.append((kind, seed, sorted(s.name for s in scenes))) or real(kind, scenes, settings, seed, *a, **k))
    monkeypatch.setattr(sc, "score_scenes", lambda *a, **k: pytest.fail("final 不打分"))
    out = tmp_path / "final"
    assert sc.run_final(folder, out, settings=tiny()) == 0
    everything = sorted(r[0] for r in ROWS)
    assert sorted((k, s) for k, s, _ in trained) == sorted((k, s) for k in sc.FINAL_MODELS for s in (0, 1, 2))
    # *** 锁着的 k1、k2 也进训练；不留出 ***
    assert all(names == everything for _, _, names in trained)
    assert sc.FINAL_MODELS == ("small", "res18", "dino_cls", "dino_seg")
    for k in sc.FINAL_MODELS:
        for s in (0, 1, 2):
            assert (out / "models" / f"{k}_s{s}_all.pt").is_file()
    assert sorted(p.name for p in (out / "models").iterdir()) == sorted(f"{k}_s{s}_all.pt" for k in sc.FINAL_MODELS for s in (0, 1, 2))
    assert not (out / sc.ROWS_FILE).exists() and not (out / sc.NEW_ROWS_FILE).exists()
    run = sc.read_run(out)
    assert run["mode"] == "final" and run["models"] == list(sc.FINAL_MODELS) and run["seeds"] == [0, 1, 2]
    assert len(run["scenes"]) == 11 and run["scenes"]["k1"]["locked"] == 1
    assert len(run["data_sha256"]) == 64 and len(run["scenes_sha256"]) == 64 and len(run["program_sha256"]) == 64
    assert all(entry["trained_on"] == everything for entry in run["runs"].values())


def test_final_resumes_and_refuses_changes(tmp_path, monkeypatch):
    folder = write_folder(tmp_path / "s")
    out = tmp_path / "final"
    assert sc.run_final(folder, out, models=["small", "dino_cls"], seeds=[0], settings=tiny()) == 0
    calls = []
    real = sc.train_model
    monkeypatch.setattr(sc, "train_model", lambda kind, scenes, settings, seed, *a, **k:
                        calls.append((kind, seed)) or real(kind, scenes, settings, seed, *a, **k))
    assert sc.run_final(folder, out, models=["small", "dino_cls"], seeds=[0], settings=tiny()) == 0
    assert calls == []
    # 存下的模型少了一个、再加一个种子：只训练缺的
    (out / "models" / "small_s0_all.pt").unlink()
    assert sc.run_final(folder, out, models=["small"], seeds=[0, 1], settings=tiny()) == 0
    assert calls == [("small", 0), ("small", 1)]
    run = sc.read_run(out)
    assert run["models"] == ["small", "dino_cls"] and run["seeds"] == [0, 1]
    # 步数改了、画面表改了、锁着的一张图改了：拒绝续跑
    with pytest.raises(ValueError, match="settings"):
        sc.run_final(folder, out, models=["small"], seeds=[0], settings=tiny(steps=3))
    img, _ = make_scene(99, 1)
    cv2.imwrite(str(folder / "k1.png"), img)
    with pytest.raises(ValueError, match="data_sha256"):
        sc.run_final(folder, out, models=["small"], seeds=[0], settings=tiny())
    text = (folder / "scenes.csv").read_text(encoding="utf-8-sig").replace("b3,d2,0,0,", "b3,d2,0,0,before")
    (folder / "scenes.csv").write_text(text, encoding="utf-8-sig")
    with pytest.raises(ValueError, match="scenes_sha256"):
        sc.run_final(folder, out, models=["small"], seeds=[0], settings=tiny())
    assert len(calls) == 2


def test_final_refuses_other_folders_and_after_scoring(tmp_path):
    folder = write_folder(tmp_path / "s")
    used = tmp_path / "used"
    used.mkdir()
    (used / "x.txt").write_text("x")
    with pytest.raises(ValueError, match="已经有东西"):
        sc.run_final(folder, used, models=["small"], seeds=[0], settings=tiny())
    # 第一轮 train 的输出文件夹：不是 final 的，拒绝；反过来第一轮的命令也不认 final 的文件夹
    train_out = tmp_path / "train"
    assert sc.run_train(folder, train_out, models=["small"], seeds=[0], settings=tiny()) == 0
    with pytest.raises(ValueError, match="final"):
        sc.run_final(folder, train_out, models=["small"], seeds=[0], settings=tiny())
    out = tmp_path / "final"
    assert sc.run_final(folder, out, models=["small"], seeds=[0], settings=tiny()) == 0
    with pytest.raises(ValueError, match="final"):
        sc.run_report(out)
    with pytest.raises(ValueError, match="final"):
        sc.run_locked(folder, out, models=["small"], seeds=[0])
    # 打过分以后 final 的模型就定了：不再训练
    (out / sc.NEW_ROWS_FILE).write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match=sc.NEW_ROWS_FILE):
        sc.run_final(folder, out, models=["small"], seeds=[0, 1], settings=tiny())
    with pytest.raises(ValueError, match="--seeds"):
        sc.run_final(folder, tmp_path / "f2", models=["small"], seeds=[0, 0], settings=tiny())
    with pytest.raises(ValueError, match="dino_lin7"):
        sc.run_final(folder, tmp_path / "f3", models=["dino_lin7"], seeds=[0], settings=tiny())


@pytest.mark.parametrize("damage, what", [
    ("no_sha", "new.sha256"),
    ("changed_png", "对不上"),
    ("extra_png", "没列"),
    ("extra_csv", "没列"),
    ("listed_missing", "不在"),
    ("bad_line", "第 1 行"),
    ("outside", "不是"),
])
def test_score_refuses_bad_sha256(tmp_path, final_out, stub_judging, monkeypatch, damage, what):
    folder = write_new_folder(tmp_path / "new")
    sha = folder.parent / sc.NEW_SCENES_SHA
    if damage == "no_sha":
        sha.unlink()
    elif damage == "changed_png":
        cv2.imwrite(str(folder / "l_a1.png"), bright_block(901))
    elif damage == "extra_png":
        cv2.imwrite(str(folder / "x9.png"), bright_block(0))
    elif damage == "extra_csv":
        (folder / "notes.csv").write_text("a,b\n", encoding="utf-8")
    elif damage == "listed_missing":
        (folder / "n_b1.png").unlink()
    elif damage == "bad_line":
        sha.write_text("not a hash  scenes.csv\n" + sha.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        (folder.parent / "elsewhere.png").write_bytes(b"x")
        line = f"{hashlib.sha256(b'x').hexdigest()}  ../elsewhere.png\n"
        sha.write_text(sha.read_text(encoding="utf-8") + line, encoding="utf-8")
    loaded = spy_loads(monkeypatch)
    with pytest.raises(ValueError, match=what):
        sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    assert not (final_out / sc.NEW_ROWS_FILE).exists() and loaded == []


def test_score_runs_once_without_truth_and_takes_folder_prefixed_names(tmp_path, final_out, stub_judging, monkeypatch):
    folder = write_new_folder(tmp_path / "new", prefix=True)
    assert not list(folder.glob("*.truth.png"))
    loaded = spy_loads(monkeypatch)
    text = sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    assert sorted(loaded) == sorted(f"{k}_s{s}_all.pt" for k in sc.FINAL_MODELS for s in (0, 1, 2))
    rows = sc.read_new_rows(final_out / sc.NEW_ROWS_FILE)
    assert len(rows) == (1 + 4 * 3) * len(NEW_ROWS)
    assert tuple(rows[0]) == sc.NEW_ROW_COLUMNS
    assert {(r["model"], r["seed"]) for r in rows} == {("prog", "")} | {(k, str(s)) for k in sc.FINAL_MODELS for s in (0, 1, 2)}
    raw = (final_out / sc.NEW_REPORT_FILE).read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and raw.decode("utf-8-sig") == text
    assert not (final_out / (sc.NEW_ROWS_FILE + ".tmp")).exists()
    # *** 只打一次分 ***
    with pytest.raises(ValueError, match="只打一次"):
        sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    # 起来了的亮块都 ≥ 600，没起来的没有亮块：每个模型都判对；A2、C2 都过
    for r in rows:
        assert r["judged"] == str(r["lifted"]) or r["model"] == "prog"
    assert PLAN_BOTH in text and "N0 = 3" in text and "N0a = 2" in text and "N1 = 3" in text
    assert f"≥ {AREA} 平方像素" in text and str(folder.parent / sc.NEW_SCENES_SHA) in text and "dino_seg_s2_all.pt" in text


def test_score_no_crop_scene_counts_as_not_lifted_for_models(tmp_path, final_out, stub_judging):
    folder = write_new_folder(tmp_path / "new", no_crop=("l_a1", "n_a1"))
    text = sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    rows = sc.read_new_rows(final_out / sc.NEW_ROWS_FILE)
    for r in rows:
        if r["scene"] in ("l_a1", "n_a1"):
            assert r["no_crop"] == "1"
            if r["model"] == "prog":
                assert r["judged"] == ("1" if r["scene"] == "l_a1" else "0")  # 程序照它自己的判定
            else:
                assert r["judged"] == "0" and r["largest"] == "" and r["prob"] == ""
        else:
            assert r["no_crop"] == "0"
    section = text[text.index("七、"):]
    assert "裁不出来" in section and "2 张" in section and "l_a1" in section and "n_a1" in section
    # 起来了的 l_a1 裁不出来：dino_seg 每个种子都漏 1 张，prog 判 NG 只有 1 张（l_a2）：C2 仍然过（1 ≤ 1）
    assert PLAN_BOTH in text


def test_seg_judge_area_line_boundary():
    prob = np.zeros((100, 100), np.float32)
    prob[10:30, 10:40] = 0.9          # 20 × 30 = 600
    m = sc.seg_judge(prob, 600)
    assert m["judged"] == 1 and m["largest"] == 600 and m["lc_x"] == pytest.approx(24.5) and m["lc_y"] == pytest.approx(19.5)
    prob[29, 39] = 0.5                # 正好 0.5 不算料层：599
    assert sc.seg_judge(prob, 600) == dict(sc.seg_judge(prob, 599), judged=0)
    assert sc.seg_judge(prob, 599)["judged"] == 1
    prob[:] = 0
    prob[0:10, 0:30] = 1.0            # 300
    prob[10:20, 30:60] = 1.0          # 300，只在一个角上挨着（8 连通算一块）
    assert sc.seg_judge(prob, 600)["largest"] == 600
    assert sc.AREA_MIN_NEW == 15000 and sc.NEW_LEVELS == (3000, 7000, 15000, 30000)


def test_score_area_line_boundary_end_to_end(tmp_path, final_out, stub_judging):
    rows = [("x_600", 1, "after", "OK", AREA), ("x_599", 1, "after", "OK", AREA - 1), ("n_1", 0, "after", "NG", 0)]
    folder = write_new_folder(tmp_path / "new", rows=rows)
    text = sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    got = {(r["model"], r["seed"], r["scene"]): r for r in sc.read_new_rows(final_out / sc.NEW_ROWS_FILE)}
    for k in ("small", "dino_seg"):
        for s in "012":
            assert got[(k, s, "x_600")]["judged"] == "1" and got[(k, s, "x_600")]["largest"] == str(AREA)
            assert got[(k, s, "x_599")]["judged"] == "0" and got[(k, s, "x_599")]["largest"] == str(AREA - 1)
    # dino_seg 每个种子漏 1 张，prog 一张 NG 都没有：C2 不过
    assert PLAN_C2_FAIL in text


def _new_row(model, seed, scene, lifted, note, judged=0, largest="", prob="", no_crop=0):
    return dict(model=model, seed=str(seed), scene=scene, day="d9", lifted=str(lifted), note=note, judged=str(judged), prob=prob,
                largest=str(largest), lc_x="11" if largest else "", lc_y="22" if largest else "", no_crop=str(no_crop))


def _new_report(scenes, judge, prog=None, seeds=("0", "1", "2"), area=AREA):
    """scenes: [(画面, 起来了, note)]；judge(模型, 种子, 画面, 起来了) -> 判成起来了没有；prog 不给就照起来了没有判。"""
    rows = []
    for name, lifted, note in scenes:
        p = lifted if prog is None else prog(name, lifted)
        rows.append(_new_row("prog", "", name, lifted, note, judged=int(p)))
        for k in sc.FINAL_MODELS:
            for s in seeds:
                j = int(judge(k, s, name, lifted))
                if k in sc.SEG_MODELS:
                    rows.append(_new_row(k, s, name, lifted, note, judged=j, largest=(area + 50) if j else 40))
                else:
                    rows.append(_new_row(k, s, name, lifted, note, judged=j, prob="0.9" if j else "0.1"))
    meta = dict(area_min=area, scenes_folder="x", sha256_file="y/new.sha256", sha256_file_sha256="0" * 64, files_checked=9,
                models=["dino_seg_s0_all.pt"], device="cpu", final_device="cpu", n_train=73, program_only=[])
    return sc.new_report_text(meta, rows)


SCENES = [("na1", 0, "after"), ("na2", 0, "after"), ("nb1", 0, "before"), ("nb2", 0, "before"),
          ("la1", 1, "after"), ("lb1", 1, "before prog_ng"), ("lb2", 1, "before"), ("o1", 0, "other"), ("o2", 1, "other")]


def test_new_report_counts_and_lines_pass():
    text = _new_report(SCENES, lambda k, s, n, lifted: lifted)
    first = text.splitlines()[1]
    # 三个数先报；other 不进 N0、N1
    assert "N0 = 4" in first and "N0a = 2" in first and "N1 = 3" in first
    a2 = text[text.index("A2 错的方向"):text.index("C2 认得出")]
    assert "吸过以后没起来 2 张里判错 0 张（大约不超过 3 ÷ 2 = 150%）" in a2 and "吸之前（before）没起来 2 张里判错 0 张" in a2
    assert "张数太少，说明不了防错放" in a2 and "等于没验" not in text
    assert PLAN_BOTH in text and "张数太少，说明不了防错放" in text[text.index("  结论"):text.index("二、")] and PLAN_A2_FAIL not in text and PLAN_C2_FAIL not in text
    assert "旧的 300 线" in text and "≥3000" in text and "≥7000" in text and "≥15000" in text and "≥30000" in text
    assert "other" in text[text.index("六、"):] and "o1" in text[text.index("六、"):]
    assert sc.BEFORE_NOTE in text and sc.NEW_PROG_NOTE in text
    assert f"不是方案先定的 {sc.AREA_MIN_NEW}" in text  # 测试用的面积线不是 15000：提醒数不能引用
    assert f"不是方案先定的" not in _new_report(SCENES, lambda k, s, n, lifted: lifted, area=sc.AREA_MIN_NEW)


def test_new_report_a2_fails_and_lists_wrong_ones():
    text = _new_report(SCENES, lambda k, s, n, lifted: lifted or (n == "na2" and k == "dino_seg" and s == "1"))
    a2 = text[text.index("A2 错的方向"):text.index("C2 认得出")]
    assert "种子 1：吸过以后没起来 2 张里判错 1 张" in a2 and "没过" in a2
    assert f"种子 1 na2（最大一块 {AREA + 50} 平方像素，中心 (11, 22)）" in a2
    assert "张数太少" not in a2
    assert PLAN_A2_FAIL in text and PLAN_BOTH not in text
    # other 判错不进线
    text = _new_report(SCENES, lambda k, s, n, lifted: lifted or n == "o1")
    assert PLAN_BOTH in text


def test_new_report_c2_compares_with_prog_ng():
    # prog 在 N1 上判 NG 1 张（lb1）；dino_seg 种子 2 漏 2 张：C2 不过
    prog = lambda n, lifted: lifted and n != "lb1"  # noqa: E731
    text = _new_report(SCENES, lambda k, s, n, lifted: lifted and not (k == "dino_seg" and s == "2" and n in ("lb1", "lb2")), prog=prog)
    c2 = text[text.index("C2 认得出"):text.index("结论")]
    assert "prog：判 NG 1 张" in c2 and "种子 2：判成没起来 2 张" in c2
    assert PLAN_C2_FAIL in text
    # 只漏 1 张：≤ 1，过
    text = _new_report(SCENES, lambda k, s, n, lifted: lifted and not (k == "dino_seg" and n == "lb2"), prog=prog)
    assert PLAN_BOTH in text


def test_new_report_no_after_pictures_means_not_tested():
    scenes = [s for s in SCENES if not (s[2] == "after" and s[1] == 0)]
    text = _new_report(scenes, lambda k, s, n, lifted: lifted)
    assert "N0a = 0" in text.splitlines()[1]
    a2 = text[text.index("A2 错的方向"):text.index("C2 认得出")]
    assert "这一条等于没验" in a2
    concl = text[text.index("  结论"):].splitlines()
    assert "N0a = 0：这一条等于没验。" in [c.strip() for c in concl] and "仅供参考（A2 没有验到）：" + PLAN_BOTH in [c.strip() for c in concl]
    assert PLAN_BOTH not in "\n".join(c for c in concl if "仅供参考" not in c)
    text = _new_report(scenes, lambda k, s, n, lifted: lifted or (n == "nb1" and k == "dino_seg"))
    concl = [c.strip() for c in text[text.index("  结论"):].splitlines()]
    assert "N0a = 0：这一条等于没验。" in concl and "仅供参考（A2 没有验到）：" + PLAN_A2_FAIL in concl


def test_new_report_missing_seed_gives_no_verdict():
    text = _new_report(SCENES, lambda k, s, n, lifted: lifted, seeds=("0", "1"))
    assert "缺 dino_seg 种子 2" in text and "不下结论" in text
    for sentence in (PLAN_A2_FAIL, PLAN_C2_FAIL, PLAN_BOTH):
        assert sentence not in text


def test_report_only_rewrites_from_rows_without_models_or_images(tmp_path, final_out, stub_judging, monkeypatch):
    folder = write_new_folder(tmp_path / "new")
    with pytest.raises(ValueError, match="先跑 score"):
        sc.run_score(folder, final_out, report_only=True)
    text = sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    (final_out / sc.NEW_REPORT_FILE).write_text("旧的", encoding="utf-8")
    for name in ("load_model", "make_backbone", "read_crop", "layer_prob", "cls_prob", "check_sha256"):
        monkeypatch.setattr(sc, name, lambda *a, **k: pytest.fail("--report-only 不读模型、不读图"))
    shutil.rmtree(folder)
    assert sc.main(["score", str(folder), "--out", str(final_out), "--report-only"]) == 0
    assert (final_out / sc.NEW_REPORT_FILE).read_text(encoding="utf-8-sig") == text
    # 面积线和打分时的不一样：拒绝（只能按打分时的线重写）
    assert sc.main(["score", str(folder), "--out", str(final_out), "--report-only", "--area-min", "500"]) == 2


@pytest.mark.parametrize("rows, locked, what", [
    ([("a", 1, "", "OK", 900)], (), "正好一个"),
    ([("a", 1, "before after", "OK", 900)], (), "正好一个"),
    ([("a", 1, "hand", "OK", 900)], (), "正好一个"),
    ([("a", 0, "after prog_ng", "NG", 0)], (), "prog_ng"),
    ([("a", 1, "after", "OK", 900)], ("a",), "locked"),
])
def test_score_validates_notes_and_locked(tmp_path, final_out, stub_judging, rows, locked, what):
    folder = write_new_folder(tmp_path / "new", rows=rows, locked=locked)
    with pytest.raises(ValueError, match=what):
        sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    assert not (final_out / sc.NEW_ROWS_FILE).exists()


def test_score_refuses_training_names_missing_models_and_program_gaps(tmp_path, final_out, stub_judging, monkeypatch):
    # 新图和训练用的图同名：拒绝
    folder = write_new_folder(tmp_path / "n1", rows=[("a1", 1, "after", "OK", 900)])
    with pytest.raises(ValueError, match="训练"):
        sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    # program.csv 缺一张：拒绝；多出来的（不进这一轮的图）列进报告
    folder = write_new_folder(tmp_path / "n2")
    (folder / "program.csv").write_text("scene,verdict,area,cx,cy\nn_a1,NG,,,\n", encoding="utf-8")
    write_sha(folder)
    with pytest.raises(ValueError, match="program.csv"):
        sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    # run.json 记着的模型少了一个文件：拒绝，什么都不读
    (final_out / "models" / "res18_s1_all.pt").rename(final_out / "res18_s1_all.pt.bak")
    loaded = spy_loads(monkeypatch)
    folder = write_new_folder(tmp_path / "n3")
    with pytest.raises(ValueError, match="res18/1/all"):
        sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    assert loaded == [] and not (final_out / sc.NEW_ROWS_FILE).exists()
    (final_out / "res18_s1_all.pt.bak").rename(final_out / "models" / "res18_s1_all.pt")
    folder = write_new_folder(tmp_path / "n4", extra_prog=("doubt_1",))
    text = sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    assert "doubt_1" in text[text.index("八、"):]
    # 第一轮的文件夹不是 final 的：score 拒绝
    with pytest.raises(ValueError, match="final"):
        sc.run_score(folder, _trained_seg(tmp_path / "t"), area_min=AREA, allow_other_area=True)


def test_round_one_report_still_uses_300(tmp_path):
    assert sc.AREA_MIN == 300
    rows = [_row("dino_seg", s, n, v, judged=int(v["lifted"]), largest=400 * v["lifted"]) for s in sc.REQUIRED_SEEDS for n, v in _info().items()]
    res = sc.Results(_info(), rows)
    assert sc.line_a(res)[0] is True
    assert sc.judged(rows[-1], sc.AREA_MIN) and not sc.judged(rows[-1], sc.AREA_MIN_NEW)
    out = _trained_seg(tmp_path)
    assert "最大一块 ≥ 300 平方像素" in sc.run_report(out)


def test_cli_final_and_score(tmp_path, monkeypatch, stub_judging):
    folder = write_folder(tmp_path / "s")
    monkeypatch.setattr(sc, "default_settings", lambda pretrained=True: tiny())
    out = tmp_path / "final"
    assert sc.main(["final", str(folder), "--out", str(out), "--seeds", "0", "0"]) == 2
    assert sc.main(["final", str(folder), "--out", str(out), "--models", "small", "dino_seg", "--seeds", "0"]) == 0
    new = write_new_folder(tmp_path / "new")
    # *** 只有两种模型、一个种子：拒绝（只打一次分，不能花在不全的模型上） ***
    assert sc.main(["score", str(new), "--out", str(out), "--area-min", str(AREA), "--allow-other-area"]) == 2
    assert not (out / sc.NEW_ROWS_FILE).exists()
    assert sc.main(["final", str(folder), "--out", str(out)]) == 0
    assert sc.main(["score", str(new), "--out", str(out), "--sha256", str(tmp_path / "nope.sha256")]) == 2
    # 面积线不是 15000、又没写 --allow-other-area：拒绝
    assert sc.main(["score", str(new), "--out", str(out), "--area-min", str(AREA)]) == 2
    assert sc.main(["score", str(new), "--out", str(out), "--area-min", str(AREA), "--allow-other-area", "--device", "cpu"]) == 0
    text = (out / sc.NEW_REPORT_FILE).read_text(encoding="utf-8-sig")
    assert f"≥ {AREA} 平方像素" in text and "不能引用" in text and PLAN_BOTH in text
    assert sc.main(["score", str(new), "--out", str(out)]) == 2
    rows = sc.read_new_rows(out / sc.NEW_ROWS_FILE)
    assert {r["model"] for r in rows} == {"prog"} | set(sc.FINAL_MODELS)


def test_score_refuses_settings_other_than_the_plan(tmp_path, final_out):
    folder = write_new_folder(tmp_path / "new")
    with pytest.raises(ValueError, match="设置"):
        sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    assert not (final_out / sc.NEW_ROWS_FILE).exists()


def test_score_refuses_partial_model_sets(tmp_path, final_out, stub_judging):
    folder = write_new_folder(tmp_path / "new")
    run = sc.read_run(final_out)
    for key, value in (("models", ["small", "res18", "dino_cls"]), ("seeds", [0, 1])):
        sc.write_run(final_out, dict(run, **{key: value}))
        with pytest.raises(ValueError, match=key):
            sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    sc.write_run(final_out, run)
    assert not (final_out / sc.NEW_ROWS_FILE).exists()


def test_score_refuses_other_area_without_flag(tmp_path, final_out, stub_judging):
    folder = write_new_folder(tmp_path / "new")
    with pytest.raises(ValueError, match="allow-other-area"):
        sc.run_score(folder, final_out, area_min=AREA)
    assert not (final_out / sc.NEW_ROWS_FILE).exists()


@pytest.mark.parametrize("case, what", [("undeclared", "no_crop"), ("declared_but_there", "no_crop"), ("stray_png", "scenes.csv")])
def test_no_crop_must_be_declared(tmp_path, final_out, stub_judging, case, what):
    if case == "undeclared":
        folder = write_new_folder(tmp_path / "new")
        (folder / "l_a1.png").unlink()
    elif case == "declared_but_there":
        folder = write_new_folder(tmp_path / "new", no_crop=("l_a1",))
        cv2.imwrite(str(folder / "l_a1.png"), bright_block(900))
    else:
        folder = write_new_folder(tmp_path / "new")
        cv2.imwrite(str(folder / "zz.png"), bright_block(900))
    write_sha(folder)
    with pytest.raises(ValueError, match=what):
        sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    assert not (final_out / sc.NEW_ROWS_FILE).exists()


def test_lines_show_no_crop_counts_and_bound_on_scored(tmp_path, final_out, stub_judging):
    folder = write_new_folder(tmp_path / "new", no_crop=("n_a1", "l_a1"))
    text = sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    a2 = text[text.index("A2 错的方向"):text.index("C2 认得出")]
    assert "吸过以后裁不出来的 1 张" in a2 and "吸之前裁不出来的 0 张" in a2
    assert "吸过以后没起来 2 张里判错 0 张（大约不超过 3 ÷ 2 = 150%；只算裁得出来的 1 张：3 ÷ 1 = 300%）" in a2
    c2 = text[text.index("C2 认得出"):text.index("  结论")]
    assert "裁不出来的 1 张" in c2


def test_final_then_score_with_real_models(tmp_path, final_out, monkeypatch):
    """不换读数：final（小设置）训练好的真模型给新图打分，整个走一遍。"""
    monkeypatch.setattr(sc, "default_settings", lambda pretrained=True: tiny())
    folder = write_new_folder(tmp_path / "new", no_crop=("o_1",))
    text = sc.run_score(folder, final_out, area_min=AREA, allow_other_area=True)
    rows = sc.read_new_rows(final_out / sc.NEW_ROWS_FILE)
    assert len(rows) == (1 + 4 * 3) * len(NEW_ROWS)
    cls = [r for r in rows if r["model"] in sc.CLS_MODELS and r["no_crop"] == "0"]
    assert all(0.0 <= float(r["prob"]) <= 1.0 for r in cls)
    seg = [r for r in rows if r["model"] in sc.SEG_MODELS and r["no_crop"] == "0"]
    assert all(r["judged"] == str(int(int(r["largest"]) >= AREA)) for r in seg)
    assert "一、先写下的线" in text and "  结论" in text
