"""认“这一小块是什么”的小网络（scripts/train/train_patches.py）：结构、训练、按画面留出的验证。只用合成画面。"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
sys.path.insert(0, str(ROOT / "tests"))

import regions as rg  # noqa: E402
import train_patches as tp  # noqa: E402
from corner_world import Scene, render_both  # noqa: E402

FILM, LIT, BLACK, BLUR, WHITE = range(5)

# 六个合成画面：平的、沿两条边露出料层（背光 / 带细纹 / 被照亮）、机械手压在边上、吸盘压在角上。
SCENES = {
    "flat": Scene(seed=1),
    "dark": Scene(band_left=80, band_top=60, layer="dark", seed=2),
    "mixed": Scene(band_left=90, band_top=70, layer="mixed", seed=3),
    "lit": Scene(band_left=80, band_top=60, layer="lit", seed=4),
    "arm": Scene(arm="edge", band_left=70, band_top=70, layer="mixed", seed=5),
    "cup": Scene(cup=True, seed=6),
}


@pytest.fixture(scope="module")
def scenes():
    out = []
    for name, scene in SCENES.items():
        img, labels = render_both(scene)
        patches, classes = rg.sample_patches(img, labels, per_class=150, seed=0)
        out.append((name, patches, classes))
    return out


@pytest.fixture(scope="module")
def result(scenes):
    return tp.leave_one_scene_out(scenes, epochs=5, seed=0)


# ======== 网络的结构 ======== #


def test_net_output_is_a_quarter_of_the_input():
    net = tp.build_net()
    for h, w in ((32, 32), (64, 96), (128, 200)):
        assert net(torch.zeros(2, 1, h, w)).shape == (2, 5, h // 4, w // 4)


def test_net_is_small():
    assert sum(p.numel() for p in tp.build_net().parameters()) <= 200_000


def test_net_uses_only_plain_convolutions_and_relu():
    kinds = {type(m) for m in tp.build_net().modules()} - {torch.nn.Sequential}
    assert kinds == {torch.nn.Conv2d, torch.nn.ReLU}
    convs = [m for m in tp.build_net().modules() if isinstance(m, torch.nn.Conv2d)]
    assert [c.out_channels for c in convs] == [16, 32, 32, 5]
    assert all(c.kernel_size == (3, 3) and c.padding == (1, 1) and c.dilation == (1, 1) for c in convs)
    assert sorted(c.stride for c in convs) == [(1, 1), (1, 1), (2, 2), (2, 2)]


# ======== 训练 ======== #


def test_same_seed_gives_the_same_weights(scenes):
    patches = np.concatenate([s[1] for s in scenes[:2]])
    classes = np.concatenate([s[2] for s in scenes[:2]])
    a = tp.train(patches, classes, epochs=2, seed=7)
    b = tp.train(patches, classes, epochs=2, seed=7)
    c = tp.train(patches, classes, epochs=2, seed=8)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    assert any(not torch.equal(pa, pc) for pa, pc in zip(a.parameters(), c.parameters()))


def test_train_rejects_empty_or_mismatched_input():
    with pytest.raises(ValueError):
        tp.train(np.zeros((0, 32, 32), np.uint8), np.zeros((0,), np.int64))
    with pytest.raises(ValueError):
        tp.train(np.zeros((3, 32, 32), np.uint8), np.zeros((2,), np.int64))
    with pytest.raises(ValueError):
        tp.train(np.zeros((3, 32, 32), np.uint8), np.asarray([0, 1, 9], np.int64))


def test_predict_returns_one_class_per_patch(scenes):
    net = tp.train(scenes[0][1], scenes[0][2], epochs=1, seed=0)
    got = tp.predict(net, scenes[0][1])
    assert got.shape == scenes[0][2].shape and got.dtype == np.int64
    assert set(got.tolist()) <= set(range(5))


def test_class_map_is_one_cell_per_four_pixels(scenes):
    net = tp.train(scenes[0][1], scenes[0][2], epochs=1, seed=0)
    got = tp.class_map(net, np.zeros((64, 100), np.uint8))
    assert got.shape == (16, 25) and got.dtype == np.uint8


# ======== 按画面留出的验证 ======== #


def test_held_out_scenes_are_recognised(result):
    total = np.asarray(result["total"])
    assert total.shape == (5, 5)
    recall = total.diagonal() / np.maximum(total.sum(axis=1), 1)
    assert recall[FILM] > 0.9, total
    assert recall[BLACK] > 0.9, total


def test_every_fold_is_reported_with_its_own_confusion(result, scenes):
    assert [f["scene"] for f in result["folds"]] == list(SCENES)
    for fold, (_, _, classes) in zip(result["folds"], scenes):
        confusion = np.asarray(fold["confusion"])
        assert confusion.sum() == len(classes)
        assert confusion.sum(axis=1).tolist() == np.bincount(classes, minlength=5).tolist()
    assert np.array_equal(np.asarray(result["total"]), sum(np.asarray(f["confusion"]) for f in result["folds"]))


def test_counts_are_listed_per_class_and_scene(result, scenes):
    for name, _, classes in scenes:
        assert result["counts"][name] == np.bincount(classes, minlength=5).tolist()


def test_a_class_seen_in_one_scene_only_is_flagged(result):
    # “虚的”在 arm 和 cup 两个画面里都有；整片被照亮的料层和带细纹的都标成 lit，也不止一个画面。
    assert all(f["no_train"] == [] for f in result["folds"])
    patches = np.zeros((40, 32, 32), np.uint8)
    only = [
        ("a", patches, np.asarray([FILM] * 20 + [BLUR] * 20, np.int64)),
        ("b", patches, np.asarray([FILM] * 40, np.int64)),
        ("c", patches, np.asarray([FILM] * 20 + [BLACK] * 20, np.int64)),
    ]
    got = tp.leave_one_scene_out(only, epochs=1, seed=0)
    assert [f["no_train"] for f in got["folds"]] == [[BLUR], [], [BLACK]]


def test_leave_one_scene_out_needs_two_scenes(scenes):
    with pytest.raises(ValueError):
        tp.leave_one_scene_out(scenes[:1], epochs=1)


def test_fold_nets_are_kept_on_request(scenes):
    got = tp.leave_one_scene_out(scenes[:2], epochs=1, seed=0, keep_nets=True)
    assert set(got["nets"]) == {scenes[0][0], scenes[1][0]}
    assert "nets" not in tp.leave_one_scene_out(scenes[:2], epochs=1, seed=0)


# ======== 通过的条件和报告 ======== #


def test_gates_are_computed_from_the_confusion():
    confusion = np.zeros((5, 5), int)
    confusion[FILM] = [90, 4, 2, 4, 0]  # 膜：6% 被认成料层或黑
    confusion[LIT] = [1, 40, 9, 0, 0]
    confusion[BLACK] = [1, 5, 44, 0, 0]  # 料层和黑合在一起 100 个，2 个被认成膜
    confusion[BLUR] = [3, 0, 0, 17, 0]  # 虚的：15% 被认成膜
    gates = tp.gates(confusion)
    assert gates["film_as_layer"] == pytest.approx(0.06)
    assert gates["layer_as_film"] == pytest.approx(0.02)
    assert gates["blur_as_film"] == pytest.approx(0.15)
    assert gates["passed"] is False
    confusion[FILM] = [96, 2, 2, 0, 0]
    confusion[BLUR] = [2, 0, 0, 18, 0]
    assert tp.gates(confusion)["passed"] is True


def test_gates_also_count_the_mistakes_that_push_towards_ok():
    # 判定里模型给的是“料层有多宽”的下限，所以把别的东西认成料层才是朝着判成 OK 的方向错：膜、虚的、白，三样都要看。
    confusion = np.zeros((5, 5), int)
    confusion[FILM] = [100, 0, 0, 0, 0]
    confusion[LIT] = [0, 50, 0, 0, 0]
    confusion[BLACK] = [0, 0, 50, 0, 0]
    confusion[BLUR] = [0, 4, 4, 92, 0]  # 虚的：8% 被认成料层或黑
    confusion[WHITE] = [0, 1, 0, 0, 99]
    gates = tp.gates(confusion)
    assert gates["blur_as_layer"] == pytest.approx(0.08)
    assert gates["white_as_layer"] == pytest.approx(0.01)
    assert gates["passed"] is False
    confusion[BLUR] = [0, 2, 2, 96, 0]
    assert tp.gates(confusion)["passed"] is True
    text = tp.report_text({"folds": [], "counts": {"a": [100, 50, 50, 100, 100]}, "total": confusion.tolist()})
    assert "虚的被认成料层或黑" in text and "白被认成料层或黑" in text


def test_gates_with_a_missing_class_do_not_pass():
    confusion = np.zeros((5, 5), int)
    confusion[FILM, FILM] = 10
    gates = tp.gates(confusion)
    assert gates["layer_as_film"] is None and gates["blur_as_film"] is None
    assert gates["passed"] is False


def test_report_lists_counts_confusion_and_meaningless_folds(result):
    text = tp.report_text(result, header=["合成画面，6 个"])
    assert "合成画面，6 个" in text
    for name in SCENES:
        assert name in text
    for word in ("每类每画面的样本数", "合在一起的混淆矩阵", "设计样本"):
        assert word in text
    assert "film" in text and "blur" in text


def test_report_names_folds_where_a_class_had_no_training_samples():
    patches = np.zeros((40, 32, 32), np.uint8)
    only = [
        ("a", patches, np.asarray([FILM] * 20 + [BLUR] * 20, np.int64)),
        ("b", patches, np.asarray([FILM] * 40, np.int64)),
    ]
    text = tp.report_text(tp.leave_one_scene_out(only, epochs=1, seed=0))
    assert "没有意义" in text and "a" in text and "blur" in text


# ======== 命令行 ======== #


def _write_scene(folder_notes, folder_pictures, name, scene):
    img, labels = render_both(scene)
    cv2.imencode(".png", img)[1].tofile(str(folder_pictures / f"{name}.png"))
    regions = []
    # 把类别图里每一类的最大连通块的外接矩形向里缩一点，当成一个多边形（只为了造一个合法的标注文件）。
    for c, label in enumerate(rg.CLASSES):
        mask = (labels == c).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            continue
        x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
        # 只取确实整块都是这一类的矩形，否则跳过。
        x0, y0, x1, y1 = x + w // 4, y + h // 4, x + 3 * w // 4, y + 3 * h // 4
        if (labels[y0:y1, x0:x1] == c).mean() < 0.99 or min(x1 - x0, y1 - y0) < 48:
            continue
        regions.append({"label": label, "polygon": [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]})
    data = {"image": f"{name}.png", "by": "first", "regions": regions}
    (folder_notes / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


def test_command_line_writes_report_and_model(tmp_path):
    notes, pictures, out = tmp_path / "标注", tmp_path / "图片", tmp_path / "输出"
    notes.mkdir(), pictures.mkdir()
    _write_scene(notes, pictures, "s1", Scene(seed=1))
    _write_scene(notes, pictures, "s2", Scene(seed=2, corner=(1170.0, 640.0)))
    code = tp.main([str(notes), str(pictures), "--out", str(out), "--epochs", "1", "--per-class", "40", "--fold-models"])
    assert code == 0
    raw = (out / "report.txt").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    assert "s1" in text and "s2" in text and "设计样本" in text
    net = tp.build_net()
    net.load_state_dict(torch.load(out / "film.pt", weights_only=True))
    assert (out / "fold_s1.pt").is_file() and (out / "fold_s2.pt").is_file()


def test_command_line_reports_a_missing_picture(tmp_path, capsys):
    notes, pictures = tmp_path / "n", tmp_path / "p"
    notes.mkdir(), pictures.mkdir()
    _write_scene(notes, pictures, "s1", Scene(seed=1))
    (pictures / "s1.png").unlink()
    assert tp.main([str(notes), str(pictures), "--out", str(tmp_path / "o")]) == 2
    assert "s1.png" in capsys.readouterr().err
