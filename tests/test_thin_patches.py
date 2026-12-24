"""薄膜的小网络（scripts/train/thin_patches.py）：标注、取小块、网络、训练时的变动、整组留出的验证、导出。只用合成画面。"""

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

import thin_patches as th  # noqa: E402
from thin_world import ThinScene, render  # noqa: E402

FLAT, CREASE, BARE, OTHER = range(4)


def _rect(label, x0, x1, y0, y1):
    return {"label": label, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


# 三个合成画面：料层露着的一块、皱的膜一块、其余是平贴的膜；料片外面的白背景和一块黑的东西算“别的”。
# 每个画面的灯、亮度、位置都不一样。标注的矩形比画的矩形各缩进 20 个像素。
WORLD = {
    "a": (ThinScene(seed=1, bare=((300, 900, 300, 900),), glare=((1000, 1600, 300, 900),), black=((1700, 2100, 300, 700),)),
          [_rect("bare", 320, 880, 320, 880), _rect("crease", 1020, 1580, 320, 880), _rect("flat", 320, 2200, 1000, 1850),
           _rect("other", 0, 230, 0, 2048), _rect("other", 1720, 2080, 320, 680)]),
    "b": (ThinScene(seed=2, gain=1.2, light_angle=90.0, bare=((1500, 2200, 1100, 1800),), glare=((300, 900, 1100, 1800),),
                    black=((1000, 1400, 1300, 1700),)),
          [_rect("bare", 1520, 2180, 1120, 1780), _rect("crease", 320, 880, 1120, 1780), _rect("flat", 320, 2200, 250, 1000),
           _rect("other", 2270, 2448, 0, 2048), _rect("other", 1020, 1380, 1320, 1680)]),
    "c": (ThinScene(seed=3, gain=0.85, light_ratio=2.0, bare=((300, 1000, 1200, 1850),), glare=((1300, 2200, 250, 800),),
                    black=((1300, 1700, 1300, 1700),)),
          [_rect("bare", 320, 980, 1220, 1830), _rect("crease", 1320, 2180, 270, 780), _rect("flat", 320, 1200, 250, 1100),
           _rect("other", 0, 2448, 1920, 2048), _rect("other", 1320, 1680, 1320, 1680)]),
}


@pytest.fixture(scope="module")
def pictures():
    return {name: render(scene) for name, (scene, _) in WORLD.items()}


@pytest.fixture(scope="module")
def scenes(pictures):
    out = []
    for k, (name, (_, regions)) in enumerate(WORLD.items()):
        img = pictures[name]
        patches, classes, _ = th.sample_patches(img, th.rasterize(regions, img.shape), per_class=120, seed=k)
        out.append((name, patches, classes))
    return out


@pytest.fixture(scope="module")
def result(scenes):
    # 只训练一轮：这个结果只用来查留出验证的结构（哪一折留出谁、各个数加起来对不对），不看认得准不准
    return th.leave_groups_out(scenes, epochs=1, seed=0, keep_nets=True)


@pytest.fixture(scope="module")
def learned(scenes):
    """用画面 b、c 训练 25 轮的网络（没见过画面 a）。"""
    return th.train(np.concatenate([s[1] for s in scenes[1:]]), np.concatenate([s[2] for s in scenes[1:]]), epochs=25, seed=0)


# ======== 标注 ======== #


def test_labels_file_round_trip(tmp_path):
    data = {"image": "a.png", "by": "first", "regions": [_rect("flat", 0, 100, 0, 100)]}
    (tmp_path / "a.json").write_text(json.dumps(data), encoding="utf-8")
    assert th.load_labels(tmp_path / "a.json") == data


@pytest.mark.parametrize("change, word", [
    (lambda d: d.pop("by"), "三项"),
    (lambda d: d.update(extra=1), "三项"),
    (lambda d: d.update(by="someone"), "by"),
    (lambda d: d.update(image=""), "image"),
    (lambda d: d["regions"][0].update(label="film"), "不认识"),
    (lambda d: d["regions"][0].update(polygon=[[0, 0], [1, 1]]), "3 个点"),
    (lambda d: d["regions"][0].update(polygon=[[0, 0], [1, "x"], [2, 2]]), "两个数"),
    (lambda d: d["regions"][0].update(polygon=[[0, 0], [1, float("nan")], [2, 2]]), "两个数"),
    (lambda d: d["regions"][0].pop("label"), "两项"),
    (lambda d: d["regions"][0].update(note="x"), "两项"),
    (lambda d: d.update(regions={}), "列表"),
])
def test_labels_file_errors(tmp_path, change, word):
    data = {"image": "a.png", "by": "first", "regions": [_rect("flat", 0, 100, 0, 100)]}
    change(data)
    (tmp_path / "a.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=word):
        th.load_labels(tmp_path / "a.json")


def test_labels_file_unreadable(tmp_path):
    (tmp_path / "a.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="读不了"):
        th.load_labels(tmp_path / "a.json")
    with pytest.raises(ValueError, match="读不了"):
        th.load_labels(tmp_path / "missing.json")


def test_white_film_class_names_are_refused():
    # 白膜那一套的类别名（film / lit / black / blur / white）拿到这里来必须报错，不能悄悄当成别的类
    for label in ("film", "lit", "black", "blur", "white"):
        with pytest.raises(ValueError, match="不认识"):
            th.check_regions([_rect(label, 0, 10, 0, 10)])


def test_rasterize_marks_overlap_and_unlabelled_as_ignore():
    labels = th.rasterize([_rect("flat", 0, 60, 0, 60), _rect("bare", 40, 100, 0, 60)], (80, 120))
    assert labels[30, 20] == FLAT and labels[30, 80] == BARE
    assert labels[30, 50] == th.IGNORE
    assert labels[70, 20] == th.IGNORE  # 没圈
    assert set(np.unique(labels)) == {FLAT, BARE, th.IGNORE}


def test_overlay_keeps_unlabelled_pixels():
    img = np.full((40, 40), 100, np.uint8)
    labels = th.rasterize([_rect("crease", 0, 20, 0, 40)], img.shape)
    out = th.overlay(img, labels)
    assert out.shape == (40, 40, 3) and (out[:, 30] == 100).all() and not (out[:, 5] == 100).all()
    with pytest.raises(ValueError, match="尺寸"):
        th.overlay(img, labels[:20])


# ======== 取小块 ======== #


def test_sample_patches_come_from_their_region(pictures):
    img = pictures["a"]
    labels = th.rasterize(WORLD["a"][1], img.shape)
    patches, classes, centres = th.sample_patches(img, labels, per_class=50, seed=0)
    assert patches.shape == (200, th.SOURCE, th.SOURCE) and patches.dtype == np.uint8
    assert [int((classes == c).sum()) for c in range(4)] == [50, 50, 50, 50]
    half = th.SOURCE // 2
    for patch, c, (x, y) in zip(patches, classes, centres):
        assert labels[y, x] == c
        assert (patch == img[y - half: y + half, x - half: x + half]).all()
        assert (labels[y - half: y + half, x - half: x + half] == c).mean() >= 0.9 - 1e-6


def test_sample_patches_same_seed_same_patches(pictures):
    img = pictures["a"]
    labels = th.rasterize(WORLD["a"][1], img.shape)
    first = th.sample_patches(img, labels, per_class=30, seed=5)
    again = th.sample_patches(img, labels, per_class=30, seed=5)
    other = th.sample_patches(img, labels, per_class=30, seed=6)
    assert all((a == b).all() for a, b in zip(first, again))
    assert not (first[2] == other[2]).all()


def test_sample_patches_takes_every_eligible_centre_when_few():
    img = np.zeros((200, 200), np.uint8)
    # 82×82 的区域（像素 50 到 131）：中心够条件的只有不多的几个，要一个不漏地全部取走，不重复
    labels = th.rasterize([_rect("flat", 50, 131, 50, 131)], img.shape)
    half = th.SOURCE // 2
    want = {(x, y) for y in range(half, 200 - half + 1) for x in range(half, 200 - half + 1)
            if labels[y, x] == FLAT and (labels[y - half: y + half, x - half: x + half] == FLAT).mean() >= 0.9 - 1e-6}
    patches, classes, centres = th.sample_patches(img, labels, per_class=10_000, seed=0)
    assert 0 < len(want) < 400 and {tuple(int(v) for v in c) for c in centres} == want and len(centres) == len(want)
    # 区域比小块小得多：一个都取不到
    labels = th.rasterize([_rect("flat", 50, 90, 50, 90)], img.shape)
    patches, classes, centres = th.sample_patches(img, labels, per_class=10, seed=0)
    assert patches.shape == (0, th.SOURCE, th.SOURCE) and classes.shape == (0,) and centres.shape == (0, 2)


def test_sample_patches_reaches_both_borders_and_never_leaves_the_picture():
    img = np.zeros((120, 120), np.uint8)
    labels = np.full(img.shape, FLAT, np.uint8)
    _, _, centres = th.sample_patches(img, labels, per_class=10_000, seed=0)
    half = th.SOURCE // 2
    # 中心 40 的小块占像素 0 到 79，中心 80 的占 40 到 119：两头都是合法的，一共 41×41 个
    assert centres.min() == half and centres.max() == 120 - half and len(centres) == 41 * 41


@pytest.mark.parametrize("size", [62, 81])
def test_sample_patches_refuses_bad_size(size):
    img = np.zeros((200, 200), np.uint8)
    with pytest.raises(ValueError, match="边长"):
        th.sample_patches(img, np.full(img.shape, FLAT, np.uint8), size=size)


def test_sample_patches_refuses_mismatched_or_colour_picture():
    with pytest.raises(ValueError, match="单通道"):
        th.sample_patches(np.zeros((200, 200), np.uint8), np.zeros((100, 200), np.uint8))
    with pytest.raises(ValueError, match="单通道"):
        th.sample_patches(np.zeros((200, 200), np.float32), np.zeros((200, 200), np.uint8))


def test_centre_crop():
    patches = np.arange(2 * 80 * 80, dtype=np.int64).reshape(2, 80, 80)
    out = th.centre_crop(patches)
    assert out.shape == (2, 64, 64) and (out == patches[:, 8:72, 8:72]).all()
    with pytest.raises(ValueError, match="还小"):
        th.centre_crop(np.zeros((1, 32, 32), np.uint8))


# ======== 网络 ======== #


def test_net_output_is_a_quarter_of_the_input():
    net = th.build_net().eval()
    with torch.no_grad():
        assert net(torch.zeros(2, 1, 64, 96)).shape == (2, 4, 16, 24)
        assert net(torch.zeros(1, 1, 62, 90)).shape == (1, 4, 16, 23)  # 不是 4 的倍数时向上取整
    assert th.class_map(net, np.zeros((64, 96), np.uint8)).shape == (16, 24)


def test_net_sees_41_pixels_centred_on_4_times_the_cell():
    torch.manual_seed(0)
    net = th.build_net().eval()
    x = torch.rand(1, 1, 128, 128, requires_grad=True)
    net(x)[0, :, 16, 14].abs().sum().backward()
    ys, xs = np.nonzero(x.grad[0, 0].numpy() != 0)
    assert (ys.min(), ys.max()) == (4 * 16 - 20, 4 * 16 + 20)
    assert (xs.min(), xs.max()) == (4 * 14 - 20, 4 * 14 + 20)
    assert ys.max() - ys.min() + 1 == th.FIELD
    # 训练只用正中 2×2 格：它们看到的范围要完全落在 PATCH 里面
    assert th.FIELD + th.STRIDE <= th.PATCH


def test_net_uses_only_layers_opencv_can_read():
    kinds = {type(m).__name__ for m in th.build_net().modules()} - {"Sequential"}
    assert kinds == {"Conv2d", "ReLU"}
    assert all(m.kernel_size == (3, 3) for m in th.build_net().modules() if isinstance(m, torch.nn.Conv2d))


def test_load_net_refuses_other_parameters(tmp_path):
    torch.save(th.build_net().state_dict(), tmp_path / "ok.pt")
    assert isinstance(th.load_net(tmp_path / "ok.pt"), torch.nn.Module)
    torch.save(th.tp.build_net().state_dict(), tmp_path / "white.pt")  # 白膜那个网络的参数
    with pytest.raises(ValueError, match="不是"):
        th.load_net(tmp_path / "white.pt")
    with pytest.raises(ValueError, match="不是"):
        th.load_net(tmp_path / "missing.pt")


# ======== 训练时的变动 ======== #


def _source_batch(n=64, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).integers(20, 200, (n, th.SOURCE, th.SOURCE)).astype(np.float32))


def test_augment_shape_range_and_seed():
    x = _source_batch()
    a = th.augment(x, torch.Generator().manual_seed(1))
    b = th.augment(x, torch.Generator().manual_seed(1))
    c = th.augment(x, torch.Generator().manual_seed(2))
    assert a.shape == (64, th.PATCH, th.PATCH)
    assert float(a.min()) >= 0 and float(a.max()) <= 255
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert x.shape == (64, th.SOURCE, th.SOURCE)  # 输入不动


def test_augment_changes_brightness_within_the_gain_range():
    # 一块均匀的 100：缩放、虚、锐化都不改变它，剩下的只有亮度（0.7 到 1.5）和噪声（平均是 0）
    x = torch.full((400, th.SOURCE, th.SOURCE), 100.0)
    means = th.augment(x, torch.Generator().manual_seed(0)).mean(dim=(1, 2)).numpy()
    assert means.min() >= 100 * th.GAIN[0] - 1.0 and means.max() <= 100 * th.GAIN[1] + 1.0
    assert means.min() < 80 and means.max() > 140  # 两头都真的取到了


def test_refocus_blurs_half_sharpens_a_quarter_and_leaves_the_rest():
    # 棋盘格（两个像素一格）：模糊以后起伏变小，锐化以后变大，不动的逐像素相同
    yy, xx = np.mgrid[0:th.PATCH, 0:th.PATCH]
    board = torch.from_numpy((90 + 40 * ((xx // 2 + yy // 2) % 2)).astype(np.float32))
    x = board[None].repeat(2000, 1, 1)
    out = th.refocus(x, torch.Generator().manual_seed(3))
    inner = slice(8, -8)  # 边上是按最近的像素补的，只看里面
    spread = out[:, inner, inner].std(dim=(1, 2)).numpy()
    base = float(board[inner, inner].std())
    same = (out == x).all(dim=2).all(dim=1).numpy()
    softer, sharper = spread < base - 1e-3, spread > base + 1e-3
    # 一半去模糊，但 σ 小于 0.2 个像素的模糊在这张图上量不出来、有的连浮点数都不变（约占模糊的两成）；四分之一锐化；四分之一不动
    assert 0.33 < softer.mean() < 0.5 and 0.2 < sharper.mean() < 0.3 and 0.2 < same.mean() < 0.4
    assert not (same & (softer | sharper)).any()
    # 最虚的接近 σ 1.0 的模糊，最锐的接近 a = 1.0
    soft1 = float(th.tp.blur_batch(board[None], torch.ones(1))[0, inner, inner].std())
    assert soft1 - 0.5 < spread.min() < soft1 + 2.0
    assert base + 0.9 * (base - soft1) < spread.max() <= base + 1.0 * (base - soft1) + 1e-3
    assert torch.equal(out, th.refocus(x, torch.Generator().manual_seed(3)))


def test_rescale_covers_0p8_to_1p25():
    # 一条横着的亮度坡（每个像素加 1）：缩放以后坡度是 裁的边长 / 64，应该在 51/64 到 80/64 之间，两头都取得到
    ramp = torch.arange(th.SOURCE, dtype=torch.float32)[None, None, :].repeat(500, th.SOURCE, 1)
    out = th.rescale(ramp, torch.Generator().manual_seed(0))
    assert out.shape == (500, th.PATCH, th.PATCH)
    slope = ((out[:, 32, 50] - out[:, 32, 14]) / 36.0).numpy()
    assert slope.min() >= th.SCALE_MIN / th.PATCH - 1e-3 and slope.max() <= th.SOURCE / th.PATCH + 1e-3
    assert slope.min() < 0.82 and slope.max() > 1.22
    # 竖着的方向没有坡
    assert float((out[:, 50, 32] - out[:, 14, 32]).abs().max()) < 1e-3


def _crops(n=800, seed=4):
    """rescale 在两条亮度坡上的结果反推出每个小块裁的方块：(左边界 x0, 上边界 y0, 边长 s)，单位是取来的小块里的像素。"""
    col = torch.arange(th.SOURCE, dtype=torch.float32)
    out_x = th.rescale(col[None, None, :].repeat(n, th.SOURCE, 1), torch.Generator().manual_seed(seed))
    out_y = th.rescale(col[None, :, None].repeat(n, 1, th.SOURCE), torch.Generator().manual_seed(seed))
    side_x = ((out_x[:, 32, 50] - out_x[:, 32, 14]) / 36.0 * th.PATCH).numpy()
    side_y = ((out_y[:, 50, 32] - out_y[:, 14, 32]) / 36.0 * th.PATCH).numpy()
    # 输出的第 j 个像素落在 x0 + (j + 0.5)·s/64 − 0.5；用第 14 个像素往回推（它离边远，不会碰到补的边）
    x0 = out_x[:, 32, 14].numpy() - 14.5 * side_x / th.PATCH + 0.5
    y0 = out_y[:, 14, 32].numpy() - 14.5 * side_y / th.PATCH + 0.5
    return x0, y0, side_x, side_y


def test_rescale_crop_stays_inside_the_source_patch():
    x0, y0, side_x, side_y = _crops()
    assert np.abs(side_x - side_y).max() < 1e-2  # 方块，不是长方形
    assert x0.min() > -1e-2 and y0.min() > -1e-2
    assert (x0 + side_x).max() < th.SOURCE + 1e-2 and (y0 + side_y).max() < th.SOURCE + 1e-2


def test_rescale_crop_position_is_random_in_both_directions():
    x0, y0, side_x, _ = _crops()
    room = th.SOURCE - side_x
    big = room > 10  # 裁得小、有地方可挪的那些
    fx, fy = x0[big] / room[big], y0[big] / room[big]  # 0 是贴着左 / 上边，1 是贴着右 / 下边
    assert fx.min() < 0.05 and fx.max() > 0.95 and fy.min() < 0.05 and fy.max() > 0.95
    assert 0.2 < fx.std() < 0.4 and 0.2 < fy.std() < 0.4
    assert abs(np.corrcoef(fx, fy)[0, 1]) < 0.15  # 两个方向各取各的随机数


def test_augment_adds_the_noise_after_the_gain():
    # 均匀的 100，亮度最多乘到 150，不会拍满：噪声要是加在亮度之前，会被亮度一起放大，最大的标准差是 6 而不是 4
    x = torch.full((600, th.SOURCE, th.SOURCE), 100.0)
    out = th.augment(x, torch.Generator().manual_seed(5))
    spread = out.std(dim=(1, 2)).numpy()
    assert 3.7 < spread.max() < 4.15 and spread.min() < 0.2


def test_augment_clamps_before_the_noise():
    # 均匀的 200，亮度乘 1.3 以上就拍满了：拍满是传感器的事，噪声加在拍满之后，所以拍满的小块里还是看得到噪声（往下的那一半）
    x = torch.full((600, th.SOURCE, th.SOURCE), 200.0)
    out = th.augment(x, torch.Generator().manual_seed(6))
    saturated = out.amax(dim=(1, 2)).numpy() >= 255
    spread = out.std(dim=(1, 2)).numpy()
    assert saturated.mean() > 0.15 and (spread[saturated] > 0.2).mean() > 0.7
    assert float(out.max()) <= 255.0 and float(out.min()) >= 0.0


# ======== 训练和认 ======== #


def test_train_same_seed_same_weights(scenes):
    x = np.concatenate([s[1][:40] for s in scenes])
    y = np.concatenate([s[2][:40] for s in scenes])
    a = th.train(x, y, epochs=1, seed=3)
    b = th.train(x, y, epochs=1, seed=3)
    c = th.train(x, y, epochs=1, seed=4)
    same = [torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values())]
    differ = [not torch.equal(p, q) for p, q in zip(a.state_dict().values(), c.state_dict().values())]
    assert all(same) and any(differ)
    assert not a.training


@pytest.mark.parametrize("x, y, word", [
    (np.zeros((0, 80, 80), np.uint8), np.zeros((0,), np.int64), "没有小块"),
    (np.zeros((4, 80, 80), np.uint8), np.zeros((3,), np.int64), "数目"),
    (np.zeros((4, 80, 80), np.uint8), np.array([0, 1, 2, 4]), "类别号"),
    (np.zeros((4, 64, 64), np.uint8), np.zeros((4,), np.int64), "80×80"),
])
def test_train_refuses_bad_input(x, y, word):
    with pytest.raises(ValueError, match=word):
        th.train(x, y, epochs=1)


def test_train_refuses_zero_epochs():
    with pytest.raises(ValueError, match="epochs"):
        th.train(np.zeros((4, 80, 80), np.uint8), np.zeros((4,), np.int64), epochs=0)


def test_held_out_scene_is_recognised(learned, scenes):
    # 合成画面上：没见过的画面 a，每一类认对的都在八成以上，总的九成以上（实际量到 0.94 到 1.00、总的 0.97）。这只说明管线是通的。
    confusion = th.confusion_of(scenes[0][2], th.predict(learned, th.centre_crop(scenes[0][1])))
    recall = confusion.diagonal() / confusion.sum(axis=1)
    assert confusion.sum() == 480 and recall.min() >= 0.8 and confusion.diagonal().sum() / confusion.sum() >= 0.9, confusion


def test_each_fold_holds_out_one_scene(result):
    assert result["confusion"].sum() == 3 * 4 * 120 and result["skipped"] == 0
    assert [f["group"] for f in result["folds"]] == ["a", "b", "c"]
    assert [f["scenes"] for f in result["folds"]] == [["a"], ["b"], ["c"]]
    assert all(f["confusion"].sum() == 480 and f["untrained"] == [] for f in result["folds"])
    assert all(f["confusion"].sum(axis=1).tolist() == [120] * 4 for f in result["folds"])
    assert sum(f["confusion"] for f in result["folds"]).tolist() == result["confusion"].tolist()
    assert set(result["stress"]) == set(th.STRESS)
    for k in th.STRESS:
        assert result["stress"][k].sum() == result["confusion"].sum()
        assert sum(f["stress"][k] for f in result["folds"]).tolist() == result["stress"][k].tolist()
    # 每一折的网络认留出的那一组，得到的就是这一折的混淆矩阵
    for fold, scene in zip(result["folds"], ("a", "b", "c")):
        assert isinstance(fold["net"], torch.nn.Module)


def test_fold_confusion_is_the_fold_net_on_the_held_out_patches(result, scenes):
    for fold, (name, patches, classes) in zip(result["folds"], scenes):
        again = th.confusion_of(classes, th.predict(fold["net"], th.centre_crop(patches)))
        assert again.tolist() == fold["confusion"].tolist(), name
        blurred = th.confusion_of(classes, th.predict(fold["net"], th.perturb(th.centre_crop(patches), "blur1.0", 0)))
        assert blurred.tolist() == fold["stress"]["blur1.0"].tolist(), name


def test_class_map_agrees_with_the_labels(learned, pictures):
    # 没见过画面 a 的网络，在 a 的整图类别图上：各个区域的中间大多数格子是对的（实际量到 0.93 到 1.00）
    cmap = th.class_map(learned, pictures["a"])
    assert cmap.shape == (512, 612)
    for c, (x0, x1, y0, y1) in ((BARE, (400, 800, 400, 800)), (CREASE, (1100, 1500, 400, 800)), (FLAT, (500, 2000, 1100, 1750)),
                                (OTHER, (40, 200, 200, 1800))):
        part = cmap[y0 // 4: y1 // 4, x0 // 4: x1 // 4]
        assert (part == c).mean() >= 0.8, (th.CLASSES[c], np.bincount(part.ravel(), minlength=4))


# ======== 整组留出 ======== #


def _tiny_scenes(names, classes_of=None):
    rng = np.random.default_rng(0)
    out = []
    for k, name in enumerate(names):
        classes = np.asarray(classes_of[name] if classes_of else [0, 1, 2, 3] * 2, np.int64)
        # 每个画面的小块灰度都在自己的一段里：从灰度就能认出一个小块来自哪个画面
        patches = (rng.integers(0, 10, (len(classes), th.SOURCE, th.SOURCE)) + 20 * k + 10).astype(np.uint8)
        out.append((name, patches, classes))
    return out


def test_training_never_sees_the_held_out_group(monkeypatch):
    scenes = _tiny_scenes(["s0", "s1", "s2", "s3", "s4"])
    groups = {"s0": "left", "s1": "left", "s3": "right", "s4": "right"}  # s2 没写：自己一组
    seen = []

    def fake_train(patches, classes, epochs=20, seed=0, device="cpu", arch="base"):
        seen.append(sorted({int(v) // 20 for v in patches.reshape(len(patches), -1).min(axis=1)}))
        return th.build_net().eval()

    monkeypatch.setattr(th, "train", fake_train)
    result = th.leave_groups_out(scenes, groups, stress=False)
    assert [f["group"] for f in result["folds"]] == ["left", "s2", "right"]
    assert [f["scenes"] for f in result["folds"]] == [["s0", "s1"], ["s2"], ["s3", "s4"]]
    assert seen == [[2, 3, 4], [0, 1, 3, 4], [0, 1, 2]]
    assert result["stress"] == {} and all(f["stress"] == {} for f in result["folds"])
    assert [int(f["confusion"].sum()) for f in result["folds"]] == [16, 8, 16]


def test_class_missing_from_training_is_not_counted(monkeypatch):
    # 只有画面 s1 里有 bare：留出 s1 的那一折，训练里一个 bare 都没有，这些小块不算
    scenes = _tiny_scenes(["s0", "s1", "s2"], {"s0": [0, 1, 3, 3], "s1": [0, 2, 2, 2], "s2": [0, 1, 1, 3]})
    monkeypatch.setattr(th, "train", lambda *a, **k: th.build_net().eval())
    result = th.leave_groups_out(scenes, stress=True)
    assert [f["untrained"] for f in result["folds"]] == [[], [BARE], []]
    assert result["skipped"] == 3
    # 小变动的那几行数的是同一批小块：训练里没有的类同样不算
    for k in th.STRESS:
        assert [int(f["stress"][k].sum()) for f in result["folds"]] == [4, 1, 4]
        assert int(result["stress"][k][BARE].sum()) == 0 and int(result["stress"][k].sum()) == 9
    assert [int(f["confusion"].sum()) for f in result["folds"]] == [4, 1, 4]
    assert int(result["confusion"][BARE].sum()) == 0
    assert "没算进来" in th.report_text(result) and "训练里没有这几类" in th.report_text(result)


def test_leave_groups_out_refuses_one_group_duplicates_and_unknown_scenes():
    scenes = _tiny_scenes(["s0", "s1"])
    with pytest.raises(ValueError, match="至少要两组"):
        th.leave_groups_out(scenes, {"s0": "g", "s1": "g"})
    with pytest.raises(ValueError, match="重复"):
        th.leave_groups_out(scenes + scenes[:1])
    with pytest.raises(ValueError, match="没有标注的画面"):
        th.leave_groups_out(scenes, {"nowhere": "g"})


def test_towards_ok_reads_the_four_cells():
    confusion = np.arange(16).reshape(4, 4)
    assert th.towards_ok(confusion) == {"flat→bare": (2, 6), "flat→crease": (1, 6), "other→bare": (14, 54), "other→crease": (13, 54)}
    assert th.confusion_of([0, 0, 2, 3], [0, 2, 2, 1]).tolist() == [[1, 0, 1, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]]


def test_report_says_there_is_no_pass_line(result):
    text = th.report_text(result, ["表头"])
    assert text.startswith("表头\n")
    assert "不设过关的线" in text and "往 OK 那边错" in text
    for k in th.STRESS:
        assert th.STRESS_NAMES[k] in text
    for name in ("a", "b", "c"):
        assert f"留出 {name}（画面 {name}）" in text
    assert "过关" not in text.replace("不设过关的线", "")


# ======== 小变动 ======== #


def test_perturb_kinds():
    rng = np.random.default_rng(0)
    patches = rng.integers(40, 160, (6, 64, 64)).astype(np.uint8)
    before = patches.copy()
    spread = lambda p: float(np.mean([q.std() for q in p.astype(np.float64)]))
    assert spread(th.perturb(patches, "blur1.0")) < spread(th.perturb(patches, "blur0.5")) < spread(patches)
    assert spread(th.perturb(patches, "sharp1.0")) > spread(patches)
    assert abs(th.perturb(patches, "gain0.7").mean() - 0.7 * patches.mean()) < 1.0
    assert th.perturb(np.full((1, 64, 64), 200, np.uint8), "gain1.5").max() == 255  # 截在 255
    noisy = th.perturb(np.full((2, 64, 64), 100, np.uint8), "noise4", seed=1)
    assert 3.5 < noisy.std() < 4.5 and (noisy == th.perturb(np.full((2, 64, 64), 100, np.uint8), "noise4", seed=1)).all()
    assert (patches == before).all()
    assert th.perturb(np.zeros((0, 64, 64), np.uint8), "blur0.5").shape == (0, 64, 64)
    with pytest.raises(ValueError, match="不认识"):
        th.perturb(patches, "dim0.8")


# ======== 导出 ======== #


def _save_nets(tmp_path, seeds):
    paths = []
    for seed in seeds:
        torch.manual_seed(seed)
        path = tmp_path / f"net{seed}.pt"
        torch.save(th.build_net().state_dict(), path)
        paths.append(path)
    return paths


def test_export_one_net_matches_pytorch(tmp_path):
    (path,) = _save_nets(tmp_path, [1])
    size, digest, worst = th.export_nets([path], tmp_path / "输出" / "thin.onnx")  # 路径里有中文
    assert size == (tmp_path / "输出" / "thin.onnx").stat().st_size and len(digest) == 64 and worst <= th.ONNX_TOL
    dnn = cv2.dnn.readNetFromONNX(np.fromfile(str(tmp_path / "输出" / "thin.onnx"), np.uint8))
    grey = np.random.default_rng(1).integers(0, 256, (200, 240)).astype(np.float32) / 255.0  # 别的尺寸也要能算
    dnn.setInput(grey[None, None])
    with torch.no_grad():
        want = th.load_net(path)(torch.from_numpy(grey)[None, None]).numpy()
    assert np.abs(dnn.forward() - want).max() <= th.ONNX_TOL


def test_export_average_is_the_mean_of_the_softmaxes(tmp_path):
    paths = _save_nets(tmp_path, [1, 2, 3])
    th.export_nets(paths, tmp_path / "avg.onnx")
    dnn = cv2.dnn.readNetFromONNX(np.fromfile(str(tmp_path / "avg.onnx"), np.uint8))
    grey = np.random.default_rng(2).integers(0, 256, (96, 128)).astype(np.float32) / 255.0
    dnn.setInput(grey[None, None])
    got = dnn.forward()[0]
    with torch.no_grad():
        want = np.mean([torch.softmax(th.load_net(p)(torch.from_numpy(grey)[None, None]), dim=1)[0].numpy() for p in paths], axis=0)
    assert got.shape == (4, 24, 32) and np.abs(got - want).max() <= th.ONNX_TOL
    assert np.abs(got.sum(axis=0) - 1.0).max() < 1e-4


def test_export_refusals(tmp_path):
    a, b = _save_nets(tmp_path, [1, 2])
    copy = tmp_path / "copy.pt"
    copy.write_bytes(a.read_bytes())
    with pytest.raises(ValueError, match="onnx"):
        th.export_nets([a], tmp_path / "thin.bin")
    with pytest.raises(ValueError, match="至少"):
        th.export_nets([], tmp_path / "thin.onnx")
    with pytest.raises(ValueError, match="完全一样"):
        th.export_nets([a, b, copy], tmp_path / "thin.onnx")
    with pytest.raises(ValueError, match="不是"):
        th.export_nets([a, tmp_path / "missing.pt"], tmp_path / "thin.onnx")
    onnx_named = tmp_path / "net.onnx"
    onnx_named.write_bytes(a.read_bytes())
    with pytest.raises(ValueError, match="输入"):
        th.export_nets([onnx_named], onnx_named)
    assert onnx_named.read_bytes() == a.read_bytes()  # 没有被覆盖
    assert not (tmp_path / "thin.onnx").exists() and not (tmp_path / "thin.bin").exists()


def test_export_refuses_the_same_weights_saved_twice(tmp_path):
    (a,) = _save_nets(tmp_path, [1])
    again = tmp_path / "again.pt"
    torch.save(th.load_net(a).state_dict(), again)  # 同样的参数另存一次：文件的字节不一定相同
    with pytest.raises(ValueError, match="完全一样"):
        th.export_nets([a, again], tmp_path / "thin.onnx")
    assert not (tmp_path / "thin.onnx").exists()


def test_failed_export_keeps_the_old_file_and_leaves_nothing_behind(tmp_path, monkeypatch):
    (a,) = _save_nets(tmp_path, [1])
    out = tmp_path / "模型" / "thin.onnx"
    th.export_nets([a], out)
    good = out.read_bytes()
    (b,) = _save_nets(tmp_path, [2])
    monkeypatch.setattr(th, "ONNX_TOL", -1.0)  # 让核对一定不过
    with pytest.raises(ValueError, match="相差"):
        th.export_nets([b], out)
    assert out.read_bytes() == good  # 原来那个好的文件还在
    assert sorted(p.name for p in out.parent.iterdir()) == ["thin.onnx"]  # 没有留下临时文件
    with pytest.raises(ValueError, match="相差"):
        th.export_nets([b], tmp_path / "新的" / "thin.onnx")
    assert not (tmp_path / "新的").exists()  # 为这次导出新建的文件夹也不留


def test_check_onnx_catches_a_different_net(tmp_path):
    a, b = _save_nets(tmp_path, [1, 2])
    th.export_nets([a], tmp_path / "a.onnx")
    assert th.check_onnx(tmp_path / "a.onnx", th.load_net(a)) <= th.ONNX_TOL
    with pytest.raises(ValueError, match="相差"):
        th.check_onnx(tmp_path / "a.onnx", th.load_net(b))
    (tmp_path / "bad.onnx").write_bytes(b"not a model")
    with pytest.raises(ValueError, match="读不了"):
        th.check_onnx(tmp_path / "bad.onnx", th.load_net(a))


# ======== 命令行 ======== #


@pytest.fixture(scope="module")
def folders(tmp_path_factory, pictures):
    """三个画面各裁一块 900×700 存成图，标注写成 JSON（坐标换成裁出来的图上的）。"""
    root = tmp_path_factory.mktemp("thin")
    notes, pics = root / "标注", root / "图"
    notes.mkdir()
    pics.mkdir()
    for name in WORLD:
        img = pictures[name][250:950, 250:1150] if name == "a" else pictures[name][1100:1800, 1300:2200] if name == "b" else pictures[name][1150:1850, 250:1150]
        ok, data = cv2.imencode(".png", img)
        data.tofile(str(pics / f"{name}.png"))
        # 每张裁出来的图里：左边一块和右边一块各是什么，由下面三行给出（裁出来的图上的坐标）
        regions = {
            "a": [_rect("bare", 70, 630, 70, 630), _rect("crease", 770, 900, 70, 630), _rect("flat", 70, 900, 660, 700)],
            "b": [_rect("bare", 220, 880, 20, 680), _rect("other", 0, 80, 220, 580)],
            "c": [_rect("bare", 70, 730, 70, 680), _rect("flat", 770, 900, 0, 700)],
        }[name]
        (notes / f"{name}.json").write_text(json.dumps({"image": f"{name}.png", "by": "first", "regions": regions}), encoding="utf-8")
    return root, notes, pics


def test_main_train_writes_report_and_nets(folders, capsys):
    root, notes, pics = folders
    out = root / "输出"
    (root / "groups.csv").write_text("scene,group\na,first\nb,first\n", encoding="utf-8")
    code = th.main(["train", str(notes), str(pics), "--out", str(out), "--per-class", "30", "--epochs", "1",
                    "--groups", str(root / "groups.csv"), "--fold-models"])
    assert code == 0
    raw = (out / "report.txt").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    assert "3 个画面" in text and "留出 first（画面 a、b）" in text and "留出 c（画面 c）" in text
    assert "每个画面取到的小块数" in text
    assert sorted(p.name for p in out.glob("*.pt")) == ["fold_c.pt", "fold_first.pt", "thin.pt"]
    for p in out.glob("*.pt"):
        th.load_net(p)
    assert "写好了" in capsys.readouterr().out
    assert th.main(["export", str(out / "thin.onnx"), str(out / "fold_c.pt"), str(out / "fold_first.pt")]) == 0
    assert (out / "thin.onnx").is_file() and "sha256" in capsys.readouterr().out


def test_main_no_validate_writes_only_the_net(folders):
    root, notes, pics = folders
    out = root / "只训练"
    assert th.main(["train", str(notes), str(pics), "--out", str(out), "--per-class", "20", "--epochs", "1", "--no-validate"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["thin.pt"]


@pytest.mark.parametrize("extra, word", [
    (["--per-class", "0"], "至少是 1"),
    (["--epochs", "0"], "至少是 1"),
    (["--fold-models", "--no-validate"], "不能一起写"),
])
def test_main_refuses_bad_options(folders, capsys, extra, word):
    root, notes, pics = folders
    out = root / "不该有"
    assert th.main(["train", str(notes), str(pics), "--out", str(out)] + extra) == 2
    assert word in capsys.readouterr().err and not out.exists()


def test_main_errors_are_exit_code_2(folders, tmp_path, capsys):
    root, notes, pics = folders
    assert th.main(["train", str(tmp_path), str(pics), "--out", str(tmp_path / "o")]) == 2
    assert "没有标注文件" in capsys.readouterr().err
    assert th.main(["train", str(notes), str(tmp_path), "--out", str(tmp_path / "o")]) == 2
    assert "不在" in capsys.readouterr().err
    (tmp_path / "g.csv").write_text("scene,group\nzzz,g\n", encoding="utf-8")
    assert th.main(["train", str(notes), str(pics), "--out", str(tmp_path / "o"), "--groups", str(tmp_path / "g.csv")]) == 2
    assert "没有标注的画面" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()  # 出错的时候不留下半个输出文件夹
    assert th.main(["export", str(tmp_path / "x.onnx"), str(tmp_path / "missing.pt")]) == 2
    assert "不是" in capsys.readouterr().err


def test_main_refuses_two_label_files_for_one_picture(folders, tmp_path, capsys):
    root, notes, pics = folders
    twice = tmp_path / "标注"
    twice.mkdir()
    for f in notes.glob("*.json"):
        (twice / f.name).write_bytes(f.read_bytes())
    (twice / "a_user.json").write_bytes((notes / "a.json").read_bytes())  # 同一张图片标了两份
    assert th.main(["train", str(twice), str(pics), "--out", str(tmp_path / "o")]) == 2
    assert "同一张图片" in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_main_refuses_the_same_picture_under_two_names(folders, tmp_path, capsys):
    root, notes, pics = folders
    twice, pics2 = tmp_path / "标注", tmp_path / "图"
    twice.mkdir()
    pics2.mkdir()
    for f in notes.glob("*.json"):
        (twice / f.name).write_bytes(f.read_bytes())
    for f in pics.glob("*.png"):
        (pics2 / f.name).write_bytes(f.read_bytes())
    (pics2 / "a_copy.png").write_bytes((pics / "a.png").read_bytes())  # 同一张图片换了个名字
    data = json.loads((notes / "a.json").read_text(encoding="utf-8"))
    data["image"] = "a_copy.png"
    (twice / "a_copy.json").write_text(json.dumps(data), encoding="utf-8")
    assert th.main(["train", str(twice), str(pics2), "--out", str(tmp_path / "o")]) == 2
    assert "内容完全一样" in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_main_refuses_an_output_folder_that_is_not_empty(folders, tmp_path, capsys):
    root, notes, pics = folders
    out = tmp_path / "旧的"
    out.mkdir()
    (out / "report.txt").write_text("上一次的报告", encoding="utf-8")
    assert th.main(["train", str(notes), str(pics), "--out", str(out), "--epochs", "1", "--no-validate"]) == 2
    assert "已经有东西" in capsys.readouterr().err
    assert sorted(p.name for p in out.iterdir()) == ["report.txt"]
    empty = tmp_path / "空的"
    empty.mkdir()  # 空文件夹可以用
    assert th.main(["train", str(notes), str(pics), "--out", str(empty), "--per-class", "20", "--epochs", "1", "--no-validate"]) == 0


def test_main_refuses_before_making_the_folder_when_nothing_can_be_held_out(folders, tmp_path, capsys):
    root, notes, pics = folders
    (tmp_path / "g.csv").write_text("scene,group\na,g\nb,g\nc,g\n", encoding="utf-8")
    assert th.main(["train", str(notes), str(pics), "--out", str(tmp_path / "o"), "--groups", str(tmp_path / "g.csv")]) == 2
    assert "至少要两组" in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_main_refuses_group_names_that_differ_only_by_case(folders, tmp_path, capsys):
    root, notes, pics = folders
    (tmp_path / "g.csv").write_text("scene,group\na,Left\nb,left\n", encoding="utf-8")
    assert th.main(["train", str(notes), str(pics), "--out", str(tmp_path / "o"), "--groups", str(tmp_path / "g.csv"), "--fold-models"]) == 2
    assert "大小写" in capsys.readouterr().err and not (tmp_path / "o").exists()


@pytest.mark.parametrize("device", ["nosuch", "cuda" if not torch.cuda.is_available() else "nosuch2"])
def test_main_refuses_a_device_that_cannot_be_used(folders, tmp_path, capsys, device):
    root, notes, pics = folders
    assert th.main(["train", str(notes), str(pics), "--out", str(tmp_path / "o"), "--device", device]) == 2
    assert "--device" in capsys.readouterr().err and not (tmp_path / "o").exists()
