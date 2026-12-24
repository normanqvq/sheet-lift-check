"""区域标注（scripts/train/regions.py）：多边形变成类别图、读标注文件、按类别取小块。只用合成画面。"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
sys.path.insert(0, str(ROOT / "tests"))

import regions as rg  # noqa: E402
from corner_world import Scene, render, render_labels  # noqa: E402


def _square(label, x0, y0, x1, y1):
    return {"label": label, "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def _write(tmp_path, data):
    p = tmp_path / "一个画面.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return p


# ======== 类别 ======== #


def test_class_numbers_are_the_positions_in_classes():
    assert rg.CLASSES == ("film", "lit", "black", "blur", "white")
    assert rg.IGNORE == 255


# ======== 多边形变成类别图 ======== #


def test_rasterize_two_separate_rectangles():
    labels = rg.rasterize([_square("film", 10, 10, 29, 29), _square("black", 40, 10, 59, 29)], (60, 80))
    assert labels.shape == (60, 80) and labels.dtype == np.uint8
    assert (labels[10:30, 10:30] == 0).all()
    assert (labels[10:30, 40:60] == 2).all()
    assert labels[5, 5] == 255 and labels[20, 35] == 255
    assert int((labels != 255).sum()) == 2 * 20 * 20


def test_rasterize_marks_overlap_as_unlabelled():
    labels = rg.rasterize([_square("film", 10, 10, 39, 39), _square("lit", 30, 10, 59, 39)], (60, 80))
    assert (labels[10:40, 30:40] == 255).all()  # 两块都盖到的地方不算任何一类
    assert (labels[10:40, 10:30] == 0).all()
    assert (labels[10:40, 40:60] == 1).all()


def test_rasterize_clips_polygons_that_leave_the_picture():
    labels = rg.rasterize([_square("white", -20, -20, 9, 9)], (30, 30))
    assert (labels[0:10, 0:10] == 4).all()
    assert int((labels != 255).sum()) == 100


# ======== 读标注文件 ======== #


def test_load_regions_reads_a_valid_file(tmp_path):
    data = {"image": "a.bmp", "by": "first", "regions": [_square("film", 0, 0, 10, 10)]}
    got = rg.load_regions(_write(tmp_path, data))
    assert got["image"] == "a.bmp" and got["by"] == "first"
    assert got["regions"][0]["label"] == "film"


@pytest.mark.parametrize(
    "broken, word",
    [
        ({"image": "a.bmp", "by": "first", "regions": [_square("glass", 0, 0, 10, 10)]}, "glass"),
        ({"image": "a.bmp", "by": "first", "regions": [{"label": "film", "polygon": [[0, 0], [5, 5]]}]}, "3"),
        ({"image": "a.bmp", "by": "first", "regions": [{"label": "film", "polygon": [[0, 0], [5, "x"], [9, 9]]}]}, "数"),
        ({"image": "a.bmp", "by": "first", "regions": [{"label": "film", "polygon": [[0, 0], [5], [9, 9]]}]}, "数"),
        ({"image": "a.bmp", "by": "someone", "regions": []}, "by"),
        ({"by": "first", "regions": []}, "image"),
        ({"image": "a.bmp", "by": "first"}, "regions"),
        ({"image": "a.bmp", "by": "first", "regions": [{"polygon": [[0, 0], [5, 5], [9, 9]]}]}, "label"),
        ({"image": "a.bmp", "by": "first", "regions": [_square("film", 0, 0, 10, 10)], "extra": 1}, "extra"),
        ([1, 2], "对象"),
    ],
)
def test_load_regions_rejects_broken_files(tmp_path, broken, word):
    with pytest.raises(ValueError) as err:
        rg.load_regions(_write(tmp_path, broken))
    assert word in str(err.value)


def test_load_regions_rejects_a_file_that_is_not_json(tmp_path):
    p = tmp_path / "坏的.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        rg.load_regions(p)


def test_load_regions_rejects_true_as_a_coordinate(tmp_path):
    data = {"image": "a.bmp", "by": "checked", "regions": [{"label": "film", "polygon": [[0, 0], [True, 5], [9, 9]]}]}
    with pytest.raises(ValueError):
        rg.load_regions(_write(tmp_path, data))


# ======== 核对用的涂色图 ======== #


def test_overlay_tints_labelled_pixels_only():
    img = np.full((40, 60), 100, np.uint8)
    labels = rg.rasterize([_square("film", 0, 0, 19, 19), _square("lit", 30, 0, 49, 19)], img.shape)
    out = rg.overlay(img, labels)
    assert out.shape == (40, 60, 3) and out.dtype == np.uint8
    assert (out[30, 30] == 100).all()  # 没标的地方原样
    assert not (out[5, 5] == 100).all()
    assert not np.array_equal(out[5, 5], out[5, 35])  # 两类颜色不同


# ======== 按类别取小块 ======== #


def test_sample_patches_centres_carry_the_returned_class():
    scene = Scene(band_left=80, band_top=60, layer="mixed")
    img, labels = render(scene), render_labels(scene)
    patches, classes, centres = rg.sample_patches(img, labels, size=32, per_class=50, seed=0, with_centres=True)
    assert patches.shape == (len(classes), 32, 32) and patches.dtype == np.uint8
    assert classes.dtype == np.int64
    present = set(classes.tolist())
    assert present == {0, 1, 2, 4}  # 膜、料层（有纹）、黑、白；这个画面里没有虚影
    for c in present:
        assert int((classes == c).sum()) == 50
    for patch, c, (x, y) in zip(patches, classes, centres):
        assert labels[y, x] == c
        assert np.array_equal(patch, img[y - 16 : y + 16, x - 16 : x + 16])
        block = labels[y - 16 : y + 16, x - 16 : x + 16]
        assert (block == c).mean() >= 0.8


def test_sample_patches_same_seed_same_result():
    scene = Scene(band_left=80, band_top=60, layer="mixed")
    img, labels = render(scene), render_labels(scene)
    a = rg.sample_patches(img, labels, per_class=30, seed=5)
    b = rg.sample_patches(img, labels, per_class=30, seed=5)
    c = rg.sample_patches(img, labels, per_class=30, seed=6)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])


def test_sample_patches_takes_everything_when_a_class_is_small():
    img = np.zeros((100, 100), np.uint8)
    labels = rg.rasterize([_square("film", 20, 20, 59, 59)], img.shape)
    patches, classes = rg.sample_patches(img, labels, size=32, per_class=10_000, seed=0)
    # 40×40 的一块里，32×32 的小块至少 80% 落在里面的中心有限；全拿走，不重复。
    assert 0 < len(classes) < 10_000 and (classes == 0).all()


def test_sample_patches_returns_empty_arrays_when_nothing_is_labelled():
    img = np.zeros((100, 100), np.uint8)
    patches, classes = rg.sample_patches(img, np.full(img.shape, 255, np.uint8))
    assert patches.shape == (0, 32, 32) and classes.shape == (0,)


def test_sample_patches_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        rg.sample_patches(np.zeros((10, 10), np.uint8), np.zeros((10, 11), np.uint8))


# ======== 合成画面的类别图 ======== #


def test_render_labels_matches_what_render_drew():
    scene = Scene(band_left=80, band_top=60, layer="dark", cup=True)
    img, labels = render(scene), render_labels(scene)
    assert labels.shape == img.shape and labels.dtype == np.uint8
    assert labels[950, 1400] == rg.CLASSES.index("film")
    assert labels[900, 1180] == rg.CLASSES.index("black")  # 背光的料层，和夹具一样黑
    assert labels[700, 1050] == rg.CLASSES.index("black")  # 夹具
    assert labels[1250, 1050] == rg.CLASSES.index("white")
    cx, cy = scene.corner
    assert labels[int(cy + 90), int(cx + 90)] == rg.CLASSES.index("blur")  # 吸盘的中间
    # 沿上边 900 像素处已经过了露出料层的那一段（band_len 700），边上是暗线。
    on_line = int(cy + math.tan(math.radians(scene.tilt_top)) * 900 + 3)
    assert labels[on_line, int(cx + 900)] == 255  # 料片边上的暗线不算任何一类
    assert labels[500, 2200] == 255


def test_render_labels_calls_a_textured_layer_lit():
    for layer in ("mixed", "lit"):
        labels = render_labels(Scene(band_left=80, band_top=60, layer=layer))
        assert labels[900, 1180] == rg.CLASSES.index("lit")


def test_render_labels_leaves_the_blurred_fringe_of_the_arm_unlabelled():
    scene = Scene(arm="hose")
    labels = render_labels(scene)
    assert labels[1250, 1200] == rg.CLASSES.index("blur")
    column = labels[1100:1400, 1200]
    assert (column == 255).any()
    assert labels[1000, 1400] == rg.CLASSES.index("film")
