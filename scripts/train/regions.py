# -*- coding: utf-8 -*-
"""Region labels: polygons on a picture say what an area looks like; they become a class map and training patches.

Needs only numpy and OpenCV. Coordinates are whole-picture pixels.

One JSON per scene (UTF-8):
    {"image": "file name", "by": "first" or "checked",
     "regions": [{"label": "film", "polygon": [[x, y], [x, y], [x, y], ...]}, ...]}

Classes describe what an area LOOKS like, not what it is:
    film   matt, even film
    lit    uncovered layer with visible fine texture
    black  pure black without texture
    blur   out-of-focus parts in front of the sheet
    white  overexposed
Areas that are not clear are not labelled.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

# ======== 常量 ======== #

CLASSES = ("film", "lit", "black", "blur", "white")  # 类别号就是下标
IGNORE = 255  # 类别图里“不标”的值
BY = ("first", "checked")
KEYS = ("image", "by", "regions")
REGION_KEYS = ("label", "polygon")
# 涂色用的颜色（BGR），顺序和 CLASSES 相同：绿、红、蓝、黄、紫。
COLOURS = ((60, 200, 60), (40, 40, 230), (230, 120, 40), (40, 220, 230), (200, 60, 200))

# ======== 读标注文件 ======== #


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def check_regions(regions, where: str = "") -> None:
    """检查 regions 这一项的格式，不对就抛 ValueError（中文说明）。"""
    if not isinstance(regions, list):
        raise ValueError(f"{where}regions 必须是一个列表")
    for i, region in enumerate(regions):
        at = f"{where}第 {i + 1} 个区域："
        if not isinstance(region, dict):
            raise ValueError(f"{at}必须是一个对象")
        for key in REGION_KEYS:
            if key not in region:
                raise ValueError(f"{at}缺少 {key}")
        extra = sorted(set(region) - set(REGION_KEYS))
        if extra:
            raise ValueError(f"{at}有不认识的名字 {extra}")
        if region["label"] not in CLASSES:
            raise ValueError(f"{at}类别 {region['label']!r} 不认识，只能是 {' / '.join(CLASSES)}")
        polygon = region["polygon"]
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise ValueError(f"{at}多边形至少要 3 个点")
        for point in polygon:
            if not isinstance(point, list) or len(point) != 2 or not all(_is_number(v) for v in point):
                raise ValueError(f"{at}多边形的每个点必须是两个数 [x, y]，这里是 {point!r}")


def load_regions(path) -> dict:
    """读一个画面的标注文件，格式不对就抛 ValueError。"""
    path = Path(path)
    where = f"{path.name}："
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"{where}读不了（{err}）") from err
    if not isinstance(data, dict):
        raise ValueError(f"{where}最外层必须是一个对象")
    for key in KEYS:
        if key not in data:
            raise ValueError(f"{where}缺少 {key}")
    extra = sorted(set(data) - set(KEYS))
    if extra:
        raise ValueError(f"{where}有不认识的名字 {extra}")
    if not isinstance(data["image"], str) or not data["image"]:
        raise ValueError(f"{where}image 必须是图片的文件名")
    if data["by"] not in BY:
        raise ValueError(f"{where}by 只能是 {' / '.join(BY)}，这里是 {data['by']!r}")
    check_regions(data["regions"], where)
    return data


# ======== 多边形变成类别图 ======== #


def rasterize(regions: Sequence[dict], shape: Tuple[int, int]) -> np.ndarray:
    """把多边形画成类别图（uint8，`shape` 是 (高, 宽)）。没圈到的地方是 255；两个区域都盖到的地方也是 255。"""
    check_regions(list(regions))
    labels = np.full(shape, IGNORE, np.uint8)
    count = np.zeros(shape, np.uint8)
    for region in regions:
        mask = np.zeros(shape, np.uint8)
        points = np.rint(np.asarray(region["polygon"], np.float64)).astype(np.int32)
        cv2.fillPoly(mask, [points.reshape(-1, 1, 2)], 1)
        labels[mask == 1] = CLASSES.index(region["label"])
        count += mask
    labels[count > 1] = IGNORE
    return labels


def overlay(img: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """把各类半透明地涂在图上（返回 BGR），用来人眼核对圈得对不对。没标的地方保持原样。"""
    if img.shape[:2] != labels.shape:
        raise ValueError(f"图是 {img.shape[:2]}，类别图是 {labels.shape}，尺寸不一样")
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for c, colour in enumerate(COLOURS):
        mask = labels == c
        out[mask] = (0.6 * out[mask] + 0.4 * np.asarray(colour, np.float64)).astype(np.uint8)
    return out


# ======== 取小块 ======== #


def sample_patches(
    img: np.ndarray,
    labels: np.ndarray,
    size: int = 32,
    per_class: int = 2000,
    seed: int = 0,
    purity: float = 0.8,
    with_centres: bool = False,
):
    """每一类随机取最多 `per_class` 个 size×size 的小块，返回 (小块[N, size, size] uint8, 类别[N] int64)。

    小块的中心落在已标的像素上，整个小块里至少 `purity`（默认 80%）的像素和中心是同一类。
    小块占的是 [y - size/2, y + size/2) × [x - size/2, x + size/2)，(x, y) 是中心，整图坐标。
    某一类够条件的中心不到 `per_class` 个时全部取走，不重复取。
    `with_centres=True` 时多返回一项：中心的坐标 [N, 2]（x, y）。
    """
    if img.ndim != 2 or img.shape != labels.shape:
        raise ValueError(f"图是 {img.shape}，类别图是 {labels.shape}，必须是同样尺寸的单通道图")
    half = size // 2
    rng = np.random.default_rng(seed)
    height, width = img.shape
    patches: List[np.ndarray] = []
    classes: List[int] = []
    centres: List[Tuple[int, int]] = []
    for c in range(len(CLASSES)):
        same = (labels == c).astype(np.float32)
        if not same.any():
            continue
        # anchor 取 (half, half)，窗口正好是上面说的那一块。
        share = cv2.boxFilter(same, -1, (size, size), anchor=(half, half), normalize=True, borderType=cv2.BORDER_CONSTANT)
        ok = (same > 0) & (share >= purity - 1e-6)
        ok[:half], ok[height - half :], ok[:, :half], ok[:, width - half :] = False, False, False, False
        ys, xs = np.nonzero(ok)
        if len(ys) == 0:
            continue
        pick = rng.choice(len(ys), size=min(per_class, len(ys)), replace=False)
        pick.sort()
        for i in pick:
            y, x = int(ys[i]), int(xs[i])
            patches.append(img[y - half : y + half, x - half : x + half])
            classes.append(c)
            centres.append((x, y))
    if patches:
        out = (np.stack(patches).astype(np.uint8), np.asarray(classes, np.int64))
    else:
        out = (np.zeros((0, size, size), np.uint8), np.zeros((0,), np.int64))
    if with_centres:
        return out + (np.asarray(centres, np.int64).reshape(-1, 2),)
    return out
