# -*- coding: utf-8 -*-
"""Small patch network for thin transparent film: flat film / creased film / uncovered layer / other.

    python thin_patches.py train <labels> <pictures> --out <folder>
                                 [--per-class 400] [--epochs 20] [--seed 0] [--groups groups.csv] [--fold-models] [--no-validate]
                                 [--device cpu] [--arch base|field]
    python thin_patches.py export <out.onnx> <a.pt> [<b.pt> ...]

Labels are polygons as in regions.py with the classes flat, crease, bare, other. Validation
always leaves out whole groups; pictures of the same sheet or day belong into one group.

Only 3x3 convolutions and ReLU, two of them with stride 2, so OpenCV can run it. Output is one
cell per 4 px. `base` sees 41x41 px around a cell, `field` (dilated) 89x89 px with the same
number of parameters.

*** Numbers measured on the pictures that were used to choose the method describe the design ***
*** sample. They are not an accuracy.                                                        ***
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_onnx as eo  # noqa: E402
import train_patches as tp  # noqa: E402

# ======== 常量 ======== #

CLASSES = ("flat", "crease", "bare", "other")  # 类别号就是下标
FLAT, CREASE, BARE, OTHER = range(4)
N_CLASSES = len(CLASSES)
CLASS_NAMES = {"flat": "平贴的膜", "crease": "皱的膜", "bare": "露出的料层", "other": "别的"}
IGNORE = 255  # 类别图里“不标”的值
BY = ("first", "checked")
KEYS = ("image", "by", "regions")
REGION_KEYS = ("label", "polygon")
# 涂色用的颜色（BGR），顺序和 CLASSES 相同：绿、黄、红、紫。
COLOURS = ((60, 200, 60), (40, 220, 230), (40, 40, 230), (200, 60, 200))

STRIDE = 4  # 输出每一格对应输入的 4 个像素
FIELD = 41  # 每一格看到的范围（像素）：见 build_net
PATCH = 64  # 进网络的小块的边长（像素）
SOURCE = 80  # 从图上取的小块的边长（像素）：比 PATCH 大，留给“缩放”这种变动
BATCH = 128
RATE = 2e-3

# 训练时的变动
SCALE_MIN = 51  # 随机裁的方块最小边长（像素）：51 到 SOURCE 缩成 PATCH，等于画面放大缩小 0.8 到 1.25 倍

# 网络结构。上面的 FIELD / PATCH / SOURCE / SCALE_MIN 是 base 的，留着给原来的调用。
# field 第四到六层是空洞卷积（空洞 2、3、4）：每一格看到 9 + 8 ×（2 + 3 + 4）+ 8 = 89 个像素，参数和 base 一样多。
# *** 凡是用到小块尺寸的地方都要按结构从这里取：field 的网络拿 64 的小块训练，正中的格子看到的大半是补的边，也不报错 ***
ARCHS = {
    "base": {"field": FIELD, "patch": PATCH, "source": SOURCE, "scale_min": SCALE_MIN, "dilations": (1, 1, 1)},
    "field": {"field": 89, "patch": 128, "source": 160, "scale_min": 102, "dilations": (2, 3, 4)},
}
BLUR_MAX = 1.0  # 高斯模糊 σ 的上限（像素）
SHARP_MAX = 1.0  # 锐化的量的上限：原图 + a ×（原图 − σ 1 的模糊）
GAIN = (0.7, 1.5)  # 亮度的倍数
NOISE_MAX = 4.0  # 噪声标准差的上限（灰度级）

# 留出的小块上再做的小变动（只报，不设线）
STRESS = ("blur0.5", "blur1.0", "gain0.7", "gain1.5", "sharp1.0", "noise4")
STRESS_NAMES = {
    "blur0.5": "高斯模糊 σ 0.5 个像素", "blur1.0": "高斯模糊 σ 1.0 个像素", "gain0.7": "亮度 ×0.7", "gain1.5": "亮度 ×1.5",
    "sharp1.0": "锐化 1.0", "noise4": "噪声 4 个灰度级",
}
# *** 往 OK 那边错：规则是“有褶或者有露出的料层才判起来”，这四种认错都是把没起来的往起来了那边推 ***
TOWARDS_OK = ((FLAT, BARE), (FLAT, CREASE), (OTHER, BARE), (OTHER, CREASE))
ONNX_TOL = 1e-4  # 导出的文件用 opencv 算出来和 PyTorch 相差超过这个数就算失败
ONSITE_MARGIN = 24

# ======== 标注 ======== #


def arch_spec(arch: str) -> dict:
    """结构名 -> ARCHS 里的那一行；不认识的抛 ValueError。"""
    if arch not in ARCHS:
        raise ValueError(f"网络结构 {arch!r} 不认识，只能是 {' / '.join(ARCHS)}")
    return ARCHS[arch]


def onsite_warning(arch: str) -> Optional[str]:
    half = arch_spec(arch)["field"] // 2
    if half <= ONSITE_MARGIN:
        return None
    return (f"*** {arch} 的网络每一格看周围 {half} 个像素（半边），现场程序只多取 {ONSITE_MARGIN} 个："
            f"这个文件只能在这里比着用，上现场以前要先把现场的边距改到至少 {half} ***")


def arch_of(net: torch.nn.Module) -> str:
    """网络的结构名（build_net / load_net 记在 net.arch 上）。没有记的抛 ValueError：不猜。"""
    arch = getattr(net, "arch", None)
    if arch not in ARCHS:
        raise ValueError("这个网络没有记下是哪种结构（要用 build_net 或 load_net 做出来的网络）")
    return arch


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


def check_regions(regions, where: str = "") -> None:
    """检查 regions 这一项的格式，不对就抛 ValueError（中文说明）。"""
    if not isinstance(regions, list):
        raise ValueError(f"{where}regions 必须是一个列表")
    for i, region in enumerate(regions):
        at = f"{where}第 {i + 1} 个区域："
        if not isinstance(region, dict):
            raise ValueError(f"{at}必须是一个对象")
        missing = [k for k in REGION_KEYS if k not in region]
        extra = sorted(set(region) - set(REGION_KEYS))
        if missing or extra:
            raise ValueError(f"{at}只能有、也必须有 {list(REGION_KEYS)} 这两项")
        if region["label"] not in CLASSES:
            raise ValueError(f"{at}类别 {region['label']!r} 不认识，只能是 {' / '.join(CLASSES)}")
        polygon = region["polygon"]
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise ValueError(f"{at}polygon 至少要 3 个点")
        for point in polygon:
            if not isinstance(point, list) or len(point) != 2 or not all(_is_number(v) for v in point):
                raise ValueError(f"{at}polygon 里每个点都是 [x, y] 两个数")


def load_labels(path) -> dict:
    """读一个标注文件，格式不对就抛 ValueError。"""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError) as err:
        raise ValueError(f"标注文件 {path.name} 读不了（{err}）") from err
    if not isinstance(data, dict) or sorted(data) != sorted(KEYS):
        raise ValueError(f"标注文件 {path.name}：只能有、也必须有 {list(KEYS)} 这三项")
    if not isinstance(data["image"], str) or not data["image"].strip():
        raise ValueError(f"标注文件 {path.name}：image 应该是图片的文件名")
    if data["by"] not in BY:
        raise ValueError(f"标注文件 {path.name}：by 只能是 {' / '.join(BY)}")
    check_regions(data["regions"], f"标注文件 {path.name}：")
    return data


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


def sample_patches(
    img: np.ndarray, labels: np.ndarray, size: Optional[int] = None, per_class: int = 400, seed: int = 0, purity: float = 0.9,
    arch: str = "base",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每一类随机取最多 `per_class` 个 size×size 的小块，返回 (小块[N, size, size] uint8, 类别[N] int64, 中心[N, 2] 的 x、y)。

    `size` 不写就是这种结构从图上取的边长（base 80、field 160 个像素），不能小于它进网络的边长。

    小块的中心落在已标的像素上，整个小块里至少 `purity`（默认 90%）的像素和中心是同一类。
    小块占的是 [y - size/2, y + size/2) × [x - size/2, x + size/2)，(x, y) 是中心，整图坐标。
    某一类够条件的中心不到 `per_class` 个时全部取走，不重复取。
    """
    spec = arch_spec(arch)
    size = spec["source"] if size is None else size
    if img.ndim != 2 or img.dtype != np.uint8 or img.shape != labels.shape:
        raise ValueError(f"图是 {img.shape}，类别图是 {labels.shape}，必须是同样尺寸的 8 位单通道图")
    if size < spec["patch"] or size % 2:
        raise ValueError(f"小块的边长要是不小于 {spec['patch']} 的偶数")
    half = size // 2
    rng = np.random.default_rng(seed)
    height, width = img.shape
    patches: List[np.ndarray] = []
    classes: List[int] = []
    centres: List[Tuple[int, int]] = []
    for c in range(N_CLASSES):
        same = (labels == c).astype(np.float32)
        if not same.any():
            continue
        # anchor 取 (half, half)，窗口正好是上面说的那一块。
        share = cv2.boxFilter(same, -1, (size, size), anchor=(half, half), normalize=True, borderType=cv2.BORDER_CONSTANT)
        ok = (same > 0) & (share >= purity - 1e-6)
        # 中心 y 的小块占 [y − half, y + half)：y 从 half 到 height − half（含）都放得下
        ok[:half], ok[height - half + 1:], ok[:, :half], ok[:, width - half + 1:] = False, False, False, False
        ys, xs = np.nonzero(ok)
        if len(ys) == 0:
            continue
        pick = rng.choice(len(ys), size=min(per_class, len(ys)), replace=False)
        pick.sort()
        for i in pick:
            y, x = int(ys[i]), int(xs[i])
            patches.append(img[y - half: y + half, x - half: x + half])
            classes.append(c)
            centres.append((x, y))
    if not patches:
        return np.zeros((0, size, size), np.uint8), np.zeros((0,), np.int64), np.zeros((0, 2), np.int64)
    return np.stack(patches).astype(np.uint8), np.asarray(classes, np.int64), np.asarray(centres, np.int64)


def centre_crop(patches: np.ndarray, size: Optional[int] = None, arch: str = "base") -> np.ndarray:
    """每个小块只留正中的 size×size（验证时用：不做任何变动）。`size` 不写就是这种结构进网络的边长（base 64、field 128 个像素）。"""
    spec = arch_spec(arch)
    size = spec["patch"] if size is None else size
    patches = np.asarray(patches)
    a = (patches.shape[1] - size) // 2
    b = (patches.shape[2] - size) // 2
    if a < 0 or b < 0:
        raise ValueError(f"小块是 {patches.shape[1:]}，比要留的 {size} 还小")
    return patches[:, a: a + size, b: b + size]


# ======== 网络 ======== #


def build_net(arch: str = "base") -> torch.nn.Module:
    """七层 3×3 卷积，第二、三层步长为 2，层间 ReLU。输入 [N, 1, H, W]，输出 [N, 4, H/4, W/4]。结构名记在 net.arch 上。

    每一格看到的范围：前三层 9 个像素（1 → 3 → 5 → 9），之后空洞为 d 的一层在步长 4 上再加 8·d 个像素。
    base：后四层空洞都是 1，看到 41 个像素。field：第四到六层空洞 2、3、4（补边 = 空洞，尺寸不变），看到 89 个像素。
    """
    spec = arch_spec(arch)
    conv = torch.nn.Conv2d
    layers: List[torch.nn.Module] = [
        conv(1, 16, 3, padding=1), torch.nn.ReLU(),
        conv(16, 32, 3, stride=2, padding=1), torch.nn.ReLU(),
        conv(32, 32, 3, stride=2, padding=1), torch.nn.ReLU(),
    ]
    for d in spec["dilations"]:
        layers += [conv(32, 32, 3, padding=d, dilation=d), torch.nn.ReLU()]
    layers.append(conv(32, N_CLASSES, 3, padding=1))
    net = torch.nn.Sequential(*layers)
    net.arch = arch
    return net


def _centre_scores(scores: torch.Tensor) -> torch.Tensor:
    """小块正中间 2×2 格的分数取平均。只用中间的格子：它们看到的范围（base 41 + 4、field 89 + 4 个像素）完全落在小块
    （base 64、field 128）以内，不受补零的影响。"""
    h, w = scores.shape[2], scores.shape[3]
    return scores[:, :, h // 2 - 1: h // 2 + 1, w // 2 - 1: w // 2 + 1].mean(dim=(2, 3))


def save_net(net: torch.nn.Module, path) -> None:
    """把网络存成 {"arch": 结构名, "state": 参数}：两种结构的参数形状一样，不写结构就分不出来。"""
    torch.save({"arch": arch_of(net), "state": net.state_dict()}, Path(path))


def load_net(path) -> torch.nn.Module:
    """读一个 thin.pt（这个脚本写出的），返回的网络在 net.arch 上记着结构。不是这个网络的参数就抛 ValueError。

    新的文件是 {"arch", "state"}；早先的文件只有参数（state_dict），一律是 base。
    """
    try:
        data = torch.load(Path(path), map_location="cpu", weights_only=True)
        if isinstance(data, dict) and "arch" in data:
            if sorted(data) != ["arch", "state"] or data["arch"] not in ARCHS:
                raise ValueError(f"只能有 arch、state 两项，arch 只能是 {' / '.join(ARCHS)}")
            net = build_net(data["arch"])
            net.load_state_dict(data["state"])
        else:
            net = build_net("base")
            net.load_state_dict(data)
    except Exception as err:  # 文件不存在、不是模型、不是这个网络的参数，都在这里
        raise ValueError(f"{path} 不是 thin_patches.py 写出的模型参数（{type(err).__name__}: {str(err)[:200]}）") from err
    return net.eval()


# ======== 训练时的变动 ======== #


def rescale(x: torch.Tensor, gen: torch.Generator, arch: str = "base") -> torch.Tensor:
    """[N, source, source] 的小块各随机裁一个边长 scale_min 到 source 的方块（整个方块不出小块），缩成 [N, patch, patch]。

    source / scale_min / patch 按结构取（ARCHS）：base 80 / 51 / 64，field 160 / 102 / 128 个像素。
    """
    spec = arch_spec(arch)
    n, side = x.shape[0], x.shape[1]
    if x.ndim != 3 or side != spec["source"] or x.shape[2] != side:
        raise ValueError(f"{arch} 的小块应该是 {spec['source']}×{spec['source']}，这里是 {tuple(x.shape[1:])}")
    patch = spec["patch"]
    scale = torch.randint(spec["scale_min"], side + 1, (n,), generator=gen).to(x.dtype) / side
    # 归一化坐标里小块是 [-1, 1]：方块的半边长是 scale，中心最多能偏 1 − scale
    shift = (1.0 - scale)[:, None] * (2.0 * torch.rand(n, 2, generator=gen) - 1.0)
    theta = torch.zeros(n, 2, 3, dtype=x.dtype)
    theta[:, 0, 0], theta[:, 1, 1] = scale, scale
    theta[:, 0, 2], theta[:, 1, 2] = shift[:, 0], shift[:, 1]
    grid = torch.nn.functional.affine_grid(theta, (n, 1, patch, patch), align_corners=False)
    return torch.nn.functional.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]


def refocus(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """一批小块 [N, H, W]：一半做高斯模糊（σ 0 到 BLUR_MAX），四分之一锐化（原图 + a ×（原图 − σ 1 的模糊），a 0 到 SHARP_MAX），其余不动。"""
    n = x.shape[0]
    kind = torch.rand(n, generator=gen)
    amount = torch.rand(n, generator=gen)
    zero = torch.zeros(n, dtype=x.dtype)
    out = tp.blur_batch(x, torch.where(kind < 0.5, BLUR_MAX * amount.to(x.dtype), zero))
    sharp = (kind >= 0.5) & (kind < 0.75)
    if bool(sharp.any()):
        soft = tp.blur_batch(x, torch.where(sharp, torch.ones(n, dtype=x.dtype), zero))
        out = out + torch.where(sharp, SHARP_MAX * amount.to(x.dtype), zero)[:, None, None] * (x - soft)
    return out


def augment(x: torch.Tensor, gen: torch.Generator, arch: str = "base") -> torch.Tensor:
    """一批取来的小块 [N, source, source]（float，灰度 0 到 255）各做一次随机变动，返回 [N, patch, patch]（0 到 255）。尺寸按结构取。

    顺序：缩放（rescale）→ 虚或者锐化（refocus）→ 亮度 → 噪声。
    虚和锐化是镜头的事，亮度是灯和曝光的事，噪声是相机的事，所以按这个顺序；拍满（截在 255）放在亮度之后。
    随机数只从 `gen` 取：同一个种子两次的结果相同。
    """
    n = x.shape[0]
    x = refocus(rescale(x, gen, arch), gen)
    x = (x * (GAIN[0] + (GAIN[1] - GAIN[0]) * torch.rand(n, 1, 1, generator=gen))).clamp(0, 255)
    x = x + NOISE_MAX * torch.rand(n, 1, 1, generator=gen) * torch.randn(x.shape, generator=gen)
    return x.clamp(0, 255)


# ======== 训练和认 ======== #


def _check(patches: np.ndarray, classes: np.ndarray, side: int) -> None:
    if patches.ndim != 3 or len(patches) == 0:
        raise ValueError("没有小块可以训练")
    if len(patches) != len(classes):
        raise ValueError(f"小块有 {len(patches)} 个，类别有 {len(classes)} 个，数目不一样")
    if classes.min() < 0 or classes.max() >= N_CLASSES:
        raise ValueError(f"类别号只能是 0 到 {N_CLASSES - 1}")
    if patches.shape[1] != side or patches.shape[2] != side:
        raise ValueError(f"小块应该是 {side}×{side}，这里是 {patches.shape[1]}×{patches.shape[2]}")


def train(
    patches: np.ndarray, classes: np.ndarray, epochs: int = 20, seed: int = 0, device: str = "cpu", arch: str = "base"
) -> torch.nn.Module:
    """训练并返回网络（已切到推理状态，在 CPU 上，net.arch 是结构名）。`patches` 是 [N, source, source] 的 uint8
    （base 80、field 160 个像素），每一轮各做一次 augment。

    损失是交叉熵，每一类的权重是它样本数的倒数（样本少的类不被淹没）。
    在 CPU 上同一个种子两次训练的结果相同；在显卡上可能有细微差别。
    """
    spec = arch_spec(arch)
    patches, classes = np.asarray(patches), np.asarray(classes)
    _check(patches, classes, spec["source"])
    if epochs < 1:
        raise ValueError("epochs 至少是 1")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = build_net(arch).to(device)
    x_all = torch.from_numpy(patches.astype(np.float32))
    y_all = torch.from_numpy(classes.astype(np.int64))
    counts = torch.bincount(y_all, minlength=N_CLASSES).float()
    weight = torch.where(counts > 0, 1.0 / counts.clamp(min=1), torch.zeros_like(counts))
    weight = (weight / weight.sum() * (counts > 0).sum()).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(net.parameters(), lr=RATE)
    net.train()
    for _ in range(epochs):
        order = torch.randperm(len(x_all), generator=gen)
        for start in range(0, len(order), BATCH):
            idx = order[start: start + BATCH]
            x = (augment(x_all[idx], gen, arch) / 255.0).unsqueeze(1).to(device)
            opt.zero_grad()
            loss = loss_fn(_centre_scores(net(x)), y_all[idx].to(device))
            loss.backward()
            opt.step()
    return net.to("cpu").eval()


def predict(net: torch.nn.Module, patches: np.ndarray) -> np.ndarray:
    """每个 patch×patch 的小块（uint8；边长按网络的结构：base 64、field 128 个像素）判成哪一类（int64）。"""
    side = arch_spec(arch_of(net))["patch"]
    patches = np.asarray(patches)
    # *** 尺寸不对时不算：正中 2×2 格看到的范围会碰到补的边，认出来的数没有意义，也不报错 ***
    if patches.ndim != 3 or patches.shape[1:] != (side, side):
        raise ValueError(f"{arch_of(net)} 的网络要的小块是 {side}×{side}，这里是 {patches.shape[1:]}")
    out: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(patches), 512):
            x = torch.from_numpy(patches[start: start + 512].astype(np.float32) / 255.0).unsqueeze(1)
            out.append(_centre_scores(net(x)).argmax(dim=1).numpy())
    return np.concatenate(out).astype(np.int64) if out else np.zeros((0,), np.int64)


def class_map(net: torch.nn.Module, grey: np.ndarray) -> np.ndarray:
    """整张（或一块）灰度图的类别图：uint8，每 4 个像素一格，第 (i, j) 格的中心在像素 (4j, 4i)。"""
    with torch.no_grad():
        x = torch.from_numpy(grey.astype(np.float32) / 255.0)[None, None]
        return net(x)[0].argmax(dim=0).numpy().astype(np.uint8)


def perturb(patches: np.ndarray, kind: str, seed: int = 0) -> np.ndarray:
    """留出的小块上的小变动，返回新的 uint8 小块（输入不动）。kind 见 STRESS；噪声用 `seed` 定。"""
    if kind not in STRESS:
        raise ValueError(f"小变动 {kind!r} 不认识，只能是 {' / '.join(STRESS)}")
    f = np.asarray(patches).astype(np.float32)
    if kind.startswith("gain"):
        f = f * float(kind[4:])
    elif kind == "noise4":
        f = f + 4.0 * np.random.default_rng(seed).standard_normal(f.shape).astype(np.float32)
    else:
        sigma = float(kind[4:]) if kind.startswith("blur") else 1.0
        soft = np.stack([cv2.GaussianBlur(p, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE) for p in f]) if len(f) else f
        f = soft if kind.startswith("blur") else f + float(kind[5:]) * (f - soft)
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


# ======== 整组留出的验证 ======== #

Scene = Tuple[str, np.ndarray, np.ndarray]  # (画面名, 小块[N, source, source]（按结构）, 类别[N])


def confusion_of(truth: np.ndarray, got: np.ndarray) -> np.ndarray:
    """混淆矩阵：第 r 行第 c 列是“实际是 r、被认成 c”的个数。"""
    out = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    np.add.at(out, (np.asarray(truth, np.int64), np.asarray(got, np.int64)), 1)
    return out


def towards_ok(confusion) -> Dict[str, Tuple[int, int]]:
    """往 OK 那边错的四个数：{"flat→bare": (错的个数, 这一类的总数), ...}。"""
    confusion = np.asarray(confusion)
    return {f"{CLASSES[r]}→{CLASSES[c]}": (int(confusion[r, c]), int(confusion[r].sum())) for r, c in TOWARDS_OK}


def leave_groups_out(
    scenes: Sequence[Scene], groups: Optional[Dict[str, str]] = None, epochs: int = 20, seed: int = 0, device: str = "cpu",
    stress: bool = True, keep_nets: bool = False, arch: str = "base",
) -> dict:
    """每一组轮流留出：用其余各组的小块训练，认留出的这一组。返回
        {"folds": [{"group", "scenes", "confusion", "untrained": [训练里一个样本都没有的类别号], "stress": {名字: 混淆矩阵}, "net"?}],
         "confusion": 合计, "stress": {名字: 合计}, "skipped": 因为训练里没有这一类而没算进合计的小块数}
    留出的一组里有某一类、而训练的各组里一个这类样本都没有时，这一类在这一折认不出来是必然的：这些小块不算进合计，个数记在 skipped。
    只有一组时没有可留出的，抛 ValueError。小块的尺寸要和结构 `arch` 相符（base 80、field 160 个像素）。
    """
    source = arch_spec(arch)["source"]
    # *** 先查尺寸再训练：尺寸不对的小块会被 centre_crop 悄悄裁成别的结构的大小 ***
    for name, patches, _ in scenes:
        if np.asarray(patches).shape[1:] != (source, source):
            raise ValueError(f"画面 {name} 的小块是 {np.asarray(patches).shape[1:]}，{arch} 要的是 {source}×{source}")
    names = [s[0] for s in scenes]
    if len(set(names)) != len(names):
        raise ValueError("画面名有重复的")
    of = tp.group_of_scenes(names, groups)
    order: List[str] = []
    for n in names:
        if of[n] not in order:
            order.append(of[n])
    if len(order) < 2:
        raise ValueError("至少要两组画面才能留出一组来验证")
    total = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    total_stress = {k: np.zeros((N_CLASSES, N_CLASSES), np.int64) for k in STRESS} if stress else {}
    folds, skipped = [], 0
    for g in order:
        inside = [s for s in scenes if of[s[0]] == g]
        outside = [s for s in scenes if of[s[0]] != g]
        x_train = np.concatenate([s[1] for s in outside])
        y_train = np.concatenate([s[2] for s in outside])
        x_test = centre_crop(np.concatenate([s[1] for s in inside]), arch=arch)
        y_test = np.concatenate([s[2] for s in inside])
        net = train(x_train, y_train, epochs=epochs, seed=seed, device=device, arch=arch)
        untrained = [c for c in range(N_CLASSES) if (y_test == c).any() and not (y_train == c).any()]
        keep = ~np.isin(y_test, untrained)
        skipped += int((~keep).sum())
        confusion = confusion_of(y_test[keep], predict(net, x_test[keep]))
        fold = {"group": g, "scenes": [s[0] for s in inside], "confusion": confusion, "untrained": untrained, "stress": {}}
        total += confusion
        for k in total_stress:
            fold["stress"][k] = confusion_of(y_test[keep], predict(net, perturb(x_test[keep], k, seed)))
            total_stress[k] += fold["stress"][k]
        if keep_nets:
            fold["net"] = net
        folds.append(fold)
    return {"folds": folds, "confusion": total, "stress": total_stress, "skipped": skipped}


# ======== 报告 ======== #


def _percent(wrong: int, of: int) -> str:
    return "没有样本" if of == 0 else f"{wrong} / {of}（{100.0 * wrong / of:.1f}%）"


def _confusion_lines(confusion) -> List[str]:
    confusion = np.asarray(confusion)
    lines = ["    实际 \\ 认成   " + "".join(f"{c:>9s}" for c in CLASSES)]
    for r, name in enumerate(CLASSES):
        lines.append(f"    {name:<13s}" + "".join(f"{int(v):9d}" for v in confusion[r]))
    return lines


def _towards_line(confusion) -> str:
    return "；".join(f"{k} {_percent(*v)}" for k, v in towards_ok(confusion).items())


def report_text(result: dict, header: Sequence[str] = ()) -> str:
    """把 leave_groups_out 的结果写成报告（中文）。"""
    lines = list(header)
    lines += [
        "*** 这份报告不设过关的线：线要在自己的图上定 ***",
        "*** 同一片料、同一天的画面如果没有写成一组，下面的数偏好，不代表换一片料的表现 ***",
        "",
        "类别：" + "、".join(f"{c}（{CLASS_NAMES[c]}）" for c in CLASSES),
        "",
        f"合计（{len(result['folds'])} 折，每一折留出一组）：",
    ]
    lines += _confusion_lines(result["confusion"])
    lines.append("  往 OK 那边错：" + _towards_line(result["confusion"]))
    if result["skipped"]:
        lines.append(f"  有 {result['skipped']} 个小块没算进来：留出的那一组里有这一类，训练的各组里一个都没有")
    if result["stress"]:
        lines += ["", "留出的小块做小变动以后（只报）："]
        for k in STRESS:
            lines.append(f"  {STRESS_NAMES[k]}：{_towards_line(result['stress'][k])}")
    lines += ["", "每一折："]
    for fold in result["folds"]:
        lines.append(f"  留出 {fold['group']}（画面 {'、'.join(fold['scenes'])}）")
        if fold["untrained"]:
            lines.append("    *** 训练里没有这几类，这一折里它们不算：" + "、".join(CLASSES[c] for c in fold["untrained"]) + " ***")
        lines += ["  " + line for line in _confusion_lines(fold["confusion"])]
        lines.append("    往 OK 那边错：" + _towards_line(fold["confusion"]))
    return "\n".join(lines) + "\n"


# ======== 读画面 ======== #


def load_scenes(notes_dir, pictures_dir, per_class: int, seed: int, arch: str = "base") -> List[Scene]:
    """读所有标注文件和对应的图，每个画面按结构 `arch` 的尺寸取小块。出错抛 ValueError。"""
    source = arch_spec(arch)["source"]
    files = sorted(Path(notes_dir).glob("*.json"))
    if not files:
        raise ValueError(f"{notes_dir} 里没有标注文件（*.json）")
    scenes: List[Scene] = []
    by_name: Dict[str, str] = {}
    by_content: Dict[str, str] = {}
    for k, file in enumerate(files):
        data = load_labels(file)
        picture = Path(pictures_dir) / data["image"]
        if not picture.is_file():
            raise ValueError(f"{file.name} 里写的图片 {data['image']} 不在 {pictures_dir} 里")
        raw = np.fromfile(str(picture), np.uint8)
        # *** 一张图片只能是一个画面：标了两份的话，它的小块会同时出现在训练和留出的那一组里，验证的数就偏好了 ***
        name, digest = data["image"].strip().lower(), hashlib.sha256(raw.tobytes()).hexdigest()
        if name in by_name:
            raise ValueError(f"{by_name[name]} 和 {file.name} 标的是同一张图片 {data['image']}：一张图片只能有一个标注文件")
        if digest in by_content:
            raise ValueError(f"{by_content[digest]} 和 {file.name} 写的图片内容完全一样（同一张图片换了名字）：只留一份")
        by_name[name], by_content[digest] = file.name, file.name
        # 用 imdecode 读：路径里有中文时 imread 在 Windows 上读不了。
        img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"{picture.name} 读不了，不是图片或者文件坏了")
        patches, classes, _ = sample_patches(img, rasterize(data["regions"], img.shape), per_class=per_class, seed=seed + k, arch=arch)
        if len(classes) == 0:
            raise ValueError(f"{file.name}：一个小块都取不到（圈的区域太小？每个区域里要放得下 {source}×{source} 的小块）")
        scenes.append((file.stem, patches, classes))
    return scenes


def counts_lines(scenes: Sequence[Scene]) -> List[str]:
    """每个画面每一类取到多少个小块。"""
    lines = ["每个画面取到的小块数：", "    画面" + " " * 20 + "".join(f"{c:>9s}" for c in CLASSES)]
    for name, _, classes in scenes:
        lines.append(f"    {name:<24s}" + "".join(f"{int((classes == c).sum()):9d}" for c in range(N_CLASSES)))
    return lines


# ======== 导出 ======== #


# 核对导出的文件用的两块随机图的尺寸（高, 宽，像素）：第二块是竖的长方形，比 field 看到的范围（89）大
CHECK_SIZES = ((96, 128), (200, 152))


def check_onnx(path, net: torch.nn.Module, seed: int = 0) -> float:
    """用 opencv 读导出的文件，在 CHECK_SIZES 的几块随机图上和 PyTorch 的输出比，返回最大的差。读不了或者差超过 ONNX_TOL 抛 ValueError。"""
    try:
        # 整个文件读进内存再交给 opencv：路径里有中文时，opencv 自己在 Windows 上打不开文件。
        dnn = cv2.dnn.readNetFromONNX(np.fromfile(str(path), np.uint8))
    except Exception as err:  # opencv 对坏文件抛的异常种类不固定
        raise ValueError(f"导出的文件 opencv 读不了（{type(err).__name__}）") from err
    worst = 0.0
    for k, shape in enumerate(CHECK_SIZES):
        grey = np.random.default_rng(seed + k).integers(0, 256, shape).astype(np.float32) / 255.0
        with torch.no_grad():
            want = net(torch.from_numpy(grey)[None, None])[0].numpy()
        try:
            dnn.setInput(grey[None, None])
            got = dnn.forward()[0]
        except Exception as err:
            raise ValueError(f"导出的文件 opencv 读不了（{type(err).__name__}）") from err
        if got.shape != want.shape:
            raise ValueError(f"opencv 算出来的形状是 {got.shape}，应该是 {want.shape}")
        worst = max(worst, float(np.abs(got - want).max()))
        if not worst <= ONNX_TOL:
            raise ValueError(f"opencv 算出来和 PyTorch 相差 {worst:.2e}，超过 {ONNX_TOL:.0e}（图 {shape[0]}×{shape[1]}）")
    return worst


def export_nets(paths: Sequence, out, load=None) -> Tuple[int, str, float]:
    """一个或几个 thin.pt 导出成一个 ONNX（几个时各自 softmax 再取平均），返回 (字节数, sha256, 和 PyTorch 的最大差)。

    load 是读一个 .pt 的函数，不给就是这里的 `load_net`（paper_patches.py 的 export 传它自己的）。
    """
    out = Path(out)
    if out.suffix.lower() != ".onnx":
        raise ValueError("输出的文件名要以 .onnx 结尾")
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError("至少要给一个 .pt")
    if any(p.resolve() == out.resolve() for p in paths):
        raise ValueError("输出的文件不能是某个输入")
    nets = [(load or load_net)(p) for p in paths]
    # 结构名在 net.arch 上（build_net / load_net 记的）；paper_patches.py 的网络只有一种结构，没有记，当成同一种
    archs = {getattr(n, "arch", None) for n in nets}
    if len(archs) > 1:
        detail = "、".join(f"{p.name} 是 {getattr(n, 'arch', None)}" for p, n in zip(paths, nets))
        raise ValueError(f"几个模型的网络结构不一样（{detail}），不能放进一个文件取平均：只给同一种结构的 .pt")
    # 比的是参数本身，不是文件的字节：同样的参数另存一次，文件不一定逐字节相同
    for i in range(len(nets)):
        for j in range(i + 1, len(nets)):
            if all(torch.equal(u, v) for u, v in zip(nets[i].state_dict().values(), nets[j].state_dict().values())):
                raise ValueError(f"{paths[i].name} 和 {paths[j].name} 的参数完全一样：取平均要的是不同种子训练出来的网络")
    net = nets[0] if len(nets) == 1 else eo.average(nets)
    # *** 先写到旁边的临时文件，用 opencv 核对过了再换成正式的名字：核对不过时，原来那个文件（配置里记着它的 sha256）不能被盖掉 ***
    made_folder = not out.parent.exists()
    temp = out.with_name(out.name + ".checking")
    try:
        size, digest = eo.export(net, temp)
        worst = check_onnx(temp, net)
        os.replace(temp, out)
    except BaseException:
        if temp.exists():
            temp.unlink()
        if made_folder and out.parent.is_dir() and not any(out.parent.iterdir()):
            out.parent.rmdir()
        raise
    return size, digest, worst


# ======== 命令行 ======== #


def _parse(argv) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="薄膜的小网络：训练、整组留出的验证、导出")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="训练和验证")
    t.add_argument("notes", help="标注文件夹（每个画面一个 JSON）")
    t.add_argument("pictures", help="图片文件夹")
    t.add_argument("--out", required=True, help="输出文件夹")
    t.add_argument("--per-class", type=int, default=400, help="每个画面每一类最多取多少个小块")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--groups", help="分组文件（CSV，两列 scene,group；scene 是标注文件的名字去掉 .json）；不写就是一个画面一组")
    t.add_argument("--fold-models", action="store_true", help="每一折的网络也存下来（fold_<组>.pt）")
    t.add_argument("--no-validate", action="store_true", help="不做留出验证，只用全部画面训练一个 thin.pt")
    t.add_argument("--device", default="cpu")
    t.add_argument("--arch", choices=tuple(ARCHS), default="base",
                   help="网络结构：base 每一格看到 41 个像素（小块 64，从图上取 80）；field 看到 89 个像素（小块 128，取 160）")
    e = sub.add_parser("export", help="导出成 ONNX")
    e.add_argument("out", help="输出的 .onnx")
    e.add_argument("nets", nargs="+", help="一个或几个 thin.pt")
    return p.parse_args(argv)


def _device(name: str) -> str:
    """检查 --device：写得不对、或者这台电脑上没有这种设备，抛 ValueError。"""
    try:
        kind = torch.device(name).type
    except (RuntimeError, TypeError) as err:
        raise ValueError(f"--device {name!r} 不认识（{str(err)[:120]}）") from err
    if kind == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"--device {name}：这台电脑上没有可用的 CUDA 显卡")
    if kind == "mps" and not torch.backends.mps.is_available():
        raise ValueError(f"--device {name}：这台电脑上没有可用的 MPS")
    if kind not in ("cpu", "cuda", "mps"):
        raise ValueError(f"--device {name}：只支持 cpu / cuda / mps")
    return name


def _fail(message: str) -> int:
    print("出错：" + message, file=sys.stderr)
    return 2


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        if args.cmd == "export":
            size, digest, worst = export_nets(args.nets, args.out)
            arch = load_net(args.nets[0]).arch
            print(f"写好了 {args.out}（网络结构 {arch}）：{size} 字节，sha256 {digest}；opencv 和 PyTorch 最大相差 {worst:.1e}")
            warning = onsite_warning(arch)
            if warning:
                print(warning, file=sys.stderr)
            return 0
        if args.per_class < 1 or args.epochs < 1:
            raise ValueError("--per-class 和 --epochs 都至少是 1")
        if args.fold_models and args.no_validate:
            raise ValueError("--fold-models 和 --no-validate 不能一起写：不验证就没有每一折的网络")
        _device(args.device)
        out = Path(args.out)
        # *** 输出文件夹里不能有上一次的东西：旧的 report.txt 会被当成新的 thin.pt 的验证结果，旧的 fold_*.pt 会混进取平均 ***
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError(f"输出文件夹 {out} 里已经有东西：换一个新的文件夹，或者先把它清空")
        groups = tp.read_groups(args.groups) if args.groups else None
        scenes = load_scenes(args.notes, args.pictures, args.per_class, args.seed, arch=args.arch)
        names = sorted(set(tp.group_of_scenes([s[0] for s in scenes], groups).values()))
        if not args.no_validate and len(names) < 2:
            raise ValueError("至少要两组画面才能留出一组来验证（只想训练的话加 --no-validate）")
        # 组名会变成文件名 fold_<组>.pt：Windows 和 macOS 上只差大小写的两个名字是同一个文件
        if len({n.lower() for n in names}) != len(names):
            raise ValueError("有两个组的名字只差大小写，存成文件会互相盖掉：改一个名字")
        out.mkdir(parents=True, exist_ok=True)
        spec = ARCHS[args.arch]
        header = [f"薄膜的小网络：{len(scenes)} 个画面，每一类每个画面最多 {args.per_class} 个小块，{args.epochs} 轮，种子 {args.seed}",
                  f"网络结构 {args.arch}：每一格看到 {spec['field']}×{spec['field']} 个像素，进网络的小块 {spec['patch']}×{spec['patch']}"
                  f"（从图上取 {spec['source']}×{spec['source']}）"]
        header += counts_lines(scenes) + [""]
        if not args.no_validate:
            result = leave_groups_out(scenes, groups, epochs=args.epochs, seed=args.seed, device=args.device, keep_nets=args.fold_models,
                                      arch=args.arch)
            (out / "report.txt").write_text(report_text(result, header), encoding="utf-8-sig")
            for fold in result["folds"]:
                if args.fold_models:
                    save_net(fold["net"], out / f"fold_{fold['group']}.pt")
            print(report_text(result, header))
        net = train(np.concatenate([s[1] for s in scenes]), np.concatenate([s[2] for s in scenes]),
                    epochs=args.epochs, seed=args.seed, device=args.device, arch=args.arch)
        save_net(net, out / "thin.pt")
        print(f"写好了 {out / 'thin.pt'}")
        return 0
    except ValueError as err:
        return _fail(str(err))


if __name__ == "__main__":
    sys.exit(main())
