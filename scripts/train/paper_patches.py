# -*- coding: utf-8 -*-
"""Small patch network for white film on white paper: film / uncovered layer / paper / other dark / other.

    python paper_patches.py train <scenes> --out <folder> [--locked GROUP] [--per-class 200] [--sub-per-class 60]
                                  [--epochs 15] [--seed 0] [--device cpu]
    python paper_patches.py locked <scenes> <final.pt> [...] --locked GROUP --out report.txt
    python paper_patches.py export <out.onnx> <final.pt> [...]

Scenes folder:
    scenes.csv           scene,group,backing,source; backing is paper / dark / -, source is
                         real or sub (composed stand-ins)
    <scene>.png          grey picture
    <scene>.labels.png   same size: 0 to 4 index CLASSES, 255 is unlabelled

train   leaves out one group at a time (fold_<group>.pt), then trains final.pt on every
        unlocked group. The locked group is not even read; run.json records which one it was.
locked  scores the locked group with final.pt; meant to run once, so it refuses to overwrite its report.
export  one network, or the softmax mean of several; read back with OpenCV and compared with
        PyTorch. The result is corner.paper_model of lift_check.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import zlib
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thin_patches as th  # noqa: E402
import train_patches as tp  # noqa: E402

# ======== 常量 ======== #

CLASSES = ("film", "layer", "paper", "dark", "other")  # 类别号就是下标
FILM, LAYER, PAPER, DARK, OTHER = range(5)
N_CLASSES = len(CLASSES)
CLASS_NAMES = {"film": "膜", "layer": "露出来的料层", "paper": "白纸", "dark": "别的暗东西", "other": "别的"}
IGNORE = 255
BACKINGS = ("paper", "dark", "-")
SOURCES = ("real", "sub")
COLUMNS = ("scene", "group", "backing", "source")

PATCH = th.PATCH      # 进网络的小块的边长（像素）
SOURCE = th.SOURCE    # 从图上取的小块的边长（像素）
PURE = 25             # 小块正中 PURE×PURE 里至少 PURITY 是同一类才取（露出来的带只有几十个像素宽，整个小块纯不了）
PURITY = 0.9
MAX_SHIFT = 6       # 缩放时小块中心最多挪几个像素（原图的像素）：要小于 PURE 的一半，中心才不会挪出查过纯度的那一块
BATCH = 256
RATE = 2e-3

GAIN = (0.6, 1.8)     # 亮度的倍数；乘完截在 255，等于拍满
MOTION = (3, 9)       # 单方向模糊的长度（像素）
MOTION_SHARE = 0.4    # 做单方向模糊的小块占多少
NOISE_MAX = 4.0       # 噪声标准差的上限（灰度级）

# *** 往 OK 那边错：第二把钥匙数的是露出来的带上认成 layer 的格，别的东西被认成 layer 都是把没起来的往起来了那边推 ***
TOWARDS_OK = ((DARK, LAYER), (FILM, LAYER), (PAPER, LAYER), (OTHER, LAYER))

Scene = Tuple[str, np.ndarray, np.ndarray]  # (画面名, 小块[N, SOURCE, SOURCE], 类别[N])

# ======== 画面 ======== #


def read_table(folder) -> Dict[str, dict]:
    """读 scenes.csv，返回 {画面名: {group, backing, source}}。格式不对抛 ValueError。"""
    path = Path(folder) / "scenes.csv"
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fields = list(reader.fieldnames or [])
    except (OSError, UnicodeDecodeError, csv.Error) as err:
        raise ValueError(f"{path} 读不了（{err}）") from err
    if not rows or sorted(fields) != sorted(COLUMNS):
        raise ValueError(f"{path.name}：第一行要正好是 {','.join(COLUMNS)} 这几列，下面至少一行")
    out: Dict[str, dict] = {}
    for k, row in enumerate(rows, start=2):
        # DictReader 把多出来的格子放在键 None 下面
        if None in row:
            raise ValueError(f"{path.name} 第 {k} 行：比第一行多了几列")
        scene, group = (row["scene"] or "").strip(), (row["group"] or "").strip()
        backing, source = (row["backing"] or "").strip(), (row["source"] or "").strip()
        if not scene or not group:
            raise ValueError(f"{path.name} 第 {k} 行：scene 和 group 都不能空着")
        # 画面名就是文件名的开头：不能带路径，不然会读到文件夹外面去
        if any(ch in scene for ch in tp.BAD_NAME_CHARS) or scene in (".", ".."):
            raise ValueError(f"{path.name} 第 {k} 行：画面名 {scene} 里有不能当文件名的字符（{tp.BAD_NAME_CHARS}）")
        if scene in out:
            raise ValueError(f"{path.name} 第 {k} 行：画面 {scene} 写了两次")
        if any(ch in group for ch in tp.BAD_NAME_CHARS):
            raise ValueError(f"{path.name} 第 {k} 行：组名 {group} 里有不能当文件名的字符（{tp.BAD_NAME_CHARS}）")
        if backing not in BACKINGS or source not in SOURCES:
            raise ValueError(f"{path.name} 第 {k} 行：backing 只能是 {' / '.join(BACKINGS)}，source 只能是 {' / '.join(SOURCES)}")
        out[scene] = dict(group=group, backing=backing, source=source)
    return out


def read_scene(folder, scene: str) -> Tuple[np.ndarray, np.ndarray]:
    """读一个画面的灰度图和类别图。尺寸不一样、类别号不认识都抛 ValueError。"""
    folder = Path(folder)
    out = []
    for path in (folder / f"{scene}.png", folder / f"{scene}.labels.png"):
        # 用 imdecode 读：路径里有中文时 imread 在 Windows 上读不了。
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED) if path.is_file() else None
        if img is None or img.ndim != 2 or img.dtype != np.uint8:
            raise ValueError(f"{path.name} 不存在或者不是 8 位单通道的图")
        out.append(img)
    img, labels = out
    if img.shape != labels.shape:
        raise ValueError(f"{scene}：图是 {img.shape}，类别图是 {labels.shape}，尺寸不一样")
    bad = set(np.unique(labels).tolist()) - set(range(N_CLASSES)) - {IGNORE}
    if bad:
        raise ValueError(f"{scene}.labels.png 里有不认识的类别号 {sorted(bad)}：只能是 0 到 {N_CLASSES - 1} 和 {IGNORE}")
    return img, labels


def sample_patches(img: np.ndarray, labels: np.ndarray, per_class: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """每一类随机取最多 `per_class` 个 SOURCE×SOURCE 的小块，返回 (小块[N, SOURCE, SOURCE] uint8, 类别[N] int64)。

    小块的中心落在已标的像素上，中心周围 PURE×PURE 里至少 PURITY 的像素和中心是同一类；整个小块要在图里。
    小块占的是 [y - SOURCE/2, y + SOURCE/2) × [x - SOURCE/2, x + SOURCE/2)，(x, y) 是中心，图里的坐标。
    """
    if img.shape != labels.shape or img.dtype != np.uint8:
        raise ValueError("图和类别图要同样大小，图要是 8 位")
    half = SOURCE // 2
    rng = np.random.default_rng(seed)
    height, width = img.shape
    patches: List[np.ndarray] = []
    classes: List[int] = []
    for c in range(N_CLASSES):
        same = (labels == c).astype(np.float32)
        if not same.any():
            continue
        share = cv2.boxFilter(same, -1, (PURE, PURE), normalize=True, borderType=cv2.BORDER_CONSTANT)
        ok = (same > 0) & (share >= PURITY - 1e-6)
        ok[:half], ok[height - half + 1:], ok[:, :half], ok[:, width - half + 1:] = False, False, False, False
        ys, xs = np.nonzero(ok)
        if len(ys) == 0:
            continue
        pick = np.sort(rng.choice(len(ys), size=min(per_class, len(ys)), replace=False))
        for i in pick:
            y, x = int(ys[i]), int(xs[i])
            patches.append(img[y - half: y + half, x - half: x + half])
            classes.append(c)
    if not patches:
        return np.zeros((0, SOURCE, SOURCE), np.uint8), np.zeros((0,), np.int64)
    return np.stack(patches).astype(np.uint8), np.asarray(classes, np.int64)


def load_scenes(folder, table: Dict[str, dict], per_class: int, sub_per_class: int, seed: int) -> List[Scene]:
    """读 table 里的每个画面并取小块（拼的画面每类取 sub_per_class 个）。"""
    scenes: List[Scene] = []
    for name, info in sorted(table.items()):
        img, labels = read_scene(folder, name)
        patches, classes = sample_patches(img, labels, sub_per_class if info["source"] == "sub" else per_class,
                                          seed + zlib.crc32(name.encode("utf-8")))
        if len(classes):
            scenes.append((name, patches, classes))
    return scenes


# ======== 网络 ======== #


def build_net() -> torch.nn.Module:
    """和 thin_patches.build_net 一样的结构，输出 N_CLASSES 类。"""
    conv = torch.nn.Conv2d
    layers: List[torch.nn.Module] = [
        conv(1, 16, 3, padding=1), torch.nn.ReLU(),
        conv(16, 32, 3, stride=2, padding=1), torch.nn.ReLU(),
        conv(32, 32, 3, stride=2, padding=1), torch.nn.ReLU(),
    ]
    for _ in range(3):
        layers += [conv(32, 32, 3, padding=1), torch.nn.ReLU()]
    layers.append(conv(32, N_CLASSES, 3, padding=1))
    return torch.nn.Sequential(*layers)


def load_net(path) -> torch.nn.Module:
    """读一个这个脚本写出的 .pt，不是就抛 ValueError。"""
    net = build_net()
    try:
        net.load_state_dict(torch.load(Path(path), map_location="cpu", weights_only=True))
    except Exception as err:  # 文件不存在、不是模型、不是这个网络的参数，都在这里
        raise ValueError(f"{path} 不是 paper_patches.py 写出的模型参数（{type(err).__name__}: {str(err)[:200]}）") from err
    return net.eval()


# ======== 训练时的变动 ======== #


def rescale(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """[N, SOURCE, SOURCE] 的小块各随机裁一个边长 th.SCALE_MIN 到 SOURCE 的方块缩成 [N, PATCH, PATCH]（同 thin_patches.rescale），
    但方块的中心离小块的中心最多 MAX_SHIFT 个像素：露出来的带只有几十个像素宽，挪多了中心就落到带外面，标的类别就错了。"""
    n, side = x.shape[0], x.shape[1]
    scale = torch.randint(th.SCALE_MIN, side + 1, (n,), generator=gen).to(x.dtype) / side
    # 归一化坐标里小块是 [-1, 1]，一个像素是 2 / side
    room = torch.clamp(1.0 - scale, max=2.0 * MAX_SHIFT / side)
    shift = room[:, None] * (2.0 * torch.rand(n, 2, generator=gen) - 1.0)
    theta = torch.zeros(n, 2, 3, dtype=x.dtype)
    theta[:, 0, 0], theta[:, 1, 1] = scale, scale
    theta[:, 0, 2], theta[:, 1, 2] = shift[:, 0], shift[:, 1]
    grid = torch.nn.functional.affine_grid(theta, (n, 1, PATCH, PATCH), align_corners=False)
    return torch.nn.functional.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]


def motion_blur(x: torch.Tensor, length: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """一批小块 [N, H, W] 各沿自己的方向做单方向模糊：长 `length` 个像素（≤ 1 不动）、方向 `angle`（弧度，0 是横着）。

    核是 MOTION[1]×MOTION[1] 的格子上一条过中心、长 length − 1 的线段，均匀取 33 个点、双线性落到格子上，和为 1：
    两头的格子分到的少一些（长 9 时两头各约 0.076、中间 7 格各约 0.121；长 3 时约 0.26 / 0.49 / 0.26），比同样长的方框软一点。
    边上按最近的像素补。
    """
    n, h, w = x.shape
    if n == 0:
        return x.clone()
    size = MOTION[1] if MOTION[1] % 2 else MOTION[1] + 1
    r = size // 2
    # 线段上均匀取 33 个点，每个点按双线性分到相邻的 4 个格子上；长度 ≤ 1 的退化成正中一个点。
    length = torch.as_tensor(length, dtype=x.dtype).clamp(min=1.0)
    angle = torch.as_tensor(angle, dtype=x.dtype)
    steps = torch.linspace(-0.5, 0.5, 33, dtype=x.dtype)[None, :]
    px = r + steps * (length - 1.0)[:, None] * torch.cos(angle)[:, None]
    py = r + steps * (length - 1.0)[:, None] * torch.sin(angle)[:, None]
    x0, y0 = px.floor(), py.floor()
    fx, fy = px - x0, py - y0
    flat = torch.zeros(n, size * size, dtype=x.dtype)
    for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = (x0 + dx).long().clamp(0, size - 1), (y0 + dy).long().clamp(0, size - 1)
        flat.scatter_add_(1, yi * size + xi, wt)
    kernel = (flat / flat.sum(dim=1, keepdim=True)).reshape(n, size, size)
    padded = torch.nn.functional.pad(x[:, None], (r, r, r, r), mode="replicate").reshape(1, n, h + 2 * r, w + 2 * r)
    return torch.nn.functional.conv2d(padded, kernel[:, None], groups=n)[0]


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """一批小块 [N, SOURCE, SOURCE]（float，0 到 255）各做一次随机变动，返回 [N, PATCH, PATCH]。

    顺序：缩放（rescale）→ 虚或者锐化（thin_patches 的）→ 单方向模糊（MOTION_SHARE 的小块）→ 亮度（截在 255）→ 噪声。随机数只从 `gen` 取。
    """
    n = x.shape[0]
    x = th.refocus(rescale(x, gen), gen)
    pick = torch.rand(n, generator=gen) < MOTION_SHARE
    length = MOTION[0] + (MOTION[1] - MOTION[0]) * torch.rand(n, generator=gen)
    angle = math.pi * torch.rand(n, generator=gen)
    if bool(pick.any()):
        x = torch.where(pick[:, None, None], motion_blur(x, torch.where(pick, length, torch.zeros_like(length)), angle), x)
    x = (x * (GAIN[0] + (GAIN[1] - GAIN[0]) * torch.rand(n, 1, 1, generator=gen))).clamp(0, 255)
    x = x + NOISE_MAX * torch.rand(n, 1, 1, generator=gen) * torch.randn(x.shape, generator=gen)
    return x.clamp(0, 255)


# ======== 训练和认 ======== #


def train(patches: np.ndarray, classes: np.ndarray, epochs: int = 15, seed: int = 0, device: str = "cpu") -> torch.nn.Module:
    """训练并返回网络（推理状态，在 CPU 上）。损失是交叉熵，每一类的权重是它样本数的倒数。"""
    patches, classes = np.asarray(patches), np.asarray(classes)
    if patches.ndim != 3 or len(patches) == 0 or patches.shape[1:] != (SOURCE, SOURCE) or len(patches) != len(classes):
        raise ValueError(f"要 [N, {SOURCE}, {SOURCE}] 的小块和同样多的类别，N 至少 1")
    if epochs < 1:
        raise ValueError("epochs 至少是 1")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = build_net().to(device)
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
            x = (augment(x_all[idx], gen) / 255.0).unsqueeze(1).to(device)
            opt.zero_grad()
            loss = loss_fn(th._centre_scores(net(x)), y_all[idx].to(device))
            loss.backward()
            opt.step()
    return net.to("cpu").eval()


def predict(nets: Sequence[torch.nn.Module], patches: np.ndarray) -> np.ndarray:
    """每个 PATCH×PATCH 的小块（uint8）认成哪一类；几个网络时 softmax 取平均。"""
    patches = np.asarray(patches)
    out: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(patches), 512):
            x = torch.from_numpy(patches[start: start + 512].astype(np.float32) / 255.0).unsqueeze(1)
            p = sum(torch.softmax(th._centre_scores(net(x)), dim=1) for net in nets) / len(nets)
            out.append(p.argmax(dim=1).numpy())
    return np.concatenate(out).astype(np.int64) if out else np.zeros((0,), np.int64)


def prob_map(nets: Sequence[torch.nn.Module], grey: np.ndarray) -> np.ndarray:
    """一块灰度图每一格属于各类的概率：[N_CLASSES, H/4, W/4]，第 (i, j) 格的中心在像素 (4j, 4i)；几个网络时取平均。"""
    with torch.no_grad():
        x = torch.from_numpy(grey.astype(np.float32) / 255.0)[None, None]
        return (sum(torch.softmax(net(x), dim=1)[0] for net in nets) / len(nets)).numpy()


def confusion_of(truth: np.ndarray, got: np.ndarray) -> np.ndarray:
    """混淆矩阵：第 r 行第 c 列是“实际是 r、被认成 c”的个数。"""
    out = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    np.add.at(out, (np.asarray(truth, np.int64), np.asarray(got, np.int64)), 1)
    return out


# ======== 留出 ======== #


def fold_groups(table: Dict[str, dict], locked: Optional[str]) -> List[str]:
    """要轮流留出的组（不含锁着的），按名字排。锁着的组名写了却不存在、或者不锁的组不到两个，抛 ValueError。"""
    groups = sorted({v["group"] for v in table.values()})
    if locked is not None and locked not in groups:
        raise ValueError(f"锁着的组 {locked} 在 scenes.csv 里没有")
    out = [g for g in groups if g != locked]
    if len(out) < 2:
        raise ValueError("不锁的组至少要两个才能留出一组来验证")
    if len({g.lower() for g in out}) != len(out):
        raise ValueError("有两个组的名字只差大小写，存成文件会互相盖掉：改一个名字")
    return out


def _pool(scenes: Sequence[Scene]) -> Tuple[np.ndarray, np.ndarray]:
    return np.concatenate([s[1] for s in scenes]), np.concatenate([s[2] for s in scenes])


def held_out(scenes: Sequence[Scene], table: Dict[str, dict], locked: Optional[str], epochs: int, seed: int, device: str) -> dict:
    """每个不锁的组轮流留出。返回 {"nets": {组: 网络}, "final": 网络, "confusion": {(source, backing): 矩阵}, "trained_on": {组: [画面]},
    "skipped": [一个小块都没有、没法留出的组]}。
    *** 锁着的组的小块不进任何一个网络的训练，也不进混淆矩阵 ***
    """
    order = fold_groups(table, locked)
    usable = [s for s in scenes if table[s[0]]["group"] != locked]
    nets, trained_on, skipped = {}, {}, []
    confusion: Dict[Tuple[str, str], np.ndarray] = {}
    for g in order:
        inside = [s for s in usable if table[s[0]]["group"] == g]
        outside = [s for s in usable if table[s[0]]["group"] != g]
        if not inside or not outside:
            skipped.append(g)
            continue
        nets[g] = train(*_pool(outside), epochs=epochs, seed=seed, device=device)
        trained_on[g] = [s[0] for s in outside]
        for name, patches, classes in inside:
            key = (table[name]["source"], table[name]["backing"])
            got = predict([nets[g]], th.centre_crop(patches, PATCH))
            confusion[key] = confusion.get(key, np.zeros((N_CLASSES, N_CLASSES), np.int64)) + confusion_of(classes, got)
    final = train(*_pool(usable), epochs=epochs, seed=seed, device=device)
    trained_on["final"] = [s[0] for s in usable]
    return {"nets": nets, "final": final, "confusion": confusion, "trained_on": trained_on, "skipped": skipped}


# ======== 报告 ======== #


def confusion_lines(m: np.ndarray) -> List[str]:
    """一张混淆矩阵写成几行：每一类认对多少，往 layer 错的几项单独列。"""
    m = np.asarray(m)
    lines = ["        实际 \\ 认成" + "".join(f"{c:>8s}" for c in CLASSES) + "     认对"]
    for r, c in enumerate(CLASSES):
        n = int(m[r].sum())
        if n == 0:
            continue
        lines.append(f"        {c:<12s}" + "".join(f"{int(v):8d}" for v in m[r]) + f"   {m[r, r] / n:6.1%}")
    worst = [f"{CLASSES[r]}→layer {int(m[r, LAYER])}/{int(m[r].sum())}" for r, _ in TOWARDS_OK if m[r].sum() > 0]
    if worst:
        lines.append("        往 OK 那边错（别的认成 layer）：" + "，".join(worst))
    if m[LAYER].sum() > 0:
        lines.append(f"        layer 认成 dark：{int(m[LAYER, DARK])}/{int(m[LAYER].sum())}")
    return lines


def report_text(confusion: Dict[Tuple[str, str], np.ndarray], header: Sequence[str] = ()) -> str:
    lines = list(header)
    for source in SOURCES:
        for backing in BACKINGS:
            if (source, backing) in confusion:
                what = {"real": "真实照片", "sub": "拼的（替身，不是真数）"}[source]
                lines.append(f"  {what}，backing={backing}：")
                lines += confusion_lines(confusion[(source, backing)])
    return "\n".join(lines) + "\n"


def counts_lines(scenes: Sequence[Scene], table: Dict[str, dict]) -> List[str]:
    """每个组、每种来源每一类取到多少个小块。"""
    agg: Dict[Tuple[str, str], np.ndarray] = {}
    for name, _, classes in scenes:
        key = (table[name]["group"], table[name]["source"])
        agg[key] = agg.get(key, np.zeros(N_CLASSES, np.int64)) + np.bincount(classes, minlength=N_CLASSES)
    lines = ["取到的小块数（组 / 来源）：", "    " + " " * 20 + "".join(f"{c:>8s}" for c in CLASSES)]
    for (g, s), v in sorted(agg.items()):
        lines.append(f"    {g + ' / ' + s:<20s}" + "".join(f"{int(n):8d}" for n in v))
    return lines


# ======== 命令行 ======== #

RUN_FILE = "run.json"  # train 写在输出文件夹里：锁的是哪一组、每个网络用哪些画面训练的


def _locked(args, table: Dict[str, dict]) -> int:
    if args.locked not in {v["group"] for v in table.values()}:
        raise ValueError(f"锁着的组 {args.locked} 在 scenes.csv 里没有")
    out = Path(args.out)
    # *** 只跑一次：报告已经在了就停下，不覆盖 ***
    if out.exists():
        raise ValueError(f"{out} 已经有了：锁着的那一组只跑一次，不覆盖")
    if not out.parent.is_dir():
        raise ValueError(f"{out.parent} 这个文件夹不存在")
    mine = {n: v for n, v in table.items() if v["group"] == args.locked}
    for p in map(Path, args.nets):
        run_file = p.parent / RUN_FILE
        try:
            run = json.loads(run_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            raise ValueError(f"{p} 旁边没有能读的 {RUN_FILE}（{err}）：不知道它见没见过锁着的那一组") from err
        # *** 只认锁了这一组训练出来的 final.pt，而且它的训练画面里一个都不在这一组 ***
        if p.name != "final.pt" or run.get("locked") != args.locked:
            raise ValueError(f"{p} 不是锁着 {args.locked} 训练出来的 final.pt")
        seen = set(run.get("trained_on", {}).get("final.pt", [])) & set(mine)
        if seen:
            raise ValueError(f"{p} 训练时用过锁着的组里的画面：{sorted(seen)[:5]}")
    nets = [load_net(p) for p in args.nets]
    scenes = load_scenes(args.scenes, mine, args.per_class, args.sub_per_class, args.seed)
    confusion: Dict[Tuple[str, str], np.ndarray] = {}
    for name, patches, classes in scenes:
        key = (table[name]["source"], table[name]["backing"])
        confusion[key] = confusion.get(key, np.zeros((N_CLASSES, N_CLASSES), np.int64)) + confusion_of(
            classes, predict(nets, th.centre_crop(patches, PATCH)))
    text = report_text(confusion, [f"锁着的组 {args.locked}：{len(scenes)} 个画面，{len(nets)} 个网络取平均"])
    try:
        out.write_text(text, encoding="utf-8-sig")
    except OSError as err:
        raise ValueError(f"报告写不进 {out}（{err}）") from err
    print(text)
    return 0


def _parse(argv) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="白膜垫白纸的小网络：训练（整组留出）和锁着的那一组的报告")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("scenes", help="画面文件夹（scenes.csv 和每个画面的 .png、.labels.png）")
    t.add_argument("--out", required=True, help="输出文件夹（新的或者空的）")
    t.add_argument("--locked", help="锁着的组：不训练、不报")
    t.add_argument("--per-class", type=int, default=200, help="真实照片每个画面每一类最多取多少个小块")
    t.add_argument("--sub-per-class", type=int, default=60, help="拼的画面每个画面每一类最多取多少个小块")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cpu")
    k = sub.add_parser("locked")
    k.add_argument("scenes")
    k.add_argument("nets", nargs="+", help="一个或几个 final.pt")
    k.add_argument("--locked", required=True)
    k.add_argument("--out", required=True, help="报告文件")
    k.add_argument("--per-class", type=int, default=200)
    k.add_argument("--sub-per-class", type=int, default=60)
    k.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("export", help="导出成 ONNX（给现场的程序用 opencv 读）")
    e.add_argument("out", help="输出的 .onnx")
    e.add_argument("nets", nargs="+", help="一个或几个 .pt（几个时各自 softmax 再取平均）")
    return p.parse_args(argv)


def export(paths: Sequence, out) -> Tuple[int, str, float]:
    """一个或几个这个脚本写出的 .pt 导出成一个 ONNX，返回 (字节数, sha256, opencv 和 PyTorch 的最大差)。不对抛 ValueError。"""
    size, digest, worst = th.export_nets(paths, out, load=load_net)
    dnn = cv2.dnn.readNetFromONNX(np.fromfile(str(out), np.uint8))
    dnn.setInput(np.zeros((1, 1, 64, 96), np.float32))
    shape = tuple(dnn.forward().shape)
    if shape != (1, N_CLASSES, 16, 24):
        Path(out).unlink()
        raise ValueError(f"导出的文件输出是 {shape}，应该是 (1, {N_CLASSES}, 16, 24)：不是白纸的小网络")
    return size, digest, worst


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        if args.cmd == "export":
            size, digest, worst = export(args.nets, args.out)
            print(f"写好了 {args.out}（{len(args.nets)} 个网络{'取平均' if len(args.nets) > 1 else ''}）")
            print(f"大小 {size} 字节")
            print(f"sha256 {digest}")
            print(f"opencv 和 PyTorch 最大相差 {worst:.1e}")
            return 0
        if args.per_class < 1 or args.sub_per_class < 1:
            raise ValueError("--per-class 和 --sub-per-class 都至少是 1")
        table = read_table(args.scenes)
        if args.cmd == "locked":
            return _locked(args, table)
        if args.epochs < 1:
            raise ValueError("--epochs 至少是 1")
        th._device(args.device)
        out = Path(args.out)
        # *** 输出文件夹里不能有上一次的东西：旧的 fold_*.pt 会被当成这一次的 ***
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError(f"输出文件夹 {out} 里已经有东西：换一个新的文件夹，或者先把它清空")
        fold_groups(table, args.locked)
        # *** 锁着的组连图都不读：它的小块不可能进任何一个网络，报告里的数也不算它 ***
        usable = {n: v for n, v in table.items() if v["group"] != args.locked}
        scenes = load_scenes(args.scenes, usable, args.per_class, args.sub_per_class, args.seed)
        result = held_out(scenes, table, args.locked, args.epochs, args.seed, args.device)
        out.mkdir(parents=True, exist_ok=True)
        for g, net in result["nets"].items():
            torch.save(net.state_dict(), out / f"fold_{g}.pt")
        torch.save(result["final"].state_dict(), out / "final.pt")
        # 记下每个网络是用哪些画面训练的、锁的是哪一组：locked 靠它拒绝见过锁着那一组的网络
        run = {"locked": args.locked, "seed": args.seed, "epochs": args.epochs, "per_class": args.per_class,
               "sub_per_class": args.sub_per_class,
               "trained_on": {("final.pt" if g == "final" else f"fold_{g}.pt"): names for g, names in result["trained_on"].items()}}
        (out / RUN_FILE).write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
        header = [f"白纸的小网络：{len(scenes)} 个画面，真实照片每类最多 {args.per_class}、拼的 {args.sub_per_class} 个小块，"
                  f"{args.epochs} 轮，种子 {args.seed}，锁着的组 {args.locked or '没有'}（不读、不训练、不报）"]
        header += counts_lines(scenes, usable)
        if result["skipped"]:
            header.append("一个小块都没有、没有留出的组：" + "、".join(result["skipped"]))
        header += ["", "留出的小块（每个组用没见过它的那一折）："]
        text = report_text(result["confusion"], header)
        (out / "report.txt").write_text(text, encoding="utf-8-sig")
        print(text)
        return 0
    except ValueError as err:
        print("出错：" + str(err), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
