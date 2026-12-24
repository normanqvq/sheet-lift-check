# -*- coding: utf-8 -*-
"""Train a very small convolutional network that says what a patch looks like: film / textured layer / black / blur / white.

    python train_patches.py <labels> <pictures> --out <folder>
                            [--per-class 500] [--epochs 30] [--seed 0] [--fold-models] [--device cpu]
                            [--groups groups.csv] [--holdout-only PREFIX] [--blur 1.0] [--baseline old.pt] [--stress]
                            [--exclude group,group]

Labels are one JSON per scene (see regions.py). Writes report.txt (validation on held-out
groups), film.pt (trained on everything) and, with --fold-models, fold_<group>.pt.

--blur adds Gaussian blur to film and layer patches only. Blurring the "blur" class too would
let the augmentation, not the pictures, decide where the border between classes lies.
--stress repeats the validation with slightly blurred and darker patches.

*** Validation leaves out whole groups. Numbers measured on the pictures that were used to ***
*** choose the method describe the design sample. They are not an accuracy.                ***

Only 3x3 convolutions and ReLU, so OpenCV can run it without PyTorch. One output cell per
4 px; every cell sees 17x17 px.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regions as rg  # noqa: E402

# ======== 常量 ======== #

N_CLASSES = len(rg.CLASSES)
FILM, LIT, BLACK, BLUR, WHITE = range(N_CLASSES)
STRIDE = 4  # 输出每一格对应输入的 4 个像素
BATCH = 256
RATE = 2e-3
# 通过的条件（留出验证，设计样本上）：见 gates()。
MAX_FILM_LAYER = 0.05
MAX_BLUR_AS_FILM = 0.10
# 和旧模型比（compare()）：朝 OK 错的三项都不能比旧模型差 1 个百分点以上。
MAX_WORSE = 0.01
# 压力测试的三种小变动（名字写进报告）。
STRESS = ("blur0.5", "blur1.0", "dim0.8")
BAD_NAME_CHARS = '/\\:*?"<>|'
STRESS_NAMES = {"blur0.5": "高斯模糊 σ 0.5 个像素", "blur1.0": "高斯模糊 σ 1.0 个像素", "dim0.8": "亮度 ×0.8"}

# ======== 网络 ======== #


def build_net() -> torch.nn.Module:
    """四层 3×3 卷积（通道 16、32、32、5），中间两层步长为 2，层间 ReLU。输入 [N, 1, H, W]，输出 [N, 5, H/4, W/4]。"""
    conv = torch.nn.Conv2d
    return torch.nn.Sequential(
        conv(1, 16, 3, padding=1),
        torch.nn.ReLU(),
        conv(16, 32, 3, stride=2, padding=1),
        torch.nn.ReLU(),
        conv(32, 32, 3, stride=2, padding=1),
        torch.nn.ReLU(),
        conv(32, N_CLASSES, 3, padding=1),
    )


def _centre_scores(scores: torch.Tensor) -> torch.Tensor:
    """小块正中间 2×2 格的分数取平均。只用中间的格子：它们看到的范围完全落在小块以内，不受补零的影响。"""
    h, w = scores.shape[2], scores.shape[3]
    return scores[:, :, h // 2 - 1 : h // 2 + 1, w // 2 - 1 : w // 2 + 1].mean(dim=(2, 3))


def _check(patches: np.ndarray, classes: np.ndarray) -> None:
    if patches.ndim != 3 or len(patches) == 0:
        raise ValueError("没有小块可以训练")
    if len(patches) != len(classes):
        raise ValueError(f"小块有 {len(patches)} 个，类别有 {len(classes)} 个，数目不一样")
    if classes.min() < 0 or classes.max() >= N_CLASSES:
        raise ValueError(f"类别号只能是 0 到 {N_CLASSES - 1}")
    if min(patches.shape[1:]) < 4 * STRIDE:
        raise ValueError("小块的边长至少要 16 个像素")


# ======== 增强：模糊 ======== #


def blur_sigmas(y: torch.Tensor, blur: float, gen: torch.Generator) -> torch.Tensor:
    """每个小块的模糊 σ（像素）：film、lit 在 0 到 blur 之间均匀取，别的类是 0。blur 为 0 时全是 0，也不动随机数。"""
    if blur <= 0:
        return torch.zeros(len(y))
    sigmas = blur * torch.rand(len(y), generator=gen)
    return torch.where((y == FILM) | (y == LIT), sigmas, torch.zeros_like(sigmas))


def blur_batch(x: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    """一批小块 [N, H, W] 各按自己的 σ 做高斯模糊（可分离，边上按最近的像素补）。

    整批用同一个半径 R = max(1, ceil(4·最大的 σ))，和 cv2.GaussianBlur(核 2R+1, σ, BORDER_REPLICATE) 一致。
    σ 为 0 的小块原样返回。
    """
    sigmas = torch.as_tensor(sigmas, dtype=x.dtype)
    n, h, w = x.shape
    if n == 0 or not bool((sigmas > 0).any()):
        return x.clone()
    r = max(1, int(math.ceil(4 * float(sigmas.max()))))
    t = torch.arange(-r, r + 1, dtype=x.dtype)
    # σ 为 0 时用一个极小的 σ：核退化成只有中间一个 1。
    s = sigmas.clamp(min=1e-6)[:, None]
    kernel = torch.exp(-(t[None, :] ** 2) / (2 * s**2))
    kernel = kernel / kernel.sum(dim=1, keepdim=True)
    padded = torch.nn.functional.pad(x[:, None], (r, r, r, r), mode="replicate")
    out = padded.reshape(1, n, h + 2 * r, w + 2 * r)
    out = torch.nn.functional.conv2d(out, kernel.reshape(n, 1, 1, 2 * r + 1), groups=n)
    out = torch.nn.functional.conv2d(out, kernel.reshape(n, 1, 2 * r + 1, 1), groups=n)
    out = out.reshape(n, h, w)
    return torch.where((sigmas > 0)[:, None, None], out, x)


# ======== 训练 ======== #


def train(
    patches: np.ndarray, classes: np.ndarray, epochs: int = 30, seed: int = 0, device: str = "cpu", blur: float = 0.0
) -> torch.nn.Module:
    """训练并返回网络（已切到推理状态，在 CPU 上）。

    损失是交叉熵，每一类的权重是它样本数的倒数（样本少的类不被淹没）。
    增强：blur > 0 时先给 film、lit 的小块随机模糊（见 blur_sigmas）；然后整个小块的亮度乘 0.8 到 1.2（灯整体变亮变暗），
    加标准差 2 个灰度级的噪声。不做翻转和旋转：料层的细纹方向、灯的方向都是固定的。
    blur 为 0 时和加这个选项以前的训练逐位相同。
    在 CPU 上同一个种子两次训练的结果相同；在显卡上可能有细微差别。
    """
    patches, classes = np.asarray(patches), np.asarray(classes)
    _check(patches, classes)
    if blur < 0:
        raise ValueError("blur 不能是负数")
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
            idx = order[start : start + BATCH]
            x = x_all[idx]
            if blur > 0:
                # 模糊在亮度和噪声之前：虚是镜头的事，噪声是相机的事。
                x = blur_batch(x, blur_sigmas(y_all[idx], blur, gen))
            x = x * (0.8 + 0.4 * torch.rand(len(idx), 1, 1, generator=gen))
            x = x + 2.0 * torch.randn(x.shape, generator=gen)
            x = (x.clamp(0, 255) / 255.0).unsqueeze(1).to(device)
            opt.zero_grad()
            loss = loss_fn(_centre_scores(net(x)), y_all[idx].to(device))
            loss.backward()
            opt.step()
    return net.to("cpu").eval()


def predict(net: torch.nn.Module, patches: np.ndarray) -> np.ndarray:
    """每个小块判成哪一类（int64）。"""
    out: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(patches), 1024):
            x = torch.from_numpy(patches[start : start + 1024].astype(np.float32) / 255.0).unsqueeze(1)
            out.append(_centre_scores(net(x)).argmax(dim=1).numpy())
    return np.concatenate(out).astype(np.int64) if out else np.zeros((0,), np.int64)


def predict_probs(net: torch.nn.Module, patches: np.ndarray) -> np.ndarray:
    """每个小块五类的概率（float64，[N, 5]）：正中 2×2 格的分数取平均以后做 softmax。选最大的那一类就是 predict 的结果。"""
    patches = np.asarray(patches)
    out: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(patches), 1024):
            x = torch.from_numpy(patches[start : start + 1024].astype(np.float32) / 255.0).unsqueeze(1)
            out.append(torch.softmax(_centre_scores(net(x)), dim=1).numpy())
    return np.concatenate(out).astype(np.float64) if out else np.zeros((0, N_CLASSES), np.float64)


def class_map(net: torch.nn.Module, grey: np.ndarray) -> np.ndarray:
    """整张（或一块）灰度图的类别图：uint8，每 4 个像素一格，第 (i, j) 格的中心在像素 (4j, 4i)。"""
    with torch.no_grad():
        x = torch.from_numpy(grey.astype(np.float32) / 255.0)[None, None]
        return net(x)[0].argmax(dim=0).numpy().astype(np.uint8)


def perturb(patches: np.ndarray, kind: str) -> np.ndarray:
    """压力测试用的小变动，返回新的 uint8 小块（输入不动）。kind：blur0.5 / blur1.0（高斯模糊，σ 单位像素）、dim0.8（亮度 ×0.8）。"""
    if kind not in STRESS:
        raise ValueError(f"小变动 {kind!r} 不认识，只能是 {' / '.join(STRESS)}")
    patches = np.asarray(patches)
    if kind == "dim0.8":
        return np.clip(np.rint(patches.astype(np.float64) * 0.8), 0, 255).astype(np.uint8)
    sigma = 0.5 if kind == "blur0.5" else 1.0
    out = np.empty(patches.shape, np.uint8)
    for i, p in enumerate(patches):
        blurred = cv2.GaussianBlur(p.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        out[i] = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
    return out


# ======== 留出验证 ======== #


def confusion_of(truth: np.ndarray, got: np.ndarray) -> np.ndarray:
    """混淆矩阵：第 r 行第 c 列是“实际是 r、被认成 c”的个数。"""
    out = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    np.add.at(out, (truth, got), 1)
    return out


def read_groups(path) -> Dict[str, str]:
    """读分组文件（CSV，UTF-8，可以带 BOM；两列 scene,group），返回 {画面名: 组名}。格式不对抛 ValueError。"""
    path = Path(path)
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
            fields = rows[0].keys() if rows else []
    except (OSError, UnicodeDecodeError, csv.Error) as err:
        raise ValueError(f"分组文件 {path.name} 读不了（{err}）") from err
    if not rows:
        raise ValueError(f"分组文件 {path.name} 是空的（第一行要写 scene,group）")
    for column in ("scene", "group"):
        if column not in fields:
            raise ValueError(f"分组文件 {path.name} 缺少 {column} 这一列（第一行要写 scene,group）")
    out: Dict[str, str] = {}
    for k, row in enumerate(rows, start=2):
        scene, group = (row["scene"] or "").strip(), (row["group"] or "").strip()
        if not scene or not group:
            raise ValueError(f"分组文件 {path.name} 第 {k} 行：scene 和 group 都不能空着")
        if scene in out:
            raise ValueError(f"分组文件 {path.name} 第 {k} 行：画面 {scene} 写了两次")
        # 组名会变成文件名（fold_<组>.pt），Windows 上不许出现的字符现在就拦下，不等训练完才出错。
        if any(ch in group for ch in BAD_NAME_CHARS):
            raise ValueError(f"分组文件 {path.name} 第 {k} 行：组名 {group} 里有不能当文件名的字符（{BAD_NAME_CHARS}）")
        out[scene] = group
    return out


def group_of_scenes(names: Sequence[str], groups: Optional[Dict[str, str]]) -> Dict[str, str]:
    """每个画面属于哪一组。没写进分组的画面自己一组，组名就是画面名。分组里有不存在的画面、或者组名和这种画面重名，抛 ValueError。"""
    groups = dict(groups or {})
    unknown = sorted(set(groups) - set(names))
    if unknown:
        raise ValueError("分组里写了没有标注的画面：" + "、".join(unknown))
    named = set(groups.values())
    clash = sorted(n for n in names if n not in groups and n in named)
    if clash:
        raise ValueError("这些画面没写进分组，可名字和某一组的组名一样，分不清：" + "、".join(clash))
    return {n: groups.get(n, n) for n in names}


def leave_groups_out(
    scenes: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    groups: Optional[Dict[str, str]] = None,
    holdout_only: Optional[str] = None,
    epochs: int = 30,
    seed: int = 0,
    keep_nets: bool = False,
    device: str = "cpu",
    progress=None,
    baseline: Optional[torch.nn.Module] = None,
    stress: bool = False,
    blur: float = 0.0,
) -> dict:
    """每次整组留出（一组里的画面一起），用其余画面训练，在留出的那一组上验证。

    `scenes` 是 [(名字, 小块, 类别), ...]；`groups` 是 {画面: 组}，没写的画面自己一组。
    `holdout_only` 不是 None 时只轮流留出名字以它开头的组，别的画面一直在训练里（也不算进验证）。
    返回：
        folds   每一折：group、scenes（这一组的画面）、confusion（5×5）、per_scene（{画面: 5×5}）、
                no_train（留出的组里有、训练集里一个都没有的类别号）；
                给了 baseline 时多一项 baseline（旧模型在同一批小块上的混淆矩阵），stress=True 时多一项 stress（{小变动: 5×5}）
        counts  {画面: 每一类的样本数}
        total   所有折的混淆矩阵之和（只含留出过的画面）；另有 total_baseline、total_stress（给了相应选项时）
        nets    keep_nets=True 时才有：{组: 没见过它的网络}
    """
    names = [s[0] for s in scenes]
    if len(set(names)) != len(names):
        raise ValueError("画面的名字有重复")
    group_of = group_of_scenes(names, groups)
    order: List[str] = []
    for name in names:
        if group_of[name] not in order:
            order.append(group_of[name])
    if len(order) < 2:
        raise ValueError("整组留出至少要两组画面")
    held = [g for g in order if holdout_only is None or g.startswith(holdout_only)]
    if not held:
        raise ValueError(f"没有一组的名字以 {holdout_only!r} 开头")
    counts = {name: np.bincount(classes, minlength=N_CLASSES).tolist() for name, _, classes in scenes}
    for g in held:
        if sum(len(s[2]) for s in scenes if group_of[s[0]] != g) == 0:
            raise ValueError(f"留出 {g} 之后没有可以训练的小块")
    zero = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    folds, nets = [], {}
    total, total_base = zero.copy(), zero.copy()
    total_stress = {k: zero.copy() for k in STRESS}
    for i, g in enumerate(held):
        inside = [s for s in scenes if group_of[s[0]] == g]
        rest = [s for s in scenes if group_of[s[0]] != g]
        train_x = np.concatenate([s[1] for s in rest])
        train_y = np.concatenate([s[2] for s in rest])
        net = train(train_x, train_y, epochs=epochs, seed=seed, device=device, blur=blur)
        per_scene = {name: confusion_of(classes, predict(net, patches)) for name, patches, classes in inside}
        confusion = sum(per_scene.values(), zero.copy())
        seen = np.bincount(train_y, minlength=N_CLASSES)
        have = np.sum([counts[s[0]] for s in inside], axis=0)
        fold = {
            "group": g,
            "scenes": [s[0] for s in inside],
            "confusion": confusion.tolist(),
            "per_scene": {k: v.tolist() for k, v in per_scene.items()},
            "no_train": [c for c in range(N_CLASSES) if have[c] > 0 and seen[c] == 0],
        }
        total += confusion
        if baseline is not None:
            base = sum((confusion_of(c, predict(baseline, p)) for _, p, c in inside), zero.copy())
            fold["baseline"] = base.tolist()
            total_base += base
        if stress:
            fold["stress"] = {}
            for kind in STRESS:
                m = sum((confusion_of(c, predict(net, perturb(p, kind))) for _, p, c in inside), zero.copy())
                fold["stress"][kind] = m.tolist()
                total_stress[kind] += m
        folds.append(fold)
        if keep_nets:
            nets[g] = net
        if progress:
            progress(i + 1, len(held), g)
    out = {"folds": folds, "counts": counts, "total": total.tolist()}
    if baseline is not None:
        out["total_baseline"] = total_base.tolist()
    if stress:
        out["total_stress"] = {k: v.tolist() for k, v in total_stress.items()}
    if keep_nets:
        out["nets"] = nets
    return out


def leave_one_scene_out(
    scenes: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    epochs: int = 30,
    seed: int = 0,
    keep_nets: bool = False,
    device: str = "cpu",
    progress=None,
) -> dict:
    """每次留出一个画面，用其余画面训练，在留出的画面上验证（leave_groups_out 一个画面一组）。

    返回：
        folds   每一折：scene（留出的画面）、confusion（5×5 的列表）、no_train（留出的画面里有、训练集里一个都没有的类别号）
        counts  {画面: 每一类的样本数}
        total   所有折的混淆矩阵之和
        nets    keep_nets=True 时才有：{画面: 没见过它的网络}
    """
    if len(scenes) < 2:
        raise ValueError("按画面留出至少要两个画面")
    out = leave_groups_out(scenes, epochs=epochs, seed=seed, keep_nets=keep_nets, device=device, progress=progress)
    out["folds"] = [{"scene": f["group"], "confusion": f["confusion"], "no_train": f["no_train"]} for f in out["folds"]]
    return out


def gates(confusion) -> dict:
    """通过的条件，从混淆矩阵算：

    film_as_layer   膜被认成料层或黑的比例，不超过 5%
    layer_as_film   料层和黑合在一起，被认成膜的比例，不超过 5%
    blur_as_film    虚的被认成膜的比例，不超过 10%
    blur_as_layer   虚的被认成料层或黑的比例，不超过 5%
    white_as_layer  白被认成料层或黑的比例，不超过 5%
    前三项没有样本时是 None，这时不算通过；白没有样本时那一项不算。
    另有两项只报不设线：lit_as_lit（照亮的料层认成 lit 的比例，即认出率）、lit_as_layer（认成 lit 或 black 的比例）。

    *** 判定里模型给的是“从边向里料层有多宽”的下限，所以朝着判成 OK 的方向错的是“把别的东西认成料层或黑”：
        film_as_layer、blur_as_layer、white_as_layer 这三项。另外两项只会让量到的宽度变短。 ***
    """
    m = np.asarray(confusion, np.float64)

    def share(rows, cols) -> Optional[float]:
        n = m[rows].sum()
        return float(m[np.ix_(rows, cols)].sum() / n) if n > 0 else None

    out = {
        "film_as_layer": share([FILM], [LIT, BLACK]),
        "layer_as_film": share([LIT, BLACK], [FILM]),
        "blur_as_film": share([BLUR], [FILM]),
        "blur_as_layer": share([BLUR], [LIT, BLACK]),
        "white_as_layer": share([WHITE], [LIT, BLACK]),
        "lit_as_lit": share([LIT], [LIT]),
        "lit_as_layer": share([LIT], [LIT, BLACK]),
    }
    limits = {"film_as_layer": MAX_FILM_LAYER, "layer_as_film": MAX_FILM_LAYER, "blur_as_film": MAX_BLUR_AS_FILM,
              "blur_as_layer": MAX_FILM_LAYER}
    out["passed"] = (all(out[k] is not None and out[k] <= limits[k] for k in limits)
                     and (out["white_as_layer"] is None or out["white_as_layer"] <= MAX_FILM_LAYER))
    return out


TOWARDS_OK = (("film_as_layer", "膜被认成料层或黑"), ("blur_as_layer", "虚的被认成料层或黑"), ("white_as_layer", "白被认成料层或黑"))


def compare(new_confusion, old_confusion) -> dict:
    """新模型和旧模型在同一批小块上比，返回 {"passed": bool, "reasons": [没过的原因]}。

    过的条件：朝 OK 错的三项（膜、虚的、白被认成料层或黑）都不超过 5%，而且都不比旧模型差 1 个百分点以上；
    照亮的料层认出率（认成 lit）不低于旧模型。新的一边膜或虚的没有样本算没过；白、照亮的料层没有样本时那一项不看。
    """
    new, old = gates(new_confusion), gates(old_confusion)
    reasons: List[str] = []
    eps = 1e-9
    for key, name in TOWARDS_OK:
        v = new[key]
        if v is None:
            if key != "white_as_layer":
                reasons.append(f"{name}：没有样本")
            continue
        if v > MAX_FILM_LAYER + eps:
            reasons.append(f"{name} {_percent(v)}，超过 {100 * MAX_FILM_LAYER:.0f}%")
        if old[key] is not None and v > old[key] + MAX_WORSE + eps:
            reasons.append(f"{name} {_percent(v)}，比旧模型（{_percent(old[key])}）差 1 个百分点以上")
    if new["lit_as_lit"] is not None and old["lit_as_lit"] is not None and new["lit_as_lit"] < old["lit_as_lit"] - eps:
        reasons.append(f"照亮的料层认出率 {_percent(new['lit_as_lit'])}，低于旧模型（{_percent(old['lit_as_lit'])}）")
    return {"passed": not reasons, "reasons": reasons}


# ======== 报告 ======== #


def _table(rows: List[List[str]]) -> List[str]:
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    return ["  " + "  ".join(str(v).rjust(w) for v, w in zip(r, widths)) for r in rows]


def _confusion_lines(confusion) -> List[str]:
    rows = [["实际\\认成"] + list(rg.CLASSES)]
    for c, row in enumerate(confusion):
        rows.append([rg.CLASSES[c]] + [str(int(v)) for v in row])
    return _table(rows)


def _percent(v: Optional[float]) -> str:
    return "没有样本" if v is None else f"{100 * v:.1f}%"


def _fold_name(fold: dict) -> str:
    if "group" not in fold:
        return fold["scene"]
    if fold["scenes"] == [fold["group"]]:
        return fold["group"]
    return f"{fold['group']}（画面 " + "、".join(fold["scenes"]) + "）"


def _short_line(confusion) -> str:
    g = gates(confusion)
    return (f"膜→料层或黑 {_percent(g['film_as_layer'])}，虚的→料层或黑 {_percent(g['blur_as_layer'])}，"
            f"白→料层或黑 {_percent(g['white_as_layer'])}，料层或黑→膜 {_percent(g['layer_as_film'])}，"
            f"虚的→膜 {_percent(g['blur_as_film'])}，照亮的料层认出率 {_percent(g['lit_as_lit'])}")


def _compare_lines(new_confusion, old_confusion) -> List[str]:
    new, old = gates(new_confusion), gates(old_confusion)
    rows = [["", "新模型", "旧模型", "方向"]]
    for key, name, way in (
        ("film_as_layer", "膜被认成料层或黑", "朝 OK 错"),
        ("blur_as_layer", "虚的被认成料层或黑", "朝 OK 错"),
        ("white_as_layer", "白被认成料层或黑", "朝 OK 错"),
        ("lit_as_lit", "照亮的料层认出率（认成 lit）", "认出率"),
        ("lit_as_layer", "照亮的料层认成 lit 或 black", "只报"),
        ("layer_as_film", "料层或黑被认成膜", "只会少判"),
        ("blur_as_film", "虚的被认成膜", "只会少判"),
    ):
        rows.append([name, _percent(new[key]), _percent(old[key]), way])
    return _table(rows)


def report_text(result: dict, header: Sequence[str] = (), by_group: Optional[bool] = None) -> str:
    """把 leave_groups_out（或 leave_one_scene_out）的结果写成报告（纯文本）。

    by_group：标题写“按组留出”还是“按画面留出”。不给时看折里有没有一组不止一个画面（没有分组文件时每组就是一个画面）。
    """
    if by_group is None:
        by_group = any(len(f.get("scenes", [])) > 1 for f in result["folds"])
    title = "按组留出的验证（一组里的画面一起留出）" if by_group else "按画面留出的验证"
    lines = ["认“这一小块是什么”的小网络：" + title, "=" * 40]
    lines += list(header)
    lines += [
        "",
        "*** 这些画面同时也是定方法时看过的画面，下面的数是“设计样本上的表现”，不是准确率 ***",
        "类别：" + "、".join(f"{c}" for c in rg.CLASSES) + "（膜 / 有纹的料层 / 黑 / 虚的 / 白）",
        "",
        "【每类每画面的样本数】",
    ]
    rows = [["画面"] + list(rg.CLASSES)]
    for name, counts in result["counts"].items():
        rows.append([name] + [str(v) for v in counts])
    sums = np.sum([v for v in result["counts"].values()], axis=0)
    rows.append(["合计"] + [str(int(v)) for v in sums])
    scenes_with = [sum(1 for v in result["counts"].values() if v[c] > 0) for c in range(N_CLASSES)]
    rows.append(["有这一类的画面数"] + [str(v) for v in scenes_with])
    lines += _table(rows)
    if by_group:
        lines += ["", "【留出的组】（不在这里的画面一直在训练里，也不算进下面的数）"]
        lines += ["  " + _fold_name(f) for f in result["folds"]]
    lines += ["", "【没有意义的折】（留出的画面里有这一类，而训练的画面里一个这类样本都没有）"]
    bad = [(_fold_name(f), f["no_train"]) for f in result["folds"] if f["no_train"]]
    if bad:
        for name, classes in bad:
            lines.append(f"  留出 {name} 时没有意义的类别：" + "、".join(rg.CLASSES[c] for c in classes))
    else:
        lines.append("  没有")
    lines += ["", "【合在一起的混淆矩阵】（每个小块都由没见过它所在" + ("组" if by_group else "画面") + "的网络来认）"]
    lines += _confusion_lines(result["total"])
    g = gates(result["total"])
    lines += [
        "",
        "【通过的条件】",
        f"  膜被认成料层或黑：{_percent(g['film_as_layer'])}（不超过 {100 * MAX_FILM_LAYER:.0f}%）",
        f"  料层或黑被认成膜：{_percent(g['layer_as_film'])}（不超过 {100 * MAX_FILM_LAYER:.0f}%）",
        f"  虚的被认成膜：{_percent(g['blur_as_film'])}（不超过 {100 * MAX_BLUR_AS_FILM:.0f}%）",
        f"  虚的被认成料层或黑：{_percent(g['blur_as_layer'])}（不超过 {100 * MAX_FILM_LAYER:.0f}%）",
        f"  白被认成料层或黑：{_percent(g['white_as_layer'])}（不超过 {100 * MAX_FILM_LAYER:.0f}%）",
        f"  照亮的料层认出率（认成 lit）：{_percent(g['lit_as_lit'])}；认成 lit 或 black：{_percent(g['lit_as_layer'])}（只报）",
        "  （朝着判成 OK 的方向错的是“被认成料层或黑”的三项；另外两项只会让量到的宽度变短）",
        "  结论：" + ("都满足" if g["passed"] else "*** 没有全部满足 ***"),
    ]
    if "total_baseline" in result:
        verdict = compare(result["total"], result["total_baseline"])
        lines += ["", "【和旧模型比】（同一批留出的小块，旧模型也认一遍）",
                  "  *** 旧模型那一列只有在旧模型没用这些画面训练过时才是留出的数；用这些画面训练过的话它偏好看，不能当留出的数引用 ***"]
        lines += _compare_lines(result["total"], result["total_baseline"])
        lines += [
            "  条件：朝 OK 错的三项都不超过 5%、都不比旧模型差 1 个百分点以上；照亮的料层认出率不低于旧模型",
            "  结论：" + ("过了" if verdict["passed"] else "*** 没有过 ***：" + "；".join(verdict["reasons"])),
            "  旧模型合在一起的混淆矩阵：",
        ]
        lines += _confusion_lines(result["total_baseline"])
    if "total_stress" in result:
        lines += ["", "【小变动】（留出的小块做小变动以后，由同一个没见过它的网络再认；只报不设线）"]
        for kind in STRESS:
            m = result["total_stress"][kind]
            lines += [f"  {kind}（{STRESS_NAMES[kind]}）：" + _short_line(m)]
            lines += _confusion_lines(m)
    lines += ["", "【每一折】"]
    for fold in result["folds"]:
        lines.append(f"留出 {_fold_name(fold)}：" + _short_line(fold["confusion"]))
        lines += _confusion_lines(fold["confusion"])
        if "baseline" in fold:
            lines.append("  旧模型：" + _short_line(fold["baseline"]))
            verdict = compare(fold["confusion"], fold["baseline"])
            lines.append("  这一折和旧模型比：" + ("过了" if verdict["passed"] else "没有过：" + "；".join(verdict["reasons"])))
        for kind in fold.get("stress", {}):
            lines.append(f"  {kind}：" + _short_line(fold["stress"][kind]))
        if len(fold.get("per_scene", {})) > 1:
            for name, m in fold["per_scene"].items():
                lines.append(f"  其中画面 {name}：" + _short_line(m))
    return "\n".join(lines) + "\n"


# ======== 命令行 ======== #


def load_scenes(notes_dir: Path, pictures_dir: Path, per_class: int, seed: int) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """读所有标注文件和对应的图，每个画面取小块。出错抛 ValueError。"""
    files = sorted(Path(notes_dir).glob("*.json"))
    if not files:
        raise ValueError(f"{notes_dir} 里没有标注文件（*.json）")
    scenes = []
    for k, file in enumerate(files):
        data = rg.load_regions(file)
        picture = Path(pictures_dir) / data["image"]
        if not picture.is_file():
            raise ValueError(f"{file.name} 里写的图片 {data['image']} 不在 {pictures_dir} 里")
        # 用 imdecode 读：路径里有中文时 imread 在 Windows 上读不了。
        img = cv2.imdecode(np.fromfile(str(picture), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"{picture.name} 读不了，不是图片或者文件坏了")
        labels = rg.rasterize(data["regions"], img.shape)
        patches, classes = rg.sample_patches(img, labels, per_class=per_class, seed=seed + k)
        if len(classes) == 0:
            raise ValueError(f"{file.name}：一个小块都取不到（圈的区域太小？）")
        scenes.append((file.stem, patches, classes))
    return scenes


def load_net(path) -> torch.nn.Module:
    """读一个 film.pt（train_patches.py 写出的参数），不是这个网络的参数就抛 ValueError。"""
    net = build_net()
    try:
        net.load_state_dict(torch.load(Path(path), map_location="cpu", weights_only=True))
    except Exception as err:  # 文件不存在、不是模型、不是这个网络的参数，都在这里
        raise ValueError(f"{path} 不是 train_patches.py 写出的模型参数（{type(err).__name__}: {str(err)[:200]}）") from err
    return net.eval()


def _parse(argv) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="训练认“这一小块是什么”的小网络，并整组留出验证")
    p.add_argument("notes", help="标注文件夹（每个画面一个 JSON）")
    p.add_argument("pictures", help="图片文件夹")
    p.add_argument("--out", required=True, help="输出文件夹")
    p.add_argument("--per-class", type=int, default=500, help="每个画面每一类最多取多少个小块")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold-models", action="store_true", help="把每一折的网络也存下来（fold_<组>.pt）")
    p.add_argument("--device", default="cpu", help="cpu / mps / cuda；只有 cpu 保证两次运行结果相同")
    p.add_argument("--groups", help="分组文件（CSV，两列 scene,group），一组里的画面一起留出")
    p.add_argument("--holdout-only", help="只轮流留出名字以它开头的组")
    p.add_argument("--blur", type=float, default=0.0, help="训练时 film、lit 随机模糊的最大 σ（像素），0 是不模糊")
    p.add_argument("--baseline", help="一个现成的 film.pt，在同一批留出的小块上对比")
    p.add_argument("--stress", action="store_true", help="留出的小块做三种小变动再认（只报不设线）")
    p.add_argument("--exclude", help="不做验证：去掉这几组（逗号分开），用其余画面训练一个模型")
    args = p.parse_args(argv)
    return args


def _fail(message: str) -> int:
    print(f"出错：{message}", file=sys.stderr)
    return 2


def main(argv=None) -> int:
    args = _parse(argv)
    # 选项写了但值是空的（比如脚本里变量没赋值），不悄悄当成没写。
    for option in ("groups", "holdout_only", "baseline", "exclude"):
        if getattr(args, option) is not None and not getattr(args, option).strip():
            return _fail(f"--{option.replace('_', '-')} 后面是空的")
    if not math.isfinite(args.blur) or args.blur < 0:
        return _fail("--blur 必须是不小于 0 的数")
    if args.exclude is not None:
        if args.groups is None:
            return _fail("--exclude 要和 --groups 一起用（按组名去掉）")
        if args.holdout_only is not None or args.baseline is not None or args.stress or args.fold_models:
            return _fail("--exclude 只训练一个模型、不做验证，不能和 --holdout-only、--baseline、--stress、--fold-models 一起用")
    try:
        scenes = load_scenes(Path(args.notes), Path(args.pictures), args.per_class, args.seed)
        groups = read_groups(args.groups) if args.groups is not None else None
        group_of = group_of_scenes([s[0] for s in scenes], groups)
        baseline = load_net(args.baseline) if args.baseline is not None else None
        if len(set(group_of.values())) < 2 and args.exclude is None:
            raise ValueError("留出验证至少要两组画面（没写分组时一个画面一组）")
        if args.holdout_only is not None and not any(g.startswith(args.holdout_only) for g in group_of.values()):
            raise ValueError(f"没有一组的名字以 {args.holdout_only!r} 开头")
    except ValueError as err:
        return _fail(str(err))
    out = Path(args.out)
    header = [
        f"画面 {len(scenes)} 个；每个画面每一类最多 {args.per_class} 个小块；训练 {args.epochs} 轮；种子 {args.seed}；"
        f"设备 {args.device}；模糊增强 σ 最大 {args.blur:g}（只加在 film、lit 上）",
        f"标注：{args.notes}",
    ]
    if args.groups is not None:
        loose = [s[0] for s in scenes if s[0] not in groups]
        header.append(f"分组：{args.groups}")
        # 漏写进分组的画面自己一组：和它同位置的画面就会在它的训练里，所以列出来让人核对。
        header.append("没写进分组的画面（各自一组）：" + ("、".join(loose) if loose else "没有"))

    if args.exclude is not None:
        drop = [g.strip() for g in args.exclude.split(",") if g.strip()]
        unknown = [g for g in drop if g not in set(group_of.values())]
        if not drop or unknown:
            return _fail("--exclude 里有不认识的组：" + "、".join(unknown or [args.exclude]))
        kept = [s for s in scenes if group_of[s[0]] not in drop]
        if not kept:
            return _fail("去掉这几组以后没有画面可以训练")
        out.mkdir(parents=True, exist_ok=True)
        net = train(np.concatenate([s[1] for s in kept]), np.concatenate([s[2] for s in kept]),
                    epochs=args.epochs, seed=args.seed, device=args.device, blur=args.blur)
        torch.save(net.state_dict(), out / "film.pt")
        text = ["认“这一小块是什么”的小网络：去掉几组画面训练一个模型（不做验证）", "=" * 40] + header + [
            "",
            "去掉的组：" + "、".join(drop),
            "去掉的画面：" + "、".join(s[0] for s in scenes if group_of[s[0]] in drop),
            "用来训练的画面：" + "、".join(s[0] for s in kept),
            "每一类的小块数：" + "、".join(
                f"{c} {int(v)}" for c, v in zip(rg.CLASSES, np.bincount(np.concatenate([s[2] for s in kept]), minlength=N_CLASSES))),
        ]
        (out / "report.txt").write_text("\n".join(text) + "\n", encoding="utf-8-sig")
        print(f"模型：{out / 'film.pt'}（没见过 {'、'.join(drop)}）")
        return 0

    out.mkdir(parents=True, exist_ok=True)

    def progress(done, total, name):
        print(f"  留出验证 {done}/{total}：{name}", flush=True)

    try:
        result = leave_groups_out(
            scenes, groups=groups, holdout_only=args.holdout_only, epochs=args.epochs, seed=args.seed,
            keep_nets=args.fold_models, device=args.device, progress=progress, baseline=baseline,
            stress=args.stress, blur=args.blur,
        )
    except ValueError as err:
        return _fail(str(err))
    for name, net in result.get("nets", {}).items():
        torch.save(net.state_dict(), out / f"fold_{name}.pt")
    final = train(
        np.concatenate([s[1] for s in scenes]), np.concatenate([s[2] for s in scenes]),
        epochs=args.epochs, seed=args.seed, device=args.device, blur=args.blur,
    )
    torch.save(final.state_dict(), out / "film.pt")
    if args.holdout_only is not None:
        header.append(f"只轮流留出名字以 {args.holdout_only} 开头的组")
    if args.baseline is not None:
        header.append(f"旧模型：{args.baseline}")
    (out / "report.txt").write_text(report_text(result, header, by_group=args.groups is not None), encoding="utf-8-sig")
    g = gates(result["total"])
    print(f"报告：{out / 'report.txt'}")
    print(f"模型：{out / 'film.pt'}（用全部 {len(scenes)} 个画面训练）")
    print("通过的条件：" + ("都满足" if g["passed"] else "没有全部满足，见报告"))
    if baseline is not None:
        verdict = compare(result["total"], result["total_baseline"])
        print("和旧模型比：" + ("过了" if verdict["passed"] else "没有过，见报告"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
