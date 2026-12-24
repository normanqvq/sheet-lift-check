# -*- coding: utf-8 -*-
"""Segmentation experiment: a small head on a frozen DINOv2 marks the uncovered layer. Compared with a
patch network trained from scratch, ResNet-18 and the rule program, one day held out at a time.

    python seg_compare.py time   <scenes> --out <folder> [--models ...] [--steps 50] [--device cpu] [--no-pretrained]
    python seg_compare.py train  <scenes> --out <folder> [--models ...] [--seeds 0 1 2] [--device cpu] [--no-pretrained]
    python seg_compare.py locked <scenes> --out <folder> [--models ...] [--seeds 0 1 2] [--device cpu]
    python seg_compare.py report <folder>
    python seg_compare.py export <folder> [--model dino_seg] [--seed 0] [--fold DAY] [--device cpu]
    python seg_compare.py final  <scenes> --out <folder> [--models small res18 dino_cls dino_seg] [--seeds 0 1 2]
    python seg_compare.py score  <new scenes> --out <folder of final> [--area-min 15000] [--report-only]
                                 [--sha256 FILE] [--allow-other-area]

timm is not a dependency of the project: run with `uv run --with timm`. Only public
weights are downloaded (DINOv2 and, for res18, ImageNet ResNet-18); pictures and results stay on this computer.

Scenes folder:
    scenes.csv          scene,day,lifted,locked,note
    <scene>.png         800x800 grey crop
    <scene>.truth.png   1 uncovered layer, 0 not, 255 ignored
    program.csv         optional: scene,verdict,area,cx,cy from the rule program

Models:
    small       patch network from scratch
    res18       ResNet-18 on the crop, fine-tuned (one answer per picture, no position)
    dino_cls    frozen DINOv2, one linear layer on pooled features (one answer per picture)
    dino_lin14  frozen DINOv2, linear head per 14 px patch
    dino_lin7   the same on windows enlarged twice
    dino_seg    frozen DINOv2, small convolutional head

Models, training settings and pass lines A to D were fixed before the first run. For the second
round the area limit was chosen after round one, and it and the lines A2 and C2 were fixed before
the new pictures were seen. All of them are constants in this file. "The plan"
in comments and reports means these. `score` needs new.sha256 (output of sha256sum) next to the
new scenes, runs once per set of new pictures and refuses to run again.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# 在线记录全关（timm 从 Hugging Face 下权重时不发使用统计）
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_patches as pp  # noqa: E402

# ======== 常量 ======== #

MODELS = ("prog", "small", "res18", "dino_cls", "dino_lin14", "dino_lin7", "dino_seg")
TRAINED = MODELS[1:]
SEG_MODELS = ("small", "dino_lin14", "dino_lin7", "dino_seg")
CLS_MODELS = ("res18", "dino_cls")
DINO_MODELS = ("dino_cls", "dino_lin14", "dino_lin7", "dino_seg")
WINDOW_MODELS = ("dino_lin7", "dino_seg")  # 整张裁块按窗读、重叠处取平均

IGNORE = 255
COLUMNS = ("scene", "day", "lifted", "locked", "note")
PROG_COLUMNS = ("scene", "verdict", "area", "cx", "cy")
PROG_LIFTED = ("ok",)  # 程序判 OK = 判成起来了
PROG_NOT = ("ng",)

DINO_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"
DINO_BLOCKS = (5, 11)  # 第 6 层和第 12 层（从 0 数）
MEAN = (0.485, 0.456, 0.406)  # ImageNet 的均值方差（灰度复制成三通道以后用）
STD = (0.229, 0.224, 0.225)

GAIN = (0.6, 1.8)   # 亮度的倍数，乘完截在 255
NOISE_MAX = 4.0     # 噪声标准差的上限（灰度级）
SHIFT = 8           # 平移最多几个像素（原图像素）
WEIGHT_CAP = 10.0   # 分割损失里料层那一类的权重封顶
WEIGHT_DECAY = 1e-2

# *** 分割模型“判成起来了”：最大一块（8 连通、原图像素）面积 ≥ 300 平方像素；300 是先定的，过线只看它 ***
AREA_MIN = 300
AREA_LEVELS = (100, 300, 1000, 3000)
CLS_MIN = 0.5            # res18、dino_cls：起来了的概率 ≥ 0.5 算判成起来了
NARROW_OPEN = (15, 45)
NARROW_MIN_PX = 2000     # 窄的部分合计不到这么多像素：D 不下结论
D_MARGIN = 0.10
B_MARGIN = 0.05
REQUIRED_SEEDS = ("0", "1", "2")  # 过线要三个种子都在

PLAN: Dict[str, dict] = {
    "small": dict(steps=3000, batch=16, lr=2e-3, cosine=True),
    "res18": dict(epochs=30, batch=16, lr=1e-4, cosine=False),
    "dino_cls": dict(steps=500, batch=16, lr=1e-3, cosine=False),
    "dino_lin14": dict(steps=1500, batch=2, lr=1e-3, cosine=True),
    "dino_lin7": dict(steps=1500, batch=8, lr=1e-3, cosine=True),
    "dino_seg": dict(steps=1500, batch=8, lr=1e-3, cosine=True),
}

RUN_FILE = "run.json"
ROWS_FILE = "rows.csv"
LOCKED_FILE = "locked_rows.csv"
OPSET = 17

ROW_COLUMNS = ("model", "seed", "fold", "scene", "day", "lifted", "prog_ng", "note", "judged", "prob", "largest", "lc_x", "lc_y",
               "iou", "pred_area", "truth_area", "area_err", "centre_dist", "empty", "narrow_px", "narrow_hit", "width")

PROG_NOTE = "*** 和 prog 比的时候：规则是看着这同一批照片调的，比较偏向规则；分割略差不说明它更差，分割更好才有说服力 ***"
BEFORE_NOTE = ("*** 只判“起来了没有”的 res18、dino_cls 可以靠“有没有吸嘴”猜对：它们在 before（吸之前拍的）上的数不说明认得出料层 ***")
FINAL_NOTE = "能不能防错放不由这个实验说：没起来的图太少。"

# ======== 第二轮的常量 ======== #

# *** 新图上分割模型（small、dino_seg）“判成起来了”：最大一块（8 连通、原图像素）≥ 15000 平方像素。
#     只用在 score 上；第一轮的 report 照旧用上面的 AREA_MIN = 300 ***
AREA_MIN_NEW = 15000
NEW_LEVELS = (3000, 7000, 15000, 30000)   # 分档表，只当参考
NEW_FEW = 10                              # 吸过以后没起来的不到这么多张：A2 过了也说明不了防错放
FINAL_MODELS = ("small", "res18", "dino_cls", "dino_seg")  # 两个线性头第二轮不训
FINAL_FOLD = "all"        # final 的模型存成 <模型>_s<种子>_all.pt：和按天留出的那些分得开
NEW_GROUPS = ("before", "after", "other")
NEW_SCENES_SHA = "new.sha256"
NEW_ROWS_FILE = "new_rows.csv"
NEW_RUN_FILE = "new_run.json"
NEW_REPORT_FILE = "new_report.txt"
NEW_PLAN = "second round"
NEW_ROW_COLUMNS = ("model", "seed", "scene", "day", "lifted", "note", "judged", "prob", "largest", "lc_x", "lc_y", "no_crop")

NEW_PROG_NOTE = ("*** 和 prog 比的时候：prog 的规则是在更早的图上调的；这一轮两边都没见过新图，比较比第一轮公平，"
                 "但规则的作者看过的图更多 ***")
CONCLUSION_A2_FAIL = "A2 没过：按面积判这条路停下。DINOv2 以后只当量大小、位置的工具，不当判定。"
CONCLUSION_C2_FAIL = "A2 过、C2 没过：不错放，但也不比规则省重拉，没有换的理由，停。"
CONCLUSION_BOTH = ("A2、C2 都过：值得往下做（写成判断逻辑的方案、走完整的检查）；*** 仍然不部署 ***，"
                   "而且 N0a 小的时候要等更多拉过以后没起来的图。")
FEW_AFTER = "张数太少，说明不了防错放"
NO_AFTER = "这一条等于没验"


# ======== 设置 ======== #


@dataclass
class Settings:
    """尺寸（像素）和每种模型的训练设置。"""

    crop: int = 800          # 裁块边长
    window: int = 266        # dino_lin7 / dino_seg 的窗
    stride: int = 178        # 读整张裁块时窗的步长：每个方向 4 个窗正好盖满 800
    up: int = 2              # 窗放大几倍再进 DINOv2（266 → 532，38×38 格）
    full_side: int = 812     # dino_cls / dino_lin14 把裁块缩放到的边长（58×58 格）
    res_side: int = 448      # res18 把裁块缩放到的边长
    small_window: int = 256  # small 训练用的窗
    pretrained: bool = True  # res18 用不用 ImageNet 权重
    plan: Dict[str, dict] = field(default_factory=lambda: copy.deepcopy(PLAN))

    def check(self) -> None:
        """尺寸对不上（窗盖不满裁块、窗放不进去）、步数不对，抛 ValueError。"""
        if self.window > self.crop or self.stride < 1 or (self.crop - self.window) % self.stride:
            raise ValueError(f"窗 {self.window}、步长 {self.stride} 盖不满 {self.crop} 的裁块")
        if self.window % 2:
            raise ValueError("窗的边长要是偶数（dino_seg 原图那一路步长 2）")
        if self.small_window % 4 or self.small_window > self.crop:
            raise ValueError("small 的窗要是 4 的倍数、不大于裁块")
        if set(self.plan) != set(TRAINED):
            raise ValueError(f"训练设置要正好是 {', '.join(TRAINED)} 这几种")
        for kind, p in self.plan.items():
            if p.get("steps" if kind != "res18" else "epochs", 0) < 1 or p.get("batch", 0) < 1:
                raise ValueError(f"{kind} 的步数（轮数）和每批个数都至少是 1")

    def as_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        try:
            s = cls(**d)
        except TypeError as err:
            raise ValueError(f"run.json 里的设置读不了（{err}）") from err
        s.check()
        return s


def default_settings(pretrained: bool = True) -> Settings:
    return Settings(pretrained=pretrained)


# ======== 画面 ======== #


class Scene(NamedTuple):
    name: str
    day: str
    lifted: int
    prog_ng: bool
    note: str
    img: np.ndarray     # [crop, crop] uint8
    truth: np.ndarray   # [crop, crop] uint8：0 / 1 / 255
    layer: np.ndarray   # 真值里料层像素的下标（拉平的），取窗时用


def _bad_name(name: str) -> bool:
    return any(ch in name for ch in pp.tp.BAD_NAME_CHARS) or name in (".", "..")


def _read_csv(path: Path, columns: Sequence[str]) -> List[dict]:
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fields = list(reader.fieldnames or [])
    except (OSError, UnicodeDecodeError, csv.Error) as err:
        raise ValueError(f"{path} 读不了（{err}）") from err
    if sorted(fields) != sorted(columns):
        raise ValueError(f"{path.name}：第一行要正好是 {','.join(columns)} 这几列")
    for k, row in enumerate(rows, start=2):
        # DictReader 把多出来的格子放在键 None 下面
        if None in row:
            raise ValueError(f"{path.name} 第 {k} 行：比第一行多了几列")
    return rows


def read_table(folder) -> Dict[str, dict]:
    """读 scenes.csv，返回 {画面名: {day, lifted, locked, note, prog_ng}}。格式不对抛 ValueError。"""
    path = Path(folder) / "scenes.csv"
    rows = _read_csv(path, COLUMNS)
    if not rows:
        raise ValueError(f"{path.name}：第一行下面至少要有一行")
    out: Dict[str, dict] = {}
    for k, row in enumerate(rows, start=2):
        scene, day = (row["scene"] or "").strip(), (row["day"] or "").strip()
        lifted, locked = (row["lifted"] or "").strip(), (row["locked"] or "").strip()
        note = (row["note"] or "").strip()
        if not scene or not day:
            raise ValueError(f"{path.name} 第 {k} 行：scene 和 day 都不能空着")
        # 画面名是文件名的开头、天是模型文件名的一部分：不能带路径
        if _bad_name(scene) or _bad_name(day):
            raise ValueError(f"{path.name} 第 {k} 行：画面名或者天里有不能当文件名的字符（{pp.tp.BAD_NAME_CHARS}）")
        if scene in out:
            raise ValueError(f"{path.name} 第 {k} 行：画面 {scene} 写了两次")
        if lifted not in ("0", "1") or locked not in ("0", "1"):
            raise ValueError(f"{path.name} 第 {k} 行：lifted 和 locked 只能是 0 或 1")
        # note 里别的字（例如 before）照原样留着，只有 prog_ng 这个词有意思
        prog_ng = "prog_ng" in re.split(r"[\s,;，；]+", note)
        if prog_ng and lifted != "1":
            raise ValueError(f"{path.name} 第 {k} 行：prog_ng 是“起来了但程序判 NG”，lifted 要是 1")
        out[scene] = dict(day=day, lifted=int(lifted), locked=int(locked), note=note, prog_ng=prog_ng)
    return out


def plan_folds(table: Dict[str, dict]) -> Tuple[List[str], Optional[str]]:
    """返回 (要轮流留出的天（按名字排，只看不锁的图）, 锁着的图是哪一天（没有锁着的图时 None）)。不对抛 ValueError。"""
    days = sorted({v["day"] for v in table.values() if not v["locked"]})
    if len(days) < 2:
        raise ValueError("不锁的图至少要有两天才能按天留出")
    if len({d.lower() for d in days}) != len(days):
        raise ValueError("有两天的名字只差大小写，存成文件会互相盖掉：改一个名字")
    locked_days = sorted({v["day"] for v in table.values() if v["locked"]})
    if len(locked_days) > 1:
        raise ValueError(f"锁着的图要是同一天的，现在有 {'、'.join(locked_days)}")
    locked_day = locked_days[0] if locked_days else None
    # *** 锁着的图用留出它那一天的那一折的模型打分：那一天要有不锁的图，那一折才存在 ***
    if locked_day is not None and locked_day not in days:
        raise ValueError(f"锁着的图那一天（{locked_day}）没有不锁的图：没有“没见过那一天”的那一折给它打分")
    return days, locked_day


def read_program(folder) -> Optional[Dict[str, dict]]:
    """读 program.csv（可以没有，没有返回 None），返回 {画面名: {judged, area, cx, cy}}；没报的是 None。格式不对抛 ValueError。"""
    path = Path(folder) / "program.csv"
    if not path.is_file():
        return None
    out: Dict[str, dict] = {}
    for k, row in enumerate(_read_csv(path, PROG_COLUMNS), start=2):
        scene, verdict = (row["scene"] or "").strip(), (row["verdict"] or "").strip().lower()
        if not scene or scene in out:
            raise ValueError(f"{path.name} 第 {k} 行：画面名空着或者写了两次")
        if verdict not in PROG_LIFTED + PROG_NOT:
            raise ValueError(f"{path.name} 第 {k} 行：verdict 只能是 OK 或 NG")
        nums = {}
        for key in ("area", "cx", "cy"):
            text = (row[key] or "").strip()
            try:
                nums[key] = float(text) if text else None
            except ValueError as err:
                raise ValueError(f"{path.name} 第 {k} 行：{key} 不是数") from err
        out[scene] = dict(judged=int(verdict in PROG_LIFTED), **nums)
    return out


def read_scene(folder, scene: str, crop: int) -> Tuple[np.ndarray, np.ndarray]:
    """读一个画面的裁块和真值图。不是 crop×crop、不是 8 位单通道、真值里有 0 / 1 / 255 以外的数，都抛 ValueError。"""
    folder = Path(folder)
    out = []
    for path in (folder / f"{scene}.png", folder / f"{scene}.truth.png"):
        # 用 imdecode 读：路径里有中文时 imread 在 Windows 上读不了
        img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED) if path.is_file() else None
        if img is None or img.ndim != 2 or img.dtype != np.uint8:
            raise ValueError(f"{path.name} 不存在或者不是 8 位单通道的图")
        if img.shape != (crop, crop):
            raise ValueError(f"{path.name} 是 {img.shape}，要 {crop}×{crop}")
        out.append(img)
    img, truth = out
    bad = set(np.unique(truth).tolist()) - {0, 1, IGNORE}
    if bad:
        raise ValueError(f"{scene}.truth.png 里有 {sorted(bad)[:5]}：只能是 0、1、{IGNORE}")
    return img, truth


def load_scenes(folder, table: Dict[str, dict], names: Sequence[str], crop: int) -> List[Scene]:
    """读 names 里的画面（按名字排）。没起来的真值里有料层、起来了的一个料层像素都没有，抛 ValueError。"""
    scenes = []
    for name in sorted(names):
        info = table[name]
        img, truth = read_scene(folder, name, crop)
        layer = np.flatnonzero(truth == 1)
        if not info["lifted"] and len(layer):
            raise ValueError(f"{name} 是没起来的，真值里却有 {len(layer)} 个料层像素（没起来的要全 0）")
        if info["lifted"] and not len(layer):
            raise ValueError(f"{name} 是起来了的，真值里一个料层像素都没有")
        scenes.append(Scene(name, info["day"], info["lifted"], info["prog_ng"], info["note"], img, truth, layer))
    return scenes


def _sha256_files(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode("utf-8") + b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


# ======== 训练时的变动 ======== #


def photometric(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """亮度乘 GAIN 之间的一个数（截在 255），再加标准差 0 到 NOISE_MAX 的噪声。x 是灰度（0 到 255），返回 float32。"""
    x = np.minimum(x.astype(np.float32) * np.float32(rng.uniform(*GAIN)), 255.0)
    x = x + np.float32(rng.uniform(0.0, NOISE_MAX)) * rng.standard_normal(x.shape).astype(np.float32)
    return np.clip(x, 0.0, 255.0).astype(np.float32)


def shift_crop(img: np.ndarray, truth: Optional[np.ndarray], rng: np.random.Generator) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """整张裁块平移 ±SHIFT 像素（整像素）：图按最近的像素补，真值移进来的地方是 255（不算）。"""
    dx, dy = (int(v) for v in rng.integers(-SHIFT, SHIFT + 1, 2))
    h, w = img.shape
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    if truth is None:
        return moved, None
    return moved, cv2.warpAffine(truth, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)


def sample_window(scene: Scene, size: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """从裁块里取一个 size×size 的窗，返回 (图, 真值)。"""
    crop = scene.img.shape[0]
    if scene.lifted and len(scene.layer) and rng.random() < 0.5:
        cy, cx = divmod(int(scene.layer[rng.integers(len(scene.layer))]), crop)
        y0 = min(max(cy - size // 2, 0), crop - size)
        x0 = min(max(cx - size // 2, 0), crop - size)
    else:
        y0, x0 = (int(v) for v in rng.integers(0, crop - size + 1, 2))
    return scene.img[y0:y0 + size, x0:x0 + size], scene.truth[y0:y0 + size, x0:x0 + size]


def resize_to(img: np.ndarray, side: int) -> np.ndarray:
    """方的灰度图缩放成 side×side（缩小用 INTER_AREA，放大用双线性）。"""
    if img.shape[0] == side:
        return img
    return cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA if side < img.shape[0] else cv2.INTER_LINEAR)


# ======== 网络 ======== #


def build_small() -> torch.nn.Sequential:
    """白纸小网络的结构（paper_patches.build_net：七层 3×3 卷积，每 4 像素一格），最后一层换成两类（不是料层 / 料层）。"""
    net = pp.build_net()
    last = net[-1]
    assert isinstance(last, torch.nn.Conv2d)
    net[-1] = torch.nn.Conv2d(last.in_channels, 2, 3, padding=1)
    return net


class DinoBackbone(torch.nn.Module):
    """timm 的 DINOv2 包一层：输入归一化以后的三通道图，返回 (CLS [N, C], 第 6 层各格 [N, C, h, w], 第 12 层各格 [N, C, h, w])。

    *** 永远是推理状态、不训练：train() 也不会把它切成训练状态 ***
    各格特征去掉了 CLS 和 4 个 register；两层都过最后的 LayerNorm（timm 的 norm=True）。
    """

    patch = 14

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.dim = int(model.embed_dim)
        for p in self.model.parameters():
            p.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True):
        return super().train(False)

    def forward(self, x: torch.Tensor):
        final, inter = self.model.forward_intermediates(x, indices=list(DINO_BLOCKS), return_prefix_tokens=True, norm=True,
                                                        output_fmt="NCHW")
        return final[:, 0], inter[0][0], inter[1][0]


def make_backbone(device: str, img_size: Optional[int] = None) -> torch.nn.Module:
    """读 DINOv2（timm 的 DINO_NAME，网上的公开权重），冻住、推理状态。

    img_size 不给：输入大小可变（dynamic_img_size，位置编码每次在线插值），训练和打分用。
    img_size 给了：固定输入大小，位置编码读权重时就插值好（导出 ONNX 用，图里没有插值这一步）。
    测试里换成一个小的假底子（同样的返回值）。
    """
    try:
        import timm  # 不是项目的依赖：uv run --with timm
    except ImportError as err:
        raise ValueError("没有 timm：用 uv run --with timm python seg_compare.py ... 来跑") from err
    kw: dict = dict(pretrained=True)
    if img_size:
        kw["img_size"] = int(img_size)
    else:
        kw["dynamic_img_size"] = True
    return DinoBackbone(timm.create_model(DINO_NAME, **kw)).to(device)


def make_resnet(pretrained: bool) -> torch.nn.Module:
    """torchvision 的 ResNet-18；pretrained 时用 ImageNet 权重（第一次会下载）。"""
    import torchvision

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    return torchvision.models.resnet18(weights=weights)


def _normalise(grey: torch.Tensor) -> torch.Tensor:
    """灰度 [N, 1, H, W]（÷ 255）复制成三通道，按 ImageNet 的均值方差归一化。"""
    x = torch.cat([grey, grey, grey], dim=1)
    mean = torch.tensor(MEAN, dtype=grey.dtype, device=grey.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=grey.dtype, device=grey.device).view(1, 3, 1, 1)
    return (x - mean) / std


def features(backbone: torch.nn.Module, grey: torch.Tensor):
    """灰度图过冻住的底子（不算梯度）。"""
    with torch.no_grad():
        return backbone(_normalise(grey))


class SegHead(torch.nn.Module):
    """dino_seg 的头：第 6、12 层特征 1×1 卷积到 64 → 放大到原图那一路的格子（266 的窗是 133×133）；原图那一路三层 3×3 卷积；
    拼起来过两层 3×3 卷积（64）再 1×1 到两类。输出每 2 像素一格。"""

    def __init__(self, dim: int):
        super().__init__()
        conv = torch.nn.Conv2d
        self.proj = conv(2 * dim, 64, 1)
        self.raw = torch.nn.Sequential(conv(1, 16, 3, padding=1), torch.nn.ReLU(), conv(16, 32, 3, stride=2, padding=1),
                                       torch.nn.ReLU(), conv(32, 32, 3, padding=1), torch.nn.ReLU())
        self.fuse = torch.nn.Sequential(conv(96, 64, 3, padding=1), torch.nn.ReLU(), conv(64, 64, 3, padding=1), torch.nn.ReLU(),
                                        conv(64, 2, 1))

    def forward(self, f6: torch.Tensor, f12: torch.Tensor, grey: torch.Tensor) -> torch.Tensor:
        r = self.raw(grey)
        f = self.proj(torch.cat([f6, f12], dim=1))
        f = F.interpolate(f, size=(int(r.shape[-2]), int(r.shape[-1])), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f, r], dim=1))


class SegModel(torch.nn.Module):
    """分割模型（small、dino_lin14、dino_lin7、dino_seg）可训练的部分。输入原图分辨率的灰度 [N, 1, H, W]（÷ 255），
    输出同样大小的两类分数 [N, 2, H, W]（各自的格子双线性放回原图大小）。底子不是它的子模块，不存进 .pt。"""

    def __init__(self, kind: str, dim: int, settings: Settings):
        super().__init__()
        self.kind, self.full_side, self.up = kind, settings.full_side, settings.up
        if kind == "small":
            self.head = build_small()
        elif kind in ("dino_lin14", "dino_lin7"):
            self.head = torch.nn.Conv2d(dim, 2, 1)
        elif kind == "dino_seg":
            self.head = SegHead(dim)
        else:
            raise ValueError(f"{kind} 不是分割模型")

    def forward(self, grey: torch.Tensor, backbone: Optional[torch.nn.Module] = None) -> torch.Tensor:
        h, w = int(grey.shape[-2]), int(grey.shape[-1])
        if self.kind == "small":
            out = self.head(grey)
        elif self.kind == "dino_lin14":
            x = F.interpolate(grey, size=(self.full_side, self.full_side), mode="bilinear", align_corners=False)
            out = self.head(features(backbone, x)[2])
        else:
            x = F.interpolate(grey, size=(h * self.up, w * self.up), mode="bilinear", align_corners=False)
            _, f6, f12 = features(backbone, x)
            # dino_seg 原图那一路看的是同一个窗、原来的分辨率
            out = self.head(f12) if self.kind == "dino_lin7" else self.head(f6, f12, grey)
        return F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)


class ClsModel(torch.nn.Module):
    """整张裁块的分类（res18、dino_cls）：输入已经缩放好的灰度 [N, 1, S, S]（÷ 255），输出 [N, 2]（没起来 / 起来了）。"""

    def __init__(self, kind: str, dim: int, pretrained: bool):
        super().__init__()
        self.kind = kind
        if kind == "res18":
            self.net = make_resnet(pretrained)
            self.net.fc = torch.nn.Linear(self.net.fc.in_features, 2)
        elif kind == "dino_cls":
            # 标准化用的均值方差：训练那一折的图（不做变动）算一遍，以后不变
            self.register_buffer("mean", torch.zeros(2 * dim))
            self.register_buffer("std", torch.ones(2 * dim))
            self.fc = torch.nn.Linear(2 * dim, 2)
        else:
            raise ValueError(f"{kind} 不是分类模型")

    def vector(self, grey: torch.Tensor, backbone: torch.nn.Module) -> torch.Tensor:
        cls, _, f12 = features(backbone, grey)
        return torch.cat([cls, f12.mean(dim=(2, 3))], dim=1)

    def forward(self, grey: torch.Tensor, backbone: Optional[torch.nn.Module] = None) -> torch.Tensor:
        if self.kind == "res18":
            return self.net(_normalise(grey))
        return self.fc((self.vector(grey, backbone) - self.mean) / self.std)


def new_model(kind: str, settings: Settings, backbone: Optional[torch.nn.Module], pretrained: Optional[bool] = None) -> torch.nn.Module:
    if kind in DINO_MODELS and backbone is None:
        raise ValueError(f"{kind} 要 DINOv2 的底子")
    dim = int(getattr(backbone, "dim", 0)) if backbone is not None else 0
    if kind in SEG_MODELS:
        return SegModel(kind, dim, settings)
    return ClsModel(kind, dim, settings.pretrained if pretrained is None else pretrained)


def load_model(kind: str, path, settings: Settings, backbone: Optional[torch.nn.Module]) -> torch.nn.Module:
    """读 train 存下的一个模型（res18 不再下载 ImageNet 权重，直接读存下的参数）。"""
    model = new_model(kind, settings, backbone, pretrained=False)
    try:
        model.load_state_dict(torch.load(Path(path), map_location="cpu", weights_only=True))
    except Exception as err:  # 文件不存在、不是这个模型的参数，都在这里
        raise ValueError(f"{path} 不是 {kind} 的模型参数（{type(err).__name__}: {str(err)[:200]}）") from err
    return model.eval()


def check_backbone(settings: Settings, backbone: torch.nn.Module) -> None:
    """窗放大以后、整张缩放以后的边长要是底子一格（14 像素）的整数倍。"""
    patch = int(getattr(backbone, "patch", 14))
    if (settings.window * settings.up) % patch or settings.full_side % patch:
        raise ValueError(f"窗放大后 {settings.window * settings.up}、整张缩放后 {settings.full_side} 都要是 {patch} 的倍数")


# ======== 训练 ======== #


def layer_weight(truths: Sequence[np.ndarray]) -> float:
    """分割损失里料层那一类的权重：训练像素里“不是 ÷ 料层”（255 不算），封顶 WEIGHT_CAP；没有料层像素时是 1。"""
    n0 = sum(int((t == 0).sum()) for t in truths)
    n1 = sum(int((t == 1).sum()) for t in truths)
    return min(n0 / n1, WEIGHT_CAP) if n1 else 1.0


def seg_loss(logits: torch.Tensor, target: torch.Tensor, weight: float) -> torch.Tensor:
    """交叉熵，料层那一类乘 weight；*** 255 的像素不算 ***。一批里全是 255 时损失是 0。"""
    if not bool((target != IGNORE).any()):
        return logits.sum() * 0.0
    w = torch.tensor([1.0, float(weight)], dtype=logits.dtype, device=logits.device)
    return F.cross_entropy(logits, target, weight=w, ignore_index=IGNORE)


def full_steps(kind: str, n_train: int, settings: Settings) -> int:
    """一折训练多少步：res18 是轮数 × 训练张数 ÷ 每批个数（向上取整），其余是表里的步数。"""
    p = settings.plan[kind]
    if kind == "res18":
        return max(1, math.ceil(p["epochs"] * n_train / p["batch"]))
    return int(p["steps"])


class _Stream:
    """一轮一轮地打乱训练图的下标，每次取 k 个（跨轮接着取）：res18、dino_cls 用。"""

    def __init__(self, n: int, rng: np.random.Generator):
        self.n, self.rng, self.buf = n, rng, np.zeros(0, np.int64)

    def take(self, k: int) -> np.ndarray:
        while len(self.buf) < k:
            self.buf = np.concatenate([self.buf, self.rng.permutation(self.n)])
        out, self.buf = self.buf[:k], self.buf[k:]
        return out


def _seg_batch(kind: str, scenes: Sequence[Scene], settings: Settings, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """一批训练用的 (灰度 [N, 1, S, S] ÷ 255, 真值 [N, S, S])：dino_lin14 是整张裁块（平移过），其余是窗。每张图被抽到的机会一样。"""
    pairs = []
    for _ in range(settings.plan[kind]["batch"]):
        scene = scenes[int(rng.integers(len(scenes)))]
        if kind == "dino_lin14":
            pairs.append(shift_crop(scene.img, scene.truth, rng))
        else:
            pairs.append(sample_window(scene, settings.small_window if kind == "small" else settings.window, rng))
    x = np.stack([photometric(img, rng) for img, _ in pairs])[:, None] / np.float32(255.0)
    return x.astype(np.float32), np.stack([t for _, t in pairs]).astype(np.int64)


def _cls_input(img: np.ndarray, side: int) -> np.ndarray:
    return resize_to(img.astype(np.float32), side) / np.float32(255.0)


def _cls_batch(kind: str, scenes: Sequence[Scene], idx: np.ndarray, settings: Settings, rng: np.random.Generator):
    side = settings.res_side if kind == "res18" else settings.full_side
    xs = []
    for i in idx:
        moved, _ = shift_crop(scenes[int(i)].img, None, rng)
        xs.append(_cls_input(photometric(moved, rng), side))
    return np.stack(xs)[:, None].astype(np.float32), np.array([scenes[int(i)].lifted for i in idx], np.int64)


def _set_stats(model: ClsModel, scenes: Sequence[Scene], settings: Settings, backbone, device: str) -> None:
    """dino_cls 的标准化：训练那一折的图（不做变动）的 768 维特征的均值和标准差。"""
    vecs = []
    with torch.no_grad():
        for start in range(0, len(scenes), 4):
            x = np.stack([_cls_input(s.img, settings.full_side) for s in scenes[start:start + 4]])[:, None]
            vecs.append(model.vector(torch.from_numpy(x).to(device), backbone).float().cpu())
    v = torch.cat(vecs)
    model.mean.copy_(v.mean(dim=0).to(device))
    model.std.copy_(v.std(dim=0, unbiased=False).clamp(min=1e-6).to(device))


def train_model(kind: str, scenes: Sequence[Scene], settings: Settings, seed: int, device: str,
                backbone: Optional[torch.nn.Module] = None, steps: Optional[int] = None,
                on_step: Optional[Callable[[int], None]] = None) -> torch.nn.Module:
    """用 scenes 训练一个模型，返回推理状态的模型（在 device 上）。"""
    if kind not in TRAINED:
        raise ValueError(f"{kind} 不是要训练的模型")
    if not scenes:
        raise ValueError("没有训练用的图")
    if backbone is not None:
        backbone.eval()
        check_backbone(settings, backbone)
    plan = settings.plan[kind]
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, zlib.crc32(kind.encode("utf-8"))])
    model = new_model(kind, settings, backbone).to(device)
    if kind == "dino_cls":
        _set_stats(model, scenes, settings, backbone, device)
    steps = full_steps(kind, len(scenes), settings) if steps is None else int(steps)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=plan["lr"], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0) if plan["cosine"] else None
    weight = layer_weight([s.truth for s in scenes]) if kind in SEG_MODELS else 1.0
    stream = _Stream(len(scenes), rng)
    model.train()
    for step in range(steps):
        if kind in SEG_MODELS:
            x, y = _seg_batch(kind, scenes, settings, rng)
            loss = seg_loss(model(torch.from_numpy(x).to(device), backbone), torch.from_numpy(y).to(device), weight)
        else:
            x, y = _cls_batch(kind, scenes, stream.take(plan["batch"]), settings, rng)
            loss = F.cross_entropy(model(torch.from_numpy(x).to(device), backbone), torch.from_numpy(y).to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        if on_step is not None:
            on_step(step)
    return model.eval()


# ======== 读数和量 ======== #


def window_starts(crop: int, window: int, stride: int) -> List[int]:
    """读整张裁块时每个方向窗的起点（像素）：800、266、178 时是 0、178、356、534，最后一个窗正好到 800。"""
    if window > crop or stride < 1 or (crop - window) % stride:
        raise ValueError(f"窗 {window}、步长 {stride} 盖不满 {crop}")
    return list(range(0, crop - window + 1, stride))


def layer_prob(kind: str, model: torch.nn.Module, backbone, img: np.ndarray, settings: Settings, device: str,
               chunk: int = 8) -> np.ndarray:
    """分割模型给一张裁块的每个像素“是料层”的概率 [H, W]（原图像素）。dino_lin7、dino_seg 按窗读，重叠的地方概率取平均。"""
    grey = torch.from_numpy(img.astype(np.float32) / np.float32(255.0))[None, None]
    with torch.no_grad():
        if kind not in WINDOW_MODELS:
            return torch.softmax(model(grey.to(device), backbone), dim=1)[0, 1].float().cpu().numpy()
        h, w = img.shape
        ys, xs = window_starts(h, settings.window, settings.stride), window_starts(w, settings.window, settings.stride)
        boxes = [(y, x) for y in ys for x in xs]
        acc = np.zeros((h, w), np.float64)
        cnt = np.zeros((h, w), np.float64)
        win = settings.window
        for start in range(0, len(boxes), chunk):
            part = boxes[start:start + chunk]
            x = torch.cat([grey[:, :, y:y + win, x0:x0 + win] for y, x0 in part]).to(device)
            p = torch.softmax(model(x, backbone), dim=1)[:, 1].float().cpu().numpy()
            for (y, x0), q in zip(part, p):
                acc[y:y + win, x0:x0 + win] += q
                cnt[y:y + win, x0:x0 + win] += 1
        return (acc / cnt).astype(np.float32)


def cls_prob(kind: str, model: torch.nn.Module, backbone, img: np.ndarray, settings: Settings, device: str) -> float:
    """分类模型给一张裁块“起来了”的概率。"""
    side = settings.res_side if kind == "res18" else settings.full_side
    x = torch.from_numpy(_cls_input(img, side))[None, None].to(device)
    with torch.no_grad():
        return float(torch.softmax(model(x, backbone), dim=1)[0, 1].cpu())


def largest_component(mask: np.ndarray) -> Tuple[int, float, float]:
    """最大的一块（8 连通）：(面积 平方像素, 中心 x, 中心 y)；一块都没有时 (0, nan, nan)。"""
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return 0, math.nan, math.nan
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return int(stats[k, cv2.CC_STAT_AREA]), float(cents[k, 0]), float(cents[k, 1])


def band_width(truth: np.ndarray) -> float:
    """真值料层的宽度（像素）= 4 × 料层里各像素到边界距离的平均（cv2.distanceTransform，255 和裁块外面都算边界外）；
    没有料层时 nan。只是给人看的一列，不进任何一条线。"""
    layer = (truth == 1).astype(np.uint8)
    if not layer.any():
        return math.nan
    # *** 四周补一圈 0：不补的话贴着裁块边的带会被当成伸到外面去，宽度算大 ***
    padded = cv2.copyMakeBorder(layer, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    d = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    return 4.0 * float(d[layer > 0].mean())


def narrow_part(truth: np.ndarray) -> np.ndarray:
    """真值料层里窄的部分（大约 15 到 45 像素宽的地方）：料层（== 1，255 和裁块外面都算不是）用 45×45 的椭圆做开运算会被去掉、
    用 15×15 的椭圆做开运算不会被去掉的像素。"""
    layer = (truth == 1).astype(np.uint8)
    lo, hi = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) for k in NARROW_OPEN)
    # *** 裁块外面补 0（opencv 默认把外面当成料层，贴着边的带就算宽了） ***
    keep_lo = cv2.morphologyEx(layer, cv2.MORPH_OPEN, lo, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    keep_hi = cv2.morphologyEx(layer, cv2.MORPH_OPEN, hi, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return (layer > 0) & keep_lo & ~keep_hi


def _centre(mask: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def seg_metrics(prob: np.ndarray, truth: np.ndarray) -> dict:
    """一张图的分割读数和真值比。

    判没判成起来了：圈出来的料层（概率 > 0.5，即两类里料层大）最大一块 ≥ AREA_MIN；*** 这一步不去掉真值里 255 的像素 ***。
    IoU、面积、中心：*** 只算真值不是 255 的像素 ***。圈出来的是空的（不算 255 的地方一个料层像素都没有）时没有中心差，empty = 1。
    窄的部分：narrow_px 是真值里窄的部分的像素数，narrow_hit 是其中圈成料层的。
    """
    pred = prob > 0.5
    largest, lx, ly = largest_component(pred)
    valid = truth != IGNORE
    p, t = pred & valid, truth == 1
    pa, ta = int(p.sum()), int(t.sum())
    union = int((p | t).sum())
    iou = int((p & t).sum()) / union if union else math.nan
    dist = math.nan
    if pa and ta:
        (px, py), (tx, ty) = _centre(p), _centre(t)
        dist = math.hypot(px - tx, py - ty)
    nar = narrow_part(truth)
    return dict(judged=int(largest >= AREA_MIN), prob=None, largest=largest, lc_x=lx, lc_y=ly, iou=iou, pred_area=pa,
                truth_area=ta, area_err=(pa - ta) / ta if ta else math.nan, centre_dist=dist, empty=int(pa == 0),
                narrow_px=int(nar.sum()), narrow_hit=int((nar & pred).sum()), width=band_width(truth))


def cls_metrics(prob: float, truth: np.ndarray) -> dict:
    return dict(judged=int(prob >= CLS_MIN), prob=prob, truth_area=int((truth == 1).sum()), width=band_width(truth))


def prog_metrics(entry: dict, truth: np.ndarray) -> dict:
    """程序的判定（OK 算判成起来了）。"""
    t = truth == 1
    ta = int(t.sum())
    out = dict(judged=entry["judged"], truth_area=ta, width=band_width(truth), empty=int(entry["area"] is None))
    if entry["area"] is not None:
        out["pred_area"] = entry["area"]
        out["area_err"] = (entry["area"] - ta) / ta if ta else math.nan
    if entry["cx"] is not None and entry["cy"] is not None and ta:
        tx, ty = _centre(t)
        out["centre_dist"] = math.hypot(entry["cx"] - tx, entry["cy"] - ty)
    return out


def _base(kind: str, seed, fold: str, s: Scene) -> dict:
    return dict(model=kind, seed=seed, fold=fold, scene=s.name, day=s.day, lifted=s.lifted, prog_ng=int(s.prog_ng), note=s.note)


def score_scenes(kind: str, model, backbone, scenes: Sequence[Scene], settings: Settings, device: str, seed, fold: str) -> List[dict]:
    """给 scenes 打分，一张图一行（rows.csv 的列）。"""
    rows = []
    for s in scenes:
        if kind in SEG_MODELS:
            m = seg_metrics(layer_prob(kind, model, backbone, s.img, settings, device), s.truth)
        else:
            m = cls_metrics(cls_prob(kind, model, backbone, s.img, settings, device), s.truth)
        rows.append(dict(_base(kind, seed, fold, s), **m))
    return rows


def prog_rows(program: Dict[str, dict], scenes: Sequence[Scene]) -> List[dict]:
    return [dict(_base("prog", "", s.day, s), **prog_metrics(program[s.name], s.truth)) for s in scenes]


# ======== rows.csv、run.json ======== #


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}" if math.isfinite(float(v)) else ""
    return str(v)


def write_rows(path: Path, rows: Sequence[dict], append: bool = True) -> None:
    new = not append or not path.exists()
    with open(path, "a" if append else "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(ROW_COLUMNS)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in ROW_COLUMNS])


def read_rows(path: Path) -> List[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != ROW_COLUMNS:
            raise ValueError(f"{path.name} 的列不对：不是这个版本的脚本写的")
        return list(reader)


def _num(row: dict, key: str) -> float:
    text = row.get(key, "")
    return float(text) if text not in ("", None) else math.nan


def run_key(kind: str, seed, fold: str) -> str:
    return f"{kind}/{seed}/{fold}"


def model_path(out: Path, kind: str, seed, fold: str) -> Path:
    return Path(out) / "models" / f"{kind}_s{seed}_{fold}.pt"


def read_run(out: Path) -> dict:
    path = Path(out) / RUN_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ValueError(f"{path} 读不了（{err}）：先跑 train") from err


def write_run(out: Path, run: dict, name: str = RUN_FILE) -> None:
    tmp = Path(out) / (name + ".tmp")
    tmp.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, Path(out) / name)


def _not_final(run: dict, out: Path) -> None:
    """第一轮的命令（locked、report、export）不认 final 的输出文件夹（那里没有折，只有全部画面训练的模型）。"""
    if run.get("mode") == "final":
        raise ValueError(f"{out} 是 final 的输出文件夹（全部画面训练、没有折）：第一轮的命令不用它，新图用 score")


def _done(rows: Sequence[dict], run: dict) -> Dict[str, int]:
    """rows.csv 里已经有的（模型、种子、折）和行数；某一折的行数不对（上次写到一半）抛 ValueError。"""
    count: Dict[str, int] = {}
    for r in rows:
        key = run_key(r["model"], r["seed"], r["fold"])
        count[key] = count.get(key, 0) + 1
    for key, n in count.items():
        fold = key.rsplit("/", 1)[1]
        want = sum(1 for v in run["scenes"].values() if v["day"] == fold)
        if n != want:
            raise ValueError(f"rows.csv 里 {key} 有 {n} 行，应该 {want} 行：上次可能写到一半，查过以后删掉这几行再续跑")
    return count


def _device(name: str) -> str:
    """检查 --device：只认 cpu / mps；这台电脑上没有 MPS 时抛 ValueError。"""
    if name not in ("cpu", "mps"):
        raise ValueError(f"--device 只能是 cpu 或 mps，不是 {name!r}")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("--device mps：这台电脑上没有可用的 MPS")
    return name


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


# ======== train ======== #


def run_train(folder, out, models: Sequence[str] = MODELS, seeds: Sequence[int] = (0, 1, 2), device: str = "cpu",
              settings: Optional[Settings] = None) -> int:
    """每个种子、每种模型、每一折训练并给留出的那一天打分，写 rows.csv；能续跑。*** 锁着的图连读都不读 ***"""
    settings = settings or default_settings()
    settings.check()
    folder, out = Path(folder), Path(out)
    _device(device)
    table = read_table(folder)
    folds, locked_day = plan_folds(table)
    unlocked = sorted(n for n, v in table.items() if not v["locked"])
    locked = sorted(n for n, v in table.items() if v["locked"])
    program = read_program(folder) if "prog" in models else None
    if program is not None:
        missing = [n for n in unlocked if n not in program]
        if missing:
            raise ValueError(f"program.csv 里缺这几张不锁的图：{missing[:5]}")
    # *** 只对不锁的图的文件算 sha256：锁着的图的文件不打开 ***
    data_sha = _sha256_files([folder / f"{n}{ext}" for n in unlocked for ext in (".png", ".truth.png")])
    prog_path = folder / "program.csv"
    # 设备、程序的判定也进 run.json：换了设备（cpu / mps 的数不完全一样）或者 program.csv 改过就不能续跑
    header = dict(script="seg_compare.py", settings=settings.as_dict(), device=device,
                  program_sha256=hashlib.sha256(prog_path.read_bytes()).hexdigest() if prog_path.is_file() else None,
                  scenes_sha256=hashlib.sha256((folder / "scenes.csv").read_bytes()).hexdigest(), data_sha256=data_sha,
                  folds=folds, locked_day=locked_day, locked_scenes=locked,
                  scenes={n: dict(day=table[n]["day"], lifted=table[n]["lifted"], prog_ng=table[n]["prog_ng"], note=table[n]["note"])
                          for n in unlocked})
    if (out / RUN_FILE).exists():
        run = read_run(out)
        changed = [k for k in header if run.get(k) != header[k]]
        if changed:
            raise ValueError(f"输出文件夹里上一次的 run.json 和这一次不一样（{', '.join(changed)}）：设备、步数、画面表、程序的判定、"
                             f"图或者真值改过就不能续跑，"
                             f"换一个新的输出文件夹")
    else:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError(f"输出文件夹 {out} 里已经有东西、却没有 run.json：换一个新的文件夹，或者先把它清空")
        out.mkdir(parents=True, exist_ok=True)
        run = dict(header, runs={})
        write_run(out, run)
    (out / "models").mkdir(exist_ok=True)
    scenes = load_scenes(folder, table, unlocked, settings.crop)
    done = _done(read_rows(out / ROWS_FILE), run)

    if "prog" in models:
        if program is None:
            print("没有 program.csv：prog 不进表")
        else:
            for fold in folds:
                if run_key("prog", "", fold) not in done:
                    write_rows(out / ROWS_FILE, prog_rows(program, [s for s in scenes if s.day == fold]))

    backbone = None
    # 种子放在最外面：时间不够、减成种子 0 一个时，种子 0 的所有模型先跑完
    for seed in seeds:
        for kind in TRAINED:
            if kind not in models:
                continue
            for fold in folds:
                key = run_key(kind, seed, fold)
                if key in done:
                    continue
                if kind in DINO_MODELS and backbone is None:
                    backbone = make_backbone(device)
                train_set = [s for s in scenes if s.day != fold]
                held = [s for s in scenes if s.day == fold]
                t0 = time.perf_counter()
                model = train_model(kind, train_set, settings, seed, device, backbone)
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, model_path(out, kind, seed, fold))
                rows = score_scenes(kind, model, backbone, held, settings, device, seed, fold)
                seconds = time.perf_counter() - t0
                # 记下这个模型用哪些图训练、当时锁着哪些图：locked 靠它拒绝见过锁着那一组的模型
                run["runs"][key] = dict(trained_on=[s.name for s in train_set], held_out=[s.name for s in held],
                                        locked_scenes=locked, device=device, seconds=round(seconds, 1))
                write_run(out, run)
                write_rows(out / ROWS_FILE, rows)
                print(f"{kind} 种子 {seed} 留出 {fold}：训练 {len(train_set)} 张、打分 {len(held)} 张，用时 {seconds:.0f} 秒", flush=True)
    print(f"写好了 {out / ROWS_FILE}")
    return 0


# ======== time ======== #


def run_time(folder, out, models: Sequence[str] = TRAINED, steps: int = 50, n_seeds: int = 3, device: str = "cpu",
             settings: Optional[Settings] = None) -> str:
    """每种模型在第一折上试跑 steps 步，报每步多少秒、全部折 × 种子估计要多少小时。不给留出的图打分，锁着的图不读。"""
    settings = settings or default_settings()
    settings.check()
    _device(device)
    if steps < 2:
        raise ValueError("--steps 至少是 2（第一步不计时）")
    folder, out = Path(folder), Path(out)
    table = read_table(folder)
    folds, _ = plan_folds(table)
    unlocked = sorted(n for n, v in table.items() if not v["locked"])
    scenes = load_scenes(folder, table, unlocked, settings.crop)
    train_set = [s for s in scenes if s.day != folds[0]]
    n_train = {f: sum(1 for s in scenes if s.day != f) for f in folds}
    lines = [f"试跑：第一折（留出 {folds[0]}），训练 {len(train_set)} 张，每种模型 {steps} 步，设备 {device}",
             "*** 试跑的数只用来估时间，不能引用；不看留出的图 ***"]
    backbone = None
    kinds = [k for k in TRAINED if k in models]
    if any(k in DINO_MODELS for k in kinds):
        backbone = make_backbone(device)
        check_backbone(settings, backbone)
        with torch.no_grad():
            for side in (settings.full_side, settings.window * settings.up):
                f12 = backbone(torch.zeros(1, 3, side, side, device=device))[2]
                lines.append(f"底子：{side}×{side} 的输入 → {int(f12.shape[-2])}×{int(f12.shape[-1])} 格，每格 {int(f12.shape[1])} 维")
    total = 0.0
    for kind in kinds:
        stamps: List[float] = []

        def tick(_step: int) -> None:
            _sync(device)
            stamps.append(time.perf_counter())

        train_model(kind, train_set, settings, 0, device, backbone, steps=steps, on_step=tick)
        per_step = (stamps[-1] - stamps[0]) / (len(stamps) - 1)
        planned = sum(full_steps(kind, n_train[f], settings) for f in folds)
        hours = per_step * planned * n_seeds / 3600.0
        total += hours
        lines.append(f"  {kind:<11s} 每步 {per_step:.3f} 秒；{len(folds)} 折 × {n_seeds} 个种子共 {planned * n_seeds} 步，约 {hours:.2f} 小时")
    lines.append(f"合计约 {total:.2f} 小时（不含读底子、dino_cls 先算一遍标准化、给留出的图打分的时间）")
    if total > 24:
        lines.append("*** 超过 24 小时：方案说在看到任何结果以前减成种子 0 一个（train --seeds 0） ***")
    text = "\n".join(lines) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / "time.txt").write_text(text, encoding="utf-8-sig")
    print(text)
    return text


# ======== locked ======== #


def run_locked(folder, out, models: Sequence[str] = TRAINED, seeds: Sequence[int] = (0, 1, 2), device: str = "cpu") -> int:
    folder, out = Path(folder), Path(out)
    _device(device)
    run = read_run(out)
    _not_final(run, out)
    # *** 只跑一次：结果已经在了就停下，不覆盖 ***
    if (out / LOCKED_FILE).exists():
        raise ValueError(f"{out / LOCKED_FILE} 已经有了：锁着的那一组只跑一次，不覆盖")
    table = read_table(folder)
    locked = sorted(n for n, v in table.items() if v["locked"])
    if not locked:
        raise ValueError("scenes.csv 里没有锁着的图")
    _, locked_day = plan_folds(table)
    if run.get("locked_scenes") != locked or run.get("locked_day") != locked_day:
        raise ValueError("run.json 写的锁着的图和 scenes.csv 里的不一样：这些模型训练时锁着的不是这一组")
    if hashlib.sha256((folder / "scenes.csv").read_bytes()).hexdigest() != run.get("scenes_sha256"):
        raise ValueError("scenes.csv 在 train 以后改过：不知道模型训练时用的是不是现在这张表")
    settings = Settings.from_dict(run["settings"])
    same_day = {n for n, v in table.items() if v["day"] == locked_day}
    todo, missing = [], []
    for seed in seeds:
        for kind in TRAINED:
            if kind not in models:
                continue
            key = run_key(kind, seed, locked_day)
            entry = run.get("runs", {}).get(key)
            path = model_path(out, kind, seed, locked_day)
            if entry is None or not path.is_file():
                missing.append(key)
                continue
            # *** 只认训练时锁着的正是这一组的模型，而且它的训练图里没有锁着的图、没有那一天的图 ***
            if entry.get("locked_scenes") != locked:
                raise ValueError(f"{key}：run.json 没写明训练时锁着的是这一组，不能拿来给它打分")
            seen = set(entry.get("trained_on", [])) & (set(locked) | same_day)
            if seen:
                raise ValueError(f"{key} 训练时用过锁着的图或者 {locked_day} 那一天的图：{sorted(seen)[:5]}")
            todo.append((kind, seed, path))
    if missing:
        raise ValueError(f"缺这几个模型（留出 {locked_day} 的那一折）：{', '.join(missing)}。锁着的那一组只跑一次："
                         f"全部训练完再跑，或者用 --models / --seeds 只选跑完了的")
    program = read_program(folder)
    # *** program.csv 在、却缺锁着的图：不悄悄丢掉 prog，停下 ***
    if program is not None and any(n not in program for n in locked):
        raise ValueError(f"program.csv 里缺锁着的图：{[n for n in locked if n not in program][:5]}。补上再跑（锁着的那一组只跑一次）")
    scenes = load_scenes(folder, table, locked, settings.crop)
    backbone = None
    rows: List[dict] = []
    if program is None:
        print("没有 program.csv：prog 不在锁着的那一组里")
    else:
        rows += prog_rows(program, scenes)
    for kind, seed, path in todo:
        if kind in DINO_MODELS and backbone is None:
            backbone = make_backbone(device)
        model = load_model(kind, path, settings, backbone).to(device)
        rows += score_scenes(kind, model, backbone, scenes, settings, device, seed, locked_day)
    tmp = out / (LOCKED_FILE + ".tmp")
    write_rows(tmp, rows, append=False)
    os.replace(tmp, out / LOCKED_FILE)
    print("\n".join(locked_lines(read_rows(out / LOCKED_FILE))))
    return 0


# ======== 报告 ======== #


class Results:
    """rows.csv 按（模型、种子）排好：by[(模型, 种子)] = {画面: 行}。info 是 run.json 里不锁的图。"""

    def __init__(self, info: Dict[str, dict], rows: Sequence[dict]):
        self.info = info
        self.by: Dict[Tuple[str, str], Dict[str, dict]] = {}
        for r in rows:
            self.by.setdefault((r["model"], r["seed"]), {})[r["scene"]] = r

    def seeds(self, model: str) -> List[str]:
        return sorted((s for m, s in self.by if m == model), key=lambda s: (s == "", int(s) if s.isdigit() else 0))

    def complete(self, model: str, seed: str) -> bool:
        return set(self.by.get((model, seed), {})) == set(self.info)

    def names(self, which: str) -> List[str]:
        if which == "not_lifted":
            return sorted(n for n, v in self.info.items() if not int(v["lifted"]))
        if which == "lifted":
            return sorted(n for n, v in self.info.items() if int(v["lifted"]))
        if which == "prog_ng":
            return sorted(n for n, v in self.info.items() if v["prog_ng"])
        raise KeyError(which)


def judged(row: dict, area: Optional[int] = None) -> bool:
    """这一行判没判成起来了；分割模型给了 area 时按最大一块 ≥ area 算（过线只用 AREA_MIN）。"""
    if area is not None and row["model"] in SEG_MODELS:
        return _num(row, "largest") >= area
    return row["judged"] == "1"


def k_of_n(k: int, n: int, bound: bool = False) -> str:
    """写成“N 张里 k 张”；bound 时 0 张再写上大约的上限 3 ÷ N。"""
    if n == 0:
        return "0 张（没有这样的图）"
    text = f"{n} 张里 {k} 张"
    if bound and k == 0:
        text += f"（大约不超过 3 ÷ {n} = {3 / n:.0%}）"
    return text


def _seed_label(seed: str) -> str:
    return f"种子 {seed}" if seed else "（不分种子）"


def _quart(values: Sequence[float], digits: int = 3) -> str:
    v = [x for x in values if math.isfinite(x)]
    if not v:
        return "没有数"
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    return f"中位数 {q2:.{digits}f}（四分位 {q1:.{digits}f} 到 {q3:.{digits}f}，{len(v)} 张）"


def _median(values: Sequence[float]) -> float:
    v = [x for x in values if math.isfinite(x)]
    return float(np.median(v)) if v else math.nan


def _values(res: Results, model: str, seed: str, names: Sequence[str], key: str) -> List[float]:
    got = res.by.get((model, seed), {})
    return [_num(got[n], key) for n in names if n in got]


def _note_label(note: str) -> str:
    return f"note={note}" if note else "note 空着"


def count_lines(res: Results, names: Sequence[str], want: bool, bound: bool, indent: str = "    ") -> List[str]:
    """每个模型、每个种子：names 里判成 want（起来了 / 没起来）的有几张，再报种子之间的范围。"""
    lines = []
    for model in MODELS:
        seeds = res.seeds(model)
        if not seeds:
            continue
        parts, ks = [], []
        for s in seeds:
            got = res.by[(model, s)]
            have = [n for n in names if n in got]
            k = sum(judged(got[n]) == want for n in have)
            ks.append(k)
            parts.append(f"{_seed_label(s)} {k_of_n(k, len(have), bound)}" + ("" if res.complete(model, s) else "（缺折，不全）"))
        spread = f"；范围 {min(ks)} 到 {max(ks)} 张" if len(ks) > 1 else ""
        lines.append(f"{indent}{model:<11s} " + "；".join(parts) + spread)
    return lines


def by_note_lines(res: Results) -> List[str]:
    """没起来判成起来了，按 note 分开再数一遍（例如 before 和别的分开）。"""
    nl = res.names("not_lifted")
    notes = sorted({res.info[n].get("note", "") for n in nl})
    if len(notes) < 2:
        return []
    lines = ["  按 note 分开："]
    for note in notes:
        names = [n for n in nl if res.info[n].get("note", "") == note]
        lines.append(f"    {_note_label(note)}（{len(names)} 张）：")
        lines += count_lines(res, names, True, bound=True, indent="      ")
    return lines


def level_lines(res: Results) -> List[str]:
    """分割模型按最大一块的面积分四档：没起来判成起来了、起来了判成没起来各几张。"""
    nl, li = res.names("not_lifted"), res.names("lifted")
    head = " ".join(f"≥{a:<5d}" for a in AREA_LEVELS)
    lines = [f"  分割模型按最大一块的面积（平方像素）分档，过线只看 {AREA_MIN}（没起来 {len(nl)} 张，起来了 {len(li)} 张）：",
             f"    模型        种子   没起来判成起来了：{head}   起来了判成没起来：{head}"]
    for model in SEG_MODELS:
        for s in res.seeds(model):
            got = res.by[(model, s)]
            a = [sum(judged(got[n], lv) for n in nl if n in got) for lv in AREA_LEVELS]
            b = [sum(not judged(got[n], lv) for n in li if n in got) for lv in AREA_LEVELS]
            lines.append(f"    {model:<11s} {s:>4s}   {'':16s}  " + " ".join(f"{v:<6d}" for v in a)
                         + f"   {'':16s}  " + " ".join(f"{v:<6d}" for v in b))
    return lines


def wrong_lists(res: Results) -> List[str]:
    """没起来却被判成起来了的是哪几张、圈在哪。"""
    lines = []
    for model in MODELS:
        for s in res.seeds(model):
            got = res.by[(model, s)]
            bad = [n for n in res.names("not_lifted") if n in got and judged(got[n])]
            what = []
            for n in bad:
                r = got[n]
                if model in SEG_MODELS:
                    what.append(f"{n}（最大一块 {int(_num(r, 'largest'))} 平方像素，中心 ({_num(r, 'lc_x'):.0f}, {_num(r, 'lc_y'):.0f})）")
                elif model == "prog":
                    what.append(n)
                else:
                    what.append(f"{n}（概率 {_num(r, 'prob'):.2f}）")
            if what:
                lines.append(f"    {model} {_seed_label(s)}：" + "、".join(what))
    return lines


def seg_quality_lines(res: Results) -> List[str]:
    """起来了的图上的 IoU、面积、中心（只有分割模型）。"""
    li = res.names("lifted")
    days = sorted({res.info[n]["day"] for n in li})
    lines = []
    for model in SEG_MODELS:
        for s in res.seeds(model):
            got = res.by[(model, s)]
            per_day = []
            for d in days:
                m = _median([_num(got[n], "iou") for n in li if n in got and res.info[n]["day"] == d])
                per_day.append(f"{d} {m:.3f}" if math.isfinite(m) else f"{d} -")
            have = [n for n in li if n in got]
            empty = sum(1 for n in have if got[n]["empty"] == "1")
            lines.append(f"    {model:<11s} 种子 {s}：IoU {_quart(_values(res, model, s, li, 'iou'))}；按天的中位数 {'，'.join(per_day)}")
            lines.append(f"    {'':11s}         面积的相对误差（圈的 − 真的）÷ 真的 {_quart(_values(res, model, s, li, 'area_err'))}")
            lines.append(f"    {'':11s}         中心差（像素）{_quart(_values(res, model, s, li, 'centre_dist'), 1)}；"
                         f"没圈出东西的 {k_of_n(empty, len(have))}（不进中心差）")
    return lines


def narrow_recall(res: Results, model: str, seed: str) -> Tuple[float, int, int, int]:
    """窄的部分认出了几成：(sum(narrow_hit) ÷ sum(narrow_px), 合计像素, narrow_px > 0 的张数, 认出的像素)，在留出的起来了的图上。"""
    got = res.by.get((model, seed), {})
    rows = [got[n] for n in res.names("lifted") if n in got]
    px = sum(int(_num(r, "narrow_px")) for r in rows if math.isfinite(_num(r, "narrow_px")))
    hit = sum(int(_num(r, "narrow_hit")) for r in rows if math.isfinite(_num(r, "narrow_hit")))
    scenes = sum(1 for r in rows if _num(r, "narrow_px") > 0)
    return (hit / px if px else math.nan), px, scenes, hit


def narrow_lines(res: Results) -> List[str]:
    lines = [f"  窄的部分：真值料层里用 {NARROW_OPEN[1]}×{NARROW_OPEN[1]} 的椭圆做开运算会去掉、用 {NARROW_OPEN[0]}×{NARROW_OPEN[0]} 的不会去掉的像素"
             f"（大约 {NARROW_OPEN[0]} 到 {NARROW_OPEN[1]} 像素宽的地方）；认出 = 这些像素里圈成料层的比例"]
    for model in SEG_MODELS:
        for s in res.seeds(model):
            rec, px, n, hit = narrow_recall(res, model, s)
            lines.append(f"    {model:<11s} 种子 {s}：{px} 个像素里认出 {hit} 个（{rec:.3f}），有窄的部分的图 {n} 张")
    return lines


def _missing(res: Results, models: Sequence[str]) -> List[str]:
    return [f"{m} 种子 {s}" for m in models for s in REQUIRED_SEEDS if not res.complete(m, s)]


def _no_verdict(miss: List[str]) -> str:
    return f"      缺 {'、'.join(miss)}（或者有的折没跑完）：这条线不下结论"


def _mean_median(res: Results, model: str, names: Sequence[str]) -> float:
    """三个种子各自的 IoU 中位数，再取平均。"""
    return float(np.mean([_median(_values(res, model, s, names, "iou")) for s in REQUIRED_SEEDS]))


def line_a(res: Results) -> Tuple[Optional[bool], List[str]]:
    """A 错的方向：dino_seg 在不锁的没起来的图上，三个种子都是 0 张判成起来了。"""
    nl = res.names("not_lifted")
    lines = [f"  A 错的方向（dino_seg，没起来的 {len(nl)} 张，三个种子都要 0 张判成起来了）"]
    ks = {}
    for s in REQUIRED_SEEDS:
        got = res.by.get(("dino_seg", s))
        if got is not None:
            ks[s] = [n for n in nl if n in got and judged(got[n])]
            lines.append(f"      种子 {s}：{k_of_n(len(ks[s]), len([n for n in nl if n in got]), bound=True)}")
    miss = _missing(res, ["dino_seg"])
    if miss:
        return None, lines + [_no_verdict(miss)]
    if not nl:
        return None, lines + ["      没有没起来的图：这条线不下结论"]
    if all(not v for v in ks.values()):
        return True, lines + ["      过"]
    lines.append("      没过：实验结论是“没过”。判错的图和圈的位置：")
    for s, bad in ks.items():
        for n in bad:
            r = res.by[("dino_seg", s)][n]
            lines.append(f"        种子 {s} {n}：最大一块 {int(_num(r, 'largest'))} 平方像素，中心 ({_num(r, 'lc_x'):.0f}, {_num(r, 'lc_y'):.0f})")
    return False, lines


def line_b(res: Results) -> Tuple[Optional[bool], List[str]]:
    """B 圈得准：IoU 中位数（三个种子的平均）dino_seg 比 small 高 0.05 以上，而且没有哪一天低 0.05 以上。"""
    lines = [f"  B 圈得准（起来了的图的 IoU 中位数，三个种子的平均：dino_seg − small ≥ {B_MARGIN}，而且没有哪一天低 {B_MARGIN} 以上）"]
    miss = _missing(res, ["dino_seg", "small"])
    if miss:
        return None, lines + [_no_verdict(miss)]
    li = res.names("lifted")
    if not li:
        return None, lines + ["      没有起来了的图：这条线不下结论"]
    seg, small = _mean_median(res, "dino_seg", li), _mean_median(res, "small", li)
    diff = seg - small
    lines.append(f"      dino_seg {seg:.3f}，small {small:.3f}，差 {diff:+.3f}")
    worst = []
    for d in sorted({res.info[n]["day"] for n in li}):
        names = [n for n in li if res.info[n]["day"] == d]
        dd = _mean_median(res, "dino_seg", names) - _mean_median(res, "small", names)
        lines.append(f"      {d}：差 {dd:+.3f}（{len(names)} 张）")
        if dd < -B_MARGIN:
            worst.append(d)
    if diff >= B_MARGIN and not worst:
        return True, lines + ["      过"]
    why = []
    if diff < B_MARGIN:
        why.append(f"总的差不到 {B_MARGIN}")
    if worst:
        why.append(f"{'、'.join(worst)} 低 {B_MARGIN} 以上")
    return False, lines + [f"      不过（{'；'.join(why)}）：预训练的底子在这个量上没有带来好处"]


def line_c(res: Results) -> Tuple[Optional[bool], List[str]]:
    """C 程序拦错的那些：程序判 NG 的起来了的图，dino_seg 每个种子至少认出一半。"""
    ng = res.names("prog_ng")
    lines = [f"  C 程序判 NG 的起来了的图（{len(ng)} 张，dino_seg 每个种子至少认出一半）"]
    ks = {}
    for s in REQUIRED_SEEDS:
        got = res.by.get(("dino_seg", s))
        if got is not None:
            ks[s] = sum(judged(got[n]) for n in ng if n in got)
            lines.append(f"      种子 {s}：认出 {ks[s]} 张 / {len([n for n in ng if n in got])} 张")
    miss = _missing(res, ["dino_seg"])
    if miss:
        return None, lines + [_no_verdict(miss)]
    if not ng:
        return None, lines + ["      没有程序判 NG 的图：这条线不下结论"]
    if all(2 * k >= len(ng) for k in ks.values()):
        return True, lines + ["      过"]
    return False, lines + ["      不过（照实报认出几张，见上）"]


def line_d(res: Results) -> Tuple[Optional[bool], List[str]]:
    """D 14 像素够不够：窄的部分认出的比例（三个种子的平均）dino_lin7 比 dino_lin14 高 0.10 以上 → 14 像素一格不够。
    窄的部分合计不到 NARROW_MIN_PX 个像素：样本太少，定不了。返回的 True 是“不够”，False 是“看不出差别”。"""
    lines = [f"  D 14 像素够不够（窄的部分认出的比例，三个种子的平均：dino_lin7 − dino_lin14 ≥ {D_MARGIN:.2f} 就是不够）"]
    miss = _missing(res, ["dino_lin14", "dino_lin7"])
    if miss:
        return None, lines + [_no_verdict(miss)]
    _, px, n, _ = narrow_recall(res, "dino_lin7", REQUIRED_SEEDS[0])
    lines.append(f"      窄的部分合计 {px} 个像素，在 {n} 张图上")
    if px < NARROW_MIN_PX:
        return None, lines + [f"      不到 {NARROW_MIN_PX} 个像素：样本太少，定不了"]
    l14 = float(np.mean([narrow_recall(res, "dino_lin14", s)[0] for s in REQUIRED_SEEDS]))
    l7 = float(np.mean([narrow_recall(res, "dino_lin7", s)[0] for s in REQUIRED_SEEDS]))
    lines.append(f"      dino_lin14 {l14:.3f}，dino_lin7 {l7:.3f}，差 {l7 - l14:+.3f}")
    if l7 - l14 >= D_MARGIN:
        return True, lines + ["      14 像素一格不够，以后放大 2 倍"]
    return False, lines + ["      这批图上看不出差别"]


def locked_lines(rows: Sequence[dict]) -> List[str]:
    if not rows:
        return ["  锁着的那一组没有结果"]
    info = {r["scene"]: dict(day=r["day"], lifted=r["lifted"], prog_ng=r["prog_ng"] == "1", note=r["note"]) for r in rows}
    res = Results(info, rows)
    nl, li = res.names("not_lifted"), res.names("lifted")
    lines = [f"  锁着的那一组（第 {rows[0]['fold']} 天，没起来 {len(nl)} 张、起来了 {len(li)} 张），用留出那一天的那一折的模型，只跑一次，不参加过线："]
    lines.append("  没起来判成起来了：")
    lines += count_lines(res, nl, True, bound=True)
    lines += by_note_lines(res)
    lines.append("  起来了判成没起来：")
    lines += count_lines(res, li, False, bound=False)
    for model in SEG_MODELS:
        for s in res.seeds(model):
            lines.append(f"    {model:<11s} 种子 {s}：IoU {_quart(_values(res, model, s, li, 'iou'))}")
    if not res.seeds("prog"):
        lines.append("  没有 program.csv：prog 不在锁着的那一组里")
    return lines


def report_text(run: dict, rows: Sequence[dict], locked_rows: Sequence[dict]) -> str:
    res = Results(run["scenes"], rows)
    nl, li, ng = res.names("not_lifted"), res.names("lifted"), res.names("prog_ng")
    days = run["folds"]
    count = {d: sum(1 for v in res.info.values() if v["day"] == d) for d in days}
    s = run["settings"]
    plan = "，".join(f"{k} {v['steps']} 步" if "steps" in v else f"{k} {v['epochs']} 轮" for k, v in s["plan"].items())
    lines = ["DINOv2 分割实验的报告（scripts/train/seg_compare.py）",
             f"不锁的图 {len(res.info)} 张：起来了 {len(li)}（其中程序判 NG 的 {len(ng)}）、没起来 {len(nl)}；"
             f"按天分 {len(days)} 折：" + "，".join(f"{d}（{count[d]} 张）" for d in days),
             f"锁着的图 {len(run.get('locked_scenes', []))} 张（第 {run.get('locked_day') or '-'} 天），不在下面一到六里",
             f"设置：裁块 {s['crop']}，窗 {s['window']} 步长 {s['stride']} 放大 {s['up']} 倍，整张缩放到 {s['full_side']}，"
             f"res18 {s['res_side']}{'（ImageNet 权重）' if s['pretrained'] else '（没有预训练权重）'}，small 的窗 {s['small_window']}；{plan}",
             f"每张图的分都来自没见过它那一天的模型（按天留出）。分割模型判成起来了 = 最大一块 ≥ {AREA_MIN} 平方像素；res18、dino_cls 看概率 ≥ {CLS_MIN}。",
             "只有留出的真实照片上的数能引用；试跑的数、训练用的图上的数、拼的图上的数都不能引用。",
             ""]
    lines += ["一、错的方向：没起来的图被判成起来了（先给合计）"]
    lines += count_lines(res, nl, True, bound=True)
    lines += by_note_lines(res)
    wl = wrong_lists(res)
    if wl:
        lines += ["  被判成起来了的是这几张："] + wl
    lines += level_lines(res)
    lines += ["  " + PROG_NOTE, "  " + BEFORE_NOTE, ""]
    lines += ["二、起来了的图被判成没起来"]
    lines += count_lines(res, li, False, bound=False)
    lines += ["  " + PROG_NOTE, ""]
    lines += ["三、分割模型在起来了的图上（不算 255 的像素；prog 不出图，没有这一项）"]
    lines += seg_quality_lines(res) + [""]
    lines += ["四、窄的部分（按像素）"] + narrow_lines(res) + [""]
    lines += [f"五、程序判 NG 的起来了的图（{len(ng)} 张）：各模型认出几张是起来了"]
    lines += count_lines(res, ng, True, bound=False)
    lines += ["  " + PROG_NOTE, ""]
    lines += [f"六、先写下的线（dino_seg，{len(days)} 折留出的真实照片，跑完不改）"]
    verdicts = []
    for fn in (line_a, line_b, line_c, line_d):
        v, ls = fn(res)
        verdicts.append(v)
        lines += ls
    a, b, c = verdicts[:3]
    if None in (a, b, c):
        lines.append("  A、B、C 有没下结论的：先不说 dino_seg 是不是主力候选")
    elif a and b and c:
        lines.append("  A、B、C 都过：dino_seg 是候选，等图")
    else:
        lines.append("  A、B、C 有一条不过：不继续")
    lines += ["", "七、锁着的那一组"]
    lines += locked_lines(locked_rows) if locked_rows else ["  还没跑（seg_compare.py locked，只跑一次）"]
    lines += ["", FINAL_NOTE]
    return "\n".join(lines) + "\n"


def run_report(out) -> str:
    out = Path(out)
    run = read_run(out)
    _not_final(run, out)
    text = report_text(run, read_rows(out / ROWS_FILE), read_rows(out / LOCKED_FILE))
    (out / "report.txt").write_text(text, encoding="utf-8-sig")
    print(text)
    return text


# ======== final：全部画面训练（第二轮） ======== #


def final_path(out, kind: str, seed) -> Path:
    return model_path(out, kind, seed, FINAL_FOLD)


def run_final(folder, out, models: Sequence[str] = FINAL_MODELS, seeds: Sequence[int] = (0, 1, 2), device: str = "cpu",
              settings: Optional[Settings] = None) -> int:
    """每个种子、每种模型用画面文件夹里的全部画面训练（*** 锁着的也用；不留出、不打分 ***），存成 models/<模型>_s<种子>_all.pt。

    训练的做法和 train 的一折完全一样（train_model），只是训练图换成全部。能续跑：run.json 里记着、文件也在的模型不重训；
    设置、设备、画面表、程序的判定、图或者真值改过就拒绝。打过分（有 new_rows.csv）以后也拒绝：模型定了就不再动。
    """
    settings = settings or default_settings()
    settings.check()
    folder, out = Path(folder), Path(out)
    _device(device)
    bad = [m for m in models if m not in FINAL_MODELS]
    if bad or not models:
        raise ValueError(f"final 只训练 {', '.join(FINAL_MODELS)}，不认 {', '.join(bad) or '空的 --models'}")
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("--seeds 不能空着、不能重复、不能是负数")
    table = read_table(folder)
    names = sorted(table)
    prog_path = folder / "program.csv"
    header = dict(script="seg_compare.py", mode="final", settings=settings.as_dict(), device=device,
                  program_sha256=hashlib.sha256(prog_path.read_bytes()).hexdigest() if prog_path.is_file() else None,
                  scenes_sha256=hashlib.sha256((folder / "scenes.csv").read_bytes()).hexdigest(),
                  data_sha256=_sha256_files([folder / f"{n}{ext}" for n in names for ext in (".png", ".truth.png")]),
                  scenes={n: dict(day=table[n]["day"], lifted=table[n]["lifted"], locked=table[n]["locked"],
                                  prog_ng=table[n]["prog_ng"], note=table[n]["note"]) for n in names})
    if (out / RUN_FILE).exists():
        run = read_run(out)
        if run.get("mode") != "final":
            raise ValueError(f"{out} 里的 run.json 不是 final 写的（第一轮 train 的输出文件夹？）：换一个新的输出文件夹")
        changed = [k for k in header if run.get(k) != header[k]]
        if changed:
            raise ValueError(f"输出文件夹里上一次的 run.json 和这一次不一样（{', '.join(changed)}）：设置、设备、画面表、程序的判定、"
                             f"图或者真值改过就不能续跑，换一个新的输出文件夹")
        # *** 打过分以后 final 的模型就定了 ***
        if (out / NEW_ROWS_FILE).exists():
            raise ValueError(f"{out / NEW_ROWS_FILE} 已经有了：新图打过分，final 的模型不再训练")
    else:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError(f"输出文件夹 {out} 里已经有东西、却没有 run.json：换一个新的文件夹，或者先把它清空")
        out.mkdir(parents=True, exist_ok=True)
        run = dict(header, models=[], seeds=[], runs={})
    # 这一次要的模型、种子并进 run.json：score 认这里写的每一个，缺一个就不打分
    run["models"] = [k for k in FINAL_MODELS if k in set(run["models"]) | set(models)]
    run["seeds"] = sorted(set(run["seeds"]) | {int(s) for s in seeds})
    write_run(out, run)
    (out / "models").mkdir(exist_ok=True)
    scenes = load_scenes(folder, table, names, settings.crop)
    backbone = None
    for seed in seeds:
        for kind in FINAL_MODELS:
            if kind not in models:
                continue
            key, path = run_key(kind, seed, FINAL_FOLD), final_path(out, kind, seed)
            if key in run["runs"] and path.is_file():
                continue
            if kind in DINO_MODELS and backbone is None:
                backbone = make_backbone(device)
            t0 = time.perf_counter()
            model = train_model(kind, scenes, settings, seed, device, backbone)
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
            seconds = time.perf_counter() - t0
            run["runs"][key] = dict(trained_on=names, device=device, seconds=round(seconds, 1))
            write_run(out, run)
            print(f"{kind} 种子 {seed}：全部 {len(scenes)} 张训练，用时 {seconds:.0f} 秒", flush=True)
    print(f"模型都在 {out / 'models'}（不打分；新图用 score）")
    return 0


# ======== score：新图只打一次分（第二轮） ======== #


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_sha256(folder, sha_path) -> Dict[str, str]:
    """对新画面文件夹的 sha256：sha_path 是 sha256sum 的格式（一行“<64 位十六进制>  <文件名>”）。

    文件名可以只写名字（按画面文件夹里的算），也可以带画面文件夹的名字（按 sha256 文件所在的文件夹算，例如 scenes_new/x.png）；
    算出来不在画面文件夹里的，拒绝。*** 没有 sha256 文件、列着的文件不在或者对不上、画面文件夹里有没列的 .png / .csv，都抛 ValueError ***
    返回 {文件名: sha256}。
    """
    folder, sha_path = Path(folder), Path(sha_path)
    if not sha_path.is_file():
        raise ValueError(f"没有 {sha_path}：新图要先记 sha256，记了以后才许模型读")
    try:
        text = sha_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as err:
        raise ValueError(f"{sha_path} 读不了（{err}）") from err
    root = folder.resolve()
    listed: Dict[str, str] = {}
    for k, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        m = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if not m:
            raise ValueError(f"{sha_path.name} 第 {k} 行不是“<sha256>  <文件名>”")
        rel = Path(m.group(2))
        target = folder / rel if len(rel.parts) == 1 else sha_path.parent / rel
        if target.resolve().parent != root:
            raise ValueError(f"{sha_path.name} 第 {k} 行：{m.group(2)} 不是 {folder} 里的文件")
        if target.name in listed:
            raise ValueError(f"{sha_path.name} 第 {k} 行：{target.name} 写了两次")
        listed[target.name] = m.group(1).lower()
    for name, want in listed.items():
        path = folder / name
        if not path.is_file():
            raise ValueError(f"{sha_path.name} 列着的 {name} 不在 {folder} 里")
        if _file_sha256(path) != want:
            raise ValueError(f"{name} 的 sha256 和 {sha_path.name} 对不上：记了 sha256 以后改过，不打分")
    extra = sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".csv") and p.name not in listed)
    if extra:
        raise ValueError(f"{folder} 里有 {sha_path.name} 没列的文件：{extra[:5]}")
    for need in ("scenes.csv", "program.csv"):
        if need not in listed:
            raise ValueError(f"{sha_path.name} 里没有 {need}")
    return listed


def _note_words(note: str) -> List[str]:
    return [w for w in re.split(r"[\s,;，；]+", note) if w]


def note_group(note: str) -> str:
    """新图的 note 里 before / after / other 要正好一个（另外可以有 prog_ng、no_crop），返回它；不是正好一个抛 ValueError。"""
    words = _note_words(note)
    got = [w for w in words if w in NEW_GROUPS]
    if len(got) != 1:
        raise ValueError(f"note 里 before、after、other 要正好一个，现在是 {note!r}")
    return got[0]


def read_new_table(folder) -> Dict[str, dict]:
    """读新画面文件夹的 scenes.csv（列同第一轮）：locked 要全是 0，note 要有 before / after / other 正好一个；
    note 里有 no_crop 这个词 = 程序量不出角、裁不出来（这张没有 <scene>.png）。"""
    table = read_table(folder)
    for name, v in table.items():
        if v["locked"]:
            raise ValueError(f"scenes.csv：新图不锁（locked 全是 0），{name} 是 1")
        try:
            v["group"] = note_group(v["note"])
        except ValueError as err:
            raise ValueError(f"scenes.csv 的 {name}：{err}") from err
        v["no_crop"] = "no_crop" in _note_words(v["note"])
    return table


def check_crops(folder, table: Dict[str, dict]) -> None:
    """*** 裁不出来要写明 ***：note 没有 no_crop 的画面要有 <scene>.png，有 no_crop 的不能有；
    文件夹里的 .png 要是 scenes.csv 里某个画面的裁块（或者它的 .truth.png）。不对抛 ValueError。"""
    folder = Path(folder)
    lacking = sorted(n for n, v in table.items() if not v["no_crop"] and not (folder / f"{n}.png").is_file())
    if lacking:
        raise ValueError(f"这几张没有 <scene>.png、note 里也没写 no_crop：{lacking[:5]}。裁不出来的要在 note 里写明 no_crop")
    there = sorted(n for n, v in table.items() if v["no_crop"] and (folder / f"{n}.png").exists())
    if there:
        raise ValueError(f"这几张 note 里写了 no_crop，却有 <scene>.png：{there[:5]}")
    known = set(table) | {f"{n}.truth" for n in table}
    stray = sorted(p.name for p in folder.iterdir() if p.suffix.lower() == ".png" and p.stem not in known)
    if stray:
        raise ValueError(f"文件夹里这几张 .png 在 scenes.csv 里没有：{stray[:5]}")


def read_crop(folder, scene: str, crop: int) -> Optional[np.ndarray]:
    """读新图的一张裁块（没有真值图）。文件不在返回 None：程序量不出角、裁不出来。在却不是 crop×crop 的 8 位单通道，抛 ValueError。"""
    path = Path(folder) / f"{scene}.png"
    if not path.exists():
        return None
    # 用 imdecode 读：路径里有中文时 imread 在 Windows 上读不了
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED) if path.is_file() else None
    if img is None or img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError(f"{path.name} 不是 8 位单通道的图")
    if img.shape != (crop, crop):
        raise ValueError(f"{path.name} 是 {img.shape}，要 {crop}×{crop}")
    return img


def seg_judge(prob: np.ndarray, area_min: int) -> dict:
    """新图上分割模型的判法：概率 > 0.5 的像素里最大一块（8 连通，原图像素）≥ area_min 平方像素算判成起来了。"""
    largest, lx, ly = largest_component(prob > 0.5)
    return dict(judged=int(largest >= area_min), largest=largest, lc_x=lx, lc_y=ly)


def _new_base(kind: str, seed, name: str, info: dict, img: Optional[np.ndarray]) -> dict:
    return dict(model=kind, seed=seed, scene=name, day=info["day"], lifted=info["lifted"], note=info["note"], no_crop=int(img is None))


def new_row(kind: str, seed, name: str, info: dict, img: Optional[np.ndarray], model, backbone, settings: Settings, device: str,
            area_min: int) -> dict:
    """一个模型给一张新图打分（new_rows.csv 的一行）。"""
    row = _new_base(kind, seed, name, info, img)
    if img is None:
        # *** 裁不出来的图：模型一律算没判成起来了（安全的那一边） ***
        return dict(row, judged=0)
    if kind in SEG_MODELS:
        return dict(row, **seg_judge(layer_prob(kind, model, backbone, img, settings, device), area_min))
    p = cls_prob(kind, model, backbone, img, settings, device)
    return dict(row, judged=int(p >= CLS_MIN), prob=p)


def _write_csv(path: Path, rows: Sequence[dict], columns: Sequence[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in columns])


def read_new_rows(path: Path) -> List[dict]:
    if not Path(path).is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != NEW_ROW_COLUMNS:
            raise ValueError(f"{Path(path).name} 的列不对：不是这个版本的脚本写的")
        return list(reader)


def run_score(folder, out, device: str = "cpu", area_min: Optional[int] = None, sha256=None, report_only: bool = False,
              allow_other_area: bool = False) -> str:
    """用 final 的模型给新画面文件夹打分，写 new_rows.csv 和 new_report.txt。"""
    out = Path(out)
    run = read_run(out)
    if run.get("mode") != "final":
        raise ValueError(f"{out} 不是 final 的输出文件夹（run.json 里没有 mode=final）：score 只用 final 的模型")
    if report_only:
        return rewrite_new_report(out, area_min)
    # *** 只打一次分：new_rows.csv 在就停下，不管它是怎么来的 ***
    if (out / NEW_ROWS_FILE).exists():
        raise ValueError(f"{out / NEW_ROWS_FILE} 已经有了：新图只打一次分。报告要重写用 --report-only")
    area = AREA_MIN_NEW if area_min is None else int(area_min)
    if area < 1:
        raise ValueError("--area-min 至少是 1")
    if area != AREA_MIN_NEW and not allow_other_area:
        raise ValueError(f"方案定的面积线是 {AREA_MIN_NEW}：换线要加 --allow-other-area（只为试，数不能引用；新图只打一次分）")
    _device(device)
    if run.get("settings") != default_settings().as_dict():
        raise ValueError("final 用的设置不是方案的设置（例如用了 --no-pretrained）：这些模型不能拿来给新图打分")
    if sorted(run.get("models", [])) != sorted(FINAL_MODELS):
        raise ValueError(f"run.json 的 models 是 {run.get('models')}，要正好是 {', '.join(FINAL_MODELS)}：先把 final 跑全")
    if sorted(run.get("seeds", [])) != [int(s) for s in REQUIRED_SEEDS]:
        raise ValueError(f"run.json 的 seeds 是 {run.get('seeds')}，要正好是 {', '.join(REQUIRED_SEEDS)}：先把 final 跑全")
    folder = Path(folder)
    sha_path = Path(sha256) if sha256 is not None else folder.parent / NEW_SCENES_SHA
    listed = check_sha256(folder, sha_path)
    table = read_new_table(folder)
    check_crops(folder, table)
    names = sorted(table)
    # *** 新图一张都不能进训练：名字和训练用的图重了就停下查 ***
    same = sorted(set(names) & set(run.get("scenes", {})))
    if same:
        raise ValueError(f"新图里有和 final 训练用的图同名的：{same[:5]}。新图一张都不能进训练，先查清楚")
    program = read_program(folder)
    if program is None:
        raise ValueError(f"{folder} 里没有 program.csv")
    lacking = [n for n in names if n not in program]
    if lacking:
        raise ValueError(f"program.csv 里缺这几张：{lacking[:5]}")
    program_only = sorted(set(program) - set(table))
    settings = Settings.from_dict(run["settings"])
    todo, missing = [], []
    for kind in run.get("models", []):
        for seed in run.get("seeds", []):
            key, path = run_key(kind, seed, FINAL_FOLD), final_path(out, kind, seed)
            if key in run.get("runs", {}) and path.is_file():
                todo.append((kind, seed, path))
            else:
                missing.append(key)
    if missing:
        raise ValueError(f"run.json 记着、却没训练完或者文件不在的模型：{', '.join(missing)}。先把 final 跑完（新图只打一次分）")
    if not todo:
        raise ValueError("run.json 里没有 final 训练好的模型")
    imgs = {n: None if table[n]["no_crop"] else read_crop(folder, n, settings.crop) for n in names}
    t0 = time.perf_counter()
    rows: List[dict] = [dict(_new_base("prog", "", n, table[n], imgs[n]), judged=program[n]["judged"]) for n in names]
    backbone = None
    if any(kind in DINO_MODELS for kind, _, _ in todo):
        backbone = make_backbone(device)
        check_backbone(settings, backbone)
    for kind, seed, path in todo:
        model = load_model(kind, path, settings, backbone).to(device)
        rows += [new_row(kind, seed, n, table[n], imgs[n], model, backbone, settings, device, area) for n in names]
    meta = dict(script="seg_compare.py", mode="score", area_min=area, cls_min=CLS_MIN, device=device, final_device=run.get("device"),
                n_train=len(run.get("scenes", {})), scenes_folder=str(folder), sha256_file=str(sha_path),
                sha256_file_sha256=_file_sha256(sha_path), files_checked=len(listed), models=[p.name for _, _, p in todo],
                no_crop=[n for n in names if imgs[n] is None], program_only=program_only,
                seconds=round(time.perf_counter() - t0, 1))
    write_run(out, meta, NEW_RUN_FILE)
    tmp = out / (NEW_ROWS_FILE + ".tmp")
    _write_csv(tmp, rows, NEW_ROW_COLUMNS)
    os.replace(tmp, out / NEW_ROWS_FILE)
    return _write_new_report(out, meta, read_new_rows(out / NEW_ROWS_FILE))


def rewrite_new_report(out, area_min: Optional[int] = None) -> str:
    """只按 new_rows.csv 和 new_run.json 重写 new_report.txt（不读模型、不读图）。面积线只能是打分时的那条。"""
    out = Path(out)
    rows = read_new_rows(out / NEW_ROWS_FILE)
    if not rows:
        raise ValueError(f"没有 {out / NEW_ROWS_FILE}：先跑 score（不带 --report-only）")
    try:
        meta = json.loads((out / NEW_RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise ValueError(f"{out / NEW_RUN_FILE} 读不了（{err}）") from err
    if area_min is not None and int(area_min) != int(meta["area_min"]):
        raise ValueError(f"打分时的面积线是 {meta['area_min']}：--report-only 只能按它重写，不能换线")
    return _write_new_report(out, meta, rows)


def _write_new_report(out: Path, meta: dict, rows: Sequence[dict]) -> str:
    text = new_report_text(meta, rows)
    (out / NEW_REPORT_FILE).write_text(text, encoding="utf-8-sig")
    print(text)
    return text


# ======== score 的报告 ======== #


def new_info(rows: Sequence[dict]) -> Dict[str, dict]:
    """new_rows.csv 里每张图的 {day, lifted, note, prog_ng, group, no_crop}。"""
    info: Dict[str, dict] = {}
    for r in rows:
        if r["scene"] not in info:
            words = _note_words(r["note"])
            info[r["scene"]] = dict(day=r["day"], lifted=int(r["lifted"]), note=r["note"], prog_ng="prog_ng" in words,
                                    group=note_group(r["note"]), no_crop=r["no_crop"] == "1")
    return info


def new_sets(info: Dict[str, dict]) -> Dict[str, List[str]]:
    def pick(groups, lifted):
        return sorted(n for n, v in info.items() if v["group"] in groups and v["lifted"] == lifted)

    sets = dict(n0a=pick(("after",), 0), n0b=pick(("before",), 0), n1=pick(("before", "after"), 1),
                other_lifted=pick(("other",), 1), other_not=pick(("other",), 0),
                no_crop=sorted(n for n, v in info.items() if v["no_crop"]))
    sets["n0"] = sorted(sets["n0a"] + sets["n0b"])
    return sets


def _wrong_of(k: int, n: int, scored: Optional[int] = None) -> str:
    """写成“N 张里判错 k 张”；0 张时带上大约的上限 3 ÷ N，有裁不出来的再带上只算裁得出来的 scored 张的上限。"""
    if n == 0:
        return "0 张（没有这样的图）"
    text = f"{n} 张里判错 {k} 张"
    if k == 0:
        bound = f"大约不超过 3 ÷ {n} = {3 / n:.0%}"
        if scored is not None and scored != n:
            bound += f"；只算裁得出来的 {scored} 张：" + (f"3 ÷ {scored} = {3 / scored:.0%}" if scored else "一张都没有")
        text += f"（{bound}）"
    return text


def _where(model: str, name: str, r: dict) -> str:
    """判错的一张：分割模型写最大一块的面积和中心（裁块坐标，像素），分类模型写概率。"""
    if r.get("no_crop") == "1":
        return f"{name}（裁不出来）"
    if model in SEG_MODELS:
        x, y = _num(r, "lc_x"), _num(r, "lc_y")
        centre = f"中心 ({x:.0f}, {y:.0f})" if math.isfinite(x) and math.isfinite(y) else "没圈出东西"
        return f"{name}（最大一块 {int(_num(r, 'largest'))} 平方像素，{centre}）"
    if model == "prog":
        return name
    return f"{name}（概率 {_num(r, 'prob'):.2f}）"


def line_a2(res: Results, sets: Dict[str, List[str]]) -> Tuple[Optional[bool], List[str]]:
    """A2 错的方向：dino_seg 三个种子在 N0 张上判成起来了都是 0 张。先报 after（N0a），再报 before。"""
    n0a, n0b, n0 = sets["n0a"], sets["n0b"], sets["n0"]
    lines = [f"  A2 错的方向（dino_seg，没起来的 N0 = {len(n0)} 张，其中吸过以后 N0a = {len(n0a)}、吸之前 {len(n0b)}；"
             f"三个种子都要 0 张判成起来了）"]
    nc = set(sets["no_crop"])
    ca, cb = sum(n in nc for n in n0a), sum(n in nc for n in n0b)
    lines.append(f"      吸过以后裁不出来的 {ca} 张、吸之前裁不出来的 {cb} 张（模型一律算没判成起来了，不算判错）")
    bad: Dict[str, List[str]] = {}
    for s in REQUIRED_SEEDS:
        got = res.by.get(("dino_seg", s))
        if got is None:
            continue
        wa = [n for n in n0a if n in got and judged(got[n])]
        wb = [n for n in n0b if n in got and judged(got[n])]
        bad[s] = wa + wb
        lines.append(f"      种子 {s}：吸过以后没起来 {_wrong_of(len(wa), len(n0a), len(n0a) - ca)}；"
                     f"吸之前（before）没起来 {_wrong_of(len(wb), len(n0b), len(n0b) - cb)}")
    miss = _missing(res, ["dino_seg"])
    if miss:
        return None, lines + [f"      缺 {'、'.join(miss)}：这条线不下结论"]
    if not n0:
        return None, lines + ["      没有没起来的图（before、after 都没有）：这条线不下结论"]
    ok = not any(bad.values())
    if ok:
        lines.append("      过")
    else:
        lines.append("      没过。判错的图和圈的位置：")
        for s, wrong in bad.items():
            lines += [f"        种子 {s} " + _where("dino_seg", n, res.by[("dino_seg", s)][n]) for n in wrong]
    if not n0a:
        lines.append(f"      N0a = 0：{NO_AFTER}")
    elif ok and len(n0a) < NEW_FEW:
        lines.append(f"      N0a = {len(n0a)} < {NEW_FEW}：{FEW_AFTER}")
    return ok, lines


def line_c2(res: Results, sets: Dict[str, List[str]]) -> Tuple[Optional[bool], List[str]]:
    """C2 认得出：dino_seg 每个种子在 N1 张上判成没起来的张数 ≤ prog 在同一批图上判 NG 的张数。"""
    n1 = sets["n1"]
    lines = [f"  C2 认得出（起来了的 N1 = {len(n1)} 张；dino_seg 每个种子判成没起来的张数 ≤ prog 判 NG 的张数）",
             f"      其中裁不出来的 {sum(n in set(sets['no_crop']) for n in n1)} 张（模型一律算判成没起来，prog 照它自己的判定）"]
    prog = res.by.get(("prog", ""))
    p = sum(not judged(prog[n]) for n in n1 if n in prog) if prog is not None else None
    if p is not None:
        lines.append(f"      prog：判 NG {p} 张")
    ks = {}
    for s in REQUIRED_SEEDS:
        got = res.by.get(("dino_seg", s))
        if got is not None:
            ks[s] = sum(not judged(got[n]) for n in n1 if n in got)
            lines.append(f"      种子 {s}：判成没起来 {ks[s]} 张")
    miss = _missing(res, ["dino_seg"]) + ([] if res.complete("prog", "") else ["prog"])
    if miss:
        return None, lines + [f"      缺 {'、'.join(miss)}：这条线不下结论"]
    if not n1:
        return None, lines + ["      没有起来了的图：这条线不下结论"]
    if all(k <= p for k in ks.values()):
        return True, lines + ["      过"]
    return False, lines + ["      没过（照实报判成没起来几张，见上）"]


def conclusion_lines(a2: Optional[bool], c2: Optional[bool], n0a: int) -> List[str]:
    if a2 is None:
        return ["  结论：A2 不下结论，不写结论"]
    if a2 is False:
        text = CONCLUSION_A2_FAIL
    elif c2 is None:
        text = "A2 过、C2 不下结论：不写结论"
    else:
        text = CONCLUSION_BOTH if c2 else CONCLUSION_C2_FAIL
    if n0a == 0:
        return ["  结论：", f"    N0a = 0：{NO_AFTER}。", f"    仅供参考（A2 没有验到）：{text}"]
    lines = [f"  结论：{text}"]
    if a2 and n0a < NEW_FEW:
        lines.append(f"    N0a = {n0a} < {NEW_FEW}：{FEW_AFTER}")
    return lines


def new_wrong_lines(res: Results, not_lifted: Sequence[str], lifted: Sequence[str], indent: str = "  ") -> List[str]:
    """每个模型、每个种子：没起来判成起来了、起来了判成没起来的是哪几张、圈在哪。"""
    lines = []
    for model in MODELS:
        for s in res.seeds(model):
            got = res.by[(model, s)]
            a = [_where(model, n, got[n]) for n in not_lifted if n in got and judged(got[n])]
            b = [_where(model, n, got[n]) for n in lifted if n in got and not judged(got[n])]
            if a:
                lines.append(f"{indent}{model} {_seed_label(s)} 没起来判成起来了：" + "、".join(a))
            if b:
                lines.append(f"{indent}{model} {_seed_label(s)} 起来了判成没起来：" + "、".join(b))
    return lines


def new_level_lines(res: Results, not_lifted: Sequence[str], lifted: Sequence[str], levels: Sequence[int]) -> List[str]:
    """分割模型按最大一块的面积分档：没起来判成起来了、起来了判成没起来各几张（裁不出来的哪一档都算没判成起来了）。"""
    head = " ".join(f"≥{a:<6d}" for a in levels)
    lines = [f"    模型        种子   没起来判成起来了：{head}   起来了判成没起来：{head}"]
    for model in SEG_MODELS:
        for s in res.seeds(model):
            got = res.by[(model, s)]
            a = [sum(judged(got[n], lv) for n in not_lifted if n in got) for lv in levels]
            b = [sum(not judged(got[n], lv) for n in lifted if n in got) for lv in levels]
            lines.append(f"    {model:<11s} {s:>4s}   {'':16s}  " + " ".join(f"{v:<7d}" for v in a)
                         + f"   {'':16s}  " + " ".join(f"{v:<7d}" for v in b))
    return lines


def new_report_text(meta: dict, rows: Sequence[dict]) -> str:
    info = new_info(rows)
    res = Results(info, rows)
    sets = new_sets(info)
    n0, n0a, n0b, n1 = sets["n0"], sets["n0a"], sets["n0b"], sets["n1"]
    ol, on, nc = sets["other_lifted"], sets["other_not"], sets["no_crop"]
    area = int(meta["area_min"])
    lines = [f"DINOv2 分割在没见过的新图上只验一次的报告（scripts/train/seg_compare.py score；方案 {NEW_PLAN}）",
             f"N0 = {len(n0)}（没起来的，before + after，不含 other）；N0a = {len(n0a)}（其中 after：拉过以后）；"
             f"N1 = {len(n1)}（起来了的，不含 other）",
             f"另外：吸之前没起来的 {len(n0b)} 张；other {len(ol) + len(on)} 张（起来了 {len(ol)}、没起来 {len(on)}），不进线；"
             f"裁不出来的 {len(nc)} 张（见第七节）",
             f"判法：small、dino_seg 圈出来的料层（概率 > 0.5）最大一块（8 连通，原图像素）≥ {area} 平方像素算判成起来了；"
             f"res18、dino_cls 概率 ≥ {meta.get('cls_min', CLS_MIN)}；prog 判 OK 算判成起来了"]
    if area != AREA_MIN_NEW:
        lines.append(f"*** 面积线是 {area}，不是方案先定的 {AREA_MIN_NEW}：这一次的数不能引用 ***")
    lines += [f"新画面文件夹 {meta.get('scenes_folder', '-')}；对过 sha256：{meta.get('sha256_file', '-')}"
              f"（{meta.get('files_checked', '-')} 个文件都对上；这个文件自己的 sha256 {meta.get('sha256_file_sha256', '-')}）",
              f"模型（final：第一轮的 {meta.get('n_train', '-')} 张全部训练，训练设备 {meta.get('final_device', '-')}）："
              + "、".join(meta.get("models", [])),
              f"打分设备 {meta.get('device', '-')}",
              ""]
    a2, la = line_a2(res, sets)
    c2, lc = line_c2(res, sets)
    lines += ["一、先写下的线"] + la + lc + conclusion_lines(a2, c2, len(n0a)) + [""]
    lines += ["二、各模型的同样两个数（不进线）", f"  没起来判成起来了：吸过以后（after，{len(n0a)} 张）"]
    lines += count_lines(res, n0a, True, bound=True)
    lines += [f"  没起来判成起来了：吸之前（before，{len(n0b)} 张）"] + count_lines(res, n0b, True, bound=True)
    lines += [f"  起来了判成没起来（N1，{len(n1)} 张）"] + count_lines(res, n1, False, bound=False)
    lines += ["  " + NEW_PROG_NOTE, "  " + BEFORE_NOTE, ""]
    lines += ["三、判错的每一张（N0 判成起来了、N1 判成没起来）"] + (new_wrong_lines(res, n0, n1) or ["  没有"]) + [""]
    lines += [f"四、旧的 {AREA_MIN} 线（分割模型，只当参考，不进线）"]
    for model in SEG_MODELS:
        for s in res.seeds(model):
            got = res.by[(model, s)]
            ka = sum(judged(got[n], AREA_MIN) for n in n0 if n in got)
            kb = sum(not judged(got[n], AREA_MIN) for n in n1 if n in got)
            lines.append(f"    {model:<11s} 种子 {s}：没起来判成起来了 {k_of_n(ka, len(n0))}；起来了判成没起来 {k_of_n(kb, len(n1))}")
    lines += ["", f"五、分档表（分割模型按最大一块的面积，平方像素；只当参考，过线只看 {area}；N0 {len(n0)} 张，N1 {len(n1)} 张）"]
    lines += new_level_lines(res, n0, n1, NEW_LEVELS) + [""]
    lines += [f"六、other（其他取景的；{len(ol) + len(on)} 张），分开报，不进线",
              f"  起来了的 {len(ol)} 张：{'、'.join(ol) or '-'}", f"  没起来的 {len(on)} 张：{'、'.join(on) or '-'}",
              "  没起来判成起来了："] + count_lines(res, on, True, bound=False)
    lines += ["  起来了判成没起来："] + count_lines(res, ol, False, bound=False) + new_wrong_lines(res, on, ol, "    ") + [""]
    lines += [f"七、裁不出来的（程序量不出角）{len(nc)} 张：prog 照它自己的判定算，模型一律算没判成起来了（安全的那一边）"]
    lines += [f"  {n}（{info[n]['group']}，{'起来了' if info[n]['lifted'] else '没起来'}）" for n in nc] + [""]
    po = meta.get("program_only", [])
    lines += [f"八、不进这一轮的图（program.csv 里有、scenes.csv 里没有）{len(po)} 张：{'、'.join(po) or '-'}", ""]
    lines += ["引用时要带的话：",
              "  1. 张数和上限（“吸过以后没起来的 N0a 张里 0 张，大约不超过 3 ÷ N0a”）",
              f"  2. 面积线 {AREA_MIN_NEW} 是看过第一轮的结果、在看新图之前定的",
              "  3. prog 的规则是在更早的图上调的；这一轮两边都没见过新图，比较比第一轮公平，但规则的作者看过的图更多",
              "  4. 这不等于可以换掉在用的程序"]
    return "\n".join(lines) + "\n"


# ======== export ======== #


class ExportSeg(torch.nn.Module):
    """导出用：底子加 dino_seg 的头放进一个图。输入 [1, 1, 窗, 窗]（灰度 ÷ 255），输出 [1, 2, 窗, 窗]（两类的分数，softmax 以后是概率）。

    输出分数不输出概率：概率贴着 0 或 1 时，拿它比 opencv 和 PyTorch 差多少看不出东西。
    """

    def __init__(self, seg: SegModel, backbone: torch.nn.Module):
        super().__init__()
        self.seg, self.backbone = seg, backbone

    def forward(self, grey: torch.Tensor) -> torch.Tensor:
        return self.seg(grey, self.backbone)


def _no_fused_attention(module: torch.nn.Module) -> None:
    """timm 的注意力改成普通的矩阵乘和 softmax：opencv 多半认不得合在一起的那种算子。"""
    for m in module.modules():
        if hasattr(m, "fused_attn"):
            m.fused_attn = False


def run_export(out, model: str = "dino_seg", seed: int = 0, fold: Optional[str] = None, device: str = "cpu") -> str:
    """dino_seg 导出 ONNX，用 opencv（和 onnxruntime）读回来和 PyTorch 比。*** opencv 读不了是要报的结果，不是错误 ***"""
    out = Path(out)
    _device(device)
    if model != "dino_seg":
        raise ValueError("只导出 dino_seg")
    run = read_run(out)
    _not_final(run, out)
    settings = Settings.from_dict(run["settings"])
    if fold is None:
        have = [f for f in run["folds"] if model_path(out, model, seed, f).is_file()]
        if not have:
            raise ValueError(f"{out / 'models'} 里没有种子 {seed} 的 dino_seg：先跑 train")
        fold = have[0]
    path = model_path(out, model, seed, fold)
    if not path.is_file():
        raise ValueError(f"{path} 不存在")
    win = settings.window
    # 固定输入大小的底子：位置编码读权重时插值好，图里没有插值
    backbone_x = make_backbone("cpu", img_size=win * settings.up)
    _no_fused_attention(backbone_x)
    net = ExportSeg(load_model(model, path, settings, backbone_x), backbone_x).eval()
    x = np.random.default_rng(0).uniform(0, 1, (1, 1, win, win)).astype(np.float32)
    with torch.no_grad():
        want = net(torch.from_numpy(x)).numpy()
    onnx_path = out / "export" / f"{model}_s{seed}_{fold}.onnx"
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        # 用的是旧的导出方式，它会提示“以后要换”，这里不需要看
        warnings.simplefilter("ignore")
        torch.onnx.export(net, (torch.from_numpy(x),), str(onnx_path), input_names=["grey"], output_names=["scores"],
                          opset_version=OPSET, dynamo=False)
    size = onnx_path.stat().st_size
    lines = [f"导出：{path.name} → {onnx_path}（{size} 字节，{size / 2 ** 20:.1f} MB，opset {OPSET}）",
             f"输入 grey [1, 1, {win}, {win}]（灰度 ÷ 255，放大 {settings.up} 倍在图里面做），输出 scores [1, 2, {win}, {win}]（两类的分数，softmax 以后是概率）",
             f"比的那一张（随机灰度）两类分数之差（料层 − 不是）从 {float((want[0, 1] - want[0, 0]).min()):.3g} 到 {float((want[0, 1] - want[0, 0]).max()):.3g}"]
    try:
        dnn = cv2.dnn.readNetFromONNX(np.fromfile(str(onnx_path), np.uint8))
        dnn.setInput(x)
        got = np.asarray(dnn.forward())
        if got.shape != want.shape:
            raise ValueError(f"输出是 {got.shape}，应该是 {want.shape}")
        lines.append(f"opencv {cv2.__version__}：读得了，和 PyTorch 最大相差 {float(np.abs(got - want).max()):.2e}")
    except Exception as err:  # *** opencv 读不了是要报的结果，不是要藏的错误 ***
        lines.append(f"opencv {cv2.__version__}：读不了或者算不了（{type(err).__name__}: {' '.join(str(err).split())[:300]}）")
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        got = sess.run(None, {"grey": x})[0]
        lines.append(f"onnxruntime {ort.__version__}（第二个读的）：读得了，和 PyTorch 最大相差 {float(np.abs(got - want).max()):.2e}")
    except Exception as err:
        lines.append(f"onnxruntime（第二个读的）：读不了或者算不了（{type(err).__name__}: {' '.join(str(err).split())[:300]}）")
    # 训练时用的是输入大小可变的底子（位置编码在线插值）：和导出的那个比一比，再量一张裁块要多久
    backbone_d = make_backbone(device)
    seg_d = load_model(model, path, settings, backbone_d).to(device)
    with torch.no_grad():
        ref = seg_d(torch.from_numpy(x).to(device), backbone_d).float().cpu().numpy()
    lines.append(f"导出的图和训练时的模型（位置编码在线插值，{device}）最大相差 {float(np.abs(ref - want).max()):.2e}")
    crop = np.random.default_rng(1).uniform(0, 255, (settings.crop, settings.crop)).astype(np.uint8)
    n_win = len(window_starts(settings.crop, win, settings.stride)) ** 2
    layer_prob(model, seg_d, backbone_d, crop, settings, device)  # 先热一次
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        layer_prob(model, seg_d, backbone_d, crop, settings, device)
        _sync(device)
        times.append(time.perf_counter() - t0)
    lines.append(f"PyTorch 在 {device} 上一张 {settings.crop}×{settings.crop} 的裁块（{n_win} 个窗）{1000 * float(np.mean(times)):.0f} 毫秒"
                 f"（3 次的平均，这台电脑上量的）")
    text = "\n".join(lines) + "\n"
    (onnx_path.parent / "export.txt").write_text(text, encoding="utf-8-sig")
    print(text)
    return text


# ======== 命令行 ======== #


def _parse(argv) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DINOv2 分割实验：按天留出比较几种模型")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time", help="每种模型在一折上试跑几步，估时间")
    t.add_argument("scenes", help="画面文件夹")
    t.add_argument("--out", required=True, help="输出文件夹（写 time.txt）")
    t.add_argument("--models", nargs="+", choices=TRAINED, default=list(TRAINED))
    t.add_argument("--steps", type=int, default=50, help="每种模型试跑几步（默认 50）")
    t.add_argument("--seeds-count", type=int, default=3, help="估时间时按几个种子算（默认 3）")
    t.add_argument("--device", default="cpu")
    t.add_argument("--no-pretrained", action="store_true", help="res18 不用 ImageNet 权重（只为试跑；正式跑要用）")
    r = sub.add_parser("train", help="按天留出训练并打分，写 rows.csv（能续跑）")
    r.add_argument("scenes")
    r.add_argument("--out", required=True)
    r.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    r.add_argument("--device", default="cpu")
    r.add_argument("--no-pretrained", action="store_true", help="res18 不用 ImageNet 权重（只为测试；正式跑要用）")
    k = sub.add_parser("locked", help="锁着的那一组只跑一次")
    k.add_argument("scenes")
    k.add_argument("--out", required=True)
    k.add_argument("--models", nargs="+", choices=TRAINED, default=list(TRAINED))
    k.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    k.add_argument("--device", default="cpu")
    e = sub.add_parser("report", help="写 report.txt")
    e.add_argument("out")
    x = sub.add_parser("export", help="dino_seg 导出 ONNX，用 opencv 读回来比")
    x.add_argument("out")
    x.add_argument("--model", choices=["dino_seg"], default="dino_seg")
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--fold", help="用留出哪一天的那一折的模型（默认第一折）")
    x.add_argument("--device", default="cpu")
    f = sub.add_parser("final", help="第二轮：全部画面（锁着的也算）训练，不留出、不打分（能续跑）")
    f.add_argument("scenes", help="画面文件夹（第一轮的）")
    f.add_argument("--out", required=True)
    f.add_argument("--models", nargs="+", choices=FINAL_MODELS, default=list(FINAL_MODELS))
    f.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    f.add_argument("--device", default="cpu")
    f.add_argument("--no-pretrained", action="store_true", help="res18 不用 ImageNet 权重（只为测试；正式跑要用）")
    s = sub.add_parser("score", help="第二轮：用 final 的模型给新图打分，只打一次，写 new_rows.csv 和 new_report.txt")
    s.add_argument("scenes", help="新画面文件夹（没有真值图）")
    s.add_argument("--out", required=True, help="final 的输出文件夹")
    s.add_argument("--device", default="cpu")
    s.add_argument("--area-min", type=int, default=None, help=f"分割模型的面积线（平方像素，默认 {AREA_MIN_NEW}，方案定的）")
    s.add_argument("--sha256", default=None, help=f"sha256 文件（默认 <新画面文件夹>/../{NEW_SCENES_SHA}）")
    s.add_argument("--report-only", action="store_true", help="只按已有的 new_rows.csv 重写报告，不读模型、不读图")
    s.add_argument("--allow-other-area", action="store_true", help=f"许面积线不是 {AREA_MIN_NEW}（只为试；报告里写明数不能引用）")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        if args.cmd == "time":
            run_time(args.scenes, args.out, args.models, args.steps, args.seeds_count, args.device,
                     default_settings(pretrained=not args.no_pretrained))
        elif args.cmd == "train":
            if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
                raise ValueError("--seeds 不能重复、不能是负数")
            run_train(args.scenes, args.out, args.models, args.seeds, args.device, default_settings(pretrained=not args.no_pretrained))
        elif args.cmd == "locked":
            run_locked(args.scenes, args.out, args.models, args.seeds, args.device)
        elif args.cmd == "report":
            run_report(args.out)
        elif args.cmd == "final":
            run_final(args.scenes, args.out, args.models, args.seeds, args.device, default_settings(pretrained=not args.no_pretrained))
        elif args.cmd == "score":
            run_score(args.scenes, args.out, args.device, args.area_min, args.sha256, args.report_only, args.allow_other_area)
        else:
            run_export(args.out, args.model, args.seed, args.fold, args.device)
        return 0
    except ValueError as err:
        print("出错：" + str(err), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
