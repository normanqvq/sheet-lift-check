"""测试用的假的白纸小网络（ONNX），和真的那个同一种输入输出：输入 [1, 1, H, W]（灰度 ÷ 255），输出 [1, 5, H/4, W/4]。

都是一层 1×1 的卷积、步长 4：第 (i, j) 格只看输入的像素 (4i, 4j)，正好是 cornergap 约定的那一格的中心，
所以“哪些格算在带里”可以一个像素一个像素地试。类别号 0..4 是 film、layer、paper、dark、other。
导出用 scripts/train/export_onnx.py 的 export（opset 11、高和宽可变），和真的模型同一条路。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
import export_onnx as eo  # noqa: E402

FILM, LAYER, PAPER, DARK, OTHER = range(5)


def _one_by_one(out_channels: int = 5, stride: int = 4) -> torch.nn.Conv2d:
    conv = torch.nn.Conv2d(1, out_channels, 1, stride=stride)
    with torch.no_grad():
        conv.weight.zero_()
        conv.bias.zero_()
    return conv


def const_net(cls: int) -> torch.nn.Module:
    """每一格都是 cls 这一类。"""
    conv = _one_by_one()
    with torch.no_grad():
        conv.bias[cls] = 10.0
    return conv


def dark_layer_net(level: float = 128.0, bright: int = PAPER) -> torch.nn.Module:
    """中心像素的灰度低于 level 的格是 layer，高于的是 bright 那一类（正好等于 level 时两类相同，别这样画）。"""
    conv = _one_by_one()
    with torch.no_grad():
        for c in range(5):
            conv.bias[c] = -10.0
        conv.bias[LAYER] = 0.0
        # 输入是灰度 ÷ 255：100 × (灰度 − level) ÷ 255，灰度高于 level 时为正、比 layer 的 0 大
        conv.weight[bright, 0, 0, 0] = 100.0
        conv.bias[bright] = -100.0 * level / 255.0
    return conv


def band_layer_net(lo: float = 20.0, hi: float = 150.0) -> torch.nn.Module:
    """中心像素的灰度在 lo 和 hi 之间的格是 layer，低于 lo 的是 dark，高于 hi 的是 paper（正好等于 lo、hi 时平手，别这样画）。

    合成的料层（深灰 35）认成料层；自检的两块（平的 0 和 255）一块是 dark、一块是 paper。
    """
    conv = _one_by_one()
    with torch.no_grad():
        for c in range(5):
            conv.bias[c] = -1000.0
        conv.bias[LAYER] = 0.0
        conv.weight[PAPER, 0, 0, 0] = 100.0
        conv.bias[PAPER] = -100.0 * hi / 255.0
        conv.weight[DARK, 0, 0, 0] = -100.0
        conv.bias[DARK] = 100.0 * lo / 255.0
    return conv


def wrong_channels_net() -> torch.nn.Module:
    """输出 4 类（薄膜那种模型的样子）。"""
    return _one_by_one(out_channels=4)


def wrong_stride_net() -> torch.nn.Module:
    """每 2 个像素一格。"""
    return _one_by_one(stride=2)


def nan_net() -> torch.nn.Module:
    conv = _one_by_one()
    with torch.no_grad():
        conv.bias[LAYER] = float("nan")
    return conv


def inf_net(sign: float = 1.0, cls: int = LAYER) -> torch.nn.Module:
    """cls 这一类的偏置是 ±无穷大：opencv 会把它截成 ±FLT_MAX（约 3.4e38），np.isfinite 看不出来。"""
    conv = _one_by_one()
    with torch.no_grad():
        conv.bias[cls] = sign * float("inf")
    return conv


def tie_net(*tied: int, level: float = 10.0) -> torch.nn.Module:
    """tied 里的几类分数一样高（level），别的类是 0：每一格都是平手。"""
    conv = _one_by_one()
    with torch.no_grad():
        for c in tied:
            conv.bias[c] = level
    return conv


def real_net(seed: int = 0) -> torch.nn.Module:
    """真的那种结构（paper_patches.build_net，七层 3×3 卷积），参数随机；最后一层的偏置调过，
    让模糊过的随机图上五类都有格赢（参数随机时常常一类通吃，“带里的格一样”就比不出来）。"""
    import paper_patches

    torch.manual_seed(seed)
    net = paper_patches.build_net().eval()
    gen = torch.Generator().manual_seed(seed)
    x = torch.nn.functional.avg_pool2d(torch.rand(1, 1, 260, 260, generator=gen), 5, stride=1)
    with torch.no_grad():
        med = net(x)[0].flatten(1).median(dim=1).values
        net[-1].bias -= med
    return net


def export(net: torch.nn.Module, path) -> bytes:
    """导出成 ONNX 文件，返回文件内容。"""
    eo.export(net, path)
    return Path(path).read_bytes()
