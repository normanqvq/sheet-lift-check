# -*- coding: utf-8 -*-
"""Build a DINOv2 segmentation ONNX with random weights, to measure speed with seg_speed.py.

    uv run --with timm python scripts/train/make_speed_model.py [--out runs/seg_speed]

Same graph as `seg_compare.py export` (ViT-S/14 with registers, fixed 532 px input, plus the
head). Nothing is downloaded and no picture is read. LayerScale is set to 0.1 - 1 because
timm starts it at 1e-5, which would hide errors inside the blocks when comparing with PyTorch.
Writes <name>.ref.npz (input and PyTorch output) and SHA256SUMS.txt next to the model.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import warnings
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_compare as sc  # noqa: E402

OPSETS = (17,)
NAME = "dino_seg_random_op{}"
SEED = 0


def random_backbone(img_size: int) -> torch.nn.Module:
    """随机权重的 DINOv2 底子（timm，不下载），固定输入大小。测试里换成假的。"""
    try:
        import timm  # 不是项目的依赖：uv run --with timm
    except ImportError as err:
        raise SystemExit("没有 timm：用 uv run --with timm python scripts/train/make_speed_model.py 来跑") from err
    return sc.DinoBackbone(timm.create_model(sc.DINO_NAME, pretrained=False, img_size=int(img_size))).eval()


def build_net(settings: sc.Settings) -> torch.nn.Module:
    """底子加 dino_seg 的头（随机权重，种子固定），注意力换成普通算子，和 seg_compare 的导出同一个结构。"""
    torch.manual_seed(SEED)
    backbone = random_backbone(settings.window * settings.up)
    sc._no_fused_attention(backbone)
    # LayerScale（timm 里是带 gamma 的模块）换成 0.1 到 1：块的输出真的进到结果里
    with torch.no_grad():
        for mod in backbone.modules():
            g = getattr(mod, "gamma", None)
            if isinstance(g, torch.nn.Parameter):
                g.copy_(0.1 + 0.9 * torch.rand(g.shape))
    seg = sc.SegModel("dino_seg", int(backbone.dim), settings)
    return sc.ExportSeg(seg, backbone).eval()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make(out, opsets: Sequence[int] = OPSETS) -> List[Path]:
    """导出几个 opset 的 ONNX 和各自的 .ref.npz，写 SHA256SUMS.txt，返回 ONNX 的路径。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = sc.default_settings(pretrained=False)
    win = settings.window
    net = build_net(settings)
    x = np.random.default_rng(SEED).uniform(0, 1, (1, 1, win, win)).astype(np.float32)
    with torch.no_grad():
        y = net(torch.from_numpy(x)).numpy()
    paths = []
    for opset in opsets:
        path = out / (NAME.format(opset) + ".onnx")
        with warnings.catch_warnings():
            # 旧的导出方式会提示“以后要换”，这里不需要看
            warnings.simplefilter("ignore")
            torch.onnx.export(net, (torch.from_numpy(x),), str(path), input_names=["grey"], output_names=["scores"],
                              opset_version=int(opset), dynamo=False)
        np.savez(str(path.with_suffix(".ref.npz")), x=x, y=y)
        paths.append(path)
    files = [f for p in paths for f in (p, p.with_suffix(".ref.npz"))]
    (out / "SHA256SUMS.txt").write_text("".join(f"{_sha256(f)}  {f.name}\n" for f in files), encoding="utf-8")
    return paths


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="造随机权重的 dino_seg ONNX（给 seg_speed.py 量速度）")
    p.add_argument("--out", default="runs/seg_speed")
    p.add_argument("--opsets", type=int, nargs="+", default=list(OPSETS))
    args = p.parse_args(argv)
    for path in make(args.out, args.opsets):
        print(f"{path}（{path.stat().st_size / 2 ** 20:.1f} MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
