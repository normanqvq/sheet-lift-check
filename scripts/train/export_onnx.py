# -*- coding: utf-8 -*-
"""Export the small patch network (film.pt from train_patches.py) to ONNX for OpenCV.

    python export_onnx.py film.pt film.onnx
    python export_onnx.py --average film.onnx a.pt b.pt [...]

Prints the file size and the sha256 that goes into the configuration.

    input  grey    [1, 1, H, W], grey / 255, H and W are free
    output scores  [1, 5, H/4, W/4], classes in the order of regions.CLASSES
    opset 11

--average puts several networks of the same structure into one file: softmax per network,
then the mean, so the output is a probability. The same model twice is refused.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import warnings
from pathlib import Path
from typing import List, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_patches as tp  # noqa: E402

OPSET = 11


def export(net: torch.nn.Module, path) -> Tuple[int, str]:
    """把网络写成 ONNX 文件，返回 (字节数, sha256)。"""
    net = net.to("cpu").eval()
    buf = io.BytesIO()
    with warnings.catch_warnings():
        # 用的是旧的导出方式（新的那种需要另外装包），它会提示“以后要换”，这里不需要看。
        warnings.simplefilter("ignore")
        torch.onnx.export(
            net, (torch.zeros(1, 1, 64, 64),), buf,
            input_names=["grey"], output_names=["scores"], opset_version=OPSET, dynamo=False,
            dynamic_axes={"grey": {2: "h", 3: "w"}, "scores": {2: "h4", 3: "w4"}},
        )
    data = buf.getvalue()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 先写到内存再自己写文件：路径里有中文时不依赖导出函数怎么开文件。
    path.write_bytes(data)
    return len(data), hashlib.sha256(data).hexdigest()


# ======== 几个网络取平均 ======== #


class _Averaged(torch.nn.Module):
    """几个网络各自在类别那一维做 softmax，再取平均。输出 [N, 5, H/4, W/4]，每一格五类的和是 1。"""

    def __init__(self, nets: Sequence[torch.nn.Module]):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        total = None
        for net in self.nets:
            # 先各自变成概率再平均：分数的大小各个网络不一样，直接平均分数时最有把握（分数最大）的那个网络说了算。
            p = torch.softmax(net(x), dim=1)
            total = p if total is None else total + p
        return total / len(self.nets)


def average(nets: Sequence[torch.nn.Module]) -> torch.nn.Module:
    """把几个网络合成一个：各自 softmax（类别那一维），再取平均。至少两个，不然抛 ValueError。"""
    nets = list(nets)
    if len(nets) < 2:
        raise ValueError(f"取平均至少要两个网络，这里是 {len(nets)} 个")
    return _Averaged([n.to("cpu").eval() for n in nets]).eval()


# ======== 命令行 ======== #

USAGE = ("用法：python export_onnx.py <film.pt> <输出的 film.onnx>\n"
         "      python export_onnx.py --average <输出的 film.onnx> <a.pt> <b.pt> [...]")


def _fail(message: str) -> int:
    print(f"出错：{message}", file=sys.stderr)
    return 2


def _main_average(args: List[str]) -> int:
    """--average <输出> <a.pt> <b.pt> [...]。"""
    if len(args) < 3:
        return _fail("--average 后面要写输出的文件和至少两个模型文件（" + f"这里给了 {max(len(args) - 1, 0)} 个模型文件）")
    target, sources = Path(args[0]), [Path(a) for a in args[1:]]
    # *** 忘了写输出时第一个模型会被当成输出、被覆盖掉：输出必须是 .onnx，来源不能是 .onnx（大小写都算） ***
    if target.suffix.lower() != ".onnx":
        return _fail(f"--average 后面第一个是输出的文件，要以 .onnx 结尾（这里是 {target}）\n" + USAGE)
    wrong = [str(s) for s in sources if s.suffix.lower() == ".onnx"]
    if wrong:
        return _fail("来源要是 film.pt，不能是 .onnx：" + "、".join(wrong) + "（--average 后面第一个才是输出的文件）\n" + USAGE)
    # *** 先比路径再读任何东西：输出和来源相同时，导出会把来源的模型参数覆盖掉 ***
    for source in sources:
        same = target.resolve() == source.resolve()
        # 硬链接、大小写不同的路径（Windows）也算同一个文件。
        if not same and target.exists() and source.exists():
            same = os.path.samefile(target, source)
        if same:
            return _fail(f"输出的文件 {target} 和来源 {source} 是同一个文件")
    digests: List[str] = []
    nets: List[torch.nn.Module] = []
    for source in sources:
        try:
            data = source.read_bytes()
        except OSError as err:
            return _fail(f"{source} 读不了（{type(err).__name__}: {err}）")
        digest = hashlib.sha256(data).hexdigest()
        if digest in digests:
            # 同一个模型平均两次等于给它加了权重，多半是抄错了路径。
            first = sources[digests.index(digest)]
            return _fail(f"{source} 和 {first} 是同一个模型（文件内容相同）")
        try:
            nets.append(tp.load_net(source))
        except ValueError as err:
            return _fail(str(err))
        digests.append(digest)
    size, digest = export(average(nets), target)
    for source, d in zip(sources, digests):
        print(f"来源 {source}  sha256 {d}")
    print(f"写出 {target}（{len(sources)} 个网络取平均）")
    print(f"大小 {size} 字节")
    print(f"sha256 {digest}")
    print("*** 输出的是取平均以后的概率，不是分数 ***")
    return 0


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "--average":
        return _main_average(args[1:])
    if len(args) != 2:
        print(USAGE, file=sys.stderr)
        return 2
    source, target = Path(args[0]), Path(args[1])
    net = tp.build_net()
    try:
        net.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    except Exception as err:  # 文件不存在、不是模型、不是这个网络的参数，都在这里
        print(f"出错：{source} 不是 train_patches.py 写出的模型参数（{type(err).__name__}: {str(err)[:200]}）", file=sys.stderr)
        return 2
    size, digest = export(net, target)
    print(f"写出 {target}")
    print(f"大小 {size} 字节")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
