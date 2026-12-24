# -*- coding: utf-8 -*-
"""Train a tiny model on synthetic pictures, for `lift_check.py --selftest` and the tests only.

    python make_selftest_model.py out.onnx

*** It has never seen a real picture and must not judge one. It only answers whether the ***
*** OpenCV on a computer reads such a file and computes the same numbers.                ***
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tests"))

import regions as rg  # noqa: E402
import train_patches as tp  # noqa: E402
from corner_world import Scene, render_both  # noqa: E402

SCENES = (
    Scene(seed=11),
    Scene(film=182, seed=12),
    Scene(band_left=80, band_top=60, layer="dark", seed=13),
    Scene(band_left=90, band_top=70, layer="mixed", seed=14),
    Scene(band_left=80, band_top=60, layer="lit", seed=15),
    Scene(band_left=120, band_top=100, layer="lit", film=182, seed=16),
    Scene(triangle=260, layer="mixed", seed=17),
    Scene(band_left=110, band_top=90, layer="streaky", seed=25),
    Scene(band_left=150, band_top=120, layer="streaky", film=182, seed=26),
    Scene(arm="edge", seed=18),
    Scene(cup=True, seed=19),
    Scene(cup=True, cup_radius=200, cup_offset=(60, 60), cup_grey=10, seed=20),
    Scene(arm="hose", seed=21),
    Scene(arm="corner", seed=22),
    Scene(film_saturated=True, seed=23),
    Scene(arm="hose_along", blur=4, seed=24),
)


def synthetic_patches(per_class: int = 150):
    """从上面这些合成画面里取小块，返回 (小块, 类别)。"""
    xs, ys = [], []
    for k, scene in enumerate(SCENES):
        img, labels = render_both(scene)
        patches, classes = rg.sample_patches(img, labels, per_class=per_class, seed=k)
        xs.append(patches)
        ys.append(classes)
    return np.concatenate(xs), np.concatenate(ys)


def train_synthetic(epochs: int = 8, seed: int = 0):
    """只用合成画面训练的网络。在 CPU 上，同一个种子结果相同。"""
    patches, classes = synthetic_patches()
    return tp.train(patches, classes, epochs=epochs, seed=seed)


def main(argv=None) -> int:
    import export_onnx

    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print("用法：python make_selftest_model.py <输出的 .onnx>", file=sys.stderr)
        return 2
    size, digest = export_onnx.export(train_synthetic(), Path(args[0]))
    print(f"写出 {args[0]}：{size} 字节，sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
