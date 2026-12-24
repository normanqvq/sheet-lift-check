"""wr: shared code of this repository (synthetic pictures, sheet pose, calibration, lift checks).
"""

import os
from pathlib import Path


def device() -> str:
    """训练和推理统一用的 device：有 CUDA 用 cuda，有 MPS 用 mps，否则 cpu。"""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def data_dir() -> Path:
    """数据根目录：环境变量 WR_DATA，没设就用 ~/data/sheet-lift-check。"""
    return Path(os.environ.get("WR_DATA", Path.home() / "data" / "sheet-lift-check"))
