"""几份测试共用的东西：只用合成画面训练的小模型（训练一次，整轮测试共用）。"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))


@pytest.fixture(scope="session")
def film_net():
    """只用合成画面训练的网络（PyTorch）。"""
    import make_selftest_model

    return make_selftest_model.train_synthetic()


@pytest.fixture(scope="session")
def film_onnx(film_net, tmp_path_factory):
    """上面那个网络导出的 ONNX 文件。"""
    import export_onnx

    path = tmp_path_factory.mktemp("film") / "film.onnx"
    export_onnx.export(film_net, path)
    return path
