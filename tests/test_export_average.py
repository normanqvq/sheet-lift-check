"""几个小网络取平均、导出成一个 ONNX（export_onnx.py --average）。只用随机初始化的网络和手工设好参数的网络，不读真实照片。"""

import hashlib
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))

import export_onnx  # noqa: E402
import train_patches as tp  # noqa: E402
from wr import cornergap as cg  # noqa: E402

# ======== 造网络 ======== #


def _random_net(seed):
    """随机初始化的网络，最后一层放大：输出的分数拉开，softmax 不至于五类几乎一样。"""
    torch.manual_seed(seed)
    net = tp.build_net()
    with torch.no_grad():
        net[-1].weight.mul_(40.0)
        net[-1].bias.mul_(10.0)
    return net.eval()


def _constant_net(scores):
    """每一格输出同样五个分数的网络：前面几层的参数全是 0，最后一层的偏置就是分数。"""
    net = tp.build_net()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net[-1].bias.copy_(torch.tensor(scores, dtype=torch.float32))
    return net.eval()


# 特意造的三个网络（每一格一样）：
#   A 极有把握地说 0 类（分数 30），B 说 1 类，C 稍微偏向 2 类、1 类其次。
#   概率取平均 -> 1 类；分数取平均 -> 0 类（A 的大分数压过别的）；只用第一个 -> 0 类；只用最后一个 -> 2 类；
#   只平均前两个 -> 0 类。忘了除以个数时选最大的那一类不变，靠“五类的和是 1”抓。
TRICK = ([30.0, 0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0, 0.0], [0.0, 2.5, 2.6, 0.0, 0.0])


def _mean_softmax(nets, x):
    with torch.no_grad():
        return torch.stack([torch.softmax(n(x), dim=1) for n in nets]).mean(dim=0)


def _forward_cv(path, x):
    net = cv2.dnn.readNetFromONNX(str(path))
    net.setInput(x)
    return net.forward()


@pytest.fixture(scope="module")
def three_nets():
    return [_random_net(s) for s in (1, 2, 3)]


@pytest.fixture(scope="module")
def averaged_onnx(three_nets, tmp_path_factory):
    path = tmp_path_factory.mktemp("avg") / "avg.onnx"
    export_onnx.export(export_onnx.average(three_nets), path)
    return path


# ======== 取平均的函数 ======== #


def test_average_is_softmax_per_net_then_mean(three_nets):
    model = export_onnx.average(three_nets)
    assert isinstance(model, torch.nn.Module)
    x = torch.from_numpy(np.random.default_rng(0).random((2, 1, 64, 96), dtype=np.float32))
    with torch.no_grad():
        got = model(x)
    want = _mean_softmax(three_nets, x)
    assert got.shape == (2, 5, 16, 24)
    assert float((got - want).abs().max()) <= 1e-6
    assert float((got.sum(dim=1) - 1).abs().max()) <= 1e-5


@pytest.mark.parametrize("count", [0, 1])
def test_average_needs_at_least_two_nets(count):
    with pytest.raises(ValueError):
        export_onnx.average([_random_net(s) for s in range(count)])


def test_the_trick_nets_tell_the_ways_of_averaging_apart():
    # 先确认造的网络确实让几种错的做法和对的做法给出不同的类。
    nets = [_constant_net(s) for s in TRICK]
    x = torch.zeros(1, 1, 32, 32)
    with torch.no_grad():
        raw = [n(x)[0, :, 0, 0] for n in nets]
    right = int(_mean_softmax(nets, x)[0, :, 0, 0].argmax())
    assert right == 1
    assert int(torch.stack(raw).mean(dim=0).argmax()) == 0  # 分数取平均
    assert int(raw[0].argmax()) == 0  # 只用第一个
    assert int(raw[-1].argmax()) == 2  # 只用最后一个
    assert int(_mean_softmax(nets[:2], x)[0, :, 0, 0].argmax()) == 0  # 只平均前两个


# ======== 导出的文件 ======== #


@pytest.mark.parametrize("h, w", [(128, 200), (130, 222)])
def test_exported_average_matches_pytorch_in_opencv(three_nets, averaged_onnx, h, w):
    x = np.random.default_rng(h).random((1, 1, h, w), dtype=np.float32)
    got = _forward_cv(averaged_onnx, x)
    want = _mean_softmax(three_nets, torch.from_numpy(x)).numpy()
    assert got.shape == want.shape == (1, 5, -(-h // 4), -(-w // 4))
    assert float(np.abs(got - want).max()) <= 1e-5
    assert float(np.abs(got.sum(axis=1) - 1).max()) <= 1e-5


def test_exported_average_keeps_names_opset_and_free_size(averaged_onnx):
    import onnx

    model = onnx.load(str(averaged_onnx))
    graph = model.graph
    assert [i.name for i in graph.input] == ["grey"]
    assert [o.name for o in graph.output] == ["scores"]
    assert [op.version for op in model.opset_import if op.domain in ("", "ai.onnx")] == [export_onnx.OPSET]
    dims = graph.input[0].type.tensor_type.shape.dim
    assert [d.dim_value for d in dims[:2]] == [1, 1]
    assert dims[2].dim_param and dims[3].dim_param
    assert "Softmax" in {n.op_type for n in graph.node}


def test_film_model_reads_the_average_and_agrees_with_pytorch(three_nets, averaged_onnx):
    grey = np.random.default_rng(5).integers(0, 256, (120, 168), dtype=np.uint8)
    x = torch.from_numpy(grey.astype(np.float32) / 255.0)[None, None]
    probs = _mean_softmax(three_nets, x)[0].numpy()
    for model in (cg.FilmModel(averaged_onnx), cg.FilmModel(averaged_onnx.read_bytes())):
        got = model.classes(grey)
        assert got.shape == (30, 42)
        top2 = np.sort(probs, axis=0)[-2:]
        clear = (top2[1] - top2[0]) > 1e-4  # 两类概率几乎相等的格子不比
        assert clear.mean() > 0.9
        assert (got[clear] == probs.argmax(axis=0)[clear]).all()
        assert float(np.abs(model.scores(grey).sum(axis=0) - 1).max()) <= 1e-5


def test_exported_average_uses_probabilities_and_every_net(tmp_path):
    path = tmp_path / "trick.onnx"
    export_onnx.export(export_onnx.average([_constant_net(s) for s in TRICK]), path)
    grey = np.full((64, 80), 100, np.uint8)
    model = cg.FilmModel(path)
    assert (model.classes(grey) == 1).all()
    scores = model.scores(grey)
    want = _mean_softmax([_constant_net(s) for s in TRICK], torch.zeros(1, 1, 64, 80))[0].numpy()
    assert float(np.abs(scores - want).max()) <= 1e-5
    assert float(np.abs(scores.sum(axis=0) - 1).max()) <= 1e-5


# ======== 命令行 ======== #


def _save(net, path):
    torch.save(net.state_dict(), path)
    return path


@pytest.fixture()
def sources(tmp_path):
    return [_save(_random_net(s), tmp_path / f"m{s}.pt") for s in (1, 2, 3)]


def test_single_usage_is_unchanged(tmp_path, capsys):
    net = _random_net(9)
    pt, out = _save(net, tmp_path / "film.pt"), tmp_path / "单个" / "film.onnx"
    assert export_onnx.main([str(pt), str(out)]) == 0
    text = capsys.readouterr().out
    assert hashlib.sha256(out.read_bytes()).hexdigest() in text
    assert str(out.stat().st_size) in text
    assert "概率" not in text
    x = np.random.default_rng(1).random((1, 1, 96, 132), dtype=np.float32)
    got = _forward_cv(out, x)
    with torch.no_grad():
        want = net(torch.from_numpy(x)).numpy()
    # 还是一个网络的分数：不是概率，各类的和不是 1。
    assert float(np.abs(got - want).max()) <= 1e-4
    assert float(np.abs(got.sum(axis=1) - 1).max()) > 0.1
    import onnx

    assert {n.op_type for n in onnx.load(str(out)).graph.node} <= {"Conv", "Relu"}


def test_average_command_line_writes_one_file_and_prints_hashes(sources, tmp_path, capsys):
    out = tmp_path / "导出 文件夹" / "avg.onnx"
    assert export_onnx.main(["--average", str(out)] + [str(p) for p in sources]) == 0
    text = capsys.readouterr().out
    for p in sources:
        assert hashlib.sha256(p.read_bytes()).hexdigest() in text
    data = out.read_bytes()
    assert hashlib.sha256(data).hexdigest() in text
    assert str(len(data)) in text
    assert "取平均以后的概率，不是分数" in text
    nets = [tp.load_net(p) for p in sources]
    x = np.random.default_rng(2).random((1, 1, 72, 100), dtype=np.float32)
    want = _mean_softmax(nets, torch.from_numpy(x)).numpy()
    assert float(np.abs(_forward_cv(out, x) - want).max()) <= 1e-5


def _refused(argv, capsys, out, word):
    assert export_onnx.main([str(a) for a in argv]) == 2
    err = capsys.readouterr().err
    assert "出错" in err and word in err
    assert not Path(out).exists()


def test_average_refuses_fewer_than_two_files(sources, tmp_path, capsys):
    out = tmp_path / "o.onnx"
    _refused(["--average", out], capsys, out, "至少")
    _refused(["--average", out, sources[0]], capsys, out, "至少")


def test_average_refuses_the_same_model_twice(sources, tmp_path, capsys):
    copy = tmp_path / "copy" / "again.pt"
    copy.parent.mkdir()
    shutil.copyfile(sources[1], copy)
    out = tmp_path / "o.onnx"
    _refused(["--average", out, sources[0], sources[1], copy], capsys, out, copy.name)
    _refused(["--average", out, sources[0], sources[0]], capsys, out, sources[0].name)


@pytest.mark.parametrize("problem", ["other_net", "garbage", "missing"])
def test_average_refuses_a_file_that_is_not_this_net(sources, tmp_path, capsys, problem):
    bad = tmp_path / "bad.pt"
    if problem == "other_net":
        torch.save(torch.nn.Linear(3, 2).state_dict(), bad)
    elif problem == "garbage":
        bad.write_bytes(b"not a model")
    out = tmp_path / "o.onnx"
    _refused(["--average", out, sources[0], bad], capsys, out, "bad.pt")


def test_average_refuses_an_output_that_is_one_of_the_sources(sources, tmp_path, capsys):
    before = sources[1].read_bytes()
    same = tmp_path / "sub" / ".." / sources[1].name
    assert export_onnx.main(["--average", str(same), str(sources[0]), str(sources[1])]) == 2
    err = capsys.readouterr().err
    assert "出错" in err and "输出" in err
    assert sources[1].read_bytes() == before


def test_average_refuses_when_the_output_is_forgotten(sources, capsys):
    # 忘了写输出时第一个模型会被当成输出：不能把它覆盖成另外两个的 ONNX。
    before = [p.read_bytes() for p in sources]
    assert export_onnx.main(["--average"] + [str(p) for p in sources]) == 2
    err = capsys.readouterr().err
    assert "出错" in err and ".onnx" in err and "第一个" in err
    assert [p.read_bytes() for p in sources] == before
    assert sorted(p.name for p in sources[0].parent.iterdir()) == sorted(p.name for p in sources)


def test_average_refuses_a_source_that_is_an_onnx(sources, tmp_path, capsys):
    # 来源里有 .onnx 多半是输出和来源写反了：说清楚输出放在第一个。
    other = tmp_path / "other.ONNX"
    export_onnx.export(_random_net(4), other)
    out = tmp_path / "o.onnx"
    _refused(["--average", out, sources[0], other], capsys, out, "第一个")
    _refused(["--average", out, sources[0], other], capsys, out, "other.ONNX")


def test_average_output_suffix_is_case_insensitive(sources, tmp_path, capsys):
    out = tmp_path / "AVG.ONNX"
    assert export_onnx.main(["--average", str(out), str(sources[0]), str(sources[1])]) == 0
    assert out.stat().st_size > 0


def test_single_usage_still_takes_any_output_name(tmp_path, capsys):
    # 单个模型的用法不加后缀的规定（和以前一样）。
    pt, out = _save(_random_net(8), tmp_path / "film.pt"), tmp_path / "film.bin"
    assert export_onnx.main([str(pt), str(out)]) == 0
    assert out.stat().st_size > 0
