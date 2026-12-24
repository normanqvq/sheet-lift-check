"""薄膜的小网络的第二种结构 field（scripts/train/thin_patches.py）：看得更远（89 个像素），步长、参数个数和 base 一样。

查的是：每一个用到尺寸的函数都按网络结构取尺寸（field 的网络不会悄悄用 64 的小块），存下来的文件记得结构，
旧的文件（只有参数）照旧读成 base，导出的 ONNX 能被 opencv 和现场的 thinfilm.ThinModel 读。只用合成数据。
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
sys.path.insert(0, str(ROOT / "tests"))

import thin_patches as th  # noqa: E402
from test_thin_patches import _rect, folders, pictures  # noqa: E402,F401  （folders 和 pictures 是夹具）

ARCHS = ("base", "field")


# ======== 结构表 ======== #


def test_arch_table():
    assert set(th.ARCHS) == set(ARCHS)
    base, field = th.ARCHS["base"], th.ARCHS["field"]
    # base 就是原来的常数，原来的 import 照旧能用
    assert (base["field"], base["patch"], base["source"], base["scale_min"]) == (th.FIELD, th.PATCH, th.SOURCE, th.SCALE_MIN)
    assert (base["field"], base["patch"], base["source"], base["scale_min"]) == (41, 64, 80, 51)
    assert (field["field"], field["patch"], field["source"], field["scale_min"]) == (89, 128, 160, 102)
    for a in ARCHS:
        spec = th.ARCHS[a]
        # 训练只用正中 2×2 格：它们看到的范围要完全落在小块里面
        assert spec["field"] + th.STRIDE <= spec["patch"]
        # 缩放的范围两种结构一样：0.8 到 1.25 倍
        assert abs(spec["scale_min"] / spec["patch"] - 0.8) < 0.01 and spec["source"] / spec["patch"] == 1.25


def test_unknown_arch_is_refused():
    with pytest.raises(ValueError, match="不认识"):
        th.build_net("wide")
    with pytest.raises(ValueError, match="不认识"):
        th.centre_crop(np.zeros((1, 80, 80), np.uint8), arch="wide")


# ======== 网络 ======== #


def _convs(net):
    return [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]


def test_field_net_has_the_same_weights_shape_and_stride_as_base():
    base, field = th.build_net("base"), th.build_net("field")
    assert base.arch == "base" and field.arch == "field" and th.build_net().arch == "base"
    assert [(k, tuple(v.shape)) for k, v in base.state_dict().items()] == [(k, tuple(v.shape)) for k, v in field.state_dict().items()]
    assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in field.parameters())
    assert [m.dilation[0] for m in _convs(base)] == [1] * 7
    assert [m.dilation[0] for m in _convs(field)] == [1, 1, 1, 2, 3, 4, 1]
    assert [m.stride[0] for m in _convs(field)] == [1, 2, 2, 1, 1, 1, 1]
    for m in _convs(field):
        assert m.kernel_size == (3, 3) and m.padding == m.dilation
    assert {type(m).__name__ for m in field.modules()} - {"Sequential"} == {"Conv2d", "ReLU"}
    with torch.no_grad():
        assert field.eval()(torch.zeros(2, 1, 128, 96)).shape == (2, 4, 32, 24)
        assert field(torch.zeros(1, 1, 62, 90)).shape == (1, 4, 16, 23)


@pytest.mark.parametrize("arch, want", [("base", 41), ("field", 89)])
def test_measured_field_of_one_cell(arch, want):
    # 权重全取正、偏置为 0、输入为正：ReLU 一直开着，梯度在看得到的范围里处处为正，范围外处处为 0
    net = th.build_net(arch).eval()
    with torch.no_grad():
        for m in _convs(net):
            m.weight.fill_(0.05)
            m.bias.zero_()
    x = (torch.rand(1, 1, 256, 256, generator=torch.Generator().manual_seed(0)) + 0.5).requires_grad_(True)
    net(x)[0, :, 32, 30].sum().backward()
    seen = x.grad[0, 0].numpy() > 0
    ys, xs = np.nonzero(seen)
    half = want // 2
    assert (ys.min(), ys.max()) == (4 * 32 - half, 4 * 32 + half)
    assert (xs.min(), xs.max()) == (4 * 30 - half, 4 * 30 + half)
    assert seen[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].all()  # 整个方块都看得到，中间没有空洞
    assert want == th.ARCHS[arch]["field"]


# ======== 取小块、裁、缩放、变动 ======== #


def test_sample_patches_takes_the_source_size_of_the_arch(pictures):
    img = pictures["a"]
    labels = th.rasterize([_rect("bare", 320, 880, 320, 880)], img.shape)
    patches, classes, centres = th.sample_patches(img, labels, per_class=20, seed=0, arch="field")
    assert patches.shape == (20, 160, 160)
    for patch, (x, y) in zip(patches, centres):
        assert (patch == img[y - 80: y + 80, x - 80: x + 80]).all()
    assert th.sample_patches(img, labels, per_class=20, seed=0)[0].shape == (20, 80, 80)
    with pytest.raises(ValueError, match="128"):
        th.sample_patches(img, labels, size=126, arch="field")


def test_centre_crop_field():
    patches = np.arange(2 * 160 * 160, dtype=np.int64).reshape(2, 160, 160)
    out = th.centre_crop(patches, arch="field")
    assert out.shape == (2, 128, 128) and (out == patches[:, 16:144, 16:144]).all()
    assert th.centre_crop(patches).shape == (2, 64, 64)  # 不写结构就是 base


def test_rescale_field_covers_0p8_to_1p25():
    ramp = torch.arange(160, dtype=torch.float32)[None, None, :].repeat(500, 160, 1)
    out = th.rescale(ramp, torch.Generator().manual_seed(0), arch="field")
    assert out.shape == (500, 128, 128)
    slope = ((out[:, 64, 100] - out[:, 64, 28]) / 72.0).numpy()
    assert slope.min() >= 102 / 128 - 1e-3 and slope.max() <= 160 / 128 + 1e-3
    assert slope.min() < 0.82 and slope.max() > 1.22


@pytest.mark.parametrize("arch, side", [("base", 160), ("field", 80)])
def test_rescale_and_augment_refuse_the_other_arch_size(arch, side):
    x = torch.zeros(4, side, side)
    with pytest.raises(ValueError, match="小块"):
        th.rescale(x, torch.Generator().manual_seed(0), arch=arch)
    with pytest.raises(ValueError, match="小块"):
        th.augment(x, torch.Generator().manual_seed(0), arch=arch)


def test_augment_field_shape_and_seed():
    x = torch.from_numpy(np.random.default_rng(0).integers(20, 200, (16, 160, 160)).astype(np.float32))
    a = th.augment(x, torch.Generator().manual_seed(1), arch="field")
    b = th.augment(x, torch.Generator().manual_seed(1), arch="field")
    assert a.shape == (16, 128, 128) and torch.equal(a, b)
    assert float(a.min()) >= 0 and float(a.max()) <= 255


# ======== 训练和认 ======== #


def _field_set(n=24, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, 160, 160)).astype(np.uint8), np.arange(n, dtype=np.int64) % 4


def test_train_field_feeds_128_patches_and_marks_the_net(monkeypatch):
    x, y = _field_set()
    shapes = []
    real = th._centre_scores

    def spy(scores):
        shapes.append(tuple(scores.shape[1:]))
        return real(scores)

    monkeypatch.setattr(th, "_centre_scores", spy)
    net = th.train(x, y, epochs=1, seed=0, arch="field")
    assert net.arch == "field" and not net.training
    assert shapes and set(shapes) == {(4, 32, 32)}  # 128 的小块，不是 64 的
    assert [m.dilation[0] for m in _convs(net)] == [1, 1, 1, 2, 3, 4, 1]


def test_train_field_same_seed_same_weights_and_refuses_base_patches():
    x, y = _field_set()
    a = th.train(x, y, epochs=1, seed=2, arch="field")
    b = th.train(x, y, epochs=1, seed=2, arch="field")
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))
    with pytest.raises(ValueError, match="160×160"):
        th.train(np.zeros((4, 80, 80), np.uint8), np.zeros((4,), np.int64), epochs=1, arch="field")
    with pytest.raises(ValueError, match="80×80"):
        th.train(x, y, epochs=1)  # 160 的小块给 base


def test_predict_refuses_patches_of_the_other_arch():
    field, base = th.build_net("field").eval(), th.build_net("base").eval()
    assert th.predict(field, np.zeros((3, 128, 128), np.uint8)).shape == (3,)
    with pytest.raises(ValueError, match="128×128"):
        th.predict(field, np.zeros((3, 64, 64), np.uint8))
    with pytest.raises(ValueError, match="64×64"):
        th.predict(base, np.zeros((3, 128, 128), np.uint8))
    # 不知道结构的网络（不是 build_net / load_net 做出来的）不猜
    bare = torch.nn.Sequential(*list(base.children()))
    with pytest.raises(ValueError, match="结构"):
        th.predict(bare, np.zeros((3, 64, 64), np.uint8))


def test_leave_groups_out_threads_the_arch(monkeypatch):
    rng = np.random.default_rng(0)
    scenes = [(f"s{k}", rng.integers(0, 256, (8, 160, 160)).astype(np.uint8), np.asarray([0, 1, 2, 3] * 2, np.int64))
              for k in range(3)]
    seen = []

    def fake_train(patches, classes, epochs=20, seed=0, device="cpu", arch="base"):
        seen.append((patches.shape[1:], arch))
        return th.build_net(arch).eval()

    monkeypatch.setattr(th, "train", fake_train)
    result = th.leave_groups_out(scenes, stress=True, arch="field")
    assert seen == [((160, 160), "field")] * 3
    assert [int(f["confusion"].sum()) for f in result["folds"]] == [8, 8, 8]
    # 不写结构时还是 base：160 的小块到 base 那边要被拒绝，不能悄悄裁成 64
    with pytest.raises(ValueError, match="小块"):
        th.leave_groups_out(scenes, stress=False)


# ======== 存和读 ======== #


def _outputs(net, seed=3, shape=(96, 132)):
    grey = np.random.default_rng(seed).integers(0, 256, shape).astype(np.float32) / 255.0
    with torch.no_grad():
        return net(torch.from_numpy(grey)[None, None]).numpy()


@pytest.mark.parametrize("arch", ARCHS)
def test_save_and_load_keep_the_arch(tmp_path, arch):
    torch.manual_seed(5)
    net = th.build_net(arch).eval()
    th.save_net(net, tmp_path / "thin.pt")
    raw = torch.load(tmp_path / "thin.pt", map_location="cpu", weights_only=True)
    assert raw["arch"] == arch and sorted(raw) == ["arch", "state"]
    again = th.load_net(tmp_path / "thin.pt")
    assert again.arch == arch and not again.training
    assert [m.dilation[0] for m in _convs(again)] == [m.dilation[0] for m in _convs(net)]
    assert np.array_equal(_outputs(again), _outputs(net))


def test_old_files_load_as_base_with_identical_outputs(tmp_path):
    # 旧的 thin.pt 只有参数（state_dict），没有写结构：一律是 base
    torch.manual_seed(7)
    net = th.build_net("base").eval()
    torch.save(net.state_dict(), tmp_path / "old.pt")
    again = th.load_net(tmp_path / "old.pt")
    assert again.arch == "base" and np.array_equal(_outputs(again), _outputs(net))


def test_load_net_refuses_bad_new_files(tmp_path):
    state = th.build_net("field").state_dict()
    torch.save({"arch": "wide", "state": state}, tmp_path / "wide.pt")
    torch.save({"arch": "field", "state": state, "extra": 1}, tmp_path / "extra.pt")
    torch.save({"arch": "field", "state": th.tp.build_net().state_dict()}, tmp_path / "white.pt")
    for name in ("wide.pt", "extra.pt", "white.pt"):
        with pytest.raises(ValueError, match="不是"):
            th.load_net(tmp_path / name)


# ======== 导出 ======== #


def _save(tmp_path, arch, seed):
    torch.manual_seed(seed)
    path = tmp_path / f"{arch}{seed}.pt"
    th.save_net(th.build_net(arch), path)
    return path


def _opencv(path, grey):
    dnn = cv2.dnn.readNetFromONNX(np.fromfile(str(path), np.uint8))
    dnn.setInput(grey[None, None])
    return dnn.forward()


@pytest.mark.parametrize("shape", [(96, 128), (200, 152), (160, 160)])
def test_field_export_is_read_by_opencv(tmp_path, shape):
    path = _save(tmp_path, "field", 1)
    size, digest, worst = th.export_nets([path], tmp_path / "输出" / "thin.onnx")
    assert worst <= th.ONNX_TOL
    grey = np.random.default_rng(1).integers(0, 256, shape).astype(np.float32) / 255.0
    with torch.no_grad():
        want = th.load_net(path)(torch.from_numpy(grey)[None, None]).numpy()
    got = _opencv(tmp_path / "输出" / "thin.onnx", grey)
    assert got.shape == want.shape == (1, 4, shape[0] // 4, shape[1] // 4)
    assert np.abs(got - want).max() <= th.ONNX_TOL


def test_field_average_export(tmp_path):
    paths = [_save(tmp_path, "field", s) for s in (1, 2)]
    th.export_nets(paths, tmp_path / "avg.onnx")
    grey = np.random.default_rng(2).integers(0, 256, (136, 200)).astype(np.float32) / 255.0
    with torch.no_grad():
        want = np.mean([torch.softmax(th.load_net(p)(torch.from_numpy(grey)[None, None]), dim=1)[0].numpy() for p in paths], axis=0)
    got = _opencv(tmp_path / "avg.onnx", grey)[0]
    assert got.shape == (4, 34, 50) and np.abs(got - want).max() <= th.ONNX_TOL


def test_check_onnx_tries_a_non_square_size(tmp_path, monkeypatch):
    path = _save(tmp_path, "field", 1)
    th.export_nets([path], tmp_path / "a.onnx")
    sizes = []
    real = th.cv2.dnn.readNetFromONNX

    class Spy:
        def __init__(self, data):
            self.net = real(data)

        def setInput(self, blob):
            sizes.append(blob.shape[2:])
            self.net.setInput(blob)

        def forward(self):
            return self.net.forward()

    monkeypatch.setattr(th.cv2.dnn, "readNetFromONNX", Spy)
    th.check_onnx(tmp_path / "a.onnx", th.load_net(path))
    assert len(set(sizes)) >= 2 and any(h != w for h, w in sizes)


def test_export_refuses_a_mix_of_archs(tmp_path, capsys):
    base, field = _save(tmp_path, "base", 1), _save(tmp_path, "field", 2)
    with pytest.raises(ValueError, match="结构不一样"):
        th.export_nets([base, field], tmp_path / "mix.onnx")
    assert not (tmp_path / "mix.onnx").exists()
    assert th.main(["export", str(tmp_path / "mix.onnx"), str(field), str(base)]) == 2
    assert "结构不一样" in capsys.readouterr().err and not (tmp_path / "mix.onnx").exists()
    # 旧的文件（base）和新写的 base 可以一起取平均
    torch.manual_seed(9)
    torch.save(th.build_net().state_dict(), tmp_path / "old.pt")
    th.export_nets([base, tmp_path / "old.pt"], tmp_path / "ok.onnx")


def test_onsite_margin_matches_the_onsite_reader():
    sys.path.insert(0, str(ROOT / "scripts" / "onsite"))
    import thinfilm

    assert th.ONSITE_MARGIN == thinfilm.MODEL_MARGIN
    assert th.onsite_warning("base") is None
    assert "现场" in th.onsite_warning("field") and "44" in th.onsite_warning("field")


def test_export_of_field_warns_about_the_onsite_margin(tmp_path, capsys):
    base, field = _save(tmp_path, "base", 1), _save(tmp_path, "field", 2)
    assert th.main(["export", str(tmp_path / "b.onnx"), str(base)]) == 0
    assert "***" not in capsys.readouterr().err
    assert th.main(["export", str(tmp_path / "f.onnx"), str(field)]) == 0
    err = capsys.readouterr().err
    assert "***" in err and "现场" in err and (tmp_path / "f.onnx").exists()


def test_onsite_reader_accepts_the_field_model(tmp_path):
    # 只说明文件读得进、整块算出来对；范围边上的格不对（边距不够），见上面两个测试
    sys.path.insert(0, str(ROOT / "scripts" / "onsite"))
    import thinfilm

    path = _save(tmp_path, "field", 3)
    th.export_nets([path], tmp_path / "thin.onnx")
    grey = np.random.default_rng(4).integers(0, 256, (128, 160)).astype(np.uint8)
    with torch.no_grad():
        want = th.load_net(path)(torch.from_numpy(grey.astype(np.float32) / 255.0)[None, None])[0].numpy()
    for source in (tmp_path / "thin.onnx", (tmp_path / "thin.onnx").read_bytes()):
        got = thinfilm.ThinModel(source).scores(grey)
        assert got.shape == (4, 32, 40) and np.abs(got - want).max() <= th.ONNX_TOL


# ======== 命令行 ======== #


def test_main_train_field(folders, capsys):
    root, notes, pics = folders
    out = root / "field"
    assert th.main(["train", str(notes), str(pics), "--out", str(out), "--per-class", "10", "--epochs", "1", "--arch", "field",
                    "--fold-models"]) == 0
    text = (out / "report.txt").read_text(encoding="utf-8-sig")
    assert "field" in text and "89" in text and "128" in text and "160" in text
    for p in out.glob("*.pt"):
        assert th.load_net(p).arch == "field"
    capsys.readouterr()
    assert th.main(["export", str(out / "thin.onnx"), str(out / "thin.pt")]) == 0
    printed = capsys.readouterr().out
    assert "field" in printed and "sha256" in printed


def test_main_train_base_by_default(folders):
    root, notes, pics = folders
    out = root / "base"
    assert th.main(["train", str(notes), str(pics), "--out", str(out), "--per-class", "10", "--epochs", "1"]) == 0
    text = (out / "report.txt").read_text(encoding="utf-8-sig")
    assert "base" in text and "field" not in text
    assert "每一格看到 41×41 个像素，进网络的小块 64×64（从图上取 80×80）" in text
    assert th.load_net(out / "thin.pt").arch == "base"
    raw = torch.load(out / "thin.pt", map_location="cpu", weights_only=True)
    assert raw["arch"] == "base"


def test_main_refuses_an_unknown_arch(folders, tmp_path):
    root, notes, pics = folders
    with pytest.raises(SystemExit):
        th.main(["train", str(notes), str(pics), "--out", str(tmp_path / "o"), "--arch", "wide"])
    assert not (tmp_path / "o").exists()
