"""seg_speed.py（现场测 DINOv2 分割 ONNX 的速度）和 make_speed_model.py（造随机权重的同结构模型）的测试。

用 torch 现做的小 ONNX（输入 grey [1,1,266,266]、输出 scores [1,2,266,266]，和 dino_seg 的导出一样），不要 timm、不下载。
"""

import ast
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "onsite"))
sys.path.insert(0, str(ROOT / "scripts" / "train"))

import seg_speed as ss  # noqa: E402

WIN = 266


# ======== 小模型 ======== #


class Tiny(torch.nn.Module):
    """一层 3×3 卷积，一类变两类分数：形状和 dino_seg 的导出一样。"""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = torch.nn.Conv2d(1, 2, 3, padding=1)

    def forward(self, grey):
        return self.conv(grey)


class NaNOut(Tiny):
    def forward(self, grey):
        return self.conv(grey) * float("nan")


def make_onnx(folder: Path, name: str = "dino_seg_random_op13", ref: bool = True, bad_ref: bool = False, nan: bool = False) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.onnx"
    net = (NaNOut() if nan else Tiny()).eval()
    x = np.random.default_rng(0).uniform(0, 1, (1, 1, WIN, WIN)).astype(np.float32)
    torch.onnx.export(net, (torch.from_numpy(x),), str(path), input_names=["grey"], output_names=["scores"],
                      opset_version=13, dynamo=False)
    if ref:
        with torch.no_grad():
            y = net(torch.from_numpy(x)).numpy()
        if bad_ref:
            y = y + 0.01
        np.savez(str(folder / f"{name}.ref.npz"), x=x, y=y)
    return path


def run(argv, capsys=None):
    code = ss.main([str(a) for a in argv])
    return code


def report_of(folder: Path) -> str:
    files = sorted(folder.glob("seg_speed_report_*.txt"))
    assert files, "没有写报告"
    raw = files[-1].read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "报告要 UTF-8 带 BOM"
    return raw.decode("utf-8-sig")


# ======== 正常的一遍 ======== #


def test_normal_run_reports_versions_size_and_times(tmp_path):
    folder = tmp_path / "模型 文件夹"
    path = make_onnx(folder)
    assert run([path, "--runs", "2", "--crops", "1"]) == 0
    text = report_of(folder)
    for word in ("Python", "numpy", "opencv", cv2.__version__, "逻辑核", "读得了", "和 PyTorch 最大相差", "算得对",
                 "一个窗（266×266）", "一张裁块（800×800，16 个窗）", "毫秒", "MB", "sha256"):
        assert word in text, word


def test_without_ref_file_says_so_and_still_times(tmp_path):
    path = make_onnx(tmp_path, ref=False)
    assert run([path, "--runs", "1", "--crops", "1"]) == 0
    text = report_of(tmp_path)
    assert "没有 .ref.npz" in text
    assert "一张裁块（800×800，16 个窗）" in text


def test_wrong_ref_is_reported_and_exit_code_is_1(tmp_path):
    path = make_onnx(tmp_path, bad_ref=True)
    assert run([path, "--runs", "1", "--crops", "1"]) == 1
    assert "算得不对" in report_of(tmp_path)


def test_ref_with_wrong_shape_is_explained_not_a_crash(tmp_path):
    path = make_onnx(tmp_path, ref=False)
    np.savez(str(tmp_path / "dino_seg_random_op13.ref.npz"), x=np.zeros((1, 1, 10, 10), np.float32),
             y=np.zeros((1, 2, 10, 10), np.float32))
    assert run([path, "--runs", "1", "--crops", "1"]) == 1
    assert "ref.npz" in report_of(tmp_path)


def test_broken_model_is_reported_and_the_others_still_run(tmp_path):
    bad = tmp_path / "dino_seg_random_bad.onnx"
    bad.write_bytes(b"not an onnx file")
    empty = tmp_path / "dino_seg_random_empty.onnx"
    empty.write_bytes(b"")
    good = make_onnx(tmp_path)
    assert run([bad, empty, good, "--runs", "1", "--crops", "1"]) == 1
    text = report_of(tmp_path)
    assert text.count("读不了") >= 2
    assert "算得对" in text


def test_missing_model_file_is_reported(tmp_path):
    good = make_onnx(tmp_path)
    assert run([tmp_path / "没有这个.onnx", good, "--runs", "1", "--crops", "1"]) == 1
    assert "找不到" in report_of(tmp_path)


def test_default_models_are_found_next_to_the_script(tmp_path, monkeypatch):
    make_onnx(tmp_path, "dino_seg_random_op17")
    make_onnx(tmp_path, "dino_seg_random_op13")
    (tmp_path / "other.onnx").write_bytes(b"x")
    monkeypatch.setattr(ss, "HERE", tmp_path)
    assert run(["--runs", "1", "--crops", "1"]) == 0
    text = report_of(tmp_path)
    assert "dino_seg_random_op17.onnx" in text and "dino_seg_random_op13.onnx" in text
    assert "other.onnx" not in text


def test_no_models_anywhere_gives_chinese_message_and_exit_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ss, "HERE", tmp_path)
    assert run([]) == 2
    assert "没有找到" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [["--runs", "0"], ["--crops", "-1"], ["--threads", "0"], ["--nonsense"]])
def test_bad_options_give_chinese_message_and_exit_2(tmp_path, bad, capsys):
    path = make_onnx(tmp_path)
    assert run([path] + bad) == 2
    out = capsys.readouterr()
    assert any("\u4e00" <= ch <= "\u9fff" for ch in out.out + out.err)


def test_report_never_overwrites_an_old_one(tmp_path):
    path = make_onnx(tmp_path)
    run([path, "--runs", "1", "--crops", "1"])
    run([path, "--runs", "1", "--crops", "1"])
    assert len(list(tmp_path.glob("seg_speed_report_*.txt"))) == 2


def test_out_option_writes_where_asked(tmp_path):
    path = make_onnx(tmp_path / "m")
    out = tmp_path / "报告" / "r.txt"
    assert run([path, "--runs", "1", "--crops", "1", "--out", out]) == 0
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")


def test_threads_option_is_applied_and_reported(tmp_path):
    path = make_onnx(tmp_path)
    before = cv2.getNumThreads()
    try:
        assert run([path, "--runs", "1", "--crops", "1", "--threads", "2"]) == 0
        text = report_of(tmp_path)
        # 有的 opencv（例如 Mac 上 GCD 的那种）不理 setNumThreads：报告里要求的和它自己说的都写，不假装设上了
        assert "要求 opencv 用 2 个线程" in text
        assert "opencv 用 {} 个线程".format(cv2.getNumThreads()) in text
    finally:
        cv2.setNumThreads(before)


def test_without_onnxruntime_says_not_installed(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    path = make_onnx(tmp_path)
    assert run([path, "--runs", "1", "--crops", "1"]) == 0
    assert "onnxruntime：没装" in report_of(tmp_path)


# ======== 一张裁块怎么拼 ======== #


def test_crop_starts_match_the_training_script():
    assert ss.crop_starts(800, 266, 178) == [0, 178, 356, 534]


def test_crop_prob_averages_overlapping_windows():
    calls = []

    def forward(x):
        assert x.shape == (1, 1, WIN, WIN) and x.dtype == np.float32
        calls.append(1)
        s = np.zeros((1, 2, WIN, WIN), np.float32)
        s[0, 1] = 50.0 if len(calls) == 1 else -50.0  # 只有第一个窗（左上）说是料层
        return s

    p = ss.crop_prob(forward, np.zeros((800, 800), np.uint8))
    assert len(calls) == 16 and p.shape == (800, 800)
    assert p[0, 0] == pytest.approx(1.0)        # 只有第一个窗盖着
    assert p[0, 200] == pytest.approx(0.5)      # 第一、第二个窗都盖着
    assert p[200, 200] == pytest.approx(0.25)   # 四个窗盖着
    assert p[799, 799] == pytest.approx(0.0)


def test_crop_prob_feeds_grey_divided_by_255():
    seen = []

    def forward(x):
        seen.append(float(x.max()))
        return np.zeros((1, 2, WIN, WIN), np.float32)

    ss.crop_prob(forward, np.full((800, 800), 255, np.uint8))
    assert seen and all(v == pytest.approx(1.0) for v in seen)


def test_imports_only_numpy_and_opencv_and_parses_on_python_38():
    text = (ROOT / "scripts" / "onsite" / "seg_speed.py").read_text(encoding="utf-8")
    tree = ast.parse(text, feature_version=(3, 8))
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            top.add((node.module or "").split(".")[0])
    third_party = {n for n in top if n not in sys.stdlib_module_names and n != "__future__"}
    assert third_party == {"numpy", "cv2"}


# ======== 造模型 ======== #


class FakeBackbone(torch.nn.Module):
    """假的 DINOv2：14 像素一格，返回 (CLS, 第 6 层, 第 12 层)，每格 6 维。"""

    patch = 14
    dim = 6

    def __init__(self):
        super().__init__()
        self.c6 = torch.nn.Conv2d(3, self.dim, 14, stride=14)
        self.c12 = torch.nn.Conv2d(self.dim, self.dim, 1)

    def forward(self, x):
        f6 = self.c6(x)
        f12 = self.c12(torch.relu(f6))
        return f12.mean(dim=(2, 3)), f6, f12


def test_make_speed_model_writes_both_opsets_refs_and_checksums(tmp_path, monkeypatch):
    import make_speed_model as msm

    made = []

    def fake(img_size):
        made.append(img_size)
        return FakeBackbone().eval()

    monkeypatch.setattr(msm, "random_backbone", fake)
    out = tmp_path / "出"
    assert [p.name for p in msm.make(tmp_path / "默认")] == ["dino_seg_random_op17.onnx"]
    paths = msm.make(out, opsets=(17, 13))
    assert made and all(s == 532 for s in made)
    assert sorted(p.name for p in paths) == ["dino_seg_random_op13.onnx", "dino_seg_random_op17.onnx"]
    sums = (out / "SHA256SUMS.txt").read_text(encoding="utf-8")
    for p in paths:
        ref = np.load(str(p.with_suffix(".ref.npz")))
        assert ref["x"].shape == (1, 1, WIN, WIN) and ref["y"].shape == (1, 2, WIN, WIN)
        net = cv2.dnn.readNetFromONNX(np.fromfile(str(p), np.uint8))
        net.setInput(ref["x"])
        assert np.abs(net.forward() - ref["y"]).max() < 1e-3
        assert p.name in sums and p.with_suffix(".ref.npz").name in sums
    assert ss.main([str(p) for p in paths] + ["--runs", "1", "--crops", "1"]) == 0


class LayerScaleLike(torch.nn.Module):
    """像 timm 的 LayerScale：随机初始化时 gamma 是 1e-5，块几乎不起作用。"""

    def __init__(self):
        super().__init__()
        self.gamma = torch.nn.Parameter(torch.full((6,), 1e-5))


class FakeBackboneWithBlocks(FakeBackbone):
    def __init__(self):
        super().__init__()
        self.ls = LayerScaleLike()
        self.attn = torch.nn.Module()
        self.attn.fused_attn = True


def test_random_model_has_working_blocks_fused_attention_off_and_is_repeatable(monkeypatch):
    import make_speed_model as msm
    import seg_compare as sc

    monkeypatch.setattr(msm, "random_backbone", lambda img_size: FakeBackboneWithBlocks().eval())
    net = msm.build_net(sc.default_settings(pretrained=False))
    b = net.backbone
    # *** gamma 留在 1e-5 的话，块里算错了和 PyTorch 比也看不出来 ***
    assert float(b.ls.gamma.abs().min()) >= 0.1
    assert b.attn.fused_attn is False
    x = torch.rand(1, 1, WIN, WIN)
    with torch.no_grad():
        a = net(x)
        again = msm.build_net(sc.default_settings(pretrained=False))(x)
    assert torch.equal(a, again)


def test_nan_output_without_ref_fails(tmp_path):
    path = make_onnx(tmp_path, ref=False, nan=True)
    assert run([path, "--runs", "1", "--crops", "0"]) == 1
    assert "NaN" in report_of(tmp_path)


def test_window_and_crop_counts_and_warmup_are_what_the_report_says(tmp_path, monkeypatch):
    path = make_onnx(tmp_path)
    calls = []
    real = ss._opencv_forward

    def counting(net):
        f = real(net)
        return lambda x: calls.append(1) or f(x)

    monkeypatch.setattr(ss, "_opencv_forward", counting)
    assert run([path, "--runs", "2", "--crops", "1"]) == 0
    # 第一次 1 + 再热 (WARMUP - 1) + 一个窗 2 次 + 一张裁块 16 个窗
    assert ss.WARMUP == 2 and len(calls) == 1 + 1 + 2 + 16


def test_long_opencv_error_keeps_its_end(tmp_path, monkeypatch):
    path = make_onnx(tmp_path)

    def refuse(data):
        raise cv2.error("前面" + "x" * 1000 + " shape[i] == 1 TAIL")

    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", refuse)
    assert run([path, "--runs", "1", "--crops", "0"]) == 1
    assert "TAIL" in report_of(tmp_path)


def test_narrow_console_encoding_still_writes_the_report(tmp_path, monkeypatch):
    import io

    narrow = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", narrow)
    path = make_onnx(tmp_path / "中文")
    assert run([path, "--runs", "1", "--crops", "0"]) == 0
    assert report_of(tmp_path / "中文")


@pytest.mark.skipif(sys.platform == "win32", reason="chmod 在 Windows 上不管用")
def test_read_only_model_folder_falls_back_to_current_folder(tmp_path, monkeypatch):
    import os

    folder = tmp_path / "只读"
    path = make_onnx(folder)
    here = tmp_path / "当前"
    here.mkdir()
    monkeypatch.chdir(here)
    folder.chmod(0o555)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip("以 root 跑，只读不生效")
        assert run([path, "--runs", "1", "--crops", "0"]) == 0
    finally:
        folder.chmod(0o755)
    assert report_of(here)


def test_ctrl_c_keeps_what_was_already_measured(tmp_path, monkeypatch):
    path = make_onnx(tmp_path)

    def stop(forward, img):
        raise KeyboardInterrupt

    monkeypatch.setattr(ss, "crop_prob", stop)
    assert run([path, "--runs", "1", "--crops", "1"]) == 1
    text = report_of(tmp_path)
    assert "一个窗（266×266）" in text and "算得对" in text and "被中断" in text


def test_memory_is_reported_before_onnxruntime(tmp_path):
    path = make_onnx(tmp_path)
    assert run([path, "--runs", "1", "--crops", "0"]) == 0
    text = report_of(tmp_path)
    assert text.index("opencv 量完时进程最多占内存") < text.index("onnxruntime")
