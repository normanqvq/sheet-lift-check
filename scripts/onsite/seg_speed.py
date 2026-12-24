# -*- coding: utf-8 -*-
"""Measure how long the DINOv2 segmentation network (ONNX) takes with OpenCV on this computer.

    python seg_speed.py
    python seg_speed.py model.onnx [more.onnx ...] [--runs 10] [--crops 3] [--threads 8] [--out report.txt]

Without a model it uses dino_seg_random_*.onnx next to the script: random weights but the
same structure (see scripts/train/make_speed_model.py), so time and size are real and the
output is meaningless.

Per model: file size, load time, whether OpenCV can read it, whether the output matches
PyTorch (if <name>.ref.npz is there), time for one 266x266 window and for one 800x800 crop
(16 overlapping windows, averaged). CPU only. If onnxruntime is installed, one window is
timed with it as well.

Exit code: 0 everything readable and correct, 1 something is not or the report could not be
written, 2 bad arguments or no model found.
Needs only numpy and OpenCV, Python 3.8 or later.
"""

import argparse
import datetime
import hashlib
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_GLOB = "dino_seg_random_*.onnx"

# 和 scripts/train/seg_compare.py 读整张裁块的做法一样（像素）
WIN = 266
CROP = 800
STRIDE = 178
REF_TOL = 1e-3
WARMUP = 2


# ======== 一张裁块怎么读 ======== #


def crop_starts(crop, win, stride):
    """每个方向窗的起点（像素）：800、266、178 时是 0、178、356、534，最后一个窗正好到边。"""
    if win > crop or stride < 1 or (crop - win) % stride:
        raise ValueError("窗 {}、步长 {} 盖不满 {}".format(win, stride, crop))
    return list(range(0, crop - win + 1, stride))


def _prob(scores):
    """两类分数 [1, 2, H, W] → “是料层”的概率 [H, W]（两类的 softmax，写成不会溢出的样子）。"""
    d = np.clip(scores[0, 0].astype(np.float64) - scores[0, 1].astype(np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(d))


def crop_prob(forward, img):
    """一张 800×800 的灰度裁块（uint8）按窗读，重叠的地方概率取平均，返回 [800, 800] 的概率（原图像素）。

    forward：输入 [1, 1, 266, 266]（灰度 ÷ 255，float32），返回 [1, 2, 266, 266] 的两类分数。
    """
    h, w = img.shape
    ys, xs = crop_starts(h, WIN, STRIDE), crop_starts(w, WIN, STRIDE)
    grey = img.astype(np.float32) / np.float32(255.0)
    acc = np.zeros((h, w), np.float64)
    cnt = np.zeros((h, w), np.float64)
    for y in ys:
        for x in xs:
            win = np.ascontiguousarray(grey[y:y + WIN, x:x + WIN])[None, None]
            scores = np.asarray(forward(win))
            if scores.shape != (1, 2, WIN, WIN):
                raise ValueError("输出是 {}，应该是 (1, 2, {}, {})".format(scores.shape, WIN, WIN))
            acc[y:y + WIN, x:x + WIN] += _prob(scores)
            cnt[y:y + WIN, x:x + WIN] += 1
    return (acc / cnt).astype(np.float32)


# ======== 这台电脑 ======== #


def cpu_name():
    """CPU 的名字。Windows 读注册表；别的系统用 platform 给的（可能很简略）。"""
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "不知道"


def peak_memory_mb():
    """这个进程到现在最多占了多少内存（MB）；量不到返回 None。"""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            c = Counters()
            c.cb = ctypes.sizeof(c)
            proc = ctypes.windll.kernel32.GetCurrentProcess()
            if not ctypes.windll.psapi.GetProcessMemoryInfo(proc, ctypes.byref(c), c.cb):
                return None
            return c.PeakWorkingSetSize / 2 ** 20
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS 给的是字节，Linux 给的是 KB
        return peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10
    except Exception:
        return None


def environment_lines(threads=None):
    lines = ["Python {}（{}）".format(platform.python_version(), sys.executable),
             "numpy {}，opencv {}".format(np.__version__, cv2.__version__),
             "系统 {}".format(platform.platform()),
             "CPU {}，逻辑核 {} 个，opencv 用 {} 个线程".format(cpu_name(), os.cpu_count(), cv2.getNumThreads())]
    if threads is not None:
        # 有的 opencv 不理 setNumThreads：要求的和它自己说的分开写
        lines.append("（--threads：要求 opencv 用 {} 个线程；上面是它自己说的）".format(threads))
    return lines


# ======== 量一个模型 ======== #


def _ms(values):
    """[秒] → “中位数 x 毫秒（最快 y、最慢 z，n 次）”。"""
    v = np.asarray(values, np.float64) * 1000.0
    return "中位数 {:.0f} 毫秒（最快 {:.0f}、最慢 {:.0f}，{} 次）".format(float(np.median(v)), float(v.min()), float(v.max()), len(v))


def _mb(value):
    return "{:.0f} MB".format(value) if value is not None else "量不到"


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _err(err):
    """错误写成一行。opencv 4.x 的错误前面是很长的源码路径，真正的原因在后面：长的留头留尾。"""
    text = "{}: {}".format(type(err).__name__, " ".join(str(err).split()))
    return text if len(text) <= 1500 else text[:300] + " …… " + text[-1200:]


def _read_ref(path):
    """读 <名字>.ref.npz：返回 (x, y) 或者一句说明为什么不能比。"""
    ref = path.with_suffix(".ref.npz")
    if not ref.is_file():
        return None, "没有 .ref.npz，算得对不对没有比"
    try:
        with np.load(str(ref)) as z:
            x, y = np.asarray(z["x"], np.float32), np.asarray(z["y"], np.float32)
    except Exception as err:
        return None, "{} 读不了（{}: {}）".format(ref.name, type(err).__name__, err)
    if x.shape != (1, 1, WIN, WIN) or y.shape != (1, 2, WIN, WIN):
        return None, "{} 的形状不对（x {}、y {}，应该是 (1, 1, {w}, {w}) 和 (1, 2, {w}, {w})）".format(
            ref.name, x.shape, y.shape, w=WIN)
    return (x, y), None


def _opencv_forward(net):
    def forward(x):
        net.setInput(x)
        return net.forward()

    return forward


def _time_window(forward, x, runs):
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        forward(x)
        times.append(time.perf_counter() - t0)
    return times


def _onnxruntime_lines(data, x, ref, runs):
    """装了 onnxruntime 时量一个窗；没装就说没装。"""
    try:
        import onnxruntime as ort
    except ImportError:
        return ["  onnxruntime：没装（现场的程序不用它，只是参考）"]
    try:
        sess = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name

        def forward(v):
            return sess.run(None, {name: v})[0]

        for _ in range(WARMUP):
            forward(x)
        lines = ["  onnxruntime {}（参考，现场的程序不用它）：一个窗 {}".format(ort.__version__, _ms(_time_window(forward, x, runs)))]
        if ref is not None:
            lines.append("  onnxruntime 和 PyTorch 最大相差 {:.2e}".format(float(np.abs(forward(ref[0]) - ref[1]).max())))
        return lines
    except Exception as err:
        return ["  onnxruntime：读不了或者算不了（{}）".format(_err(err))]


def measure(path, runs, crops, lines):
    """量一个模型，量到的一行行加进 lines（中途 Ctrl+C 时已经量到的还在），返回这个模型过没过。读不了、算不对都写进报告，不抛出来。"""
    lines += ["", "======== {} ========".format(path.name), "  路径 {}".format(path)]
    if not path.is_file():
        lines.append("  *** 找不到这个文件 ***")
        return False
    data = np.fromfile(str(path), np.uint8)
    lines.append("  大小 {:.1f} MB（{} 字节），sha256 {}".format(data.size / 2 ** 20, data.size, _sha256(data)))
    t0 = time.perf_counter()
    try:
        net = cv2.dnn.readNetFromONNX(data)
        if net.empty():
            raise ValueError("读出来是空的")
    except Exception as err:  # *** 读不了是要报的结果 ***
        lines.append("  *** opencv 读不了 ***（{}）".format(_err(err)))
        return False
    lines.append("  opencv 读得了，读模型 {:.0f} 毫秒".format((time.perf_counter() - t0) * 1000.0))
    forward = _opencv_forward(net)
    ok = True
    ref, why = _read_ref(path)
    x = ref[0] if ref is not None else np.random.default_rng(0).uniform(0, 1, (1, 1, WIN, WIN)).astype(np.float32)
    try:
        t0 = time.perf_counter()
        y = np.asarray(forward(x))
        first = time.perf_counter() - t0
        if y.shape != (1, 2, WIN, WIN):
            raise ValueError("输出是 {}，应该是 (1, 2, {w}, {w})".format(y.shape, w=WIN))
    except Exception as err:
        lines.append("  *** opencv 算不了 ***（{}）".format(_err(err)))
        return False
    lines.append("  第一次算一个窗 {:.0f} 毫秒（含准备，不算进下面的数）".format(first * 1000.0))
    if ref is None:
        lines.append("  " + why)
        if "没有 .ref.npz" not in why:
            ok = False
    else:
        diff = float(np.abs(y - ref[1]).max())
        # 分数大的时候按比例放宽：PyTorch 的输出最大 |分数| 不到 1 时就是 REF_TOL
        tol = REF_TOL * max(1.0, float(np.abs(ref[1]).max()))
        if diff <= tol and np.isfinite(diff):
            lines.append("  和 PyTorch 最大相差 {:.2e}：算得对（≤ {:.2g}；PyTorch 的分数最大 {:.3g}）".format(
                diff, tol, float(np.abs(ref[1]).max())))
        else:
            lines.append("  *** 和 PyTorch 最大相差 {:.2e}：算得不对（应该 ≤ {:.2g}）***".format(diff, tol))
            ok = False
    if not np.all(np.isfinite(y)):
        lines.append("  *** 输出里有 NaN 或无穷大 ***")
        ok = False
    for _ in range(WARMUP - 1):
        forward(x)
    lines.append("  一个窗（266×266）：{}".format(_ms(_time_window(forward, x, runs))))
    if crops:
        img = np.random.default_rng(1).integers(0, 256, (CROP, CROP), dtype=np.uint8)
        times = []
        for _ in range(crops):
            t0 = time.perf_counter()
            crop_prob(forward, img)
            times.append(time.perf_counter() - t0)
        n = len(crop_starts(CROP, WIN, STRIDE)) ** 2
        lines.append("  一张裁块（800×800，{} 个窗）：{}".format(n, _ms(times)))
    # 进程从开始到现在的最高值：前面量过的模型也算在里面，第一个模型的这个数最准
    lines.append("  opencv 量完时进程最多占内存 {}".format(_mb(peak_memory_mb())))
    lines.extend(_onnxruntime_lines(data.tobytes(), x, ref, runs))
    lines.append("  加上 onnxruntime 以后进程最多占内存 {}".format(_mb(peak_memory_mb())))
    return ok


# ======== 命令行 ======== #


def _say(text):
    """打印；控制台的编码写不了中文时（例如英文 Windows 把输出转到文件）换成问号，不能因为打印丢了报告。"""
    try:
        print(text)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, "replace").decode(enc, "replace"))


def _write_report(text, wanted, folders, name):
    """写报告（UTF-8 带 BOM）：给了 --out 只写那里；不然依次试 folders，第一个写得了的；不覆盖旧的。返回写到的路径或 None。"""
    if wanted is not None:
        targets = [Path(wanted)]
    else:
        targets = []
        for folder in folders:
            out = folder / (name + ".txt")
            n = 1
            while out.exists():
                out = folder / "{}_{}.txt".format(name, n)
                n += 1
            targets.append(out)
    for out in targets:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8-sig")
            return out
        except OSError as err:
            _say("*** 报告写不了：{}（{}）***".format(out, err))
    return None


class _Parser(argparse.ArgumentParser):
    """参数错了用中文说，退出码 2。"""

    def error(self, message):
        _say("参数不对：{}".format(message))
        _say("用法：python seg_speed.py [模型.onnx ...] [--runs 10] [--crops 3] [--threads N] [--out 报告.txt]")
        raise SystemExit(2)


def _parse(argv):
    p = _Parser(description="量 DINOv2 分割网络的 ONNX 在这台电脑上用 opencv 跑多久", add_help=True)
    p.add_argument("models", nargs="*", help="ONNX 文件；不给就用脚本旁边的 " + DEFAULT_GLOB)
    p.add_argument("--runs", type=int, default=10, help="一个窗量几次（至少 1）")
    p.add_argument("--crops", type=int, default=3, help="一张裁块量几次（0 = 不量）")
    p.add_argument("--threads", type=int, default=None, help="opencv 用几个线程（不给就用它自己定的）")
    p.add_argument("--out", default=None, help="报告写到哪里（默认第一个模型的文件夹里，名字带日期时间）")
    args = p.parse_args(argv)
    if args.runs < 1:
        p.error("--runs 至少是 1")
    if args.crops < 0:
        p.error("--crops 不能是负数")
    if args.threads is not None and args.threads < 1:
        p.error("--threads 至少是 1")
    return args


def main(argv=None):
    try:
        args = _parse(sys.argv[1:] if argv is None else argv)
    except SystemExit as err:
        return int(err.code or 0)
    models = [Path(m) for m in args.models] or sorted(HERE.glob(DEFAULT_GLOB))
    if not models:
        _say("没有找到模型：脚本旁边没有 {}，命令后面也没有给 .onnx 文件".format(DEFAULT_GLOB))
        return 2
    if args.threads is not None:
        cv2.setNumThreads(args.threads)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    lines = ["DINOv2 分割网络（dino_seg）ONNX 的速度，{}".format(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))]
    lines += environment_lines(args.threads)
    lines.append("每个模型：一个窗量 {} 次，一张裁块量 {} 次；只用 CPU。随机权重的模型判出来的东西没有意义，只看用时、大小、能不能读、算得对不对".format(
        args.runs, args.crops))
    _say("\n".join(lines))
    all_ok = True
    for path in models:
        before = len(lines)
        try:
            ok = measure(path, args.runs, args.crops, lines)
        except KeyboardInterrupt:
            lines.append("  *** 量 {} 时被中断（Ctrl+C）：上面是已经量到的，后面的没有量 ***".format(path.name))
            _say("\n".join(lines[before:]))
            all_ok = False
            break
        except Exception as err:  # 量到一半出了没想到的错：写进报告，接着量下一个
            lines.append("  *** 量的时候出错 ***（{}）".format(_err(err)))
            ok = False
        all_ok = all_ok and ok
        _say("\n".join(lines[before:]))
    lines += ["", "结果：{}".format("都读得了，能比的都算对" if all_ok else "*** 有读不了、找不到或算不对的，见上面 ***")]
    _say(lines[-1])
    first = models[0].parent
    folders = [f for f in (first, Path.cwd(), HERE) if f.is_dir()]
    out = _write_report("\n".join(lines) + "\n", args.out, folders, "seg_speed_report_" + stamp)
    if out is None:
        _say("*** 报告哪里都写不了：把上面打印的内容抄下来 ***")
        return 1
    _say("报告：{}（请保存这份报告）".format(out))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
