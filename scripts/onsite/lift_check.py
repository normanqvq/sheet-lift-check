"""Command-line lift check: prints OK or NG for one pull.

    python lift_check.py --config station.json before.png after.png
    python lift_check.py --position --config station.json before.png after.png
    python lift_check.py --selftest [--config station.json]
    python lift_check.py --version

Standard output is exactly one line. The reason goes to standard error.

    OK   the film corner lifted                                              exit code 0
    NG   it did not, or the program is not sure                              exit code 1
    NG   no decision possible (unreadable picture, bad configuration,
         timeout, internal error)                                            exit code 2

*** A caller must require both "OK" on standard output and exit code 0. ***
*** Exit code 2 says nothing about the film: look at the reason first.  ***

With --position, OK is followed by one point on the lifted area, "OK 1234 987", in
whole-picture pixels (x right, y down). It is only available in the before/after mode.

The configuration is one UTF-8 JSON file per station and selects ONE of these modes:

    roi + direction    compare before and after inside a box (peelcheck.py). Optional:
                       limits, calib, model (logistic regression), band (straight-band mode)
    corner             measure the gap at the corner in the after picture (cornergap.py).
                       See corner_example.json (white backdrop) and corner_dark_example.json.
                       The before picture is only read when one opened edge, or a corner found
                       outside search_box, has to be confirmed.
    thin               thin transparent film (thinfilm.py). See thin_example.json and
                       thin_model_example.json. The before picture is never read.

    timeout_s          longer than this gives NG with exit code 2 (default 20)
    note               free text

Unknown names are refused with an error, they never fall back to a default silently.

Networks are referenced as {"file": "x.onnx", "sha256": "..."} relative to the
configuration file:

    corner.model        film.onnx, fills in gap widths. Missing or damaged: rules only.
    corner.paper_model  paper.onnx, second key for limits.paper_level. Can only refuse.
                        Missing or damaged: that route is refused, never rules only.
    thin.model          thin.onnx, second key. Can only refuse. Missing or damaged: refused.

Every call appends one row to lift_log_<year><month>.csv next to the configuration file.
A log that cannot be written never changes or delays the answer.

--selftest judges pictures that the program draws itself, prints the versions of Python,
numpy and OpenCV, and with --config also checks the networks named there.

From Python:

    from lift_check import check
    result, detail = check("before.png", "after.png", "station.json")   # "OK" or "NG"
"""

from __future__ import annotations

# *** 这里只导入标准库：numpy、OpenCV、peelcheck 在 check() 里面才导入。              ***
# *** 这样即使它们没装好，程序也能照样输出一行 NG，而不是只留下一段报错、什么都不输出。 ***
import csv
import json
import os
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

# *** 标准输出只能有 OK / NG 那一行。OpenCV 的提示信息（读模型时最多）在有的设置下会写到标准输出，***
# *** 所以在任何地方加载 OpenCV 之前（cornergap.py、peelcheck.py 也会加载它）先把它压到只剩报错。 ***
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

VERSION = "1.10.0"
CONFIG_KEYS = ("roi", "direction", "limits", "timeout_s", "note", "model", "calib", "band")
BAND_KEYS = ("angle_min", "angle_max", "min_len", "width_min", "width_max", "kind")
ROI_KEYS = ("x", "y", "w", "h", "corner_x", "corner_y")
ROI_EXTRA_KEYS = ("image_w", "image_h", "channels")  # pick_roi.py 另外写进 roi.json 的几项
# 按角判断的配置：最外层只能有这几个名字，corner 里面只能有 CORNER_KEYS。
CORNER_CONFIG_KEYS = ("corner", "timeout_s", "note")
CORNER_KEYS = ("image", "setup", "limits", "model", "paper_model")
MODEL_KEYS = ("file", "sha256")
# 薄膜那一套（thinfilm.py）的配置：最外层只能有这几个名字。thin 里面是 image（照片的宽、高）和 thinfilm.setup_from_dict 认的名字
# （只有 region），thin_limits 里面是 thinfilm.limits_from_dict 认的名字。
THIN_CONFIG_KEYS = ("thin", "thin_limits", "timeout_s", "note")
# 读模型、用模型补量这一步自己的时限（秒），比整次判断的时限短得多：模型文件所在的磁盘读不动、或者电脑算得太慢时，
# 到这个时限就不等了。白膜（按角判断的 corner.model）给出只用规则的结果；薄膜的第二把钥匙（thin.model）方向相反，
# 规则判的 success 改成 unsure（拿不准，NG）。实际还要再和配置里 timeout_s 的一半比，取小的。
MODEL_LIMIT_S = 5.0
SEARCH_PER_S = 30
MODEL_SELFTEST_FILE = "selftest_film.onnx"
MODEL_SELFTEST_TOL = 1e-3
MODEL_SELFTEST = (
    -13.2119, 4.3386, 7.8401, 6.5210, -10.8588,
    -3.2598, 8.2129, -53.1748, 5.6781, -5.2646,
    2.2760, 8.9586, -78.3639, 6.3781, -3.9269,
    -13.4882, 4.1812, 9.5354, 6.4946, -10.9169,
    6.4572, 9.5530, -97.5122, 6.0424, -1.3530,
    -5.6603, 7.1592, -35.6186, 6.5376, -7.8638,
)
DEFAULT_TIMEOUT_S = 20.0
# 配置的范围里没看到角、在整张照片上另找（setup.search_all）时最多等多少秒；还受 timeout_s 的四分之一限制。
WIDE_LIMIT_S = 5.0
PAPER_KEY_LIMIT_S = 3.0
PAPER_KEY_SHARE = 8
READ_TRIES = 3  # 图片读不出来时再试几次：视觉软件可能还没把文件写完
READ_WAIT_S = 0.1

# ======== 读图和读配置 ======== #


def _modules():
    import cv2
    import numpy as np

    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import peelcheck as pc

    if getattr(pc, "VERSION", None) != VERSION:
        # *** 两个文件只换了一个：有的功能会缺，报出来的错也看不懂，所以一开始就说清楚 ***
        raise RuntimeError(f"lift_check.py 是 {VERSION} 版，旁边的 peelcheck.py 是 {getattr(pc, 'VERSION', '旧')} 版："
                           "lift_check.py、peelcheck.py、cornergap.py 必须一起换成同一版")
    return cv2, np, pc


def _corner_module():
    """按角判断用的 cornergap.py。只有配置里写了 corner（和自检）时才加载：只用两张图判断的工位不需要它。"""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import cornergap as cg
    except ImportError as e:
        raise RuntimeError(f"配置里写了 corner，但 lift_check.py 旁边没有可用的 cornergap.py（{e}）："
                           "lift_check.py、peelcheck.py、cornergap.py 这三个文件必须一起换成同一版")
    if getattr(cg, "VERSION", None) != VERSION:
        raise RuntimeError(f"lift_check.py 是 {VERSION} 版，旁边的 cornergap.py 是 {getattr(cg, 'VERSION', '旧')} 版："
                           "lift_check.py、peelcheck.py、cornergap.py 这三个文件必须一起换成同一版")
    return cg


def _thin_module():
    """薄膜那一套用的 thinfilm.py。只有配置里写了 thin 时才加载：别的工位不需要它。"""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import thinfilm as tf
    except ImportError as e:
        raise RuntimeError(f"配置里写了 thin，但 lift_check.py 旁边没有可用的 thinfilm.py（{e}）："
                           "lift_check.py、peelcheck.py、thinfilm.py 必须放在同一个文件夹、换成同一版")
    if getattr(tf, "VERSION", None) != VERSION:
        raise RuntimeError(f"lift_check.py 是 {VERSION} 版，旁边的 thinfilm.py 是 {getattr(tf, 'VERSION', '旧')} 版："
                           "lift_check.py、peelcheck.py、thinfilm.py 必须一起换成同一版")
    return tf


def imread(path):
    cv2, np, _ = _modules()
    last = None
    for attempt in range(READ_TRIES):
        if attempt:
            time.sleep(READ_WAIT_S)
        try:
            # cv2.imread 读不了含中文的 Windows 路径，所以先按字节读出文件，再解码。
            raw = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
        except (OSError, cv2.error) as e:
            last, img = e, None
        if img is not None:
            break
    else:
        raise ValueError(f"读不了这张图（不存在、是空的、已损坏，或还没写完）：{path}" + (f"（{last}）" if last else ""))
    if img.dtype == np.uint16:
        img = (img / 256).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if img.ndim == 3 and img.shape[2] in (1, 2):
        img = img[:, :, 0]
    if img.dtype != np.uint8:
        raise ValueError(f"不支持的像素类型 {img.dtype}：{path}")
    return np.ascontiguousarray(img)


def _number(value, what: str) -> float:
    # JSON 里可以写出 NaN、Infinity、true、"12" 这些东西，它们都不是能用的数。
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{what} 应该是一个数，配置里写的是 {value!r}")
    return float(value)


def _no_repeats(pairs):
    # *** 同一个名字写了两次（比如新的 limits 贴在旧的上面没删）：JSON 只留后一个，人以为用的是前一个 ***
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"配置里 {k!r} 写了两次：删掉不要的那一个")
        out[k] = v
    return out


def _read_json(path) -> dict:
    try:
        cfg = json.loads(Path(path).read_bytes().decode("utf-8-sig"), object_pairs_hook=_no_repeats)
    except UnicodeDecodeError:
        raise ValueError("配置文件不是 UTF-8 编码：用记事本“另存为”，编码选 UTF-8 再存一次")
    if not isinstance(cfg, dict):
        raise ValueError("配置文件最外层应该是一个 {...}")
    return cfg


def _timeout(cfg: dict) -> float:
    timeout = _number(cfg.get("timeout_s", DEFAULT_TIMEOUT_S), "timeout_s")
    if not 0.5 <= timeout <= 110:
        raise ValueError(f"timeout_s 应在 0.5 到 110 秒之间，配置里写的是 {timeout}")
    return timeout


def load_thin_config(path):
    """读薄膜那一套的配置。配置里没有写 thin 时返回 None；写了就返回
    (thinfilm.ThinSetup, thinfilm.ThinLimits, timeout_s, (宽, 高), 模型)。

    “模型”是 None（thin 里没写 model）或者 (模型文件的路径, sha256 的小写十六进制)；这里只检查写法，不去读那个文件。
    第二把钥匙的门限 model_min 写在 thin_limits 里（thinfilm.ThinLimits.model_min），没写 model 就不能写它。
    任何写得不对的地方都抛异常，不猜、不用默认值顶替。
    """
    cfg = _read_json(path)
    if "thin" not in cfg:
        return None
    tf = _thin_module()
    unknown = sorted(set(cfg) - set(THIN_CONFIG_KEYS))
    if unknown:
        # *** 薄膜那一套只看吸后图里的一块，和白膜的两套（roi / direction / limits / model / band / calib，或者 corner）不能写在一起：***
        # *** 写在一起，人会以为几套都在起作用 ***
        raise ValueError(f"配置里写了 thin（薄膜那一套），就不能再写 {unknown}：这种判断方式最外层只能有 {list(THIN_CONFIG_KEYS)}")
    t = cfg["thin"]
    if not isinstance(t, dict):
        raise ValueError("配置里的 thin 应该是一个 {...}，里面写 image 和 region")
    t = dict(t)
    im = t.pop("image", None)
    if not isinstance(im, list) or len(im) != 2:
        # *** 照片尺寸必须写明：region 是按某一种尺寸定的，相机设置一变就落到别的地方了 ***
        raise ValueError("thin 里必须写 image：[宽, 高]，单位像素，例如 [2448, 2048]")
    size = (int(round(_number(im[0], "thin.image[0]"))), int(round(_number(im[1], "thin.image[1]"))))
    if size[0] < 1 or size[1] < 1:
        raise ValueError(f"thin.image 应该是两个正数，配置里写的是 {im!r}")
    # 第二把钥匙（小网络）：写了 model 就必须写对，写坏了是配置错误，不能悄悄退回到只用规则
    model = _model_entry(t.pop("model"), "thin", path) if "model" in t else None
    try:
        setup = tf.setup_from_dict(t)
        limits = tf.limits_from_dict(cfg.get("thin_limits", {}))
    except tf.ThinError as e:
        raise ValueError(f"thin 或 thin_limits 里写得不对：{e}")
    x0, x1, y0, y1 = setup.region
    if x1 > size[0] or y1 > size[1]:
        raise ValueError(f"thin.region {list(setup.region)} 超出了 {size[0]}x{size[1]} 的照片（thin.image）")
    if (x1 - x0) // tf.CELL < limits.min_cells or (y1 - y0) // tf.CELL < limits.min_cells:
        # *** 范围太小每一次都是“拿不准”，重吸多少次都一样：这是配置的问题，在这里就报出来 ***
        side = tf.CELL * limits.min_cells
        raise ValueError(f"thin.region 太小：宽和高都至少要 {side} 个像素（{limits.min_cells} 格 × {tf.CELL} 像素），配置里写的是 {list(setup.region)}")
    written = cfg.get("thin_limits", {})
    if model is None and isinstance(written, dict) and "model_min" in written:
        # *** 写了门限却没写模型：人会以为第二把钥匙开着 ***
        raise ValueError("thin_limits 里写了 model_min（小网络的门限），thin 里却没有写 model：要用小网络就把 model 写上，不用就把 model_min 删掉")
    return setup, limits, _timeout(cfg), size, model


def load_corner_config(path):
    """读按角判断的配置。"""
    cfg = _read_json(path)
    if "corner" not in cfg:
        return None
    cg = _corner_module()
    unknown = sorted(set(cfg) - set(CORNER_CONFIG_KEYS))
    if unknown:
        # *** 按角判断只用吸后图，没有框、方向、变化量的门限：和那一套写在一起，人会以为两种都在起作用 ***
        raise ValueError(f"配置里写了 corner，就不能再写 {unknown}：这种判断方式最外层只能有 {list(CORNER_CONFIG_KEYS)}")
    c = cfg["corner"]
    if not isinstance(c, dict):
        raise ValueError("配置里的 corner 应该是一个 {...}")
    odd = sorted(set(c) - set(CORNER_KEYS))
    if odd:
        raise ValueError(f"corner 里有不认识的名字 {odd}，可用的名字是 {list(CORNER_KEYS)}")
    im = c.get("image")
    if not isinstance(im, list) or len(im) != 2:
        # *** 照片尺寸必须写明：配置里的位置都是按某一种尺寸定的，相机设置一变就全错了 ***
        raise ValueError("corner 里必须写 image：[宽, 高]，单位像素，例如 [2448, 2048]")
    size = (int(round(_number(im[0], "corner.image[0]"))), int(round(_number(im[1], "corner.image[1]"))))
    if size[0] < 1 or size[1] < 1:
        raise ValueError(f"corner.image 应该是两个正数，配置里写的是 {im!r}")
    try:
        setup = cg.setup_from_dict(c.get("setup", {}))
        limits = cg.limits_from_dict(c.get("limits", {}))
    except cg.GapError as e:
        raise ValueError(f"corner 里写得不对：{e}")
    if limits.paper_level > 0 and setup.backdrop != "dark":
        # *** 垫白纸那条路只在深色背景的工位的判法里：写在别的工位上不起作用，人却以为开着 ***
        raise ValueError("corner.limits.paper_level（垫白纸时确认料层）只有 setup.backdrop 是 dark 的工位能写")
    w, h = size

    def outside_of(at):
        return [name for name, ok in (
            ("left_rows", at.left_rows[0] >= 0 and at.left_rows[1] <= h),
            ("left_cols", at.left_cols[0] >= 0 and at.left_cols[1] <= w),
            ("top_cols", at.top_cols[0] >= 0 and at.top_cols[1] <= w),
            ("top_rows", 10 <= at.top_rows[0] and at.top_rows[1] <= h - 11),
            ("corner_box", at.corner_box[1] <= w and at.corner_box[3] <= h)) if not ok]

    def dark_side_ok(at):
        # 深色背景的工位，左边缘也是按“两侧各取一小条的平均”来找的，窗口两侧要留出这一小条。
        return 10 <= at.left_cols[0] and at.left_cols[1] <= w - 11

    outside = outside_of(setup)
    if outside:
        raise ValueError(f"corner.setup 里的范围超出了 {w}x{h} 的照片（top_rows 还要离上下边各留 10 个像素以上）：{'、'.join(outside)}")
    if setup.length > max(w, h):
        # 沿边量的长度比照片还长没有意义；写得极大时每一次都只会算到超时。
        raise ValueError(f"corner.setup.length 是从角开始沿边量多长（像素），不能比照片的长边 {max(w, h)} 大，配置里写的是 {setup.length}")
    if setup.backdrop == "dark" and not dark_side_ok(setup):
        raise ValueError(f"corner.setup 里 backdrop 是 dark 时，left_cols 要离照片左右两边各留 10 个像素以上（照片宽 {w}）")
    if setup.search_box is not None:
        timeout = _timeout(cfg)
        # *** search_box 写了：找边的窗口会跟着平移，挪到头时也不能出照片。在这里就查，不等到判图的时候 ***
        # 先看范围本身在不在照片里，再去列位置：多打了几个零的时候，位置能有几千万个。
        if setup.search_box[1] > w or setup.search_box[3] > h:
            raise ValueError(f"corner.setup.search_box 超出了 {w}x{h} 的照片，配置里写的是 {list(setup.search_box)}")
        moves = cg.placements(setup)
        for dx, dy in ((min(m[0] for m in moves), 0), (max(m[0] for m in moves), 0),
                       (0, min(m[1] for m in moves)), (0, max(m[1] for m in moves))):
            at = cg.shifted(setup, dx, dy)
            bad = outside_of(at) + ([] if dark_side_ok(at) else ["left_cols（要离照片左右两边各留 10 个像素以上）"])
            if bad:
                raise ValueError(f"corner.setup.search_box 太大：找边的窗口跟着平移 ({dx}, {dy}) 个像素之后超出了 {w}x{h} 的照片"
                                 f"（{'、'.join(bad)}）。把 search_box 改小，或者把超出的那个窗口改短")
        most = int(timeout * SEARCH_PER_S)
        if len(moves) > most:
            raise ValueError(f"corner.setup.search_box 太大：要试 {len(moves)} 个位置，timeout_s 是 {timeout:g} 秒时最多 {most} 个"
                             f"（每个位置都要判一次，按每秒 {SEARCH_PER_S} 个算）。把 search_box 改小，或者把 timeout_s 改大")
    model = _model_entry(c["model"], "corner", path) if "model" in c else None
    key = _model_entry(c["paper_model"], "corner", path, "paper_model") if "paper_model" in c else None
    written = c.get("limits", {})
    if key is None and isinstance(written, dict) and "paper_model_min" in written:
        # *** 写了门限却没写钥匙：人会以为钥匙开着 ***
        raise ValueError("corner.limits 里写了 paper_model_min（白纸的小网络的门限），corner 里却没有写 paper_model："
                         "要用这把钥匙就把 paper_model 写上，不用就把 paper_model_min 删掉")
    if key is not None and limits.paper_level <= 0:
        # *** 钥匙只看垫白纸那条路放行的 OK：paper_level 没开就永远问不到它，人却以为它在挡 ***
        raise ValueError("corner 里写了 paper_model（垫白纸那条路的第二把钥匙），但 limits.paper_level 没有写或者是 0（垫白纸那条路没有开）："
                         "钥匙永远用不上。要用就把 paper_level 写上，不用就把 paper_model 删掉")
    if key is not None and model is not None and (model[1] == key[1] or Path(model[0]).resolve() == Path(key[0]).resolve()):
        # *** film.onnx 的类别和白纸的小网络不一样，拿它当钥匙读数没有意义：同一个文件、或者 sha256 一样（拷了一份改了名字）都不行 ***
        raise ValueError("corner 里的 paper_model 和 model 是同一个模型（同一个文件，或者 sha256 一样）：白纸的钥匙必须是白纸的小网络 "
                         "paper.onnx，不能写 film.onnx（corner.model 用的模型）")
    return setup, limits, size, _timeout(cfg), model, key


def _model_entry(m, where: str, path, name: str = "model"):
    """配置里的 model（corner 里的，或者 thin 里的）或 corner 里的 paper_model：返回 (模型文件的路径, sha256 的小写十六进制)。
    只检查写法，不去读那个文件。

    where 是它写在哪一项里（"corner" 或 "thin"），name 是它的名字（"model" 或 "paper_model"），只用在报错的话里。
    """
    if not isinstance(m, dict) or sorted(m) != sorted(MODEL_KEYS):
        raise ValueError(f'{where} 里的 {name} 应该是 {{"file": 模型文件名, "sha256": 校验值}}，只能有 {list(MODEL_KEYS)} 这两项')
    if not isinstance(m["file"], str) or not m["file"].strip():
        raise ValueError(f"{where}.{name}.file 应该是模型文件的名字")
    digest = m["sha256"].strip().lower() if isinstance(m["sha256"], str) else ""
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{where}.{name}.sha256 应该是 64 位十六进制数（导出模型时打印出来的那一串）")
    # 文件名相对于配置文件所在的文件夹；写了完整路径就按完整路径。
    return Path(path).resolve().parent / m["file"].strip(), digest


def load_config(path):
    """读配置，返回 (roi, direction, limits, timeout_s, 标框时的照片尺寸或 None, 分类器或 None, 直带参数或 None)。

    分类器是 (peelcheck.LogReg, 分数门限)；直带参数是 peelcheck.Band。

    任何写得不对的地方都抛异常，不猜、不用默认值顶替。
    """
    _, _, pc = _modules()
    cfg = _read_json(path)
    if "corner" in cfg:
        raise ValueError("这是按角判断的配置（写了 corner）：它没有框和方向，要用 load_corner_config() 读；run_folder.py 不支持这种配置")
    unknown = sorted(set(cfg) - set(CONFIG_KEYS))
    if unknown:
        # *** 拼错的名字不能悄悄忽略：direction 拼错就会按 any 运行，吸嘴本身会被当成起膜 ***
        raise ValueError(f"配置里有不认识的名字 {unknown}，可用的名字是 {list(CONFIG_KEYS)}")
    r = cfg.get("roi")
    if not isinstance(r, dict) or any(k not in r for k in ROI_KEYS):
        raise ValueError(f"配置里的 roi 应该是一个 {{...}}，包含 {list(ROI_KEYS)}")
    odd = sorted(set(r) - set(ROI_KEYS) - set(ROI_EXTRA_KEYS))
    if odd:
        # *** 比如把 model 或 limits 错贴进了 roi 的大括号里：不报错的话它就被悄悄忽略了 ***
        raise ValueError(f"roi 里有不认识的名字 {odd}：limits、model 这些要和 roi 并列，不能放在 roi 的大括号里面")
    roi = pc.Roi(*(int(round(_number(r[k], f"roi.{k}"))) for k in ("x", "y", "w", "h")),
                 _number(r["corner_x"], "roi.corner_x"), _number(r["corner_y"], "roi.corner_y"))
    if "direction" not in cfg:
        # *** direction 必须写明：不写就按 any 算的话，吸嘴进入画面本身就会被当成起膜 ***
        raise ValueError(f"配置里必须写 direction，取 {pc.DIRECTIONS} 之一")
    direction = cfg["direction"]
    if direction not in pc.DIRECTIONS:
        raise ValueError(f"direction 只能是 {pc.DIRECTIONS} 之一，配置里写的是 {direction!r}")
    over = cfg.get("limits", {})
    if not isinstance(over, dict):
        raise ValueError("配置里的 limits 应该是一个 {...}")
    known = pc.Limits().to_dict()
    bad = sorted(set(over) - set(known))
    if bad:
        # *** 写错名字的门限不能悄悄忽略：那样程序会用默认值运行，而人以为改过了 ***
        raise ValueError(f"配置里有不认识的门限 {bad}，可用的名字是 {sorted(known)}")
    values = {**known, **{k: _number(v, f"limits.{k}") for k, v in over.items()}}
    if direction == "brighter" and "max_glare_frac" not in over:
        # 只算变亮时，新出现的过曝亮点正是被提起的膜的反光，属于信号，不能当“反光太多”拒绝。
        values["max_glare_frac"] = 1.0
    limits = pc.validate_limits(pc.Limits(**values))
    band = None
    if "band" in cfg:
        bd = cfg["band"]
        if not isinstance(bd, dict):
            raise ValueError("配置里的 band 应该是一个 {...}")
        odd = sorted(set(bd) - set(BAND_KEYS))
        if odd:
            raise ValueError(f"band 里有不认识的名字 {odd}，可用的名字是 {list(BAND_KEYS)}")
        vals = {k: (v if k == "kind" else _number(v, f"band.{k}")) for k, v in bd.items()}
        band = pc.validate_band(pc.Band(**vals), roi)
        # 检查过是整数值之后再转成 int（配置里写 220.0 也可以）
        band = pc.Band(**{**pc.band_to_dict(band), "angle_min": band.angle_min, "angle_max": band.angle_max})
        if limits.ok_band_score <= 0:
            # *** 写了 band 却没有门限：不能悄悄退回到按变化面积判断，那样脱落的膜会被判成起来了 ***
            raise ValueError("配置里写了 band，limits 里就必须写大于 0 的 ok_band_score（run_folder.py 的报告里给出）")
        if "model" in cfg:
            raise ValueError("配置里 band 和 model 不能同时写：分类器用的特征里没有直带")
    elif limits.ok_band_score > 0:
        raise ValueError("limits 里写了 ok_band_score，配置里就必须写 band（直带的角度、长度、宽度范围）")
    timeout = _timeout(cfg)
    # pick_roi.py 会把标框时那张照片的尺寸写进 roi；有的话就用来核对。
    size = None
    if "image_w" in r or "image_h" in r:
        size = (int(round(_number(r.get("image_w"), "roi.image_w"))), int(round(_number(r.get("image_h"), "roi.image_h"))))
    if "calib" in cfg:
        c = cfg["calib"]
        want = ["band", "direction", "roi"] if band is not None else ["direction", "roi"]
        if not isinstance(c, dict) or sorted(c) != want:
            raise ValueError(f"配置里的 calib 应该是一个 {{...}}，正好包含 {want}（写了 band 时 calib 里也要有定门限时的 band）")
        if band is not None and c["band"] != pc.band_to_dict(band):
            # *** 直带的门限是在某一组角度、长度、宽度范围下定的：改了其中一样，分数就不是同一个量 ***
            raise ValueError(f"门限是在 band = {c['band']!r} 下定的，配置里现在是 {pc.band_to_dict(band)}：要重新跑 run_folder.py 定门限")
        if c["direction"] != direction or c["roi"] != pc.roi_key(roi):
            # *** 门限是在某一个方向、某一个框下定的：换了其中一样，旧门限量的就不是同一个东西 ***
            raise ValueError(f"门限是在 direction = {c['direction']!r}、框和参考点 {c['roi']!r} 下定的，"
                             f"配置里现在是 {direction!r}、{pc.roi_key(roi)}：要重新跑 run_folder.py 定门限")
    # *** 写了 model 就必须是完整可用的：写坏了不能悄悄退回到只用规则 ***
    model = pc.logreg_from_dict(cfg["model"], direction, roi) if "model" in cfg else None
    return roi, direction, limits, timeout, size, model, band


# ======== 判断 ======== #

LOG_FIELDS = ["time", "version", "config", "before", "after", "result", "decision", "reason", "elapsed_ms", "direction",
              "changed_frac", "mean_delta", "compactness", "corner_dist", "glare_frac", "blind_frac", "hidden_frac",
              "gain", "gain_known", "blob_area_px", "blob_x", "blob_y", "blob_w", "blob_h",
              "pos_x", "pos_y", "model_p",
              "band_score", "band_before",
              "corner_x", "corner_y", "gap_left", "gap_top",
              "model_used",
              "paper_p"]


def _blank(before_path, after_path, config_path) -> dict:
    d = dict.fromkeys(LOG_FIELDS, "")
    d.update(time=datetime.now().isoformat(timespec="milliseconds"), version=VERSION, config=Path(str(config_path)).name,
             before=Path(str(before_path)).name, after=Path(str(after_path)).name, result="NG", decision="error")
    return d


def _film_model(cg, spec):
    """按配置读小模型。返回 (模型, "")；读不了时返回 (None, 原因)。*** 不抛异常：模型坏了只是少一样帮手，不该让整条线停下来 ***"""
    path, digest = spec
    # 原因里写完整的路径（人要知道程序去哪里找的）；路径里万一有换行之类的字符，换成 ?，免得一条原因断成几行。
    shown = "".join(ch if ch.isprintable() else "?" for ch in str(path))
    try:
        data = Path(path).read_bytes()
    except Exception as e:  # 不存在、是个文件夹、没有权限、名字不合法、太大读不进内存，都在这里
        return None, f"模型文件 {shown} 读不了（{type(e).__name__}）"
    try:
        import hashlib

        found = hashlib.sha256(data).hexdigest()
        if found != digest:
            # *** 文件被换过（旧版本的、别的工位的），或者配置是给别的模型写的：不能悄悄用一个没核对过的模型 ***
            return None, f"模型文件 {shown} 的 sha256 是 {found[:12]}…，和配置里写的 {digest[:12]}… 不一样"
        return cg.FilmModel(data), ""
    except Exception as e:
        return None, f"模型文件 {shown} 不能用（{e}）"


def _search_elsewhere(cg, after, setup, limits, rules, found, limit_s: float):
    """配置的 search_box 里没有看到角时，在整张照片上另找（`cornergap.places_elsewhere`），在找到的地方照样判。

    返回 (判定, 各个位置的结果, 判的是哪些位置或 None, 要加在原因后面的话)。没找到像角的地方、出错、
    或者 limit_s 秒内没有算完：原样返回范围里的结果 `rules` / `found`（NG，拿不准），原因后面说明。
    *** 在另一个线程里做、只等 limit_s 秒：另找不能把整次判断拖成超时（退出码 2）***
    """
    box = {}

    def work():
        try:
            places = cg.places_elsewhere(after, setup, limits)
            if not places:
                box["out"] = (rules, found, None, "；在整张照片上另找，也没有找到料片的角")
                return
            v, got = cg.judge_places(after, setup, limits, places=places)
            box["out"] = (v, got, places, f"（角不在 search_box 的范围里，是在整张照片上另找到的，判了 {len(places)} 个位置）")
        except Exception as e:
            box["out"] = (rules, found, None, f"；在整张照片上另找的时候出错（{type(e).__name__}）")

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(limit_s)
    if "out" not in box:
        return rules, found, None, f"；在整张照片上另找，{limit_s:g} 秒内没有算完"
    return box["out"]


def _judge_with_model(cg, after, setup, limits, spec, rules, found, limit_s: float, places=None):
    """规则没有判成 success 时才走到这里：读模型，带着模型再判一次。返回 (判定, 模型没用上的原因或 "")。

    `found` 是规则那一遍里每个位置各自的结果（`cornergap.judge_places` 给的）：带着模型只重判规则判过、但不是 success 的位置，
    不把 search_box 里的几百个位置从头再找一遍。

    *** 在另一个线程里做，只等 limit_s 秒：模型文件所在的磁盘读不动、或者算得太慢，都不能把整次判断拖成“出错”。***
    到时限还没算完就用规则的结果 `rules`。
    """
    box = {}

    def work():
        model, note = _film_model(cg, spec)
        if model is None:
            box["out"] = (rules, note)
            return
        try:
            v = cg.judge_places(after, setup, limits, model=model, before=found, places=places)[0]
            box["out"] = (v, v.model_note)
        except Exception as e:
            box["out"] = (rules, f"带着模型判的时候出错（{type(e).__name__}）")

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(limit_s)
    if "out" not in box:
        return rules, f"模型在 {limit_s:g} 秒内没有算完（模型文件所在的磁盘读不动，或者这台电脑算得太慢）"
    return box["out"]


def _thin_second_key(tf, after, setup, limits, spec, rules, limit_s: float):
    """薄膜的第二把钥匙：规则判了 success 以后读小网络、算范围里的读数（`thinfilm.with_model`）。返回最后的判定。

    *** 方向和白膜的模型（`_judge_with_model`）相反：这里模型是用来拦 OK 的。模型文件不在、sha256 不对、读不了、
    算不出来、出了任何错、limit_s 秒内没有算完，一律把 success 改成 unsure（`thinfilm.model_unusable`），不退回成只用规则的 OK。***
    在另一个线程里做，只等 limit_s 秒：模型文件所在的磁盘读不动，也不能把整次判断拖成“出错”。
    """
    box = {}

    def work():
        try:
            model = tf.load_model(*spec)
            box["out"] = tf.with_model(rules, after, setup, limits, model)
        except Exception as e:
            box["out"] = tf.model_unusable(rules, str(e) if isinstance(e, tf.ThinError) else f"{type(e).__name__}: {e}")

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(limit_s)
    if "out" not in box:
        return tf.model_unusable(rules, f"模型在 {limit_s:g} 秒内没有算完（模型文件所在的磁盘读不动，或者这台电脑算得太慢）")
    return box["out"]


def _paper_second_key(cg, after, setup, limits, spec, v, limit_s: float):
    box = {}

    def work():
        try:
            model = cg.load_paper_model(*spec)
            box["out"] = cg.paper_key(after, v, setup, limits, model)
        except Exception as e:
            box["out"] = cg.paper_unusable(v, str(e) if isinstance(e, cg.GapError) else f"{type(e).__name__}: {e}")
        except BaseException as e:  # SystemExit 之类：线程停下了，没有结果；记下是什么，下面照样改成 unsure
            box["died"] = type(e).__name__

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(limit_s)
    if "out" not in box:
        if worker.is_alive():
            return cg.paper_unusable(v, f"在 {limit_s:g} 秒内没有算完（模型文件所在的磁盘读不动，或者这台电脑算得太慢）")
        # *** 线程已经停了却没有结果：是出错停下的，不是慢，原因里不能写成没有算完 ***
        return cg.paper_unusable(v, f"算钥匙的时候出错停下了（{box.get('died', '不知道是什么错')}），没有给出结果")
    return box["out"]


def _read_before(before_path, after_path, after):
    """吸前图（确认用）。不存在、读不了、尺寸和吸后图不一样、给的就是吸后图那个文件：返回 None，不抛错。"""
    try:
        # 文件不在就不去读：`imread` 读不到会等一会儿再试，那是给“图还没写完”准备的
        if os.path.isfile(str(before_path)) and not os.path.samefile(str(before_path), str(after_path)):
            first = imread(before_path)
            if first.shape[:2] == after.shape[:2]:
                return first
    except Exception:
        pass
    return None


def _no_before(before_path, after_path) -> bool:
    """调用方是不是没有给吸前图：那个路径上没有文件，或者给的就是吸后图那个文件。

    *** 路径上有文件、只是读不了（坏了、正在被写）或者尺寸不对，不算“没有给”：调用方是想给的，出了问题不猜 ***
    查的时候出什么错都算“给了”。
    """
    try:
        return not os.path.isfile(str(before_path)) or os.path.samefile(str(before_path), str(after_path))
    except Exception:
        return False


def _confirm_elsewhere(cg, before_path, after_path, after, v, setup, limits):
    """在整张照片上另找到的 success 要拿吸前图确认才算数：吸前图里同一个地方是一片膜贴着的料片的角。

    整张照片里别处不动的东西（带细纹的方块、垫在料片下面的板、第二片料）有的本来就会被判成“起来了”；
    料片的角在 search_box 里时轮不到它们，另找时就轮到了。它们吸前吸后是同一个样子，吸前图里不是“膜贴着的角”。
    *** 没法确认（吸前图不存在、读不了、尺寸不一样、就是吸后图那个文件），或者吸前图里那里不是膜贴着的角：不给 OK，NG（拿不准）***
    """
    first = _read_before(before_path, after_path, after)
    try:
        if first is not None and cg.attached_before(first, setup, limits, v.corner):
            return v
    except Exception:
        pass
    why = ("吸前图不存在、读不了、尺寸不一样，或者给的就是吸后图" if first is None else "吸前图里那个地方不是膜贴着的料片的角（可能是画面里别的东西）")
    return cg.Verdict("unsure", "在整张照片上另找到的角像是起来了，这种要在吸前图的同一个地方看到膜贴着的料片才给 OK；" + why,
                      v.corner, v.left_len, v.top_len, v.left, v.top, model_used=v.model_used, model_note=v.model_note)


def _confirm_one_edge(cg, before_path, after_path, after, v, setup, limits):
    """“只拉开一条边”判出来的 success 要和吸前图对过才算数。"""
    if limits.one_alone and _no_before(before_path, after_path):
        return replace(v, reason=v.reason + "（没有吸前图，没有和吸前图对过）")
    first, same = _read_before(before_path, after_path, after), None
    try:
        same = None if first is None else cg.same_as_before(first, after, v, limits)
    except Exception:
        same = None
    if same is None:
        return cg.Verdict("unsure", "只有一条边露出了料层，这种要和吸前图对过才给 OK；吸前图不存在、读不了、尺寸不一样，或者给的就是吸后图",
                          v.corner, v.left_len, v.top_len, v.left, v.top, model_used=v.model_used, model_note=v.model_note)
    if same:
        return cg.recheck_with_before(first, after, v, limits)
    # 不一样还不够：吸前图里同一个地方要是膜贴着的料片的角。算这一步出了错也当作不是。
    try:
        attached = bool(cg.attached_before(first, setup, limits, v.corner))
    except Exception:
        attached = False
    if attached:
        return v
    return cg.Verdict("unsure", "只有一条边露出了料层，这种要在吸前图的同一个地方看到膜贴着的料片才给 OK；"
                      "吸前图里那个地方不是膜贴着的料片的角（给的可能不是这片料吸之前的照片）",
                      v.corner, v.left_len, v.top_len, v.left, v.top, model_used=v.model_used, model_note=v.model_note)


def _check_corner(before_path, after_path, corner, detail: dict) -> None:
    """按角判断：读吸后图，量料片的边和膜的边之间的间隔。"""
    cg = _corner_module()
    setup, limits, size, timeout, model_spec, key_spec = corner
    # direction 这一列在这种方式下没有意义，借它记下“这一行是按角判断的”。
    detail["direction"] = "corner"
    after = imread(after_path)
    if (after.shape[1], after.shape[0]) != size:
        # *** 照片尺寸和配置里写的不一样：配置里的位置就都落在了别的地方，量出来的数没有意义 ***
        raise ValueError(f"吸后图是 {after.shape[1]}x{after.shape[0]}，而配置是按 {size[0]}x{size[1]} 的照片定的："
                         "相机设置变了，或者用错了别的工位的配置")
    # *** 先只用规则判。规则已经判成 success 的图用不着模型，也就不去读模型文件：模型出什么问题都不该拖累它 ***
    (v, found), note, places, wide = cg.judge_places(after, setup, limits), "", None, ""
    if setup.search_all and max(stage for _, stage in found) < 3:
        # search_box 的范围里没有一个位置看到角：在整张照片上另找一遍
        v, found, places, wide = _search_elsewhere(cg, after, setup, limits, v, found, min(WIDE_LIMIT_S, timeout / 4))
    if model_spec is not None and v.result != "success":
        v, note = _judge_with_model(cg, after, setup, limits, model_spec, v, found, min(MODEL_LIMIT_S, timeout / 2), places)
    if places is not None and v.result == "success":
        v = _confirm_elsewhere(cg, before_path, after_path, after, v, setup, limits)
    if v.result == "success" and getattr(v, "one_edge", False):
        v = _confirm_one_edge(cg, before_path, after_path, after, v, setup, limits)
    if key_spec is not None and v.result == "success" and v.paper > 0:
        v = _paper_second_key(cg, after, setup, limits, key_spec, v, min(PAPER_KEY_LIMIT_S, timeout / PAPER_KEY_SHARE))
        if v.paper_p is not None:
            detail["paper_p"] = round(v.paper_p, 4)
    # 模型在有的位置上出了问题、在别的位置上认出了料层（写了 search_box 时会有）：结果是模型给的，不能说“只用了规则”。
    reason = v.reason + wide + ((f"；有的位置上{note}" if v.model_used else f"；{note}，这一次只用了规则") if note else "")
    detail.update(decision=v.result, reason=reason, gap_left=round(v.left_len, 1), gap_top=round(v.top_len, 1),
                  model_used=int(bool(v.model_used)))
    if v.corner is not None:
        detail.update(corner_x=round(v.corner[0], 1), corner_y=round(v.corner[1], 1))
    # *** 只有明确的 success 才是 OK；fail 和 unsure 都是 NG ***
    detail["result"] = "OK" if v.result == "success" else "NG"


def _check_thin(after_path, thin, detail: dict) -> None:
    """薄膜那一套：只读吸后图，看配置的范围里有没有反光的褶、有没有露出的料层（thinfilm.py）。结果直接写进 detail。

    *** 吸前图完全不读（连打开都不打开）。***
    读不了吸后图、吸后图的尺寸和配置里的 thin.image 不一样：和别的方式一样是出错（退出码 2），这两样重吸多少次都不会变。
    判的时候出了错：拿不准（unsure，NG 退出码 1），原因里写明；不会因此变成 OK。
    """
    tf = _thin_module()
    setup, limits, timeout, size, model_spec = thin
    # direction 这一列在这种方式下没有意义，借它记下“这一行是薄膜那一套判的”。
    detail["direction"] = "thin"
    after = imread(after_path)
    if (after.shape[1], after.shape[0]) != size:
        # *** 照片尺寸和配置里写的不一样：region 就落在了别的地方，每一次都一样，不能当“拿不准”一直重吸 ***
        raise ValueError(f"吸后图是 {after.shape[1]}x{after.shape[0]}，而配置是按 {size[0]}x{size[1]} 的照片定的（thin.image）："
                         "相机设置变了，或者用错了别的工位的配置")
    if model_spec is not None:
        # 写了第二把钥匙：model_used 先记 0（没有算），算出了读数才改成 1，读数记在 model_p
        detail["model_used"] = 0
    try:
        v = tf.judge_thin(after, setup, limits)
    except Exception as e:
        # *** 判的时候出什么错都不能变成 OK ***
        detail.update(decision="unsure", reason=f"薄膜：判的时候出错了（{type(e).__name__}: {e}），按拿不准处理", result="NG")
        return
    if model_spec is not None and v.result == "success":
        # *** 只有规则判了 success 才读模型：规则不是 success 时模型出什么问题都和这一次无关 ***
        v = _thin_second_key(tf, after, setup, limits, model_spec, v, min(MODEL_LIMIT_S, timeout / 2))
        if v.model_used:
            detail.update(model_used=1, model_p=round(v.model_share, 4))
    reason = f"薄膜：{v.reason}（把握 {v.confidence:.2f}）"
    detail.update(decision=v.result, reason=reason)
    if v.box is not None:
        # 反光的褶和露着的料层那些小格合起来的外接矩形（整图坐标，像素）和它们的面积（像素²）
        bx0, bx1, by0, by1 = v.box
        detail.update(blob_area_px=v.area_px, blob_x=bx0, blob_y=by0, blob_w=bx1 - bx0, blob_h=by1 - by0)
    # *** 只有明确的 success 才是 OK；fail 和 unsure 都是 NG ***
    detail["result"] = "OK" if v.result == "success" else "NG"


def check(before_path, after_path, config_path) -> tuple[str, dict]:
    """返回 ("OK" 或 "NG", 详情)。出任何错都返回 NG，详情里 decision 为 "error"，原因写在 reason 里。

    详情的键总是 LOG_FIELDS 那一套；没算出来的项是空字符串。
    """
    t0 = time.perf_counter()
    detail = _blank(before_path, after_path, config_path)
    try:
        _, _, pc = _modules()
        thin = load_thin_config(config_path)
        if thin is not None:
            _check_thin(after_path, thin, detail)
            detail["elapsed_ms"] = int(round((time.perf_counter() - t0) * 1000))
            return detail["result"], detail
        corner = load_corner_config(config_path)
        if corner is not None:
            _check_corner(before_path, after_path, corner, detail)
            detail["elapsed_ms"] = int(round((time.perf_counter() - t0) * 1000))
            return detail["result"], detail
        roi, direction, limits, _, size, model, band = load_config(config_path)
        detail["direction"] = direction
        if os.path.abspath(str(before_path)) == os.path.abspath(str(after_path)):
            raise ValueError("吸前图和吸后图是同一个文件")
        before, after = imread(before_path), imread(after_path)
        for name, img in (("吸前图", before), ("吸后图", after)):
            if size is not None and (img.shape[1], img.shape[0]) != size:
                # *** 照片尺寸和标框时不一样：框就落在了别的地方，量出来的数没有意义 ***
                raise ValueError(f"{name}是 {img.shape[1]}x{img.shape[0]}，而框是在 {size[0]}x{size[1]} 的照片上标的："
                                 "相机设置变了，或者用错了别的工位的配置")
        f = pc.features(before, after, roi, direction=direction, band=band)
        decision, reason = pc.decide(f, limits)
        detail.update(decision=decision, reason=reason, changed_frac=round(f.changed_frac, 4),
                      mean_delta=round(f.mean_delta, 1), compactness=round(f.compactness, 3),
                      corner_dist=round(f.corner_dist, 3), glare_frac=round(f.glare_frac, 4),
                      blind_frac=round(f.blind_frac, 4), hidden_frac=round(f.hidden_frac, 4), gain=round(f.gain, 3),
                      gain_known=int(f.gain_known), blob_area_px=f.blob_area_px, blob_x=f.blob_x, blob_y=f.blob_y,
                      blob_w=f.blob_w, blob_h=f.blob_h)
        if band is not None:
            detail.update(band_score=round(f.band_score, 3), band_before=round(f.band_before, 3))
            if decision == "success":
                # 按直带判断时，位置是带的中线在框内那一段的中点，整图坐标，单位像素。
                detail.update(pos_x=round(f.band_cx, 1), pos_y=round(f.band_cy, 1))
        elif f.blob_area_px > 0:
            # 最大的变化区域里离它的边缘最远的一点，整图坐标，单位像素。
            # *** 不用这一块的中心：弯的一块，中心可能落在它外面（比如吸嘴上） ***
            detail.update(pos_x=round(f.blob_ix, 1), pos_y=round(f.blob_iy, 1))
        if model is not None:
            p = float(model[0].prob([f])[0])
            detail["model_p"] = round(p, 4)
            # *** 分类器只能把 success 改成 unsure，不能反过来：规则没通过的，分数再高也不是 OK ***
            # 写成 not (p >= 门限)：分数算成了 NaN 时也按没通过处理。
            if decision == "success" and not (p >= model[1]):
                decision = "unsure"
                reason = f"规则判为起来了，但分类器的分数 {p:.3f} 低于门限 {model[1]:.3f}"
                detail.update(decision=decision, reason=reason)
        # *** 只有明确的 success 才是 OK；fail 和 unsure 都是 NG ***
        detail["result"] = "OK" if decision == "success" else "NG"
    except Exception as e:  # 读图、配置、计算中的任何错误都不能变成 OK，也不能让调用方收不到结果
        detail["result"] = "NG"
        detail["decision"] = "error"
        try:
            detail["reason"] = f"{type(e).__name__}: {e}"
        except Exception:
            detail["reason"] = type(e).__name__
    detail["elapsed_ms"] = int(round((time.perf_counter() - t0) * 1000))
    return detail["result"], detail


def _header_bytes() -> bytes:
    import io

    buf = io.StringIO()
    csv.DictWriter(buf, fieldnames=LOG_FIELDS, lineterminator="\r\n").writeheader()
    return buf.getvalue().encode("utf-8-sig")  # 带 BOM：Excel 和记事本才不会把中文显示成乱码


def _ensure_header(log: Path) -> None:
    """记录文件不存在时把它建出来并写好表头。

    *** 文件必须“一出现就已经带着表头”：如果先建空文件再写表头，另一个进程会在这中间
        追加自己的一行，随后被表头盖掉，那一行就丢了。所以先写到临时文件，再用硬链接
        一步放到位；已经有人放好了就什么都不做。 ***
    """
    if log.exists():
        return
    head = _header_bytes()
    tmp = log.with_name(f"{log.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(head)
        try:
            os.link(str(tmp), str(log))
        except FileExistsError:
            pass
        except OSError:
            # 这个磁盘不支持硬链接：退一步，用“只追加”的方式独占创建并一次写入表头。
            # 这样也不会盖掉别人的行，只是极少数情况下表头可能不在第一行。
            try:
                fd = os.open(str(log), os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND)
            except FileExistsError:
                return
            try:
                os.write(fd, head)
            finally:
                os.close(fd)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _write_all(fh, data: bytes) -> None:
    # 不带缓冲的文件一次 write 不保证写完，写到完为止。
    view = memoryview(data)
    while len(view):
        view = view[fh.write(view):]


def _locked_append(log: Path, data: bytes) -> bool:
    """在文件末尾追加一整行，追加期间独占这个文件。表头不是这一版的那一套列时不写，返回 False。

    *** 旧版本建的文件列数少：往里追加的话，多出来的几列没有列名，按列名读记录的程序会读错或读不了 ***
    表头在拿到锁之后才读：别的进程正锁着第一个字节时，不加锁去读会失败。

    *** 两个工位的程序可能在同一瞬间往同一个文件写：不加锁的话，Windows 上“移到末尾”
        和“写入”是两步，两边会写到同一个位置，其中一行被盖掉。 ***
    锁的是文件的第一个字节（只是用它当记号），拿不到锁会等，等太久就抛异常。
    """
    head = _header_bytes()
    if not log.is_file():
        raise OSError("记录文件的位置上不是一个普通文件")
    # *** buffering=0：带缓冲时，读表头会把系统的文件位置往后带，之后解锁的就不是加锁的那个字节 ***
    with open(log, "r+b", buffering=0) as fh:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)  # 最多等 10 秒左右，等不到抛 OSError
            try:
                if fh.read(len(head)) != head:
                    return False
                fh.seek(0, os.SEEK_END)
                _write_all(fh, data)
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                if fh.read(len(head)) != head:
                    return False
                fh.seek(0, os.SEEK_END)
                _write_all(fh, data)
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return True


def write_log(config_path, detail: dict) -> bool:
    """在配置文件所在的文件夹里追加一行，按月份分文件。写不了返回 False，绝不抛异常。"""
    try:
        folder = Path(config_path).resolve().parent
        month = datetime.now().strftime("%Y%m")
    except Exception:
        return False
    import io

    buf = io.StringIO()
    csv.DictWriter(buf, fieldnames=LOG_FIELDS, extrasaction="ignore", lineterminator="\r\n").writerow(detail)
    line = buf.getvalue().encode("utf-8")
    for gen in ("", "_v2", "_v3", "_v4", "_v5", "_v6"):
        for tail in ("", "_b"):
            log = folder / f"lift_log_{month}{gen}{tail}.csv"
            try:
                _ensure_header(log)
                if not _locked_append(log, line):
                    break  # 这一套文件是旧版本的：连它的 _b 也不用，直接换到下一套
                return True
            except Exception:
                continue
    return False


# ======== 自检 ======== #


def station_model_check(config_path) -> bool:
    """`--selftest --config 配置文件`：核对这个工位的配置里写的模型——文件在不在、sha256 对不对、这台电脑读不读得了、算不算得出来。"""
    try:
        corner = load_corner_config(config_path)
        if corner is None or (corner[4] is None and corner[5] is None):
            _say("自检（工位的模型）：这个配置里没有写 model、paper_model（或者不是按角判断的配置），没有可核对的。")
            return True
        cg = _corner_module()
        import numpy as np

        good = True
        if corner[4] is not None:
            model, note = _film_model(cg, corner[4])
            if model is None:
                _say(f"自检（工位的模型）：*** {note} ***")
                good = False
            else:
                # 按配置里的照片尺寸算一块和判图时差不多大的图：通道数、缩小的倍数、有没有算出非数，都在这一步查。
                model.classes(np.zeros((min(corner[2][1], 640) // 4 * 4, min(corner[2][0], 640) // 4 * 4), np.uint8))
                _say(f"自检（工位的模型）：{corner[4][0]} 可以用（sha256 和配置里写的一样，这台电脑读得了、算得出来）。")
        if corner[5] is not None:
            good = _paper_key_check(cg, corner[5], corner[2], corner[1]) and good
        return good
    except Exception as e:
        _say(f"自检（工位的模型）：*** 没法核对（{type(e).__name__}: {e}） ***")
        return False


PAPER_SELFTEST_LEVELS = tuple(range(0, 241, 20)) + (255,)
PAPER_SELFTEST_NOISE = 3.0
PAPER_SELFTEST_SEED = 1218
PAPER_SELFTEST_SIDE = 256
# 自检时量一次用时的那一块（像素，灰度 60）：和判图时送进网络的一块差不多大。
PAPER_SELFTEST_TIMED = 560


def _paper_selftest_blocks():
    """自检的平块：[(名字, 8 位灰度图)]，先平的、再加了噪声的，每个灰度挨着。每次调用都一样。"""
    import numpy as np

    side = PAPER_SELFTEST_SIDE
    noise = np.random.RandomState(PAPER_SELFTEST_SEED).normal(0.0, PAPER_SELFTEST_NOISE, (side, side))
    out = []
    for level in PAPER_SELFTEST_LEVELS:
        out.append((f"灰度 {level} 的平块", np.full((side, side), level, np.uint8)))
        out.append((f"灰度 {level} 加噪声的平块", np.clip(np.rint(level + noise), 0, 255).astype(np.uint8)))
    return out


def _paper_key_check(cg, spec, size, limits) -> bool:
    """自检时核对垫白纸那条路的第二把钥匙（corner.paper_model）：文件在不在、sha256 对不对、这台电脑的 opencv 读不读得了，
    在一块和判图时差不多大的图上算不算得出来、输出的形状对不对（`cornergap.PaperModel.scores` 里核对），
    再在程序自己画的 28 块平块（`_paper_selftest_blocks`）上算读数，每一块都必须低于配置里的 paper_model_min。
    最后打印最大的读数，和这台电脑上算一块 PAPER_SELFTEST_TIMED × PAPER_SELFTEST_TIMED 用了多少毫秒。
    *** 不低于门限的模型把平的灰也认成料层，钥匙等于没有（什么都放过去），自检不通过 ***
    """
    import numpy as np

    try:
        model = cg.load_paper_model(*spec)
        model.scores(np.zeros((min(size[1], 640) // 4 * 4, min(size[0], 640) // 4 * 4), np.uint8))
        blocks = _paper_selftest_blocks()
        top, top_name = -1.0, ""
        for name, block in blocks:
            layer = cg.paper_layer(model.scores(block))
            share = float(layer.mean())
            if not share < limits.paper_model_min:
                _say(f"自检（白纸的钥匙）：*** {spec[0]} 把自检的{name}认成料层（{int(layer.sum())}/{layer.size} = {share:.4f}，"
                     f"不低于门限 {limits.paper_model_min:g}）：这个模型会让什么都过，钥匙不起作用 ***")
                return False
            if share > top:
                top, top_name = share, name
        side = PAPER_SELFTEST_TIMED
        t0 = time.perf_counter()
        model.scores(np.full((side, side), 60, np.uint8))
        ms = (time.perf_counter() - t0) * 1000.0
        _say(f"自检（白纸的钥匙）：{spec[0]} 可以用（sha256 和配置里写的一样，这台电脑读得了、算得出来、形状对；"
             f"程序画的 {len(blocks)} 块平块（灰度 {PAPER_SELFTEST_LEVELS[0]} 到 {PAPER_SELFTEST_LEVELS[-1]}，平的和加了噪声的），"
             f"认成料层的比例最大是 {top:.4f}（{top_name}），都低于门限 {limits.paper_model_min:g}；"
             f"这台电脑上算一块 {side}×{side} 的图用了 {ms:.1f} 毫秒）。")
        return True
    except Exception as e:
        _say(f"自检（白纸的钥匙）：*** 用不了（{e if isinstance(e, cg.GapError) else type(e).__name__}）；"
             "这样配置的工位，垫白纸那条路判起来了的也只会输出 NG ***")
        return False


def _is_thin_config(config_path) -> bool:
    """配置里最外层写了 thin。读不了、不是 JSON 都算不是（交给原来的核对去报错）。"""
    try:
        return "thin" in _read_json(config_path)
    except Exception:
        return False


def station_thin_check(config_path) -> bool:
    """`--selftest --config 薄膜的配置`：thinfilm.py 在不在、是不是同一版、配置读不读得了，再用程序自己画的两块图走一遍薄膜那一套。

    *** 只用 numpy 画，用 thinfilm.py 的默认门限（不是配置里的 thin_limits）：一块平的、带一点噪声的灰（要正好判成 fail，
    把“没起来”那条路走到），同一块上加一大片不规整的拍满（十字形，要判成 success）***
    """
    try:
        cfg = load_thin_config(config_path)
        tf = _thin_module()
        import numpy as np

        rng = np.random.default_rng(0)
        # 噪声 1 个灰度：细节读数低于 flat_crisp，格子算平的；噪声大了会算不平，走到 unsure
        flat = np.clip(np.rint(110 + 1.0 * rng.standard_normal((560, 560))), 0, 255).astype(np.uint8)
        lit = flat.copy()
        # 十字：两条 400×60 的亮带交叉，外轮廓面积 ÷ 凸包面积约 0.43，不是规整亮块；离范围的边 40 个像素
        lit[250:310, 80:480] = 255
        lit[80:480, 250:310] = 255
        setup = tf.ThinSetup(region=(40, 520, 40, 520))
        a, b = tf.judge_thin(flat, setup), tf.judge_thin(lit, setup)
        good = a.result == "fail" and b.result == "success"
        _say(f"自检（薄膜）：thinfilm.py {tf.VERSION} 版，默认门限；平的一块 -> {a.result}（{a.reason}）；"
             f"有一大片不规整拍满的一块 -> {b.result}（{b.reason}）-> {'通过' if good else '*** 不对 ***'}")
    except Exception as e:
        _say(f"自检（薄膜）：*** 没法进行（{type(e).__name__}: {e}） ***")
        return False
    if cfg[4] is None:
        return good
    return _thin_model_check(tf, cfg[4], flat, setup, cfg[1]) and good


def _thin_model_check(tf, spec, grey, setup, limits) -> bool:
    """自检时核对薄膜配置里写的小网络：文件在不在、sha256 对不对、这台电脑的 opencv 读不读得了，
    再在自检的那一块上算一遍（输出的形状、是不是数，`thinfilm.ThinModel.scores` 和 `thinfilm.model_cells` 里核对）。

    grey 是自检那一块平的膜：小网络在上面的读数必须低于配置里的门限（limits.model_min）。
    *** 不低于门限的模型把平的膜也认成起来了，第二把钥匙等于没有（什么都放过去），自检不通过 ***
    """
    try:
        model = tf.load_model(*spec)
        lift, n = tf.model_cells(grey, setup.region, model)
        share = lift / n
        if not share < limits.model_min:
            _say(f"自检（薄膜的小网络）：*** {spec[0]} 把自检的平的一块认成起来了（认成起膜的格 {lift}/{n} = {share:.3f}，"
                 f"不低于门限 {limits.model_min:g}）：这个模型会让什么都过，第二把钥匙不起作用 ***")
            return False
        _say(f"自检（薄膜的小网络）：{spec[0]} 可以用（sha256 和配置里写的一样，这台电脑读得了；"
             f"在自检的平的一块上算出 {n} 格，形状对，认成起膜的 {lift} 格 = {share:.3f}，低于门限 {limits.model_min:g}）。")
        return True
    except Exception as e:
        _say(f"自检（薄膜的小网络）：*** 用不了（{e if isinstance(e, tf.ThinError) else type(e).__name__}）；"
             "这样配置的工位规则判起来了的也只会输出 NG ***")
        return False


def selftest() -> bool:
    """不接设备的自检：画一对“起来了”和一对“没起来”的图，各判一次，结果必须是 OK 和 NG。"""
    import tempfile

    cv2, np, _ = _modules()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        before = np.full((240, 320), 150, np.uint8)
        before[60:140, 100:180] = 70  # 框内是深色的膜，框外较亮，可以量出光照
        nozzle = before.copy()
        nozzle[100:140, 140:180] = 10  # 吸嘴：比膜更暗
        lifted = nozzle.copy()
        lifted[90:100, 110:150] = 230  # 被提起的膜：吸嘴旁边一道亮的皱褶
        for name, img in (("before.png", before), ("nozzle.png", nozzle), ("lifted.png", lifted)):
            cv2.imencode(".png", img)[1].tofile(str(d / name))
        (d / "selftest.json").write_text(json.dumps({
            "roi": {"x": 100, "y": 60, "w": 80, "h": 80, "corner_x": 145, "corner_y": 100},
            "direction": "brighter", "limits": {"ok_changed_frac": 0.03, "ok_compactness": 0.5}}), encoding="utf-8")
        ok = check(d / "before.png", d / "lifted.png", d / "selftest.json")
        ng = check(d / "before.png", d / "nozzle.png", d / "selftest.json")
        # ---- 按直带判断的一组：有直的深色带是 OK，只有弯的折痕是 NG ----
        yy, xx = np.mgrid[0:300, 0:300]
        film = (110 + 25 * np.sin(yy / 3.0)).astype(np.float32)  # 横向条纹的膜面
        across = (-xx * np.sin(np.radians(60)) + yy * np.cos(np.radians(60))) + 55
        flat = film.copy()
        taut = film.copy()
        taut[np.abs(across) < 12] *= 0.35  # 直的深色带
        wavy = film.copy()
        wavy[np.abs(across + 14 * np.sin((xx + yy) / 14.0)) < 12] *= 0.35  # 弯的折痕
        for name, img in (("flat.png", flat), ("taut.png", taut), ("wavy.png", wavy)):
            cv2.imencode(".png", np.clip(img, 0, 255).astype(np.uint8))[1].tofile(str(d / name))
        (d / "band.json").write_text(json.dumps({
            "roi": {"x": 50, "y": 50, "w": 200, "h": 200, "corner_x": 150, "corner_y": 150}, "direction": "any",
            "band": {"angle_min": 40, "angle_max": 80, "min_len": 120, "width_min": 8, "width_max": 40},
            "limits": {"ok_band_score": 8.0}}), encoding="utf-8")
        band_ok = check(d / "flat.png", d / "taut.png", d / "band.json")
        band_ng = check(d / "flat.png", d / "wavy.png", d / "band.json")
        # ---- 按角判断的一组：角上露出 L 形的深色带是 OK，膜平着是 NG ----
        # 只用两张图判断的工位可以不放 cornergap.py：这时这一组不做，并且说出来。文件在但不能用（比如不是同一版）仍然算自检失败。
        has_corner = (Path(__file__).resolve().parent / "cornergap.py").is_file()
        base = np.full((800, 800), 255, np.uint8)
        base[:300, :500] = 6
        base[:300, 500:] = 235
        flat_c = base.copy()
        flat_c[150:, 200:] = 160  # 膜盖满整片料
        open_c = flat_c.copy()
        open_c[150:210, 200:] = 5  # 上边露出 60 像素
        open_c[150:, 200:260] = 5  # 左边露出 60 像素
        for name, img in (("corner_flat.png", flat_c), ("corner_open.png", open_c)):
            cv2.imencode(".png", img)[1].tofile(str(d / name))
        (d / "corner.json").write_text(json.dumps({"corner": {
            "image": [800, 800],
            "setup": {"left_rows": [330, 430], "left_cols": [100, 400], "top_cols": [220, 780], "top_rows": [60, 260],
                      "corner_box": [150, 250, 100, 200], "length": 160},
            "limits": {"min_len": 60, "near": 120}}}), encoding="utf-8")
        # ---- 深色背景的工位：料片后面全是黑的，露出来的料层是暗的、带细纹 ----
        yy, xx = np.mgrid[0:800, 0:800]
        flat_d = np.full((800, 800), 4, np.uint8)
        flat_d[150:, 200:] = 160
        open_d = flat_d.copy()
        # 料层：暗底上每 7 个像素一条 2 个像素宽的竖亮条（程序认的是这种“细纹”；规则的棋盘格会被当成平的）。
        layer = (10 + 50 * ((xx % 7) < 2)).astype(np.uint8)
        bare = ((yy >= 150) & (xx >= 200)) & ((yy < 210) | (xx < 260))
        open_d[bare] = layer[bare]
        dim_d = flat_d.copy()
        # 没照亮的料层不是一片均匀的黑：灰度在 8 到 18 之间缓缓起伏（没有台阶，不会被当成一条边；
        # 最暗的地方也比背景亮 4 个灰度，料片自己的边才找得到）。
        unlit = np.rint(13 + 2.5 * np.sin(xx / 9.0) + 2.5 * np.sin(yy / 7.0)).astype(np.uint8)
        bare = ((yy >= 150) & (xx >= 200)) & ((yy < 250) | (xx < 224))
        dim_d[bare] = unlit[bare]
        move = np.float32([[1, 0, -30], [0, 1, 110]])
        moved = [cv2.warpAffine(img, move, (800, 800), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
                 for img in (flat_d, open_d)]
        for name, img in (("dark_flat.png", flat_d), ("dark_open.png", open_d), ("dark_dim.png", dim_d),
                          ("moved_flat.png", moved[0]), ("moved_open.png", moved[1])):
            cv2.imencode(".png", img)[1].tofile(str(d / name))
        dark_setup = {"backdrop": "dark", "left_rows": [160, 560], "left_cols": [100, 400], "top_cols": [220, 780],
                      "top_rows": [60, 260], "corner_box": [150, 250, 100, 200], "length": 160}
        dark_limits = {"min_len": 60, "near": 120, "ok_width": 15, "ng_width": 11}
        (d / "dark.json").write_text(json.dumps({"corner": {
            "image": [800, 800], "setup": dark_setup, "limits": dark_limits}}), encoding="utf-8")
        (d / "dark_search.json").write_text(json.dumps({"corner": {
            "image": [800, 800], "setup": dict(dark_setup, search_box=[110, 270, 60, 330]), "limits": dark_limits}}), encoding="utf-8")
        if has_corner:
            corner_ok = check(d / "corner_flat.png", d / "corner_open.png", d / "corner.json")
            corner_ng = check(d / "corner_open.png", d / "corner_flat.png", d / "corner.json")
            dark_ok = check(d / "dark_flat.png", d / "dark_open.png", d / "dark.json")
            dark_ng = check(d / "dark_open.png", d / "dark_flat.png", d / "dark.json")
            dark_dim = check(d / "dark_flat.png", d / "dark_dim.png", d / "dark.json")
            moved_ok = check(d / "dark_flat.png", d / "moved_open.png", d / "dark_search.json")
            moved_ng = check(d / "dark_flat.png", d / "moved_flat.png", d / "dark_search.json")
    # ---- 小模型的一组：这台电脑的 opencv 能不能读我们导出的这种文件，算出来的数对不对 ----
    model_file = Path(__file__).resolve().parent / MODEL_SELFTEST_FILE
    model_good, model_text = True, "没有做。"
    if not has_corner:
        model_text += "旁边没有 cornergap.py。"
    elif not model_file.is_file():
        model_text += f"旁边没有 {MODEL_SELFTEST_FILE}；配置里不写 model 的工位可以这样，要用模型的工位必须把它放进来再自检。"
    else:
        try:
            got = _model_selftest_numbers(_corner_module().FilmModel(model_file.read_bytes()), np)
            # 数值大的按比例算：不同的电脑上加法的顺序不一样，一百左右的数差到小数点后第四位是正常的。
            worst = (max(abs(a - b) / max(1.0, abs(b)) for a, b in zip(got, MODEL_SELFTEST))
                     if len(got) == len(MODEL_SELFTEST) else float("inf"))
            model_good = worst <= MODEL_SELFTEST_TOL
            model_text = (f"读 {MODEL_SELFTEST_FILE} 算了 {len(got)} 个数，和参考数最多相差 {worst:.2g}"
                          f"（允许 {MODEL_SELFTEST_TOL:g}）-> {'通过' if model_good else '*** 不一样 ***'}")
        except Exception as e:
            model_good, model_text = False, f"*** {MODEL_SELFTEST_FILE} 读不了或者算不出来，相差无法比较（{type(e).__name__}: {e}） ***"
    _say(f"版本：lift_check {VERSION}；Python {sys.version.split()[0]}；numpy {np.__version__}；opencv {cv2.__version__}")
    _say(_throttle_text(_THROTTLE["state"]))
    if has_corner:
        _say(f"自检（按角判断）：角上露出料层的一张 -> {corner_ok[0]}（{corner_ok[1]['reason']}）；膜平着的一张 -> {corner_ng[0]}（{corner_ng[1]['reason']}）")
        _say(f"自检（按角判断，深色背景）：角上露出料层的一张 -> {dark_ok[0]}（{dark_ok[1]['reason']}）；膜平着的一张 -> {dark_ng[0]}（{dark_ng[1]['reason']}）")
        _say(f"自检（按角判断，深色背景）：斜着拉开、料层没被照亮的一张 -> {dark_dim[0]}（{dark_dim[1]['reason']}）")
        _say(f"自检（按角判断，深色背景，角不在配置里写的位置）：角上露出料层的一张 -> {moved_ok[0]}（{moved_ok[1]['reason']}）；"
             f"膜平着的一张 -> {moved_ng[0]}（{moved_ng[1]['reason']}）")
        corner_good = (corner_ok[0] == "OK" and corner_ng[0] == "NG" and corner_ng[1]["decision"] == "fail"
                       and dark_ok[0] == "OK" and dark_ng[0] == "NG" and dark_ng[1]["decision"] == "fail"
                       and dark_dim[0] == "OK" and "没有被照亮" in dark_dim[1]["reason"]
                       and moved_ok[0] == "OK" and moved_ng[0] == "NG" and moved_ng[1]["decision"] == "fail")
    else:
        _say("自检（按角判断）：没有做。旁边没有 cornergap.py；只用两张图判断的工位可以这样，按角判断的工位必须把它放进来再自检。")
        corner_good = True
    _say(f"自检（模型）：{model_text}")
    _say(f"自检：起来了的一对 -> {ok[0]}（{ok[1]['reason']}）；没起来的一对 -> {ng[0]}（{ng[1]['reason']}）")
    _say(f"自检（按直带判断）：有直带的一对 -> {band_ok[0]}（{band_ok[1]['reason']}）；只有弯折痕的一对 -> {band_ng[0]}（{band_ng[1]['reason']}）")
    return (ok[0] == "OK" and ng[0] == "NG" and ng[1]["decision"] == "fail"
            and band_ok[0] == "OK" and band_ng[0] == "NG" and band_ng[1]["decision"] == "fail" and corner_good
            and model_good)


def _model_selftest_picture(np, height: int, width: int):
    """自检用的一小块图：按公式画的，每台电脑上都一样。有平的、有细条纹、有渐变、有黑有白。"""
    yy, xx = np.mgrid[0:height, 0:width]
    img = 40 + (xx * 3 + yy * 2) % 160
    img = np.where((xx // 3) % 2 == 0, img, img // 2)  # 竖向的细条纹
    img[: height // 4] = 5
    img[-(height // 4):, : width // 2] = 255
    return img.astype(np.uint8)


def _model_selftest_numbers(model, np):
    """自检用的小模型在两块大小不同的图上算出的分数里，固定位置上的那些数。"""
    out = []
    for height, width in ((64, 64), (96, 128)):
        scores = model.scores(_model_selftest_picture(np, height, width))
        for cy, cx in ((2, 3), (scores.shape[1] // 2, scores.shape[2] // 2), (scores.shape[1] - 3, scores.shape[2] - 4)):
            out.extend(float(v) for v in scores[:, cy, cx])
    return out


# ======== 命令行入口 ======== #


def _say(text: str) -> None:
    """往标准错误写一行说明。标准错误被关掉或写不了时就不写，绝不能因此影响结果。"""
    try:
        if sys.stderr is not None:
            sys.stderr.write(text + "\n")
            sys.stderr.flush()
    except Exception:
        pass


_SENT = {"line": None, "code": 2}


def _emit(line: str, code: int = 2) -> None:
    """把结果那一行写到标准输出并立刻送出去，同时记下对应的退出码。

    *** 一次运行只送出一行：已经送出过结果之后再出任何事，都不能再补一行把它改掉 ***
    """
    if _SENT["line"] is not None:
        return
    _SENT["line"], _SENT["code"] = line, code
    try:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    except Exception:
        # 对方已经把管道关了：没有人在读，这一行送不出去。把标准输出换成空设备，
        # 免得解释器退出时再报一次错、把退出码改掉。
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        except Exception:
            pass


def _log_in_background(config, detail: dict, wait_s: float) -> bool:
    """写记录最多等 wait_s 秒。磁盘卡住时不等了：结果已经送出去，进程要按时结束。"""
    box = {}
    t = threading.Thread(target=lambda: box.update(ok=write_log(config, detail)), daemon=True)
    t.start()
    t.join(wait_s)
    return bool(box.get("ok"))


# ======== Windows 的省电节流 ======== #

_WINDOWS = os.name == "nt"
_THROTTLE = {"state": None}  # 这一次启动时关没关掉：True 关掉了，False 没关掉，None 不是 Windows（自检里报出来）


def _kernel32():
    import ctypes

    return ctypes.WinDLL("kernel32", use_last_error=True)


def no_power_throttling():
    """告诉 Windows 这个进程不要省电节流。返回 True 做成了，False 没做成，None 不是 Windows（什么都不做）。从不抛异常。"""
    if not _WINDOWS:
        return None
    try:
        import ctypes

        class _State(ctypes.Structure):
            # PROCESS_POWER_THROTTLING_STATE：版本 1；ControlMask 1 是“执行速度节流”这一项；StateMask 0 是这一项关掉
            _fields_ = [("Version", ctypes.c_uint32), ("ControlMask", ctypes.c_uint32), ("StateMask", ctypes.c_uint32)]

        k = _kernel32()
        # *** 64 位 Windows 上句柄是 64 位的，不声明类型 ctypes 会按 32 位的 int 传 ***
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        k.SetProcessInformation.restype = ctypes.c_int
        state = _State(1, 1, 0)
        # 4 是 ProcessPowerThrottling
        return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
    except Exception:
        return False


def _throttle_text(state) -> str:
    if state is None:
        return "省电节流：不是 Windows，不用关"
    if state:
        return "省电节流：已向 Windows 申请不节流（Windows 接受了；实际快不快看记录里的用时）"
    return "省电节流：*** 没关掉 ***（这台 Windows 不支持或者拒绝了；判断照常，只是在后台跑久了可能变慢）"


def main(argv) -> int:
    args = list(argv)
    if args == ["--version"]:
        _emit(VERSION, 0)
        return 0
    rest = [a for a in args if a != "--selftest"]
    if len(rest) == len(args) - 1 and (not rest or (len(rest) == 2 and rest[0] == "--config")):
        try:
            good = selftest()
            if rest:
                # 带了 --config：再核对这个工位自己的模型（薄膜那一套的配置：核对 thinfilm.py 并走一遍）。两样都要过。
                good = (station_thin_check(rest[1]) if _is_thin_config(rest[1]) else station_model_check(rest[1])) and good
        except Exception as e:  # 比如两个程序文件不是同一版：把原因说出来，而不是只留一个 NG
            _say(f"自检没法进行：{type(e).__name__}: {e}")
            good = False
        _emit("SELFTEST PASS" if good else "SELFTEST FAIL", 0 if good else 2)
        return _SENT["code"]
    want_pos = "--position" in args
    if want_pos:
        args.remove("--position")
    config = None
    if "--config" in args:
        i = args.index("--config")
        if i + 1 < len(args):
            config = args[i + 1]
        del args[i : i + 2]
    if config is None or len(args) != 2 or any(a.startswith("--") for a in args):
        # 用法不对也只输出 NG：调用方只认这一行，说明文字写到标准错误里。
        _emit("NG", 2)
        _say("用法：python lift_check.py [--position] --config 配置文件.json 吸前图 吸后图")
        return 2

    # *** 在另一个线程里算，主线程只等到时限为止：图片所在的磁盘或网络卡住时，调用方照样按时拿到 NG ***
    # 连读配置文件也放在那个线程里：配置所在的磁盘卡住时，同样要按时给出 NG。
    box = {}

    def work():
        try:
            t = load_thin_config(config)
            if t is not None:
                box["limit"] = t[2]  # 薄膜那一套的 timeout_s
            else:
                c = load_corner_config(config)
                box["limit"] = c[3] if c is not None else load_config(config)[3]
        except Exception:
            pass  # 配置有问题时 check() 自己会报错
        box["out"] = check(args[0], args[1], config)

    worker = threading.Thread(target=work, daemon=True)
    t0 = time.perf_counter()
    worker.start()
    limit = DEFAULT_TIMEOUT_S
    while worker.is_alive():
        worker.join(0.02)
        limit = box.get("limit", DEFAULT_TIMEOUT_S)  # 配置读出来之前先按默认时限等
        if time.perf_counter() - t0 > limit:
            break
    if "out" not in box:
        detail = _blank(args[0], args[1], config)
        detail.update(reason=f"超过 {limit:g} 秒没算完（图片或配置所在的磁盘读不动？配置里写了 search_box 时也可能是这台电脑太慢、范围太大）",
                      elapsed_ms=int(limit * 1000))
        _emit("NG", 2)
        _say(f"error: {detail['reason']}")
        _log_in_background(config, detail, 2.0)
        os._exit(2)  # 卡住的线程结束不了，只能直接退出进程

    result, detail = box["out"]
    # *** 先把结果送出去，再写记录：记录写得慢或写不了，都不能耽误或改变结果 ***
    line = result
    # 按角判断和薄膜那一套不提供位置，加了 --position 也只输出 OK
    if want_pos and result == "OK" and detail["direction"] not in ("corner", "thin"):
        if detail["pos_x"] == "" or detail["pos_y"] == "":
            # 要了位置却给不出位置：调用方用不了，按没起来处理。
            result = line = detail["result"] = "NG"
            detail.update(decision="unsure", reason="判为起来了，但找不到起来的那一块的位置")
        else:
            line = f"OK {detail['pos_x']:.0f} {detail['pos_y']:.0f}"
    code = 0 if result == "OK" else (2 if detail["decision"] == "error" else 1)
    _emit(line, code)
    if detail["reason"]:
        _say(f"{detail['decision']}: {detail['reason']}")
    if not _log_in_background(config, detail, 5.0):
        _say("注意：这一次的记录没有写进 lift_log（文件夹不可写、磁盘太慢，或两个记录文件都被占用）")
    return code


def run() -> int:
    # 一启动就关节流：这个设置对整个进程（所有线程）都算，放在最前面是为了从头到尾都不被降速。
    try:
        _THROTTLE["state"] = no_power_throttling()
    except Exception:
        _THROTTLE["state"] = False
    for s in (sys.stdout, sys.stderr):
        # 个别电脑的命令行窗口编码显示不了某些字符：显示成问号，也不能让程序因此中断。
        try:
            if s is not None and hasattr(s, "reconfigure"):
                s.reconfigure(errors="replace")
        except Exception:
            pass
    try:
        return main(sys.argv[1:])
    except BaseException:  # 包括 Ctrl+C：无论如何调用方都要拿到一行结果
        _emit("NG", 2)  # 如果结果已经送出去了，这里什么都不做，退出码也用当时那个
        return _SENT["code"]


if __name__ == "__main__":
    sys.exit(run())
