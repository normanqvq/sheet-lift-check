# -*- coding: utf-8 -*-
"""Read the picture index, cut the box, compensate the light, build network input; split by sheet and by date.

Needs only numpy and OpenCV, so evaluation and tests can use it without PyTorch.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "onsite"))
import peelcheck as pc  # noqa: E402

# ======== 常量 ======== #

COLUMNS = ("pair_id", "station", "sheet_id", "attempt", "before", "after", "label", "label_source", "batch", "date")
LABELS = ("ok", "fail", "partial", "unclear")
INPUT_SIZE = 224  # 给网络的小图边长，像素
MARGIN = 10  # 小图四周多留的像素数（按小图的像素算），训练时做平移用
SATURATED = 250  # 灰度不低于这个值算过曝，和检测程序的默认值相同
INPUTS = ("pair", "after")

# ======== 清单和框 ======== #

SOURCES = ("onsite", "sequence", "staged", "photo")
# 可以对外引用的来源。其余的（photo、空着的、别的写法）出现在测试集里时，报告会提示。
TRUSTED_SOURCES = ("onsite", "sequence", "staged")
# before 一列里这些写法都当作“没有吸前图”
NO_PICTURE = ("", "-", "无", "none", "na", "n/a")


def parse_sources(text) -> list[str] | None:
    if text is None:
        return None
    out = [s.strip().lower() for s in text.split(",") if s.strip()]
    if not out:
        raise ValueError("--sources 后面要写至少一个标签来源，例如 onsite,sequence")
    return out


def read_index(path, dropped: list | None = None, sources=None, excluded: list | None = None) -> list[dict]:
    """读清单（CSV，UTF-8，可带 BOM），返回每行一个 dict。

    sources 给了一组标签来源时，只保留 label_source 在其中的行；别的行不要，给了 excluded 时追加到它里面，
    让报告能写明筛掉了多少对。
    *** 训练和评估必须用同一个 sources：两边的样本不一样时，评估会拒绝读分数文件 ***

    before / after 写相对路径时，相对于清单所在的文件夹。
    标签是 unclear 的行不返回：它们既不能训练也不能评估。给了 dropped 时，这些行追加到它里面，
    让报告能写明排除了多少对。
    """
    path = Path(path)
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        # Excel 直接“另存为 CSV”在中文 Windows 上是 GBK 编码
        try:
            text = path.read_bytes().decode("gbk")
        except UnicodeDecodeError:
            raise ValueError(f"清单 {path} 既不是 UTF-8 也不是 GBK 编码。在 Excel 里请选“另存为 → CSV UTF-8（逗号分隔）”") from None
    reader = csv.DictReader(io.StringIO(text, newline=""))
    missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"清单 {path} 缺少这些列：{missing}")
    # 行号按文件里的实际行数报；Excel 留下的全空行（只有逗号）跳过
    rows = [(reader.line_num, r) for r in reader]
    rows = [(n, r) for n, r in rows if any((v or "").strip() for v in r.values() if isinstance(v, str))]
    out, seen = [], set()
    for n, r in rows:
        if r["label"] not in LABELS:
            raise ValueError(f"清单第 {n} 行的 label 是 {r['label']!r}，只能是 {LABELS} 之一")
        if not r["pair_id"] or r["pair_id"] in seen:
            raise ValueError(f"清单第 {n} 行的 pair_id {r['pair_id']!r} 是空的或重复了")
        seen.add(r["pair_id"])
        r["label_source"] = (r["label_source"] or "").strip().lower()
        m = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", (r["date"] or "").strip())
        try:
            r["date"] = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
        except (AttributeError, ValueError):
            raise ValueError(f"清单第 {n} 行的 date 是 {r['date']!r}，必须写成 2026-12-05 这样的格式（年-月-日）") from None
        # 筛来源、排除 unclear 都放在日期统一之后：报告要按日期数这些被排除的行
        if sources is not None and r["label_source"] not in sources:
            if excluded is not None:
                excluded.append(r)
            continue
        if r["label"] == "unclear":
            if dropped is not None:
                dropped.append(r)
            continue
        if not (r["after"] or "").strip():
            raise ValueError(f"清单第 {n} 行没有填吸后图（after）")
        for k in ("before", "after"):
            # 吸前图可以不填（只看吸后一张图训练时用不到它）：保持为空字符串
            name = (r[k] or "").strip()
            if k == "before" and name.lower() in NO_PICTURE:
                name = ""
            p = Path(name)
            r[k] = "" if not name else str(p if p.is_absolute() else path.parent / p)
        out.append(r)
    if sources is not None and not out:
        raise ValueError(f"清单 {path} 里没有 label_source 属于 {sorted(sources)} 的行")
    stations = sorted({r["station"] for r in out})
    if len(stations) > 1:
        raise ValueError(f"清单里有多个工位 {stations}：每个工位各用一张清单、各自训练")
    return out


def _roi_dict(path) -> dict:
    try:
        d = json.loads(Path(path).read_bytes().decode("utf-8-sig"))
        return {k: float(d[k]) for k in ("x", "y", "w", "h", "corner_x", "corner_y")} | \
               {k: int(d[k]) for k in ("image_w", "image_h") if k in d}
    except (UnicodeDecodeError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"框文件 {path} 读不了（{type(e).__name__}: {e}）。请用 pick_roi.py 生成的 roi.json，UTF-8 编码。") from None


def read_roi(path) -> pc.Roi:
    """读 pick_roi.py 写出的 roi.json。"""
    d = _roi_dict(path)
    return pc.Roi(int(d["x"]), int(d["y"]), int(d["w"]), int(d["h"]), d["corner_x"], d["corner_y"])


def roi_image_size(path):
    """roi.json 里记的照片尺寸 (宽, 高)，像素；没有记就返回 None。"""
    d = _roi_dict(path)
    return (d["image_w"], d["image_h"]) if "image_w" in d and "image_h" in d else None


def fingerprint(rows: list[dict], roi: pc.Roi, fix_gain: bool = True) -> str:
    """清单内容和框的指纹：每一对的编号、标签、两张照片的内容、工位、料片编号和日期，加上框的位置，以及有没有做光照补偿。

    料片编号和日期也算进去：它们决定哪些行算同一片料、哪几天是测试集。训练之后改了它们，
    交叉验证和划分就不是原来那一个了，旧分数不能再用。

    *** 训练时把它存进分数文件，评估时核对。训练之后改过标签、换过框或照片而没有重新训练时，
        旧分数不能和新算的规则结果放在一张表里比 ***
    """
    def what(p):  # 文件存在时是内容的 SHA-1；不存在时只用文件名（换个文件夹放不算改动）；没填就是空
        if not p:
            return ""
        k = _same_file(p)
        return k if k.startswith("sha1:") else Path(p).name

    items = sorted((r["pair_id"], r["label"], what(r["before"]), what(r["after"]),
                    r["station"], r["sheet_id"], r["date"]) for r in rows)
    # 不做光照补偿时多写一项；做补偿时指纹和以前的版本相同
    text = json.dumps([items, pc.roi_key(roi)] + ([] if fix_gain else ["no-gain"]), ensure_ascii=False)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def is_lifted(row: dict) -> bool:
    """只有 ok 算成功（吸嘴拉着膜）；fail（没分离）和 partial（脱落贴回，或只起了一点）都算没成功。"""
    return row["label"] == "ok"


def sheet_key(row: dict) -> str:
    """清单里写的“同一片料”。料片编号可能每天从 1 重新数，所以带上工位和日期。"""
    return f"{row['station']}|{row['date']}|{row['sheet_id']}"


def sheet_groups(rows: list[dict]) -> list[str]:
    """给每一对一个组名：划分数据时，同一组只能在一边。

    *** 不只看清单里的料片编号：共用同一张吸前图（或同一张吸后图）的几对也并成一组。
        一片料跨过零点、或者清单里料片编号写错时，编号不同但照片相同，
        拆到两边就等于让模型在测试时见到训练过的照片 ***
    *** 没有填吸前图的行没有“共用吸前图”这一层保险，只剩料片编号可用。所以对这些行，
        同一个工位里料片编号相同就算同一片料，不管日期：编号在不同的日期重复使用时，
        划分会报错，要把编号改成不重复的（比如前面加上日期）。 ***
    """
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[str, int] = {}
    for i, r in enumerate(rows):
        keys = ["sheet:" + sheet_key(r), "file:" + _same_file(r["after"])]
        if r["before"]:
            # 没填吸前图的行不能拿“空”当同一张照片：那样所有这样的行会被并成一组
            keys.append("file:" + _same_file(r["before"]))
        else:
            keys.append(f"sheet-any-day:{r['station']}|{r['sheet_id']}")
        for key in keys:
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    return [f"g{find(i)}" for i in range(len(rows))]


_HASHES: dict[tuple, str] = {}


def _same_file(path: str) -> str:
    """判断“是不是同一张照片”用的键。

    *** 文件存在时用内容的 SHA-1：同一张照片换个文件名再放进清单，也算同一张。
        只比较路径的话，把测试集的照片复制一份放进训练集就查不出来 ***
    文件不存在时（只在测试里出现）退回到整理过的路径。
    """
    real = os.path.normcase(os.path.realpath(path))
    try:
        st = os.stat(real)
    except OSError:
        return "path:" + real
    key = (real, st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha1()
        with open(real, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _HASHES[key] = "sha1:" + h.hexdigest()
    return _HASHES[key]


def check_pairs(rows: list[dict]) -> None:
    """清单里不该有的行：吸前吸后是同一张照片的；和另一行是同一对照片的。有就报错。

    *** 这两种行都不可能被判错，却会被算进“没起来的样本数”，让报告里的误放率上限变得好看 ***
    """
    seen: dict[tuple, str] = {}
    afters: dict[str, str] = {}
    for r in rows:
        a = _same_file(r["after"])
        b = _same_file(r["before"]) if r["before"] else ""
        if b == a:
            raise ValueError(f"清单里 {r['pair_id']} 的吸前图和吸后图是同一张照片")
        if (b, a) in seen:
            raise ValueError(f"清单里 {r['pair_id']} 和 {seen[(b, a)]} 是同一对照片（文件名不同、内容相同也算）")
        seen[(b, a)] = r["pair_id"]
        # 同一张吸后图只能对应一行：每一行是“一次吸”，一次吸只有一张用来判断的图。
        # 只看吸后图训练时，重复的吸后图就是把同一个样本数了两遍。
        if a in afters:
            raise ValueError(f"清单里 {r['pair_id']} 和 {afters[a]} 用了同一张吸后图（文件名不同、文件内容完全相同也算）")
        afters[a] = r["pair_id"]


# ======== 读图和组成输入 ======== #

def imread_grey(path) -> np.ndarray:
    """读成灰度图。用 np.fromfile 是为了让带中文的 Windows 路径也能读。"""
    try:
        data = np.fromfile(str(path), np.uint8)
    except OSError as e:
        raise ValueError(f"读不了照片 {path}：{e}") from e
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if raw is None:
        raise ValueError(f"照片 {path} 打不开或不是图像文件")
    if raw.ndim != 2:
        raise ValueError(f"照片 {path} 是彩色图（{raw.shape[2]} 个通道）。相机是黑白的：请确认保存格式是 8 位灰度。")
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def read_pair(row: dict, size=None, use_before: bool = True):
    """读一对照片并核对尺寸，返回（吸前图, 吸后图）。出错时说明是哪一对。

    size 是 roi.json 里记的 (宽, 高)，没有就不核对。
    use_before=False 时根本不读吸前图，返回 (None, 吸后图)：只看吸后一张图训练时，结果不能受吸前图的任何影响。
    """
    try:
        if use_before and not row["before"]:
            raise ValueError("清单里没有填吸前图（before）")
        a = imread_grey(row["after"])
        b = imread_grey(row["before"]) if use_before else None
        for im, name in ((b, "吸前图"), (a, "吸后图")):
            if im is not None and size is not None and (im.shape[1], im.shape[0]) != tuple(size):
                # *** 两张图尺寸一样但和选框时不同（换了相机设置、缩放过）：框会切在错的位置，而且不会报错 ***
                raise ValueError(f"{name}是 {im.shape[1]}x{im.shape[0]}，选框时的照片是 {size[0]}x{size[1]}")
        if b is not None and b.shape != a.shape:
            raise ValueError(f"吸前图 {b.shape[1]}x{b.shape[0]} 和吸后图 {a.shape[1]}x{a.shape[0]} 尺寸不同")
    except ValueError as e:
        names = " / ".join(Path(p).name for p in (row["before"], row["after"]) if p)
        raise ValueError(f"清单里的 {row['pair_id']}（{names}）：{e}") from None
    return b, a


def cut_pair(before, after: np.ndarray, roi: pc.Roi, margin: int = MARGIN, size: int = INPUT_SIZE,
             fix_gain: bool = True) -> np.ndarray:
    """切出框并补偿光照，缩小到网络输入的分辨率，返回 (2, size + 2*margin, size + 2*margin) 的 float32，灰度级。

    第 0 层是吸前图，第 1 层是换算到吸前图亮度的吸后图。亮度比的量法和检测程序相同
    （框外一圈逐像素比值的中位数）。框本身对应中间的 size × size；四周多留 margin 个小图像素，
    训练时做平移用。框贴着照片边缘时，多留的部分用边缘像素补上。
    *** 先缩小再做平移和加噪声：这样不管框有多大，增强的幅度都一样，占的内存也和框的大小无关 ***
    fix_gain=False 时不补偿光照，第 1 层就是吸后图本身。吸后图里机械手在框的四周时必须这样：
    那一圈量出来的亮度比是机械手造成的，不是灯变了。
    before 传 None 时（只看吸后一张图）两层都是吸后图本身；这时不能要求光照补偿。
    """
    if before is None:
        if fix_gain:
            raise ValueError("没有吸前图时不能做光照补偿")
        if after.ndim != 2:
            raise ValueError("吸后图必须是灰度图")
        before = after
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError("吸前图和吸后图必须是尺寸相同的灰度图")
    roi.cut(before)  # 框超出照片时在这里报错
    g = pc._gain(before, after, roi)[0] if fix_gain else 1.0
    # 多留的部分按比例换算回原图的像素数
    mx, my = int(np.ceil(margin * roi.w / size)), int(np.ceil(margin * roi.h / size))
    pad = lambda im: cv2.copyMakeBorder(im, my, my, mx, mx, cv2.BORDER_REPLICATE)
    win = (slice(roi.y, roi.y + roi.h + 2 * my), slice(roi.x, roi.x + roi.w + 2 * mx))
    b = pad(before)[win].astype(np.float32)
    a = pad(after)[win].astype(np.float32)
    g = max(g, 1e-6)
    sat_a, sat_b = a >= SATURATED, b >= SATURATED
    fixed = np.minimum(a / g, 255.0)
    # *** 过曝的像素只能证明一个方向的变化（和检测程序的处理相同）***
    # 吸后图过曝：真实亮度至少是 255，只能说明“变亮了”；如果光照本身就足以让它过曝
    # （吸前值 × 亮度比已经到了过曝线），或者两张都过曝，就当作没变。
    only_a = sat_a & ~sat_b
    fixed[only_a] = np.where(b[only_a] * g >= SATURATED, b[only_a], np.maximum(fixed[only_a], b[only_a]))
    fixed[sat_a & sat_b] = b[sat_a & sat_b]
    # 只有吸前图过曝：吸前的真实亮度未知，只能说明“变暗了”。
    only_b = sat_b & ~sat_a
    fixed[only_b] = np.minimum(fixed[only_b], b[only_b])
    side = size + 2 * margin
    shrink = lambda im: cv2.resize(im, (side, side), interpolation=cv2.INTER_AREA)
    return np.stack([shrink(b), shrink(fixed)])


def to_input(crop: np.ndarray, dx: int = 0, dy: int = 0, margin: int = MARGIN, size: int = INPUT_SIZE,
             mode: str = "pair") -> np.ndarray:
    """把 cut_pair 的结果变成网络的输入：(3, size, size) 的 float32。

    mode="pair"：三层依次是吸前、吸后、两者之差；前两层在 0 到 1 之间，差在 -1 到 1 之间。
    mode="after"：三层都是吸后图（预训练的网络要三层输入），在 0 到 1 之间；吸前那一层完全不用。
    dx, dy 是平移的像素数（训练时的数据增强），绝对值不能超过 margin。
    """
    if mode not in INPUTS:
        raise ValueError(f"mode 只能是 {INPUTS} 之一，收到的是 {mode!r}")
    if max(abs(dx), abs(dy)) > margin:
        raise ValueError("平移量不能超过切框时多留的像素数")
    h, w = crop.shape[1] - 2 * margin, crop.shape[2] - 2 * margin
    win = crop[:, margin + dy : margin + dy + h, margin + dx : margin + dx + w]
    small = np.stack([cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA) for c in win]) / 255.0
    if mode == "after":
        return np.repeat(small[1:2], 3, axis=0).astype(np.float32)
    return np.concatenate([small, small[1:2] - small[0:1]]).astype(np.float32)


def load_crops(rows: list[dict], roi: pc.Roi, image_size=None, fix_gain: bool = True,
               use_before: bool = True) -> list[np.ndarray]:
    """把清单里每一对照片都切好。image_size 是 roi.json 里记的照片尺寸，给了就逐张核对。

    use_before=False（只看吸后一张图）时不读吸前图，也不做光照补偿。
    """
    if not use_before and fix_gain:
        raise ValueError("只看吸后图时不能做光照补偿：fix_gain 要设为 False")
    out = []
    for r in rows:
        b, a = read_pair(r, image_size, use_before=use_before)
        try:
            out.append(cut_pair(b, a, roi, fix_gain=fix_gain))
        except (ValueError, pc.PeelCheckError) as e:
            raise ValueError(f"清单里的 {r['pair_id']}：{e}") from None
    return out


def console_safe() -> None:
    """输出里有中文；控制台或重定向的文件不是中文编码时，打不出来的字换成 ? 而不是让程序崩溃。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


# ======== 命令行里共用的选项 ======== #

def add_training_options(p) -> None:
    """训练图像网络用的设置。train_cnn.py 和 cv_trial.py 共用这一组，两边的默认值就不会不一样。"""
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs-head", type=int, default=10, help="只训练最后一层的轮数")
    p.add_argument("--epochs-full", type=int, default=20, help="放开全部参数的轮数")
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-full", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="auto", help="auto / cuda / mps / cpu")
    p.add_argument("--no-pretrained", action="store_true", help="不加载 ImageNet 参数（只用于离线测试脚本）")
    # *** 吸后图是机械手停在吸取位置时拍的（按直带判断的工位）就必须加：框四周是机械手，量不出光照 ***
    p.add_argument("--no-gain", action="store_true", help="不做光照补偿；evaluate.py 也要加同一个选项")
    p.add_argument("--sources", help="只用这些标签来源的行，逗号分隔，例如 onsite,sequence；evaluate.py 也要写得一样")
    p.add_argument("--input", choices=INPUTS, default="pair",
                   help="pair = 吸前、吸后、两者之差；after = 只看吸后一张图（自动不做光照补偿，清单里可以不填吸前图）")


# ======== 划分 ======== #

def group_kfold(groups: list[str], k: int, seed: int = 0) -> list[tuple[list[int], list[int]]]:
    """按组分成 k 折，返回 [(训练下标, 验证下标)]。

    *** 同一组（同一片料）的样本只会出现在一边：同一片料的几次吸共用一张吸前图，
        拆到两边会让验证结果虚高 ***
    """
    names = sorted(set(groups))
    if k < 2 or len(names) < k:
        raise ValueError(f"分 {k} 折至少需要 {max(k, 2)} 片不同的料，现在只有 {len(names)} 片")
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of = {names[j]: i % k for i, j in enumerate(order)}
    out = []
    for f in range(k):
        test = [i for i, g in enumerate(groups) if fold_of[g] == f]
        train = [i for i, g in enumerate(groups) if fold_of[g] != f]
        out.append((train, test))
    return out


def split_by_date(rows: list[dict], test_days: int) -> tuple[list[int], list[int]]:
    """最后 test_days 个拍摄日期的样本作测试集，其余作训练集。返回（训练下标, 测试下标）。

    同一组（见 sheet_groups）跨在两边时报错，不自动处理：那多半是清单写错了，要人来看。
    """
    check_pairs(rows)
    days = sorted({r["date"] for r in rows})
    if test_days < 1 or test_days >= len(days):
        raise ValueError(f"共有 {len(days)} 个拍摄日期，测试集取最后 {test_days} 天不可行（至少要留一天训练）")
    last = set(days[-test_days:])
    test = [i for i, r in enumerate(rows) if r["date"] in last]
    train = [i for i, r in enumerate(rows) if r["date"] not in last]
    groups = sheet_groups(rows)
    both = {groups[i] for i in train} & {groups[i] for i in test}
    if both:
        ids = [rows[i]["pair_id"] for i in range(len(rows)) if groups[i] in both][:6]
        raise ValueError(f"同一片料（或同一张照片）同时出现在训练集和测试集里，例如这几对：{ids}。"
                         "请把它们的 date 改成同一天，或者检查清单里的照片路径。"
                         "没有填吸前图的行：同一个料片编号（sheet_id）不能在不同的日期重复使用，请改成不重复的编号。")
    return train, test


def check_classes(labels: list[bool], train: list[int], test: list[int], folds_of_train) -> None:
    """训练之前先核对：测试集和每一折的训练部分都要有两类样本。不满足就报错，免得训练到一半才失败。"""
    if len({labels[i] for i in test}) < 2:
        raise ValueError("测试集里只有一类样本，无法比较。请增加 --test-days 或补充数据。")
    for f, (tr, _va) in enumerate(folds_of_train):
        if len({labels[train[i]] for i in tr}) < 2:
            raise ValueError(f"交叉验证第 {f + 1} 折的训练部分只有一类样本：没起来（或起来）的样本集中在太少的料片上。"
                             "请减少 --folds 或补充数据。")
