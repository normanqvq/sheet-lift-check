"""Run the before/after check on every pair in a folder, fit the limits and write a report.

    python run_folder.py pictures
    python run_folder.py pictures --direction brighter

The folder needs roi.json (from pick_roi.py) and pictures named in one of two ways:

  1. NN_before.png / NN_after.png, with results in labels.txt: "01 ok", "02 fail",
     "03 partial", "04 unclear".
  2. NN_K_<result>.png: pull K of sheet NN. NN_0.png is the untouched sheet. The result is
     one of the Chinese words for lifted, not lifted, partly, cannot tell
     (起来 / 没起 / 一点 / 看不出). Every pull is compared with NN_0.

"unclear" pairs are measured but never used for fitting.

--direction any | brighter | darker selects which change counts. Use brighter or darker
when the tool is visible in the after picture.

--band switches to the straight-band mode (see peelcheck.py). Its parameters are
--band-angles MIN MAX, --band-len, --band-width MIN MAX, --band-kind dark|bright and
--band-score; giving any of them switches the mode on. There is no light compensation in
this mode, so lamp and exposure must stay fixed.

About 70 % of the labelled pairs (split by sheet, never inside a sheet) set the limits and
train a small classifier, the rest checks them.

Written next to the folder:
    <name>_report.txt            measurements and decisions
    <name>_config_<mode>.json    a ready configuration, only if limits were found without warnings
    <name>_crops/                the box from every picture; emptied at every run
"""
import json
import argparse
import dataclasses
import platform
import re
import unicodedata
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import peelcheck as pc  # noqa: E402

# ======== 读文件 ======== #

EXTS = (".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg")


LABEL_CN = {"ok": "起来了", "fail": "没起来", "partial": "只起来一点", "unclear": "看不出来", "-": "无"}
RESULT_CN = {"success": "成功", "fail": "失败", "unsure": "不确定"}
FEATURE_CN = {"changed_frac": "面积", "mean_delta": "强度", "compactness": "成块", "corner_dist": "离角", "blind_frac": "看不清",
              "band_score": "直带", "band_before": "吸前直带"}
BAND_SCORE_PROVISIONAL = 3.0
# 按直带判断时，没参与定门限的照片里至少要有这么多对脱落的样本，否则不生成配置。
BAND_MIN_HELD_DROPPED = 5


def console_safe():
    # 个别电脑的命令行窗口编码显示不了某些字符：显示成问号，也不能让程序因此中断。
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")


def pad(text, width):
    # 汉字在等宽字体里占两格，按显示宽度右对齐，表格的列才对得齐。
    shown = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(text))
    return " " * max(0, width - shown) + str(text)


def fmt_score(s):
    return (f"共 {s['n']} 对，判对 {s['correct']}；把未成功判成成功 {s['false_success']}（最严重）；"
            f"把成功判成失败 {s['false_fail']}；不确定 {s['unsure_on_success'] + s['unsure_on_fail']}"
            f"（其中实际成功 {s['unsure_on_success']}，实际未成功 {s['unsure_on_fail']}）")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse 自带的报错是英文的，前面加一句中文说明。
        sys.exit(f"参数不对：{message}\n用 --help 查看用法")


class Unreadable(Exception):
    pass


def imread(path):
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    except (OSError, cv2.error) as e:
        raise Unreadable(f"{Path(path).name}: {e}")
    if img is None:
        raise Unreadable(f"{Path(path).name}：文件是空的或已损坏")
    if img.dtype == np.uint16:
        img = (img / 256).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    # 带 alpha 通道的灰度图：只保留第一个通道，也就是灰度。
    if img.ndim == 3 and img.shape[2] in (1, 2):
        img = img[:, :, 0]
    if img.dtype != np.uint8:
        raise Unreadable(f"{Path(path).name}：不支持的像素类型 {img.dtype}")
    return np.ascontiguousarray(img)


def imwrite(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(path))


# 文件名里的结果词 -> labels.txt 用的标准词
WORDS = {"起来": "ok", "起来了": "ok", "没起": "fail", "没起来": "fail", "一点": "partial", "只起来一点": "partial",
         "看不出": "unclear", "看不出来": "unclear", "ok": "ok", "fail": "fail", "partial": "partial", "unclear": "unclear"}
ATTEMPT = re.compile(r"^(\d+)_(\d+)(?:_(.+))?$")


def find_pairs(folder):
    """找出文件夹里的照片对。支持两种命名，可以混用：

    1. NN_before / NN_after：一张起膜前、一张起膜后，结果写在 labels.txt 里。
    2. NN_K[_结果]：第 NN 片料的第 K 次吸；K = 0 是还没吸的那张，之后每吸一次一张，
       结果直接写在文件名里（起来 / 没起 / 一点 / 看不出）。每一次都和 K = 0 那张比较。

    返回一个字典：
        pairs       编号 -> {"before": 路径, "after": 路径, "sheet": 料片编号}，按料片编号、第几次吸排好序
        incomplete  配不成对的编号
        labels      从文件名读到的标签
        unknown     文件名里不认识的结果词（文件名列表）
        dropped     因为重名或编号冲突而没有使用的文件，每项是 (文件名, 原因)
    """
    old, sheets, name_labels, unknown, dropped = {}, {}, {}, [], []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in EXTS or p.name.startswith("_"):
            continue
        stem = p.stem.lower()
        for kind in ("before", "after"):
            if stem.endswith("_" + kind):
                slot = old.setdefault(p.stem[: -len(kind) - 1], {})
                if kind in slot:
                    dropped.append((p.name, f"和 {slot[kind].name} 是同一张的两个文件"))
                else:
                    slot[kind] = p
                break
        else:
            m = ATTEMPT.match(p.stem)
            if not m:
                continue
            # *** 料片编号按数值认：1 和 01 是同一片料 ***
            sheet, k = int(m.group(1)), int(m.group(2))
            shots = sheets.setdefault(sheet, {})
            if k in shots:
                dropped.append((p.name, f"和 {shots[k][0].name} 是同一片料的同一次"))
            else:
                shots[k] = (p, m.group(3))

    def order(key):
        # 旧式编号是纯数字时和料片编号一起按数值排，否则排在最后、按名字排。
        return (0, int(key), 0, "") if key.isdigit() else (1, 0, 0, key)

    items = []  # (排序键, 编号, 照片对)
    incomplete = set()
    for key, slot in old.items():
        if len(slot) == 2:
            items.append((order(key), key, {"before": slot["before"], "after": slot["after"], "sheet": key}))
        else:
            incomplete.add(key)
    taken = {key for _, key, _ in items}
    for sheet, shots in sheets.items():
        name = f"{sheet:02d}"
        if 0 not in shots or len(shots) < 2:
            # 没有“还没吸”的那张，或者只有那一张：没有可比较的对象
            incomplete.add(name)
            continue
        for k in sorted(shots):
            if k == 0:
                continue
            path, word = shots[k]
            key = f"{name}_{k}"
            if key in taken:
                dropped.append((path.name, f"编号 {key} 已经被 {key}_before / {key}_after 这一对占用"))
                continue
            taken.add(key)
            items.append(((0, sheet, k, ""), key, {"before": shots[0][0], "after": path, "sheet": name}))
            if word is not None:
                if word.lower() in WORDS:
                    name_labels[key] = WORDS[word.lower()]
                else:
                    unknown.append(path.name)
    items.sort(key=lambda it: it[0])
    return {"pairs": {key: pair for _, key, pair in items}, "incomplete": incomplete, "labels": name_labels,
            "unknown": unknown, "dropped": dropped}


def norm_key(key):
    # 编号按数值认：labels.txt 里写 1 或 01、1_2 或 01_02，指的都是同一对照片。
    return "_".join(str(int(part)) if part.isdigit() else part for part in str(key).split("_"))


def read_labels(folder, pair_keys):
    """读 labels.txt。返回 (编号 -> 标准词, 不认识的结果词所在的行, 找不到对应照片的编号)。

    *** 写得不对的行不能悄悄跳过：那一对照片会被当成没有标签，定门限和算结果时都少了它，
        而人以为它算进去了。所以一律在报告里列出来。 ***
    """
    labels, bad_words, no_pair = {}, [], []
    f = folder / "labels.txt"
    if not f.exists():
        return labels, bad_words, no_pair
    lookup = {norm_key(k): k for k in pair_keys}
    for line in f.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        word = WORDS.get(parts[1].lower())
        if word is None:
            bad_words.append(line.strip())
            continue
        key = lookup.get(norm_key(parts[0]))
        if key is None:
            no_pair.append(parts[0])
            continue
        labels[key] = word
    return labels, bad_words, no_pair

# ======== 主流程 ======== #

def fit_model(rows, truth, sheets, direction, roi, folds=5):
    """在同样的特征上训练分类器，返回可以写进配置文件 "model" 一项的内容。"""
    order = sorted(set(sheets))
    if len(order) < 2:
        raise pc.PeelCheckError("只有一片料的照片，没法按料片分开做交叉验证")
    fold_of = {name: k % folds for k, name in enumerate(order)}
    oof = np.full(len(rows), np.nan)
    for k in range(folds):
        test = [i for i in range(len(rows)) if fold_of[sheets[i]] == k]
        train = [i for i in range(len(rows)) if fold_of[sheets[i]] != k]
        if not test:
            continue
        if len({truth[i] for i in train}) < 2:
            raise pc.PeelCheckError("样本太少，分不出几份来做交叉验证")
        m = pc.fit_logreg([rows[i] for i in train], [truth[i] for i in train])
        oof[test] = m.prob([rows[i] for i in test])
    thr = pc.pick_threshold(oof, truth)
    passed = sum(1 for p, y in zip(oof, truth) if y and p >= thr)
    if passed * 2 < sum(truth):
        # *** 这样的分类器放到机器上，起来了的也大多会被否决，机器就一直重吸 ***
        raise pc.PeelCheckError(f"交叉验证里起来了的 {int(sum(truth))} 对只有 {passed} 对过得了分数门限 {thr:.4f}："
                                "分类器分不开这两类，或者有标签标错了")
    out = pc.logreg_to_dict(pc.fit_logreg(rows, truth), thr, direction, roi)
    pc.logreg_from_dict(out, direction, roi)  # 报告里给出的内容必须是入口程序肯收的
    return out


def score_both(rows, truth, lim, model, direction, roi):
    """规则和分类器都通过才算成功时的统计。返回 (没起来却判成功, 起来了判成功, 起来了的总数)。"""
    m, thr = pc.logreg_from_dict(model, direction, roi)
    p = m.prob(rows) if rows else []
    ok = [pc.decide(f, lim)[0] == "success" and bool(q >= thr) for f, q in zip(rows, p)]
    return (sum(1 for o, y in zip(ok, truth) if o and not y), sum(1 for o, y in zip(ok, truth) if o and y), int(sum(truth)))


class _NoModel(Exception):
    """按直带判断时不训练分类器：用它跳过那一段，不当成警告。"""


def main():
    console_safe()
    ap = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--direction", choices=pc.DIRECTIONS, default="any")
    ap.add_argument("--band", action="store_true")
    ap.add_argument("--band-angles", type=float, nargs=2, metavar=("MIN", "MAX"))
    ap.add_argument("--band-len", type=int)
    ap.add_argument("--band-width", type=int, nargs=2, metavar=("MIN", "MAX"))
    ap.add_argument("--band-kind", choices=pc.BAND_KINDS)
    ap.add_argument("--band-score", type=float)
    args = ap.parse_args()
    if not args.folder:
        sys.exit(__doc__)
    # *** 写了任何一个直带参数都算打开了按直带判断：用 is not None 判断，写 0 也算写了，交给后面的检查去拒绝 ***
    band = None
    given = (args.band_angles, args.band_len, args.band_width, args.band_kind, args.band_score)
    if args.band or any(v is not None for v in given):
        over = {}
        if args.band_angles is not None:
            over.update(angle_min=args.band_angles[0], angle_max=args.band_angles[1])
        if args.band_len is not None:
            over.update(min_len=args.band_len)
        if args.band_width is not None:
            over.update(width_min=args.band_width[0], width_max=args.band_width[1])
        if args.band_kind is not None:
            over.update(kind=args.band_kind)
        band = pc.Band(**over)
    if args.band_score is None:
        args.band_score = BAND_SCORE_PROVISIONAL
    # 配置文件名里带着方向和判断方式：两种方式的配置不会互相覆盖，也不会被认错。
    cfg_name = f"_config_{args.direction}{'_band' if band is not None else ''}.json"
    folder = Path(args.folder).resolve()
    stale = folder.parent / f"{folder.name}{cfg_name}"

    def drop_stale():
        # 上一次运行留下的同一方向、同一种判断方式的配置：这一次不管因为什么定不出门限，都不能让旧的那份留着被拿去用。
        if stale.exists():
            stale.unlink()

    roi_file = folder / "roi.json"
    if not roi_file.exists():
        drop_stale()
        sys.exit(f"找不到 {roi_file}：请先对一张照片运行 pick_roi.py")
    try:
        r = json.loads(roi_file.read_text(encoding="utf-8"))
        roi = pc.Roi(int(round(r["x"])), int(round(r["y"])), int(round(r["w"])), int(round(r["h"])),
                     float(r["corner_x"]), float(r["corner_y"]))
    except (ValueError, KeyError, TypeError) as e:
        # 框读不出来：旧的配置是按旧的框定的，不能留着。
        drop_stale()
        sys.exit(f"{roi_file} 不可用（{type(e).__name__}: {e}）：请重新运行 pick_roi.py")
    if band is not None:
        try:
            pc.validate_band(band, roi)
            pc.validate_limits(pc.Limits(ok_band_score=args.band_score))
            if not args.band_score > 0:
                raise pc.PeelCheckError("--band-score 必须大于 0")
        except pc.PeelCheckError as e:
            # 只是这一次命令行写错了：不动已有的配置。
            sys.exit(f"直带的参数不可用：{e}")
    drop_stale()
    found = find_pairs(folder)
    pairs, incomplete, unknown, dropped = found["pairs"], found["incomplete"], found["unknown"], found["dropped"]
    labels, bad_words, no_pair = read_labels(folder, pairs)
    labels.update(found["labels"])  # 文件名里写了结果的，以文件名为准
    crops = folder.parent / f"{folder.name}_crops"
    crops.mkdir(exist_ok=True)
    # 上一次运行或者之前标的框留下的裁剪图不能留着，否则会和这次的裁剪图混在一起。
    for old in crops.glob("*.png"):
        old.unlink()

    # ======== 逐对测量 ======== #

    L = []
    L.append(f"python {platform.python_version()}  numpy {np.__version__}  opencv {cv2.__version__}  {platform.system()}")
    L.append(f"文件夹 {folder.name}：完整的照片对 {len(pairs)} 个，缺一张的 {sorted(incomplete)}，标签 {len(labels)} 条")
    L.append(f"框 (roi.json) {r}")
    # 只算变亮时，新出现的过曝亮点正是被提起的膜的反光，属于信号，不能再当“反光太多”拒绝。
    lim = pc.Limits(max_glare_frac=1.0) if args.direction == "brighter" else pc.Limits()
    L.append(f"统计的变化方向 --direction {args.direction}（any = 变亮变暗都算，brighter = 只算变亮，darker = 只算变暗）")
    if band is not None:
        lim = dataclasses.replace(lim, ok_band_score=args.band_score)
        L.append(f"按直带判断 --band：{dataclasses.asdict(band)}")
        L.append(f"*** 定出门限之前，“程序判断”一列用的是暂定的直带门限 {args.band_score}：只供参考，不能用于现场 ***")
    if unknown:
        L.append(f"这些文件名里的结果词不认识（labels.txt 里有对应条目就用它，否则按没有标签处理）：{unknown}")
    if bad_words:
        L.append(f"*** labels.txt 里这些行的结果词不认识（能用的是 ok / fail / partial / unclear，或 起来 / 没起 / 一点 / 看不出），"
                 f"这些行没有被使用：{bad_words} ***")
    if no_pair:
        L.append(f"*** labels.txt 里这些编号找不到对应的照片对，没有被使用：{no_pair} ***")
    for name, why in dropped:
        L.append(f"*** 没有使用文件 {name}：{why}。请改名或删掉多余的那个 ***")
    L.append(f"{'暂定门限（直带那一项是暂定的）' if band is not None else '默认门限'} {lim.to_dict()}")
    L.append("")
    L.append("各列含义：面积 = 框内发生变化的像素占比；强度 = 这些像素的平均变化量（灰度级）；成块 = 最大的一块占全部变化的比例；")
    L.append("          离角 = 这一块到角点的距离 / 框对角线；反光 = 新出现的过曝像素占比；看不清 = 前后都过曝的像素占比；")
    L.append("          被挡 = 只算一个方向时，朝反方向明显变化的像素占比（多半是吸嘴挡住了膜）；")
    L.append("          光照 = 起膜后/起膜前的亮度比；区域 = 最大那一块在整图里的像素面积和位置（左上角 x,y 及宽高，单位像素）")
    if band is not None:
        L.append("          直带 = 吸后图框内直带的分数 / 吸前图同一个框里的分数（后者应当很低）")
    L.append("")
    head = (f"{pad('编号', 6)} {pad('人工标签', 10)} {pad('程序判断', 8)} {pad('面积', 6)} {pad('强度', 6)} {pad('成块', 7)} {pad('离角', 6)} {pad('反光', 6)} "
            f"{pad('看不清', 6)} {pad('被挡', 6)} {pad('光照', 5)}  {pad('区域面积', 8)} {pad('区域 x,y,宽,高', 20)}  照片尺寸/框内亮度(前)/(后)  原因")
    L.append(head)
    rows, truth, hard, keys, sheet_of = [], [], [], [], []
    measured = 0
    for key, p in pairs.items():
        try:
            b, a = imread(p["before"]), imread(p["after"])
        except Unreadable as e:
            L.append(f"{key:>6} 跳过：读不了 {e}")
            continue
        if "image_w" in r and (b.shape[1], b.shape[0]) != (r["image_w"], r["image_h"]):
            L.append(f"{key:>6} 跳过：照片是 {b.shape[1]}x{b.shape[0]}，而框是在 "
                     f"{r['image_w']}x{r['image_h']} 的照片上标的：请重新运行 pick_roi.py")
            continue
        if b.shape != a.shape:
            L.append(f"{key:>6} 跳过：起膜前 {b.shape} 和起膜后 {a.shape} 尺寸不同")
            continue
        try:
            f = pc.features(b, a, roi, direction=args.direction, band=band)
        except pc.PeelCheckError as e:
            L.append(f"{key:>6} 跳过：{e}")
            continue
        res, why = pc.decide(f, lim)
        lab = labels.get(key, "-")
        cb, ca = roi.cut(b), roi.cut(a)
        L.append(
            f"{key:>6} {pad(LABEL_CN.get(lab, lab), 10)} {pad(RESULT_CN[res], 8)} {f.changed_frac:6.3f} {f.mean_delta:6.1f} {f.compactness:7.3f} "
            f"{f.corner_dist:6.3f} {f.glare_frac:6.3f} {f.blind_frac:6.3f} {f.hidden_frac:6.3f} {f.gain:5.2f}{'' if f.gain_known else '?'}  "
            f"{f.blob_area_px:>8} {f'{f.blob_x},{f.blob_y},{f.blob_w},{f.blob_h}':>20}  "
            f"{b.shape} {cb.mean():.0f} {ca.mean():.0f}  "
            + (f"直带 {f.band_score:.2f}/{f.band_before:.2f}  " if band is not None else "") + why
        )
        measured += 1
        imwrite(crops / f"{key}_before.png", cb)
        imwrite(crops / f"{key}_after.png", ca)
        if lab in ("ok", "fail", "partial"):
            rows.append(f)
            truth.append(lab == "ok")
            # "partial" 不算成功，但也不算肯定失败。
            hard.append(lab == "fail")
            keys.append(key)
            sheet_of.append(p["sheet"])

    # ======== 统计与拟合门限 ======== #

    L.append("")
    L.append("光照一列带 ? ：框周围太暗或太亮，量不出光照变化，没有做亮度补偿")
    if measured == 0:
        L.append("没有一对照片能测：原因见上面各行的“跳过”")
    elif rows:
        n = len(rows)
        L.append(f"有标签的照片对：起来了 {sum(truth)}，未成功 {n - sum(truth)}（没起来 {sum(hard)} + 只起来一点 {n - sum(truth) - sum(hard)}）")
        L.append(f"用{'暂定' if band is not None else '默认'}门限判断全部有标签的照片对"
                 f"{'（只供参考，不是交付程序的结果）' if band is not None else ''}：{fmt_score(pc.score(rows, truth, lim))}")
        for name in pc.FEATURE_NAMES + ("blind_frac",) + (("band_score", "band_before") if band is not None else ()):
            ok = [getattr(x, name) for x, y in zip(rows, truth) if y]
            no = [getattr(x, name) for x, y in zip(rows, truth) if not y]
            fmt = lambda v: f"最小 {min(v):.3f} 中位 {float(np.median(v)):.3f} 最大 {max(v):.3f}" if v else "无"
            L.append(f"  {pad(FEATURE_CN[name], 8)}：起来了 [{fmt(ok)}]   未成功 [{fmt(no)}]")
        # 这些样本决定了门限的位置，值得打开它们的裁剪图看一看。
        by_area = sorted(range(n), key=lambda i: rows[i].changed_frac)
        if band is None:
            L.append(f"标为“起来了”里变化面积最小的几对（请打开它们的裁剪图看看）：{[keys[i] for i in by_area if truth[i]][:3]}")
            L.append(f"标为未成功里变化面积最大的几对（请打开它们的裁剪图看看）：{[keys[i] for i in reversed(by_area) if not truth[i]][:3]}")
        else:
            # 按直带判断时，决定门限位置的是直带分数最低的成功样本和最高的未成功样本。
            by_band = sorted(range(n), key=lambda i: rows[i].band_score)
            L.append(f"标为“起来了”里直带分数最低的几对（请打开它们的裁剪图看看）：{[keys[i] for i in by_band if truth[i]][:3]}")
            L.append(f"标为未成功里直带分数最高的几对（请打开它们的裁剪图看看）：{[keys[i] for i in reversed(by_band) if not truth[i]][:3]}")
            moved = [rows[i].changed_frac for i in range(n) if hard[i]]
            if moved and float(np.median(moved)) > pc.BAND_MAX_FAIL_AREA:
                L.append(f"注意：标为“没起来”的照片对，变化面积的中位数是 {float(np.median(moved)):.3f}，变化很明显。"
                         "膜分离过、又脱落贴回去的应当标“一点”，完全没分离的才标“没起”。这只影响 NG 的原因写哪一种，不影响 OK / NG")

        # 按直带判断时不自动挑“标签可疑”的样本：这时用的门限还是暂定的，拿它去怀疑标签没有依据。
        odd = pc.suspect_labels(rows, truth, lim) if band is None else []
        odd_ok = [i for i in odd if truth[i]]
        odd_no = [i for i in odd if not truth[i]]
        drop = set()
        if odd:
            L.append(f"请核对这些标签（照片和标签对不上）：{[keys[i] for i in odd]}")
        # 少数几个不一致的是按错了键，从拟合中排除。不一致的很多时，说明方法看不到
        # 操作员看到的东西；这时把它们排除，恰好会把这个问题掩盖掉，所以一个都不排除。
        for grp, total, name in ((odd_ok, sum(truth), "起来了"), (odd_no, n - sum(truth), "未成功")):
            if grp and len(grp) <= max(1, total // 10):
                drop.update(grp)
            elif grp:
                L.append(f"  标为“{name}”的 {total} 对里有 {len(grp)} 对和照片对不上：太多了，不像是按错键。"
                         "可能是照片上本来就看不出起膜（看“看不清”一列）。这些样本没有被排除。")
        # *** 按料片划分，不按照片划分：同一片料的几次吸共用同一张“还没吸”的照片，
        #     拆到两边的话，验证用的样本就不是定门限时没见过的了 ***
        fit_all, hold_i, want, last = [], [], n * 0.7, None
        for i in range(n):
            if len(fit_all) < want or (not hold_i and sheet_of[i] == last):
                fit_all.append(i)
                last = sheet_of[i]
            else:
                hold_i.append(i)
        # *** 标签可疑的照片对只从“定门限”的那部分里拿掉；检验的那部分一对都不拿掉。
        #     被怀疑的恰恰是最可能判错的那些，拿掉它们再报结果，等于把错的先藏起来。 ***
        fit_i = [i for i in fit_all if i not in drop]
        held_odd = [keys[i] for i in hold_i if i in odd]
        pick = lambda idx: ([rows[i] for i in idx], [truth[i] for i in idx])
        try:
            fit = pc.fit_limits if band is None else pc.fit_band_limit
            fitted = fit(*pick(fit_i), hard_fail=[hard[i] for i in fit_i], base=lim)
            L.append(f"由前 {len(fit_i)} 对有标签的照片定出的门限（{len(set(sheet_of[i] for i in fit_i))} 片料）{fitted.to_dict()}")
            # 配置文件是 JSON：这一行可以原样粘贴到 lift_check 配置的 "limits" 后面。
            # *** 不能四舍五入：门限是卡在某一对照片的数值上的，舍掉几位小数就可能把那一对放过去 ***
            L.append("  粘贴到配置文件用（JSON）： \"limits\": " + json.dumps(fitted.to_dict()))
            L.append(f"  在这同一批照片上的结果（偏乐观，不能对外报）：{fmt_score(pc.score(*pick(fit_i), fitted))}")
            hr, ht = pick(hold_i)
            L.append(f"  在最后 {len(hold_i)} 对没参与定门限的照片上的结果（{len(set(sheet_of[i] for i in hold_i))} 片料，"
                     f"和定门限的料片不重复；起来了 {sum(ht)}，未成功 {len(ht) - sum(ht)}）："
                     f"{fmt_score(pc.score(hr, ht, fitted))}")
            if held_odd:
                L.append(f"  其中标签和照片对不上的 {held_odd} 也算在这一行里，没有排除")
            L.append("  对外只能引用上面“没参与定门限”的那一行结果，并且要同时说明样本数")
            warned = False
            if band is not None:
                # 脱落的样本（标“一点”的）才是直带门限要拦的；没分离的膜分数本来就接近 0，拦住它们不说明问题。
                drop_fit = sum(1 for i in fit_i if not truth[i] and not hard[i])
                drop_hold = sum(1 for i in hold_i if not truth[i] and not hard[i])
                L.append(f"  脱落的样本（标“一点”的）：定门限用了 {drop_fit} 对，检验用了 {drop_hold} 对。"
                         + (f"检验的 {drop_hold} 对里没有误放，只能说明误放率大约不超过 {min(1.0, 3.0 / drop_hold):.0%}"
                            if drop_hold and pc.score(hr, ht, fitted)["false_success"] == 0 else ""))
                if drop_hold < BAND_MIN_HELD_DROPPED:
                    warned = True
                    L.append(f"  *** 没参与定门限的照片里脱落的样本只有 {drop_hold} 对（至少要 {BAND_MIN_HELD_DROPPED} 对）："
                             "这组门限拦不拦得住脱落的膜没有经过检验。多拍一些脱落的（标“一点”）再定 ***")
            if pc.score(hr, ht, fitted)["false_success"] > 0:
                warned = True
                L.append("  *** 没参与定门限的照片里，有未成功的被判成了成功：这组门限不能用。"
                         "先看这些照片对的裁剪图：是标签错了，还是门限确实拦不住 ***")
            if not hr or sum(ht) == 0 or sum(ht) == len(ht):
                warned = True
                L.append("  *** 没参与定门限的照片里缺少起来了的或未成功的：这组门限没有经过检验。"
                         "多拍几片料（每片料的照片只能全在一边）再定 ***")
            # 起来了的样本有多少过得了定出来的门限：太少说明门限被个别样本顶高了。
            ok_all = [i for i in range(n) if truth[i]]
            ok_pass = sum(1 for i in ok_all if pc.decide(rows[i], fitted)[0] == "success")
            if ok_pass < 0.8 * len(ok_all):
                warned = True
                top_bad = [keys[i] for i in reversed(by_area) if not truth[i] and i in fit_i][:5]
                if band is not None:
                    top_bad = [keys[i] for i in reversed(by_band) if not truth[i] and i in fit_i][:5]
                L.append(f"  *** 这组门限会让很多起来了的也判 NG：全部 {len(ok_all)} 对起来了的只有 {ok_pass} 对判成功。"
                         f"多半是有起来了的被标成了未成功，把门限顶高了。先核对这几对的标签：{top_bad} ***")
            # 标为起来了、变化面积却远小于其他起来了的：会把面积门限拉得很低，没起来的就可能被放过去。
            ok_areas = sorted(rows[i].changed_frac for i in fit_i if truth[i])
            if band is None and fitted.ok_changed_frac < 0.25 * float(np.median(ok_areas)):
                warned = True
                low = [keys[i] for i in by_area if truth[i] and i in fit_i][:5]
                L.append(f"  *** 面积门限 {fitted.ok_changed_frac:.4f} 远低于起来了的样本的中位面积 {float(np.median(ok_areas)):.4f}："
                         f"多半是有没起来的被标成了起来了，这样的门限会把没起来的放过去。先核对这几对的标签：{low} ***")
            # 规则 + 分类器：分类器训练不出来、或者不可用时，只是不给出 model 那一行，规则照常可用。
            try:
                if band is not None:
                    raise _NoModel()
                model = fit_model(*pick(fit_i), [sheet_of[i] for i in fit_i], args.direction, roi)
                L.append(f"分类器（逻辑回归，特征 {list(pc.FEATURE_NAMES)}）：用同样的 {len(fit_i)} 对训练，"
                         f"分数门限 {model['threshold']:.4f}（交叉验证定出）")
                L.append("  粘贴到配置文件用（JSON）： \"model\": " + json.dumps(model))
                rules_ok = sum(1 for f, y in zip(hr, ht) if y and pc.decide(f, fitted)[0] == "success")
                fs, ok_n, total = score_both(hr, ht, fitted, model, args.direction, roi)
                L.append(f"  规则 + 分类器（两者都通过才算成功）在没参与定门限的 {len(hold_i)} 对上："
                         f"没起来却判成功 {fs}；起来了的 {total} 对里判成功 {ok_n}（只用规则时 {rules_ok}）")
                L.append("  分类器只会把规则的“成功”改成“不确定”，所以加上它之后误放不会变多，多吸的次数可能变多")
                if fs > 0:
                    warned = True
                if rules_ok - ok_n > max(2, 0.15 * total):
                    L.append(f"  *** 加上分类器后，起来了的少判成功 {rules_ok - ok_n} 对：多吸的代价不小。"
                             "除非只用规则时有没起来的被放过去，否则配置里不要写 model ***")
                    model = None
            except _NoModel:
                L.append("按直带判断时不用分类器（它的特征里没有直带），配置里没有 model 一项")
                model = None
            except pc.PeelCheckError as e:
                L.append(f"*** 没有给出分类器：{e}。配置里不要写 model，只用规则 ***")
                model = None
            # 一份完整的配置：门限、方向、框是配套的，分开抄容易把不同方向、不同框的结果混在一起。
            # calib 记下这组门限是在哪个方向、哪个框下定的，入口程序会核对。
            # roi 只取入口程序认识的那几项，数值用已经读出来的：roi.json 里多写的东西不带过去。
            roi_out = {"x": roi.x, "y": roi.y, "w": roi.w, "h": roi.h, "corner_x": roi.corner_x, "corner_y": roi.corner_y}
            roi_out.update({k: r[k] for k in ("image_w", "image_h", "channels") if k in r})
            config = {"roi": roi_out, "direction": args.direction, "limits": fitted.to_dict(),
                      "calib": {"direction": args.direction, "roi": pc.roi_key(roi)}}
            if model is not None:
                config["model"] = model
            if band is not None:
                config["band"] = pc.band_to_dict(band)
                config["calib"]["band"] = pc.band_to_dict(band)
                L.append("  粘贴到配置文件用（JSON）： \"band\": " + json.dumps(config["band"]))
            cfg_out = folder.parent / f"{folder.name}{cfg_name}"
            if warned:
                # *** 有警告的门限不写成配置文件：文件一旦在那里，就可能被直接拿去用 ***
                L.append("*** 上面有警告，没有生成配置文件。解决警告（多半是核对标签）后重新运行 ***")
            else:
                cfg_out.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
                try:
                    import lift_check

                    lift_check.load_config(cfg_out)  # 写出去的配置必须是入口程序肯收的
                    L.append(f"完整的配置已写到 {cfg_out.name}（方向 {args.direction}，"
                             f"{'按直带判断' if band is not None else ('带' if model is not None else '不带') + '分类器'}）。"
                             "可以直接拿去当这个工位的配置文件")
                except Exception as e:
                    cfg_out.unlink()
                    L.append(f"*** 生成的配置入口程序不肯收（{type(e).__name__}: {e}），没有保留。请保存这份报告 ***")
        except pc.PeelCheckError as e:
            if band is not None:
                L.append(f"*** 没有定门限：{e}（按前 70% 有标签的照片对统计，所以每类总共要约 30 对）。"
                         "没有门限就没有可用的配置。补拍照片或核对标签后重新运行；"
                         "暂定的直带门限不能手抄进配置拿去现场用 ***")
            else:
                L.append(f"*** 没有定门限：{e}（按前 70% 有标签的照片对统计，所以每类总共要约 30 对）。"
                         "没有门限就没有可用的配置：默认门限下起来了的也会判成不确定。"
                         "补拍照片，或者照着上面各列的数值手动写 limits。这种情况下也没有分类器 ***")
    else:
        L.append("没有带标签的照片对：只有测量值")

    # ======== 写报告 ======== #

    out = folder.parent / f"{folder.name}_report.txt"
    out.write_text("\n".join(L) + "\n", encoding="utf-8-sig")  # 带 BOM：Windows 记事本和 Excel 才不会乱码
    print("\n".join(L))
    print("\n报告已保存：", out, "  膜角裁剪图在：", crops)


if __name__ == "__main__":
    main()
