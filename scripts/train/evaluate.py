# -*- coding: utf-8 -*-
"""Compare several methods on the same test set and write a report.

    python evaluate.py --index index.csv --roi roi.json --out report.txt --test-days 1
                       --direction <any|brighter|darker> [--scores cnn_scores.json ...]
                       [--band ...] [--no-gain] [--sources onsite,sequence]

Methods: the rules, logistic regression on the same features, both together, and one row per
--scores file (for example a fine-tuned ResNet-18 from train_cnn.py).

*** Limits are set on the training set only (for trained models from cross-validated     ***
*** scores) and used unchanged on the test set, which takes part in no choice.           ***
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset as ds  # noqa: E402

pc = ds.pc

# ======== 统计 ======== #

def upper_bound(n_not_lifted: int, confidence: float = 0.95) -> float:
    """n 个没起来的样本里 0 次误放时，真实误放率的置信上限：1 - (1 - confidence) ** (1 / n)。

    例如 n = 30 时约为 0.095：只能说误放率低于 9.5%，不能说是 0。
    """
    if n_not_lifted < 1:
        raise ValueError("没有“没起来”的样本，无法给出误放率的上限")
    return 1.0 - (1.0 - confidence) ** (1.0 / n_not_lifted)


def tally(ids: list[str], lifted: list[bool], decisions: list[str]) -> dict:
    """统计一种方法在测试集上的结果。"""
    if not (len(ids) == len(lifted) == len(decisions)):
        raise ValueError("编号、标签、判断结果的个数不一致")
    bad = [d for d in decisions if d not in ("ok", "ng", "unsure")]
    if bad:
        raise ValueError(f"判断结果只能是 ok / ng / unsure，收到了 {bad[0]!r}")
    fa = [i for i, y, d in zip(ids, lifted, decisions) if not y and d == "ok"]
    miss = [i for i, y, d in zip(ids, lifted, decisions) if y and d != "ok"]
    n_not = sum(1 for y in lifted if not y)
    out = {
        "n": len(ids), "n_lifted": len(ids) - n_not, "n_not_lifted": n_not,
        "false_accept": len(fa), "missed": len(miss), "unsure": decisions.count("unsure"),
        "false_accept_ids": fa, "missed_ids": miss,
        # 只有 0 次误放时才给上限；有误放时直接看误放数
        "upper_bound": upper_bound(n_not) if not fa and n_not else None,
    }
    return out


def by_threshold(scores: list[float], thr: float) -> list[str]:
    """分数不低于门限判 ok，否则 ng。"""
    return ["ok" if s >= thr else "ng" for s in scores]


# ======== 各个方法 ======== #

def base_limits(direction: str):
    """和标定工具 run_folder.py 相同的起点门限。

    只算变亮时，新出现的过曝亮点正是被提起的膜的反光，属于信号，不能再当“反光太多”拒绝。
    """
    return pc.Limits(max_glare_frac=1.0) if direction == "brighter" else pc.Limits()


def rules_method(f_train, y_train, f_test, hard_fail_train, base, band=None):
    """规则。返回（测试集的判断, 说明, 用到的门限）。

    band 给了就是按直带判断：门限定不出来时抛 PeelCheckError（这种方式没有可用的默认门限）。
    """
    note = "门限由训练集确定"
    if band is not None:
        lim = pc.fit_band_limit(f_train, y_train, base=base, hard_fail=hard_fail_train)
        note = f"直带门限 {lim.ok_band_score:.3f}，由训练集确定"
        word = {"success": "ok", "fail": "ng", "unsure": "unsure"}
        return [word[pc.decide(f, lim)[0]] for f in f_test], note, lim
    try:
        lim = pc.fit_limits(f_train, y_train, base=base, hard_fail=hard_fail_train)
    except pc.PeelCheckError as e:
        lim, note = base, f"*** 训练集定不出门限（{e}），用的是默认门限 ***"
    word = {"success": "ok", "fail": "ng", "unsure": "unsure"}
    return [word[pc.decide(f, lim)[0]] for f in f_test], note, lim


def logreg_method(f_train, y_train, groups_train, f_test, folds: int, seed: int = 0):
    """逻辑回归。门限用训练集内按料片交叉验证的分数来定。返回（测试集的分数, 门限, 说明）。"""
    cv = [0.0] * len(f_train)
    for tr, va in ds.group_kfold(groups_train, folds, seed):
        m = pc.fit_logreg([f_train[i] for i in tr], [y_train[i] for i in tr])
        for i, p in zip(va, m.prob([f_train[i] for i in va])):
            cv[i] = float(p)
    thr = pc.pick_threshold(cv, y_train)
    model = pc.fit_logreg(f_train, y_train)
    return [float(p) for p in model.prob(f_test)], thr, f"门限 {thr:.4f}（训练集 {folds} 折交叉验证）"


def scores_method(path, train_ids, y_train, test_ids, fingerprint):
    """读 train_cnn.py 输出的分数。返回（方法名, 测试集的分数, 门限, 说明）。
    定不出门限时门限为 None，说明里是原因。

    *** 分数文件必须和现在的清单、框、划分完全一致：否则训练和评估用的不是同一份数据 ***
    fingerprint 可以是一个指纹，也可以是 {"pair": 指纹, "after": 指纹}：按分数文件里记的输入方式取对应的那个
    （只看吸后图的网络不做光照补偿，它的指纹和 --no-gain 加没加无关）。
    """
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise ValueError(f"分数文件 {path} 读不了（{type(e).__name__}）：训练是否中途被打断？请重新训练。") from None
    for k in ("method", "train_cv", "test", "fingerprint"):
        if k not in d:
            raise ValueError(f"分数文件 {path} 里没有 {k!r} 这一项：不是 train_cnn.py 完整写出的文件")
    if set(d["train_cv"]) != set(train_ids) or set(d["test"]) != set(test_ids):
        raise ValueError(f"分数文件 {path} 里的样本和现在的训练/测试划分不一致（--test-days、--sources 是否相同？清单是否改过？）")
    kind = d.get("input", "pair")
    if isinstance(fingerprint, dict):
        if kind not in fingerprint:
            raise ValueError(f"分数文件 {path} 里记的输入方式是 {kind!r}，这一版程序不认识")
        fingerprint = fingerprint[kind]
    if d["fingerprint"] != fingerprint:
        raise ValueError(f"分数文件 {path} 是用另一份清单或另一个框训练出来的（训练之后改过标签、料片编号、日期、照片或 roi.json？"
                         + ("" if kind == "after" else "或者 --no-gain 一边加了一边没加？") + "）。请重新训练。")
    for v in list(d["train_cv"].values()) + list(d["test"].values()):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
            raise ValueError(f"分数文件 {path} 里有不是 0 到 1 之间的分数（{v!r}）：训练多半出了问题，请重新训练")
    try:
        thr = pc.pick_threshold([d["train_cv"][i] for i in train_ids], y_train)
    except pc.PeelCheckError as e:
        return d["method"], [], None, f"定不出门限：{e}"
    note = f"门限 {thr:.4f}（训练集交叉验证）"
    if kind == "after":
        note += "；只看吸后一张图"
    if not d.get("pretrained", True):
        note += "；*** 没有用预训练参数 ***"
    return d["method"], [d["test"][i] for i in test_ids], thr, note


def blocked_by_guards(f, lim) -> bool:
    """检测程序的保护判断是否拦下这一对（过曝太多、光照变化太大、框被挡住、整个框都变了、
    框里两张都是白的又没有变化、量不出光照）。

    做法：把“面积、强度、形状、位置”这四条成功门限放到不可能不满足，其余门限不动。
    这时 decide 只在保护判断命中时才返回 unsure。用的是检测程序自己的判断，不在这里再抄一遍。
    """
    if lim.ok_band_score > 0:
        # 按直带判断时，unsure 只来自两道保护（吸后图过曝太多、吸前图里就有直带），直接看结果。
        return pc.decide(f, lim)[0] == "unsure"
    wide = dataclasses.replace(lim, ok_changed_frac=0.0, ok_mean_delta=0.0, ok_compactness=0.0, ok_corner_dist=float("inf"))
    return pc.decide(f, wide)[0] == "unsure"



# ======== 报告 ======== #

KIND_CN = {"partial": "脱落或只起一点（partial）", "fail": "没分离（fail）"}


TODO_LINE = "还没有做：数据量曲线、抗干扰测试、多个随机种子的平均值和范围。"


def report_text(header: list[str], results: list[tuple[str, dict, str]], failed=(), footer=(), kinds=None,
                tail: str = TODO_LINE) -> str:
    """results：[(方法名, tally 的结果, 说明)]；failed：[(方法名, 没有结果的原因)]。

    kinds：{编号: 标签}，给了就把误放的样本按标签分开数（脱落的和没分离的各几个）。
    tail：报告最后一行（还没做的部分）。
    """
    lines = list(header) + [""]
    lines.append(f"{'方法':<22}{'误放':>6}{'漏判':>6}{'拿不准':>8}   误放率 95% 上限（0 次误放时）")
    for name, t, _ in results:
        ub = f"{t['upper_bound'] * 100:.1f}%" if t["upper_bound"] is not None else "不适用"
        lines.append(f"{name:<22}{t['false_accept']:>6}{t['missed']:>6}{t['unsure']:>8}   {ub}")
    # *** 没有结果的方法也要写进报告：否则表里少一行，看的人不知道它是没跑还是失败了 ***
    for name, why in failed:
        lines.append(f"{name:<22}  没有结果：{why}")
    lines += ["", "误放 = 没成功却判成成功（危险）；漏判 = 成功了却没有判成成功（多吸一次）；",
              "没成功包括两种：膜没分离（fail）；膜分离过但从吸嘴上脱落了，或只起了一点（partial）。",
              "拿不准 = 方法自己说无法判断（现场按没成功处理，已计入漏判或正确拒绝）。",
              "“保护+”开头的方法 = 先过检测程序的保护判断，被拦下的算拿不准，其余由该方法判断。",
              "  保护判断：不按直带判断时是过曝、光照变化、遮挡；按直带判断时是吸后图过曝太多、吸前图里就有直带。", ""]
    lines += list(footer) + [""]
    for name, t, note in results:
        lines.append(f"[{name}] {note}")
        lines.append(f"    误放的样本：{', '.join(t['false_accept_ids']) or '无'}")
        if kinds and t["false_accept_ids"]:
            lines.append("    误放按标签分：" + "，".join(
                f"{KIND_CN.get(k, k)} {sum(1 for i in t['false_accept_ids'] if kinds.get(i) == k)}" for k in ("partial", "fail")))
        lines.append(f"    漏判的样本：{', '.join(t['missed_ids']) or '无'}")
    lines += ["", tail]
    return "\n".join(lines) + "\n"


def add_band_options(p) -> None:
    """按直带判断的工位用的选项：和工位配置文件里的 band 写得一样。cv_trial.py 也用这一组。"""
    p.add_argument("--band", action="store_true", help="“规则”一行按直带判断（工位配置文件里有 band 时）")
    p.add_argument("--band-angles", type=float, nargs=2, metavar=("MIN", "MAX"))
    p.add_argument("--band-len", type=int)
    p.add_argument("--band-width", type=int, nargs=2, metavar=("MIN", "MAX"))
    p.add_argument("--band-kind", choices=pc.BAND_KINDS)


def band_from_args(args):
    """命令行里写了 --band 或任何一个直带参数时返回 pc.Band，否则返回 None。"""
    given = (args.band_angles, args.band_len, args.band_width, args.band_kind)
    if not (args.band or any(v is not None for v in given)):
        return None
    over = {}
    if args.band_angles is not None:
        over.update(angle_min=args.band_angles[0], angle_max=args.band_angles[1])
    if args.band_len is not None:
        over.update(min_len=args.band_len)
    if args.band_width is not None:
        over.update(width_min=args.band_width[0], width_max=args.band_width[1])
    if args.band_kind is not None:
        over.update(kind=args.band_kind)
    return pc.Band(**over)


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description="几种方法在同一个测试集上的对比")
    p.add_argument("--index", required=True)
    p.add_argument("--roi", required=True, help="图像网络训练时用的框（和 train_cnn.py 的 --roi 是同一个文件）")
    p.add_argument("--rule-roi", help="规则、逻辑回归、保护判断用的框（工位配置文件里的框）。不写就和 --roi 相同")
    p.add_argument("--out", required=True, help="报告文件（文本）")
    p.add_argument("--test-days", type=int, default=1)
    p.add_argument("--direction", required=True, choices=pc.DIRECTIONS, help="和工位配置文件（A.json / B.json）里的 direction 相同")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--scores", action="append", default=[], help="train_cnn.py 输出的分数文件，可以给多个")
    add_band_options(p)
    p.add_argument("--no-gain", action="store_true", help="和 train_cnn.py 相同：不做光照补偿（机械手在画面里时必须加）")
    p.add_argument("--sources", help="只用这些标签来源的行，逗号分隔；和 train_cnn.py 写得一样")
    args = p.parse_args(argv)
    ds.console_safe()

    band = band_from_args(args)
    if band is not None and not args.no_gain:
        # *** 按直带判断时检测程序不做光照补偿；图像网络的输入也必须一样，否则两行比的不是同一种输入 ***
        raise SystemExit("--band 要和 --no-gain 一起用（train_cnn.py 训练时也要加 --no-gain）")

    unclear: list[dict] = []
    excluded: list[dict] = []
    try:
        sources = ds.parse_sources(args.sources)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    rows = ds.read_index(args.index, dropped=unclear, sources=sources, excluded=excluded)
    roi = ds.read_roi(args.roi)
    rule_roi = ds.read_roi(args.rule_roi) if args.rule_roi else roi
    if args.rule_roi and ds.roi_image_size(args.rule_roi) != ds.roi_image_size(args.roi):
        raise SystemExit("--rule-roi 和 --roi 是在不同尺寸的照片上标的：两个框必须来自同一种照片")
    if band is not None:
        try:
            pc.validate_band(band, rule_roi)
        except pc.PeelCheckError as e:
            raise SystemExit(f"直带的参数不可用：{e}") from None
    train, test = ds.split_by_date(rows, args.test_days)
    # 有的行没有填吸前图（只看吸后一张图训练时可以不填）：规则、逻辑回归、保护判断都要比较两张图，
    # 在这份清单上算不了。不拿“有吸前图的那一部分”来算：那样各个方法比的就不是同一个测试集了。
    no_before = [r["pair_id"] for r in rows if not r["before"]]
    feats, size = [], ds.roi_image_size(args.roi)
    for r in ([] if no_before else rows):
        b, a = ds.read_pair(r, size)
        try:
            feats.append(pc.features(b, a, rule_roi, direction=args.direction, band=band))
        except pc.PeelCheckError as e:
            raise SystemExit(f"清单里的 {r['pair_id']}：{e}") from None
    take = lambda idx, seq: [seq[i] for i in idx]
    lifted = [ds.is_lifted(r) for r in rows]
    ids = [r["pair_id"] for r in rows]
    y_tr, y_te = take(train, lifted), take(test, lifted)
    f_tr, f_te = ([], []) if no_before else (take(train, feats), take(test, feats))
    id_tr, id_te = take(train, ids), take(test, ids)
    if len(set(y_te)) < 2:
        raise SystemExit("测试集里只有一类样本，无法比较。请增加 --test-days 或补充数据。")

    groups = ds.sheet_groups(rows)
    results, failed = [], []
    base = base_limits(args.direction)
    hard_tr = [rows[i]["label"] == "fail" for i in train]
    guard_note = ""
    rule_name = "规则（直带）" if band is not None else "规则"
    lr_name = "逻辑回归（变化量）" if band is not None else "逻辑回归"
    blocked = None
    if no_before:
        why = f"清单里有 {len(no_before)} 行没有吸前图（例如 {', '.join(no_before[:3])}）：这个方法要比较吸前和吸后两张图"
        failed += [(rule_name, why), (lr_name, why)] + ([("规则+逻辑回归", why)] if band is None else [])
    else:
        rule_dec = None
        try:
            rule_dec, note, lim = rules_method(f_tr, y_tr, f_te, hard_tr, base, band)
            results.append((rule_name, tally(id_te, y_te, rule_dec), note))
        except pc.PeelCheckError as e:
            # 只有按直带判断时会到这里：定不出门限就没有这一行，保护判断只剩“吸后图过曝太多”这一道
            print(f"*** {rule_name} 没有结果：{e} ***")
            failed.append((rule_name, str(e)))
            lim = dataclasses.replace(base, ok_band_score=pc.LIMIT_RANGES["ok_band_score"][1])
            guard_note = "；*** 直带门限定不出来，保护判断只剩“吸后图过曝太多”一道，“吸前图里就有直带”这一道没有起作用 ***"
        blocked = [blocked_by_guards(f, lim) for f in f_te]
        guarded = lambda dec: ["unsure" if b else d for b, d in zip(blocked, dec)]
        try:
            lr_scores, thr, note = logreg_method(f_tr, y_tr, take(train, groups), f_te, args.folds)
            lr_dec = by_threshold(lr_scores, thr)
            results.append((lr_name, tally(id_te, y_te, lr_dec), note + ("；特征是四个变化量，不含直带" if band is not None else "")))
            if band is None:
                both = ["unsure" if r == "ok" and l != "ok" else r for r, l in zip(rule_dec, lr_dec)]
                results.append(("规则+逻辑回归", tally(id_te, y_te, both), "两者都判起来了才算；分类器否决的记为拿不准"))
        except (pc.PeelCheckError, ValueError) as e:
            print(f"*** {lr_name} 没有结果：{e} ***")
            failed += [(lr_name, str(e))] + ([("规则+逻辑回归", "逻辑回归没有结果")] if band is None else [])
    # 只看吸后图的网络不做光照补偿：它的指纹不随 --no-gain 变，这样两种输入的分数文件可以放进同一张表
    fp = {"pair": ds.fingerprint(rows, roi, fix_gain=not args.no_gain), "after": ds.fingerprint(rows, roi, fix_gain=False)}
    names = set()
    for path in args.scores:
        name, sc, thr, note = scores_method(path, id_tr, y_tr, id_te, fp)
        if name in names:
            raise SystemExit(f"--scores 里有两个文件的方法名都是 {name}：同一个文件给了两次？")
        names.add(name)
        if thr is None:
            print(f"*** {name} 没有结果：{note} ***")
            failed.append((name, note))
            continue
        dec = by_threshold(sc, thr)
        results.append((name, tally(id_te, y_te, dec), note))
        if blocked is None:
            failed.append(("保护+" + name, "清单里有的行没有吸前图，保护判断算不了"))
        else:
            results.append(("保护+" + name, tally(id_te, y_te, guarded(dec)),
                            note + f"；保护判断拦下 {sum(blocked)} 对" + guard_note))

    days = sorted({r["date"] for r in rows})
    n_groups = lambda idx: len({groups[i] for i in idx})
    not_lifted_sheets = len({groups[i] for i in test if not lifted[i]})
    header = [
        "起膜检测：几种方法在同一个测试集上的对比",
        f"清单：{args.index}",
        f"训练集：{len(train)} 对，{n_groups(train)} 片料，日期 {days[0]} 到 {days[-args.test_days - 1]}",
        f"测试集：{len(test)} 对，{n_groups(test)} 片料，日期 {days[-args.test_days]} 到 {days[-1]}；"
        f"成功的 {sum(y_te)} 对，没成功的 {len(y_te) - sum(y_te)} 对",
        f"平均每片料：训练集 {len(train) / n_groups(train):.1f} 对，测试集 {len(test) / n_groups(test):.1f} 对",
        f"方向：{args.direction}；吸前+吸后输入的图像网络{'不做' if args.no_gain else '做'}光照补偿"
        + (f"；按直带判断 {pc.band_to_dict(band)}" if band is not None else ""),
        f"框：图像网络 {pc.roi_key(roi)[:4]}；规则、逻辑回归、保护判断 {pc.roi_key(rule_roi)[:4]}"
        + ("" if rule_roi == roi else "（两个框不同：规则用的应是工位配置文件里的框）"),
        "测试集里没成功的：" + "，".join(f"{KIND_CN[k]} {sum(1 for i in test if rows[i]['label'] == k)} 对" for k in ("partial", "fail")),
        "标签来源（训练集 / 测试集）：" + "，".join(
            f"{s or '（空）'} {sum(1 for i in train if rows[i]['label_source'] == s)} / "
            f"{sum(1 for i in test if rows[i]['label_source'] == s)}"
            for s in sorted({r["label_source"] for r in rows})),
    ]
    if no_before:
        header.append(f"*** 清单里有 {len(no_before)} 行没有吸前图：规则、逻辑回归和保护判断在这份清单上没有结果；"
                      "能有结果的只有“只看吸后一张图”的图像网络（用 --scores 给出它的分数文件） ***")
        header.append("*** 没有吸前图的行只靠料片编号（sheet_id）分组：同一张料片拍的几张图，编号必须相同，"
                      "并且不同的日期不能重复使用同一个编号。编号写错（比如每张图一个编号）时，"
                      "同一张料片会被分到训练和验证两边，结果偏好，而且程序查不出来。请对照上面“平均每片料”的数核对 ***")
    if sources is not None:
        header.append(f"只用了这些标签来源（--sources）：{', '.join(sources)}；因此没有用的有 {len(excluded)} 对"
                      f"（其中标成 unclear 的 {sum(1 for r in excluded if r['label'] == 'unclear')} 对）。"
                      "*** 筛掉一部分样本之后，哪几天算测试集可能会变 ***")
    untrusted = sorted({rows[i]["label_source"] or "（空）" for i in test if rows[i]["label_source"] not in ds.TRUSTED_SOURCES})
    if untrusted:
        n_bad = sum(1 for i in test if rows[i]["label_source"] not in ds.TRUSTED_SOURCES)
        header.append(f"*** 测试集里有 {n_bad} 对的标签来源是 {untrusted}，不是现场记的（onsite）、按顺序推的（sequence）"
                      "或按固定顺序做出来的（staged）：事后看照片标的标签在照片看不清时是猜的，下面的结果不能对外引用。"
                      "加 --sources onsite,sequence,staged 可以只用可靠的来源（train_cnn.py 也要加） ***")
    if any(rows[i]["label_source"] == "staged" for i in test):
        header.append("测试集里有按固定顺序有意做出来的状态（staged）：标签可靠，但这些状态是人为做的，"
                      "和机器正常运行时自然出现的情况不一定完全一样；引用结果时要说明。")
    if any(rows[i]["label_source"] == "sequence" for i in test):
        header.append("测试集里有按拍摄顺序推出来的标签（sequence）：引用结果前要抽查过这些标签。")
    if unclear:
        test_dates = set(days[-args.test_days:])
        n_te = sum(1 for r in unclear if r["date"] in test_dates)
        header.append(f"*** 清单里有 {len(unclear)} 对标成了 unclear，没有参与训练和评估："
                      f"训练日期 {len(unclear) - n_te} 对，测试日期 {n_te} 对（{', '.join(r['pair_id'] for r in unclear[:20])}"
                      f"{' 等' if len(unclear) > 20 else ''}）。难判断的样本被排除后，下面的结果会偏好 ***")
    footer = [
        "*** 上限是按“每一对相互独立”算的。同一片料的几次吸" + ("拍的是同一张料片" if no_before else "共用一张吸前图")
        + "，并不独立，实际的上限更高。",
        f"    测试集里没成功的 {len(y_te) - sum(y_te)} 对来自 {not_lifted_sheets} 片料；"
        f"按料片数算，上限是 {upper_bound(not_lifted_sheets) * 100:.1f}% ***",
        "图像网络的门限是用交叉验证里的几个模型定的，用在另一个（全部训练集训练的）模型上，两者的分数不一定完全可比。",
        "每个分数文件（每个随机种子）单独一行。引用结果时要报全部种子，不能只挑最好的一行。",
        "测试集只能用来出一次最终结果。换方向、折数、测试天数、标签来源、直带参数、光照补偿反复重跑再挑结果，等于拿测试集调参。",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 带 BOM 的 UTF-8：记事本和 Excel 才能正确显示中文
    kinds = {r["pair_id"]: r["label"] for r in rows}
    out.write_text(report_text(header, results, failed, footer, kinds), encoding="utf-8-sig")
    print("报告已保存：", out)
    return out


def run() -> None:
    """命令行入口：清单或分数文件有问题时只说原因，不打出一长串报错。"""
    try:
        main()
    except (ValueError, pc.PeelCheckError) as e:
        raise SystemExit(f"没有出报告：{e}") from None


if __name__ == "__main__":
    run()
