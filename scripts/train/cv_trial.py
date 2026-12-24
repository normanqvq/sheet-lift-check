# -*- coding: utf-8 -*-
"""Cross-validation by sheet, for when there is only one day of pictures.

    python cv_trial.py --index index.csv --roi roi.json --out out --direction any
                       [--rule-roi rule_roi.json] [--band ...] [--no-gain] [--input pair|after]
                       [--folds 5] [--inner-folds 4] [--seed 0]
                       [--train-sheets N] [--shuffle-labels] [--no-network]

Every pair is judged by a model and by limits that never saw its sheet. Limits of the rules are
fitted on the training folds, those of the trained models by an inner cross-validation there.

--train-sheets N   train with N sheets only, to see whether more data would help
--shuffle-labels   control: with shuffled labels the result has to be close to guessing
--no-network       rules and logistic regression only (no PyTorch)

*** This is cross-validation inside one batch, not a test result. A test needs pictures ***
*** from another day: train_cnn.py + evaluate.py.                                       ***
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset as ds  # noqa: E402
import evaluate as ev  # noqa: E402

pc = ds.pc

# ======== 划分 ======== #


def plan(groups: list[str], lifted: list[bool], folds: int, inner_folds: int, seed: int = 0,
         train_sheets: int | None = None) -> list[dict]:
    """把样本按料片分成 folds 份，返回每一轮的安排：[{"train": 下标, "val": 下标, "inner": 训练部分内部的折}]。

    *** 同一片料只会在一边：每一对在且只在一轮里当验证，那一轮的训练部分没有它这片料的任何一张图 ***
    train_sheets 给了就从每一轮的训练料片里随机留下这么多片（验证的那一份不变）。
    每一轮的训练部分、以及它内部每一折的训练部分，都必须有成功和没成功两类样本，否则报错。
    """
    out = []
    for f, (tr, va) in enumerate(ds.group_kfold(groups, folds, seed)):
        if train_sheets is not None:
            names = sorted({groups[i] for i in tr})
            least = max(2, inner_folds)
            if not least <= train_sheets <= len(names):
                raise ValueError(f"--train-sheets {train_sheets} 不可行：每一轮可用来训练的料片是 {len(names)} 片；"
                                 f"训练部分内部还要分 --inner-folds {inner_folds} 折，所以至少要 {least} 片")
            rng = np.random.default_rng([seed, f, train_sheets])
            keep = {names[j] for j in rng.choice(len(names), train_sheets, replace=False)}
            tr = [i for i in tr if groups[i] in keep]
        if len({lifted[i] for i in tr}) < 2:
            raise ValueError(f"第 {f + 1} 轮的训练部分只有一类样本：成功（或没成功）的样本集中在太少的料片上。请减少 --folds 或补充数据")
        inner = ds.group_kfold([groups[i] for i in tr], inner_folds, seed)
        for k, (itr, _iva) in enumerate(inner):
            if len({lifted[tr[i]] for i in itr}) < 2:
                raise ValueError(f"第 {f + 1} 轮内部第 {k + 1} 折的训练部分只有一类样本。请减少 --inner-folds 或补充数据")
        out.append({"train": tr, "val": va, "inner": inner})
    return out


def shuffled(kinds: list[str], seed: int) -> list[str]:
    """把标签在各行之间随机打乱（各种标签的数量不变）。"""
    order = np.random.default_rng([seed, 2026]).permutation(len(kinds))
    return [kinds[j] for j in order]


# ======== 统计 ======== #


def auc(scores, lifted) -> float:
    """随便取一个成功的样本和一个没成功的样本，前者分数更高的概率（一样高算一半）。

    0.5 是瞎猜，1.0 是完全分开。只有一类样本时返回 nan。
    """
    pos = np.asarray([s for s, y in zip(scores, lifted) if y], dtype=float)
    neg = np.asarray([s for s, y in zip(scores, lifted) if not y], dtype=float)
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def spread(scores, kinds, kind) -> str:
    """一种标签的分数概况：个数、最低、中间值、最高。"""
    v = sorted(s for s, k in zip(scores, kinds) if k == kind)
    if not v:
        return f"{ev.KIND_CN.get(kind, '成功（ok）')} 0 个"
    return f"{ev.KIND_CN.get(kind, '成功（ok）')} {len(v)} 个：最低 {v[0]:.3f}，中间值 {v[len(v) // 2]:.3f}，最高 {v[-1]:.3f}"


def fmt(v: float) -> str:
    return "算不出（只有一类样本）" if math.isnan(v) else f"{v:.3f}"


def auc_lines(name: str, scores: dict, lifted: list[bool], rounds: list[dict], kinds=None) -> list[str]:
    """一种方法的 AUC：全部样本合在一起的，以及各轮单独算的范围。scores 是 {下标: 分数}。

    kinds 给了就再加一行“只比成功和脱落”：没分离的样本和吸前图几乎一样，最容易分，
    把它们算进去会让一个只会分“动没动过”的方法也显得不错。
    """
    def one(keep) -> str:
        idx = [i for i in sorted(scores) if keep(i)]
        whole = auc([scores[i] for i in idx], [lifted[i] for i in idx])
        each = []
        for r in rounds:
            va = [i for i in r["val"] if keep(i)]
            if all(i in scores for i in va):
                each.append(auc([scores[i] for i in va], [lifted[i] for i in va]))
        each = [v for v in each if not math.isnan(v)]
        text = f"AUC {fmt(whole)}（{len(idx)} 对合在一起）"
        if not each:
            return text
        # 留出的那一份里只有一类样本、或者那一轮没有分数时算不出：不说的话，范围看起来像是全部各轮的
        left_out = len(rounds) - len(each)
        return text + f"；各轮单独算 {min(each):.3f} 到 {max(each):.3f}" + (
            f"（{len(rounds)} 轮里有 {left_out} 轮算不出，没有计入）" if left_out else "")

    out = [f"{name}：{one(lambda i: True)}"]
    if kinds is not None and any(kinds[i] == "fail" for i in scores) and any(kinds[i] == "partial" for i in scores):
        out.append(f"  只比成功和脱落（去掉没分离的）：{one(lambda i: kinds[i] != 'fail')}")
    return out


# 按固定顺序拍的“没分离”行是第 2 张对第 1 张，中间什么都没碰：变化面积（占框的比例）超过这个数就提醒
STILL_MAX = 0.03


def follows(prev: dict, row: dict) -> bool:
    """row 是不是按固定顺序拍的同一片料里，紧接在 prev 后面拍的那一张。"""
    if prev["label_source"] != "staged" or row["label_source"] != "staged":
        return False
    if prev["sheet_id"] != row["sheet_id"] or prev["before"] != row["before"]:
        return False
    try:
        return int(row["attempt"]) == int(prev["attempt"]) + 1
    except (TypeError, ValueError):
        return False


def finite(values) -> bool:
    """分数是不是都是正常的数。训练发散时模型给出 nan，nan 和门限比大小永远是“不到”，会被悄悄算成“判了没成功”。"""
    return bool(np.all(np.isfinite(np.asarray(list(values), dtype=float))))

# ======== 入口 ======== #


def parse(argv=None):
    p = argparse.ArgumentParser(description="按料片交叉验证的试训练（只有一天的图时用）")
    p.add_argument("--index", required=True, help="清单 CSV")
    p.add_argument("--roi", required=True, help="图像网络用的框")
    p.add_argument("--rule-roi", help="规则、逻辑回归用的框（工位配置文件里的框）。不写就和 --roi 相同")
    p.add_argument("--out", required=True, help="输出文件夹")
    p.add_argument("--direction", required=True, choices=pc.DIRECTIONS, help="和工位配置文件里的 direction 相同")
    p.add_argument("--folds", type=int, default=5, help="料片分成几份轮流当验证")
    p.add_argument("--inner-folds", type=int, default=4, help="每一轮的训练部分内部再分几折，用来定门限")
    p.add_argument("--train-sheets", type=int, help="每一轮只用这么多片料训练（看数据量够不够）")
    p.add_argument("--shuffle-labels", action="store_true", help="对照试验：把标签打乱再跑")
    p.add_argument("--no-network", action="store_true", help="不训练图像网络，只出规则和逻辑回归")
    p.add_argument("--overwrite", action="store_true", help="输出文件夹里已经有同名的报告时覆盖它")
    ev.add_band_options(p)
    # 训练的设置和 train_cnn.py 是同一组（定义在 dataset.py 里，不需要 PyTorch）
    ds.add_training_options(p)
    return p.parse_args(argv)


def main(argv=None) -> Path:
    args = parse(argv)
    ds.console_safe()
    for value, what, least in ((args.folds, "--folds", 2), (args.inner_folds, "--inner-folds", 2), (args.seed, "--seed", 0)):
        if value < least:
            raise SystemExit(f"{what} 不能小于 {least}，收到的是 {value}")
    use_before = args.input == "pair"
    if not use_before:
        args.no_gain = True
    band = ev.band_from_args(args)
    if band is not None and not args.no_gain and not args.no_network:
        # *** 按直带判断的工位，机械手在框的四周，量出来的“光照变化”是假的：吸前+吸后输入的图像网络也不能做光照补偿 ***
        raise SystemExit("--band 要和 --no-gain 一起用（机械手在画面里时，吸前+吸后输入的图像网络不能做光照补偿），或者用 --input after")
    unclear: list[dict] = []
    excluded: list[dict] = []
    sources = ds.parse_sources(args.sources)
    rows = ds.read_index(args.index, dropped=unclear, sources=sources, excluded=excluded)
    ds.check_pairs(rows)
    roi = ds.read_roi(args.roi)
    rule_roi = ds.read_roi(args.rule_roi) if args.rule_roi else roi
    size = ds.roi_image_size(args.roi)
    if args.rule_roi and ds.roi_image_size(args.rule_roi) != size:
        raise SystemExit("--rule-roi 和 --roi 是在不同尺寸的照片上标的：两个框必须来自同一种照片")
    if band is not None:
        try:
            pc.validate_band(band, rule_roi)
        except pc.PeelCheckError as e:
            raise SystemExit(f"直带的参数不可用：{e}") from None

    ids = [r["pair_id"] for r in rows]
    true_kinds = [r["label"] for r in rows]
    kinds = shuffled(true_kinds, args.seed) if args.shuffle_labels else list(true_kinds)
    lifted = [k == "ok" for k in kinds]
    groups = ds.sheet_groups(rows)
    rounds = plan(groups, lifted, args.folds, args.inner_folds, args.seed, args.train_sheets)
    fold_of = {i: f for f, r in enumerate(rounds) for i in r["val"]}
    take = lambda idx, seq: [seq[i] for i in idx]

    # ---- 先把会让整次试训练白跑的问题查掉 ----
    name = ("rules" if args.no_network else ("cnn" if use_before else "cnn_after")) + f"_seed{args.seed}"
    name += (f"_n{args.train_sheets}" if args.train_sheets is not None else "") + ("_shuffled" if args.shuffle_labels else "")
    out = Path(args.out)
    report = out / f"trial_{name}.txt"
    if (report.exists() or report.with_suffix(".json").exists()) and not args.overwrite:
        # 文件名里只有输入方式、种子、料片数和是否打乱：换了框、折数、直带参数再跑，名字是一样的，不能悄悄盖掉上一次的结果
        raise SystemExit(f"{report} 已经存在。换一个 --out 文件夹（每一种设置一个文件夹），或者加 --overwrite")
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "_write_test.tmp").write_text("ok", encoding="utf-8")
        (out / "_write_test.tmp").unlink()
    except OSError as e:
        raise SystemExit(f"输出文件夹 {out} 不能写：{e}") from None
    tc = device = None
    if not args.no_network:
        missing = [r["pair_id"] for r in rows if use_before and not r["before"]]
        if missing:
            raise SystemExit(f"清单里有 {len(missing)} 行没有填吸前图（例如 {missing[:5]}）：--input pair 需要吸前图。"
                             "没有吸前图时用 --input after")
        try:
            import train_cnn as tc
        except (ImportError, OSError) as e:  # OSError：Windows 上 PyTorch 的动态库加载失败
            raise SystemExit(f"训练图像网络需要 PyTorch（{type(e).__name__}: {e}）。只想看规则和逻辑回归时加 --no-network") from None
        device = tc.pick_device(args.device)
        tc.build_model(not args.no_pretrained)  # 预训练参数下载不了的话，在读图之前就停下
        if device.type == "cpu" and args.device == "auto":
            print("*** 没有找到可用的显卡，用 CPU 训练，会慢很多 ***", flush=True)

    results, failed, notes, checks = [], [], [], []
    decisions: dict = {}
    saved: dict = {}

    # ---- 规则和逻辑回归：每一轮只用训练部分定门限，再判留出的那一份 ----
    no_before = [r["pair_id"] for r in rows if not r["before"]]
    rule_name = "规则（直带）" if band is not None else "规则"
    lr_name = "逻辑回归（变化量）" if band is not None else "逻辑回归"
    if no_before:
        why = f"清单里有 {len(no_before)} 行没有吸前图（例如 {', '.join(no_before[:3])}）：这个方法要比较吸前和吸后两张图"
        failed += [(rule_name, why), (lr_name, why)]
    else:
        feats, twins = [], []
        # 上一行的（下标, 吸后图）。只留一张：整批的原图放不进内存
        last = None
        for i, r in enumerate(rows):
            b, a = ds.read_pair(r, size)
            try:
                feats.append(pc.features(b, a, rule_roi, direction=args.direction, band=band))
                if last is not None and follows(rows[last[0]], r):
                    # 同一片料里紧挨着拍的两张吸后图：按拍法状态一定不同，用来核对清单（见下面）
                    near = pc.features(last[1], a, rule_roi, direction=args.direction, band=band)
                    twins.append((last[0], i, float(near.changed_frac)))
            except pc.PeelCheckError as e:
                raise SystemExit(f"清单里的 {r['pair_id']}：{e}") from None
            last = (i, a)
        print(f"规则用的特征已算完，共 {len(feats)} 对", flush=True)
        # ---- 核对清单：按固定顺序拍的“没分离”行，两张图之间什么都没碰，变化面积应当接近 0 ----
        # 用的是清单里原来的标签（不是打乱之后的）。清单切错了位时，这些行的“吸前图”其实是别的状态甚至别的料片。
        staged = [i for i in range(len(rows)) if rows[i]["label_source"] == "staged"]
        still = [i for i in staged if true_kinds[i] == "fail"]
        if not staged:
            checks.append("核对清单：清单里没有按固定顺序拍的行（label_source 不是 staged），下面两项核对都没有做，清单切得对不对要靠看图")
        if still:
            area = sorted(float(feats[i].changed_frac) for i in still)
            moved = [ids[i] for i in still if feats[i].changed_frac > STILL_MAX]
            checks.append(f"核对清单：按固定顺序拍的“没分离”行（第 2 张对第 1 张，中间什么都没碰）{len(still)} 对，"
                          f"变化面积占框的比例：中间值 {area[len(area) // 2]:.4f}，最大 {area[-1]:.4f}")
            if moved:
                checks.append(f"*** 其中 {len(moved)} 对超过 {STILL_MAX}（例如 {', '.join(moved[:5])}）：这两张之间本该什么都没动。"
                              "可能是清单切错了位（--per-sheet 写错、多拍或少拍了一张），也可能是两张之间机械手或料片动了、"
                              "或者两张的亮度不一样。"
                              "请对着图核对：切错位时同一片料会被分到训练和验证两边，下面的结果偏好，而且别处看不出来 ***")
        if staged:
            # 没有“没分离”行的料片（那一行被标成 unclear 或者筛掉了）这项核对看不到：要说出来，不能当作核对过了
            unseen = sorted({rows[i]["sheet_id"] for i in staged} - {rows[i]["sheet_id"] for i in still})
            if unseen:
                checks.append(f"*** 有 {len(unseen)} 片料没有可核对的“没分离”行（例如 {', '.join(unseen[:5])}）："
                              "那一行被标成了 unclear 或者没有用。这几片料切得对不对，上面这项核对看不出来 ***")
            # 第二项：同一片料里紧挨着的两张吸后图。按拍法，第 2 张之后每一张的状态都和前一张不同，
            # 两张几乎一样说明一片里其实是两片料（--per-sheet 写大了：后一片的第 1、2 张落在了中间）
            same = [(ids[a], ids[b]) for a, b, c in twins if c <= STILL_MAX]
            if twins:
                checks.append(f"核对清单：同一片料里紧挨着拍的两张吸后图 {len(twins)} 处（按拍法状态一定不同），"
                              f"变化面积占框的比例最小 {min(c for _, _, c in twins):.4f}")
            if same:
                checks.append(f"*** 有 {len(same)} 处几乎一样（不超过 {STILL_MAX}；例如 {'，'.join(a + ' 和 ' + b for a, b in same[:3])}）。"
                              "可能是 --per-sheet 写大了（一片里其实是两片料，中间那几行的标签对不上，下面的结果会偏差），"
                              "也可能是同一个状态连着拍了两张。请对着图核对 ***")
        base = ev.base_limits(args.direction)
        rule_dec, rule_why, rule_notes, rule_lims = {}, [], [], []
        lr_dec, lr_scores, lr_why, lr_thrs = {}, {}, [], []
        for f, r in enumerate(rounds):
            tr, va = r["train"], r["val"]
            f_tr, y_tr, f_va = take(tr, feats), take(tr, lifted), take(va, feats)
            try:
                dec, note, lim = ev.rules_method(f_tr, y_tr, f_va, [kinds[i] == "fail" for i in tr], base, band)
                rule_dec.update(zip(va, dec))
                rule_notes.append(note)
                rule_lims.append({"note": note, "limits": dataclasses.asdict(lim)})
            except pc.PeelCheckError as e:
                rule_why.append(f"第 {f + 1} 轮：{e}")
                rule_lims.append(None)
            try:
                sc, thr, _note = ev.logreg_method(f_tr, y_tr, take(tr, groups), f_va, args.inner_folds, args.seed)
                if not finite(sc):
                    raise ValueError("分数里有 nan 或无穷大")
                lr_scores.update(zip(va, sc))
                lr_dec.update(zip(va, ev.by_threshold(sc, thr)))
                lr_thrs.append(thr)
            except (pc.PeelCheckError, ValueError) as e:
                lr_why.append(f"第 {f + 1} 轮：{e}")
                lr_thrs.append(None)
        if rule_why:
            failed.append((rule_name, "；".join(rule_why[:2]) + ("" if len(rule_why) <= 2 else f"（共 {len(rule_why)} 轮定不出门限）")))
        else:
            default = sum(1 for n in rule_notes if "默认门限" in n)
            results.append((rule_name, ev.tally(ids, lifted, [rule_dec[i] for i in range(len(rows))]),
                            "每一轮的门限由那一轮的训练部分确定"
                            + (f"；*** 有 {default} 轮定不出门限，用的是默认门限 ***" if default else "")))
        if lr_why:
            failed.append((lr_name, "；".join(lr_why[:2]) + ("" if len(lr_why) <= 2 else f"（共 {len(lr_why)} 轮没有结果）")))
        else:
            results.append((lr_name, ev.tally(ids, lifted, [lr_dec[i] for i in range(len(rows))]),
                            "每一轮的门限由那一轮训练部分内部的交叉验证确定" + ("；特征是四个变化量，不含直带" if band is not None else "")))
        decisions[rule_name] = {ids[i]: d for i, d in rule_dec.items()}
        # 每一轮规则用的门限（那一轮定不出来时是 null）
        saved["rules"] = rule_lims
        decisions[lr_name] = {ids[i]: d for i, d in lr_dec.items()}
        if lr_scores:
            notes += auc_lines(lr_name, lr_scores, lifted, rounds, kinds)
            saved["logreg"] = {"scores": {ids[i]: s for i, s in lr_scores.items()}, "thresholds": lr_thrs}
        if band is not None:
            # 直带分数本身就是一个分数，不用训练：它的 AUC 说明这个量在这批图上分不分得开两类
            bs = {i: float(f.band_score) for i, f in enumerate(feats)}
            notes += auc_lines("直带分数（不用训练，直接比大小）", bs, lifted, rounds, kinds)
            saved["band_score"] = {ids[i]: s for i, s in bs.items()}

    # ---- 图像网络：每一轮先在训练部分内部交叉验证定门限，再用整个训练部分训练一个模型，给留出的那一份打分 ----
    if not args.no_network:
        print(f"图像网络：{args.folds} 轮，每轮训练 {args.inner_folds + 1} 个模型；设备 {device}；"
              f"{'ImageNet 预训练参数' if not args.no_pretrained else '*** 没有用预训练参数 ***'}；"
              f"输入：{'只看吸后一张图' if not use_before else '吸前、吸后、两者之差'}", flush=True)
        crops = ds.load_crops(rows, roi, size, fix_gain=not args.no_gain, use_before=use_before)
        print(f"  照片已读完，共 {len(crops)} 对", flush=True)
        net_scores, net_dec, net_why, thrs = {}, {}, [], []
        for f, r in enumerate(rounds):
            tr, va = r["train"], r["val"]
            cv, sc, _model = tc.cv_then_final(crops, lifted, tr, va, r["inner"], args, device, args.seed * 100 + f + 1)
            if not (finite(cv) and finite(sc)):
                # 这一轮不记分数也不记判断：留出的这几对在报告里是“没有结果”，不是“判了没成功”
                net_why.append(f"第 {f + 1} 轮的分数里有 nan 或无穷大（训练发散了）")
                thrs.append(None)
                print(f"  *** 第 {f + 1}/{args.folds} 轮的分数里有 nan 或无穷大，这一轮没有结果 ***", flush=True)
                continue
            net_scores.update(zip(va, sc))
            try:
                thr = pc.pick_threshold(cv, take(tr, lifted))
                net_dec.update(zip(va, ev.by_threshold(sc, thr)))
                thrs.append(thr)
            except pc.PeelCheckError as e:
                net_why.append(f"第 {f + 1} 轮定不出门限：{e}")
                thrs.append(None)
            print(f"  第 {f + 1}/{args.folds} 轮完成", flush=True)
        net_name = name.split("_seed")[0] + f"_seed{args.seed}"
        note = "每一轮的门限由那一轮训练部分内部的交叉验证确定" + ("；只看吸后一张图" if not use_before else "") \
            + ("；*** 没有用预训练参数 ***" if args.no_pretrained else "")
        if net_why:
            failed.append((net_name, "；".join(net_why[:2]) + ("" if len(net_why) <= 2 else f"（共 {len(net_why)} 轮没有结果）")))
        else:
            results.append((net_name, ev.tally(ids, lifted, [net_dec[i] for i in range(len(rows))]), note))
        decisions[net_name] = {ids[i]: d for i, d in net_dec.items()}
        have = [i for i in range(len(rows)) if i in net_scores]
        notes += auc_lines(f"图像网络 {net_name}", net_scores, lifted, rounds, kinds)
        notes += ["  分数概况：" + spread(take(have, net_scores), take(have, kinds), k) for k in ("ok", "partial", "fail")]
        saved["network"] = {"scores": {ids[i]: s for i, s in net_scores.items()}, "thresholds": thrs,
                            "torch": tc.torch.__version__, "device": str(device)}

    # ---- 报告 ----
    days = sorted({r["date"] for r in rows})
    n_sheets = len(set(groups))
    count = lambda k: sum(1 for x in kinds if x == k)
    header = [
        "起膜检测：按料片交叉验证的试训练（不是正式的测试结果）",
        f"清单：{args.index}",
        f"样本 {len(rows)} 对，{n_sheets} 片料（平均每片 {len(rows) / n_sheets:.1f} 对），拍摄日期 {'、'.join(days)}；"
        f"成功 {count('ok')} 对，没成功 {len(rows) - count('ok')} 对（{ev.KIND_CN['partial']} {count('partial')}，{ev.KIND_CN['fail']} {count('fail')}）",
        f"做法：料片分成 {args.folds} 份，轮流留一份当验证、其余的训练；每一对的判断都来自没见过这片料的模型和门限。"
        f"规则的门限由那一轮的训练部分直接确定；逻辑回归和图像网络的门限在训练部分内部再分 {args.inner_folds} 折来定",
        f"每一轮训练用的料片：{min(len({groups[i] for i in r['train']}) for r in rounds)} 到 "
        f"{max(len({groups[i] for i in r['train']}) for r in rounds)} 片"
        + (f"（--train-sheets {args.train_sheets}：只用了一部分，看数据量够不够）" if args.train_sheets is not None else ""),
        f"方向：{args.direction}"
        + ("；没有训练图像网络（--no-network），下面只有规则和逻辑回归" if args.no_network
           else f"；图像网络的输入：{'只看吸后一张图' if not use_before else '吸前、吸后、两者之差，' + ('不做' if args.no_gain else '做') + '光照补偿'}")
        + (f"；按直带判断 {pc.band_to_dict(band)}" if band is not None else ""),
        ("框：" if args.no_network else f"框：图像网络 {pc.roi_key(roi)[:4]}；") + f"规则、逻辑回归 {pc.roi_key(rule_roi)[:4]}"
        + ("" if rule_roi == roi or args.no_network else "（两个框不同：规则用的应是工位配置文件里的框）"),
        "标签来源：" + "，".join(f"{s or '（空）'} {sum(1 for r in rows if r['label_source'] == s)}"
                              for s in sorted({r["label_source"] for r in rows})),
    ] + checks
    if args.shuffle_labels:
        header.append("*** 对照试验：标签被打乱了。各方法的 AUC 应当在 0.5 上下：看“各轮单独算”的范围。"
                      "合在一起的那个数在打乱之后会偏低（各轮里两类的比例不一样造成的），不能拿它当依据。"
                      "打乱之后仍然分得开，说明流程里有漏洞，真实标签的结果也不能信 ***")
        header.append("*** 这个对照查不出“同一片料被分到训练和验证两边”：标签打乱之后，料片和标签已经没有关系了。那要靠核对清单 ***")
    if no_before:
        header.append(f"*** 清单里有 {len(no_before)} 行没有吸前图：规则和逻辑回归没有结果；这些行只靠料片编号（sheet_id）分组，"
                      "编号写错（比如每张图一个编号）时同一张料片会被分到两边，结果偏好，而且程序查不出来 ***")
    if sources is not None:
        header.append(f"只用了这些标签来源（--sources）：{', '.join(sources)}；因此没有用的有 {len(excluded)} 对")
    untrusted = sorted({r["label_source"] or "（空）" for r in rows if r["label_source"] not in ds.TRUSTED_SOURCES})
    if untrusted:
        header.append(f"*** 有的标签来源是 {untrusted}，不是现场记的、按顺序推的或按固定顺序做出来的：下面的结果不能对外引用 ***")
    if any(r["label_source"] == "staged" for r in rows):
        header.append("有按固定顺序有意做出来的状态（staged）：标签可靠，但这些状态是人为做的，"
                      "和机器正常运行时自然出现的情况不一定完全一样；引用结果时要说明。")
    if unclear:
        header.append(f"*** 清单里有 {len(unclear)} 对标成了 unclear，没有参与（{', '.join(r['pair_id'] for r in unclear[:20])}"
                      f"{' 等' if len(unclear) > 20 else ''}）。难判断的样本被排除后，下面的结果会偏好 ***")
    not_lifted = [i for i in range(len(rows)) if not lifted[i]]
    dropped = [i for i in not_lifted if kinds[i] == "partial"]
    sheets_of = lambda idx: len({groups[i] for i in idx})
    n_fail = len(not_lifted) - len(dropped)
    footer = notes + [
        "AUC：随便取一个成功的和一个没成功的样本，前者分数更高的概率。0.5 是瞎猜，1.0 是完全分开。",
        "  各轮的模型不同，分数不一定完全可比：合在一起的 AUC 只作参考，主要看各轮的范围。",
    ]
    if dropped and n_fail:
        footer.append(f"  没分离的样本和吸前图几乎一样，最容易分。一个只会分“动没动过”、分不出拉着和脱落的方法，"
                      f"在这批图上合起来的 AUC 也有 {(0.5 * len(dropped) + n_fail) / len(not_lifted):.2f} 左右："
                      "所以要看“只比成功和脱落”那一行。")
    footer += [
        "",
        "*** 表里的上限只在 0 次误放时给出，并且是按“每一对相互独立”算的。同一片料的几对并不独立，实际的上限更高。",
        f"    没成功的 {len(not_lifted)} 对来自 {sheets_of(not_lifted)} 片料；0 次误放时按料片数算，上限是 {ev.upper_bound(sheets_of(not_lifted)) * 100:.1f}%。",
    ]
    if dropped and n_fail:
        footer.append(f"    没成功的里面，没分离的 {n_fail} 对最容易判对。只按脱落的 {len(dropped)} 对算，0 次误放时的上限是 "
                      f"{ev.upper_bound(len(dropped)) * 100:.1f}%；按料片数（{sheets_of(dropped)} 片）算是 {ev.upper_bound(sheets_of(dropped)) * 100:.1f}% ***")
    else:
        footer[-1] += " ***"
    footer += [
        "“没见过这片料”以清单里的料片划分为准。清单切错了位、或者同一张料片被当成两片写进清单时，程序查不出来，结果会偏好。",
        "图像网络的门限是用训练部分内部交叉验证的几个模型定的，用在另一个（整个训练部分训练的）模型上，两者的分数不一定完全可比。",
        "这是交叉验证：所有的图来自同一批。换一天、换一批料片、机械手停的位置变了，结果不一定一样；"
        "正式的结果要用另一天拍的图当测试集（train_cnn.py + evaluate.py）。",
        "同一批图换框、换折数、换设置反复重跑再挑结果，等于拿验证的那一份调参。引用时要写明是交叉验证、几片料、哪一天拍的。",
    ]
    tail = "没有做：抗干扰测试、多个随机种子的平均值和范围（换 --seed 各跑一次，全部都报）、“保护+”和“规则+逻辑回归”两种组合。"
    kinds_by_id = dict(zip(ids, kinds))
    if not args.overwrite:
        # *** 开头查过没有同名的报告，但两次运行同时开始时两边都能通过那次检查：
        #     所以存之前用“只在不存在时创建”占住名字，被别的运行占了就换一个名字，谁也不盖掉谁 ***
        k = 1
        while True:
            try:
                if report.with_suffix(".json").exists():
                    raise FileExistsError
                report.open("x").close()
                break
            except FileExistsError:
                k += 1
                report = out / f"trial_{name}_run{k}.txt"
        if k > 1:
            print(f"*** 这次运行期间，{out} 里出现了同名的报告（另一次运行写的）。这次的结果另存为 {report.name}，"
                  "两份的设置不同，引用前先看清各自的报告头 ***", flush=True)
    # 带 BOM 的 UTF-8：记事本和 Excel 才能正确显示中文
    report.write_text(ev.report_text(header, results, failed, footer, kinds_by_id, tail=tail), encoding="utf-8-sig")
    saved.update({
        "name": name, "index": str(args.index), "shuffled": bool(args.shuffle_labels),
        "settings": {k: v for k, v in vars(args).items() if k not in ("index", "roi", "rule_roi", "out")},
        "boxes": {"network": None if args.no_network else pc.roi_key(roi), "rules": pc.roi_key(rule_roi)},
        "labels": kinds_by_id, "labels_in_index": dict(zip(ids, true_kinds)),
        "fold": {ids[i]: f for i, f in fold_of.items()}, "sheet": dict(zip(ids, groups)),
        # 每一轮训练用的料片（--train-sheets 抽的是哪几片，从这里能查到）
        "train_sheets": [sorted({groups[i] for i in r["train"]}) for r in rounds],
        # 每种方法对每一对的判断（ok / ng / unsure）；某一轮定不出门限时，那一轮留出的几对没有判断
        "decisions": decisions,
        "results": {n: {k: v for k, v in t.items()} for n, t, _ in results}, "no_result": dict(failed),
    })
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(report.with_suffix(".json"))
    print("报告已保存：", report)
    return report


def run() -> None:
    """命令行入口：清单有问题时只说原因，不打出一长串报错。"""
    try:
        main()
    except (ValueError, pc.PeelCheckError) as e:
        raise SystemExit(f"试训练没有完成：{e}") from None


if __name__ == "__main__":
    run()
