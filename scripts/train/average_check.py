# -*- coding: utf-8 -*-
"""Average the fold models of several training runs (same groups, different seeds) and check the
average on the held-out groups. No training.

    python average_check.py <labels> <pictures> --groups groups.csv --runs run_a run_b [...]
                            --out report.txt [--holdout-only PREFIX] [--baseline old_film.pt] [--stress]
                            [--per-class 500] [--sample-seed 0]

Every folder in --runs is the output of `train_patches.py ... --fold-models --seed <n>` and
holds fold_<group>.pt, a network that never saw that group. Copies of the same file are refused.

*** The script cannot know whether a fold model really never saw its group. Use the same ***
*** groups file for every run.                                                           ***

*** Numbers measured on the pictures that were used to choose the method describe the ***
*** design sample. They are not an accuracy.                                          ***
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regions as rg  # noqa: E402
import train_patches as tp  # noqa: E402

N_CLASSES = tp.N_CLASSES

# 报告里合计那张表的行：gates() 的各项，名字里不带空格（表按空格分列）。
ROWS = (
    ("film_as_layer", "膜被认成料层或黑", f"不超过{100 * tp.MAX_FILM_LAYER:.0f}%（朝OK错）"),
    ("blur_as_layer", "虚的被认成料层或黑", f"不超过{100 * tp.MAX_FILM_LAYER:.0f}%（朝OK错）"),
    ("white_as_layer", "白被认成料层或黑", f"不超过{100 * tp.MAX_FILM_LAYER:.0f}%（朝OK错，没有样本不看）"),
    ("layer_as_film", "料层或黑被认成膜", f"不超过{100 * tp.MAX_FILM_LAYER:.0f}%（只会少判）"),
    ("blur_as_film", "虚的被认成膜", f"不超过{100 * tp.MAX_BLUR_AS_FILM:.0f}%（只会少判）"),
    ("lit_as_lit", "照亮的料层认出率", "只报（和旧模型比时不能低于旧模型）"),
    ("lit_as_layer", "照亮的料层认成lit或black", "只报"),
)
LIMITS = {
    "film_as_layer": tp.MAX_FILM_LAYER,
    "blur_as_layer": tp.MAX_FILM_LAYER,
    "white_as_layer": tp.MAX_FILM_LAYER,
    "layer_as_film": tp.MAX_FILM_LAYER,
    "blur_as_film": tp.MAX_BLUR_AS_FILM,
}
NAMES = {key: name for key, name, _ in ROWS}

# ======== 取平均 ======== #


def average_probs(nets: Sequence[torch.nn.Module], patches: np.ndarray) -> np.ndarray:
    """几个网络的概率取平均（float64，[N, 5]）。每个网络先把正中 2×2 格的分数取平均、做 softmax（train_patches.predict_probs）。"""
    nets = list(nets)
    if len(nets) < 2:
        raise ValueError(f"取平均至少要两个网络，这里是 {len(nets)} 个")
    # 平均的是概率不是分数：分数的大小各个网络不一样，平均分数时最有把握的那个网络说了算。
    return np.mean([tp.predict_probs(net, patches) for net in nets], axis=0)


def predict_average(nets: Sequence[torch.nn.Module], patches: np.ndarray) -> np.ndarray:
    """取平均以后每个小块判成哪一类（int64）。"""
    probs = average_probs(nets, patches)
    return probs.argmax(axis=1).astype(np.int64) if len(probs) else np.zeros((0,), np.int64)


def check_average(
    scenes: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    group_of: Dict[str, str],
    held: Sequence[str],
    runs: Sequence[Dict[str, torch.nn.Module]],
    baseline: Optional[torch.nn.Module] = None,
    stress: bool = False,
    progress=None,
) -> dict:
    """每个留出的组由各个文件夹里没见过它的网络取平均来认。

    `scenes` 是 [(名字, 小块, 类别), ...]；`group_of` 是 {画面: 组}；`held` 是轮流留出的组（按这个顺序）；
    `runs` 每个文件夹一项：{组: 没见过这一组的网络}，`held` 里的每一组都要有。
    返回：
        folds   每一折：group、scenes、average（取平均的 5×5）、single（每个文件夹单个网络的 5×5，顺序同 runs）；
                给了 baseline 时多一项 baseline，stress=True 时多一项 stress（{小变动: 取平均的 5×5}）
        total、total_single（每个文件夹一个）、total_baseline、total_stress：各折相加
    """
    zero = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    total, total_base = zero.copy(), zero.copy()
    total_single = [zero.copy() for _ in runs]
    total_stress = {k: zero.copy() for k in tp.STRESS}
    folds = []
    for i, g in enumerate(held):
        inside = [s for s in scenes if group_of[s[0]] == g]
        nets = [run[g] for run in runs]
        average = sum((tp.confusion_of(c, predict_average(nets, p)) for _, p, c in inside), zero.copy())
        single = [sum((tp.confusion_of(c, tp.predict(net, p)) for _, p, c in inside), zero.copy()) for net in nets]
        fold = {"group": g, "scenes": [s[0] for s in inside], "average": average.tolist(), "single": [m.tolist() for m in single]}
        total += average
        for k, m in enumerate(single):
            total_single[k] += m
        if baseline is not None:
            base = sum((tp.confusion_of(c, tp.predict(baseline, p)) for _, p, c in inside), zero.copy())
            fold["baseline"] = base.tolist()
            total_base += base
        if stress:
            fold["stress"] = {}
            for kind in tp.STRESS:
                m = sum((tp.confusion_of(c, predict_average(nets, tp.perturb(p, kind))) for _, p, c in inside), zero.copy())
                fold["stress"][kind] = m.tolist()
                total_stress[kind] += m
        folds.append(fold)
        if progress:
            progress(i + 1, len(held), g)
    out = {"folds": folds, "total": total.tolist(), "total_single": [m.tolist() for m in total_single]}
    if baseline is not None:
        out["total_baseline"] = total_base.tolist()
    if stress:
        out["total_stress"] = {k: v.tolist() for k, v in total_stress.items()}
    return out


# ======== 报告 ======== #


def gate_reasons(confusion) -> List[str]:
    """gates() 没过的原因（过了时是空的）。"""
    g = tp.gates(confusion)
    reasons = []
    for key, limit in LIMITS.items():
        v = g[key]
        if v is None:
            # 白没有样本时那一项不算（同 gates()）。
            if key != "white_as_layer":
                reasons.append(f"{NAMES[key]}：没有样本")
        elif v > limit:
            reasons.append(f"{NAMES[key]} {tp._percent(v)}，超过 {100 * limit:.0f}%")
    if not g["passed"] and not reasons:
        reasons.append("见上表")
    return reasons


def _range(values: List[Optional[float]]) -> Tuple[str, str]:
    have = [v for v in values if v is not None]
    if not have:
        return "没有样本", "没有样本"
    return tp._percent(min(have)), tp._percent(max(have))


def _worst_towards_ok(confusion) -> str:
    """朝 OK 错的三项里最高的那一项（名字和比例）。"""
    g = tp.gates(confusion)
    have = [(g[key], name) for key, name in tp.TOWARDS_OK if g[key] is not None]
    if not have:
        return "朝 OK 错的三项都没有样本"
    v, name = max(have, key=lambda t: t[0])
    return f"朝 OK 错最高的一项是 {name} {tp._percent(v)}"


WARNING = [
    "*** 这个脚本没法知道一个折模型训练时是不是真的没见过它留出的那一组（模型文件里没有记分组）。",
    "    要由运行的人保证：--runs 的每个文件夹都是用这里的同一个分组文件（--groups）跑的 train_patches.py --fold-models；",
    "    不是的话 fold_<组>.pt 可能见过这一组的画面，下面的数偏好，程序查不出来 ***",
    "*** 这些画面同时也是定方法时看过的画面，下面的数是“设计样本上的表现”，不是准确率 ***",
]


def report_text(result: dict, header: Sequence[str] = ()) -> str:
    """把 check_average 的结果写成报告（纯文本）。"""
    has_base = "total_baseline" in result
    lines = ["几次训练的折模型取平均：在按组留出的小块上量", "=" * 40] + WARNING + [""]
    lines += list(header)
    lines += [
        "取平均：每个网络把小块正中 2×2 格的分数取平均以后做 softmax，几个网络的概率取平均，再选最大的那一类",
        "单个模型：每个文件夹的折模型各自认（不取平均），每个文件夹各折相加以后算，列出其中最小和最大的",
        "  单个模型的数不会等于每个文件夹自己的 report.txt：这里的小块按 --sample-seed 取，report.txt 里按那一次训练的 --seed 取，不是同一批小块",
        "",
        "【留出的组】（每个小块都由没见过它所在组的网络来认）",
    ]
    lines += ["  " + tp._fold_name(f) for f in result["folds"]]

    # ======== 合计 ======== #

    lines += ["", "【合计】"]
    total = tp.gates(result["total"])
    singles = [tp.gates(m) for m in result["total_single"]]
    base = tp.gates(result["total_baseline"]) if has_base else None
    rows = [["项目", "取平均", "单个模型最小", "单个模型最大"] + (["旧模型"] if has_base else []) + ["条件"]]
    for key, name, cond in ROWS:
        low, high = _range([s[key] for s in singles])
        rows.append([name, tp._percent(total[key]), low, high] + ([tp._percent(base[key])] if has_base else []) + [cond])
    lines += tp._table(rows)
    reasons = gate_reasons(result["total"])
    lines += ["", "  通过的条件（取平均）：" + ("都满足" if total["passed"] else "*** 没有全部满足 ***：" + "；".join(reasons))]
    lines.append(f"  单个模型过了条件的：{sum(1 for s in singles if s['passed'])} / {len(singles)} 个")
    if has_base:
        verdict = tp.compare(result["total"], result["total_baseline"])
        lines += [
            "  和旧模型比（取平均）：" + ("过了" if verdict["passed"] else "*** 没有过 ***：" + "；".join(verdict["reasons"])),
            "  条件：朝 OK 错的三项都不超过 5%、都不比旧模型差 1 个百分点以上；照亮的料层认出率不低于旧模型",
            "  *** 旧模型那一列只有在旧模型没用这些画面训练过时才是留出的数；用这些画面训练过的话它偏好看，不能当留出的数引用 ***",
        ]
    lines += ["", "【取平均的混淆矩阵】"] + tp._confusion_lines(result["total"])
    if has_base:
        lines += ["", "【旧模型的混淆矩阵】"] + tp._confusion_lines(result["total_baseline"])

    # ======== 每一折 ======== #

    lines += ["", "【每一折】（每一折只列出来，通过条件按合计）"]
    for fold in result["folds"]:
        line = f"  留出 {tp._fold_name(fold)}：{_worst_towards_ok(fold['average'])}"
        if "baseline" in fold:
            verdict = tp.compare(fold["average"], fold["baseline"])
            line += "；和旧模型比：" + ("过了" if verdict["passed"] else "没有过（" + "；".join(verdict["reasons"]) + "）")
        lines.append(line)

    if "total_stress" in result:
        lines += ["", "【小变动】（留出的小块做小变动以后，由同样几个没见过它的网络取平均再认；只报不设线）"]
        for kind in tp.STRESS:
            lines.append(f"  {kind}（{tp.STRESS_NAMES[kind]}）：" + tp._short_line(result["total_stress"][kind]))
    return "\n".join(lines) + "\n"


# ======== 命令行 ======== #


def _parse(argv) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="几次训练的折模型在按组留出的小块上取平均，量取平均以后过不过条件")
    p.add_argument("notes", help="标注文件夹（每个画面一个 JSON）")
    p.add_argument("pictures", help="图片文件夹")
    p.add_argument("--groups", required=True, help="分组文件（CSV，两列 scene,group），必须和训练时用的是同一个")
    # --runs 可以写几次，所有文件夹都用（只认最后一次的话前面写的会悄悄丢掉）。
    p.add_argument("--runs", nargs="+", action="extend", required=True,
                   help="train_patches.py --fold-models 的输出文件夹，至少两个；可以写几次 --runs，都算")
    p.add_argument("--out", required=True, help="报告文件")
    p.add_argument("--holdout-only", help="只看名字以它开头的组")
    p.add_argument("--baseline", help="一个现成的 film.pt，在同一批留出的小块上对比")
    p.add_argument("--stress", action="store_true", help="留出的小块做三种小变动再认（只报不设线）")
    p.add_argument("--per-class", type=int, default=500, help="每个画面每一类最多取多少个小块（和训练时一样）")
    p.add_argument("--sample-seed", type=int, default=0, help="取小块的随机种子")
    return p.parse_args(argv)


def _fail(message: str) -> int:
    print(f"出错：{message}", file=sys.stderr)
    return 2


def _same_file(a: Path, b: Path) -> bool:
    """两个路径是不是同一个文件：先比解析以后的路径，都存在时再按 samefile 比（硬链接、大小写不分的文件系统）。"""
    if a.resolve() == b.resolve():
        return True
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def _inside(path: Path, folder: Path) -> bool:
    """path 是不是在 folder 里面（哪一层都算）。"""
    for parent in path.resolve().parents:
        if _same_file(parent, folder):
            return True
    return False


def _out_problem(args: argparse.Namespace, runs: Sequence[Path]) -> Optional[str]:
    """--out 会写到某个输入上时返回原因，不会时返回 None。"""
    out = Path(args.out)
    if out.is_dir():
        return f"--out {out} 是一个文件夹，要写报告文件的名字"
    for option, value in (("--groups", args.groups), ("--baseline", args.baseline)):
        if value is not None and _same_file(out, Path(value)):
            return f"--out {out} 和 {option} 是同一个文件，写报告会把它覆盖掉"
    folders = [("--runs 里的文件夹", run) for run in runs] + [("标注文件夹", Path(args.notes)), ("图片文件夹", Path(args.pictures))]
    for what, folder in folders:
        if _inside(out, folder):
            return f"--out {out} 在{what} {folder} 里面；报告要写到这些输入文件夹外面（不覆盖、也不混进输入）"
    return None


def main(argv=None) -> int:
    args = _parse(argv)
    # 选项写了但值是空的（比如脚本里变量没赋值），不悄悄当成没写。
    for option in ("groups", "holdout_only", "baseline", "out"):
        if getattr(args, option) is not None and not getattr(args, option).strip():
            return _fail(f"--{option.replace('_', '-')} 后面是空的")
    if any(not r.strip() for r in args.runs):
        return _fail("--runs 里有空的文件夹名")
    runs = [Path(r) for r in args.runs]
    if len(runs) < 2:
        return _fail(f"--runs 至少要两个训练输出文件夹（这里是 {len(runs)} 个）")
    seen: Dict[Path, Path] = {}
    for run in runs:
        key = run.resolve()
        if key in seen:
            return _fail(f"--runs 里同一个文件夹写了两次：{seen[key]} 和 {run}")
        seen[key] = run
    for run in runs:
        if not run.is_dir():
            return _fail(f"--runs 里的 {run} 不是文件夹")
    # *** 先查 --out 再读任何东西：写到输入上会把分组文件、折模型、单次训练的 report.txt 覆盖掉 ***
    problem = _out_problem(args, runs)
    if problem:
        return _fail(problem)
    try:
        scenes = tp.load_scenes(Path(args.notes), Path(args.pictures), args.per_class, args.sample_seed)
        groups = tp.read_groups(args.groups)
        group_of = tp.group_of_scenes([s[0] for s in scenes], groups)
    except ValueError as err:
        return _fail(str(err))
    # 留出的组的顺序同 train_patches.leave_groups_out：按画面第一次出现的顺序。
    order: List[str] = []
    for s in scenes:
        if group_of[s[0]] not in order:
            order.append(group_of[s[0]])
    if len(order) < 2:
        return _fail("留出验证至少要两组画面")
    held = [g for g in order if args.holdout_only is None or g.startswith(args.holdout_only)]
    if not held:
        return _fail(f"没有一组的名字以 {args.holdout_only!r} 开头")
    missing = [str(run / f"fold_{g}.pt") for run in runs for g in held if not (run / f"fold_{g}.pt").is_file()]
    if missing:
        return _fail("这些折模型不在（训练时要加 --fold-models，分组和 --holdout-only 要一样）：\n  " + "\n  ".join(missing))
    # *** 按文件内容比：抄来的文件夹、同一个种子跑两次，取平均时同一个网络算了两遍；
    #     同一个文件夹里两组的折模型相同（比如组名只差大小写，在大小写不分的文件系统上是同一个文件），
    #     那一组就会由见过它的网络来认 ***
    first_of: Dict[str, Path] = {}
    same: List[str] = []
    for run in runs:
        for g in held:
            path = run / f"fold_{g}.pt"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in first_of:
                same.append(f"{first_of[digest]} 和 {path}")
            else:
                first_of[digest] = path
    if same:
        return _fail("这些折模型内容相同（抄来的文件夹？同一个种子跑了两次？组名只差大小写？）：\n  " + "\n  ".join(same))
    try:
        nets = [{g: tp.load_net(run / f"fold_{g}.pt") for g in held} for run in runs]
        baseline = tp.load_net(args.baseline) if args.baseline is not None else None
    except ValueError as err:
        return _fail(str(err))

    def progress(done, count, name):
        print(f"  留出 {done}/{count}：{name}", flush=True)

    result = check_average(scenes, group_of, held, nets, baseline=baseline, stress=args.stress, progress=progress)
    loose = [s[0] for s in scenes if s[0] not in groups]
    header = [f"用了 {len(runs)} 个训练输出文件夹（每个文件夹里取没见过留出那一组的 fold_<组>.pt）："]
    header += [f"  {k}. {run}" for k, run in enumerate(runs, start=1)]
    header += [
        f"分组：{args.groups}",
        "没写进分组的画面（各自一组）：" + ("、".join(loose) if loose else "没有"),
        f"标注：{args.notes}；图片：{args.pictures}",
        f"画面 {len(scenes)} 个；每个画面每一类最多 {args.per_class} 个小块；取小块的种子 {args.sample_seed}",
        "类别：" + "、".join(rg.CLASSES) + "（膜 / 有纹的料层 / 黑 / 虚的 / 白）",
    ]
    if args.holdout_only is not None:
        header.append(f"只轮流留出名字以 {args.holdout_only} 开头的组")
    if args.baseline is not None:
        header.append(f"旧模型：{args.baseline}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_text(result, header), encoding="utf-8-sig")
    passed = tp.gates(result["total"])["passed"]
    print(f"报告：{out}")
    print("取平均的结果：" + ("通过的条件都满足" if passed else "通过的条件没有全部满足，见报告"))
    if baseline is None:
        print("和旧模型比：没有给旧模型（--baseline），没有比")
    else:
        verdict = tp.compare(result["total"], result["total_baseline"])
        print("和旧模型比：" + ("过了" if verdict["passed"] else "没有过，见报告"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
