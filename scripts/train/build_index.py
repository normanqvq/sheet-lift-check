# -*- coding: utf-8 -*-
"""Turn a batch of pictures that was taken in a fixed order into an index (index.csv).

    python build_index.py --folder pictures --per-sheet 6 --station A --batch A
                          [--out index.csv] [--exclude a.png,b.png] [--exclude-file list.txt]
                          [--unclear a.png,b.png] [--date YYYY-MM-DD] [--by-name] [--overwrite]

Fixed order for every sheet, N pictures (4, 6 or 8):
    1, 2   untouched sheet       picture 1 is the "before" of every row; 2 is "fail"
    3      film held by the tool  ok
    4      released, fell back    partial
    then "held, released" repeats
So the labels follow from the order (label_source is "staged").

*** The order comes from the time in the file names. If pictures were deleted or renamed, ***
*** all later labels shift. List the pictures of a spoilt sheet with --exclude instead.   ***
"""

from __future__ import annotations

import argparse
import csv
import datetime
import re
import sys
from pathlib import Path

COLUMNS = ("pair_id", "station", "sheet_id", "attempt", "before", "after", "label", "label_source", "batch", "date")
PICTURES = (".bmp", ".png", ".tif", ".tiff")
# 每片料拍几张；第 1 张是吸前图，所以清单里每片料是 N - 1 行
PER_SHEET = (4, 6, 8)
# 文件名里的时间：年月日时分秒，后面可以跟 3 位毫秒。前后不能再挨着别的数字。
# 毫秒只认 3 位：1 位或 2 位的写法分不清是“不补零的毫秒”还是“十分之一秒”，认错了同一秒里的两张图顺序会反。
STAMP = re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{3})?(?!\d)")

# ======== 顺序和标签 ======== #


def labels_for(per_sheet: int) -> list[str]:
    """一片料第 2 张到最后一张的标签。"""
    if per_sheet not in PER_SHEET:
        raise ValueError(f"--per-sheet 只能是 {PER_SHEET} 之一，收到的是 {per_sheet}")
    return ["fail"] + ["ok", "partial"] * ((per_sheet - 2) // 2)


def stamp_of(name: str):
    """从文件名里读出拍摄时间；读不出就返回 None。文件名里有两处像时间的数字时也返回 None（分不清用哪个）。"""
    found = STAMP.findall(name)
    if len(found) != 1:
        return None
    y, mo, d, h, mi, s, ms = found[0]
    try:
        return datetime.datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), int(ms or "0") * 1000)
    except ValueError:
        return None


def names_from(text: str | None, file: str | None) -> list[str]:
    """命令行里逗号分隔的文件名，加上文本文件里每行一个的文件名。只留文件名本身（不带文件夹）。"""
    out = [s.strip() for s in (text or "").split(",") if s.strip()]
    if file:
        try:
            lines = Path(file).read_bytes().decode("utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError) as e:
            raise ValueError(f"读不了 {file}（{type(e).__name__}）：要 UTF-8 编码的文本，每行一个文件名") from None
        out += [s.strip() for s in lines if s.strip() and not s.strip().startswith("#")]
    return [Path(s).name for s in out]


def natural_key(name: str) -> list:
    """按文件名排序用的键：数字按大小比（2 排在 10 前面），字母不分大小写。

    *** 和 Windows 资源管理器里看到的顺序一致。按普通的字符串排的话 10.bmp 会排在 2.bmp 前面，
        人在资源管理器里核对过“按名字排就是拍摄顺序”，程序排出来的却是另一个顺序 ***
    """
    # 只认 0 到 9：上标数字（²）这类字符 str.isdigit() 也算数字，int() 却转不了
    return [int(t) if re.fullmatch(r"[0-9]+", t) else t.casefold() for t in re.split(r"([0-9]+)", name)]


def is_picture(p: Path) -> bool:
    # 以点开头的是隐藏文件（比如从 Mac 拷过来时带上的 ._Image_xxx.bmp），不是照片
    return p.is_file() and p.suffix.lower() in PICTURES and not p.name.startswith(".")


def leftovers(folder: Path) -> list[str]:
    """文件夹里没有用到的东西，写成给人看的几句话。JPG 单独提醒：有损压缩的图不能用。"""
    others = [p for p in folder.iterdir() if not is_picture(p) and not p.name.startswith(".")]
    files = [p for p in others if p.is_file()]
    lossy = [p.name for p in files if p.suffix.lower() in (".jpg", ".jpeg")]
    dirs = [p.name for p in others if p.is_dir()]
    out = []
    if lossy:
        out.append(f"*** 文件夹里有 {len(lossy)} 个 JPG 没有用（例如 {lossy[0]}）：JPG 是有损压缩的，不能用来训练。"
                   "正式的图如果存成了 JPG，要重新存成 BMP 或 PNG ***")
    if dirs:
        out.append(f"*** 有 {len(dirs)} 个子文件夹没有看（例如 {dirs[0]}）：照片要直接放在这个文件夹里 ***")
    return out


def ordered_pictures(folder: Path, by_name: bool = False, skip=()) -> list[tuple[Path, datetime.datetime | None]]:
    """文件夹里的照片（不进子文件夹），按拍摄顺序排好，返回 [(路径, 文件名里的时间)]。

    skip：不用的文件名（--exclude）。先把它们去掉，再检查时间和顺序：
    多存了一份的图（“xxx - 副本.bmp”）正是靠写进 --exclude 来去掉的，不能反过来先被它卡住。
    """
    if not folder.is_dir():
        raise ValueError(f"找不到文件夹 {folder}")
    files = sorted((p for p in folder.iterdir() if is_picture(p)), key=lambda p: (natural_key(p.name), p.name))
    if not files:
        raise ValueError(f"{folder} 里没有照片（认 {PICTURES} 这几种格式，不进子文件夹）")
    skip = set(skip)
    gone = sorted(skip - {p.name for p in files})
    if gone:
        # 写错的文件名如果悄悄忽略，该去掉的图就留在了清单里
        raise ValueError(f"--exclude 里有 {len(gone)} 个文件名在文件夹里找不到（例如 {gone[:3]}）")
    files = [p for p in files if p.name not in skip]
    if not files:
        raise ValueError(f"{folder} 里的照片全部写进了 --exclude，没有剩下的")
    stamps = [stamp_of(p.name) for p in files]
    if by_name:
        # 明说按文件名排：时间读得出的仍然带上（用来写日期），但不用它排序
        return list(zip(files, stamps))
    missing = [p.name for p, t in zip(files, stamps) if t is None]
    if missing:
        raise ValueError(f"有 {len(missing)} 个文件的名字里读不出拍摄时间（例如 {missing[:3]}）。"
                         "顺序靠相机软件自动生成的文件名（Image_年月日时分秒毫秒）；文件被改过名时，"
                         "确认按文件名排序就是拍摄顺序之后加 --by-name")
    pairs = sorted(zip(files, stamps), key=lambda x: (x[1], x[0].name))
    same = [a[0].name for a, b in zip(pairs, pairs[1:]) if a[1] == b[1]]
    if same:
        # 两张图时间完全相同时先后分不出来，而标签正是靠先后定的
        raise ValueError(f"有文件的拍摄时间完全相同（例如 {same[:3]}）：是不是同一张图存了两份？请把多余的用 --exclude 列出来")
    # 不带毫秒的名字按“这一秒的开头”算：它和另一张图落在同一秒里时，谁先谁后其实不知道
    no_ms = lambda p: STAMP.search(p.name).group(7) is None
    unsure = [b[0].name for a, b in zip(pairs, pairs[1:])
              if (no_ms(a[0]) or no_ms(b[0])) and a[1].replace(microsecond=0) == b[1].replace(microsecond=0)]
    if unsure:
        raise ValueError(f"有两张图拍在同一秒里，而文件名里的时间不带毫秒（例如 {unsure[:3]}）：先后分不清，标签会排错。"
                         "请对着图确认先后；拿不准的那片料，把它的每一张都写进 --exclude")
    return pairs


# ======== 生成清单 ======== #


def build(folder, per_sheet: int, station: str, batch: str, exclude=(), unclear=(), date: str | None = None,
          by_name: bool = False, relative_to: Path | None = None) -> tuple[list[dict], list[dict]]:
    """返回（清单的行, 每片料的概况）。不写文件。

    exclude：不用的文件名（拍乱的料片的每一张）。unclear：这些吸后图的那一行标成 unclear（留在清单里，报告会数它们）。
    relative_to：清单放在哪个文件夹；照片就在这个文件夹里时只写文件名，否则写完整路径。
    """
    folder = Path(folder)
    kinds = labels_for(per_sheet)
    for text, what in ((station, "--station"), (batch, "--batch")):
        if not re.fullmatch(r"[A-Za-z0-9_]+", text or ""):
            # 编号里用了连字符当分隔，所以批次名和工位名里不能有；逗号和空格会弄坏 CSV
            raise ValueError(f"{what} 只能用字母、数字和下划线，收到的是 {text!r}")
    if date is not None:
        try:
            date = datetime.date.fromisoformat(date).isoformat()
        except ValueError:
            raise ValueError(f"--date 要写成 2026-12-03 这样的格式，收到的是 {date!r}") from None
    exclude, unclear = list(exclude), list(unclear)
    both = sorted(set(exclude) & set(unclear))
    if both:
        raise ValueError(f"这些文件同时写在了 --exclude 和 --unclear 里：{both[:3]}")
    used = ordered_pictures(folder, by_name, skip=exclude)
    present = {p.name for p, _ in used}
    gone = [n for n in unclear if n not in present]
    if gone:
        raise ValueError(f"--unclear 里有 {len(gone)} 个文件名在文件夹里找不到（例如 {gone[:3]}）")
    if len(used) % per_sheet:
        raise ValueError(f"去掉 --exclude 的 {len(set(exclude))} 张之后还有 {len(used)} 张照片，不是每片料 {per_sheet} 张的整数倍"
                         f"（多出 {len(used) % per_sheet} 张）。有料片拍乱了或少拍了：找出是哪一片，把它的每一张都写进 --exclude")
    where = (lambda p: p.name) if relative_to is not None and Path(relative_to).resolve() == folder.resolve() \
        else (lambda p: str(p.resolve()))
    rows, sheets = [], []
    for k in range(len(used) // per_sheet):
        group = used[k * per_sheet : (k + 1) * per_sheet]
        first, t0 = group[0]
        if date is None and t0 is None:
            raise ValueError(f"{first.name} 的名字里读不出拍摄时间，日期无从知道：请加 --date 2026-12-03 这样的选项")
        # 整片料用第 1 张的日期：跨过零点的料片不会被拆成两天
        day = date or t0.date().isoformat()
        sheet_id = f"{batch}-{k + 1:03d}"
        if first.name in unclear:
            # 第 1 张是这片料所有行的吸前图，它不能用的话整片料都不能用
            raise ValueError(f"{first.name} 是第 {k + 1} 片料的第 1 张（吸前图），不能标成 unclear："
                             "这片料不用的话，把它的每一张都写进 --exclude")
        for j, ((pic, _), kind) in enumerate(zip(group[1:], kinds), 2):
            rows.append(dict(pair_id=f"{sheet_id}-{j}", station=station, sheet_id=sheet_id, attempt=str(j - 1),
                             before=where(first), after=where(pic),
                             label="unclear" if pic.name in unclear else kind,
                             label_source="staged", batch=batch, date=day))
        times = [t for _, t in group]
        known = all(t is not None for t in times)
        sheets.append(dict(sheet_id=sheet_id, first=first.name, last=group[-1][0].name, date=day,
                           names=[p.name for p, _ in group], start=times[0], end=times[-1],
                           seconds=(times[-1] - times[0]).total_seconds() if known else None,
                           gaps=[(b - a).total_seconds() for a, b in zip(times, times[1:])] if known else None))
    return rows, sheets


def misplaced(times: list, per_sheet: int) -> list[int]:
    """按每片 per_sheet 张切开之后，哪几片料“片内相邻两张的间隔比它和邻片之间的间隔还长”。返回片的序号（从 0 起）。

    换一片料要取下旧的、放上新的，通常比片内两张之间隔得久。反过来的那几片，多半是切的位置不对。
    """
    n = len(times) // per_sheet
    out = []
    for k in range(n):
        part = times[k * per_sheet : (k + 1) * per_sheet]
        inner = max((b - a).total_seconds() for a, b in zip(part, part[1:]))
        around = []
        if k > 0:
            around.append((part[0] - times[k * per_sheet - 1]).total_seconds())
        if k < n - 1:
            around.append((times[(k + 1) * per_sheet] - part[-1]).total_seconds())
        if around and inner > min(around):
            out.append(k)
    return out


def other_cuts(times: list, per_sheet: int, n_bad: int) -> list[tuple[int, int, int, int]]:
    """换一种切法（每片的张数不同，或者开头先跳过几张）之后，不对的片明显变少的那些切法。

    返回 [(每片张数, 开头跳过的张数, 片数, 不对的片数)]，最整齐的排在前面。
    “明显变少”指不对的片不超过一成，并且所占的比例不到现在的一半：只是碰巧少几片的切法不算。
    开头不跳的切法要求总张数能整除（否则清单本来就生成不了）；开头跳过几张的切法，末尾凑不满一片的几张不算。

    *** 间隔只能看出“最慢的那一步每隔几张出现一次、落在哪里”，看不出那一步是不是换料片 ***
    """
    n = len(times) // per_sheet
    out = []
    for other in PER_SHEET:
        for skip in range(other):
            if (other, skip) == (per_sheet, 0) or (skip == 0 and len(times) % other):
                continue
            m = (len(times) - skip) // other
            if m < 2:
                continue
            fewer = len(misplaced(times[skip : skip + m * other], other))
            if fewer <= 0.1 * m and fewer * n < 0.5 * n_bad * m:
                out.append((other, skip, m, fewer))
    return sorted(out, key=lambda c: (c[3] / c[2], c[1], c[0] != per_sheet))


def timing_warnings(sheets: list[dict], per_sheet: int) -> list[str]:
    """从拍摄时间看切的位置对不对。"""
    if len(sheets) < 2 or any(s["seconds"] is None for s in sheets):
        return ["文件名里没有时间：没法从拍摄间隔核对每片料切的位置，只能逐张看图"] if len(sheets) >= 2 else []
    times = [stamp_of(n) for s in sheets for n in s["names"]]
    if times != sorted(times):
        return ["*** 照片不是按时间先后排的（用了 --by-name）：拍摄间隔核对不了，请逐张看图 ***"]
    bad = misplaced(times, per_sheet)
    if not bad:
        return []
    named = f"（{', '.join(sheets[k]['sheet_id'] for k in bad[:8])}{' 等' if len(bad) > 8 else ''}）"
    # 换一种切法，如果不对的片明显变少，多半是 --per-sheet 写错了，或者开头多了几张不属于任何料片的图
    better = other_cuts(times, per_sheet, len(bad)) if len(bad) >= max(2, 0.2 * len(sheets)) else []
    if better:
        other, skip, m, fewer = better[0]
        out = [f"*** 有 {len(bad)} 片料，片内相邻两张隔得比换料片还久{named} ***"]
        if skip == 0:
            out.append(f"*** 按每片 {other} 张来切，间隔整齐得多（{m} 片里只有 {fewer} 片不对）：实际是不是每片拍了 {other} 张？"
                       "那样的话标签是整体错位的 ***")
        else:
            out.append(f"*** 从第 {skip + 1} 张开始、按每片 {other} 张来切，间隔整齐得多（{m} 片里只有 {fewer} 片不对）："
                       f"也就是说，最慢的那一步每 {other} 张出现一次，但落在现在每片料的第 {skip + 1} 张之前，不在换料片的地方。"
                       f"如果最慢的一步确实是换料片，清单就切错了位（开头是不是有 {skip} 张不属于任何料片的图？）；"
                       "如果最慢的是别的步骤（比如把膜放上吸嘴），清单可能没有错。请对着图核对 ***")
        return out
    if 2 * len(bad) <= len(sheets):
        return [f"*** 有 {len(bad)} 片料，片内相邻两张隔得比换料片还久{named}：可能只是中途停了一下，"
                "也可能这里多拍、少拍了一张（那样的话这几片的标签是错位的）。请对着这几片料的图核对 ***"]
    return [f"*** {len(sheets)} 片料里有 {len(bad)} 片，片内相邻两张隔得比换料片还久{named}。过半的料片都这样，光看间隔分不清是哪一种："
            "拍的节奏本来就不规则，还是清单整体切错了位。"
            "这一批的间隔不能当依据：请逐张看图，并看 cv_trial.py 报告里“核对清单”那几行 ***"]


LIST_TITLE = "每片料的第 1 张："


def summary(rows: list[dict], sheets: list[dict], per_sheet: int, notes=()) -> list[str]:
    """给人看的概况：多少片料、每种标签多少行、每片料拍了多久、哪里可能切错了位。

    LIST_TITLE 这一行之前的是要在屏幕上打出来的；之后是每片料一行的明细（只写进文件）。
    """
    count = lambda label: sum(1 for r in rows if r["label"] == label)
    lines = [f"料片 {len(sheets)} 片，每片 {per_sheet} 张，清单 {len(rows)} 行："
             f"成功（ok）{count('ok')}，脱落（partial）{count('partial')}，没分离（fail）{count('fail')}，看不出（unclear）{count('unclear')}",
             f"第 1 片料的 {per_sheet} 张依次是：{', '.join(sheets[0]['names'])}"]
    timed = [s for s in sheets if s["seconds"] is not None]
    if timed:
        secs = sorted(s["seconds"] for s in timed)
        lines.append(f"一片料从第 1 张到最后一张：最短 {secs[0]:.0f} 秒，中间值 {secs[len(secs) // 2]:.0f} 秒，最长 {secs[-1]:.0f} 秒")
        between = [(b["start"] - a["end"]).total_seconds() for a, b in zip(timed, timed[1:])]
        inside = max((g for s in timed for g in s["gaps"]), default=0.0)
        lines.append(f"片内相邻两张最长隔了 {inside:.0f} 秒；" + (
            f"换料片最短隔了 {min(between):.0f} 秒" if between else "只有一片料"))
    lines += timing_warnings(sheets, per_sheet) + list(notes)
    lines.append(LIST_TITLE)
    lines += [f"  {s['sheet_id']}  {s['first']}" + ("" if s["seconds"] is None else f"  共 {s['seconds']:.0f} 秒") for s in sheets]
    return lines


def write_index(path: Path, rows: list[dict]) -> None:
    """带 BOM 的 UTF-8：Excel 打开不乱码，dataset.read_index 也认。"""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


# ======== 入口 ======== #


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description="把按固定顺序拍的照片整理成清单")
    p.add_argument("--folder", required=True, help="照片文件夹（一种膜、一次拍摄一个文件夹）")
    p.add_argument("--per-sheet", type=int, required=True, help="每片料拍了几张：4、6 或 8")
    p.add_argument("--station", required=True, help="工位名，例如 A（字母、数字、下划线）")
    p.add_argument("--batch", required=True, help="这一批的名字，例如 batch1；料片编号用它开头，不同的批次不能重名")
    p.add_argument("--out", help="清单文件；不写就是照片文件夹里的 index.csv")
    p.add_argument("--exclude", help="不用的照片，文件名用逗号分隔（拍乱的料片要把它的每一张都列出来）")
    p.add_argument("--exclude-file", help="同上，写在文本文件里，每行一个文件名")
    p.add_argument("--unclear", help="这些吸后图看不出状态：那一行标成 unclear，文件名用逗号分隔")
    p.add_argument("--date", help="拍摄日期，2026-12-03 这样的格式；不写就用文件名里的日期")
    p.add_argument("--by-name", action="store_true", help="文件名里没有时间时，按文件名排序当作拍摄顺序")
    p.add_argument("--overwrite", action="store_true", help="清单已经存在时覆盖它（手工改过的内容会丢）")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    folder = Path(args.folder)
    out = Path(args.out) if args.out else folder / "index.csv"
    if out.exists() and not args.overwrite:
        # 清单生成之后可能被人改过（比如把个别行改成 unclear）：不悄悄盖掉
        raise ValueError(f"{out} 已经存在。确认要重新生成的话加 --overwrite")
    rows, sheets = build(folder, args.per_sheet, args.station, args.batch,
                         exclude=names_from(args.exclude, args.exclude_file), unclear=names_from(args.unclear, None),
                         date=args.date, by_name=args.by_name, relative_to=out.parent)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_index(out, rows)
    text = summary(rows, sheets, args.per_sheet, leftovers(folder))
    out.with_name(out.stem + "_sheets.txt").write_text("\n".join(text) + "\n", encoding="utf-8-sig")
    # 明细只写进文件；概况和所有的提醒都打在屏幕上
    print("\n".join(text[: text.index(LIST_TITLE)]))
    print("清单已保存：", out)
    print("*** 标签是按拍摄顺序定的，程序只按张数切：训练之前把每片料的图按顺序看一遍，确认没有拍乱 ***")
    return out


def run() -> None:
    """命令行入口：只说原因，不打出一长串报错。"""
    try:
        main()
    except ValueError as e:
        raise SystemExit(f"没有生成清单：{e}") from None


if __name__ == "__main__":
    run()
