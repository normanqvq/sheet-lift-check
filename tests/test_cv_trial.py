"""build_index.py (pictures shot in a fixed order -> index) and cv_trial.py (cross-validation by sheet).

Synthetic pictures only. Each made-up sheet has two pictures before the pull, then lifted / not lifted pairs.
"""

import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
sys.path.insert(0, str(ROOT / "tests"))
import build_index as bi  # noqa: E402
import cv_trial as cv  # noqa: E402
import dataset as ds  # noqa: E402
import test_band_mode as bm  # noqa: E402

pc = ds.pc


def stamp(t):
    return t.strftime("%Y%m%d%H%M%S") + f"{t.microsecond // 1000:03d}"


def staged_folder(folder, n_sheets=4, per_sheet=6, seed=0, start=datetime.datetime(2026, 12, 3, 14, 0, 0), ext=".png"):
    """Pictures of n_sheets sheets in shooting order; returns the file names in that order."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t, names = start, []
    for _ in range(n_sheets):
        base = bm.film(rng)
        for kind in ["flat", "flat"] + ["taut", "dropped"] * ((per_sheet - 2) // 2):
            t += datetime.timedelta(seconds=float(rng.uniform(3, 9)))
            names.append(f"Image_{stamp(t)}{ext}")
            bm.write(folder / names[-1], bm.shot(base, rng, kind))
        t += datetime.timedelta(seconds=40)
    r = bm.ROI
    (folder / "roi.json").write_text(json.dumps(dict(x=r.x, y=r.y, w=r.w, h=r.h, corner_x=r.corner_x, corner_y=r.corner_y,
                                                    image_w=bm.W, image_h=bm.H)), encoding="utf-8")
    return names


def index_of(folder, per_sheet=6, extra=()):
    return bi.main(["--folder", str(folder), "--per-sheet", str(per_sheet), "--station", "B", "--batch", "batch1", *extra])


def table(text, name):
    line = next(l for l in text.splitlines() if l.startswith(name + " "))
    return tuple(int(v) for v in line[len(name):].split()[:3])


# ---- build_index ----

def test_six_pictures_per_sheet_become_five_rows_labelled_by_the_order(tmp_path):
    folder = tmp_path / "批 次 一"
    names = staged_folder(folder, 4)
    out = index_of(folder)
    assert out == folder / "index.csv" and out.read_bytes().startswith(b"\xef\xbb\xbf")
    rows = ds.read_index(out)
    assert len(rows) == 20
    for s in range(4):
        part = rows[s * 5 : (s + 1) * 5]
        assert [r["label"] for r in part] == ["fail", "ok", "partial", "ok", "partial"]
        assert {Path(r["before"]).name for r in part} == {names[s * 6]}                 # picture 1 is the before picture of the sheet
        assert [Path(r["after"]).name for r in part] == names[s * 6 + 1 : (s + 1) * 6]
        assert {r["sheet_id"] for r in part} == {f"batch1-{s + 1:03d}"}
        assert [r["attempt"] for r in part] == ["1", "2", "3", "4", "5"]
    assert {r["label_source"] for r in rows} == {"staged"} and {r["date"] for r in rows} == {"2026-12-03"}
    assert len({r["pair_id"] for r in rows}) == 20
    ds.check_pairs(rows)
    assert len(set(ds.sheet_groups(rows))) == 4                                           # one group per sheet
    raw = out.read_text(encoding="utf-8-sig").splitlines()
    assert raw[1].split(",")[4] == names[0]                                               # bare names: the folder can be moved
    note = (folder / "index_sheets.txt").read_text(encoding="utf-8-sig")
    assert "料片 4 片，每片 6 张，清单 20 行" in note and "成功（ok）8，脱落（partial）8，没分离（fail）4" in note
    assert all(f"batch1-{s + 1:03d}  {names[s * 6]}" in note for s in range(4))


@pytest.mark.parametrize("n,labels", [(4, ["fail", "ok", "partial"]), (6, ["fail", "ok", "partial", "ok", "partial"]),
                                      (8, ["fail", "ok", "partial", "ok", "partial", "ok", "partial"])])
def test_label_pattern_for_each_allowed_count(tmp_path, n, labels):
    assert bi.labels_for(n) == labels
    names = staged_folder(tmp_path / "d", 2, per_sheet=n)
    rows = ds.read_index(index_of(tmp_path / "d", n))
    assert [r["label"] for r in rows] == labels * 2 and Path(rows[n - 1]["before"]).name == names[n]
    for bad in (2, 3, 5, 7, 10):
        with pytest.raises(ValueError, match="per-sheet"):
            bi.labels_for(bad)


def test_time_in_the_file_name_is_read_strictly():
    assert bi.stamp_of("Image_20261201175812327.bmp") == datetime.datetime(2026, 12, 1, 17, 58, 12, 327000)
    assert bi.stamp_of("20261201175812.png") == datetime.datetime(2026, 12, 1, 17, 58, 12)
    # 15 or 16 digits: one or two digits after the seconds could be tenths or unpadded milliseconds, so they are not guessed
    for name in ("x.bmp", "Image_20261301000000000.bmp", "Image_202612011758123270.bmp", "a_2026120117581205.png",
                 "a_202612011758125.png", "Image_20261201175812327_20261201175813000.bmp", "Image_1.bmp"):
        assert bi.stamp_of(name) is None


def test_order_follows_the_time_not_the_name_unless_asked(tmp_path):
    for name in ("B_20261203140000000.png", "A_20261203140005000.png"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("not a picture", encoding="utf-8")
    assert [p.name for p, _ in bi.ordered_pictures(tmp_path)] == ["B_20261203140000000.png", "A_20261203140005000.png"]
    assert [p.name for p, _ in bi.ordered_pictures(tmp_path, by_name=True)] == ["A_20261203140005000.png", "B_20261203140000000.png"]
    (tmp_path / "C_20261203140005000.png").write_bytes(b"y")                 # same instant as A: the order cannot be known
    with pytest.raises(ValueError, match="完全相同"):
        bi.ordered_pictures(tmp_path)
    (tmp_path / "C_20261203140005000.png").unlink()
    (tmp_path / "renamed.png").write_bytes(b"z")
    with pytest.raises(ValueError, match="by-name"):
        bi.ordered_pictures(tmp_path)
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "sub").mkdir()
    (tmp_path / "empty" / "sub" / "Image_20261203140000000.png").write_bytes(b"x")       # sub-folders are not searched
    with pytest.raises(ValueError, match="没有照片"):
        bi.ordered_pictures(tmp_path / "empty")
    with pytest.raises(ValueError, match="找不到文件夹"):
        bi.ordered_pictures(tmp_path / "nowhere")


def test_a_missing_picture_is_refused_and_a_broken_sheet_can_be_left_out(tmp_path):
    folder = tmp_path / "d"
    names = staged_folder(folder, 3)
    (folder / names[9]).unlink()                                             # sheet 2 lost its 4th picture
    with pytest.raises(ValueError, match="整数倍"):
        index_of(folder)
    broken = [n for n in names[6:12] if n != names[9]]
    with pytest.raises(ValueError, match="找不到"):
        index_of(folder, extra=["--exclude", ",".join(broken) + ",Image_typo.png"])
    listing = tmp_path / "void.txt"
    listing.write_text("# sheet 2 went wrong\n" + "\n".join(broken[2:]) + "\n", encoding="utf-8-sig")
    out = index_of(folder, extra=["--exclude", ",".join(broken[:2]), "--exclude-file", str(listing)])
    rows = ds.read_index(out)
    assert len(rows) == 10 and [r["sheet_id"] for r in rows[5:]] == ["batch1-002"] * 5
    assert Path(rows[5]["before"]).name == names[12]                         # the third sheet shot is now the second in the index
    assert not {Path(r[k]).name for r in rows for k in ("before", "after")} & set(broken)
    with pytest.raises(ValueError, match="已经存在"):                          # a hand-edited index is not silently replaced
        index_of(folder, extra=["--exclude", ",".join(broken)])
    assert len(ds.read_index(index_of(folder, extra=["--exclude", ",".join(broken), "--overwrite"]))) == 10


def test_unclear_pictures_stay_in_the_index_and_a_before_picture_cannot_be_unclear(tmp_path):
    folder = tmp_path / "d"
    names = staged_folder(folder, 2)
    out = index_of(folder, extra=["--unclear", names[3]])
    raw = out.read_text(encoding="utf-8-sig").splitlines()
    assert sum(",unclear," in l for l in raw) == 1 and names[3] in next(l for l in raw if ",unclear," in l)
    dropped = []
    assert len(ds.read_index(out, dropped=dropped)) == 9 and len(dropped) == 1
    with pytest.raises(ValueError, match="吸前图"):
        index_of(folder, extra=["--unclear", names[6], "--overwrite"])
    with pytest.raises(ValueError, match="同时"):
        bi.build(folder, 6, "B", "b", exclude=names[:6], unclear=[names[3]])


def test_sheet_that_crosses_midnight_keeps_one_date_and_bad_names_are_refused(tmp_path):
    folder = tmp_path / "d"
    staged_folder(folder, 2, start=datetime.datetime(2026, 12, 3, 23, 59, 40))
    rows, sheets = bi.build(folder, 6, "B", "b1")
    assert {r["date"] for r in rows[:5]} == {"2026-12-03"} and {r["date"] for r in rows[5:]} == {"2026-12-04"}
    assert Path(rows[0]["after"]).is_absolute()                               # no index folder given: full paths
    assert all(s["seconds"] > 0 and len(s["gaps"]) == 5 for s in sheets)
    assert {r["date"] for r in bi.build(folder, 6, "B", "b1", date="2026-12-05")[0]} == {"2026-12-05"}
    for station, batch in (("S 3", "b"), ("B", "12-03"), ("", "b"), ("B", "a,b")):
        with pytest.raises(ValueError, match="只能用字母"):
            bi.build(folder, 6, station, batch)
    with pytest.raises(ValueError, match="--date"):
        bi.build(folder, 6, "B", "b", date="2026/12/05")


def test_pictures_without_a_time_need_by_name_and_a_date(tmp_path):
    folder = tmp_path / "d"
    names = staged_folder(folder, 2)
    for i, n in enumerate(names):
        (folder / n).rename(folder / f"p{i:02d}.png")
    with pytest.raises(ValueError, match="by-name"):
        bi.build(folder, 6, "B", "b")
    with pytest.raises(ValueError, match="--date"):
        bi.build(folder, 6, "B", "b", by_name=True)
    rows, sheets = bi.build(folder, 6, "B", "b", by_name=True, date="2026-12-03", relative_to=folder)
    assert [r["after"] for r in rows[:5]] == [f"p{i:02d}.png" for i in range(1, 6)] and sheets[0]["seconds"] is None
    assert "每片料的第 1 张" in "\n".join(bi.summary(rows, sheets, 6))


def test_a_cut_that_does_not_match_the_shooting_is_pointed_out(tmp_path, capsys):
    folder = tmp_path / "d"
    staged_folder(folder, 10, per_sheet=8)
    index_of(folder, 4)                                                      # 80 pictures divide by 4 as well: no error
    said = capsys.readouterr().out
    note = (folder / "index_sheets.txt").read_text(encoding="utf-8-sig")
    for text in (said, note):
        assert "片内相邻两张隔得比换料片还久" in text and "按每片 8 张来切，间隔整齐得多（10 片里只有 0 片不对）" in text
    assert bi.LIST_TITLE in note and bi.LIST_TITLE not in said               # the per-sheet list goes to the file only
    index_of(folder, 8, extra=["--overwrite"])
    said = capsys.readouterr().out
    assert "隔得比换料片还久" not in said and "来切" not in said and "料片 10 片，每片 8 张，清单 70 行" in said
    # one sheet with a picture too many and a later one with a picture too few: the total still divides
    other = tmp_path / "e"
    names = staged_folder(other, 12)
    t = bi.stamp_of(names[17]) + datetime.timedelta(seconds=1)               # a 7th picture for sheet 3
    (other / f"Image_{stamp(t)}.png").write_bytes((other / names[17]).read_bytes() + b"x")
    (other / names[40]).unlink()                                             # sheet 7 loses one
    rows, sheets = bi.build(other, 6, "B", "b")
    head = "\n".join(bi.summary(rows, sheets, 6)).split(bi.LIST_TITLE)[0]
    assert len(rows) == 60 and "有 5 片料，片内相邻两张隔得比换料片还久（b-003, b-004, b-005, b-006, b-007）" in head
    assert "来切" not in head and "这几片的标签是错位的" in head               # no other cut fits either
    times = [bi.stamp_of(n) for s in sheets for n in s["names"]]
    assert bi.misplaced(times, 6) == [2, 3, 4, 5, 6]                         # from the sheet with the extra picture to the one that lost one


def timed(gaps, per_sheet):
    """Sheets as build() describes them, from the seconds that passed before every picture."""
    t, names = datetime.datetime(2026, 12, 3, 14), []
    for g in gaps:
        t += datetime.timedelta(seconds=float(g))
        names.append(f"Image_{stamp(t)}.bmp")
    return [dict(sheet_id=f"b-{k + 1:03d}", seconds=1.0, names=names[k * per_sheet : (k + 1) * per_sheet])
            for k in range(len(names) // per_sheet)]


def test_what_the_shooting_intervals_can_and_cannot_tell():
    regular = [45, 5, 6, 7, 6, 5] * 10
    assert bi.timing_warnings(timed(regular, 6), 6) == []
    # a stray shot before the first sheet and the last picture missing: every label is one picture late
    late = bi.timing_warnings(timed([1] + regular[:-1], 6), 6)
    assert len(late) == 2 and "有 10 片料" in late[0]
    assert "从第 2 张开始、按每片 6 张来切，间隔整齐得多（9 片里只有 0 片不对）" in late[1] and "开头是不是有 1 张不属于任何料片的图" in late[1]
    # one pause inside one sheet is not called a shift of everything after it
    paused = list(regular)
    paused[4 * 6 + 3] = 90
    one = bi.timing_warnings(timed(paused, 6), 6)
    assert len(one) == 1 and "有 1 片料，片内相邻两张隔得比换料片还久（b-005）" in one[0]
    assert "中途停了一下" in one[0] and "来切" not in one[0] and "整体" not in one[0]
    # guided by hand: a slow step inside one sheet the second time takes longer than changing the sheet, every time.
    # this index is right. the intervals only know where the slowest step is, and the text has to say so
    slow = bi.timing_warnings(timed([20, 3, 40, 8, 45, 8] * 10, 6), 6)
    assert len(slow) == 2 and "从第 5 张开始、按每片 6 张来切" in slow[1]
    assert "如果最慢的是别的步骤" in slow[1] and "清单可能没有错" in slow[1]
    # guided by hand and irregular: no cut is tidy, for a right index and for a shifted one alike
    rng = np.random.default_rng(3)

    def step(j):
        if j == 0:
            return rng.uniform(15, 40)                                       # change the sheet
        if j == 1:
            return rng.uniform(2, 5)                                         # second picture, nothing touched
        return rng.uniform(10, 60) if j % 2 == 0 else rng.uniform(5, 20)     # pull / release

    loose = [step(j) for _ in range(40) for j in range(6)]
    for gaps in (loose, [1.0] + loose[:-1]):
        said = bi.timing_warnings(timed(gaps, 6), 6)
        assert len(said) == 1 and "过半的料片都这样" in said[0] and "不能当依据" in said[0] and "来切" not in said[0]


def test_a_copy_or_a_file_without_a_time_is_left_out_by_naming_it(tmp_path):
    folder = tmp_path / "d"
    names = staged_folder(folder, 2)
    copy = names[3].replace(".png", " - 副本.png")
    (folder / copy).write_bytes((folder / names[3]).read_bytes())
    (folder / "test.png").write_bytes((folder / names[0]).read_bytes())
    with pytest.raises(ValueError, match="读不出拍摄时间"):
        bi.build(folder, 6, "B", "b")
    with pytest.raises(ValueError, match="完全相同"):
        bi.build(folder, 6, "B", "b", exclude=["test.png"])
    rows, _ = bi.build(folder, 6, "B", "b", exclude=["test.png", copy])     # what the message asks for now works
    assert len(rows) == 10 and [Path(r["after"]).name for r in rows[:5]] == names[1:6]
    with pytest.raises(ValueError, match="全部写进了"):
        bi.build(folder, 6, "B", "b", exclude=names + ["test.png", copy])


def test_a_name_without_milliseconds_next_to_another_picture_of_the_same_second_is_refused(tmp_path):
    for n in ("Image_20261203140000.png", "Image_20261203140000500.png", "Image_20261203140002000.png"):
        (tmp_path / n).write_bytes(b"x")
    with pytest.raises(ValueError, match="同一秒"):                           # 14:00:00 and 14:00:00.500: which was first?
        bi.ordered_pictures(tmp_path)
    (tmp_path / "Image_20261203140000500.png").unlink()
    assert [p.name for p, _ in bi.ordered_pictures(tmp_path)] == ["Image_20261203140000.png", "Image_20261203140002000.png"]


def test_by_name_uses_the_order_people_see_in_the_file_explorer(tmp_path):
    folder = tmp_path / "d"
    names = staged_folder(folder, 2)
    for i, n in enumerate(names, 1):
        (folder / n).rename(folder / f"{i}.png")                             # 1.png ... 12.png: as plain strings 10 sorts before 2
    rows, sheets = bi.build(folder, 6, "B", "b", by_name=True, date="2026-12-03", relative_to=folder)
    assert [r["after"] for r in rows[:5]] == ["2.png", "3.png", "4.png", "5.png", "6.png"] and rows[5]["before"] == "7.png"
    assert bi.natural_key("Img10.BMP") > bi.natural_key("img9.bmp") and bi.natural_key("a2") < bi.natural_key("a10")
    assert bi.natural_key("a2²3.bmp") == ["a", 2, "²", 3, ".bmp"]             # a superscript is a letter here, not a number
    text = "\n".join(bi.summary(rows, sheets, 6))
    assert "第 1 片料的 6 张依次是：1.png, 2.png, 3.png, 4.png, 5.png, 6.png" in text and "没法从拍摄间隔核对" in text


def test_hidden_files_are_ignored_and_jpg_or_sub_folders_are_mentioned(tmp_path, capsys):
    folder = tmp_path / "d"
    names = staged_folder(folder, 2)
    (folder / ("._" + names[0])).write_bytes(b"left by a copy from a Mac")
    (folder / names[3]).rename(folder / names[3].replace(".png", ".PNG"))    # upper-case extension is a picture too
    out = index_of(folder)
    assert "JPG" not in capsys.readouterr().out and len(ds.read_index(out)) == 10
    (folder / "preview.JPG").write_bytes(b"x")
    (folder / "sub").mkdir()
    index_of(folder, extra=["--overwrite"])
    said = capsys.readouterr().out
    assert "有 1 个 JPG 没有用" in said and "有 1 个子文件夹没有看" in said


def test_index_written_elsewhere_points_at_the_pictures(tmp_path):
    folder = tmp_path / "d"
    staged_folder(folder, 2)
    out = index_of(folder, extra=["--out", str(tmp_path / "lists" / "a.csv")])
    rows = ds.read_index(out)
    assert all(Path(r["after"]).exists() and Path(r["before"]).exists() for r in rows)
    assert (tmp_path / "lists" / "a_sheets.txt").exists()


def test_build_index_command_line_says_the_reason(tmp_path):
    folder = tmp_path / "d"
    names = staged_folder(folder, 2)
    (folder / names[-1]).unlink()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train" / "build_index.py"), "--folder", str(folder),
                        "--per-sheet", "6", "--station", "B", "--batch", "b"], capture_output=True)
    err = r.stderr.decode("utf-8", "replace")
    assert r.returncode != 0 and "没有生成清单" in err and "整数倍" in err and "Traceback" not in err
    assert not (folder / "index.csv").exists()


# ---- cv_trial: the split ----

def staged_groups(n_sheets=20):
    groups = [f"s{i // 5:02d}" for i in range(n_sheets * 5)]
    lifted = [i % 5 in (1, 3) for i in range(n_sheets * 5)]
    return groups, lifted


def test_plan_keeps_every_sheet_on_one_side_and_validates_every_pair_once():
    groups, lifted = staged_groups()
    rounds = cv.plan(groups, lifted, 5, 4, seed=1)
    seen = []
    for r in rounds:
        tr, va = r["train"], r["val"]
        assert tr and va and not {groups[i] for i in tr} & {groups[i] for i in va}
        assert sorted(tr + va) == list(range(100))
        seen += va
        inner_seen = []
        for itr, iva in r["inner"]:
            assert not {groups[tr[i]] for i in itr} & {groups[tr[i]] for i in iva}
            assert sorted(itr + iva) == list(range(len(tr)))
            inner_seen += iva
        assert len(r["inner"]) == 4 and sorted(inner_seen) == list(range(len(tr)))
    assert sorted(seen) == list(range(100))
    assert [r["val"] for r in cv.plan(groups, lifted, 5, 4, seed=1)] == [r["val"] for r in rounds]   # repeatable
    assert [r["val"] for r in cv.plan(groups, lifted, 5, 4, seed=2)] != [r["val"] for r in rounds]


def test_fewer_training_sheets_leave_the_validation_part_alone():
    groups, lifted = staged_groups()
    full = cv.plan(groups, lifted, 5, 4, seed=1)
    few = cv.plan(groups, lifted, 5, 4, seed=1, train_sheets=8)
    for a, b in zip(few, full):
        assert a["val"] == b["val"] and set(a["train"]) < set(b["train"])
        assert len({groups[i] for i in a["train"]}) == 8 and len(a["train"]) == 40      # whole sheets, never part of one
        assert not {groups[i] for i in a["train"]} & {groups[i] for i in a["val"]}
    assert len({tuple(sorted({groups[i] for i in r["train"]})) for r in few}) > 1
    same = cv.plan(groups, lifted, 5, 4, seed=1, train_sheets=16)
    assert [r["train"] for r in same] == [r["train"] for r in full]
    for bad in (17, 1, 0):
        with pytest.raises(ValueError, match="train-sheets"):
            cv.plan(groups, lifted, 5, 4, seed=1, train_sheets=bad)
    with pytest.raises(ValueError, match="inner-folds 4 折，所以至少要 4 片"):
        cv.plan(groups, lifted, 5, 4, seed=1, train_sheets=3)                               # fewer sheets than inner folds


def test_plan_refuses_a_training_part_with_one_class():
    groups = [f"s{i}" for i in range(10)]
    with pytest.raises(ValueError, match="只有一类"):
        cv.plan(groups, [True] + [False] * 9, 5, 2)                                         # the only success is left out once
    with pytest.raises(ValueError, match="只有一类"):
        cv.plan(groups, [True, True] + [False] * 8, 2, 4, seed=0)
    with pytest.raises(ValueError):
        cv.plan(groups[:3], [True, False, True], 5, 2)                                      # fewer sheets than folds


def test_auc_on_hand_made_scores():
    assert cv.auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert cv.auc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0
    assert cv.auc([0.5, 0.5, 0.5], [True, False, False]) == 0.5
    assert cv.auc([0.9, 0.4, 0.6, 0.1], [True, True, False, False]) == 0.75
    assert np.isnan(cv.auc([0.9, 0.4], [True, True])) and np.isnan(cv.auc([], []))
    assert cv.fmt(float("nan")).startswith("算不出") and cv.fmt(0.5) == "0.500"


def test_auc_without_the_easy_rows_shows_a_method_that_only_sees_change():
    kinds = ["fail", "ok", "partial", "ok", "partial"] * 10
    lifted = [k == "ok" for k in kinds]
    scores = {i: (0.0 if k == "fail" else 0.5) for i, k in enumerate(kinds)}  # "something changed", nothing more
    rounds = [{"val": list(range(0, 25))}, {"val": list(range(25, 50))}]
    lines = cv.auc_lines("x", scores, lifted, rounds, kinds)
    assert lines[0] == "x：AUC 0.667（50 对合在一起）；各轮单独算 0.667 到 0.667"
    assert lines[1] == "  只比成功和脱落（去掉没分离的）：AUC 0.500（40 对合在一起）；各轮单独算 0.500 到 0.500"
    assert cv.auc_lines("x", scores, lifted, rounds) == lines[:1]
    # a round whose held-out part has one class has no AUC: the range must not look as if it covered every round
    one_class = cv.auc_lines("x", dict(enumerate([0.9, 0.1, 0.8, 0.2, 0.7, 0.6])), [True, False, True, False, True, True],
                             [{"val": [0, 1, 2, 3]}, {"val": [4, 5]}])
    assert one_class == ["x：AUC 1.000（6 对合在一起）；各轮单独算 1.000 到 1.000（2 轮里有 1 轮算不出，没有计入）"]
    no_fail = ["ok", "partial"] * 5
    assert len(cv.auc_lines("x", {i: 0.1 * i for i in range(10)}, [k == "ok" for k in no_fail], [{"val": list(range(10))}], no_fail)) == 1


def test_shuffling_keeps_the_label_counts_and_changes_the_order():
    kinds = ["fail", "ok", "partial", "ok", "partial"] * 12
    out = cv.shuffled(kinds, 0)
    assert sorted(out) == sorted(kinds) and out != kinds and out == cv.shuffled(kinds, 0) and out != cv.shuffled(kinds, 1)


# ---- cv_trial: whole runs ----

@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    folder = tmp_path_factory.mktemp("试训练") / "batch 1"
    staged_folder(folder, 30, seed=5)
    return index_of(folder)


def common(idx, out):
    return ["--index", str(idx), "--roi", str(idx.parent / "roi.json"), "--out", str(out), "--direction", "any"]


def test_rules_only_trial_from_the_staged_folder(staged, tmp_path):
    seen = []
    real = cv.ev.rules_method

    def spy(f_train, y_train, f_test, hard, base, band=None):
        seen.append((list(f_train), list(f_test), list(y_train), list(hard)))
        return real(f_train, y_train, f_test, hard, base, band)

    made = []
    real_features = cv.pc.features
    cv.pc.features = lambda *a, **k: made.append(real_features(*a, **k)) or made[-1]
    cv.ev.rules_method = spy
    try:
        report = cv.main(common(staged, tmp_path) + ["--band", "--no-gain", "--no-network"])
    finally:
        cv.ev.rules_method, cv.pc.features = real, real_features
    text = report.read_text(encoding="utf-8-sig")
    assert report.name == "trial_rules_seed0.txt" and text.startswith("起膜检测：按料片交叉验证的试训练（不是正式的测试结果）")
    assert table(text, "规则（直带）") == (0, 0, 0)
    assert "样本 150 对，30 片料（平均每片 5.0 对），拍摄日期 2026-12-03；成功 60 对，没成功 90 对" in text
    assert "脱落或只起一点（partial） 60" in text and "没分离（fail） 30" in text
    assert "每一轮训练用的料片：24 到 24 片" in text and "staged 150" in text and "不能对外引用" not in text
    assert "直带分数（不用训练，直接比大小）：AUC 1.000（150 对合在一起）；各轮单独算 1.000 到 1.000" in text
    assert "按料片数算，上限是 9.5%" in text and "对照试验" not in text
    assert "只按脱落的 60 对算，0 次误放时的上限是 4.9%；按料片数（30 片）算是 9.5%" in text
    assert "  只比成功和脱落（去掉没分离的）：AUC 1.000（120 对合在一起）" in text and "AUC 也有 0.67 左右" in text
    assert "没有训练图像网络（--no-network）" in text and "图像网络 [" not in text
    check = next(l for l in text.splitlines() if l.startswith("核对清单"))
    assert "“没分离”行（第 2 张对第 1 张，中间什么都没碰）30 对" in check and "*** 其中" not in text
    # the threshold of each round was fitted on rows of other sheets only, and every row was judged exactly once
    rows = ds.read_index(staged)
    # 120 further calls compared neighbouring pictures for the index check: those results never reach a method
    given = {id(f) for f_train, f_test, _, _ in seen for f in f_train + f_test}
    assert len(made) == 150 + 120
    made = [f for f in made if id(f) in given]
    groups, where = ds.sheet_groups(rows), {id(f): i for i, f in enumerate(made)}
    assert len(made) == 150 and len(seen) == 5
    judged = []
    for f_train, f_test, y_train, hard in seen:
        tr, te = [where[id(f)] for f in f_train], [where[id(f)] for f in f_test]
        assert not {groups[i] for i in tr} & {groups[i] for i in te}
        assert y_train == [rows[i]["label"] == "ok" for i in tr] and hard == [rows[i]["label"] == "fail" for i in tr]
        judged += te
    assert sorted(judged) == list(range(150))
    d = json.loads((tmp_path / "trial_rules_seed0.json").read_text(encoding="utf-8"))
    assert d["labels"] == {r["pair_id"]: r["label"] for r in rows} == d["labels_in_index"] and d["shuffled"] is False
    assert set(d["fold"].values()) == {0, 1, 2, 3, 4} and len(d["band_score"]) == 150 and "network" not in d
    by_sheet = {}
    for pid, f in d["fold"].items():
        by_sheet.setdefault(d["sheet"][pid], set()).add(f)
    assert len(by_sheet) == 30 and all(len(v) == 1 for v in by_sheet.values())             # a sheet is validated in one round only
    assert d["results"]["规则（直带）"]["false_accept"] == 0 and d["results"]["规则（直带）"]["n"] == 150
    assert d["decisions"]["规则（直带）"] == {r["pair_id"]: "ok" if r["label"] == "ok" else "ng" for r in rows}
    assert len(d["decisions"]["逻辑回归（变化量）"]) == 150 and len(d["logreg"]["scores"]) == 150 and len(d["logreg"]["thresholds"]) == 5
    assert d["boxes"] == {"network": None, "rules": pc.roi_key(bm.ROI)}
    # the limit the rule used in each round and the sheets each round trained on can be looked up afterwards
    assert len(d["rules"]) == 5 and all(r["limits"]["ok_band_score"] > 0 and "直带门限" in r["note"] for r in d["rules"])
    assert [len(t) for t in d["train_sheets"]] == [24] * 5
    for f, sheets in enumerate(d["train_sheets"]):
        assert not set(sheets) & {d["sheet"][pid] for pid, k in d["fold"].items() if k == f}
    assert "同一片料里紧挨着拍的两张吸后图 120 处" in text and "处几乎一样" not in text


def test_shuffled_labels_give_no_usable_rule(staged, tmp_path):
    report = cv.main(common(staged, tmp_path) + ["--band", "--no-gain", "--no-network", "--shuffle-labels"])
    text = report.read_text(encoding="utf-8-sig")
    assert report.name == "trial_rules_seed0_shuffled.txt" and "*** 对照试验：标签被打乱了" in text
    line = next(l for l in text.splitlines() if l.startswith("规则（直带） "))
    assert "没有结果" in line and "第 1 轮" in line
    auc = float(next(l for l in text.splitlines() if l.startswith("直带分数")).split("AUC ")[1].split("（")[0])
    assert 0.3 < auc < 0.7
    d = json.loads((tmp_path / "trial_rules_seed0_shuffled.json").read_text(encoding="utf-8"))
    assert d["shuffled"] is True and d["labels"] != d["labels_in_index"]
    assert sorted(d["labels"].values()) == sorted(d["labels_in_index"].values())
    assert "规则（直带）" in d["no_result"] and "规则（直带）" not in d["results"]


def test_fewer_sheets_and_options_that_do_not_fit(staged, tmp_path):
    text = cv.main(common(staged, tmp_path) + ["--band", "--no-gain", "--no-network", "--train-sheets", "12"]).read_text(encoding="utf-8-sig")
    assert "每一轮训练用的料片：12 到 12 片（--train-sheets 12：只用了一部分，看数据量够不够）" in text
    assert (tmp_path / "trial_rules_seed0_n12.json").exists()
    with pytest.raises(ValueError, match="train-sheets"):
        cv.main(common(staged, tmp_path) + ["--no-network", "--train-sheets", "25"])
    with pytest.raises(SystemExit, match="no-gain"):
        cv.main(common(staged, tmp_path) + ["--band"])                                       # pair input, compensated, tool in view
    assert cv.main(common(staged, tmp_path / "a") + ["--band", "--no-network"]).exists()     # no network: nothing to compensate
    assert cv.main(common(staged, tmp_path / "b") + ["--band", "--no-network", "--input", "after"]).exists()
    with pytest.raises(SystemExit, match="直带的参数不可用"):
        cv.main(common(staged, tmp_path) + ["--no-gain", "--no-network", "--band-len", "5000"])
    for extra, word in ((["--inner-folds", "1"], "--inner-folds 不能小于 2"), (["--folds", "1"], "--folds 不能小于 2"),
                        (["--seed", "-1"], "--seed 不能小于 0")):
        with pytest.raises(SystemExit, match=word):
            cv.main(common(staged, tmp_path / "c") + ["--no-network"] + extra)
    with pytest.raises(ValueError, match="inner-folds 4 折"):
        cv.main(common(staged, tmp_path / "c") + ["--no-network", "--train-sheets", "3"])


def test_a_second_run_does_not_replace_an_earlier_report(staged, tmp_path):
    args = common(staged, tmp_path) + ["--no-network"]
    first = cv.main(args).read_text(encoding="utf-8-sig")
    with pytest.raises(SystemExit, match="已经存在"):
        cv.main(args + ["--band"])                                                           # other settings, same file name
    assert (tmp_path / "trial_rules_seed0.txt").read_text(encoding="utf-8-sig") == first
    assert "规则（直带）" in cv.main(args + ["--band", "--overwrite"]).read_text(encoding="utf-8-sig")


def test_an_index_cut_at_the_wrong_places_shows_in_the_pairs_that_should_not_differ(tmp_path):
    folder = tmp_path / "d"
    staged_folder(folder, 30, per_sheet=8, seed=4)
    wrong = cv.main(common(index_of(folder, 4), tmp_path / "wrong") + ["--band", "--no-network"]).read_text(encoding="utf-8-sig")
    assert "60 片料" in wrong                                                                 # 30 sheets shot: every one is split in two
    check = next(l for l in wrong.splitlines() if l.startswith("核对清单"))
    assert "60 对" in check and "*** 其中 30 对超过 0.03" in wrong and "切错了位" in wrong
    # shuffling the labels must not hide it: the check uses the labels as written in the index
    again = cv.main(common(folder / "index.csv", tmp_path / "wrong2") + ["--band", "--no-network", "--shuffle-labels"]).read_text(encoding="utf-8-sig")
    assert "*** 其中 30 对超过 0.03" in again and "查不出“同一片料被分到训练和验证两边”" in again
    right = cv.main(common(index_of(folder, 8, extra=["--overwrite"]), tmp_path / "right") + ["--band", "--no-network"]).read_text(encoding="utf-8-sig")
    assert "30 片料" in right and "*** 其中" not in right and table(right, "规则（直带）") == (0, 0, 0)


def test_two_runs_at_the_same_time_do_not_replace_each_other(staged, tmp_path, monkeypatch):
    real = cv.ev.rules_method

    def meanwhile(*a, **k):
        # another run, started at the same moment with other settings, finishes first
        (tmp_path / "trial_rules_seed0.txt").write_text("另一次运行的报告", encoding="utf-8")
        return real(*a, **k)

    monkeypatch.setattr(cv.ev, "rules_method", meanwhile)
    report = cv.main(common(staged, tmp_path) + ["--no-network"])
    assert report.name == "trial_rules_seed0_run2.txt" and "核对清单" in report.read_text(encoding="utf-8-sig")
    assert json.loads((tmp_path / "trial_rules_seed0_run2.json").read_text(encoding="utf-8"))["name"] == "rules_seed0"
    assert (tmp_path / "trial_rules_seed0.txt").read_text(encoding="utf-8") == "另一次运行的报告"
    assert not list(tmp_path.glob("*.tmp"))


def test_two_sheets_entered_as_one_show_in_neighbouring_pictures_that_look_the_same(tmp_path):
    folder = tmp_path / "d"
    staged_folder(folder, 30, per_sheet=4, seed=6)
    wrong = cv.main(common(index_of(folder, 8), tmp_path / "wrong") + ["--no-network"]).read_text(encoding="utf-8-sig")
    # picture 2 of every index sheet really follows its picture 1, so the first check has nothing to say
    assert "15 片料" in wrong and "*** 其中" not in wrong
    # but pictures 5 and 6 are pictures 1 and 2 of the second sheet: nothing was touched between them
    assert "紧挨着拍的两张吸后图 90 处" in wrong and "*** 有 15 处几乎一样" in wrong
    assert "batch1-001-5 和 batch1-001-6" in wrong and "--per-sheet 写大了" in wrong
    right = cv.main(common(index_of(folder, 4, extra=["--overwrite"]), tmp_path / "right") + ["--no-network"]).read_text(encoding="utf-8-sig")
    assert "30 片料" in right and "紧挨着拍的两张吸后图 60 处" in right and "处几乎一样" not in right and "*** 其中" not in right


def test_sheets_that_the_check_cannot_see_are_counted(staged, tmp_path):
    folder = staged.parent
    names = sorted(p.name for p in folder.glob("Image_*.png"))
    # the "nothing touched" picture of two sheets is marked unclear: for these sheets nothing was checked
    idx = bi.main(["--folder", str(folder), "--per-sheet", "6", "--station", "B", "--batch", "batch1", "--out", str(folder / "some_unclear.csv"),
                   "--unclear", f"{names[2 * 6 + 1]},{names[7 * 6 + 1]},{names[4 * 6 + 3]}"])
    text = cv.main(common(idx, tmp_path / "a") + ["--no-network"]).read_text(encoding="utf-8-sig")
    assert "“没分离”行（第 2 张对第 1 张，中间什么都没碰）28 对" in text
    assert "*** 有 2 片料没有可核对的“没分离”行（例如 batch1-003, batch1-008）" in text
    # the third unclear picture is the 4th of sheet 5: its neighbours (3rd and 5th, both held) were not shot one after the other
    # and are not compared. 4 neighbours per sheet, minus 1 for each sheet without its second picture, minus 2 for sheet 5
    assert "紧挨着拍的两张吸后图 116 处" in text and "处几乎一样" not in text
    # labels that were not made in a fixed order: the checks do not apply, and the report says they were not done
    other = folder / "onsite.csv"
    other.write_text(staged.read_text(encoding="utf-8-sig").replace(",staged,", ",onsite,"), encoding="utf-8-sig")
    text = cv.main(common(other, tmp_path / "b") + ["--no-network"]).read_text(encoding="utf-8-sig")
    assert "核对清单：清单里没有按固定顺序拍的行" in text and "两项核对都没有做" in text
    assert "第 2 张对第 1 张" not in text and "紧挨着拍的" not in text


def test_scores_of_the_logistic_regression_that_are_not_numbers_are_not_judged(staged, tmp_path, monkeypatch):
    real, calls = cv.ev.logreg_method, []

    def broken(f_train, y_train, groups_train, f_test, folds, seed=0):
        sc, thr, note = real(f_train, y_train, groups_train, f_test, folds, seed)
        calls.append(1)
        return ([float("nan")] * len(sc) if len(calls) == 2 else sc), thr, note

    monkeypatch.setattr(cv.ev, "logreg_method", broken)
    text = cv.main(common(staged, tmp_path) + ["--no-network"]).read_text(encoding="utf-8-sig")
    line = next(l for l in text.splitlines() if l.startswith("逻辑回归 "))
    assert "没有结果" in line and "第 2 轮：分数里有 nan 或无穷大" in line
    raw = (tmp_path / "trial_rules_seed0.json").read_text(encoding="utf-8")
    d = json.loads(raw)
    assert "NaN" not in raw and len(d["logreg"]["scores"]) == 120 and d["logreg"]["thresholds"].count(None) == 1


def test_area_rule_without_a_band_is_reported_too(staged, tmp_path):
    text = cv.main(common(staged, tmp_path) + ["--no-network"]).read_text(encoding="utf-8-sig")
    assert table(text, "规则") and "逻辑回归：AUC" in text and "直带分数" not in text
    fa, missed, _ = table(text, "规则")
    assert fa + missed > 10                                                                   # change alone cannot tell dropped from held


class FakeModel:
    def __init__(self, trained_on):
        self.trained_on = trained_on


def fake_training(monkeypatch, score):
    """Replace training and scoring by bookkeeping: which crops a model saw, which crops it scored.

    score(i, n) is the score a fake model trained on n rows gives to row i of the index.
    """
    import train_cnn as tc

    log = {"crops": None, "where": {}, "pairs": [], "labels": []}
    real_load = ds.load_crops

    def load(*a, **k):
        log["crops"] = real_load(*a, **k)
        log["where"] = {id(c): i for i, c in enumerate(log["crops"])}
        return log["crops"]

    def train_one(crops, labels, args, device, seed):
        log["labels"].append(([id(c) for c in crops], list(labels)))
        return FakeModel([id(c) for c in crops])

    def predict(model, crops, device, batch=32, mode="pair"):
        log["pairs"].append((model.trained_on, [id(c) for c in crops]))
        return [score(log["where"][id(c)], len(model.trained_on)) for c in crops]

    monkeypatch.setattr(ds, "load_crops", load)
    monkeypatch.setattr(tc, "train_one", train_one)
    monkeypatch.setattr(tc, "predict", predict)
    monkeypatch.setattr(tc, "build_model", lambda pretrained: None)
    return log


def test_no_model_ever_scores_a_picture_of_a_sheet_it_was_trained_on(staged, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    rows = ds.read_index(staged)
    groups = ds.sheet_groups(rows)
    # the fake models know the answer, except for one held film (row 6) that they score low:
    # everything after the scores (threshold, decisions, table, what is saved per pair) is exercised too
    assert rows[6]["label"] == "ok" and rows[6]["pair_id"] == "batch1-002-3"
    truth = lambda i: 0.2 if i == 6 else (0.9 if rows[i]["label"] == "ok" else 0.1 + 0.001 * (i % 7))
    log = fake_training(monkeypatch, lambda i, n: truth(i))
    report = cv.main(common(staged, tmp_path) + ["--input", "after", "--device", "cpu", "--no-pretrained", "--band"])
    where = log["where"]
    assert len(log["crops"]) == 150 and len(log["pairs"]) == 5 * (4 + 1)                     # 4 inner models and 1 final per round
    final_scored = []
    for trained, scored in log["pairs"]:
        tr, sc = {groups[where[i]] for i in trained}, {groups[where[i]] for i in scored}
        assert tr and sc and not tr & sc
    for r in range(5):
        final_scored += [where[i] for i in log["pairs"][r * 5 + 4][1]]
        outer_train = {where[i] for i in log["pairs"][r * 5 + 4][0]}
        for trained, scored in log["pairs"][r * 5 : r * 5 + 4]:                              # inner models stay inside the round's training part
            assert {where[i] for i in trained} | {where[i] for i in scored} == outer_train
    assert sorted(final_scored) == list(range(150))                                          # every row scored once by a final model
    for ids, labels in log["labels"]:
        assert labels == [rows[where[i]]["label"] == "ok" for i in ids]
    text = report.read_text(encoding="utf-8-sig")
    assert report.name == "trial_cnn_after_seed0.txt" and "图像网络 cnn_after_seed0：AUC" in text
    assert table(text, "cnn_after_seed0") == (0, 1, 0) and "图像网络 cnn_after_seed0：AUC 1.000（150 对合在一起）" in text
    assert "    漏判的样本：batch1-002-3" in text
    note = next(l for l in text.splitlines() if l.startswith("[cnn_after_seed0]"))
    assert "只看吸后一张图" in note and "没有用预训练参数" in note
    assert "分数概况：成功（ok） 60 个：最低 0.200，中间值 0.900，最高 0.900" in text
    assert "分数概况：没分离（fail） 30 个：最低 0.100" in text
    d = json.loads((tmp_path / "trial_cnn_after_seed0.json").read_text(encoding="utf-8"))
    assert set(d["network"]["scores"]) == {r["pair_id"] for r in rows} and len(d["network"]["thresholds"]) == 5
    assert all(0.5 <= t <= 0.6 for t in d["network"]["thresholds"])                           # halfway between the top failure and 1
    assert d["network"]["scores"] == {r["pair_id"]: truth(i) for i, r in enumerate(rows)}
    assert d["decisions"]["cnn_after_seed0"] == {r["pair_id"]: "ok" if r["label"] == "ok" and i != 6 else "ng" for i, r in enumerate(rows)}
    assert "图像网络的输入：只看吸后一张图" in text and d["boxes"]["network"] == pc.roi_key(bm.ROI)
    assert d["settings"]["no_gain"] is True and d["settings"]["input"] == "after"


def test_threshold_comes_from_the_training_part_not_from_the_rows_being_judged(staged, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    rows = ds.read_index(staged)

    def score(i, n):
        ok = rows[i]["label"] == "ok"
        if n < 120:                       # models inside a round's training part (90 rows): unsure about the failures
            return 0.95 if ok else 0.6
        return 0.7 if ok else 0.1         # the round's final model (120 rows) scores the rows that were left out

    fake_training(monkeypatch, score)
    report = cv.main(common(staged, tmp_path) + ["--input", "after", "--device", "cpu", "--no-pretrained"])
    d = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    # inner scores put the threshold at 0.8; had it been picked on the left-out rows it would be 0.55 and nothing would be missed
    assert d["network"]["thresholds"] == pytest.approx([0.8] * 5)
    assert table(report.read_text(encoding="utf-8-sig"), "cnn_after_seed0") == (0, 60, 0)


def test_network_without_a_threshold_is_named_and_still_gets_an_auc(staged, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    fake_training(monkeypatch, lambda i, n: 0.99)                                               # every picture looks like a success
    text = cv.main(common(staged, tmp_path) + ["--input", "after", "--device", "cpu", "--no-pretrained"]).read_text(encoding="utf-8-sig")
    line = next(l for l in text.splitlines() if l.startswith("cnn_after_seed0 "))
    assert "没有结果" in line and "定不出门限" in line and "共 5 轮" in line
    assert "图像网络 cnn_after_seed0：AUC 0.500" in text
    d = json.loads((tmp_path / "trial_cnn_after_seed0.json").read_text(encoding="utf-8"))
    assert d["network"]["thresholds"] == [None] * 5 and "cnn_after_seed0" in d["no_result"]


def test_a_round_whose_scores_are_not_numbers_has_no_result(staged, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    rows = ds.read_index(staged)
    # the final model of the round that holds out row 0 diverges (a final model is trained on 24 sheets = 120 rows)
    truth = lambda i: 0.9 if rows[i]["label"] == "ok" else 0.1
    fake_training(monkeypatch, lambda i, n: float("nan") if (i == 0 and n == 120) else truth(i))
    report = cv.main(common(staged, tmp_path) + ["--input", "after", "--device", "cpu", "--no-pretrained"])
    text = report.read_text(encoding="utf-8-sig")
    line = next(l for l in text.splitlines() if l.startswith("cnn_after_seed0 "))
    assert "没有结果" in line and "分数里有 nan 或无穷大（训练发散了）" in line     # not "0 false accepts": 30 rows were never judged
    assert "图像网络 cnn_after_seed0：AUC 1.000（120 对合在一起）；各轮单独算 1.000 到 1.000（5 轮里有 1 轮算不出，没有计入）" in text
    assert "分数概况：成功（ok） 48 个" in text
    raw = (tmp_path / "trial_cnn_after_seed0.json").read_text(encoding="utf-8")
    d = json.loads(raw)
    assert "NaN" not in raw and d["network"]["thresholds"].count(None) == 1
    lost = {pid for pid, f in d["fold"].items() if f == d["fold"]["batch1-001-2"]}
    assert len(lost) == 30 and set(d["network"]["scores"]) == set(d["fold"]) - lost == set(d["decisions"]["cnn_after_seed0"])


def test_shuffled_labels_reach_the_training(staged, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    rows = ds.read_index(staged)
    log = fake_training(monkeypatch, lambda i, n: 0.5)
    cv.main(common(staged, tmp_path) + ["--input", "after", "--device", "cpu", "--no-pretrained", "--shuffle-labels"])
    where = log["where"]
    d = json.loads((tmp_path / "trial_cnn_after_seed0_shuffled.json").read_text(encoding="utf-8"))
    ids = [r["pair_id"] for r in rows]
    for crop_ids, labels in log["labels"]:
        assert labels == [d["labels"][ids[where[i]]] == "ok" for i in crop_ids]              # trained on the shuffled labels
    assert any(labels != [rows[where[i]]["label"] == "ok" for i in crop_ids] for crop_ids, labels in log["labels"])


def test_pair_input_needs_before_pictures_and_rows_without_them_get_no_rule_rows(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    folder = tmp_path / "d"
    staged_folder(folder, 12, seed=2)
    idx = index_of(folder)
    lines = idx.read_text(encoding="utf-8-sig").splitlines()
    bcol = lines[0].split(",").index("before")
    cells = [l.split(",") for l in lines[1:]]
    for c in cells:
        c[bcol] = ""
    idx.write_text("\n".join([lines[0]] + [",".join(c) for c in cells]) + "\n", encoding="utf-8")
    fake_training(monkeypatch, lambda i, n: 0.5)
    quick = ["--folds", "3", "--inner-folds", "2", "--device", "cpu", "--no-pretrained"]
    with pytest.raises(SystemExit, match="--input after"):
        cv.main(common(idx, tmp_path) + quick)
    text = cv.main(common(idx, tmp_path) + quick + ["--input", "after"]).read_text(encoding="utf-8-sig")
    for name in ("规则", "逻辑回归"):
        line = next(l for l in text.splitlines() if l.startswith(name + " "))
        assert "没有结果" in line and "吸前图" in line
    assert "只靠料片编号（sheet_id）分组" in text and "12 片料（平均每片 5.0 对）" in text


FAST = ["--folds", "2", "--inner-folds", "2", "--epochs-head", "1", "--epochs-full", "1", "--batch", "8", "--device", "cpu", "--no-pretrained"]


def test_tiny_real_training_run_end_to_end(tmp_path):
    pytest.importorskip("torch")
    folder = tmp_path / "d"
    staged_folder(folder, 8, per_sheet=4, seed=3)
    idx = index_of(folder, 4)
    for kind, name in (("after", "cnn_after_seed0"), ("pair", "cnn_seed0")):
        report = cv.main(common(idx, tmp_path) + FAST + ["--input", kind, "--no-gain"])
        d = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
        scores = d["network"]["scores"]
        assert report.name == f"trial_{name}.txt" and len(scores) == 24 and all(0.0 <= v <= 1.0 for v in scores.values())
        assert f"图像网络 {name}：AUC" in report.read_text(encoding="utf-8-sig")
    again = json.loads(cv.main(common(idx, tmp_path / "again") + FAST + ["--input", "pair", "--no-gain"]).with_suffix(".json").read_text(encoding="utf-8"))
    assert again["network"]["scores"] == pytest.approx(scores, abs=1e-5)                     # same seed, same scores (on the CPU)


def test_cv_trial_command_line_says_the_reason(tmp_path):
    folder = tmp_path / "d"
    staged_folder(folder, 3)
    idx = index_of(folder)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "train" / "cv_trial.py")] + common(idx, tmp_path) + ["--no-network"],
                       capture_output=True)
    err = r.stderr.decode("utf-8", "replace")
    assert r.returncode != 0 and "试训练没有完成" in err and "至少需要" in err and "Traceback" not in err
