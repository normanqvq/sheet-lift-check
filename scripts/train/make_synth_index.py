# -*- coding: utf-8 -*-
"""Create a small labelled set of synthetic pictures, an index and roi.json, to run training and evaluation end to end.

    python make_synth_index.py <out folder> [sheets, default 40] [seed, default 0]

*** Synthetic pictures only show that the scripts run, not how well anything works in reality. ***
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import specular_world as sw  # noqa: E402
except ImportError as e:  # 只拷了 scripts 文件夹、或者没有装这个项目时
    raise SystemExit(f"这个脚本只能在完整的代码仓库里运行（要用 tests/specular_world.py 和已安装的 wr 包）：{e}\n"
                     "有真实数据时不需要它，直接从 train_cnn.py 开始。")
from dataset import COLUMNS  # noqa: E402

DAYS = ("2026-12-05", "2026-12-06", "2026-12-07")


def save(path: Path, img: np.ndarray) -> None:
    """用 imencode + tofile 保存，带中文的路径也能写。"""
    cv2.imencode(".png", img)[1].tofile(str(path))


def make(folder, n_sheets: int = 40, seed: int = 0) -> Path:
    """每片料：一张吸前图，然后一次次吸，直到起来或吸满 4 次。返回清单的路径。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_sheets + 1):
        sheet = sw.Sheet(rng)
        lobe = (int(rng.integers(380, 430)), int(rng.integers(150, 250)))
        day = DAYS[(s - 1) * len(DAYS) // n_sheets]
        before = f"A_s{s:03d}_a0_before.png"
        save(folder / before, sheet.picture(lobe=lobe))
        for attempt in range(1, 5):
            kind = str(rng.choice(["ok", "fail", "partial"], p=[0.45, 0.40, 0.15]))
            if kind == "ok":
                img = sheet.picture(lifted=int(rng.integers(70, 110)), flap=float(rng.choice([25.0, 150.0])), lobe=lobe)
            elif kind == "partial":
                img = sheet.picture(lifted=int(rng.integers(15, 30)), lobe=lobe)
            else:
                # 没起来：一半画面不变，一半反光移动了（吸嘴压了一下料片）
                move = (lobe[0] + int(rng.integers(-15, 16)), lobe[1] + int(rng.integers(-15, 16)))
                img = sheet.picture(lobe=move if rng.random() < 0.5 else lobe)
            after = f"A_s{s:03d}_a{attempt}_after.png"
            save(folder / after, img)
            rows.append({"pair_id": f"A_s{s:03d}_a{attempt}", "station": "A", "sheet_id": str(s),
                         "attempt": str(attempt), "before": before, "after": after, "label": kind,
                         "label_source": "synthetic", "batch": "synth", "date": day})
            if kind == "ok":
                break
    index = folder / "index.csv"
    with open(index, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    r = sw.ROI
    roi = {"x": r.x, "y": r.y, "w": r.w, "h": r.h, "corner_x": r.corner_x, "corner_y": r.corner_y,
           "image_w": sw.W, "image_h": sw.H, "channels": 1}
    (folder / "roi.json").write_text(json.dumps(roi, indent=2), encoding="utf-8")
    return index


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    idx = make(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 40, int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    print("已生成合成数据，清单：", idx)
