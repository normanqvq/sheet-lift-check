"""Draw a few synthetic sheet corners, run the lift check on them and save one overview picture.

    uv run python examples/demo.py [--out runs/demo]

Uses the same entry point and example configuration as a real station would. Every picture is
drawn by tests/corner_world.py; there are no camera pictures in this repository.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "onsite"), str(ROOT / "tests")]
from corner_world import Scene, render  # noqa: E402
from lift_check import check  # noqa: E402

CONFIG = ROOT / "scripts" / "onsite" / "corner_dark_example.json"
BASE = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
DARK = dict(paper_left=5.0, paper_top=5.0)  # nothing but black behind the sheet
PAPER = dict(paper_left=230.0, paper_top=230.0)
COVER = dict(cover_grey=60.0, cover_out=45.0, cover_in=20.0, cover_len=300.0, cover_ramp_top=8.0)

# title, scene, did the film lift
CASES = [
    ("film attached", dict(**DARK), False),
    ("both edges open", dict(band_left=60, band_top=60, layer="mixed", **DARK), True),
    ("only a sliver open", dict(band_left=14, band_top=14, layer="mixed", **DARK), False),
    ("only one edge open", dict(band_left=97, layer="mixed", **DARK), True),
    ("white paper, attached", dict(**PAPER), False),
    ("white paper, open", dict(band_left=60, band_top=60, layer="grey", **PAPER), True),
    ("attached, shadow on the paper", dict(shadow_px=50, shadow_k=0.15, shadow_sigma=4, **PAPER), False),
    ("known failure: dark object", dict(paper_left=150.0, paper_top=150.0, **COVER), False),
]


def tile(img: np.ndarray, title: str, verdict: str, right: bool) -> np.ndarray:
    x, y = (int(v) for v in BASE["corner"])
    view = cv2.cvtColor(img[y - 130 : y + 270, x - 130 : x + 430], cv2.COLOR_GRAY2BGR)
    bar = np.full((64, view.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 30, 30), 1, cv2.LINE_AA)
    colour = (60, 130, 40) if right else (40, 40, 200)
    cv2.putText(bar, verdict + ("" if right else "  (wrong)"), (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([bar, view]), 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "demo")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "station.json"  # a copy, because the log is written next to the configuration
        config.write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
        for title, extra, lifted in CASES:
            img = render(Scene(**{**BASE, **extra}))
            path = Path(tmp) / "after.png"
            cv2.imwrite(str(path), img)
            result, detail = check(Path(tmp) / "no_before.png", path, config)
            right = (result == "OK") == lifted
            print(f"{title:30s} lifted={'yes' if lifted else 'no ':3s} -> {result} ({detail['decision']}){'' if right else '   WRONG'}")
            tiles.append(tile(img, title, f"{result} ({detail['decision']})", right))
    rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(out / "demo.png"), cv2.resize(np.vstack(rows), None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA))
    print(f"wrote {out / 'demo.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
