"""The flatness test of the film level (last step of `_measure`) takes the 20th percentile as its low end
on a dark backdrop, the 5th on a white one. Synthetic pictures only.

Reason: when attached film is almost burnt out, teeth of the dark line along the sheet edge reach into
the measured strip; the 5th percentile lands on them and most points of that edge would be thrown away.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from corner_world import Scene, render
from wr import cornergap as cg

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "scripts" / "onsite" / "corner_dark_example.json").read_text(encoding="utf-8-sig"))["corner"]
SETUP = cg.setup_from_dict(CFG["setup"])
LIMITS = cg.limits_from_dict(CFG["limits"])
DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0, arm="below")
HOT = dict(DARK, film=255, inner_band=6.0, teeth=0.3)


def scene(**kw):
    return Scene(**{**HOT, **kw})


def valid_near(samples, limits):
    """离角 `limits.near` 以内的量测点里算数的比例。"""
    near = [s for s in samples if s.along <= limits.near]
    return float(np.mean([s.valid for s in near]))


# ======== 直接量一个点 ======== #


def flat_block(n_dark: int, seed: int = 0) -> np.ndarray:
    """5 × 120 的一小块：外侧 LEAD 个像素是黑背景（4），往里是膜（250）；那一小条（深色结束处往里 3 个像素起的 FLAT_SPAN 个像素）
    里有 `n_dark` 个像素是暗的（30）。每一列最多 3 个暗像素，5 行平均之后仍然是亮的，量到的间隔是 0。"""
    block = np.full((5, 120), 250.0, np.float32)
    block[:, :cg.LEAD] = 4.0
    rng = np.random.default_rng(seed)
    cols = cg.LEAD + 3 + np.arange(cg.FLAT_SPAN)
    cells = [(r, c) for c in cols for r in range(5)]
    picked = 0
    per_col = {c: 0 for c in cols}
    for i in rng.permutation(len(cells)):
        r, c = cells[i]
        if picked == n_dark:
            break
        if per_col[c] < 3:
            block[r, c] = 30.0
            per_col[c] += 1
            picked += 1
    assert picked == n_dark
    return block


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_measure_dark_backdrop_takes_the_20th_percentile_and_white_the_5th(seed):
    limits = cg.Limits()
    # 那一小条 150 个像素：暗的 22 个（约 15%）时深色背景算数、白色背景不算数；38 个（约 25%）时两种都不算数；全是膜时都算数。
    # 这三条把深色背景的百分位夹在 15 和 25 之间（5、10 过不了第一条，30、50 过不了第二条）。
    for n_dark, dark_ok, white_ok in ((0, True, True), (22, True, False), (38, False, False)):
        block = flat_block(n_dark, seed)
        w_dark, ok_dark, _ = cg._measure(block, 90, limits, cg.FLAT_LOW_DARK)
        w_white, ok_white, _ = cg._measure(block, 90, limits)
        assert w_dark == w_white == 0.0
        assert ok_dark is dark_ok, (n_dark, "dark")
        assert ok_white is white_ok, (n_dark, "white")
        # 默认就是白色背景的那一个。
        assert cg._measure(block, 90, limits, cg.FLAT_LOW)[1] is white_ok


# ======== 整张图 ======== #


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hot_attached_film_with_ragged_edge_band_is_fail(seed):
    img = render(scene(seed=seed))
    left, top = cg.fit_left_edge(img, SETUP), cg.fit_top_edge(img, SETUP)
    assert left is not None and top is not None
    ls, ts = cg.gap_profiles(img, left, top, SETUP, LIMITS)
    assert valid_near(ls, LIMITS) >= LIMITS.min_valid and valid_near(ts, LIMITS) >= LIMITS.min_valid
    assert cg.judge(img, SETUP, LIMITS).result == "fail"


def test_hot_attached_film_was_unsure_only_because_of_the_flat_check(monkeypatch):
    img = render(scene(seed=0))
    left, top = cg.fit_left_edge(img, SETUP), cg.fit_top_edge(img, SETUP)
    monkeypatch.setattr(cg, "FLAT_LOW_DARK", cg.FLAT_LOW)
    ls, ts = cg.gap_profiles(img, left, top, SETUP, LIMITS)
    assert valid_near(ls, LIMITS) < LIMITS.min_valid and valid_near(ts, LIMITS) < LIMITS.min_valid
    assert cg.judge(img, SETUP, LIMITS).result == "unsure"
    wide = replace(LIMITS, flat_range=1e6)
    ls, ts = cg.gap_profiles(img, left, top, SETUP, wide)
    assert valid_near(ls, wide) >= 0.9 and valid_near(ts, wide) >= 0.9


# ======== 照亮的料层：不能当成“没有间隔” ======== #


@pytest.mark.parametrize("width", [12, 16, 20, 27])
def test_lit_layer_on_the_dark_backdrop_is_not_fail(width):
    for seed in (0, 1):
        img = render(Scene(**{**DARK, "film": 255, "band_left": width, "band_top": width, "layer": "bright", "seed": seed}))
        assert cg.judge(img, SETUP, LIMITS).result != "fail", (width, seed)


# ======== 白色背景不变 ======== #


def test_white_backdrop_keeps_the_5th_percentile():
    img = render(Scene(band_left=12, band_top=12, layer="lit"))
    left, top = cg.fit_left_edge(img), cg.fit_top_edge(img)
    ls, ts = cg.gap_profiles(img, left, top)
    limits = cg.Limits()
    assert valid_near(ls, limits) < limits.min_valid and valid_near(ts, limits) < limits.min_valid
    assert cg.judge(img).result == "unsure"


@pytest.mark.parametrize("width,now,before", [(12, "fail", "unsure"), (23, "unsure", "unsure"), (27, "unsure", "unsure")])
def test_lit_layer_under_matte_film_cost(width, now, before, monkeypatch):
    for seed in (0, 1):
        img = render(Scene(**{**DARK, "film": 160, "layer": "bright", "band_left": width, "band_top": width, "seed": seed}))
        assert cg.judge(img, SETUP, LIMITS).result == now, (width, seed)
        with monkeypatch.context() as m:
            m.setattr(cg, "FLAT_LOW_DARK", cg.FLAT_LOW)
            assert cg.judge(img, SETUP, LIMITS).result == before, (width, seed)


@pytest.mark.parametrize("seed", [2, 3])
def test_notch_end_next_to_a_ragged_attached_edge_cost(seed, monkeypatch):
    img = render(scene(layer="dim", band_left=80, band_top=80, band_len=100, seed=seed))
    v = cg.judge(img, SETUP, LIMITS)
    assert v.result == "unsure" and "不同的位置结论不一样" in v.reason, v.reason
    assert cg.judge(img, SETUP, replace(LIMITS, film_reach=200.0)).result == "success"
    monkeypatch.setattr(cg, "FLAT_LOW_DARK", cg.FLAT_LOW)
    assert cg.judge(img, SETUP, LIMITS).result == "success"
