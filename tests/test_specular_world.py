"""The checker on mirror-like synthetic pictures (see specular_world.py).

Tests marked xfail are known gaps, written down as the behaviour we want.
They are strict: when a change to the checker closes a gap, the mark has to be removed.
None of the numbers here are measurements on real pictures.
"""

import numpy as np
import pytest

import specular_world as sw
from wr import peelcheck as pc

N = 30
LIFTS = ("lift_mid", "lift_dark", "lift_in_glare")


def results(kind, surround=255.0, direction="any", lim=pc.Limits()):
    out = []
    for seed in range(N):
        b, a, _ = sw.pair(np.random.default_rng(seed), kind, surround)
        out.append(pc.decide(pc.features(b, a, sw.ROI, direction=direction), lim)[0])
    return out


@pytest.mark.parametrize("surround", [255.0, 30.0])
def test_nothing_happened_is_never_success(surround):
    assert "success" not in results("still", surround)


def test_nothing_happened_on_a_matte_surround_is_a_clear_fail():
    # with the burnt-out surround part of these come out as "unsure" (box mostly white in both pictures)
    assert results("still", 30.0) == ["fail"] * N


@pytest.mark.parametrize("surround", [255.0, 30.0])
def test_sheet_moved_by_one_pixel_is_never_success(surround):
    assert "success" not in results("shake", surround)


@pytest.mark.parametrize("kind", LIFTS)
@pytest.mark.parametrize("surround", [255.0, 30.0])
def test_lift_is_mostly_seen_and_never_called_a_clear_fail(kind, surround):
    r = results(kind, surround)
    assert "fail" not in r
    assert r.count("success") >= 20


@pytest.mark.parametrize("direction", pc.DIRECTIONS)
def test_tool_in_the_after_picture_is_never_success_when_nothing_lifted(direction):
    for seed in range(20):
        s = sw.Sheet(np.random.default_rng(seed))
        f = pc.features(s.picture(), s.picture(tool=True), sw.ROI, direction=direction)
        assert pc.decide(f)[0] != "success"


@pytest.mark.xfail(strict=True, reason="known: a moved lamp reflection next to the corner passes every rule")
@pytest.mark.parametrize("surround", [255.0, 30.0])
def test_moved_reflection_without_a_lift_is_never_success(surround):
    # *** the dangerous one: not lifted, yet OK ***
    assert "success" not in results("press", surround)


@pytest.mark.xfail(strict=True, reason="known: a burnt-out flap counts as glare, so a real lift is always 'unsure'")
def test_lift_with_a_burnt_out_flap_is_mostly_seen():
    assert results("lift_burnt").count("success") >= 20


@pytest.mark.xfail(strict=True, reason="known: no tool mask; with the tool in view every pair is 'unsure'")
def test_lift_is_seen_with_the_tool_in_the_after_picture():
    seen = 0
    for seed in range(20):
        s = sw.Sheet(np.random.default_rng(seed))
        f = pc.features(s.picture(), s.picture(lifted=90, tool=True), sw.ROI)
        seen += pc.decide(f)[0] == "success"
    assert seen >= 10


@pytest.mark.xfail(strict=True, reason="known: the reported point is the middle of everything that changed, "
                                       "which is the bare sheet, not the folded-back film")
def test_reported_point_is_on_the_folded_back_film():
    on_flap = 0
    for seed in range(N):
        s = sw.Sheet(np.random.default_rng(seed))
        f = pc.features(s.picture(), s.picture(lifted=90), sw.ROI)
        on_flap += bool(sw.flap_mask(90)[int(f.blob_iy), int(f.blob_ix)])
    assert on_flap >= 27


def labelled(seed, n=120):
    """Pairs as a calibration folder would hold them: half lifted, half not (still / press / shake)."""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for i in range(n):
        kind = str(rng.choice(LIFTS)) if i % 2 == 0 else str(rng.choice(["still", "press", "shake"]))
        b, a, lifted = sw.pair(rng, kind)
        rows.append(pc.features(b, a, sw.ROI))
        labels.append(lifted)
    return rows, labels


def test_limits_fitted_on_labelled_pairs_hold_on_new_pairs():
    # fitting on pairs that include the moved reflection is what protects against it:
    # the default limits let it through, fitted ones must not
    lim = pc.fit_limits(*labelled(1))
    s = pc.score(*labelled(2), lim)
    assert s["false_success"] == 0
    assert s["false_fail"] == 0
