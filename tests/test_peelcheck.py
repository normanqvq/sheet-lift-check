import numpy as np
import pytest

from wr import peelcheck as pc

ROI = pc.Roi(x=100, y=60, w=80, h=80, corner_x=100, corner_y=60)


def scene(rng, peeled_px=0, colour=False, gain=1.0, glare=False, stray=False):
    """White film on a dark sheet; a peeled corner shows the dark sheet as a triangle at the ROI corner."""
    before = np.full((240, 320), 200, np.float32) + rng.normal(0, 2, (240, 320))
    after = before + rng.normal(0, 2, (240, 320))
    if peeled_px:
        yy, xx = np.mgrid[0:240, 0:320]
        tri = (xx >= 100) & (yy >= 60) & ((xx - 100) + (yy - 60) <= peeled_px)
        after[tri] = 40
    if stray:  # a changed patch that is not at the corner
        after[110:130, 150:170] = 40
    if glare:
        after[70:110, 110:150] = 255
    after = after * gain
    b = np.clip(before, 0, 255).astype(np.uint8)
    a = np.clip(after, 0, 255).astype(np.uint8)
    if colour:
        b, a = np.dstack([b, b, b]), np.dstack([a, a, a])
    return b, a


def test_peeled_corner_is_success_and_untouched_is_fail():
    rng = np.random.default_rng(0)
    f_ok = pc.features(*scene(rng, peeled_px=70), ROI)
    f_no = pc.features(*scene(rng, peeled_px=0), ROI)
    assert pc.decide(f_ok)[0] == "success"
    assert pc.decide(f_no)[0] == "fail"
    # triangle with legs 70 px inside an 80x80 box
    assert f_ok.changed_frac == pytest.approx(70 * 70 / 2 / 6400, abs=0.02)
    assert f_ok.corner_dist < 0.02
    assert f_ok.compactness > 0.99


def test_small_peel_is_unsure_not_success():
    rng = np.random.default_rng(1)
    f = pc.features(*scene(rng, peeled_px=30), ROI)
    assert pc.decide(f)[0] == "unsure"


def test_change_away_from_corner_is_not_success():
    rng = np.random.default_rng(2)
    f = pc.features(*scene(rng, stray=True), ROI)
    assert f.corner_dist > 0.3
    assert pc.decide(f)[0] != "success"


def test_glare_gives_unsure():
    rng = np.random.default_rng(3)
    f = pc.features(*scene(rng, peeled_px=70, glare=True), ROI)
    assert pc.decide(f)[0] == "unsure"


def test_lighting_drift_is_compensated():
    rng = np.random.default_rng(4)
    f = pc.features(*scene(rng, peeled_px=0, gain=0.85), ROI)
    assert f.gain == pytest.approx(0.85, abs=0.02)
    assert pc.decide(f)[0] == "fail"  # darker room alone must not look like a peel
    raw = pc.features(*scene(rng, peeled_px=0, gain=0.85), ROI, fix_gain=False)
    assert raw.changed_frac > 0.9  # without the fix the whole box "changes"


def test_colour_pictures_work():
    rng = np.random.default_rng(5)
    f = pc.features(*scene(rng, peeled_px=70, colour=True), ROI)
    assert pc.decide(f)[0] == "success"


def test_bad_inputs_are_refused():
    rng = np.random.default_rng(6)
    b, a = scene(rng)
    with pytest.raises(pc.PeelCheckError):
        pc.features(b, a[:-1], ROI)
    with pytest.raises(pc.PeelCheckError):
        pc.features(b, a, pc.Roi(300, 200, 80, 80, 300, 200))


def dataset(seed, n=60):
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for i in range(n):
        ok = i % 2 == 0
        px = int(rng.integers(55, 78)) if ok else int(rng.integers(0, 25))
        rows.append(pc.features(*scene(rng, peeled_px=px), ROI))
        labels.append(ok)
    return rows, labels


def test_fit_limits_on_one_set_holds_on_another():
    lim = pc.fit_limits(*dataset(10))
    s = pc.score(*dataset(11), lim)
    assert s["false_success"] == 0
    assert s["false_fail"] == 0
    assert s["correct"] >= 0.85 * s["n"]
    assert lim.fail_changed_frac <= lim.ok_changed_frac


def test_fit_limits_refuses_too_few_examples():
    rows, labels = dataset(12, n=20)  # 10 of each
    with pytest.raises(pc.PeelCheckError):
        pc.fit_limits(rows, labels)


def test_logreg_separates_held_out_set():
    model = pc.fit_logreg(*dataset(20))
    rows, labels = dataset(21)
    p = model.prob(rows)
    assert ((p > 0.5) == np.array(labels)).mean() > 0.95
    with pytest.raises(pc.PeelCheckError):
        pc.fit_logreg(rows[:4], [True] * 4)


# --- more cases -------------------------------------------------


def test_dark_surround_does_not_fake_a_lighting_change():
    # nothing lifted; surround is nearly black and flickers by one grey level
    for level in (5, 6, 7, 10, 15):
        before = np.full((240, 320), level, np.uint8)
        after = np.full((240, 320), level + 1, np.uint8)
        before[60:140, 100:180] = 200
        after[60:140, 100:180] = 200
        f = pc.features(before, after, ROI)
        assert f.gain == 1.0
        assert pc.decide(f)[0] == "fail", level


def test_film_that_is_white_in_both_pictures_is_not_glare():
    before = np.full((240, 320), 120, np.uint8)
    before[60:140, 100:180] = 255  # saturated film
    after = before.copy()
    yy, xx = np.mgrid[0:240, 0:320]
    after[(xx >= 100) & (yy >= 60) & ((xx - 100) + (yy - 60) <= 70)] = 30
    f = pc.features(before, after, ROI)
    assert f.glare_frac == 0.0
    assert pc.decide(f)[0] == "success"


def test_fitted_limits_never_pass_a_labelled_non_success():
    rows, labels = dataset(30)
    rng = np.random.default_rng(31)
    # partial lifts that overlap the small end of the successes
    for px in (52, 56, 60, 64):
        rows.append(pc.features(*scene(rng, peeled_px=px), ROI))
        labels.append(False)
    lim = pc.fit_limits(rows, labels)
    assert all(pc.decide(r, lim)[0] != "success" for r, y in zip(rows, labels) if not y)


def test_partials_do_not_move_the_certain_fail_limit():
    rows, labels = dataset(40)
    hard = [not y for y in labels]
    base = pc.fit_limits(rows, labels, hard_fail=hard)
    rng = np.random.default_rng(41)
    for px in (35, 38, 41, 44, 47, 50, 36, 39, 42, 45):
        rows.append(pc.features(*scene(rng, peeled_px=px), ROI))
        labels.append(False)
        hard.append(False)  # partial: not a success, not a certain fail
    lim = pc.fit_limits(rows, labels, hard_fail=hard)
    assert lim.fail_changed_frac == pytest.approx(base.fail_changed_frac)
    assert lim.fail_changed_frac < lim.ok_changed_frac
    partial = pc.features(*scene(rng, peeled_px=42), ROI)
    assert pc.decide(partial, lim)[0] == "unsure"


def test_wrong_key_presses_are_flagged():
    rows, labels = dataset(50)
    rng = np.random.default_rng(51)
    rows.append(pc.features(*scene(rng, peeled_px=0), ROI))
    labels.append(True)  # nothing changed but keyed as success
    rows.append(pc.features(*scene(rng, peeled_px=70), ROI))
    labels.append(False)  # clean lift keyed as not lifted
    assert pc.suspect_labels(rows, labels) == [len(rows) - 2, len(rows) - 1]


def test_fitted_limits_leave_a_margin():
    lim = pc.fit_limits(*dataset(60))
    assert lim.ok_compactness < 1.0
    assert lim.ok_corner_dist > 0.0


@pytest.mark.parametrize("cover", [0.10, 0.15, 0.20, 0.25, 0.40])
def test_something_entering_the_picture_outside_the_box_is_not_a_lift(cover):
    rng = np.random.default_rng(70)
    b, a = scene(rng, peeled_px=0)
    a[int(240 * (1 - cover)) :, :] = 40  # an arm or a hand over the bottom of the frame
    f = pc.features(b, a, ROI)
    assert pc.decide(f)[0] == "fail"
    assert f.gain == pytest.approx(1.0, abs=0.03)


def test_object_inside_the_ring_but_outside_the_box_is_not_a_lift():
    rng = np.random.default_rng(71)
    b, a = scene(rng, peeled_px=0)
    a[150:175, 60:220] = 40  # just below the box, well inside the reference ring
    assert pc.decide(pc.features(b, a, ROI))[0] == "fail"


@pytest.mark.parametrize("light", [0.8, 0.9, 1.1, 1.12, 1.15, 1.2])
def test_saturated_film_with_a_lighting_change_is_never_success(light):
    before = np.full((240, 320), 120, np.float32)
    before[60:140, 100:180] = 400  # film far beyond white
    after = before * light
    b = np.clip(before, 0, 255).astype(np.uint8)
    a = np.clip(after, 0, 255).astype(np.uint8)
    f = pc.features(b, a, ROI)
    assert f.changed_frac == 0.0
    assert pc.decide(f)[0] == "unsure"  # blind, not "fail" and never "success"


def test_ambient_offset_is_not_a_lift():
    rng = np.random.default_rng(72)
    b, a = scene(rng, peeled_px=0)
    a = np.clip(a.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    assert pc.decide(pc.features(b, a, ROI))[0] != "success"


def test_white_box_with_no_change_is_unsure_not_fail():
    # a film that lifted but still covers the sheet looks exactly like this
    b = np.full((240, 320), 120, np.uint8)
    b[60:140, 100:180] = 255
    f = pc.features(b, b.copy(), ROI)
    assert f.blind_frac == 1.0
    res, why = pc.decide(f)
    assert res == "unsure" and "都是白的" in why
    assert pc.decide(f, pc.Limits(max_blind_frac=1.0))[0] == "fail"  # once fold-back is confirmed on site


def test_whole_box_change_is_unsure():
    b = np.full((240, 320), 120, np.uint8)
    a = b.copy()
    a[60:140, 100:180] = 30  # everything in the box went dark: not a corner lift
    assert pc.decide(pc.features(b, a, ROI))[0] == "unsure"


def test_lifted_area_is_reported_in_picture_pixels():
    rng = np.random.default_rng(73)
    f = pc.features(*scene(rng, peeled_px=60), ROI)
    assert f.blob_area_px == pytest.approx(61 * 62 / 2, rel=0.05)
    assert (f.blob_x, f.blob_y) == (100, 60)
    assert f.blob_w == pytest.approx(61, abs=2) and f.blob_h == pytest.approx(61, abs=2)
    assert f.blob_cx == pytest.approx(120, abs=2) and f.blob_cy == pytest.approx(80, abs=2)
    none = pc.features(*scene(rng, peeled_px=0), ROI)
    assert none.blob_area_px == 0


def test_two_channel_picture_is_refused_cleanly():
    img = np.zeros((240, 320, 2), np.uint8)
    with pytest.raises(pc.PeelCheckError):
        pc.features(img, img, ROI)


def test_onsite_copy_is_identical():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assert (root / "src/wr/peelcheck.py").read_bytes() == (root / "scripts/onsite/peelcheck.py").read_bytes()


# --- change direction: a dark nozzle in view, a bright lifted film ---------


def nozzle_scene(rng, tent=False):
    """Dark film; in the after picture a black nozzle covers part of the box; a lifted film is a bright streak."""
    before = np.full((240, 320), 70, np.float32) + rng.normal(0, 2, (240, 320))
    before[:, :60] = 150  # brighter surround so the lighting can be measured
    before[:, 260:] = 150
    after = before + rng.normal(0, 2, (240, 320))
    after[100:140, 140:180] = 10  # nozzle, darker than the film
    if tent:
        after[92:100, 110:150] = 230  # narrow bright fold next to the nozzle
    return np.clip(before, 0, 255).astype(np.uint8), np.clip(after, 0, 255).astype(np.uint8)


NOZZLE_ROI = pc.Roi(x=100, y=60, w=80, h=80, corner_x=145, corner_y=100)


def test_nozzle_alone_is_a_change_only_when_darkening_counts():
    rng = np.random.default_rng(80)
    b, a = nozzle_scene(rng, tent=False)
    assert pc.features(b, a, NOZZLE_ROI).changed_frac > 0.2  # counted both ways the nozzle looks like a lift
    f = pc.features(b, a, NOZZLE_ROI, direction="brighter")
    assert f.changed_frac == 0.0
    assert pc.decide(f)[0] == "fail"


def test_bright_fold_next_to_the_nozzle_is_measured_without_the_nozzle():
    rng = np.random.default_rng(81)
    b, a = nozzle_scene(rng, tent=True)
    f = pc.features(b, a, NOZZLE_ROI, direction="brighter")
    assert f.blob_area_px == pytest.approx(8 * 40, rel=0.15)
    assert f.corner_dist < 0.05  # the fold touches the nozzle tip
    assert (f.blob_y, f.blob_h) == (92, 8)
    d = pc.features(b, a, NOZZLE_ROI, direction="darker")
    assert d.blob_area_px == pytest.approx(40 * 40, rel=0.1)  # and "darker" sees only the nozzle


def test_unknown_direction_is_refused():
    rng = np.random.default_rng(82)
    b, a = nozzle_scene(rng)
    with pytest.raises(pc.PeelCheckError):
        pc.features(b, a, NOZZLE_ROI, direction="up")


# --- "brighter" must not be fooled by light, saturation or occlusion ---


def test_brighter_light_rise_on_a_near_white_patch_is_not_a_lift():
    before = np.full((240, 320), 120, np.float32)
    before[70:110, 105:150] = 228  # a pale patch that the brighter light pushes into saturation
    for light in (1.08, 1.12, 1.2):
        after = before * light
        after[100:140, 140:180] = 10  # nozzle
        b, a = np.clip(before, 0, 255).astype(np.uint8), np.clip(after, 0, 255).astype(np.uint8)
        f = pc.features(b, a, NOZZLE_ROI, direction="brighter")
        assert pc.decide(f, pc.Limits(max_glare_frac=1.0))[0] != "success", light


def test_brighter_whole_visible_box_change_is_unsure_even_with_a_nozzle_in_it():
    before = np.full((240, 320), 10, np.uint8)  # dark surround: lighting cannot be measured
    before[60:140, 100:180] = 190
    after = before.copy()
    after[60:140, 100:180] = 219  # light +15 %
    after[60:140, 160:180] = 10  # nozzle over a quarter of the box
    f = pc.features(before, after, NOZZLE_ROI, direction="brighter")
    assert not f.gain_known
    assert f.hidden_frac == pytest.approx(0.25, abs=0.02)
    assert pc.decide(f, pc.Limits(max_glare_frac=1.0))[0] == "unsure"


def test_brighter_box_hidden_by_the_nozzle_is_unsure_not_fail():
    rng = np.random.default_rng(90)
    b, a = nozzle_scene(rng)
    a[60:140, 100:176] = 10  # nozzle hides 95 % of the box
    f = pc.features(b, a, NOZZLE_ROI, direction="brighter")
    assert f.hidden_frac > 0.9
    res, why = pc.decide(f)
    assert res == "unsure" and "挡住" in why


def test_brighter_with_lighting_drift_still_sees_only_the_fold():
    rng = np.random.default_rng(91)
    for light in (0.85, 1.15):
        b, a = nozzle_scene(rng, tent=True)
        a = np.clip(a.astype(np.float32) * light, 0, 255).astype(np.uint8)
        f = pc.features(b, a, NOZZLE_ROI, direction="brighter")
        assert f.gain == pytest.approx(light, abs=0.03)
        assert f.blob_area_px == pytest.approx(8 * 40, rel=0.2), light
        nothing = nozzle_scene(rng, tent=False)
        dim = np.clip(nothing[1].astype(np.float32) * light, 0, 255).astype(np.uint8)
        assert pc.features(nothing[0], dim, NOZZLE_ROI, direction="brighter").changed_frac < 0.01, light


def test_saturated_before_pixel_can_only_get_darker():
    before = np.full((240, 320), 120, np.uint8)
    before[60:140, 100:180] = 255
    after = (before.astype(np.float32) * 0.9).astype(np.uint8)  # dimmer light: 255 -> 229, no longer clipped
    f = pc.features(before, after, ROI, direction="brighter")
    assert f.changed_frac == 0.0


def test_hidden_frac_is_zero_when_both_directions_count():
    rng = np.random.default_rng(92)
    b, a = nozzle_scene(rng)
    assert pc.features(b, a, NOZZLE_ROI).hidden_frac == 0.0


# --- lighting that cannot be measured, limit sanity ---


def test_brighter_light_with_a_dark_surround_is_not_success():
    before = np.full((240, 320), 12, np.uint8)  # surround too dark to measure the lighting
    before[60:100, 100:140] = 120  # a pale patch at the corner, film not lifted
    after = before.copy()
    after[60:100, 100:140] = 150  # only the light got 1.25x brighter
    f = pc.features(before, after, ROI)
    assert not f.gain_known
    loose = pc.Limits(ok_changed_frac=0.2)
    res, why = pc.decide(f, loose)
    assert res == "unsure" and "光照" in why
    # once the light is confirmed fixed on site the guard can be opened, and only then
    assert pc.decide(f, pc.Limits(ok_changed_frac=0.2, allow_unknown_gain=1.0))[0] == "success"


def test_default_limits_are_valid_and_fitted_limits_stay_valid():
    pc.validate_limits(pc.Limits())
    pc.validate_limits(pc.fit_limits(*dataset(100)))


@pytest.mark.parametrize("name,value", [
    ("max_glare_frac", float("nan")), ("max_gain_dev", float("inf")), ("max_changed_frac", 2.0),
    ("max_hidden_frac", -0.1), ("ok_changed_frac", -1.0), ("ok_changed_frac", 0.0), ("ok_corner_dist", 99.0),
    ("fail_changed_frac", -1.0), ("ok_mean_delta", 0.0), ("ok_compactness", True), ("allow_unknown_gain", 0.5),
    ("max_blind_frac", "0.5"),
])
def test_unreasonable_limits_are_refused(name, value):
    with pytest.raises(pc.PeelCheckError):
        pc.validate_limits(pc.Limits(**{name: value}))


def test_fail_limit_above_success_limit_is_refused():
    with pytest.raises(pc.PeelCheckError):
        pc.validate_limits(pc.Limits(ok_changed_frac=0.05, fail_changed_frac=0.1))


# --- more cases ----------------------------------------


def test_fitted_limits_are_always_usable_or_refused():
    rows, labels = dataset(110)
    rng = np.random.default_rng(111)
    for _ in range(6):  # several "lifted" examples that show no change at all: the samples are unusable
        rows.append(pc.features(*scene(rng, peeled_px=0), ROI))
        labels.append(True)
    try:
        lim = pc.fit_limits(rows, labels)
    except pc.PeelCheckError:
        return  # refused: fine
    pc.validate_limits(lim)  # or usable: also fine. Never an unusable set returned silently.


def test_colour_hue_change_with_tiny_brightening_is_not_counted_as_brighter():
    b = np.full((240, 320, 3), 120, np.uint8)
    a = b.copy()
    a[60:100, 100:140] = (40, 125, 160)  # strong hue change, grey level nearly unchanged
    grey = lambda im: float(pc._grey(im)[70, 110])
    assert abs(grey(a) - grey(b)) < 12
    assert pc.features(b, a, ROI, direction="brighter").changed_frac == 0.0
    assert pc.features(b, a, ROI, direction="any").changed_frac > 0.2  # both directions still see the colour change
