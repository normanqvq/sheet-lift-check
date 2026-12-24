import json
import math

import cv2
import numpy as np
import pytest

from wr import synth, tipdet
from wr.frames import Camera, wrap_deg

CFG = synth.SynthConfig()
H = Camera().H_table_to_px()


def _first(present: bool, start: int = 0) -> int:
    return next(i for i in range(start, 200) if synth.scene_for("train", i).lift_present == present)


def test_roi_stays_inside_the_image():
    img = np.zeros((960, 1280), np.uint8)
    assert tipdet.roi_origin((640, 480), img.shape) == (480, 320)
    assert tipdet.roi_origin((5, 950), img.shape) == (0, 640)
    assert tipdet.roi_origin((1279, 0), img.shape) == (960, 0)
    crop, _ = tipdet.crop_roi(img, (5, 950))
    assert crop.shape == (320, 320)


def test_roi_sample_matches_the_full_image():
    i = _first(True)
    crop, truth = tipdet.roi_sample("train", i)
    scene = synth.scene_for("train", i)
    x0, y0 = truth["origin"]
    assert np.array_equal(crop, synth.render(scene, 2)[y0 : y0 + 320, x0 : x0 + 320])
    again, truth2 = tipdet.roi_sample("train", i)
    assert np.array_equal(crop, again) and truth == truth2

    full = np.asarray(synth.make_label(scene, 2)["lift"]["tip_px"])
    assert np.asarray(truth["kpts_px"])[0] + [x0, y0] == pytest.approx(full, abs=2e-3)
    k = np.asarray(truth["kpts_px"])
    assert k.min() > 6 and k.max() < 314  # every keypoint is inside the window with room to spare


@pytest.mark.parametrize("index", range(40))
def test_all_keypoints_fit_in_the_window(index):
    _, truth = tipdet.roi_sample("val", index)
    if truth["present"]:
        k = np.asarray(truth["kpts_px"])
        assert k.min() > 0 and k.max() < 320


def test_yolo_label_round_trip():
    _, truth = tipdet.roi_sample("train", _first(True))
    values = [float(v) for v in tipdet.yolo_label(truth).split()]
    assert values[0] == 0 and len(values) == 1 + 4 + 2 * 4
    cx, cy, w, h = values[1:5]
    k = np.array(values[5:]).reshape(4, 2) * 320
    assert k == pytest.approx(np.asarray(truth["kpts_px"]), abs=1e-3)
    assert (k[:, 0] > (cx - w / 2) * 320).all() and (k[:, 0] < (cx + w / 2) * 320).all()
    assert (k[:, 1] > (cy - h / 2) * 320).all() and (k[:, 1] < (cy + h / 2) * 320).all()

    _, empty = tipdet.roi_sample("train", _first(False))
    assert tipdet.yolo_label(empty) == "" and "kpts_px" not in empty


@pytest.mark.parametrize("index", range(12))
def test_geometry_from_true_keypoints_recovers_the_label(index):
    scene = synth.scene_for("train", index)
    g = synth.lift_geometry_mm(scene)
    if g is None:
        return
    kpts_mm = np.array([g["tip"], *g["fold"], g["corner"]])
    out = tipdet.lift_geometry(kpts_mm)
    assert wrap_deg(out["alpha_deg"] - g["alpha_deg"]) == pytest.approx(0, abs=1e-6)
    assert out["length_mm"] == pytest.approx(g["length_mm"])
    d = out["deformation"]
    assert d["exposed_area_mm2"] == pytest.approx(scene.lift_a_mm * scene.lift_b_mm / 2)
    assert d["fold_mm"] == pytest.approx(math.hypot(scene.lift_a_mm, scene.lift_b_mm))
    reach = scene.lift_a_mm * scene.lift_b_mm / d["fold_mm"]
    assert d["height_mm"] == pytest.approx(reach * math.sqrt(1 - scene.lift_raise**2), abs=1e-6)
    assert d["flap_area_mm2"] == pytest.approx(d["exposed_area_mm2"] * scene.lift_raise)
    # Swapping the two fold ends must not change anything.
    swapped = tipdet.lift_geometry(kpts_mm[[0, 2, 1, 3]])
    assert swapped["alpha_deg"] == pytest.approx(out["alpha_deg"]) and swapped["deformation"] == pytest.approx(d)


def test_result_from_keypoints_fills_every_field():
    crop, truth = tipdet.roi_sample("train", _first(True))
    kpts_full = np.asarray(truth["kpts_px"]) + truth["origin"]
    r = tipdet.result_from_keypoints(kpts_full, H, 0.9, "truth")
    assert r.tip_mm == pytest.approx(truth["tip_mm"], abs=2e-3)
    out = r.output()
    assert set(out) == {"tip_x_mm", "tip_y_mm", "alpha_deg", "length_mm", "conf"}
    assert out["alpha_deg"] == pytest.approx(truth["alpha_deg"], abs=0.02)
    assert tipdet.TipResult(False).output() == {"tip_x_mm": None, "tip_y_mm": None, "alpha_deg": None, "length_mm": None, "conf": 0.0}


def test_build_dataset_and_frozen_test_split(tmp_path):
    yaml = tipdet.build_dataset(tmp_path, {"train": 4, "test": 3})
    assert "kpt_shape: [4, 2]" in yaml.read_text()
    assert len(list((tmp_path / "images" / "train").glob("*.png"))) == 4
    truth = tipdet.load_truth(tmp_path, "test")
    assert [t["index"] for t in truth] == [0, 1, 2]
    img = cv2.imread(str(tmp_path / "images" / "test" / "000000.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(img, tipdet.roi_sample("test", 0)[0])

    before = json.loads((tmp_path / "manifest.json").read_text())["splits"]["test"]
    tipdet.build_dataset(tmp_path, {"train": 2, "test": 99})  # test is left alone, train shrinks cleanly
    assert json.loads((tmp_path / "manifest.json").read_text())["splits"]["test"] == before
    assert len(list((tmp_path / "images" / "test").glob("*.png"))) == 3
    assert len(list((tmp_path / "images" / "train").glob("*.png"))) == 2
    assert len(list((tmp_path / "labels" / "train").glob("*.txt"))) == 2
    assert tipdet.verify_split(tmp_path, "test") == before


@pytest.mark.parametrize(
    "tamper",
    [
        lambda root: (root / "images" / "test" / "000001.png").write_bytes(b"tampered"),
        lambda root: (root / "labels" / "test" / "000000.txt").write_text(""),
        lambda root: (root / "truth_test.jsonl").write_text(""),
        lambda root: (root / "images" / "test" / "000002.png").unlink(),
        lambda root: (root / "images" / "test" / "000009.png").write_bytes(b"extra"),
    ],
)
def test_frozen_test_split_detects_tampering(tmp_path, tamper):
    tipdet.build_dataset(tmp_path, {"test": 3})
    tamper(tmp_path)
    with pytest.raises(RuntimeError, match="manifest"):
        tipdet.build_dataset(tmp_path, {"test": 3})
    with pytest.raises(RuntimeError, match="manifest"):
        tipdet.verify_split(tmp_path, "test")


def test_one_directory_holds_one_dataset_version(tmp_path, monkeypatch):
    import dataclasses

    tipdet.build_dataset(tmp_path, {"train": 2, "test": 2})
    with pytest.raises(RuntimeError, match="different config"):
        tipdet.build_dataset(tmp_path, {"train": 2}, dataclasses.replace(CFG, p_no_lift=0.5))
    monkeypatch.setattr(tipdet, "DATASET", "tipdet-data-99")
    with pytest.raises(RuntimeError, match="different dataset"):
        tipdet.build_dataset(tmp_path, {"train": 2})
    monkeypatch.undo()
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(RuntimeError, match="no manifest"):
        tipdet.build_dataset(tmp_path, {"test": 5})


@pytest.mark.parametrize("corner", [1, 2, 3])
def test_other_peel_corners(corner):
    import dataclasses

    cfg = dataclasses.replace(CFG, peel_corner=corner, p_no_lift=0.0)
    for i in range(6):
        crop, truth = tipdet.roi_sample("train", i, cfg)
        scene = synth.scene_for("train", i, cfg)
        assert scene.lift_corner == corner
        k = np.asarray(truth["kpts_px"])
        assert k.min() > 0 and k.max() < 320
        r = tipdet.result_from_keypoints(k + truth["origin"], H, 1.0, "truth")
        assert wrap_deg(r.alpha_deg - truth["alpha_deg"]) == pytest.approx(0, abs=0.05)
        assert r.length_mm == pytest.approx(truth["length_mm"], abs=0.01)
        # alpha points from the sheet corner into the sheet, whichever corner it is
        centre = np.array([scene.dx_mm, scene.dy_mm])
        corner_mm = synth.sheet_corners_mm(scene)[corner]
        inward = centre - corner_mm
        assert math.cos(math.radians(r.alpha_deg)) * inward[0] + math.sin(math.radians(r.alpha_deg)) * inward[1] > 0


def test_degenerate_keypoints_are_a_miss():
    k = np.array([[100.0, 100.0], [120.0, 90.0], [120.0, 90.0], [130.0, 80.0]])  # both fold ends in one place
    r = tipdet.result_from_keypoints(k, H, 0.9, "m")
    assert not r.found and r.output()["tip_x_mm"] is None
    with pytest.raises(ValueError):
        tipdet.lift_geometry(k)


def test_classical_baseline_on_easy_images():
    """Clear flap, little noise: the untrained method finds the tip to about a millimetre."""
    import dataclasses

    cfg = dataclasses.replace(CFG, flap_gain=(0.75, 0.8), noise_sigma=(0, 2), blur_sigma_px=(0, 1), p_no_lift=0.0, streak_contrast=(0.005, 0.01))
    errors = []
    for i in range(24):
        roi, truth = tipdet.roi_sample("train", i, cfg)
        r = tipdet.classical_detect(roi, truth["origin"], H)
        if r.found:
            errors.append(math.hypot(r.tip_mm[0] - truth["tip_mm"][0], r.tip_mm[1] - truth["tip_mm"][1]))
            assert r.model == tipdet.CLASSICAL and 0 <= r.conf <= 1
    assert len(errors) >= 20 and np.median(errors) < 1.5


def test_classical_baseline_sees_no_lift():
    import dataclasses

    cfg = dataclasses.replace(CFG, p_no_lift=1.0, noise_sigma=(0, 2))
    found = sum(tipdet.classical_detect(*tipdet.roi_sample("train", i, cfg)[:1], (0, 0), H).found for i in range(20))
    assert found <= 2


def test_calibration_is_monotone_and_matches_frequencies(tmp_path):
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 4000)
    correct = rng.uniform(0, 1, 4000) < raw**2  # true chance of being right is raw squared
    cal = tipdet.Calibration.fit(raw, correct)
    assert all(a <= b for a, b in zip(cal.p_correct, cal.p_correct[1:]))
    for r in (0.2, 0.5, 0.8, 0.95):
        assert cal(r) == pytest.approx(r**2, abs=0.08)
    assert cal(-5) == cal.p_correct[0] and cal(5) == cal.p_correct[-1]  # outside the fitted range: the end blocks

    cal.save(tmp_path / "c.json")
    assert tipdet.Calibration.load(tmp_path / "c.json") == cal


def test_calibration_pools_tied_scores_and_clamps():
    # Same score, different outcomes: one block, whatever order the samples come in.
    for outcomes in ([0, 1], [1, 0]):
        cal = tipdet.Calibration.fit([-40.0, -40.0], outcomes)
        assert cal.raw == [-40.0] and cal(-40.0) == 0.5
    cal = tipdet.Calibration.fit([-40, -40, -40, -3, -3, -1, -1, 0], [0, 1, 0, 0, 1, 1, 1, 1])
    assert len(set(cal.raw)) == len(cal.raw)
    assert cal(-40) == pytest.approx(1 / 3) and cal(-1000) == cal(-40)  # below the fitted range: the lowest block
    assert cal(0) == 1.0 and cal(50) == 1.0
    with pytest.raises(ValueError):
        tipdet.Calibration.fit([], [])


def test_pick_threshold():
    conf = [0.9, 0.8, 0.7, 0.6, 0.5]
    correct = [1, 1, 0, 1, 0]
    pick = lambda c, r, target: tipdet.pick_threshold(c, r, target, min_accepted=1)
    assert pick(conf, correct, 1.0) == 0.8
    assert pick(conf, correct, 0.75) == 0.6  # 3 of 4 right down to 0.6
    assert pick(conf, correct, 0.5) == 0.5
    assert pick([0.9, 0.5], [0, 0], 0.9) is None
    assert pick([], [], 0.9) is None
    # Tied scores are accepted or rejected together.
    assert pick([0.9, 0.7, 0.7], [1, 1, 0], 0.9) == 0.9


def test_pick_threshold_needs_enough_accepted_samples():
    # One lucky top answer is not evidence of 98% precision.
    conf, right = [0.99] + [0.5] * 100, [1] + [0] * 100
    assert tipdet.pick_threshold(conf, right, 0.98) is None
    conf, right = [0.99] * 40 + [0.5] * 100, [1] * 40 + [0] * 100
    assert tipdet.pick_threshold(conf, right, 0.98) == 0.99
    assert tipdet.pick_threshold(conf, right, 0.98, min_accepted=41) is None


