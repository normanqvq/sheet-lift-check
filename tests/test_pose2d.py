import dataclasses

import numpy as np
import pytest

from wr import pose2d, synth
from wr.frames import wrap_rect_deg

CFG = synth.SynthConfig()
H = CFG.camera.H_table_to_px()
CLEAN = dataclasses.replace(
    CFG, texture=(0, 0), p_holes=0.0, gain=(1, 1), gradient=(0, 0), vignette=(0, 0),
    specular=(0, 0), blur_sigma_px=(0, 0), noise_sigma=(0, 0), streak_contrast=(0, 0),
)


def _errors(sc, p):
    return np.hypot(p.dx_mm - sc.dx_mm, p.dy_mm - sc.dy_mm), abs(wrap_rect_deg(p.dtheta_deg - sc.dtheta_deg))


@pytest.mark.parametrize("index", range(8))
def test_clean_image_is_nearly_exact(index):
    sc = synth.scene_for("train", index, CLEAN)
    p = pose2d.estimate_pose(synth.render(sc, 1, CLEAN), H, (sc.width_mm, sc.height_mm))
    assert p.ok, p.reason
    pos, ang = _errors(sc, p)
    assert pos < 0.01 and ang < 0.01  # 0.01 mm is 0.04 px
    assert p.size_mm == pytest.approx((sc.width_mm, sc.height_mm), abs=0.05)


def test_default_nuisances():
    """Full randomisation: most images are solved, and solved ones are accurate."""
    pos, ang, failed = [], [], 0
    for i in range(60):
        sc = synth.scene_for("train", i)
        p = pose2d.estimate_pose(synth.render(sc, 1), H, (sc.width_mm, sc.height_mm))
        if not p.ok:
            failed += 1
            continue
        e = _errors(sc, p)
        pos.append(e[0])
        ang.append(e[1])
    assert failed <= 4
    assert np.median(pos) < 0.02 and np.median(ang) < 0.02
    assert np.percentile(pos, 90) < 0.1


def test_refinement_beats_the_coarse_box():
    coarse, fine = [], []
    for i in range(20):
        sc = synth.scene_for("train", i, CLEAN)
        img = synth.render(sc, 1, CLEAN)
        coarse.append(_errors(sc, pose2d.estimate_pose(img, H, refine=False))[0])
        fine.append(_errors(sc, pose2d.estimate_pose(img, H))[0])
    assert np.mean(fine) < 0.2 * np.mean(coarse)


def test_reports_failure_instead_of_guessing():
    blank = np.full((960, 1280), 120, np.uint8)
    assert not pose2d.estimate_pose(blank, H).ok

    sc = synth.scene_for("train", 0, CLEAN)
    p = pose2d.estimate_pose(synth.render(sc, 1, CLEAN), H, (sc.width_mm + 20, sc.height_mm))
    assert not p.ok and "expected" in p.reason
    assert np.isnan(p.dx_mm)


def _scene(specs, dtheta):
    cfg = dataclasses.replace(CLEAN, specs=specs)
    sc = dataclasses.replace(synth.scene_for("train", 0, cfg), dx_mm=2.0, dy_mm=-3.0, dtheta_deg=dtheta)
    return sc, synth.render(sc, 1, cfg)


@pytest.mark.parametrize(
    "specs, true_deg, reported_deg",
    [
        ((("S", 120.0, 80.0),), 80.0, 80.0),
        ((("S", 120.0, 80.0),), 100.0, -80.0),  # half-turn symmetry: 100 and -80 look identical
        ((("tall", 80.0, 120.0),), 10.0, 10.0),  # width is the short side
        ((("sq", 100.0, 100.0),), 50.0, -40.0),  # quarter-turn symmetry of a square
        ((("sq", 100.0, 100.0),), -50.0, 40.0),
    ],
)
def test_angle_ambiguities(specs, true_deg, reported_deg):
    sc, img = _scene(specs, true_deg)
    p = pose2d.estimate_pose(img, H, (sc.width_mm, sc.height_mm))
    assert p.ok, p.reason
    assert p.dtheta_deg == pytest.approx(reported_deg, abs=0.02)
    assert (p.dx_mm, p.dy_mm) == pytest.approx((2.0, -3.0), abs=0.01)


@pytest.mark.parametrize("method, tol_deg", [("tensor", 1.0), ("fft", 3.0), ("gabor", 2.0)])
def test_streak_angle_methods(method, tol_deg):
    cfg = dataclasses.replace(CFG, streak_contrast=(0.04, 0.04), noise_sigma=(0, 4))
    errors = []
    for i in range(16):
        sc = synth.scene_for("train", i, cfg)
        img = synth.render(sc, 1, cfg)
        p = pose2d.estimate_pose(img, H, (sc.width_mm, sc.height_mm))
        if not p.ok:
            continue
        f = pose2d.streak_angle(img, H, p, method)
        errors.append(abs(wrap_rect_deg(f.phi_deg - synth.streak_angle_deg(sc))))
        # Relative to the sheet, the angle lands on the streak direction of the scene.
        streak = wrap_rect_deg(f.phi_deg - p.dtheta_deg)
        assert abs(wrap_rect_deg(streak - sc.streak_local_deg)) < 22.5
    assert len(errors) >= 14 and np.median(errors) < tol_deg


def test_streak_strength_drops_without_texture():
    with_tex = dataclasses.replace(CLEAN, streak_contrast=(0.04, 0.04))
    sc = synth.scene_for("train", 1, with_tex)
    plain = dataclasses.replace(sc, streak_contrast=0.0, noise_sigma=4.0)
    p = pose2d.estimate_pose(synth.render(sc, 1, with_tex), H)
    strong = pose2d.streak_angle(synth.render(sc, 1, with_tex), H, p).strength
    weak = pose2d.streak_angle(synth.render(plain, 1, with_tex), H, p).strength
    assert strong > 0.8 and weak < 0.2
