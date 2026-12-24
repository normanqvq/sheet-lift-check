import dataclasses
import json

import cv2
import numpy as np
import pytest

from wr import synth
from wr.frames import Camera, wrap_deg, wrap_rect_deg

# Every nuisance switched off: flat table, flat film, no blur, no noise.
CLEAN = dataclasses.replace(
    synth.SynthConfig(),
    texture=(0, 0), p_holes=0.0, gain=(1, 1), gradient=(0, 0), vignette=(0, 0),
    specular=(0, 0), blur_sigma_px=(0, 0), noise_sigma=(0, 0), streak_contrast=(0, 0),
)


def test_camera_round_trip_and_axes():
    cam = Camera()
    pts = np.array([[0.0, 0.0], [12.5, -7.25], [-100.0, 60.0]])
    assert np.allclose(cam.px_to_table(cam.table_to_px(pts)), pts)
    assert np.allclose(cam.table_to_px([0, 0]), [cam.cx, cam.cy])
    u, v = cam.table_to_px([10, 10])
    assert u > cam.cx and v < cam.cy  # +X is right, +Y is up in the image


def test_wrap():
    assert wrap_deg(190) == -170 and wrap_deg(-180) == 180 and wrap_deg(180) == 180
    assert wrap_rect_deg(95) == -85 and wrap_rect_deg(-90) == 90


def test_same_index_same_sample():
    a, b = synth.scene_for("train", 7), synth.scene_for("train", 7)
    assert a == b
    assert np.array_equal(synth.render(a, 2), synth.render(b, 2))
    assert synth.scene_for("train", 8) != a
    assert synth.scene_for("val", 7) != a  # splits never share samples


@pytest.mark.parametrize("index", range(6))
def test_shot1_label_matches_pixels(index):
    """Measure the sheet straight from a clean image and compare with the label."""
    sc = synth.scene_for("train", index, CLEAN)
    img = synth.render(sc, 1, CLEAN).astype(np.float64)
    lab = synth.make_label(sc, 1, CLEAN)
    cover = (img - img.min()) / (img.max() - img.min())  # 1 on the sheet, 0 on the table

    m = cv2.moments(cover)
    centre = np.array([m["m10"], m["m01"]]) / m["m00"]
    assert np.abs(centre - lab["pose"]["center_px"]).max() < 0.05

    mm2 = m["m00"] * CLEAN.camera.mm_per_px**2
    assert mm2 == pytest.approx(sc.width_mm * sc.height_mm, rel=2e-3)

    angle_img = 0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
    assert -angle_img == pytest.approx(lab["pose"]["dtheta_deg"], abs=0.05)  # v points down


@pytest.mark.parametrize("index", range(12))
def test_lift_geometry(index):
    cfg = dataclasses.replace(CLEAN, peel_corner=None, p_no_lift=0.0)
    sc = synth.scene_for("train", index, cfg)
    g = synth.lift_geometry_mm(sc)
    a, b = g["fold"]

    # The tip sits inside the sheet, `length` away from the fold line, in direction alpha from the corner.
    local = (g["tip"] - [sc.dx_mm, sc.dy_mm]) @ synth.rot2d(sc.dtheta_deg)
    assert abs(local[0]) < sc.width_mm / 2 and abs(local[1]) < sc.height_mm / 2
    ab = b - a
    dist = abs(ab[0] * (g["tip"] - a)[1] - ab[1] * (g["tip"] - a)[0]) / np.linalg.norm(ab)
    assert dist == pytest.approx(g["length_mm"])
    d = g["tip"] - g["corner"]
    assert wrap_deg(np.degrees(np.arctan2(d[1], d[0])) - g["alpha_deg"]) == pytest.approx(0, abs=1e-6)

    # In the image the uncovered triangle is the dark material, not film.
    img = synth.render(sc, 2, cfg)
    lab = synth.make_label(sc, 2, cfg)
    inside = np.zeros(img.shape, np.uint8)
    cv2.fillPoly(inside, [np.round(lab["lift"]["exposed_px"]).astype(np.int32)], 1)
    inside = cv2.erode(inside, np.ones((5, 5), np.uint8)).astype(bool)
    assert img[inside].mean() < 0.25 * 255 < sc.film_level * 255


@pytest.mark.parametrize("index", range(8))
def test_flap_is_rendered_where_the_label_says(index):
    """Make the flap much darker than the film and check the darkening covers exactly the labelled triangle."""
    cfg = dataclasses.replace(CLEAN, peel_corner=None, p_no_lift=0.0, flap_gain=(0.6, 0.6))
    sc = synth.scene_for("train", index, cfg)
    img = synth.render(sc, 2, cfg).astype(np.float64)
    lab = synth.make_label(sc, 2, cfg)
    film = sc.film_level * 255

    def region(poly, grow):
        m = np.zeros(img.shape, np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        k = np.ones((2 * abs(grow) + 1,) * 2, np.uint8)
        return (cv2.dilate(m, k) if grow > 0 else cv2.erode(m, k)).astype(bool)

    flap = np.asarray(lab["lift"]["flap_px"])
    inside = region(flap, -4)
    assert inside.sum() > 50
    assert img[inside].mean() == pytest.approx(0.6 * film, abs=3)
    # Film just outside the flap (beyond rims and shadow) keeps its own brightness.
    sheet = region(np.asarray(lab["pose"]["corners_px"]), -6)
    ring = sheet & region(flap, 30) & ~region(flap, 16) & ~region(np.asarray(lab["lift"]["exposed_px"]), 16)
    assert ring.sum() > 50 and img[ring].mean() == pytest.approx(film, abs=3)
    # The labelled tip is the flap's far vertex: flap pixels end there.
    tip = np.asarray(lab["lift"]["tip_px"])
    assert np.allclose(flap[2], tip)


def test_no_lift_and_shot1_has_no_lift_block(tmp_path):
    sc = dataclasses.replace(synth.scene_for("train", 0), lift_present=False)
    assert synth.make_label(sc, 2)["lift"] == {"present": False}
    assert "lift" not in synth.make_label(sc, 1)
    assert np.array_equal(synth.render(sc, 1), synth.render(dataclasses.replace(sc, lift_present=True), 1))

    synth.save_sample(tmp_path, "000000", synth.render(sc, 2), synth.make_label(sc, 2))
    saved = json.loads((tmp_path / "000000.json").read_text())
    assert saved["image"] == "000000.png" and saved["schema"] == synth.LABEL_SCHEMA
    assert cv2.imread(str(tmp_path / "000000.png"), cv2.IMREAD_UNCHANGED).shape == (960, 1280)


def test_nuisances_change_the_image():
    sc = synth.scene_for("train", 3, CLEAN)
    noisy = dataclasses.replace(sc, noise_sigma=8.0, blur_sigma_px=2.0, gain=0.8)
    assert not np.array_equal(synth.render(sc, 2, CLEAN), synth.render(noisy, 2, CLEAN))
    assert not np.array_equal(synth.render(noisy, 1, CLEAN), synth.render(noisy, 2, CLEAN))


@pytest.mark.parametrize("index", range(8))
def test_streak_texture_runs_along_the_label(index):
    """Gradients of a streaky texture point across the streaks; check that against phi."""
    cfg = dataclasses.replace(CLEAN, streak_contrast=(0.05, 0.05))
    sc = synth.scene_for("train", index, cfg)
    lab = synth.make_label(sc, 1, cfg)
    assert lab["streak"]["phi_deg"] == pytest.approx(wrap_rect_deg(sc.streak_local_deg + sc.dtheta_deg), abs=1e-4)

    u, v = np.round(lab["pose"]["center_px"]).astype(int)
    patch = synth.render(sc, 1, cfg)[v - 96 : v + 96, u - 96 : u + 96].astype(np.float32)
    gx, gy = cv2.Sobel(patch, cv2.CV_32F, 1, 0), cv2.Sobel(patch, cv2.CV_32F, 0, 1)
    across_img = 0.5 * np.degrees(np.arctan2(2 * (gx * gy).sum(), (gx * gx).sum() - (gy * gy).sum()))
    along_table = -(across_img + 90)  # along = across + 90 degrees; image v is down, table Y is up
    assert wrap_rect_deg(along_table - lab["streak"]["phi_deg"]) == pytest.approx(0, abs=2.0)  # Sobel on 8-bit streaks is a rough estimator
