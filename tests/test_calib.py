import math

import numpy as np
import pytest

from wr import calib
from wr.frames import Camera, apply_h, rot2d

IDEAL = Camera().H_table_to_px()


def tilted_camera() -> np.ndarray:
    """A camera that is slightly rotated, shifted, zoomed and tilted."""
    tweak = np.array([[1.03 * math.cos(0.02), -math.sin(0.02), 14.0], [math.sin(0.02), 0.98 * math.cos(0.02), -9.0], [6e-5, -4e-5, 1.0]])
    return tweak @ IDEAL


CHECK = np.stack(np.meshgrid(np.linspace(-120, 120, 9), np.linspace(-90, 90, 7)), -1).reshape(-1, 2)


def test_homography_from_exact_points():
    H_true = tilted_camera()
    table = calib.board_points_mm()
    H = calib.fit_homography(table, apply_h(H_true, table))
    assert calib.table_error_mm(H, H_true, CHECK).max() < 1e-4  # 0.1 micron


def test_board_image_calibrates_the_camera():
    H_true = tilted_camera()
    px = calib.detect_board(calib.render_board(H_true))
    assert px is not None and px.shape == (54, 2)
    table = calib.board_points_mm()
    assert np.abs(px - apply_h(H_true, table)).max() < 0.2  # corners found to a fraction of a pixel
    H = calib.fit_homography(table, px)
    assert calib.table_error_mm(H, H_true, CHECK).max() < 0.05
    # Skipping calibration and trusting the nominal scale is off by millimetres.
    assert calib.table_error_mm(IDEAL, H_true, CHECK).max() > 3.0


