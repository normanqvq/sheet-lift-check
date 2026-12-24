"""Calibration of a fixed camera over a flat table.

A flat board with known points lies on the table; find the 3x3 homography that maps
table mm to pixels. One matrix covers scale, rotation, offset and camera tilt (not lens
distortion).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from wr.frames import apply_h, rot2d

# --- calibration board ------------------------------------------------------------


def board_points_mm(cols: int = 9, rows: int = 6, square_mm: float = 20.0) -> np.ndarray:
    """Inner corners of a checkerboard centred on the table origin, row by row from top-left."""
    xs = (np.arange(cols) - (cols - 1) / 2) * square_mm
    ys = ((rows - 1) / 2 - np.arange(rows)) * square_mm
    return np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)


def render_board(
    H_table_to_px: np.ndarray,
    size: tuple[int, int] = (1280, 960),
    cols: int = 9,
    rows: int = 6,
    square_mm: float = 20.0,
    blur_sigma_px: float = 1.0,
    noise_sigma: float = 2.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Image of the board as a camera with homography `H_table_to_px` sees it."""
    ppm = 5  # the flat board is drawn at 5 px per mm, then warped into the camera
    nx, ny = cols + 1, rows + 1  # squares
    margin = square_mm
    w_mm, h_mm = nx * square_mm + 2 * margin, ny * square_mm + 2 * margin
    flat = np.full((int(h_mm * ppm), int(w_mm * ppm)), 235, np.uint8)
    s = int(square_mm * ppm)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                x0, y0 = int(margin * ppm) + i * s, int(margin * ppm) + j * s
                flat[y0 : y0 + s, x0 : x0 + s] = 25
    # Flat-board pixel (i, j) sits at table X = (i + 0.5) / ppm - w/2, Y = h/2 - (j + 0.5) / ppm.
    flat_to_table = np.array([[1 / ppm, 0, 0.5 / ppm - w_mm / 2], [0, -1 / ppm, h_mm / 2 - 0.5 / ppm], [0, 0, 1]])
    img = cv2.warpPerspective(flat, H_table_to_px @ flat_to_table, size, flags=cv2.INTER_AREA, borderValue=110)
    img = img.astype(np.float32)
    if blur_sigma_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma_px)
    if noise_sigma > 0:
        rng = rng or np.random.default_rng(0)
        img += rng.standard_normal(img.shape).astype(np.float32) * noise_sigma
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def detect_board(img: np.ndarray, cols: int = 9, rows: int = 6) -> np.ndarray | None:
    """Sub-pixel inner corners in the order of `board_points_mm`, or None."""
    found, corners = cv2.findChessboardCornersSB(img, (cols, rows), flags=cv2.CALIB_CB_ACCURACY)
    if not found:
        return None
    pts = corners.reshape(-1, 2).astype(np.float64)
    if pts[0].sum() > pts[-1].sum():
        pts = pts[::-1].copy()
    return pts


def fit_homography(table_mm: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Least-squares homography table -> pixel from 4 or more point pairs."""
    H, _ = cv2.findHomography(np.asarray(table_mm, np.float64), np.asarray(px, np.float64), 0)
    if H is None:
        raise ValueError("homography could not be fitted: points are degenerate")
    return H


def table_error_mm(H_est: np.ndarray, H_true: np.ndarray, check_mm: np.ndarray) -> np.ndarray:
    """How far each check point lands from where it should, when pixels are read back through H_est."""
    back = apply_h(np.linalg.inv(H_est), apply_h(H_true, check_mm))
    return np.linalg.norm(back - check_mm, axis=-1)


