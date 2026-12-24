"""Coordinate frames: pixel <-> table.

Pixel frame:  (u, v) in px, u right, v down, integer coordinates are pixel centres.
Table frame:  (X, Y) in mm, X right, Y up as seen by the top camera, origin at the
              ideal sheet centre. Angles are counter-clockwise, in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    """Ideal fixed top camera looking straight down: one scale, no lens distortion."""

    width: int = 1280
    height: int = 960
    mm_per_px: float = 0.25

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2

    def H_table_to_px(self) -> np.ndarray:
        s = 1.0 / self.mm_per_px
        return np.array([[s, 0.0, self.cx], [0.0, -s, self.cy], [0.0, 0.0, 1.0]])

    def table_to_px(self, pts_mm) -> np.ndarray:
        return apply_h(self.H_table_to_px(), pts_mm)

    def px_to_table(self, pts_px) -> np.ndarray:
        return apply_h(np.linalg.inv(self.H_table_to_px()), pts_px)


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    """Apply a 3x3 homography to points of shape (2,) or (N, 2)."""
    p = np.asarray(pts, dtype=np.float64)
    flat = p.reshape(-1, 2)
    q = np.c_[flat, np.ones(len(flat))] @ np.asarray(H, dtype=np.float64).T
    return (q[:, :2] / q[:, 2:3]).reshape(p.shape)


def wrap_deg(a: float) -> float:
    """Wrap an angle to (-180, 180]. Use for directions (alpha)."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def wrap_rect_deg(a: float) -> float:
    """Wrap to (-90, 90]: a rectangle looks the same after a 180 degree turn."""
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


def rot2d(deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s], [s, c]])
