"""Where is the sheet in a top view? Classical vision, nothing is trained.

    image -> threshold -> largest outline -> rotated box        (coarse, about 1 px)
          -> find each side to sub-pixel, fit 4 lines, intersect (refined, about 0.05 px)
          -> corners to table mm through the homography -> dx, dy, dtheta

Also `streak_angle`: direction of a faint streak texture inside the sheet, three ways.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from wr.frames import apply_h, wrap_rect_deg


@dataclass
class Pose2D:
    ok: bool
    dx_mm: float = math.nan
    dy_mm: float = math.nan
    dtheta_deg: float = math.nan
    size_mm: tuple[float, float] = (math.nan, math.nan)  # measured long side, short side
    corners_px: np.ndarray | None = None
    reason: str = ""  # why ok is False


_COARSE_SCALE = 2


def _coarse_boxes(img: np.ndarray) -> list[np.ndarray]:
    """Rotated boxes around closed outlines in the image, biggest first.

    Brightness alone cannot separate sheet from table when the lighting falls off across
    the view: the bright side of the table beats the dim side of the sheet, so a global
    threshold fails. What does separate them is sharpness. The sheet border is a step a
    few pixels wide; lighting and table mottle change over tens of pixels. So look for
    edges (Canny), not for brightness, and take the regions those edges enclose.
    """
    k = _COARSE_SCALE
    small = cv2.resize(img, (img.shape[1] // k, img.shape[0] // k), interpolation=cv2.INTER_AREA)
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # fill small dark dots
    small = cv2.GaussianBlur(small, (0, 0), 1.5)
    dx = cv2.Sobel(small, cv2.CV_16S, 1, 0)
    dy = cv2.Sobel(small, cv2.CV_16S, 0, 1)
    typical = float(np.median(np.abs(dx) + np.abs(dy)))  # slope of everything that is not an edge
    high = 4.0 * typical + 8.0
    edges = cv2.Canny(dx, dy, high / 2, high)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))  # bridge one-pixel gaps
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    # Use each outline's convex hull: a border with a gap in it still has the right hull.
    hulls = sorted((cv2.convexHull(c) for c in contours), key=cv2.contourArea, reverse=True)[:5]
    for hull in hulls:
        area = cv2.contourArea(hull)
        (cx, cy), (bw, bh), _ = rect = cv2.minAreaRect(hull)
        if area < 0.01 * small.size or area < 0.9 * bw * bh:  # too small, or not rectangular
            continue
        boxes.append(cv2.boxPoints(rect).astype(np.float64) * k + (k - 1) / 2)
    return boxes


def _refine_box(img: np.ndarray, box: np.ndarray, reach: float = 8.0) -> np.ndarray | None:
    """Move each side of the box onto the real edge, to a fraction of a pixel.

    Along every side, look at short intensity profiles that cross it. The edge is where
    the intensity changes fastest, located as the weighted centre of the squared slope.
    Fit a robust line through those points; neighbouring lines meet at the corners.
    """
    smooth = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    centre = box.mean(0)
    offsets = np.arange(-reach, reach + 0.25, 0.5)
    t = np.linspace(0.12, 0.88, 48)  # stay away from the corners
    lines = []
    for a, b in zip(box, np.roll(box, -1, axis=0)):
        along = (b - a) / np.linalg.norm(b - a)
        normal = np.array([along[1], -along[0]])
        if np.dot(normal, (a + b) / 2 - centre) < 0:
            normal = -normal  # point away from the sheet
        base = a + np.outer(t, b - a)
        pts = base[:, None, :] + offsets[None, :, None] * normal  # (samples, offsets, 2)
        prof = cv2.remap(smooth, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        slope = np.diff(prof, axis=1)
        slope *= np.sign(np.median(slope.sum(1))) or 1.0  # same sign for bright-on-dark and dark-on-bright
        weight = np.clip(slope, 0, None) ** 2
        total = weight.sum(1)
        good = total > 0.25 * np.median(total)  # drop profiles with no clear edge
        if good.sum() < 8:
            return None
        mid = (offsets[:-1] + offsets[1:]) / 2
        shift = (weight[good] * mid).sum(1) / total[good]
        edge = (base[good] + shift[:, None] * normal).astype(np.float32)
        vx, vy, x0, y0 = cv2.fitLine(edge, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], np.float64), np.array([vx, vy], np.float64)))
    corners = []
    for (p, d), (q, e) in zip(lines, lines[1:] + lines[:1]):
        m = np.array([d, -e]).T
        if abs(np.linalg.det(m)) < 1e-6:
            return None
        corners.append(p + np.linalg.solve(m, q - p)[0] * d)
    return np.array(corners)


def estimate_pose(
    img: np.ndarray,
    H_table_to_px: np.ndarray,
    sheet_mm: tuple[float, float] | None = None,
    refine: bool = True,
    size_tol_mm: float = 3.0,
) -> Pose2D:
    """Sheet pose in the table frame from one mono image."""
    boxes = _coarse_boxes(img)
    if not boxes:
        return Pose2D(False, reason="no sheet found")
    last = Pose2D(False, reason="no sheet found")
    for box in boxes:
        last = _pose_from_box(img, box, H_table_to_px, sheet_mm, refine, size_tol_mm)
        if last.ok:
            break
    return last


def _pose_from_box(img, box, H_table_to_px, sheet_mm, refine, size_tol_mm) -> Pose2D:
    if refine:
        for _ in range(2):  # second pass samples along the already-corrected sides
            box = _refine_box(img, box)
            if box is None:
                return Pose2D(False, reason="edges not clear enough to refine")

    c = apply_h(np.linalg.inv(H_table_to_px), box)  # corners in table mm, in order around the sheet
    side_a = ((c[1] - c[0]) + (c[2] - c[3])) / 2
    side_b = ((c[2] - c[1]) + (c[3] - c[0])) / 2
    len_a, len_b = np.linalg.norm(side_a), np.linalg.norm(side_b)
    long_axis, size = (side_a, (len_a, len_b)) if len_a >= len_b else (side_b, (len_b, len_a))
    angle = math.degrees(math.atan2(long_axis[1], long_axis[0]))

    square = abs(size[0] - size[1]) < size_tol_mm
    if sheet_mm is not None:
        want = (max(sheet_mm), min(sheet_mm))
        if abs(size[0] - want[0]) > size_tol_mm or abs(size[1] - want[1]) > size_tol_mm:
            return Pose2D(False, size_mm=size, corners_px=box, reason=f"size {size[0]:.1f} x {size[1]:.1f} mm, expected {want[0]} x {want[1]}")
        if sheet_mm[1] > sheet_mm[0] and not square:
            angle -= 90.0  # width is the short side
    if square:
        angle = 45.0 - (45.0 - angle) % 90.0  # four-fold symmetry: keep the turn nearest zero, in (-45, 45]
    centre = c.mean(0)
    return Pose2D(True, float(centre[0]), float(centre[1]), wrap_rect_deg(angle), size, box)


# --- streak direction --------------------------------------------------------------


@dataclass
class StreakAngle:
    phi_deg: float  # streak direction in the table frame, an orientation in (-90, 90]
    strength: float  # how one-directional the texture is; compare only within one method


def _texture_patch(img: np.ndarray, pose: Pose2D, patch_px: int) -> np.ndarray:
    """Square crop from the middle of the sheet with lighting removed (high-pass)."""
    c = pose.corners_px
    short = min(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1]))
    half = int(min(patch_px / 2, 0.35 * short))
    u, v = np.round(c.mean(0)).astype(int)
    patch = img[v - half : v + half, u - half : u + half].astype(np.float32)
    return patch - cv2.GaussianBlur(patch, (0, 0), 6.0)


def _peak(values: np.ndarray) -> float:
    """Index of the maximum of a circular array, refined with a parabola through 3 points."""
    n = len(values)
    i = int(np.argmax(values))
    a, b, c = values[(i - 1) % n], values[i], values[(i + 1) % n]
    denom = a - 2 * b + c
    return i + (0.5 * (a - c) / denom if denom != 0 else 0.0)


def _across_tensor(patch: np.ndarray) -> tuple[float, float]:
    """Structure tensor: average the outer product of the gradient with itself.

    Gradients point across the streaks. Opposite gradients (dark-to-bright and
    bright-to-dark) must not cancel, which is why the products are averaged and not the
    gradients. The main axis of the resulting 2x2 matrix is the across direction.
    """
    smooth = cv2.GaussianBlur(patch, (0, 0), 1.0)
    gx, gy = cv2.Scharr(smooth, cv2.CV_32F, 1, 0), cv2.Scharr(smooth, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    across = 0.5 * math.degrees(math.atan2(2 * jxy, jxx - jyy))
    return across, math.hypot(jxx - jyy, 2 * jxy) / max(jxx + jyy, 1e-12)


def _across_fft(patch: np.ndarray) -> tuple[float, float]:
    """Power spectrum: streaks along one direction put their energy on the line across it."""
    n = patch.shape[0]
    window = np.hanning(n).astype(np.float32)
    power = np.abs(np.fft.rfft2(patch * window[:, None] * window[None, :])) ** 2
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.rfftfreq(n)[None, :]
    radius = np.hypot(fx, fy)
    band = (radius > 0.04) & (radius < 0.35)  # skip leftover lighting and pixel noise
    angle = np.degrees(np.arctan2(fy, fx)) % 180.0
    hist = np.bincount(angle[band].astype(int) % 180, weights=power[band], minlength=180)
    count = np.bincount(angle[band].astype(int) % 180, minlength=180)
    hist = hist / np.maximum(count, 1)
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    smooth = np.convolve(np.r_[hist[-6:], hist, hist[:6]], kernel / kernel.sum(), mode="valid")
    return _peak(smooth) + 0.5, float(smooth.max() / max(smooth.mean(), 1e-12))  # bins are centred at +0.5


_GABOR_STEP = 5
_GABOR_BANK = None


def _across_gabor(patch: np.ndarray) -> tuple[float, float]:
    """Filter bank: one stripe detector per orientation, the strongest response wins."""
    global _GABOR_BANK
    if _GABOR_BANK is None:
        _GABOR_BANK = [
            [cv2.getGaborKernel((13, 13), 2.5, math.radians(t), 5.0, 0.6, psi, ktype=cv2.CV_32F) for psi in (0, math.pi / 2)]
            for t in range(0, 180, _GABOR_STEP)
        ]
    energy = np.array(
        [sum(float((cv2.filter2D(patch, cv2.CV_32F, k) ** 2).mean()) for k in pair) for pair in _GABOR_BANK]
    )
    return _peak(energy) * _GABOR_STEP, float(energy.max() / max(energy.mean(), 1e-12))


_STREAK_METHODS = {"tensor": _across_tensor, "fft": _across_fft, "gabor": _across_gabor}


def streak_angle(
    img: np.ndarray, H_table_to_px: np.ndarray, pose: Pose2D, method: str = "tensor", patch_px: int = 192
) -> StreakAngle:
    """Streak direction inside the sheet located by `pose`. Methods: tensor, fft, gabor.

    Subtract `pose.dtheta_deg` to get the angle relative to the sheet, which is the
    direction inside the sheet itself.
    """
    across_px, strength = _STREAK_METHODS[method](_texture_patch(img, pose, patch_px))
    along = math.radians(across_px + 90.0)  # in pixel axes: u right, v down
    centre = pose.corners_px.mean(0)
    a, b = apply_h(np.linalg.inv(H_table_to_px), np.array([centre, centre + 50 * np.array([math.cos(along), math.sin(along)])]))
    return StreakAngle(wrap_rect_deg(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))), strength)
