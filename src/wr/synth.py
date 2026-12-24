"""Synthetic top views of a sheet, flat (view 1) or with one film corner folded back (view 2).

A `Scene` holds every random choice for one sheet on a table. `render(scene, shot)` turns it
into a mono image and `make_label(scene, shot)` into the ground truth, so both views of a
scene show the same sheet under the same lighting.

Lift model (view 2): the film corner C is folded back along a line A-B that cuts the two edges
meeting at C. The triangle C-A-B shows the darker sheet underneath; the film flap A-B-tip lies
on the other side of the fold. `raise` < 1 means the flap stands up instead of lying flat, so
the camera sees it foreshortened.

    tip    = where the film corner now appears
    alpha  = direction from C to the tip
    length = distance from the fold line to the tip (visible flap length)

All randomness goes through one `numpy.random.Generator`, so a (split, index) pair always
produces the same sample.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from wr.frames import Camera, rot2d, wrap_deg, wrap_rect_deg

GENERATOR = "synth-3"
LABEL_SCHEMA = "wr.synth_label/1"
SPLITS = {"train": 0, "val": 1, "test": 2, "preview": 3}

# Corner order of the sheet in its own frame: +x+y, -x+y, -x-y, +x-y.
_CORNER_SIGNS = ((1, 1), (-1, 1), (-1, -1), (1, -1))

Range = tuple[float, float]


@dataclass(frozen=True)
class SynthConfig:
    """Sampling ranges. Narrow a range to (v, v) to pin a factor for a sweep."""

    camera: Camera = Camera()
    specs: tuple[tuple[str, float, float], ...] = (
        ("S", 120.0, 80.0),
        ("M", 160.0, 100.0),
        ("L", 200.0, 140.0),
    )
    max_shift_mm: float = 10.0
    max_rot_deg: float = 8.0

    peel_corner: int | None = 0  # index into the corner order; None = random corner
    p_no_lift: float = 0.1  # the lift step failed, nothing to grasp
    lift_edge_mm: Range = (8.0, 30.0)  # distance from C to A and from C to B
    lift_raise: Range = (0.35, 1.0)

    # Appearance, intensities in [0, 1].
    bg_level: Range = (0.25, 0.50)
    film_level: Range = (0.55, 0.85)
    sheet_level: Range = (0.04, 0.18)
    flap_gain: Range = (0.72, 1.12)  # flap brightness relative to the attached film
    texture: Range = (0.0, 0.04)
    p_holes: float = 0.5

    # Lighting and sensor.
    gain: Range = (0.75, 1.20)
    gradient: Range = (0.0, 0.25)
    vignette: Range = (0.0, 0.25)
    specular: Range = (0.0, 0.20)
    blur_sigma_px: Range = (0.0, 2.0)
    noise_sigma: Range = (0.0, 8.0)  # additive Gaussian, in gray levels (0..255)

    # Streak texture: fine streaks along the streak direction, faint through the film and
    # stronger on the uncovered material. Angles are in the sheet's own frame.
    streak_angles_deg: tuple[float, ...] = (10.0, 70.0, 130.0, -20.0)
    streak_contrast: Range = (0.005, 0.05)


@dataclass(frozen=True)
class Scene:
    spec: str
    width_mm: float
    height_mm: float
    dx_mm: float
    dy_mm: float
    dtheta_deg: float

    lift_present: bool
    lift_corner: int
    lift_a_mm: float
    lift_b_mm: float
    lift_raise: float

    bg_level: float
    film_level: float
    sheet_level: float
    flap_gain: float
    texture: float
    holes: bool
    hole_pitch_mm: float
    hole_radius_mm: float

    gain: float
    grad_strength: float
    grad_dir_deg: float
    vignette: float
    spec_amp: float
    spec_x_mm: float
    spec_y_mm: float
    spec_sigma_mm: float
    blur_sigma_px: float
    noise_sigma: float
    tex_seed: int
    streak_local_deg: float
    streak_contrast: float


def sample_scene(rng: np.random.Generator, cfg: SynthConfig = SynthConfig()) -> Scene:
    def u(r: Range) -> float:
        return float(rng.uniform(r[0], r[1]))

    spec, w, h = cfg.specs[int(rng.integers(len(cfg.specs)))]
    corner = cfg.peel_corner if cfg.peel_corner is not None else int(rng.integers(4))
    return Scene(
        spec=spec,
        width_mm=w,
        height_mm=h,
        dx_mm=u((-cfg.max_shift_mm, cfg.max_shift_mm)),
        dy_mm=u((-cfg.max_shift_mm, cfg.max_shift_mm)),
        dtheta_deg=u((-cfg.max_rot_deg, cfg.max_rot_deg)),
        lift_present=bool(rng.random() >= cfg.p_no_lift),
        lift_corner=corner,
        lift_a_mm=u(cfg.lift_edge_mm),
        lift_b_mm=u(cfg.lift_edge_mm),
        lift_raise=u(cfg.lift_raise),
        bg_level=u(cfg.bg_level),
        film_level=u(cfg.film_level),
        sheet_level=u(cfg.sheet_level),
        flap_gain=u(cfg.flap_gain),
        texture=u(cfg.texture),
        holes=bool(rng.random() < cfg.p_holes),
        hole_pitch_mm=u((10.0, 20.0)),
        hole_radius_mm=u((0.6, 1.5)),
        gain=u(cfg.gain),
        grad_strength=u(cfg.gradient),
        grad_dir_deg=u((-180.0, 180.0)),
        vignette=u(cfg.vignette),
        spec_amp=u(cfg.specular),
        spec_x_mm=u((-w / 2, w / 2)),
        spec_y_mm=u((-h / 2, h / 2)),
        spec_sigma_mm=u((8.0, 30.0)),
        blur_sigma_px=u(cfg.blur_sigma_px),
        noise_sigma=u(cfg.noise_sigma),
        tex_seed=int(rng.integers(2**31)),
        # New fields are drawn last, so everything above keeps its synth-1 value.
        streak_local_deg=float(cfg.streak_angles_deg[int(rng.integers(len(cfg.streak_angles_deg)))]),
        streak_contrast=u(cfg.streak_contrast),
    )


def scene_for(split: str, index: int, cfg: SynthConfig = SynthConfig()) -> Scene:
    """The scene for sample `index` of a split. Same arguments, same scene, always."""
    return sample_scene(np.random.default_rng([SPLITS[split], index]), cfg)


# --- geometry, all in table mm --------------------------------------------------


def _to_table(scene: Scene, pts_local) -> np.ndarray:
    return np.asarray(pts_local) @ rot2d(scene.dtheta_deg).T + [scene.dx_mm, scene.dy_mm]


def streak_angle_deg(scene: Scene) -> float:
    """Streak direction in the table frame, as an orientation in (-90, 90]."""
    return wrap_rect_deg(scene.streak_local_deg + scene.dtheta_deg)


def sheet_corners_mm(scene: Scene) -> np.ndarray:
    half = np.array([scene.width_mm / 2, scene.height_mm / 2])
    return _to_table(scene, np.array(_CORNER_SIGNS) * half)


def lift_geometry_mm(scene: Scene) -> dict | None:
    """Corner, fold line, tip, direction and length of the lifted flap, or None."""
    if not scene.lift_present:
        return None
    sx, sy = _CORNER_SIGNS[scene.lift_corner]
    c = np.array([sx * scene.width_mm / 2, sy * scene.height_mm / 2])
    a = c - [sx * scene.lift_a_mm, 0.0]
    b = c - [0.0, sy * scene.lift_b_mm]
    ab = b - a
    foot = a + ab * (np.dot(c - a, ab) / np.dot(ab, ab))  # C projected onto the fold
    inward = foot - c  # a flat fold puts the corner at foot + inward
    tip = foot + scene.lift_raise * inward
    alpha_local = np.degrees(np.arctan2(inward[1], inward[0]))
    return {
        "corner": _to_table(scene, c),
        "fold": _to_table(scene, np.array([a, b])),
        "tip": _to_table(scene, tip),
        "alpha_deg": wrap_deg(alpha_local + scene.dtheta_deg),
        "length_mm": float(scene.lift_raise * np.linalg.norm(inward)),
        "exposed": _to_table(scene, np.array([c, a, b])),
        "flap": _to_table(scene, np.array([a, b, tip])),
    }


# --- rendering ------------------------------------------------------------------


def _poly_mask(pts_px: np.ndarray, h: int, w: int) -> np.ndarray:
    """Fraction of each pixel covered by a convex polygon, in [0, 1].

    Each edge contributes a one-pixel-wide ramp centred on the edge, so the mask's
    centroid matches the polygon to about 0.001 px. `cv2.fillPoly(..., LINE_AA)` is
    off by up to 0.4 px, which would put that much error into every label.
    """
    p = np.asarray(pts_px, dtype=np.float64)
    lo = np.maximum(np.floor(p.min(0)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(p.max(0)).astype(int) + 3, [w, h])
    m = np.zeros((h, w), np.float32)
    if (hi <= lo).any():
        return m
    u = np.arange(lo[0], hi[0], dtype=np.float32)[None, :]
    v = np.arange(lo[1], hi[1], dtype=np.float32)[:, None]
    nxt = np.roll(p, -1, axis=0)
    winding = 1.0 if np.sum(p[:, 0] * nxt[:, 1] - nxt[:, 0] * p[:, 1]) > 0 else -1.0
    cover = np.ones((hi[1] - lo[1], hi[0] - lo[0]), np.float32)
    for a, b in zip(p, nxt):
        e = b - a
        n = np.array([e[1], -e[0]]) * winding / np.hypot(*e)  # unit normal pointing out
        d = (u - a[0]) * n[0] + (v - a[1]) * n[1]  # signed distance, positive outside
        cover *= np.clip(0.5 - d / (abs(n[0]) + abs(n[1])), 0, 1)
    m[lo[1] : hi[1], lo[0] : hi[0]] = cover
    return m


def _lowfreq(rng: np.random.Generator, h: int, w: int, cell: int) -> np.ndarray:
    """Smooth noise with features about `cell` px wide."""
    small = rng.standard_normal((h // cell + 2, w // cell + 2)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _streaks(rng: np.random.Generator, h: int, w: int, angle_deg: float) -> np.ndarray:
    """Unit-variance texture of thin streaks running at `angle_deg` (counter-clockwise as displayed)."""
    s = int(np.hypot(h, w)) + 2  # square big enough to cover the image at any rotation
    noise = rng.standard_normal((s, s), dtype=np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=16.0, sigmaY=0.8)  # long along x, thin across
    noise /= noise.std()
    m = cv2.getRotationMatrix2D((s / 2, s / 2), angle_deg, 1.0)
    m[:, 2] += [w / 2 - s / 2, h / 2 - s / 2]
    return cv2.warpAffine(noise, m, (w, h), flags=cv2.INTER_LINEAR)


def render(scene: Scene, shot: int, cfg: SynthConfig = SynthConfig()) -> np.ndarray:
    """Mono uint8 image of shape (height, width)."""
    if shot not in (1, 2):
        raise ValueError(f"shot must be 1 or 2, got {shot}")
    cam = cfg.camera
    h, w = cam.height, cam.width
    tex = np.random.default_rng(scene.tex_seed)  # table and film look, shared by both shots

    img = scene.bg_level + scene.texture * _lowfreq(tex, h, w, 48)
    if scene.holes:
        half_x, half_y = w * cam.mm_per_px / 2, h * cam.mm_per_px / 2
        xs = np.arange(-half_x, half_x, scene.hole_pitch_mm) + scene.hole_pitch_mm / 2
        ys = np.arange(-half_y, half_y, scene.hole_pitch_mm) + scene.hole_pitch_mm / 2
        centres = cam.table_to_px(np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2))
        holes = np.zeros((h, w), np.uint8)
        r16 = int(round(scene.hole_radius_mm / cam.mm_per_px * 16))
        for cx, cy in np.round(centres * 16).astype(int):
            cv2.circle(holes, (int(cx), int(cy)), r16, 255, -1, lineType=cv2.LINE_AA, shift=4)
        img = img * (1.0 - 0.6 * holes.astype(np.float32) / 255.0)

    sheet = _poly_mask(cam.table_to_px(sheet_corners_mm(scene)), h, w)
    film = scene.film_level + scene.texture * _lowfreq(tex, h, w, 24)
    streak_img = _streaks(np.random.default_rng([scene.tex_seed, 7]), h, w, streak_angle_deg(scene))
    film = film + scene.streak_contrast * streak_img
    img = img * (1 - sheet) + film * sheet

    lift = lift_geometry_mm(scene) if shot == 2 else None
    if lift is not None:
        exposed = _poly_mask(cam.table_to_px(lift["exposed"]), h, w)
        flap = _poly_mask(cam.table_to_px(lift["flap"]), h, w)
        core = scene.sheet_level + 0.02 * tex.standard_normal((h, w)).astype(np.float32)
        core = core + min(3 * scene.streak_contrast, 0.4 * scene.sheet_level) * streak_img
        img = img * (1 - exposed) + core * exposed
        # The raised flap throws a soft shadow next to itself.
        off = tex.uniform(-4, 4, 2)
        shifted = cv2.warpAffine(flap, np.float32([[1, 0, off[0]], [0, 1, off[1]]]), (w, h))
        img = img * (1 - tex.uniform(0.2, 0.55) * cv2.GaussianBlur(shifted, (0, 0), 3.0) * (1 - flap))
        img = img * (1 - flap) + film * scene.flap_gain * flap
        # The crease and the two free edges of the flap catch or lose light.
        fold_a, fold_b = cam.table_to_px(lift["fold"])
        tip = cam.table_to_px(lift["tip"])
        crease = tex.uniform(-0.08, 0.08)
        rim = tex.uniform(0.04, 0.14) * tex.choice([-1.0, 1.0])
        for ends, amount in (((fold_a, fold_b), crease), ((fold_a, tip), rim), ((fold_b, tip), rim)):
            line = np.zeros((h, w), np.uint8)
            p, q = np.round(np.asarray(ends) * 16).astype(int)
            cv2.line(line, tuple(map(int, p)), tuple(map(int, q)), 255, 2, cv2.LINE_AA, 4)
            img = img + amount * line.astype(np.float32) / 255.0

    # Lighting: overall gain, a linear falloff across the table, vignetting, one glossy spot.
    xn = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    yn = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    d = np.radians(scene.grad_dir_deg)
    img = img * scene.gain * (1 + scene.grad_strength * (np.cos(d) * xn + np.sin(d) * yn))
    img = img * (1 - scene.vignette * (xn**2 + yn**2) / 2)
    su, sv = cam.table_to_px([scene.spec_x_mm, scene.spec_y_mm])
    sig = scene.spec_sigma_mm / cam.mm_per_px
    uu = np.arange(w, dtype=np.float32)[None, :]
    vv = np.arange(h, dtype=np.float32)[:, None]
    img = img + scene.spec_amp * np.exp(-((uu - su) ** 2 + (vv - sv) ** 2) / (2 * sig**2)) * sheet

    if scene.blur_sigma_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), scene.blur_sigma_px)
    if scene.noise_sigma > 0:
        sensor = np.random.default_rng([scene.tex_seed, shot])  # each exposure has its own noise
        img = img + sensor.standard_normal((h, w)).astype(np.float32) * (scene.noise_sigma / 255.0)
    return np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)


# --- labels ---------------------------------------------------------------------


def _r(x, nd: int = 4):
    """Round floats (and arrays of them) so JSON stays readable and stable."""
    return np.round(np.asarray(x, dtype=np.float64), nd).tolist()


def make_label(scene: Scene, shot: int, cfg: SynthConfig = SynthConfig()) -> dict:
    cam = cfg.camera
    corners_mm = sheet_corners_mm(scene)
    label = {
        "schema": LABEL_SCHEMA,
        "generator": GENERATOR,
        "shot": shot,
        "image_size": [cam.width, cam.height],
        "camera": {"mm_per_px": cam.mm_per_px, "H_table_to_px": _r(cam.H_table_to_px(), 6)},
        "sheet": {"spec": scene.spec, "width_mm": scene.width_mm, "height_mm": scene.height_mm},
        "pose": {
            "dx_mm": _r(scene.dx_mm),
            "dy_mm": _r(scene.dy_mm),
            "dtheta_deg": _r(scene.dtheta_deg),
            "center_px": _r(cam.table_to_px([scene.dx_mm, scene.dy_mm]), 3),
            "corners_px": _r(cam.table_to_px(corners_mm), 3),
        },
        "streak": {
            "streak_local_deg": scene.streak_local_deg,
            "phi_deg": _r(streak_angle_deg(scene)),
            "contrast": _r(scene.streak_contrast),
        },
        "nuisance": {
            k: _r(v) if isinstance(v, float) else v
            for k, v in dataclasses.asdict(scene).items()
            if k in ("gain", "grad_strength", "vignette", "spec_amp", "blur_sigma_px", "noise_sigma", "holes")
        },
    }
    if shot == 2:
        g = lift_geometry_mm(scene)
        if g is None:
            label["lift"] = {"present": False}
        else:
            label["lift"] = {
                "present": True,
                "corner_index": scene.lift_corner,
                "tip_mm": _r(g["tip"]),
                "tip_px": _r(cam.table_to_px(g["tip"]), 3),
                "alpha_deg": _r(g["alpha_deg"]),
                "length_mm": _r(g["length_mm"]),
                "fold_px": _r(cam.table_to_px(g["fold"]), 3),
                "flap_px": _r(cam.table_to_px(g["flap"]), 3),
                "exposed_px": _r(cam.table_to_px(g["exposed"]), 3),
            }
    return label


def save_sample(directory: Path, stem: str, img: np.ndarray, label: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(directory / f"{stem}.png"), img):
        raise OSError(f"could not write {directory / stem}.png")
    out = {**label, "image": f"{stem}.png"}
    (directory / f"{stem}.json").write_text(json.dumps(out, ensure_ascii=False) + "\n")
