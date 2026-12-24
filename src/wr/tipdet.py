"""Find the lifted film corner in a top view and describe it.

    crop a region of interest around the peel corner (known from the sheet pose)
    -> 4 keypoints: tip, the two ends of the fold line, the sheet corner
    -> tip position, peel direction alpha, visible length L, confidence c, deformation

The keypoints come from a classical detector without training (`classical_keypoints`).
Everything after the keypoints is plain geometry, so a learned keypoint model can be
compared like for like; the data set builder and the calibration of scores are here too.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from wr import synth
from wr.frames import apply_h, wrap_deg

ROI = 320  # px; 80 mm at 0.25 mm/px, enough for the largest lift plus placement jitter
KEYPOINTS = ("tip", "fold_a", "fold_b", "corner")
DATASET = "tipdet-data-1"


# --- region of interest -----------------------------------------------------------


def roi_origin(center_px, shape: tuple[int, int], size: int = ROI) -> tuple[int, int]:
    """Top-left pixel of a size x size window centred on `center_px`, kept inside the image."""
    h, w = shape[:2]
    x0 = int(round(float(center_px[0]) - size / 2))
    y0 = int(round(float(center_px[1]) - size / 2))
    return min(max(x0, 0), w - size), min(max(y0, 0), h - size)


def crop_roi(img: np.ndarray, center_px, size: int = ROI) -> tuple[np.ndarray, tuple[int, int]]:
    x0, y0 = roi_origin(center_px, img.shape, size)
    return img[y0 : y0 + size, x0 : x0 + size], (x0, y0)


# --- geometry shared by every detector --------------------------------------------


@dataclass
class TipResult:
    found: bool
    conf: float = 0.0  # 0..1; calibrated when the detector has a calibration table
    tip_px: tuple[float, float] | None = None  # full-image pixels
    tip_mm: tuple[float, float] | None = None  # table frame
    alpha_deg: float | None = None  # peel direction, table frame
    length_mm: float | None = None  # fold line to tip
    keypoints_px: np.ndarray | None = None  # (4, 2) full-image pixels, order KEYPOINTS
    deformation: dict = field(default_factory=dict)
    model: str = ""

    def output(self) -> dict:
        x, y = self.tip_mm if self.found else (None, None)
        return {"tip_x_mm": x, "tip_y_mm": y, "alpha_deg": self.alpha_deg, "length_mm": self.length_mm, "conf": self.conf}


def lift_geometry(kpts_mm: np.ndarray) -> dict:
    """alpha, L and deformation from the four keypoints in table mm.

    alpha is perpendicular to the fold line, pointing away from the sheet corner: the
    two fold ends and the corner are sharp features, so this is steadier than the
    direction from the corner to the tip. L is how far the tip lies beyond the fold.

    Height: a rigid flap hinged on the fold would reach `reach` (corner-to-fold
    distance) when folded flat. Seen from above it only reaches L, so it stands at
    acos(L / reach) and its tip is sqrt(reach^2 - L^2) above the sheet. This is an
    estimate from one 2D view and holds only while the flap stays straight.
    """
    tip, a, b, c = np.asarray(kpts_mm, dtype=np.float64)
    ab = b - a
    if not np.isfinite(kpts_mm).all() or np.linalg.norm(ab) < 1e-6:
        raise ValueError("fold ends coincide or a keypoint is not finite: no fold line")
    n = np.array([-ab[1], ab[0]]) / np.linalg.norm(ab)
    if np.dot(n, c - a) > 0:
        n = -n  # unit normal of the fold, pointing away from the corner
    reach = float(np.dot(a - c, n))
    length = float(np.dot(tip - a, n))

    def tri(p, q, r) -> float:
        return float(0.5 * abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])))

    return {
        "alpha_deg": wrap_deg(math.degrees(math.atan2(n[1], n[0]))),
        "length_mm": length,
        "deformation": {
            "fold_mm": float(np.linalg.norm(ab)),
            "exposed_area_mm2": tri(c, a, b),
            "flap_area_mm2": tri(a, b, tip),
            "height_mm": math.sqrt(max(reach**2 - length**2, 0.0)),
        },
    }


def result_from_keypoints(kpts_px: np.ndarray, H_table_to_px: np.ndarray, conf: float, model: str) -> TipResult:
    kpts_px = np.asarray(kpts_px, dtype=np.float64)
    kpts_mm = apply_h(np.linalg.inv(H_table_to_px), kpts_px)
    try:
        g = lift_geometry(kpts_mm)
    except ValueError:
        return TipResult(False, model=model)  # keypoints that describe no lift are a miss, not an answer
    return TipResult(
        True, float(conf), tuple(kpts_px[0]), tuple(kpts_mm[0]), g["alpha_deg"], g["length_mm"], kpts_px, g["deformation"], model
    )


# --- training data ----------------------------------------------------------------


def roi_sample(split: str, index: int, cfg: synth.SynthConfig = synth.SynthConfig(), jitter_mm: float = 4.0) -> tuple[np.ndarray, dict]:
    scene = synth.scene_for(split, index, cfg)
    cam = cfg.camera
    rng = np.random.default_rng([synth.SPLITS[split], index, 1])
    corner_mm = synth.sheet_corners_mm(scene)[scene.lift_corner]
    center_px = cam.table_to_px(corner_mm + rng.uniform(-jitter_mm, jitter_mm, 2))
    crop, (x0, y0) = crop_roi(synth.render(scene, 2, cfg), center_px)

    truth = {
        "index": index,
        "origin": [x0, y0],
        "present": scene.lift_present,
        "scene": {k: getattr(scene, k) for k in ("film_level", "bg_level", "sheet_level", "flap_gain", "gain", "noise_sigma", "blur_sigma_px", "lift_raise", "streak_contrast")},
    }
    g = synth.lift_geometry_mm(scene)
    if g is not None:
        kpts_mm = np.array([g["tip"], g["fold"][0], g["fold"][1], g["corner"]])
        truth["kpts_px"] = (cam.table_to_px(kpts_mm) - [x0, y0]).round(3).tolist()  # in crop pixels
        truth["tip_mm"] = np.round(g["tip"], 4).tolist()
        truth["alpha_deg"] = round(g["alpha_deg"], 4)
        truth["length_mm"] = round(g["length_mm"], 4)
        truth["deformation"] = lift_geometry(kpts_mm)["deformation"]
    return crop, truth


def yolo_label(truth: dict, size: int = ROI, margin_px: float = 6.0) -> str:
    """Ultralytics pose label: class, box (centre, size) and keypoints, all divided by the image size."""
    if not truth["present"]:
        return ""  # an empty label file marks a background image
    k = np.asarray(truth["kpts_px"])
    lo = np.clip(k.min(0) - margin_px, 0, size)
    hi = np.clip(k.max(0) + margin_px, 0, size)
    values = [*((lo + hi) / 2 / size), *((hi - lo) / size), *(k / size).ravel()]
    return "0 " + " ".join(f"{v:.6f}" for v in values) + "\n"


def _digests(root: Path, split: str, n: int) -> dict:
    """Hashes of everything a split consists of: images, labels and the ground-truth file."""
    images, labels = hashlib.sha256(), hashlib.sha256()
    for i in range(n):
        images.update((root / "images" / split / f"{i:06d}.png").read_bytes())
        labels.update((root / "labels" / split / f"{i:06d}.txt").read_bytes())
    extra = len(list((root / "images" / split).glob("*.png"))) - n
    if extra:
        raise RuntimeError(f"{root}/images/{split} holds {extra} more images than the manifest lists")
    return {
        "n": n,
        "images_sha256": images.hexdigest(),
        "labels_sha256": labels.hexdigest(),
        "truth_sha256": hashlib.sha256((root / f"truth_{split}.jsonl").read_bytes()).hexdigest(),
    }


def verify_split(root: Path, split: str) -> dict:
    """Raise unless the split on disk is exactly what its manifest entry describes. Returns the entry."""
    manifest = json.loads((root / "manifest.json").read_text())
    entry = manifest["splits"][split]
    try:
        now = _digests(root, split, entry["n"])
    except FileNotFoundError as e:
        raise RuntimeError(f"{split} split in {root} no longer matches its manifest: {e}") from None
    if now != entry:
        changed = [k for k in entry if now.get(k) != entry[k]]
        raise RuntimeError(f"{split} split in {root} no longer matches its manifest ({', '.join(changed)} differ)")
    return entry


def build_dataset(root: Path, sizes: dict[str, int], cfg: synth.SynthConfig = synth.SynthConfig()) -> Path:
    """Write crops, labels and ground truth in the layout Ultralytics expects. Returns the yaml path.

    One directory holds one dataset version: the generator, the dataset format and the
    sampling config are recorded in the manifest and must match on every later call.
    The test split is written once and then frozen: a later call does not touch it and
    checks that its images, labels and ground truth still hash to the recorded values.
    Other splits are rewritten from scratch each time.
    """
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    identity = {"dataset": DATASET, "generator": synth.GENERATOR, "config": json.loads(json.dumps(dataclasses.asdict(cfg)))}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for key, value in identity.items():
            if manifest.get(key) != value:
                raise RuntimeError(f"{root} was built with a different {key}; use a new directory for the new version")
    elif (root / "images").exists():
        raise RuntimeError(f"{root} has images but no manifest.json; refusing to overwrite it")
    else:
        manifest = {**identity, "splits": {}}
    for split, n in sizes.items():
        if split == "test" and split in manifest["splits"]:
            verify_split(root, split)
            continue
        for sub in ("images", "labels"):
            shutil.rmtree(root / sub / split, ignore_errors=True)  # a smaller rebuild must not leave old files behind
            (root / sub / split).mkdir(parents=True)
        with (root / f"truth_{split}.jsonl").open("w") as truth_file:
            for i in range(n):
                crop, truth = roi_sample(split, i, cfg)
                ok, png = cv2.imencode(".png", crop)
                if not ok:
                    raise OSError("PNG encoding failed")
                (root / "images" / split / f"{i:06d}.png").write_bytes(png.tobytes())
                (root / "labels" / split / f"{i:06d}.txt").write_text(yolo_label(truth))
                truth_file.write(json.dumps(truth) + "\n")
        manifest["splits"][split] = _digests(root, split, n)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    yaml = root / "data.yaml"
    yaml.write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"kpt_shape: [{len(KEYPOINTS)}, 2]\nflip_idx: [0, 1, 2, 3]\nnames:\n  0: lift\n"
    )
    return yaml


def load_truth(root: Path, split: str) -> list[dict]:
    return [json.loads(line) for line in (root / f"truth_{split}.jsonl").read_text().splitlines()]


# --- classical baseline -----------------------------------------------------------

CLASSICAL = "tip-classical-1"


def classical_keypoints(roi: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Keypoints in crop pixels and a raw score, without any training. None if no lift is seen.

    1. The uncovered material is the darkest large blob: threshold halfway between the
       darkest pixels and the table's typical brightness, drop small dots, keep the
       biggest blob.
    2. Fit a triangle around it. Its longest side is the fold line, the opposite
       vertex is the sheet corner.
    3. The tip lies straight across the fold from the corner, at an unknown distance.
       Try each distance: the flap would then have its two free edges from the fold
       ends to that tip. Keep the distance whose two edges show the steadiest step in
       brightness across them.
    The score is how far the best distance stands out from the others.
    """
    smooth = cv2.GaussianBlur(roi, (0, 0), 1.5).astype(np.float32)
    _, bright = cv2.threshold(cv2.GaussianBlur(roi, (0, 0), 1.5), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dim = smooth[bright == 0]  # table and uncovered material; the film is the bright class
    if dim.size < 0.02 * roi.size:
        return None
    darkest, table = float(np.percentile(dim, 0.5)), float(np.median(dim))
    if table - darkest < max(12.0, 0.25 * table):
        return None  # nothing clearly darker than the table
    mask = (smooth < (darkest + table) / 2).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    blob = max(contours, key=cv2.contourArea)
    if cv2.contourArea(blob) < 300:
        return None
    _, tri = cv2.minEnclosingTriangle(blob)
    tri = tri.reshape(3, 2).astype(np.float64)
    sides = [np.linalg.norm(tri[(i + 1) % 3] - tri[(i + 2) % 3]) for i in range(3)]  # side opposite vertex i
    i = int(np.argmax(sides))
    c, p, q = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
    # Name the fold ends like the labels do: fold_a is the one displaced sideways from the corner.
    a, b = (p, q) if abs((p - c)[0]) >= abs((q - c)[0]) else (q, p)

    ab = b - a
    foot = a + ab * (np.dot(c - a, ab) / np.dot(ab, ab))
    inward = foot - c
    reach = np.linalg.norm(inward)
    if reach < 4:
        return None
    # Slope of the image, smoothed so that a fold end that is a few pixels off still finds the edge.
    soft = cv2.GaussianBlur(smooth, (0, 0), 2.0)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    unit = inward / reach
    fractions = np.linspace(0.3, 1.15, 52)
    t = np.linspace(0.0, 1.0, 32)[:, None]
    scores = []
    for f in fractions:
        tip = foot + f * inward
        score = 0.0
        for end in (a, b):
            pts = end + t * (tip - end)
            pts = pts[(pts - foot) @ unit > 5.0]  # ignore the part next to the fold: the crease is there for every candidate
            if len(pts) < 4:
                continue
            along = (tip - end) / np.linalg.norm(tip - end)
            across = np.array([-along[1], along[0]], np.float32)
            xs, ys = pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32)
            sx = cv2.remap(gx, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
            sy = cv2.remap(gy, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
            # Signed slope across the edge, averaged along it: a real edge keeps one sign
            # over its whole length, texture and noise change sign and cancel.
            score += abs(float((sx * across[0] + sy * across[1]).mean()))
        scores.append(score)
    scores = np.array(scores)
    j = int(np.argmax(scores))
    spread = float(np.median(np.abs(scores - np.median(scores)))) + 1e-6
    tip = foot + fractions[j] * inward
    return np.array([tip, a, b, c]), float((scores[j] - np.median(scores)) / spread)


def classical_detect(roi: np.ndarray, origin: tuple[int, int], H_table_to_px: np.ndarray, calibration=None) -> TipResult:
    found = classical_keypoints(roi)
    if found is None:
        return TipResult(False, model=CLASSICAL)
    kpts, score = found
    conf = float(calibration(score)) if calibration else float(1 - math.exp(-max(score, 0) / 10))
    return result_from_keypoints(kpts + np.asarray(origin), H_table_to_px, conf, CLASSICAL)


# --- confidence -------------------------------------------------------------------


@dataclass
class Calibration:
    """Maps a detector's raw score to the measured chance that its answer is right.

    Fitted by isotonic regression: sort the validation samples by raw score, then merge
    neighbours until the fraction of correct answers never goes down as the score goes
    up. The result is a staircase; a raw score is looked up on it.
    """

    raw: list[float]
    p_correct: list[float]

    def __call__(self, score: float) -> float:
        return float(np.interp(score, self.raw, self.p_correct))

    @classmethod
    def fit(cls, scores, correct) -> "Calibration":
        scores, correct = np.asarray(scores, float), np.asarray(correct, float)
        if len(scores) == 0:
            raise ValueError("cannot calibrate on zero samples")
        merged: list[list[float]] = []  # each block: score, sum of correct, count
        # Samples with the same score share one block from the start, so the result
        # does not depend on the order they arrive in.
        for value in np.unique(scores):
            same = correct[scores == value]
            merged.append([float(value) * len(same), float(same.sum()), float(len(same))])
            while len(merged) > 1 and merged[-2][1] / merged[-2][2] >= merged[-1][1] / merged[-1][2]:
                s, c, n = merged.pop()
                merged[-1][0] += s
                merged[-1][1] += c
                merged[-1][2] += n
        return cls([b[0] / b[2] for b in merged], [b[1] / b[2] for b in merged])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"raw": self.raw, "p_correct": self.p_correct}) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        d = json.loads(Path(path).read_text())
        return cls(d["raw"], d["p_correct"])


def pick_threshold(conf, correct, target_precision: float, min_accepted: int = 30) -> float | None:
    """Lowest threshold c_m such that answers with conf >= c_m are right at least `target_precision` of the time.

    A threshold must accept at least `min_accepted` samples: a precision measured on a
    handful of answers says nothing. Returns None when no threshold qualifies. Pick it
    on samples the calibration was not fitted on, or the top of the range looks better
    than it is.
    """
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return None
    order = np.argsort(-conf)
    conf, correct = conf[order], correct[order]
    accepted = np.arange(1, len(conf) + 1)
    precision = np.cumsum(correct) / accepted
    last_of_value = np.r_[conf[1:] != conf[:-1], True]  # a threshold accepts every sample that shares its value
    ok = np.flatnonzero((precision >= target_precision) & last_of_value & (accepted >= min_accepted))
    return float(conf[ok[-1]]) if len(ok) else None


# --- learned detector -------------------------------------------------------------


