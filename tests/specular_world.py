"""Synthetic pictures of a mirror-like sheet.

What is drawn (shapes only):
  * the surround of the sheet is burnt out (255) because the exposure is set for the dark sheet;
  * the film reflects the lamp as one big burnt-out lobe, which moves when the sheet tilts or flexes;
  * fine horizontal streaks all over the film;
  * a lifted corner is a triangle with a straight fold line: bare sheet (dark) between the corner
    and the fold, and the folded-back film as a band on the other side of the fold, which can be
    darker, brighter or burnt out;
  * a tool far out of focus, which can cover a large part of the picture;
  * camera noise.

Everything is in whole-picture pixels. Picture size 640 x 480, sheet from (X0, Y0) to (X1, Y1),
the corner that gets lifted is the lower left one, (X0, Y1).
"""

import cv2
import numpy as np

from wr import peelcheck as pc

W, H = 640, 480
X0, Y0, X1, Y1 = 260, 20, 520, 440
NOISE = 1.8
# box around the lower-left corner of the sheet; the reference point is that corner
ROI = pc.Roi(x=X0 - 20, y=Y1 - 180, w=200, h=200, corner_x=X0, corner_y=Y1)


class Sheet:
    """One sheet: its streaks stay the same in every picture taken of it."""

    def __init__(self, rng, surround=255.0):
        self.rng = rng
        self.surround = surround  # 255 = white paper, about 30 = matte black
        rows = cv2.GaussianBlur(rng.normal(0, 1, (H, 1)).astype(np.float32), (1, 5), 0)
        self.streak = np.repeat(rows / rows.std(), W, axis=1)
        self.grain = rng.normal(0, 5, (H, W)).astype(np.float32)

    def film(self, lobe=(400, 200), shift=(0, 0)):
        """The flat film-covered sheet. lobe = centre of the lamp reflection, shift = sheet moved by (dx, dy) px."""
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        streak = np.roll(self.streak, shift[1], axis=0)
        img = 60 + 18 * streak + np.roll(self.grain, shift, axis=(1, 0))
        glow = np.exp(-(((xx - lobe[0]) / 75) ** 2 + ((yy - lobe[1]) / 140) ** 2) / 2)
        return img + 420 * glow * (1 + 0.25 * streak)

    def picture(self, lifted=0, flap=150.0, lobe=(400, 200), shift=(0, 0), tool=False, gain=1.0):
        """One camera picture.

        lifted: leg length (px) of the triangle of bare sheet at the lower-left corner, 0 = not lifted.
        flap: grey level of the folded-back film (25 dark, 150 mid, 255 burnt out).
        """
        img = np.full((H, W), self.surround, np.float32)
        x0, x1, y0, y1 = X0 + shift[0], X1 + shift[0], Y0 + shift[1], Y1 + shift[1]
        img[y0:y1, x0:x1] = self.film(lobe, shift)[y0:y1, x0:x1]
        if lifted:
            yy, xx = np.mgrid[0:H, 0:W]
            u, v = xx - x0, y1 - yy  # distance from the corner along the two edges
            on_sheet = (u >= 0) & (v >= 0) & (xx < x1) & (yy >= y0)
            bare = on_sheet & (u + v <= lifted)
            band = on_sheet & (u + v > lifted) & (u + v <= 2 * lifted) & (u <= lifted) & (v <= lifted)
            img[bare] = 32 + 8 * self.streak[bare]
            img[band] = flap + (6 * self.streak[band] if flap < 250 else 0)
        if tool:
            # out-of-focus tool: a bright block and a dark arm, soft edges about 25 px wide
            alpha = np.zeros((H, W), np.float32)
            body = np.zeros((H, W), np.float32)
            cv2.rectangle(alpha, (60, 300), (X0 + 60, H), 1.0, -1)
            cv2.rectangle(body, (60, 300), (X0 + 60, H), 255.0, -1)
            cv2.rectangle(alpha, (X0 + 60, 80), (X0 + 110, 330), 1.0, -1)
            cv2.rectangle(body, (X0 + 60, 80), (X0 + 110, 330), 20.0, -1)
            alpha = cv2.GaussianBlur(alpha, (0, 0), 9)
            body = cv2.GaussianBlur(body, (0, 0), 9) / np.maximum(alpha, 1e-3)
            img = img * (1 - alpha) + body * alpha
        img = img * gain + self.rng.normal(0, NOISE, (H, W))
        return np.clip(img, 0, 255).astype(np.uint8)


def flap_mask(lifted):
    yy, xx = np.mgrid[0:H, 0:W]
    u, v = xx - X0, Y1 - yy
    return (u >= 0) & (v >= 0) & (u + v > lifted) & (u + v <= 2 * lifted) & (u <= lifted) & (v <= lifted)


def pair(rng, kind, surround=255.0):
    """A before/after pair of one sheet. Returns (before, after, lifted?).

    kind: still / press (lamp reflection moves, nothing lifted) / shake (sheet moves 1 px) /
          lift_mid / lift_dark / lift_burnt (flap brightness) / lift_in_glare (corner sits in the lobe).
    """
    s = Sheet(rng, surround)
    lobe = (int(rng.integers(380, 430)), int(rng.integers(150, 250)))
    if kind == "lift_in_glare":
        lobe = (X0 + 70, Y1 - 90)
    before = s.picture(lobe=lobe)
    size = int(rng.integers(70, 110))
    if kind == "still":
        return before, s.picture(lobe=lobe), False
    if kind == "press":
        move = (lobe[0] + int(rng.choice([-1, 1])) * int(rng.integers(8, 16)), lobe[1] + int(rng.integers(-15, 16)))
        return before, s.picture(lobe=move), False
    if kind == "shake":
        return before, s.picture(lobe=lobe, shift=(0, 1)), False
    flap = {"lift_mid": 150.0, "lift_dark": 25.0, "lift_burnt": 255.0, "lift_in_glare": 150.0}[kind]
    return before, s.picture(lifted=size, flap=flap, lobe=lobe), True
