# -*- coding: utf-8 -*-
"""直带分数（peelcheck.band_score）的测试：合成的小图，有直带、有弯的折痕、什么都没有。"""

import numpy as np
import pytest

from wr import peelcheck as bc

H, W = 430, 260


def texture(rng, level=90.0):
    """带横向条纹的膜面，加相机噪声。"""
    rows = rng.normal(0, 18, (H, 1))
    img = level + rows + rng.normal(0, 1.8, (H, W))
    return img


def with_band(img, angle=60.0, width=30, wave=0.0, dark=0.35):
    """画一条深色带。wave>0 时带的中心线左右摆动（弯的折痕）。"""
    yy, xx = np.mgrid[0:H, 0:W]
    t = np.radians(angle)
    along = xx * np.cos(t) + yy * np.sin(t)
    across = -xx * np.sin(t) + yy * np.cos(t) - (-0.5 * W * np.sin(t) + 0.5 * H * np.cos(t))
    across = across + wave * np.sin(along / 18.0)
    out = img.copy()
    out[np.abs(across) < width / 2] *= dark
    return out


def u8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def test_straight_band_scores_far_above_plain_texture():
    rng = np.random.default_rng(0)
    plain = bc.band_score(u8(texture(rng)))[0]
    band = bc.band_score(u8(with_band(texture(rng))))[0]
    assert band > 5 * max(plain, 0.5)


def test_band_angle_and_width_are_recovered():
    rng = np.random.default_rng(1)
    _, ang, _, wd = bc.band_score(u8(with_band(texture(rng), angle=55.0, width=24)))
    assert abs(ang - 55.0) <= 2
    assert abs(wd - 24) <= 6


def test_wavy_fold_scores_well_below_straight_band():
    rng = np.random.default_rng(2)
    straight = bc.band_score(u8(with_band(texture(rng))))[0]
    wavy = bc.band_score(u8(with_band(texture(rng), wave=14.0)))[0]
    assert wavy < 0.6 * straight


@pytest.mark.parametrize("gain", [0.5, 1.5])
def test_score_does_not_follow_overall_brightness(gain):
    rng = np.random.default_rng(3)
    img = with_band(texture(rng))
    a = bc.band_score(u8(img))[0]
    b = bc.band_score(u8(img * gain))[0]
    assert b == pytest.approx(a, rel=0.25)


def test_burnt_out_area_gives_no_band():
    img = np.full((H, W), 255, np.uint8)
    assert bc.band_score(img)[0] == 0.0


def test_colour_picture_is_refused():
    with pytest.raises(bc.PeelCheckError):
        bc.band_score(np.zeros((H, W, 3), np.uint8))


def test_bright_band_needs_kind_bright():
    rng = np.random.default_rng(4)
    img = u8(with_band(texture(rng, level=60.0), dark=2.5))
    assert bc.band_score(img, bc.Band(kind="bright"))[0] > 5 * max(bc.band_score(img)[0], 0.5)


def test_band_covering_part_of_the_line_scores_proportionally_less():
    """带只占那条线的一部分时分数按比例变低，但不会变成 0（这是已知的局限，见 band_score 的说明）。"""
    rng = np.random.default_rng(5)
    img = texture(rng)
    full = with_band(img)
    half = img.copy()
    half[:120] = full[:120]
    assert bc.band_score(u8(half))[0] < 0.5 * bc.band_score(u8(full))[0]
