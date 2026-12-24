"""The dark-backdrop version of the synthetic corner scenes: what is drawn matches its description,
and the white-backdrop version did not change by a single pixel.
"""

import hashlib

import numpy as np

from corner_world import BLACK, BLUR, FILM, LIT, Scene, render, render_both

DARK = dict(backdrop="dark", corner=(1090.0, 920.0), tilt_left=2.5, tilt_top=-5.0)


def test_white_backdrop_scenes_are_unchanged():
    # 改之前记下的校验值：加深色背景不能动原来的画面。
    for scene, want in (
        (Scene(), "2ffb82f2e71d9c5f"),
        (Scene(band_left=60, band_top=60, layer="streaky", cup=True, seed=3), "1fe2cf40aa2cf92c"),
        (Scene(arm="hose_along", pull_in=120, layer="mixed", triangle=80), "a906b3f07f0d0ef8"),
    ):
        assert hashlib.sha256(render(scene).tobytes()).hexdigest()[:16] == want


def test_dark_backdrop_is_black_outside_the_sheet_and_film_inside():
    img, labels = render_both(Scene(**DARK))
    assert np.median(img[1000:1060, 1000:1060]) <= 8  # 左边缘外侧
    assert np.median(img[700:780, 1400:1550]) <= 8  # 上边缘上方
    assert 100 <= np.median(img[960:1040, 1200:1400]) <= 200  # 膜
    assert labels[1000, 1300] == FILM and labels[740, 1500] == BLACK


def test_dark_backdrop_has_a_grey_pad_above_the_corner_and_a_white_sliver_left_of_it():
    img = render(Scene(**DARK))
    assert 40 <= np.median(img[850:880, 1120:1200]) <= 56
    assert img[930:1000, 1030:1090].max() >= 240  # 白色的细条


def test_arm_below_hides_the_sheet_under_the_corner():
    img, labels = render_both(Scene(arm="below", **DARK))
    assert np.median(img[1150:1250, 1200:1500]) <= 40
    assert labels[1200, 1300] == BLUR
    assert labels[1000, 1300] == FILM  # 角下 170 个像素以内还看得见


def test_dim_layer_is_barely_brighter_than_the_backdrop():
    img, labels = render_both(Scene(band_top=100, band_left=20, layer="dim", **DARK))
    band = img[940:990, 1200:1400]
    assert 5 <= np.median(band) <= 10 and np.percentile(band, 98) <= 40
    assert labels[960, 1300] == LIT


def test_dim_layer_is_unevenly_lit():
    img = render(Scene(band_top=400, band_left=400, band_len=700, layer="dim", **DARK))
    band = img[960:1080, 1150:1500]
    assert 0.25 <= (band >= 8).mean() <= 0.6
    assert 0.1 <= (band >= 12).mean() <= 0.35
    assert 0.05 <= (band >= 20).mean() <= 0.25
