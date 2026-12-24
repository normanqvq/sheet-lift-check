"""合成的“料片角”画面本身对不对：同一个种子画出同一张图。"""

import numpy as np

from corner_world import Scene, render


def test_flat_scene_matches_measured_grey_levels():
    img = render(Scene())
    assert img.shape == (2048, 2448) and img.dtype == np.uint8
    assert 150 <= np.median(img[900:1000, 1300:1400]) <= 170  # 膜
    assert np.median(img[700:800, 1000:1100]) <= 10
    assert np.median(img[1200:1300, 1020:1100]) >= 250  # 左边缘外侧的白色背景


def test_dark_band_is_inside_the_sheet_outline():
    img = render(Scene(band_left=80, band_top=60))
    assert np.median(img[900:1000, 1160:1210]) <= 10  # 左边露出的料层
    assert np.median(img[900:1000, 1300:1400]) >= 150  # 再往里是膜


def test_same_seed_same_picture():
    assert np.array_equal(render(Scene(seed=3)), render(Scene(seed=3)))
