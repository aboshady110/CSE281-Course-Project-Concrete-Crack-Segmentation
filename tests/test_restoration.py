"""Checks for src/restoration.py: hand-worked examples and OpenCV comparison."""
import cv2
import numpy as np

from src.restoration import (alpha_trimmed_mean_filter, arithmetic_mean_filter,
                             max_filter, median_filter, midpoint_filter, min_filter)

PATCH = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint8)


def _centre(fn, **kw):
    """Apply a 3x3 filter to PATCH and return the centre pixel."""
    return int(fn(PATCH, k=3, **kw)[1, 1])


def test_hand_worked_3x3_centre_values():
    # values 1..9: median 5, mean 45/9 = 5, max 9, min 1, midpoint (9+1)/2 = 5
    assert _centre(median_filter) == 5
    assert _centre(arithmetic_mean_filter) == 5
    assert _centre(max_filter) == 9
    assert _centre(min_filter) == 1
    assert _centre(midpoint_filter) == 5
    # alpha-trimmed d=2 drops 1 and 9: (2+3+4+5+6+7+8)/7 = 5
    assert _centre(alpha_trimmed_mean_filter, d=2) == 5


def test_median_removes_single_salt_pixel():
    img = np.full((5, 5), 50, dtype=np.uint8)
    img[2, 2] = 255
    assert median_filter(img, 3)[2, 2] == 50


def test_median_matches_opencv_exactly():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (40, 50), dtype=np.uint8)
    for k in (3, 5):
        mine = median_filter(img, k, border="edge")
        assert np.array_equal(mine, cv2.medianBlur(img, k))


def test_alpha_trimmed_extremes():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (20, 20), dtype=np.uint8)
    assert np.array_equal(alpha_trimmed_mean_filter(img, 3, d=0),
                          arithmetic_mean_filter(img, 3))
    assert np.array_equal(alpha_trimmed_mean_filter(img, 3, d=8),
                          median_filter(img, 3))


def test_output_dtype_and_shape():
    img = np.zeros((7, 9), dtype=np.uint8)
    for fn in (median_filter, arithmetic_mean_filter, max_filter, min_filter):
        out = fn(img, 3)
        assert out.dtype == np.uint8 and out.shape == img.shape
