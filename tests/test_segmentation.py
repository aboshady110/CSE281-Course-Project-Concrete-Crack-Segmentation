"""Hand-worked and reference checks for src/segmentation.py.

Border rule under test: reflect = mirror with the edge pixel repeated, i.e.
NumPy ``mode="symmetric"`` and OpenCV ``cv2.BORDER_REFLECT``.
"""
import math
from pathlib import Path

import cv2
import numpy as np

from src.data import load_image
from src.segmentation import (
    _gray,
    _laplacian_response,
    _log_response,
    _prewitt_gradients,
    _roberts_magnitude,
    _sobel_gradients,
    _sobel_magnitude,
    adaptive_threshold_segment,
    global_threshold_segment,
    log_segment,
    laplacian_segment,
    otsu_threshold_segment,
    prewitt_segment,
    roberts_segment,
    sobel_segment,
)

# Same dark spot, off centre, so first derivatives do not cancel out.
HAND = np.array([[10, 10, 10],
                 [10, 0, 10],
                 [0, 10, 10]], dtype=np.uint8)


def test_sobel_by_hand_3x3():
    # At the centre the 3x3 window is the whole HAND image.
    # gx = -(10 + 2*10 + 0) + (10 + 2*10 + 10) = 10
    # gy = -(10 + 2*10 + 10) + (0 + 2*10 + 10) = -10
    gx, gy = _sobel_gradients(_gray(HAND))
    assert gx[1, 1] == 10.0
    assert gy[1, 1] == -10.0
    assert _sobel_magnitude(_gray(HAND))[1, 1] == math.sqrt(200.0)
    assert sobel_segment(HAND, thresh=10.0)[1, 1] == 1


def test_sobel_magnitude_matches_opencv():
    # Both sides use the reflect border (cv2.BORDER_REFLECT).
    img = np.random.default_rng(7).integers(0, 256, (11, 13), dtype=np.uint8)
    sx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3,
                   borderType=cv2.BORDER_REFLECT)
    sy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3,
                   borderType=cv2.BORDER_REFLECT)
    expected = cv2.magnitude(sx, sy)
    assert np.array_equal(_sobel_magnitude(_gray(img)), expected)


def test_roberts_by_hand_3x3():
    # Roberts uses the top-left 2x2 square; at (1,1) that square is
    # [[0, 10], [10, 10]], so gx = 0 - 10 and gy = 10 - 10.
    spot = np.full((3, 3), 10, dtype=np.uint8)
    spot[1, 1] = 0
    mag = _roberts_magnitude(_gray(spot))
    assert mag[1, 1] == 10.0
    assert roberts_segment(spot, thresh=5.0)[1, 1] == 1


def test_prewitt_by_hand_3x3():
    # Prewitt column sums at the centre: left 10+10+0, right 10+10+10.
    # gx = 30 - 20 = 10; top row 30, bottom row 20, so gy = -10.
    gx, gy = _prewitt_gradients(_gray(HAND))
    assert gx[1, 1] == 10.0
    assert gy[1, 1] == -10.0
    assert prewitt_segment(HAND, thresh=10.0)[1, 1] == 1


def test_laplacian_by_hand_and_opencv():
    # Dark centre 0 with four neighbours of 10: 4*10 - 4*0 = 40.
    spot = np.full((3, 3), 10, dtype=np.uint8)
    spot[1, 1] = 0
    assert _laplacian_response(_gray(spot))[1, 1] == 40.0
    assert laplacian_segment(spot, thresh=20.0)[1, 1] == 1
    img = np.random.default_rng(3).integers(0, 256, (9, 7), dtype=np.uint8)
    ref = cv2.Laplacian(img, cv2.CV_64F, ksize=1,
                        borderType=cv2.BORDER_REFLECT)
    assert np.array_equal(_laplacian_response(_gray(img)), ref)


def test_log_by_hand_3x3():
    # sigma=0.5, truncate=2 gives a 3-tap Gaussian with q=exp(-2) at
    # offset 1 and centre weight 1/D, D=1+2q. The dark centre lowers the
    # four neighbours by 10*q/D**2 and itself by 10/D**2, so LoG =
    # 4*10*(1-q)/D**2 at the centre.
    q = math.exp(-2.0)
    d = 1.0 + 2.0 * q
    expected = 40.0 * (1.0 - q) / (d * d)
    spot = np.full((3, 3), 10, dtype=np.uint8)
    spot[1, 1] = 0
    response = _log_response(_gray(spot), sigma=0.5, truncate=2.0)
    assert np.isclose(response[1, 1], expected, rtol=1e-12, atol=1e-12)
    assert log_segment(spot, thresh=10.0, sigma=0.5,
                       truncate=2.0)[1, 1] == 1
    flat = np.full((5, 5), 100, dtype=np.uint8)
    assert np.array_equal(_log_response(_gray(flat)), np.zeros((5, 5)))


def test_global_and_otsu_by_hand():
    img = np.array([[10, 20], [30, 40]], dtype=np.uint8)
    assert np.array_equal(global_threshold_segment(img, thresh=25),
                          np.array([[1, 1], [0, 0]], dtype=np.uint8))
    # Two equal groups at 10 and 200: Otsu picks the first plateau value.
    bimodal = np.array([[10, 10], [200, 200]], dtype=np.uint8)
    assert np.array_equal(otsu_threshold_segment(bimodal),
                          np.array([[1, 1], [0, 0]], dtype=np.uint8))
    assert np.array_equal(otsu_threshold_segment(np.full((3, 3), 7)),
                          np.zeros((3, 3), dtype=np.uint8))


def test_adaptive_threshold_by_hand_5x5():
    # A 3x3 window at the dark 50 holds eight 100s: mean = 850/9 -> 94.
    # With c=2 the threshold is 92, so only that centre pixel is crack.
    img = np.full((5, 5), 100, dtype=np.uint8)
    img[2, 2] = 50
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[2, 2] = 1
    assert np.array_equal(adaptive_threshold_segment(img, 3, 2.0), expected)


def test_adaptive_threshold_matches_opencv():
    # Reflect the image ourselves, then let OpenCV work on the interior.
    # Its own border is replicate, but the interior sees only real data.
    img = np.random.default_rng(11).integers(0, 256, (13, 17),
                                             dtype=np.uint8)
    block, c = 15, 2.0
    radius = block // 2
    padded = np.pad(img, ((radius, radius), (radius, radius)),
                    mode="symmetric")
    ref = cv2.adaptiveThreshold(padded, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, block, c)
    ref = ref[radius:radius + img.shape[0],
              radius:radius + img.shape[1]] // 255
    assert np.array_equal(adaptive_threshold_segment(img, block, c), ref)


def test_sample_image_through_data_loader():
    sample = Path(__file__).resolve().parents[1] / "data" / "samples"
    img = load_image(sample / "402_image.jpg", size=(64, 64))
    masks = (
        roberts_segment(img),
        prewitt_segment(img),
        sobel_segment(img),
        laplacian_segment(img),
        log_segment(img),
        global_threshold_segment(img),
        otsu_threshold_segment(img),
        adaptive_threshold_segment(img),
    )
    for mask in masks:
        assert mask.shape == img.shape
        assert mask.dtype == np.uint8
        assert set(np.unique(mask).tolist()) <= {0, 1}
