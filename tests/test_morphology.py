"""Checks for src/morphology.py and src/evaluate.py."""
import cv2
import numpy as np
from scipy import ndimage

from src.evaluate import evaluate_pairs, summarize, worst_n
from src.morphology import (closing, dilate, erode, fill_holes, label_components,
                            make_se, measure_objects, opening, remove_small_objects)


def _random_mask(seed, shape=(40, 50), p=0.4):
    """Reproducible random binary mask."""
    return (np.random.default_rng(seed).random(shape) < p).astype(np.uint8)


def test_dilation_hand_worked_single_pixel():
    img = np.zeros((5, 5), dtype=np.uint8)
    img[2, 2] = 1
    out = dilate(img, make_se("rect", 3))
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[1:4, 1:4] = 1  # one pixel grows into a 3x3 block
    assert np.array_equal(out, expected)


def test_erosion_hand_worked_block():
    img = np.zeros((5, 5), dtype=np.uint8)
    img[1:4, 1:4] = 1
    out = erode(img, make_se("rect", 3))
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[2, 2] = 1  # a 3x3 block shrinks to its centre pixel
    assert np.array_equal(out, expected)


def test_erode_dilate_match_opencv_all_shapes_and_sizes():
    for seed, shape in enumerate(("rect", "ellipse", "cross")):
        img = _random_mask(seed)
        for size in (3, 5, 7):
            se = make_se(shape, size)
            assert np.array_equal(erode(img, se), cv2.erode(img, se))
            assert np.array_equal(dilate(img, se), cv2.dilate(img, se))


def test_opening_closing_match_opencv():
    img = _random_mask(7)
    se = make_se("ellipse", 5)
    assert np.array_equal(opening(img, se), cv2.morphologyEx(img, cv2.MORPH_OPEN, se))
    assert np.array_equal(closing(img, se), cv2.morphologyEx(img, cv2.MORPH_CLOSE, se))


def test_fill_holes_hand_worked_and_scipy():
    ring = np.zeros((5, 5), dtype=np.uint8)
    ring[1:4, 1:4] = 1
    ring[2, 2] = 0  # a one-pixel hole inside a square
    assert fill_holes(ring)[2, 2] == 1
    img = _random_mask(3, p=0.55)
    assert np.array_equal(fill_holes(img), ndimage.binary_fill_holes(img).astype(np.uint8))


def test_labelling_hand_worked_and_opencv():
    img = np.array([[1, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=np.uint8)
    labels, count = label_components(img, 8)
    assert count == 3
    objs = measure_objects(labels, count)
    assert sorted(o["area"] for o in objs) == [1, 2, 2]
    big = _random_mask(5, p=0.3)
    labels, count = label_components(big, 8)
    cv_count, _ = cv2.connectedComponents(big, connectivity=8)
    assert count == cv_count - 1
    assert np.array_equal(labels > 0, big.astype(bool))


def test_remove_small_objects():
    img = np.zeros((6, 6), dtype=np.uint8)
    img[0, 0] = 1  # 1-pixel object
    img[3:5, 3:5] = 1  # 4-pixel object
    out = remove_small_objects(img, min_area=2)
    assert out[0, 0] == 0 and out[3:5, 3:5].all()


def test_summarize_and_worst_n():
    res = [("a", 0.9), ("b", 0.1), ("c", 0.5)]
    s = summarize(res)
    assert s["best"] == ("a", 0.9) and s["worst"] == ("b", 0.1)
    assert np.isclose(s["mean"], 0.5)
    assert worst_n(res, 2) == [("b", 0.1), ("c", 0.5)]


def test_evaluate_pairs_with_temporary_images(tmp_path):
    img = np.full((20, 20), 200, dtype=np.uint8)
    img[5:15, 5:15] = 50  # dark square on a light background
    mask = (img < 127).astype(np.uint8) * 255
    cv2.imwrite(str(tmp_path / "x.png"), img)
    cv2.imwrite(str(tmp_path / "x_mask.png"), mask)
    res = evaluate_pairs(lambda g: (g < 127).astype(np.uint8),
                         [(str(tmp_path / "x.png"), str(tmp_path / "x_mask.png"))])
    assert res == [("x", 1.0)]
