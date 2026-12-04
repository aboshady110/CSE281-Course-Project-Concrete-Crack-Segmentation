"""Milestone 3 NumPy implementations and end-to-end pipeline checks."""
import cv2
import numpy as np

from src.enhancement import (convolve2d, equalize_histogram, gaussian_filter,
                            gamma_transform, mean_filter, median_filter)
from src.metrics import crack_area_ratio
from src.pipeline import pipeline_a, pipeline_b, pipeline_c, run_pipeline
from src.segmentation import (adaptive_threshold, gradient, otsu_level,
                              otsu_threshold)


def test_gamma_and_convolution_hand_worked():
    image = np.array([[0, 64, 128, 255]], dtype=np.uint8)
    assert np.array_equal(gamma_transform(image, 1.0), image)
    patch = np.arange(1, 10, dtype=np.uint8).reshape(3, 3)
    kernel = np.ones((3, 3), dtype=np.float64) / 9
    result = convolve2d(patch, kernel, border="constant")
    assert np.isclose(result[1, 1], 5.0)


def test_equalization_matches_opencv():
    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, size=(64, 57), dtype=np.uint8)
    assert np.array_equal(equalize_histogram(image), cv2.equalizeHist(image))


def test_spatial_filters_match_opencv():
    rng = np.random.default_rng(13)
    image = rng.integers(0, 256, size=(40, 45), dtype=np.uint8)
    assert np.array_equal(mean_filter(image, 3),
                          cv2.blur(image, (3, 3), borderType=cv2.BORDER_REFLECT_101))
    assert np.array_equal(median_filter(image, 3), cv2.medianBlur(image, 3))
    gaussian = gaussian_filter(image, 3, 0.8)
    reference = cv2.GaussianBlur(image, (3, 3), 0.8,
                                 borderType=cv2.BORDER_REFLECT_101)
    assert np.max(np.abs(gaussian.astype(int) - reference.astype(int))) <= 1


def test_otsu_and_gradient_match_opencv():
    rng = np.random.default_rng(14)
    image = rng.integers(0, 256, size=(50, 60), dtype=np.uint8)
    level, _ = cv2.threshold(image, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask, selected = otsu_threshold(image)
    assert selected == otsu_level(image) == int(level)
    assert np.array_equal(mask, (image < level).astype(np.uint8))
    magnitude, _ = gradient(image, "sobel")
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3,
                   borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3,
                   borderType=cv2.BORDER_REFLECT_101)
    reference = np.hypot(gx, gy)
    assert np.allclose(magnitude[1:-1, 1:-1], reference[1:-1, 1:-1])


def test_adaptive_mean_matches_opencv():
    rng = np.random.default_rng(15)
    image = rng.integers(0, 256, size=(32, 37), dtype=np.uint8)
    ours = adaptive_threshold(image, size=7, offset=3, method="mean")
    reference = cv2.adaptiveThreshold(
        image, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 7, 3)
    assert np.array_equal(ours, reference)


def test_all_pipelines_return_binary_masks_and_area():
    image = np.full((40, 50), 180, dtype=np.uint8)
    image[10:30, 24:26] = 35
    for name, fn in (("A", pipeline_a), ("B", pipeline_b), ("C", pipeline_c)):
        result = fn(image)
        assert result["mask"].shape == image.shape
        assert set(np.unique(result["mask"])).issubset({0, 1})
        assert "input" in result["stages"] and "mask" in result["stages"]
        wrapped = run_pipeline(image, name)
        assert np.isclose(wrapped["area_ratio"],
                          crack_area_ratio(wrapped["mask"]))
