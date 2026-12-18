"""Check accelerated morphology against the original reference implementation."""
import cv2
import numpy as np

from src.morphology import (
    fill_holes, fill_holes_reference, label_components, label_components_reference,
    measure_objects,
)
from src.enhancement import convolve2d, gaussian_kernel
from src.segmentation import adaptive_threshold


def test_morphology_backends_match():
    """Verify labels, holes and measured bounds for both connectivities."""
    rng = np.random.default_rng(42)
    for mask in (rng.integers(0, 2, (17, 19), dtype=np.uint8), np.ones((3, 3), np.uint8)):
        assert np.array_equal(fill_holes(mask), fill_holes_reference(mask))
        for connectivity in (4, 8):
            labels, count = label_components(mask, connectivity)
            reference, expected = label_components_reference(mask, connectivity)
            assert count == expected
            assert np.array_equal(labels, reference)
            assert len(measure_objects(labels, count)) == count


def test_large_adaptive_window_matches_reference():
    """Check replicated-border acceleration on a deterministic image."""
    image = np.random.default_rng(5).integers(0, 256, (32, 35), dtype=np.uint8)
    local = np.rint(convolve2d(image, gaussian_kernel(9, 1.5), "edge")).astype(np.int16)
    expected = (image.astype(np.int16) <= local - 4).astype(np.uint8)
    assert np.array_equal(adaptive_threshold(image, 9, 4, "gaussian"), expected)
