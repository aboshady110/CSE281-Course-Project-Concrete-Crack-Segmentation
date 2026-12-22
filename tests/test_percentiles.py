"""Check histogram percentiles against NumPy's linear interpolation."""
import numpy as np
import pytest

from src.enhancement import (contrast_stretch, contrast_stretch_lut, gamma_transform,
                             gamma_transform_lut, percentiles_uint8)
from src.pipeline import pipeline_a


@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (64, 91), (512, 512)])
def test_histogram_percentiles_match_numpy(shape):
    image = np.random.default_rng(42).integers(0, 256, size=shape, dtype=np.uint8)
    q = [0, 2, 17.5, 50, 98, 100]
    np.testing.assert_allclose(percentiles_uint8(image, q), np.percentile(image, q),
                               rtol=0, atol=1e-12)
    a = pipeline_a(image, {"percentile_backend": "histogram"})["mask"]
    b = pipeline_a(image, {"percentile_backend": "numpy"})["mask"]
    np.testing.assert_array_equal(a, b)


def test_histogram_percentiles_reject_invalid_values():
    with pytest.raises(ValueError):
        percentiles_uint8(np.zeros((2, 2), np.uint8), [101])
    with pytest.raises(ValueError):
        percentiles_uint8(np.zeros((0, 2), np.uint8), [50])


@pytest.mark.parametrize("gamma", [0.5, 1.0, 1.15, 2.2])
def test_point_lookup_tables_match_float_operations(gamma):
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    np.testing.assert_array_equal(gamma_transform_lut(image, gamma), gamma_transform(image, gamma))
    np.testing.assert_array_equal(contrast_stretch_lut(image, 23.4, 219.8),
                                  contrast_stretch(image, 23.4, 219.8))
