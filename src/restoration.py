"""Spatial restoration filters: mean-type and order-statistic filters.

All filters take a uint8 grayscale image (H, W) and return a uint8 image.
Border handling is chosen by ``border`` and is passed to ``np.pad``:
"edge" (replicate, same as OpenCV medianBlur), "reflect" or "constant" (zero padding).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _windows(img, k, border="edge"):
    """Return all k x k neighbourhoods as an array of shape (H, W, k * k)."""
    if k % 2 == 0 or k < 1:
        raise ValueError("kernel size k must be a positive odd number")
    pad = k // 2
    padded = np.pad(img, pad, mode=border)
    win = sliding_window_view(padded, (k, k))
    return win.reshape(img.shape[0], img.shape[1], k * k)


def _to_uint8(x):
    """Round and clip a float array to the uint8 range 0-255."""
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def median_filter(img, k=3, border="edge"):
    """Median of each k x k neighbourhood (best against salt-and-pepper noise).

    Written in NumPy. For odd k the median is an actual pixel value, so the result
    equals ``cv2.medianBlur(img, k)`` exactly when border="edge".
    """
    return np.median(_windows(img, k, border), axis=-1).astype(np.uint8)


def arithmetic_mean_filter(img, k=3, border="edge"):
    """Arithmetic mean of each k x k neighbourhood (box blur)."""
    return _to_uint8(_windows(img, k, border).mean(axis=-1))


def geometric_mean_filter(img, k=3, border="edge"):
    """Geometric mean: product of k*k pixels to the power 1/(k*k) (via logs).

    Zero pixels are replaced by 1 so the logarithm is defined.
    """
    w = np.maximum(_windows(img, k, border).astype(np.float64), 1.0)
    return _to_uint8(np.exp(np.log(w).mean(axis=-1)))


def max_filter(img, k=3, border="edge"):
    """Maximum of each neighbourhood (removes pepper noise, brightens)."""
    return _windows(img, k, border).max(axis=-1)


def min_filter(img, k=3, border="edge"):
    """Minimum of each neighbourhood (removes salt noise, darkens)."""
    return _windows(img, k, border).min(axis=-1)


def midpoint_filter(img, k=3, border="edge"):
    """Midpoint: (max + min) / 2 of each neighbourhood."""
    w = _windows(img, k, border).astype(np.float64)
    return _to_uint8((w.max(axis=-1) + w.min(axis=-1)) / 2.0)


def alpha_trimmed_mean_filter(img, k=3, d=2, border="edge"):
    """Alpha-trimmed mean: sort the k*k values, drop d/2 lowest and d/2 highest, average.

    d = 0 gives the arithmetic mean; d = k*k - 1 gives the median.
    """
    n = k * k
    if d < 0 or d >= n or d % 2 != 0:
        raise ValueError("d must be an even number with 0 <= d < k*k")
    w = np.sort(_windows(img, k, border), axis=-1).astype(np.float64)
    trimmed = w[..., d // 2:n - d // 2]
    return _to_uint8(trimmed.mean(axis=-1))
