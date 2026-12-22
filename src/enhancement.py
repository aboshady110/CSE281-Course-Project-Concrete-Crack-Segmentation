"""NumPy-first point operations, histogram processing and spatial filters."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _check_gray(img):
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError("expected a 2D grayscale image")
    if arr.dtype != np.uint8:
        raise ValueError("expected a uint8 image in the range 0-255")
    return arr


def _uint8(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def negative(img):
    """Return the photographic negative of an 8-bit grayscale image."""
    return 255 - _check_gray(img)


def log_transform(img, gain=255.0 / np.log1p(255.0)):
    """Expand dark intensities with ``gain * log(1 + image)``."""
    if gain <= 0:
        raise ValueError("gain must be positive")
    return _uint8(gain * np.log1p(_check_gray(img).astype(np.float64)))


def gamma_transform(img, gamma=1.0):
    """Apply a power-law transform; gamma above one darkens low intensities."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    x = _check_gray(img).astype(np.float64) / 255.0
    return _uint8(255.0 * np.power(x, gamma))


def contrast_stretch(img, low=None, high=None):
    """Linearly stretch the selected input intensity interval to 0-255."""
    arr = _check_gray(img)
    lo = float(arr.min()) if low is None else float(low)
    hi = float(arr.max()) if high is None else float(high)
    if not 0 <= lo < hi <= 255:
        raise ValueError("require 0 <= low < high <= 255")
    out = (arr.astype(np.float64) - lo) * (255.0 / (hi - lo))
    return _uint8(out)


def equalize_histogram(img):
    """Equalize a uint8 grayscale histogram using a NumPy cumulative LUT."""
    arr = _check_gray(img)
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.int64)
    cdf = hist.cumsum()
    nonzero = np.flatnonzero(hist)
    if nonzero.size <= 1:
        return arr.copy()
    cdf_min = int(cdf[nonzero[0]])
    denom = arr.size - cdf_min
    lut = np.rint((cdf - cdf_min).clip(0) * 255.0 / denom)
    return lut[arr].astype(np.uint8)


def _pad(img, kernel_shape, border):
    kh, kw = kernel_shape
    top, left = kh // 2, kw // 2
    pads = ((top, kh - 1 - top), (left, kw - 1 - left))
    if border == "edge":
        return np.pad(img, pads, mode="edge")
    if border == "reflect":
        return np.pad(img, pads, mode="reflect")
    if border == "constant":
        return np.pad(img, pads, mode="constant", constant_values=0)
    raise ValueError("border must be 'edge', 'reflect' or 'constant'")


def convolve2d(img, kernel, border="reflect"):
    """Convolve a grayscale image with an arbitrary 2D kernel in NumPy."""
    arr = _check_gray(img).astype(np.float64)
    weights = np.asarray(kernel, dtype=np.float64)
    if weights.ndim != 2 or not weights.size:
        raise ValueError("kernel must be a non-empty 2D array")
    windows = sliding_window_view(_pad(arr, weights.shape, border), weights.shape)
    # Reverse the kernel: this is convolution, not correlation.
    return np.einsum("ijxy,xy->ij", windows, weights[::-1, ::-1], optimize=True)


def _window_values(img, size, border):
    if size < 1 or size % 2 == 0:
        raise ValueError("kernel size must be a positive odd number")
    arr = _check_gray(img)
    padded = _pad(arr, (size, size), border)
    return sliding_window_view(padded, (size, size))


def mean_filter(img, size=3, border="reflect"):
    """Apply a box mean filter using a NumPy window view."""
    return _uint8(_window_values(img, size, border).mean(axis=(-1, -2)))


def gaussian_kernel(size=3, sigma=1.0):
    """Create a normalized, odd-sized 2D Gaussian kernel."""
    if size < 1 or size % 2 == 0 or sigma <= 0:
        raise ValueError("size must be positive odd and sigma must be positive")
    axis = np.arange(size, dtype=np.float64) - size // 2
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def gaussian_filter(img, size=3, sigma=1.0, border="reflect"):
    """Apply a normalized Gaussian filter using NumPy convolution."""
    return _uint8(convolve2d(img, gaussian_kernel(size, sigma), border))


def median_filter(img, size=3, border="edge"):
    """Apply an odd-sized median filter using NumPy sliding windows."""
    return np.median(_window_values(img, size, border), axis=(-1, -2)).astype(
        np.uint8
    )


def laplacian_sharpen(img, amount=0.5, border="reflect"):
    """Sharpen using the four-neighbour Laplacian response."""
    if amount < 0:
        raise ValueError("amount must be non-negative")
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return _uint8(_check_gray(img).astype(np.float64) - amount *
                  convolve2d(img, kernel, border))


def gradient_sharpen(img, amount=0.25, border="reflect"):
    """Sharpen by adding a Sobel gradient magnitude to the input."""
    if amount < 0:
        raise ValueError("amount must be non-negative")
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    ky = kx.T
    gx, gy = convolve2d(img, kx, border), convolve2d(img, ky, border)
    return _uint8(_check_gray(img).astype(np.float64) + amount *
                  np.hypot(gx, gy))


def percentiles_uint8(img, percentiles):
    """Linear percentiles from a 256-bin histogram, matching NumPy's default."""
    arr = _check_gray(img)
    if not arr.size:
        raise ValueError("image must be nonempty")
    q = np.asarray(percentiles, dtype=np.float64)
    if np.any((q < 0) | (q > 100)):
        raise ValueError("percentiles must be between 0 and 100")
    cumulative = np.bincount(arr.ravel(), minlength=256).cumsum()
    ranks = (arr.size - 1) * (q / 100.0)
    low = np.floor(ranks).astype(np.int64)
    high = np.ceil(ranks).astype(np.int64)
    a = np.searchsorted(cumulative, low, side="right").astype(np.float64)
    b = np.searchsorted(cumulative, high, side="right").astype(np.float64)
    fraction = ranks - low
    return np.where(fraction >= 0.5, b - (b - a) * (1 - fraction),
                    a + (b - a) * fraction)


def contrast_stretch_lut(img, low, high):
    """Apply the same 8-bit stretch through a 256-entry lookup table."""
    arr = _check_gray(img)
    if not 0 <= low < high <= 255:
        raise ValueError("require 0 <= low < high <= 255")
    levels = np.arange(256, dtype=np.float64)
    table = _uint8((levels - low) * (255.0 / (high - low)))
    return table[arr]


def gamma_transform_lut(img, gamma):
    """Apply the same power-law mapping through a uint8 lookup table."""
    arr = _check_gray(img)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    levels = np.arange(256, dtype=np.float64) / 255.0
    table = _uint8(255.0 * np.power(levels, gamma))
    return table[arr]
