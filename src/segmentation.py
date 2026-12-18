"""NumPy-first edge detection and binary thresholding for dark crack pixels."""
import math

import cv2
import numpy as np

from src.enhancement import convolve2d, gaussian_kernel


def otsu_level(img):
    """Return the Otsu threshold selected from a uint8 image histogram."""
    arr = np.asarray(img)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError("expected a 2D uint8 grayscale image")
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    levels = np.arange(256, dtype=np.float64)
    weight0 = hist.cumsum()
    sum0 = (hist * levels).cumsum()
    denom = weight0 * (total - weight0)
    valid = denom > 0
    mean0 = np.divide(sum0, weight0, out=np.zeros_like(sum0), where=weight0 > 0)
    weight1 = total - weight0
    sum1 = (hist * levels).sum() - sum0
    mean1 = np.divide(sum1, weight1, out=np.zeros_like(sum1), where=weight1 > 0)
    between = np.zeros(256, dtype=np.float64)
    between[valid] = weight0[valid] * weight1[valid] * (
        mean0[valid] - mean1[valid]
    ) ** 2
    return int(np.argmax(between))


def global_threshold(img, level=127, dark_foreground=True):
    """Threshold to a uint8 0/1 mask; dark pixels are foreground by default."""
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError("expected a 2D grayscale image")
    return (arr < level if dark_foreground else arr > level).astype(np.uint8)


def otsu_threshold(img, dark_foreground=True):
    """Apply NumPy Otsu thresholding and return ``(mask, level)``."""
    level = otsu_level(img)
    return global_threshold(img, level, dark_foreground), level


def adaptive_threshold(img, size=15, offset=4.0, method="mean"):
    """Threshold against local mean or Gaussian-weighted mean in NumPy."""
    arr = np.asarray(img)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError("expected a 2D uint8 grayscale image")
    if size < 3 or size % 2 == 0:
        raise ValueError("adaptive threshold size must be odd and at least 3")
    if method == "mean":
        kernel = np.full((size, size), 1.0 / (size * size), dtype=np.float64)
    elif method == "gaussian":
        kernel = gaussian_kernel(size, sigma=max(1.0, size / 6.0))
    else:
        raise ValueError("method must be 'mean' or 'gaussian'")
    # adaptiveThreshold uses replicated borders and rounds its local mean to
    # uint8 before applying the binary-inverse comparison.
    if size >= 7:
        # OpenCV accelerates the same replicated-border convolution for large windows.
        local_mean = cv2.filter2D(arr.astype(np.float64), cv2.CV_64F, kernel,
                                  borderType=cv2.BORDER_REPLICATE)
    else:
        local_mean = convolve2d(arr, kernel, border="edge")
    local = np.rint(local_mean).astype(np.int16)
    threshold_offset = math.ceil(float(offset))
    return (arr.astype(np.int16) <= local - threshold_offset).astype(np.uint8)


_GRADIENT_KERNELS = {
    "sobel": (np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
              np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])),
    "prewitt": (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]),
                np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])),
    "roberts": (np.array([[1, 0], [0, -1]]),
                np.array([[0, 1], [-1, 0]])),
}


def gradient(img, method="sobel", border="reflect"):
    """Return float64 gradient magnitude and orientation in radians."""
    if method not in _GRADIENT_KERNELS:
        raise ValueError("method must be 'roberts', 'prewitt' or 'sobel'")
    kx, ky = _GRADIENT_KERNELS[method]
    gx = convolve2d(img, kx, border)
    gy = convolve2d(img, ky, border)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def gradient_edges(img, threshold, method="sobel"):
    """Threshold the selected gradient magnitude into a binary edge mask."""
    mag, _ = gradient(img, method)
    return (mag >= float(threshold)).astype(np.uint8)


def laplacian_response(img, border="reflect"):
    """Return the signed four-neighbour Laplacian response."""
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return convolve2d(img, kernel, border)


def log_edges(img, size=5, sigma=1.0, threshold=8.0):
    """Detect zero crossings after Gaussian smoothing and Laplacian response."""
    if size < 3 or size % 2 == 0 or sigma <= 0:
        raise ValueError("size must be odd and >= 3, sigma must be positive")
    smooth = convolve2d(img, gaussian_kernel(size, sigma), border="reflect")
    response = laplacian_response(np.clip(np.rint(smooth), 0, 255).astype(np.uint8))
    pos = response > float(threshold)
    neg = response < -float(threshold)
    # A compact 3x3 neighborhood identifies local sign changes.
    edge = np.zeros(response.shape, dtype=bool)
    h, w = response.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            y0, y1 = max(0, -dy), min(h, h - dy)
            x0, x1 = max(0, -dx), min(w, w - dx)
            edge[y0:y1, x0:x1] |= (
                pos[y0:y1, x0:x1] & neg[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            )
            edge[y0:y1, x0:x1] |= (
                neg[y0:y1, x0:x1] & pos[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            )
    return edge.astype(np.uint8)


def directional_line_response(img, length=9, orientations=4):
    """Return maximum dark-line response for horizontal/diagonal directions."""
    arr = np.asarray(img)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError("expected a 2D uint8 grayscale image")
    if length < 3 or length % 2 == 0 or orientations not in (2, 4):
        raise ValueError("length must be odd and >= 3; orientations must be 2 or 4")
    kernels = [np.ones((1, length)), np.ones((length, 1))]
    if orientations == 4:
        diag = np.zeros((length, length), dtype=np.float64)
        np.fill_diagonal(diag, 1.0)
        kernels.extend((diag, np.fliplr(diag)))
    responses = []
    for kernel in kernels:
        kernel = kernel / kernel.sum()
        local = convolve2d(arr, kernel, border="reflect")
        # Dark structures are emphasized relative to a broad local background.
        responses.append(np.maximum(0.0, 128.0 - local))
    return np.maximum.reduce(responses)


def point_mask(img, threshold=40.0):
    """Mark isolated bright/dark points from the absolute Laplacian response."""
    return (np.abs(laplacian_response(img)) >= float(threshold)).astype(np.uint8)


def line_mask(img, threshold=20.0, length=9, orientations=4):
    """Threshold the directional dark-line response into a binary mask."""
    response = directional_line_response(img, length, orientations)
    return (response >= float(threshold)).astype(np.uint8)


def hough_link_edges(edge_mask, threshold=10, min_length=10, max_gap=3):
    """Link binary edge pixels into probabilistic Hough segments.

    Returns ``(linked_mask, segments)`` where segments contains integer
    ``(x1, y1, x2, y2)`` tuples. This optional detector is intended for long,
    approximately straight cracks; it is not used by the default pipelines.
    """
    edges = np.asarray(edge_mask)
    if edges.ndim != 2:
        raise ValueError("edge_mask must be two-dimensional")
    binary = np.where(edges > 0, 255, 0).astype(np.uint8)
    lines = cv2.HoughLinesP(binary, 1, np.pi / 180.0, int(threshold),
                            minLineLength=int(min_length),
                            maxLineGap=int(max_gap))
    linked = np.zeros(binary.shape, dtype=np.uint8)
    segments = []
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = map(int, line)
            cv2.line(linked, (x1, y1), (x2, y2), 1, 1)
            segments.append((x1, y1, x2, y2))
    return linked, segments
