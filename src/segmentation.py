"""Classical crack segmentation: edge detectors and thresholding.

Cracks are dark thin lines on a lighter concrete surface. Every public
function returns a binary uint8 mask of 0/1, where 1 means crack.

Border rule: every filter mirrors the picture at the border with the edge
pixel repeated. In NumPy this is ``np.pad(mode="symmetric")``; the same
rule is ``cv2.BORDER_REFLECT`` in OpenCV. The tests state this rule.
"""
import numpy as np

from src.baselines import otsu_threshold_numpy

_LAPLACIAN = np.array([[0.0, 1.0, 0.0],
                       [1.0, -4.0, 1.0],
                       [0.0, 1.0, 0.0]])
_PREWITT_X = np.array([[-1.0, 0.0, 1.0],
                       [-1.0, 0.0, 1.0],
                       [-1.0, 0.0, 1.0]])
_SOBEL_X = np.array([[-1.0, 0.0, 1.0],
                     [-2.0, 0.0, 2.0],
                     [-1.0, 0.0, 1.0]])


def _gray(gray):
    """Return a 2-D float64 array for a grayscale input image."""
    a = np.asarray(gray)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {a.shape}")
    return a.astype(np.float64, copy=False)


def _correlate(image, kernel):
    """Slide a small kernel over an image using the reflect border rule."""
    k = np.asarray(kernel, dtype=np.float64)
    kh, kw = k.shape
    rh, rw = kh // 2, kw // 2
    padded = np.pad(image, ((rh, rh), (rw, rw)), mode="symmetric")
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            if k[i, j] != 0.0:
                out += k[i, j] * padded[i:i + h, j:j + w]
    return out


def _mask_above(response, thresh):
    """Make a crack mask where a detector response is stronger than thresh."""
    return (response > float(thresh)).astype(np.uint8)


def _mask_below(values, thresh):
    """Make a crack mask where gray values are dark enough (<= thresh)."""
    return (values <= float(thresh)).astype(np.uint8)


def _roberts_magnitude(image):
    """Compute the Roberts cross gradient magnitude in pure NumPy."""
    p = np.pad(image, ((0, 1), (0, 1)), mode="symmetric")
    gx = p[:-1, :-1] - p[1:, 1:]
    gy = p[:-1, 1:] - p[1:, :-1]
    return np.sqrt(gx * gx + gy * gy)


def _prewitt_gradients(image):
    """Compute Prewitt x and y derivatives by correlation with 3x3 masks."""
    return _correlate(image, _PREWITT_X), _correlate(image, _PREWITT_X.T)


def _prewitt_magnitude(image):
    """Compute the Prewitt gradient magnitude in pure NumPy."""
    gx, gy = _prewitt_gradients(image)
    return np.sqrt(gx * gx + gy * gy)


def _sobel_gradients(image):
    """Compute Sobel x and y derivatives by correlation with 3x3 masks."""
    return _correlate(image, _SOBEL_X), _correlate(image, _SOBEL_X.T)


def _sobel_magnitude(image):
    """Compute the Sobel gradient magnitude in pure NumPy.

    Magnitude is sqrt(gx**2 + gy**2). OpenCV can check this value when we
    use the same reflect border rule on both sides.
    """
    gx, gy = _sobel_gradients(image)
    return np.sqrt(gx * gx + gy * gy)


def _laplacian_response(image):
    """Compute the 4-neighbour Laplacian (neighbours minus 4 times centre)."""
    return _correlate(image, _LAPLACIAN)


def _log_response(image, sigma=1.0, truncate=3.0):
    """Compute Laplacian of Gaussian: blur first, then find dark centres."""
    radius = max(1, int(round(truncate * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    g = np.exp(-(x * x) / (2.0 * sigma * sigma))
    g /= g.sum()
    return _laplacian_response(_correlate(image, np.outer(g, g)))


def roberts_segment(gray, thresh=30.0):
    """Mark strong Roberts cross edges as cracks.

    Roberts uses four pixels in a 2x2 square. It is the cheapest edge test
    and finds sudden dark-to-light steps, including the sides of a crack.
    """
    return _mask_above(_roberts_magnitude(_gray(gray)), thresh)


def prewitt_segment(gray, thresh=30.0):
    """Mark strong Prewitt gradient magnitude as cracks.

    Prewitt smooths across the three rows/columns while measuring a step,
    so it is a little calmer than Roberts on grainy concrete.
    """
    return _mask_above(_prewitt_magnitude(_gray(gray)), thresh)


def sobel_segment(gray, thresh=30.0):
    """Mark strong Sobel gradient magnitude as cracks.

    Sobel is Prewitt with double weight on the middle row/column. It gives
    two thin edge lines for one dark crack, one on each side of the crack.
    """
    return _mask_above(_sobel_magnitude(_gray(gray)), thresh)


def laplacian_segment(gray, thresh=20.0):
    """Mark bright Laplacian responses as cracks.

    For a dark line on a light surface the centre is darker than its four
    neighbours, so the response is positive there. Flat areas give zero.
    """
    return _mask_above(_laplacian_response(_gray(gray)), thresh)


def log_segment(gray, thresh=10.0, sigma=1.0, truncate=3.0):
    """Mark dark blob/line centres using Laplacian of Gaussian (LoG).

    The Gaussian blur first suppresses tiny concrete texture; the Laplacian
    then highlights places that stay darker than their surroundings.
    """
    response = _log_response(_gray(gray), sigma=sigma, truncate=truncate)
    return _mask_above(response, thresh)


def global_threshold_segment(gray, thresh=127):
    """Mark all pixels darker than one fixed global threshold as cracks."""
    return _mask_below(_gray(gray), thresh)


def otsu_threshold_segment(gray):
    """Pick one global threshold with Otsu and mark the dark class.

    Otsu chooses the cut that best separates the image into two grey-level
    groups. A perfectly flat image has no crack and returns an empty mask.
    """
    image = _gray(gray)
    if image.min() == image.max():
        return np.zeros(image.shape, dtype=np.uint8)
    t = otsu_threshold_numpy(image.astype(np.uint8))
    return _mask_below(image, t)


def adaptive_threshold_segment(gray, block_size=15, c=2.0):
    """Mark pixels darker than their local neighbourhood average.

    The average is taken over a square of ``block_size`` pixels with the
    reflect border rule. ``c`` is subtracted to ignore small texture.
    The average is rounded and ``c`` is floored, exactly like OpenCV's
    8-bit ADAPTIVE_THRESH_MEAN_C with THRESH_BINARY_INV.
    """
    image = _gray(gray)
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer >= 3")
    radius = block_size // 2
    padded = np.pad(image, ((radius, radius), (radius, radius)),
                    mode="symmetric")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant")
    integral = integral.cumsum(axis=0).cumsum(axis=1)
    h, w = image.shape
    top = np.arange(h)[:, None]
    bottom = top + block_size
    left = np.arange(w)[None, :]
    right = left + block_size
    window_sum = (integral[bottom, right] - integral[top, right]
                  - integral[bottom, left] + integral[top, left])
    local_mean = np.rint(window_sum / (block_size * block_size))
    return (image <= local_mean - np.floor(float(c))).astype(np.uint8)
