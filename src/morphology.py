"""Binary morphology: erosion, dilation, opening, closing, hole filling, labelling.

Masks are uint8 arrays of 0/1 (1 = foreground). Border handling: erosion treats pixels
outside the image as 1 (so the border does not erode objects) and dilation treats them
as 0. This is identical to OpenCV's default border for erode and dilate.
"""
from collections import deque

import cv2
import numpy as np
from scipy import ndimage


def make_se(shape="rect", size=3):
    """Structuring element of odd ``size``: "rect", "ellipse" or "cross" (uint8 0/1)."""
    if size % 2 == 0 or size < 1:
        raise ValueError("size must be a positive odd number")
    kinds = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE,
             "cross": cv2.MORPH_CROSS}
    if shape not in kinds:
        raise ValueError(f"unknown structuring element shape: {shape}")
    return cv2.getStructuringElement(kinds[shape], (size, size))


def _offsets(se):
    """(dy, dx) offsets of the 1-entries of ``se`` relative to its centre."""
    cy, cx = se.shape[0] // 2, se.shape[1] // 2
    ys, xs = np.nonzero(se)
    return [(int(y) - cy, int(x) - cx) for y, x in zip(ys, xs)]


def _shifted(padded, dy, dx, pad, shape):
    """View of the padded image so that out[y, x] reads img[y + dy, x + dx]."""
    h, w = shape
    return padded[pad + dy:pad + dy + h, pad + dx:pad + dx + w]


def erode(mask, se):
    """Erosion: a pixel stays 1 only if every pixel under the SE is 1 (written in NumPy)."""
    pad = max(se.shape) // 2
    padded = np.pad(mask.astype(bool), pad, mode="constant", constant_values=True)
    out = np.ones(mask.shape, dtype=bool)
    for dy, dx in _offsets(se):
        out &= _shifted(padded, dy, dx, pad, mask.shape)
    return out.astype(np.uint8)


def dilate(mask, se):
    """Dilation: a pixel becomes 1 if any pixel under the SE is 1 (written in NumPy)."""
    pad = max(se.shape) // 2
    padded = np.pad(mask.astype(bool), pad, mode="constant", constant_values=False)
    out = np.zeros(mask.shape, dtype=bool)
    for dy, dx in _offsets(se):
        out |= _shifted(padded, dy, dx, pad, mask.shape)
    return out.astype(np.uint8)


def opening(mask, se):
    """Erosion then dilation: removes small objects and thin spurs."""
    return dilate(erode(mask, se), se)


def closing(mask, se):
    """Dilation then erosion: joins small gaps and fills small holes."""
    return erode(dilate(mask, se), se)


def fill_holes_reference(mask):
    """Fill holes: background pixels not connected (4-neighbours) to the image border.

    Uses a border-seeded breadth-first search over background pixels.
    """
    bg = mask == 0
    reached = np.zeros(mask.shape, dtype=bool)
    queue = deque()
    h, w = mask.shape
    for x in range(w):
        for y in (0, h - 1):
            if bg[y, x] and not reached[y, x]:
                reached[y, x] = True
                queue.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if bg[y, x] and not reached[y, x]:
                reached[y, x] = True
                queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if (0 <= ny < h and 0 <= nx < w and bg[ny, nx]
                    and not reached[ny, nx]):
                reached[ny, nx] = True
                queue.append((ny, nx))
    return (~reached).astype(np.uint8)


def label_components_reference(mask, connectivity=8):
    """Connected-component labelling by breadth-first search.

    Returns (labels, count): labels is int32 with 0 = background, 1..count = objects.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    count = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if labels[y0, x0]:
            continue
        count += 1
        labels[y0, x0] = count
        queue = deque([(int(y0), int(x0))])
        while queue:
            y, x = queue.popleft()
            for dy, dx in steps:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = count
                    queue.append((ny, nx))
    return labels, count


def fill_holes(mask):
    """Fill 4-connected background holes using the equivalent SciPy implementation."""
    return ndimage.binary_fill_holes(mask).astype(np.uint8)


def label_components(mask, connectivity=8):
    """Label objects efficiently; the breadth-first reference is kept for comparison."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    structure = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    labels, count = ndimage.label(mask, structure=structure)
    return labels.astype(np.int32), int(count)


def measure_objects(labels, count):
    """Area and bounding box (x, y, width, height) of every labelled object."""
    objects = []
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    for i, bounds in enumerate(ndimage.find_objects(labels, max_label=count), start=1):
        if bounds is None:
            continue
        ys, xs = bounds
        objects.append({"label": i, "area": int(areas[i]),
                        "bbox": (xs.start, ys.start, xs.stop - xs.start, ys.stop - ys.start)})
    return objects


def remove_small_objects(mask, min_area, connectivity=8):
    """Keep only connected objects with at least ``min_area`` pixels."""
    labels, count = label_components(mask, connectivity)
    if min_area <= 1:
        return (labels > 0).astype(np.uint8)
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    keep_labels = np.flatnonzero(areas >= min_area)
    keep_labels = keep_labels[keep_labels != 0]
    return np.isin(labels, keep_labels).astype(np.uint8)
