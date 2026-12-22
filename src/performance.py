"""Measure complete reference and optimized pipelines on the same image.

The reference uses NumPy local thresholding and the Python hole-fill BFS.
The existing optimized path uses OpenCV for large windows and SciPy for filling.
Pipeline A compares NumPy percentiles with the uint8 histogram implementation.
"""
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.enhancement import gamma_transform, gaussian_filter, gaussian_kernel
from src.frequency import apply_filter, butterworth_lowpass
from src.metrics import crack_area_ratio
from src.morphology import (closing, fill_holes_reference, label_components,
                            make_se, measure_objects, remove_small_objects)
from src.pipeline import run_pipeline


def adaptive_reference(image, size, offset, method):
    """Compute the same replicated-border local mean in bounded NumPy chunks."""
    kernel = (np.full((size, size), 1.0 / size**2) if method == "mean"
              else gaussian_kernel(size, max(1.0, size / 6.0)))
    padded = np.pad(image.astype(np.float64), size // 2, mode="edge")
    windows = sliding_window_view(padded, (size, size))
    local = np.empty(image.shape, dtype=np.int16)
    for y in range(0, image.shape[0], 8):
        local[y:y+8] = np.rint(np.einsum(
            "ijxy,xy->ij", windows[y:y+8], kernel, optimize=False)).astype(np.int16)
    return (image.astype(np.int16) <= local - int(np.ceil(offset))).astype(np.uint8)


def reference_pipeline(image, name, parameters):
    """Run equivalent stages with the reference implementations."""
    if name == "A":
        return run_pipeline(image, "A", {**parameters, "percentile_backend": "numpy"})
    cfg = {"gamma": 1.15, "smooth_size": 3, "smooth_sigma": 0.8,
           "threshold_size": 15, "threshold_offset": 4.0,
           "threshold_method": "gaussian", "se_shape": "ellipse",
           "se_size": 3, "min_area": 4, "fill_holes": True, **parameters}
    original = image
    stages = {"input": original}
    if name == "C" and cfg.get("frequency_cutoff") is not None:
        image = apply_filter(image, butterworth_lowpass(
            image.shape, cfg["frequency_cutoff"], cfg.get("frequency_order", 2)))
        stages["frequency_filtered"] = image
    enhanced = gamma_transform(image, cfg["gamma"])
    smooth = gaussian_filter(enhanced, cfg["smooth_size"], cfg["smooth_sigma"])
    mask = adaptive_reference(smooth, cfg["threshold_size"], cfg["threshold_offset"],
                              cfg["threshold_method"])
    stages.update({"gamma": enhanced, "smoothed": smooth})
    if name == "C":
        stages["threshold_mask"] = mask
        mask = closing(mask, make_se(cfg["se_shape"], cfg["se_size"]))
        stages["closed"] = mask
        if cfg["fill_holes"]:
            mask = fill_holes_reference(mask)
        stages["filled"] = mask
        mask = remove_small_objects(mask, cfg["min_area"])
    stages["mask"] = mask
    # Include the same output measurement work as run_pipeline.
    area = crack_area_ratio(mask)
    labels, count = label_components(mask, connectivity=8)
    return {"mask": mask, "stages": stages, "area_ratio": area,
            "component_count": count, "components": measure_objects(labels, count),
            "crack_pixels": int(np.count_nonzero(mask))}


def reference_mask(image, name, parameters):
    return reference_pipeline(image, name, parameters)["mask"]


def benchmark(image, parameters, repeats=3):
    """Return median wall times and exact mask comparisons for A, B and C."""
    rows = []
    for name in ("A", "B", "C"):
        before, after = [], []
        equal = True
        for iteration in range(repeats):
            results = {}
            order = ("reference", "optimized") if iteration % 2 == 0 else ("optimized", "reference")
            for mode in order:
                start = time.perf_counter()
                mask = (reference_mask(image, name, parameters) if mode == "reference"
                        else run_pipeline(image, name, parameters)["mask"])
                elapsed = time.perf_counter() - start
                (before if mode == "reference" else after).append(elapsed)
                results[mode] = mask
            reference, optimized = results["reference"], results["optimized"]
            equal = equal and np.array_equal(reference, optimized)
        slow, fast = float(np.median(before)), float(np.median(after))
        rows.append({"pipeline": name, "reference_seconds": slow,
                     "optimized_seconds": fast, "speedup": slow / fast if fast else None,
                     "identical_masks": bool(equal), "repeats": repeats})
    return rows
