"""Classical crack-segmentation baselines and Pipelines A, B and C."""
from pathlib import Path
import time

import numpy as np

from src.enhancement import (contrast_stretch, gaussian_filter, gamma_transform,
                             percentiles_uint8, contrast_stretch_lut, gamma_transform_lut)
from src.frequency import apply_filter, butterworth_lowpass
from src.metrics import crack_area_ratio
from src.morphology import (closing, fill_holes, label_components, make_se,
                            measure_objects, opening, remove_small_objects)
from src.segmentation import (adaptive_threshold, global_threshold,
                              otsu_threshold)


def baseline_trivial(gray):
    """Milestone 2 baseline: fixed threshold 127 on raw grayscale."""
    return (np.asarray(gray) < 127).astype(np.uint8)


def baseline_simple(gray):
    """Milestone 2 baseline: Otsu dark threshold followed by 3x3 opening."""
    mask, _ = otsu_threshold(np.asarray(gray, dtype=np.uint8))
    return opening(mask, make_se("rect", 3))


def pipeline_a(gray, config=None):
    """Pipeline A: contrast stretch, gamma correction and global Otsu threshold."""
    cfg = {"low_percentile": 2.0, "high_percentile": 98.0, "gamma": 1.15}
    cfg.update(config or {})
    arr = np.asarray(gray, dtype=np.uint8)
    start = time.perf_counter()
    levels = [cfg["low_percentile"], cfg["high_percentile"]]
    backend = cfg.get("percentile_backend", "histogram")
    if backend == "histogram":
        lo, hi = percentiles_uint8(arr, levels)
    elif backend == "numpy":
        lo, hi = np.percentile(arr, levels)
    else:
        raise ValueError("percentile_backend must be histogram or numpy")
    if hi <= lo:
        stretched = arr.copy()
    else:
        stretch = contrast_stretch if backend == "numpy" else contrast_stretch_lut
        stretched = stretch(arr, float(lo), float(hi))
    stretch_seconds = time.perf_counter() - start
    start = time.perf_counter()
    gamma_fn = gamma_transform if backend == "numpy" else gamma_transform_lut
    enhanced = gamma_fn(stretched, float(cfg["gamma"]))
    gamma_seconds = time.perf_counter() - start
    start = time.perf_counter()
    mask, level = otsu_threshold(enhanced)
    threshold_seconds = time.perf_counter() - start
    stages = {"input": arr, "contrast_stretch": stretched,
              "gamma": enhanced, "mask": mask}
    return {"mask": mask, "stages": stages,
            "parameters": {**cfg, "otsu_level": level},
            "stage_seconds": {"contrast_stretch": stretch_seconds,
                              "gamma": gamma_seconds,
                              "threshold": threshold_seconds}}


def pipeline_b(gray, config=None):
    """Pipeline B: enhancement, Gaussian smoothing and adaptive thresholding."""
    cfg = {"gamma": 1.15, "smooth_size": 3, "smooth_sigma": 0.8,
           "threshold_size": 15, "threshold_offset": 4.0,
           "threshold_method": "gaussian"}
    cfg.update(config or {})
    arr = np.asarray(gray, dtype=np.uint8)
    start = time.perf_counter()
    enhanced = gamma_transform(arr, float(cfg["gamma"]))
    gamma_seconds = time.perf_counter() - start
    start = time.perf_counter()
    smoothed = gaussian_filter(enhanced, int(cfg["smooth_size"]),
                               float(cfg["smooth_sigma"]), border="reflect")
    smoothing_seconds = time.perf_counter() - start
    start = time.perf_counter()
    method = cfg["threshold_method"]
    if method == "global":
        mask = global_threshold(smoothed, int(cfg.get("threshold_level", 127)))
    elif method == "otsu":
        mask, level = otsu_threshold(smoothed)
        cfg["otsu_level"] = level
    elif method in ("mean", "gaussian"):
        mask = adaptive_threshold(smoothed, int(cfg["threshold_size"]),
                                  float(cfg["threshold_offset"]), method)
    else:
        raise ValueError("threshold_method must be global, otsu, mean or gaussian")
    threshold_seconds = time.perf_counter() - start
    stages = {"input": arr, "gamma": enhanced, "smoothed": smoothed,
              "mask": mask}
    return {"mask": mask, "stages": stages, "parameters": cfg.copy(),
            "stage_seconds": {"gamma": gamma_seconds,
                              "smoothing": smoothing_seconds,
                              "threshold": threshold_seconds}}


def pipeline_c(gray, config=None):
    """Pipeline C: Pipeline B plus crack linking, hole filling and size filtering."""
    cfg = {"gamma": 1.15, "smooth_size": 3, "smooth_sigma": 0.8,
           "threshold_size": 15, "threshold_offset": 4.0,
           "threshold_method": "gaussian", "se_shape": "ellipse",
           "se_size": 3, "min_area": 4, "fill_holes": True}
    cfg.update(config or {})
    base_params = {key: cfg[key] for key in (
        "gamma", "smooth_size", "smooth_sigma", "threshold_size",
        "threshold_offset", "threshold_method")}
    if "threshold_level" in cfg:
        base_params["threshold_level"] = cfg["threshold_level"]
    frequency_stage = {}
    frequency_seconds = {}
    original = np.asarray(gray, dtype=np.uint8)
    if cfg.get("frequency_cutoff") is not None:
        start = time.perf_counter()
        cutoff = float(cfg["frequency_cutoff"])
        order = int(cfg.get("frequency_order", 2))
        gray = apply_filter(original, butterworth_lowpass(original.shape, cutoff, order))
        frequency_stage = {"input": original, "frequency_filtered": gray}
        frequency_seconds = {"frequency_filter": time.perf_counter() - start}
    base = pipeline_b(gray, base_params)
    mask = base["mask"]
    se = make_se(cfg["se_shape"], int(cfg["se_size"]))
    start = time.perf_counter()
    joined = closing(mask, se)
    closing_seconds = time.perf_counter() - start
    start = time.perf_counter()
    filled = fill_holes(joined) if cfg["fill_holes"] else joined.copy()
    hole_fill_seconds = time.perf_counter() - start
    start = time.perf_counter()
    refined = remove_small_objects(filled, int(cfg["min_area"]))
    removal_seconds = time.perf_counter() - start
    stages = {"input": original}
    if frequency_stage:
        stages["frequency_filtered"] = gray
    stages.update({"gamma": base["stages"]["gamma"],
                   "smoothed": base["stages"]["smoothed"],
                   "threshold_mask": mask, "closed": joined, "filled": filled,
                   "mask": refined})
    return {"mask": refined, "stages": stages, "parameters": cfg.copy(),
            "stage_seconds": {**frequency_seconds, **base["stage_seconds"], "closing": closing_seconds,
                              "hole_filling": hole_fill_seconds,
                              "small_object_removal": removal_seconds}}


PIPELINES = {"A": pipeline_a, "B": pipeline_b, "C": pipeline_c,
            "trivial": baseline_trivial, "simple": baseline_simple}


def run_pipeline(gray, name="C", config=None):
    """Run one named pipeline and add cracked-area measurement metadata."""
    if name not in PIPELINES:
        raise ValueError(f"unknown pipeline {name!r}; choose from {sorted(PIPELINES)}")
    result = PIPELINES[name](gray, config) if name in ("A", "B", "C") else None
    if name in ("trivial", "simple"):
        start = time.perf_counter()
        mask = PIPELINES[name](gray)
        result = {"mask": mask, "stages": {"input": gray, "mask": mask},
                  "parameters": {},
                  "stage_seconds": {"baseline": time.perf_counter() - start}}
    result["area_ratio"] = crack_area_ratio(result["mask"])
    labels, count = label_components(result["mask"], connectivity=8)
    result["components"] = measure_objects(labels, count)
    result["component_count"] = count
    result["crack_pixels"] = int(np.count_nonzero(result["mask"]))
    return result


def load_pipeline_config(path):
    """Load a JSON config file for the CLI and validate its top-level fields."""
    import json

    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"pipeline config must be a JSON object: {path}")
    return config
