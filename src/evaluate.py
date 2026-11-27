"""Per-image evaluation of a segmenter against ground-truth masks.

Use these functions on the TEST split only once, at the very end. During tuning pass
development pairs only.
"""
import os

import numpy as np

from src.data import load_image, load_mask
from src.metrics import iou


def evaluate_pairs(segment_fn, pairs, size=None):
    """Run ``segment_fn(gray) -> mask`` on (image_path, mask_path) pairs.

    Returns a list of (name, iou) in the order of ``pairs``.
    """
    results = []
    for img_path, mask_path in pairs:
        gray = load_image(img_path, gray=True, size=size)
        truth = load_mask(mask_path, size=size)
        name = os.path.splitext(os.path.basename(img_path))[0]
        results.append((name, iou(segment_fn(gray), truth)))
    return results


def summarize(results):
    """Mean, standard deviation, best and worst image of a list of (name, iou)."""
    scores = np.array([s for _, s in results], dtype=np.float64)
    best, worst = max(results, key=lambda r: r[1]), min(results, key=lambda r: r[1])
    return {"n": len(results), "mean": float(scores.mean()), "std": float(scores.std()),
            "best": best, "worst": worst}


def worst_n(results, n=20):
    """The ``n`` lowest-scoring images, worst first (for failure analysis)."""
    return sorted(results, key=lambda r: r[1])[:n]
