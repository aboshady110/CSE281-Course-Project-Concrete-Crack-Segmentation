"""Summarize development images without using the held-out split.

Run from the project root with python -m experiments.image_diagnostics.
Noise and illumination values are descriptive proxies, not physical estimates.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.data import list_pairs, load_image, split_dev_test


def main():
    cfg = json.loads(Path("configs/baseline.json").read_text(encoding="utf-8"))
    pairs = list_pairs(cfg["images"], cfg["masks"])
    dev, _ = split_dev_test(pairs, cfg["test_fraction"], cfg["seed"])
    if not dev:
        raise ValueError("No development images found")
    rows = []
    for path, _ in dev:
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise ValueError(f"Cannot read {path}")
        image = load_image(path, size=tuple(cfg["image_size"]))
        f = image.astype(np.float32)
        residual = f - cv2.GaussianBlur(f, (3, 3), 0.8)
        tiles = [float(a.mean()) for block in np.array_split(f, 4, axis=0)
                 for a in np.array_split(block, 4, axis=1)]
        rows.append({
            "image": Path(path).stem, "original_height": raw.shape[0],
            "original_width": raw.shape[1], "original_dtype": str(raw.dtype),
            "gray_min": int(image.min()), "gray_max": int(image.max()),
            "gray_levels": int(np.unique(image).size), "gray_std": float(f.std()),
            "highpass_residual_mad": float(np.median(np.abs(residual))),
            "tile_mean_range": max(tiles) - min(tiles),
        })
    out = Path("experiments/results/analysis")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "development_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    numeric = ("original_height", "original_width", "gray_min", "gray_max",
               "gray_levels", "gray_std", "highpass_residual_mad", "tile_mean_range")
    summary = {"split": "development", "seed": cfg["seed"], "images": len(rows),
               "original_dtypes": sorted({r["original_dtype"] for r in rows}),
               "median": {k: float(np.median([r[k] for r in rows])) for k in numeric},
               "interpretation": "Residual and tile ranges also reflect texture and cracks."}
    (out / "development_diagnostics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
