"""Evaluate one-stage changes to the frozen pipeline on development data."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

import numpy as np

from src.data import list_pairs, load_image, load_mask, split_dev_test
from src.metrics import iou
from src.pipeline import pipeline_c
from experiments.milestone4_study import FIELDS


def main():
    cfg = json.loads(Path("configs/baseline.json").read_text())
    final = json.loads(Path("configs/final.json").read_text())
    if final["pipeline"] != "C":
        raise ValueError("This study expects the frozen C pipeline")
    pairs = list_pairs(cfg["images"], cfg["masks"])
    dev, _ = split_dev_test(pairs, cfg["test_fraction"], cfg["seed"])
    samples = [(load_image(i, size=tuple(final["image_size"])),
                load_mask(m, size=tuple(final["image_size"]))) for i, m in dev]
    with Path("experiments/milestone4_log.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    changes = [
        ("frozen_reference", {}),
        ("without_frequency", {"frequency_cutoff": None}),
        ("without_gamma", {"gamma": 1.0}),
        ("without_smoothing", {"smooth_size": 1}),
        ("without_closing", {"se_size": 1}),
        ("without_hole_filling", {"fill_holes": False}),
        ("without_size_filter", {"min_area": 1}),
        ("global_otsu", {"threshold_method": "otsu"}),
    ]
    for name, change in changes:
        params = {**final["parameters"], **change}
        start = time.perf_counter()
        scores = [iou(pipeline_c(image, params)["mask"], truth) for image, truth in samples]
        elapsed = time.perf_counter() - start
        rows.append({
            "run_id": uuid.uuid4().hex[:12],
            "date_utc": datetime.now(timezone.utc).isoformat(),
            "author": "Project team", "pipeline": "C", "stage": "final_ablation",
            "method": name, "parameters": json.dumps(params, sort_keys=True),
            "random_seed": cfg["seed"], "processing_time_seconds": elapsed,
            "dev_mean_iou": float(np.mean(scores)), "dev_std_iou": float(np.std(scores)),
            "mean_mse": "", "mean_psnr": "",
        })
        print(name, round(float(np.mean(scores)), 4), flush=True)
    with Path("experiments/milestone5_log.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
