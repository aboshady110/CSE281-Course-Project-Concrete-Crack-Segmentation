"""Select a final pipeline using development data only, then assess robustness."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

import numpy as np

from experiments.plotting import plt
from src.data import add_noise, list_pairs, load_image, load_mask, split_dev_test
from src.frequency import apply_filter, butterworth_lowpass
from src.metrics import iou
from src.pipeline import pipeline_a, pipeline_b, pipeline_c, baseline_simple, baseline_trivial
from src.segmentation import gradient_edges, log_edges


FIELDS = ["run_id", "date_utc", "author", "pipeline", "stage", "method", "parameters",
          "random_seed", "processing_time_seconds", "dev_mean_iou", "dev_std_iou",
          "mean_mse", "mean_psnr"]


def main():
    """Run development comparisons and freeze the best eligible configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-samples", type=int, default=32)
    args = parser.parse_args()
    cfg = json.loads(Path("configs/baseline.json").read_text())
    reference = json.loads(Path("configs/pipeline_c.json").read_text())["parameters"]
    pairs = list_pairs(cfg["images"], cfg["masks"])
    if len(pairs) != 458:
        raise ValueError(f"Expected 458 verified image/mask pairs, got {len(pairs)}")
    dev, _ = split_dev_test(pairs, cfg["test_fraction"], cfg["seed"])
    size = tuple(cfg["image_size"])
    samples = [(load_image(i, size=size), load_mask(m, size=size)) for i, m in dev]
    rows = []
    candidates = []

    def run(stage, method, pipeline, params, fn, eligible=False):
        start = time.perf_counter()
        scores = [iou(fn(image), mask) for image, mask in samples]
        elapsed = time.perf_counter() - start
        row = {"run_id": uuid.uuid4().hex[:12],
               "date_utc": datetime.now(timezone.utc).isoformat(),
               "author": "Project team", "pipeline": pipeline, "stage": stage,
               "method": method, "parameters": json.dumps(params, sort_keys=True),
               "random_seed": cfg["seed"], "processing_time_seconds": elapsed,
               "dev_mean_iou": float(np.mean(scores)), "dev_std_iou": float(np.std(scores)),
               "mean_mse": "", "mean_psnr": ""}
        rows.append(row)
        if eligible:
            candidates.append(row)
        print(f"{stage}/{method}: {row['dev_mean_iou']:.4f}", flush=True)

    run("baseline", "fixed_127", "trivial", {}, baseline_trivial)
    run("baseline", "otsu_opening", "simple", {}, baseline_simple)
    run("comparison", "A", "A", {}, lambda x: pipeline_a(x)["mask"], True)
    run("comparison", "B", "B", reference, lambda x: pipeline_b(x, reference)["mask"], True)
    run("comparison", "C", "C", reference, lambda x: pipeline_c(x, reference)["mask"], True)
    variations = {
        "smoothing": [{"smooth_size": v} for v in (3, 5, 7)],
        "threshold": [{"threshold_method": v} for v in ("global", "otsu", "mean", "gaussian")],
        "morphology": [{"se_size": s, "se_shape": shape}
                       for s in (3, 5, 7) for shape in ("rect", "ellipse")],
        "offset": [{"threshold_offset": v} for v in (2, 4, 6)],
        "ablation": [{"gamma": 1.0}, {"fill_holes": False}, {"min_area": 1}],
    }
    for stage, changes in variations.items():
        for change in changes:
            params = {**reference, **change}
            name = json.dumps(change, sort_keys=True)
            run(stage, name, "C", params, lambda x, p=params: pipeline_c(x, p)["mask"], True)

    # A calibrated global threshold can retain the useful behaviour of the fixed baseline.
    for level in (80, 95, 110, 120, 127, 135, 145):
        params = {**reference, "gamma": 1.0, "threshold_method": "global",
                  "threshold_level": level}
        run("global_calibration", str(level), "C", params,
            lambda x, p=params: pipeline_c(x, p)["mask"], True)

    for cutoff in (10, 20, 40):
        params = {**reference, "frequency_cutoff": cutoff, "frequency_order": 2}
        run("frequency", f"butterworth_D0_{cutoff}", "C", params,
            lambda x, p=params: pipeline_c(x, p)["mask"], True)
    run("ablation", "sobel_edges", "edge", {"threshold": 90},
        lambda x: gradient_edges(x, 90, "sobel"))
    run("ablation", "log_edges", "edge", {"threshold": 8, "size": 5, "sigma": 1},
        lambda x: log_edges(x, size=5, sigma=1, threshold=8))

    best = max(candidates, key=lambda row: row["dev_mean_iou"])
    final = {"pipeline": best["pipeline"], "image_size": list(size),
             "parameters": json.loads(best["parameters"])}
    Path("configs/final.json").write_text(json.dumps(final, indent=2) + "\n")
    subset = samples[:max(1, args.noise_samples)]
    for kind in ("gaussian", "salt_pepper", "speckle", "poisson"):
        for level in (0.05, 0.10, 0.15):
            for seed in (0, 1, 2):
                start = time.perf_counter()
                scores = []
                for index, (image, truth) in enumerate(subset):
                    noisy = add_noise(image, kind, level, seed + index)
                    if final["pipeline"] == "A":
                        mask = pipeline_a(noisy, final["parameters"])["mask"]
                    elif final["pipeline"] == "B":
                        mask = pipeline_b(noisy, final["parameters"])["mask"]
                    else:
                        mask = pipeline_c(noisy, final["parameters"])["mask"]
                    scores.append(iou(mask, truth))
                rows.append({"run_id": uuid.uuid4().hex[:12],
                             "date_utc": datetime.now(timezone.utc).isoformat(),
                             "author": "Project team", "pipeline": final["pipeline"],
                             "stage": "noise_subset", "method": kind,
                             "parameters": json.dumps({"level": level, "n": len(subset)}),
                             "random_seed": seed, "processing_time_seconds": time.perf_counter() - start,
                             "dev_mean_iou": float(np.mean(scores)),
                             "dev_std_iou": float(np.std(scores)), "mean_mse": "", "mean_psnr": ""})
    output = Path("experiments/milestone4_log.csv")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    selected = [r for r in rows if r["stage"] in ("baseline", "comparison", "frequency")]
    labels = [r["method"] for r in selected]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, [r["dev_mean_iou"] for r in selected], color="#087f83")
    ax.tick_params(axis="x", labelrotation=25)
    ax.set(ylabel="Development mean IoU", title="Development pipeline and cutoff comparison")
    fig.tight_layout()
    fig.savefig("experiments/development_comparison.png", dpi=150)
    plt.close(fig)
    print("Frozen configuration:", final, flush=True)


if __name__ == "__main__":
    main()
