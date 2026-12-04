"""Evaluate one frozen pipeline on the held-out test split and export failures."""
import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import cv2

from src.data import list_pairs, load_image, load_mask, split_dev_test
from src.metrics import crack_area_ratio, iou
from src.pipeline import baseline_simple, baseline_trivial, run_pipeline
from experiments.plotting import plt

ROOT = Path(__file__).resolve().parents[1]


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _measurement(mask):
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return {"predicted_component_count": 0,
                "largest_component_area": 0,
                "largest_component_bbox": ""}
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, width, height, area = map(int, stats[component])
    return {"predicted_component_count": count - 1,
            "largest_component_area": area,
            "largest_component_bbox": json.dumps([x, y, width, height])}


def _save_failure(path, image, truth, result, score):
    stage_names = [name for name in result["stages"] if name != "input"]
    panels = [("Input", image), ("Ground truth", truth * 255)]
    panels.extend((name.replace("_", " ").title(), result["stages"][name] *
                   (255 if name in ("mask", "closed", "filled") else 1))
                  for name in stage_names)
    cols = min(4, len(panels))
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, pixels) in zip(axes, panels):
        ax.imshow(pixels, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"{path.stem}: IoU={score:.4f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    parser.add_argument("--pipeline-config", type=Path,
                        default=Path("configs/pipeline_c.json"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("experiments/results/final"))
    parser.add_argument("--worst", type=int, default=20)
    args = parser.parse_args(argv)
    with _path(args.config).open(encoding="utf-8") as stream:
        data_cfg = json.load(stream)
    with _path(args.pipeline_config).open(encoding="utf-8") as stream:
        pipe_cfg = json.load(stream)
    pairs = list_pairs(_path(data_cfg["images"]), _path(data_cfg["masks"]))
    if not pairs:
        raise FileNotFoundError("no image/mask pairs found; see data/README.md")
    _, test_pairs = split_dev_test(pairs, data_cfg.get("test_fraction", 0.30),
                                  data_cfg.get("seed", 42))
    size = tuple(data_cfg.get("image_size", [512, 512]))
    pipeline_name = pipe_cfg.get("pipeline", "C")
    if pipeline_name not in ("A", "B", "C"):
        raise ValueError("held-out evaluation requires final pipeline A, B or C")
    params = pipe_cfg.get("parameters", {})
    out_dir = _path(args.output_dir)
    if (out_dir / "summary.json").exists():
        raise FileExistsError(
            f"test results already exist at {out_dir}; do not reuse the test set")
    failures_dir = out_dir / "failure_cases"
    failures_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    final_rows = []
    by_pipeline = {"trivial": [], "simple": [], pipeline_name: []}
    for image_path, mask_path in test_pairs:
        image = load_image(image_path, gray=True, size=size)
        truth = load_mask(mask_path, size=size)
        for name, segment in (("trivial", baseline_trivial),
                              ("simple", baseline_simple)):
            start = time.perf_counter()
            mask = segment(image)
            elapsed = time.perf_counter() - start
            measurement = _measurement(mask)
            row = {"pipeline": name, "image": Path(image_path).stem,
                   "iou": iou(mask, truth),
                   "predicted_area_ratio": crack_area_ratio(mask),
                   "ground_truth_area_ratio": crack_area_ratio(truth),
                   "predicted_crack_pixels": int(np.count_nonzero(mask)),
                   **measurement, "processing_seconds": elapsed,
                   "stage_seconds": "{}"}
            rows.append(row)
            by_pipeline[name].append(row)
        start = time.perf_counter()
        result = run_pipeline(image, pipeline_name, params)
        elapsed = time.perf_counter() - start
        measurement = _measurement(result["mask"])
        final_row = {"pipeline": pipeline_name,
                     "image": Path(image_path).stem,
                     "iou": iou(result["mask"], truth),
                     "predicted_area_ratio": crack_area_ratio(result["mask"]),
                     "ground_truth_area_ratio": crack_area_ratio(truth),
                     "predicted_crack_pixels": result["crack_pixels"],
                     **measurement,
                     "processing_seconds": elapsed,
                     "stage_seconds": json.dumps(result["stage_seconds"],
                                                 sort_keys=True)}
        rows.append(final_row)
        final_rows.append(final_row)
        by_pipeline[pipeline_name].append(final_row)
    if not final_rows:
        raise ValueError("test split is empty; check the data and split configuration")
    final_rows.sort(key=lambda row: row["iou"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    worst = final_rows[:max(0, args.worst)]
    with (out_dir / "worst_images.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(worst)
    with (out_dir / "failure_review.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["image", "iou", "failure_category", "cause", "proposed_fix"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({"image": row["image"], "iou": row["iou"],
                          "failure_category": "", "cause": "",
                          "proposed_fix": ""} for row in worst)
    by_name = {Path(path).stem: (path, mask) for path, mask in test_pairs}
    for row in worst:
        image_path, mask_path = by_name[row["image"]]
        image = load_image(image_path, gray=True, size=size)
        truth = load_mask(mask_path, size=size)
        result = run_pipeline(image, pipeline_name, params)
        _save_failure(failures_dir / f"{row['image']}.png", image, truth,
                      result, row["iou"])
    summaries = {}
    for name, result_rows in by_pipeline.items():
        values = np.asarray([row["iou"] for row in result_rows], dtype=np.float64)
        if not values.size:
            continue
        best = max(result_rows, key=lambda row: row["iou"])
        low = min(result_rows, key=lambda row: row["iou"])
        summaries[name] = {"mean_iou": float(values.mean()),
                           "std_iou": float(values.std()),
                           "best": best, "worst": low,
                           "mean_processing_seconds": float(np.mean(
                               [row["processing_seconds"] for row in result_rows]))}
    values = np.asarray([row["iou"] for row in final_rows], dtype=np.float64)
    summary = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
               "pipeline": pipeline_name, "parameters": params,
               "test_images": len(final_rows), "pipelines": summaries,
               "mean_stage_seconds": {
                   key: float(np.mean([json.loads(row["stage_seconds"])[key]
                                       for row in final_rows]))
                   for key in json.loads(final_rows[0]["stage_seconds"])} }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2),
                                         encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, result_rows in by_pipeline.items():
        if result_rows:
            ax.hist([row["iou"] for row in result_rows], bins=20, range=(0, 1),
                    histtype="step", linewidth=1.8, label=name)
    ax.set(xlabel="IoU", ylabel="Image count", title="Held-out test IoU")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "iou_distribution.png", dpi=150)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    print(f"Saved per-image metrics and {len(worst)} failure panels to {out_dir}")
    return summary


if __name__ == "__main__":
    main()
