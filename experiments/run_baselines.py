"""Evaluate the fixed-threshold and Otsu baselines on development data."""
import argparse
import csv
import json
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.data import list_pairs, load_image, load_mask, split_dev_test
from src.metrics import iou
from src.pipeline import baseline_simple, baseline_trivial

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["run_id", "date_utc", "author", "pipeline", "stage", "method",
          "parameters", "random_seed", "processing_time_seconds",
          "dev_mean_iou", "dev_std_iou", "mean_mse", "mean_psnr"]


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _author():
    result = subprocess.run(["git", "config", "user.name"], cwd=ROOT,
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() or "unspecified"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    parser.add_argument("--images", type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--author", default=None)
    args = parser.parse_args(argv)
    with _path(args.config).open(encoding="utf-8") as stream:
        config = json.load(stream)
    image_dir = _path(args.images or config["images"])
    mask_dir = _path(args.masks or config["masks"])
    pairs = list_pairs(image_dir, mask_dir)
    if not pairs:
        raise FileNotFoundError(f"no matching image/mask pairs in {image_dir} and {mask_dir}")
    dev_pairs, _ = split_dev_test(pairs, config.get("test_fraction", 0.30),
                                  config.get("seed", 42))
    size = tuple(config.get("image_size", [512, 512]))
    log_path = _path(args.log or config.get("experiment_log", "experiments/log.csv"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not log_path.exists() or log_path.stat().st_size == 0
    author = args.author or _author()
    rows = []
    for method, segment in (("fixed_127", baseline_trivial),
                            ("otsu_opening_3x3", baseline_simple)):
        scores = []
        start = time.perf_counter()
        for image_path, mask_path in dev_pairs:
            image = load_image(image_path, gray=True, size=size)
            truth = load_mask(mask_path, size=size)
            scores.append(iou(segment(image), truth))
        elapsed = time.perf_counter() - start
        row = {"run_id": uuid.uuid4().hex[:12],
               "date_utc": datetime.now(timezone.utc).isoformat(),
               "author": author, "pipeline": "baseline", "stage": "threshold",
               "method": method, "parameters": json.dumps({"image_size": size}),
               "random_seed": config.get("seed", 42),
               "processing_time_seconds": round(elapsed, 6),
               "dev_mean_iou": round(sum(scores) / len(scores), 8),
               "dev_std_iou": round((sum((x - sum(scores) / len(scores)) ** 2
                                          for x in scores) / len(scores)) ** 0.5, 8),
               "mean_mse": "", "mean_psnr": ""}
        rows.append(row)
        print(f"{method}: mean IoU={row['dev_mean_iou']:.4f} "
              f"(n={len(scores)}, {elapsed:.2f}s)")
    with log_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if need_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Appended {len(rows)} rows to {log_path}")
    return rows


if __name__ == "__main__":
    main()
