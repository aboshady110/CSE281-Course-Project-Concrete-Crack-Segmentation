"""Compare spatial and frequency restorers against clean development images."""
import argparse
import csv
import json
import subprocess
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data import add_noise, list_pairs, load_image, split_dev_test
from src.enhancement import gaussian_filter, mean_filter, median_filter
from src.frequency import (apply_filter, butterworth_lowpass,
                           gaussian_lowpass, ideal_lowpass)
from src.metrics import mse, psnr
from src.restoration import (alpha_trimmed_mean_filter, geometric_mean_filter,
                             max_filter, midpoint_filter, min_filter)
from experiments.plotting import plt

ROOT = Path(__file__).resolve().parents[1]
LOG_FIELDS = ["run_id", "date_utc", "author", "pipeline", "stage", "method",
              "parameters", "random_seed", "processing_time_seconds",
              "dev_mean_iou", "dev_std_iou", "mean_mse", "mean_psnr"]


def _path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _filters(shape):
    return {
        "mean_3": lambda img: mean_filter(img, 3),
        "gaussian_3": lambda img: gaussian_filter(img, 3, 0.8),
        "median_3": lambda img: median_filter(img, 3),
        "geometric_3": lambda img: geometric_mean_filter(img, 3),
        "alpha_trimmed_3": lambda img: alpha_trimmed_mean_filter(img, 3, 2),
        "max_3": lambda img: max_filter(img, 3),
        "min_3": lambda img: min_filter(img, 3),
        "midpoint_3": lambda img: midpoint_filter(img, 3),
        "ideal_lowpass_20": lambda img: apply_filter(
            img, ideal_lowpass(shape, 20)),
        "butterworth_lowpass_20": lambda img: apply_filter(
            img, butterworth_lowpass(shape, 20, 2)),
        "gaussian_lowpass_20": lambda img: apply_filter(
            img, gaussian_lowpass(shape, 20)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("experiments/restoration_study.csv"))
    parser.add_argument("--log", type=Path, default=Path("experiments/log.csv"))
    parser.add_argument("--max-images", type=int,
                        help="limit development images for a quick smoke run")
    args = parser.parse_args(argv)
    with _path(args.config).open(encoding="utf-8") as stream:
        config = json.load(stream)
    pairs = list_pairs(_path(config["images"]), _path(config["masks"]))
    if not pairs:
        raise FileNotFoundError("no image/mask pairs found; see data/README.md")
    dev_pairs, _ = split_dev_test(pairs, config.get("test_fraction", 0.30),
                                  config.get("seed", 42))
    if args.max_images is not None:
        dev_pairs = dev_pairs[:args.max_images]
    size = tuple(config.get("image_size", [512, 512]))
    rows = []
    for kind in ("gaussian", "salt_pepper", "speckle", "poisson"):
        for level in (0.05, 0.10, 0.15):
            # The three-seed robustness check for the final pipeline is in
            # run_sweeps; this restoration comparison uses one fixed seed.
            for seed in (0,):
                for image_path, _ in dev_pairs:
                    clean = load_image(image_path, gray=True, size=size)
                    noisy = add_noise(clean, kind, level, seed)
                    filters = _filters(clean.shape)
                    for method, apply in filters.items():
                        start = time.perf_counter()
                        restored = apply(noisy)
                        elapsed = time.perf_counter() - start
                        rows.append({"image": Path(image_path).stem,
                                     "noise_type": kind, "noise_level": level,
                                     "seed": seed, "filter": method,
                                     "mse": mse(restored, clean),
                                     "psnr": psnr(restored, clean),
                                     "processing_seconds": elapsed})
    output = _path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["image", "noise_type", "noise_level",
                                         "seed", "filter", "mse", "psnr",
                                         "processing_seconds"]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        key = (row["noise_type"], row["noise_level"], row["seed"], row["filter"])
        groups[key].append(row)
    git_name = subprocess.run(["git", "config", "user.name"], cwd=ROOT,
                              capture_output=True, text=True, check=False)
    author = git_name.stdout.strip() or "unspecified"
    log_rows = []
    for (kind, level, seed, method), entries in groups.items():
        log_rows.append({"run_id": uuid.uuid4().hex[:12],
                         "date_utc": datetime.now(timezone.utc).isoformat(),
                         "author": author, "pipeline": "restoration",
                         "stage": "noise_filter", "method": method,
                         "parameters": json.dumps({"noise_type": kind,
                                                   "noise_level": level}),
                         "random_seed": seed,
                         "processing_time_seconds": round(sum(
                             item["processing_seconds"] for item in entries), 6),
                         "dev_mean_iou": "", "dev_std_iou": "",
                         "mean_mse": round(float(np.mean(
                             [item["mse"] for item in entries])), 6),
                         "mean_psnr": round(float(np.mean(
                             [item["psnr"] for item in entries])), 6)})
    log_path = _path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(log_rows)
    if rows:
        means = {}
        for row in rows:
            key = (row["noise_type"], row["noise_level"], row["filter"])
            means.setdefault(key, []).append(row["psnr"])
        fig, ax = plt.subplots(figsize=(11, 5))
        for method in sorted({key[2] for key in means}):
            levels = [np.mean(means[(kind, level, method)])
                      for level in (0.05, 0.10, 0.15)
                      for kind in ("gaussian", "salt_pepper", "speckle", "poisson")]
            ax.plot(range(len(levels)), levels, marker="o", label=method)
        ax.set(xlabel="Noise type and level (four types × three levels)",
               ylabel="Mean PSNR (dB)", title="Restoration filter comparison")
        ax.legend(fontsize="small", ncol=2)
        fig.tight_layout()
        figure = output.with_name("restoration_psnr.png")
        fig.savefig(figure, dpi=150)
        plt.close(fig)
        print(f"Saved {len(rows)} image/filter scores to {output}")
        print(f"Saved comparison curve to {figure}")
    return rows


if __name__ == "__main__":
    main()
