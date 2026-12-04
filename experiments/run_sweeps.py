"""Run development-set parameter sweeps, ablations and noise robustness studies."""
import argparse
import csv
import json
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data import add_noise, list_pairs, load_image, load_mask, split_dev_test
from src.enhancement import (contrast_stretch, equalize_histogram,
                             gaussian_filter, gamma_transform,
                             gradient_sharpen, laplacian_sharpen, log_transform,
                             mean_filter, median_filter, negative)
from src.frequency import apply_filter, butterworth_lowpass
from src.metrics import iou, mse, psnr
from src.morphology import closing, fill_holes, make_se, opening, remove_small_objects
from src.pipeline import (baseline_simple, baseline_trivial, pipeline_a,
                          pipeline_b, pipeline_c)
from src.segmentation import (gradient_edges, log_edges, otsu_threshold)
from experiments.plotting import plt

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


def _score(segment, pairs, size, max_images=None):
    subset = pairs if max_images is None else pairs[:max_images]
    scores = []
    start = time.perf_counter()
    for image_path, mask_path in subset:
        gray = load_image(image_path, gray=True, size=size)
        truth = load_mask(mask_path, size=size)
        scores.append(iou(segment(gray), truth))
    return scores, time.perf_counter() - start


def _result_row(author, pipeline, stage, method, params, seed, scores, elapsed):
    return {"run_id": uuid.uuid4().hex[:12],
            "date_utc": datetime.now(timezone.utc).isoformat(),
            "author": author, "pipeline": pipeline, "stage": stage,
            "method": method, "parameters": json.dumps(params, sort_keys=True),
            "random_seed": seed, "processing_time_seconds": round(elapsed, 6),
            "dev_mean_iou": round(float(np.mean(scores)), 8),
            "dev_std_iou": round(float(np.std(scores)), 8),
            "mean_mse": "", "mean_psnr": ""}


def _write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    parser.add_argument("--pipeline-config", type=Path,
                        default=Path("configs/pipeline_c.json"))
    parser.add_argument("--output", type=Path, default=Path("experiments/log.csv"))
    parser.add_argument("--author", default=None)
    parser.add_argument("--max-images", type=int,
                        help="limit development images for a quick smoke run")
    parser.add_argument("--skip-noise", action="store_true",
                        help="skip the 3-level, 3-seed robustness study")
    args = parser.parse_args(argv)
    with _path(args.config).open(encoding="utf-8") as stream:
        data_cfg = json.load(stream)
    with _path(args.pipeline_config).open(encoding="utf-8") as stream:
        pipeline_cfg = json.load(stream)
    pairs = list_pairs(_path(data_cfg["images"]), _path(data_cfg["masks"]))
    if not pairs:
        raise FileNotFoundError("no image/mask pairs found; see data/README.md")
    dev_pairs, _ = split_dev_test(pairs, data_cfg.get("test_fraction", 0.30),
                                  data_cfg.get("seed", 42))
    size = tuple(data_cfg.get("image_size", [512, 512]))
    base = pipeline_cfg.get("parameters", {}).copy()
    author = args.author or _author()
    rows = []

    def add_run(stage, method, params, segment, pipeline="C", seed=None):
        scores, elapsed = _score(segment, dev_pairs, size, args.max_images)
        row_seed = data_cfg.get("seed", 42) if seed is None else seed
        row = _result_row(author, pipeline, stage, method, params, row_seed,
                          scores, elapsed)
        rows.append(row)
        print(f"{stage}/{method}: dev IoU={row['dev_mean_iou']:.4f} "
              f"(n={len(scores)}, {elapsed:.1f}s)")

    for name, segment in (("trivial", baseline_trivial),
                          ("simple", baseline_simple),
                          ("A", lambda image: pipeline_a(image)["mask"]),
                          ("B", lambda image: pipeline_b(image, base)["mask"]),
                          ("C", lambda image: pipeline_c(image, base)["mask"])):
        add_run("pipeline_comparison", name, {}, segment, pipeline=name)

    enhancement_methods = {
        "negative": (negative, False),
        "log": (log_transform, True),
        "gamma_0.8": (lambda image: gamma_transform(image, 0.8), True),
        "gamma_1.15": (lambda image: gamma_transform(image, 1.15), True),
        "contrast_stretch": (contrast_stretch, True),
        "histogram_equalization": (equalize_histogram, True),
        "mean_3": (lambda image: mean_filter(image, 3), True),
        "gaussian_3": (lambda image: gaussian_filter(image, 3, 0.8), True),
        "median_3": (lambda image: median_filter(image, 3), True),
        "laplacian_sharpen": (laplacian_sharpen, True),
        "gradient_sharpen": (gradient_sharpen, True),
    }
    for method, (transform, dark_foreground) in enhancement_methods.items():
        def enhanced_segment(image, fn=transform, dark=dark_foreground):
            transformed = fn(image)
            return otsu_threshold(transformed, dark_foreground=dark)[0]
        add_run("enhancement", method, {}, enhanced_segment, pipeline="A")

    # Save a small data-driven histogram panel for the first development image.
    sample = load_image(dev_pairs[0][0], gray=True, size=size)
    hist_names = ["raw", "negative", "log", "gamma_1.15", "equalized"]
    hist_images = [sample, negative(sample), log_transform(sample),
                   gamma_transform(sample, 1.15), equalize_histogram(sample)]
    fig, axes = plt.subplots(len(hist_images), 2, figsize=(9, 12))
    for axis, name, image in zip(axes, hist_names, hist_images):
        axis[0].imshow(image, cmap="gray", vmin=0, vmax=255)
        axis[0].set_title(name)
        axis[0].axis("off")
        axis[1].plot(np.arange(256), np.bincount(image.ravel(), minlength=256))
        axis[1].set_title(f"{name} histogram")
    fig.tight_layout()
    histogram_path = _path(args.output).with_name("enhancement_histograms.png")
    histogram_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(histogram_path, dpi=150)
    plt.close(fig)

    # One-factor-at-a-time sweeps from the saved Pipeline C reference config.
    for value in (3, 5, 7):
        cfg = {**base, "smooth_size": value}
        add_run("smoothing", "gaussian", {"smooth_size": value},
                lambda image, c=cfg: pipeline_c(image, c)["mask"])
    for value in (10, 20, 40):
        def frequency_segment(image, d0=value):
            filtered = apply_filter(image, butterworth_lowpass(image.shape, d0, n=2))
            return pipeline_c(filtered, base)["mask"]
        add_run("frequency", "butterworth_lowpass", {"D0": value, "order": 2},
                frequency_segment)
    for method in ("global", "otsu", "gaussian"):
        cfg = {**base, "threshold_method": method}
        add_run("threshold", method, {"threshold_method": method},
                lambda image, c=cfg: pipeline_c(image, c)["mask"])
    for size_value in (3, 5, 7):
        for shape in ("rect", "ellipse"):
            cfg = {**base, "se_size": size_value, "se_shape": shape}
            add_run("morphology", "closing", {"se_size": size_value,
                                                 "se_shape": shape},
                    lambda image, c=cfg: pipeline_c(image, c)["mask"])

    # Ablations: each pair changes one stage while keeping the remaining stages fixed.
    add_run("ablation", "gamma_off", {"gamma": 1.0},
            lambda image: pipeline_c(image, {**base, "gamma": 1.0})["mask"])
    add_run("ablation", "gamma_on", {"gamma": base.get("gamma", 1.15)},
            lambda image: pipeline_c(image, base)["mask"])
    add_run("ablation", "without_morphology", {},
            lambda image: pipeline_b(image, base)["mask"], pipeline="B")
    add_run("ablation", "with_morphology", {},
            lambda image: pipeline_c(image, base)["mask"], pipeline="C")

    for order in ("opening_closing", "closing_opening"):
        def ordered_morphology(image, operation_order=order):
            raw = pipeline_b(image, base)["mask"]
            se = make_se(base.get("se_shape", "ellipse"), int(base.get("se_size", 3)))
            if operation_order == "opening_closing":
                refined = closing(opening(raw, se), se)
            else:
                refined = opening(closing(raw, se), se)
            if base.get("fill_holes", True):
                refined = fill_holes(refined)
            return remove_small_objects(refined, int(base.get("min_area", 4)))
        add_run("ablation", order, {}, ordered_morphology)

    for method in ("sobel", "log"):
        def edge_segment(image, edge_method=method):
            if edge_method == "sobel":
                return gradient_edges(image, 90, "sobel")
            return log_edges(image, size=5, sigma=1.0, threshold=8.0)
        add_run("ablation", method, {"edge_method": method}, edge_segment,
                pipeline="edge")

    # Spatial/frequency and mean/median comparisons under seeded salt-and-pepper noise.
    def restoration_comparison(image, mask_path, filt, seed, level=0.1):
        clean = load_image(image, gray=True, size=size)
        truth = load_mask(mask_path, size=size)
        noisy = add_noise(clean, "salt_pepper", level, seed)
        restored = filt(noisy)
        return iou(pipeline_c(restored, base)["mask"], truth), mse(restored, clean), \
            psnr(restored, clean)

    for method, filt in (("mean", lambda x: mean_filter(x, 3)),
                         ("median", lambda x: median_filter(x, 3))):
        vals, errors, peaks = [], [], []
        start = time.perf_counter()
        for index, (image_path, mask_path) in enumerate(
                dev_pairs if args.max_images is None else dev_pairs[:args.max_images]):
            score, err, peak = restoration_comparison(
                image_path, mask_path, filt, seed=index)
            vals.append(score)
            errors.append(err)
            peaks.append(peak)
        row = _result_row(author, "C", "salt_pepper_restoration", method,
                          {"kernel_size": 3, "noise_level": 0.1}, 0,
                          vals, time.perf_counter() - start)
        row["mean_mse"] = round(float(np.mean(errors)), 6)
        row["mean_psnr"] = round(float(np.mean(peaks)), 6)
        rows.append(row)

    if not args.skip_noise:
        for kind in ("gaussian", "salt_pepper", "speckle", "poisson"):
            for level in (0.05, 0.10, 0.15):
                for seed in (0, 1, 2):
                    scores = []
                    start = time.perf_counter()
                    subset = (dev_pairs if args.max_images is None else
                              dev_pairs[:args.max_images])
                    for index, (image_path, mask_path) in enumerate(subset):
                        image = load_image(image_path, gray=True, size=size)
                        truth = load_mask(mask_path, size=size)
                        noisy = add_noise(image, kind, level, seed + index)
                        scores.append(iou(pipeline_c(noisy, base)["mask"], truth))
                    elapsed = time.perf_counter() - start
                    rows.append(_result_row(
                        author, "C", "noise_robustness", kind,
                        {"noise_level": level}, seed, scores, elapsed))
                    print(f"noise/{kind} level={level:.2f} seed={seed}: "
                          f"dev IoU={np.mean(scores):.4f}")

    output = _path(args.output)
    _write_csv(output, rows, FIELDS)
    figure = output.with_name("sweep_iou.png")
    labels = [f"{row['stage']}/{row['method']}" for row in rows]
    values = [row["dev_mean_iou"] for row in rows]
    fig, ax = plt.subplots(figsize=(max(10, len(rows) * 0.35), 5))
    ax.bar(np.arange(len(values)), values, color="#3b82f6")
    ax.set_xticks(np.arange(len(values)), labels, rotation=70, ha="right", fontsize=8)
    ax.set_ylabel("Development mean IoU")
    ax.set_title("Pipeline comparisons, parameter sweeps and ablations")
    fig.tight_layout()
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    print(f"Appended {len(rows)} runs to {output}")
    print(f"Saved sweep comparison plot to {figure}")
    return rows


if __name__ == "__main__":
    main()
