"""Development-only image diagnostics and resolution/quantization study."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from experiments.plotting import plt
from src.data import list_pairs, load_image, load_mask, split_dev_test
from src.frequency import apply_filter, gaussian_lowpass
from src.metrics import iou
from src.pipeline import pipeline_a


def main():
    """Save diagnostic plots and per-setting development scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args()
    cfg = json.loads(Path("configs/baseline.json").read_text())
    pairs = list_pairs(cfg["images"], cfg["masks"])
    dev, _ = split_dev_test(pairs, cfg["test_fraction"], cfg["seed"])
    if not dev:
        raise ValueError("No development pairs")
    dev = dev[:args.samples]
    out = Path("experiments/results/analysis")
    out.mkdir(parents=True, exist_ok=True)
    size = tuple(cfg["image_size"])
    samples = [(path, load_image(path, size=size), load_mask(mask, size=size))
               for path, mask in dev]
    contrast = [float(np.std(image)) for _, image, _ in samples]
    selected = [int(np.argsort(contrast)[len(contrast) // 2]), int(np.argmin(contrast))]
    for label, index in zip(("typical", "low_contrast"), selected):
        path, image, truth = samples[index]
        filtered = apply_filter(image, gaussian_lowpass(image.shape, 20))
        fig, axes = plt.subplots(2, 3, figsize=(11, 7))
        panels = [(image, "Grayscale"), (truth, "Ground truth"),
                  (np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image)))), "Log spectrum"),
                  (filtered, "Gaussian low-pass D0=20"),
                  (np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(filtered)))),
                   "Filtered log spectrum")]
        for ax, (pixels, title) in zip(axes.ravel(), panels):
            ax.imshow(pixels, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
        axes.ravel()[-1].hist(image.ravel(), bins=64, range=(0, 256))
        axes.ravel()[-1].set_title("Intensity histogram")
        fig.suptitle(f"Development image: {Path(path).stem}")
        fig.tight_layout()
        fig.savefig(out / f"{label}.png", dpi=130)
        plt.close(fig)
    rows = []
    for resolution in (512, 256, 128, 64):
        scores = []
        for _, image, truth in samples:
            small = cv2.resize(image, (resolution, resolution), interpolation=cv2.INTER_AREA)
            restored = cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)
            scores.append(iou(pipeline_a(restored)["mask"], truth))
        rows.append({"study": "resolution", "setting": resolution,
                     "mean_iou": np.mean(scores), "std_iou": np.std(scores)})
    for levels in (256, 64, 16, 8, 4, 2):
        scores = []
        for _, image, truth in samples:
            quantized = np.rint(np.rint(image.astype(float) * (levels - 1) / 255)
                                * 255 / (levels - 1)).astype(np.uint8)
            scores.append(iou(pipeline_a(quantized)["mask"], truth))
        rows.append({"study": "gray_levels", "setting": levels,
                     "mean_iou": np.mean(scores), "std_iou": np.std(scores)})
    with (out / "resolution.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved diagnostics for {len(samples)} development images")


if __name__ == "__main__":
    main()
