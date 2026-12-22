"""Create labelled visuals from the project's source and development images."""
from pathlib import Path
import json
import keyword
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(os.environ.get("CSE281_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
OUT = ROOT / "report/presentation_assets"
FONT = Path("C:/Windows/Fonts")
sys.path.insert(0, str(ROOT))
from src.data import add_noise, list_pairs, load_image, load_mask, split_dev_test
from src.frequency import apply_filter, butterworth_lowpass, dft_centered, log_spectrum
from src.metrics import iou, psnr
from src.pipeline import pipeline_c
from src.restoration import median_filter
from src.segmentation import global_threshold, gradient_edges, otsu_threshold

BG, INK, TEAL = "#102E39", "#E6F2EF", "#55C6B3"


def font(size, mono=False, bold=False):
    """Load a readable Windows font."""
    name = "consola.ttf" if mono else ("arialbd.ttf" if bold else "arial.ttf")
    return ImageFont.truetype(str(FONT / name), size)


def picture(array):
    """Convert a grayscale array to a displayable image."""
    a = np.asarray(array)
    if a.dtype == bool or (a.size and a.max() <= 1):
        a = a.astype(np.uint8) * 255
    return Image.fromarray(a.astype(np.uint8)).convert("RGB")


def panels(name, items):
    """Save equally sized, labelled image panels."""
    canvas = Image.new("RGB", (len(items) * 500 + 20, 552), BG)
    draw = ImageDraw.Draw(canvas)
    for i, (label, array) in enumerate(items):
        x = 14 + i * 500
        draw.text((x + 8, 10), label, font=font(25, bold=True), fill=INK)
        im = ImageOps.contain(picture(array), (476, 476))
        canvas.paste(im, (x + (476 - im.width) // 2, 56 + (476 - im.height) // 2))
    canvas.save(OUT / f"{name}.png")


def code_panel(name, path, marker, count):
    """Render verbatim source lines with line numbers and restrained colouring."""
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if marker in line)
    excerpt = lines[start:start + count]
    font_size = min(21, int(1020 / (0.602 * max(1, max(map(len, excerpt))))))
    if font_size < 16:
        raise ValueError(f"Excerpt too wide: {path}:{start+1}")
    im = Image.new("RGB", (1120, 550), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1120, 56), fill="#214753")
    d.text((22, 14), f"{path}  |  lines {start + 1}-{start + len(excerpt)}",
           font=font(22, mono=True), fill=INK)
    for j, line in enumerate(excerpt):
        y = 70 + j * 30
        d.text((18, y), f"{start+j+1:>3}", font=font(21, mono=True), fill="#7295A0")
        x = 84
        for token in re.findall(r'"[^"]*"|\'[^\']*\'|#.*|\b\w+\b|[^\w\s]|\s+', line):
            color = "#A6DAD1" if token in keyword.kwlist else INK
            if token.startswith(('"', "'")):
                color = "#F3BA83"
            if token.startswith("#"):
                color = "#86A6AF"
            d.text((x, y), token, font=font(font_size, mono=True), fill=color)
            x += d.textlength(token, font=font(font_size, mono=True))
        if x > 1115:
            raise ValueError(f"Code line too long: {path}:{start+j+1}")
    im.crop((0, 0, 1120, min(550, 85 + count * 30))).save(OUT / f"code_{name}.png")


def result_graphics(image, truth, mask, values):
    """Draw a terminal excerpt and a chart using recorded results."""
    overlay = np.repeat(image[..., None], 3, axis=2).astype(float)
    overlay[mask.astype(bool)] = 0.4 * overlay[mask.astype(bool)] + 0.6 * np.array([255, 110, 70])
    picture(overlay).save(OUT / "hero.png")
    terminal = Image.new("RGB", (1120, 370), BG)
    d = ImageDraw.Draw(terminal)
    d.rectangle((0, 0, 1120, 52), fill="#214753")
    d.text((22, 12), "CLI output | selected fields", font=font(22, mono=True), fill=INK)
    lines = [
        '$ python -m src.run_pipeline data/raw/images/402.png',
        '  --config configs/final.json --output mask.png',
        '"pipeline": "C",',
        f'"area_ratio": {values["area_ratio"]:.6f},',
        f'"component_count": {values["component_count"]},',
        f'"processing_seconds": {values["processing_seconds"]:.4f}',
    ]
    for i, line in enumerate(lines):
        d.text((24, 70 + 45 * i), line, font=font(23, mono=True),
               fill=TEAL if i == 0 else INK)
    terminal.save(OUT / "terminal.png")
    summary = json.loads((ROOT / "experiments/results/final/summary.json").read_text())
    chart = Image.new("RGB", (1120, 430), BG)
    d = ImageDraw.Draw(chart)
    d.text((22, 12), "Held-out mean pixel IoU | 137 images", font=font(25, bold=True), fill=INK)
    for i, (name, key) in enumerate([("Fixed threshold", "trivial"),
                                     ("Otsu + opening", "simple"), ("Final C", "C")]):
        val = summary["pipelines"][key]["mean_iou"]
        y = 85 + i * 105
        d.text((22, y), name, font=font(24, bold=True), fill=INK)
        d.rounded_rectangle((300, y, 300 + int(val * 1500), y + 40), radius=6,
                            fill=TEAL if key == "C" else "#537D89")
        d.text((320 + int(val * 1500), y + 3), f"{val:.4f}", font=font(23, mono=True), fill=INK)
    d.text((22, 400), "Source: experiments/results/final/summary.json",
           font=font(16, mono=True), fill="#9BB8C0")
    chart.save(OUT / "heldout.png")


def main():
    """Build visuals from the frozen configuration and a development image."""
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "configs/final.json").read_text())
    cfg = json.loads((ROOT / "configs/baseline.json").read_text())
    pairs = list_pairs(ROOT / cfg["images"], ROOT / cfg["masks"])
    dev, _ = split_dev_test(pairs, cfg["test_fraction"], cfg["seed"])
    image = load_image(dev[0][0], size=(512, 512))
    truth = load_mask(dev[0][1], size=(512, 512))
    result = pipeline_c(image, config["parameters"])
    s = result["stages"]
    noisy = add_noise(image, "salt_pepper", 0.10, seed=42)
    restored = median_filter(noisy, k=3)
    spectrum = log_spectrum(dft_centered(image))
    filtered_spectrum = log_spectrum(dft_centered(s["frequency_filtered"]))
    norm = lambda a: np.rint(255 * (a - a.min()) / (a.max() - a.min())).astype(np.uint8)
    otsu, _ = otsu_threshold(s["smoothed"])
    panels("input", [("Input photograph", image), ("Reference mask", truth),
                     ("Final mask", s["mask"])])
    panels("restoration", [("Clean image", image), ("Salt & pepper", noisy),
                           ("Median 3x3", restored)])
    panels("frequency", [("Input spectrum", norm(spectrum)),
                         ("Filtered spectrum", norm(filtered_spectrum)),
                         ("Low-pass image", s["frequency_filtered"])])
    panels("thresholds", [("Global 127", global_threshold(s["smoothed"], 127)),
                          ("Otsu", otsu), ("Adaptive Gaussian", s["threshold_mask"])])
    panels("edges", [("Smoothed input", s["smoothed"]),
                     ("Sobel, threshold 90", gradient_edges(s["smoothed"], 90, "sobel")),
                     ("Final mask", s["mask"])])
    panels("morphology", [("Threshold mask", s["threshold_mask"]),
                          ("After closing", s["closed"]), ("Final mask", s["mask"])])
    code_panel("integration", "src/pipeline.py", '    stages = {"input": original}', 7)
    code_panel("frequency", "src/frequency.py", "def butterworth_lowpass", 3)
    code_panel("restoration", "src/restoration.py", "def median_filter", 5)
    code_panel("threshold", "src/segmentation.py", "    if size >= 7:", 9)
    code_panel("otsu", "src/segmentation.py", "    weight0 = hist.cumsum()", 12)
    code_panel("morphology", "src/morphology.py", "def dilate(", 9)
    code_panel("metrics", "src/metrics.py", "    p = np.asarray(pred)", 8)
    code_panel("split", "src/data.py", "def split_dev_test(", 7)
    code_panel("experiment", "experiments/final_ablation.py", "        rows.append({", 10)
    values = {"image": Path(dev[0][0]).name, "iou": iou(s["mask"], truth),
              "area_ratio": float(s["mask"].mean()),
              "noisy_psnr": psnr(image, noisy), "restored_psnr": psnr(image, restored)}
    (OUT / "example_metrics.json").write_text(json.dumps(values, indent=2))
    with tempfile.TemporaryDirectory() as tmp:
        command = [sys.executable, "-m", "src.run_pipeline", str(dev[0][0]),
                   "--config", "configs/final.json", "--output", str(Path(tmp)/"mask.png")]
        run = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
        data = json.loads(run.stdout)
        values["component_count"] = data["component_count"]
        values["processing_seconds"] = data["processing_seconds"]
    (OUT / "example_metrics.json").write_text(json.dumps(values, indent=2))
    result_graphics(image, truth, s["mask"], values)
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
