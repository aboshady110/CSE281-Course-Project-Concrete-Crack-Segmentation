"""Create a captioned Canvas demo from real development and failure outputs."""
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np

from src.data import list_pairs, load_image, split_dev_test
from src.pipeline import pipeline_c


def panel(image, title, subtitle, picture=None):
    """Compose a readable 16:9 demonstration frame."""
    frame = np.full((720, 1280, 3), (245, 247, 245), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (1280, 12), (128, 126, 8), -1)
    cv2.putText(frame, "CSE281  /  CONCRETE CRACK SEGMENTATION", (45, 53),
                cv2.FONT_HERSHEY_SIMPLEX, .75, (128, 126, 8), 2, cv2.LINE_AA)
    cv2.putText(frame, title, (45, 108), cv2.FONT_HERSHEY_SIMPLEX, 1.25,
                (56, 45, 20), 3, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (45, 150), cv2.FONT_HERSHEY_SIMPLEX, .72,
                (85, 75, 65), 2, cv2.LINE_AA)
    if picture is not None:
        if picture.ndim == 2:
            picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
        h, w = picture.shape[:2]
        scale = min(1180 / w, 510 / h)
        picture = cv2.resize(picture, (round(w * scale), round(h * scale)))
        h, w = picture.shape[:2]
        x, y = (1280 - w) // 2, 180 + (510 - h) // 2
        frame[y:y+h, x:x+w] = picture
    return frame


def main():
    """Write a short H.264 demonstration video for the course submission."""
    cfg = json.loads(Path("configs/baseline.json").read_text())
    final = json.loads(Path("configs/final.json").read_text())
    pairs = list_pairs(cfg["images"], cfg["masks"])
    dev, _ = split_dev_test(pairs, cfg["test_fraction"], cfg["seed"])
    image = load_image(dev[0][0], size=tuple(final["image_size"]))
    result = pipeline_c(image, final["parameters"])
    stages = result["stages"]
    mask = stages["mask"] * 255
    comparison = np.hstack([image, mask])
    failure = cv2.imread("experiments/results/final/failure_cases/297.png")
    if failure is None:
        raise ValueError("Missing recorded failure panel")
    frames = [
        (5, panel(image, "Concrete crack segmentation",
                  "Educational prototype | Development example", image)),
        (7, panel(image, "1. Filter and enhance",
                  "Butterworth low-pass, gamma correction and Gaussian smoothing",
                  np.hstack([stages["frequency_filtered"], stages["smoothed"]]))),
        (7, panel(image, "2. Threshold and refine",
                  "Local threshold, closing, hole filling and small-component removal",
                  np.hstack([stages["threshold_mask"] * 255, mask]))),
        (7, panel(image, "3. Inspect the result",
                  f"Crack area: {100 * np.mean(stages['mask']):.2f}% | Input and final mask",
                  comparison)),
        (8, panel(image, "4. Review a failure",
                  "Held-out case 297 | IoU 0.1263 | Faint crack segments are missed",
                  failure)),
        (6, panel(image, "5. Reproduce locally",
                  "Run python -m app.demo or use the CLI in README.md")),
    ]
    target = Path("report/CSE281_Demo.mp4")
    with tempfile.TemporaryDirectory() as tmp:
        raw = str(Path(tmp) / "demo.avi")
        writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"MJPG"), 8, (1280, 720))
        if not writer.isOpened():
            raise RuntimeError("Could not initialize video writer")
        for seconds, frame in frames:
            for _ in range(seconds * 8):
                writer.write(frame)
        writer.release()
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                        "-i", raw, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "22", "-movflags", "+faststart", str(target)], check=True)
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
