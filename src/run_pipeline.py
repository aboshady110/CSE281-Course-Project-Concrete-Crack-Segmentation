"""Single-image command-line interface for the configured classical pipeline."""
import argparse
import json
import time
from pathlib import Path

import cv2

from src.data import load_image
from src.pipeline import load_pipeline_config, run_pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="input image file")
    parser.add_argument("--config", type=Path,
                        default=Path("configs/final.json"))
    parser.add_argument("--output", type=Path, default=Path("crack_mask.png"))
    parser.add_argument("--stages-dir", type=Path,
                        help="optional directory for intermediate grayscale stages")
    args = parser.parse_args(argv)

    config = load_pipeline_config(args.config)
    image_size = tuple(config.get("image_size", [512, 512]))
    gray = load_image(args.image, gray=True, size=image_size)
    start = time.perf_counter()
    result = run_pipeline(gray, config.get("pipeline", "C"),
                          config.get("parameters", {}))
    elapsed = time.perf_counter() - start

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), result["mask"] * 255):
        raise OSError(f"could not write output mask: {args.output}")
    if args.stages_dir:
        args.stages_dir.mkdir(parents=True, exist_ok=True)
        for name, stage in result["stages"].items():
            path = args.stages_dir / f"{name}.png"
            values = stage * 255 if name in ("mask", "threshold_mask", "closed", "filled") else stage
            if not cv2.imwrite(str(path), values):
                raise OSError(f"could not write stage image: {path}")

    print(json.dumps({"input": str(args.image), "output_mask": str(args.output),
                      "pipeline": config.get("pipeline", "C"),
                      "area_ratio": result["area_ratio"],
                      "crack_pixels": result["crack_pixels"],
                      "component_count": result["component_count"],
                      "processing_seconds": elapsed,
                      "stage_seconds": result["stage_seconds"]}, indent=2))
    return result


if __name__ == "__main__":
    main()
