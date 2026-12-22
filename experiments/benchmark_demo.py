"""Save a reproducible timing and compression example for a selected image."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

from app.demo import ROOT, compress_image, config, prepare
from src.performance import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "experiments/results/gui_benchmark.json")
    args = parser.parse_args()
    data = args.image.read_bytes()
    timings = benchmark(prepare(data), config()["parameters"])
    compressed = compress_image(data)
    sizes = {key: ({k: v for k, v in value.items() if k != "data"}
                   if isinstance(value, dict) else value)
             for key, value in compressed.items()}
    result = {"image": args.image.name, "measured_at_utc": datetime.now(timezone.utc).isoformat(),
              "platform": platform.platform(), "python": platform.python_version(),
              "benchmark": timings, "compression": sizes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
