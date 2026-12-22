"""Evaluate the frozen pipelines on the separately prepared CrackForest dataset."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

from app.demo import ROOT, config, evaluate_item
from experiments.prepare_crackforest import OUT, SOURCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", choices=("regions", "boundaries"), default="regions")
    args = parser.parse_args()
    dataset = OUT if args.reference == "regions" else OUT.with_name("CrackForestBoundaries")
    images = sorted((dataset / "images").glob("*.jpg"))
    if not images:
        raise ValueError("Prepare CrackForest first")
    rows = []
    for image in images:
        mask = dataset / "masks" / f"{image.stem}.png"
        if not mask.exists():
            raise ValueError(f"Missing reference for {image.name}")
        for row in evaluate_item(image.read_bytes(), mask.read_bytes())["pipelines"]:
            rows.append({"image": image.name, **row})
    output = ROOT / "experiments/results" / (
        "external_crackforest" if args.reference == "regions" else "external_crackforest_boundaries")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "pipeline", "seconds", "iou"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"source": SOURCE, "images": len(images),
               "reference": ("groundTruth.Segmentation != 1 (filled crack regions)"
                             if args.reference == "regions" else "groundTruth.Boundaries > 0"),
               "config_sha256": hashlib.sha256((ROOT / "configs/final.json").read_bytes()).hexdigest(),
               "pipelines": {}}
    for name in ("A", "B", "C"):
        subset = [r for r in rows if r["pipeline"] == name]
        summary["pipelines"][name] = {
            "mean_iou": statistics.mean(r["iou"] for r in subset),
            "mean_seconds": statistics.mean(r["seconds"] for r in subset)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
