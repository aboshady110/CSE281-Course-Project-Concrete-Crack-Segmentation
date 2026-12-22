"""Prepare the CrackForest academic research dataset from its official archive.

Usage: python -m experiments.prepare_crackforest path/to/CrackForest-source.zip
The segmentation labels contain background 1 and crack regions 2 and above.
"""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/external/CrackForest"
SOURCE = "https://github.com/cuilimeng/CrackForest-dataset"
ARCHIVE = "https://codeload.github.com/cuilimeng/CrackForest-dataset/zip/refs/heads/master"


def prepare_archive(archive, destination=OUT, reference="regions"):
    """Extract matched JPG/annotation pairs without unpacking arbitrary paths."""
    images, masks = destination / "images", destination / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        names = z.namelist()
        annotations = {Path(n).stem: n for n in names
                       if "/groundTruth/" in n and n.endswith(".mat")}
        count = 0
        for name in names:
            if "/image/" not in name or not name.lower().endswith(".jpg"):
                continue
            stem = Path(name).stem
            if not stem.isdigit() or stem not in annotations:
                continue
            annotation = loadmat(BytesIO(z.read(annotations[stem])))["groundTruth"][0, 0]
            gt = (annotation["Segmentation"] != 1 if reference == "regions"
                  else annotation["Boundaries"] > 0)
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            if image is None or gt.shape != image.shape[:2]:
                raise ValueError(f"Image and reference shape mismatch: {stem}")
            (images / f"{stem}.jpg").write_bytes(z.read(name))
            ok, encoded = cv2.imencode(".png", (gt > 0).astype(np.uint8) * 255)
            if not ok:
                raise ValueError(f"Cannot encode reference: {stem}")
            (masks / f"{stem}.png").write_bytes(encoded.tobytes())
            count += 1
    if not count:
        raise ValueError("No matched CrackForest images and references found")
    (destination / "SOURCE.txt").write_text(
        f"CrackForest Dataset\nSource: {SOURCE}\nLicense: non-commercial research only.\n"
        f"Reference masks: {reference}, converted to binary PNG.\n"
        "Citation: Shi et al., Automatic Road Crack Detection Using Random Structured Forests, "
        "IEEE Transactions on Intelligent Transportation Systems, 2016.\n",
        encoding="utf-8")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reference", choices=("regions", "boundaries"), default="regions")
    args = parser.parse_args()
    destination = OUT if args.reference == "regions" else OUT.with_name("CrackForestBoundaries")
    print(f"Prepared {prepare_archive(args.archive, destination, args.reference)} matched pairs in {destination}")
