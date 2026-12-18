"""Convert the published Dataset Ninja Supervisely archive to image/mask pairs.

Usage: python data/import_supervisely.py archive.tar
The original images and reconstructed masks are stored outside Git.
"""
import argparse
import base64
import json
from pathlib import Path
import tarfile
import zlib

import cv2
import numpy as np


def bitmap_mask(annotation):
    """Rasterize crack bitmaps at their original coordinates."""
    height = annotation["size"]["height"]
    width = annotation["size"]["width"]
    mask = np.zeros((height, width), dtype=np.uint8)
    for obj in annotation["objects"]:
        if obj["classTitle"] != "crack":
            continue
        if obj["geometryType"] != "bitmap":
            raise ValueError("Expected bitmap annotations")
        bitmap = obj["bitmap"]
        encoded = zlib.decompress(base64.b64decode(bitmap["data"]))
        pixels = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
        if pixels is None:
            raise ValueError("Invalid bitmap")
        if pixels.ndim == 3 and pixels.shape[2] == 4:
            pixels = pixels[:, :, 3]
        elif pixels.ndim == 3:
            pixels = np.max(pixels, axis=2)
        pixels = (pixels > 0).astype(np.uint8)
        x, y = bitmap["origin"]
        h, w = pixels.shape
        if x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError("Bitmap extends beyond image")
        mask[y:y + h, x:x + w] |= pixels
    return mask


def main():
    """Extract paired images and masks from a Dataset Ninja archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    images = args.output / "images"
    masks = args.output / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive) as archive:
        members = {item.name: item for item in archive.getmembers() if item.isfile()}
        count = 0
        for name, member in members.items():
            if "/ann/" not in name or not name.endswith(".json"):
                continue
            image_name = Path(name).name[:-5]
            prefix = name.split("/ann/", 1)[0]
            image_member = members.get(f"{prefix}/img/{image_name}")
            if image_member is None:
                raise ValueError(f"Missing image {image_name}")
            annotation = json.load(archive.extractfile(member))
            mask = bitmap_mask(annotation)
            encoded_image = archive.extractfile(image_member).read()
            image = cv2.imdecode(np.frombuffer(encoded_image, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Invalid image {image_name}")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
            output_name = f"{Path(image_name).stem}.png"
            if not cv2.imwrite(str(images / output_name), gray):
                raise OSError(f"Could not write image for {image_name}")
            if not cv2.imwrite(str(masks / output_name), mask * 255):
                raise OSError(f"Could not write mask for {image_name}")
            count += 1
    print(f"Imported {count} pairs")


if __name__ == "__main__":
    main()
