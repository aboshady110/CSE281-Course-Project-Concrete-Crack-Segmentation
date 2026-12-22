"""Local interactive demo for the frozen crack-segmentation pipelines."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import time
import zlib

import cv2
import numpy as np

from src.mask_rle import decode as decode_rle, encode as encode_rle
from src.metrics import iou
from src.performance import benchmark, reference_pipeline
from src.pipeline import load_pipeline_config, run_pipeline

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 12 * 1024 * 1024
EXTERNAL = ROOT / "data/external/CrackForest"


def config():
    return load_pipeline_config(ROOT / "configs/final.json")


def decode_image(data, grayscale=True):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Select a readable image smaller than 12 MB")
    image = cv2.imdecode(np.frombuffer(data, np.uint8),
                         cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Please select a readable image")
    return image


def prepare(data):
    image = decode_image(data)
    return cv2.resize(image, tuple(config()["image_size"]), interpolation=cv2.INTER_AREA)


def png_data(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def process_image(data, optimized=False):
    """Process all three pipelines and return stages and measured times."""
    image = prepare(data)
    cfg = config()
    results, final = [], None
    for name in ("A", "B", "C"):
        start = time.perf_counter()
        result = (run_pipeline(image, name, cfg["parameters"]) if optimized
                  else reference_pipeline(image, name, cfg["parameters"]))
        elapsed = time.perf_counter() - start
        results.append({"pipeline": name, "seconds": elapsed,
                        "area_ratio": result["area_ratio"],
                        "component_count": result["component_count"]})
        if name == cfg["pipeline"]:
            final = result
    stages = {}
    for name, stage in final["stages"].items():
        if name in ("threshold_mask", "closed", "filled", "mask"):
            stage = stage * 255
        stages[name] = png_data(stage)
    return {"mode": "optimized" if optimized else "reference",
            "stages": stages, "pipelines": results, "area_ratio": final["area_ratio"],
            "component_count": final["component_count"], "seconds": results[-1]["seconds"]}


def compress_image(data):
    """Compress original bytes, pixels as PNG, and the final binary mask."""
    original = decode_image(data, grayscale=False)
    compressed = zlib.compress(data, level=9)
    restored = zlib.decompress(compressed) == data
    ok, png = cv2.imencode(".png", original, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise ValueError("PNG encoding failed")
    png_equal = np.array_equal(cv2.imdecode(png, cv2.IMREAD_UNCHANGED), original)
    cfg = config()
    mask = run_pipeline(prepare(data), cfg["pipeline"], cfg["parameters"])["mask"]
    rle = encode_rle(mask)
    return {
        "original_bytes": len(data),
        "zlib": {"bytes": len(compressed), "identical": restored,
                 "data": base64.b64encode(compressed).decode("ascii")},
        "png": {"bytes": png.nbytes, "identical": bool(png_equal),
                "data": base64.b64encode(png).decode("ascii")},
        "rle_mask": {"bytes": len(rle), "raw_bytes": mask.nbytes,
                     "identical": bool(np.array_equal(decode_rle(rle), mask)),
                     "data": base64.b64encode(rle).decode("ascii")}
    }


def evaluate_item(data, mask_data=None):
    """Evaluate one external image with frozen settings, optionally against a mask."""
    image = prepare(data)
    truth = None
    if mask_data is not None:
        truth = decode_image(mask_data)
        truth = (cv2.resize(truth, tuple(config()["image_size"]),
                            interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    cfg = config()
    rows = []
    for name in ("A", "B", "C"):
        start = time.perf_counter()
        mask = run_pipeline(image, name, cfg["parameters"])["mask"]
        seconds = time.perf_counter() - start
        rows.append({"pipeline": name, "seconds": seconds,
                     "iou": iou(mask, truth) if truth is not None else None})
    return {"pipelines": rows}


class Handler(BaseHTTPRequestHandler):
    """Serve the local page and process requests in memory."""

    def send_body(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/external-list":
            names = [p.stem for p in sorted((EXTERNAL / "images").glob("*.jpg"))
                     if re.fullmatch(r"\d{3}", p.stem)
                     and (EXTERNAL / "masks" / f"{p.stem}.png").is_file()]
            self.send_body(200, "application/json", json.dumps({"names": names}).encode())
            return
        if self.path != "/":
            self.send_body(404, "text/plain", b"Not found")
            return
        self.send_body(200, "text/html; charset=utf-8", (ROOT / "app/index.html").read_bytes())

    def do_POST(self):
        if self.path not in ("/process", "/process-optimized", "/optimize", "/benchmark",
                             "/compress", "/evaluate", "/external-evaluate"):
            self.send_body(404, "text/plain", b"Not found")
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            limit = (2 * MAX_BYTES * 4 // 3 + 4096 if self.path == "/evaluate"
                     else 128 if self.path == "/external-evaluate" else MAX_BYTES)
            if not 0 < size <= limit:
                raise ValueError("Request exceeds the allowed size")
            data = self.rfile.read(size)
            if self.path == "/process":
                result = process_image(data)
            elif self.path == "/process-optimized":
                result = process_image(data, optimized=True)
            elif self.path == "/optimize":
                rows = benchmark(prepare(data), config()["parameters"])
                verified = all(row["identical_masks"] for row in rows)
                result = {"pipelines": rows, "activated": verified,
                          "workspace": process_image(data, optimized=True) if verified else None}
            elif self.path == "/benchmark":
                result = {"pipelines": benchmark(prepare(data), config()["parameters"])}
            elif self.path == "/compress":
                result = compress_image(data)
            elif self.path == "/external-evaluate":
                name = json.loads(data)["name"]
                if not isinstance(name, str) or not re.fullmatch(r"\d{3}", name):
                    raise ValueError("Invalid dataset image name")
                image = EXTERNAL / "images" / f"{name}.jpg"
                mask = EXTERNAL / "masks" / f"{name}.png"
                if not image.is_file() or not mask.is_file():
                    raise ValueError("External dataset pair not found")
                result = evaluate_item(image.read_bytes(), mask.read_bytes())
            else:
                payload = json.loads(data)
                image = base64.b64decode(payload["image"], validate=True)
                mask = (base64.b64decode(payload["mask"], validate=True)
                        if payload.get("mask") else None)
                result = evaluate_item(image, mask)
            self.send_body(200, "application/json", json.dumps(result).encode())
        except (ValueError, KeyError, TypeError, OSError, cv2.error) as error:
            self.send_body(400, "application/json", json.dumps({"error": str(error)}).encode())


def main():
    import argparse
    import webbrowser

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="Open the local demo in a browser")
    args = parser.parse_args()
    print("Open http://127.0.0.1:8000 in your browser. Press Ctrl+C to stop.")
    with ThreadingHTTPServer(("127.0.0.1", 8000), Handler) as server:
        if args.open:
            webbrowser.open("http://127.0.0.1:8000")
        server.serve_forever()


if __name__ == "__main__":
    main()
