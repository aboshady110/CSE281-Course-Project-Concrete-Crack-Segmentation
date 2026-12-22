"""Local browser demo for the frozen crack segmentation pipeline."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time

import cv2
import numpy as np

from src.pipeline import load_pipeline_config, run_pipeline

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 12 * 1024 * 1024


def png_data(image):
    """Return a PNG image as a browser data URL."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def process_image(data):
    """Decode an uploaded image and return the frozen pipeline outputs."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Please select a readable image")
    config = load_pipeline_config(ROOT / "configs/final.json")
    image = cv2.resize(image, tuple(config["image_size"]), interpolation=cv2.INTER_AREA)
    start = time.perf_counter()
    result = run_pipeline(image, config["pipeline"], config["parameters"])
    elapsed = time.perf_counter() - start
    stages = {}
    for name, stage in result["stages"].items():
        if name in ("threshold_mask", "closed", "filled", "mask"):
            stage = stage * 255
        stages[name] = png_data(stage)
    return {"stages": stages, "area_ratio": result["area_ratio"],
            "component_count": result["component_count"], "seconds": elapsed}


class Handler(BaseHTTPRequestHandler):
    """Serve the local page and process image requests in memory."""

    def send_body(self, status, content_type, body):
        """Send a response with an explicit content type and length."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        """Serve the demo page."""
        if self.path != "/":
            self.send_body(404, "text/plain", b"Not found")
            return
        self.send_body(200, "text/html; charset=utf-8", (ROOT / "app/index.html").read_bytes())

    def do_POST(self):
        """Accept a raw image body on the processing endpoint."""
        if self.path != "/process":
            self.send_body(404, "text/plain", b"Not found")
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES:
                raise ValueError("Image must be smaller than 12 MB")
            result = process_image(self.rfile.read(size))
            self.send_body(200, "application/json", json.dumps(result).encode())
        except (ValueError, cv2.error) as error:
            self.send_body(400, "application/json", json.dumps({"error": str(error)}).encode())


def main():
    """Start the demo on the local interface."""
    print("Open http://127.0.0.1:8000 in your browser. Press Ctrl+C to stop.")
    with ThreadingHTTPServer(("127.0.0.1", 8000), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
