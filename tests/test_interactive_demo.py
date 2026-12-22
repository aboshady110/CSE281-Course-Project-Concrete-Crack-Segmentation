"""Verify interactive demo results and lossless round trips."""
import base64
import zlib

import cv2
import numpy as np

from app.demo import compress_image, evaluate_item, process_image
from src.mask_rle import decode
from src.performance import benchmark


def sample():
    image = np.full((80, 90), 175, np.uint8)
    cv2.line(image, (10, 15), (75, 60), 40, 2)
    ok, data = cv2.imencode(".png", image)
    assert ok
    return image, data.tobytes()


def test_lossless_compression_and_sizes():
    _, data = sample()
    result = compress_image(data)
    assert zlib.decompress(base64.b64decode(result["zlib"]["data"])) == data
    for key in ("zlib", "png", "rle_mask"):
        assert result[key]["identical"]
        assert len(base64.b64decode(result[key]["data"])) == result[key]["bytes"]
    assert decode(base64.b64decode(result["rle_mask"]["data"])).shape == (512, 512)


def test_external_evaluation_with_and_without_labels():
    _, data = sample()
    assert all(row["iou"] is None for row in evaluate_item(data)["pipelines"])
    rows = evaluate_item(data, data)["pipelines"]
    assert [row["pipeline"] for row in rows] == ["A", "B", "C"]
    assert all(0 <= row["iou"] <= 1 and row["seconds"] > 0 for row in rows)


def test_reference_benchmark_matches_optimized():
    image, _ = sample()
    params = {"frequency_cutoff": 40, "frequency_order": 2}
    rows = benchmark(image, params, repeats=1)
    assert [row["pipeline"] for row in rows] == ["A", "B", "C"]
    assert all(row["identical_masks"] for row in rows)
    assert all(row["reference_seconds"] > 0 and row["optimized_seconds"] > 0 for row in rows)


def test_image_workspace_shows_all_pipeline_times():
    _, data = sample()
    result = process_image(data)
    assert [row["pipeline"] for row in result["pipelines"]] == ["A", "B", "C"]
    assert "mask" in result["stages"]
