"""The reference and optimized workspaces must agree on the final masks."""
import cv2
import numpy as np

from app.demo import process_image
from src.performance import reference_pipeline
from src.pipeline import run_pipeline


def test_reference_and_optimized_modes():
    image = np.full((96, 96), 170, np.uint8)
    cv2.line(image, (10, 20), (80, 70), 35, 2)
    parameters = {"frequency_cutoff": 40, "frequency_order": 2}
    for name in ("A", "B", "C"):
        ref = reference_pipeline(image, name, parameters)
        fast = run_pipeline(image, name, parameters)
        np.testing.assert_array_equal(ref["mask"], fast["mask"])
        assert ref["component_count"] == fast["component_count"]
    ok, data = cv2.imencode(".png", image)
    assert ok
    assert process_image(data.tobytes())["mode"] == "reference"
    assert process_image(data.tobytes(), optimized=True)["mode"] == "optimized"
