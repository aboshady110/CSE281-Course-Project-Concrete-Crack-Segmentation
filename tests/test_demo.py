"""Check the local demo against the frozen pipeline."""
import cv2
import numpy as np
import pytest

from app.demo import process_image


def test_demo_returns_stages_and_measurements():
    """A generated image is processed without requiring the dataset."""
    image = np.full((64, 64), 170, dtype=np.uint8)
    cv2.line(image, (8, 12), (55, 48), 35, 2)
    ok, data = cv2.imencode(".png", image)
    assert ok
    result = process_image(data.tobytes())
    assert {"input", "threshold_mask", "mask"} <= result["stages"].keys()
    assert result["stages"]["mask"].startswith("data:image/png;base64,")
    assert 0 <= result["area_ratio"] <= 1


def test_demo_rejects_invalid_image():
    """Unreadable input produces a clear error."""
    with pytest.raises((ValueError, cv2.error)):
        process_image(b"not an image")
