"""Check lossless mask compression and malformed input handling."""
import numpy as np
import pytest

from src.mask_rle import decode, encode


@pytest.mark.parametrize('mask', [np.zeros((3, 4), np.uint8),
                                 np.ones((3, 4), np.uint8),
                                 np.array([[0, 1, 1], [0, 0, 1]], np.uint8)])
def test_round_trip(mask):
    """Decode exactly the original binary pixels."""
    assert np.array_equal(decode(encode(mask)), mask)


def test_invalid():
    """Reject nonbinary data and truncated streams."""
    with pytest.raises(ValueError):
        encode(np.array([[2]]))
    with pytest.raises(ValueError):
        decode(encode(np.array([[1]]))[:-1])
