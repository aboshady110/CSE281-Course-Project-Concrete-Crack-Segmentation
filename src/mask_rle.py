"""Lossless run-length encoding for binary masks in row-major order.

The header contains two unsigned 32-bit dimensions. Each run contains a
one-byte value and an unsigned 32-bit length, all little endian.
"""
import struct

import numpy as np

HEADER = struct.Struct('<4sII')
RUN = struct.Struct('<BI')
MAGIC = b'CRLE'


def encode(mask):
    """Encode a nonempty two-dimensional binary mask as bytes."""
    a = np.asarray(mask)
    if a.ndim != 2 or not a.size or not np.all((a == 0) | (a == 1)):
        raise ValueError('expected a nonempty 2-D binary mask')
    flat = a.astype(np.uint8).ravel()
    starts = np.r_[0, np.flatnonzero(flat[1:] != flat[:-1]) + 1]
    lengths = np.diff(np.r_[starts, flat.size])
    if lengths.max() > 0xffffffff:
        raise ValueError('run exceeds format limit')
    return HEADER.pack(MAGIC, *a.shape) + b''.join(
        RUN.pack(int(flat[i]), int(n)) for i, n in zip(starts, lengths))


def decode(data):
    """Decode and validate an encoded mask."""
    if len(data) < HEADER.size or (len(data) - HEADER.size) % RUN.size:
        raise ValueError('invalid encoded length')
    magic, h, w = HEADER.unpack_from(data)
    if magic != MAGIC or not h or not w:
        raise ValueError('invalid header')
    runs = list(RUN.iter_unpack(data[HEADER.size:]))
    if any(v > 1 or n == 0 for v, n in runs) or sum(n for _, n in runs) != h * w:
        raise ValueError('invalid runs')
    return np.repeat(np.array([v for v, _ in runs], dtype=np.uint8),
                     [n for _, n in runs]).reshape(h, w)
