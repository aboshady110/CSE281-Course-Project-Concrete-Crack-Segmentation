"""Frequency-domain tools: centred DFT spectrum, inverse DFT and low/high-pass filters.

Filter transfer functions H(u, v) are built on the CENTRED frequency plane, so they
multiply the output of ``dft_centered`` directly.
"""
import numpy as np


def dft_centered(img):
    """2D DFT with the zero frequency moved to the centre (complex array)."""
    return np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))


def log_spectrum(f_centered):
    """Centred log-magnitude spectrum log(1 + |F|), for display."""
    return np.log1p(np.abs(f_centered))


def idft(f_centered):
    """Inverse of ``dft_centered``: returns the real image as float64."""
    return np.real(np.fft.ifft2(np.fft.ifftshift(f_centered)))


def distance_grid(shape):
    """D(u, v): distance of every frequency sample from the centre of the plane."""
    rows, cols = shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def ideal_lowpass(shape, d0):
    """Ideal low-pass: H = 1 if D <= D0 else 0 (sharp cut, causes ringing)."""
    return (distance_grid(shape) <= d0).astype(np.float64)


def butterworth_lowpass(shape, d0, n=2):
    """Butterworth low-pass: H = 1 / (1 + (D / D0)^(2n)); order n sets the sharpness."""
    return 1.0 / (1.0 + (distance_grid(shape) / d0) ** (2 * n))


def gaussian_lowpass(shape, d0):
    """Gaussian low-pass: H = exp(-D^2 / (2 D0^2)); no ringing."""
    d = distance_grid(shape)
    return np.exp(-(d ** 2) / (2.0 * d0 ** 2))


def highpass_from_lowpass(h_low):
    """High-pass filter as 1 - low-pass."""
    return 1.0 - h_low


def apply_filter(img, h):
    """Filter a grayscale image with transfer function ``h``; returns uint8 0-255."""
    out = idft(dft_centered(img) * h)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
