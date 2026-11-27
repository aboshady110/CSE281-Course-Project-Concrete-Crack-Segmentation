"""Checks for src/frequency.py: hand-worked DFT, filter values and NumPy/OpenCV match."""
import cv2
import numpy as np

from src.frequency import (apply_filter, butterworth_lowpass, dft_centered,
                           distance_grid, gaussian_lowpass, idft, ideal_lowpass)


def test_dft_hand_worked_2x2():
    # F(0,0)=1+2+3+4=10, F(0,1)=1-2+3-4=-2, F(1,0)=1+2-3-4=-4, F(1,1)=1-2-3+4=0
    # fftshift on 2x2 swaps quadrants: [[0, -4], [-2, 10]]
    f = dft_centered(np.array([[1, 2], [3, 4]], dtype=np.uint8))
    assert np.allclose(f.real, [[0, -4], [-2, 10]])
    assert np.allclose(f.imag, 0)


def test_dft_roundtrip():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (16, 20), dtype=np.uint8)
    assert np.allclose(idft(dft_centered(img)), img)


def test_dft_matches_opencv():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (32, 32), dtype=np.uint8)
    cv = cv2.dft(img.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
    cv = np.fft.fftshift(cv[:, :, 0] + 1j * cv[:, :, 1])
    assert np.max(np.abs(dft_centered(img) - cv)) < 1e-2


def test_butterworth_hand_worked():
    # at D = D0 the response is 1 / (1 + 1) = 0.5 for any order
    h = butterworth_lowpass((9, 9), d0=3, n=2)
    assert distance_grid((9, 9))[4, 7] == 3.0
    assert np.isclose(h[4, 7], 0.5)
    assert np.isclose(h[4, 4], 1.0)  # centre passes everything


def test_gaussian_and_ideal_values():
    g = gaussian_lowpass((9, 9), d0=2)
    assert np.isclose(g[4, 6], np.exp(-0.5))  # D = D0 -> exp(-1/2)
    i = ideal_lowpass((9, 9), d0=2)
    assert i[4, 6] == 1.0 and i[4, 7] == 0.0


def test_lowpass_removes_high_frequency_and_keeps_dc():
    img = np.tile(np.array([0, 255], dtype=np.uint8), (16, 8))  # vertical stripes
    out = apply_filter(img, ideal_lowpass(img.shape, d0=2))
    assert out.max() - out.min() <= 1  # stripes (highest frequency) removed
    assert abs(float(out.mean()) - float(img.mean())) < 1.0  # mean (DC) kept
