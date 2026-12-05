"""The one ITD function (spec/components/acoustic_table.md section 1). numpy only.

ITD = t_right - t_left in microseconds: positive when the sound reached the LEFT mic first.
"""
import math

import numpy as np

from . import grid


def estimate_itd_us(x_left, x_right, fs_hz, max_lag_us, upsample=16):
    x_left = np.asarray(x_left, dtype=np.float64)
    x_right = np.asarray(x_right, dtype=np.float64)
    if x_left.ndim != 1 or x_right.ndim != 1:
        raise ValueError("inputs must be 1-D")
    if len(x_left) != len(x_right):
        raise ValueError(f"unequal lengths: {len(x_left)} and {len(x_right)}")
    if len(x_left) == 0:
        raise ValueError("empty input")
    if not x_left.any() or not x_right.any():
        raise ValueError("a signal is all zeros")

    n = len(x_left)
    n_fft = 2 * n  # spike choice: zero-pad to twice the length so the correlation does not wrap
    # Cross-spectrum conj(L) * R: its inverse transform peaks at lag = (delay of right relative to left).
    cross = np.fft.rfft(x_right, n_fft) * np.conj(np.fft.rfft(x_left, n_fft))
    mag = np.abs(cross)
    cross = cross / np.maximum(mag, 1e-12 * mag.max())  # PHAT: keep phase, discard magnitude
    n_up = upsample * n_fft
    cc = np.fft.irfft(cross, n_up)  # zero-padded inverse FFT = correlation at fs * upsample
    fs_up = fs_hz * upsample
    max_shift = int(math.floor(max_lag_us * 1e-6 * fs_up + 1e-9))
    max_shift = min(max_shift, n_up // 2 - 1)
    lags = np.arange(-max_shift, max_shift + 1)
    seg = cc[lags]  # negative lags wrap to the end of the array
    i = int(np.argmax(seg))  # largest POSITIVE value, never the largest absolute value
    lag = int(lags[i])
    # Parabola through the peak and its two neighbours (taken from the full correlation,
    # so a peak at the edge of the search range still has two neighbours).
    y0, y1, y2 = cc[lag - 1], cc[lag], cc[(lag + 1) % n_up]
    denom = y0 - 2.0 * y1 + y2
    offset = 0.5 * (y0 - y2) / denom if denom < 0 else 0.0
    offset = min(0.5, max(-0.5, offset))
    return float((lag + offset) / fs_up * 1e6)


def formula_itd_us(source_idx, heading_idx, mic_spacing_m, speed_of_sound_m_s, *, n=40):
    """(b/c) * sin(phi) in microseconds; phi > 0 (source on the left) gives a positive ITD."""
    phi = grid.relative_angle_rad(source_idx, heading_idx, n=n)
    return mic_spacing_m / speed_of_sound_m_s * math.sin(phi) * 1e6
