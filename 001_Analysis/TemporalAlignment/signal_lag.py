# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Segment-wise filters and the lag of the highest Pearson correlation between two signals.

Filters run separately on each contiguous valid segment, so no gap is bridged. After zero-phase filtering,  the segment edges are excluded until at most 0.1% of the filter's impulse-response energy remains.
"""

from functools import cache

import numpy as np
from scipy import ndimage, signal

from dataset_config import GRID_RATE_HZ


FS = GRID_RATE_HZ
DT = 1 / FS
ORDER = 2
TAIL_ENERGY = 1e-3
IMPULSE_S = 300
MAX_LAG = int(5.0 * FS)   # +-5 s
MIN_PAIRS = 2000          # paired valid samples needed at a lag


def segments(valid, min_length=1):
    labels, _ = ndimage.label(valid)
    return [rows for (rows,) in ndimage.find_objects(labels) if rows.stop - rows.start >= min_length]


def longest_run(valid):
    return max((rows.stop - rows.start for rows in segments(valid)), default=0)


def dilate(mask, rows):
    return ndimage.binary_dilation(mask, np.ones(2 * rows + 1, bool)) if rows and mask.any() else mask.copy()


def per_segment(x, valid, function, trim, min_length):
    """Apply a function to each valid segment; its first and last trim samples become invalid."""
    out = np.full(len(x), np.nan)
    out_valid = np.zeros(len(x), bool)
    for rows in segments(valid & np.isfinite(x), min_length):
        out[rows] = function(x[rows])
        out_valid[rows.start + trim:rows.stop - trim] = True
    return out, out_valid


@cache
def butterworth(low_hz=None, high_hz=None):
    """Second-order sections and edge trim of a low-pass (high_hz) or band-pass (low_hz, high_hz) filter."""
    sos = (signal.butter(ORDER, [low_hz, high_hz], btype="band", fs=FS, output="sos") if low_hz else
           signal.butter(ORDER, high_hz, btype="low", fs=FS, output="sos"))
    impulse = np.zeros(int(IMPULSE_S * FS))
    impulse[0] = 1
    energy = signal.sosfilt(sos, impulse) ** 2
    tail = np.cumsum(energy[::-1])[::-1]
    return sos, int(np.argmax(tail <= TAIL_ENERGY * tail[0]))


def filtered(x, valid, low_hz=None, high_hz=None):
    sos, trim = butterworth(low_hz, high_hz)
    return per_segment(x, valid, lambda part: signal.sosfiltfilt(sos, part), trim, 2 * trim + 3)


def derivative(x, valid, window, delta=DT):
    """Savitzky-Golay first derivative (second-order polynomial)."""
    return per_segment(x, valid, lambda part: signal.savgol_filter(part, window, 2, deriv=1, delta=delta),
                       window // 2, window)


def gradient(x, valid):
    return per_segment(x, valid, lambda part: np.gradient(part, DT), 1, 3)


def pearson_lag(a, b, valid_a, valid_b):
    """Pearson r of a[t] and b[t + k] for every lag k within +-5 s, positive lags mean that B lags A.

    Channels of multi-channel signals are centered separately and pooled. The lag of the highest r is
    refined by a parabola through its neighbours. A peak at the edge of the valid lags is a boundary peak.
    """
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    valid_a = valid_a & np.isfinite(a).all(axis=1)
    valid_b = valid_b & np.isfinite(b).all(axis=1)
    lags = signal.correlation_lags(len(a), len(b))
    keep = np.abs(lags) <= MAX_LAG

    def lagged_sum(y, x):
        """sum over t of x[t] * y[t + k] for every kept lag k."""
        return signal.correlate(y, x, mode="full")[keep]

    mask_a, mask_b = valid_a.astype(float), valid_b.astype(float)
    pairs = np.rint(np.maximum(lagged_sum(mask_b, mask_a), 0))
    n = np.where(pairs > 0, pairs, 1)
    products = squares_a = squares_b = 0
    for channel in range(a.shape[1]):
        xa = np.where(valid_a, a[:, channel] - a[valid_a, channel].mean(), 0)
        yb = np.where(valid_b, b[:, channel] - b[valid_b, channel].mean(), 0)
        sum_a, sum_b = lagged_sum(mask_b, xa), lagged_sum(yb, mask_a)
        products = products + lagged_sum(yb, xa) - sum_a * sum_b / n
        squares_a = squares_a + lagged_sum(mask_b, xa * xa) - sum_a ** 2 / n
        squares_b = squares_b + lagged_sum(yb * yb, mask_a) - sum_b ** 2 / n
    scale = np.sqrt(np.maximum(squares_a, 0) * np.maximum(squares_b, 0))
    usable = (pairs >= MIN_PAIRS) & (scale > 0)
    r = np.full(len(scale), np.nan)
    r[usable] = np.clip(products[usable] / scale[usable], -1, 1)
    if not usable.any():
        return {"lag_s": np.nan, "lag_rows": np.nan, "r_peak": np.nan, "r_zero": np.nan, "at_boundary": np.nan}
    peak = int(np.nanargmax(r))
    inside = 0 < peak < len(r) - 1 and np.isfinite(r[peak - 1:peak + 2]).all()
    shift = 0.0
    if inside:
        before, top, after = r[peak - 1:peak + 2]
        curvature = before + after - 2 * top
        if curvature < 0:
            shift = float(np.clip((before - after) / (2 * curvature), -0.5, 0.5))
    lag = lags[keep]
    return {"lag_s": (lag[peak] + shift) * DT, "lag_rows": int(lag[peak]), "r_peak": r[peak],
            "r_zero": r[lag == 0][0], "at_boundary": not inside}


def lagged_overlap(valid_a, valid_b, lag_rows):
    """Longest run of rows that are valid in A and, shifted by the lag, in B."""
    n = len(valid_a)
    if lag_rows >= 0:
        return longest_run(valid_a[:n - lag_rows] & valid_b[lag_rows:])
    return longest_run(valid_a[-lag_rows:] & valid_b[:n + lag_rows])
