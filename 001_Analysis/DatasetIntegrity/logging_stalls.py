# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Logging stalls: intervals in which none of the raw logs written once per Unity frame received a row.

The released files bridge such intervals by interpolation and forward fill without marking them, so stalls can only be
told apart from slow but regular sampling in the raw logs.
"""

import numpy as np

import session_io
from dataset_config import GRID_STEP_MS


FRAME_STREAMS = ("hand_index_tip", "hand_palm", "head_pose", "fitts_data", "vhcl_drive_labels")
OTHER_STREAMS = ("eye_gaze", "vhcl_speed", "vhcl_imu_acc", "vhcl_imu_gyro")
STALL_S = 1.0  # an interval without any frame log row above this is a stall


def log_stamps(raw_root, session, stream):
    stamps = session_io.read_log(session_io.raw_log(raw_root, session, stream), ["UnixEpoch_ms"])["UnixEpoch_ms"]
    return np.sort(stamps.dropna().to_numpy())


def release_origin_ms(tip_stamps):
    """Unix ms of time_s = 0. The main grid starts at the 5 ms bin of the first index tip row (timestamps truncated to
    whole ms), and the synchronization drops its first row."""
    return (np.floor(tip_stamps[0]) // GRID_STEP_MS + 1) * GRID_STEP_MS


def overlapping_gap_s(stamps, start, end):
    """Longest interval between consecutive rows of a log that overlaps (start, end)."""
    first = max(np.searchsorted(stamps, start, "right") - 1, 0)
    last = min(np.searchsorted(stamps, end, "left"), len(stamps) - 1)
    steps = np.diff(stamps[first:last + 1])
    return steps.max() / 1000 if steps.size else np.nan


def analyze_session(raw_root, path):
    """Longest interval without a frame log row that leaves released rows unsampled, and the logs written meanwhile."""
    session = path.stem
    time_ms = np.rint(session_io.read_release(path, ["time_s"])["time_s"].to_numpy() * 1000)
    logs = {stream: log_stamps(raw_root, session, stream) for stream in FRAME_STREAMS + OTHER_STREAMS}
    origin = release_origin_ms(logs["hand_index_tip"])
    frames = np.unique(np.concatenate([logs[stream] for stream in FRAME_STREAMS]))
    bins = np.floor(frames) // GRID_STEP_MS * GRID_STEP_MS - origin
    rows = np.searchsorted(time_ms, bins[1:], "left") - np.searchsorted(time_ms, bins[:-1], "right")
    gaps = np.where(rows > 0, np.diff(frames), 0)
    i = int(np.argmax(gaps))
    start, end = frames[i], frames[i + 1]
    return {**session_io.session_key(session),
            "frame_gap_s": gaps[i] / 1000,
            "frame_gap_start_s": (start - origin) / 1000,
            "frame_gap_end_s": (end - origin) / 1000,
            "frame_gap_rows": int(rows[i]),
            **{f"{stream}_gap_s": overlapping_gap_s(logs[stream], start, end) for stream in OTHER_STREAMS},
            "stalls": int((gaps > STALL_S * 1000).sum())}
