# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Magnitudes of the known file-level issues: missing eye data, trailing speed holds, and headset pose steps."""

import numpy as np
from scipy import ndimage

import session_io
from dataset_config import GRID_STEP_MS, GRID_STEP_S


HOLD_MS = 5000               # constant speed for longer than this is a hold
POSE_TOLERANCE_M = 1e-6      # vehicle position unchanged across a hold
MOVING_DISPLACEMENT_M = 1.0  # vehicle moved during a hold
STOP_KMH, DROPOUT_KMH = 1.0, 3.0
STILL_G, MOVING_G = 0.01, 0.04
STEP_SPEED_MPS = 10.0        # headset position step between two rows
STEP_WINDOW_ROWS = 20        # +-100 ms around a step


def analyze_session(path):
    data = session_io.read_release(path)
    return {**session_io.session_key(path.stem), **eye_data(data), **trailing_hold(data), **pose_steps(data)}


def eye_data(data):
    eye = data[session_io.eye_columns(data)]
    gaze = data["CombinedGazeForward_x"].notna().to_numpy()
    lead = int(np.argmax(gaze)) if gaze.any() else len(data)
    zero = data["GazeStatus"].eq(0).to_numpy()
    _, zero_lengths = session_io.run_lengths(zero[lead:])
    empty = np.flatnonzero(eye.isna().any(axis=1).to_numpy())
    return {"eye_leading_empty_s": lead * GRID_STEP_S,
            "eye_empty_rows_after_lead": int(eye.iloc[lead:].isna().any(axis=1).sum()),
            "eye_last_empty_end_s": (empty[-1] + 1) * GRID_STEP_S if empty.size else 0.0,
            "gaze_status_zero_rows": int(zero.sum()),
            "gaze_status_zero_after_lead_s": zero[lead:].sum() * GRID_STEP_S,
            "gaze_status_zero_longest_after_lead_s": zero_lengths.max(initial=0) * GRID_STEP_S}


def is_moving(position, held_kmh, rms_g, first, last):
    """Vehicle moving across a hold: position first, then the held speed, then horizontal IMU activity."""
    start, end = position[first, [0, 2]], position[last, [0, 2]]
    window = position[first:last + 1]
    frozen = np.isfinite(window).all() and np.abs(window - window[0]).max() <= POSE_TOLERANCE_M
    if np.isfinite(start).all() and np.isfinite(end).all() and not (frozen and held_kmh >= STOP_KMH):
        return np.hypot(*(end - start)) > MOVING_DISPLACEMENT_M
    if held_kmh >= DROPOUT_KMH or held_kmh < STOP_KMH:
        return held_kmh >= DROPOUT_KMH
    if rms_g is not None and (rms_g > MOVING_G or rms_g < STILL_G):
        return rms_g > MOVING_G
    return None


def trailing_hold(data):
    """Run of one speed value that reaches the last speed row, if longer than 5 s while the vehicle moves."""
    speed = data["vhcl_speed_kmh"].to_numpy()
    hold = {"rows": len(speed), "trailing_hold_s": 0.0, "trailing_hold_kmh": np.nan}
    finite = np.flatnonzero(np.isfinite(speed))
    if not finite.size:
        return hold
    last = finite[-1]
    first = np.flatnonzero(speed[:last] != speed[last]).max(initial=-1) + 1
    if (last - first + 1) * GRID_STEP_MS <= HOLD_MS:
        return hold
    position = data[["pos_x_vhcl", "pos_y_vhcl", "pos_z_vhcl"]].to_numpy()
    acc = data[["vhcl_x_acc", "vhcl_y_acc", "vhcl_z_acc"]].to_numpy()
    vertical = np.argmin(np.abs(np.abs(np.nanmedian(acc, axis=0)) - 1))
    window = acc[first:last + 1][:, [axis for axis in range(3) if axis != vertical]]
    window = window[np.isfinite(window).all(axis=1)]
    rms = np.sqrt(np.mean(np.sum((window - window.mean(axis=0)) ** 2, axis=1))) if len(window) >= 10 else None
    if is_moving(position, speed[first], rms, first, min(last + 1, len(speed) - 1)):
        hold |= {"trailing_hold_s": (last - first + 1) * GRID_STEP_S, "trailing_hold_kmh": speed[first]}
    return hold


def pose_steps(data):
    """Head and HMD position steps faster than 10 m/s between two rows, and the rows within +-100 ms."""
    out = {}
    for name, columns in (("head", ["pos_x_head_pose", "pos_y_head_pose", "pos_z_head_pose"]),
                          ("hmd", ["HMDPosition_World_x", "HMDPosition_World_y", "HMDPosition_World_z"])):
        step = np.linalg.norm(np.diff(data[columns].to_numpy(), axis=0), axis=1)
        jumps = np.r_[False, step / GRID_STEP_S > STEP_SPEED_MPS]
        sizes = step[jumps[1:]]
        window = ndimage.binary_dilation(jumps, np.ones(2 * STEP_WINDOW_ROWS + 1, bool))
        out |= {f"{name}_steps": int(jumps.sum()), f"{name}_step_window_rows": int(window.sum()),
                f"{name}_step_min_m": sizes.min() if sizes.size else np.nan,
                f"{name}_step_max_m": sizes.max() if sizes.size else np.nan}
    return out
