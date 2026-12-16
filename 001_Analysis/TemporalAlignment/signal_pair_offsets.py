# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Offsets between logged signals that record the same physical motion, per released session.

Vehicle position -> IMU longitudinal acceleration, 
vehicle heading -> IMU yaw rate, 
vehicle speed -> IMU
acceleration (movement files), 
index tip -> cursor (DirectTouch files)
"""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import session_io
from TemporalAlignment.signal_lag import (DT, FS, derivative, dilate, filtered, gradient, lagged_overlap,
                                         pearson_lag, segments)


POSITION_WINDOW, SPEED_WINDOW = 51, 201   # Savitzky-Golay windows (samples)
MOVING_MPS = 1.0
FREEZE_S, FREEZE_PAD_S = 0.5, 1.0         # constant position longer than this is a dropout candidate
RESUME_JUMP_M, RESUME_ROWS = 0.1, 4       # a dropout ends with a position jump
SPEED_HOLD_S = 5.0
CHANGE_EPSILON = 1e-9
LONGITUDINAL_BAND_HZ = (0.05, 0.5)
MIN_LOW_EDGE_CYCLES = 1.5
YAW_LOWPASS_HZ, SPEED_LOWPASS_HZ = 2.0, 0.3
HAND_LOST_PAD_ROWS, HAND_MAX_MPS = 10, 5.0
UPDATE_MIN_MPS, UPDATE_MAX_PERIOD_S = 2.0, 3.0
UPDATE_MIN_ROWS, UPDATE_MIN_INTERVALS = 2000, 50
SPEED_KNOT_TOLERANCE = 1e-4               # |second difference| (km/h) of the released speed at an update
POSITION = ["pos_x_vhcl", "pos_z_vhcl"]
QUATERNION = ["quat_x_vhcl", "quat_y_vhcl", "quat_z_vhcl", "quat_w_vhcl"]
TIP = ["pos_x_hand_index_tip", "pos_y_hand_index_tip", "pos_z_hand_index_tip"]
CURSOR = ["pos_x_cursor", "pos_y_cursor", "pos_z_cursor"]
COLUMNS = ["time_s", *POSITION, *QUATERNION, "vhcl_speed_kmh", "vhcl_x_acc", "vhcl_z_gyro", *TIP, *CURSOR,
           "tracking_state_hand_index_tip"]


def read_aligned(path, columns):
    """Released columns up to the first time step off the 5 ms grid, at most one row may follow it."""
    data = session_io.read_release(path, columns)
    breaks = session_io.grid_breaks(data["time_s"].to_numpy())
    if len(breaks):
        if len(data) - breaks[0] > 1:
            raise ValueError(f"{path.name}: more than one row after a time gap")
        data = data.iloc[:breaks[0]]
    return data


def constant_runs(x, min_samples):
    """Rows of runs of at least min_samples identical finite samples (all channels)."""
    x = x.reshape(len(x), -1)
    finite = np.isfinite(x).all(axis=1)
    same = np.r_[False, finite[1:] & finite[:-1] & (np.abs(np.diff(x, axis=0)) < CHANGE_EPSILON).all(axis=1)]
    runs = np.zeros(len(x), bool)
    for rows in segments(same):
        if rows.stop - rows.start + 1 >= min_samples:
            runs[rows.start - 1:rows.stop] = True
    return runs


def vehicle_motion(x, z):
    """Speed from the vehicle position, excluding position dropouts, and the rows where the vehicle moves."""
    valid = np.isfinite(x) & np.isfinite(z)
    if valid.sum() < POSITION_WINDOW:
        return None
    frozen = np.zeros(len(x), bool)
    for rows in segments(constant_runs(np.c_[x, z], int(np.floor(FREEZE_S / DT)) + 2)):
        last = rows.stop - 1
        after = np.arange(last + 1, min(len(x), last + 1 + RESUME_ROWS))
        after = after[valid[after]]
        if not after.size or np.hypot(x[after] - x[last], z[after] - z[last]).max() > RESUME_JUMP_M:
            frozen[rows] = True
    frozen = dilate(frozen, int(round(FREEZE_PAD_S * FS)))
    vx, valid_x = derivative(x, valid & ~frozen, POSITION_WINDOW)
    vz, valid_z = derivative(z, valid & ~frozen, POSITION_WINDOW)
    speed = np.where(valid_x & valid_z, np.hypot(vx, vz), np.nan)
    return {"speed": speed, "valid": valid_x & valid_z, "moving": speed > MOVING_MPS, "frozen": frozen}


def without_hold(x, z):
    """Position interpolated linearly between its update rows (the last row of each change)."""
    x, z = x.copy(), z.copy()
    valid = np.isfinite(x) & np.isfinite(z)
    changed = np.r_[False, np.hypot(np.diff(x), np.diff(z)) > CHANGE_EPSILON]
    update = changed & ~np.r_[changed[1:], False]
    update[np.flatnonzero(valid)[[0, -1]]] = True
    knots = np.flatnonzero(update & valid)
    rows = np.arange(len(x))
    inside = valid & (rows >= knots[0]) & (rows <= knots[-1])
    x[inside], z[inside] = np.interp(rows[inside], knots, x[knots]), np.interp(rows[inside], knots, z[knots])
    return x, z


def longitudinal(motion, acc_forward, acc_valid):
    """Pose acceleration (derivative of the pose speed) against the forward IMU acceleration, band-passed."""
    acc_pose, valid = derivative(motion["speed"], motion["valid"], POSITION_WINDOW)
    acc_pose, valid = filtered(acc_pose, valid, *LONGITUDINAL_BAND_HZ)
    valid &= motion["moving"]
    result = pearson_lag(acc_pose, acc_forward, valid, acc_valid)
    cycles = (lagged_overlap(valid, acc_valid, result["lag_rows"]) * DT * LONGITUDINAL_BAND_HZ[0]
              if np.isfinite(result["lag_s"]) else 0)
    return result if cycles >= MIN_LOW_EDGE_CYCLES else {key: np.nan for key in result}


def heading(quaternion, invalid):
    """Unwrapped vehicle heading (rad, left turns positive) on each valid segment."""
    norm = np.linalg.norm(quaternion, axis=1)
    valid = np.isfinite(quaternion).all(axis=1) & (norm > 1e-12) & ~invalid
    angle = np.full(len(quaternion), np.nan)
    for rows in segments(valid, 2):
        forward = Rotation.from_quat(quaternion[rows]).apply([0.0, 0.0, 1.0])
        angle[rows] = np.unwrap(-np.arctan2(forward[:, 0], forward[:, 2]))
    return angle, valid


def update_period_ms(x, z, speed_kmh):
    """Mean interval between position updates while driving (the position is held between updates)."""
    driving = np.isfinite(speed_kmh) & (speed_kmh / 3.6 > UPDATE_MIN_MPS)
    position = np.c_[x, z]
    finite = np.isfinite(position).all(axis=1)
    pair = finite & np.r_[False, finite[:-1]]
    active = driving & pair
    if active.sum() < UPDATE_MIN_ROWS:
        return np.nan
    changed = pair & (np.r_[0, np.abs(np.diff(position, axis=0)).max(axis=1)] > CHANGE_EPSILON)
    onsets = np.flatnonzero(changed & ~np.r_[False, changed[:-1]])
    intervals = np.diff(onsets) * DT
    keep = active[onsets[1:]] & active[onsets[:-1]] & (intervals <= UPDATE_MAX_PERIOD_S)
    return 1000 * intervals[keep].mean() if keep.sum() >= UPDATE_MIN_INTERVALS else np.nan


def speed_knot_interval_ms(time_s, speed_kmh):
    """Median interval between the rows where the released speed changes slope (speed updates)."""
    knots = np.flatnonzero(np.abs(np.diff(speed_kmh, 2)) > SPEED_KNOT_TOLERANCE) + 1
    return np.median(np.diff(np.rint(time_s[knots] * 1000))) if len(knots) > 1 else np.nan


def add(row, name, result):
    row |= {f"{name}_{key}": value for key, value in result.items()}


def analyze_session(path):
    key = session_io.session_key(path.stem)
    data = read_aligned(path, COLUMNS)
    row = dict(key)
    if key["movement"] == "Movement":
        x, z = data["pos_x_vhcl"].to_numpy(), data["pos_z_vhcl"].to_numpy()
        speed_kmh = data["vhcl_speed_kmh"].to_numpy()
        acc = -data["vhcl_x_acc"].to_numpy()  # negative raw x is forward acceleration
        motion = vehicle_motion(x, z)
        row["pose_available"] = motion is not None
        if motion:
            acc_band, acc_band_valid = filtered(acc, np.isfinite(acc), *LONGITUDINAL_BAND_HZ)
            add(row, "long", longitudinal(motion, acc_band, acc_band_valid))
            add(row, "long_hold_removed", longitudinal(vehicle_motion(*without_hold(x, z)), acc_band, acc_band_valid))
            angle, angle_valid = heading(data[QUATERNION].to_numpy(), motion["frozen"])
            yaw_rate, valid = derivative(angle, angle_valid, POSITION_WINDOW)
            yaw_rate, valid = filtered(np.degrees(yaw_rate), valid, high_hz=YAW_LOWPASS_HZ)
            gyro, gyro_valid = filtered(data["vhcl_z_gyro"].to_numpy(), np.isfinite(data["vhcl_z_gyro"].to_numpy()),
                                        high_hz=YAW_LOWPASS_HZ)
            add(row, "yaw", pearson_lag(yaw_rate, gyro, valid & motion["moving"], gyro_valid))
            row["position_update_ms"] = update_period_ms(x, z, speed_kmh)
        speed = speed_kmh / 3.6
        hold = constant_runs(speed, int(np.floor(SPEED_HOLD_S / DT)) + 2)
        speed_acc, valid = derivative(speed, np.isfinite(speed) & ~hold, SPEED_WINDOW)
        speed_acc, valid = filtered(speed_acc, valid, high_hz=SPEED_LOWPASS_HZ)
        acc_low, acc_low_valid = filtered(acc, np.isfinite(acc), high_hz=SPEED_LOWPASS_HZ)
        add(row, "speed", pearson_lag(speed_acc, acc_low, valid, acc_low_valid))
        row["speed_knot_ms"] = speed_knot_interval_ms(data["time_s"].to_numpy(), speed_kmh)
    if key["method"] == "DirectTouch":
        tip, cursor = data[TIP].to_numpy(), data[CURSOR].to_numpy()
        tip_velocity, tip_valid = velocity(tip)
        cursor_velocity, cursor_valid = velocity(cursor)
        state = pd.to_numeric(data["tracking_state_hand_index_tip"], errors="coerce").to_numpy()
        tip_valid &= ~dilate(~(state > 0), HAND_LOST_PAD_ROWS)
        tip_valid &= np.linalg.norm(tip_velocity, axis=1) < HAND_MAX_MPS
        cursor_valid &= np.linalg.norm(cursor_velocity, axis=1) < HAND_MAX_MPS
        add(row, "tip_cursor", pearson_lag(tip_velocity, cursor_velocity, tip_valid, cursor_valid))
    return row


def velocity(position):
    """Gradient velocity of every axis, a row is valid only if all three axes are."""
    valid_rows = np.isfinite(position).all(axis=1)
    parts = [gradient(position[:, axis], valid_rows) for axis in range(3)]
    return np.column_stack([part for part, _ in parts]), np.logical_and.reduce([ok for _, ok in parts])
