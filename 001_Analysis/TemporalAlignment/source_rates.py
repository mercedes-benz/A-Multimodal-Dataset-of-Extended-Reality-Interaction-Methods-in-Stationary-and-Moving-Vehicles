# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Update rates from the raw logs before resampling to 200 Hz.
Vehicle position and speed update rates are estimated separately from the synchronized release.
"""

import numpy as np

import session_io


JUMP_MS = 60000  # sensor clock steps above this are clock jumps


def host_rate_hz(raw_root, session, stream, start, end):
    stamps = session_io.read_log(session_io.raw_log(raw_root, session, stream), ["UnixEpoch_ms"])["UnixEpoch_ms"]
    stamps = stamps[stamps.between(start, end)].to_numpy()
    return 1000 * (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else np.nan


def sensor_rate_hz(raw_root, session, start, end):
    """IMU rate from its own sensor clock, steps next to a backward step or above 60 s are clock jumps."""
    imu = session_io.read_log(session_io.raw_log(raw_root, session, "vhcl_imu_acc"),
                                 ["UnixEpoch_ms", "timestamp_sensor_sec"])
    sensor_ms = 1000 * imu.loc[imu["UnixEpoch_ms"].between(start, end), "timestamp_sensor_sec"].dropna().to_numpy()
    steps = np.diff(sensor_ms)
    backward = steps < 0
    jump = backward | np.r_[False, backward[:-1]] | np.r_[backward[1:], False] | (steps > JUMP_MS)
    return 1000 * (~jump).sum() / steps[~jump].sum()


def analyze_session(raw_root, session):
    start, end = session_io.task_window(raw_root, session)
    rates = {stream: host_rate_hz(raw_root, session, stream, start, end)
             for stream in ("vhcl_drive_labels", "hand_index_tip", "fitts_data")}
    return {"session": session, **{f"{stream}_hz": rate for stream, rate in rates.items()},
            "imu_sensor_hz": sensor_rate_hz(raw_root, session, start, end)}
