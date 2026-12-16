# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Read and resample the vehicle pose and drive signal stream."""

import pandas as pd

from .resampling import TIMESTAMP, clip_to_end, read_stream, resample_stream

DTYPES = {
    "UnixEpoch_ms": "float64",
    "pos_x_vhcl": "float32",
    "pos_y_vhcl": "float32",
    "pos_z_vhcl": "float32",
    "quat_x_vhcl": "float32",
    "quat_y_vhcl": "float32",
    "quat_z_vhcl": "float32",
    "quat_w_vhcl": "float32",
    "vhcl_course_section": "category",
    "vhcl_wheel_angle": "category",
    "vhcl_brake_torque": "category",
    "vhcl_accelerator_pedal": "category",
}
ROTATION = ("quat_x_vhcl", "quat_y_vhcl", "quat_z_vhcl", "quat_w_vhcl")


def resample_data(path, sep, frequency, end_time):
    # The last record of this log is dropped.
    data = read_stream(path, sep, DTYPES).iloc[:-1]

    # Sessions without vehicle pose, e.g. P11 DirectTouch, get an empty stream.
    if data.empty:
        print("UnixEpoch_ms column is empty ? returning empty resampled DataFrame.")
        empty = pd.DataFrame(columns=list(DTYPES))
        empty[TIMESTAMP] = empty[TIMESTAMP].astype("datetime64[ms]")
        return empty

    data = clip_to_end(data, end_time, "DriveLabel")
    return resample_stream(data, frequency, DTYPES, rotations=(ROTATION,))
