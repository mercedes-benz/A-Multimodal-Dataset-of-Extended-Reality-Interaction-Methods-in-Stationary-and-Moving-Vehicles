# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Read, resample, and merge the vehicle accelerometer and gyroscope streams."""

import pandas as pd

from .resampling import TIMESTAMP, read_clipped, resample_stream

ACCEL_DTYPES = {
    "UnixEpoch_ms": "float64",
    "vhcl_x_acc": "float32",
    "vhcl_y_acc": "float32",
    "vhcl_z_acc": "float32",
}
GYRO_DTYPES = {
    "UnixEpoch_ms": "float64",
    "vhcl_x_gyro": "float32",
    "vhcl_y_gyro": "float32",
    "vhcl_z_gyro": "float32",
}


def resample_data(accel_path, gyro_path, sep, frequency, end_time):
    accel = read_clipped(accel_path, sep, ACCEL_DTYPES, end_time, "Acc")
    accel = resample_stream(accel, frequency, ACCEL_DTYPES)
    gyro = read_clipped(gyro_path, sep, GYRO_DTYPES, end_time, "Gyro")
    gyro = resample_stream(gyro, frequency, GYRO_DTYPES)
    return pd.merge_asof(accel, gyro, on=TIMESTAMP, direction="nearest")
