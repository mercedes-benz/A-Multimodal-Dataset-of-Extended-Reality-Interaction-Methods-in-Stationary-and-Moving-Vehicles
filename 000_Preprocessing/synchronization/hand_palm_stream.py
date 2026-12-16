# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Read and resample the palm stream."""

from .resampling import read_clipped, resample_stream

DTYPES = {
    "UnixEpoch_ms": "float64",
    "tracking_state_hand_palm": "category",
    "pos_x_hand_palm": "float32",
    "pos_y_hand_palm": "float32",
    "pos_z_hand_palm": "float32",
    "quat_x_hand_palm": "float32",
    "quat_y_hand_palm": "float32",
    "quat_z_hand_palm": "float32",
    "quat_w_hand_palm": "float32",
}
ROTATION = ("quat_x_hand_palm", "quat_y_hand_palm", "quat_z_hand_palm", "quat_w_hand_palm")


def resample_data(path, sep, frequency, end_time):
    data = read_clipped(path, sep, DTYPES, end_time, "Palm")
    return resample_stream(data, frequency, DTYPES, rotations=(ROTATION,))
