# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Read and resample the head pose stream."""

from .resampling import read_clipped, resample_stream

DTYPES = {
    "UnixEpoch_ms": "float64",
    "pos_x_head_pose": "float32",
    "pos_y_head_pose": "float32",
    "pos_z_head_pose": "float32",
    "quat_x_head_pose": "float32",
    "quat_y_head_pose": "float32",
    "quat_z_head_pose": "float32",
    "quat_w_head_pose": "float32",
}
ROTATION = ("quat_x_head_pose", "quat_y_head_pose", "quat_z_head_pose", "quat_w_head_pose")


def resample_data(path, sep, frequency, end_time):
    data = read_clipped(path, sep, DTYPES, end_time, "Head")
    return resample_stream(data, frequency, DTYPES, rotations=(ROTATION,))
