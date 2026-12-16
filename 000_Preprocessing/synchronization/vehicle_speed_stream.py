# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Read and resample the vehicle speed stream."""

from .resampling import read_clipped, resample_stream

DTYPES = {
    "UnixEpoch_ms": "float64",
    "vhcl_speed_kmh": "float32",
}


def resample_data(path, sep, frequency, end_time):
    data = read_clipped(path, sep, DTYPES, end_time, "Speed")
    resampled = resample_stream(data, frequency, DTYPES)
    # Forward-filled speed for the drive labeler, dropped before export
    resampled["vhcl_speed_kmh_padded_for_analysis"] = (
        data.resample(frequency)["vhcl_speed_kmh"].first().interpolate(method="pad")
    )
    return resampled
