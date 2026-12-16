# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Read raw stream logs and resample them onto the synchronization grid."""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

TIMESTAMP = "UnixEpoch_ms"


def read_stream(path, sep, dtypes):
    """Read the columns of a raw log and convert its timestamps to datetimes."""
    data = pd.read_csv(path, sep=sep, dtype=dtypes, usecols=dtypes)
    data[TIMESTAMP] = data[TIMESTAMP].astype("datetime64[ms]")
    return data


def clip_to_end(data, end_time, name):
    """Keep the rows up to the one closest to end_time and index them by time."""
    closest = (data[TIMESTAMP] - end_time).abs().idxmin()
    data = data.iloc[: closest + 1]
    print(f"{name} {data.iloc[-1][TIMESTAMP] - data.iloc[0][TIMESTAMP]}")
    return data.set_index(TIMESTAMP)


def read_clipped(path, sep, dtypes, end_time, name):
    return clip_to_end(read_stream(path, sep, dtypes), end_time, name)


def resample_rotation(data, index, columns, frequency):
    """Slerp a quaternion onto the bins of index, bridging samples without a valid rotation.

    All-zero quaternions, which the trackers log while they have no pose, and incomplete quaternions are skipped. As for
    linearly interpolated columns, bins before the first valid sample stay empty and bins after the last one hold it.
    """
    quaternions = data[columns].to_numpy(dtype="float64")
    norms = np.linalg.norm(quaternions, axis=1)
    valid = np.isfinite(norms) & (norms > 0)
    times = data.index[valid].to_numpy().astype("datetime64[ms]")
    # The eye tracker logs several samples per millisecond, which nearly always share one HMD pose, keep the last.
    last = ~pd.Index(times).duplicated(keep="last")
    times, quaternions = times[last], quaternions[valid][last]
    bins = index.to_numpy().astype("datetime64[ms]")
    result = np.full((len(bins), len(columns)), np.nan)
    if len(times):
        rotations = Rotation.from_quat(quaternions)
        # The bin of the first valid sample takes the rotation at that sample.
        filled = bins + pd.Timedelta(frequency).to_timedelta64() > times[0]
        targets = np.clip(bins[filled], times[0], times[-1])
        result[filled] = Slerp(times, rotations)(targets).as_quat() if len(times) > 1 else rotations.as_quat()
    return pd.DataFrame(result, index=index, columns=columns)


def resample_stream(data, frequency, dtypes, *, rotations=(), unfilled=()):
    """Resample the columns of dtypes in their order.

    Numeric columns take the bin mean and are interpolated linearly, categorical columns take the first value of the
    bin and are forward-filled, unfilled columns take the first value only, and each group of quaternion columns in
    rotations is slerped.
    """
    resampler = data.resample(frequency)
    resampled = pd.DataFrame(index=resampler.size().index)
    groups = {group[0]: list(group) for group in rotations}
    quaternion_columns = {column for group in rotations for column in group}
    for column, dtype in dtypes.items():
        if column == TIMESTAMP:
            continue
        if column in groups:
            resampled[groups[column]] = resample_rotation(data, resampled.index, groups[column], frequency)
        elif column in quaternion_columns:
            continue
        elif column in unfilled:
            resampled[column] = resampler[column].first()
        elif dtype == "category":
            resampled[column] = resampler[column].first().interpolate(method="pad")
        else:
            resampled[column] = resampler[column].mean().interpolate(method="linear")
    return resampled
