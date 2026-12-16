# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Locate and read released session files and raw logs."""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from dataset_config import GRID_STEP_S, LEGACY_RAW_LOG_DIRNAME, METHODS, MOVEMENTS, PARTICIPANTS, RAW_LOG_DIRNAME


FILE_NAME = re.compile(r"P(\d{2})_([A-Za-z]+)_(Movement|Standstill)\.csv")
LABELS = ["vhcl_road_type", "vhcl_curve_type", "vhcl_long_maneuver"]
TEXT_COLUMNS = ["participant_id", "handedness", "visionCorrection", "condition", "movementCondition", *LABELS]
RAW_STREAMS = ("condition_headers", "fitts_data", "vhcl_drive_labels", "eye_gaze", "vhcl_imu_acc", "vhcl_imu_gyro",
               "vhcl_speed", "head_pose", "hand_palm", "hand_index_tip")  # the logs the synchronization reads


def release_files(root):
    """Return {session: path} for the 192 files <method>_<movement>/P<pid>_<method>_<movement>.csv."""
    files = {}
    for path in sorted(Path(root).glob("*/*.csv")):
        match = FILE_NAME.fullmatch(path.name)
        if match and path.parent.name == "_".join(match.groups()[1:]):
            files[path.stem] = path
    expected = {f"P{pid}_{method}_{movement}" for pid in PARTICIPANTS for method in METHODS for movement in MOVEMENTS}
    if set(files) != expected:
        raise ValueError(f"{root}: expected the {len(expected)} release files, found {len(files)}")
    return files


def session_key(session):
    pid, method, movement = FILE_NAME.fullmatch(f"{session}.csv").groups()
    return {"session": session, "pid": pid, "method": method, "movement": movement}


def read_release(path, columns=None):
    """Read released columns, identifiers and labels stay text, empty labels become ''."""
    data = pd.read_csv(path, usecols=columns, dtype={c: str for c in TEXT_COLUMNS}, low_memory=False)
    for column in LABELS:
        if column in data:
            data[column] = data[column].fillna("")
    return data


def eye_columns(data):
    """Columns written by the eye tracker logger, from Frame to FocusStability."""
    columns = list(data.columns)
    return columns[columns.index("Frame"):columns.index("FocusStability") + 1]


def grid_breaks(time_s):
    """Rows that follow a time step other than the 5 ms grid step."""
    return np.flatnonzero(~np.isclose(np.diff(time_s), GRID_STEP_S, rtol=0, atol=1e-6)) + 1


def run_lengths(mask):
    """Start index and length of every run of True values."""
    mask = np.asarray(mask, bool)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return edges[::2], edges[1::2] - edges[::2]


def raw_session(raw_root, session):
    key = session_key(session)
    return Path(raw_root) / key["pid"] / key["method"] / key["movement"]


def raw_log_dir(raw_root, session):
    directory = raw_session(raw_root, session)
    preferred = directory / RAW_LOG_DIRNAME
    legacy = directory / LEGACY_RAW_LOG_DIRNAME
    return legacy if not preferred.is_dir() and legacy.is_dir() else preferred


def raw_log(raw_root, session, stream):
    """Path of one raw stream log in the session's selected log directory."""
    directory = raw_log_dir(raw_root, session)
    matches = sorted(directory.glob(f"*_{stream}.csv"))
    if len(matches) != 1:
        raise ValueError(f"{session}: expected one {stream} log, found {len(matches)} in {directory}")
    return matches[0]


def read_log(path, columns, dtype=None):
    """Read a semicolon-separated raw log and drop a final record cut off while logging.
    These logs are not included in the public release. Analyses that use them require access to the original logs.
    Without dtypes, the columns are numbers. Unreadable cells become NaN.
    """
    data = pd.read_csv(path, sep=";", usecols=columns, dtype=dtype, low_memory=False)
    with open(path, "rb") as file:
        header = file.readline()
        file.seek(max(file.seek(0, 2) - 65536, 0))
        last = file.read().rstrip(b"\r\n").rsplit(b"\n", 1)[-1]
    if last.count(b";") < header.count(b";"):
        data = data.iloc[:-1]
    return data if dtype else data.apply(pd.to_numeric, errors="coerce")


def task_window(raw_root, session):
    """First and last timestamp of the raw Fitts log, which defines the task window."""
    stamps = read_log(raw_log(raw_root, session, "fitts_data"), ["UnixEpoch_ms"])["UnixEpoch_ms"].dropna()
    return stamps.min(), stamps.max()
