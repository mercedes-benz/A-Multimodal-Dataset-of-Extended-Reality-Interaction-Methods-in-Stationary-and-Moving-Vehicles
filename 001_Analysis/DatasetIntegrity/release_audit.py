# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Schema, time base, task structure, and labels of each released file."""

import zlib

import numpy as np
import pandas as pd

import session_io
from synchronization.drive_labeler import ROAD_RECTANGLES
from synchronization.fitts_selection_filter import EVENT_COLUMNS
from dataset_config import FITTS_STATS_EXCLUDED_REPETITIONS, GRID_STEP_S


METADATA = ["participant_id", "condition", "movementCondition"]
SIDE_ROADS = {"SmoothRoadLSide": "SmoothRoad", "SmoothRoadLDSide": "SmoothRoad", "SmoothRoadRSide": "SmoothRoad"}
HAND_ROTATIONS = {part: [f"quat_{axis}_{part}" for axis in "xyzw"] for part in ("hand_palm", "hand_index_tip")}


def unexplained_empty_cells(data):
    """Empty cells outside selection events, labels, eye tracker columns, a vehicle pose missing throughout, and hand
    rotations of rows without hand tracking, such as the rows before a hand is tracked for the first time."""
    explained = {*EVENT_COLUMNS, *session_io.LABELS, *session_io.eye_columns(data)}
    if data["pos_x_vhcl"].isna().all():
        explained |= {c for c in data.columns if c.endswith("_vhcl") and c.startswith(("pos_", "quat_"))}
    empty = data.drop(columns=list(explained)).isna()
    for part, columns in HAND_ROTATIONS.items():
        untracked = ~(pd.to_numeric(data[f"tracking_state_{part}"], errors="coerce") > 0)
        empty.loc[untracked, columns] = False
    return int(empty.sum().sum())


def geofence_roads(data):
    """Road type of every row from the vehicle position, as assigned by the drive labeler."""
    x, z = data["pos_x_vhcl"].astype("float32"), data["pos_z_vhcl"].astype("float32")
    road = np.full(len(data), "", dtype=object)
    for min_x, max_x, min_z, max_z, label in ROAD_RECTANGLES:
        road[(x.between(min_x, max_x) & z.between(min_z, max_z)).to_numpy()] = SIDE_ROADS.get(label, label)
    return road


def analyze_session(path):
    """Return one audit row and the row count of every label value."""
    key = session_io.session_key(path.stem)
    data = session_io.read_release(path)
    time = data["time_s"].to_numpy()
    steps = np.diff(time)
    breaks = session_io.grid_breaks(time)
    road, curve = data["vhcl_road_type"], data["vhcl_curve_type"]
    empty_road = road.eq("").to_numpy()
    correct = data["pos_x_selection_end"].notna() & data["wrong_selection"].eq(0)
    _, empty_lengths = session_io.run_lengths(empty_road)
    speed_off_road = data["vhcl_speed_kmh"][empty_road]
    audit = {
        **key,
        "rows": len(data),
        "columns": data.shape[1],
        "schema": zlib.crc32("|".join(data.columns).encode()),
        "metadata_matches": all(data[c].eq(key[k]).all() for c, k in zip(METADATA, ("pid", "method", "movement"))),
        "unexplained_empty_cells": unexplained_empty_cells(data),
        "start_s": time[0],
        "min_step_s": steps.min(),
        "max_step_s": steps.max(),
        "irregular_steps": len(breaks),
        "rows_after_first_break": len(data) - breaks[0] if len(breaks) else 0,
        "repetition_min": data["repetition_id"].min(),
        "repetition_max": data["repetition_id"].max(),
        "repetition_last_row": data["repetition_id"].iloc[-1],
        "correct_selections": int(correct.sum()),
        "correct_selections_counted": int((correct & ~data["repetition_id"].isin(FITTS_STATS_EXCLUDED_REPETITIONS)).sum()),
        "vehicle_position_rows": int(data["pos_x_vhcl"].notna().sum()),
        "geofence_mismatch_rows": int((geofence_roads(data) != road.to_numpy()).sum()),
        "empty_road_runs": len(empty_lengths),
        "empty_road_longest_s": empty_lengths.max(initial=0) * GRID_STEP_S,
        "empty_road_in_curve_rows": int((empty_road & curve.ne("").to_numpy()).sum()),
        "empty_road_speed_min": speed_off_road.min(),
        "empty_road_speed_max": speed_off_road.max(),
    }
    labels = [{"session": key["session"], "movement": key["movement"], "column": column, "label": label,
               "rows": int(rows)}
              for column in session_io.LABELS for label, rows in data[column].value_counts().items()]
    return audit, labels
