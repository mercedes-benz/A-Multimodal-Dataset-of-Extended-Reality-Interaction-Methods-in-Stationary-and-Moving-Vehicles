# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Recorded duration per movement condition, method, and road type, and completed selections per road type."""

import pandas as pd

import session_io
from dataset_config import GRID_STEP_S


ROADS = ("SmoothRoad", "BumpyRoad", "MixedRoad")


def analyze_session(path):
    data = session_io.read_release(path, ["vhcl_road_type", "pos_x_selection_end"])
    road = data["vhcl_road_type"]
    completed = data["pos_x_selection_end"].notna()
    row = {**session_io.session_key(path.stem), "rows": len(data)}
    for name in ROADS:
        row[f"rows_{name}"] = int(road.eq(name).sum())
        row[f"selections_{name}"] = int((road.eq(name) & completed).sum())
    return row


def summarize(sessions):
    """Rows, minutes, hours, and selections for the dataset, each movement condition, and each road type."""
    groups = [("Full Dataset", sessions, "rows", None)]
    groups += [(movement, sessions[sessions["movement"] == movement], "rows", None)
               for movement in ("Movement", "Standstill")]
    moving = sessions[sessions["movement"] == "Movement"]
    groups += [(road, moving, f"rows_{road}", f"selections_{road}") for road in ROADS]
    rows = []
    for group, frame, row_column, selection_column in groups:
        methods = [("", frame)] if group == "Full Dataset" else [("", frame), *frame.groupby("method")]
        for method, part in methods:
            count = int(part[row_column].sum())
            rows.append({"group": group, "method": method, "rows": count,
                         "minutes": count * GRID_STEP_S / 60, "hours": count * GRID_STEP_S / 3600,
                         "selections": int(part[selection_column].sum()) if selection_column else None})
    return pd.DataFrame(rows)
