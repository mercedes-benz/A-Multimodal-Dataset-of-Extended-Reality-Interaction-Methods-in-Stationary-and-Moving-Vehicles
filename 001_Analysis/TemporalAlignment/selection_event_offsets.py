# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Offset between each logged selection event and the cursor row that carries the event position."""

import numpy as np
import pandas as pd

from TemporalAlignment.signal_lag import FS
from TemporalAlignment.signal_pair_offsets import CURSOR, read_aligned


SEARCH_ROWS = int(5.0 * FS)  # +-5 s around the event row
MATCH_M = 0.05e-3            # cursor sample within 0.05 mm of the event position
START = ["pos_x_selection_start", "pos_y_selection_start", "pos_z_selection_start"]
END = ["pos_x_selection_end", "pos_y_selection_end", "pos_z_selection_end"]


def offsets_ms(time_s, cursor, rows, positions):
    """Time from the nearest matching cursor row to the event row, NaN without a match."""
    out = np.full(len(rows), np.nan)
    for i, (row, position) in enumerate(zip(rows, positions)):
        first = max(row - SEARCH_ROWS, 0)
        window = cursor[first:min(row + SEARCH_ROWS, len(cursor) - 1) + 1]
        near = first + np.flatnonzero(np.linalg.norm(window - position, axis=1) <= MATCH_M)
        if near.size:
            out[i] = 1000 * (time_s[row] - time_s[near[np.argmin(np.abs(time_s[near] - time_s[row]))]])
    return out


def analyze_session(path):
    session = path.stem
    data = read_aligned(path, ["time_s", *CURSOR, *START, *END])
    time_s, cursor = data["time_s"].to_numpy(), data[CURSOR].to_numpy()
    has_start = np.isfinite(data[START].to_numpy()).all(axis=1)
    has_end = np.isfinite(data[END].to_numpy()).all(axis=1)
    # An end row also carries the start position, so only rows without an end are start events.
    frames = []
    for event, rows, columns in (("start", np.flatnonzero(has_start & ~has_end), START),
                                 ("end", np.flatnonzero(has_end), END)):
        frames.append(pd.DataFrame({"session": session, "event": event,
                                    "offset_ms": offsets_ms(time_s, cursor, rows, data[columns].to_numpy()[rows])}))
    return pd.concat(frames, ignore_index=True)
