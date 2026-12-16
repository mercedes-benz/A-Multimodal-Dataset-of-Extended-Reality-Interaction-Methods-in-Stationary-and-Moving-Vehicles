# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Selections removed by the Fitts selection filter of the synchronization, counted on the raw Fitts logs."""

import session_io
from synchronization import fitts_stream
from synchronization.fitts_selection_filter import filter_selections


TEXT_DTYPES = {
    name: str if dtype == "category" else dtype for name, dtype in fitts_stream.DTYPES.items()
}


def analyze_session(raw_root, session):
    path = session_io.raw_log(raw_root, session, "fitts_data")
    counts = filter_selections(session_io.read_log(path, list(TEXT_DTYPES), TEXT_DTYPES), write_events=False)
    return {"session": session, **{name: counts[name] for name in (
        "correctSelectionCount", "wrongSelectionCount", "totalSelectionCount", "filteredSelectionCount")}}
