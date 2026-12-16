# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Medians, spreads, and participant-cluster bootstrap intervals of the session offsets."""

import numpy as np
import pandas as pd
from scipy import stats


R_MIN = 0.8            # sessions with a lower correlation peak are not used
MIN_EVENTS = 10        # sessions need this many matched events
RESAMPLES = 10000
SEED = 20260928
PAIRS = {"long": 1, "yaw": 2, "tip_cursor": 3, "speed": 4}  # seeds of the bootstrap per pair
EVENTS = {"start": 5, "end": 6}


def describe(values, participants, seed):
    """Median, 5th and 95th percentile across sessions, and a 95% interval resampling whole participants."""
    keep = np.isfinite(values)
    values, participants = np.asarray(values)[keep], np.asarray(participants)[keep]
    groups = [values[participants == pid] for pid in np.unique(participants)]
    interval = stats.bootstrap((np.arange(len(groups)),),
                               lambda sample: np.median(np.concatenate([groups[i] for i in sample])),
                               n_resamples=RESAMPLES, method="percentile",
                               random_state=np.random.default_rng([SEED, seed])).confidence_interval
    return {"sessions": len(values), "participants": len(groups), "median": np.median(values),
            "ci_low": interval.low, "ci_high": interval.high,
            "p5": np.percentile(values, 5), "p95": np.percentile(values, 95)}


def used_sessions(sessions, pair):
    return sessions[sessions[f"{pair}_at_boundary"].eq(False) & (sessions[f"{pair}_r_peak"] >= R_MIN)]


def summarize(sessions, events, rates=None):
    """Return the per-pair statistics and further single values of the temporal alignment."""
    rows, values = [], {}
    used = {}
    for pair, seed in PAIRS.items():
        used[pair] = used_sessions(sessions, pair)
        for measure, column, offset in (("offset_ms", "lag_s", 0), ("r_shifted", "r_peak", 100),
                                        ("r_unshifted", "r_zero", 150)):
            scale = 1000 if column == "lag_s" else 1
            rows.append({"pair": pair, "measure": measure,
                         **describe(scale * used[pair][f"{pair}_{column}"], used[pair]["pid"], seed + offset)})
    both = used["long"][used["long"]["session"].isin(used["yaw"]["session"])]
    values["position_lags_heading_ms"] = 1000 * np.median(both["yaw_lag_s"] - both["long_lag_s"])
    hold_removed = used_sessions(used["long"], "long_hold_removed")
    values["long_hold_removed_offset_ms"] = 1000 * hold_removed["long_hold_removed_lag_s"].median()
    direct = sessions[sessions["method"] == "DirectTouch"]
    values["tip_cursor_zero_lag_sessions"] = int(direct["tip_cursor_lag_rows"].eq(0).sum())

    for event, seed in EVENTS.items():
        part = events[events["event"] == event].dropna(subset=["offset_ms"])
        counts = part.groupby("session").size()
        part = part[part["session"].isin(counts.index[counts >= MIN_EVENTS])]
        medians = part.groupby("session")["offset_ms"].median()
        pids = medians.index.str.slice(1, 3)
        rows.append({"pair": event, "measure": "offset_ms", **describe(medians.to_numpy(), pids, seed)})
        offset = part["offset_ms"].round()
        values |= {f"{event}_events": len(offset), f"{event}_same_row": int(offset.eq(0).sum()),
                   f"{event}_later_row": int(offset.gt(0).sum()), f"{event}_earlier_row": int(offset.lt(0).sum()),
                   f"{event}_p99_ms": np.percentile(offset, 99, method="inverted_cdf")}
        values[f"{event}_unmatched"] = int(events.loc[events["event"] == event, "offset_ms"].isna().sum())

    movement = sessions[sessions["movement"] == "Movement"]
    values["position_update_hz"] = 1000 / movement["position_update_ms"].median()
    values["speed_update_hz"] = np.median(1000 / movement["speed_knot_ms"].dropna())
    if rates is not None:
        rates = rates.merge(sessions[["session", "method", "movement"]], on="session")
        moving, direct = rates[rates["movement"] == "Movement"], rates[rates["method"] == "DirectTouch"]
        values |= {"imu_hz": moving["imu_sensor_hz"].median(), "heading_hz": moving["vhcl_drive_labels_hz"].median(),
                   "tip_directtouch_hz": direct["hand_index_tip_hz"].median(),
                   "cursor_directtouch_hz": direct["fitts_data_hz"].median(),
                   "cursor_hz": rates["fitts_data_hz"].median()}
    return pd.DataFrame(rows), pd.DataFrame(values.items(), columns=["name", "value"])
