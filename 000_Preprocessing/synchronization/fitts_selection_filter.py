# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Reconstruct and filter pairs of raw Fitts selection events."""

import pandas as pd

from dataset_config import FITTS_STATS_EXCLUDED_REPETITIONS, TRAILING_REPETITION

START_POSITION = [f"pos_{axis}_selection_start" for axis in "xyz"]
END_POSITION = [f"pos_{axis}_selection_end" for axis in "xyz"]
PAIR_ID = ["selection_attempts_trial", "trial_id", "repetition_id"]
GROUP_COLUMNS = [
    "selection_attempts_trial",
    *START_POSITION,
    "trial_id",
    "repetition_id",
    "goal_target_id",
]
EXCLUDED_REPETITIONS = frozenset(
    map(str, FITTS_STATS_EXCLUDED_REPETITIONS | {TRAILING_REPETITION})
)
EVENT_COLUMNS = [
    "selection_attempts_trial",
    "wrong_selection",
    *START_POSITION,
    *END_POSITION,
    "gap",
]


def _first_stamp(group):
    return group["UnixEpoch_ms"].iloc[0]


def _is_wrong(group):
    return bool(group["wrong_selection"].eq("1").any())


def _is_correct(group):
    return bool(group["wrong_selection"].eq("0").all())


def _is_counted(group):
    return group["repetition_id"].iloc[0] not in EXCLUDED_REPETITIONS


def _recover_pairs(data, short_ms):
    active = data["wrong_selection"].notna() & data["is_fitts_paused"].eq("0")
    events = data.loc[active].sort_values("UnixEpoch_ms")
    groups = sorted(events.groupby(GROUP_COLUMNS), key=lambda item: _first_stamp(item[1]))
    pairs = []
    pending = None
    removed = 0
    for _, group in groups:
        if len(group) != 2:
            if pending is None:
                pending = group
                continue
            if not all(pending[column].iloc[0] == group[column].iloc[0] for column in PAIR_ID):
                removed += _is_counted(group)
                continue
            # A corrupted start position splits one event into two groups.
            group = group.assign(**{column: pending[column].iloc[0] for column in START_POSITION})
            group = pd.concat([pending, group])
            pending = None
            if len(group) != 2:
                continue

        duration = group["UnixEpoch_ms"].iloc[1] - _first_stamp(group)
        if duration <= short_ms:
            if _is_wrong(group):
                removed += _is_counted(group)
            elif _is_correct(group):
                pairs.append(group)
        else:
            pairs.append(group)
    return sorted(pairs, key=_first_stamp), removed


def _filter_neighbors(pairs, closeness_ms):
    removed = set()
    for i, (earlier, later) in enumerate(zip(pairs, pairs[1:])):
        gap = _first_stamp(later) - earlier["UnixEpoch_ms"].iloc[1]
        if gap < closeness_ms and _is_wrong(later):
            removed.add(i + 1)
        elif gap < 0 and _is_correct(later):
            removed.add(i)

        # An advanced trial ends with a successful selection even if its flag says otherwise.
        if earlier["trial_id"].iloc[0] != later["trial_id"].iloc[0] and _is_wrong(earlier):
            removed.discard(i)
            pairs[i] = earlier.assign(wrong_selection="0")

    return (
        [pair for i, pair in enumerate(pairs) if i not in removed],
        sum(_is_counted(pairs[i]) for i in removed),
    )


def _write_pairs(data, pairs):
    for column in EVENT_COLUMNS:
        data[column] = pd.Series(index=data.index, dtype=object)
    for pair in pairs:
        start, end = pair.index
        data.loc[start:end, "selection_attempts_trial"] = pair["selection_attempts_trial"].iloc[0]
        for column in ["wrong_selection", *START_POSITION]:
            data.at[start, column] = pair[column].iloc[0]
        for column in ["wrong_selection", *START_POSITION, *END_POSITION, "gap"]:
            data.at[end, column] = pair[column].iloc[1]


def filter_selections(data, *, short_ms=70, closeness_ms=10, write_events=True):
    """Return counts over eligible repetitions and optionally update events in place."""
    pairs, short_or_broken = _recover_pairs(data, short_ms)
    pairs, near_or_overlapping = _filter_neighbors(pairs, closeness_ms)
    counted = [pair for pair in pairs if _is_counted(pair)]
    correct = sum(_is_correct(pair) for pair in counted)
    if write_events:
        _write_pairs(data, pairs)
    return {
        "participant_id": data["participant_id"].iloc[0],
        "condition": data["condition"].iloc[0],
        "movementCondition": data["movementCondition"].iloc[0],
        "correctSelectionCount": correct,
        "wrongSelectionCount": len(counted) - correct,
        "totalSelectionCount": len(counted),
        "filteredSelectionCount": short_or_broken + near_or_overlapping,
    }
