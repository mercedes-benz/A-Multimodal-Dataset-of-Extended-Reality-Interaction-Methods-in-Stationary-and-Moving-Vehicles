# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Read, resample, and export the Fitts stream."""

import csv

import pandas as pd

from .fitts_selection_filter import EVENT_COLUMNS, EXCLUDED_REPETITIONS, GROUP_COLUMNS, filter_selections
from .resampling import resample_stream

DTYPES = {
    "UnixEpoch_ms": "float64",
    "participant_id": "category",
    "condition": "category",
    "movementCondition": "category",
    "is_fitts_paused": "category",
    "repetition_id": "category",
    "trial_id": "category",
    "index_of_difficulty": "category",
    "distance_amplitude": "category",
    "radius_target": "category",
    "radius_cursor": "category",
    "selection_attempts_trial": "category",
    "wrong_selection": "category",
    "pos_x_selection_start": "category",
    "pos_y_selection_start": "category",
    "pos_z_selection_start": "category",
    "pos_x_selection_end": "category",
    "pos_y_selection_end": "category",
    "pos_z_selection_end": "category",
    "gap": "category",
    "pos_x_cursor": "float32",
    "pos_y_cursor": "float32",
    "pos_z_cursor": "float32",
    "starting_target_id": "category",
    "pos_x_target_start": "category",
    "pos_y_target_start": "category",
    "pos_z_target_start": "category",
    "goal_target_id": "category",
    "pos_x_target_goal": "category",
    "pos_y_target_goal": "category",
    "pos_z_target_goal": "category",
}


def fill_interpolated_selection_attempts(df):
    interaction_start_index = None

    for index, row in df.iterrows():
        wrong_selection = row["wrong_selection"]

        if (
            pd.notna(wrong_selection)
            and pd.isna(row["pos_x_selection_end"])
            and interaction_start_index is None
        ):
            interaction_start_index = index

        if (
            pd.notna(wrong_selection)
            and pd.notna(row["pos_x_selection_end"])
            and interaction_start_index is not None
        ):
            interaction_end_index = index

            df.loc[interaction_start_index:interaction_end_index, "selection_attempts_trial"] = (
                row["selection_attempts_trial"]
            )

            interaction_start_index = None
    return df


def export_selections(df, output_path):
    columns = [
        "time_s",
        "participant_id",
        "handedness",
        "visionCorrection",
        "condition",
        "movementCondition",
        "tracking_state_hand_index_tip",
        "pos_x_hand_index_tip",
        "pos_y_hand_index_tip",
        "pos_z_hand_index_tip",
        "tracking_state_hand_palm",
        "pos_x_hand_palm",
        "pos_y_hand_palm",
        "pos_z_hand_palm",
        "quat_x_hand_palm",
        "quat_y_hand_palm",
        "quat_z_hand_palm",
        "quat_w_hand_palm",
        "pos_x_head_pose",
        "pos_y_head_pose",
        "pos_z_head_pose",
        "quat_x_head_pose",
        "quat_y_head_pose",
        "quat_z_head_pose",
        "quat_w_head_pose",
        "is_fitts_paused",
        "repetition_id",
        "trial_id",
        "index_of_difficulty",
        "distance_amplitude",
        "radius_target",
        "radius_cursor",
        "selection_attempts_trial",
        "wrong_selection",
        "pos_x_selection_start",
        "pos_y_selection_start",
        "pos_z_selection_start",
        "pos_x_selection_end",
        "pos_y_selection_end",
        "pos_z_selection_end",
        "gap",
        "pos_x_cursor",
        "pos_y_cursor",
        "pos_z_cursor",
        "starting_target_id",
        "pos_x_target_start",
        "pos_y_target_start",
        "pos_z_target_start",
        "goal_target_id",
        "pos_x_target_goal",
        "pos_y_target_goal",
        "pos_z_target_goal",
        "pos_x_vhcl",
        "pos_y_vhcl",
        "pos_z_vhcl",
        "vhcl_speed_kmh",
        "vhcl_x_acc",
        "vhcl_y_acc",
        "vhcl_z_acc",
        "vhcl_x_gyro",
        "vhcl_y_gyro",
        "vhcl_z_gyro",
        "vhcl_road_type",
        "vhcl_curve_type",
        "vhcl_long_maneuver",
    ]
    events = df.loc[
        df["wrong_selection"].notna()
        & (df["is_fitts_paused"] == "0")
        & ~df["repetition_id"].isin(EXCLUDED_REPETITIONS),
        columns,
    ].sort_values("time_s", kind="stable")
    grouped = events.groupby(GROUP_COLUMNS, sort=False, observed=True)
    groups = [group for _, group in grouped]
    selections = pd.concat(groups, ignore_index=True) if groups else events.iloc[:0]
    selections.to_csv(output_path, index=False, lineterminator="\r\n")
    print(f"Wrote {len(selections)} rows for {len(groups)} Fitts selections to {output_path}")


def read_log(path, sep):
    """Read the Fitts log and drop its final record if it was cut off while logging.

    Only the final record may be incomplete. Kept, a cut-off record can carry a shortened repetition_id, such as 4
    instead of 43, and then outlasts the removal of the trailing repetition as a single row after a time gap.
    """
    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = csv.reader(file, delimiter=sep, strict=True)
        width = len(next(rows, []))
        incomplete = None
        for line, row in enumerate(rows, start=2):
            if incomplete is not None:
                raise ValueError(f"{path}: incomplete CSV record at line {incomplete}")
            if len(row) < width:
                incomplete = line
            elif len(row) > width:
                raise ValueError(f"{path}: unexpected extra CSV fields at line {line}")

    data = pd.read_csv(path, sep=sep, dtype=DTYPES, usecols=DTYPES)
    if incomplete is not None:
        print(f"{path}: dropping truncated final record at line {incomplete}")
        data = data.iloc[:-1]
    if data.empty:
        raise ValueError(f"{path}: no complete Fitts records")
    return data


def resample_data(path, sep, frequency, selection_counts):
    csv_pd = read_log(path, sep)

    stats = filter_selections(csv_pd)
    selection_counts.append(stats)
    print(f"Fitts selections removed: {stats['filteredSelectionCount']}")

    csv_pd["UnixEpoch_ms"] = csv_pd["UnixEpoch_ms"].astype("datetime64[ms]")

    end_time = csv_pd.iloc[-1]["UnixEpoch_ms"]
    duration = end_time - csv_pd.iloc[0]["UnixEpoch_ms"]
    print(f"Fitts {duration}")

    csv_pd = csv_pd.set_index("UnixEpoch_ms")

    # Selection events stay on the row of the bin they were logged in.
    fitts_resampled = resample_stream(csv_pd, frequency, DTYPES, unfilled=EVENT_COLUMNS)
    fill_interpolated_selection_attempts(fitts_resampled)

    fitts_resampled.drop(
        columns=["participant_id", "condition", "movementCondition"], inplace=True
    )

    return fitts_resampled, end_time
