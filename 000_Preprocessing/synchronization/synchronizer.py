# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Align raw session streams and export synchronized data."""

import pandas as pd

from dataset_config import RESAMPLE_FREQUENCY, TRAILING_REPETITION

from . import (
    condition_header_stream,
    drive_labeler,
    eye_gaze_stream,
    fitts_stream,
    hand_index_tip_stream,
    hand_palm_stream,
    head_pose_stream,
    vehicle_imu_stream,
    vehicle_pose_stream,
    vehicle_speed_stream,
)

FREQUENCY = RESAMPLE_FREQUENCY
SEPARATOR = ";"
LOG_STREAMS = (
    "condition_headers",
    "fitts_data",
    "vhcl_drive_labels",
    "eye_gaze",
    "vhcl_imu_acc",
    "vhcl_imu_gyro",
    "vhcl_speed",
    "head_pose",
    "hand_palm",
    "hand_index_tip",
)


def find_log_files(session):
    paths = {}
    for stream in LOG_STREAMS:
        matches = sorted(session.glob(f"*_{stream}.csv"))
        if len(matches) != 1:
            raise ValueError(f"{session}: expected one {stream} CSV, found {len(matches)}")
        paths[stream] = matches[0]
    return paths


def build_timetable(files, selection_counts=None):
    """Resample every stream onto the index tip grid and merge them"""
    if selection_counts is None:
        selection_counts = []
    fitts, fitts_end = fitts_stream.resample_data(
        files["fitts_data"], SEPARATOR, FREQUENCY, selection_counts
    )

    timetable = hand_index_tip_stream.resample_data(
        files["hand_index_tip"], SEPARATOR, FREQUENCY, fitts_end
    )
    streams = (
        hand_palm_stream.resample_data(files["hand_palm"], SEPARATOR, FREQUENCY, fitts_end),
        head_pose_stream.resample_data(files["head_pose"], SEPARATOR, FREQUENCY, fitts_end),
        fitts,
        vehicle_pose_stream.resample_data(
            files["vhcl_drive_labels"], SEPARATOR, FREQUENCY, fitts_end
        ),
        vehicle_speed_stream.resample_data(files["vhcl_speed"], SEPARATOR, FREQUENCY, fitts_end),
        vehicle_imu_stream.resample_data(
            files["vhcl_imu_acc"], files["vhcl_imu_gyro"], SEPARATOR, FREQUENCY, fitts_end
        ),
        eye_gaze_stream.resample_data(files["eye_gaze"], SEPARATOR, FREQUENCY, fitts_end),
    )
    for stream in streams:
        timetable = pd.merge_asof(timetable, stream, on="UnixEpoch_ms", direction="nearest")

    condition_header_stream.append_condition_headers(
        timetable, files["condition_headers"], SEPARATOR
    )
    timetable = timetable.iloc[1:]
    timetable = timetable.loc[timetable["repetition_id"] != str(TRAILING_REPETITION)].copy()
    if len(timetable) < 2:
        raise ValueError(
            f"{files['fitts_data'].parent}: not enough synchronized samples to label and export"
        )
    return timetable


def synchronize_session(session, output_dir, fitts_output_dir):
    """Write the synchronized and Fitts CSVs of one session and return its Fitts selection counts."""
    files = find_log_files(session)
    print(f"Synchronizing {session.parent}")

    selection_counts = []
    timetable = build_timetable(files, selection_counts)
    drive_labeler.apply_drive_labels(timetable)

    timetable.drop(
        columns=[
            "vhcl_speed_kmh_padded_for_analysis",
            "vhcl_wheel_angle",
            "vhcl_brake_torque",
            "vhcl_accelerator_pedal",
            "vhcl_course_section",
        ],
        inplace=True,
    )

    timestamps = timetable.pop("UnixEpoch_ms")
    timetable.insert(0, "time_s", (timestamps - timestamps.iloc[0]).dt.total_seconds())

    first = timetable.iloc[0]
    filename = f"P{first['participant_id']}_{first['condition']}_{first['movementCondition']}.csv"
    fitts_stream.export_selections(timetable, fitts_output_dir / f"Fitts_{filename}")

    output_path = output_dir / filename
    timetable.to_csv(output_path, index=False, lineterminator="\r\n")
    print(f"Wrote {len(timetable)} samples to {output_path}")
    return selection_counts[0]
