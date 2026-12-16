# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Label road surface, curves, and longitudinal maneuvers on the study course."""

from dataclasses import dataclass

import pandas as pd

ROAD = "vhcl_road_type"
CURVE = "vhcl_curve_type"
MANEUVER = "vhcl_long_maneuver"
PADDED_SPEED_KMH_COLUMN = "vhcl_speed_kmh_padded_for_analysis"
YAW_RATE_COLUMN = "vhcl_z_gyro"
SESSION_ID_COLUMNS = ["participant_id", "condition", "movementCondition"]
ROAD_RECTANGLES = (
    (-225, -180, -50, 105, "SmoothRoadLSide"),
    (-52, 75, -15, 29, "SmoothRoad"),
    (-180, -52, -50, -5, "SmoothRoadLDSide"),
    (20, 75, 17.5, 216, "SmoothRoadRSide"),
    (-225, 20, 105, 216, "MixedRoad"),
    (-107, -52, -8, 160, "BumpyRoad"),
)


@dataclass(frozen=True)
class DriveThresholds:
    """Yaw-rate thresholds in degrees/s and speed thresholds in km/h."""

    yaw_trigger_deg_s: float = 13.8
    yaw_backtrack_deg_s: float = 0.2
    yaw_forward_extension_deg_s: float = 0.3
    steady_curve_speed_kmh: float = 28
    maneuver_trigger_speed_kmh: float = 29
    maneuver_backtrack_speed_kmh: float = 3
    maneuver_rearm_speed_kmh: float = 3


START_ROAD_CORRECTION = (("12", "DirectTouch", "Movement"),)
BEFORE_COURSE_ORDER = (
    ((("10", "GazePinch", "Movement"),), ((4, "Long_RightCurve_Steady"),)),
    ((("19", "Handray", "Movement"), ("19", "DirectTouch", "Movement"),
      ("19", "GazePinch", "Movement"), ("19", "HeadGaze", "Movement"),
      ("24", "DirectTouch", "Movement")), ((0, "Long_LeftCurve_Steady"),)),
)
AFTER_COURSE_ORDER = (
    ((("10", "Handray", "Movement"), ("12", "GazePinch", "Movement")),
     ((-2, "Long_RightCurve_Acc"), (-1, "Long_RightCurve_Steady"))),
    ((("05", "DirectTouch", "Movement"),), ((-2, "Long_LeftCurve_Steady"), (-1, "Long_LeftCurve_Acc"))),
    ((("09", "DirectTouch", "Movement"), ("11", "HeadGaze", "Movement"),
      ("14", "DirectTouch", "Movement"), ("21", "HeadGaze", "Movement"),
      ("25", "Handray", "Movement"), ("16", "Handray", "Movement")),
     ((-1, "Long_RightCurve_Acc"),)),
    ((("26", "Handray", "Movement"),), ((5, ""),)),
    ((("05", "Handray", "Movement"), ("24", "GazePinch", "Movement")),
     ((-3, "Long_LeftCurve_Steady"), (-2, "Long_LeftCurve_Acc"))),
)


def _session_keys(frame):
    sessions = frame[SESSION_ID_COLUMNS].drop_duplicates().itertuples(index=False, name=None)
    return {(str(pid), method, movement) for pid, method, movement in sessions}


def _label_roads(frame, sessions):
    x, z = frame["pos_x_vhcl"], frame["pos_z_vhcl"]
    for min_x, max_x, min_z, max_z, label in ROAD_RECTANGLES:
        frame.loc[x.between(min_x, max_x) & z.between(min_z, max_z), ROAD] = label

    start_road = frame.at[1, ROAD]
    promote_previous = start_road in {"SmoothRoadLSide", "SmoothRoadLDSide", "SmoothRoadRSide", "MixedRoad"}
    if sessions.intersection(START_ROAD_CORRECTION):
        first_bumpy = frame[ROAD].eq("BumpyRoad").idxmax()
        if first_bumpy > 0:
            frame.loc[:first_bumpy - 1, ROAD] = "SmoothRoad"
            promote_previous = True
    return start_road == "SmoothRoadRSide", promote_previous


def _row_lookup(series):
    if series.index.equals(pd.RangeIndex(1, len(series) + 1)):
        values = series.to_numpy()

        def at(row):
            if not 1 <= row <= len(values):
                raise KeyError(row)
            return values[row - 1]

        return at
    return series.at.__getitem__


def _detect_curves(frame, thresholds, first_long_accelerating):
    yaw_rate_at = _row_lookup(frame[YAW_RATE_COLUMN])
    speed_kmh_at = _row_lookup(frame[PADDED_SPEED_KMH_COLUMN])
    curves = []
    row = 1
    while row < len(frame):
        yaw_rate_deg_s = yaw_rate_at(row)
        if abs(yaw_rate_deg_s) > thresholds.yaw_trigger_deg_s:
            start = end = row
            while start > 0 and abs(yaw_rate_at(start - 1)) > thresholds.yaw_backtrack_deg_s:
                start -= 1
            while (
                end < len(frame) - 1
                and abs(yaw_rate_at(end + 1)) > thresholds.yaw_forward_extension_deg_s
            ):
                end += 1

            direction = "LeftCurve" if yaw_rate_deg_s > 0 else "RightCurve"
            if speed_kmh_at(start) > thresholds.steady_curve_speed_kmh:
                label = f"Long_{direction}_Steady"
            elif first_long_accelerating:
                label = f"Long_{direction}_Acc"
                first_long_accelerating = False
            else:
                label = f"Short_{direction}_Acc"
            curves.append((start, end, label))
            row = end
        row += 1
    return curves


def _set_curve(frame, curves, index, label):
    start, end, _ = curves[index]
    curves[index] = (start, end, label)
    frame.loc[start:end, CURVE] = label


def _apply_curve_corrections(frame, curves, sessions, rules):
    for session_keys, replacements in rules:
        if sessions.intersection(session_keys):
            for index, label in replacements:
                _set_curve(frame, curves, index, label)


def _apply_course_order(frame, curves, first_long_accelerating, promote_previous):
    skip_next_long = False
    for index, (start, end, label) in enumerate(curves):
        if first_long_accelerating:
            first_long_accelerating = False
        elif "Long" in label:
            if skip_next_long:
                skip_next_long = False
                continue
            neighbor = index - 1 if promote_previous else index + 1
            if neighbor < len(curves):
                _set_curve(frame, curves, neighbor, curves[neighbor][2].replace("Short", "Long"))
            skip_next_long = not promote_previous
            promote_previous = not promote_previous
        frame.loc[start:end, CURVE] = label


def _label_accelerating_maneuvers(frame, thresholds):
    speed_kmh = frame[PADDED_SPEED_KMH_COLUMN]
    speed_kmh_at = _row_lookup(speed_kmh)
    speed_kmh_by_position = speed_kmh.to_numpy()
    waiting_for_rearm = False
    for row in range(1, len(frame)):
        current_speed_kmh = abs(speed_kmh_at(row))
        if waiting_for_rearm and current_speed_kmh < thresholds.maneuver_rearm_speed_kmh:
            waiting_for_rearm = False
        if not waiting_for_rearm and current_speed_kmh > thresholds.maneuver_trigger_speed_kmh:
            start = row
            while (
                start > 0
                and abs(speed_kmh_by_position[start - 1]) > thresholds.maneuver_backtrack_speed_kmh
            ):
                start -= 1
                waiting_for_rearm = True
            frame.loc[start:row, MANEUVER] = "Accelerating"


def apply_drive_labels(synchronized_timetable, *, thresholds=DriveThresholds()):
    """Add the three released labels in place, leave P11 DirectTouch unlabelled."""
    frame = synchronized_timetable
    for column in (ROAD, CURVE, MANEUVER):
        frame[column] = ""
    second_row = frame.iloc[1]
    if second_row["participant_id"] == "11" and second_row["condition"] == "DirectTouch":
        print("Skipping drive labeling")
        return frame

    sessions = _session_keys(frame)
    first_long_accelerating, promote_previous = _label_roads(frame, sessions)
    curves = _detect_curves(frame, thresholds, first_long_accelerating)
    _apply_curve_corrections(frame, curves, sessions, BEFORE_COURSE_ORDER)
    first_long_accelerating = frame.at[1, ROAD] == "SmoothRoadRSide"
    frame[ROAD] = frame[ROAD].replace({
        "SmoothRoadRSide": "SmoothRoad", "SmoothRoadLSide": "SmoothRoad", "SmoothRoadLDSide": "SmoothRoad",
    })
    _apply_course_order(frame, curves, first_long_accelerating, promote_previous)
    _apply_curve_corrections(frame, curves, sessions, AFTER_COURSE_ORDER)
    _label_accelerating_maneuvers(frame, thresholds)
    brake = frame["vhcl_brake_torque"]
    frame[MANEUVER] = frame[MANEUVER].mask(brake.notna() & (brake != "0"), "Braking")
