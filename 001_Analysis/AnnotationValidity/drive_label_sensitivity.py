# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Relabel the movement sessions with the drive labeler and vary one labeling threshold at a time."""

import contextlib
from dataclasses import asdict, replace
import io
import warnings

import numpy as np
import pandas as pd

import session_io
from synchronization import drive_labeler, synchronizer


DEFAULTS = drive_labeler.DriveThresholds()
FACTORS = (0.8, 0.9, 1.1, 1.2)
STEPS_KMH = (-2, -1, 1, 2)
VARIANTS = (
    [
        ("curve_trigger", factor, {"yaw_trigger_deg_s": round(DEFAULTS.yaw_trigger_deg_s * factor, 6)})
        for factor in FACTORS
    ]
    + [
        ("curve_extensions", factor, {
            "yaw_backtrack_deg_s": round(DEFAULTS.yaw_backtrack_deg_s * factor, 6),
            "yaw_forward_extension_deg_s": round(DEFAULTS.yaw_forward_extension_deg_s * factor, 6),
        })
        for factor in FACTORS
    ]
    + [
        ("steady" if name == "steady_curve_speed_kmh" else name, step, {name: asdict(DEFAULTS)[name] + step})
        for name in (
            "steady_curve_speed_kmh",
            "maneuver_trigger_speed_kmh",
            "maneuver_backtrack_speed_kmh",
            "maneuver_rearm_speed_kmh",
        )
        for step in STEPS_KMH
    ]
)
TYPES = ("Short_Acc", "Long_Acc", "Long_Steady", "Accelerating")
CURVE_PATTERN = r"^(Short|Long)_(?:Left|Right)Curve_(Acc|Steady)$"
POSITIONAL_CORRECTIONS = {f"P{pid}_{method}_{movement}"
                          for sessions, _ in drive_labeler.BEFORE_COURSE_ORDER + drive_labeler.AFTER_COURSE_ORDER
                          for pid, method, movement in sessions}


def merged_table(raw_root, session):
    """The table the labeler received during synchronization, without the progress output of the synchronization."""
    files = synchronizer.find_log_files(session_io.raw_log_dir(raw_root, session))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(action="ignore", category=FutureWarning):
        return synchronizer.build_timetable(files)


def run_labeler(frame, thresholds):
    drive_labeler.apply_drive_labels(frame, thresholds=thresholds)
    labels = {column: frame[column].to_numpy(object) for column in session_io.LABELS}
    labels["type"] = pd.Series(labels["vhcl_curve_type"]).str.replace(CURVE_PATTERN, r"\1_\2", regex=True).to_numpy()
    labels["direction"] = pd.Series(labels["vhcl_curve_type"]).str.extract(r"(Left|Right)")[0].to_numpy()
    return labels


def curve_runs(curve):
    starts = np.r_[True, curve[1:] != curve[:-1]]
    return int(np.sum(starts & (curve != "")))


def compare(base, variant):
    row = {}
    for column in session_io.LABELS:
        row[f"{column}_changed"] = int(np.sum(base[column] != variant[column]))
    changed_curve = base["vhcl_curve_type"] != variant["vhcl_curve_type"]
    changed_maneuver = base["vhcl_long_maneuver"] != variant["vhcl_long_maneuver"]
    for kind in TYPES:
        before, after, changed = ((base["type"], variant["type"], changed_curve) if kind != "Accelerating" else
                                  (base["vhcl_long_maneuver"], variant["vhcl_long_maneuver"], changed_maneuver))
        row[f"{kind}_rows"] = int(np.sum(before == kind))
        row[f"{kind}_changed"] = int(np.sum(changed & ((before == kind) | (after == kind))))
    both = pd.notna(base["direction"]) & pd.notna(variant["direction"])
    row["direction_changed"] = int(np.sum(both & (base["direction"] != variant["direction"])))
    row["curve_runs_base"] = curve_runs(base["vhcl_curve_type"])
    row["curve_runs_variant"] = curve_runs(variant["vhcl_curve_type"])
    return row


def analyze_session(raw_root, path):
    """Agreement with the released labels and the effect of every threshold variant. None without pose."""
    released = session_io.read_release(path, ["pos_x_vhcl", *session_io.LABELS])
    if released["pos_x_vhcl"].isna().all():
        return None
    key = session_io.session_key(path.stem)
    frame = merged_table(raw_root, path.stem)
    if len(frame) != len(released):
        raise ValueError(f"{path.stem}: {len(frame)} merged rows, {len(released)} released rows")
    base = run_labeler(frame, DEFAULTS)
    baseline = {**key, **{f"{column}_mismatch_rows": int(np.sum(base[column] != released[column].to_numpy(object)))
                          for column in session_io.LABELS}}
    variants = [{"session": key["session"], "group": group, "variation": variation,
                 **compare(base, run_labeler(frame, replace(DEFAULTS, **change)))}
                for group, variation, change in VARIANTS]
    return baseline, variants


def summarize(variants):
    """Pooled share of the rows of each label type that change, and the sessions with added or removed curves."""
    rows = []
    for (group, variation), part in variants.groupby(["group", "variation"], sort=False):
        regions_changed = part["curve_runs_base"] != part["curve_runs_variant"]
        row = {"group": group, "variation": variation, "sessions": len(part),
               "sessions_curves_added_or_removed": int(regions_changed.sum()),
               "corrected_sessions_curves_added_or_removed":
                   int((regions_changed & part["session"].isin(POSITIONAL_CORRECTIONS)).sum())}
        for kind in TYPES:
            row[f"{kind}_changed_pct"] = 100 * part[f"{kind}_changed"].sum() / part[f"{kind}_rows"].sum()
        rows.append(row)
    return pd.DataFrame(rows)
