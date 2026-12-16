# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Accuracy and precision of the nine-target GazeMetrics validation in the Gaze&Pinch sessions."""

import pandas as pd

import session_io


def read_targets(raw_root, sessions):
    """One row per validation target, a session without GazeMetrics export gets one row without values."""
    rows = []
    for session in sessions:
        if "_GazePinch_" not in session:
            continue
        key = session_io.session_key(session)
        path = (session_io.raw_session(raw_root, session) / "GazeMetrics_Results"
                / f"Pid_{key['pid']}_ConditionGazePinch_{key['movement']}_experiment_data_metrics.csv")
        if not path.is_file():
            rows.append({"session": session})
            continue
        targets = pd.read_csv(path, sep=";", decimal=",", skipinitialspace=True, encoding="utf-8-sig",
                              usecols=["TargetID", "AverageAccuracy", "RmsPrecision"])
        if sorted(targets["TargetID"]) != list(range(1, 10)):
            raise ValueError(f"{path}: expected the nine validation targets")
        rows += [{"session": session, "target": target, "accuracy_deg": accuracy, "precision_deg": precision}
                 for target, accuracy, precision in targets.itertuples(index=False)]
    return pd.DataFrame(rows)


def summarize(targets):
    measured = targets.dropna(subset=["target"])
    rows = [{"measure": measure, "targets": len(measured), "mean": measured[measure].mean(),
             "sd": measured[measure].std(), "median": measured[measure].median()}
            for measure in ("accuracy_deg", "precision_deg")]
    return pd.DataFrame(rows)
