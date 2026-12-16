# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

import pandas as pd

DTYPES = {
    "participant_id": "category",
    "handedness": "category",
    "visionCorrection": "category",
    "condition": "category",
    "movementCondition": "category",
}

def append_condition_headers(data, path, sep):
    headers = pd.read_csv(path, sep=sep, dtype=DTYPES, usecols=DTYPES)
    if len(headers) != 1 or headers.iloc[0].isna().any():
        raise ValueError(f"{path}: expected exactly one complete condition header row")

    for position, column in enumerate(DTYPES, start=1):
        data.insert(position, column, headers.at[0, column])

    return data
