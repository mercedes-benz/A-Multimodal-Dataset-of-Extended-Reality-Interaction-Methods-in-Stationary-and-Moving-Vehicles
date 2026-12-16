# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Study and release parameters shared by synchronization and analysis."""

GRID_STEP_MS = 5
GRID_STEP_S = GRID_STEP_MS / 1000
GRID_RATE_HZ = 1000 / GRID_STEP_MS
RESAMPLE_FREQUENCY = f"{GRID_STEP_MS}ms"
RAW_LOG_DIRNAME = "raw-logs"
LEGACY_RAW_LOG_DIRNAME = "raw_logs"

PARTICIPANTS = tuple(f"{pid:02d}" for pid in range(1, 27) if pid not in (4, 7))
METHODS = ("DirectTouch", "Handray", "GazePinch", "HeadGaze")
MOVEMENTS = ("Movement", "Standstill")

TRAILING_REPETITION = 43
# The initial phase (-1) and the first repetition after each break are not comparable.
FITTS_STATS_EXCLUDED_REPETITIONS = frozenset({-1, 7, 15, 23, 31, 39})
