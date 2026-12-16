# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

import argparse
import sys
from pathlib import Path

import pandas as pd

repository_root = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(repository_root))

from synchronization.synchronizer import synchronize_session
from dataset_config import GRID_STEP_MS, LEGACY_RAW_LOG_DIRNAME, METHODS, MOVEMENTS, PARTICIPANTS, RAW_LOG_DIRNAME
from session_progress import session_progress


def find_sessions(input_dir):
    if input_dir.is_dir() and input_dir.name in (RAW_LOG_DIRNAME, LEGACY_RAW_LOG_DIRNAME):
        return [input_dir]

    sessions = {path.parent: path for path in input_dir.rglob(RAW_LOG_DIRNAME) if path.is_dir()}
    skipped = 0
    for path in input_dir.rglob(LEGACY_RAW_LOG_DIRNAME):
        if not path.is_dir():
            continue
        session = path.parent
        location = session.absolute()
        if (location.name in MOVEMENTS and location.parent.name in METHODS
                and location.parent.parent.name in PARTICIPANTS):
            sessions.setdefault(session, path)
        else:
            skipped += 1
    if skipped:
        print(f"Skipping {skipped} {LEGACY_RAW_LOG_DIRNAME} directories outside the study session layout", flush=True)
    return sorted(sessions.values())


def main():
    parser = argparse.ArgumentParser(
        description=f"Synchronize raw session logs on a {GRID_STEP_MS} ms timeline."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help=f"Raw log tree or a single {RAW_LOG_DIRNAME} or {LEGACY_RAW_LOG_DIRNAME} directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository_root / "SynchronizedData",
        help="Synchronized session CSVs (default: %(default)s)",
    )
    parser.add_argument(
        "--fitts-output-dir",
        type=Path,
        default=repository_root / "FittsLogs",
        help="Per-session Fitts selection-event CSVs (default: %(default)s)",
    )
    parser.add_argument(
        "--counts-output",
        type=Path,
        default=repository_root / "FittsSelectionCounts.csv", #This file is not included in the public release. Analyses that use them require access to the original logs.
        help="One CSV of raw-log Fitts selection filter counts, written after all sessions finish (default: %(default)s)",
    )
    args = parser.parse_args()

    print("Finding raw log directories", flush=True)
    sessions = find_sessions(args.input_dir)
    if not sessions:
        parser.error(f"No {RAW_LOG_DIRNAME} or supported {LEGACY_RAW_LOG_DIRNAME} directories found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.fitts_output_dir.mkdir(parents=True, exist_ok=True)
    args.counts_output.parent.mkdir(parents=True, exist_ok=True)
    selection_counts = []
    with session_progress("Preprocessing", len(sessions), redirect_stdout=True) as advance:
        for session in sessions:
            selection_counts.append(synchronize_session(session, args.output_dir, args.fitts_output_dir))
            advance()

    # Counted on the raw Fitts logs; not part of the released dataset
    print(f"Writing Fitts selection counts to {args.counts_output}", flush=True)
    pd.DataFrame(selection_counts).to_csv(args.counts_output, index=False, lineterminator="\r\n")
    print(
        f"Wrote Fitts selection counts of {len(selection_counts)} sessions to {args.counts_output}"
    )


if __name__ == "__main__":
    main()
