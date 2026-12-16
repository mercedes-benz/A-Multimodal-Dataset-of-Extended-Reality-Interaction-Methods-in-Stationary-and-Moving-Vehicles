# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Reproduce the manuscript analyses from the released files and optional raw logs."""

import argparse
from pathlib import Path

from analysis import AnalysisRunner
from dataset_config import LEGACY_RAW_LOG_DIRNAME, RAW_LOG_DIRNAME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True, help="Folder with the eight condition folders")
    parser.add_argument("--raw-root", type=Path,
                        help=f"Raw logs as <pid>/<method>/<movement>/{RAW_LOG_DIRNAME} "
                             f"(or {LEGACY_RAW_LOG_DIRNAME} if {RAW_LOG_DIRNAME} is absent)")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output folder")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    AnalysisRunner(args.release_root, args.out, args.raw_root, args.workers).run()


if __name__ == "__main__":
    main()
