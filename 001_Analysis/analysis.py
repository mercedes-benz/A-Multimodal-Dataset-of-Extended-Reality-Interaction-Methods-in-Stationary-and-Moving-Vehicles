# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Run the manuscript analyses and export their result tables."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "000_Preprocessing")]

from AnnotationValidity import drive_label_sensitivity
from DataOverview import fitts_filter_audit, gaze_calibration, session_durations
from DatasetIntegrity import hand_tracking_loss, known_issues, logging_stalls, release_audit
import session_io
from session_progress import session_progress
from TemporalAlignment import alignment_summary, selection_event_offsets, signal_pair_offsets, source_rates


class AnalysisRunner:
    """Run every analysis on all sessions and write one folder of CSV files per analysis."""

    def __init__(self, release_root, output_dir, raw_root=None, workers=4):
        self.release_root = Path(release_root).resolve(strict=True)
        self.raw_root = Path(raw_root).resolve(strict=True) if raw_root else None
        self.output_dir = Path(output_dir).resolve()
        self.workers = workers

    def run(self):
        print("Checking input files", flush=True)
        files = session_io.release_files(self.release_root)
        self.files, self.sessions = list(files.values()), list(files)
        self.prepare_output()
        self.data_overview()
        self.dataset_integrity()
        self.annotation_validity()
        self.temporal_alignment()

    def prepare_output(self):
        inputs = [root for root in (self.release_root, self.raw_root) if root]
        for root in inputs:
            if root == self.output_dir or root in self.output_dir.parents or self.output_dir in root.parents:
                raise ValueError(f"Output directory must not overlap the input root {root}")
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise ValueError(f"Output directory {self.output_dir} is not empty")
        if any(path.is_symlink() for path in self.release_root.rglob("*")):
            raise ValueError("The release root must not contain links")
        if self.raw_root:
            for session in self.sessions:
                for stream in session_io.RAW_STREAMS:
                    session_io.raw_log(self.raw_root, session, stream)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def map(self, step, function, *arguments):
        total = min(map(len, arguments))
        with session_progress(step, total) as advance:
            if self.workers == 1:
                results = []
                for result in map(function, *arguments):
                    results.append(result)
                    advance()
                return results
            with ProcessPoolExecutor(self.workers) as pool:
                futures = {pool.submit(function, *args): i for i, args in enumerate(zip(*arguments))}
                indexed_results = {}
                for future in as_completed(futures):
                    indexed_results[futures[future]] = future.result()
                    advance()
                return [indexed_results[i] for i in range(total)]

    def write(self, analysis, name, rows):
        folder = self.output_dir / analysis
        folder.mkdir(exist_ok=True)
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        print(f"Writing {analysis}/{name}.csv", flush=True)
        frame.to_csv(folder / f"{name}.csv", index=False)
        print(f"Wrote {len(frame)} rows to {analysis}/{name}.csv", flush=True)
        return frame

    def map_raw(self, step, function):
        return self.map(step, function, [self.raw_root] * len(self.sessions), self.sessions)

    def data_overview(self):
        sessions = self.write("DataOverview", "sessions",
                              self.map("DataOverview/sessions", session_durations.analyze_session, self.files))
        print("Summarizing session durations", flush=True)
        self.write("DataOverview", "durations", session_durations.summarize(sessions))
        if self.raw_root:
            print("Reading gaze calibration targets", flush=True)
            targets = self.write("DataOverview", "calibration_targets",
                                 gaze_calibration.read_targets(self.raw_root, self.sessions))
            print("Summarizing gaze calibration", flush=True)
            self.write("DataOverview", "calibration", gaze_calibration.summarize(targets))
            self.write("DataOverview", "fitts_filter",
                       self.map_raw("DataOverview/fitts_filter", fitts_filter_audit.analyze_session))

    def dataset_integrity(self):
        audits = self.map("DatasetIntegrity/sessions", release_audit.analyze_session, self.files)
        self.write("DatasetIntegrity", "sessions", [audit for audit, _ in audits])
        self.write("DatasetIntegrity", "labels", [row for _, labels in audits for row in labels])
        self.write("DatasetIntegrity", "known_issues",
                   self.map("DatasetIntegrity/known_issues", known_issues.analyze_session, self.files))
        self.write("DatasetIntegrity", "hand_tracking",
                   self.map("DatasetIntegrity/hand_tracking", hand_tracking_loss.analyze_session, self.files))
        if self.raw_root:
            self.write("DatasetIntegrity", "logging_stalls",
                       self.map("DatasetIntegrity/logging_stalls", logging_stalls.analyze_session,
                                [self.raw_root] * len(self.files), self.files))

    def annotation_validity(self):
        if not self.raw_root:
            return
        movement = [path for path in self.files if path.stem.endswith("_Movement")]
        results = [result for result in self.map("AnnotationValidity/baseline", drive_label_sensitivity.analyze_session,
                                                 [self.raw_root] * len(movement), movement) if result]
        self.write("AnnotationValidity", "baseline", [baseline for baseline, _ in results])
        variants = self.write("AnnotationValidity", "variants", [row for _, rows in results for row in rows])
        print("Summarizing drive label sensitivity", flush=True)
        self.write("AnnotationValidity", "summary", drive_label_sensitivity.summarize(variants))

    def temporal_alignment(self):
        pairs = self.write("TemporalAlignment", "sessions",
                           self.map("TemporalAlignment/sessions", signal_pair_offsets.analyze_session, self.files))
        events = self.write("TemporalAlignment", "events",
                            pd.concat(self.map("TemporalAlignment/events", selection_event_offsets.analyze_session,
                                               self.files), ignore_index=True))
        rates = None
        if self.raw_root:
            rates = self.write("TemporalAlignment", "source_rates",
                               self.map_raw("TemporalAlignment/source_rates", source_rates.analyze_session))
        print("Summarizing temporal alignment", flush=True)
        summary, values = alignment_summary.summarize(pairs, events, rates)
        self.write("TemporalAlignment", "summary", summary)
        self.write("TemporalAlignment", "values", values)
