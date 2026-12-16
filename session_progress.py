# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Mercedes-Benz Tech Innovation GmbH

"""Show session progress in a terminal or as periodic lines in a log."""

from contextlib import contextmanager
import sys

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn


@contextmanager
def session_progress(step, total, *, redirect_stdout=False):
    if sys.stdout.isatty():
        progress = Progress(TextColumn("{task.description}:"), BarColumn(),
                            TextColumn("{task.completed:.0f}/{task.total:.0f} sessions complete,"
                                       " {task.remaining:.0f} remaining"),
                            console=Console(file=sys.stdout), redirect_stdout=redirect_stdout, redirect_stderr=False)
        task = progress.add_task(step, total=total)
        with progress:
            yield lambda: progress.advance(task)
        return

    completed = 0
    interval = max(1, (total + 9) // 10)

    def report():
        print(f"{step}: {completed}/{total} sessions complete, {total - completed} remaining", flush=True)

    def advance():
        nonlocal completed
        completed += 1
        if completed % interval == 0 or completed == total:
            report()

    report()
    yield advance
