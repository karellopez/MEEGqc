"""How long things took: one way to write a duration, and a run's timings.

Every processing time MEEGqc prints, logs or shows is written by
:func:`format_duration`, always with every unit and at a fixed width, so
durations line up in a column and never change format as they grow::

    0 d 00 h 00 min 03 s
    0 d 01 h 12 min 40 s

A recording's processing is timed stage by stage with a :class:`StageTimer`
(initial processing, each metric, the plugin references, writing, the
summaries, in the BIDS layout the BIDS-defined files). The run
gathers every recording's stages into rows, writes them to
``<log>_timings.tsv`` beside the run's log (one row per recording and stage)
and ends the log with :func:`timing_table`: the wall time against the time
the recordings took together, the stages, the subjects and the slowest
recordings.

Lengths of signal ("this recording is 59.2 s") are not processing times and
keep their own format.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

from meg_qc.logs import recording_label
from meg_qc.outputs import write

#: Columns of a timings file, in order.
TIMINGS_COLUMNS = ("subject", "recording", "stage", "started", "seconds", "process")

#: Stage names a recording's processing is timed by, with how they read.
STAGE_LABELS = {
    "initial_processing": "Initial processing",
    "STD": "STD",
    "PSD": "PSD",
    "PTP_manual": "Peak-to-peak",
    "references": "Plugin references",
    "ECG": "ECG",
    "EOG": "EOG",
    "Head": "Head motion",
    "Muscle": "Muscle",
    "write": "Writing results",
    "summaries": "Summaries",
    "bids_files": "BIDS-defined files",
    "other": "Other (setup, cleanup)",
    "report": "Report",
}

#: How many of the slowest recordings the table names.
SLOWEST = 5


def format_duration(seconds: Optional[float]) -> str:
    """``seconds`` as ``0 d 00 h 06 min 13 s``, rounded to the second.

    Every unit is always written and hours, minutes and seconds take two
    digits, so durations line up whatever their size. Negative values read
    as zero; ``None`` and values that are not finite read as ``n/a``.
    """
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(value):
        return "n/a"
    total = int(max(0.0, value) + 0.5)
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{days} d {hours:02d} h {minutes:02d} min {secs:02d} s"


@dataclass
class Stage:
    """One timed part of a recording's processing."""

    name: str
    started: float
    seconds: float = 0.0


class StageTimer:
    """Times the stages of one recording, in the order they ran.

    ``with timer.stage("STD") as stage: ...`` records the stage when the
    block ends, also when it raises, and ``stage.seconds`` then holds its
    duration. :meth:`records` adds the time not spent in any stage as
    ``other``, so a recording's stages add up to its total.
    """

    def __init__(self) -> None:
        self.stages: List[Stage] = []
        self._started = time.time()
        self._clock = time.perf_counter()

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[Stage]:
        record = Stage(name=name, started=time.time())
        start = time.perf_counter()
        try:
            yield record
        finally:
            record.seconds = time.perf_counter() - start
            self.stages.append(record)

    def carve_out(self, stage: Stage, name: str, seconds: float, started: float) -> None:
        """Report ``seconds`` of ``stage`` as their own stage ``name``: work
        done inside a stage on its behalf (a plugin's reference, computed by
        the ECG metric that needed it)."""
        seconds = min(max(0.0, float(seconds)), stage.seconds)
        stage.seconds -= seconds
        self.stages.append(Stage(name=name, started=started, seconds=seconds))

    def elapsed(self) -> float:
        """Seconds since the timer was made."""
        return time.perf_counter() - self._clock

    def records(self) -> List[Dict]:
        """The stages as plain dicts (what a worker process returns)."""
        out = [{"stage": s.name, "started": s.started, "seconds": s.seconds} for s in self.stages]
        other = self.elapsed() - sum(s.seconds for s in self.stages)
        if other > 0:
            out.append({"stage": "other", "started": self._started, "seconds": other})
        return out


class Laps:
    """A run's phases, timed one after the other: ``lap(label)`` ends the
    phase that started when the previous one ended."""

    def __init__(self) -> None:
        self._start = self._last = time.perf_counter()
        self.phases: List[tuple] = []

    def lap(self, label: str) -> None:
        now = time.perf_counter()
        self.phases.append((label, now - self._last))
        self._last = now

    def elapsed(self) -> float:
        return time.perf_counter() - self._start


def rows_from_results(results: Iterable[Optional[Dict]]) -> List[Dict]:
    """Timing rows of a run's recordings, from what each one returned
    (``sub``, ``recording``, ``timings``, ``process``)."""
    rows: List[Dict] = []
    for result in results:
        if not result:
            continue
        for item in result.get("timings") or []:
            rows.append({
                "subject": f"sub-{result.get('sub')}" if result.get("sub") else "",
                "recording": recording_label(result.get("recording") or result.get("file") or ""),
                "stage": item.get("stage", ""),
                "started": item.get("started"),
                "seconds": float(item.get("seconds") or 0.0),
                "process": result.get("process", ""),
            })
    return rows


def _iso(epoch: Optional[float]) -> str:
    if epoch is None:
        return "n/a"
    return dt.datetime.fromtimestamp(float(epoch)).isoformat(timespec="milliseconds")


def write_timings(path, rows: Sequence[Dict]) -> Path:
    """Write ``rows`` as a tab-separated file with :data:`TIMINGS_COLUMNS`.

    ``started`` is local time to the millisecond, ``seconds`` has three
    decimals, ``process`` is the id of the process that did the work."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        writer.writerow(TIMINGS_COLUMNS)
        for row in rows:
            writer.writerow([
                row.get("subject") or "n/a",
                row.get("recording") or "n/a",
                row.get("stage") or "n/a",
                _iso(row.get("started")),
                f"{float(row.get('seconds') or 0.0):.3f}",
                row.get("process") or "n/a",
            ])
    return path


def _label(stage: str) -> str:
    return STAGE_LABELS.get(stage, stage)


def _columns(header: Sequence[str], body: Sequence[Sequence[str]], indent: str = "  ",
             right: Sequence[int] = ()) -> List[str]:
    """Rows as aligned columns; columns listed in ``right`` align right."""
    table = [list(header)] + [list(r) for r in body]
    widths = [max(len(str(r[i])) for r in table) for i in range(len(header))]
    lines = []
    for r in table:
        cells = [str(c).rjust(w) if i in right else str(c).ljust(w)
                 for i, (c, w) in enumerate(zip(r, widths))]
        lines.append((indent + "   ".join(cells)).rstrip())
    return lines


def timing_table(rows: Sequence[Dict], *, wall_seconds: float, workers: Optional[int] = None,
                 phases: Sequence[tuple] = (), detail_file: Optional[str] = None,
                 unit: str = "recording") -> List[str]:
    """The lines that end a run's log: how long the run took and where.

    ``rows`` are the run's timing rows (:func:`rows_from_results`),
    ``wall_seconds`` the run's own duration, ``phases`` the run's parts as
    ``(label, seconds)`` (finding the recordings, computing them, writing the
    dataset's files). ``unit`` names what a row's recording is (``recording``,
    ``report``)."""
    lines = ["Timings" + (f" (every {unit} and stage: {detail_file})" if detail_file else ""), ""]
    totals: Dict[tuple, float] = {}
    for row in rows:
        key = (row.get("subject", ""), row.get("recording", ""))
        totals[key] = totals.get(key, 0.0) + float(row.get("seconds") or 0.0)
    summed = sum(totals.values())

    head = [["Wall time", format_duration(wall_seconds),
             f"{workers} worker(s)" if workers else ""]]
    if totals:
        at_once = summed / wall_seconds if wall_seconds > 0 else 0.0
        head.append([f"{unit.capitalize()}s, summed", format_duration(summed),
                     f"{len(totals)} {unit}(s), {at_once:.1f} at a time on average"])
    lines += [line for line in _columns(["", "", ""], head)[1:]]

    if phases:
        lines.append("")
        lines += _columns(["Run phase", "Time"], [[label, format_duration(sec)] for label, sec in phases])

    if not rows:
        return lines

    by_stage: Dict[str, List[float]] = {}
    for row in rows:
        by_stage.setdefault(row.get("stage", ""), []).append(float(row.get("seconds") or 0.0))
    # A run of one stage per recording (a report) has nothing to break down.
    staged = len([s for s in by_stage if s != "other"]) > 1
    if staged:
        order = ([s for s in STAGE_LABELS if s in by_stage and s != "other"]
                 + [s for s in by_stage if s not in STAGE_LABELS]
                 + (["other"] if "other" in by_stage else []))
        body = []
        for stage in order:
            values = by_stage[stage]
            total = sum(values)
            share = 100.0 * total / summed if summed > 0 else 0.0
            body.append([_label(stage), format_duration(total), format_duration(total / len(values)),
                         str(len(values)), f"{share:.0f} %"])
        lines.append("")
        lines += _columns(["Stage", "Summed", f"Mean per {unit}", f"{unit.capitalize()}s", "Share"],
                          body, right=(3, 4))

    by_subject: Dict[str, List[float]] = {}
    for (subject, _recording), total in totals.items():
        by_subject.setdefault(subject or "n/a", []).append(total)
    if len(by_subject) > 1 or unit == "recording":
        lines.append("")
        lines += _columns(["Subject", "Time", f"{unit.capitalize()}s"],
                          [[s, format_duration(sum(v)), str(len(v))] for s, v in sorted(by_subject.items())],
                          right=(2,))

    slowest = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:SLOWEST]
    if len(totals) > 1:
        body = []
        for (subject, recording), total in slowest:
            line = [recording or subject, format_duration(total)]
            if staged:
                stages = [r for r in rows if (r.get("subject", ""), r.get("recording", "")) == (subject, recording)
                          and r.get("stage") != "other"]
                longest = max(stages, key=lambda r: float(r.get("seconds") or 0.0), default=None)
                line.append(f"{_label(longest['stage'])}, {format_duration(longest['seconds'])}"
                            if longest else "")
            body.append(line)
        lines.append("")
        lines += _columns([f"Slowest {unit}s", "Time"] + (["Longest stage"] if staged else []), body)
    return lines


def end_log_with_timings(analysis, log_file, rows: Sequence[Dict], *, wall_seconds: float,
                         workers: Optional[int] = None, phases: Sequence[tuple] = (),
                         unit: str = "recording") -> Optional[Path]:
    """Write ``rows`` as the timings of the run whose log is ``log_file`` (a
    :class:`meg_qc.logs.LogFile` of ``analysis``, an
    :class:`meg_qc.outputs.Analysis`), named by the run (``log_file.run``;
    the MEEGqc layout puts it beside the log, ``<log name>_timings.tsv``).
    Then end the log with :func:`timing_table`. Returns the timings file, or
    ``None`` when nothing was timed."""
    if not rows:
        return None
    path = write(analysis, "timings", rows, run_log=log_file.run)
    print(f"___MEGqc___: Timings by {unit} and stage written to {path}")
    log_file.write_raw("")
    for line in timing_table(rows, wall_seconds=wall_seconds, workers=workers, phases=phases,
                             detail_file=path.name, unit=unit):
        log_file.write_raw(line)
    return path
