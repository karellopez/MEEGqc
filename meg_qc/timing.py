"""How long things took: one way to write a duration, and a run's timings.

Every duration of work MEEGqc prints, logs or shows is written by
:func:`format_duration`, in one of two formats (:data:`DURATION_FORMATS`)::

    compact (the default)  42 s, 6 min 13 s, 2 h 05 min 03 s, 1 d 03 h 00 min 12 s
    fixed                  0 d 00 h 06 min 13 s (every unit, so durations line up)

The format is the user's preference ``duration_format`` (section
``display`` of :mod:`meg_qc.preferences`), the same for the terminal, the
log files and the GUI. A command reads it once when it starts
(:func:`use_duration_format`) and hands it to its worker processes. Lengths
of signal ("this recording is 59.2 s") are not durations of work and keep
their own form.

A recording's processing is timed stage by stage with a :class:`StageTimer`
(initial processing, each metric, the plugin references, writing, the
summaries, in the BIDS layout the BIDS-defined files), a run's own steps
with :class:`Laps`. Above them, every level has an elapsed time: a recording,
a subject (its first recording's start to its last recording's end), a
dataset (its start to its end, summaries and BIDS files included) and a run
over several datasets (:class:`Run`); and likewise a report run's subjects,
its dataset and the run. A level's ELAPSED time is its span on the clock,
from the first start to the last end of its parts (:func:`span_of`), never
the sum of parts that ran at the same time. Beside it stands its SUMMED
time: its parts' times added up, plus the time it spent outside its parts
(:func:`covered`); what the work would take one part after another, so the
two together say what the parallel workers saved.

Starts and ends are wall-clock times (``time.time()``, seconds since the
epoch): the worker processes' clocks and the parent's are then the same
clock, which a process's ``perf_counter`` is not (its reference point is
undefined across processes). Durations within a process are measured with
``perf_counter``, which no clock adjustment moves; an end is its start plus
that duration.

The run writes every row to ``<log>_timings.tsv`` beside its log
(:data:`TIMINGS_COLUMNS`, one row per level, phase and stage) and ends the log
with :func:`timing_table`.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

from meg_qc import preferences
from meg_qc.logs import recording_label
from meg_qc.outputs import write

# --------------------------------------------------------------------------- #
# Writing a duration
# --------------------------------------------------------------------------- #

#: The formats a duration can be written in, the default first.
DURATION_FORMATS = ("compact", "fixed")
#: The format used until a command or the GUI chooses one.
DEFAULT_DURATION_FORMAT = "compact"
#: Where the choice is kept: (section, key) of :mod:`meg_qc.preferences`.
DURATION_PREFERENCE = ("display", "duration_format")

_current = DEFAULT_DURATION_FORMAT


def duration_format_named(value, where: str = "") -> str:
    """``value`` as one of :data:`DURATION_FORMATS` (case and spaces
    ignored). Anything else is refused with a sentence naming the accepted
    ones; ``where`` says where the value was read."""
    name = str(value).strip().lower() if value is not None else ""
    if name in DURATION_FORMATS:
        return name
    raise ValueError(
        f"{str(value)!r}{' (' + where + ')' if where else ''} is not a duration format: the accepted "
        f"ones are compact ({_example('compact')}, the default) and fixed ({_example('fixed')}).")


def _example(style: str) -> str:
    return format_duration(373, style)


def chosen_duration_format(path: Optional[Path] = None) -> str:
    """The user's preference (:data:`DURATION_PREFERENCE` in the preferences
    file, :func:`meg_qc.preferences.preferences_path`); the default when it is
    not set. A value that is not a format is refused (ValueError)."""
    path = Path(path) if path is not None else preferences.preferences_path()
    value = preferences.read(*DURATION_PREFERENCE, path=path)
    if value is None:
        return DEFAULT_DURATION_FORMAT
    return duration_format_named(value, where=f"duration_format in {path}")


def use_duration_format(style: Optional[str] = None) -> str:
    """Write this process's durations in ``style``, or, when None, in the
    user's preference (:func:`chosen_duration_format`). Returns the format."""
    global _current
    _current = chosen_duration_format() if style is None else duration_format_named(style)
    return _current


def current_duration_format() -> str:
    """The format this process writes durations in."""
    return _current


def save_duration_format(style: str, path: Optional[Path] = None) -> Path:
    """Keep ``style`` as the user's preference and use it in this process.
    Returns the preferences file."""
    style = duration_format_named(style)
    written = preferences.write(*DURATION_PREFERENCE, style, path=path)
    use_duration_format(style)
    return written


def format_duration(seconds: Optional[float], style: Optional[str] = None) -> str:
    """``seconds`` as a duration, rounded to the second, in ``style`` (one of
    :data:`DURATION_FORMATS`; None: this process's format).

    compact: only the units needed, from the largest present down to seconds,
    each after the first with two digits (``42 s``, ``6 min 13 s``,
    ``2 h 05 min 03 s``, ``1 d 03 h 00 min 12 s``). fixed: every unit
    (``0 d 00 h 06 min 13 s``). Negative values read as zero; ``None`` and
    values that are not finite read as ``n/a``.
    """
    style = _current if style is None else duration_format_named(style)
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
    if style == "fixed" or days:
        return f"{days} d {hours:02d} h {minutes:02d} min {secs:02d} s"
    if hours:
        return f"{hours} h {minutes:02d} min {secs:02d} s"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


# --------------------------------------------------------------------------- #
# Spans: elapsed time on the clock
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Span:
    """From ``started`` to ``ended``, wall-clock seconds since the epoch."""

    started: float
    ended: float

    @property
    def seconds(self) -> float:
        """Its elapsed time (s)."""
        return max(0.0, self.ended - self.started)


def span_of(spans: Iterable[Optional[Span]]) -> Optional[Span]:
    """From the first start to the last end of ``spans``: the elapsed time of
    what they are the parts of. None when there are none."""
    spans = [s for s in spans if s is not None]
    if not spans:
        return None
    return Span(min(s.started for s in spans), max(s.ended for s in spans))


def covered(spans: Iterable[Optional[Span]]) -> float:
    """How long at least one of ``spans`` was running (s): the length of
    their union. Parts that overlap or nest count once, a gap between parts
    not at all."""
    total, end = 0.0, None
    for span in sorted((s for s in spans if s is not None), key=lambda s: s.started):
        if end is None or span.started > end:
            total += span.seconds
            end = span.ended
        elif span.ended > end:
            total += span.ended - end
            end = span.ended
    return total


# --------------------------------------------------------------------------- #
# Timing a recording's stages and a run's phases
# --------------------------------------------------------------------------- #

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

#: The phases of a dataset's calculation, the steps it does itself outside
#: its recordings, with how they read.
PHASE_LABELS = {
    "setup": "Settings and the list of recordings",
    "computing": "Computing the recordings",
    "dataset_summaries": "Recording and dataset summaries",
    "run_files": "Settings snapshot, description and error files",
    "gqi_tables": "Global Quality Index tables",
    "finish": "Description and temporary files",
}

#: How many of the slowest recordings the table names.
SLOWEST = 5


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
    ``other``, so a recording's stages add up to its total; :meth:`span` is
    the recording's span.
    """

    def __init__(self) -> None:
        self.stages: List[Stage] = []
        self.started = time.time()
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

    def span(self) -> Dict[str, float]:
        """From when the timer was made to now, as plain numbers (what a
        worker process returns): ``started`` and ``ended``."""
        return {"started": self.started, "ended": self.started + self.elapsed()}

    def records(self) -> List[Dict]:
        """The stages as plain dicts (what a worker process returns)."""
        out = [{"stage": s.name, "started": s.started, "seconds": s.seconds} for s in self.stages]
        other = self.elapsed() - sum(s.seconds for s in self.stages)
        if other > 0:
            out.append({"stage": "other", "started": self.started, "seconds": other})
        return out


@dataclass
class Phase:
    """One step a run did itself (:class:`Laps`)."""

    name: str
    started: float
    seconds: float


class Laps:
    """A run's phases, timed one after the other: ``lap(name)`` ends the
    phase that started when the previous one ended (``name``: a key of
    :data:`PHASE_LABELS`, or any text)."""

    def __init__(self) -> None:
        self.started = time.time()
        self._start = self._last = time.perf_counter()
        self.phases: List[Phase] = []

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.phases.append(Phase(name, self.started + (self._last - self._start), now - self._last))
        self._last = now

    def elapsed(self) -> float:
        return time.perf_counter() - self._start

    def span(self) -> Span:
        """From when the laps began to now."""
        return Span(self.started, self.started + self.elapsed())


@dataclass
class Part:
    """One part of a :class:`Run`: a dataset's calculation, one report."""

    name: str
    span: Span
    summed: Optional[float]


class Run:
    """A command's run over several parts, each with its own log (the
    datasets of a calculation, the reports of a report run). Each log adds
    its part when it ends (:func:`end_log_with_timings`); the last one, which
    ends the run, also records the whole run. ``parts``: how many parts the
    run has; ``noun``: what one part is called in the table (``dataset``,
    ``report``)."""

    def __init__(self, parts: int, noun: str = "dataset") -> None:
        self.started = time.time()
        self.expected = int(parts)
        self.noun = noun
        self.parts: List[Part] = []

    def add(self, name: str, span: Span, summed: Optional[float]) -> None:
        self.parts.append(Part(name, span, summed))

    @property
    def last(self) -> bool:
        """True once its last part was added, when it has more than one."""
        return self.expected > 1 and len(self.parts) == self.expected

    def span(self) -> Span:
        """From the run's start to its last part's end (now while none
        ended)."""
        ended = max((p.span.ended for p in self.parts), default=time.time())
        return Span(self.started, max(self.started, ended))

    def summed(self) -> float:
        """Its parts' summed times (a part whose own parts were not timed
        counts with its elapsed time), plus the run's own time outside them."""
        span = self.span()
        own = max(0.0, span.seconds - covered(p.span for p in self.parts))
        return sum(p.span.seconds if p.summed is None else p.summed for p in self.parts) + own

    def row(self) -> Dict:
        """The run's row of a timings file."""
        span = self.span()
        return {"level": "run", "started": span.started, "ended": span.ended, "seconds": span.seconds,
                "summed_seconds": self.summed(), "parts": len(self.parts)}

    def sentence(self) -> str:
        """How long the run took, for the terminal and the GUI's log."""
        span = self.span()
        return (f"elapsed {format_duration(span.seconds)} (from {_clock(span.started)} to "
                f"{_clock(span.ended)}), {format_duration(self.summed())} of work added up")


# --------------------------------------------------------------------------- #
# Rows of a timings file
# --------------------------------------------------------------------------- #

#: Columns of a timings file, in order: the six M1 wrote, then what level a
#: row is, when it ended, the summed time of its parts and how many parts.
TIMINGS_COLUMNS = ("subject", "recording", "stage", "started", "seconds", "process",
                   "level", "ended", "summed_seconds", "parts")

#: What a row of a timings file can be, from the whole run down.
LEVELS = ("run", "datasets", "dataset", "phase", "subject", "recording", "stage")

#: How a level reads in the table.
LEVEL_LABELS = {"run": "Run", "datasets": "Datasets", "dataset": "Dataset", "phase": "Phase",
                "subject": "Subject", "recording": "Recording", "stage": "Stage"}


def _unit_span(result: Dict, stages: Sequence[Dict]) -> Span:
    given = result.get("span")
    if given:
        return Span(float(given["started"]), float(given["ended"]))
    starts = [float(s["started"]) for s in stages if s.get("started") is not None]
    if not starts:
        return Span(0.0, sum(float(s.get("seconds") or 0.0) for s in stages))
    return Span(min(starts), max(float(s["started"]) + float(s.get("seconds") or 0.0)
                                 for s in stages if s.get("started") is not None))


def rows_from_results(results: Iterable[Optional[Dict]]) -> List[Dict]:
    """Timing rows of a run's units, from what each one returned (``sub``,
    ``recording``, ``timings``, ``span``, ``process``): one row per unit
    (level ``recording``, or ``subject`` for a subject's report, which names
    no recording) followed by one per stage of it."""
    rows: List[Dict] = []
    for result in results:
        if not result or not result.get("timings"):
            continue
        subject = f"sub-{result.get('sub')}" if result.get("sub") else ""
        recording = recording_label(result.get("recording") or result.get("file") or "")
        process = result.get("process", "")
        stages = list(result.get("timings") or [])
        span = _unit_span(result, stages)
        rows.append({
            "level": "recording" if recording else "subject", "subject": subject, "recording": recording,
            "stage": "", "started": span.started, "ended": span.ended, "seconds": span.seconds,
            "summed_seconds": sum(float(s.get("seconds") or 0.0) for s in stages), "parts": len(stages),
            "process": process,
        })
        for item in stages:
            seconds = float(item.get("seconds") or 0.0)
            started = item.get("started")
            rows.append({
                "level": "stage", "subject": subject, "recording": recording, "stage": item.get("stage", ""),
                "started": started, "ended": None if started is None else float(started) + seconds,
                "seconds": seconds, "process": process,
            })
    return rows


def _span_of_row(row: Dict) -> Optional[Span]:
    if row.get("started") is None or row.get("ended") is None:
        return None
    return Span(float(row["started"]), float(row["ended"]))


def _units(rows: Sequence[Dict]) -> List[Dict]:
    """The rows of the units a log timed (recordings, or subjects' reports)."""
    return [r for r in rows if r.get("level") in ("recording", "subject") and not r.get("_aggregate")]


def level_rows(rows: Sequence[Dict], *, span: Span, level: str = "dataset", phases: Sequence[Phase] = (),
               process=None) -> List[Dict]:
    """``rows`` (:func:`rows_from_results`) with the levels above them, from
    the top down: the row of everything the log covers (``level``: dataset,
    or datasets for a report of several, over ``span``), its phases, a row
    per subject when the units are recordings, then the units and their
    stages as given.

    The top row's summed time is its units' summed times plus its own time
    outside them (its span less the time at least one unit ran); None when
    it timed no unit. A subject's elapsed time is the span of its
    recordings; its summed time is theirs added up (a gap between its
    recordings is other subjects' work, not its own).
    """
    units = _units(rows)
    top = {"level": level, "started": span.started, "ended": span.ended, "seconds": span.seconds,
           "summed_seconds": None, "parts": None, "process": process}
    if units:
        own = max(0.0, span.seconds - covered(_span_of_row(u) for u in units))
        top["summed_seconds"] = sum(float(u.get("summed_seconds") or 0.0) for u in units) + own
        top["parts"] = len(units)
    out = [top]
    for phase in phases:
        out.append({"level": "phase", "stage": phase.name, "started": phase.started,
                    "ended": phase.started + phase.seconds, "seconds": phase.seconds, "process": process})
    recordings = [u for u in units if u["level"] == "recording"]
    by_subject: Dict[str, List[Dict]] = {}
    for unit in recordings:
        by_subject.setdefault(unit.get("subject") or "", []).append(unit)
    for subject in sorted(by_subject):
        parts = by_subject[subject]
        subject_span = span_of(_span_of_row(u) for u in parts)
        if subject_span is None:
            continue
        out.append({"level": "subject", "subject": subject, "started": subject_span.started,
                    "ended": subject_span.ended, "seconds": subject_span.seconds,
                    "summed_seconds": sum(float(u.get("summed_seconds") or 0.0) for u in parts),
                    "parts": len(parts), "_aggregate": True})
    out.extend(dict(r, level=r.get("level") or "stage") for r in rows)
    return out


def _iso(epoch: Optional[float]) -> str:
    if epoch is None:
        return "n/a"
    return dt.datetime.fromtimestamp(float(epoch)).isoformat(timespec="milliseconds")


def _number(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{number:.{digits}f}" if math.isfinite(number) else "n/a"


def _count(value) -> str:
    if value is None or value == "":
        return "n/a"
    return str(int(value))


def write_timings(path, rows: Sequence[Dict]) -> Path:
    """Write ``rows`` as a tab-separated file with :data:`TIMINGS_COLUMNS`.

    ``started`` and ``ended`` are local time to the millisecond, ``seconds``
    (a level's elapsed time, a stage's duration) and ``summed_seconds`` have
    three decimals, ``process`` is the id of the process that did the work;
    what does not apply to a row is ``n/a``."""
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
                _number(row.get("seconds") or 0.0),
                row.get("process") or "n/a",
                row.get("level") or "stage",
                _iso(row.get("ended")),
                _number(row.get("summed_seconds")),
                _count(row.get("parts")),
            ])
    return path


# --------------------------------------------------------------------------- #
# The table a log ends with
# --------------------------------------------------------------------------- #

def _label(stage: str) -> str:
    return STAGE_LABELS.get(stage, stage)


def _phase_label(name: str) -> str:
    return PHASE_LABELS.get(name, name)


def _clock(epoch: Optional[float], with_date: bool = False) -> str:
    if epoch is None:
        return "n/a"
    moment = dt.datetime.fromtimestamp(float(epoch))
    return moment.strftime("%Y-%m-%d %H:%M:%S" if with_date else "%H:%M:%S")


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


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


def timing_table(rows: Sequence[Dict], *, name: str = "", workers: Optional[int] = None,
                 detail_file: Optional[str] = None, unit: str = "recording",
                 run: Optional[Run] = None) -> List[str]:
    """The lines that end a run's log: how long each level took and where
    the time went.

    ``rows`` are the log's rows (:func:`level_rows`, the run's row first when
    there is one), ``name`` names the top level (the dataset), ``unit`` what a
    unit is (``recording``, ``report``), ``run`` the run this log ended (its
    parts are listed)."""
    units = _units(rows)
    what = f"every level, {unit} and stage" if units else "every level"
    lines = ["Timings" + (f" ({what}: {detail_file})" if detail_file else ""), "",
             "  Elapsed: on the clock, from the first start to the last end. Summed: the times of the",
             "  parts added up, what the work would take one part after another.", ""]
    tops = [r for r in rows if r.get("level") in ("run", "datasets", "dataset")]
    starts = [r["started"] for r in rows if r.get("level") != "stage" and r.get("started") is not None]
    ends = [r["ended"] for r in rows if r.get("level") != "stage" and r.get("ended") is not None]
    with_date = bool(starts and ends) and _clock(min(starts), True)[:10] != _clock(max(ends), True)[:10]

    def span_cells(row):
        return [_clock(row.get("started"), with_date), _clock(row.get("ended"), with_date),
                format_duration(row.get("seconds")), format_duration(row.get("summed_seconds"))]

    if run is not None and run.parts:
        body = [["The whole run"] + span_cells(run.row())]
        for part in run.parts:
            body.append([part.name] + span_cells({"started": part.span.started, "ended": part.span.ended,
                                                  "seconds": part.span.seconds, "summed_seconds": part.summed}))
        lines += _columns([f"Run over {_plural(len(run.parts), run.noun)}", "Started", "Ended",
                           "Elapsed", "Summed"], body, right=(3, 4))
        lines.append("")

    unit_word = "recording" if unit == "recording" else unit
    body = []
    for row in tops:
        if row["level"] == "run":
            continue
        parts = row.get("parts")
        body.append([LEVEL_LABELS[row["level"]], name or "n/a"] + span_cells(row)
                    + [_plural(int(parts), unit_word) if parts else "n/a"])
    subject_rows = [r for r in rows if r.get("level") == "subject"]
    for row in subject_rows:
        parts = row.get("parts")
        body.append(["Subject", row.get("subject") or "n/a"] + span_cells(row)
                    + [_plural(int(parts), "recording") if row.get("_aggregate") and parts else ""])
    lines += _columns(["Level", "Name", "Started", "Ended", "Elapsed", "Summed", "Parts"], body,
                      right=(4, 5))

    if units:
        summed = sum(float(u.get("seconds") or 0.0) for u in units)
        busy = covered(_span_of_row(u) for u in units)
        at_once = summed / busy if busy > 0 else 0.0
        lines.append("")
        lines.append(f"  {_plural(workers, 'worker') + ': ' if workers else ''}{_plural(len(units), unit_word)} "
                     f"took {format_duration(summed)} added up and {format_duration(busy)} on the clock, "
                     f"{at_once:.1f} at a time on average.")

    phases = [r for r in rows if r.get("level") == "phase"]
    if phases:
        lines.append("")
        lines += _columns(["Phase", "Started", "Elapsed"],
                          [[_phase_label(r.get("stage", "")), _clock(r.get("started"), with_date),
                            format_duration(r.get("seconds"))] for r in phases], right=(2,))

    stages = [r for r in rows if r.get("level") == "stage"]
    if not stages:
        return lines
    by_stage: Dict[str, List[float]] = {}
    for row in stages:
        by_stage.setdefault(row.get("stage", ""), []).append(float(row.get("seconds") or 0.0))
    total_stages = sum(sum(v) for v in by_stage.values())
    # A run of one stage per unit (a report) has nothing to break down.
    staged = len([s for s in by_stage if s != "other"]) > 1
    if staged:
        order = ([s for s in STAGE_LABELS if s in by_stage and s != "other"]
                 + [s for s in by_stage if s not in STAGE_LABELS]
                 + (["other"] if "other" in by_stage else []))
        body = []
        for stage in order:
            values = by_stage[stage]
            total = sum(values)
            share = 100.0 * total / total_stages if total_stages > 0 else 0.0
            body.append([_label(stage), format_duration(total), format_duration(total / len(values)),
                         str(len(values)), f"{share:.0f} %"])
        lines.append("")
        lines += _columns(["Stage", "Summed", f"Mean per {unit}", f"{unit.capitalize()}s", "Share"],
                          body, right=(1, 2, 3, 4))

    if len(units) > 1:
        slowest = sorted(units, key=lambda u: float(u.get("seconds") or 0.0), reverse=True)[:SLOWEST]
        body = []
        for u in slowest:
            line = [u.get("recording") or u.get("subject") or "n/a", _clock(u.get("started"), with_date),
                    format_duration(u.get("seconds"))]
            if staged:
                own = [r for r in stages if (r.get("subject"), r.get("recording")) == (u.get("subject"),
                                                                                    u.get("recording"))
                       and r.get("stage") != "other"]
                longest = max(own, key=lambda r: float(r.get("seconds") or 0.0), default=None)
                line.append(f"{_label(longest['stage'])}, {format_duration(longest['seconds'])}"
                            if longest else "")
            body.append(line)
        lines.append("")
        lines += _columns([f"Slowest {unit}s", "Started", "Elapsed"] + (["Longest stage"] if staged else []),
                          body, right=(2,))
    return lines


def end_log_with_timings(analysis, log_file, rows: Sequence[Dict], *, span: Span, name: str = "",
                         level: str = "dataset", workers: Optional[int] = None,
                         phases: Sequence[Phase] = (), unit: str = "recording",
                         run: Optional[Run] = None, part: Optional[str] = None) -> Path:
    """End the log ``log_file`` (a :class:`meg_qc.logs.LogFile` of
    ``analysis``, an :class:`meg_qc.outputs.Analysis`) with its timings.

    ``rows`` are its units' rows (:func:`rows_from_results`, possibly none),
    ``span`` what the log covers (``name``: the dataset, at ``level``),
    ``phases`` its own steps. When the log is a part of ``run``, it is added
    to it (named ``part``, else ``name``), and the run's last log also
    records the whole run. Writes every row as the run's timings
    (``log_file.run``; the MEEGqc layout puts them beside the log,
    ``<log name>_timings.tsv``), then the table. Returns the timings file."""
    all_rows = level_rows(rows, span=span, level=level, phases=phases, process=os.getpid())
    ended = None
    if run is not None:
        run.add(part or name or "n/a", span, all_rows[0]["summed_seconds"])
        if run.last:
            all_rows.insert(0, run.row())
            ended = run
    path = write(analysis, "timings", all_rows, run_log=log_file.run)
    print(f"___MEGqc___: Timings written to {path}")
    log_file.write_raw("")
    for line in timing_table(all_rows, name=name, workers=workers, detail_file=path.name, unit=unit, run=ended):
        log_file.write_raw(line)
    return path
