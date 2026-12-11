"""How long things took: one way to write a duration, and a run's timings.

Every duration of work MEEGqc prints, logs or shows is written by
:func:`format_duration`, in one of two formats (:data:`DURATION_FORMATS`)::

    compact (the default)  2.6 s, 42 s, 6 min 13 s, 2 h 05 min 03 s, 1 d 03 h 00 min 12 s
    fixed                  0 d 00 h 00 min 02.6 s, 0 d 00 h 06 min 13 s (every unit)

one decimal under ten seconds, whole seconds from ten seconds on.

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

Every run log has its timings in two files, each with the same columns on
every row (:class:`Timings`): ``<log>_timings.tsv`` (kind ``timings``,
:data:`TIMINGS_COLUMNS`), one row per level, what it is made of, when it
started and ended, its elapsed and summed times; and, when the log timed
stages, ``<log>_stages.tsv`` (kind ``stage_timings``,
:data:`STAGE_TIMINGS_COLUMNS`), one row per stage of the dataset and of each
recording. The log ends with :func:`timing_table`, the same rows in the
same words.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import io
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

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


#: Durations shorter than this many seconds keep one decimal (``2.6 s``);
#: from it on they are rounded to the whole second (``42 s``).
WHOLE_SECONDS_FROM = 10


def format_duration(seconds: Optional[float], style: Optional[str] = None) -> str:
    """``seconds`` as a duration in ``style`` (one of
    :data:`DURATION_FORMATS`; None: this process's format).

    Under :data:`WHOLE_SECONDS_FROM` seconds it keeps one decimal, rounded
    half up to the tenth (``0.4 s``, ``2.6 s``; 9.96 s rounds to ``10 s``);
    from 10 s on it is rounded half up to the whole second. compact: only the
    units needed, from the largest present down to seconds, each after the
    first with two digits (``2.6 s``, ``42 s``, ``6 min 13 s``,
    ``2 h 05 min 03 s``, ``1 d 03 h 00 min 12 s``). fixed: every unit, the
    seconds with two digits before the decimal (``0 d 00 h 00 min 02.6 s``,
    ``0 d 00 h 06 min 13 s``). Negative values read as zero; ``None`` and
    values that are not finite read as ``n/a``.
    """
    style = _current if style is None else duration_format_named(style)
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(value):
        return "n/a"
    value = max(0.0, value)
    tenths = int(value * 10 + 0.5)
    if tenths < WHOLE_SECONDS_FROM * 10:
        whole, tenth = divmod(tenths, 10)
        return (f"0 d 00 h 00 min {whole:02d}.{tenth} s" if style == "fixed" else f"{whole}.{tenth} s")
    total = int(value + 0.5)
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
    "family_measures": "GQI 2 family measures",
    "write": "Writing results",
    "summaries": "Summaries",
    "bids_files": "BIDS-defined files",
    "other": "Other (setup, cleanup)",
    "report": "Report",
}

#: The stages of a dataset's calculation, the steps it does itself outside
#: its recordings (its phases, timed by :class:`Laps`), with how they read.
PHASE_LABELS = {
    "setup": "Settings and the list of recordings",
    "computing": "Computing the recordings",
    "dataset_summaries": "Recording and dataset summaries",
    "run_files": "Settings snapshot, description and error files",
    "gqi_tables": "Global Quality Index tables",
    "finish": "Description and temporary files",
    # A conversion from one file layout to the other (meg_qc.outputs.convert).
    "conversion_files": "Writing the files in the other layout",
    "conversion_completed": "Summaries, files the layout defines and descriptions",
    "conversion_check": "Every file read in both layouts and compared",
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



@dataclass(frozen=True)
class Part:
    """One part of a :class:`Run`: a dataset's calculation or GQI, one step
    of a report run."""

    name: str
    span: Span
    #: Its summed time (s).
    summed: float
    #: What it is made of, as its timings file says (``2 recordings``).
    parts: str


class Run:
    """A command's run over several parts, each with its own log: the
    datasets of a calculation or of the GQI, the steps of a report run (one
    kind of report for one dataset, or across datasets). Each log adds its
    part when it ends (:func:`end_log_with_timings`); the last one, which
    ends the run, also records the whole run. ``parts``: how many parts the
    run has; ``noun``: what one part is called (``dataset``, ``step``);
    ``name``: what the run does, as its row names it (``Calculation``,
    ``Reports``, ``Global Quality Index``)."""

    def __init__(self, parts: int, noun: str = "dataset", name: str = "Calculation") -> None:
        self.started = time.time()
        self.expected = int(parts)
        self.noun = noun
        self.name = name
        self.parts: List[Part] = []

    def add(self, name: str, span: Span, summed: float, parts: str) -> None:
        self.parts.append(Part(name, span, float(summed), parts))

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
        """Its parts' summed times, plus the run's own time outside them."""
        span = self.span()
        own = max(0.0, span.seconds - covered(p.span for p in self.parts))
        return sum(p.summed for p in self.parts) + own

    def row(self) -> Dict:
        """The run's row of a timings file (:data:`TIMINGS_COLUMNS`)."""
        return _level("run", self.name, _plural(len(self.parts), self.noun), self.span(), self.summed())

    def sentence(self) -> str:
        """How long the run took, for the terminal and the GUI's log."""
        span = self.span()
        return (f"elapsed {format_duration(span.seconds)} (from {_clock(span.started)} to "
                f"{_clock(span.ended)}), {format_duration(self.summed())} of work added up")


# --------------------------------------------------------------------------- #
# The two timings files of a log: its levels and its stages
# --------------------------------------------------------------------------- #

#: Columns of a log's timings file (kind ``timings``), one row per level: what
#: it is, what it is made of, when it started and ended, and its elapsed and
#: summed times, each in seconds and as a duration in the user's format.
TIMINGS_COLUMNS = ("level", "name", "parts", "started", "ended", "elapsed_seconds", "elapsed",
                   "summed_seconds", "summed")

#: Columns of a log's stages file (kind ``stage_timings``), one row per stage
#: of the dataset and of each recording: whose stage it is, the stage (in
#: words and as MEEGqc times it), when it started and ended, its elapsed
#: time, and the process that did it.
STAGE_TIMINGS_COLUMNS = ("level", "name", "stage", "stage_id", "started", "ended", "elapsed_seconds",
                         "elapsed", "process")

#: What a row of a timings file can be, from the whole run down.
LEVELS = ("run", "datasets", "dataset", "subject", "recording")

#: How a level reads in the log's table.
LEVEL_LABELS = {"run": "Run", "datasets": "Datasets", "dataset": "Dataset", "subject": "Subject",
                "recording": "Recording"}

#: How deep below its dataset a level is drawn in the log's table.
_DEPTH = {"subject": 1, "recording": 2}


@dataclass(frozen=True)
class Timings:
    """What a log's two timings files hold, in order: its levels, top down
    (:data:`TIMINGS_COLUMNS`; each subject followed by its recordings), and
    its stages (:data:`STAGE_TIMINGS_COLUMNS`; the dataset's own, then each
    recording's in the order they ran). Durations in seconds; the files and
    the table write them in the user's format too."""

    levels: Tuple[Dict, ...]
    stages: Tuple[Dict, ...]


def _level(level: str, name: str, parts: str, span: Span, summed: float, **extra) -> Dict:
    return {"level": level, "name": name, "parts": parts, "started": span.started, "ended": span.ended,
            "elapsed_seconds": span.seconds, "summed_seconds": float(summed), **extra}


def _stage(level: str, name: str, stage_id: str, started: Optional[float], seconds: float, process) -> Dict:
    seconds = float(seconds or 0.0)
    return {"level": level, "name": name, "stage_id": stage_id, "started": started,
            "ended": None if started is None else float(started) + seconds, "elapsed_seconds": seconds,
            "process": process}


def _unit_span(result: Dict, stages: Sequence[Dict]) -> Span:
    given = result.get("span")
    if given:
        return Span(float(given["started"]), float(given["ended"]))
    starts = [float(s["started"]) for s in stages if s.get("started") is not None]
    if not starts:
        return Span(0.0, _summed(stages))
    return Span(min(starts), max(float(s["started"]) + float(s.get("seconds") or 0.0)
                                 for s in stages if s.get("started") is not None))


def units_from_results(results: Iterable[Optional[Dict]]) -> List[Dict]:
    """The units a run timed, from what each one returned (``sub``,
    ``recording``, ``timings``, ``span``, ``process``): a recording (level
    ``recording``), or a subject's report (level ``subject``: it names no
    recording), each with its span, its summed time (its stages added up),
    the process that did it and its ``stages`` in the order they ran. A
    result without timings is left out."""
    return [_unit_of(result) for result in results if result and result.get("timings")]


def _unit_of(result: Dict) -> Dict:
    """One unit of :func:`units_from_results`, from what it returned (its
    ``timings`` not empty)."""
    subject = f"sub-{result.get('sub')}" if result.get("sub") else ""
    recording = recording_label(result.get("recording") or result.get("file") or "")
    process = result.get("process", "")
    stages = list(result["timings"])
    level, name = ("recording", recording) if recording else ("subject", subject)
    return {
        "level": level, "name": name, "subject": subject, "span": _unit_span(result, stages),
        "summed_seconds": _summed(stages), "process": process,
        "stages": [_stage(level, name, s.get("stage", ""), s.get("started"), s.get("seconds"), process)
                   for s in stages],
    }


def _summed(stages: Sequence[Dict]) -> float:
    """The seconds of a unit's stages added up (a stage without seconds: 0)."""
    return sum(float(s.get("seconds") or 0.0) for s in stages)


def timings_of(units: Sequence[Dict], *, span: Span, name: str, level: str = "dataset",
               phases: Sequence[Phase] = (), unit: str = "recording", made: Optional[str] = None,
               process=None) -> Timings:
    """The levels and stages of a log that covers ``span`` (``name``: its
    dataset, at ``level``: ``dataset``, or ``datasets`` for a report of
    several), its own steps ``phases`` and the ``units`` it timed
    (:func:`units_from_results`, one ``unit`` each: ``recording``,
    ``report``).

    The top level is made of its units (``2 recordings``, ``0 recordings``
    when none was computed), or, when it timed none and ``made`` says what
    it made instead, of that (``1 report``). Its summed time is its units'
    summed times plus its own time outside them (its span less the time at
    least one unit ran), so a level that timed nothing inside it has its
    elapsed time as its summed time. A subject's elapsed time is the span of
    its recordings, its summed time theirs added up (a gap between them is
    other subjects' work, not its own); a subject's report is made of 1
    report; a recording of its stages. The stages are the dataset's own
    (``phases``, done by ``process``) and every recording's."""
    units = [u for u in units if u]
    levels = [_top_level(units, span, name, level, unit, made)]
    stages = [_stage(level, name, phase.name, phase.started, phase.seconds, process) for phase in phases]
    recording_levels, recording_stages = _recording_levels(units)
    levels += recording_levels + _subject_report_levels(units, unit)
    return Timings(tuple(levels), tuple(stages + recording_stages))


def _top_level(units: Sequence[Dict], span: Span, name: str, level: str, unit: str, made: Optional[str]) -> Dict:
    """The top level of :func:`timings_of`: made of its units (or of what it
    made, when it timed none), its summed time theirs plus its own time
    outside them."""
    own = max(0.0, span.seconds - covered(u["span"] for u in units))
    parts = made if made is not None and not units else _plural(len(units), unit)
    return _level(level, name, parts, span, sum(u["summed_seconds"] for u in units) + own)


def _recording_levels(units: Sequence[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """The levels of the recordings among ``units``, by subject (each subject
    that is named first, then its recordings), and their stages in that
    order."""
    by_subject: Dict[str, List[Dict]] = {}
    for item in units:
        if item["level"] == "recording":
            by_subject.setdefault(item["subject"], []).append(item)
    levels: List[Dict] = []
    stages: List[Dict] = []
    for subject in sorted(by_subject):
        recordings = by_subject[subject]
        if subject:
            levels.append(_level("subject", subject, _plural(len(recordings), "recording"),
                                 span_of(r["span"] for r in recordings),
                                 sum(r["summed_seconds"] for r in recordings)))
        for rec in recordings:
            levels.append(_level("recording", rec["name"], _plural(len(rec["stages"]), "stage"), rec["span"],
                                 rec["summed_seconds"], _unit=rec))
            stages.extend(rec["stages"])
    return levels, stages


def _subject_report_levels(units: Sequence[Dict], unit: str) -> List[Dict]:
    """The levels of the subjects' reports among ``units`` (each made of 1 ``unit``)."""
    return [_level("subject", item["name"], _plural(1, unit), item["span"], item["summed_seconds"], _unit=item)
            for item in units if item["level"] == "subject"]


def _iso(epoch: Optional[float]) -> str:
    if epoch is None:
        return "n/a"
    return dt.datetime.fromtimestamp(float(epoch)).isoformat(timespec="milliseconds")


def _number(value) -> str:
    return f"{float(value):.3f}"


def timings_tsv(levels: Sequence[Dict]) -> bytes:
    """The bytes of a log's timings file (kind ``timings``): ``levels``
    (:attr:`Timings.levels`) tab separated with :data:`TIMINGS_COLUMNS`,
    ``started`` and ``ended`` in local time to the millisecond, the seconds
    with three decimals, each beside its duration in the user's format
    (:func:`format_duration`). :func:`meg_qc.outputs.write` writes them."""
    return _tsv(TIMINGS_COLUMNS, (
        [row["level"], row["name"], row["parts"], _iso(row["started"]), _iso(row["ended"]),
         _number(row["elapsed_seconds"]), format_duration(row["elapsed_seconds"]),
         _number(row["summed_seconds"]), format_duration(row["summed_seconds"])] for row in levels))


def stage_timings_tsv(stages: Sequence[Dict]) -> bytes:
    """The bytes of a log's stages file (kind ``stage_timings``): ``stages``
    (:attr:`Timings.stages`) tab separated with :data:`STAGE_TIMINGS_COLUMNS`,
    times and durations as :func:`timings_tsv` writes them."""
    return _tsv(STAGE_TIMINGS_COLUMNS, (
        [row["level"], row["name"], stage_label(row["level"], row["stage_id"]), row["stage_id"],
         _iso(row["started"]), _iso(row["ended"]), _number(row["elapsed_seconds"]),
         format_duration(row["elapsed_seconds"]), row["process"]] for row in stages))


def _tsv(header: Sequence[str], body: Iterable[Sequence]) -> bytes:
    text = io.StringIO()
    writer = csv.writer(text, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    writer.writerows(body)
    return text.getvalue().encode("utf-8")


# --------------------------------------------------------------------------- #
# The table a log ends with
# --------------------------------------------------------------------------- #

def stage_label(level: str, stage_id: str) -> str:
    """How a stage reads: a dataset's own (:data:`PHASE_LABELS`) or a
    recording's (:data:`STAGE_LABELS`); an unknown one as it is named."""
    labels = PHASE_LABELS if level in ("dataset", "datasets") else STAGE_LABELS
    return labels.get(stage_id, stage_id)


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


#: The two lines that say what the table's words mean.
KEY = ("  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.",
       "  Summed: the times of its parts added up, what the work would take one part after another.")


def _shows_dates(levels: Sequence[Dict]) -> bool:
    """True when the levels start and end on more than one day: the table's
    clock times then carry the date."""
    moments = [m for r in levels for m in (r["started"], r["ended"])]
    return bool(moments) and _clock(min(moments), True)[:10] != _clock(max(moments), True)[:10]


def _span_cells(started, ended, elapsed, summed, with_date: bool) -> List[str]:
    """A row's Started, Ended, Elapsed and Summed cells."""
    return [_clock(started, with_date), _clock(ended, with_date), format_duration(elapsed),
            format_duration(summed)]


def _heading(files: Sequence[str]) -> List[str]:
    """The table's title (naming the timings ``files``, the levels' first)
    and the key to its words."""
    named = [f"{what} in {file}" for what, file in zip(("every level", "every stage"), files)]
    return ["Timings" + (f" ({'; '.join(named)})" if named else ""), "", *KEY, ""]


def _levels_block(levels: Sequence[Dict], with_date: bool) -> List[str]:
    """One row per level, a subject drawn below its dataset and a recording
    below its subject."""
    body = [["  " * _DEPTH.get(r["level"], 0) + LEVEL_LABELS[r["level"]], r["name"], r["parts"]]
            + _span_cells(r["started"], r["ended"], r["elapsed_seconds"], r["summed_seconds"], with_date)
            for r in levels]
    return _columns(["Level", "Name", "Parts", "Started", "Ended", "Elapsed", "Summed"], body, right=(5, 6))


def _run_block(run: Optional[Run], with_date: bool) -> List[str]:
    """One row per part of the run this log ended; nothing when there is no
    run or it has no part."""
    if run is None or not run.parts:
        return []
    body = [[p.name, p.parts] + _span_cells(p.span.started, p.span.ended, p.span.seconds, p.summed, with_date)
            for p in run.parts]
    return ["", f"  The run's {_plural(len(run.parts), run.noun)}",
            *_columns(["Name", "Parts", "Started", "Ended", "Elapsed", "Summed"], body, right=(4, 5))]


def _parallel_sentence(units: Sequence[Dict], workers: Optional[int], unit: str) -> List[str]:
    """How long the timed units took added up and on the clock, and how many
    ran at a time on average; nothing when none was timed."""
    if not units:
        return []
    summed = sum(u["span"].seconds for u in units)
    busy = covered(u["span"] for u in units)
    at_once = summed / busy if busy > 0 else 0.0
    return ["", f"  {_plural(workers, 'worker') + ': ' if workers else ''}{_plural(len(units), unit)} "
                f"took {format_duration(summed)} added up and {format_duration(busy)} on the clock, "
                f"{at_once:.1f} at a time on average."]


def _dataset_stages_block(stages: Sequence[Dict], with_date: bool) -> List[str]:
    """The dataset's own stages (its phases) in the order they ran; nothing
    when it timed none."""
    own = [s for s in stages if s["level"] in ("dataset", "datasets")]
    if not own:
        return []
    body = [[stage_label(s["level"], s["stage_id"]), _clock(s["started"], with_date),
             _clock(s["ended"], with_date), format_duration(s["elapsed_seconds"])] for s in own]
    return ["", "  Stages of the dataset", *_columns(["Stage", "Started", "Ended", "Elapsed"], body, right=(3,))]


def _stage_times(recordings: Sequence[Dict]) -> Dict[str, List[float]]:
    """Each stage's elapsed times over the ``recordings``, by stage, in the
    order the stages first appear."""
    by_stage: Dict[str, List[float]] = {}
    for rec in recordings:
        for s in rec["stages"]:
            by_stage.setdefault(s["stage_id"], []).append(s["elapsed_seconds"])
    return by_stage


def _stage_order(stages: Dict[str, List[float]]) -> List[str]:
    """The ``stages`` in the order MEEGqc runs them (:data:`STAGE_LABELS`),
    then those it has no words for, then the time outside every stage."""
    return ([s for s in STAGE_LABELS if s in stages and s != "other"]
            + [s for s in stages if s not in STAGE_LABELS]
            + (["other"] if "other" in stages else []))


def _recording_stages_block(recordings: Sequence[Dict]) -> List[str]:
    """Each stage added up over the ``recordings``, with its mean per
    recording, how many recordings had it and its share of their time;
    nothing when no recording timed a stage."""
    by_stage = _stage_times(recordings)
    if not by_stage:
        return []
    total_stages = sum(sum(v) for v in by_stage.values())
    body = []
    for stage in _stage_order(by_stage):
        values = by_stage[stage]
        total = sum(values)
        share = 100.0 * total / total_stages if total_stages > 0 else 0.0
        body.append([stage_label("recording", stage), format_duration(total),
                     format_duration(total / len(values)), str(len(values)), f"{share:.0f} %"])
    return ["", f"  Stages of the recordings, added up over {_plural(len(recordings), 'recording')}",
            *_columns(["Stage", "Summed", "Mean per recording", "Recordings", "Share"], body, right=(1, 2, 3, 4))]


def _longest_stage(unit: Dict) -> str:
    """A recording's longest stage and its time; '' when it has no stage but
    the time outside every stage."""
    own_stages = [s for s in unit["stages"] if s["stage_id"] != "other"]
    longest = max(own_stages, key=lambda s: s["elapsed_seconds"], default=None)
    return (f"{stage_label('recording', longest['stage_id'])}, "
            f"{format_duration(longest['elapsed_seconds'])}" if longest else "")


def _slowest_block(units: Sequence[Dict], unit: str, with_date: bool, stages: bool) -> List[str]:
    """The slowest of the ``units`` (at most :data:`SLOWEST`), slowest first,
    with each one's longest stage when they are recordings (``stages``);
    nothing for fewer than two units."""
    if len(units) <= 1:
        return []
    slowest = sorted(units, key=lambda u: u["span"].seconds, reverse=True)[:SLOWEST]
    body = []
    for u in slowest:
        line = [u["name"], _clock(u["span"].started, with_date), format_duration(u["span"].seconds)]
        body.append(line + [_longest_stage(u)] if stages else line)
    return ["", *_columns([f"Slowest {unit}s", "Started", "Elapsed"] + (["Longest stage"] if stages else []),
                          body, right=(2,))]


def timing_table(timings: Timings, *, workers: Optional[int] = None, files: Sequence[str] = (),
                 unit: str = "recording", run: Optional[Run] = None) -> List[str]:
    """The lines that end a run's log: the levels and stages of ``timings``
    as its files hold them, with the same words (``files``: their names, the
    levels' first), and where the time went.

    ``unit`` is what one timed unit is (``recording``, ``report``), ``run``
    the run this log ended (its parts are listed)."""
    levels = list(timings.levels)
    units = [r["_unit"] for r in levels if "_unit" in r]
    recordings = [u for u in units if u["level"] == "recording"]
    with_date = _shows_dates(levels)
    return (_heading(files) + _levels_block(levels, with_date) + _run_block(run, with_date)
            + _parallel_sentence(units, workers, unit) + _dataset_stages_block(timings.stages, with_date)
            + _recording_stages_block(recordings) + _slowest_block(units, unit, with_date, bool(recordings)))


def end_log_with_timings(analysis, log_file, units: Sequence[Dict], *, span: Span, name: str,
                         level: str = "dataset", workers: Optional[int] = None,
                         phases: Sequence[Phase] = (), unit: str = "recording", made: Optional[str] = None,
                         run: Optional[Run] = None, part: Optional[str] = None) -> Path:
    """End the log ``log_file`` (a :class:`meg_qc.logs.LogFile` of
    ``analysis``, an :class:`meg_qc.outputs.Analysis`) with its timings.

    ``units`` are the units it timed (:func:`units_from_results`, possibly
    none), ``span`` what the log covers (``name``: the dataset, at
    ``level``), ``phases`` its own steps, ``made`` what it made when it timed
    no unit (:func:`timings_of`). When the log is a part of ``run``, it is
    added to it (named ``part``, else ``name``), and the run's last log also
    records the whole run. Writes the levels as the run's timings (kind
    ``timings``) and, when there are any, the stages (kind ``stage_timings``),
    both named after the log (``log_file.run``; the MEEGqc layout puts them
    beside it, ``<log name>_timings.tsv`` and ``<log name>_stages.tsv``), then
    the table. Returns the timings file."""
    timings = timings_of(units, span=span, name=name, level=level, phases=phases, unit=unit, made=made,
                         process=os.getpid())
    ended = None
    if run is not None:
        top = timings.levels[0]
        run.add(part or name, span, top["summed_seconds"], top["parts"])
        if run.last:
            timings = Timings((run.row(),) + timings.levels, timings.stages)
            ended = run
    path = write(analysis, "timings", timings_tsv(timings.levels), run_log=log_file.run)
    files = [path.name]
    if timings.stages:
        files.append(write(analysis, "stage_timings", stage_timings_tsv(timings.stages), run_log=log_file.run).name)
    print(f"___MEGqc___: Timings written to {path}" + (f" and {files[1]}" if len(files) > 1 else ""))
    log_file.write_raw("")
    for line in timing_table(timings, workers=workers, files=files, unit=unit, run=ended):
        log_file.write_raw(line)
    return path
