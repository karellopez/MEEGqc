"""Building the multi-dataset report (M3.3c3, decision 16): the plotting's ``--multi-dataset-report``.

:func:`make_multi_dataset_reports` makes every dataset's summaries ready (:func:`meg_qc.summary_reading.prepare`), reads
each one as its own report reads it (:mod:`meg_qc.report.multi_reading`), and for each modality two datasets or more
hold builds the one report across them (:mod:`meg_qc.report.multi`), QA and QC in one, linking to each dataset's own
report. A dataset report that is missing, or older than its calculation (older than its summaries or its newest GQI
attempt, or of a released version's form), is built first, the datasets side by side as the plotting's jobs allow,
each line of progress in the log (``build_missing``: the command line's default; ``--no-dataset-reports`` leaves them,
and the report lists such a dataset without a link, with the command that builds its report). A dataset report goes
into the dataset's own ``reports/`` folder, or, when that folder cannot be written (a read-only shared dataset), into
``dataset-reports/<dataset>/`` beside the multi-dataset report, the link pointing there.

The report goes where a multi-dataset report always went: ``reports/multi-dataset/desc-multiDatasetReport<stamp>_
<meg|eeg>.html`` of the first dataset whose folder can be written (or the folder of its pages with ``split_output``),
or where ``--output_report`` says. :func:`missing_reports` tells the GUI, before a run, which dataset reports a
multi-dataset report would build and about how long they take.
"""
from __future__ import annotations

import datetime as dt
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from meg_qc.outputs import Analysis, analysis_for, path_for, report_path, scan
from meg_qc.outputs.kinds import STAMP_FORMAT
from meg_qc.outputs.location import NON_PROFILE
from meg_qc.outputs.formats import SPLIT_INDEX
from meg_qc.outputs.split_reports import write_folder, write_page
from meg_qc.plotting.page_sections import selection_of
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report import page as PAGE
from meg_qc.report.build import detail_of, options_shown, report_command
from meg_qc.report.dataset_build import MODALITIES
from meg_qc.report.modes import FLAGS
from meg_qc.report.multi_overview import relative_link
from meg_qc.report.multi_reading import (DATASET_REPORT, Member, MultiData, dataset_command, own_report, pooled,
                                         shown_attempt, unique_names)
from meg_qc.report.parts import LEVEL_LABELS, holds_something, selected, selection_text
from meg_qc.report.parts_note import parts_note
from meg_qc.summary_reading import calculation_inventory, prepare
from meg_qc.summary_records import run_records

#: The kind a multi-dataset report is written as (decision 16: ``desc-multiDatasetReport<stamp>_<meg|eeg>.html``).
MULTI_REPORT = "multi_qa_report"
#: Where a dataset report goes when its dataset's folder cannot be written: beside the multi-dataset report.
BESIDE = "dataset-reports"
#: About how long a dataset report takes, for the GUI's estimate: a start and a time per recording of its modality
#: (s). Measured on the light corpus (two minutes of two subjects; 3.3c3): MEG reports 1.4 to 6.4 s for 1 to 4
#: recordings, EEG reports 0.1 to 1.0 s for 1 to 8; longer recordings take longer.
SECONDS_START = 1.0
SECONDS_PER_RECORDING = {"meg": 1.0, "eeg": 0.2}


@dataclass
class Place:
    """One dataset given: its name in the report, its path, the output folder it was read with and its analysis."""

    name: str
    path: str
    base: Optional[str]
    analysis: Analysis


@dataclass
class Missing:
    """A dataset report a multi-dataset report would build first: the dataset, its modality, why, its recordings and
    about how long it takes (s)."""

    name: str
    path: str
    modality: str
    state: str
    recordings: int
    seconds: float


def make_multi_dataset_reports(dataset_paths: Sequence[str], derivatives_bases: Optional[Sequence[Optional[str]]] = None,
                               output_report_path: Optional[str] = None, n_jobs: int = 1,
                               analysis_mode: str = NON_PROFILE, analysis_id: Optional[str] = None,
                               output_layout: str = "bids", report_options: ReportOptions = ReportOptions(),
                               attempt: Optional[int] = None, build_missing: bool = True,
                               logger: Callable[[str], None] = print) -> Dict[str, Path]:
    """Build the multi-dataset report of each modality two datasets or more hold (see the module's text). Returns
    {"meg": path, "eeg": path} of the reports written."""
    _refuse(report_options)
    args = (output_layout, analysis_mode, analysis_id)
    places = places_of(dataset_paths, derivatives_bases, *args)
    for p in places:
        _ready(p, n_jobs, logger)
    folder = report_folder(places, output_report_path)
    if build_missing:
        _build_missing(places, folder, args, report_options, n_jobs, logger)
    written: Dict[str, Path] = {}
    for modality in MODALITIES:
        members = members_of(places, modality, attempt, folder, *args)
        if len(members) < 2:
            if members:
                logger(f"___MEGqc___: Multi-dataset report: only one dataset holds {modality.upper()} "
                       f"({members[0].name}); no {modality.upper()} report.")
            continue
        written[modality] = _report(members, modality, places, report_options, output_report_path, logger)
    if not written:
        logger("___MEGqc___: Multi-dataset report: no modality is held by two datasets or more; no report was written.")
    return written


def places_of(dataset_paths: Sequence[str], bases: Optional[Sequence[Optional[str]]], output_layout: str,
              analysis_mode: str, analysis_id: Optional[str]) -> List[Place]:
    """The datasets given, each with its name in the report and its analysis."""
    bases = list(bases) if bases is not None else [None] * len(dataset_paths)
    if len(bases) != len(dataset_paths):
        raise ValueError("derivatives_bases must be None or have one entry per dataset")
    names = unique_names(dataset_paths)
    return [Place(name, str(path), base, analysis_for(path, base, output_layout, analysis_mode, analysis_id))
            for name, path, base in zip(names, dataset_paths, bases)]


def _ready(place: Place, n_jobs: int, logger: Callable[[str], None]) -> None:
    """A dataset's summaries made ready (a read-only dataset's are read as they are)."""
    try:
        prepare(place.analysis, n_jobs=n_jobs, log=logger, who=f"Multi-dataset report, {place.name}")
    except OSError as exc:
        logger(f"___MEGqc___: Multi-dataset report: {place.name}: its summaries could not be brought up to date "
               f"({exc}); they are read as they are.")


def members_of(places: Sequence[Place], modality: str, attempt: Optional[int], folder: Path,
               output_layout: str = "bids", analysis_mode: str = NON_PROFILE,
               analysis_id: Optional[str] = None) -> List[Member]:
    """The datasets holding ``modality``, each read as its report reads it, with the attempt shown and its report
    (its own, or the one built beside the multi-dataset report in ``folder``)."""
    from meg_qc.report.dataset_reading import dataset_data

    out = []
    for p in places:
        calculation = calculation_inventory(p.analysis)
        data = dataset_data(p.analysis, calculation, modality, p.name)
        if data is None:
            continue
        command = dataset_command(p.path, _read_with(p.base, output_layout, analysis_mode, analysis_id))
        shown = shown_folder(p)
        report = own_report(scan(p.analysis), calculation, modality, command)
        beside = _beside_report(p, modality, folder)
        if report.path is None and beside is not None:
            report = replace(report, path=beside, state="built")
        out.append(Member(p.name, shown, p.analysis, data, report, shown_attempt(data, attempt)))
    return out


def shown_folder(place: Place) -> str:
    """Where a dataset's MEEGqc folder is, as the report says it: from the folder that holds the dataset (or the
    output folder given), never an absolute path (a report is shared)."""
    root, dataset = Path(place.analysis.root), Path(place.path)
    bases = [dataset.parent] + ([Path(place.base).parent] if place.base else [])
    for base, form in ((b, f) for b in bases for f in (os.path.abspath, os.path.realpath)):
        try:   # as given first (a folder reached through a link keeps its name), then resolved
            return Path(form(root)).relative_to(form(base)).as_posix()
        except ValueError:
            continue
    return root.name


def _read_with(base: Optional[str], output_layout: str, analysis_mode: str, analysis_id: Optional[str]) -> str:
    """The options a dataset was read with, as its report's command takes them."""
    out = []
    if base:
        out.append(f"--derivatives_output {Path(base).name}")
        if output_layout != "bids":
            out.append(f"--output_layout {output_layout}")
    if analysis_mode and analysis_mode != NON_PROFILE:
        out.append(f"--analysis_mode {analysis_mode}" + (f" --analysis_id {analysis_id}" if analysis_id else ""))
    return " ".join(out)


# ------------------------------------------------------------------ the dataset reports built first
def missing_reports(dataset_paths: Sequence[str], bases: Optional[Sequence[Optional[str]]] = None,
                    output_layout: str = "bids", analysis_mode: str = NON_PROFILE,
                    analysis_id: Optional[str] = None, output_report_path: Optional[str] = None) -> List[Missing]:
    """The dataset reports a multi-dataset report of these datasets would build first (missing, or older than their
    calculation), with about how long each takes: what the GUI asks about before the run. Reads, writes nothing."""
    places = places_of(dataset_paths, bases, output_layout, analysis_mode, analysis_id)
    return missing_of(places, report_folder(places, output_report_path))


def missing_of(places: Sequence[Place], folder: Path) -> List[Missing]:
    """The dataset reports of ``places`` that are missing or older than their calculation, by modality held (one
    built beside the multi-dataset report in ``folder`` counts as there)."""
    out = []
    for p in places:
        calculation = calculation_inventory(p.analysis)
        reports = scan(p.analysis)
        held = run_records(calculation)
        for modality in MODALITIES:
            n = sum(1 for r in held.values() if r.recording.modality == modality)
            if not n:
                continue
            report = own_report(reports, calculation, modality, "")
            if report.state != "current" and _beside_report(p, modality, folder) is None:
                out.append(Missing(p.name, p.path, modality, report.state, n,
                                   SECONDS_START + SECONDS_PER_RECORDING[modality] * n))
    return out


def _build_missing(places: Sequence[Place], folder: Path, args: tuple, options: ReportOptions, n_jobs: int,
                   logger: Callable[[str], None]) -> None:
    """Build every dataset report a multi-dataset report needs first (see the module's text), side by side as the
    plotting's jobs allow, each said in the log when it is done."""
    needed = _needed(places, folder)
    if not needed:
        return
    names = ", ".join(f"{p.name} ({', '.join(m.upper() for m in mods)}: {state})" for p, mods, state in needed)
    logger(f"___MEGqc___: Multi-dataset report: building {len(needed)} dataset report(s) first: {names}.")
    jobs = [(p, None if _writable(p.analysis) else str(folder / BESIDE / _slug(p.name)) + os.sep)
            for p, _mods, _state in needed]
    whole = replace(options, parts=(), skip_parts=(), add_parts=())
    started = time.monotonic()
    for k, (place, seconds, error) in enumerate(_run_builds(jobs, args, whole, n_jobs), start=1):
        if error:
            logger(f"___MEGqc___: Multi-dataset report: the dataset report of {place.name} could not be built "
                   f"({error}); it is listed without a link.")
        else:
            logger(f"___MEGqc___: Multi-dataset report: dataset report {k} of {len(jobs)} built: {place.name} "
                   f"in {seconds:.1f} s.")
    logger(f"___MEGqc___: Multi-dataset report: the dataset reports took {time.monotonic() - started:.1f} s.")


def _needed(places: Sequence[Place], folder: Path):
    """(place, modalities, state) of every dataset whose report of some modality is missing or older."""
    by_name: Dict[str, List[Missing]] = {}
    for x in missing_of(places, folder):
        by_name.setdefault(x.name, []).append(x)
    return [(p, [x.modality for x in by_name[p.name]], by_name[p.name][0].state) for p in places if p.name in by_name]


def _run_builds(jobs, args: tuple, options: ReportOptions, n_jobs: int):
    """Each job's dataset report built (in a process each with ``n_jobs`` other than 1), given back as each is done
    (the log says each one when it is): (place, seconds, error)."""
    if n_jobs == 1 or len(jobs) == 1:
        return (_build_one(place, target, args, options) for place, target in jobs)
    from joblib import Parallel, delayed

    workers = min(len(jobs), os.cpu_count() or 1) if n_jobs < 0 else min(len(jobs), n_jobs)
    return Parallel(n_jobs=workers, return_as="generator")(delayed(_build_one)(place, target, args, options)
                                                            for place, target in jobs)


def _build_one(place: Place, target: Optional[str], args: tuple, options: ReportOptions):
    """One dataset's report, into its own folder or ``target`` (beside the multi-dataset report)."""
    from meg_qc.report.dataset_build import make_dataset_reports

    output_layout, analysis_mode, analysis_id = args
    started = time.monotonic()
    try:
        make_dataset_reports(place.path, derivatives_base=place.base, n_jobs=1, analysis_mode=analysis_mode,
                             analysis_id=analysis_id, output_report_path=target, output_layout=output_layout,
                             report_options=options)
    except Exception as exc:
        return place, time.monotonic() - started, f"{type(exc).__name__}: {exc}"
    return place, time.monotonic() - started, ""


def _writable(analysis: Analysis) -> bool:
    """True when a report can be written into the analysis's reports folder (it, or the nearest folder above it that
    exists, can be written)."""
    folder = Path(path_for(analysis, "dataset_qa_report", modality="meg")).parent
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return os.access(folder, os.W_OK)


def _slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def _beside_report(place: Place, modality: str, folder: Path) -> Optional[Path]:
    """A dataset report built beside the multi-dataset report (its dataset's folder could not be written), when there
    is one: in ``dataset-reports/<dataset>/`` of ``folder``, where the multi-dataset report is written."""
    if _writable(place.analysis):
        return None
    name = path_for(place.analysis, DATASET_REPORT, modality=modality).name
    beside = folder / BESIDE / _slug(place.name) / name
    for found in (beside, beside.with_suffix("") / SPLIT_INDEX):
        if found.is_file():
            return found
    return None


# ------------------------------------------------------------------ the report
def _report(members: List[Member], modality: str, places: Sequence[Place], options: ReportOptions,
            output_report_path: Optional[str], logger: Callable[[str], None]) -> Path:
    """Build and write one modality's report; the path."""
    from meg_qc.report.multi import build

    target = _target(places, modality, output_report_path)
    base = target if options.split_output else target.parent
    links = {m.name: relative_link(m.report.path, base) for m in members if m.report.path is not None}
    data = MultiData(modality, members, pooled(members))
    note = parts_note(options, "multi")
    inputs = " ".join(Path(p.path).name for p in places)
    report = build(data, selected("multi", selection_of(options)), detail_of(options),
                   command=report_command(options, FLAGS["multi"], inputs), options=options_shown(options),
                   parts_note=note, links=links)
    report.note = note
    path = _write(report, target, options.split_output)
    logger(f"___MEGqc___:   {modality.upper()} multi-dataset report ({len(members)} datasets): {path}")
    return path


def report_folder(places: Sequence[Place], output_report_path: Optional[str]) -> Path:
    """The folder a multi-dataset report is written in: the one ``--output_report`` names, else the first dataset's
    whose folder can be written (the first dataset's when none can, which the writing then says)."""
    if output_report_path:
        given = Path(output_report_path)
        return given.parent if given.suffix and not given.is_dir() else given
    chosen = next((p for p in places if _writable(p.analysis)), places[0])
    return path_for(chosen.analysis, MULTI_REPORT, stamp="x", modality="meg").parent


def _target(places: Sequence[Place], modality: str, output_report_path: Optional[str]) -> Path:
    stamp = dt.datetime.now().strftime(STAMP_FORMAT)
    chosen = next((p for p in places if _writable(p.analysis)), places[0])
    default = path_for(chosen.analysis, MULTI_REPORT, stamp=stamp, modality=modality)
    return report_path(output_report_path, modality, default.name) if output_report_path else default


def _write(report, target: Path, split: bool) -> Path:
    """Write the report: one file, or the folder of its pages."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if split:
        def fill(folder: Path) -> None:
            for name, text in PAGE.folder_pages(report).items():
                (folder / name).write_text(text, encoding="utf-8")
        return write_folder(target, fill)
    return write_page(target, PAGE.one_file(report))


def _refuse(options: ReportOptions) -> None:
    """Stop before anything is read when the parts chosen leave the report nothing."""
    if not holds_something("multi", selection_of(options)):
        raise ValueError(f"The parts chosen ({selection_text(selection_of(options))}) leave nothing of the "
                         f"{LEVEL_LABELS['multi']}: --list-parts lists them.")


__all__ = ["BESIDE", "MULTI_REPORT", "Missing", "Place", "make_multi_dataset_reports", "members_of", "missing_of",
           "missing_reports", "places_of", "report_folder"]
