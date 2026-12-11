"""Building the subject reports of a dataset (M3.3): the plotting's ``--subject-report``.

:func:`make_subject_reports` finds what the analysis holds (one scan of its
folder, :func:`meg_qc.outputs.scan`), builds each subject's report of each
modality (:mod:`meg_qc.report.subject`) in parallel, one subject per job,
writes it where the layouts put a subject report (one file, or a folder of
pages: the report option ``split_output``) and writes the subject's metric log
beside it. It returns each subject's timing, as the run's log times them.
"""
from __future__ import annotations

import datetime as dt
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from meg_qc.outputs import Analysis, Inventory, analysis_for, path_for, scan, select, write
from meg_qc.outputs.kinds import IN_RECORDING_FOLDER
from meg_qc.outputs.location import NON_PROFILE
from meg_qc.outputs.split_reports import write_folder
from meg_qc.plotting.page_sections import selection_of
from meg_qc.plotting.report_flags import given
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report import page as PAGE
from meg_qc.report.modes import FLAGS
from meg_qc.report.parts import LEVEL_LABELS, holds_something, selected, selection_text
from meg_qc.report.parts_note import parts_note
from meg_qc.report.reading import subject_data, subject_modalities
from meg_qc.report.subject import Detail, build
from meg_qc.timing import (StageTimer, current_duration_format, format_duration, units_from_results,
                           use_duration_format)

#: Words in a measure's note that make its line of the metric log a warning.
WARNING_WORDS = ("did not pass", "shape check", "could not", "not detected", "can not be detected", "no ecg",
                 "no eog", "no expected wave", "no heartbeat", "unreliable", "skipped")
#: The metric log's lines, as it always named them: each metric (the calculation's name), the files that give a
#: recording one, the page that draws it, the cards of that page it counts and the notes it says.
LOG_METRICS = (("STDs", ("std_per_channel",), "std", None, "STD"),
               ("PtPsManual", ("ptp_per_channel",), "ptp", None, "PTP_MANUAL"),
               ("PSDs", ("psd_per_channel",), "psd", None, "PSD"),
               ("ECGs", ("ecg_per_channel", "ecg_reference"), "ecg", None, "ECG"),
               ("EOGs", ("eog_per_channel", "eog_reference"), "eog", None, "EOG"),
               ("Muscle", ("muscle",), "muscle", None, "MUSCLE"),
               ("Head", ("head_positions", "head_motion"), "head", None, "HEAD"),
               ("stimulus", ("stimulus",), "events", ("ev-stim",), "STIMULUS"),
               ("EventSummary", ("event_summary",), "events", ("ev-epochs", "ev-bids", "ev-chan", "ev-timeline",
                                                              "ev-bar"), "STIMULUS"))


def detail_of(options: ReportOptions) -> Detail:
    return Detail(traces="f4" if options.trace_float32 else "f8", heatmaps="f4" if options.heatmap_float32 else "f8",
                  envelope=options.trace_envelope)


def options_shown(options: ReportOptions) -> List[tuple]:
    flags = given(options)
    return [("Report options", f"<code>{flags}</code>" if flags else "the defaults: every part, full detail, one file")]


def report_command(options: ReportOptions, flag: str = FLAGS["subject"], inputs: str = "<dataset>") -> str:
    """The command a reader runs to build the report again: the one that built it when it came from the
    command line, else the plotting command with the report's flag (``--subject-report``, ``--dataset-report``,
    ``--multi-dataset-report``) and its options."""
    if sys.argv and Path(sys.argv[0]).name in ("run-meegqc-plotting", "run-meegqc", "meegqc-plotting"):
        return " ".join([Path(sys.argv[0]).name] + sys.argv[1:])
    return " ".join(x for x in (f"run-meegqc-plotting --inputdata {inputs} {flag}", given(options)) if x)


def _write(analysis: Analysis, subject: str, modality: str, report, split: bool) -> Path:
    """Write a subject's report (one file, or the folder of its pages)."""
    if split:
        path = path_for(analysis, "subject_report", subject=subject, modality=modality)

        def fill(folder: Path) -> None:
            for name, text in PAGE.folder_pages(report).items():
                (folder / name).write_text(text, encoding="utf-8")
        return write_folder(path, fill)
    from meg_qc.outputs.split_reports import drop_other_form

    written = write(analysis, "subject_report", PAGE.one_file(report), subject=subject, modality=modality)
    drop_other_form(written)
    return written


def run_labels(recordings) -> Dict[str, str]:
    """Each recording's label in the metric log, task first (the labels the subject report's tabs had): the task
    with its run, or with its session, acquisition or reconstruction when the task repeats without a run."""
    counts: Dict[str, int] = {}
    for rec in recordings:
        task = rec.entity("task")
        if task:
            counts[task] = counts.get(task, 0) + 1
    return {rec.stem: _run_label(rec, counts) for rec in recordings}


def _run_label(rec, counts: Dict[str, int]) -> str:
    task, run = rec.entity("task"), rec.entity("run")
    if not task:
        return rec.stem or "run"
    if counts[task] <= 1:
        return f"{task} (run-{run})" if run else task
    parts = ([f"run-{run}"] if run else []) + [f"{e}-{rec.entity(e)}" for e in ("ses", "acq", "rec") if rec.entity(e)]
    return f"{task} ({', '.join(parts) if parts else rec.stem})"


def _log_message(note: str) -> str:
    """A metric's note as its message: its first 200 characters on one line, tags left out."""
    text = note[:200].replace("\n", " ").replace("<br>", " ").strip() if note else ""
    return re.sub(r"<[^>]+>", "", text).strip()


def metric_log(report, data) -> List[Dict[str, object]]:
    """Each recording's line per metric the calculation gave it, in the words the metric log always had: its
    status (SKIPPED with neither a figure nor a note, WARNING when its note says something went wrong, else OK),
    how many figures the report draws of it and its note's first words."""
    pages = {p.id: p for p in report.pages}
    labels = run_labels([r.recording for r in data.recordings])
    log = []
    for rec in data.recordings:
        texts = rec.strings or {}
        for metric, kinds, page_id, cards, section in LOG_METRICS:
            note = str(texts.get(section, "") or "")
            if _logged(rec, metric, kinds, note):
                n = _figures_of(pages.get(page_id), cards, rec.key)
                log.append(_log_entry(labels.get(rec.key, rec.key), metric, n, note))
    return log


def _logged(rec, metric: str, kinds, note: str) -> bool:
    """True when the calculation gave a recording a metric: its outputs, or (head motion) a note."""
    return any(rec.all(k) for k in kinds) or bool(metric == "Head" and note)


def _figures_of(page, cards, rec_key: str) -> int:
    """How many figures ``page`` (its ``cards``, every card for None) draws of a recording."""
    if page is None:
        return 0
    return sum(len(sids) for s in page.sections for c in s.cards if cards is None or c.id in cards
               for k in c.keys if k.rec == rec_key for sids in k.views.values())


def _log_entry(run: str, metric: str, n: int, note: str) -> Dict[str, object]:
    if not n and not note:
        return {"run": run, "metric": metric, "status": "SKIPPED", "message": "No derivatives or metric notes produced."}
    status = "WARNING" if any(w in note.lower() for w in WARNING_WORDS) else "OK"
    return {"run": run, "metric": metric, "status": status, "n_figures": n, "message": _log_message(note)}


def write_metric_log(analysis: Analysis, subject: str, modalities: Sequence[str], entries: List[dict],
                     has_meg: bool, has_eeg: bool, inventory: Optional[Inventory] = None) -> None:
    """The subject's metric log as JSON and text, beside each of its reports, named by its modality; the logs
    ``inventory`` (the analysis scanned before) holds in the same folder under another name are the same log
    under a name no longer written (``_meg`` in an EEG folder), and are removed."""
    generated = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    counts = {s: sum(1 for m in entries if m.get("status") == s) for s in ("OK", "WARNING", "ERROR", "SKIPPED")}
    payload = {"subject": subject, "generated": generated, "modalities_detected": {"meg": has_meg, "eeg": has_eeg},
               "metrics": entries,
               "summary": {"ok": counts["OK"], "warnings": counts["WARNING"], "errors": counts["ERROR"],
                           "skipped": counts["SKIPPED"], "total": len(entries)}}
    lines = [f"MEEGqc Metric Log -- sub-{subject}", f"Generated: {generated}",
             f"Modalities: MEG={'yes' if has_meg else 'no'}, EEG={'yes' if has_eeg else 'no'}",
             f"Summary: {counts['OK']} OK, {counts['WARNING']} warnings, {counts['ERROR']} errors, "
             f"{counts['SKIPPED']} skipped ({len(entries)} total)", "",
             f"{'Run':<40} {'Metric':<16} {'Status':<10} {'Figs':<5} Message", "-" * 120]
    for e in entries:
        lines.append(f"{str(e.get('run', ''))[:38]:<40} {str(e.get('metric', ''))[:14]:<16} {e.get('status', ''):<10} "
                     f"{str(e.get('n_figures', '')):<5} {str(e.get('message', ''))[:80]}")
    lines.append("")
    for modality in modalities:
        for kind, content in (("metric_log", payload), ("metric_log_text", "\n".join(lines))):
            _write_log(analysis, kind, content, subject, modality, inventory)
    print(f"___MEGqc___: sub-{subject} metric log: {counts['OK']} OK, {counts['WARNING']} warnings, "
          f"{counts['ERROR']} errors, {counts['SKIPPED']} skipped")


def _write_log(analysis: Analysis, kind: str, content, subject: str, modality: str,
               inventory: Optional[Inventory]) -> None:
    """One file of a subject's metric log (:func:`write_metric_log`), and the one it replaces."""
    try:
        written = write(analysis, kind, content, subject=subject, modality=modality)
        for old in select(inventory, kind, subject=subject, modality=modality) if inventory else ():
            if old.path.name != written.name and old.path.parent.resolve() == written.parent.resolve():
                old.path.unlink(missing_ok=True)
    except Exception as exc:  # a log, never a reason to lose the report
        print(f"___MEGqc___: Could not write the metric log of sub-{subject}: {exc}")


def subject_reports(subject: str, analysis: Analysis, dataset_name: str, options: ReportOptions,
                    modalities: Sequence[str]) -> List[str]:
    """Build and write one subject's report of each modality; the modalities written."""
    inventory = scan(analysis)
    parts = selected("subject", selection_of(options))
    written, entries = [], []
    for modality in modalities:
        data = subject_data(analysis, inventory, subject, modality, dataset_name)
        if not data.recordings:
            continue
        report = build(data, parts, detail_of(options), command=report_command(options),
                       options=options_shown(options), parts_note=parts_note(options, "subject"))
        report.note = parts_note(options, "subject")
        path = _write(analysis, subject, modality, report, options.split_output)
        print(f"___MEGqc___: sub-{subject} {modality.upper()} report: {path}")
        written.append(modality)
        entries += metric_log(report, data)
    if written:
        write_metric_log(analysis, subject, written, entries, "meg" in modalities, "eeg" in modalities, inventory)
    return written


def _timed(subject: str, duration_format: Optional[str] = None, **kwargs) -> dict:
    """:func:`subject_reports`, timed: what one worker returns for the run's timings."""
    if duration_format:
        use_duration_format(duration_format)
    timer = StageTimer()
    with timer.stage("report"):
        subject_reports(subject=subject, **kwargs)
    print(f"___MEGqc___: Report for sub-{subject} took {format_duration(timer.elapsed())}.")
    return {"sub": subject, "recording": "", "timings": timer.records(), "span": timer.span(), "process": os.getpid()}


def _chosen(by_subject: Dict[str, List[str]], subjects: Optional[Sequence[str]]) -> Dict[str, List[str]]:
    """The subjects asked for (every one for None)."""
    if subjects is None:
        return by_subject
    wanted = {str(x).replace("sub-", "") for x in subjects}
    return {sub: mods for sub, mods in by_subject.items() if sub in wanted}


def make_subject_reports(dataset_path: str, n_jobs: int = 1, derivatives_base: Optional[str] = None,
                         analysis_mode: str = NON_PROFILE, analysis_id: Optional[str] = None,
                         output_layout: str = "bids", report_options: ReportOptions = ReportOptions(),
                         subjects: Optional[Sequence[str]] = None):
    """Build every subject's report of the dataset (see the module's text): the QA and QC subject report, one
    per subject and modality. ``report_options`` choose its parts (:mod:`meg_qc.report.parts`), its form and
    its detail; ``subjects`` limits the subjects (all by default). Returns the run's timing units."""
    from joblib import Parallel, delayed

    use_duration_format()
    if not holds_something("subject", selection_of(report_options)):
        raise ValueError(f"The parts chosen ({selection_text(selection_of(report_options))}) leave nothing of the "
                         f"{LEVEL_LABELS['subject']}: --list-parts lists them.")
    analysis = analysis_for(dataset_path, derivatives_base, output_layout, analysis_mode, analysis_id, create=True)
    print(f"___MEGqc___: Reading derivatives from: {analysis.source}")
    inventory = scan(analysis)
    calculated = [f for f in inventory.found if f.kind in IN_RECORDING_FOLDER]
    if not calculated:
        raise FileNotFoundError("___MEGqc___: No calculated derivatives found for this ds!")
    by_subject = _chosen(subject_modalities(inventory), subjects)
    print(f"___MEGqc___: {len(calculated)} calculated files of {len(by_subject)} subjects found.")
    name = os.path.basename(os.path.normpath(dataset_path))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_timed)(subject=sub, duration_format=current_duration_format(), analysis=analysis, dataset_name=name,
                        options=report_options, modalities=mods)
        for sub, mods in by_subject.items())
    return units_from_results(results)


__all__ = ["detail_of", "make_subject_reports", "metric_log", "run_labels", "subject_reports", "write_metric_log"]
