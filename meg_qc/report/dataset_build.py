"""Building a dataset's report (M3.3): the plotting's ``--qa-dataset`` and ``--qc-dataset``.

:func:`make_dataset_reports` makes the calculation's summaries ready
(:func:`meg_qc.summaries.prepare`), reads each modality's recordings and every
GQI attempt (:func:`meg_qc.report.dataset_reading.dataset_data`), builds its one
report, QA and QC together (:mod:`meg_qc.report.dataset`), and writes it where
the dataset QA report always went (``desc-datasetQaReport_<meg|eeg>.html``, or
the folder of its pages with the report option ``split_output``, or where
``--output_report`` says). Both modalities' reports are built side by side, one
process each, when the plotting has two jobs or more.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

from meg_qc.outputs import analysis_for, path_for, report_path, scan, write
from meg_qc.outputs.location import NON_PROFILE
from meg_qc.outputs.split_reports import drop_other_form, write_folder, write_page
from meg_qc.plotting.page_sections import selection_of
from meg_qc.plotting.report_flags import given
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report import page as PAGE
from meg_qc.report.build import detail_of
from meg_qc.report.parts_note import parts_note
from meg_qc.report.parts import LEVEL_LABELS, holds_something, selected, selection_text
from meg_qc.summaries import calculation_inventory, prepare, run_records

#: The modalities, in the order their reports are built.
MODALITIES = ("meg", "eeg")


def report_command(options: ReportOptions) -> str:
    """The command a reader runs to build the report again (the one that built it when it came from the command
    line)."""
    import sys

    if sys.argv and Path(sys.argv[0]).name in ("run-meegqc-plotting", "run-meegqc", "meegqc-plotting"):
        return " ".join([Path(sys.argv[0]).name] + sys.argv[1:])
    return " ".join(x for x in ("run-meegqc-plotting --inputdata <dataset> --qa-dataset", given(options)) if x)


def options_shown(options: ReportOptions) -> List[tuple]:
    flags = given(options)
    return [("Report options", f"<code>{flags}</code>" if flags else "the defaults: every part, full detail, one file")]


def _write(analysis, modality: str, report, split: bool, output_report_path: Optional[str]) -> Path:
    """Write one modality's report: one file, or the folder of its pages; where ``output_report_path`` says."""
    target = path_for(analysis, "dataset_qa_report", modality=modality)
    if output_report_path:
        target = report_path(output_report_path, modality, target.name)
    if split:
        def fill(folder: Path) -> None:
            for name, text in PAGE.folder_pages(report).items():
                (folder / name).write_text(text, encoding="utf-8")
        return write_folder(target, fill)
    if output_report_path:
        return write_page(target, PAGE.one_file(report))
    written = write(analysis, "dataset_qa_report", PAGE.one_file(report), modality=modality)
    drop_other_form(written)
    return written


def modality_report(dataset_path: str, derivatives_base: Optional[str], analysis_mode: str, analysis_id: Optional[str],
                    output_layout: str, report_options: ReportOptions, modality: str, attempt: Optional[int],
                    input_tsv: Optional[str], output_report_path: Optional[str]) -> Optional[str]:
    """Build and write one modality's dataset report (None when the analysis has no summaries of it); the path."""
    from meg_qc.report.dataset import build
    from meg_qc.report.dataset_reading import dataset_data

    analysis = analysis_for(dataset_path, derivatives_base, output_layout, analysis_mode, analysis_id, create=True)
    inventory = calculation_inventory(analysis)
    name = os.path.basename(os.path.normpath(dataset_path))
    data = dataset_data(analysis, inventory, modality, name, attempt=attempt, input_tsv=input_tsv)
    if data is None:
        return None
    report = build(data, selected("dataset", selection_of(report_options)), detail_of(report_options),
                   command=report_command(report_options), options=options_shown(report_options),
                   parts_note=parts_note(report_options, "dataset"))
    report.note = parts_note(report_options, "dataset")
    path = _write(analysis, modality, report, report_options.split_output, output_report_path)
    print(f"___MEGqc___:   {modality.upper()} dataset report: {path}")
    return str(path)


def make_dataset_reports(dataset_path: str, derivatives_base: Optional[str] = None, n_jobs: int = 1,
                         analysis_mode: str = NON_PROFILE, analysis_id: Optional[str] = None,
                         output_report_path: Optional[str] = None, output_layout: str = "bids",
                         report_options: ReportOptions = ReportOptions(), attempt: Optional[int] = None,
                         input_tsv: Optional[str] = None) -> Dict[str, Path]:
    """Build the dataset's report of each modality, QA and QC in one (see the module's text): its parts the report
    options choose (:mod:`meg_qc.report.parts`), the GQI attempt it opens on ``attempt`` or the table ``input_tsv``
    names (the latest by default). Returns {"meg": path, "eeg": path} of the reports written."""
    _refuse(report_options, input_tsv)
    analysis = analysis_for(dataset_path, derivatives_base, output_layout, analysis_mode, analysis_id, create=True)
    if Path(analysis.source) != Path(analysis.root):
        print(f"___MEGqc___: Dataset report: reading the calculation from the original dataset: {analysis.source}")
    if not run_records(scan(analysis)):
        print(f"___MEGqc___: Dataset report: no calculated results found in {analysis.source}")
        return {}
    prepare(analysis, n_jobs=n_jobs, log=print, who="Dataset report")
    args = (dataset_path, derivatives_base, analysis_mode, analysis_id, output_layout, report_options)
    paths = _each_modality(n_jobs, args, (attempt, input_tsv, output_report_path))
    written = {m: Path(p) for m, p in zip(MODALITIES, paths) if p}
    if not written:
        print("___MEGqc___: Dataset report: no recording has summaries; no report was written.")
    return written


def _refuse(report_options: ReportOptions, input_tsv: Optional[str]) -> None:
    """Stop before anything is read: a table named that does not exist, or parts that leave the report nothing."""
    if input_tsv and not Path(input_tsv).exists():
        raise FileNotFoundError(f"Input TSV does not exist: {input_tsv}")
    if not holds_something("dataset", selection_of(report_options)):
        raise ValueError(f"The parts chosen ({selection_text(selection_of(report_options))}) leave nothing of the "
                         f"{LEVEL_LABELS['dataset']}: --list-parts lists them.")


def _each_modality(n_jobs: int, args: tuple, rest: tuple) -> list:
    """Each modality's report (its path, or None), side by side in a process each with ``n_jobs`` other than 1."""
    if n_jobs == 1:
        return [modality_report(*args, modality, *rest) for modality in MODALITIES]
    from joblib import Parallel, delayed

    return Parallel(n_jobs=min(len(MODALITIES), os.cpu_count() or 1))(
        delayed(modality_report)(*args, modality, *rest) for modality in MODALITIES)


__all__ = ["make_dataset_reports", "modality_report"]
