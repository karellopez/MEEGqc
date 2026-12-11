"""The reports a plotting run builds (``run-meegqc-plotting``, the GUI's
plotting and Run ALL, through :func:`meg_qc.test.run_plotting_dispatch`):
which reports are asked for and possible, and each level's reports, each in
its own log that ends with how long it took.

The report builders are imported where they are called, as the dispatcher
always did: a command that builds no report does not load them, and a test
that replaces one in its module is heard.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from meg_qc import logs
from meg_qc.derivative_description import write_description
from meg_qc.outputs import Analysis
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report.modes import FLAGS, Modes, check_request, modes_of
from meg_qc.timing import Laps, Run, end_log_with_timings, format_duration

#: How each plotting log's run is named when it says how long it took.
REPORT_KINDS = {
    "plotting-subject": "Subject reports",
    "plotting-dataset": "Dataset report",
    "plotting-multi": "Multi-dataset report",
}


def requested_modes(ds_list: List[str], flags: Tuple[bool, bool, bool, bool], input_tsv: Optional[str],
                    output_report: Optional[str], logger: Callable[[str], None]) -> Modes:
    """The reports asked for (``flags``: the subject, dataset, multi-dataset
    and every report), the subject reports when none is, without the
    multi-dataset report for one dataset; a ValueError when the request does
    not fit the datasets (:func:`meg_qc.report.modes.check_request`)."""
    modes = modes_of(*flags)
    if not any(flags):
        logger(f"No report selected; building the subject reports ({FLAGS['subject']}).")
    # every report valid for the input: with one dataset there is no multi-dataset report to build
    if len(ds_list) < 2 and modes.multi:
        logger("Skipping the multi-dataset report: at least two datasets are required.")
        modes = modes.without_multi()
    check_request(ds_list, modes, input_tsv, output_report)
    return modes


def calculated_only(ds_list: List[str], calculated: List[str], modes: Modes,
                    logger: Callable[[str], None]) -> Tuple[List[str], Modes]:
    """The datasets with calculated results (``calculated``, those of
    ``ds_list`` that have them), and the reports they still allow."""
    if len(calculated) < len(ds_list):
        ds_list = calculated
        if len(ds_list) < 2 and modes.multi:
            logger("Skipping the multi-dataset report: fewer than two datasets have calculated results.")
            modes = modes.without_multi()
    return ds_list, modes


def _name(ds: str) -> str:
    return os.path.basename(os.path.normpath(ds))


@dataclass
class ReportRun:
    """What the reports of one plotting run share: the datasets with results,
    where each one's analysis is (``roots``) and its output folder
    (``outputs``), the run they are steps of, and the dispatcher's arguments."""

    datasets: List[str]
    roots: Dict[str, Analysis]
    outputs: Dict[str, Optional[str]]
    run: Run
    njobs: int
    analysis_mode: str
    analysis_id: Optional[str]
    output_layout: str
    report_options: ReportOptions
    output_report: Optional[str]
    attempt: Optional[int]
    input_tsv: Optional[str]
    logger: Callable[[str], None]

    def common(self, ds: str) -> Dict[str, object]:
        """The arguments every report builder takes for the dataset ``ds``."""
        return dict(derivatives_base=self.outputs[ds], analysis_mode=self.analysis_mode,
                    analysis_id=self.analysis_id, output_layout=self.output_layout,
                    report_options=self.report_options)


@contextlib.contextmanager
def logged(reports: ReportRun, ds: str, kind: str) -> Iterator[Tuple[logs.LogFile, Dict]]:
    """The plotting log of a dataset (logs/<time>_<kind>.log; a multi-dataset
    report's in the first dataset's logs), ending with how long the report
    took: its timings, one step of the run. The block puts its subjects'
    reports, the units it timed, in ``timed``; any other kind of log made 1
    report."""
    label = REPORT_KINDS.get(kind, kind)
    multi = kind.endswith("multi")
    with logs.run_log(reports.roots[ds], kind, {"Dataset": ds, "Jobs": reports.njobs}) as log_file:
        clock = Laps()
        timed = {"units": [], "workers": None}
        yield log_file, timed
        if not multi:
            write_description(reports.roots[ds], label[:1].lower() + label[1:])
        print(f"___MEGqc___: {label} took {format_duration(clock.elapsed())}.")
        name = ", ".join(_name(d) for d in reports.datasets) if multi else _name(ds)
        end_log_with_timings(reports.roots[ds], log_file, timed["units"], span=clock.span(), name=name,
                             level="datasets" if multi else "dataset", workers=timed["workers"],
                             unit="report", made=None if kind == "plotting-subject" else "1 report",
                             run=reports.run, part=label if multi else f"{label}, {name}")


def subject_reports(reports: ReportRun) -> None:
    """Each dataset's subject reports, in the dataset's own log."""
    from meg_qc.report.build import make_subject_reports

    for ds in reports.datasets:
        reports.logger(f"Running the subject reports for dataset: {ds}")
        with logged(reports, ds, "plotting-subject") as (_log_file, timed):
            timed["units"] = make_subject_reports(ds, n_jobs=reports.njobs, **reports.common(ds)) or []
            timed["workers"] = reports.njobs if reports.njobs > 0 else os.cpu_count()


def dataset_reports(reports: ReportRun) -> None:
    """Each dataset's report: QA and QC in one, every GQI attempt inside
    (``attempt`` and ``input_tsv`` choose the attempt it opens on)."""
    from meg_qc.report.dataset_build import make_dataset_reports

    for ds in reports.datasets:
        reports.logger(f"Running the dataset report for dataset: {ds}")
        with logged(reports, ds, "plotting-dataset"):
            make_dataset_reports(ds, n_jobs=reports.njobs, output_report_path=reports.output_report,
                                 attempt=reports.attempt, input_tsv=reports.input_tsv, **reports.common(ds))


def multi_report(reports: ReportRun, build_missing: bool) -> None:
    """The multi-dataset report, in the first dataset's logs; the dataset
    reports it links to that are missing or older than their calculation
    are built first (each into its dataset's own log) when ``build_missing``."""
    from meg_qc.report.multi_build import make_multi_dataset_reports

    reports.logger("Running the multi-dataset report...")
    first = reports.datasets[0]
    common = reports.common(first)
    common.pop("derivatives_base")
    with logged(reports, first, "plotting-multi"):
        make_multi_dataset_reports(
            reports.datasets,
            derivatives_bases=[reports.outputs[ds] for ds in reports.datasets],
            output_report_path=reports.output_report,
            n_jobs=reports.njobs,
            attempt=reports.attempt,
            build_missing=build_missing,
            logger=reports.logger,
            **common,
        )
