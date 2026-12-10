"""Which reports a plotting run builds: the command line's report flags and the checks of a request (decision 16).

One report per level, QA and QC in one: ``--subject-report`` (one per subject and modality), ``--dataset-report`` (one
per dataset and modality), ``--multi-dataset-report`` (one per modality across two datasets or more) and
``--all-reports`` (every one the datasets given allow). With none, the subject reports. ``--no-dataset-reports``
leaves out the dataset reports a multi-dataset report would otherwise build first when they are missing or older
than their calculation (:mod:`meg_qc.report.multi_build`).

The flags of MEEGqc 1.1.2 and 1.2.0 (``--qa-subject``, ``--qa-dataset``, ``--qc-dataset``, ``--qa-multi-dataset``,
``--qc-multi-dataset``, ``--qa-all``, ``--qc-all`` and ``--all``) were renamed natively: given, each stops the
command with one sentence naming its replacement, and nothing runs (:data:`RENAMED`). Both commands that build
reports take them from here (``run-meegqc-plotting``, and ``run-meegqc --run-all``); the GUI's three choices are the
same three reports (:data:`LABELS`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional, Sequence

#: The three reports, in the order a run builds them.
LEVELS = ("subject", "dataset", "multi")
#: Each report's flag.
FLAGS = {"subject": "--subject-report", "dataset": "--dataset-report", "multi": "--multi-dataset-report"}
#: The flag of every report the datasets given allow.
ALL_FLAG = "--all-reports"
#: The flag that leaves the missing dataset reports of a multi-dataset report unbuilt.
NO_DATASET_REPORTS = "--no-dataset-reports"
#: What the GUI calls each report.
LABELS = {"subject": "Subject report", "dataset": "Dataset report", "multi": "Multi-dataset report"}
#: The flags MEEGqc 1.1.2 and 1.2.0 had, each with the one that replaced it.
RENAMED = {"--qa-subject": "--subject-report", "--qa-dataset": "--dataset-report", "--qc-dataset": "--dataset-report",
           "--qa-multi-dataset": "--multi-dataset-report", "--qc-multi-dataset": "--multi-dataset-report",
           "--qa-all": ALL_FLAG, "--qc-all": ALL_FLAG, "--all": ALL_FLAG}
_HELP = {
    "subject": "Build the subject report of every subject and modality (QA and QC in one; desc-subjectReport).",
    "dataset": "Build the dataset report of each dataset (QA and QC in one, every GQI attempt inside; "
               "desc-datasetReport_<meg|eeg>.html); --attempt or --input_tsv choose the attempt it opens on.",
    "multi": "Build the multi-dataset report across the datasets given (two or more; QA and QC in one; "
             "desc-multiDatasetReport<stamp>_<meg|eeg>.html), linking to each dataset's report; a dataset report "
             f"that is missing or older than its calculation is built first (unless {NO_DATASET_REPORTS}).",
}


def renamed_sentence(old: str) -> str:
    """The sentence an old report flag stops the command with."""
    return (f"{old} is now {RENAMED[old]}: one report per level holds both QA and QC (MEEGqc's reports were renamed); "
            "nothing was run.")


class _Renamed(argparse.Action):
    """An old report flag: stops the command with :func:`renamed_sentence`, before anything runs."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, help=argparse.SUPPRESS)

    def __call__(self, parser, namespace, values, option_string=None):
        parser.exit(2, f"{parser.prog}: error: {renamed_sentence(option_string)}\n")


def add_report_flags(parser: argparse.ArgumentParser, after: str = "") -> None:
    """The report flags (:data:`FLAGS`, :data:`ALL_FLAG`, :data:`NO_DATASET_REPORTS`) and the old ones that stop with
    their replacement. ``after``: what the help adds ("after the calculation" for ``run-meegqc --run-all``)."""
    tail = f" {after}" if after else ""
    for level in LEVELS:
        parser.add_argument(FLAGS[level], action="store_true", dest=f"{level}_report", help=_HELP[level] + tail)
    parser.add_argument(ALL_FLAG, action="store_true", dest="all_reports",
                        help="Build every report the datasets given allow (subject, dataset and, with two datasets "
                             "or more, multi-dataset)." + tail)
    parser.add_argument(NO_DATASET_REPORTS, action="store_true", dest="no_dataset_reports",
                        help="With the multi-dataset report: build no missing dataset report first; such a dataset "
                             "is listed without a link, with the command that builds its report.")
    for old in RENAMED:
        parser.add_argument(old, action=_Renamed, dest=f"_renamed_{old.strip('-').replace('-', '_')}")


@dataclass(frozen=True)
class Modes:
    """The reports a run builds."""

    subject: bool = False
    dataset: bool = False
    multi: bool = False

    @property
    def any(self) -> bool:
        return self.subject or self.dataset or self.multi

    def without_multi(self) -> "Modes":
        return Modes(self.subject, self.dataset, False)


def modes_of(subject_report: bool = False, dataset_report: bool = False, multi_dataset_report: bool = False,
             all_reports: bool = False) -> Modes:
    """The reports the flags ask for: every one with ``all_reports``, the subject reports when none is asked."""
    if all_reports:
        return Modes(True, True, True)
    asked = Modes(bool(subject_report), bool(dataset_report), bool(multi_dataset_report))
    return asked if asked.any else Modes(subject=True)


def asked_any(args: argparse.Namespace) -> bool:
    """True when a command line names a report (``run-meegqc --run-all`` builds every one when it names none)."""
    return bool(args.subject_report or args.dataset_report or args.multi_report or args.all_reports)


def check_request(dataset_paths: Sequence[str], modes: Modes, input_tsv: Optional[str],
                  output_report: Optional[str]) -> None:
    """A ValueError naming what a request cannot do: no dataset, the multi-dataset report of one dataset, a GQI table
    for anything but the dataset report of one dataset, an explicit report path for more than one report or for the
    subject reports."""
    n = len(dataset_paths)
    if n < 1:
        raise ValueError("At least one dataset is required in --inputdata.")
    if modes.multi and n < 2:
        raise ValueError(f"{FLAGS['multi']} requires at least two datasets in --inputdata.")
    if input_tsv and not (modes.dataset and n == 1 and not modes.multi):
        raise ValueError(f"--input_tsv is only valid with {FLAGS['dataset']} of a single dataset (the GQI table its "
                         "report opens on).")
    if output_report:
        _check_output_report(n, modes)


def _check_output_report(n: int, modes: Modes) -> None:
    if sum((modes.subject, modes.dataset, modes.multi)) != 1:
        raise ValueError("--output_report is only allowed when exactly one report is selected.")
    if modes.subject:
        raise ValueError(f"--output_report is not used by {FLAGS['subject']}, which writes one report per subject. "
                         f"Use it with {FLAGS['dataset']} or {FLAGS['multi']}.")
    if modes.dataset and n != 1:
        raise ValueError(f"--output_report with {FLAGS['dataset']} is only supported for a single dataset; several "
                         "datasets would write to one path.")


__all__ = ["ALL_FLAG", "FLAGS", "LABELS", "LEVELS", "Modes", "NO_DATASET_REPORTS", "RENAMED", "add_report_flags",
           "asked_any", "check_request", "modes_of", "renamed_sentence"]
