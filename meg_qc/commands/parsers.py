"""The command lines of MEEGqc's console scripts: each one's arguments and
their help, and what the dispatchers take from them.

One function makes each command's parser (:func:`calculation_parser` for
``run-meegqc``, :func:`plotting_parser`, :func:`config_parser`,
:func:`gqi_parser`, :func:`summarize_parser`, :func:`convert_layout_parser`),
given the program name the user typed (``meg_qc.test`` finds it), so
``--help`` names the command as it was called. The arguments several
commands share are added by one function each (:func:`add_profile_arguments`,
:func:`add_dataset_arguments`), and :func:`memory_guard_kwargs` reads the
memory guard's arguments into the dispatchers' keywords.
"""
from __future__ import annotations

import argparse
from typing import Any, Dict

from meg_qc.calculation.resource_budget import (
    DEFAULT_EXPANSION, DEFAULT_GUARD_LEVEL, GUARD_LEVELS, WORKER_GB, level_values,
)
from meg_qc.outputs import LAYOUTS
from meg_qc.outputs.location import NON_PROFILE
from meg_qc.plotting.report_flags import add_report_options
from meg_qc.report.modes import add_report_flags

PROFILE_MODE_HELP = (
    "Analysis routing mode.\n"
    "  non-profile: the MEEGqc folder itself, derivatives/MEEGqc (<output>/MEEGqc\n"
    "       with --output_layout literal): one analysis, no versions.\n"
    "  new-profile: create/use a profile in that folder, MEEGqc/profiles/<analysis_id>.\n"
    "       If --analysis_id is omitted during calculation, one is auto-generated.\n"
    "       For plotting/GQI, 'new-profile' is read-only only when --analysis_id is\n"
    "       provided (internally mapped to reuse-profile).\n"
    "  reuse-profile: use one explicit existing profile (--analysis_id required).\n"
    "  latest-profile: resolve the most recently modified profile automatically."
)

PROFILE_ID_HELP = (
    "Analysis profile identifier.\n"
    "Required for analysis_mode='reuse-profile'.\n"
    "Optional for 'new-profile' during calculation (auto-generated if omitted).\n"
    "Ignored in non-profile mode."
)


# --------------------------------------------------------------------------- #
# Arguments several commands share
# --------------------------------------------------------------------------- #
def add_profile_arguments(parser: argparse.ArgumentParser) -> None:
    """``--analysis_mode`` and ``--analysis_id``: which analysis of a dataset
    a command reads or writes (the calculation, the reports, the GQI)."""
    parser.add_argument(
        "--analysis_mode",
        type=str,
        choices=["non-profile", "new-profile", "reuse-profile", "latest-profile"],
        metavar="MODE",
        default=NON_PROFILE,
        help=PROFILE_MODE_HELP,
    )
    parser.add_argument(
        "--analysis_id",
        type=str,
        required=False,
        help=PROFILE_ID_HELP,
    )


def add_dataset_arguments(parser: argparse.ArgumentParser, subfolder: str) -> None:
    """``--inputdata`` (one dataset) and ``--derivatives_output`` of the
    report scripts (``meg_qc/create_plots.py``, ``create_dataset_plots.py``);
    ``subfolder``: what becomes of the dataset's folder in the output folder
    ("created" or "used")."""
    parser.add_argument(
        "--inputdata",
        type=str,
        required=True,
        help="Path to the root of your BIDS MEG dataset",
    )
    parser.add_argument(
        "--derivatives_output",
        type=str,
        required=False,
        help=(
            "Optional folder to store derivatives outside the BIDS dataset. "
            f"A subfolder named after the dataset will be {subfolder} automatically."
        ),
    )


def memory_guard_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    """The memory-guard keyword arguments of the dispatchers, from the CLI.

    ``--memory-guard LEVEL`` sets all three numbers for this machine; any of
    ``--mem-fraction``, ``--mem-reserve-gb`` or ``--assume-expansion`` given
    explicitly overrides its value. ``off`` switches the guard off.
    """
    level = getattr(args, "memory_guard", DEFAULT_GUARD_LEVEL)
    enabled = level != "off"
    fraction, reserve, expansion = level_values(
        level if enabled else DEFAULT_GUARD_LEVEL)
    given = {
        "mem_fraction": getattr(args, "mem_fraction", None),
        "mem_reserve_gb": getattr(args, "mem_reserve_gb", None),
        "assume_expansion": getattr(args, "assume_expansion", None),
    }
    return {
        "memory_guard": enabled,
        "mem_fraction": fraction if given["mem_fraction"] is None else given["mem_fraction"],
        "mem_reserve_gb": reserve if given["mem_reserve_gb"] is None else given["mem_reserve_gb"],
        "assume_expansion": (expansion if given["assume_expansion"] is None
                             else given["assume_expansion"]),
    }


# --------------------------------------------------------------------------- #
# run-meegqc: the calculation
# --------------------------------------------------------------------------- #
def calculation_parser(prog: str, plotting_prog: str) -> argparse.ArgumentParser:
    """The parser of ``run-meegqc`` (``prog``, as typed); ``plotting_prog``:
    the plotting command of the same family, which ``--run-all``'s help names."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Command-line argument parser for MEEGqc calculation.\n"
            "--inputdata (required): one or more BIDS dataset paths.\n"
            "--config (optional): path to a config file.\n"
            "--subs (optional): list of subject IDs (defaults to all).\n"
            "--n_jobs (optional): recordings processed in parallel.\n"
            "--derivatives_output (optional): external derivatives parent folder.\n"
            "--output_format (optional): the file layout, meegqc (default) or bids.\n"
            "Results go into the MEEGqc folder: <dataset>/derivatives/MEEGqc, or the one\n"
            "under --derivatives_output (see --output_layout); with a profile mode into\n"
            "MEEGqc/profiles/<analysis_id>. Each run writes its log there:\n"
            "logs/<date>_<time>_calculation.log."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    _calculation_inputs(parser)
    _calculation_outputs(parser)
    add_profile_arguments(parser)
    _calculation_policies(parser)
    _memory_guard_arguments(parser)
    _run_all_arguments(parser, plotting_prog)
    return parser


def _calculation_inputs(parser: argparse.ArgumentParser) -> None:
    """The datasets, settings, subjects and workers of a calculation."""
    parser.add_argument(
        "--inputdata",
        nargs="+",
        type=str,
        required=True,
        help=(
            "Path(s) to the root of one or more BIDS MEG datasets.\n"
            "Examples:\n"
            "  --inputdata /path/to/dataset\n"
            "  --inputdata /path/to/ds1 /path/to/ds2"
        ),
    )

    parser.add_argument(
        "--config",
        type=str,
        required=False,
        help=(
            "Path to one global INI config file for all datasets.\n"
            "Optional: if omitted, package default settings.ini is used."
        ),
    )
    parser.add_argument(
        "--config_per_dataset",
        nargs="+",
        type=str,
        required=False,
        help=(
            "Optional per-dataset config overrides.\n"
            "Format per entry: <dataset_path>::<path/to/settings.ini>\n"
            "Entries override --config for the matching dataset."
        ),
    )

    parser.add_argument(
        "--subs",
        nargs="+",
        type=str,
        required=False,
        help=(
            "List of subject IDs to process.\n"
            "Optional: if omitted, all subjects are processed."
        ),
    )
    parser.add_argument(
        "--subs_per_dataset",
        nargs="+",
        type=str,
        required=False,
        help=(
            "Optional per-dataset subject overrides.\n"
            "Format per entry: <dataset_path>::<all|sub1,sub2,...>\n"
            "Example:\n"
            "  --subs_per_dataset \\\n"
            "    /path/ds1::001,002 \\\n"
            "    /path/ds2::all\n"
            "Unlisted datasets fallback to --subs (or all)."
        ),
    )

    parser.add_argument(
        "--n_jobs",
        type=int,
        required=False,
        default=1,
        help=(
            "Number of recordings processed in parallel.\n"
            "Default is 1. Use -1 to utilize all available CPU cores.\n"
            "The memory guard (--memory-guard) may run fewer at once when\n"
            "they would not fit in RAM; the log says how many it allowed."
        ),
    )


def _calculation_outputs(parser: argparse.ArgumentParser) -> None:
    """Where a calculation writes and in which file layout."""
    parser.add_argument(
        "--derivatives_output",
        type=str,
        required=False,
        help=(
            "Optional external parent folder for derivatives. "
            "Per-dataset subfolders are created automatically."
        ),
    )
    parser.add_argument(
        "--output_layout",
        choices=["bids", "literal"],
        default="bids",
        help=(
            "External output layout. 'bids' (default) writes to "
            "<output>/<dataset>/derivatives/MEEGqc. 'literal' writes to "
            "<output>/MEEGqc; multi-dataset runs add one dataset folder."
        ),
    )
    parser.add_argument(
        "--output_format",
        choices=tuple(LAYOUTS),
        default=None,
        help=(
            "The file layout of the outputs, over output_format in the settings file\n"
            "(by default the settings file's: meegqc in the package's settings):\n"
            "  meegqc: the MEEGqc layout, what earlier versions wrote and tools such as\n"
            "          CBRAIN read.\n"
            "  bids:   the BIDS layout: calculation/ is a BIDS derivative dataset, with\n"
            "          the files BIDS defines (channels, events, physio, head motion)\n"
            "          beside MEEGqc's tables.\n"
            "Not --output_layout, which says where the MEEGqc folder sits. A folder that\n"
            "holds one layout is never written in the other."
        ),
    )


def _calculation_policies(parser: argparse.ArgumentParser) -> None:
    """What a calculation does with settings snapshots and subjects already there."""
    parser.add_argument(
        "--existing_config_policy",
        type=str,
        choices=["provided", "latest_saved", "stop"],
        default="provided",
        help=(
            "Policy when settings snapshots already exist in selected profile: "
            "provided (default), latest_saved, stop."
        ),
    )
    parser.add_argument(
        "--processed_subjects_policy",
        type=str,
        choices=["skip", "rerun", "stop"],
        default="skip",
        help=(
            "Policy for subjects already processed in selected profile/config: "
            "skip (default), rerun, stop."
        ),
    )


def _memory_guard_arguments(parser: argparse.ArgumentParser) -> None:
    """The memory guard (:func:`memory_guard_kwargs` reads them) and the
    temporary files of a run that failed."""
    parser.add_argument(
        "--memory-guard",
        choices=["off", *GUARD_LEVELS],
        default=DEFAULT_GUARD_LEVEL,
        metavar="LEVEL",
        help=(
            "How strictly to limit parallel recordings to what fits in RAM: "
            "off, " + ", ".join(GUARD_LEVELS) + f" (default {DEFAULT_GUARD_LEVEL}). "
            "Each level sets the three numbers below; any of them given "
            "explicitly overrides the level. 'off' runs --n_jobs recordings "
            "at once whatever the memory."
        ),
    )
    parser.add_argument(
        "--mem-fraction",
        type=float,
        default=None,
        help=(
            "Share of currently available RAM this run may use, 0-1 "
            "(balanced: 0.5)."
        ),
    )
    parser.add_argument(
        "--mem-reserve-gb",
        type=float,
        default=None,
        help=(
            "RAM always left free, in GB (balanced: 12.5%% of total RAM, at "
            "most 32)."
        ),
    )
    parser.add_argument(
        "--assume-expansion",
        type=float,
        default=None,
        help=(
            "Assumed RAM per recording, as a multiple of its data in memory "
            "(8 bytes per sample of every channel, as MNE holds it), above "
            f"the {WORKER_GB:g} GB every worker holds (balanced: "
            f"{DEFAULT_EXPANSION:g}, measured on MEG and EEG recordings of every "
            "format). Raise it if the guard is letting runs grow too large "
            "for your data."
        ),
    )
    parser.add_argument(
        "--keep-temp-on-error",
        action="store_true",
        help=(
            "Keep intermediate .tmp files when a dataset run errors, useful "
            "for debugging failed preprocessing."
        ),
    )


def _run_all_arguments(parser: argparse.ArgumentParser, plotting_prog: str) -> None:
    """``--run-all`` and the reports it builds."""
    parser.add_argument(
        "--run-all",
        action="store_true",
        dest="run_all_reports",
        help=(
            f"After calculation finishes, build every report in one shot "
            f"(equivalent to {plotting_prog} --all-reports; or the reports its report flags name)."
        ),
    )
    # Backward-compatible alias retained for existing scripts.
    parser.add_argument(
        "--run_all_reports",
        action="store_true",
        dest="run_all_reports",
        help=argparse.SUPPRESS,
    )
    # The plotting's report flags for --run-all (every report when none is named).
    add_report_flags(parser, "After the calculation, with --run-all.")
    add_report_options(parser, "How the reports of --run-all are built.")


# --------------------------------------------------------------------------- #
# get-meegqc-config
# --------------------------------------------------------------------------- #
def config_parser(prog: str) -> argparse.ArgumentParser:
    """The parser of ``get-meegqc-config`` (``prog``, as typed)."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="parser for MEEGqc get_config: "
                    "--target_directory (mandatory) path/to/directory to store the config"
    )
    parser.add_argument(
        "--target_directory",
        type=str,
        required=True,
        help="Path to which the default MEEGqc config file (settings.ini) will be copied."
    )
    parser.add_argument(
        "--filename",
        type=str,
        required=False,
        default="settings.ini",
        help="Optional filename for the copied config (default: settings.ini).",
    )
    return parser


# --------------------------------------------------------------------------- #
# run-meegqc-plotting: the reports
# --------------------------------------------------------------------------- #
def plotting_parser(prog: str) -> argparse.ArgumentParser:
    """The parser of ``run-meegqc-plotting`` (``prog``, as typed)."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            f"MEEGqc reports: one report per level, QA and QC in one.\n\n"
            f"  --subject-report        each subject's report\n"
            f"  --dataset-report        each dataset's report\n"
            f"  --multi-dataset-report  one report across two datasets or more\n"
            f"  --all-reports           every report the datasets given allow\n\n"
            f"Examples:\n"
            f"  The subject reports of a dataset:\n"
            f"    {prog} --inputdata /path/ds --subject-report\n\n"
            f"  The dataset report, opening on GQI attempt 2:\n"
            f"    {prog} --inputdata /path/ds --dataset-report --attempt 2\n\n"
            f"  The multi-dataset report (missing dataset reports built first):\n"
            f"    {prog} --inputdata /path/ds1 /path/ds2 --multi-dataset-report\n\n"
            f"  Every report (one shot):\n"
            f"    {prog} --inputdata /path/ds1 /path/ds2 --all-reports"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--inputdata",
        nargs="+",
        type=str,
        required=True,
        help="Path(s) to one or more BIDS MEG datasets.",
    )
    parser.add_argument(
        "--derivatives_output",
        type=str,
        required=False,
        help=(
            "Optional external derivatives parent folder. For single-dataset "
            "modes, dataset-specific derivatives are resolved from this root."
        ),
    )
    parser.add_argument(
        "--output_layout",
        choices=["bids", "literal"],
        default="bids",
        help=(
            "External output layout. 'bids' (default) keeps a BIDS root; "
            "'literal' reads and writes MEEGqc directly below the supplied path."
        ),
    )
    add_profile_arguments(parser)
    _report_choices(parser)
    parser.add_argument(
        "-njobs",
        "--njobs",
        type=int,
        default=1,
        required=False,
        help="Parallel workers for supported QA plotting tasks (1=sequential, -1=all cores).",
    )
    add_report_flags(parser)
    add_report_options(parser)
    return parser


def _report_choices(parser: argparse.ArgumentParser) -> None:
    """Where a report is written, and the GQI attempt and table it opens on."""
    parser.add_argument(
        "--output_report",
        type=str,
        required=False,
        help=(
            "Optional explicit report path, allowed when exactly one report is "
            "selected: the dataset report (--dataset-report, one dataset) or the "
            "multi-dataset report (--multi-dataset-report). One rule for every report: "
            "a file path (report.html) puts each modality's report beside it as "
            "report_meg.html and report_eeg.html; a folder takes each report under its "
            "usual name. With --split-output each report is the folder named like its "
            "file (report_meg/)."
        ),
    )
    parser.add_argument(
        "--attempt",
        type=int,
        required=False,
        help=(
            "The GQI attempt the dataset report opens on (it holds every attempt "
            "found, with an attempt switch; the latest by default), and the attempt "
            "the multi-dataset report shows of each dataset that has it (else that "
            "dataset's latest)."
        ),
    )
    parser.add_argument(
        "--input_tsv",
        type=str,
        required=False,
        help=(
            "A GQI table (desc-GlobalQualityIndexAttempt<n>_<meg|eeg>.tsv) the dataset "
            "report opens on (shown beside the analysis's attempts when it is not one "
            "of them). Allowed only with the dataset report (--dataset-report) of a "
            "single dataset."
        ),
    )


# --------------------------------------------------------------------------- #
# globalqualityindex
# --------------------------------------------------------------------------- #
def gqi_parser(prog: str) -> argparse.ArgumentParser:
    """The parser of ``globalqualityindex`` (``prog``, as typed)."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Recompute Global Quality Index using previously calculated metrics"
    )
    parser.add_argument(
        "--inputdata",
        nargs="+",
        type=str,
        required=True,
        help="One or more BIDS dataset paths.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=False,
        help="Optional global config file for all datasets.",
    )
    parser.add_argument(
        "--config_per_dataset",
        nargs="+",
        type=str,
        required=False,
        help=(
            "Optional per-dataset config overrides.\n"
            "Format per entry: <dataset_path>::<path/to/settings.ini>"
        ),
    )
    parser.add_argument(
        "--derivatives_output",
        type=str,
        required=False,
        help="Optional folder to store derivatives outside the BIDS dataset",
    )
    parser.add_argument(
        "--output_layout",
        choices=["bids", "literal"],
        default="bids",
        help=(
            "External output layout. 'bids' (default) writes a BIDS derivatives "
            "tree; 'literal' uses the supplied path directly."
        ),
    )
    add_profile_arguments(parser)
    return parser


# --------------------------------------------------------------------------- #
# meegqc-summarize, meegqc-convert-layout
# --------------------------------------------------------------------------- #
def summarize_parser(prog: str) -> argparse.ArgumentParser:
    """The parser of ``meegqc-summarize`` (``prog``, as typed)."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Write the per-recording and dataset summaries of MEEGqc outputs that lack them "
            "(written by an earlier version, or by a run that stopped before its end), from "
            "the metric files already there. No metric is computed, and nothing else in the "
            "folder changes."),
    )
    parser.add_argument(
        "folders", nargs="+", metavar="FOLDER",
        help=("A MEEGqc folder (derivatives/MEEGqc, with or without profiles), one profile's "
              "folder, a dataset or an output folder given to the calculation."),
    )
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Write every recording's summaries again, also those already written.",
    )
    return parser


def convert_layout_parser(prog: str) -> argparse.ArgumentParser:
    """The parser of ``meegqc-convert-layout`` (``prog``, as typed)."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Convert MEEGqc outputs from one file layout to the other (the MEEGqc layout, which every "
            "release writes, or the BIDS layout). The converted folder is written into a temporary "
            "folder first and checked: every file is read in both layouts and must hold the same values. "
            "Only then is it put in place. Without --output or --in-place the original is not touched."),
    )
    parser.add_argument(
        "folder", metavar="FOLDER",
        help=("A MEEGqc folder (derivatives/MEEGqc, or <output>/MEEGqc), converted with all its profiles, "
              "or one profile's folder (derivatives/MEEGqc/profiles/<id>)."))
    parser.add_argument(
        "--to", required=True, choices=tuple(LAYOUTS),
        help="The layout to convert to: meegqc (the MEEGqc layout) or bids (the BIDS layout).")
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--output", metavar="DIR",
        help=("Write the converted copy into DIR, as DIR/MEEGqc, which every command reads with "
              "--derivatives_output DIR --output_layout literal. Without --output or --in-place the copy "
              "is written beside FOLDER, as <FOLDER>-<layout> (a profile <id>-<layout>)."))
    where.add_argument(
        "--in-place", action="store_true",
        help=("Replace FOLDER with its converted copy: written beside it first and checked, then put in "
              "its place; a failure leaves FOLDER as it was."))
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Say what would be converted, made, copied and left out, and where; write nothing.")
    return parser
