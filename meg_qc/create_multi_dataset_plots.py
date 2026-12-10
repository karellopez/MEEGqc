"""Command-line helper to build the MEEGqc multi-dataset report (QA and QC in one, linking to each dataset's report)."""

from __future__ import annotations

import argparse

from meg_qc.plotting.report_flags import add_report_options, report_options_from
from meg_qc.report.multi_build import make_multi_dataset_reports


def get_multi_dataset_plots() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the MEEGqc multi-dataset report: "
            "--inputdata <BIDS ds 1> <BIDS ds 2> [more ...] "
            "[--derivatives_output <folder>] [--output_report <html path>]"
        )
    )
    parser.add_argument(
        "--inputdata",
        nargs="+",
        type=str,
        required=True,
        help="Paths to two or more BIDS datasets to compare",
    )
    parser.add_argument(
        "--derivatives_output",
        type=str,
        required=False,
        help=(
            "Optional external derivatives parent folder used for all datasets. "
            "If omitted, each dataset's in-place derivatives are used."
        ),
    )
    parser.add_argument(
        "--output_report",
        type=str,
        required=False,
        help="Optional explicit output HTML path for the multi-dataset report",
    )
    # The report options, as run-meegqc-plotting reads them (each at its
    # default unless given), handed to the report below.
    add_report_options(parser)
    parser.add_argument(
        "-njobs",
        "--njobs",
        type=int,
        default=1,
        required=False,
        help="Dataset reports built side by side when some are missing (1=one after another, -1=all cores).",
    )
    args = parser.parse_args()

    dataset_paths = args.inputdata
    derivatives_base = args.derivatives_output
    derivatives_bases = [derivatives_base] * len(dataset_paths) if derivatives_base else None

    out = make_multi_dataset_reports(
        dataset_paths,
        derivatives_bases=derivatives_bases,
        output_report_path=args.output_report,
        n_jobs=args.njobs,
        report_options=report_options_from(args),
    )
    if not out:
        print("___MEGqc___: No multi-dataset report was generated.")


if __name__ == "__main__":
    get_multi_dataset_plots()
