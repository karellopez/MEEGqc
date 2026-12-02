"""Command-line helper to run dataset-level QC plotting."""

from __future__ import annotations

import argparse

from meg_qc.outputs import analysis_for
from meg_qc.plotting.meg_qc_dataset_qc_plots import (
    make_dataset_qc_plots_meg_qc,
    make_dataset_qc_plots_multi_meg_qc,
)
from meg_qc.plotting.report_flags import add_report_options, report_options_from


def get_dataset_qc_plots() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run MEGqc dataset-level QC plotting from Global Quality Index TSV: "
            "--inputdata <BIDS ds1> [<BIDS ds2> ...] [--input_tsv <path>] [--attempt <int>] "
            "[--derivatives_output <folder>] [--output_report <html path>]"
        )
    )
    parser.add_argument(
        "--inputdata",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to the root of your BIDS MEG dataset(s)",
    )
    parser.add_argument(
        "--input_tsv",
        type=str,
        required=False,
        help=(
            "Optional explicit desc-GlobalQualityIndexAttempt*_*.tsv file. "
            "If omitted, latest attempt is selected automatically."
        ),
    )
    parser.add_argument(
        "--attempt",
        type=int,
        required=False,
        help=(
            "Optional attempt number to select input TSV automatically "
            "when --input_tsv is not provided."
        ),
    )
    parser.add_argument(
        "--derivatives_output",
        type=str,
        required=False,
        help=(
            "Optional folder to store derivatives outside the BIDS dataset. "
            "A subfolder named after the dataset is used automatically."
        ),
    )
    parser.add_argument(
        "--output_report",
        type=str,
        required=False,
        help="Optional explicit output HTML path for the QC dataset report.",
    )
    parser.add_argument(
        "-njobs",
        "--njobs",
        type=int,
        default=1,
        required=False,
        help="Number of processes a report's top tabs are built in with --build-tabs-side-by-side "
             "(1=one after another, -1=all cores).",
    )
    # The report options, as run-meegqc-plotting reads them (each at its
    # default unless given), handed to the report below.
    add_report_options(parser)
    args = parser.parse_args()
    report_options = report_options_from(args)

    data_directory = args.inputdata
    derivatives_base = args.derivatives_output

    # The analyses the report reads, named without creating anything (each
    # dataset's own when the output folder holds no calculation).
    for ds in data_directory:
        print(f"___MEGqc___: Reading derivatives from: {analysis_for(ds, derivatives_base).source}")

    if len(data_directory) == 1:
        out = make_dataset_qc_plots_meg_qc(
            dataset_path=data_directory[0],
            input_tsv=args.input_tsv,
            output_html=args.output_report,
            attempt=args.attempt,
            derivatives_base=derivatives_base,
            report_options=report_options,
            n_jobs=args.njobs,
        )
    else:
        if args.input_tsv:
            print("___MEGqc___: --input_tsv is ignored in multi-dataset mode (automatic attempt/latest selection per dataset).")
        out = make_dataset_qc_plots_multi_meg_qc(
            dataset_paths=data_directory,
            output_html=args.output_report,
            attempt=args.attempt,
            derivatives_base=derivatives_base,
            report_options=report_options,
            n_jobs=args.njobs,
        )
    if out is None:
        print("___MEGqc___: No QC dataset report was generated.")


if __name__ == "__main__":
    get_dataset_qc_plots()
