"""Command-line helper to build the dataset report (one dataset: QA and QC in one, every GQI attempt inside) or
the multi-dataset report (several datasets: QA and QC in one, linking to each dataset's report)."""

from __future__ import annotations

import argparse

from meg_qc.outputs import analysis_for
from meg_qc.plotting.report_flags import add_report_options, report_options_from
from meg_qc.report.dataset_build import make_dataset_reports
from meg_qc.report.multi_build import make_multi_dataset_reports


def get_dataset_qc_plots() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the MEEGqc dataset report (one dataset) or the multi-dataset report: "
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
            "Optional desc-GlobalQualityIndexAttempt*_*.tsv file the dataset report opens on "
            "(the latest attempt when omitted)."
        ),
    )
    parser.add_argument(
        "--attempt",
        type=int,
        required=False,
        help=(
            "Optional GQI attempt the dataset report opens on (it holds every attempt), "
            "and the one the multi-dataset report shows of each dataset that has it."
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
        help="Optional explicit output HTML path for the report.",
    )
    parser.add_argument(
        "-njobs",
        "--njobs",
        type=int,
        default=1,
        required=False,
        help="Processes the reports are built in: a dataset's MEG and EEG reports side by side, or the dataset "
             "reports a multi-dataset report builds first when some are missing (1=one after another, -1=all cores).",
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
        out = make_dataset_reports(
            data_directory[0],
            derivatives_base=derivatives_base,
            n_jobs=args.njobs,
            output_report_path=args.output_report,
            report_options=report_options,
            attempt=args.attempt,
            input_tsv=args.input_tsv,
        ) or None
    else:
        if args.input_tsv:
            print("___MEGqc___: --input_tsv is ignored in multi-dataset mode (automatic attempt/latest selection per dataset).")
        out = make_multi_dataset_reports(
            data_directory,
            derivatives_bases=[derivatives_base] * len(data_directory) if derivatives_base else None,
            output_report_path=args.output_report,
            attempt=args.attempt,
            report_options=report_options,
            n_jobs=args.njobs,
        ) or None
    if out is None:
        print("___MEGqc___: No report was generated.")


if __name__ == "__main__":
    get_dataset_qc_plots()
