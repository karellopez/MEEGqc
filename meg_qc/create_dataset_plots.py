"""Command-line helper to build the dataset report (QA and QC in one, every GQI attempt inside)."""

import argparse

from meg_qc.outputs import analysis_for
from meg_qc.plotting.report_flags import add_report_options, report_options_from
from meg_qc.report.dataset_build import make_dataset_reports


def get_dataset_plots() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the MEEGqc dataset report, QA and QC in one: --inputdata <BIDS ds> "
            "[--derivatives_output <folder>]"
        )
    )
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
            "A subfolder named after the dataset will be used automatically."
        ),
    )
    parser.add_argument(
        "-njobs",
        "--njobs",
        type=int,
        default=1,
        required=False,
        help="Number of processes: the summaries of earlier outputs made side by side, and the MEG and the EEG "
             "report built side by side (1=one after another, -1=all cores).",
    )
    # The report options, as run-meegqc-plotting reads them (each at its
    # default unless given), handed to the report below.
    add_report_options(parser)
    args = parser.parse_args()

    data_directory = args.inputdata
    derivatives_base = args.derivatives_output

    # The analysis the report reads, named without creating anything (the
    # dataset's own when the output folder holds no calculation).
    print(f"___MEGqc___: Reading derivatives from: {analysis_for(data_directory, derivatives_base).source}")

    out = make_dataset_reports(
        data_directory,
        derivatives_base=derivatives_base,
        n_jobs=args.njobs,
        report_options=report_options_from(args),
    )
    if not out:
        print("___MEGqc___: No dataset report was generated.")


if __name__ == "__main__":
    get_dataset_plots()
