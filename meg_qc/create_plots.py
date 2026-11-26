"""Command-line helper to run the plotting module."""

import argparse

from meg_qc.plotting.meg_qc_plots import make_plots_meg_qc


def get_plots() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the MEGqc plotting module: --inputdata <BIDS ds> [--derivatives_output <folder>]"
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
            "A subfolder named after the dataset will be created automatically."
        ),
    )
    args = parser.parse_args()

    # The report says which analysis it reads (the dataset's own when the
    # output folder holds no calculation).
    make_plots_meg_qc(args.inputdata, derivatives_base=args.derivatives_output)


if __name__ == "__main__":
    get_plots()
