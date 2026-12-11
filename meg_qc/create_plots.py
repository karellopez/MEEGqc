"""Command-line helper to run the plotting module."""

import argparse

from meg_qc.commands.parsers import add_dataset_arguments
from meg_qc.report.build import make_subject_reports
from meg_qc.plotting.report_flags import add_report_options, report_options_from


def get_plots() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the MEGqc plotting module: --inputdata <BIDS ds> [--derivatives_output <folder>]"
        )
    )
    add_dataset_arguments(parser, "created")
    add_report_options(parser)
    args = parser.parse_args()

    # The report says which analysis it reads (the dataset's own when the
    # output folder holds no calculation). The report options as the
    # commands read them (their defaults unless given).
    make_subject_reports(args.inputdata, derivatives_base=args.derivatives_output,
                         report_options=report_options_from(args))


if __name__ == "__main__":
    get_plots()
