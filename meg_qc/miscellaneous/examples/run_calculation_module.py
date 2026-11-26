"""An example: MEEGqc's calculation run from Python.

    python run_calculation_module.py <BIDS dataset> [--output <folder>]
        [--subjects 009 012] [--jobs 1] [--config <settings.ini>]

Without ``--config`` the settings MEEGqc ships with are used. The results go
into the dataset's ``derivatives/MEEGqc``, or with ``--output`` into
``<output>/<dataset name>/derivatives/MEEGqc``.
"""
import argparse
import time
from pathlib import Path

import meg_qc
from meg_qc.timing import format_duration
from meg_qc.calculation.meg_qc_pipeline import make_derivative_meg_qc

SETTINGS = Path(meg_qc.__file__).parent / "settings"

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
# Path to the root of your BIDS MEG or EEG dataset.
parser.add_argument("dataset", help="the root of a BIDS MEG or EEG dataset")
# Optional external derivatives root. If provided, MEEGqc writes outputs to
# <output>/<dataset_name>/derivatives instead of the input dataset directory.
parser.add_argument("--output", default=None, help="write the results outside the dataset, into this folder")
# Subject IDs to run the pipeline on (all of them when none is given).
parser.add_argument("--subjects", nargs="+", default="all", help="subject labels (default: all)")
# Number of parallel jobs to use during processing. Use -1 to utilize all
# available CPU cores.
#
#  Recommendation based on system memory:
#     - 8 GB RAM: up to 1 parallel job (default)
#     - 16 GB RAM: up to 2 parallel jobs
#     - 32 GB RAM: up to 6 parallel jobs
#     - 64 GB RAM: up to 16 parallel jobs
#     - 128 GB RAM: up to 30 parallel jobs
#
#    -1 uses all available CPU cores. This may not always be optimal,
#    especially when processing many subjects on systems with limited memory:
#    if you have many CPU cores but low RAM, this can lead to crashes. As a
#    rule of thumb, your available RAM (in GB) should be at least 3.5 times
#    the number of CPUs. For example, using 16 CPUs requires at least 56 GB of
#    total system memory (46 GB of available memory).
parser.add_argument("--jobs", type=int, default=1, help="recordings computed at once (default 1; -1: every core)")
# A INI config file with user-defined parameters.
parser.add_argument("--config", default=str(SETTINGS / "settings.ini"),
                    help="the settings file (default: the one MEEGqc ships with)")
args = parser.parse_args()

# RUN Calculation Module
# ------------------------------------------------------------------
start_time = time.time()

make_derivative_meg_qc(
    args.config,
    str(SETTINGS / "settings_internal.ini"),  # MEEGqc's internal parameters
    args.dataset,
    args.subjects,
    n_jobs=args.jobs,
    derivatives_base=args.output,
)

elapsed_seconds = time.time() - start_time
print(f"Script finished in {format_duration(elapsed_seconds)}.")
