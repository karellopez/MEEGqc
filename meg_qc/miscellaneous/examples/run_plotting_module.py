"""An example: MEEGqc's subject reports made from Python, from a calculation
run before.

    python run_plotting_module.py <BIDS dataset> [--output <folder>] [--jobs -1]

``--output`` is the folder given to the calculation, when its results went
outside the dataset.
"""
import argparse
import time

from meg_qc.timing import format_duration
from meg_qc.plotting.meg_qc_plots import make_plots_meg_qc

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
# Path to the root of your BIDS MEG or EEG dataset.
parser.add_argument("dataset", help="the root of a BIDS MEG or EEG dataset")
# Optional external derivatives root for plotting results.
parser.add_argument("--output", default=None, help="the output folder given to the calculation, if any")
# Number of CPU cores you want to use (for example, 4). Use -1 to utilize all
# available CPU cores.
parser.add_argument("--jobs", type=int, default=-1, help="reports made at once (default -1: every core)")
args = parser.parse_args()

# RUN plotting Module
# ------------------------------------------------------------------
start_time = time.time()

make_plots_meg_qc(args.dataset, args.jobs, args.output)

elapsed_seconds = time.time() - start_time
print(f"Script finished in {format_duration(elapsed_seconds)}.")
