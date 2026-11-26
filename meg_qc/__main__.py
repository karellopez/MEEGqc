"""``python -m meg_qc``: the calculation's command line, the same as the
``run-meegqc`` console script (``meg_qc.test.run_megqc``)."""
import sys

from meg_qc.test import run_megqc


def main() -> None:
    # Python names the program after this file; the help names the console
    # script this is the same as, and its plotting partner for --run-all.
    sys.argv[0] = "run-meegqc"
    run_megqc()


if __name__ == "__main__":
    main()
