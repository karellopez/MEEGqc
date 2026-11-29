# Contributing to MEEGqc

## Set up

```bash
git clone https://github.com/ANCPLabOldenburg/MEEGqc.git
cd MEEGqc
pip install -e ".[dev]"
pre-commit install          # the checks below run before every commit
```

## The checks

Every push and pull request runs `.github/workflows/quality.yml`; run the same
checks locally before you push:

| Check | Command | What it catches |
|---|---|---|
| Ruff | `ruff check meg_qc tests plugins` | syntax errors, undefined or unused names, comparison and statement mistakes (rules `E4`, `E7`, `E9`, `F`) |
| Codespell | `codespell` | misspellings and British spellings: MEEGqc writes US English everywhere (code, messages, reports, documentation) |
| Tests without data | `QT_QPA_PLATFORM=offscreen pytest tests --ignore=tests/gui --ignore=tests/realdata --cov` | the engine, settings, logs, timings, installers |
| GUI tests | `QT_QPA_PLATFORM=offscreen pytest tests/gui/test_gui.py` (one file per process) | the windows, built offscreen |

Run the GUI tests one file per process and judge them by the exit code, not by
the last line pytest prints: a process can crash after every test in it
passed.

The tests with real recordings (`tests/realdata`) need the fixture bundle:
`python tests/run_local.py` downloads it and runs everything (see
`tests/README.md`). They run on every system and Python version in
`.github/workflows/tests.yml`, started by hand from the Actions tab.

Coverage is measured on the tests without data and the GUI tests; the CI run
shows the total and each file in its summary.

## Writing code

- Engine code (`meg_qc/calculation`, `meg_qc/plotting`, `meg_qc/timing.py`,
  `meg_qc/preferences.py`, `meg_qc/logs.py`) imports no Qt; only `meg_qc/miscellaneous/GUI` does.
- Output paths are named, found, read and written only through
  `meg_qc.outputs`: ask it for a kind (`path_for`, `scan` and `select`,
  `read`, `write`), never build, glob or parse a path of an analysis folder
  yourself, and tell files apart by their kind and values, not by their
  names. `tests/test_output_literals.py` fails on a folder or file name of
  an analysis folder written anywhere else, and
  `tests/test_outputs_third_layout.py` on a caller that depends on where a
  file lives. ancpbids reads only the raw dataset, through
  `meg_qc/raw_dataset.py`.
- Every column of every MEEGqc table is described once, in
  `meg_qc/outputs/columns.py` (both layouts write the descriptions as the
  tables' JSON sidecars, one per kind of table at the top of
  `calculation/`); a new column gets its sentence there, and
  `tests/test_bids_layout.py` fails on a column of the golden outputs it
  does not describe. The files a BIDS rule defines (the BIDS layout's
  channels, events, physio and motion files) are made from the MEEGqc
  tables in one place, `meg_qc/bids_files.py`, never by a metric.
- A number a report derives from the metric files is computed in
  `meg_qc/summaries.py`, which the calculation runs to store it and the reports
  call: one definition of every such computation.
  `tests/fixtures/summary_equality.py` checks every stored summary against the
  reports' own code. Read a summary table with `meg_qc.summaries.numbers` (or
  `float_precision="round_trip"`): pandas' default parser is off in the last
  place for about a third of the numbers.
- A new behavior comes with a test that fails without it.
- A renamed setting, function or file is renamed everywhere; old names are not
  kept as aliases. An old setting value is refused with a sentence that names
  the accepted ones.
- Durations are written with `meg_qc.timing.format_duration`, in the user's format
  (`duration_format` in `meg_qc.preferences`: compact by default, or fixed). A command
  reads it once with `use_duration_format()` and hands it to its worker processes. A
  level's elapsed time is its span on the clock (`timing.span_of`, wall-clock starts and
  ends), never the sum of parts that ran at the same time. A log's timings are two
  tables whose every column applies to every row (`timing.Timings`: the levels, and the
  stages); a new column is described in `meg_qc/outputs/columns.py`.
- Messages say what happened and what to do, in plain sentences.
- Every change a user can notice gets a line in `CHANGELOG.md` under
  "Unreleased" (Fixed, Changed or Added): what a user sees and, for a fix, what
  was wrong before.
