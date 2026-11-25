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
  `meg_qc/logs.py`) imports no Qt; only `meg_qc/miscellaneous/GUI` does.
- A new behavior comes with a test that fails without it.
- A renamed setting, function or file is renamed everywhere; old names are not
  kept as aliases. An old setting value is refused with a sentence that names
  the accepted ones.
- Durations are written with `meg_qc.timing.format_duration`.
- Messages say what happened and what to do, in plain sentences.
- Every change a user can notice gets a line in `CHANGELOG.md` under
  "Unreleased" (Fixed, Changed or Added): what a user sees and, for a fix, what
  was wrong before.
