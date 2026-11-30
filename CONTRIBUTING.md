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
| Ruff | `ruff check meg_qc tests plugins scripts` | syntax errors, undefined or unused names, comparison and statement mistakes (rules `E4`, `E7`, `E9`, `F`) |
| Codespell | `codespell` | misspellings and British spellings: MEEGqc writes US English everywhere (code, messages, reports, documentation) |
| Tests without data | `QT_QPA_PLATFORM=offscreen pytest tests --ignore=tests/gui --ignore=tests/realdata --cov` | the engine, settings, logs, timings, installers |
| GUI tests | `QT_QPA_PLATFORM=offscreen pytest tests/gui/test_gui.py` (one file per process) | the windows, built offscreen |
| Code-quality metrics | `python scripts/quality_metrics.py --check` | a function, module, class or the coverage worse than `quality/baseline.json` (see "Code-quality metrics" below) |

Run the GUI tests one file per process and judge them by the exit code, not by
the last line pytest prints: a process can crash after every test in it
passed.

The tests with real recordings (`tests/realdata`) need the fixture bundle:
`python tests/run_local.py` downloads it and runs everything (see
`tests/README.md`). They run on every system and Python version in
`.github/workflows/tests.yml`, started by hand from the Actions tab.

Coverage is measured on the tests without data and the GUI tests; the CI run
shows the total and each file in its summary.

## Code-quality metrics

`scripts/quality_metrics.py` reads the source of `meg_qc/` (it never imports
MEEGqc) and writes `quality/metrics.json` (every number) and
`quality/REPORT.md` (a summary, the top lists and a table of every module).
CI runs it in the `metrics` job of `quality.yml` with the coverage the `tests`
job measured, shows the report in the job's summary and attaches both files
(artifact `quality-report`). The same tree gives the same files.

| Metric | What it is |
|---|---|
| Cyclomatic complexity | Per function and method: the number of independent paths through it (one, plus one for each `if`, `elif`, loop, `except`, `and`, `or` ...). Every path is a case to understand and to test. radon's grades: A 1-5, B 6-10, C 11-20, D 21-30, E 31-40, F 41 and more. Per module, the worst and the mean. |
| Maintainability index | Per module, 0 to 100, from its size (lines and Halstead volume, a count of operators and operands), its complexity and its comments (radon). Grade A above 19, B 10 to 19, C 9 and below. It falls with size (every module of more than 1,500 lines is at 0 today): read it beside the module's lines. |
| Duplication ratio | The share of code lines that belong to a block of 8 or more consecutive code lines found again, in the same file or in another. A fix made in one copy is missed in the others. |
| Fan-in, fan-out, instability | Per module: how many modules of `meg_qc` import it, how many it imports, and fan-out / (fan-in + fan-out): 0 for a module others depend on and that depends on none (every change to it is felt), 1 for the reverse. |
| Blast radius | Per module: every module that depends on it, directly or through others, as a count and a share of the other modules. What a change to it can break. |
| Import cycles | Groups of modules that import each other around a loop (the report marks the imports made inside a function, which is how such a loop is kept from failing at import). |
| Class coupling (CBO) | Per class: how many other classes and modules its code uses (bases, decorators, annotations, method bodies). |
| Line and branch coverage | Per module, per package and in total: the statements the tests ran, and both ways out of every decision. |
| Tests | Test functions per tier, test cases run (from the JUnit files of the coverage run) and the test-to-code ratio: source lines of `tests/` per source line of `meg_qc/`. |

How they are measured, and why so:

- Complexity and maintainability come from radon, pinned to one version in the
  `dev` extra (the baseline holds radon's numbers; a test checks that
  `pyproject.toml`, `quality.yml` and the baseline name the same version).
  Python 3.12 to 3.14 give the same numbers; 3.11 reads f-strings with another
  tokenizer and differs by up to 0.4 maintainability points.
- Duplication: exact copies once comments, docstrings, import statements,
  function signatures and whitespace are left aside, found by the script
  itself. pylint's similarity checker compares files pairwise, so it never
  finds a block repeated inside one file (most copies of MEEGqc's large
  report modules), and it cuts every line at a `#`, even inside a string (two
  CSS blocks with different colors look equal to it). Where pylint does look
  (blocks across files), the script finds 99.3 % of the lines pylint marks;
  the rest are those CSS colors. 8 lines: at 4 and 6 the smallest blocks
  found are coincidences (a run of one template line, keyword arguments every
  plotly call shares); from 8 lines every block is a copy.
- Coupling comes from an import graph the script builds from every `import`
  and `from ... import` statement, also those inside functions, relative ones
  resolved. Not from grimp (import-linter's graph), which leaves out every
  module of a folder without `__init__.py` (`calculation/`, `plotting/`,
  `miscellaneous/`: 45 of the 78 modules); with those folders made packages
  the two give the same imports and the same blast radius for every module.
  Modules started by name (`python -m`, plugin entry points,
  `importlib.import_module` of a variable) are not imports.
- Left out of complexity, maintainability and duplication:
  `meg_qc/miscellaneous/optimizations/artifact_detection_ancp.py`, adapted
  from MNE-Python and kept close to its source (it stays in the import
  graph). Not measured as product code: `tests/`, `scripts/`,
  `plugins/template/`. The tests with real recordings need the fixture bundle
  and are not part of the coverage.

### The thresholds and the ratchet

`--check` compares the measurement with the committed `quality/baseline.json`
and exits 1 with one sentence per regression. Today's debt is recorded there;
nothing may get worse:

- A function's complexity may not rise above the larger of its baseline and
  10; a function not in the baseline (new, renamed, or within 10 before) may
  have at most 10, the top of radon's grade B and McCabe's own limit.
- A module's maintainability index may not fall more than 1.0 below its
  baseline; a new module needs at least 10 (grade B).
- The duplication ratio may not rise while the number of duplicated lines
  rises (deleting code that was no copy raises the ratio and is no regression).
- A module's fan-out may not grow (the sentence names the new imports), nor
  its blast radius.
- A class's coupling may not rise above the larger of its baseline and 20
  (today six GUI classes are above 20; the median class uses 4).
- Total line and branch coverage may not fall more than 0.1 percentage point
  below the baseline (two runs of the same tree on one machine differed by
  0.04 point of branch coverage).

### Running it

```bash
pip install -e ".[dev]"
python scripts/quality_metrics.py --check          # everything but coverage, a few seconds

# with coverage, measured as CI measures it:
export QT_QPA_PLATFORM=offscreen
pytest tests --ignore=tests/gui --ignore=tests/realdata --cov -q
for f in tests/gui/test_*.py; do pytest "$f" --cov --cov-append -q; done
coverage json -o coverage.json
python scripts/quality_metrics.py --check --coverage coverage.json
```

Coverage is checked only when `--coverage` is given. A run on another system
than CI's (Linux, Python 3.12) can differ by a few tenths of a percent, since
some code runs on one system only: the coverage verdict that counts is CI's.

### When to update the baseline

`python scripts/quality_metrics.py --update-baseline --coverage coverage.json`
rewrites `quality/baseline.json` from the measurement (without `--coverage` it
keeps the baseline's coverage). Do it on purpose, never to make a regression
pass, and say why in the commit; the diff of the baseline is reviewed like
code. Update it:

- after paying off debt (a function simplified, a module split, copies
  shared, coverage raised), so the gain cannot be lost again;
- after a change the ratchet cannot tell from a regression: a module or a
  function over the threshold renamed or moved (it is new to the baseline), a
  new import between modules that the design calls for (fan-out and blast
  radius grow), a module removed;
- when a threshold or radon's version changes.

The baseline's coverage is CI's: take `coverage.json` from the `coverage`
artifact of the CI run of the same commit.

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
- Only the calculation chooses a file layout (`output_format`, given to
  `analysis_for(output_format=...)`); every other step gets the layout an
  analysis is in from `analysis_for` (judged by `meg_qc/outputs/formats.py`
  from the files only one layout writes), and `analysis_for(create=True)`
  refuses a folder holding the other layout before anything is written.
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
