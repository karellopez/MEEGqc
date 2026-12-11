# Contributing to MEEGqc

## Set up

```bash
git clone https://github.com/ANCPLabOldenburg/MEEGqc.git
cd MEEGqc
pip install -e ".[dev]"
pre-commit install          # the checks below run before every commit
```

## How to test

Testing comes in two weights. While a change is built, every step runs the
**light check**: short recordings, a few subjects, the golden set, in minutes,
so each step is tested and reviewed at once. Once, at the end of a round of
steps, the **end phase** runs the full recordings, every report, Windows and
Linux and the released versions' outputs, and the defects it finds are fixed
then.

### The light check, during development

```bash
export MEEGQC_TEST_DATA=/path/to/meegqc_test_data    # the fixture bundle (tests/README.md)
export MEEGQC_CORPUS=/path/to/meg_datasets:/path/to/eeg_datasets   # the test corpus, read only
python scripts/light_check.py --base <the commit your change starts from>
```

One command runs every part, the long runs in the background while the
tests run, and ends with a table: each part's verdict, its time and, for a
failure, a sentence that says what failed (the test, the regression, the
values that moved). It writes `summary.md` and `summary.json` into its work
folder (`--work`, else `MEEGQC_LIGHT_WORK`, else `<temp>/meegqc_light`), with
every log. Exit 0 when no part failed.

| Part | What runs | Passes when |
|---|---|---|
| `ruff` | `ruff check meg_qc tests plugins scripts` | no finding |
| `codespell` | `codespell` | no finding |
| `unit` | the tests without data, spread over `--workers` processes (pytest-xdist), with coverage measured as CI measures it (below) | every test passes |
| `gui` | each GUI test file in its own process, coverage appended | every process exits 0 (a process can crash after its last test passed) |
| `quality` | `scripts/quality_metrics.py --check --base REF` with that coverage | no regression against `quality/baseline.json` |
| `golden` | the five golden runs of the tree on the fixture bundle (`scripts/golden_runs.py`), compared with those of the commit `--base`, order included | every output equal |
| `light` | the light corpus runs (`scripts/corpus_runs.py`, below), compared with those of `--base` | every run passes and every output is equal |
| `megnet` | MEGnet's tests with MEGnet installed and the bundle: the test files named for MEGnet and every test that skips where MEGnet is not installed, found by its own skip (below, "MEGnet's tests"), each GUI file in a process of its own; and what the golden G2 run and the light MEGnet run show | the tests pass and ran, and both runs made MEGnet's references and named them in their subject reports; skipped, said, where MEGnet is not installed or there is no bundle |

Choose parts with `--parts` (names, or `code` for ruff to quality, `runs`
for golden, light and megnet) and leave some out with `--skip`: a change to
the reports alone can `--skip light`; `--datasets a,b` limits the light runs.
The runs of the base commit are made once and kept in the work folder (a
commit is exported with `git archive`, never checked out); a check after the
base moved, or after the system emptied the temporary folder, makes them
again first.

What it costs, measured on an Apple M1 Pro (ten cores) with other work beside
it: about 20 minutes in all. The tests without data take about 6 minutes on
four processes (8 in one process), the GUI files half a minute, the golden
runs 8 minutes, the light runs 12 (ds_007353's sixteen recordings bound
them), MEGnet's tests 6; the runs go on while the tests run. A first check
after the base moved adds the base's runs: about 5 minutes for the golden
runs and 10 for the light runs.

A difference is a failure until someone has read it. A step meant to change
values (a fix of the calculation) fails `golden` and `light` on purpose; the
comparison then says which values moved, by how much and where
(`<work>/corpus/light/comparison.md`, `<work>/logs/golden_G*.txt`), and the
step's record says why each was meant.

### The corpus runs

`scripts/corpus_runs.py` runs MEEGqc on every dataset of the corpus (every
folder of `MEEGQC_CORPUS` holding a `dataset_description.json`), each with
the tree's default settings, then its subject and dataset reports, into its
work folder; it never writes into a dataset (a run that does fails). Light,
the default: two minutes of each recording (`[GENERAL] data_crop_tmax =
120`), at most two subjects per dataset, chosen in `LIGHT_SUBJECTS` so that
every format and system of the corpus is reached (the script says which and
why), and the MEGnet run: one ds_camcan subject with `[MEGNET] ecg = always`
and `eog = always`. `--full`, for the end phase: every subject, whole
recordings, MEGnet on every MEG dataset.

```bash
python scripts/corpus_runs.py --base HEAD               # light: the tree against HEAD
python scripts/corpus_runs.py --full --base v1.2.0      # the end phase's before and after
```

The comparison goes through `scripts/compare_outputs.py` and
`scripts/explain_outputs.py`, which says every difference by kind: values
moved (how many, the largest relative difference and where, the channel or
the key), a file, a column or a key added or gone, rows changed, flags or text
changed, a report changed. `comparison.md` adds, per dataset and channel type,
the median STD, PtP and drift and the channels flagged noisy and flat, before
(the base) and after (the tree). `scripts/explain_outputs.py A B` explains
any two output folders the same way.

### Coverage the way CI measures it

CI's quality job installs MEEGqc with its `dev` extra only. An environment
with more installed (MEGnet's libraries, or anything else) runs other paths
and covers other lines, so its coverage report is not CI's, and the floors
of `quality/baseline.json` are CI's. `scripts/ci_coverage.py` measures in
any environment as CI does: it finds what the `dev` extra brings (the
requirements of `pyproject.toml`, followed through the installed packages'
own requirements) and hides every other installed package from the test
processes (they cannot be imported and their metadata is not found), puts
MEEGqc's commands on PATH as an installation does, then runs CI's tests in
CI's order and writes `coverage.json` and the JUnit files:

```bash
python scripts/ci_coverage.py --out /tmp/cov --workers 4
python scripts/quality_metrics.py --check --base origin/main \
    --coverage /tmp/cov/coverage.json --junit /tmp/cov/junit/*.xml
python scripts/ci_coverage.py --print-hidden      # what it would hide here
```

`--as-installed` measures with everything visible (what this environment
covers, not CI's figure). The plugin tests cover the plugin system both ways
whatever is installed (they make MEGnet's libraries present or absent
themselves), so `meg_qc/plugins/` measures the same with or without MEGnet.

### The end phase, once before a release

The full testing runs once, after the last step of the round, on the tree to
be released; the defects it finds are fixed then and the affected parts run
again:

1. The full corpus runs against the previous release or the round's first
   commit: `python scripts/corpus_runs.py --full --base REF`. Its
   `comparison.md` is the before and after per dataset and channel type
   (medians, flags, the values that moved and why).
2. Every report of those runs, at every width, through the lead's browser
   checker (`lead_check2.mjs`, kept by the lead outside the repository): no
   problem left.
3. The tests with real recordings: `MEEGQC_TEST_DATA=... pytest tests/realdata`,
   and the GUI tests.
4. The released versions' outputs, made again right before (they live in a
   temporary folder the system empties), then their tests:

   ```bash
   python scripts/released_outputs.py --work /tmp/released --data $MEEGQC_TEST_DATA
   MEEGQC_RELEASED_OUTPUTS=/tmp/released pytest tests/realdata/test_released_outputs.py
   ```

5. Mutation testing of the calculation modules with their tests
   (`scripts/mutation.py`, "Mutation testing" below), the survivors judged.
6. Windows and Linux on the testbench (`tests/testbench/`: `push_worktree.py`
   sends the tree, `testbench.py round --full` runs the suite on every Python
   with the CLI and the GUI on full recordings), and the coverage floors
   checked there.
7. Clean installs on Python 3.11 to 3.14 (`pip install` of the built wheel in
   a new environment per Python), each starting its commands and the GUI.
8. MEGnet on the full data on every system (the full corpus runs hold a MEGnet
   run of every MEG dataset; the testbench installs the plugin).
9. GQI 2's standard anchors calibrated again from the full runs' stored family
   measures (they are provisional until then), and the GQI 2 tests run against
   the full runs too:

   ```bash
   python scripts/gqi2_calibration.py <full runs' out folder> --how "the full corpus runs of <commit>"
   MEEGQC_LIGHT_OUTPUTS=<full runs' out folder> pytest tests/realdata/test_gqi2_same_session.py
   ```

   The script writes `meg_qc/calculation/gqi2/anchors.json` (the anchors per
   modality, each family's typical score and its 5th and 95th percentiles,
   where they came from); `--provisional` marks a light corpus's.

## The checks

Every push and pull request runs `.github/workflows/quality.yml`; run the same
checks locally before you push:

| Check | Command | What it catches |
|---|---|---|
| Ruff | `ruff check meg_qc tests plugins scripts` | syntax errors, undefined or unused names, comparison and statement mistakes (rules `E4`, `E7`, `E9`, `F`), and a `# noqa` that silences nothing (`RUF100`) |
| Codespell | `codespell` | misspellings and British spellings: MEEGqc writes US English everywhere (code, messages, reports, documentation) |
| Tests without data | `QT_QPA_PLATFORM=offscreen pytest tests --ignore=tests/gui --ignore=tests/realdata -n 4 --cov` (`-n`: pytest-xdist's processes) | the engine, settings, logs, timings, installers |
| GUI tests | `QT_QPA_PLATFORM=offscreen pytest tests/gui/test_gui.py` (one file per process) | the windows, built offscreen |
| Code-quality metrics | `python scripts/quality_metrics.py --check --base origin/main` | new or changed code below the standard, and a function, module, class or the coverage worse than `quality/baseline.json` (see "Code-quality metrics" below) |

Run the GUI tests one file per process and judge them by the exit code, not by
the last line pytest prints: a process can crash after every test in it
passed. `scripts/light_check.py` runs all of these and more in one command
("How to test" above).

The tests with real recordings (`tests/realdata`) need the fixture bundle:
`python tests/run_local.py` downloads it and runs everything (see
`tests/README.md`). They run on every system and Python version in
`.github/workflows/tests.yml`, started by hand from the Actions tab.

Coverage is measured on the tests without data and the GUI tests; the CI run
shows the total and each file in its summary.

## Code-quality metrics

`scripts/quality_metrics.py` reads the source of `meg_qc/` (it never imports
MEEGqc) and writes `quality/metrics.json` (every number) and
`quality/REPORT.md` (a summary, the top lists, the changed code, the
exclusions, the release targets and a table of every module). CI runs it in
the `metrics` job of `quality.yml` with the coverage the `tests` job measured
and the code changed since the base of the change, shows the report in the
job's summary and attaches both files (artifact `quality-report`). The same
tree with the same inputs gives the same files.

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
| Changed code | With `--base REF`: the lines that differ from the git reference `REF` (`git diff -U0 REF` of the working tree, renames followed, so a moved file is not new) and every line of a file of `meg_qc/` git does not track. A function or class is changed when a changed line falls between its first and its last line. A line whose code is the reference's and only its comment changed (an unused `# noqa` removed, a comment reworded) is not changed code: the report counts such lines apart, and a pragma or `# noqa` among them is counted with the exclusions. With `--coverage` too: how many of the changed lines the tests ran, and how many of the branches that start on them they took. |
| Exclusions | Everything that leaves code out of a measurement: a `# pragma: no cover`, `no branch` or `no mutate` comment, an entry of `pyproject.toml`'s coverage omit and exclude lists or of mutmut's `do_not_mutate` lists, and a module the script itself leaves out (`EXCLUDED`), each with its reason. |
| Owners | Who brings each part of the package to the release targets: `Q1` the calculation (`meg_qc/calculation/` and its `metrics/`), `M5` the desktop GUI (`meg_qc/miscellaneous/GUI/`, deleted when M5's new GUI replaces it), `Q2` everything else. Every function, class and module carries its owner. |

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

### The standard for new and changed code

Every new or changed piece of code meets this standard, and `--check` holds
the rest of the package where it is (the debt recorded in
`quality/baseline.json` may shrink, never grow):

- **Complexity**: a new or changed function has a cyclomatic complexity of
  at most 10 (McCabe's own limit, NIST SP 500-235; the top of radon's grade
  B). A function above 10 in the baseline is owned by `Q1`, `Q2` or `M5`,
  who bring it down; until then it may not rise. Once an owner has met its
  targets it is marked `done` in `OWNERS` (in the script, beside the
  thresholds): from then on every function it owns may have at most 10,
  whatever the baseline says, and `--update-baseline` records none of its
  functions above 10.
- **Module length**: a new module has at most 1,000 source lines (pylint's
  default `max-module-lines`, counted here without comments and blank
  lines); a module above 1,000 in the baseline may not grow. Switch:
  `MODULE_LENGTH_ENFORCED` (on).
- **Maintainability** (information only, the user's decision of
  2026-12-10: the index mostly measures size, and its parts are held on
  their own): a new module below 20 (radon grades above 19 as A), and a
  module more than 1.0 below its baseline, are reported as notes, never as
  regressions. Switch: `MAINTAINABILITY_ENFORCED` (off).
- **Coupling**: a new class uses at most 15 other classes and modules; a
  class above 15 in the baseline may not rise. A module's fan-out may not
  grow (the sentence names the new imports), nor its blast radius.
- **Duplication**: the number of duplicated code lines (blocks of 8 or more
  lines found twice or more) may not rise. A block that only moved adds
  none; deleting code that was no copy is no regression either.
- **Import cycles**: no new cycle, and no cycle gains a module.
- **Coverage**: total line and branch coverage may not fall more than 0.1
  percentage point below the baseline. Each module has a floor of its own
  (its covered statements and branches when the baseline was written): it
  may not cover fewer statements than the floor's share of them, and at
  most 3 branches fewer. The tolerance is counted in statements and
  branches, not points (one statement is a hundredth of a point in a large
  module and several points in a small one), and it is the largest
  difference of one module between five runs of the same tree: no
  statement, three branches (see "Coverage floors and platforms"). A module
  with code must be in the coverage data (a module no test imports is not,
  in a folder without `__init__.py`).
- **Changed lines** (with `--base` and `--coverage`): the tests run at least
  95 % of the changed executable lines and take at least 90 % of the
  branches that start on a changed line. A line whose comment alone changed
  (its indentation and code as before) is no changed code. The report lists every changed line
  not run (file, line and function).
- **Exclusions**: everything left out of a measurement states its reason
  (below); their number may not grow beyond the baseline's.

`--check` exits 1 with one sentence per regression, naming the file, the
function or class and the number. Without `--base` the changed-code rules
are skipped and the report says so.

### Exclusions and their reasons

A comment that leaves code out takes its reason after ` - `, the form the
package already writes its reasons in:

```python
except OSError:  # pragma: no cover - Windows only: macOS and Linux never raise it here
from .formats import layout_name  # noqa: F401 - re-exported: callers import it from here
```

A `# noqa` leaves a line out of the lint as a pragma leaves it out of a
measurement, so it is counted with the exclusions: it names the rules it
silences and gives its reason the same way. Ruff's `RUF100` refuses a
`# noqa` that silences nothing (a rule the line does not break, or one
`pyproject.toml` does not select), so a reason never outlives its rule.

An entry of `pyproject.toml` (`[tool.coverage.run] omit`, the coverage
`exclude` lists, mutmut's `do_not_mutate` lists) stands alone on its line
with its reason as a comment; a module left out by the script states its
reason in `EXCLUDED`. One without a reason is a regression, and so is one
more exclusion than the baseline holds: if the reason holds, update the
baseline, so the review sees it. The report lists every exclusion.

### Owners and the release targets

The whole package reaches the release targets of decision 19, the desktop
GUI excepted until M5 deletes it:

- 95 % of lines and 90 % of branches covered, the calculation included;
- no function above complexity 10 (15 as the step between);
- no module below maintainability 20 (modules split by purpose, never only
  for the number);
- no module above 1,000 source lines (the module-length rule);
- no duplicated block, no import cycle, no class above coupling 20 (new
  classes at most 15);
- mutation testing: 85 to 90 % of the mutants caught in the calculation
  modules ("Mutation testing" below).

The report's "Release targets" section gives each target, today's value and
the distance, and per owner the functions above 10, the modules below 20,
the modules above 1,000 source lines, the classes above 15, the modules
short of 95 / 90 % with the statements and branches still to cover, the
duplicated blocks and the import cycles: the list `Q1` (the calculation)
and `Q2` (the rest outside the desktop GUI) work from. It is never a regression. Whether "no module below maintainability 20"
is a target or a warning that needs a stated reason per module is one
constant, `MAINTAINABILITY_AT_RELEASE` (a warning until it is decided; the
reasons go in `MAINTAINABILITY_REASONS`).

### Running it

```bash
pip install -e ".[dev]"
python scripts/quality_metrics.py --check --base origin/main   # everything but coverage, a few seconds

# with coverage, measured as CI measures it (scripts/ci_coverage.py, "How to test"):
python scripts/ci_coverage.py --out /tmp/cov --workers 4
python scripts/quality_metrics.py --check --base origin/main --coverage /tmp/cov/coverage.json \
    --junit /tmp/cov/junit/*.xml
```

`--base` takes any git reference (a branch, a tag, a commit): name the one
your change starts from. CI takes a pull request's base, or the commit
before a push. Coverage is checked only when `--coverage` is given, and the
coverage report must be of the tree being measured (the changed lines are
read from it by their numbers).

### Coverage floors and platforms

The coverage floors of `quality/baseline.json` are measured as CI's `quality`
job measures them: the tests without data and then each GUI test file, with
MEEGqc installed with its `dev` extra only. MEGnet's packages (the `megnet`
extra: megnet-neuro, PyTorch, Keras) are not installed there, so the code
only MEGnet reaches is not covered in CI. Measure a floor with
`scripts/ci_coverage.py` ("How to test"), which hides from the tests every
package the `dev` extra does not install, or in an environment without them
(`pip install -e ".[dev]"` in a fresh virtual environment), or take
`coverage.json` from the `coverage` artifact of CI's run of the same commit.
With MEGnet installed the same tests run other paths: the GUI and
calculation code MEGnet reaches is covered more. The plugin system itself
(`meg_qc/plugins/catalog.py`, `meg_qc/plugins/registry.py`) is covered the
same either way: its tests make MEGnet's libraries present and absent
themselves (step T; before, a check with a with-MEGnet report failed those
two modules by 1 and 2 statements).

The floors of Q0 (2026-12-10) are a Mac's measurement. CI measures on Linux
(Python 3.12), and some code runs on one system only, so a module can measure
differently there: before a baseline with new floors is first pushed, its
Linux values are checked on the Linux testbench (the tests without data and
the GUI tests with coverage, as `quality.yml` runs them, and `--check`
against the new baseline). A difference found there is reported and decided,
never met by lowering a floor.

Two runs of the same tree can differ: where code walks a set of strings, the
order follows the process's hash seed (`meg_qc/calculation/meg_qc_pipeline.py`
globs EEG files extension by extension from a set, and three branches there
ran in one run of three and not in the others). The tolerance of a module's
floor is the largest such difference measured, in statements and branches.

### When to update the baseline

`python scripts/quality_metrics.py --update-baseline --coverage coverage.json`
rewrites `quality/baseline.json` from the measurement (without `--coverage` it
keeps the baseline's coverage floors). Do it on purpose, never to make a
regression pass, and say why in the commit; the diff of the baseline is
reviewed like code. Update it:

- after paying off debt (a function simplified, a module split, copies
  shared, coverage raised), so the gain cannot be lost again;
- after a change the ratchet cannot tell from a regression: a module or a
  function over the threshold renamed or moved (it is new to the baseline), a
  new import between modules that the design calls for (fan-out and blast
  radius grow), a module removed, an exclusion added with its reason;
- when a threshold, an owner or radon's version changes.

A floor (a module's maintainability, the total coverage, a module's
coverage) the measurement is below by no more than its tolerance is kept:
within the tolerance a difference is noise, and a floor lowered a little by
noise at every update would sink. A value lower than that is written: the
check refused it, and updating says it was meant.

### MEGnet's tests

MEGnet (the plugin in `meg_qc/plugins/megnet`) needs megnet-neuro with
PyTorch and Keras, which the `dev` extra does not install: CI's quality job
runs without them, so its MEGnet tests skip there, and the coverage of the
code only MEGnet reaches is not CI's. Run them yourself whenever a change
touches the calculation or the reports:

```bash
pip install -e ".[dev,megnet]"               # or: meegqc-plugins install megnet
export QT_QPA_PLATFORM=offscreen
pytest tests/test_megnet_plugin_code.py tests/test_ecg_eog_reference.py tests/test_logs.py
pytest tests/gui/test_gui.py
MEEGQC_TEST_DATA=/path/to/meegqc_test_data pytest tests/realdata/test_megnet_plugin.py
python scripts/golden_runs.py --tree . --tag mine --only G2   # the golden run that uses MEGnet
```

Each of those skips, with a sentence, where the plugin is not installed;
with it installed they run. A test that needs MEGnet skips without it with a
reason that names MEGnet (`pytest.skip("MEGnet's libraries (megnet-neuro) are
not installed here")`, a `skipif` mark, `pytest.importorskip("MEGnet")`), in
the test, at the top of its module or in a fixture it asks for: that is how
the light check's `megnet` part finds it (`light_check.megnet_tests`, which
reads the tests' code), with every test file named for MEGnet; no list is kept
by hand (one missed a test of `tests/test_ecg_eog_reference.py` for weeks). The
part runs them with MEGnet visible, says how many ran, and reads what the
golden G2 run and the light MEGnet run (one ds_camcan subject, MEGnet always)
made ("How to test"). The coverage floors of
`quality/baseline.json` are measured as CI measures them, MEGnet absent (see
"Coverage floors and platforms").

## Mutation testing

mutmut (in the `dev` extra; not on Intel Macs, where its parser libcst has
no build) changes the code in small ways, one change, a "mutant", at a time
(a `<` made `<=`, a number plus one, a value made `None`, a text changed),
and runs the tests that reach the changed function. A mutant the tests fail
on is caught; one they pass either shows a missing test or cannot change any
result (an equivalent mutant). It is a developer tool: CI does not run it.

```bash
python scripts/mutation.py meg_qc/calculation/eeg_reference.py --tests tests/test_eeg_reference.py
python scripts/mutation.py MODULE [MODULE ...] --tests TEST [TEST ...] [--work /tmp/my_run] [--max-children 4]
```

The script copies `meg_qc/`, `tests/` and `pyproject.toml` into a new
temporary folder (or `--work`, a folder outside the repository), adds the
chosen modules and tests to the copy's `[tool.mutmut]` settings, runs
`mutmut run` there with one thread per numeric library, and prints and
writes `<work>/mutation.json`: per module the mutants made, caught, timed
out, survived and not reached by the chosen tests, the share caught, and
every survivor with its line and its change. Nothing is written into the
repository (a plain `mutmut run` would write `mutants/` here, which git
ignores). `python -m mutmut browse` in the work folder shows each mutant.

Why one thread: mutmut forks a process per mutant from one that has run the
tests, and the thread pools of Accelerate and OpenBLAS do not survive a
fork: on a Mac a forked mutant crashed in SciPy's SVD, and 190 of 1,100
mutants of `eeg_reference.py` were reported as crashes, most of them
survivors.

Why no joblib workers (`JOBLIB_MULTIPROCESSING=0`): mutmut runs the tests
once in its own process before it forks the mutants, and a test that
starts joblib's worker processes there (`n_jobs=2`) leaves them as that
process's children: when one exits, mutmut 3.10.0's wait for its mutants
collects it and stops with a KeyError. joblib then runs those cases one
after the other, with the same results.

What it costs: the three modules of the first measurement (below), 2,214
mutants with their own three test files, took about five minutes on a
ten-core Mac; one module about 40 seconds. That is too slow for every push
and the verdict needs a person (an equivalent mutant is no gap), so it is
not in CI. The release target is 85 to 90 % of the mutants caught in the
calculation modules.

The first measurement (Q0, 2026-12-10, macOS, Python 3.12, mutmut 3.10.0,
PyPREP not installed):

| Module | Mutants | Caught | Timed out | Survived (and suspicious) | Not reached | Caught of those reached |
|---|---:|---:|---:|---:|---:|---:|
| `calculation/eeg_reference.py` | 1,100 | 699 | 2 | 315 | 84 | 69.0 % |
| `calculation/robust_reference.py` | 769 | 596 | 4 | 169 | 0 | 78.0 % |
| `calculation/metrics/drift_meg_qc.py` | 345 | 262 | 0 | 83 | 0 | 75.9 % |

Of the 567 survivors, 111 cannot change any result and 456 are missing
tests: 152 of those change only the words or the keys of what is stored
(a note, a sentence, a key of a stored record), and 137 of
`robust_reference.py` are details of PREP's criteria that the PyPREP oracle
tests (skipped without PyPREP) are there to catch.

After step Q1 (2026-12-10, the same setup), with the tests Q1 added
(`test_eeg_reference_words.py`, `_methods.py`, `_cases.py`,
`test_robust_reference_parts.py`, `test_drift_values.py`):

| Module | Mutants | Caught | Timed out | Survived (and suspicious) | Not reached | Caught of those reached |
|---|---:|---:|---:|---:|---:|---:|
| `calculation/eeg_reference.py` | 1,100 | 1,004 | 2 | 94 | 0 | 91.5 % |
| `calculation/robust_reference.py` | 769 | 712 | 4 | 53 | 0 | 93.1 % |
| `calculation/metrics/drift_meg_qc.py` | 345 | 326 | 0 | 19 | 0 | 94.5 % |

Of the 166 survivors, 142 cannot change any result (MNE's `verbose`, its
defaults written out, a dtype the data have already, a boundary a measured
value never meets exactly, a cache key's scale) and 24 are missing tests,
16 of them details of PREP's criteria and loop that the PyPREP oracle tests
catch. The three runs took about four minutes together.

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
  `meg_qc/summaries.py` and its parts `meg_qc/summary_*.py` (one module per
  purpose: a recording's tables, its values, its summary files, the
  dataset's, whether they are up to date, what the reports read), which the
  calculation runs to store it and the reports call: one definition of every
  such computation.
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
