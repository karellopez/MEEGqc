# MEEGqc test suite

Three tiers of tests:

- **Unit** (`tests/test_*.py`): fast, no data. Run anywhere.
- **Headless GUI** (`tests/gui/`): construct the Qt GUI with the offscreen
  platform and check the profile-mode controls. Needs `PyQt6` (a normal
  dependency); no display required.
- **Real-data** (`tests/realdata/`, marked `realdata`): run the CLI and the
  Python API against a bundle of tiny, 10-second, real MEG and EEG recordings in
  their native formats (FIF, CTF `.ds`, EEGLAB `.set`, EDF, BrainVision). These
  are **skipped** unless `MEEGQC_TEST_DATA` points at an unpacked bundle.

## Running locally

During development, `python scripts/light_check.py --base <your base commit>`
runs every check a change needs in one command (`CONTRIBUTING.md`, "How to
test"); the commands below run parts of the suite on their own.

Easiest: the runner downloads the fixture bundle for you and keeps all output
under `tests/_local/` (git-ignored):

```bash
pip install -e .
pip install pytest
python tests/run_local.py                 # whole suite
python tests/run_local.py tests/gui -v    # any args forwarded to pytest
```

Or drive pytest yourself:

```bash
# GUI + get-config only (no data):
QT_QPA_PLATFORM=offscreen pytest tests/gui tests/test_get_config.py

# everything, against an unpacked bundle:
export MEEGQC_TEST_DATA=/path/to/meegqc_test_data
QT_QPA_PLATFORM=offscreen pytest tests/
```

## The real-data fixture bundle

The bundle is produced from full datasets by cropping every recording to 10
seconds **in its original format** and copying the BIDS sidecars, then packaged
as `meegqc_test_data.tar.gz` (~235 MB) and attached to a GitHub Release. CI
downloads and caches it by release tag (`FIXTURES_TAG` in
`.github/workflows/tests.yml`, default `test-data-v1`).

### Regenerating the bundle

`tests/fixtures/make_test_fixtures.py` crops each dataset. It needs a few
export libraries that are **not** MEEGqc runtime dependencies:

```bash
pip install mne pandas numpy edfio eeglabio pybv

python tests/fixtures/make_test_fixtures.py \
  --meg-root /path/to/meg_datasets \
  --eeg-root /path/to/eeg_datasets \
  --out      /tmp/meegqc_test_data \
  --seconds 10 --max-subs 2
```

Format handling: FIF is saved natively; EEGLAB/EDF/BrainVision are re-exported
via `eeglabio`/`edfio`/`pybv`; CTF `.ds` (which MNE cannot write) is cropped at
the binary level (the trial-major `.meg4` is rewritten to the first ~10 s of
samples and the `.res4` header is patched), so it stays native CTF. A
`MANIFEST.json` records every recording (dataset, subject, format, channels,
sampling rate) and drives the parametrized tests.

### Uploading the bundle to a GitHub Release

```bash
# On macOS, keep Apple metadata out of the archive: without these flags tar
# adds a hidden ._<name> file for every file, which become real files (459
# of them in v1) when the bundle is unpacked on Linux or Windows.
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs --exclude='.DS_Store' \
    -czf meegqc_test_data.tar.gz -C /tmp meegqc_test_data

# create (or reuse) the release and attach the asset (public repo -> CI can
# curl it without auth):
gh release create test-data-v1 meegqc_test_data.tar.gz \
  --repo <owner>/MEEGqc --title "Test data v1" \
  --notes "10 s cropped MEG/EEG fixtures for CI"
# or, to add to an existing release:
gh release upload test-data-v1 meegqc_test_data.tar.gz --repo <owner>/MEEGqc
```

CI pulls it from `https://github.com/<repo>/releases/download/<FIXTURES_TAG>/meegqc_test_data.tar.gz`.
To publish a new bundle, bump `FIXTURES_TAG` in the workflow and upload under
the new tag (the old cache key stops matching, so runners fetch the new one).

## Golden outputs: did a change alter what a run writes?

Two scripts compare whole runs, for changes that must not alter any output
(the M2.2 refactoring steps) or must alter only what they say:

```bash
# Run the five variants (G1 to G5: in the dataset, an external BIDS-style
# folder with a profile, the literal layout with two datasets, EEG, a split
# FIF and CTF; calculation, GQI and the reports) on a source tree or a commit.
export MEEGQC_TEST_DATA=/path/to/meegqc_test_data
python scripts/golden_runs.py --ref HEAD --tag ref            # about 21 minutes
python scripts/golden_runs.py --tree . --tag mine --only G1,G4

# Compare one variant with a reference: exit 0 when equal.
python scripts/compare_outputs.py --strict-order \
    /tmp/meegqc_golden_ref/out_ref/G1 /tmp/meegqc_golden_mine/out_mine/G1
```

`golden_runs.py` keeps everything of a run in one work folder (default
`/tmp/meegqc_golden_<tag>`): the dataset copies, the settings used, every
command's output and time (`logs/<tag>/`) and the outputs (`out_<tag>/<G>/`).
It runs MEEGqc with the Python it is run with, from the tree through
PYTHONPATH, and the runs record the tree's own version. `compare_outputs.py`
states its rules in its docstring: the same file set once run stamps are
masked, numbers equal within a relative 1e-9 (and counted when not
bit-identical), tables row by row, JSON by value, reports by their figure data;
`--strict-order` makes order part of the content. Since M1 1.14 two runs of the
same tree are equal under `--strict-order`, so anything else is a change.

`tests/realdata/test_golden_outputs.py` does both for each variant against a
reference folder: it needs `MEEGQC_TEST_DATA` and `MEEGQC_GOLDEN` (the folder
holding `G1` to `G5` of a reference run, never in the repository) and is
skipped without them. `tests/fixtures/golden_output_names.tsv` lists the name
of every file of the reference (made by `tests/fixtures/make_golden_names.py`),
so the layout tests check every name without the outputs.

## A third layout: does a caller depend on where a file lives?

`tests/fixtures/third_layout.py` is a layout for the tests only: every output
at another place than the MEEGqc layout puts it, under names a reader could
not parse by mistake. `tests/test_outputs_third_layout.py` writes every kind
through it and checks that the package and its callers find, order and read
them as in the MEEGqc layout (no data). `tests/realdata/test_third_layout.py`
runs the calculation, the Global Quality Index and the subject and dataset
reports of G1 and G4 in both layouts, pairs every file with its counterpart
(kind, recording, values) and compares the two with `compare_outputs.py
--strict-order`: any difference is a caller that still builds or parses a
path. A new caller that reads or writes outputs should keep both passing.
The third layout also places the files only the BIDS layout writes (READMEs,
`.bidsignore`) and the column descriptions both other layouts write, so their
writers are proven too (`tests/fixtures/layout_runs.py` runs a layout's whole
run).

## The BIDS layout: a whole run, and MEEGqc's own BIDS rules

`tests/fixtures/bids_rules.py` states the BIDS rules the BIDS layout must
follow, from the specification rather than from MEEGqc's code: names parse
into entities in BIDS order, `sub-<label>/[ses-<label>/]<datatype>/`
folders, only `sub-*` folders at the top, the description's keys, a JSON
describing the columns of every table by inheritance, a README, a
`.bidsignore` leaving out exactly the files no BIDS rule defines (each rule's
entities by datatype and suffix), the MEEGqc folder's own files, and what
the files a BIDS rule defines must hold (the channels, events, physio and
motion files: required columns first, allowed values, `n/a` for a missing
value, a header row or none, required JSON keys) (`python
tests/fixtures/bids_rules.py <calculation folder> [<MEEGqc folder>]`).
`tests/test_bids_layout.py` writes a whole run through the BIDS layout (no
data) and checks those rules; `tests/test_bids_files.py` writes one
recording's MEEGqc tables (`tests/fixtures/recording_tables.py`, the shapes
the calculation writes) and the BIDS-defined files made from them
(`meg_qc/bids_files.py`), and checks each against its rule, its values
against the tables, and that MNE-BIDS finds and reads them (the dev extra);
`tests/realdata/test_bids_layout.py` runs G1 and G4 in the MEEGqc and the
BIDS layout and checks that every MEEGqc-layout file has an equal BIDS
counterpart (`compare_outputs.py --strict-order`, the reports and the
column descriptions included), that the BIDS layout adds only descriptions,
READMEs, `.bidsignore` files and the files a BIDS rule defines, each of
those holding its tables' values (`tests/fixtures/bids_round_trip.py`), and
the rules. `tests/fixtures/golden_table_headers.tsv`
holds every column name of the golden outputs' tables (made by
`make_golden_headers.py`): a column `meg_qc/outputs/columns.py` does not
describe fails `test_every_column_of_the_golden_tables_is_described`.

## Choosing the layout, and never mixing two

`tests/test_output_format.py` checks the setting that chooses the layout
(`output_format` in `[GENERAL]` of settings.ini, `run-meegqc
--output_format` over it): its default, both values, a value refused with the
accepted ones, the command line and the dispatchers handing it to every
dataset's calculation, the settings copy and `profile_manifest.json` saying
the layout the run wrote; how a folder is judged by the files only one layout
writes (`meg_qc/outputs/formats.py`), every step after the calculation
reading an analysis in its own layout, and the refusal to write one layout
into a folder holding the other, in both directions, before anything is
written (synthetic datasets, a calculation of a recording that fails takes a
second). The GUI's "File layout" is in `tests/gui/test_gui.py`. The real-data
proofs choose their layout the same way: `tests/fixtures/layout_runs.py`
passes `--output_format` to the calculation, and the pairing of two runs
(`tests/fixtures/third_layout.py`) maps the layout a run's settings copy and
manifest name, and the hashes that follow from it, as it maps paths.

## Converting between the layouts

`tests/test_convert_layout.py` checks `meegqc-convert-layout`
(`meg_qc/outputs/convert*.py`) on analysis folders written by today's
writers in either layout (`tests/fixtures/convert_trees.py`: three
recordings' tables, their summaries, the BIDS-defined files, reports showing
the settings, a GQI attempt, logs, progress records, every clock fixed) and on
the forms released versions wrote (0.7.0, 0.9.0, 1.0.8, 1.1.1, the `Meg_QC`
folder): a conversion gives byte for byte what today's writers write in the
target layout but the descriptions' conversion entry and the conversion's
log; the round trip gives the source back; the summaries' hashes name the
converted settings copy (nothing stale); a real calculation converted in
place takes a `latest_saved` rerun and the GQI without a refusal; the copy,
`--output`, `--in-place` and `--dry-run` (nothing written); the refusals
(destination exists or inside, a profile beside an analysis of the other
layout); a failure while writing, a difference found by the check, a failure
during the swap (the original put back, or said where it is); folder renames
retried; files no kind matches copied and listed (and in the BIDS layout's
`.bidsignore`); a form no version writes any more; older copies; a folder of
both layouts; a folder already in the target layout; profiles and their
order; each form of the check finding a difference; the command's exit
codes and sentences. `tests/realdata/test_convert_layout.py` converts a
whole G1 run in each layout to the other and compares it with the other
layout's run (`compare_outputs.py --strict-order`), then runs the GQI and a
dataset QA report on the converted BIDS folder.

## Outputs of released versions

`scripts/released_outputs.py` runs released versions of MEEGqc (0.6.4,
0.7.9, 1.0.7, 1.1.0 and 1.1.2 from PyPI, 1.2.0 from its commit through
`git archive`) on copies of the bundle's G1 and G4 datasets, each in an
environment of its own built by uv with `--exclude-newer` a day after the
release (uv's Pythons and cache inside the work folder, `--no-bin`), with the
release's own default settings, two jobs, its calculation, GQI and every
report: in the dataset without profiles for every release, with a profile
and into the external BIDS-style folder for 0.7.9, the literal placement
with a profile for 1.2.0, G4 from 1.0.7 on. One manifest per output folder
(release, Python, the commands with their exit codes and durations, the
folder, its files; a release that cannot be installed or run within 30
minutes is recorded as skipped, with the reason;
`tests/test_released_outputs_tool.py` checks its table and commands without
running a release). About 25 minutes, most of it the releases' own reports:

```bash
MEEGQC_TEST_DATA=/path/to/meegqc_test_data \
  python scripts/released_outputs.py --work /tmp/meegqc_released [--only 1.1.2,1.2.0]
```

`tests/realdata/test_released_outputs.py` reads them (`MEEGQC_RELEASED_OUTPUTS`,
the work folder; skipped without it, and a run its manifest says was skipped
is skipped with its reason): `detect` names the form each release wrote; a
copy converted to each layout by the installed `meegqc-convert-layout` is
today's form, every table cell, JSON value and setting of the released folder
in it (files paired by their names and read with pandas and json alone,
`tests/fixtures/released_checks.py`); today's GQI and every report read each
converted folder where it is and show the recordings, metrics and channels
the release computed; one folder of each release converted in place (every
placement, MEG and EEG, both layouts). About
20 minutes (three conversions at a time):

```bash
MEEGQC_RELEASED_OUTPUTS=/tmp/meegqc_released MEEGQC_TEST_DATA=/path/to/meegqc_test_data \
  QT_QPA_PLATFORM=offscreen python -m pytest tests/realdata/test_released_outputs.py -q
```

The fast suite has what those folders showed the synthetic trees had missed
(`tests/fixtures/convert_trees.py`, `tests/test_convert_layout.py`): 0.7.x's
dataset reports without a modality in their names (MEG), 0.6.4's per-metric
reports (one per metric of a recording, none an older copy of another), the
one-byte stimulus file of a recording without a stimulus channel (left out),
the `run-1` names 1.0.7 and 1.1.0 gave a raw `run-01`, the copy of the raw
dataset's description every version up to 1.2.0 left (MEEGqc's own written in
its place), each kind no version writes any more (kept, in `retired/` in the
BIDS layout), and the refusal of a `Meg_QC` folder naming its conversion.

## The summaries: do they hold what the reports compute?

`tests/fixtures/summary_equality.py` reads an analysis folder's summaries
(`meg_qc.summaries` and its parts `meg_qc/summary_*.py`: the per-recording
and dataset tables the calculation stores) and computes the same
quantities through the reports' own code (the dataset report's
accumulation of each recording and of the dataset, its
heatmap variants and recording rows, the subject report's PSD topography value,
the GQI's measures); what no report computes is checked against the metric
table directly. Every number must be bit-identical. `tests/test_summaries.py`
uses it on synthetic outputs, the real-data calculation tests on the bundle's;
`python tests/fixtures/summary_equality.py <folder>` runs it on any MEEGqc folder.

## What is covered

CLI: `get-meegqc-config`; `run-meegqc` on **every** dataset/format (BIDS-valid
derivative names asserted); the four analysis modes; the `skip` / `rerun`
semantics; `run-meegqc-plotting` (subject / dataset QA + QC, multi-dataset QA +
QC); `globalqualityindex`. Python API: the `run_*_dispatch` functions. GUI:
construction and the profile / non-profile control blocking.

## CI matrix

`.github/workflows/tests.yml` runs the whole suite on every push and pull
request across Python 3.11 - 3.14 and six runners: Linux x64/ARM, macOS
Intel/Apple-Silicon, Windows x64, and Windows-ARM (preview, non-blocking via
`continue-on-error`).
