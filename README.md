<p align="center">
  <img src="https://raw.githubusercontent.com/ANCPLabOldenburg/MEEGqc/main/docs/media/app-icon-256.png" width="160" alt="MEEGqc app icon">
</p>

<h1 align="center">MEEGqc</h1>

<p align="center">
  <strong>Automated quality assessment and quality control for MEG and EEG data.</strong><br>
  Open-source, BIDS-aligned, schema-driven, ships interactive HTML reports and machine-readable BIDS derivatives.
</p>

<p align="center">
  <a href="https://pypi.org/project/meg-qc/"><img alt="PyPI" src="https://img.shields.io/pypi/v/meg-qc.svg?label=meg-qc&color=2da3e8"></a>
  <a href="https://pypi.org/project/meeg-qc/"><img alt="PyPI alias" src="https://img.shields.io/pypi/v/meeg-qc.svg?label=meeg-qc&color=66d9a8"></a>
  <a href="https://pypi.org/project/meg-qc/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/meg-qc.svg"></a>
  <a href="https://github.com/ANCPLabOldenburg/MEEGqc/blob/main/LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <a href="https://ancplaboldenburg.github.io/megqc_documentation/"><img alt="Documentation" src="https://img.shields.io/badge/docs-online-2da3e8.svg"></a>
  <a href="https://github.com/karellopez/MEEGqc/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/karellopez/MEEGqc/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://github.com/karellopez/MEEGqc/actions/workflows/quality.yml"><img alt="quality" src="https://github.com/karellopez/MEEGqc/actions/workflows/quality.yml/badge.svg"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
  <a href="https://github.com/codespell-project/codespell"><img alt="spelling: codespell, US English" src="https://img.shields.io/badge/spelling-codespell%20(US)-2da3e8.svg"></a>
  <a href="https://github.com/ANCPLabOldenburg/MEEGqc/blob/main/CONTRIBUTING.md"><img alt="Contributing" src="https://img.shields.io/badge/contributing-guide-66d9a8.svg"></a>
</p>

---

<p align="center">
  <img src="https://raw.githubusercontent.com/ANCPLabOldenburg/MEEGqc/main/docs/media/full_gui_dark.png" width="640" alt="The MEEGqc 1.2 window with a BIDS dataset added, dark theme">
</p>

## What MEEGqc is

MEEGqc turns raw MEG and EEG recordings into auditable quality information at three nested scopes: **subject-level** (one recording / one subject), **dataset-level** (across all subjects in one dataset), and **multi-dataset-level** (across acquisition sites or studies). It supports both detailed per-recording inspection and large-scale dataset screening.

It separates two layers that are usually conflated:

- **QA (quality assessment)** is the continuous, unthresholded measurement of the signal: per-channel and per-epoch distributions, power spectral density (PSD), ECG / EOG correlations, muscle-band noise, head motion (displacement, rotation and MRIQC-style framewise displacement from continuous head localization).
- **QC (quality control)** is the criterion-based decisions made on top of QA, in two sub-layers: (1) per-metric flags from thresholds on QA outputs, and (2) the **Global Quality Index (GQI)**, a single 0&ndash;100 composite score per recording with a transparent penalty breakdown across four families.

Both layers ship two output streams: **BIDS derivatives** (TSV + JSON sidecars) for programmatic reuse, and **interactive HTML reports** for human review.

---

### Documentation

The complete documentation, including a hands-on tutorial with two real downloadable BIDS datasets, a full report reference, the metric and GQI math, and inline videos of every interactive view, lives at:

**https://ancplaboldenburg.github.io/megqc_documentation/**

This README is the short version. For anything beyond install + launch, start there.

---

## Supported modalities and formats

Every format below was tested with MEEGqc 1.2.0 on real recordings organized as BIDS.

| Modality | Read by MEEGqc | Not read |
|---|---|---|
| MEG | MEGIN / Elekta / Neuromag (`.fif`), CTF (`.ds`), OPM recordings saved as `.fif` | KIT / Yokogawa / Ricoh (`.con`, `.sqd`), BTi / 4D, Artemis123 (`.bin`), FIL OPM (`.bin`), KRISS (`.kdf`, not tested) |
| EEG | EDF (`.edf`), BDF (`.bdf`), BrainVision (`.vhdr`), EEGLAB (`.set`, `.fdt`), FIF (`*_eeg.fif`) | Neuroscan (`.cnt`), EGI (`.mff`), GDF (`.gdf`), CTF EEG (`*_eeg.ds`) |

Why each is not read, and what to do with such recordings, is on the [formats page](https://ancplaboldenburg.github.io/megqc_documentation/intro.html#formats-not-read). In short: MEEGqc looks for MEG only in FIF and CTF, the systems its MEG handling was built for, and for EEG in the formats BIDS allows (plus FIF). Neuroscan `.cnt` files do not say whether their samples are 16 or 32 bits, so they cannot be read reliably; EGI `.mff` and BTi recordings are folders that MEEGqc's dataset scan does not pick up.

Inputs must be organized as a [BIDS](https://bids-specification.readthedocs.io/) dataset. MEEGqc reads `dataset_description.json` and the per-modality file hierarchy (`sub-XX/ses-YY/{meg,eeg}/`), writes derivatives under `derivatives/MEEGqc/`, and uses the BIDS schema to validate downstream output.

## Install

Two paths. Pick the one that fits.

### Option A. One-click installer (recommended for end users)

Download the installer bundle, unzip it and run the file for your system. It
installs MEEGqc for the current user in `~/MEEGqc/` (`%USERPROFILE%\MEEGqc` on
Windows), without administrator rights: a pinned copy of [uv](https://docs.astral.sh/uv/)
checked against its published SHA-256, Python 3.12 downloaded by it, and an
environment with `meg-qc` from PyPI. It adds `MEEGqc.app` to `~/Applications` on
macOS, a menu entry on Linux, and Desktop and Start-menu shortcuts on Windows.

[Download the installer bundle (zip, ~30 KB)](https://github.com/ANCPLabOldenburg/MEEGqc/raw/main/installers/installers.zip)

| System | Script inside the zip | How to run it |
|---|---|---|
| macOS 11 or newer, Apple Silicon or Intel | `MacOS/install_MEEGqc.command` | Double-click it |
| Linux, x86_64 or ARM64 | `Linux/install_MEEGqc.sh` | `bash install_MEEGqc.sh` |
| Windows 10 or 11 (x64), Windows 11 on ARM | `Windows/install_MEEGqc.bat` | Double-click it |

Running it again updates MEEGqc, or uninstalls it. MEEGqc's **Check updates**
button updates an installation through the installer's own uv, and moves it to
a newer Python when a release needs one, taking its plugins along. An
installation made by an earlier installer (1.x) is converted in place the first
time the new installer runs. Details, and options for testing and for
administrators: [installers/README.md](https://github.com/ANCPLabOldenburg/MEEGqc/blob/main/installers/README.md).

After install, launch with the native app (no terminal needed) or via the CLI commands described below.

### Option B. Manual install with pip (for users in their own Python env)

```bash
python3 -m venv ~/venvs/meegqc
source ~/venvs/meegqc/bin/activate
pip install meeg-qc       # rebrand-aligned distribution (wraps meg-qc)
# OR equivalently:
pip install meg-qc        # canonical PyPI name, same code, same release cadence
```

`meeg-qc` is a thin wrapper around `meg-qc`. Both ship from this repository in lockstep. Existing users keep `pip install meg-qc` and nothing changes.

To add MEGnet's libraries (PyTorch and Keras, about 1 GB) at the same time, see [Plugins](#plugins):

```bash
pip install "meg-qc[megnet]"
```

Supported Python: 3.11, 3.12, 3.13, 3.14.

## Launch the GUI

```bash
meegqc      # rebrand-aligned alias
megqc       # legacy name, same entry point
```

The window has three sections that fold or detach: **Inputs** (the BIDS datasets and the analysis profile), **Output folder** (results inside each dataset, or in a folder of your choice) and **Pipeline orchestration**, with the **QA/QC calculation** tab (how many recordings run at once, and a memory guard that keeps them within the RAM) and the **QA/QC plotting** tab (which reports to build). The analysis parameters that drive the metrics are in the **`settings.ini` editor** (*Global settings...*); the app's theme is in **GUI settings**. **Plugins** and **Check updates** are in the bottom row.

<p align="center">
  <img src="https://raw.githubusercontent.com/ANCPLabOldenburg/MEEGqc/main/docs/media/inputs_section_with_added_dataset_dark.png" width="780" alt="MEEGqc Inputs section after adding a BIDS dataset">
</p>

For the full step-by-step GUI walkthrough (with paired light / dark screenshots and a video of the analysis-settings dialog), see the [tutorial page](https://ancplaboldenburg.github.io/megqc_documentation/tutorial.html).

## Use the CLI

```bash
# 1. Export the default settings.ini into your config dir
get-meegqc-config --target_directory ./config

# 2. Run QA / QC calculation
run-meegqc --inputdata /path/to/bids_dataset --config ./config/settings.ini

# 3. Build interactive HTML reports
run-meegqc-plotting --inputdata /path/to/bids_dataset

# 4. (optional) Recompute the Global Quality Index summaries
globalqualityindex --inputdata /path/to/bids_dataset

# 5. (optional) Write the per-recording and dataset summaries of outputs of earlier
#    versions ahead of the reports (the dataset reports write those they lack)
meegqc-summarize /path/to/bids_dataset

# 6. (optional) Convert the outputs to the other file layout (see "Converting
#    outputs between layouts" below)
meegqc-convert-layout /path/to/bids_dataset/derivatives/MEEGqc --to bids

# Pipeline in one command (calculation + plotting)
run-meegqc --inputdata /path/to/bids_dataset --config ./config/settings.ini --run-all
```

Both naming families work, you can mix and match. Every `meeg*` command is an alias for the same Python function as its `meg*` counterpart, so existing scripts using `run-megqc` continue to work unchanged.

| Rebrand-aligned       | Legacy (kept indefinitely) | Function it dispatches to                                |
|-----------------------|----------------------------|----------------------------------------------------------|
| `meegqc`              | `megqc`                    | GUI entry point                                          |
| `run-meegqc`          | `run-megqc`                | QA / QC calculation pipeline                             |
| `run-meegqc-plotting` | `run-megqc-plotting`       | HTML report builder                                      |
| `get-meegqc-config`   | `get-megqc-config`         | Write the default `settings.ini` to a target directory   |
| `globalqualityindex`  | (no alias)                 | Recompute the GQI summaries on existing derivatives      |
| `meegqc-plugins`      | (no alias)                 | List, install and remove plugins                         |
| `meegqc-summarize`    | (no alias)                 | Write the summaries outputs of earlier versions lack     |
| `meegqc-convert-layout` | (no alias)               | Convert outputs between the MEEGqc and the BIDS layout   |

Note the two flag spellings: `run-megqc` uses `--n_jobs` (with underscore); `run-megqc-plotting` uses `--njobs` (no underscore). They are not interchangeable.

## Plugins

Plugins add optional features without enlarging MEEGqc's own install. Install
and remove them from the GUI (**Plugins**) or with `meegqc-plugins`:

```bash
meegqc-plugins list              # installed plugins and the ones MEEGqc can install
meegqc-plugins install megnet    # MEGnet: ECG/EOG references for MEG recordings
meegqc-plugins remove megnet
```

| Plugin | What it adds |
|---|---|
| `megnet` | MEGnet, a neural network that finds heartbeat and eye-movement components in MEG recordings (MEGIN and CTF; at least 105 s). The ECG and EOG metrics analyze them on their own every time, whatever the recorded or reconstructed reference gave (`independent`, the default), and, with `fallback`, in its place when it is missing or fails its checks. The report shows every component's class and how far MEGnet's heartbeats and blinks agree with the recorded ones. Its code ships with MEEGqc; installing it adds PyTorch and Keras (about 1 GB), as `pip install "meg-qc[megnet]"` does. |

A plugin's settings are a section of `settings.ini` (MEGnet's is `[MEGNET]`). To
write a plugin, see [`plugins/README.md`](https://github.com/ANCPLabOldenburg/MEEGqc/blob/main/plugins/README.md).

## Typical outputs

Default output tree inside the BIDS dataset's `derivatives/`:

```
derivatives/MEEGqc/
  calculation/        per-recording QA + QC derivatives (TSV + JSON), by subject and modality,
                      and one JSON per kind of table describing its columns
  config/             the settings.ini each run used
  reports/            interactive HTML reports: a subject's in sub-<label>/<modality>/, the
                      dataset's at the top, those across datasets in multi-dataset/
  summary_reports/    GQI tables and their settings, versioned via attempt files
  logs/               one log per run: everything printed, by time, level and recording,
                      and its timings (<log>_timings.tsv, <log>_stages.tsv)
  .progress/          which recordings are done, so a stopped run resumes
```

An external output keeps the same BIDS-style structure by default:

```bash
run-meegqc --inputdata /path/to/dataset \
  --derivatives_output /path/to/output
# /path/to/output/dataset/derivatives/MEEGqc/
```

Use the opt-in literal layout when the selected folder should contain
`MEEGqc` directly:

```bash
run-meegqc --inputdata /path/to/dataset \
  --derivatives_output /path/to/output \
  --output_layout literal
# /path/to/output/MEEGqc/
```

For multiple input datasets, literal layout adds one dataset-named folder to
keep their outputs separate: `/path/to/output/<dataset>/MEEGqc/`.
Input directory names must be unique, ignoring case. Ambiguous literal
destinations are rejected before any output is written; rename the input
directories or run them separately with different output folders.

The Python API uses the same option:

```python
from meg_qc.calculation.meg_qc_pipeline import make_derivative_meg_qc

make_derivative_meg_qc(
    default_config_file_path="/path/to/settings.ini",
    internal_config_file_path="/path/to/settings_internal.ini",
    ds_paths="/path/to/dataset",
    derivatives_base="/path/to/output",
    output_layout="literal",
)
```

The files inside the MEEGqc folder follow one of two file layouts. `meegqc`,
the default, is what every earlier version wrote and what tools such as CBRAIN
read. `bids` makes `calculation/` a BIDS derivative dataset with a README, a
`.bidsignore` and, beside MEEGqc's tables, the files BIDS defines (each
recording's `desc-meegqc_channels.tsv` and `desc-meegqc_events.tsv`, a plugin's
synthetic ECG and EOG as physio, a MEG recording's head motion in `motion/`).
Choose it with `output_format = bids` in `[GENERAL]` of the settings file, with
`--output_format bids`, or in the GUI with "File layout". The Global Quality
Index and the reports follow the layout an analysis was calculated in, and a
folder holding one layout is never written in the other:

```bash
run-meegqc --inputdata /path/to/dataset --output_format bids
```

### Converting outputs between layouts

`meegqc-convert-layout` converts a MEEGqc folder (with all its profiles) or one
profile's folder from one layout to the other, without computing anything:

```bash
# A converted copy beside the original: derivatives/MEEGqc-bids
meegqc-convert-layout /path/to/dataset/derivatives/MEEGqc --to bids

# A copy in another folder, /path/to/out/MEEGqc, which every command reads
# with --derivatives_output /path/to/out --output_layout literal
meegqc-convert-layout /path/to/dataset/derivatives/MEEGqc --to bids --output /path/to/out

# The folder itself replaced by its converted copy
meegqc-convert-layout /path/to/dataset/derivatives/MEEGqc --to meegqc --in-place

# What would be converted, made, copied and left out, and where; nothing written
meegqc-convert-layout /path/to/dataset/derivatives/MEEGqc --to bids --dry-run
```

The converted folder is written into a temporary folder beside the
destination first. Every file of the original is then read in its layout and
compared with its converted file read in the new one; only when they hold the
same values is the converted folder put in place (in place: the original is
moved aside, the converted folder moved in, the original removed). Any
difference or failure leaves the original as it was. The settings copies, the
profile manifest and the summaries name the new layout, so later runs, the
GQI and the reports add to the converted folder in its layout; the BIDS
layout's channels, events, physio and motion files are made from the tables;
the summaries a folder of an earlier version lacks are written; and each
`dataset_description.json` gets one more `GeneratedBy` entry for the
conversion. Files MEEGqc did not write are copied unchanged and listed. The
conversion's log is in the converted folder's `logs/`.

It also converts the outputs of earlier versions (0.6.4 to 1.2.0: a
`Meg_QC` folder, the older names and folders) to today's form of either
layout; this version builds reports from a `Meg_QC` folder only once it is
converted (`--to meegqc --in-place`). Files only an earlier version wrote,
which no command reads any more (0.6.4's per-metric reports and GQI figures),
are kept unchanged: at their place in the MEEGqc layout, in the analysis
folder's `retired/` in the BIDS layout.

The GQI is written per-modality:
`summary_reports/group_metrics/meg/desc-GlobalQualityIndexAttempt<n>_meg.tsv` and
`summary_reports/group_metrics/eeg/desc-GlobalQualityIndexAttempt<n>_eeg.tsv`.

The [reports](https://ancplaboldenburg.github.io/megqc_documentation/reports.html) (one per level, each holding QA and QC: the subject report with `--subject-report`, the dataset report with `--dataset-report` and the multi-dataset report with `--multi-dataset-report`, every one with `--all-reports`) are documented in full with screenshots and videos on the docs site.

## A note on the brand

The tool started as MEG-only and has grown first-class EEG support. The extra **E** in MEEGqc reflects that. A few legacy artifacts keep their old names so existing scripts and pipelines continue to work indefinitely:

- The Python import: `import meg_qc` (no `meeg_qc` package).
- The canonical PyPI distribution: `meg-qc` (the new `meeg-qc` is a thin meta-package that pulls in `meg-qc`).
- The legacy CLI commands (`megqc`, `run-megqc`, `run-megqc-plotting`, `get-megqc-config`) keep working alongside their `meeg*` siblings; both dispatch to the same Python function.

User-visible labels (GUI title, About dialog, log prefixes, version banner, installer apps and folders) all read MEEGqc.

For the complete rebrand changelog (what changed, what intentionally did not), see [`docs/REBRANDING.md`](https://github.com/ANCPLabOldenburg/MEEGqc/blob/main/docs/REBRANDING.md). For EEG-specific implementation detail (the two glob fallbacks, the reference / montage / lobe handling, what each metric does on EEG vs MEG), see [`docs/EEG_Support_in_MEGqc.md`](https://github.com/ANCPLabOldenburg/MEEGqc/blob/main/docs/EEG_Support_in_MEGqc.md).

## Source code

[https://github.com/ANCPLabOldenburg/MEEGqc](https://github.com/ANCPLabOldenburg/MEEGqc)

## Citing

If you use MEEGqc in published work, please cite the software. The easiest way is the **Cite this repository** button on the right sidebar of the [GitHub page](https://github.com/ANCPLabOldenburg/MEEGqc), which generates APA / BibTeX from [`CITATION.cff`](https://github.com/ANCPLabOldenburg/MEEGqc/blob/main/CITATION.cff).

For convenience, the BibTeX entry:

```bibtex
@software{meegqc_2026,
  author    = {Lopez Vilaret, Karel and Gapontseva, Evgeniia and Reer, Aaron and Bosch, Jorge and Karaca, Erdal},
  title     = {{MEEGqc}: automated quality assessment and quality control for {MEG} and {EEG} data},
  version   = {1.2.0},
  year      = {2026},
  publisher = {ANCP Lab, University of Oldenburg},
  url       = {https://github.com/ANCPLabOldenburg/MEEGqc},
  license   = {MIT},
}
```

## License

MIT. See [LICENSE](https://github.com/ANCPLabOldenburg/MEEGqc/blob/main/LICENSE).
