# Changelog

What changed in MEEGqc, newest first. Each entry says what a user notices and, for a fix,
what was wrong before. Releases before 1.2.0 are described on the documentation's
Updates page.

## Unreleased

### Fixed

- The dataset report's topographies and channel-by-epoch maps now show each channel's own
  value. Recordings were averaged row by row, and every recording lists its channels in its
  own order, so a channel showed the mean of other channels' values (and a different one from
  run to run). Values are now averaged by channel name; a channel missing from some
  recordings shows the mean of the recordings that have it, and the figure says so.
- Two runs on the same data now write the same outputs. The rows of the per-channel tables,
  the order of the metrics in the metric logs and subject reports, the order of the subjects,
  the mixing of the traces and the spread of the dots in the subject reports, and the colors of
  channels from systems other than MEGIN and CTF changed from run to run.
- The EventSummary stores the recording's `events.tsv` relative to the dataset
  (`sub-01/meg/sub-01_task-x_events.tsv`), and `profile_manifest.json` stores the settings
  copy the run saved (`config/desc-UsedSettings..._settings.ini`) with the given file's name
  in the new `config_file_name`. Both held an absolute path of the computer that ran
  MEEGqc. Outputs written by earlier versions still open.
- The Global Quality Index tables list the recordings in sorted order, not in the order the
  file system happened to return them.
- Subject reports name the files they were drawn from relative to MEEGqc's output folder
  (`calculation/meg/sub-01/...`), not by an absolute path of the computer that made them.
- Reports can again be written to a folder apart from the calculation, from the command line
  and from the GUI: with the calculation in the dataset and `--derivatives_output` (or the
  GUI's output folder) set to another folder, the subject, dataset QA and dataset QC reports
  read the dataset's results and go into that folder. The reports stopped with "it has no
  calculated results", and wrote a `dataset_description.json` into the folder while refusing;
  a dataset that cannot be reported now leaves the folder as it found it.
- The dataset QA, dataset QC and multi-dataset reports name their sources relative to the
  dataset's MEEGqc folder (`calculation/meg/sub-01/...`,
  `summary_reports/group_metrics/meg/...`), and the datasets of a multi-dataset report by
  their folder names, not by absolute paths of the computer that made them.
- The dataset QA report gives the same result with any number of jobs. With several jobs it
  added the recordings in another order (`sub-10` before or after `sub-1`), so its values
  could differ in their last digits and the recording shown as representative could change.
- The Global Quality Index tells MEG from EEG by the recording, not by the folder it is in: on
  macOS and Linux, the recordings of a MEG dataset kept in a folder named `eeg` went into the
  EEG table.
- The Settings editor no longer rounds small numbers. Values such as `ptp_top_limit = 1e-12`
  or `muscle_end = 0.0001` were shown in a box with three decimals, and pressing OK without
  editing anything saved them as 0. They are now edited exactly as written.
- On Windows, MEEGqc no longer closes the console it prints to. The calculation and the GUI's
  worker replaced the console streams with new ones, which closed the original when they were
  dropped (the test suite stopped at 123 of 631 tests). The console is now switched to UTF-8
  in place.
- The ECG and EOG texts no longer say a reference was reconstructed when it was not.
- Recordings that store ECG or EOG on channels typed EEG (for example MOUS) now get their
  ECG and EOG found and named by their channel label.
- No empty figure is drawn for a channel type a recording does not have.
- In profile mode, the `derivatives/MEEGqc/` folder gets MEEGqc's own
  `dataset_description.json` instead of a copy of the raw dataset's.
- The `existing_config_policy` options never found a saved settings file: they looked for a
  name MEEGqc has never written, so `latest_saved` always ran with the settings given and
  `stop` never stopped. `latest_saved` now runs with the newest settings copy the analysis
  holds (the one whose name carries the latest date and time) and `stop` stops when there is
  one.

### Changed

- The EOG channel is chosen by the shape of the blinks it carries, not by its position or its
  energy. On 15 benchmark recordings the right channel was chosen 15 times (the first channel:
  5, MNE's energy rule: 13), and recordings without blinks no longer report dozens of false
  blinks per minute. The EOG table gains `blink_polarity`, `blink_amplitude_uV`,
  `blink_times_noise`, `carries_blinks` and `channel_choice`.
- MEGnet has three modes: `off`, `fallback` (the default: only when a recording's own ECG or
  EOG is missing or fails) and `always`. The ECG reference is taken from the recording, then
  from a plugin, then from MNE's reconstruction, and every ECG and EOG result records where its
  reference came from (`reference_source`, also in the GQI tables).
- Recordings are read lazily and a whole recording is no longer copied before processing,
  which lowers memory use.
- The calculation no longer reads its own earlier results when it reads a dataset, and its
  worker processes no longer read the dataset at all, so a run starts faster on a dataset that
  holds many results.
- Subject reports start at once on datasets with many recordings. Before drawing anything they
  searched all the outputs by name thirty times, and each search took longer the more
  recordings there were: the first report started 5 min 46 s after the command on 200
  recordings and about 4 hours after it on 720 (one search took 8 min 19 s there); now after
  1.5 s and 2.3 s.
- The calculation lists a dataset's recordings once for all its subjects instead of searching
  the whole dataset again for each one: on 720 recordings the first recording was computed
  2 min 44 s after the command, now after 1.6 s.
- MEEGqc writes its own `dataset_description.json`, with one `GeneratedBy` entry per version
  that wrote to the folder.
- The GUI uses bundled typefaces on every system: Inter for the interface and JetBrains Mono
  for logs and terminals.
- The active-tasks text in the GUI shortens itself instead of widening the window.
- US spelling throughout texts, figure titles and controls. The "Color map" control was
  renamed with it, so its saved plot setting resets once. Settings keys and output column
  names keep their names.

### Added

- Timings: every calculation and subject-report log ends with a table of how long each stage,
  recording and subject took, also written as `logs/<log>_timings.tsv`. Durations read
  `0 d 00 h 06 min 13 s`.
- Code-quality checks for contributors: ruff, codespell, a quality workflow, pre-commit hooks
  and `CONTRIBUTING.md`.
- For contributors: `scripts/golden_runs.py` runs five whole analyses (calculation, Global
  Quality Index and reports, in each place an output can go) on a source tree or a commit, and
  `scripts/compare_outputs.py` compares their outputs with a reference run, so a change that
  must not alter any output can be checked (`tests/README.md`).
