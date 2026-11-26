"""The summaries the calculation stores (roadmap 2.3a, meg_qc.summaries): what
they hold equals what the reports compute, the muscle profile lines recordings
up by time, the dataset summaries are rebuilt when stale, ``meegqc-summarize``
reads every released form and adds only its files, and a recording without a
stimulus channel writes no stimulus file. No test data: synthetic metric
tables, written as the calculation writes them."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meg_qc import summaries as S
from meg_qc.calculation.objects import QC_derivative
from meg_qc.outputs import Analysis, analyses_in, kind_for_desc, recording_from_raw, scan, select, write
from meg_qc.outputs import kinds as K

REPO = Path(__file__).resolve().parents[1]
SETTINGS = REPO / "meg_qc" / "settings" / "settings.ini"


def _load(name: str, path: Path):
    import sys
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


equality = _load("summary_equality", REPO / "tests" / "fixtures" / "summary_equality.py")

MAG = ["MEG0111", "MEG0121", "MEG0131", "MEG0141"]
GRAD = ["MEG0112", "MEG0113", "MEG0122", "MEG0123", "MEG0132"]
EEG = ["Fz", "Cz", "Pz", "Oz"]
POSITION = {name: (0.01 * i, 0.02 * (i % 3), 0.05 + 0.001 * i) for i, name in enumerate(MAG + GRAD + EEG)}


# --------------------------------------------------------------------------- #
# A recording's metric tables, as the calculation writes them
# --------------------------------------------------------------------------- #
def _channels(names, ch_type):
    return [{"Name": n, "Type": ch_type, "Lobe": "Left Frontal" if i % 2 else "Right Occipital",
             "Lobe Color": "#1f77b4", "System": "TRIUX", "Sensor_location_0": POSITION[n][0],
             "Sensor_location_1": POSITION[n][1], "Sensor_location_2": POSITION[n][2]}
            for i, n in enumerate(names)]


def _flags(names, values, multiplier, flat):
    """A NoisyEpochsOn.../FlatEpochsOn... table: True/False per channel and
    epoch, then the metric's three rows."""
    ratio = values / values.mean(axis=1, keepdims=True)
    flagged = ratio < multiplier if flat else ratio > multiplier
    word = "flat" if flat else "noisy"
    table = pd.DataFrame(flagged, index=names, columns=[str(e) for e in range(values.shape[1])]).astype(object)
    table["mean"] = 1.0
    n = len(names)
    table.loc[f"number {word} channels"] = list(flagged.sum(axis=0)) + [np.nan]
    table.loc[f"% {word} channels"] = [round(c / n * 100, 1) for c in flagged.sum(axis=0)] + [np.nan]
    table.loc[f"{word} < 70.0 perc"] = list(flagged.sum(axis=0) > n * 0.7) + [np.nan]
    return table


def contents(modality="meg", *, seed=0, muscle_rate=1000.0, seconds=8, n_epochs=4, order=None,
             burst=None, head=False, source="recorded"):
    """``{desc: content}`` of one recording's results: the tables, JSON files
    and their contents the calculation would write."""
    rng = np.random.default_rng(seed)
    types = {"meg": [("mag", order or MAG), ("grad", GRAD)], "eeg": [("eeg", EEG)]}[modality]
    std_rows, ptp_rows, psd_rows, ecg_rows, eog_rows = [], [], [], [], []
    out = {}
    freqs = np.arange(1.0, 101.0)
    scale = {"mag": 1e-12, "grad": 1e-11, "eeg": 1e-5}
    simple = {"STD": {"STD_all_time_series": {}, "STD_epoch": {}}, "PTP_MANUAL": {"ptp_manual_all": {}},
              "PSD": {"PSD_global": {}}, "ECG": {"all_channels_ranked_by_ECG_contamination_level": {}},
              "EOG": {"all_channels_ranked_by_EOG_contamination_level": {}}}
    for ch_type, names in types:
        meta = _channels(names, ch_type)
        stds = rng.lognormal(0.0, 0.4, (len(names), n_epochs)) * scale[ch_type]
        stds[0, 1] = np.nan  # a missing epoch value
        ptps = stds * rng.uniform(3.0, 6.0, stds.shape)
        for row, s, p in zip(meta, stds, ptps):
            std_rows.append({**row, "STD all": np.nanmean(s), **{f"STD epoch_{e}": v for e, v in enumerate(s)}})
            ptp_rows.append({**row, "PtP all": np.nanmean(p), **{f"PtP epoch_{e}": v for e, v in enumerate(p)}})
        psd = rng.lognormal(0.0, 0.5, (len(names), freqs.size)) * scale[ch_type] ** 2
        psd[:, 49] *= rng.uniform(5, 20, len(names))  # mains at 50 Hz
        for row, values in zip(meta, psd):
            psd_rows.append({**row, **{f"PSD_Hz_{f}": v for f, v in zip(freqs, values)}})
        for rows, column in ((ecg_rows, "ecg_corr_coeff"), (eog_rows, "eog_corr_coeff")):
            for row in meta:
                rows.append({**row, column: rng.uniform(-1, 1)})
        label = ch_type.capitalize()
        for metric, values in (("STD", stds), ("PtP", ptps)):
            filled = np.where(np.isnan(values), np.nanmean(values), values)
            out[f"NoisyEpochsOn{metric}Base{label}"] = _flags(names, filled, 1.2, flat=False)
            out[f"FlatEpochsOn{metric}Base{label}"] = _flags(names, filled, 0.8, flat=True)
        simple["STD"]["STD_all_time_series"][ch_type] = {"percent_of_noisy_ch": float(rng.uniform(0, 20)),
                                                         "percent_of_flat_ch": float(rng.uniform(0, 5))}
        simple["PTP_MANUAL"]["ptp_manual_all"][ch_type] = {"percent_of_noisy_ch": float(rng.uniform(0, 20)),
                                                           "percent_of_flat_ch": 0.0}
        simple["PSD"]["PSD_global"][ch_type] = {"details": {"50.0": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": float(rng.uniform(1, 30))}}}
        for metric in ("ECG", "EOG"):
            simple[metric][f"all_channels_ranked_by_{metric}_contamination_level"][ch_type] = {
                "details": {n: [float(rng.uniform(-1, 1)), 0.0] for n in names}}
    out["STDs"] = pd.DataFrame(std_rows)
    out["PtPsManual"] = pd.DataFrame(ptp_rows)
    out["PSDs"] = pd.DataFrame(psd_rows)
    out["ECGs"] = pd.DataFrame(ecg_rows)
    out["EOGs"] = pd.DataFrame(eog_rows)
    n = int(seconds * muscle_rate)
    times = np.arange(n) / muscle_rate
    scores = rng.standard_normal(n)
    scores[rng.integers(0, n, 5)] = np.nan
    if burst is not None:
        scores[(times >= burst) & (times < burst + 0.2)] = 12.0
    muscle = pd.DataFrame({"data_times": times, "scores_muscle": scores,
                           "high_scores_muscle_times": [np.nan] * n, "high_scores_muscle": [np.nan] * n,
                           "ch_type": [types[0][0]] + [np.nan] * (n - 1)})
    out["Muscle"] = muscle
    simple["MUSCLE"] = {"total_number_of_events": n, "zscore_thresholds": {"number_muscle_events": 2}}
    out["SimpleMetrics"] = simple
    out["EventSummary"] = {"epoch_onset_times_s": [2.0 * e for e in range(n_epochs)], "sfreq": 1000.0}
    for metric, events in (("ECG", 12.0), ("EOG", 4.0)):
        out[f"{metric}channel"] = pd.DataFrame({
            f"{metric}061": [0.1, 0.2, 0.3], "signal_source": [source, None, None],
            "signal_source_label": ["" if source == "recorded" else "MEGnet", None, None],
            "n_events": [events, None, None], "events_rate_per_min": [events * 7.5, None, None],
            "channel_label": [f"{metric}061", None, None]})
    if head:
        out["HeadMotion"] = pd.DataFrame({"displacement": [0.0, 1.0, 2.5], "fd": [0.0, 1.5, 0.2],
                                          "rotation": [0.0, 0.3, 0.1], "origin_x": [1.0, 1.1, 1.2],
                                          "origin_y": [0.0, 0.0, 0.1], "origin_z": [-50.0, -50.5, -51.0],
                                          "fd_threshold_mm": [1.0, None, None]})
    return out


def write_recording(analysis: Analysis, raw_name: str, files: dict) -> None:
    """Write ``files`` (:func:`contents`) as the calculation does."""
    rec = recording_from_raw(raw_name)
    for desc, content in files.items():
        kind, params = kind_for_desc(desc)
        write(analysis, kind, content, recording=rec, **params)


def _analysis(root: Path) -> Analysis:
    return Analysis(root=root, source=root, dataset=root.parent)


RECORDINGS = {
    # Two of one task listing their channels in other orders (B has a channel
    # A lacks), their muscle scores at two rates; another task; EEG.
    "sub-01_ses-1_task-rest_run-1_meg.fif": dict(seed=1, muscle_rate=1000.0, order=MAG[:3], head=True),
    "sub-02_ses-1_task-rest_run-1_meg.fif": dict(seed=2, muscle_rate=500.0, order=MAG[::-1], n_epochs=5),
    "sub-03_task-other_meg.fif": dict(seed=3, muscle_rate=1200.0, source="megnet"),
    "sub-04_ses-x_task-rest_eeg.set": dict(modality="eeg", seed=4, muscle_rate=250.0),
}


@pytest.fixture
def calculated(tmp_path):
    analysis = _analysis(tmp_path / "ds" / "derivatives" / "MEEGqc")
    for raw, options in RECORDINGS.items():
        write_recording(analysis, raw, contents(**options))
    return analysis


def _files(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------- #
# What they hold
# --------------------------------------------------------------------------- #
def test_the_summaries_hold_exactly_what_the_reports_compute(calculated):
    done = S.summarize(calculated)
    assert len(done.recordings) == 4 and not done.failed
    assert [m for m, _ in done.datasets] == ["meg", "eeg"]
    tally = equality.compare(calculated)
    assert tally.differences == []
    # Every summary was compared, value by value.
    compared = {key.split(".")[0] for key in tally.compared}
    assert compared == {"channel_summary", "epoch_summary", "muscle_profile", "recording_summary",
                        "dataset_recordings", "dataset_channels", "dataset_matrix", "dataset_muscle_profile",
                        "dataset_summary_index"}
    for column in ("std_median", "ptp_q95", "mains_ratio", "mains_peak_ratio", "ecg_abs_r",
                   "std_noisy_epochs_percent", "ptp_flat_epochs_percent", "x", "z"):
        assert tally.compared[f"channel_summary.{column}"] > 0, column
    for column in ("std_q05", "std_top5", "ptp_mean", "std_noisy_channels_percent"):
        assert tally.compared[f"epoch_summary.{column}"] > 0, column
    for column in ("median", "mean", "q95"):
        assert tally.compared[f"dataset_matrix.{column}"] > 0, column
    assert tally.compared["recording_summary.gqi_measures"] == 4 * 7


def test_a_summary_holds_what_the_report_shows_even_where_a_channel_is_missing(calculated):
    """B lists its channels in another order and has one A lacks: the dataset
    topography averages each channel by name, and the summary says how many
    recordings each mean holds."""
    S.summarize(calculated)
    inventory = scan(calculated)
    (found,) = select(inventory, "dataset_channels", modality="meg")
    table = S.numbers(pd.read_csv(found.path, sep="\t", dtype=str, keep_default_na=False),
                      ["std_median_recordings", "std_median_mean"])
    rest = table[(table["task"] == "rest") & (table["type"] == "mag")].set_index("name")
    assert rest.loc["MEG0141", "std_median_recordings"] == 1
    assert rest.loc["MEG0111", "std_median_recordings"] == 2
    assert list(rest.index) == ["MEG0111", "MEG0121", "MEG0131", "MEG0141"]


def test_a_summary_read_back_holds_the_exact_numbers_written(tmp_path):
    """pandas' default float parser is off in the last place for about a
    third of the numbers; :func:`numbers` reads what was written."""
    values = np.random.default_rng(0).standard_normal(5000) * 1e-13
    text = pd.DataFrame({"v": values}).to_csv(sep="\t", index=False)
    as_text = pd.read_csv(io.StringIO(text), sep="\t", dtype=str)
    assert not np.array_equal(pd.to_numeric(as_text["v"]).to_numpy(), values)
    assert np.array_equal(S.numbers(as_text, ["v"])["v"].to_numpy(), values)
    assert np.isnan(S.numbers(pd.DataFrame({"v": ["n/a", ""]}), ["v"])["v"]).all()


def test_every_column_and_key_is_described(calculated):
    S.summarize(calculated)
    inventory = scan(calculated)
    for kind in ("channel_summary", "epoch_summary", "muscle_profile", "dataset_recordings",
                 "dataset_channels", "dataset_muscle_profile", "dataset_matrix"):
        found = select(inventory, kind)
        assert found, kind
        for f in found:
            columns = pd.read_csv(f.path, sep="\t", nrows=0).columns
            described = S.COLUMNS[kind]
            for column in columns:
                assert column in described or (kind == "dataset_matrix" and column.startswith("epoch_")), \
                    (kind, column)
            assert list(columns) == list(described) or kind == "dataset_matrix", kind
    for f in select(inventory, "recording_summary"):
        assert list(json.loads(f.path.read_text())) == list(S.SUMMARY_KEYS)


def test_the_json_summaries_are_valid_json_and_the_tables_say_n_a(calculated):
    S.summarize(calculated)
    inventory = scan(calculated)
    for f in select(inventory, "recording_summary") + select(inventory, "dataset_summary_index"):
        json.loads(f.path.read_text(), parse_constant=lambda c: pytest.fail(f"{f.relpath}: {c}"))
    tables = [f for f in inventory.found if f.kind in K.RECORDING_SUMMARIES + K.DATASET_SUMMARIES
              and f.path.suffix == ".tsv"]
    # Three tables per recording; three per modality and two matrices per task (MEG two tasks, EEG one).
    assert len(tables) == 4 * 3 + 2 * 3 + 3 * 2
    for f in tables:
        text = f.path.read_text(encoding="utf-8")
        assert "\t\t" not in text and "\t\n" not in text and "nan" not in text.lower(), f.relpath
    (recordings,) = select(inventory, "dataset_recordings", modality="meg")
    assert "\tn/a\t" in recordings.path.read_text()  # head motion of the recordings without


def test_a_recording_s_summary_records_what_computed_it(calculated, tmp_path):
    """The version and the SHA-256 of the settings snapshot that lists the
    recording: the snapshot as written (here completed with a plugin's
    section the settings file lacks), which a run knows before writing it."""
    from meg_qc.calculation.meg_qc_pipeline import _write_settings_snapshot, _write_profile_manifest
    from meg_qc.outputs.files import settings_snapshot

    given = tmp_path / "given.ini"
    given.write_text("[DEFAULT]\nch_types = mag, grad\n", encoding="utf-8")
    stamp = _write_settings_snapshot(calculated, str(given), ["sub-01_ses-1_task-rest_run-1_meg.fif"])
    _write_profile_manifest(calculated, analysis_mode="non-profile", config_file_path=str(given),
                            existing_config_policy="provided", processed_subjects_policy="skip",
                            settings_stamp=stamp)
    (snapshot,) = select(scan(calculated), "used_settings")
    written = snapshot.path.read_bytes()
    assert S.settings_sha256(settings_snapshot(given)) == hashlib.sha256(written).hexdigest()
    S.summarize(calculated)
    inventory = scan(calculated)
    summary = {f.recording.stem: json.loads(f.path.read_text()) for f in select(inventory, "recording_summary")}
    import meg_qc
    first = summary["sub-01_ses-1_task-rest_run-1"]
    assert first["settings_sha256"] == hashlib.sha256(written).hexdigest()
    assert first["meegqc_version"] == meg_qc.__version__ == first["summarized_by"]
    # A recording no snapshot lists: its settings are not known.
    assert summary["sub-02_ses-1_task-rest_run-1"]["settings_sha256"] is None


# --------------------------------------------------------------------------- #
# The muscle profile
# --------------------------------------------------------------------------- #
def test_the_muscle_profile_lines_recordings_up_by_time_not_by_sample(tmp_path):
    """A burst at 5 s in a recording at 1000 Hz and one at 250 Hz. By sample
    index (the dataset report's profile until 2.3) the bursts fall at
    samples 5000 and 1250, so on its axis they are 3750 samples apart; by
    second they are in the same second."""
    analysis = _analysis(tmp_path / "MEEGqc")
    for raw, rate in (("sub-01_task-a_meg.fif", 1000.0), ("sub-02_task-a_meg.fif", 250.0)):
        write_recording(analysis, raw, contents(seed=7, muscle_rate=rate, seconds=9, burst=5.0))
    records = S.run_records(scan(analysis))
    by_sample = [S.read_recording_tables(r).muscle_data["mag"] for r in records.values()]
    old = S.muscle_quantiles(by_sample)
    high = np.flatnonzero(old["q95"] > 10)
    assert high.min() < 1300 and high.max() > 4900, "the old axis holds the burst twice, apart"
    S.summarize(analysis)
    (found,) = select(scan(analysis), "dataset_muscle_profile", modality="meg")
    table = S.numbers(pd.read_csv(found.path, sep="\t", dtype=str, keep_default_na=False),
                      ["second", "q05", "q50", "recordings"])
    every = table[table["scope"] == "dataset"]
    assert every.loc[every["q05"] > 10, "second"].tolist() == [5]
    assert (every["recordings"] == 2).all() and every["second"].tolist() == list(range(9))


def test_the_muscle_profile_is_the_highest_z_score_of_each_second():
    times = np.arange(0, 3.0, 0.25)
    scores = np.array([1, 5, 2, np.nan, -1, -2, np.nan, -3, np.nan, np.nan, np.nan, np.nan], dtype=float)
    seconds = S.muscle_per_second(pd.DataFrame({"data_times": times.astype(str), "scores_muscle": scores.astype(str),
                                                "ch_type": ["grad"] + [""] * 11}), None)
    assert seconds.ch_type == "grad" and seconds.first == 0
    assert np.array_equal(seconds.maxima, [5.0, -1.0, np.nan], equal_nan=True)
    assert seconds.duration == 3.0


# --------------------------------------------------------------------------- #
# Stale dataset summaries
# --------------------------------------------------------------------------- #
def test_the_dataset_summaries_are_rebuilt_when_stale(calculated):
    S.summarize(calculated)
    assert S.dataset_stale(scan(calculated), "meg") is None
    assert S.summarize(calculated).files == ()
    # A recording added.
    write_recording(calculated, "sub-05_task-rest_meg.fif", contents(seed=5))
    assert "sub-05_task-rest" in S.dataset_stale(scan(calculated), "meg")
    assert S.summarize(calculated).recordings == ("sub-05_task-rest",)
    assert S.dataset_stale(scan(calculated), "meg") is None
    assert S.dataset_stale(scan(calculated), "eeg") is None
    # A recording computed again (here by a version that writes no
    # summaries): its SimpleMetrics changed, so its summaries and the dataset's.
    rec = recording_from_raw("sub-01_ses-1_task-rest_run-1_meg.fif")
    changed = contents(**RECORDINGS["sub-01_ses-1_task-rest_run-1_meg.fif"])
    changed["SimpleMetrics"]["MUSCLE"]["zscore_thresholds"]["number_muscle_events"] = 9
    write(calculated, "simple_metrics", changed["SimpleMetrics"], recording=rec)
    assert "sub-01_ses-1_task-rest_run-1" in S.dataset_stale(scan(calculated), "meg")
    done = S.summarize(calculated)
    assert done.recordings == ("sub-01_ses-1_task-rest_run-1",) and done.datasets[0][0] == "meg"
    (summary,) = select(scan(calculated), "recording_summary", recording=rec)
    assert json.loads(summary.path.read_text())["gqi_measures"]["muscle_pct"] == 100.0 * 9 / 8000
    # A recording removed.
    shutil.rmtree(calculated.root / "calculation" / "meg" / "sub-05")
    assert "no longer there" in S.dataset_stale(scan(calculated), "meg")
    S.summarize(calculated)
    # A dataset summary file deleted.
    (channels,) = select(scan(calculated), "dataset_channels", modality="meg")
    channels.path.unlink()
    assert "dataset_channels" in S.dataset_stale(scan(calculated), "meg")
    S.summarize(calculated)
    # Built by another version.
    (index,) = select(scan(calculated), "dataset_summary_index", modality="meg")
    content = json.loads(index.path.read_text())
    content["meegqc_version"] = "0.0.1"
    index.path.write_text(json.dumps(content))
    assert "0.0.1" in S.dataset_stale(scan(calculated), "meg")
    assert S.summarize(calculated).datasets == (("meg", "built by MEEGqc 0.0.1, this is "
                                                 + __import__("meg_qc").__version__),)
    assert equality.compare(calculated).differences == []


def test_a_task_no_recording_has_any_more_loses_its_matrices(calculated):
    S.summarize(calculated)
    assert select(scan(calculated), "dataset_matrix", task="other")
    shutil.rmtree(calculated.root / "calculation" / "meg" / "sub-03")
    S.summarize(calculated)
    assert not select(scan(calculated), "dataset_matrix", task="other")
    assert select(scan(calculated), "dataset_matrix", task="rest", matrix="STDs", modality="meg")


# --------------------------------------------------------------------------- #
# Outputs of earlier versions
# --------------------------------------------------------------------------- #
def _old_desc(desc: str) -> str:
    """A today's desc as versions up to 1.0.7 named it (kinds.Kind.aliases)."""
    found = kind_for_desc(desc)
    kind, params = found
    if not kind.aliases:
        return desc
    values = dict(params)
    if "ch" in values:
        values["ch_low"] = values["ch"].lower()
    return K.fill(kind.aliases[0], values)


def _write_released(root: Path, generation: str, raw: str, files: dict) -> None:
    """``files`` as a released version wrote them: the 0.7.0 folders
    (``calculation/sub-X/``), the 0.9.0 names (underscores) in
    ``calculation/<mod>/sub-X/``, the 1.0.8 folders (no ``ses-Y``)."""
    rec = recording_from_raw(raw)
    folder = {"0.7.0": root / "calculation" / f"sub-{rec.subject}",
              "0.9.0": root / "calculation" / rec.modality / f"sub-{rec.subject}",
              "1.0.8": root / "calculation" / rec.modality / f"sub-{rec.subject}"}[generation]
    folder.mkdir(parents=True, exist_ok=True)
    for desc, content in files.items():
        name = _old_desc(desc) if generation in ("0.7.0", "0.9.0") else desc
        kind, _ = kind_for_desc(desc)
        path = folder / f"{rec.stem}_desc-{name}_{rec.modality}{kind.extension}"
        if isinstance(content, pd.DataFrame):
            content.to_csv(path, sep="\t", index=not isinstance(content.index, pd.RangeIndex))
        else:
            path.write_text(json.dumps(content, indent=4))


@pytest.mark.parametrize("generation, folder_name", [
    ("1.0.8", "MEEGqc"), ("0.9.0", "MEEGqc"), ("0.7.0", "MEEGqc"), ("0.9.0", "Meg_QC")])
def test_summarize_reads_a_released_form_and_adds_only_its_files(tmp_path, generation, folder_name):
    root = tmp_path / "ds" / "derivatives" / folder_name
    raws = ["sub-01_ses-1_task-rest_meg.fif", "sub-02_ses-1_task-rest_meg.fif"]
    for i, raw in enumerate(raws):
        _write_released(root, generation, raw, contents(seed=i, order=MAG if i else MAG[::-1]))
    before = _files(root)
    (analysis,) = analyses_in(tmp_path / "ds")
    done = S.summarize(analysis)
    assert len(done.recordings) == 2 and not done.failed
    after = _files(root)
    assert {k: v for k, v in after.items() if k in before} == before, "an existing file changed"
    added = sorted(set(after) - set(before))
    folder = {"0.7.0": "calculation/sub-{s}", "0.9.0": "calculation/meg/sub-{s}",
              "1.0.8": "calculation/meg/sub-{s}"}[generation]
    expected = sorted(
        [f"{folder.format(s=s)}/sub-{s}_ses-1_task-rest_desc-{d}_meg.{e}"
         for s in ("01", "02")
         for d, e in (("ChannelSummary", "tsv"), ("EpochSummary", "tsv"), ("MuscleProfile", "tsv"),
                      ("Summary", "json"))]
        + ["calculation/desc-DatasetRecordings_meg.tsv", "calculation/desc-DatasetChannels_meg.tsv",
           "calculation/desc-DatasetMuscleProfile_meg.tsv", "calculation/task-rest_desc-DatasetSTDs_meg.tsv",
           "calculation/task-rest_desc-DatasetPtPsManual_meg.tsv", "calculation/desc-DatasetSummaryIndex_meg.json"])
    assert added == expected
    assert equality.compare(analysis).differences == []


def test_the_command_summarizes_a_folder_and_says_so(tmp_path, capsys):
    from meg_qc.test import run_summarize

    analysis = _analysis(tmp_path / "ds" / "derivatives" / "MEEGqc")
    write_recording(analysis, "sub-01_task-rest_meg.fif", contents(seed=1))
    assert run_summarize([str(tmp_path / "ds")]) == 0
    out = capsys.readouterr().out
    assert "1 recording(s) summarized" in out and "dataset summaries (meg) written" in out
    assert run_summarize([str(analysis.root)]) == 0
    assert "every summary was up to date" in capsys.readouterr().out
    assert run_summarize([str(analysis.root), "--rebuild"]) == 0
    assert "1 recording(s) summarized" in capsys.readouterr().out
    assert run_summarize([str(tmp_path / "nothing")]) == 1
    assert "holds no MEEGqc calculation" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# The calculation writes them
# --------------------------------------------------------------------------- #
def test_the_worker_writes_the_summaries_of_what_it_wrote(tmp_path):
    from meg_qc.calculation.meg_qc_pipeline import _write_recording, _write_summaries

    analysis = _analysis(tmp_path / "MEEGqc")
    derivs = [QC_derivative(content, desc, "df" if isinstance(content, pd.DataFrame) else "json")
              for desc, content in contents(seed=1).items()]
    written = _write_recording({"meg_system": "MEG", "QC_derivs": {"all": derivs}}, analysis,
                               recording_from_raw("sub-01_task-rest_meg.fif"))
    _write_summaries(written, "ab" * 32)
    inventory = scan(analysis)
    rec = recording_from_raw("sub-01_task-rest_meg.fif")
    assert {f.kind for f in select(inventory, recording=rec)} >= set(K.RECORDING_SUMMARIES)
    (summary,) = select(inventory, "recording_summary")
    assert json.loads(summary.path.read_text())["settings_sha256"] == "ab" * 32
    # What the end of the run then makes: the dataset's, from the summaries.
    done = S.summarize(analysis)
    assert done.recordings == () and done.datasets == (("meg", "no dataset summaries yet"),)
    assert equality.compare(analysis).differences == []


def test_a_summary_that_cannot_be_made_leaves_the_results_and_says_so(tmp_path, capsys):
    from meg_qc.calculation.meg_qc_pipeline import _write_summaries

    _write_summaries([], None)
    assert "could not be written" in capsys.readouterr().out


def test_a_recording_without_a_stimulus_channel_writes_no_stimulus_file():
    import mne
    from meg_qc.calculation.initial_meg_qc import stim_data_to_df

    info = mne.create_info(["MEG0111", "MEG0121"], 100.0, ["mag", "mag"])
    raw = mne.io.RawArray(np.zeros((2, 100)), info, verbose="ERROR")
    derivs, counts = stim_data_to_df(raw)
    assert derivs == [] and counts == {}
    info = mne.create_info(["MEG0111", "STI101"], 100.0, ["mag", "stim"])
    raw = mne.io.RawArray(np.zeros((2, 100)), info, verbose="ERROR")
    derivs, counts = stim_data_to_df(raw)
    assert [d.name for d in derivs] == ["stimulus"] and list(counts) == ["STI101"]
    assert not K.kind("stimulus").always


def test_the_subject_report_and_the_gqi_read_a_recording_without_a_stimulus_file(calculated):
    """Their inputs come through the package, where absence is normal: the
    subject report gets no stimulus file to draw, the GQI never reads one."""
    from meg_qc.calculation.metrics import summary_report_GQI as gqi
    from meg_qc.plotting.meg_qc_plots import report_inputs, report_metrics

    inventory = scan(calculated)
    assert not select(inventory, "stimulus")
    inputs = report_inputs(inventory, report_metrics(inventory))
    assert set(inputs) == {"01", "02", "03", "04"}
    assert not any(d.found.kind == "stimulus" for derivs in inputs.values() for d in derivs)
    gqi.generate_gqi_summary(calculated, str(SETTINGS))
    assert len(select(scan(calculated), "gqi_recording")) == 4


def test_the_gqi_measures_are_what_the_gqi_scores(tmp_path, found_file):
    """The measures the GQI computes from a SimpleMetrics file (and the
    summaries store), by hand: noisy and flat channels by STD and PtP, ECG
    and EOG |r| above 0.8, muscle events per sample, noise power."""
    data = {
        "STD": {"STD_all_time_series": {"mag": {"percent_of_noisy_ch": 10.0, "percent_of_flat_ch": 2.0},
                                        "grad": {"percent_of_noisy_ch": 4.0, "percent_of_flat_ch": None}}},
        "PTP_MANUAL": {"ptp_manual_all": {"mag": {"percent_of_noisy_ch": 6.0, "percent_of_flat_ch": 0.0}}},
        "PSD": {"PSD_global": {"mag": {"details": {"50": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": 20.0}, "100": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": 5.0}}},
            "grad": {"details": {"50": {"percent_of_this_noise_ampl_relative_to_all_signal_global": 7.0}}}}},
        "ECG": {"all_channels_ranked_by_ECG_contamination_level": {
            "mag": {"details": {"a": [0.9, 0], "b": [-0.85, 0], "c": [0.1, 0], "d": [0.8, 0]}}}},
        "EOG": {"all_channels_ranked_by_EOG_contamination_level": {
            "mag": {"details": {"a": [0.1, 0]}}, "grad": {"details": {"a": [0.95, 0], "b": [0.2, 0]}}}},
        "MUSCLE": {"total_number_of_events": 4000, "zscore_thresholds": {"number_muscle_events": 3}},
    }
    measures = S.gqi_measures(data)
    assert measures["std_pct"] == pytest.approx((10 + 2 + 4) / 3)
    assert measures["ptp_pct"] == pytest.approx(3.0)
    assert measures["bad_pct"] == pytest.approx(((10 + 2 + 4) / 3 + 3.0) / 2)
    assert measures["ecg_pct"] == pytest.approx((50.0 + 0 + 0) / 3)      # 2 of 4 above 0.8 on mag
    assert measures["eog_pct"] == pytest.approx((0 + 50.0 + 0) / 3)
    assert measures["muscle_pct"] == pytest.approx(100.0 * 3 / 4000)
    assert measures["psd_noise_pct"] == pytest.approx((25.0 + 7.0) / 2)
    # ...and they are what the GQI writes for that file.
    from meg_qc.calculation.metrics import summary_report_GQI as gqi
    path = tmp_path / "sub-01_task-rest_desc-SimpleMetrics_meg.json"
    path.write_text(json.dumps(data))
    assert gqi.create_summary_report(found_file(path))["GQI_metrics"] == measures
    assert S.gqi_measures({}) == {k: None for k in measures}


def test_a_recording_s_worker_writes_its_summaries_in_a_stage_of_their_own(tmp_path, monkeypatch):
    """process_one_recording, its metrics stubbed: the results, then their
    summaries (timed as ``summaries``), with the run's settings digest."""
    from meg_qc.calculation import meg_qc_pipeline as pipeline
    from meg_qc.timing import StageTimer

    derivs = [QC_derivative(content, desc, "df" if isinstance(content, pd.DataFrame) else "json")
              for desc, content in contents(seed=3).items()]
    monkeypatch.setattr(pipeline, "_compute_one_recording", lambda *a, **k: {
        "ok": True, "metric_errors": [], "QC_derivs": {"all": derivs}, "meg_system": "MEG"})
    analysis = _analysis(tmp_path / "MEEGqc")
    timer = StageTimer()
    result = pipeline.process_one_recording("01", str(tmp_path / "sub-01_task-rest_meg.fif"), analysis, {}, {},
                                            timer=timer, settings_sha256="cd" * 32)
    assert result["status"] == "ok"
    assert [s.name for s in timer.stages] == ["write", "summaries"]
    (summary,) = select(scan(analysis), "recording_summary")
    assert json.loads(summary.path.read_text())["settings_sha256"] == "cd" * 32
    assert S.dataset_stale(scan(analysis), "meg") == "no dataset summaries yet"


def test_a_recording_s_values_are_the_dataset_report_s_formulas():
    """By hand: STD per channel is the median over epochs (its upper value
    the 95th percentile), PtP the 95th (upper the 99th); the recording's
    value is the median over channels; display units (fT for magnetometers)."""
    matrix = np.array([[1.0, 2.0, 3.0, 10.0], [10.0, 20.0, 30.0, 40.0], [np.nan, 5.0, 5.0, 9.0]]) * 1e-15
    std = S.amplitude_values(matrix, ["a", "b", "c"], "std", "mag")
    assert std.per_channel == pytest.approx([2.5, 25.0, 5.0])
    assert std.mean == pytest.approx([4.0, 25.0, 19 / 3])
    assert std.upper == pytest.approx([8.95, 38.5, 8.6])
    assert std.central == pytest.approx(5.0) and std.upper_tail == pytest.approx(35.545)
    assert std.mean_of_means == pytest.approx((4.0 + 25.0 + 19 / 3) / 3)
    ptp = S.amplitude_values(matrix, ["a", "b", "c"], "ptp", "mag")
    assert ptp.per_channel == pytest.approx([8.95, 38.5, 8.6])
    assert ptp.upper == pytest.approx([9.79, 39.7, 8.92])
    assert std.profile["q50"] == pytest.approx([5.5, 5.0, 5.0, 10.0])
    assert std.profile["top5"] == pytest.approx([5.5, 9.0, 38 / 3, 59 / 3])
    assert S.amplitude_scale_unit("grad") == (1e13, "fT/cm") and S.amplitude_scale_unit("eeg") == (1e6, "µV")
