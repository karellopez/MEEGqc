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
from meg_qc.outputs.columns import names as column_names
from meg_qc.outputs.columns import undescribed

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
def _channels(names, ch_type, shift=0.0, positions=True):
    where = {n: (POSITION[n][0] + shift, POSITION[n][1], POSITION[n][2]) if positions else (np.nan,) * 3
             for n in names}
    return [{"Name": n, "Type": ch_type, "Lobe": "Left Frontal" if i % 2 else "Right Occipital",
             "Lobe Color": "#1f77b4", "System": "TRIUX", "Sensor_location_0": where[n][0],
             "Sensor_location_1": where[n][1], "Sensor_location_2": where[n][2]}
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
             burst=None, head=False, source="recorded", muscle_type=None, silent=None, grad_order=None,
             shift=0.0, positions=True):
    """``{desc: content}`` of one recording's results: the tables, JSON files
    and their contents the calculation would write (``muscle_type``: the
    channel type the muscle scores are of, the first type by default;
    ``silent``: (start, end) seconds without a muscle score; ``order``,
    ``grad_order``: the MAG and GRAD channels in their order; ``shift``: the
    sensors' x moved by it; ``positions``: False for channels without one)."""
    rng = np.random.default_rng(seed)
    types = {"meg": [("mag", order or MAG), ("grad", grad_order or GRAD)], "eeg": [("eeg", EEG)]}[modality]
    std_rows, ptp_rows, psd_rows, ecg_rows, eog_rows = [], [], [], [], []
    out = {}
    freqs = np.arange(1.0, 101.0)
    scale = {"mag": 1e-12, "grad": 1e-11, "eeg": 1e-5}
    simple = {"STD": {"STD_all_time_series": {}, "STD_epoch": {}}, "PTP_MANUAL": {"ptp_manual_all": {}},
              "PSD": {"PSD_global": {}}, "ECG": {"all_channels_ranked_by_ECG_contamination_level": {}},
              "EOG": {"all_channels_ranked_by_EOG_contamination_level": {}}}
    for ch_type, names in types:
        meta = _channels(names, ch_type, shift, positions)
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
    if silent is not None:
        scores[(times >= silent[0]) & (times < silent[1])] = np.nan
    muscle = pd.DataFrame({"data_times": times, "scores_muscle": scores,
                           "high_scores_muscle_times": [np.nan] * n, "high_scores_muscle": [np.nan] * n,
                           "ch_type": [muscle_type or types[0][0]] + [np.nan] * (n - 1)})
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
    assert compared == {"channel_summary", "epoch_summary", "muscle_profile", "psd_profile", "recording_summary",
                        "dataset_recordings", "dataset_channels", "dataset_matrix", "dataset_muscle_profile",
                        "dataset_summary_index", "tab", "muscle"}
    for column in ("std_median", "ptp_q95", "mains_ratio", "mains_peak_ratio", "ecg_abs_r",
                   "std_noisy_epochs_percent", "ptp_flat_epochs_percent", "x", "z"):
        assert tally.compared[f"channel_summary.{column}"] > 0, column
    for column in ("std_q05", "std_top5", "ptp_mean", "std_noisy_channels_percent"):
        assert tally.compared[f"epoch_summary.{column}"] > 0, column
    for column in ("median", "mean", "q95"):
        assert tally.compared[f"dataset_matrix.{column}"] > 0, column
    for column in ("frequency", "q05", "q50", "top5"):
        assert tally.compared[f"psd_profile.{column}"] > 0, column
    assert tally.compared["recording_summary.gqi_measures"] == 4 * 7
    assert tally.compared["recording_summary.metrics"] == 3 * 2 + 1  # MAG and GRAD of three MEG, EEG of one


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
    """The default float parser of pandas 3.0 and earlier is off in the last
    place for about a third of the numbers (3.1 reads them exactly);
    :func:`numbers` reads what was written with any of them."""
    from packaging.version import Version
    values = np.random.default_rng(0).standard_normal(5000) * 1e-13
    text = pd.DataFrame({"v": values}).to_csv(sep="\t", index=False)
    as_text = pd.read_csv(io.StringIO(text), sep="\t", dtype=str)
    if Version(pd.__version__) < Version("3.1"):
        assert not np.array_equal(pd.to_numeric(as_text["v"]).to_numpy(), values)
    assert np.array_equal(S.numbers(as_text, ["v"])["v"].to_numpy(), values)
    assert np.isnan(S.numbers(pd.DataFrame({"v": ["n/a", ""]}), ["v"])["v"]).all()


def test_every_column_and_key_is_described(calculated):
    S.summarize(calculated)
    inventory = scan(calculated)
    for kind in ("channel_summary", "epoch_summary", "muscle_profile", "psd_profile", "dataset_recordings",
                 "dataset_channels", "dataset_muscle_profile", "dataset_matrix"):
        found = select(inventory, kind)
        assert found, kind
        for f in found:
            columns = pd.read_csv(f.path, sep="\t", nrows=0).columns
            assert not undescribed(kind, columns), kind
            assert list(columns) == column_names(kind) or kind == "dataset_matrix", kind
    for f in select(inventory, "recording_summary"):
        assert list(json.loads(f.path.read_text())) == list(S.SUMMARY_KEYS)


def test_the_json_summaries_are_valid_json_and_the_tables_say_n_a(calculated):
    S.summarize(calculated)
    inventory = scan(calculated)
    for f in select(inventory, "recording_summary") + select(inventory, "dataset_summary_index"):
        json.loads(f.path.read_text(), parse_constant=lambda c: pytest.fail(f"{f.relpath}: {c}"))
    tables = [f for f in inventory.found if f.kind in K.RECORDING_SUMMARIES + K.DATASET_SUMMARIES
              and f.path.suffix == ".tsv"]
    # Four tables per recording; three per modality and two matrices per task (MEG two tasks, EEG one).
    assert len(tables) == 4 * 4 + 2 * 3 + 3 * 2
    for f in tables:
        text = f.path.read_text(encoding="utf-8")
        assert "\t\t" not in text and "\t\n" not in text and "nan" not in text.lower(), f.relpath
    (recordings,) = select(inventory, "dataset_recordings", modality="meg")
    assert "\tn/a\t" in recordings.path.read_text()  # head motion of the recordings without


def test_a_recording_s_summary_records_what_computed_it(calculated, tmp_path):
    """The version and the SHA-256 of the settings snapshot that lists the
    recording: the snapshot as written (here completed with a plugin's
    section the settings file lacks), which a run knows before writing it."""
    from meg_qc.calculation.initial_meg_qc import settings_snapshot
    from meg_qc.calculation.meg_qc_pipeline import _write_settings_snapshot, _write_profile_manifest

    given = tmp_path / "given.ini"
    given.write_text("[DEFAULT]\nch_types = mag, grad\n", encoding="utf-8")
    stamp = _write_settings_snapshot(calculated, settings_snapshot(given, calculated.layout),
                                     ["sub-01_ses-1_task-rest_run-1_meg.fif"])
    _write_profile_manifest(calculated, analysis_mode="non-profile", config_file_path=str(given),
                            existing_config_policy="provided", processed_subjects_policy="skip",
                            settings_stamp=stamp)
    (snapshot,) = select(scan(calculated), "used_settings")
    written = snapshot.path.read_bytes()
    assert S.settings_sha256(settings_snapshot(given, calculated.layout)) == hashlib.sha256(written).hexdigest()
    # An older file without the setting: the snapshot says the layout the run wrote.
    assert written.decode("utf-8").startswith("[DEFAULT]\nch_types = mag, grad\noutput_format = meegqc\n")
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
    shutil.rmtree(calculated.root / "calculation" / "sub-05")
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
    shutil.rmtree(calculated.root / "calculation" / "sub-03")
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
    ``calculation/<mod>/sub-X/``, the 1.0.8 folders (no ``ses-Y``), the
    1.1.1 folders (``calculation/<mod>/sub-X/ses-Y/``, the raw name's
    ``split-01`` kept)."""
    rec = recording_from_raw(raw)
    folder = {"0.7.0": root / "calculation" / f"sub-{rec.subject}",
              "0.9.0": root / "calculation" / rec.modality / f"sub-{rec.subject}",
              "1.0.8": root / "calculation" / rec.modality / f"sub-{rec.subject}",
              "1.1.1": root / "calculation" / rec.modality / f"sub-{rec.subject}" / f"ses-{rec.session}"}[generation]
    stem = raw.rpartition("_")[0] if generation == "1.1.1" else rec.stem
    folder.mkdir(parents=True, exist_ok=True)
    for desc, content in files.items():
        name = _old_desc(desc) if generation in ("0.7.0", "0.9.0") else desc
        kind, _ = kind_for_desc(desc)
        path = folder / f"{stem}_desc-{name}_{rec.modality}{kind.extension}"
        if isinstance(content, pd.DataFrame):
            content.to_csv(path, sep="\t", index=not isinstance(content.index, pd.RangeIndex))
        else:
            path.write_text(json.dumps(content, indent=4))


@pytest.mark.parametrize("generation, folder_name", [
    ("1.1.1", "MEEGqc"), ("1.0.8", "MEEGqc"), ("0.9.0", "MEEGqc"), ("0.7.0", "MEEGqc"), ("0.9.0", "Meg_QC")])
def test_summarize_reads_a_released_form_and_adds_only_its_files(tmp_path, generation, folder_name):
    """The summaries go beside a released version's results, in their folder,
    under today's names (a split recording's of 1.2.0 without split)."""
    root = tmp_path / "ds" / "derivatives" / folder_name
    raws = ["sub-01_ses-1_task-rest_meg.fif", "sub-02_ses-1_task-rest_meg.fif"]
    if generation == "1.1.1":
        raws[0] = "sub-01_ses-1_task-rest_split-01_meg.fif"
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
              "1.0.8": "calculation/meg/sub-{s}", "1.1.1": "calculation/meg/sub-{s}/ses-1"}[generation]
    expected = sorted(
        [f"{folder.format(s=s)}/sub-{s}_ses-1_task-rest_desc-{d}_meg.{e}"
         for s in ("01", "02")
         for d, e in (("ChannelSummary", "tsv"), ("EpochSummary", "tsv"), ("MuscleProfile", "tsv"),
                      ("PSDProfile", "tsv"), ("Summary", "json"))]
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


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_a_recording_whose_summaries_fail_is_named_and_the_others_are_written(tmp_path, n_jobs):
    """In worker processes as one after the other: the recording whose
    summaries could not be made is the one named, the others are written."""
    analysis = _analysis(tmp_path / "ds" / "derivatives" / "MEEGqc")
    bad = contents(seed=1)
    bad["EventSummary"]["epoch_onset_times_s"] = ["not a time"] * 4
    write_recording(analysis, "sub-01_task-rest_meg.fif", bad)
    write_recording(analysis, "sub-02_task-rest_meg.fif", contents(seed=2))
    lines = []
    done = S.summarize(analysis, n_jobs=n_jobs, log=lines.append)
    assert done.recordings == ("sub-02_task-rest",)
    assert [name for name, _ in done.failed] == ["sub-01_task-rest"] and "ValueError" in done.failed[0][1]
    assert any(line.startswith("___MEGqc___: The summaries of sub-01_task-rest could not be made: ValueError")
               for line in lines)
    assert [f.recording.subject for f in select(scan(analysis), "recording_summary")] == ["02"]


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
    from meg_qc.report.reading import subject_data, subject_modalities

    inventory = scan(calculated)
    assert not select(inventory, "stimulus")
    by_subject = subject_modalities(inventory)
    assert set(by_subject) == {"01", "02", "03", "04"}
    for subject, modalities in by_subject.items():
        for modality in modalities:
            data = subject_data(calculated, inventory, subject, modality, "ds")
            assert data.recordings and all(r.stimulus is None and not r.all("stimulus") for r in data.recordings)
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


# --------------------------------------------------------------------------- #
# What the dataset reports read (roadmap 2.3b)
# --------------------------------------------------------------------------- #
from meg_qc.plotting import meg_qc_dataset_plots as dsp  # noqa: E402
from meg_qc.plotting import meg_qc_dataset_qc_plots as qcp  # noqa: E402
from meg_qc.plotting import meg_qc_multi_dataset_plots as multi  # noqa: E402


def test_the_dataset_reports_draw_the_summaries_as_they_drew_the_metric_tables(calculated):
    """Every value a tab draws, read from the summaries, is the value the
    report computed from the metric tables until 2.3b (the oracle), bit for
    bit, in the same order: the channels' distributions, the epoch, PSD and
    subject profiles, the topographies, the channels x epochs maps, the
    recording rows, the module counts; for MAG, GRAD, EEG and Combined."""
    S.summarize(calculated)
    tally = equality.compare_reports(calculated)
    assert tally.differences == []
    for what in ("tab.std_dist_by_condition", "tab.ptp_dist_upper_by_condition", "tab.psd_ratio_by_condition",
                 "tab.ecg_corr_by_condition", "tab.muscle_scalar_by_condition", "tab.std_window_profiles.q50",
                 "tab.psd_profiles.freqs", "tab.psd_profiles.top5", "tab.std_subject_profiles.q95",
                 "tab.std_topomap_by_condition.values", "tab.eog_topomap_by_condition.recordings",
                 "tab.std_heatmap.Median", "tab.ptp_heatmap.Upper tail", "tab.run_rows.std_median",
                 "tab.run_rows.head_fd_mean", "tab.run_rows.plugin_references", "muscle.profile.q50",
                 "muscle.by_task.q50", "muscle.seconds"):
        assert tally.compared[what] > 0, what
    # The Combined tab on its own.
    R = equality.R
    mine, _ = dsp.accumulators_of(calculated)
    theirs = R.accumulators_from_tables(S.run_records(scan(calculated)))
    combined = equality.Tally()
    with S._quiet():  # the oracle's NaN of an all-NaN slice
        equality._same_tab(combined, dsp._combine_accumulators(mine), R._combine_accumulators(theirs), "Combined")
    assert combined.differences == [] and combined.compared["tab.std_heatmap.Mean"] > 0


def test_the_combined_muscle_profile_of_two_types_is_made_from_both(tmp_path):
    """The dataset summaries hold the muscle profile per channel type; a
    Combined tab whose recordings' scores are of MAG and of GRAD gets the
    profile over both, made from the recordings' per-second profiles."""
    analysis = _analysis(tmp_path / "ds" / "derivatives" / "MEEGqc")
    write_recording(analysis, "sub-01_task-rest_meg.fif", contents(seed=1, burst=2.0))
    write_recording(analysis, "sub-02_task-rest_meg.fif", contents(seed=2, burst=5.0, muscle_type="grad"))
    S.summarize(analysis)
    assert equality.compare_reports(analysis).differences == []
    acc, _ = dsp.accumulators_of(analysis)
    assert len(acc["mag"].muscle_seconds) == len(acc["grad"].muscle_seconds) == 1
    combined = dsp._combine_accumulators(acc)
    expected = S.muscle_profile_quantiles(acc["mag"].muscle_seconds + acc["grad"].muscle_seconds)
    for key in ("x", "q05", "q50", "q95", "recordings"):
        np.testing.assert_array_equal(combined.muscle_profile[key], expected[key])
    assert combined.muscle_profile["recordings"].max() == 2
    # One type with scores: the stored profile of that type.
    one = dsp._combine_accumulators({**acc, "grad": dsp.ChTypeAccumulator()})
    assert one.muscle_profile is acc["mag"].muscle_profile


def test_the_report_s_muscle_profile_lines_recordings_up_by_second(tmp_path):
    """Recordings at 1000 and 250 Hz with a burst at 5 s: in the report both
    are second 5 (by sample index, before 2.3b, they were 5000 and 1250),
    and a second without a score (2.3a item (d)) leaves the time of every
    later second as it is."""
    analysis = _analysis(tmp_path / "ds" / "derivatives" / "MEEGqc")
    write_recording(analysis, "sub-01_task-rest_meg.fif", contents(seed=1, muscle_rate=1000.0, burst=5.0))
    write_recording(analysis, "sub-02_task-rest_meg.fif",
                    contents(seed=2, muscle_rate=250.0, burst=5.0, silent=(1.0, 3.0)))
    S.summarize(analysis)
    acc = dsp.accumulators_of(analysis)[0]["mag"]
    profile = acc.muscle_profile
    burst = profile["x"][np.nanargmax(profile["q05"])]
    assert burst == 5.0 and np.nanmin(profile["q05"][profile["x"] == 5.0]) == 12.0
    assert list(profile["recordings"][(profile["x"] >= 1) & (profile["x"] < 3)]) == [1, 1]
    for _first, maxima in acc.muscle_seconds:
        assert np.nanargmax(maxima) == 5
    # Before 2.3b: the finite scores by sample index, the bursts apart.
    old = equality.R.accumulators_from_tables(S.run_records(scan(analysis)))["mag"].muscle_profiles
    at = sorted(int(np.argmax(scores)) for scores in old)
    assert at[0] < 1250 - 400 and at[1] > 5000 - 10, at
    # The panel of each second's values: the recordings' per-second maxima.
    values = dsp._epoch_values_from_profiles(dsp.muscle_second_profiles(acc), field="q50")
    assert sorted(values["rest"]) == sorted(np.concatenate([m[np.isfinite(m)] for _f, m in acc.muscle_seconds]))


def _guard_reads(monkeypatch, allowed=()):
    """Every file the reports read through ``meg_qc.outputs.read`` must be a
    summary (or one of ``allowed``); reading a metric table fails the test."""
    from meg_qc.plotting import reference_sources
    kinds = set(K.RECORDING_SUMMARIES) | set(K.DATASET_SUMMARIES) | set(allowed)
    for module in (S, reference_sources, qcp):
        real = module.read

        def guarded(found, *a, _real=real, **k):
            assert found.kind in kinds, f"a report read {found.relpath} ({found.kind})"
            return _real(found, *a, **k)
        monkeypatch.setattr(module, "read", guarded)
    monkeypatch.setattr(S, "read_recording_tables", lambda *a: pytest.fail("a report read a recording's tables"))


def test_the_dataset_reports_read_summaries_and_no_metric_table(calculated, monkeypatch):
    S.summarize(calculated)
    _guard_reads(monkeypatch)
    acc, provenance = dsp.accumulators_of(calculated)
    assert acc["mag"].run_count == 3 and acc["eeg"].run_count == 1 and provenance == {"meg": "", "eeg": ""}
    assert {f.kind for f in acc["mag"].sources} == set(K.RECORDING_SUMMARIES) | set(K.DATASET_SUMMARIES)
    df = qcp._attach_signal_provenance(pd.DataFrame({"subject": ["sub-01"], "task": ["rest"]}), scan(calculated))
    assert df.loc[0, "ecg_signal_source"] == "recorded"


def _dataset_with_reports(tmp_path, monkeypatch, name="ds"):
    dataset = tmp_path / name
    (dataset / "sub-01").mkdir(parents=True)
    (dataset / "dataset_description.json").write_text(json.dumps({"Name": name, "BIDSVersion": "1.9.0"}))
    analysis = _analysis(dataset / "derivatives" / "MEEGqc")
    for raw, options in RECORDINGS.items():
        write_recording(analysis, raw, contents(**options))
    monkeypatch.setattr(dsp, "_build_tab_content", lambda tab, acc, is_combined: "<p>figures</p>")
    monkeypatch.setattr(multi, "_build_tab_content", lambda bundles, tab: "<p>figures</p>")
    return dataset, analysis


def test_a_report_on_outputs_without_summaries_makes_them_first_and_says_so(tmp_path, monkeypatch, capsys):
    """Outputs of an earlier version (no summaries): the report summarizes
    them first, says so, and draws; the next report finds them up to date
    and writes nothing but itself."""
    dataset, analysis = _dataset_with_reports(tmp_path, monkeypatch)
    report = dsp.make_dataset_plots_meg_qc(str(dataset))["report"]
    out = capsys.readouterr().out
    assert "Group QA: summarized 4 recording(s) first" in out
    assert "Group QA: built the MEG dataset summaries first (no dataset summaries yet)" in out
    assert "Group QA: built the EEG dataset summaries first" in out
    assert report.is_file() and select(scan(analysis), "dataset_summary_index", modality="meg")
    before = _files(analysis.root / "calculation")
    dsp.make_dataset_plots_meg_qc(str(dataset))
    assert "first" not in capsys.readouterr().out
    assert _files(analysis.root / "calculation") == before


def test_summaries_of_an_earlier_form_are_made_again(calculated):
    """Summaries without ``summary_format`` (form 1, the first 2.3a ones:
    no PSD profile, no metrics per channel type) are made again, the
    recording's and the dataset's."""
    S.summarize(calculated)
    for found in select(scan(calculated), "recording_summary"):
        content = json.loads(found.path.read_text())
        del content["summary_format"]
        found.path.write_text(json.dumps(content))
    (index,) = select(scan(calculated), "dataset_summary_index", modality="meg")
    content = json.loads(index.path.read_text())
    del content["summary_format"]
    index.path.write_text(json.dumps(content))
    assert "without up-to-date summaries" in S.dataset_stale(scan(calculated), "meg")
    done = S.summarize(calculated)
    # The EEG Summary made again is the same file as before, so the EEG
    # dataset summaries are up to date; the MEG index was of form 1.
    assert len(done.recordings) == 4 and done.datasets == (
        ("meg", f"of form 1, this version writes form {S.SUMMARY_FORMAT}"),)
    for found in select(scan(calculated), "recording_summary") + select(scan(calculated), "dataset_summary_index"):
        assert json.loads(found.path.read_text())["summary_format"] == S.SUMMARY_FORMAT
    # An index of an earlier form alone.
    (index,) = select(scan(calculated), "dataset_summary_index", modality="eeg")
    content = json.loads(index.path.read_text())
    content["summary_format"] = 1
    index.path.write_text(json.dumps(content))
    assert S.dataset_stale(scan(calculated), "eeg") == f"of form 1, this version writes form {S.SUMMARY_FORMAT}"


def test_the_metrics_of_a_channel_type_are_what_its_tables_hold(tmp_path):
    """An ECGs table without the GRAD channels: GRAD has no ECG values, adds
    nothing to the ECG topography and counts ECG as missing, as the report
    did. The GRAD topographies list their channels where each first appears
    over the recordings that have that metric, at that recording's
    position: STD's in the first recording's order and positions, ECG's in
    the second's (the dataset table lists a channel once for every value)."""
    analysis = _analysis(tmp_path / "ds" / "derivatives" / "MEEGqc")
    files = contents(seed=1, grad_order=GRAD[::-1], shift=0.001)
    files["ECGs"] = files["ECGs"][files["ECGs"]["Type"] == "mag"].reset_index(drop=True)
    write_recording(analysis, "sub-01_task-rest_meg.fif", files)
    write_recording(analysis, "sub-02_task-rest_meg.fif", contents(seed=2, grad_order=GRAD[:-1]))
    # A task whose only recording has ECG values that are all missing: the
    # metric is there (it counts as present, its topography has the channels,
    # each the mean of no recording) and no distribution of it is made.
    files = contents(seed=3)
    files["ECGs"]["ecg_corr_coeff"] = np.nan
    write_recording(analysis, "sub-03_task-other_meg.fif", files)
    S.summarize(analysis)
    assert equality.compare(analysis).differences == []
    assert "other" not in dsp.accumulators_of(analysis)[0]["mag"].ecg_corr_by_condition
    assert set(dsp.accumulators_of(analysis)[0]["mag"].ecg_topomap_by_condition["other"].recordings) == {0.0}
    (summary,) = [f for f in select(scan(analysis), "recording_summary") if f.recording.subject == "01"]
    types = json.loads(summary.path.read_text())["channel_types"]
    assert types["mag"]["metrics"] == list(S.METRICS) and "ecg" not in types["grad"]["metrics"]
    acc = dsp.accumulators_of(analysis)[0]["grad"]
    assert acc.module_missing["ECG"] == 1 and acc.module_present["ECG"] == 2
    ecg, std = acc.ecg_topomap_by_condition["rest"], acc.std_topomap_by_condition["rest"]
    assert set(ecg.recordings) == {1.0} and list(std.recordings) == [1.0] + [2.0] * 4
    assert ecg.layout.names == GRAD[:-1] and std.layout.names == GRAD[::-1]
    assert ecg.layout.x[0] == POSITION[GRAD[0]][0] and std.layout.x[0] == POSITION[GRAD[-1]][0] + 0.001


def test_the_report_says_when_recordings_come_from_other_versions_or_settings(calculated, monkeypatch, tmp_path):
    S.summarize(calculated)
    assert S.provenance_note(S.recordings_table(scan(calculated), "meg")) == ""
    found = {f.recording.subject: f for f in select(scan(calculated), "recording_summary")}
    for subject, version, settings in (("01", "1.1.2", "ab" * 32), ("03", None, None)):
        content = json.loads(found[subject].path.read_text())
        content["meegqc_version"], content["settings_sha256"] = version, settings
        found[subject].path.write_text(json.dumps(content))
    S.summarize(calculated)
    note = S.provenance_note(S.recordings_table(scan(calculated), "meg"))
    # No manifest or settings snapshot in these outputs: the other two
    # recordings' version and settings are not recorded.
    assert note == ("The recordings of this dataset were computed by different MEEGqc versions or settings: "
                    "2 recordings by an unrecorded MEEGqc version with unrecorded settings; "
                    "1 recording by MEEGqc 1.1.2 with settings abababab.")
    assert S.provenance_note(S.recordings_table(scan(calculated), "eeg")) == ""
    # In the reports, near the top.
    monkeypatch.setattr(dsp, "_build_tab_content", lambda tab, acc, is_combined: "<p>figures</p>")
    html = dsp._build_report_html("ds", {"MAG": dsp.accumulators_of(calculated)[0]["mag"]}, {},
                                  provenance=dsp.accumulators_of(calculated)[1]["meg"])
    head = html[:html.index('<div class="tab-row">')]
    assert "<strong>Versions:</strong> The recordings of this dataset were computed by different" in head
    assert "Versions:" not in dsp._build_report_html("ds", {"EEG": dsp.accumulators_of(calculated)[0]["eeg"]},
                                                     {}, provenance="")


def test_the_qc_and_multi_dataset_reports_say_it_too(tmp_path, monkeypatch):
    from meg_qc.calculation.metrics import summary_report_GQI as gqi
    first, a1 = _dataset_with_reports(tmp_path, monkeypatch, "ds1")
    second, _a2 = _dataset_with_reports(tmp_path, monkeypatch, "ds2")
    monkeypatch.setattr(qcp, "_tab_content", lambda df, tab: "<p>figures</p>")
    S.summarize(a1)
    (summary,) = [f for f in select(scan(a1), "recording_summary") if f.recording.subject == "01"]
    content = json.loads(summary.path.read_text())
    content["meegqc_version"] = "1.1.2"
    summary.path.write_text(json.dumps(content))
    for analysis in (a1, _a2):
        gqi.generate_gqi_summary(analysis, str(SETTINGS))
    qc = qcp.make_dataset_qc_plots_meg_qc(str(first)).read_text(encoding="utf-8")
    assert "<strong>Versions:</strong> The recordings of this dataset were computed by different" in qc
    assert "Versions:" not in qcp.make_dataset_qc_plots_meg_qc(str(second)).read_text(encoding="utf-8")
    multi_qc = qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)]).read_text(encoding="utf-8")
    assert multi_qc.count("<strong>Versions:</strong>") == 1 and "The recordings of ds1 were computed" in multi_qc
    multi_qa = multi.make_multi_dataset_plots_meg_qc([str(first), str(second)])["meg_report"]
    text = multi_qa.read_text(encoding="utf-8")
    assert text.count("<strong>Versions:</strong>") == 1 and "The recordings of ds1 were computed" in text


@pytest.mark.parametrize("seed", range(6))
def test_the_quantile_is_numpy_s_bit_for_bit(seed):
    """:func:`meg_qc.summaries.nan_quantile` against ``np.nanquantile``:
    every bit of every number (NaN where numpy's is), with NaN, infinities,
    ties, slices without a number, one or two numbers, several quantiles,
    both axes and three dimensions; a -0.0 is left to numpy."""
    import warnings
    rng = np.random.default_rng(seed)

    def bits(x):
        x = np.asarray(x, dtype=float)
        return np.where(np.isnan(x), 0.0, x).view(np.uint64), np.isnan(x)

    for trial in range(150):
        shape = (int(rng.integers(1, 30)), int(rng.integers(1, 20)))
        if trial % 7 == 0:
            shape = shape + (int(rng.integers(1, 5)),)
        a = rng.normal(size=shape) * 10.0 ** rng.integers(-15, 5)
        mode = trial % 6
        if mode in (1, 4):
            a[rng.random(a.shape) < 0.3] = np.nan
        if mode == 2:
            a[rng.random(a.shape) < 0.9] = np.nan
            a[..., 0] = np.nan
        if mode == 3:
            a = np.round(a, 0)
        if mode == 4:
            a[rng.random(a.shape) < 0.1] = np.inf
            a[rng.random(a.shape) < 0.1] = -np.inf
        if mode == 5:
            a[rng.random(a.shape) < 0.2] = -0.0
        for q in (0.0, 0.05, 0.5, 0.95, 0.99, 1.0, [0.05, 0.25, 0.5, 0.75, 0.95]):
            for axis in range(a.ndim):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    expected = np.nanquantile(a, q, axis=axis)
                got = S.nan_quantile(a, q, axis=axis)
                assert got.shape == expected.shape
                for x, y in zip(bits(got), bits(expected)):
                    np.testing.assert_array_equal(x, y, err_msg=f"{shape} q={q} axis={axis} mode={mode}")


def test_a_task_s_maps_keep_each_channel_type_s_epochs(tmp_path):
    """A recording with MAG only (a magnetometer system) and more epochs
    than another with MAG and GRAD: the MAG maps have the longer one's
    epochs, the GRAD maps the other's, as the report had them (the task's
    table goes as far as its longest)."""
    analysis = _analysis(tmp_path / "ds" / "derivatives" / "MEEGqc")
    write_recording(analysis, "sub-01_task-rest_meg.fif", contents(seed=1, n_epochs=4))
    files = contents(seed=2, n_epochs=6)
    for desc in ("STDs", "PtPsManual", "PSDs", "ECGs", "EOGs"):
        files[desc] = files[desc][files[desc]["Type"] == "mag"].reset_index(drop=True)
    for desc in [d for d in files if d.endswith("Grad")]:
        del files[desc]
    write_recording(analysis, "sub-02_task-rest_meg.fif", files)
    S.summarize(analysis)
    assert equality.compare(analysis).differences == []
    acc = dsp.accumulators_of(analysis)[0]
    assert acc["mag"].std_heatmap_variants_by_condition["rest"]["Median"].shape == (len(MAG), 6)
    assert acc["grad"].std_heatmap_variants_by_condition["rest"]["Median"].shape == (len(GRAD), 4)
    combined = dsp._combine_accumulators(acc)
    assert combined.std_heatmap_variants_by_condition["rest"]["Mean"].shape == (len(MAG) + len(GRAD), 6)
    assert dsp._epoch_consistency_notes(combined.std_epochs_by_condition)["rest"].startswith(
        "Epoch counts vary across recordings in this task (4, 6)")


def test_channels_without_positions_keep_their_topography_as_the_report_had_it(tmp_path):
    """EEG recorded without a montage (ds007338, ds007347): every position
    is missing, the third one too; the topographies hold the channels with
    NaN positions, z included (the report's z was never left out: the
    metric tables always hold Sensor_location_2)."""
    analysis = _analysis(tmp_path / "ds" / "derivatives" / "MEEGqc")
    for i in (1, 2):
        write_recording(analysis, f"sub-0{i}_task-rest_eeg.set", contents("eeg", seed=i, positions=False))
    S.summarize(analysis)
    assert equality.compare(analysis).differences == []
    payload = dsp.accumulators_of(analysis)[0]["eeg"].std_topomap_by_condition["rest"]
    assert payload.layout.z is not None and np.isnan(payload.layout.z).all() and payload.layout.names == EEG
