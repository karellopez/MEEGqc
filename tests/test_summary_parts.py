"""The parts of the summaries one at a time (meg_qc.summaries and its
modules summary_*): what each gives for the inputs the synthetic analyses of
tests/test_summaries.py do not reach (a table without a column, a file that
cannot be read, a recording without a task, a channel type absent, numbers
that are all missing). No test data."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meg_qc import summaries as S
from meg_qc import summary_dataset as SD
from meg_qc import summary_freshness as SF
from meg_qc import summary_reading as SRD
from meg_qc import summary_recording as SRC
from meg_qc import summary_records as SR
from meg_qc import summary_tables as ST
from meg_qc import summary_values as SV
from meg_qc.outputs import Analysis, Found, recording_from_raw, scan, select, write

REC = recording_from_raw("sub-01_task-rest_meg.fif")
EEG_REC = recording_from_raw("sub-02_eeg.set")


def _analysis(root: Path) -> Analysis:
    return Analysis(root=root, source=root, dataset=root.parent)


def _missing(kind: str, tmp_path: Path, recording=REC) -> Found:
    """A file of ``kind`` that is not there: reading it fails."""
    return Found(kind, tmp_path / "gone.tsv", "gone.tsv", recording, (), "meegqc", "unreleased")


def _written(analysis: Analysis, kind: str, content, recording=REC, **params) -> Found:
    write(analysis, kind, content, recording=recording, **params)
    (found,) = select(scan(analysis), kind, recording=recording, **params)
    return found


def _meta(**entities) -> SR.RunMeta:
    return SR.RunMeta(run_key="k", **entities)


# --------------------------------------------------------------------------- #
# The numbers and cells (summary_tables)
# --------------------------------------------------------------------------- #
def test_a_profile_over_channels_of_an_epoch_without_a_number_is_nan():
    matrix = np.array([[1.0, np.nan, 3.0], [2.0, np.nan, 5.0], [7.0, np.nan, 4.0]])
    with ST.quiet():
        profile = ST.profile_quantiles(matrix)
    assert profile["top5"][0] == pytest.approx(10.0 / 3) and np.isnan(profile["top5"][1])
    assert profile["top5"][2] == 4.0 and np.isnan(profile["q50"][1]) and profile["q50"][0] == 2.0


def test_a_cell_is_none_for_a_missing_number_and_a_python_number_else():
    assert ST.na(None) is None and ST.na(np.float32("nan")) is None and ST.na(float("inf")) is None
    assert ST.na(np.int64(3)) == 3 and type(ST.na(np.int64(3))) is int
    assert ST.na(np.float64(2.5)) == 2.5 and type(ST.na(np.float64(2.5))) is float
    assert ST.na("text") == "text" and ST.safe_dict(["x"]) == {} and ST.safe_dict({"a": 1}) == {"a": 1}
    frame = ST.table([{"a": None, "b": ""}, {"a": 1.5, "c": "x"}], ["a", "b"])
    assert frame.values.tolist() == [["n/a", "n/a"], [1.5, "n/a"]]


# --------------------------------------------------------------------------- #
# A recording's files and tables (summary_records)
# --------------------------------------------------------------------------- #
def test_a_recording_without_a_task_is_grouped_with_all_recordings():
    assert SR.condition_of(_meta()) == "all recordings"
    assert SR.condition_of(_meta(task="rest")) == "rest"
    assert SR.task_of(SR.RunRecord(_meta())) == "" and SR.task_of(SR.RunRecord(_meta(task="x"))) == "x"


def test_a_table_is_read_as_text_without_an_old_index_column(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    found = _written(analysis, "std_per_channel", pd.DataFrame({"Name": ["A"], "STD all": [1.5]}).set_index("Name"))
    assert list(SR.read_table(found).columns) == ["Name", "STD all"]
    with_index = pd.DataFrame({"Unnamed: 0": [0], "Name": ["A"], "STD all": [1.5]})
    found = _written(analysis, "ptp_per_channel", with_index)
    table = SR.read_table(found)
    assert list(table.columns) == ["Name", "STD all"] and table["STD all"].tolist() == ["1.5"]
    assert SR.read_table(_missing("std_per_channel", tmp_path)) is None


def test_epoch_columns_sort_by_their_number_others_last():
    names = ["STD epoch_10", "STD epoch_2", "STD all", "STD epoch_1"]
    assert sorted(names, key=SR.epoch_column_order) == ["STD epoch_1", "STD epoch_2", "STD epoch_10", "STD all"]
    assert SR.epoch_column_order("STD all") == (10**9, "STD all")


def test_a_table_without_types_or_names_or_places():
    df = pd.DataFrame({"name": ["A", "B"], "Type": ["MAG", "grad"]})
    assert SR.channels_of_type(pd.DataFrame({"Name": ["A"]}), "mag").empty
    assert SR.channels_of_type(df, "mag")["name"].tolist() == ["A"]
    assert SR.find_column(df, ["NAME"]) == "name" and SR.find_column(df, ["x", "y"]) is None
    assert SR.channel_names(pd.DataFrame({"v": [1, 2]}), "eeg") == ["eeg_0", "eeg_1"]
    assert SR.sensor_layout(None) == {} and SR.sensor_layout(df) == {}
    placed = pd.DataFrame({"Name": ["A"], "Type": ["mag"], "x": ["0.5"], "y": ["0.25"]})
    layout = SR.sensor_layout(placed)
    assert list(layout) == ["mag"] and layout["mag"].z is None and layout["mag"].lobes is None
    assert layout["mag"].x.tolist() == [0.5] and layout["mag"].names == ["A"]


def test_an_amplitude_table_gives_its_epochs_or_its_whole_recording_column():
    assert SR.epoch_matrix(None, "STD epoch_", "STD all") == ({}, {})
    whole = pd.DataFrame({"Name": ["A", "B"], "Type": ["mag", "eeg"], "STD all": ["1.0", "x"]})
    matrices, names = SR.epoch_matrix(whole, "STD epoch_", "STD all")
    assert list(matrices) == ["mag", "eeg"] and matrices["mag"].tolist() == [[1.0]]
    assert np.isnan(matrices["eeg"][0, 0]) and names == {"mag": ["A"], "eeg": ["B"]}
    assert SR.epoch_matrix(whole.drop(columns="STD all"), "STD epoch_", "STD all") == ({}, {})
    epochs = pd.DataFrame({"Name": ["A"], "Type": ["grad"], "STD epoch_1": [2.0], "STD epoch_0": [1.0]})
    assert SR.epoch_matrix(epochs, "STD epoch_", "STD all")[0]["grad"].tolist() == [[1.0, 2.0]]


def test_a_spectra_table_gives_its_frequencies_in_order():
    assert SR.psd_matrix(None) == ({}, {})
    assert SR.psd_matrix(pd.DataFrame({"Name": ["A"], "Type": ["mag"]})) == ({}, {})
    df = pd.DataFrame({"Name": ["A"], "Type": ["eeg"], "PSD_Hz_2.0": [4.0], "PSD_Hz_1.0": [3.0],
                       "PSD_Hz_x": [9.0]})
    spectra, names = SR.psd_matrix(df)
    freqs, matrix = spectra["eeg"]
    assert freqs.tolist() == [1.0, 2.0] and matrix.tolist() == [[3.0, 4.0]] and names == {"eeg": ["A"]}


def test_correlations_are_absolute_and_similarity_scores_count_too():
    assert SR.correlation_values(None, "ecg") == ({}, {})
    assert SR.correlation_values(pd.DataFrame({"Type": ["mag"]}), "ecg") == ({}, {})
    df = pd.DataFrame({"Name": ["A", "B"], "Type": ["grad", "grad"], "EOG_similarity_score": ["-0.5", "0.25"]})
    values, names = SR.correlation_values(df, "EOG")
    assert values["grad"].tolist() == [0.5, 0.25] and names == {"grad": ["A", "B"]}


@pytest.mark.parametrize("value, expected", [("Grad", "grad"), ("ECoG", "eeg"), ("seeg", "eeg"), ("ieeg", "eeg"),
                                             ("EEG", "eeg"), ("MAG", "mag"), ("misc", None)])
def test_the_type_the_muscle_scores_were_computed_on(value, expected):
    assert SR.muscle_channel_type(value) == expected


def test_muscle_scores_without_a_type_are_the_modality_s():
    scores = pd.DataFrame({"scores_muscle": ["1.0", "nan", "3.0"]})
    assert {k: v.tolist() for k, v in SR.muscle_scores(scores, EEG_REC).items()} == {"eeg": [1.0, 3.0]}
    assert list(SR.muscle_scores(scores, None)) == ["mag"]
    typed = scores.assign(ch_type=[np.nan, "misc", np.nan])
    assert list(SR.muscle_scores(typed, REC)) == ["mag"]
    assert list(SR.muscle_scores(scores.assign(ch_type=[np.nan] * 3), EEG_REC)) == ["eeg"]
    assert SR.muscle_scores(None, REC) == {} and SR.muscle_scores(pd.DataFrame({"x": [1]}), REC) == {}
    assert SR.muscle_scores(pd.DataFrame({"scores_muscle": ["nan"]}), REC) == {}


def test_muscle_seconds_need_times_and_a_sampling_interval_for_a_duration():
    assert SR.muscle_per_second(None, REC) is None
    assert SR.muscle_per_second(pd.DataFrame({"scores_muscle": [1.0]}), REC) is None
    assert SR.muscle_per_second(pd.DataFrame({"scores_muscle": [1.0], "data_times": ["nan"]}), REC) is None
    one = SR.muscle_per_second(pd.DataFrame({"scores_muscle": [2.0], "data_times": [3.4]}), REC)
    assert (one.first, one.maxima.tolist(), one.ch_type) == (3, [2.0], "mag") and np.isnan(one.duration)
    two = SR.muscle_per_second(pd.DataFrame({"scores_muscle": [2.0, np.nan, 5.0], "data_times": [0.0, 1.5, 2.5]}),
                               EEG_REC)
    assert two.maxima[0] == 2.0 and np.isnan(two.maxima[1]) and two.maxima[2] == 5.0
    assert (two.first, two.duration, two.ch_type) == (0, 3.75, "eeg")


def test_the_aperiodic_fit_per_channel():
    assert SR.aperiodic_channels(None) == {} and SR.aperiodic_channels(pd.DataFrame({"name": ["A"]})) == {}
    df = pd.DataFrame({"name": ["Fz", "Cz"], "type": ["eeg", "eeg"], "exponent": ["1.5", "x"],
                       "r_squared": ["0.9", "0.8"]})
    names, exponents, r2 = SR.aperiodic_channels(df)["eeg"]
    assert names == ["Fz", "Cz"] and exponents[0] == 1.5 and np.isnan(exponents[1]) and r2.tolist() == [0.9, 0.8]


def test_the_system_comes_from_the_sensors_table_when_no_metric_table_names_one(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    channels = pd.DataFrame({"Name": ["Fz"], "Type": ["eeg"], "STD all": [1e-6]})
    record = SR.RunRecord(meta=SR.run_meta(REC), recording=REC)
    record.found["STDs"] = _written(analysis, "std_per_channel", channels)
    record.found["Sensors"] = _written(analysis, "channel_table", channels.assign(System=["EEG"]))
    record.found["PSDAperiodic"] = _written(analysis, "psd_aperiodic", pd.DataFrame(
        {"name": ["Fz"], "type": ["eeg"], "exponent": [1.25], "r_squared": [0.5]}))
    tables = SR.read_recording_tables(record)
    assert tables.system == "EEG" and tables.aperiodic["eeg"][1].tolist() == [1.25]
    assert SR.system_of(None) is None and SR.system_of(pd.DataFrame({"System": ["A", "B"]})) is None


def test_the_rows_of_a_matrix_without_names_are_numbered():
    data = {"mag": np.zeros((2, 3))}
    assert SR.row_names({}, data, "mag") == ["mag_0", "mag_1"]
    assert SR.row_names({"mag": ["A", "B"]}, data, "mag") == ["A", "B"]


# --------------------------------------------------------------------------- #
# What is derived from one recording (summary_values, summaries)
# --------------------------------------------------------------------------- #
def test_the_mains_peak_ratio_without_a_mains_band_or_a_baseline():
    assert SV.mains_peak_ratio(np.zeros((1, 0)), np.array([])) is None
    assert SV.mains_peak_ratio(np.full((2, 3), np.nan), np.array([1.0, 2.0, 3.0])) is None
    low = np.array([[1.0, 5.0, 1.0]])
    assert SV.mains_peak_ratio(low, np.array([10.0, 11.0, 12.0])).tolist() == pytest.approx([5.0])
    high = np.array([[1.0, 9.0, 2.0]])
    ratio = SV.mains_peak_ratio(high, np.array([49.0, 50.0, 51.0]))
    assert ratio.tolist() == pytest.approx([9.0 / 2.0])     # no 1 to 40 Hz baseline: the channel's own median


def test_a_reference_without_its_source_and_agreements_that_cannot_be_read(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    plain = _written(analysis, "ecg_reference", pd.DataFrame({"ECG": [0.1, 0.2]}), source="")
    assert SV.reference_signal_source(plain) == ("n/a", "")
    old = _written(analysis, "eog_reference", pd.DataFrame({"recorded_or_reconstructed": [" recorded ", None]}),
                   source="")
    assert SV.reference_signal_source(old) == ("recorded", "")
    agreed = _written(analysis, "ecg_reference", pd.DataFrame({"agreement_precision": [0.5],
                                                                "agreement_recall": [np.nan]}), source="megnet")
    files = {"ECGchannelmegnet": agreed, "EOGchannelmegnet": _missing("eog_reference", tmp_path),
             "ECGchannelmne": plain, "STDs": plain}
    assert SV.plugin_agreement(files) == ""
    full = _written(analysis, "eog_reference", pd.DataFrame({"agreement_precision": [0.98765],
                                                              "agreement_recall": [0.5]}), source="megnet")
    assert SV.plugin_agreement({"EOGchannelmegnet": full}) == "megnet:EOG:0.9877:0.5000"


def test_head_motion_from_a_table_that_cannot_be_read_or_has_no_displacement(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    assert SV.head_motion_summary(_missing("head_motion", tmp_path)) == {}
    assert SV.head_motion_summary(_written(analysis, "head_motion", pd.DataFrame({"fd": [0.0, 1.0]}))) == {}
    one = SV.head_motion_summary(_written(analysis, "head_motion", pd.DataFrame(
        {"displacement": [0.5], "fd": [0.0], "fd_threshold_mm": [2.0]})))
    assert one["head_max_displacement"] == 0.5 and np.isnan(one["head_fd_mean"])
    assert np.isnan(one["head_fd_percent"]) and np.isnan(one["head_max_rotation"]) and np.isnan(one["head_origin_x"])


def test_values_of_a_type_whose_numbers_are_all_missing_stay_missing():
    row = SV.metric_row(_meta(task="rest"), "mag", {})
    assert SV.muscle_values({"mag": np.array([np.nan])}, "mag", row).size == 0 and np.isnan(row.muscle_mean)
    assert SV.muscle_values({"eeg": np.array([1.0])}, "mag", row) is None
    assert SV.reference_values({"mag": np.array([np.nan])}, "mag", "ecg", row).size == 1
    assert np.isnan(row.ecg_mean_abs_corr) and SV.reference_values({}, "mag", "eog", row) is None
    with ST.quiet():
        a = S.amplitude_values(np.full((2, 3), np.nan), ["A", "B"], "ptp", "mag")
    assert np.isnan([a.central, a.upper_tail, a.mean_of_means, a.median_norm, a.upper_tail_norm]).all()
    tables = SR.RecordingTables(psd_data={"mag": (np.array([10.0, 20.0]), np.array([[np.nan, np.nan]]))})
    with ST.quiet():
        psd = S._psd_values(tables, "mag", row)
    assert psd.names == [] and np.isnan(row.mains_ratio) and np.isnan(row.mains_harmonics_ratio)


def test_a_robust_normalization_of_no_number_and_the_mains_without_a_line():
    assert np.isnan(S.robust_normalize(np.array([np.nan, np.inf]))).all()
    assert S.robust_normalize(np.array([2.0, 2.0, 2.0])).tolist() == [0.0, 0.0, 0.0]
    assert S.mains_frequency(np.array([]), np.array([])) is None
    assert S.mains_frequency(np.array([np.nan]), np.array([1.0])) is None
    assert S.mains_frequency(np.array([10.0, 20.0]), np.array([1.0, 2.0])) is None
    assert S.mains_frequency(np.array([50.0, 60.0]), np.array([1.0, 2.0])) == 60.0
    psd = np.array([[1.0, 2.0, 3.0]])
    freqs = np.array([10.0, 50.0, 100.0])
    mains, harmonics = S.mains_and_harmonics_ratio(psd, np.array([10.0, 20.0, 30.0]))
    assert mains.size == 0 and harmonics.size == 0   # no mains line: the ratio of 50 and 60 Hz, none here
    mains, harmonics = S.mains_and_harmonics_ratio(psd, freqs)
    assert mains.tolist() == [2.0 / 6.0] and harmonics.tolist() == [3.0 / 6.0]
    assert S.mains_and_harmonics_ratio(np.zeros((1, 0)), freqs)[0].size == 0


@pytest.mark.parametrize("freqs, expected", [
    ([], []), ([np.nan, np.nan], []), ([0.0, -1.0], []), ([10.0, 20.0], []), ([45.0, 47.0], []), ([10.0, 55.0], []),
    ([50.0, 100.0, 120.0], [1.0 / 6.0 + 2.0 / 6.0 + 3.0 / 6.0]),
])
def test_the_mains_ratio_needs_a_line_in_the_spectrum(freqs, expected):
    freqs = np.array(freqs, dtype=float)
    psd = np.arange(1.0, freqs.size + 1).reshape(1, -1) if freqs.size else np.zeros((1, 0))
    with ST.quiet():
        assert S.mains_ratio(psd, freqs).tolist() == pytest.approx(expected)


def test_the_gqi_measures_of_a_recording_with_little_computed():
    assert S.gqi_block({}, 0.8) == {}
    measures = S.gqi_measures({"MUSCLE": {"total_number_of_events": 0, "zscore_thresholds":
                                          {"number_muscle_events": 3}}})
    assert measures == {"bad_pct": None, "std_pct": None, "ptp_pct": None, "ecg_pct": None, "eog_pct": None,
                        "muscle_pct": 3.0, "psd_noise_pct": None}
    block = S.gqi_block({"ECG": {"all_channels_ranked_by_ECG_contamination_level": {
        "mag": {"details": {"A": [0.9, 0], "B": [0.85, 0], "C": [0.1, 0]}}}}}, 0.86)
    assert block["ecg_pct"] == pytest.approx(100 / 3 / 3) and block["correlation_threshold"] == 0.86


# --------------------------------------------------------------------------- #
# A recording's summary files (summary_recording)
# --------------------------------------------------------------------------- #
def test_files_that_cannot_be_read_leave_their_part_out(tmp_path):
    record = SR.RunRecord(meta=_meta(task="rest"), recording=REC)
    gone = _missing("simple_metrics", tmp_path)
    assert SRC.sha256_of(None) is None and SRC.sha256_of(gone) is None
    record.files["SimpleMetrics"] = gone
    record.files["EventSummary"] = _missing("event_summary", tmp_path)
    assert SRC.simple_metrics(record) == {} and SRC._onsets(SR.RunRecord(_meta())) == []
    assert SRC._onsets(record) == []
    record.found["NoisyEpochsOnSTDBaseMag"] = _missing("std_noisy_epochs", tmp_path)
    assert SRC.flag_tables(record, "mag") == {}
    assert SRC.digitization_counts(None) is None


def test_a_flag_table_without_epochs_and_one_without_its_percent_row(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    record = SR.RunRecord(meta=_meta(task="rest"), recording=REC)
    record.found["NoisyEpochsOnSTDBaseMag"] = _written(analysis, "std_noisy_epochs", pd.DataFrame(
        {"mean": [1.0]}, index=["A"]), ch="Mag")
    flags = pd.DataFrame({"0": ["True", "False"], "1": ["False", "x"]}, index=["A", "B"])
    record.found["FlatEpochsOnPtPBaseMag"] = _written(analysis, "ptp_flat_epochs", flags, ch="Mag")
    assert SRC.flag_tables(record, "mag") == {"ptp_flat": ({"A": 50.0}, [])}


def test_an_unread_or_unepoched_amplitude_table(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    amplitude = SV.AmplitudeValues(np.ones((1, 1)), ["A"], np.ones(1), np.ones(1), np.ones(1), 1.0, 1.0, 1.0, 0.0,
                                   0.0, {name: np.ones(1) for name in ST.PROFILE_FIELDS})
    values = SV.TypeValues("mag", None, amplitude, None, None, None, None, SV.metric_row(_meta(), "mag", {}))
    record = SR.RunRecord(meta=_meta(), recording=REC)
    assert SRC._not_epoched(record, values) is False
    record.found["PtPsManual"] = _missing("ptp_per_channel", tmp_path)
    assert SRC._not_epoched(record, values) is False
    record.found["PtPsManual"] = _written(analysis, "ptp_per_channel", pd.DataFrame({"Name": ["A"], "PtP all": [1]}))
    assert SRC._not_epoched(record, values) is True
    rows = SRC._epoch_row(values, {"ptp_noisy": ({}, [])}, 0, True, [5.0], "fT")
    assert rows["epoch"] is None and rows["onset"] is None and rows["ptp_q50"] == 1.0
    assert "ptp_noisy_channels_percent" not in rows and "std_q50" not in rows


def test_a_channel_type_with_nothing_to_list_has_no_rows():
    tables = SR.RecordingTables()
    empty = SV.TypeValues("eeg", None, None, None, None, None, None, SV.metric_row(_meta(), "eeg", {}))
    assert SRC._channel_rows(tables, "eeg", empty, {}, "uV") == []
    order, cells = SRC._channel_cells(SR.RecordingTables(ecg_names={"eeg": ["Fz", "Cz"]}), "eeg",
                                      SV.TypeValues("eeg", None, None, None, np.array([0.5]), None, None,
                                                    empty.row))
    assert order == ["Fz", "Cz"] and cells["Fz"] == {"ecg_abs_r": 0.5} and cells["Cz"] == {}
    record = SR.RunRecord(meta=_meta(), recording=REC)
    assert SRC.epoch_summary(record, {"eeg": empty}, {"eeg": {}}) is None


# --------------------------------------------------------------------------- #
# A dataset's summary tables (summary_dataset)
# --------------------------------------------------------------------------- #
def test_a_summary_whose_recording_has_no_table_is_still_the_dataset_s(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    write(analysis, "recording_summary", {"recording": REC.stem}, recording=REC)
    (record,) = SD.summarized_records(scan(analysis), "meg")
    assert record.recording == REC and record.found == {} and "Summary" in record.files
    assert SD.summarized_records(scan(analysis), "eeg") == []


def test_muscle_profiles_without_seconds():
    assert SD.muscle_quantiles([]) is None and SD.muscle_quantiles([np.array([])]) is None
    q = SD.muscle_quantiles([np.array([]), np.array([1.0, 3.0])])
    assert q["x"].tolist() == [0, 1] and q["q50"].tolist() == [1.0, 3.0]
    assert SD.muscle_profile_quantiles([]) is None
    assert SD.muscle_profile_quantiles([(4, np.array([]))]) is None
    record = SR.RunRecord(meta=_meta(task="rest"), recording=REC)
    assert SD.dataset_muscle_profile([record], {}) is None


def test_matrices_of_no_epoch_are_left_out():
    assert SD.pad_matrix(np.ones(3), 2, 2).shape == (2, 2) and np.isnan(SD.pad_matrix(np.ones(3), 2, 2)).all()
    assert SD.matrix_variants({"rest": [np.ones(3), np.zeros((0, 0))]}) == {}
    matrices = SD.TaskMatrices(tasks={"rest": "rest"})
    matrices.aligned[("rest", "STDs", "mag")] = [np.zeros((0, 0))]
    assert matrices.tables() == {}


def test_a_running_mean_without_places_or_with_too_few_channels_is_left_alone():
    payloads, counts = {}, {}
    SD.add_to_topomap_mean(payloads, counts, "rest", None, np.ones(4))
    layout = SR.SensorLayout(x=np.zeros(2), y=np.zeros(2), names=["A", "B"])
    SD.add_to_topomap_mean(payloads, counts, "rest", layout, np.ones(2))
    assert payloads == {} and counts == {}
    placed = SR.SensorLayout(x=np.arange(3.0), y=np.zeros(3), names=["A", "B", "C"])
    SD.add_to_topomap_mean(payloads, counts, "rest", placed, np.array([1.0, np.nan, 3.0]))
    deep = SR.SensorLayout(x=np.arange(3.0), y=np.zeros(3), names=["C", "D", "A"], z=np.array([7.0, 8.0, 9.0]))
    SD.add_to_topomap_mean(payloads, counts, "rest", deep, np.array([5.0, 2.0, 3.0]))
    merged = payloads["rest"]
    assert merged.layout.names == ["A", "B", "C", "D"] and merged.recordings.tolist() == [2.0, 0.0, 2.0, 1.0]
    assert merged.values[0] == 2.0 and np.isnan(merged.values[1]) and merged.values[2:].tolist() == [4.0, 2.0]
    assert np.isnan(merged.layout.z[:3]).all() and merged.layout.z[3] == 8.0
    flat = SR.SensorLayout(x=np.arange(3.0), y=np.zeros(3), names=["E", "A", "B"])
    SD.add_to_topomap_mean(payloads, counts, "rest", flat, np.array([1.0, 1.0, 1.0]))
    assert payloads["rest"].layout.names == ["A", "B", "C", "D", "E"] and np.isnan(payloads["rest"].layout.z[4])


# --------------------------------------------------------------------------- #
# Whether summaries are up to date (summary_freshness), and reading them
# --------------------------------------------------------------------------- #
def test_a_summary_or_index_that_cannot_be_read_is_out_of_date(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    record = SR.RunRecord(meta=_meta(), recording=REC)
    record.files["Summary"] = _missing("recording_summary", tmp_path)
    assert SF.summaries_fresh(record) is False
    write(analysis, "dataset_summary_index", {"modality": "meg"}, modality="meg")
    (index,) = select(scan(analysis), "dataset_summary_index", modality="meg")
    Path(index.path).write_text("{not json", encoding="utf-8")
    assert SF.dataset_stale(scan(analysis), "meg") == "its index cannot be read (JSONDecodeError)"


def test_a_settings_list_that_cannot_be_read_or_names_no_recording(tmp_path):
    listing = Found("used_settings_recordings", tmp_path / "gone.json", "gone.json", None, (), "meegqc", "x")
    assert SF._lists(listing, REC) is False
    assert SF._names("not a bids name.fif", REC) is False
    assert SF._names("sub-01_task-rest_meg.fif", REC) is True
    assert SF._names("sub-01_task-rest_run-01_meg.fif", recording_from_raw("sub-01_task-rest_run-1_meg.fif"))


def test_a_dataset_without_recordings_has_no_provenance_note():
    assert SRD.provenance_note(None) == "" and SRD.provenance_note(pd.DataFrame()) == ""


def test_a_muscle_profile_without_rows_is_none(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    found = _written(analysis, "muscle_profile", pd.DataFrame(columns=["second", "type", "zscore_max"]))
    assert S.read_muscle_profile(found) is None and S.read_muscle_profile(None) is None
    assert S.numbers(pd.DataFrame({"a": ["1"]}), ["a", "b"])["a"].tolist() == [1.0]


def test_the_provenance_of_a_folder_whose_records_cannot_be_read(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    write(analysis, "profile_manifest", {"meg_qc_version": "1.2.0"})
    (manifest,) = select(scan(analysis), "profile_manifest")
    Path(manifest.path).write_text("{", encoding="utf-8")
    assert S.provenance_of(scan(analysis), REC) == S.Provenance(None, None)
    snapshot = Found("used_settings", tmp_path / "gone.ini", "gone.ini", None, (), "meegqc", "x")
    assert S.correlation_threshold_in(snapshot) == S.CORRELATION_THRESHOLD


def test_summaries_that_fail_in_workers_are_made_one_after_the_other(monkeypatch):
    import joblib
    record = SR.RunRecord(meta=_meta(), recording=REC)
    lines = []

    def broken(*_args, **_kwargs):
        raise RuntimeError("the pool died")
    monkeypatch.setattr(joblib, "Parallel", broken)
    monkeypatch.setattr(S, "_summarize_recording", lambda record, provenance: ([Path(record.recording.stem)], None))
    done = S._summarized_in_workers([(record, None), (record, None)], 2, lines.append)
    assert done == [([Path(REC.stem)], None)] * 2
    assert lines == ["___MEGqc___: Summarizing in 2 workers failed (RuntimeError: the pool died); summarizing one "
                     "recording after the other."]


def test_a_recording_whose_provenance_cannot_be_read_is_said_and_left_out(monkeypatch):
    def unreadable(inventory, recording):
        raise OSError("disk")
    monkeypatch.setattr(S, "provenance_of", unreadable)
    record = SR.RunRecord(meta=_meta(), recording=REC)
    lines = []
    work, failed = S._work({"a": record}, None, {}, True, lines.append)
    assert work == [] and failed == [(REC.stem, "OSError: disk")]
    assert lines == [f"___MEGqc___: The summaries of {REC.stem} could not be made: OSError: disk"]
    known = S.Provenance("1.0", None)
    assert S._work({"a": record}, None, {REC.stem: known}, True, lines.append) == ([(record, known)], [])


def test_a_summary_kind_a_recording_no_longer_has_is_removed(tmp_path, monkeypatch):
    analysis = _analysis(tmp_path / "MEEGqc")
    anchor = _written(analysis, "simple_metrics", {"STD": {}})
    old = _written(analysis, "muscle_profile", pd.DataFrame({"second": [0], "type": ["mag"], "zscore_max": [1.0]}))
    record = SR.RunRecord(meta=_meta(), recording=REC, files={"SimpleMetrics": anchor, "MuscleProfile": old},
                          found={})
    monkeypatch.setattr(S, "recording_summaries", lambda record, provenance: {"recording_summary": {"a": 1}})
    written = S.write_recording_summaries(record, S.Provenance(None, None))
    assert len(written) == 1 and Path(written[0]).name.endswith("_desc-Summary_meg.json")
    assert json.loads(Path(written[0]).read_text(encoding="utf-8")) == {"a": 1}
    assert not Path(old.path).exists()


def test_parts_of_a_summary_without_their_data(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    assert SRC.digitization_counts(_written(analysis, "digitization", pd.DataFrame({"frame": ["head"]}))) is None
    record = SR.RunRecord(meta=_meta(task="rest"), recording=REC)
    assert SD.dataset_muscle_profile([record], {SR.record_key(REC): ("mag", 0, np.array([]))}) is None
    amplitude = SV.AmplitudeValues(np.ones((2, 1)), ["A", "B"], np.array([1.0, 2.0]), np.ones(2), np.ones(2), 1.0,
                                   1.0, 1.0, 0.0, 0.0, {name: np.ones(1) for name in ST.PROFILE_FIELDS})
    values = SV.TypeValues("mag", amplitude, None, None, None, None, None, SV.metric_row(_meta(), "mag", {}))
    rows = SRC._channel_rows(SR.RecordingTables(), "mag", values, {"std_noisy": ({"B": 25.0}, [])}, "fT")
    assert [(r["name"], r.get("std_noisy_epochs_percent")) for r in rows] == [("A", None), ("B", 25.0)]
    assert rows[0]["lobe"] is None and rows[0]["x"] is None and rows[1]["std_median"] == 2.0


# --------------------------------------------------------------------------- #
# What mutation testing found untested on the refactored parts (Q2a)
# --------------------------------------------------------------------------- #
def test_dataset_recordings_take_each_recording_s_events_and_entities():
    summary = {"recording": "sub-01_task-x_acq-a_meg", "entities": {"sub": "01", "task": "x", "acq": "a"},
               "ecg": {"n_events": 12.0, "events_rate_per_min": 90.0}, "eog": {"n_events": 4.0},
               "muscle": {"n_events": 2}, "channel_types": {"mag": {"units": "fT", "metrics": ["std"]}}}
    (row,) = SD.dataset_recordings([summary]).to_dict("records")
    assert (row["ecg_n_events"], row["ecg_events_rate_per_min"], row["eog_n_events"],
            row["eog_events_rate_per_min"], row["muscle_n_events"]) == (12.0, 90.0, 4.0, "n/a", 2)
    assert (row["subject"], row["condition"], row["acquisition"], row["session"], row["metrics"]) == (
        "01", "a", "a", "n/a", "std")
    (bare,) = SD.dataset_recordings([{"recording": "r", "muscle": None,
                                      "channel_types": {"eeg": {}}}]).to_dict("records")
    assert (bare["muscle_n_events"], bare["subject"], bare["condition"]) == ("n/a", "n/a", "n/a")


def test_a_summary_s_muscle_block_and_duration():
    seconds = SR.MuscleSeconds("grad", 0, np.array([1.0, 2.0, 3.0]), 2.5)
    simple = {"MUSCLE": {"zscore_thresholds": {"number_muscle_events": 5}}}
    assert SRC._muscle_block(seconds, simple) == {"channel_type": "grad", "seconds": 3, "n_events": 5}
    assert SRC._muscle_block(None, {}) == {"channel_type": None, "seconds": None, "n_events": None}
    record = SR.RunRecord(meta=_meta(task="rest"), recording=REC)
    provenance = S.Provenance("1.0", "abc")
    content = SRC.summary_content(record, SR.RecordingTables(muscle_seconds=seconds), {}, {}, provenance, simple)
    assert content["duration_s"] == 2.5 and content["muscle"]["seconds"] == 3
    assert SRC.summary_content(record, SR.RecordingTables(), {}, {}, provenance, {})["duration_s"] is None


def test_a_summary_keeps_the_aperiodic_fit_s_band():
    simple = {"PSD": {"PSD_aperiodic": {"method": "line", "fit_low_hz": 2.0, "fit_high_hz": 40.0,
                                        "mag": {"exponent": 1.5, "channels_fitted": 3}}}}
    values = SRC.aperiodic_values(simple, "mag")
    assert (values["aperiodic_method"], values["aperiodic_fit_low_hz"], values["aperiodic_fit_high_hz"],
            values["aperiodic_exponent"], values["aperiodic_channels_fitted"], values["aperiodic_offset"]) == (
        "line", 2.0, 40.0, 1.5, 3, None)
    assert SRC.aperiodic_values(simple, "eeg") == {}


def test_each_metric_fills_its_own_values_of_a_recording_s_row():
    rng = np.random.default_rng(3)
    std, ptp = rng.uniform(1, 2, (3, 4)) * 1e-12, rng.uniform(5, 9, (3, 4)) * 1e-12
    tables = SR.RecordingTables(std_data={"mag": std}, ptp_data={"mag": ptp}, ecg_raw_data={"mag": np.array([0.2, 0.4])},
                                eog_raw_data={"mag": np.array([0.6, 0.8])})
    record = SR.RunRecord(meta=_meta(task="rest"), recording=REC)
    with ST.quiet():
        values = S.type_values(record, tables, "mag", {})
    expected_ptp = S.amplitude_values(ptp, ["mag_0", "mag_1", "mag_2"], "ptp", "mag")
    expected_std = S.amplitude_values(std, ["mag_0", "mag_1", "mag_2"], "std", "mag")
    row = values.row
    assert row.channel_type == "mag" and values.ptp.names == ["mag_0", "mag_1", "mag_2"]
    for prefix, a in (("std", expected_std), ("ptp", expected_ptp)):
        assert (getattr(row, f"{prefix}_median"), getattr(row, f"{prefix}_upper_tail"), getattr(row, f"{prefix}_mean"),
                getattr(row, f"{prefix}_median_norm"), getattr(row, f"{prefix}_upper_tail_norm")) == (
            a.central, a.upper_tail, a.mean_of_means, a.median_norm, a.upper_tail_norm)
    assert row.ecg_mean_abs_corr == pytest.approx(0.3) and row.ecg_p95_abs_corr == pytest.approx(0.39)
    assert row.eog_mean_abs_corr == pytest.approx(0.7) and row.eog_p95_abs_corr == pytest.approx(0.79)
    assert values.ecg.dtype == float and values.eog.tolist() == [0.6, 0.8]


def test_the_channel_types_a_recording_has_from_any_part_holding_them():
    assert S.channel_types_of({}) is None
    assert S.channel_types_of({"STD": {"STD_epoch": {"mag": {"x": 1}, "grad": None}}}) == {"mag"}
    assert S.channel_types_of({"ECG": {"all_channels_ranked_by_ECG_contamination_level": {"eeg": {"d": 1}}}}) == {"eeg"}


def test_a_dataset_channel_without_pooled_numbers_has_no_quantiles_and_the_type_s_units():
    means = SD._ChannelMeans(tasks={"rest": "rest"})
    layout = SR.SensorLayout(x=np.arange(3.0), y=np.zeros(3), names=["A", "B", "C"])
    SD.add_to_topomap_mean(means.payloads[("rest", "mag", "std_median")], means.counts[("rest", "mag", "std_median")],
                           "rest", layout, np.array([1.0, 2.0, 3.0]))
    means.pooled[("rest", "mag", "std_median", "A")] += [1.0, 3.0]
    rows = means.rows("rest", "mag")
    assert [r["units"] for r in rows] == ["fT"] * 3
    assert rows[0]["std_median_q50"] == 2.0 and rows[0]["std_median_q05"] == pytest.approx(1.1)
    assert rows[1]["std_median_q50"] is None and rows[1]["std_median_recordings"] == 1


def test_a_dataset_skips_a_recording_without_a_channel_table_or_metrics():
    record = SR.RunRecord(meta=_meta(task="rest"), recording=REC)
    key = SR.record_key(REC)
    assert SD.dataset_channels([record], {key: pd.DataFrame()}, {}) is None
    part = pd.DataFrame({"name": ["A", "B", "C"], "type": ["mag"] * 3, "x": [0.0, 1.0, 2.0], "y": [0.0] * 3,
                         "z": [0.0] * 3, "units": ["fT"] * 3, "std_median": [1.0, 2.0, 3.0]})
    assert SD.dataset_channels([record], {key: part}, {}) is None          # no metric with values: no mean
    table = SD.dataset_channels([record], {key: part}, {key: {"mag": ["std"]}})
    assert table["std_median_mean"].tolist() == [1.0, 2.0, 3.0] and table["task"].tolist() == ["rest"] * 3


def test_the_dataset_index_names_each_recording_s_version_and_the_summary_its_reader(tmp_path):
    record = SR.RunRecord(meta=_meta(task="rest"), recording=REC)
    index = S._summary_index(scan(_analysis(tmp_path / "M")), [record], [{"meegqc_version": "1.2.0",
                                                                       "settings_sha256": "s"}], "meg", [("x", ())])
    assert index["recordings"][0]["meegqc_version"] == "1.2.0" and index["meegqc_versions"] == ["1.2.0"]
    assert index["modality"] == "meg" and index["files"] == [{"kind": "x"}]
    assert set(index["recordings"][0]["sources"]) == set(SD._DATASET_SOURCES)


def test_summarize_hands_its_log_and_its_rebuild_on(monkeypatch, tmp_path):
    analysis = _analysis(tmp_path / "M")
    seen = {}
    monkeypatch.setattr(S, "_work", lambda records, inventory, known, rebuild, log: seen.update(work=(rebuild, log))
                        or ([], []))
    monkeypatch.setattr(S, "_dataset_summaries_due", lambda a, inventory, rebuild: seen.update(due=(a, rebuild))
                        or ([], []))
    lines = []
    done = S.summarize(analysis, rebuild=True, log=lines.append)
    assert done.analysis == analysis and seen == {"work": (True, lines.append), "due": (analysis, True)}


def test_a_table_has_its_columns_in_order_even_without_rows():
    assert list(ST.table([], ["b", "a"]).columns) == ["b", "a"]
    assert list(ST.table([{"a": 1, "b": 2}], ["b", "a"]).columns) == ["b", "a"]
