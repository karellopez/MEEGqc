"""The GQI says where each recording's ECG and EOG references came from, and
can leave the ones that were not recorded out."""
import json

import pytest

from meg_qc.calculation.metrics import summary_report_GQI as gqi
from meg_qc.calculation.metrics.summary_report_GQI import flatten_summary_metrics
from meg_qc.outputs import Found, recording_from_raw


def _ranked(kind, coefs):
    chans = {f"MEG{i:04d}": [c, 0.0] for i, c in enumerate(coefs)}
    return {f"all_channels_ranked_by_{kind}_contamination_level": {"mag": chans}}


def _metrics(tmp_path, ecg_source=None, eog_source="recorded"):
    data = {
        "STD": {"STD_all_time_series": {"mag": {"percent_of_noisy_ch": 10.0, "percent_of_flat_ch": 0.0}}},
        "PTP_MANUAL": {"ptp_manual_all": {"mag": {"percent_of_noisy_ch": 10.0, "percent_of_flat_ch": 0.0}}},
        "PSD": {"PSD_global": {"mag": {"details": {"50.0": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": 5.0}}}}},
        "ECG": dict(_ranked("ECG", [0.9, 0.95, 0.1, 0.2]), description="ECG"),
        "EOG": dict(_ranked("EOG", [0.1, 0.2, 0.3, 0.1]), description="EOG"),
        "MUSCLE": {},
    }
    if ecg_source:
        data["ECG"]["reference_source"] = ecg_source
    if eog_source:
        data["EOG"]["reference_source"] = eog_source
    path = tmp_path / "sub-01_task-rest_desc-SimpleMetrics_meg.json"
    path.write_text(json.dumps(data))
    # As a scan of the folder finds it: what the GQI reads through.
    return Found("simple_metrics", path, path.name, recording_from_raw("sub-01_task-rest_meg.fif"), (),
                 "meegqc", "1.1.1")


def _summary(tmp_path, path, exclude):
    return gqi.create_summary_report(path, f"summary_{exclude}.json",
                                     {"compute_gqi": True, "include_ecg_eog": True,
                                      "exclude_synthetic_references": exclude,
                                      "ch": {"start": 0, "end": 100, "weight": 0.35},
                                      "corr": {"start": 0, "end": 100, "weight": 0.3},
                                      "mus": {"start": 0, "end": 100, "weight": 0.2},
                                      "psd": {"start": 0, "end": 100, "weight": 0.15}})


def test_the_source_the_metric_recorded_is_used(tmp_path):
    path = _metrics(tmp_path, ecg_source="megnet")
    data = json.loads(path.path.read_text())
    assert gqi.reference_source(path, "ECG", data) == "megnet"
    assert gqi.reference_source(path, "EOG", data) == "recorded"


def test_older_outputs_take_the_source_from_the_reference_table(tmp_path):
    path = _metrics(tmp_path, ecg_source=None)
    (tmp_path / "sub-01_task-rest_desc-ECGchannel_meg.tsv").write_text(
        "ECG063\tsignal_source\n0.1\tmne_reconstructed\n0.2\t\n")
    assert gqi.reference_source(path, "ECG", json.loads(path.path.read_text())) == "mne_reconstructed"


def test_a_source_nobody_recorded_is_unknown(tmp_path):
    path = _metrics(tmp_path, ecg_source=None)
    assert gqi.reference_source(path, "ECG", json.loads(path.path.read_text())) == "unknown"


@pytest.mark.parametrize("source, synthetic", [("recorded", False), ("mne_reconstructed", True),
                                               ("megnet", True), ("none", False), ("unknown", False)])
def test_what_counts_as_synthetic(source, synthetic):
    assert gqi.is_synthetic(source) is synthetic


def test_the_tables_say_where_the_references_came_from(tmp_path):
    summary = _summary(tmp_path, _metrics(tmp_path, ecg_source="megnet"), exclude=False)
    row = flatten_summary_metrics(summary)
    assert row["ecg_signal_source"] == "megnet" and row["eog_signal_source"] == "recorded"
    assert row["ecg_left_out_of_gqi"] is False and row["eog_left_out_of_gqi"] is False


def test_a_synthetic_reference_can_be_left_out(tmp_path):
    path = _metrics(tmp_path, ecg_source="megnet")
    kept = _summary(tmp_path, path, exclude=False)
    left = _summary(tmp_path, path, exclude=True)
    assert left["references"]["ecg_left_out_of_gqi"] is True
    assert left["references"]["eog_left_out_of_gqi"] is False
    # Left out, the ECG part has no weight: the other parts (weights
    # normalized again) make the GQI, so it changes.
    assert kept["GQI"] is not None and left["GQI"] is not None
    assert left["GQI"] != kept["GQI"]


def test_a_recorded_reference_is_never_left_out(tmp_path):
    path = _metrics(tmp_path, ecg_source="recorded")
    assert _summary(tmp_path, path, exclude=False)["GQI"] == _summary(tmp_path, path, exclude=True)["GQI"]
