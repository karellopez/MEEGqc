"""A channel type a recording does not have gives no value for that type in
the GQI summaries and tables (M3.1d item 7, 3.1c's defect c): the ECG and
EOG high-correlation counts of magnetometers on a CTF recording were "0
(0.0%)" of 0 channels, so the dataset QC report found magnetometer values
and showed a MAG tab for data without magnetometers. The GQI is computed as
GQI 1 always was (the M4.2 rule): its values are unchanged.

M3.1e, the dataset QC report's views of a channel type: the "Cohort QC
overview" of the EEG view lists the EEG columns (it listed the MEG ones,
3.1d's defect b), and averaging a view's noisy and flat percentages warns no
more for a recording with neither (3.1d's defect d)."""
from __future__ import annotations

import json

import pytest

from meg_qc.calculation.metrics.summary_report_GQI import flatten_summary_metrics
from meg_qc.calculation.metrics import summary_report_GQI as gqi
from meg_qc.outputs import Found, recording_from_raw

NAMES = {"mag": "MEG{:04d}1", "grad": "MEG{:04d}2", "eeg": "EEG{:03d}"}


def _per_type(types, value):
    """A part of a SimpleMetrics file holding ``value`` for each type of
    ``types`` and null for the others, as the calculation writes it."""
    return {t: (value(t) if t in types else None) for t in ("mag", "grad", "eeg")}


def _ranked(types, coefs):
    return _per_type(types, lambda t: {"details": {NAMES[t].format(i): [c, 0.0] for i, c in enumerate(coefs[t])}})


def _metrics(tmp_path, types, *, eog=True):
    """A recording's SimpleMetrics file with values for ``types``; its EOG
    without a reference when ``eog`` is False (no EOG channel)."""
    channels = _per_type(types, lambda t: {"number_of_noisy_ch": 1, "percent_of_noisy_ch": 10.0,
                                           "number_of_flat_ch": 0, "percent_of_flat_ch": 0.0})
    coefs = {"mag": [0.9, 0.1, 0.2, 0.3], "grad": [0.95, 0.85, 0.1, 0.2, 0.3, 0.1], "eeg": [0.1, 0.9]}
    data = {
        "STD": {"STD_all_time_series": channels, "STD_epoch": None},
        "PTP_MANUAL": {"ptp_manual_all": channels, "ptp_manual_epoch": None},
        "PSD": {"PSD_global": _per_type(types, lambda t: {"details": {"50.0": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": 4.0}}})},
        "ECG": {"all_channels_ranked_by_ECG_contamination_level": _ranked(types, coefs),
                "reference_source": "recorded"},
        "EOG": ({"all_channels_ranked_by_EOG_contamination_level": _ranked(types, coefs),
                 "reference_source": "recorded"} if eog else
                {"description": "No EOG channels found in this data set.", "reference_source": "none"}),
        "MUSCLE": {"zscore_thresholds": {"number_muscle_events": 3}, "total_number_of_events": 1000},
    }
    path = tmp_path / f"sub-01_task-rest_{'_'.join(sorted(types))}_desc-SimpleMetrics_meg.json"
    path.write_text(json.dumps(data))
    return Found("simple_metrics", path, path.name, recording_from_raw("sub-01_task-rest_meg.fif"), (),
                 "meegqc", "1.2.0")


def _summaries(found, monkeypatch):
    """The recording's GQI summary, and the summary as made before 3.1d
    (every type counted, as if its types could not be told)."""
    summary = gqi.create_summary_report(found, "s.json")
    with monkeypatch.context() as m:
        m.setattr(gqi, "channel_types_of", lambda data: None)
        before = gqi.create_summary_report(found, "s.json")
    return summary, before


def _rows(summary, section):
    return {row["Sensor Type"]: (row["# |High Correlations| > 0.8"], row["Total Channels"])
            for row in summary[section]}


def test_the_types_a_recording_has_are_those_with_values():
    assert gqi.channel_types_of({"STD": {"STD_all_time_series": _per_type({"grad", "eeg"}, lambda t: {"x": 1})}}) \
        == {"grad", "eeg"}
    # The EOG without a reference says nothing; the other parts do.
    assert gqi.channel_types_of({"EOG": {"description": "none"},
                                 "ECG": {"all_channels_ranked_by_ECG_contamination_level":
                                         _per_type({"mag", "grad"}, lambda t: {"details": {}})}}) == {"mag", "grad"}
    assert gqi.channel_types_of({"MUSCLE": {}, "EOG": {"description": "none"}}) is None


def test_a_recording_without_magnetometers_gives_no_magnetometer_value(tmp_path, monkeypatch):
    """CTF (as MOUS): gradiometers and EEG, no magnetometers, no EOG
    channel. Its magnetometer rows say NA, with 0 channels, and its table no
    value; the types it has are as before, the EOG of 0 channels of a type it
    has too (no reference: a measure it lacks, as before); the GQI the same."""
    summary, before = _summaries(_metrics(tmp_path, {"grad", "eeg"}, eog=False), monkeypatch)
    assert _rows(summary, "ECG_correlation_summary") == {
        "MAGNETOMETERS": ("NA", 0), "GRADIOMETERS": ("2 (33.3%)", 6), "EEG CHANNELS": ("1 (50.0%)", 2)}
    assert _rows(before, "ECG_correlation_summary")["MAGNETOMETERS"] == ("0 (0.0%)", 0)
    assert _rows(summary, "EOG_correlation_summary") == {
        "MAGNETOMETERS": ("NA", 0), "GRADIOMETERS": ("0 (0.0%)", 0), "EEG CHANNELS": ("0 (0.0%)", 0)}
    row = flatten_summary_metrics(summary)
    for metric in ("ECG", "EOG"):
        assert row[f"{metric}_mag_high_corr_num"] is None and row[f"{metric}_mag_high_corr_percentage"] is None
        assert row[f"{metric}_mag_total_channels"] == 0
    assert (row["ECG_grad_high_corr_num"], row["ECG_grad_high_corr_percentage"]) == (2.0, 33.3)
    assert (row["EOG_grad_high_corr_num"], row["EOG_grad_high_corr_percentage"]) == (0.0, 0.0)
    # Every other value as before; the GQI, its measures and penalties the same.
    old = flatten_summary_metrics(before)
    changed = {k for k in row if row[k] != old[k]}
    assert changed == {"ECG_mag_high_corr_num", "ECG_mag_high_corr_percentage",
                       "EOG_mag_high_corr_num", "EOG_mag_high_corr_percentage"}
    for key in ("GQI", "GQI_metrics", "GQI_penalties"):
        assert summary[key] == before[key]
    assert summary["GQI_metrics"]["ecg_pct"] == pytest.approx((0 + 100 / 3 + 50) / 3)  # GQI 1: every type


def test_a_megin_recording_gives_what_it_gave_before(tmp_path, monkeypatch):
    """MEGIN with EEG: every value as before. Without EEG (the fixture's):
    its magnetometers and gradiometers as before, no EEG value."""
    summary, before = _summaries(_metrics(tmp_path, {"mag", "grad", "eeg"}), monkeypatch)
    assert summary == before
    summary, before = _summaries(_metrics(tmp_path, {"mag", "grad"}), monkeypatch)
    for section in ("ECG_correlation_summary", "EOG_correlation_summary"):
        rows, old = _rows(summary, section), _rows(before, section)
        assert rows["MAGNETOMETERS"] == old["MAGNETOMETERS"] == ("1 (25.0%)", 4)
        assert rows["GRADIOMETERS"] == old["GRADIOMETERS"] == ("2 (33.3%)", 6)
        assert rows["EEG CHANNELS"] == ("NA", 0) and old["EEG CHANNELS"] == ("0 (0.0%)", 0)
    for key in ("GQI", "GQI_metrics", "GQI_penalties", "STD_time_series", "PSD_noise_summary"):
        assert summary[key] == before[key]


