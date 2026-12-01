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
import re

import pandas as pd
import pytest

from meg_qc.calculation.meg_qc_pipeline import flatten_summary_metrics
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


def _qc_table(tmp_path, types_per_recording):
    rows = []
    for i, types in enumerate(types_per_recording):
        (tmp_path / f"r{i}").mkdir(parents=True)
        found = _metrics(tmp_path / f"r{i}", types)
        row = {"task": "rest", "session": "", "subject": f"sub-{i:02d}", "dataset": "ds"}
        row.update(flatten_summary_metrics(gqi.create_summary_report(found, "s.json")))
        row["modality"] = "meg"
        rows.append(row)
    from meg_qc.plotting import meg_qc_dataset_qc_plots as qc
    return qc._prepare_table(pd.DataFrame(rows))  # as the report reads a GQI table


def _top_tabs(page: str):
    """The page's top tabs, its Settings tab left out."""
    tabs = re.findall(r"<button class='tab-btn[^']*' data-target='qc-top-tab-\d+'>([^<]*)</button>", page)
    assert tabs[-1] == "Settings"
    return tabs[:-1]


def test_the_qc_report_shows_no_mag_tab_for_data_without_magnetometers(tmp_path):
    from meg_qc.plotting import meg_qc_dataset_qc_plots as qc
    meg_tabs = ["Combined (mag+grad)", "MAG", "GRAD"]
    ctf = _qc_table(tmp_path / "ctf", [{"grad", "eeg"}, {"grad", "eeg"}])
    page = qc._build_report_html("ds", ctf, [], "1", {}, {}, allowed_tabs=meg_tabs)
    assert _top_tabs(page) == ["Combined (mag+grad)", "GRAD"]
    megin = _qc_table(tmp_path / "megin", [{"mag", "grad"}, {"mag", "grad"}])
    page = qc._build_report_html("ds", megin, [], "1", {}, {}, allowed_tabs=meg_tabs)
    assert _top_tabs(page) == meg_tabs
    # A table of an earlier attempt, written with the magnetometers' zeros: the MAG tab, as before.
    earlier = ctf.copy()
    for metric in ("ECG", "EOG"):
        earlier[f"{metric}_mag_high_corr_num"] = 0.0
        earlier[f"{metric}_mag_high_corr_percentage"] = 0.0
    assert [tab for tab in meg_tabs if qc._tab_has_data(earlier, tab)] == meg_tabs
    assert [tab for tab in meg_tabs if qc._tab_has_data(ctf, tab)] == ["Combined (mag+grad)", "GRAD"]
    # No tab with values: every tab asked for, as before.
    assert _top_tabs(qc._build_report_html("ds", ctf, [], "1", {}, {}, allowed_tabs=["MAG"])) == ["MAG"]


def test_the_subject_report_shows_no_count_for_a_type_the_recording_lacks():
    """The subject report's ECG and EOG summary from the GQI table's row:
    the table's own missing mark ("-") where the row holds no count (it
    wrote " (%)" for an empty cell); a count as before."""
    from meg_qc.plotting import meg_qc_plots
    row = {"attempt": 1, "task": "rest", "ECG_mag_high_corr_num": "", "ECG_mag_high_corr_percentage": "",
           "ECG_grad_high_corr_num": "2.0", "ECG_grad_high_corr_percentage": "33.3",
           "ECG_eeg_high_corr_num": "0.0", "ECG_eeg_high_corr_percentage": "0.0"}
    html = meg_qc_plots._build_ecg_eog_affected_summary(metric="ecg", run_label="rest", gqi_rows=[row])
    cells = dict(re.findall(r"<td>([^<]*)</td><td>([^<]*)</td>", html))
    assert cells["MAG affected channels"] == "-"
    assert cells["GRAD affected channels"] == "2.0 (33.3%)" and cells["EEG affected channels"] == "0.0 (0.0%)"


def _availability(content: str):
    """The columns of a view's Cohort QC overview (its column availability
    table): name, available, missing."""
    table = content.split("<h3>Column availability</h3>", 1)[1].split("</table>", 1)[0]
    return re.findall(r"<tr><td>([^<]*)</td><td>(\d+)</td><td>(\d+)</td></tr>", table)


def test_each_view_s_overview_lists_the_columns_of_its_own_channel_types(tmp_path, monkeypatch):
    """The EEG view its EEG columns and those of every type, never a MEG
    one; the MEG views (combined, MAG, GRAD) what they listed before: the
    magnetometers' and gradiometers' columns and those of every type. (The
    view's figures are not drawn: they list no column.)"""
    from meg_qc.plotting import meg_qc_dataset_qc_plots as qc
    monkeypatch.setattr(qc, "_metric_tab_content", lambda *args, **kwargs: "")
    monkeypatch.setattr(qc, "_build_summary_distributions_section_qc", lambda *args, **kwargs: "")
    every_type = {c for specs in qc.COMPONENTS.values() for spec in specs for c in [spec.global_col] if c}
    before = sorted({c for specs in qc.COMPONENTS.values() for spec in specs
                     for c in (spec.mag_col, spec.grad_col, spec.global_col) if c})
    eeg = _qc_table(tmp_path / "eeg", [{"eeg"}, {"eeg"}])
    eeg["modality"] = "eeg"
    listed = _availability(qc._tab_content(eeg, "EEG"))
    names = [name for name, _, _ in listed]
    assert names == sorted(names)
    assert set(names) == {s.eeg_col for specs in qc.COMPONENTS.values() for s in specs if s.eeg_col} | every_type
    assert not [n for n in names if "_mag_" in n or "_grad_" in n]
    available = {name: int(n) for name, n, _ in listed}
    assert available["STD_ts_noisy_channels_eeg_percentage"] == 2 and available["ECG_eeg_high_corr_percentage"] == 2
    megin = _qc_table(tmp_path / "megin", [{"mag", "grad"}, {"mag", "grad"}])
    for tab in ("Combined (mag+grad)", "MAG", "GRAD"):
        assert [name for name, _, _ in _availability(qc._tab_content(megin, tab))] == before, tab


def test_averaging_noisy_and_flat_percentages_warns_no_more_and_gives_the_same_values(tmp_path):
    """A recording with neither noisy nor flat percentages in a view (the
    MAG view of CTF data): numpy's "Mean of empty slice" before; now the
    same values (NaN there) without a warning."""
    import warnings

    import numpy as np

    from meg_qc.plotting import meg_qc_dataset_qc_plots as qc
    ctf = _qc_table(tmp_path / "ctf", [{"grad", "eeg"}, {"grad", "eeg"}])
    megin = _qc_table(tmp_path / "megin", [{"mag", "grad"}, {"mag", "grad"}])
    for table, view in ((ctf, "mag"), (ctf, "grad"), (megin, "mag"), (megin, "combined")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            components = dict((name, frame) for name, _, frame in qc._summary_distribution_components(table, view))
        for name, metric in (("STD", "STD"), ("PtP", "PtP")):
            noisy = qc._series_for_component(table, qc.COMPONENTS[metric][0], view)
            flat = qc._series_for_component(table, qc.COMPONENTS[metric][1], view)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                means = np.nanmean(np.column_stack([noisy.to_numpy(dtype=float), flat.to_numpy(dtype=float)]), axis=1)
            expected = qc._summary_component_frame(table, pd.Series(means, index=table.index))
            assert components[name].equals(expected), (view, name)
    values = pd.Series([1.0, float("nan"), float("nan"), float("inf"), 0.1]), pd.Series([2.0, 3.0] + [float("nan")] * 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = qc._row_means(*values).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expected = np.nanmean(np.column_stack([v.to_numpy() for v in values]), axis=1)
    assert got.tobytes() == expected.tobytes()
