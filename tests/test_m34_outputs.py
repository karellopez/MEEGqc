"""What step M3.4 stores, read back: the CTF gradiometers in fT (item B),
the correlation threshold as a setting (item C), the digitization (item E)
and the aperiodic slope (item F) in the recording's and the dataset's
summaries, in the BIDS layout's coordinate system and head shape files, and
what an output written before them says. No test data: synthetic metric
tables, written as the calculation writes them."""
from __future__ import annotations

import configparser
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meg_qc import summaries as S
from meg_qc import summary_freshness
from meg_qc import summary_reading
from meg_qc import summary_recording
from meg_qc.outputs import Analysis, found_for, read, recording_from_raw, scan, select, write
from meg_qc.outputs import kinds as K
from meg_qc.outputs.columns import names as column_names
from meg_qc.outputs.columns import undescribed

REPO = Path(__file__).resolve().parents[1]
SETTINGS = REPO / "meg_qc" / "settings" / "settings.ini"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = _load("test_summaries_for_m34", REPO / "tests" / "test_summaries.py")
tables = _load("recording_tables_for_m34", REPO / "tests" / "fixtures" / "recording_tables.py")

RAW = "sub-01_task-rest_meg.fif"


def _system(files: dict, system: str) -> dict:
    """A recording's results with its tables naming ``system``."""
    out = {}
    for desc, content in files.items():
        if isinstance(content, pd.DataFrame) and "System" in content.columns:
            content = content.assign(System=system)
        out[desc] = content
    return out


def _summarized(root: Path, files: dict, raw: str = RAW, **summarize) -> Analysis:
    analysis = base._analysis(root)
    base.write_recording(analysis, raw, files)
    S.summarize(analysis, **summarize)
    return analysis


def _one(analysis, kind, **params):
    found = select(scan(analysis), kind, **params)
    assert found, kind
    return found[0]


def _table(analysis, kind, **params):
    return read(_one(analysis, kind, **params), verbatim=True)


# --------------------------------------------------------------------------- #
# Item B: axial gradiometers in fT
# --------------------------------------------------------------------------- #
def test_a_ctf_recording_s_gradiometers_are_stored_in_ft_exactly_100_times_the_planar_scaling(tmp_path):
    files = base.contents(seed=5)
    planar = _summarized(tmp_path / "a" / "derivatives" / "MEEGqc", _system(files, "Vectorview"))
    axial = _summarized(tmp_path / "b" / "derivatives" / "MEEGqc", _system(files, "CTF 275"))
    p, a = _table(planar, "channel_summary"), _table(axial, "channel_summary")
    grad, mag = p["type"] == "grad", p["type"] == "mag"
    assert set(p.loc[grad, "units"]) == {"fT/cm"} and set(a.loc[grad, "units"]) == {"fT"}
    for column in ("std_median", "std_mean", "std_q95", "ptp_q95", "ptp_mean", "ptp_q99"):
        ours = a.loc[grad, column].astype(float).to_numpy()
        theirs = p.loc[grad, column].astype(float).to_numpy()
        assert np.allclose(ours, 100.0 * theirs, rtol=1e-14, atol=0)
        assert a.loc[mag, column].tolist() == p.loc[mag, column].tolist()      # byte for byte
    # Everything not an amplitude is the same text, the GQI measures too.
    for column in ("mains_ratio", "ecg_abs_r", "eog_abs_r", "std_noisy_epochs_percent"):
        assert a[column].tolist() == p[column].tolist()
    sp, sa = read(_one(planar, "recording_summary")), read(_one(axial, "recording_summary"))
    assert sp["gqi_measures"] == sa["gqi_measures"]
    assert sp["system"] == "Vectorview" and sa["system"] == "CTF 275"
    assert sa["channel_types"]["grad"]["units"] == "fT" and sa["channel_types"]["mag"]["units"] == "fT"
    assert sa["channel_types"]["grad"]["std_median"] == pytest.approx(100 * sp["channel_types"]["grad"]["std_median"])
    rec = _table(axial, "dataset_recordings", modality="meg")
    assert set(rec["system"]) == {"CTF 275"}
    assert rec.set_index("channel_type").loc["grad", "units"] == "fT"
    matrix = _table(axial, "dataset_matrix", task="rest", matrix="STDs", modality="meg")
    assert set(matrix.loc[matrix["type"] == "grad", "units"]) == {"fT"}
    assert set(matrix.loc[matrix["type"] == "mag", "units"]) == {"fT"}
    channels = _table(axial, "dataset_channels", modality="meg")
    assert set(channels.loc[channels["type"] == "grad", "units"]) == {"fT"}
    epochs = _table(axial, "epoch_summary")
    assert set(epochs.loc[epochs["type"] == "grad", "units"]) == {"fT"}


def test_an_earlier_meegqc_s_ctf_tables_read_as_axial_too(tmp_path):
    files = base.contents(seed=6)
    old = _summarized(tmp_path / "derivatives" / "MEEGqc", _system(files, "CTF"))
    assert set(_table(old, "channel_summary").query("type == 'grad'")["units"]) == {"fT"}


def test_the_dataset_report_s_gradiometers_are_in_ft_for_a_ctf_dataset(tmp_path):
    """The dataset report (and the multi-dataset report, which reads each dataset as it does) gives a CTF dataset's
    axial gradiometers in fT, as its summaries hold them."""
    from meg_qc.report.dataset_measures import FAMILIES, unit_of
    from meg_qc.report.dataset_reading import dataset_data
    files = base.contents(seed=7)
    analysis = _summarized(tmp_path / "derivatives" / "MEEGqc", _system(files, "CTF 275"))
    data = dataset_data(analysis, summary_reading.calculation_inventory(analysis), "meg", "ds")
    assert unit_of(FAMILIES["std"], "grad", data.recordings) == "fT"
    assert unit_of(FAMILIES["std"], "mag", data.recordings) == "fT"


# --------------------------------------------------------------------------- #
# Item C: the correlation threshold
# --------------------------------------------------------------------------- #
def _gqi_settings(text=None):
    from meg_qc.calculation.settings_reading import _SettingsFile, correlation_threshold
    config = _SettingsFile()
    config.read(SETTINGS)
    if text is None:
        config.remove_option("GlobalQualityIndex", "correlation_threshold")
    else:
        config["GlobalQualityIndex"]["correlation_threshold"] = text
    return correlation_threshold(config["GlobalQualityIndex"])


def test_the_threshold_is_a_setting_with_the_value_it_had():
    from meg_qc.calculation.settings_reading import SettingError, get_all_config_params
    assert get_all_config_params(str(SETTINGS))["GlobalQualityIndex"]["correlation_threshold"] == 0.8
    assert _gqi_settings(None) == 0.8 and _gqi_settings("") == 0.8 and _gqi_settings("0.6") == 0.6
    for bad in ("1.5", "-0.1", "high"):
        with pytest.raises(SettingError, match=r"\[GlobalQualityIndex\] correlation_threshold"):
            _gqi_settings(bad)
    text = SETTINGS.read_text(encoding="utf-8")
    assert "# correlation_threshold (float) - A channel counts as highly correlated" in text


def _metrics(rs):
    return {"ECG": {"all_channels_ranked_by_ECG_contamination_level": {
        "mag": {"details": {f"M{k}": [r, 0.0] for k, r in enumerate(rs)}}, "grad": None, "eeg": None}},
        "EOG": {"all_channels_ranked_by_EOG_contamination_level": {
            "mag": {"details": {f"M{k}": [r, 0.0] for k, r in enumerate(rs)}}, "grad": None, "eeg": None}}}


def test_the_threshold_counts_the_channels_the_gqi_and_the_summaries_count():
    rs = [0.95, -0.85, 0.75, 0.55, 0.2]
    assert S.high_correlations(_metrics(rs), "ECG", "all_channels_ranked_by_ECG_contamination_level")[0] == \
        ("mag", 2, 5, 40.0)
    assert S.high_correlations(_metrics(rs), "ECG", "all_channels_ranked_by_ECG_contamination_level", 0.5)[0] == \
        ("mag", 4, 5, 80.0)
    assert S.gqi_measures(_metrics(rs))["ecg_pct"] == pytest.approx(40.0 / 3)
    assert S.gqi_measures(_metrics(rs), 0.5)["eog_pct"] == pytest.approx(80.0 / 3)


def test_a_gqi_attempt_counts_with_its_threshold_and_names_it(tmp_path):
    from meg_qc.calculation.metrics.summary_report_GQI import flatten_summary_metrics
    from meg_qc.calculation.metrics.summary_report_GQI import create_summary_report
    analysis = Analysis(root=tmp_path / "MEEGqc", source=tmp_path / "MEEGqc", dataset=tmp_path)
    rec = recording_from_raw(RAW)
    data = {**_metrics([0.95, -0.85, 0.75, 0.55, 0.2]), "STD": {}, "PSD": {}, "PTP_MANUAL": {}}
    write(analysis, "simple_metrics", data, recording=rec)
    found = found_for(analysis, "simple_metrics", rec)
    default = create_summary_report(found, "x.json", None)
    assert default["ECG_correlation_summary"][0]["# |High Correlations| > 0.8"] == "2 (40.0%)"
    looser = create_summary_report(found, "x.json", {"correlation_threshold": 0.5})
    assert looser["ECG_correlation_summary"][0]["# |High Correlations| > 0.5"] == "4 (80.0%)"
    assert looser["GQI_metrics"]["ecg_pct"] == pytest.approx(80.0 / 3)
    row = flatten_summary_metrics(looser)
    assert row["ECG_mag_high_corr_num"] == 4 and row["ECG_mag_high_corr_percentage"] == 80.0


def test_a_summary_records_the_threshold_its_percents_used(tmp_path):
    files = base.contents(seed=8)
    analysis = base._analysis(tmp_path / "derivatives" / "MEEGqc")
    base.write_recording(analysis, RAW, files)
    record = S.record_of([f for f in scan(analysis).found if f.recording is not None])
    S.write_recording_summaries(record, S.Provenance("x", None, 0.3))
    summary = read(_one(analysis, "recording_summary"))
    assert summary["gqi_measures"]["correlation_threshold"] == 0.3
    simple = files["SimpleMetrics"]
    assert summary["gqi_measures"]["ecg_pct"] == pytest.approx(S.gqi_measures(simple, 0.3)["ecg_pct"])


def test_a_recording_s_threshold_is_read_from_its_settings_snapshot(tmp_path):
    analysis = base._analysis(tmp_path / "derivatives" / "MEEGqc")
    base.write_recording(analysis, RAW, base.contents(seed=9))
    config = configparser.ConfigParser()
    config.read(SETTINGS)
    config["GlobalQualityIndex"]["correlation_threshold"] = "0.65"
    stamp = "Date20261204Time120000"
    import io
    text = io.StringIO()
    config.write(text)
    write(analysis, "used_settings", text.getvalue().encode("utf-8"), stamp=stamp)
    write(analysis, "used_settings_recordings", {f"UsedSettings{stamp}": [RAW]}, stamp=stamp)
    inventory = scan(analysis)
    assert S.provenance_of(inventory, recording_from_raw(RAW)).correlation_threshold == 0.65
    S.summarize(analysis)
    assert read(_one(analysis, "recording_summary"))["gqi_measures"]["correlation_threshold"] == 0.65
    rec = _table(analysis, "dataset_recordings", modality="meg")
    assert set(rec["gqi_correlation_threshold"]) == {"0.65"}


# --------------------------------------------------------------------------- #
# Item F: the slope in the summaries
# --------------------------------------------------------------------------- #
def _with_slope(files: dict) -> dict:
    files = dict(files)
    rows = []
    blocks = {}
    for ch_type, names in (("mag", base.MAG), ("grad", base.GRAD)):
        e = np.linspace(0.8, 1.6, len(names))
        rows += [{"name": n, "type": ch_type, "exponent": x, "offset": -25.0, "r_squared": 0.9 - 0.1 * k,
                  "method": "linear", "fit_low_hz": 0.5, "fit_high_hz": 40.0, "bins": 159}
                 for k, (n, x) in enumerate(zip(names, e))]
        blocks[ch_type] = {"exponent": 1.25, "offset": -25.1, "r_squared": 0.97, "exponent_median": 1.2,
                           "exponent_q25": 1.0, "exponent_q75": 1.4, "poor_fits": 0, "channels_fitted": len(names),
                           "channels": len(names)}
    files["PSDAperiodic"] = pd.DataFrame(rows)
    simple = json.loads(json.dumps(files["SimpleMetrics"]))
    simple["PSD"]["PSD_aperiodic"] = {"description": "d", "settings": {}, "method": "linear", "note": "",
                                      "fit_low_hz": 0.5, "fit_high_hz": 40.0, "bins": 159, **blocks, "eeg": None}
    files["SimpleMetrics"] = simple
    return files


def test_the_slope_reaches_the_recording_and_dataset_summaries(tmp_path):
    analysis = _summarized(tmp_path / "derivatives" / "MEEGqc", _with_slope(base.contents(seed=10)))
    channels = _table(analysis, "channel_summary")
    grad = channels[channels["type"] == "grad"].set_index("name")
    assert grad.loc[base.GRAD[0], "aperiodic_exponent"] == "0.8"
    assert grad.loc[base.GRAD[-1], "aperiodic_r_squared"] == repr(0.9 - 0.1 * 4)
    summary = read(_one(analysis, "recording_summary"))
    mag = summary["channel_types"]["mag"]
    assert (mag["aperiodic_exponent"], mag["aperiodic_r_squared"], mag["aperiodic_method"]) == (1.25, 0.97, "linear")
    assert mag["aperiodic_exponent_q25"] == 1.0 and mag["aperiodic_fit_high_hz"] == 40.0
    rec = _table(analysis, "dataset_recordings", modality="meg").set_index("channel_type")
    assert rec.loc["mag", "aperiodic_exponent"] == "1.25" and rec.loc["grad", "aperiodic_method"] == "linear"
    dataset_channels = _table(analysis, "dataset_channels", modality="meg").set_index("name")
    assert dataset_channels.loc[base.MAG[0], "aperiodic_exponent_mean"] == "0.8"
    assert dataset_channels.loc[base.MAG[0], "aperiodic_exponent_recordings"] == "1"
    view = summary_reading.read_dataset(summary_reading.calculation_inventory(analysis), "meg")
    assert view.recordings["aperiodic_exponent"].dtype == float and set(view.recordings["aperiodic_method"]) == {
        "linear"}


def test_outputs_written_before_say_the_parts_they_lack(tmp_path, capsys):
    from meg_qc.test import run_summarize
    analysis = base._analysis(tmp_path / "ds" / "derivatives" / "MEEGqc")
    base.write_recording(analysis, RAW, base.contents(seed=11))
    done = S.summarize(analysis)
    assert done.absent == (("sub-01_task-rest", ("digitization", "aperiodic slope")),)
    summary = read(_one(analysis, "recording_summary"))
    assert summary["digitization"] is None and "aperiodic_exponent" not in summary["channel_types"]["mag"]
    rec = _table(analysis, "dataset_recordings", modality="meg")
    assert set(rec["aperiodic_exponent"]) == {"n/a"}
    assert run_summarize([str(tmp_path / "ds" / "derivatives" / "MEEGqc"), "--rebuild"]) == 0
    said = capsys.readouterr().out
    assert "1 recording(s) have no digitization, e.g. sub-01_task-rest" in said
    assert "1 recording(s) have no aperiodic slope" in said


def test_summaries_of_the_earlier_form_are_made_again():
    # Form 3 (step 3.4: the system, the aperiodic fit, the digitization); 4 (M4b.0) adds GQI 2's family measures.
    assert summary_recording.SUMMARY_FORMAT == 4


# --------------------------------------------------------------------------- #
# Item E: the digitization in the summaries and the BIDS layout
# --------------------------------------------------------------------------- #
def test_the_digitization_is_counted_in_the_summary(tmp_path):
    files = base.contents(seed=12)
    files["Digitization"] = tables.digitization_table()
    analysis = _summarized(tmp_path / "derivatives" / "MEEGqc", files)
    counted = read(_one(analysis, "recording_summary"))["digitization"]
    assert counted["landmarks"] == {"count": 3, "recording": 3}
    assert counted["head_coils"]["count"] == 3 and counted["head_shape"]["count"] == 4
    assert counted["sensors"]["count"] == 2 and counted["electrodes"] == {"count": 0}
    assert counted["device_to_head"] is True and counted["frames"] == ["head"]


def test_the_new_tables_are_registered_and_described():
    assert K.kind_for_desc("Digitization")[0].name == "digitization"
    assert K.kind_for_desc("PSDAperiodic")[0].name == "psd_aperiodic"
    from meg_qc.calculation.metrics.PSD_meg_qc import SLOPE_COLUMNS
    from meg_qc.calculation.positions import COLUMNS
    assert undescribed("digitization", COLUMNS) == [] and column_names("digitization") == list(COLUMNS)
    assert undescribed("psd_aperiodic", SLOPE_COLUMNS) == [] and column_names("psd_aperiodic") == list(SLOPE_COLUMNS)


def _bids(tmp_path, recording, eeg=False):
    from meg_qc import bids_files as B
    analysis = Analysis(root=tmp_path / "MEEGqc", source=tmp_path / "MEEGqc", dataset=tmp_path, layout="bids")
    founds = tables.write_recording(analysis, recording, digitization=True, eeg=eeg)
    computed = B.Computed(crop_tmin=0.0, muscle_threshold=tables.THRESHOLD,
                          muscle_min_length_good=tables.MIN_LENGTH_GOOD)
    written = B.write_files(analysis, founds, computed, log=lambda line: None)
    return analysis, [Path(p) for p in written]


def test_the_bids_layout_writes_the_coordinate_system_and_the_head_shape(tmp_path):
    rec = recording_from_raw("sub-009_ses-1_task-deduction_run-1_meg.fif")
    analysis, written = _bids(tmp_path, rec)
    names = {p.name for p in written}
    stem = rec.stem
    assert f"{stem}_desc-meegqc_coordsystem.json" in names and f"{stem}_desc-meegqc_headshape.pos" in names
    system = read(found_for(analysis, "bids_coordsystem", rec))
    assert system["MEGCoordinateSystem"] == "ElektaNeuromag" and system["MEGCoordinateUnits"] == "m"
    assert system["AnatomicalLandmarkCoordinates"] == {"NAS": [0.0, 0.1, 0.0], "LPA": [-0.07, 0.0, 0.0],
                                                       "RPA": [0.07, 0.0, 0.0]}
    assert system["HeadCoilCoordinates"]["HPI-2"] == [0.1, 0.05, 0.06]
    assert system["DigitizedHeadPoints"] is True and system["DigitizedLandmarks"] is True
    assert system["DigitizedHeadPointsCoordinateUnits"] == "m"
    from meg_qc.calculation.positions import read_pos
    pos = read_pos(Path(found_for(analysis, "bids_headshape", rec).path), scale=1.0)
    assert np.allclose(pos.points, [[0.01 * k, 0.02, 0.09] for k in range(1, 5)])
    assert np.allclose(pos.landmarks["NAS"], [0.0, 0.1, 0.0]) and set(pos.coils) == {"HPI-1", "HPI-2", "HPI-3"}
    # Every name the layout writes it under is read back as its kind.
    kinds = {f.kind for f in scan(analysis).found}
    assert {"bids_coordsystem", "bids_headshape", "digitization"} <= kinds


def test_an_eeg_recording_gets_its_coordinate_system_and_no_head_shape(tmp_path):
    rec = recording_from_raw("sub-01_task-action_eeg.set")
    analysis, written = _bids(tmp_path, rec, eeg=True)
    names = {p.name for p in written}
    assert f"{rec.stem}_desc-meegqc_coordsystem.json" in names
    assert not any(n.endswith("_headshape.pos") for n in names)
    system = read(found_for(analysis, "bids_coordsystem", rec))
    assert system["EEGCoordinateSystem"] == "ElektaNeuromag" and "MEGCoordinateSystem" not in system


def test_the_meegqc_layout_writes_the_table_and_no_bids_file(tmp_path):
    from meg_qc import bids_files as B
    analysis = Analysis(root=tmp_path / "MEEGqc", source=tmp_path / "MEEGqc", dataset=tmp_path)
    rec = recording_from_raw("sub-009_task-deduction_meg.fif")
    founds = tables.write_recording(analysis, rec, digitization=True)
    assert B.write_files(analysis, founds, B.Computed(0.0, 5.0, 0.2), log=lambda line: None) == []
    assert Path(found_for(analysis, "digitization", rec).path).name == "sub-009_task-deduction_desc-Digitization_meg.tsv"


def test_the_bids_layout_s_bidsignore_lists_head_shape_files_and_the_new_tables():
    from meg_qc.outputs.dataset_files import bidsignore_lines
    lines = bidsignore_lines("bids")
    assert "*_desc-Digitization_*.tsv" in lines or any("Digitization" in line for line in lines)
    assert any("PSDAperiodic" in line for line in lines)
    assert any(line.endswith("_headshape.*") and "task-" in line for line in lines)


def test_a_layout_conversion_says_which_recordings_lack_the_new_parts(tmp_path):
    """Outputs of an earlier MEEGqc (a released form) converted: the summaries
    it writes say how many recordings have no digitization and no slope."""
    from meg_qc.outputs import convert
    trees = _load("convert_trees_for_m34", REPO / "tests" / "fixtures" / "convert_trees.py")
    root = trees.released(trees.dataset(tmp_path) / "derivatives" / "MEEGqc", "1.1.1")
    said = []
    assert convert.convert(root, "bids", say=said.append).status == 0
    text = " ".join(said)
    assert "2 of them with no digitization (computed by an earlier MEEGqc)" in text
    assert summary_freshness.absent_counts((("a", ("digitization",)), ("b", ("digitization", "aperiodic slope")))) == {
        "digitization": 2, "aperiodic slope": 1}
    assert summary_freshness.absent_said((("a", ("aperiodic slope",)),)) == [
        "1 of them with no aperiodic slope (computed by an earlier MEEGqc)"]
