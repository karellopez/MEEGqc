"""The calculation fixes of decision 20 (step C), each against MNE or numpy
directly where it computes a value:

* C.1 a file's unapplied projectors: applied by no measure by default (the
  per-epoch values and the EOG epochs applied them, nothing else did), applied
  to the data before every measure with ``[GENERAL] apply_projectors``;
* C.2 a MEG recording's EEG channels filtered like an EEG recording's;
* C.3 channels channels.tsv types ``n/a``: the file's type, else their names;
* C.5 a typical amplitude no sensor can record, warned about, never rescaled;
* C.6 the cHPI coils' sines removed before the filters (MNE's filter_chpi);
* C.7 the mean heartbeat and blink from whole windows only;
* C.8 the EEG file of the glob fallback by a stated order, whatever the hash seed;
* C.10 an EEG recording's noisy ECG not reconstructed (MNE cannot), the
  by-name ECG of an EEG recording (``use_method`` was unbound), a CTF header
  cut short said in a sentence.

C.4 (the slope's spectrum kept) is in test_aperiodic.py, C.9 (``run-1``
named ``run-01`` by the conversion) in test_convert_layout.py.
"""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mne.io.constants import FIFF

from meg_qc.calculation import channel_types as ct
from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.calculation import preparation as prep
from meg_qc.calculation import references
from meg_qc.calculation.metrics import ECG_EOG_meg_qc as ee
from meg_qc.calculation.metrics import ECG_EOG_references as refs
from meg_qc.outputs import Analysis, recording_from_raw
from meg_qc.calculation import filtering as calc_filtering
from meg_qc.calculation import loading
from meg_qc.calculation import settings_reading

mne = pytest.importorskip("mne")

SETTINGS = str(files("meg_qc") / "settings" / "settings.ini")
SFREQ = 250.0


def _settings(**default):
    params = settings_reading.get_all_config_params(SETTINGS)
    params["default"].update(default)
    return params


def _projector(names, vector):
    data = np.asarray(vector, dtype=float)[None, :]
    return mne.Projection(data=dict(nrow=1, ncol=len(names), row_names=None, col_names=list(names),
                                    data=data / np.linalg.norm(data)), kind=1, desc="empty room PCA-v1",
                          active=False)


def _meg_eeg(seconds=20.0, eeg=True, stim=True, projector=True, seed=0):
    """Two magnetometers, two gradiometers, two EEG channels and a stimulus
    channel with an event every second; the magnetometers share a signal an
    inactive projector removes."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SFREQ)
    names = ["MEG0111", "MEG0121", "MEG0112", "MEG0113"] + (["EEG001", "EEG002"] if eeg else [])
    types = ["mag", "mag", "grad", "grad"] + (["eeg", "eeg"] if eeg else [])
    common = rng.standard_normal(n)
    data = [1e-12 * (common + 0.3 * rng.standard_normal(n)) for _ in range(2)]
    data += [1e-11 * rng.standard_normal(n) for _ in range(2)]
    # EEG with a slow drift the high-pass removes.
    data += [1e-5 * rng.standard_normal(n) + 1e-4 * np.linspace(0, 1, n) for _ in range(2)] if eeg else []
    if stim:
        names, types = names + ["STI101"], types + ["stim"]
        trigger = np.zeros(n)
        trigger[int(SFREQ)::int(SFREQ)] = 1
        data.append(trigger)
    info = mne.create_info(names, SFREQ, types)
    for ch in info["chs"]:
        if ch["kind"] == 1:
            ch["coil_type"] = 3012 if ch["unit"] == 201 else 3022
            ch["loc"][3:12] = np.eye(3).ravel()
    raw = mne.io.RawArray(np.asarray(data), info, verbose=False)
    if projector:
        raw.add_proj([_projector(["MEG0111", "MEG0121"], [1.0, 1.0])], verbose=False)
    return raw


def _saved(raw, folder: Path, datatype="meg", name="sub-01_task-rest") -> str:
    path = folder / "ds" / "sub-01" / datatype / f"{name}_{datatype}.fif"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.save(path, overwrite=True, verbose=False)
    return str(path)


def _process(path, tmp_path, params):
    out = tmp_path / "derivatives"
    return imq.initial_processing(
        default_settings=params["default"], filtering_settings=dict(params["Filtering"]),
        epoching_params=params["Epoching"], file_path=path,
        analysis=Analysis(root=out, source=out, dataset=out.parent), recording=recording_from_raw(path),
        eeg_settings=params.get("EEG_settings"), drift_settings=params.get("Drift"))


def _projected(data):
    """``data`` (magnetometer rows) with the test projector applied, by numpy."""
    u = np.array([1.0, 1.0]) / np.sqrt(2)
    return data - np.outer(u, u) @ data


# --------------------------------------------------------------------------- #
# C.1 projectors
# --------------------------------------------------------------------------- #
def test_the_projectors_setting_is_off_by_default_and_read_from_general(tmp_path):
    assert settings_reading.get_all_config_params(SETTINGS)["default"]["apply_projectors"] is False
    text = Path(SETTINGS).read_text(encoding="utf-8")
    older = tmp_path / "old.ini"
    older.write_text(text.replace("apply_projectors = False\n", ""), encoding="utf-8")
    assert settings_reading.get_all_config_params(str(older))["default"]["apply_projectors"] is False
    on = tmp_path / "on.ini"
    on.write_text(text.replace("apply_projectors = False", "apply_projectors = True"), encoding="utf-8")
    assert settings_reading.get_all_config_params(str(on))["default"]["apply_projectors"] is True


def test_a_projector_record_names_what_the_file_holds_and_what_was_applied(capsys):
    raw = _meg_eeg()
    before = raw.get_data(picks=["MEG0111", "MEG0121"])
    off = prep.projectors(raw, False)
    assert off["in_file"] == ["empty room PCA-v1"] and off["applied"] == [] and off["setting"] is False
    assert np.array_equal(raw.get_data(picks=["MEG0111", "MEG0121"]), before)
    on = prep.projectors(raw, True)
    assert on["applied"] == ["empty room PCA-v1"] and raw.info["projs"][0]["active"]
    assert np.allclose(raw.get_data(picks=["MEG0111", "MEG0121"]), _projected(before), rtol=0, atol=1e-25)
    assert "not applied, the data analyzed as recorded" in capsys.readouterr().out
    assert prep.projectors(_meg_eeg(projector=False), True)["in_file"] == []


@pytest.mark.parametrize("strategy", ["auto", "fixed"])
def test_the_epochs_never_apply_a_projector_the_file_holds_unapplied(strategy):
    """C.1: the per-epoch values read the data as recorded (MNE's Epochs and
    fixed-length epochs apply the file's projectors by default; they did)."""
    raw = _meg_eeg(seconds=12.0)
    params = dict(_settings()["Epoching"], epoching_strategy=strategy)
    epochs = imq.Epoch_meg(params, raw)
    mag = epochs["mag"].get_data()
    start = int(round(epochs["epoch_onset_times_s"][0] * SFREQ)) + (
        int(round(params["epoch_tmin"] * SFREQ)) if strategy == "auto" else 0)
    expected = raw.get_data(picks=["MEG0111", "MEG0121"], start=start, stop=start + mag.shape[2])
    assert np.array_equal(mag[0], expected)
    assert epochs["grad"] is not None and epochs["eeg"] is not None


def test_the_eog_and_plugin_epochs_read_the_data_as_recorded():
    raw = _meg_eeg(seconds=12.0)
    epochs = refs._epochs_at(raw, [500, 1000], ["MEG0111", "MEG0121"], -0.2, 0.4)
    assert np.array_equal(epochs.get_data()[0], raw.get_data(picks=["MEG0111", "MEG0121"], start=450, stop=601))


@pytest.mark.parametrize("crop", [None, 15.0], ids=["whole", "cropped"])
def test_apply_projectors_projects_every_copy_the_measures_read(tmp_path, crop):
    """C.1 on: the spectral, amplitude and unfiltered copies (a copy when
    cropped, the recording read again when whole) and the epochs all hold the
    projected data; the record says so; off, none does."""
    raw = _meg_eeg(seconds=20.0, eeg=False)
    path = _saved(raw, tmp_path)
    params = _settings(m_or_g_chosen=["mag", "grad"], apply_projectors=True, crop_tmax=crop)
    result = _process(path, tmp_path, params)
    assert result[20]["PROJECTORS"]["applied"] == ["empty room PCA-v1"]
    for copy in (result[4], result[5], result[6]):
        data = loading.load_data(copy)[0].get_data(picks=["MEG0111", "MEG0121"])
        assert np.abs(data.sum(axis=0)).max() < 1e-6 * np.abs(data).max(), copy
    assert isinstance(result[6], loading.PreparedRecording) is (crop is None)
    mag = result[1]["mag"].get_data()
    assert np.abs(mag.sum(axis=1)).max() < 1e-6 * np.abs(mag).max()
    params["default"]["apply_projectors"] = False
    plain = _process(path, tmp_path / "off", params)
    assert plain[20]["PROJECTORS"]["applied"] == []
    assert np.abs(loading.load_data(plain[5])[0].get_data(picks=["MEG0111", "MEG0121"]).sum(axis=0)).max() > 1e-13


@pytest.mark.parametrize("crop", [None, 15.0], ids=["whole", "cropped"])
def test_a_plugin_reads_the_recording_projected_when_the_measures_do(tmp_path, crop):
    raw = _meg_eeg(seconds=20.0, eeg=False)
    path = _saved(raw, tmp_path)
    analysis = Analysis(root=tmp_path / "out", source=tmp_path / "out", dataset=tmp_path / "ds")
    on, path_of = references.recording_as_recorded(path, {"apply_projectors": True, "crop_tmax": crop}, analysis)
    data = on.get_data(picks=["MEG0111", "MEG0121"])
    assert np.abs(data.sum(axis=0)).max() < 1e-6 * np.abs(data).max()
    written = path_of()
    assert written != path and np.allclose(mne.io.read_raw_fif(written, verbose=False).get_data(
        picks=["MEG0111", "MEG0121"]), data, rtol=1e-6, atol=1e-20)
    off, off_path = references.recording_as_recorded(path, {"apply_projectors": False}, analysis)
    assert off_path() == path and not off.info["projs"][0]["active"]


# --------------------------------------------------------------------------- #
# C.2 a MEG recording's EEG channels filtered
# --------------------------------------------------------------------------- #
def test_a_meg_recording_filters_its_eeg_channels_as_mne_does_mirrored(capsys):
    """C.2: the EEG channels of a MEG recording are high-passed and
    low-passed like its MEG channels; their values against MNE's filter on a
    mirrored copy of that channel alone (60 s even mirror, independent of
    meg_qc), and their whole-recording STD against raw.filter's away from
    the edges."""
    raw = _meg_eeg(seconds=60.0, stim=False, projector=False)
    eeg = raw.get_data(picks="eeg").copy()
    mne_raw = raw.copy()
    settings = _settings()["Filtering"]
    assert calc_filtering._filtered_picks(raw, "Triux") == ["meg", "eeg"]
    calc_filtering._highpass(raw, settings, "Triux")
    calc_filtering._lowpass(raw, settings, "Triux")
    def mirrored(data, mirrors):
        for edges, seconds in mirrors:
            pad = int(np.ceil(seconds * SFREQ))
            padded = np.pad(data, ((0, 0), (pad, pad)), mode="reflect")
            data = mne.filter.filter_data(padded, SFREQ, *edges, method="iir", verbose=False)[:, pad:-pad]
        return data

    # As specified (three periods of the edge, at least a second), then a 60 s mirror for both edges.
    got = raw.get_data(picks="eeg")
    truth = mirrored(eeg, (((0.1, None), 30.0), ((None, SFREQ / 2 - 1), 1.0)))
    assert np.abs(got - truth).max() < 1e-9 * np.abs(truth).max()
    long = mirrored(eeg, (((0.1, None), 60.0), ((None, SFREQ / 2 - 1), 60.0)))
    assert np.std(got, axis=1) == pytest.approx(np.std(long, axis=1), rel=1e-3)
    mne_raw.filter(0.1, None, picks="eeg", method="iir", verbose=False)
    inner = slice(int(10 * SFREQ), -int(10 * SFREQ))
    assert np.std(got[:, inner], axis=1) == pytest.approx(np.std(mne_raw.get_data(picks="eeg")[:, inner], axis=1),
                                                           rel=0.02)
    assert np.std(got, axis=1).max() < 0.5 * np.std(eeg, axis=1).min()   # the drift is gone
    assert calc_filtering._filtered_picks(_meg_eeg(eeg=False), "CTF") == ["meg"]


# --------------------------------------------------------------------------- #
# C.3 channels typed n/a
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name, others, kind", [
    ("ECG", (), "ecg"), ("ECG1", (), "ecg"), ("ECGL", (), "ecg"), ("EKG2", (), "ecg"), ("eog-L", (), "eog"),
    ("EOGH", (), "eog"), ("HEOG", (), "eog"), ("VEO", (), "eog"), ("EMG_chin", (), "emg"), ("Chin1", (), "emg"),
    ("LAT2", (), "emg"), ("CHEST", (), "resp"), ("ABDO", (), "resp"), ("abdomen", (), "resp"), ("Flow", (), "resp"), ("SaO2", (), "bio"),
    ("OSAT", (), "bio"), ("PR", (), "bio"), ("Snore", (), "misc"), ("POS", (), "misc"), ("DC10", (), "misc"),
    ("DIF5", (), "misc"), ("TEMP", (), "temperature"), ("E1", ("E1", "E2"), "eog"), ("E2", ("E1", "E2", "Fz"), "eog"),
    ("E1", ("E1", "E2", "E3"), None), ("Fp1", (), None), ("PO3", (), None), ("POz", (), None), ("T1", (), None),
    ("Cz", (), None), ("EEG061", (), None), ("STI101", (), None), ("A1", (), None), ("ECGLEAD", (), None),
    # ds007347 sub-005's polysomnography channels
    ("ECG-V1", (), "ecg"), ("CHINz", (), "emg"), ("DIF1+", (), "misc"), ("DIF10-", (), "misc"), ("RLEG+", (), "emg"),
    ("LLEG-", (), "emg"), ("Pressure", (), "resp"), ("Flow_DR", (), "resp"), ("XFlow", (), "resp"),
    ("XSum", (), "resp"), ("XVolume", (), "resp"), ("RR", (), "resp"), ("Snore_DR", (), "misc"),
    ("Elevation", (), "misc"), ("Activity", (), "misc"), ("Position", (), "misc"), ("PPG", (), "bio"),
    ("PTT", (), "bio"), ("Pleth", (), "bio"), ("SpO2", (), "bio"), ("TRIG", (), "stim"), ("X28", (), None),
    ("Phase", (), None), ("RMI", (), None), ("Oz", (), None),
])
def test_a_channel_s_type_by_its_name(name, others, kind):
    assert ct.type_by_name(name, others or (name,)) == kind


def test_mne_s_type_words_are_mne_s():
    from mne.io.edf.edf import CH_TYPE_MAPPING
    assert set(ct.MNE_TYPE_WORDS) <= set(CH_TYPE_MAPPING)
    assert set(ct.MNE_TYPE_WORDS.values()) <= set(mne.io.get_channel_type_constants())


def _eeg_with_tsv(tmp_path, names, file_types, tsv_types, datatype="eeg"):
    info = mne.create_info(names, SFREQ, file_types)
    raw = mne.io.RawArray(np.random.default_rng(3).normal(0, 1e-5, (len(names), 500)), info, verbose=False)
    path = _saved(raw, tmp_path, datatype)
    rows = ["name\ttype\tunits"] + [f"{n}\t{t}\tV" for n, t in zip(names, tsv_types)]
    Path(path.replace(f"_{datatype}.fif", "_channels.tsv")).write_text("\n".join(rows) + "\n")
    return path


def test_channels_typed_n_a_keep_the_file_s_type_else_their_name_s(tmp_path, capsys):
    """C.3 (ds007347 types every channel n/a): an EEG-typed channel is typed
    by its name; a channel the file types otherwise keeps it; a type
    channels.tsv gives is applied as before."""
    names = ["Cz", "Fz", "E1", "E2", "EKG1", "Chin1", "MISC1", "HEOG"]
    file_types = ["eeg", "eeg", "eeg", "eeg", "eeg", "eeg", "misc", "eeg"]
    path = _eeg_with_tsv(tmp_path, names, file_types, ["n/a"] * 6 + ["n/a", "EOG"])
    with open(path.replace("_eeg.fif", "_channels.tsv"), "a") as tsv:   # a channel the recording does not have
        tsv.write("EKG9\tn/a\tV\n")
    raw = loading.load_data(path)[0]
    raw, said = loading._apply_bids_channel_types(raw, path)
    assert dict(zip(raw.ch_names, raw.get_channel_types())) == {
        "Cz": "eeg", "Fz": "eeg", "E1": "eog", "E2": "eog", "EKG1": "ecg", "Chin1": "emg", "MISC1": "misc",
        "HEOG": "eog"}
    assert said == ("Corrected channel types from BIDS channels.tsv for 1 channel(s): eog (HEOG). Typed by their "
                    "names, channels.tsv giving no type (n/a), 4 channel(s): eog (E1, E2); ecg (EKG1); emg (Chin1)")


def test_a_channels_tsv_without_n_a_says_what_it_said_before(tmp_path):
    path = _eeg_with_tsv(tmp_path, ["Cz", "VEOG"], ["eeg", "eeg"], ["EEG", "VEOG"])
    raw, said = loading._apply_bids_channel_types(loading.load_data(path)[0], path)
    assert said == "Corrected channel types from BIDS channels.tsv for 1 channel(s): eog (VEOG)"
    path = _eeg_with_tsv(tmp_path / "b", ["Cz", "Fz"], ["eeg", "eeg"], ["EEG", "EEG"])
    assert loading._apply_bids_channel_types(loading.load_data(path)[0], path)[1] == ""


@pytest.mark.parametrize("applied", [False, True], ids=["unapplied", "applied"])
def test_a_projector_holding_a_retyped_channel_is_removed_first_or_the_failure_said(capsys, applied):
    """MNE refuses to retype a channel a projector holds: one not applied yet
    is removed and the channel retyped (up to 1.2.0 the projectors were
    assigned away, which MNE refuses: the recording failed); one applied
    cannot be removed, and the failure is said, the types left as they were."""
    names = [f"E{i}" for i in range(3, 9)] + ["ECG"]
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-5, (7, 500)), mne.create_info(names, SFREQ, "eeg"),
                          verbose=False)
    raw.add_proj([_projector(names, np.ones(7))], verbose=False)
    if applied:
        raw.apply_proj(verbose=False)
    frame = pd.DataFrame({"name": names, "type": ["EEG"] * 6 + ["ECG"]})
    said = ct.apply_channel_types(raw, frame)
    if applied:
        assert said.startswith("Failed to apply BIDS channel type corrections: Cannot change channel type")
        assert raw.get_channel_types()[-1] == "eeg" and len(raw.info["projs"]) == 1
        return
    assert said == "Corrected channel types from BIDS channels.tsv for 1 channel(s) (after removing conflicting " \
                   "projectors): ecg (ECG)"
    assert raw.get_channel_types()[-1] == "ecg" and not raw.info["projs"]
    assert 'Removing projector "empty room PCA-v1"' in capsys.readouterr().out


def _units(raw) -> dict:
    return {ch["ch_name"]: int(ch["unit"]) for ch in raw.info["chs"]}


def test_a_retyped_channel_keeps_the_unit_of_its_values_and_mne_does_not_warn():
    """C3.6. MNE gives a retyped channel its type's unit and warns of the
    change. D1 (ds_007262: no unit in its header, read unscaled, typed MISC
    by MNE) typed ECG stays without a unit, not volts; RIP ECG (ds_007181: mV
    in its header and channels.tsv, read in volts) typed MISC stays in volts;
    POS (ds007347: typed MISC by its name, channels.tsv giving no unit) has
    MISC's none: no unit is known."""
    names = ["D1", "RIP ECG", "POS", "Cz"]
    raw = mne.io.RawArray(np.random.default_rng(4).normal(0, 1e-5, (4, 500)),
                          mne.create_info(names, SFREQ, ["misc", "eeg", "eeg", "eeg"]), verbose=False)
    assert _units(raw) == {"D1": FIFF.FIFF_UNIT_NONE, "RIP ECG": FIFF.FIFF_UNIT_V, "POS": FIFF.FIFF_UNIT_V,
                           "Cz": FIFF.FIFF_UNIT_V}
    frame = pd.DataFrame({"name": names, "type": ["ECG", "MISC", "n/a", "EEG"], "units": ["n/a", "mV", "n/a", "µV"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        said = ct.apply_channel_types(raw, frame)
    assert said == ("Corrected channel types from BIDS channels.tsv for 2 channel(s): ecg (D1); misc (RIP ECG). Typed "
                    "by their names, channels.tsv giving no type (n/a), 1 channel(s): misc (POS)")
    assert raw.get_channel_types() == ["ecg", "misc", "misc", "eeg"]
    assert _units(raw) == {"D1": FIFF.FIFF_UNIT_NONE, "RIP ECG": FIFF.FIFF_UNIT_V, "POS": FIFF.FIFF_UNIT_NONE,
                           "Cz": FIFF.FIFF_UNIT_V}
    assert raw.info["chs"][1]["unit_mul"] == 0
    assert ct.tsv_units(frame) == {"D1": "N/A", "RIP ECG": "MV", "POS": "N/A", "Cz": "UV"}
    assert ct.tsv_units(pd.DataFrame({"name": ["A"], "units": ["\u03bcV"]})) == {"A": "UV"}
    assert ct.tsv_units(frame[["name", "type"]]) == {}


def test_the_readers_units_are_those_before_mne_retyped_a_channel_and_refused_the_next():
    """MNE retypes the channels one by one and refuses one a projector holds:
    the first may be retyped already when the projector is removed and all
    are retyped again; its unit is still the one its reader gave it."""
    names = ["D1", "E3", "E4", "E5", "E6", "E7", "E8", "ECG", "RESP"]
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-5, (9, 500)),
                          mne.create_info(names, SFREQ, ["misc"] + ["eeg"] * 8), verbose=False)
    raw.add_proj([_projector(names[1:], np.ones(8))], verbose=False)
    frame = pd.DataFrame({"name": ["D1", "ECG", "RESP"], "type": ["ECG", "ECG", "MISC"], "units": ["n/a", "uV", "mV"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        said = ct.apply_channel_types(raw, frame)
    assert "(after removing conflicting projectors)" in said
    assert [raw.get_channel_types()[i] for i in (0, 7, 8)] == ["ecg", "ecg", "misc"]
    assert [_units(raw)[name] for name in ("D1", "ECG", "RESP")] == [FIFF.FIFF_UNIT_NONE, FIFF.FIFF_UNIT_V,
                                                                    FIFF.FIFF_UNIT_V]


def test_only_a_unit_the_new_type_would_get_wrong_is_the_reader_s():
    """A channel the reader read in another unit than volts or none (a
    magnetometer's tesla) typed EEG takes MNE's unit for EEG; a unit the
    reader kept keeps its multiplier too."""
    raw = mne.io.RawArray(np.zeros((2, 10)), mne.create_info(["MEG0111", "D1"], SFREQ, ["mag", "misc"]),
                          verbose=False)
    raw.info["chs"][1]["unit_mul"] = -3
    ct.retype(raw, {"MEG0111": "eeg", "D1": "ecg"})
    assert _units(raw) == {"MEG0111": FIFF.FIFF_UNIT_V, "D1": FIFF.FIFF_UNIT_NONE}
    assert raw.info["chs"][1]["unit_mul"] == -3 and raw.info["chs"][0]["unit_mul"] == 0


def test_an_eeg_recording_s_ecg_found_by_name_keeps_the_unit_of_its_values():
    raw = mne.io.RawArray(np.zeros((2, 10)), mne.create_info(["Cz", "ECG"], SFREQ, ["eeg", "misc"]), verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ee._retyped_as_ecg(raw, "ECG") is None
    assert raw.get_channel_types() == ["eeg", "ecg"] and _units(raw)["ECG"] == FIFF.FIFF_UNIT_NONE


def test_every_channel_typed_is_named_grouped_by_its_new_type():
    """C4.1 (ds007347 sub-005: 70 channels typed by their names): the note
    named ten and ended in "...", and the reports show the note, so a reader
    never learned the rest. Every channel is named, grouped by the type it
    became, the types in the order they first come, each channel once."""
    eeg = [f"E{i}" for i in range(3, 33)]
    leads = ([f"EKG{i}" for i in range(1, 4)] + ["HEOG", "VEOG", "Chin1", "Chin2", "LLeg", "RLeg"]
             + [f"DC{i}" for i in range(1, 55)] + ["Thor", "Abdo", "SpO2", "Pulse", "Trig1", "Pos", "Snore"])
    names = eeg + leads
    raw = mne.io.RawArray(np.zeros((len(names), 10)), mne.create_info(names, SFREQ, "eeg"), verbose=False)
    said = ct.apply_channel_types(raw, pd.DataFrame({"name": names, "type": [np.nan] * len(names)}))
    assert "..." not in said and "70 channel(s)" in said
    dcs = ", ".join(f"DC{i}" for i in range(1, 55))
    assert said == ("Typed by their names, channels.tsv giving no type (n/a), 70 channel(s): "
                    "ecg (EKG1, EKG2, EKG3); eog (HEOG, VEOG); emg (Chin1, Chin2, LLeg, RLeg); "
                    f"misc ({dcs}, Pos, Snore); resp (Thor, Abdo); bio (SpO2, Pulse); stim (Trig1)")
    assert all(said.count(f"{name},") + said.count(f"{name})") == 1 for name in leads)


def test_channels_typed_from_channels_tsv_are_named_every_one_too():
    names = [f"X{i}" for i in range(14)]
    raw = mne.io.RawArray(np.zeros((14, 10)), mne.create_info(names, SFREQ, "eeg"), verbose=False)
    said = ct.apply_channel_types(raw, pd.DataFrame({"name": names, "type": ["ECG", "EOG"] * 7}))
    assert said == ("Corrected channel types from BIDS channels.tsv for 14 channel(s): "
                    "ecg (X0, X2, X4, X6, X8, X10, X12); eog (X1, X3, X5, X7, X9, X11, X13)")


# --------------------------------------------------------------------------- #
# C.5 implausible amplitudes
# --------------------------------------------------------------------------- #
def test_a_typical_amplitude_no_sensor_records_is_warned_about_never_rescaled(capsys):
    """C.5 (ds_007262: microvolts stored as volts): the EEG channels' median
    STD of 80 V is outside 1e-8 to 1 V; MEG within its limits passes."""
    raw = _meg_eeg(stim=False, projector=False)
    raw._data[4:6] *= 8e6     # EEG of about 80 V
    before = raw.get_data().copy()
    channels = loading.choose_channels(raw)
    record = prep.amplitude_check(raw, channels)
    assert np.array_equal(raw.get_data(), before)
    eeg = record["eeg"]
    assert eeg["plausible"] is False and eeg["unit"] == "V" and (eeg["low"], eeg["high"]) == (1e-8, 1.0)
    assert eeg["typical"] == pytest.approx(float(np.median(np.std(before[4:6], axis=1))))
    assert "outside what such a sensor can record" in eeg["warning"] and "Nothing was rescaled" in eeg["warning"]
    assert record["mag"]["plausible"] and record["grad"]["plausible"] and record["mag"]["warning"] == ""
    assert "WARNING: The eeg channels' typical amplitude" in capsys.readouterr().out
    assert prep.amplitude_check(raw, {"mag": [], "grad": [], "eeg": []})["eeg"] is None


def test_a_laplacian_s_channels_are_not_checked():
    raw = mne.io.RawArray(np.ones((2, 100)), mne.create_info(["Cz", "Pz"], SFREQ, "csd"), verbose=False)
    assert prep.amplitude_check(raw, {"eeg": ["Cz", "Pz"]})["eeg"] is None


@pytest.mark.parametrize("kind", sorted(prep.AMPLITUDE_LIMITS))
def test_each_limit_holds_the_corpus_typical_values(kind):
    """The limits hold every typical amplitude of the light runs of the
    corpus at 491176ac (EEG 7.6e-7 to 9.7e-4 V, magnetometers 2.6e-13 to
    1.3e-10 T, gradiometers 1.5e-13 (CTF's axial, in T) to 2.7e-9 T/m) with a
    decade to spare, ds_007262's 62 to 73 V EEG apart."""
    low, high, _unit, why = prep.AMPLITUDE_LIMITS[kind]
    typical = {"eeg": (7e-7, 1e-3), "mag": (2e-13, 2e-10), "grad": (1e-13, 3e-9)}[kind]
    assert low * 10 <= typical[0] and typical[1] * 10 <= high and why


# --------------------------------------------------------------------------- #
# C.6 the cHPI coils' sines
# --------------------------------------------------------------------------- #
class _FilterChpi:
    def __init__(self):
        self.calls = []

    def __call__(self, raw, **kwargs):
        self.calls.append(kwargs)
        return raw


@pytest.mark.parametrize("remove, filtering, removed, why", [
    (True, True, True, ""), (False, True, False, "kept: [Filtering] remove_chpi is False"),
    (True, False, False, "kept: the data are not filtered ([Filtering] apply_filtering is False)")])
def test_the_chpi_sines_are_removed_as_filtering_asks(monkeypatch, remove, filtering, removed, why):
    spy = _FilterChpi()
    monkeypatch.setattr(mne.chpi, "get_chpi_info", lambda info, on_missing="ignore": (np.array([293.0, 307.0]),
                                                                                      None, None))
    monkeypatch.setattr(mne.chpi, "filter_chpi", spy)
    record = prep.remove_chpi(_meg_eeg(), {"remove_chpi": remove, "apply_filtering": filtering})["CHPI"]
    assert record["removed"] is removed and record["why_not"] == why and record["frequencies"] == [293.0, 307.0]
    assert spy.calls == ([{"include_line": False, "t_step": prep.CHPI_T_STEP, "verbose": "ERROR"}] if removed else [])


def test_a_maxwell_filtered_recording_keeps_what_maxfilter_left(monkeypatch):
    """C.6: after Maxwell filtering the coils' sines are gone or reshaped
    (ds_meg_example_1's coil bins hold no more power than their neighbors),
    and MNE fits them on the original data only: nothing removed, said."""
    spy = _FilterChpi()
    monkeypatch.setattr(mne.chpi, "get_chpi_info", lambda info, on_missing="ignore": (np.array([169.0]), None, None))
    monkeypatch.setattr(mne.chpi, "filter_chpi", spy)
    raw = _meg_eeg()
    with raw.info._unlock():
        raw.info["proc_history"] = [{"max_info": {"sss_info": {"job": 0}}, "creator": "MaxFilter"}]
    record = prep.remove_chpi(raw, {"remove_chpi": True, "apply_filtering": True})["CHPI"]
    assert record["removed"] is False and record["why_not"].startswith("none removed: the recording was Maxwell")
    assert spy.calls == []
    assert prep._maxwell_filtered({"proc_history": [{"max_info": {"sss_info": {}}}]}) is False


def test_no_chpi_no_meg_no_record(monkeypatch):
    spy = _FilterChpi()
    monkeypatch.setattr(mne.chpi, "filter_chpi", spy)
    record = prep.remove_chpi(_meg_eeg(), {"remove_chpi": True, "apply_filtering": True})["CHPI"]
    assert record["removed"] is False and record["why_not"] == "none: the recording holds no cHPI coils"
    eeg = mne.io.RawArray(np.zeros((2, 10)), mne.create_info(["Cz", "Pz"], SFREQ, "eeg"), verbose=False)
    assert prep.remove_chpi(eeg, {"remove_chpi": True, "apply_filtering": True}) == {} and spy.calls == []


def test_the_chpi_setting_is_on_by_default_and_read_from_filtering(tmp_path):
    assert settings_reading.get_all_config_params(SETTINGS)["Filtering"]["remove_chpi"] is True
    older = tmp_path / "old.ini"
    older.write_text(Path(SETTINGS).read_text(encoding="utf-8").replace("remove_chpi = True\n", ""), encoding="utf-8")
    assert settings_reading.get_all_config_params(str(older))["Filtering"]["remove_chpi"] is True


def test_initial_processing_records_its_steps(tmp_path, monkeypatch):
    """The steps' records reach the result (and the simple metrics):
    projectors, cHPI (removed before the high-pass, from the data the copies
    are made of, not from the unfiltered copy head motion reads) and the
    amplitude check."""
    seen = []
    monkeypatch.setattr(mne.chpi, "get_chpi_info", lambda info, on_missing="ignore": (np.array([100.0]), None, None))
    monkeypatch.setattr(mne.chpi, "filter_chpi", lambda raw, **kw: seen.append(raw.info["highpass"]) or raw)
    path = _saved(_meg_eeg(seconds=20.0, eeg=False), tmp_path)
    result = _process(path, tmp_path, _settings(m_or_g_chosen=["mag", "grad"], crop_tmax=15.0))
    steps = result[20]
    assert set(steps) == {"PROJECTORS", "CHPI", "AMPLITUDE_CHECK"}
    assert steps["CHPI"]["removed"] and seen == [0.0]
    assert steps["AMPLITUDE_CHECK"]["mag"]["plausible"] and steps["AMPLITUDE_CHECK"]["eeg"] is None


# --------------------------------------------------------------------------- #
# C.7 the mean heartbeat and blink from whole windows
# --------------------------------------------------------------------------- #
def test_the_mean_wave_averages_the_whole_windows_only(capsys):
    """C.7: two events too close to an edge (a window of zeros each, which
    was averaged in) are left out; the mean is numpy's of the others."""
    rng = np.random.default_rng(5)
    data = rng.standard_normal(2000) + 5
    events = np.array([3, 400, 900, 1400, 1995])
    tmin, tmax, sfreq = -0.08, 0.08, 250.0
    width = int((tmax - tmin) * sfreq) + 1
    expected = np.mean([data[e - 20:e - 20 + width] for e in events[1:4]], axis=0)
    assert np.array_equal(ee.find_mean_rwave_blink(data, events, tmin, tmax, sfreq), expected)
    assert "Mean wave: 2 of 5 events too close to an edge" in capsys.readouterr().out
    assert np.array_equal(ee.find_mean_rwave_blink(data, np.array([2, 1999]), tmin, tmax, sfreq), np.zeros(width))
    capsys.readouterr()
    assert np.array_equal(ee.find_mean_rwave_blink(data, events[1:4], tmin, tmax, sfreq), expected)
    assert "Mean wave" not in capsys.readouterr().out     # nothing left out, nothing said


# --------------------------------------------------------------------------- #
# C.8 the EEG file chosen by a stated order
# --------------------------------------------------------------------------- #
def test_the_glob_fallback_takes_the_same_eeg_file_whatever_the_hash_seed(tmp_path):
    """C.8: a subject holding two formats gets the first of
    EEG_FALLBACK_ORDER (European data format before EEGLAB) under any hash
    seed (seeds 0 and 2 ordered the old set's walk the other way round)."""
    folder = tmp_path / "ds" / "sub-01" / "eeg"
    folder.mkdir(parents=True)
    for ext in (".set", ".edf"):
        (folder / f"sub-01_task-rest_eeg{ext}").write_bytes(b"")
    code = ("import sys; from meg_qc.calculation.raw_recordings import RawRecordings, get_files_list; "
            f"r = RawRecordings(dataset_path={str(tmp_path / 'ds')!r}, has_fif=False, has_ctf=False, meg={{}}, "
            "eeg={'01': ('sub-01_task-rest_eeg.json',)}, fif={}, ctf={}); "
            "print([p.rsplit('.', 1)[1] for p in get_files_list('01', r, ['eeg'])])")
    chosen = set()
    for seed in ("0", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        chosen.add(out.stdout.strip().splitlines()[-1])
    assert chosen == {"['edf']"}


def test_the_fallback_looks_in_sessions_and_finds_nothing_without_a_file(tmp_path):
    from meg_qc.calculation.raw_recordings import eeg_files_by_glob
    folder = tmp_path / "sub-02" / "ses-1" / "eeg"
    folder.mkdir(parents=True)
    (folder / "sub-02_ses-1_task-rest_eeg.bdf").write_bytes(b"")
    assert [Path(p).name for p in eeg_files_by_glob(str(tmp_path), "02")] == ["sub-02_ses-1_task-rest_eeg.bdf"]
    assert eeg_files_by_glob(str(tmp_path), "03") == []


# --------------------------------------------------------------------------- #
# C.10 ECG on EEG recordings, and a CTF header cut short
# --------------------------------------------------------------------------- #
ECG_PARAMS = {"n_breaks_bursts_allowed_per_10min": 3, "allowed_range_of_peaks_stds": 0.14, "height_multiplier": 0.6,
              "drop_bad_ch": True, "fixed_channel_names": [], "eeg_typed_channels": "off"}


def _eeg_with_ecg(ecg_type, good=True, seconds=30.0):
    rng = np.random.default_rng(2)
    n = int(seconds * SFREQ)
    ecg = np.zeros(n)
    if good:
        ecg[::int(SFREQ)] = 1.0
        ecg = np.convolve(ecg, np.hanning(9), mode="same") * 1e-3
    else:
        ecg = rng.standard_normal(n) * 1e-3
    data = np.vstack([rng.normal(0, 1e-5, (3, n)), ecg])
    info = mne.create_info(["Cz", "Pz", "Fz", "ECG"], SFREQ, ["eeg", "eeg", "eeg", ecg_type])
    return mne.io.RawArray(data, info, verbose=False)


def test_a_noisy_ecg_of_an_eeg_recording_is_not_reconstructed_said(capsys):
    """C.10 a (ds_007262): MNE reconstructs an ECG from MEG channels only, and
    raised "can only be done for MEG data"; now the metric is skipped, said."""
    raw = _eeg_with_ecg("ecg", good=False)
    use, text, name, data, events, problems = ee.get_ECG_data_choose_method(raw, ECG_PARAMS)
    assert use == "no_ecg" and name == "" and data.size == 0 and events.size == 0
    assert problems == [ee.LEAD_TOO_NOISY]
    assert "MNE makes it from MEG channels, which this recording has none of" in text
    assert ee._reconstructed_ecg(raw, ECG_PARAMS)[0] == "no_ecg"


def test_a_meg_recording_s_ecg_is_still_reconstructed(monkeypatch):
    """C.10 a changes nothing where MNE can reconstruct: a recording with MEG
    channels goes on to MNE's reconstruction."""
    monkeypatch.setattr(ee, "reconstruct_ecg_and_check", lambda raw, *a: (
        "ECG-SYN", {"ECG-SYN": "good"}, np.zeros(10), np.array([3]), "checked\n", []))
    use, text, name, _data, events, problems = ee._reconstructed_ecg(_meg_eeg(), ECG_PARAMS)
    assert (use, name, list(events), problems) == ("correlation_reconstructed", "ECG-SYN", [3], [])
    assert text.startswith("The ECG is reconstructed from the magnetometers.")


def test_an_eeg_recording_s_ecg_found_by_its_name_is_used(capsys):
    """C.10 b (ds007347): a channel named ECG typed EEG, no MEG: retyped by
    its name and checked (``use_method`` was unbound: UnboundLocalError)."""
    raw = _eeg_with_ecg("eeg")
    use, text, name, data, events, _problems = ee.get_ECG_data_choose_method(raw, ECG_PARAMS)
    assert name == "ECG" and use in ("correlation_recorded", "no_ecg") and "by name" in capsys.readouterr().out
    assert raw.get_channel_types()[-1] == "ecg"


def _ds_folder(tmp_path, res4_bytes):
    folder = tmp_path / "sub-01_task-rest_meg.ds"
    folder.mkdir()
    (folder / "sub-01_task-rest_meg.res4").write_bytes(b"\0" * res4_bytes)
    return str(folder)


def test_a_ctf_header_cut_short_is_said_and_the_recording_left_out(tmp_path, monkeypatch):
    """C.10 c (ds_MNI MPN0000002: two res4 files of 786,432 and 1,277,952
    bytes): MNE's IndexError becomes a sentence; the pipeline leaves such a
    recording out as any it cannot read."""
    def cut_short(path, **kwargs):
        raise IndexError("index 190 is out of bounds for axis 0 with size 190")

    monkeypatch.setattr(mne.io, "read_raw_ctf", cut_short)
    folder = _ds_folder(tmp_path, 4096)
    with pytest.raises(OSError) as raised:
        loading.load_data(folder)
    text = str(raised.value)
    assert text.startswith("The CTF recording sub-01_task-rest_meg.ds cannot be read: its header file "
                           "sub-01_task-rest_meg.res4 (4,096 bytes) ends before what it declares (MNE: IndexError: "
                           "index 190 is out of bounds")
    assert "the recording is left out" in text


def test_a_ctf_clock_failure_is_read_again_ignoring_the_clock(tmp_path, monkeypatch, capsys):
    calls = []

    def clock(path, **kwargs):
        calls.append(kwargs.get("system_clock"))
        if "system_clock" not in kwargs:
            raise RuntimeError("system clock channel is zero")
        return "raw"

    monkeypatch.setattr(mne.io, "read_raw_ctf", clock)
    assert loading._read_ctf(_ds_folder(tmp_path, 10), False) == "raw" and calls == [None, "ignore"]
    assert "retrying with system_clock='ignore'" in capsys.readouterr().out
    assert "its header file x_meg.res4 ends before" in loading._ctf_unreadable(str(tmp_path / "x_meg.ds"), IndexError("i"))
