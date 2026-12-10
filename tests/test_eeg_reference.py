"""The EEG reference applied to the data (step 3.3c2n, decision 18): the
eight options of ``[EEG] reference_method``, each checked against what MNE's
own function makes (or the definition, where MEEGqc computes it), and the
properties every option must hold."""
import json
import os

import numpy as np
import pytest

from meg_qc.calculation import eeg_reference as ER
from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.calculation import loading
from meg_qc.calculation import settings_reading

mne = pytest.importorskip("mne")

NAMES = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8",
         "O1", "O2"]
SFREQ = 250.0


def _data(names=NAMES, seconds=40.0, seed=0):
    """Spatially smooth signals (six sources spread over the head) with a
    little noise of each channel's own, as EEG is."""
    rng = np.random.default_rng(seed)
    pos = _positions(names)
    sources = rng.normal(0, 20e-6, (6, int(seconds * SFREQ)))
    weights = np.exp(-np.linalg.norm(pos[:, None] - pos[None, ::3][:, :6], axis=2) / 0.05)
    return weights @ sources + rng.normal(0, 2e-6, (len(names), int(seconds * SFREQ))) + 30e-6


def _positions(names):
    places = mne.channels.make_standard_montage("colin27_1020").get_positions()["ch_pos"]
    return np.array([places[n] for n in names])


def _raw(names=NAMES, placed=True, data=None):
    raw = mne.io.RawArray(_data(names) if data is None else data, mne.create_info(list(names), SFREQ, "eeg"),
                          verbose=False)
    if placed:
        raw.set_montage(mne.channels.make_standard_montage("colin27_1020"), on_missing="ignore", verbose=False)
    return raw


def _recording(tmp_path, bad=(), reference=None, manufacturer=None):
    """A recording's path with its channels.tsv (``bad`` marked) and
    eeg.json, as BIDS has them."""
    folder = tmp_path / "ds" / "sub-01" / "eeg"
    folder.mkdir(parents=True)
    (tmp_path / "ds" / "dataset_description.json").write_text("{}")
    rows = ["name\ttype\tunits\tstatus"] + [f"{n}\tEEG\tV\t{'bad' if n in bad else 'good'}" for n in NAMES]
    (folder / "sub-01_task-rest_channels.tsv").write_text("\n".join(rows) + "\n")
    meta = {k: v for k, v in (("EEGReference", reference), ("Manufacturer", manufacturer)) if v is not None}
    (folder / "sub-01_task-rest_eeg.json").write_text(json.dumps(meta))
    return str(folder / "sub-01_task-rest_eeg.set")


def _apply(raw, method, path="/nowhere/sub-01_task-rest_eeg.set", **settings):
    return ER.apply_reference(raw, {"reference_method": method, **settings}, path)


# --------------------------------------------------------------------------- #
# The setting
# --------------------------------------------------------------------------- #
def test_the_words_are_read_ignoring_case_and_anything_else_names_channels():
    assert ER.parse_method("") == ("average", [])
    assert ER.parse_method("Robust_Average") == ("robust_average", [])
    assert ER.parse_method("rest") == ("REST", [])
    assert ER.parse_method("LAPLACIAN") == ("laplacian", [])
    assert ER.parse_method("Cz") == ("channels", ["Cz"])
    assert ER.parse_method(" M1 , M2 ") == ("channels", ["M1", "M2"])
    assert len(ER.METHODS) == 7  # and channel names: eight options


def test_the_bipolar_pairs_are_a_set_or_pairs_written_out():
    assert ER.parse_pairs("") == ("longitudinal", [])
    assert ER.parse_pairs("Nearest") == ("nearest", [])
    assert ER.parse_pairs("Fp1-F7, F7-T7") == ("typed", ["Fp1-F7", "F7-T7"])
    with pytest.raises(ValueError):
        ER.parse_pairs("diagonal")


def test_the_settings_file_reads_the_new_keys_and_refuses_bad_pairs(tmp_path):
    text = open(os.path.join(os.path.dirname(imq.__file__), "..", "settings", "settings.ini")).read()
    params = settings_reading.get_all_config_params(_ini(tmp_path, text))
    eeg = params["EEG_settings"]
    assert eeg["reference_method"] == "average" and eeg["bipolar_pairs"] == "longitudinal"
    assert eeg["robust_deviation_threshold"] == 5.0 and eeg["robust_max_iterations"] == 4
    bad = text.replace("bipolar_pairs = longitudinal", "bipolar_pairs = diagonal")
    with pytest.raises(settings_reading.SettingError, match="bipolar_pairs"):
        settings_reading.get_all_config_params(_ini(tmp_path, bad, "bad.ini"))
    # A settings file of 1.2.0 has none of them: the defaults.
    old = "\n".join(line for line in text.splitlines()
                    if not line.startswith(("bipolar_pairs", "robust_")))
    assert settings_reading.get_all_config_params(_ini(tmp_path, old, "old.ini"))["EEG_settings"]["bipolar_pairs"] == "longitudinal"


def _ini(tmp_path, text, name="s.ini"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


# --------------------------------------------------------------------------- #
# The options against MNE and their definitions
# --------------------------------------------------------------------------- #
def test_average_is_mne_s_average_and_sums_to_zero():
    raw, out = _apply(_raw(), "average")
    expected = _raw().set_eeg_reference("average", projection=False, verbose=False).get_data()
    assert np.allclose(raw.get_data(), expected, rtol=0, atol=1e-18)
    assert np.abs(raw.get_data().sum(axis=0)).max() < 1e-16
    assert out.applied == "average" and out.unit == "V" and not raw.info["projs"]
    assert "Applied to the EEG channels' data before any measure reads them" in out.sentence


def test_bad_channels_are_left_out_of_the_average_but_referenced_and_never_marked(tmp_path):
    path = _recording(tmp_path, bad=("T7", "O2"))
    raw, out = ER.apply_reference(_raw(), {"reference_method": "average"}, path)
    data = raw.get_data()
    good = [NAMES.index(n) for n in NAMES if n not in ("T7", "O2")]
    assert np.abs(data[good].sum(axis=0)).max() < 1e-16       # the average of the good ones
    before = _data()
    assert np.allclose(data[NAMES.index("T7")], before[NAMES.index("T7")] - before[good].mean(axis=0))
    assert raw.info["bads"] == []
    assert out.excluded == {"T7": ["marked bad"], "O2": ["marked bad"]} and len(out.channels) == 17


def test_named_channels_are_matched_ignoring_case_and_a_single_one_is_zero():
    raw, out = _apply(_raw(), "cz")
    assert out.applied == "channels" and out.channels == ["Cz"]
    assert np.abs(raw.get_data()[NAMES.index("Cz")]).max() == 0
    raw, out = _apply(_raw(), "t7, T8")
    expected = _raw().set_eeg_reference(["T7", "T8"], verbose=False).get_data()
    assert np.allclose(raw.get_data(), expected, atol=1e-18)
    raw, out = _apply(_raw(), "M1")
    assert out.applied == "none" and "no EEG channel named M1" in out.not_possible
    assert np.allclose(raw.get_data(), _data())


def test_median_is_each_sample_s_median_over_the_good_channels(tmp_path):
    path = _recording(tmp_path, bad=("Fp1",))
    raw, out = ER.apply_reference(_raw(), {"reference_method": "median"}, path)
    before = _data()
    good = [i for i, n in enumerate(NAMES) if n != "Fp1"]
    assert np.allclose(raw.get_data(), before - np.median(before[good], axis=0), atol=1e-18)
    assert out.applied == "median" and raw.info["custom_ref_applied"]


def test_rest_is_mne_s_rest_with_its_sphere_model_and_the_forward_is_made_once():
    ER._FORWARDS.clear()
    raw, out = _apply(_raw(), "REST")
    assert out.applied == "REST" and len(ER._FORWARDS) == 1
    forward = next(iter(ER._FORWARDS.values()))
    expected = _raw().set_eeg_reference("REST", forward=forward, verbose=False).get_data()
    assert np.allclose(raw.get_data(), expected, atol=1e-18)
    _apply(_raw(), "rest")
    # The same layout: the same forward model, not made again.
    assert len(ER._FORWARDS) == 1 and next(iter(ER._FORWARDS.values())) is forward


def test_rest_without_positions_keeps_the_recorded_reference_and_says_so(tmp_path):
    path = _recording(tmp_path, reference="CMS", manufacturer="BioSemi")
    raw, out = ER.apply_reference(_raw(placed=False), {"reference_method": "REST"}, path)
    assert out.applied == "none" and "position" in out.not_possible
    assert "The recorded reference was kept (CMS)" in out.sentence
    assert np.allclose(raw.get_data(), _data())


def test_laplacian_is_mne_s_csd_of_the_placed_good_electrodes(tmp_path):
    path = _recording(tmp_path, bad=("O1",))
    raw, out = ER.apply_reference(_raw(), {"reference_method": "laplacian"}, path)
    expected = mne.preprocessing.compute_current_source_density(_raw().drop_channels(["O1"]), verbose=False)
    assert raw.ch_names == expected.ch_names and np.allclose(raw.get_data(), expected.get_data(), rtol=1e-9)
    assert set(raw.get_channel_types()) == {"csd"} and out.unit == "V/m²" and out.left_out == ["O1"]
    # Every EEG measure still takes them as its EEG channels.
    assert loading.choose_channels(raw)["eeg"] == raw.ch_names


def test_bipolar_pairs_are_differences_placed_between_their_electrodes():
    raw, out = _apply(_raw(), "bipolar", bipolar_pairs="longitudinal")
    assert out.pairs == [f"{a}-{b}" for a, b in ER.LONGITUDINAL] and raw.ch_names == out.pairs
    before = _data()
    pos = np.array([ch["loc"][:3] for ch in _raw().info["chs"]])     # the head frame, as placed
    for name in ("Fp1-F7", "Cz-Pz", "P8-O2"):
        a, b = name.split("-")
        i, j = NAMES.index(a), NAMES.index(b)
        assert np.allclose(raw.get_data(picks=[name])[0], before[i] - before[j], atol=1e-18)
        assert np.allclose(raw.info["chs"][raw.ch_names.index(name)]["loc"][:3], (pos[i] + pos[j]) / 2)
    assert out.left_out == []       # the double banana uses all 19 electrodes of the 10-20 system


def test_the_older_10_20_names_and_typed_pairs_and_channels_in_no_pair():
    names = [{"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}.get(n, n) for n in NAMES] + ["EXG1"]
    extra = np.random.default_rng(1).normal(0, 5e-6, (1, _data().shape[1]))
    raw = mne.io.RawArray(np.vstack([_data(), extra]), mne.create_info(names, SFREQ, "eeg"), verbose=False)
    raw2, out = _apply(raw, "bipolar", bipolar_pairs="longitudinal")
    assert "F7-T3" in out.pairs and out.left_out == ["EXG1"] and "EXG1" not in raw2.ch_names
    raw3, out3 = _apply(_raw(), "bipolar", bipolar_pairs="fp1-fp2, O1-O2, X-Y")
    assert out3.pairs == ["Fp1-Fp2", "O1-O2"] and out3.details["pairs_lacking"] == ["X-Y"]
    assert len(out3.left_out) == 15


def test_nearest_pairs_a_numbered_cap_by_its_positions():
    names = [f"E{i}" for i in range(1, 20)]
    raw = mne.io.RawArray(_data(), mne.create_info(names, SFREQ, "eeg"), verbose=False)
    pos = _positions(NAMES)
    for ch, p in zip(raw.info["chs"], pos):
        ch["loc"][:3] = p
    raw2, out = _apply(raw, "bipolar", bipolar_pairs="nearest")
    used = {ch for pair in out.pairs for ch in pair.split("-")}
    assert used == set(names) and out.left_out == []
    first, second = out.pairs[0].split("-")
    dist = np.linalg.norm(pos - pos[names.index(first)], axis=1)
    dist[names.index(first)] = np.inf
    assert names[int(np.argmin(dist))] == second


def test_none_keeps_the_data_and_warns_for_a_system_without_a_true_reference(tmp_path):
    path = _recording(tmp_path, reference="CMS", manufacturer="BioSemi")
    raw, out = ER.apply_reference(_raw(), {"reference_method": "none"}, path)
    assert np.array_equal(raw.get_data(), _data()) and out.applied == "none"
    assert out.recorded == "CMS" and out.recorded_from == "sub-01_task-rest_eeg.json"
    assert "CMS, which is not a reference" in out.sentence


def test_the_recorded_reference_is_kept_as_written(tmp_path):
    path = _recording(tmp_path, reference="Mastoide derecha")
    _raw_, out = ER.apply_reference(_raw(), {"reference_method": "average"}, path)
    assert out.recorded == "Mastoide derecha" and "recorded against Mastoide derecha" in out.sentence
    assert out.as_json()["recorded"] == "Mastoide derecha"


# --------------------------------------------------------------------------- #
# Every copy and every measure reads the referenced signal
# --------------------------------------------------------------------------- #
def _eeg_recording(tmp_path, seconds=60.0, crop=False):
    """An EEG recording stored as FIF, BIDS-named, with its channels.tsv."""
    folder = tmp_path / "ds" / "sub-01" / "eeg"
    folder.mkdir(parents=True)
    (tmp_path / "ds" / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.9.0"}')
    rows = ["name\ttype\tunits\tstatus"] + [f"{n}\tEEG\tV\tgood" for n in NAMES]
    (folder / "sub-01_task-rest_channels.tsv").write_text("\n".join(rows) + "\n")
    path = folder / "sub-01_task-rest_eeg.fif"
    raw = mne.io.RawArray(np.vstack([_data(seconds=seconds) + np.linspace(0, 80e-6, int(seconds * SFREQ))]),
                          mne.create_info(NAMES, SFREQ, "eeg"), verbose=False)
    raw.save(path, verbose=False)
    return str(path)


def _processed(tmp_path, method="average", crop=None):
    from meg_qc.outputs import Analysis, recording_from_raw
    params = settings_reading.get_all_config_params(os.path.join(os.path.dirname(imq.__file__), "..", "settings",
                                                    "settings.ini"))
    params["default"]["m_or_g_chosen"] = ["eeg"]
    params["EEG_settings"]["reference_method"] = method
    if crop:
        params["default"]["crop_tmin"], params["default"]["crop_tmax"] = crop
    path = _eeg_recording(tmp_path)
    out = tmp_path / "derivatives"
    result = imq.initial_processing(
        default_settings=params["default"], filtering_settings=params["Filtering"],
        epoching_params=params["Epoching"], file_path=path, analysis=Analysis(root=out, source=out, dataset=out.parent),
        recording=recording_from_raw(path), eeg_settings=params["EEG_settings"], drift_settings=params["Drift"])
    return result, path


@pytest.mark.parametrize("crop", [None, (5.0, 50.0)], ids=["whole", "cropped"])
def test_every_copy_and_the_epochs_hold_the_average_reference(tmp_path, crop):
    """C1: the reference is applied to the data before any copy: the
    spectral and amplitude copies, the unfiltered one (a copy when cropped,
    the recording read again when whole) and the epochs all sum to zero
    across the EEG channels; RawInfo carries no projector."""
    result, path = _processed(tmp_path, crop=crop)
    spectral, amplitude, unfiltered = result[4], result[5], result[6]
    # The copies are FIF files of single precision: zero to a few parts in ten million of the signal.
    for copy in (spectral, amplitude, unfiltered):
        data = loading.load_data(copy)[0].get_data(picks="eeg")
        assert np.abs(data.sum(axis=0)).max() < 1e-6 * np.abs(data).max(), copy
    assert isinstance(unfiltered, loading.PreparedRecording) is (crop is None)
    epochs = result[1]["eeg"].get_data()
    assert np.abs(epochs.sum(axis=1)).max() < 1e-6 * np.abs(epochs).max()
    info = result[8][0].content
    assert not info["projs"] and info["custom_ref_applied"]
    record = result[19]
    assert record["reference"]["applied"] == "average" and record["positions"]["unplaced"] == []
    assert "Applied to the EEG channels' data before any measure reads them" in result[11]


def test_drift_is_measured_on_the_referenced_recording_before_the_high_pass(tmp_path):
    result, _path = _processed(tmp_path, method="none")
    drift = result[18]
    table = drift.derivs[0].content
    assert drift.error is None and len(table) == len(NAMES)
    # The common ramp (80 uV over the minute) is the drift of every channel on the recorded reference...
    assert (table["Drift trend"] > 60e-6).all()
    result, _path = _processed(tmp_path / "avg", method="average")
    # ...and nothing of it is left after the average reference: it is common to all.
    assert (result[18].derivs[0].content["Drift trend"].abs() < 20e-6).all()


def test_a_laplacian_runs_through_initial_processing_as_csd_channels(tmp_path):
    result, _path = _processed(tmp_path, method="laplacian")
    channels, epochs = result[3], result[1]
    assert channels["eeg"] == NAMES and epochs["eeg"] is not None
    assert result[19]["reference"]["unit"] == "V/m²"
    assert set(loading.load_data(result[5])[0].get_channel_types(picks=NAMES)) == {"csd"}


def test_bipolar_pairs_are_the_channels_of_every_measure_and_placed_by_their_areas(tmp_path):
    result, _path = _processed(tmp_path, method="bipolar")
    channels, chs_by_lobe = result[3], result[2]
    assert channels["eeg"] == [f"{a}-{b}" for a, b in ER.LONGITUDINAL]
    lobes = {ch.name: ch.lobe for lobe in chs_by_lobe["eeg"].values() for ch in lobe}
    assert lobes["Fp1-F7"].startswith("Left") and lobes["Fp2-F8"].startswith("Right")


def test_montage_names_are_matched_ignoring_case(tmp_path):
    """C3: FP1, FPZ, CZ are Fp1, Fpz, Cz (ds_007176 lost ten electrodes)."""
    names = ["FP1", "FPZ", "FP2", "FZ", "CZ", "PZ", "OZ", "C3", "C4", "O1"]
    raw = mne.io.RawArray(np.zeros((len(names), 100)), mne.create_info(names, SFREQ, "eeg"), verbose=False)
    raw, said = loading.apply_eeg_montage(raw, {"montage": "auto"})
    assert all(imq.has_position(ch["loc"]) for ch in raw.info["chs"])
    assert "(10/10 channels matched)" in said and raw.ch_names == names
    raw = mne.io.RawArray(np.zeros((3, 100)), mne.create_info(["CZ", "PZ", "XYZ"], SFREQ, "eeg"), verbose=False)
    raw, said = loading.apply_eeg_montage(raw, {"montage": "auto"})
    assert "(2/3 channels matched; without a position: XYZ)" in said


# --------------------------------------------------------------------------- #
# A reference MNE fails on: the recorded reference kept, never half applied
# --------------------------------------------------------------------------- #
def _failing(*_args, **_kwargs):
    raise RuntimeError("made to fail")


def _kept_as_recorded(raw, out, path="/nowhere/sub-01_task-rest_eeg.set"):
    """``raw`` and ``out``: the recorded reference kept, MNE's failure said,
    the data bit for bit those of ``none``, no channel dropped or retyped."""
    as_none, _ = ER.apply_reference(_raw(), {"reference_method": "none"}, path)
    assert out.applied == "none" and "MNE could not compute" in out.not_possible
    assert "made to fail" in out.not_possible and "was not possible: MNE could not compute" in out.sentence
    assert raw.ch_names == as_none.ch_names and raw.get_channel_types() == as_none.get_channel_types()
    assert np.array_equal(raw.get_data(), as_none.get_data())


def test_a_forward_model_mne_fails_on_keeps_the_recorded_reference(monkeypatch):
    ER._FORWARDS.clear()
    monkeypatch.setattr(mne, "make_forward_solution", _failing)
    raw, out = _apply(_raw(), "REST")
    _kept_as_recorded(raw, out)
    assert "REST's forward model" in out.not_possible


def test_what_rest_computes_after_mne_has_changed_the_data_is_checked_before(monkeypatch):
    """MNE's REST average-references the data in place and only then picks
    the forward model's electrodes and inverts its gain: a failure there is
    found before MNE is called, with the data untouched."""
    import mne._fiff.reference as mne_reference

    ER._FORWARDS.clear()
    monkeypatch.setattr(mne, "pick_channels_forward", _failing)
    monkeypatch.setattr(mne_reference, "pick_channels_forward", _failing)
    raw, out = _apply(_raw(), "REST")
    _kept_as_recorded(raw, out)


def test_a_laplacian_mne_fails_on_drops_nothing_and_keeps_the_recorded_reference(monkeypatch, tmp_path):
    path = _recording(tmp_path, bad=("O1",))
    monkeypatch.setattr(mne.preprocessing, "compute_current_source_density", _failing)
    raw, out = ER.apply_reference(_raw(), {"reference_method": "laplacian"}, path)
    _kept_as_recorded(raw, out, path)
    assert "O1" in raw.ch_names and set(raw.get_channel_types()) == {"eeg"}
    assert "surface Laplacian" in out.not_possible


def test_a_bipolar_reference_mne_fails_on_keeps_the_recorded_reference(monkeypatch):
    monkeypatch.setattr(mne, "set_bipolar_reference", _failing)
    raw, out = _apply(_raw(), "bipolar", bipolar_pairs="longitudinal")
    _kept_as_recorded(raw, out)


def test_the_laplacian_of_channels_left_out_equals_mne_s_on_the_others_alone(tmp_path):
    """Nothing is dropped before MNE's current source density has worked:
    the channels left out are of kind misc for its call (their kind restored,
    then dropped), and its values are those of MNE's on the others alone."""
    path = _recording(tmp_path, bad=("O1", "Fz"))
    raw, out = ER.apply_reference(_raw(), {"reference_method": "laplacian"}, path)
    alone = mne.preprocessing.compute_current_source_density(_raw().drop_channels(["Fz", "O1"]), verbose=False)
    assert raw.ch_names == alone.ch_names and np.array_equal(raw.get_data(), alone.get_data())
    assert out.left_out == ["Fz", "O1"]


def test_a_recording_whose_rest_fails_is_analyzed_on_its_recorded_reference(monkeypatch, tmp_path):
    ER._FORWARDS.clear()
    as_none, _path = _processed(tmp_path / "none", method="none")
    monkeypatch.setattr(mne, "make_forward_solution", _failing)
    result, _path = _processed(tmp_path / "rest", method="REST")
    record = result[19]["reference"]
    assert record["applied"] == "none" and "REST's forward model" in record["not_possible"]
    assert "was not possible: MNE could not compute REST's forward model" in result[11]
    for index in (4, 5):  # the spectral and the amplitude copy
        made = loading.load_data(result[index])[0].get_data(picks="eeg")
        assert np.array_equal(made, loading.load_data(as_none[index])[0].get_data(picks="eeg"))
    assert result[1]["eeg"] is not None
