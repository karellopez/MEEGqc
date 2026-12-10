"""Reading a recording: lazily, no copy of a recording analyzed whole, and
never deleting anything but MEEGqc's own intermediates."""
import glob
import os
from pathlib import Path

import numpy as np
import pytest

from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.outputs import Analysis, recording_from_raw
from meg_qc.calculation import loading
from meg_qc.calculation import settings_reading

mne = pytest.importorskip("mne")


def _fif(folder, name="sub-01_task-rest_meg.fif", seconds=20.0, sfreq=500.0):
    rng = np.random.default_rng(0)
    names = [f"MEG{i:03d}1" for i in range(1, 9)] + ["STI101"]
    info = mne.create_info(names, sfreq, ["mag"] * 8 + ["stim"])
    data = np.vstack([1e-12 * rng.standard_normal((8, int(seconds * sfreq))),
                      np.zeros((1, int(seconds * sfreq)))])
    data[-1, ::int(sfreq)] = 1
    path = os.path.join(folder, "sub-01", "meg", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mne.io.RawArray(data, info, verbose=False).save(path, overwrite=True, verbose=False)
    return path


def test_recordings_are_read_lazily(tmp_path):
    raw, _, meg_system, _ = loading.load_data(_fif(str(tmp_path)))
    assert raw.preload is False and meg_system == "Triux"


def test_a_prepared_recording_reads_the_recording_itself(tmp_path):
    path = _fif(str(tmp_path))
    raw, _, _, _ = loading.load_data(loading.PreparedRecording(path=path))
    direct, _, _, _ = loading.load_data(path)
    assert np.array_equal(raw.get_data(), direct.get_data())
    assert raw.ch_names == direct.ch_names


def test_only_meegqc_intermediates_are_deleted(tmp_path):
    raw_dir = tmp_path / "ds" / "sub-01" / "meg"
    raw_dir.mkdir(parents=True)
    own = raw_dir / "sub-01_task-rest_meg.fif"
    split = raw_dir / "sub-01_task-rest_meg-1.fif"
    own.write_bytes(b"x")
    split.write_bytes(b"x")
    imq.remove_fif_and_splits(str(own))
    assert own.exists() and split.exists(), "the recording itself was deleted"

    tmp = tmp_path / "derivatives" / "MEEGqc" / ".tmp" / "sub-01"
    tmp.mkdir(parents=True)
    cropped = tmp / "sub-01_task-rest_meg_CROPPED.fif"
    cropped.write_bytes(b"x")
    (tmp / "sub-01_task-rest_meg_CROPPED-1.fif").write_bytes(b"x")
    imq.remove_fif_and_splits(str(cropped))
    assert not list(tmp.iterdir())

    imq.remove_fif_and_splits(loading.PreparedRecording(path=str(own)))
    assert own.exists()


@pytest.fixture
def settings():
    from importlib.resources import files
    params = settings_reading.get_all_config_params(str(files("meg_qc") / "settings" / "settings.ini"))
    params["default"]["m_or_g_chosen"] = ["mag"]
    return params


def _analysis(out):
    out = Path(out)
    return Analysis(root=out, source=out, dataset=out.parent)


def _process(path, out, params):
    return imq.initial_processing(
        default_settings=params["default"], filtering_settings=dict(params["Filtering"]),
        epoching_params=params["Epoching"], file_path=path, analysis=_analysis(out),
        recording=recording_from_raw(path), eeg_settings=params.get("EEG_settings"))


def test_a_recording_analyzed_whole_is_not_copied(tmp_path, settings):
    path = _fif(str(tmp_path / "ds"))
    out = str(tmp_path / "derivatives")
    result = _process(path, out, settings)
    cropped = result[6]
    assert isinstance(cropped, loading.PreparedRecording) and cropped.path == path
    written = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, ".tmp", "*", "*.fif")))
    assert written and not any("CROPPED" in name for name in written), written


def test_a_cropped_recording_is_still_copied(tmp_path, settings):
    settings["default"]["crop_tmax"] = 10.0
    path = _fif(str(tmp_path / "ds"))
    out = str(tmp_path / "derivatives")
    cropped = _process(path, out, settings)[6]
    assert isinstance(cropped, str) and cropped.endswith("_CROPPED.fif") and os.path.isfile(cropped)
    raw, _, _, _ = loading.load_data(cropped)
    assert raw.times[-1] == pytest.approx(10.0, abs=0.01)


def test_raw_info_describes_the_recording_not_the_filtered_copy(tmp_path, settings):
    settings["Filtering"]["downsample_to_hz"] = 250
    path = _fif(str(tmp_path / "ds"))
    result = _process(path, str(tmp_path / "derivatives"), settings)
    info = result[8][0].content
    assert info["sfreq"] == 500.0
    assert info["highpass"] == 0.0


def test_a_temporary_copy_is_filed_under_the_recording_s_subject(tmp_path, settings):
    """The subject folder of a temporary copy comes from the recording's
    name, not from the first folder of its path that starts with sub-
    (plan finding F7): here the dataset sits in a folder named sub-x."""
    settings["default"]["crop_tmax"] = 10.0
    path = _fif(str(tmp_path / "sub-x" / "ds"))
    out = tmp_path / "out" / "MEEGqc"
    cropped = _process(path, out, settings)[6]
    assert os.path.dirname(cropped) == str(out / ".tmp" / "sub-01")
    assert os.path.basename(cropped) == "sub-01_task-rest_meg_CROPPED.fif"
    assert not (out / ".tmp" / "sub-x").exists()


def test_a_copy_of_a_copy_keeps_the_steps_that_made_it(tmp_path):
    """The muscle metric filters the filtered copy again: its copy is named
    after both steps, in the same subject folder."""
    path = _fif(str(tmp_path / "ds"))
    out = tmp_path / "out" / "MEEGqc"
    raw, _, _, _ = loading.load_data(path)
    rec = recording_from_raw(path)
    first = imq.save_meg_with_suffix(path, _analysis(out), rec, raw, "FILTERED")
    second = imq.save_meg_with_suffix(first, _analysis(out), rec, raw, "MUSCLE_FILTERED")
    assert os.path.basename(first) == "sub-01_task-rest_meg_FILTERED.fif"
    assert os.path.basename(second) == "sub-01_task-rest_meg_FILTERED_MUSCLE_FILTERED.fif"
    assert os.path.dirname(first) == os.path.dirname(second) == str(out / ".tmp" / "sub-01")


def test_an_eeg_recording_gets_its_montage_under_mne_s_current_names():
    """``montage = auto`` finds the 10-05 positions by channel name under the
    names MNE 1.13 gives them: it deprecates standard_1005 and standard_1020
    (the same positions) and removes them in MNE 1.14."""
    import warnings
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Cz", "Pz"]
    raw = mne.io.RawArray(np.zeros((len(names), 100)), mne.create_info(names, 100.0, "eeg"), verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        raw, text = loading.apply_eeg_montage(raw, {"montage": "auto"})
    assert text.startswith("Auto-detected montage: colin27_1005 (12/12 channels matched")
    assert set(raw.get_montage().get_positions()["ch_pos"]) == set(names)
