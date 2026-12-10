"""The recording's own notes kept (step 3.4b, item 3): initial processing
reads back the temporary FIF copy it made, and what that reading says (no
active shielding, no EEG positions or reference) replaced what the recording
itself had said, so the report's initial information lost the MaxShield
note of a MEGIN recording made with active shielding and every EEG
recording's notes. The notes are the recording's; nothing but the data is
taken from the copy."""
from __future__ import annotations

import os
from pathlib import Path

import mne
import numpy as np
import pytest

from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.outputs import Analysis, recording_from_raw
from meg_qc.calculation import loading
from meg_qc.calculation import settings_reading

SETTINGS = os.path.join(os.path.dirname(os.path.dirname(imq.__file__)), "settings", "settings.ini")
TESTING = Path(mne.get_config("MNE_DATASETS_TESTING_PATH") or Path.home() / "mne_data") / "MNE-testing-data"
MAXSHIELD = TESTING / "SSS" / "test_move_anon_raw.fif"


def _process(tmp_path, path, **default):
    settings = settings_reading.get_all_config_params(SETTINGS)
    settings["default"].update(default)
    analysis = Analysis(root=tmp_path / "out" / "MEEGqc", source=tmp_path / "out" / "MEEGqc", dataset=tmp_path / "ds")
    out = imq.initial_processing(settings["default"], settings["Filtering"], settings["Epoching"], path, analysis,
                                 recording_from_raw(path), settings["EEG_settings"])
    return out[0], out[11]          # the family and the notes


def _recording(folder, datatype, names, types):
    info = mne.create_info(names, 250.0, types)
    for ch in info["chs"]:
        if ch["kind"] == 1:
            ch["coil_type"] = 3012 if ch["unit"] == 201 else 3022
            ch["loc"][3:12] = np.eye(3).ravel()
    raw = mne.io.RawArray(np.random.default_rng(1).normal(0, 1e-6, (len(names), 2500)), info, verbose=False)
    path = folder / "ds" / "sub-01" / datatype / f"sub-01_task-rest_{datatype}.fif"
    path.parent.mkdir(parents=True)
    raw.save(path, verbose=False)
    return str(path)


def test_the_recording_s_note_is_kept_not_the_copy_s(tmp_path, monkeypatch):
    """Whatever the copy's reading says, the notes are those the reading of
    the recording itself gave."""
    path = _recording(tmp_path, "meg", ["MEG0111", "MEG0112", "MEG0113"], ["mag", "grad", "grad"])
    real = loading.load_data

    def recording_says(file_path, preload=False):
        raw, _notes, family, modality = real(file_path, preload)
        said = "<p>the copy</p>" if "FILTERED" in str(file_path) else "<p>the recording</p>"
        return raw, said, family, modality

    monkeypatch.setattr(imq, "load_data", recording_says)
    family, notes = _process(tmp_path, path)
    assert (family, notes) == ("Triux", "<p>the recording</p>")


def test_an_eeg_recording_s_notes_are_kept(tmp_path):
    """Where its electrodes came from and how it was referenced: in the
    notes, as the recording's header steps said them."""
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Cz", "Pz"]
    path = _recording(tmp_path, "eeg", names, ["eeg"] * len(names))
    family, notes = _process(tmp_path, path)
    assert family == "EEG"
    assert "Auto-detected montage: colin27_1020" in notes or "Auto-detected montage: colin27_1005" in notes
    assert "average" in notes.lower() and notes.startswith("<p>") and notes.endswith("</p>")


@pytest.mark.skipif(not MAXSHIELD.exists(), reason="MNE testing data (SSS/test_move_anon_raw.fif) not here")
def test_a_maxshield_recording_s_note_is_kept(tmp_path):
    """MNE's MaxShield test recording (internal active shielding: MNE reads it
    only with allow_maxshield): the note is said, and kept through initial
    processing (its first 5 s)."""
    raw, notes, family, modality = loading.load_data(str(MAXSHIELD))
    assert (notes, family, modality) == (loading.MAXSHIELD_NOTE, "Triux", "meg")
    folder = tmp_path / "ds" / "sub-01" / "meg"
    folder.mkdir(parents=True)
    path = folder / "sub-01_task-rest_meg.fif"
    os.symlink(MAXSHIELD, path)
    family, notes = _process(tmp_path, str(path), crop_tmin=0, crop_tmax=5)
    assert family == "Triux"
    assert notes == loading.MAXSHIELD_NOTE


def test_the_maxshield_note_is_spelled_right():
    for word in ("measurements", "shielding", "assessing"):
        assert word in loading.MAXSHIELD_NOTE
    for typo in ("measuremnts", "shileding", "assesing"):
        assert typo not in loading.MAXSHIELD_NOTE
