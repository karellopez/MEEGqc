"""The acquisition system, named as the recording states it and decided from
the recording itself (step M3.4, item A): the system's name from the coils
and the header, the planar or axial decision every reader takes from it, and
initial processing deciding it from the original recording, never from the
temporary FIF copy it reads back (which read as TRIUX for every MEGIN and
CTF recording). No test data: synthetic recordings."""
from __future__ import annotations

import numpy as np
import mne
import pytest

from meg_qc import systems as S
from meg_qc.bids_files import bids_channel_type
from meg_qc.summaries import amplitude_scale_unit


def _chs(coils, kind=1):
    return [{"kind": kind, "coil_type": c} for c in coils]


@pytest.mark.parametrize("coils, description, device, expected", [
    ([3012, 3013, 3022], "", None, "Vectorview"),           # the first magnetometer type: Vectorview's only
    ([3012, 3013, 3024], "Vectorview system", None, "Vectorview"),
    ([3012, 3013, 3024], "account for X VectorView system", None, "Vectorview"),
    ([3012, 3013, 3024], "TRIUX system", None, "TRIUX"),
    ([3012, 3013, 3024], "", {"type": "TRIUX", "model": "neo"}, "TRIUX"),
    ([3012, 3013, 3024], "Anonymized", None, "MEGIN 306"),  # the model unstated: the family
    ([2] * 122, "", None, "Neuromag 122"),
    ([5001] * 273, "", None, "CTF 275"),
    ([5001] * 151, "", None, "CTF 151"),
    ([5001] * 64, "", None, "CTF 64"),
    ([6001] * 157, "", None, "KIT"),
    ([4001] * 248, "", None, "4D Magnes 3600"),
    ([4001] * 148, "", None, "4D Magnes 2500"),
    ([7001] * 70, "", None, "BabySQUID"),
    ([7501] * 123, "", None, "ARTEMIS123"),
    ([8001] * 30, "", None, "QuSpin OPM"),
    ([8101] * 30, "", None, "FieldLine OPM"),
    ([8201] * 30, "", None, "Kernel Flux"),
    ([9001] * 30, "", None, "KRISS"),
    ([9101] * 30, "", None, "Compumedics"),
    ([1] * 3, "", None, "MEG"),                             # a coil MEEGqc does not know
])
def test_a_meg_system_is_named_as_the_recording_states_it(coils, description, device, expected):
    assert S.system_name(_chs(coils), description=description, device_info=device) == expected


def test_an_eeg_recording_s_system_is_eeg_and_a_recording_without_meg_channels_is_unknown():
    assert S.system_name(_chs([3012]), modality="eeg") == "EEG"
    assert S.system_name(_chs([3012], kind=2)) == "MEG"
    # The reference channels (kind 301) of a CTF system do not name it.
    assert S.system_name(_chs([5002] * 29, kind=301) + _chs([5001] * 270)) == "CTF 275"


def test_the_coil_types_are_mne_s():
    from mne.io.constants import FIFF
    assert S.MEG_CHANNEL == FIFF.FIFFV_MEG_CH
    assert S.NEUROMAG_122 == FIFF.FIFFV_COIL_NM_122
    assert S.VV_MAG_T1 == FIFF.FIFFV_COIL_VV_MAG_T1
    assert (S.MAGNES_MAG, S.MAGNES_GRAD) == (FIFF.FIFFV_COIL_MAGNES_MAG, FIFF.FIFFV_COIL_MAGNES_GRAD)
    assert S.CTF_GRAD == FIFF.FIFFV_COIL_CTF_GRAD and S.KIT_GRAD == FIFF.FIFFV_COIL_KIT_GRAD
    assert S.BABY_GRAD == FIFF.FIFFV_COIL_BABY_GRAD and S.ARTEMIS123_GRAD == FIFF.FIFFV_COIL_ARTEMIS123_GRAD
    assert S.QUSPIN_OPM == (FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG, FIFF.FIFFV_COIL_QUSPIN_ZFOPM_MAG2)
    assert S.FIELDLINE_OPM == FIFF.FIFFV_COIL_FIELDLINE_OPM_MAG_GEN1
    assert S.KERNEL_OPM == FIFF.FIFFV_COIL_KERNEL_OPM_MAG_GEN1
    assert S.KRISS_GRAD == FIFF.FIFFV_COIL_KRISS_GRAD
    assert S.COMPUMEDICS_GRAD == (FIFF.FIFFV_COIL_COMPUMEDICS_ADULT_GRAD, FIFF.FIFFV_COIL_COMPUMEDICS_PEDIATRIC_GRAD)


@pytest.mark.parametrize("system, axial", [
    ("CTF 275", True), ("CTF", True), ("4D Magnes 3600", True), ("KIT", True), ("BabySQUID", True),
    ("ARTEMIS123", True), ("KRISS", True), ("Compumedics", True),
    ("Vectorview", False), ("TRIUX", False), ("MEGIN 306", False), ("Neuromag 122", False), ("EEG", False),
    ("OTHER", False), (None, False), ("", False),
])
def test_the_name_decides_planar_or_axial_everywhere(system, axial):
    assert S.is_axial(system) is axial
    assert amplitude_scale_unit("grad", system) == ((1e15, "fT") if axial else (1e13, "fT/cm"))
    assert bids_channel_type("grad", system, None) == ("MEGGRADAXIAL" if axial else "MEGGRADPLANAR")
    # Magnetometers and EEG do not depend on it.
    assert amplitude_scale_unit("mag", system) == (1e15, "fT")
    assert amplitude_scale_unit("eeg", system) == (1e6, "µV")


def test_recording_system_reads_an_mne_info():
    info = mne.create_info(["MEG0111", "MEG0112"], 1000.0, ["mag", "grad"])
    with info._unlock():
        info["description"] = "TRIUX system"
    assert S.recording_system(info, "meg") == "TRIUX"
    assert S.recording_system(info, "eeg") == "EEG"


# --------------------------------------------------------------------------- #
# Initial processing decides it from the recording, not from its copy
# --------------------------------------------------------------------------- #
def _meg_recording(folder):
    """A FIF recording of a MEGIN Vectorview (VV_MAG_T1 magnetometers) in a BIDS folder."""
    import os
    names = ["MEG0111", "MEG0112", "MEG0113", "MEG0121", "MEG0122", "MEG0123"]
    info = mne.create_info(names, 200.0, ["mag", "grad", "grad"] * 2)
    for ch in info["chs"]:
        if ch["kind"] == 1 and ch["unit"] == 112:   # tesla: a magnetometer
            ch["coil_type"] = 3022
        else:
            ch["coil_type"] = 3012
        ch["loc"][:3] = np.random.default_rng(len(ch["ch_name"])).normal(0, 0.05, 3)
        ch["loc"][3:12] = np.eye(3).ravel()
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-12, (len(names), 2000)), info, verbose=False)
    path = os.path.join(folder, "sub-01", "meg", "sub-01_task-rest_meg.fif")
    os.makedirs(os.path.dirname(path))
    raw.save(path, verbose=False)
    return path


def test_initial_processing_keeps_the_recording_s_own_system(tmp_path, monkeypatch):
    """The copy initial processing reads back is a FIF file whatever the
    recording was: what the copy says of its system must not replace the
    recording's (a CTF recording came back as Triux)."""
    from meg_qc.calculation import initial_meg_qc as imq
    from meg_qc.outputs import Analysis, recording_from_raw

    path = _meg_recording(str(tmp_path / "ds"))
    real = imq.load_data

    def copy_says_eeg(file_path, preload=False):
        raw, shielding, system, modality = real(file_path, preload)
        if "FILTERED" in str(file_path):
            return raw, shielding, "EEG", "eeg"
        return raw, shielding, system, modality

    monkeypatch.setattr(imq, "load_data", copy_says_eeg)
    settings = imq.get_all_config_params(str(imq.os.path.join(
        imq.os.path.dirname(imq.os.path.dirname(imq.__file__)), "settings", "settings.ini")))
    analysis = Analysis(root=tmp_path / "out" / "MEEGqc", source=tmp_path / "out" / "MEEGqc", dataset=tmp_path / "ds")
    out = imq.initial_processing(settings["default"], settings["Filtering"], settings["Epoching"], path,
                                 analysis, recording_from_raw(path), settings["EEG_settings"])
    meg_system, sensors = out[0], out[13]
    assert meg_system == "Triux"
    table = sensors[0].content
    assert set(table["System"]) == {"Vectorview"}
