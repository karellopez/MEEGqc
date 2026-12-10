"""The acquisition system, named as the recording states it and decided from
the recording itself (step M3.4, item A): the system's name from the coils
and the header, the planar or axial decision every reader takes from it, and
initial processing deciding it from the original recording, never from the
temporary FIF copy it reads back (which read as TRIUX for every MEGIN and
CTF recording). No test data: synthetic recordings."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import mne
import pytest

from meg_qc import systems as S
from meg_qc.bids_files import bids_channel_type
from meg_qc.systems import amplitude_scale_unit
from meg_qc.calculation import loading
from meg_qc.calculation import lobes
from meg_qc.calculation import settings_reading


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
    # A type with no display unit keeps its values (stimulus, misc).
    assert amplitude_scale_unit("misc", system) == (1.0, "a.u.")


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
    real = loading.load_data

    def copy_says_eeg(file_path, preload=False):
        raw, shielding, system, modality = real(file_path, preload)
        if "FILTERED" in str(file_path):
            return raw, shielding, "EEG", "eeg"
        return raw, shielding, system, modality

    monkeypatch.setattr(imq, "load_data", copy_says_eeg)
    settings = settings_reading.get_all_config_params(str(imq.os.path.join(
        imq.os.path.dirname(imq.os.path.dirname(imq.__file__)), "settings", "settings.ini")))
    analysis = Analysis(root=tmp_path / "out" / "MEEGqc", source=tmp_path / "out" / "MEEGqc", dataset=tmp_path / "ds")
    out = imq.initial_processing(settings["default"], settings["Filtering"], settings["Epoching"], path,
                                 analysis, recording_from_raw(path), settings["EEG_settings"])
    meg_system, sensors = out[0], out[13]
    assert meg_system == "Triux"
    table = sensors[0].content
    assert set(table["System"]) == {"Vectorview"}


# --------------------------------------------------------------------------- #
# The family, from the coils, never from the file's format (step 3.4b, item 1)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("system, family", [
    ("Vectorview", "Triux"), ("TRIUX", "Triux"), ("MEGIN 306", "Triux"), ("Neuromag 122", "Triux"),
    ("CTF 275", "CTF"), ("CTF 151", "CTF"), ("CTF 64", "CTF"), ("CTF", "CTF"),
    ("EEG", "EEG"),
    ("KIT", "OTHER"), ("4D Magnes 3600", "OTHER"), ("QuSpin OPM", "OTHER"), ("MEG", "OTHER"), ("OTHER", "OTHER"),
    (None, "OTHER"), ("", "OTHER"),
])
def test_the_family_follows_from_the_name(system, family):
    assert S.family(system) == family


def test_every_name_the_coils_give_has_its_family():
    """Every system :func:`system_name` can name falls in the family its coils
    belong to: MEGIN coils (2, 3xxx) the MEGIN family, CTF's axial gradiometer
    the CTF family, the rest OTHER."""
    cases = {3012: "Triux", 3022: "Triux", 2: "Triux", 5001: "CTF", 6001: "OTHER", 4001: "OTHER",
             7001: "OTHER", 7501: "OTHER", 8001: "OTHER", 8101: "OTHER", 8201: "OTHER", 9001: "OTHER",
             9101: "OTHER", 1: "OTHER"}
    for coil, family in cases.items():
        for n in (64, 151, 275):
            assert S.family(S.system_name(_chs([coil] * n))) == family, (coil, n)
    assert S.family(S.system_name(_chs([5001]), modality="eeg")) == "EEG"


def _saved(folder, name, names, types, coil, kind_unit=None):
    """A short recording saved as FIF under ``name``: ``coil`` for its MEG
    channels (with a CTF compensation grade in the upper bits when given)."""
    info = mne.create_info(names, 200.0, types)
    for ch in info["chs"]:
        if ch["kind"] == 1:
            ch["coil_type"] = coil
        ch["loc"][:3] = np.random.default_rng(len(ch["ch_name"])).normal(0, 0.05, 3)
        ch["loc"][3:12] = np.eye(3).ravel()
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-12, (len(names), 400)), info, verbose=False)
    path = folder / name
    raw.save(path, verbose=False)
    return str(path)


def test_a_ctf_recording_stored_as_fif_is_ctf(tmp_path):
    """ds_007353's MEG recordings are a CTF 275's, stored as FIF: their family is
    CTF (it was Triux, by the format), so their axial gradiometers are typed
    grad, for the readings of the recording itself (ECG, EOG, head motion) too."""

    names = [f"MLC{k:02d}-4504" for k in range(11, 17)] + [f"MRF{k:02d}-4504" for k in range(11, 15)]
    ctf = _saved(tmp_path, "sub-01_task-x_meg.fif", names, ["mag"] * len(names), 5001 | (3 << 16))
    raw, notes, family, modality = loading.load_data(ctf)
    assert (family, modality, notes) == ("CTF", "meg", "")
    raw, channels, _notes = loading.prepare_header(raw, ctf, family)
    assert sorted(channels["grad"]) == sorted(names) and channels["mag"] == []
    prepared, _n, family, _m = loading.load_data(loading.PreparedRecording(ctf))
    assert family == "CTF" and set(prepared.get_channel_types(picks="meg")) == {"grad"}
    # A MEGIN recording stored as FIF stays in the MEGIN family, and a system
    # MEEGqc groups no brain areas for is OTHER, whatever its format.
    megin = _saved(tmp_path, "sub-01_task-y_meg.fif", ["MEG0111", "MEG0112", "MEG0113"], ["mag", "grad", "grad"], 3012)
    assert loading.load_data(megin)[2] == "Triux"
    kit = _saved(tmp_path, "sub-01_task-z_meg.fif", ["MEG 001", "MEG 002"], ["mag", "mag"], 6001)
    assert loading.load_data(kit)[2] == "OTHER"
    eeg = _saved(tmp_path, "sub-01_task-w_eeg.fif", ["Fz", "Cz"], ["eeg", "eeg"], 0)
    assert loading.load_data(eeg)[2] == "EEG"


CTF_TESTING = mne.get_config("MNE_DATASETS_TESTING_PATH") or str(Path.home() / "mne_data")
CTF_DS = Path(CTF_TESTING) / "MNE-testing-data" / "CTF" / "testdata_ctf.ds"


@pytest.mark.skipif(not (CTF_DS.exists() and CTF_DS.with_name("testdata_ctf.ds_raw.fif").exists()),
                    reason="MNE testing data (CTF/testdata_ctf.ds and its FIF copy) not here")
def test_a_ctf_recording_reads_alike_as_ds_and_as_fif():
    """MNE's CTF test recording and its FIF copy: the same family, the same
    channels typed grad, the same brain areas and system for every channel."""
    from meg_qc.calculation.objects import QC_channel

    def channels_of(path):
        raw, _notes, family, modality = loading.load_data(str(path))
        system = S.recording_system(raw.info, modality)
        raw, channels, _n = loading.prepare_header(raw, str(path), family)
        objs = {k: [QC_channel(name=n, type=k) for n in v] for k, v in channels.items()}
        objs = lobes.add_3d_ch_locations(raw, objs)
        objs, _said = lobes.assign_channels_properties(objs, family, system)
        return family, {ch.name: (ch.type, ch.lobe, ch.lobe_color, ch.system) for v in objs.values() for ch in v}

    family_ds, as_ds = channels_of(CTF_DS)
    family_fif, as_fif = channels_of(CTF_DS.with_name("testdata_ctf.ds_raw.fif"))
    assert family_ds == family_fif == "CTF"
    assert as_fif == as_ds
    assert {v[0] for v in as_ds.values() if v[0] in ("mag", "grad")} == {"grad"}
    assert {v[3] for v in as_ds.values()} == {"CTF 275"}
    assert {"Left Frontal", "Right Occipital", "Central"} <= {v[1] for v in as_ds.values()}
