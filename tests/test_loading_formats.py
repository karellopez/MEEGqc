"""Reading a recording by its format (meg_qc.calculation.loading), with no
data needed: FIF files written here (split into parts, named ``_meg`` or
``_eeg``), the other formats' readers stood in by MNE recordings (the
dispatch is what is tested: which reader, which notes, which modality), a
CTF folder whose reader is stood in, MaxShield's second reading, the
montage passes and the channels.tsv a recording may lack."""
from __future__ import annotations

import contextlib
import io

import mne
import numpy as np
import pytest

from meg_qc.calculation import loading


def _raw(names, types, sfreq=250.0, seconds=4.0):
    data = np.random.default_rng(0).normal(size=(len(names), int(sfreq * seconds))) * 1e-12
    return mne.io.RawArray(data, mne.create_info(names, sfreq, types), verbose=False)


def _load(path, **kw):
    with contextlib.redirect_stdout(io.StringIO()) as said:
        out = loading.load_data(str(path), **kw)
    return out, said.getvalue()


def test_a_fif_recording_named_meg_without_meg_channels_is_eeg(tmp_path):
    path = tmp_path / "sub-01_task-x_meg.fif"
    _raw(["Fz", "Cz"], ["eeg", "eeg"]).save(path, verbose=False)
    (raw, notes, family, modality), said = _load(path)
    assert (notes, modality, family) == ("", "eeg", "EEG")
    assert "FIF file has suffix _meg but contains no MEG channels" in said
    assert said.count("Recording duration: 0.07 min") == 2      # the FIF's and the EEG recording's


def test_a_fif_recording_named_eeg_is_an_eeg_recording(tmp_path):
    path = tmp_path / "sub-01_task-x_eeg.fif"
    _raw(["MEG0111", "Fz"], ["mag", "eeg"]).save(path, verbose=False)
    (raw, notes, family, modality), said = _load(path)
    assert modality == "eeg" and "FIF file classified as independent EEG recording (BIDS suffix _eeg)." in said


def test_a_split_fif_recording_is_read_whole_from_its_first_part(tmp_path):
    raw = _raw([f"MEG{k:03d}1" for k in range(1, 41)], ["mag"] * 40, sfreq=1000.0, seconds=30.0)
    raw.save(tmp_path / "sub-01_task-x_meg.fif", split_size="5MB", split_naming="bids", verbose=False)
    parts = sorted(p.name for p in tmp_path.glob("*.fif"))
    assert len(parts) > 1 and parts[0] == "sub-01_task-x_split-01_meg.fif"
    (read, _notes, _family, modality), said = _load(tmp_path / parts[0])
    assert modality == "meg" and f"Split FIF detected with {len(parts)} parts" in said
    assert read.n_times == raw.n_times


def test_a_path_without_its_part_number_finds_the_first_part(tmp_path):
    raw = _raw(["MEG0111", "MEG0112"], ["mag", "grad"])
    raw.save(tmp_path / "rec-1.fif", verbose=False)
    (read, _notes, _family, _modality), said = _load(tmp_path / "rec.fif")
    assert f"Using split FIF part: {tmp_path / 'rec-1.fif'}" in said and read.n_times == raw.n_times
    assert loading.first_split_part(str(tmp_path / "missing.txt")) == str(tmp_path / "missing.txt")
    assert loading.first_split_part(str(tmp_path / "other.fif")) == str(tmp_path / "other.fif")


def test_numbered_split_parts_are_found_too(tmp_path):
    for name in ("rec-2.fif", "rec-1.fif"):
        (tmp_path / name).write_bytes(b"")
    assert loading.first_split_part(str(tmp_path / "rec.fif")) == str(tmp_path / "rec-1.fif")


def test_a_maxshield_recording_is_read_again_and_said(tmp_path, monkeypatch):
    path = tmp_path / "sub-01_task-x_meg.fif"
    _raw(["MEG0111", "MEG0112"], ["mag", "grad"]).save(path, verbose=False)
    real = mne.io.read_raw_fif
    calls = []

    def maxshield(fname, allow_maxshield=False, **kw):
        calls.append(allow_maxshield)
        if not allow_maxshield:
            raise ValueError("This file contains raw Internal Active Shielding data")
        return real(fname, allow_maxshield=allow_maxshield, **kw)

    monkeypatch.setattr(mne.io, "read_raw_fif", maxshield)
    (raw, notes, family, modality), said = _load(path)
    assert calls == [False, True] and notes == loading.MAXSHIELD_NOTE and modality == "meg"


@pytest.mark.parametrize("name, reader, word", [
    ("x_eeg.edf", "read_raw_edf", "EDF"), ("x_eeg.EDF", "read_raw_edf", "EDF"), ("x_eeg.bdf", "read_raw_bdf", "BDF"),
    ("x_eeg.vhdr", "read_raw_brainvision", "BrainVision"), ("x_eeg.set", "read_raw_eeglab", "EEGLAB"),
    ("x_eeg.cnt", "read_raw_cnt", "Neuroscan CNT"), ("x_eeg.mff", "read_raw_egi", "EGI/MFF"),
])
def test_each_eeg_format_is_read_by_its_reader(tmp_path, monkeypatch, name, reader, word):
    path = tmp_path / name
    if name.endswith(".mff"):
        path.mkdir()
    else:
        path.write_bytes(b"")
    seen = []
    monkeypatch.setattr(mne.io, reader, lambda fname, preload, verbose: seen.append((fname, preload))
                        or _raw(["Fz", "Cz"], ["eeg", "eeg"]))
    (raw, notes, family, modality), said = _load(path, preload=True)
    assert seen == [(str(path), True)] and (notes, family, modality) == ("", "EEG", "eeg")
    assert f"Loading {word} data..." in said


def test_an_mff_file_that_is_no_folder_and_any_other_format_are_refused(tmp_path):
    for name in ("x_eeg.mff", "x_meg.sqd", "x_meg.ds"):
        (tmp_path / name).write_bytes(b"")
        with pytest.raises(ValueError, match="Unsupported file format or file does not exist"):
            loading.load_data(str(tmp_path / name))


@pytest.mark.parametrize("name, modality, said", [
    ("sub-01_task-x_meg.ds", "meg", "Loading CTF data..."),
    ("sub-01_task-x_eeg.ds", "eeg", "CTF .ds file classified as independent EEG recording (BIDS suffix _eeg)."),
])
def test_a_ctf_folder_is_read_by_the_ctf_reader(tmp_path, monkeypatch, name, modality, said):
    folder = tmp_path / name
    folder.mkdir()
    monkeypatch.setattr(loading, "_read_ctf", lambda path, preload: _raw(["MLC11-4408", "MRC11-4408"], ["mag", "mag"]))
    (raw, notes, family, got), text = _load(folder)
    assert got == modality and said in text


def test_a_ctf_folder_named_meg_without_meg_channels_is_eeg(tmp_path, monkeypatch):
    folder = tmp_path / "sub-01_task-x_meg.ds"
    folder.mkdir()
    monkeypatch.setattr(loading, "_read_ctf", lambda path, preload: _raw(["Fz", "Cz"], ["eeg", "eeg"]))
    (_raw_, _notes, _family, modality), said = _load(folder)
    assert modality == "eeg" and "CTF .ds file has suffix _meg but contains no MEG channels" in said


def test_the_channels_tsv_a_recording_lacks_or_cannot_be_read_is_said(tmp_path, capsys):
    raw = _raw(["Fz", "Cz"], ["eeg", "eeg"])
    path = str(tmp_path / "sub-01_task-x_eeg.edf")
    assert loading._apply_bids_channel_types(raw, path) == (raw, "")
    assert "No channels.tsv found at" in capsys.readouterr().out
    tsv = tmp_path / "sub-01_task-x_channels.tsv"
    tsv.write_text("label\tkind\nFz\tEEG\n")
    assert loading._apply_bids_channel_types(raw, path) == (raw, "")
    assert "channels.tsv missing required columns (name, type); skipping." in capsys.readouterr().out
    tsv.write_bytes(b"\xff\xfe\x00\x01name\ttype")
    loading._apply_bids_channel_types(raw, path)
    assert "Could not read channels.tsv" in capsys.readouterr().out or "missing required columns" in capsys.readouterr().out


def _eeg(names):
    return mne.io.RawArray(np.zeros((len(names), 100)), mne.create_info(names, 100.0, ["eeg"] * len(names)),
                           verbose=False)


def test_the_auto_montage_matches_names_as_they_are_or_without_their_reference(capsys):
    raw, said = loading.apply_eeg_montage(_eeg(["Fp1", "Fp2", "Cz", "XX1"]), {"montage": "auto"})
    assert said.startswith("Auto-detected montage: colin27_1005 (3/4 channels matched; without a position: XX1")
    raw, said = loading.apply_eeg_montage(_eeg(["Fp1-M2", "Fp2-M2", "Cz-M2", "Pz-M2"]), {"montage": "auto"})
    assert "after stripping reference suffixes from 4 channel(s)" in said and raw.ch_names[0] == "Fp1"
    assert "Attempting montage match after stripping" in capsys.readouterr().out
    raw, said = loading.apply_eeg_montage(_eeg(["A1x", "B2x"]), {"montage": "auto"})
    assert said.startswith("Could not auto-detect EEG montage from channel names.")
    assert loading.apply_eeg_montage(_raw(["MEG0111"], ["mag"]), {"montage": "auto"})[1] == \
        "No EEG channels found: montage not applied."


def test_a_named_montage_is_applied_or_its_failure_said():
    raw, said = loading.apply_eeg_montage(_eeg(["Fp1", "Fp2", "Cz"]), {"montage": "standard_1020"})
    assert said.startswith("Applied montage: standard_1020")
    raw, said = loading.apply_eeg_montage(_eeg(["Fp1", "Cz"]), {"montage": "no_such_montage"})
    assert said.startswith("Failed to apply montage no_such_montage:")
    # A montage MNE does not have, on channels named with their reference: renamed, then the failure said
    # (the montage that could not be made is not there to set; reported in Q1).
    raw, said = loading.apply_eeg_montage(_eeg(["Fp1-M2", "Cz-M2"]), {"montage": "no_such_montage"})
    assert said.startswith("Failed to apply montage no_such_montage: cannot access local variable 'montage'")
    assert raw.ch_names == ["Fp1", "Cz"]
