"""Reading a recording by its format (meg_qc.calculation.loading), with no
data needed: FIF files written here (split into parts, named ``_meg`` or
``_eeg``), the other formats' readers stood in by MNE recordings (the
dispatch is what is tested: which reader, which notes, which modality), a
CTF folder whose reader is stood in, MaxShield's second reading, the
montage passes and the channels.tsv a recording may lack."""
from __future__ import annotations

import contextlib
import io
import warnings
from unittest import mock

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


# ── an EDF whose channels have different rates, read in parts (C3.8) ─────────

def _mixed_edf(path, seconds=40, slow=64, fast=256, seed=5):
    """An EDF of one-second records: two signals at ``slow`` Hz (two sines and
    noise) and one at ``fast`` Hz, as ds_007181's EEG at 256 Hz beside its
    1,024 Hz channel."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * slow) / slow
    slow_signals = [3000 * np.sin(2 * np.pi * 3.1 * t + k) + 1500 * np.sin(2 * np.pi * 11.3 * t) +
                    300 * rng.standard_normal(t.size) for k in range(2)]
    fast_signal = 2000 * np.sin(2 * np.pi * 7.0 * np.arange(seconds * fast) / fast)
    signals = [np.round(x).astype("<i2") for x in slow_signals + [fast_signal]]
    samples, labels = [slow, slow, fast], ["Fp1", "Fp2", "ECG"]

    def field(values, size):
        return b"".join(str(v).encode("latin-1").ljust(size)[:size] for v in values)

    head = b"0".ljust(8) + b"".ljust(80) + b"".ljust(80) + b"01.01.01" + b"00.00.00"
    head += str(256 * 4).encode().ljust(8) + b"".ljust(44) + str(seconds).encode().ljust(8) + b"1".ljust(8)
    head += b"3".ljust(4) + field(labels, 16) + field([""] * 3, 80) + field(["uV"] * 3, 8)
    head += field([-32768] * 3, 8) + field([32767] * 3, 8) + field([-32768] * 3, 8) + field([32767] * 3, 8)
    head += field([""] * 3, 80) + field(samples, 8) + field([""] * 3, 32)
    records = b"".join(b"".join(x[r * n:(r + 1) * n].tobytes() for x, n in zip(signals, samples))
                       for r in range(seconds))
    path.write_bytes(head + records)
    return path


def _lazy_and_whole(tmp_path):
    path = _mixed_edf(tmp_path / "sub-01_task-sleep_eeg.edf")
    with mne.utils.use_log_level("ERROR"):
        return mne.io.read_raw_edf(path, verbose="ERROR"), mne.io.read_raw_edf(path, preload=True, verbose="ERROR")


def test_only_a_lazily_read_edf_with_slower_channels_is_read_by_whole_records(tmp_path):
    lazy, whole = _lazy_and_whole(tmp_path)
    assert loading.record_samples(lazy) == 256 and loading.record_samples(whole) is None
    assert loading.record_samples(_raw(["Cz"], ["eeg"])) is None
    one_rate = _mixed_edf(tmp_path / "one_rate.edf", slow=256)
    assert loading.record_samples(mne.io.read_raw_edf(one_rate, verbose="ERROR")) is None


def test_a_crop_of_an_edf_with_slower_channels_is_its_part_of_the_whole_file(tmp_path):
    """MNE upsamples the slower channels in each read, and a read that does
    not start and end at a record misplaces their samples (ds_007181's 120 s
    crop held 121 s of its EEG); the crop is read from whole records with a
    margin, its samples those MNE gives when it reads the file whole, its
    header the crop's, and MNE has nothing to warn of."""
    lazy, whole = _lazy_and_whole(tmp_path)
    expected = whole.copy().crop(10, 20.5)
    direct = lazy.copy().crop(10, 20.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = loading.crop_of_file(lazy, 10, 20.5)
    assert got.preload and (got.first_samp, got.n_times) == (direct.first_samp, direct.n_times)
    np.testing.assert_array_equal(got.times, direct.times)
    scale = expected.get_data().std()
    np.testing.assert_allclose(got.get_data(), expected.get_data(), rtol=0, atol=1e-2 * scale)
    with mne.utils.use_log_level("ERROR"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        misplaced = np.abs(direct.load_data().get_data()[:2] - expected.get_data()[:2]).max()
    assert misplaced > 0.1 * scale                         # what MNE gives for the same crop read directly
    one_rate = _raw(["Cz"], ["eeg"], seconds=8.0)
    assert np.array_equal(loading.crop_of_file(one_rate, 1, 3).get_data(), one_rate.copy().crop(1, 3).get_data())


def test_parts_of_an_edf_with_slower_channels_are_read_by_whole_records(tmp_path):
    """GQI 2 reads the recording as recorded about ten seconds at a time: each
    part is its share of the file read whole (but within 5 s of the file's own
    ends, where MNE's one resampling of the whole file rings too)."""
    lazy, whole = _lazy_and_whole(tmp_path)
    scale = whole.get_data().std()
    from meg_qc.calculation.gqi2 import amplitude
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pieces = list(amplitude._pieces(lazy, np.arange(3), 640, lazy.n_times // 640))
        for start, stop in ((2560, 5120), (5120, 5160), (3001, 7777)):
            np.testing.assert_allclose(loading.read_span(lazy, [0, 1], start, stop), whole.get_data([0, 1], start, stop),
                                       rtol=0, atol=1e-2 * scale)
    np.testing.assert_allclose(np.hstack([data for _first, _n, data in pieces])[:, 1280:-1280],
                               whole.get_data()[:, 1280:-1280], rtol=0, atol=1e-2 * scale)
    one_rate = _raw(["Cz"], ["eeg"], seconds=8.0)
    assert np.array_equal(loading.read_span(one_rate, [0], 10, 500), one_rate.get_data([0], 10, 500))


def test_the_span_read_is_the_records_holding_the_samples_with_the_margin_within_the_data():
    """Records of 256 samples at 256 Hz, the margin 5 s (5 records): a span
    from 1,000 to 2,000 is read from the record of 1,000 (768) less 1,280 to
    the end of the record of 1,999 (2,048) plus 1,280, cut to the data, in the
    samples of the raw (whose first sample is ``first_samp`` of the file)."""
    from types import SimpleNamespace
    raw = SimpleNamespace(first_samp=0, n_times=40 * 256, info={"sfreq": 256.0})
    assert loading._whole_records(raw, 1000, 2000, 256) == (0, 3328)
    assert loading._whole_records(raw, 3000, 4000, 256) == (1536, 5376)
    assert loading._whole_records(raw, 9000, 10240, 256) == (7680, 10240)
    # A raw starting at sample 1,280 of the file: the records are the file's, the span the raw's samples.
    cropped = SimpleNamespace(first_samp=1280, n_times=30 * 256, info={"sfreq": 256.0})
    assert loading._whole_records(cropped, 3000, 4000, 256) == (1536, 5376)
    assert loading._whole_records(cropped, 100, 7000, 256) == (0, 7680)


def test_a_part_and_a_crop_read_only_their_records_and_the_margin(tmp_path):
    lazy, whole = _lazy_and_whole(tmp_path)
    reads = []
    original = lazy.get_data

    def spy(*args, **kwargs):
        reads.append((kwargs.get("start"), kwargs.get("stop")))
        return original(*args, **kwargs)

    with mock.patch.object(lazy, "get_data", spy):
        loading.read_span(lazy, [0], 3000, 4000)
    assert reads == [(1536, 5376)]
    crops = []
    crop = mne.io.BaseRaw.crop

    def recorded(self, *args, **kwargs):
        crops.append(kwargs)
        return crop(self, *args, **kwargs)

    later = lazy.copy().crop(5, 39.99609375)                 # a raw starting 5 s (1,280 samples) into the file
    with mock.patch.object(mne.io.BaseRaw, "crop", recorded):
        got = loading.crop_of_file(later, 10, 20)
    # 10 s into ``later`` is 15 s into the file: its record (3,840) less 1,280, to the record after 25 s plus 1,280.
    assert crops[1] == {"tmin": later.times[1280], "tmax": later.times[6655]}
    np.testing.assert_allclose(got.get_data(), whole.copy().crop(15, 25).get_data(), rtol=0,
                               atol=1e-2 * whole.get_data().std())


def test_a_part_of_a_recording_of_one_rate_is_read_as_asked():
    raw = _raw(["Cz", "Pz"], ["eeg", "eeg"], seconds=8.0)
    assert np.array_equal(loading.read_span(raw, [1], 10, 500), raw.get_data([1], 10, 500))
