"""Small fixes of step 3.4b, item 5, outside the GUI: the settings file's
comments state the default its value is (``psd_step_size`` said 0.5 while
it is 1), the channel summary's coordinates are described as what they are
(device coordinates for MEG, head coordinates for EEG), and a montage name
MNE renamed is read as MNE reads it, with what MNE says of it said."""
from __future__ import annotations

import re
import warnings
from importlib.resources import files

import mne
import numpy as np
import pytest

from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.outputs import columns

#: A comment whose stated default its value no longer is, reported and not
#: changed (the value is what MEEGqc computes with): [ECG] allowed_range_of_peaks_stds
#: says 0.05 and holds 0.14.
REPORTED = {("ECG", "allowed_range_of_peaks_stds")}


def _numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def _stated_defaults():
    """``(section, key, value, the comment's default)`` of every key whose
    comment states a default."""
    out, section, comment = [], None, []
    for line in (files("meg_qc") / "settings" / "settings.ini").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            section, comment = line[1:-1], []
        elif line.startswith(("#", ";")):
            comment.append(line.lstrip("#; "))
        elif "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            said = re.search(r"Default:+\s*(?:by mne:\s*)?(.+)", " ".join(comment))
            if said:
                out.append((section, key, value, said.group(1)))
            comment = []
    return out


def _agree(value: str, default: str) -> bool:
    numbers = _numbers(value)
    if numbers and re.fullmatch(r"[-\d., ]+", value):
        return _numbers(default)[:len(numbers)] == numbers
    return default.split()[0].strip(".,;").lower() == value.lower()


def test_every_comment_states_the_default_its_value_is():
    stated = _stated_defaults()
    assert len(stated) > 30
    wrong = [(s, k, v, d) for s, k, v, d in stated if (s, k) not in REPORTED and not _agree(v, d)]
    assert wrong == []
    assert ("PSD", "psd_step_size", "1", "1 Hz") in stated


def test_the_check_of_the_comments_catches_a_wrong_default():
    assert not _agree("1", "0.5 Hz") and not _agree("0.14", "0.05") and not _agree("110, 140", "110, 150 Hz")
    assert _agree("1", "1 Hz") and _agree("True", "True") and _agree("110, 140", "110, 140 Hz")
    assert _agree("auto", "auto") and not _agree("auto", "events")


def test_the_channel_summary_s_coordinates_are_described_as_they_are():
    x = columns.COLUMNS["channel_summary"]["x"]
    assert "device coordinates for MEG" in x and "head coordinates" in x and "for EEG" in x
    # The channel tables (Sensors and the metrics') say the same.
    assert "device coordinates for MEG, head coordinates for EEG" in columns.COLUMNS["channel_table"]["Sensor_location_0"]


def _eeg(names):
    info = mne.create_info(names, 100.0, "eeg")
    return mne.io.RawArray(np.zeros((len(names), 100)), info, verbose=False)


@pytest.mark.parametrize("old, new", [("standard_1020", "colin27_1020"), ("standard_1005", "colin27_1005")])
def test_a_renamed_montage_is_read_as_mne_reads_it_and_mne_s_warning_is_said(old, new):
    names = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "Cz"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # MNE's warning is caught and said, never raised nor lost
        raw, said = imq.apply_eeg_montage(_eeg(names), {"montage": old})
    assert said.startswith(f"Applied montage: {old} (MNE: ") and new in said and "deprecated" in said
    as_mne_reads = _eeg(names)
    as_mne_reads.set_montage(mne.channels.make_standard_montage(new))
    for ch, same in zip(raw.info["chs"], as_mne_reads.info["chs"]):
        assert np.allclose(ch["loc"][:3], same["loc"][:3], rtol=0, atol=1e-12)


def test_a_montage_mne_does_not_rename_says_nothing_more():
    raw, said = imq.apply_eeg_montage(_eeg(["Fp1", "Fp2", "Cz"]), {"montage": "colin27_1020"})
    assert said == "Applied montage: colin27_1020"
