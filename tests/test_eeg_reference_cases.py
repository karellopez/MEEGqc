"""The EEG reference's cases the main tests (tests/test_eeg_reference.py) do
not meet: what is not possible and why, a recording referenced before (its
robust channels taken again), the dataset's eeg.json and channels.tsv that
cannot be read, and the simple metrics an EEG recording's record goes into."""
from __future__ import annotations

import json

import mne
import numpy as np
import pytest

from meg_qc.calculation import eeg_reference as ref

NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Cz", "Pz"]


def _eeg(names=NAMES, placed=True, seconds=10.0, sfreq=250.0):
    data = np.random.default_rng(0).normal(size=(len(names), int(seconds * sfreq))) * 1e-5
    raw = mne.io.RawArray(data, mne.create_info(list(names), sfreq, "eeg"), verbose=False)
    if placed:
        raw.set_montage("standard_1020", on_missing="ignore", verbose=False)
    return raw


def _applied(raw, method, path="sub-01_task-x_eeg.edf", known=None, **settings):
    return ref.apply_reference(raw, {"reference_method": method, **settings}, path, known=known)[1]


@pytest.mark.parametrize("method, names, placed, why", [
    ("average", ["Fz"], True, None),
    ("REST", NAMES, False, "REST needs the position of every electrode it uses"),
    ("REST", NAMES[:3], True, "REST needs at least four placed electrodes"),
    ("laplacian", NAMES[:3], True, "a Laplacian needs at least 4 placed electrodes"),
    ("bipolar", ["Fp1"], True, None),
])
def test_what_is_not_possible_keeps_the_recorded_reference_and_says_why(method, names, placed, why, capsys):
    out = _applied(_eeg(names, placed), method)
    if why:
        assert out.applied == "none" and why in out.not_possible
        assert out.sentence.startswith(f"EEG reference: {method} was not possible: ")
    assert "EEG reference:" in capsys.readouterr().out


def test_every_channel_marked_bad_leaves_no_average_nor_median(tmp_path):
    (tmp_path / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tstatus\n" + "".join(f"{n}\tEEG\tbad\n" for n in NAMES))
    path = str(tmp_path / "sub-01_task-x_eeg.edf")
    for method in ("average", "median"):
        out = _applied(_eeg(), method, path)
        assert out.not_possible == "every EEG channel is marked bad" and out.excluded == {}


def test_a_recording_without_eeg_channels_keeps_its_data():
    raw = mne.io.RawArray(np.zeros((1, 100)), mne.create_info(["MEG0111"], 100.0, "mag"), verbose=False)
    assert _applied(raw, "average").not_possible == "the recording has no EEG channels"


def test_a_recording_referenced_before_takes_its_robust_channels_and_failures_again():
    raw = _eeg()
    known = ref.AppliedReference(setting="robust_average", method="robust_average", applied="robust_average",
                                 channels=NAMES[:-1], excluded={"Pz": ["flat"]}, details={"iterations": 2})
    out = _applied(raw, "robust_average", known=known)
    assert out.channels == NAMES[:-1] and out.excluded == {"Pz": ["flat"]} and out.details == {"iterations": 2}
    known.not_possible = "it was not possible the first time"
    assert _applied(_eeg(), "average", known=known).not_possible == "it was not possible the first time"


def test_the_robust_average_needs_two_good_channels(monkeypatch):
    from meg_qc.calculation import robust_reference

    class Found:
        good, excluded, iterations = ["Fp1"], {"Fp2": ["noisy"]}, 1

    monkeypatch.setattr(robust_reference, "robust_channels", lambda *a, **k: Found())
    out = _applied(_eeg(), "robust_average")
    assert out.not_possible == "fewer than two EEG channels are good enough for the robust average"
    monkeypatch.setattr(robust_reference, "robust_channels",
                        lambda *a, **k: (_ for _ in ()).throw(ValueError("too short for PREP")))
    assert _applied(_eeg(), "robust_average").not_possible == "too short for PREP"


def test_an_eeg_json_that_cannot_be_read_is_passed_and_an_inherited_one_read(tmp_path):
    folder = tmp_path / "sub-01" / "eeg"
    folder.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text("{}")
    (folder / "sub-01_task-x_eeg.json").write_text("{not json")
    (tmp_path / "task-x_eeg.json").write_text(json.dumps({"EEGReference": "Cz", "Manufacturer": None}))
    recorded, name, maker = ref.recorded_reference(folder / "sub-01_task-x_eeg.edf")
    assert (recorded, name, maker) == ("Cz", "task-x_eeg.json", "")


def test_a_channels_tsv_that_cannot_be_read_marks_no_channel(tmp_path, monkeypatch):
    path = tmp_path / "sub-01_task-x_eeg.edf"
    (tmp_path / "sub-01_task-x_channels.tsv").write_text("name\tstatus\nFz\tbad\n")
    assert ref.marked_bad(path) == ["Fz"]
    monkeypatch.setattr("builtins.open", lambda *a, **k: (_ for _ in ()).throw(OSError("locked")))
    assert ref.marked_bad(path) == []


def test_running_out_of_memory_is_no_question_of_the_reference():
    with pytest.raises(MemoryError):
        with ref._by_mne("REST"):
            raise MemoryError()
    with pytest.raises(ref.ReferenceNotPossible, match=r"MNE could not compute REST \(KeyError: 'x'\)"):
        with ref._by_mne("REST"):
            raise KeyError("x")


def test_a_laplacian_record_turns_every_eeg_unit_into_volts_per_square_meter():
    simple = {"STD": {"measurement_unit_eeg": "Volts"}, "PSD": {"measurement_unit_eeg": "Volts/Hz"}, "X": 1}
    ref.add_eeg_record(simple, {"reference": {"unit": ref.CSD_UNIT}})
    assert simple["STD"]["measurement_unit_eeg"] == "Volts/m²" and simple["PSD"]["measurement_unit_eeg"] == "Volts/m²/Hz"
    plain = {"STD": {"measurement_unit_eeg": "Volts"}}
    ref.add_eeg_record(plain, {"reference": {"unit": ref.UNIT}})
    assert plain == {"STD": {"measurement_unit_eeg": "Volts"}, "EEG": {"reference": {"unit": ref.UNIT}}}
    ref.add_eeg_record(plain, None)
    assert "EEG" in plain


def test_the_rest_models_kept_are_forgotten_past_eight():
    raw = _eeg()
    ref._FORWARDS.clear()
    for k in range(9):
        ref._FORWARDS[("layout", k)] = object()
    ref._rest_forward(raw, NAMES)
    assert len(ref._FORWARDS) == 1


def test_the_nearest_pairs_of_fewer_than_two_electrodes_are_none():
    assert ref._nearest_pairs(_eeg(), ["Fp1"]) == []
    assert ref._standard_name("Xyz", {"fp1": "Fp1"}) is None


def test_two_electrodes_are_one_pair_once():
    assert ref._nearest_pairs(_eeg(), ["Fp1", "Fp2"]) == [("Fp1", "Fp2")]


def test_a_typed_pair_of_names_holding_hyphens_and_one_the_recording_lacks():
    names = ["EEG-1", "EEG-2", "Fz"]
    assert ref._resolve_pair("eeg-1-EEG-2", names) == ("EEG-1", "EEG-2")
    assert ref._resolve_pair("Fz-Cz", names) is None


def test_the_montages_pairs_the_recording_has_and_lacks():
    eeg = ["Fp1", "Fp2", "F7", "F8"]
    assert ref.bipolar_pairs(None, eeg, "transverse", [], []) == (
        [("F7", "Fp1"), ("Fp1", "Fp2"), ("Fp2", "F8")],
        [f"{a}-{b}" for a, b in ref.TRANSVERSE[3:]])
    pairs, lacking = ref.bipolar_pairs(None, eeg, "longitudinal", [], [])
    assert ("Fp1", "F7") in pairs and "F7-T7" in lacking and all(None not in p for p in pairs)


def test_a_pair_is_placed_between_its_electrodes_unless_one_is_unplaced():
    class _Raw:
        ch_names = ["A-B", "A-C", "C-B"]
        info = {"chs": [{"loc": np.full(12, 9.0)} for _ in range(3)]}
    positions = {"A": np.array([0.0, 0.0, 0.0]), "B": np.array([2.0, 0.0, 0.0]), "C": np.zeros(3)}
    raw = _Raw()
    ref._place_pairs(raw, [("A", "B"), ("A", "C"), ("C", "B")], raw.ch_names, positions, ["C"])
    first, second, third = (c["loc"] for c in raw.info["chs"])
    assert list(first[:6]) == [1.0, 0.0, 0.0, 2.0, 0.0, 0.0] and first[6] == 9.0
    assert list(second[:6]) == [0.0] * 6 and second[6] == 9.0 and list(third[:6]) == [0.0] * 6


def test_the_sphere_through_electrodes_away_from_the_origin():
    center = np.array([0.01, -0.02, 0.04])
    directions = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0.6, 0.8, 0]], dtype=float)

    class _Raw:
        ch_names = [f"E{k}" for k in range(6)]
        info = {"chs": [{"loc": np.r_[center + 0.09 * d, np.zeros(9)]} for d in directions]}
    found, radius = ref._electrode_sphere(_Raw(), _Raw.ch_names)
    assert np.allclose(found, center, atol=1e-6) and radius == pytest.approx(0.09, abs=1e-6)


def test_the_sentence_of_an_average_with_nothing_left_out():
    out = _applied(_eeg(NAMES[:4]), "average")
    assert out.sentence == ("EEG reference: the average of 4 of the 4 EEG channels. Applied to the EEG channels' "
                            "data before any measure reads them: drift, ECG and EOG read them unfiltered; STD, PtP, "
                            "PSD, the aperiodic slope and muscle filtered.")


def test_a_named_reference_marked_bad_is_not_said_left_out_of_it():
    raw = _eeg(NAMES[:4])
    raw.info["bads"] = ["F3"]
    out = _applied(raw, "F3")
    assert out.applied == ref.CHANNELS and out.excluded == {}


def test_a_biosemi_recording_kept_says_cms_is_no_reference(tmp_path):
    (tmp_path / "dataset_description.json").write_text("{}")
    (tmp_path / "sub-01_task-x_eeg.json").write_text(json.dumps({"Manufacturer": "BioSemi"}))
    out = _applied(_eeg(NAMES[:4]), "none", path=tmp_path / "sub-01_task-x_eeg.bdf")
    assert out.manufacturer == "BioSemi" and "BioSemi systems record against CMS" in out.sentence


def test_the_eeg_json_is_read_up_to_the_dataset_and_four_folders_at_most(tmp_path):
    root = tmp_path / "ds"
    (root / "sub-01" / "eeg").mkdir(parents=True)
    (root / "dataset_description.json").write_text("{}")
    (tmp_path / "task-x_eeg.json").write_text(json.dumps({"EEGReference": "above the dataset"}))
    (root / "task-x_eeg.json").write_text(json.dumps({"Manufacturer": "Brain Products"}))
    assert ref.recorded_reference(root / "sub-01" / "eeg" / "sub-01_task-x_eeg.vhdr") == ("", "", "Brain Products")
    deep = tmp_path / "a" / "b" / "c" / "d"
    deep.mkdir(parents=True)
    (tmp_path / "a" / "task-x_eeg.json").write_text(json.dumps({"EEGReference": "Cz"}))
    assert ref.recorded_reference(deep / "sub-01_task-x_eeg.vhdr")[0] == "Cz"
    (tmp_path / "a" / "task-x_eeg.json").unlink()
    assert ref.recorded_reference(deep / "sub-01_task-x_eeg.vhdr") == ("", "", "")   # tmp_path is a fifth folder


def test_a_record_without_a_reference_goes_in_as_it_is():
    simple = {"STD": {"measurement_unit_eeg": "Volts"}}
    ref.add_eeg_record(simple, {"channels": 3})
    assert simple["EEG"] == {"channels": 3} and simple["STD"]["measurement_unit_eeg"] == "Volts"
