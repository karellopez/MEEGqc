"""The EEG reference's stored record and its sentences, word for word: the
reports show them as they are, so a key or a word changed is a change the
user sees (meg_qc.calculation.eeg_reference)."""
from __future__ import annotations

import json

import mne
import numpy as np
import pytest

from meg_qc.calculation import eeg_reference as ref


def test_the_stored_record_has_every_field_under_its_key():
    out = ref.AppliedReference(setting="bipolar", method="bipolar", applied="bipolar", not_possible="",
                               recorded="Cz", recorded_from="task-x_eeg.json", manufacturer="Brain Products",
                               channels=["Fp1", "F7"], excluded={"T7": ("marked bad",)}, pairs=["Fp1-F7"],
                               left_out=["O1"], unplaced=["X1"], unit="V", details={"pairs_from": "typed"},
                               sentence="EEG reference: ...")
    assert out.as_json() == {
        "setting": "bipolar", "method": "bipolar", "applied": "bipolar", "not_possible": "", "recorded": "Cz",
        "recorded_from": "task-x_eeg.json", "manufacturer": "Brain Products", "channels": ["Fp1", "F7"],
        "excluded": {"T7": ["marked bad"]}, "pairs": ["Fp1-F7"], "left_out": ["O1"], "unplaced": ["X1"], "unit": "V",
        "details": {"pairs_from": "typed"}, "description": "EEG reference: ..."}
    assert json.loads(json.dumps(out.as_json())) == out.as_json()


@pytest.mark.parametrize("text, parsed", [
    ("", ("average", [])), ("Median", ("median", [])), ("rest", ("REST", [])), ("Cz", ("channels", ["Cz"])),
    (" M1 , M2 ,", ("channels", ["M1", "M2"])),
])
def test_the_method_is_read_ignoring_case_and_names_are_channels(text, parsed):
    assert ref.parse_method(text) == parsed


@pytest.mark.parametrize("text", ["Fp1-", "-F7", "Fp1", "Fp1-F7, ,O1"])
def test_pairs_need_a_dash_between_two_channels(text):
    with pytest.raises(ValueError) as caught:
        ref.parse_pairs(text)
    assert str(caught.value) == ("it must be longitudinal, transverse, nearest, or pairs of channels such as "
                                 "Fp1-F7, F7-T7")


def test_pair_sets_and_typed_pairs_are_read():
    assert ref.parse_pairs("") == ("longitudinal", []) and ref.parse_pairs("Nearest") == ("nearest", [])
    assert ref.parse_pairs("Fp1-F7, F7-T7") == ("typed", ["Fp1-F7", "F7-T7"])


@pytest.mark.parametrize("recorded, manufacturer, none", [
    ("CMS", "", True), ("CMS/DRL", "", True), ("cms", "", True), ("", "BioSemi", True), ("", "biosemi B.V.", True),
    ("Cz", "Brain Products", False), ("CMSX", "", False), ("", "", False),
])
def test_biosemi_s_cms_is_no_true_reference(recorded, manufacturer, none):
    assert ref.no_true_reference(recorded, manufacturer) is none


def test_a_long_list_names_twelve_and_counts_the_rest():
    assert ref._listed(["a", "b"]) == "a, b"
    names = [f"E{k}" for k in range(1, 15)]
    assert ref._listed(names) == ", ".join(names[:12]) + " and 2 more"
    assert ref._listed(names, limit=14) == ", ".join(names)


def test_what_was_kept_is_said():
    out = ref.AppliedReference(setting="REST", not_possible="REST needs the position of every electrode",
                               recorded="Cz")
    assert ref._kept_sentence(out) == ("EEG reference: REST was not possible: REST needs the position of every "
                                       "electrode. The recorded reference was kept (Cz).")
    out.recorded = "n/a"
    assert ref._kept_sentence(out).endswith("The recorded reference was kept (not stated by the dataset).")
    assert ref._kept_sentence(ref.AppliedReference(applied="none")) == (
        "EEG reference: none applied, the recorded one kept (not stated by the dataset).")
    biosemi = ref._kept_sentence(ref.AppliedReference(applied="none", recorded="CMS", manufacturer="BioSemi"))
    assert biosemi == ("EEG reference: none applied, the recorded one kept (recorded against CMS). BioSemi systems "
                       "record against CMS, which is not a reference: the signals still carry the noise common to "
                       "all electrodes until a reference is chosen ([EEG] reference_method).")


@pytest.mark.parametrize("applied, kw, what", [
    ("average", dict(channels=["Fz", "Cz"]), "the average of 2 of the 4 EEG channels"),
    ("robust_average", dict(channels=["Fz", "Cz", "Pz"]), "the robust average (PREP) of 3 of the 4 EEG channels"),
    ("median", dict(channels=["Fz"]), "each sample's median over 1 of the 4 EEG channels"),
    ("REST", dict(channels=["Fz", "Cz", "Pz", "Oz"]), "REST over 4 electrodes (a sphere head model)"),
    ("laplacian", dict(channels=["Fz", "Cz", "Pz", "Oz"]), "the surface Laplacian of 4 electrodes (values in V/m²)"),
    ("bipolar", dict(pairs=["Fz-Cz"], details={"pairs_from": "longitudinal"}), "1 bipolar pairs (longitudinal)"),
    ("channels", dict(channels=["Cz"]), "Cz (now zero)"),
    ("channels", dict(channels=["M1", "M2"]), "the mean of M1, M2"),
])
def test_what_the_data_are_referenced_to_is_said(applied, kw, what):
    out = ref.AppliedReference(applied=applied, **kw)
    assert ref._what(out, 4) == what


def test_the_sentence_names_the_recorded_reference_what_was_left_out_and_where_it_reaches():
    out = ref.AppliedReference(applied="average", channels=["Fz", "Cz"], recorded="Pz", excluded={"Oz": ["bad"]},
                               left_out=["T7"])
    assert ref._sentence(out, 4) == (
        "EEG reference: the average of 2 of the 4 EEG channels (recorded against Pz); left out of it: Oz. Applied "
        "to the EEG channels' data before any measure reads them: drift, ECG and EOG read them unfiltered; STD, "
        "PtP, PSD, the aperiodic slope and muscle filtered. Left out of every measure: T7.")
    plain = ref.AppliedReference(applied="median", channels=["Fz"], recorded="n/a")
    assert ref._sentence(plain, 1).startswith("EEG reference: each sample's median over 1 of the 1 EEG channels. ")


def test_a_sphere_is_said_in_meters_to_five_decimals():
    assert ref._sphere_facts(np.array([0.0012345, -0.00456789, 0.04]), 0.0912345) == {
        "sphere_center_m": [0.00123, -0.00457, 0.04], "sphere_radius_m": 0.09123}


def test_the_recorded_reference_and_its_file_are_read_from_eeg_json(tmp_path):
    folder = tmp_path / "sub-01" / "eeg"
    folder.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text("{}")
    (tmp_path / "task-x_eeg.json").write_text(json.dumps({"EEGReference": "Cz", "Manufacturer": "BioSemi"}))
    (folder / "sub-01_task-x_eeg.json").write_text(json.dumps({"PowerLineFrequency": 50}))
    assert ref.recorded_reference(folder / "sub-01_task-x_eeg.edf") == ("Cz", "sub-01_task-x_eeg.json", "BioSemi")
    (folder / "sub-01_task-x_eeg.json").write_text(json.dumps({"EEGReference": None}))
    assert ref.recorded_reference(folder / "sub-01_task-x_eeg.edf") == ("", "", "BioSemi")
    assert ref.recorded_reference(tmp_path / "other" / "sub-02_task-y_eeg.edf") == ("", "", "")


def test_channels_marked_bad_in_any_case_of_status(tmp_path):
    (tmp_path / "sub-01_task-x_channels.tsv").write_text(
        "﻿name\ttype\tstatus\nFz\tEEG\tBAD\nCz\tEEG\tgood\nPz\tEEG\t bad \n\tEEG\tbad\n", encoding="utf-8")
    assert ref.marked_bad(tmp_path / "sub-01_task-x_eeg.edf") == ["Fz", "Pz"]
    assert ref.marked_bad(tmp_path / "sub-09_task-x_eeg.edf") == []


def test_applying_a_reference_says_it_and_stores_it(capsys):
    raw = mne.io.RawArray(np.random.default_rng(0).normal(size=(3, 500)) * 1e-5,
                          mne.create_info(["Fz", "Cz", "Pz"], 100.0, "eeg"), verbose=False)
    raw, out = ref.apply_reference(raw, {"reference_method": "Cz"}, "sub-01_task-x_eeg.edf")
    assert (out.method, out.applied, out.channels, out.setting) == ("channels", "channels", ["Cz"], "Cz")
    assert np.allclose(raw.get_data(picks=["Cz"]), 0.0)
    assert capsys.readouterr().out == f"___MEGqc___: {out.sentence}\n"
    raw, out = ref.apply_reference(raw, {"reference_method": "M1"}, "sub-01_task-x_eeg.edf")
    assert out.not_possible == "the recording has no EEG channel named M1" and out.excluded == {}
