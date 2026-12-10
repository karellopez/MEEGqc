"""The EEG reference's methods by their values (step Q1.5, the mutants that
survived the earlier tests): REST equal to MNE's with the forward model
MEEGqc documents, the robust average on a recording with a broken channel,
the bipolar pairs as channels A-B at their midpoints, the Laplacian's sphere
stored, and the words of what is not possible."""
from __future__ import annotations

import json

import mne
import numpy as np
import pytest

from meg_qc.calculation import eeg_reference as ref

NAMES = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "C3", "C4", "T7", "T8", "P3", "P4", "P7", "P8", "O1", "O2",
         "Fz", "Cz", "Pz"]


def _eeg(names=NAMES, seconds=20.0, sfreq=250.0, seed=0, placed=True, dig=True):
    """Channels sharing a slow common signal (as scalp EEG does), each with
    its own small noise; placed by the 10-20 montage (with its digitized
    points when ``dig``, else as channel positions only)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sfreq)
    positions = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    pos = np.array([positions[name] for name in names])
    # Six smooth sources mixed by distance, as the robust average's tests make a cap.
    weights = np.exp(-np.linalg.norm(pos[:, None] - pos[None, ::3][:, :6], axis=2) / 0.05)
    data = weights @ rng.normal(0, 20e-6, (weights.shape[1], n)) + rng.normal(0, 2e-6, (len(names), n))
    raw = mne.io.RawArray(data, mne.create_info(list(names), sfreq, "eeg"), verbose=False)
    if placed:
        if dig:
            raw.set_montage(mne.channels.make_dig_montage(ch_pos=positions, coord_frame="head"),
                            on_missing="ignore", verbose=False)
        else:
            for ch in raw.info["chs"]:
                ch["loc"][:3] = positions[ch["ch_name"]]
    return raw


def _applied(raw, method, **settings):
    return ref.apply_reference(raw, {"reference_method": method, **settings}, "sub-01_task-x_eeg.edf")


def test_rest_is_mne_s_with_the_forward_model_meegqc_documents():
    raw, out = _applied(_eeg(), "REST")
    assert out.applied == "REST" and out.channels == NAMES and out.unit == "V"
    center, radius = ref._electrode_sphere(raw, NAMES)
    assert out.details == ref._sphere_facts(center, radius)
    expected = _eeg()
    sphere = mne.make_sphere_model(r0=center, head_radius=radius, verbose=False)
    src = mne.setup_volume_source_space(sphere=sphere, exclude=30.0, pos=15.0, verbose=False)
    forward = mne.make_forward_solution(expected.info, trans=None, src=src, bem=sphere, meg=False, eeg=True,
                                        verbose=False)
    expected.set_eeg_reference("REST", forward=forward, ch_type="eeg", verbose=False)
    assert np.allclose(raw.get_data(), expected.get_data(), rtol=1e-6, atol=1e-12)


def test_rest_leaves_a_bad_channel_out_of_computing_it_and_moves_it_too(tmp_path):
    (tmp_path / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tstatus\n" + "".join(f"{n}\tEEG\t{'bad' if n == 'O2' else 'good'}\n" for n in NAMES))
    path = str(tmp_path / "sub-01_task-x_eeg.edf")
    raw = _eeg()
    before = raw.get_data().copy()
    raw, out = ref.apply_reference(raw, {"reference_method": "REST"}, path)
    good = [n for n in NAMES if n != "O2"]
    assert out.channels == good and out.excluded == {"O2": ["marked bad"]}
    # O2 moved by the signal REST took from every channel it computed from.
    first, o2 = NAMES.index("Fp1"), NAMES.index("O2")
    signal = before[first] - raw.get_data()[first]
    assert np.allclose(raw.get_data()[o2], before[o2] - signal)


def test_the_rest_model_is_made_once_per_layout_and_kept_eight_at_most(monkeypatch):
    calls = []
    real = mne.make_forward_solution
    monkeypatch.setattr(mne, "make_forward_solution", lambda *a, **k: calls.append(1) or real(*a, **k))
    ref._FORWARDS.clear()
    raw = _eeg(seconds=2.0)
    first = ref._rest_forward(raw, NAMES)
    assert ref._rest_forward(raw, NAMES) is first and len(calls) == 1
    for k in range(7):
        ref._FORWARDS[("other", k)] = object()
    assert len(ref._FORWARDS) == 8
    ref._rest_forward(raw, NAMES[:-1])                   # an eighth layout kept: the ninth clears them
    assert len(ref._FORWARDS) == 1 and len(calls) == 2


def test_rest_needs_four_placed_electrodes_and_a_model_mne_can_make():
    raw = _eeg(seconds=2.0)
    forward = ref._rest_forward(raw, NAMES[:-1])
    with pytest.raises(ValueError, match="Missing channels"):    # MNE says so first: the shape check is a guard
        ref._rest_ready(forward, NAMES)
    with pytest.raises(ref.ReferenceNotPossible, match="^REST needs at least four placed electrodes$"):
        ref._rest(_eeg(NAMES[:3], seconds=2.0), ref._case(_eeg(NAMES[:3]), {"reference_method": "REST"}, "x.edf", None))


def test_the_robust_average_leaves_a_broken_channel_out_and_says_why():
    raw = _eeg(seconds=60.0)
    raw._data[NAMES.index("T7")] *= 20.0                  # far from the others' amplitude
    raw._data[NAMES.index("O1")] = 0.0                     # flat
    raw, out = _applied(raw, "robust_average")
    assert out.applied == "robust_average" and {"T7", "O1"} <= set(out.excluded)
    from meg_qc.calculation.robust_reference import WORDS
    assert WORDS["flat"] in out.excluded["O1"] and WORDS["deviation"] in out.excluded["T7"]
    assert all(isinstance(words, list) and words for words in out.excluded.values())
    assert out.channels == [n for n in NAMES if n not in out.excluded]
    assert set(out.details) == {"iterations"} and out.details["iterations"] >= 1
    assert np.allclose(raw.get_data(picks=out.channels).mean(axis=0), 0.0, atol=1e-18)


def test_the_robust_average_passes_the_channels_marked_bad_and_the_settings(monkeypatch, tmp_path):
    seen = {}
    from meg_qc.calculation import robust_reference

    def robust(data, names, sfreq, manual, settings, copy):
        seen.update(shape=data.shape, names=list(names), sfreq=sfreq, manual=list(manual), settings=settings,
                    copy=copy)
        return robust_reference.Found(good=list(names[1:]), excluded={names[0]: ["flat", "noisy"]}, iterations=2) \
            if hasattr(robust_reference, "Found") else type("F", (), {"good": list(names[1:]),
                                                                      "excluded": {names[0]: ["flat", "noisy"]},
                                                                      "iterations": 2})()

    monkeypatch.setattr(robust_reference, "robust_channels", robust)
    (tmp_path / "sub-01_task-x_channels.tsv").write_text("name\tstatus\nO2\tbad\n")
    raw = _eeg(seconds=2.0)
    raw, out = ref.apply_reference(raw, {"reference_method": "robust_average", "robust_max_iterations": 3,
                                         "unknown": 1}, str(tmp_path / "sub-01_task-x_eeg.edf"))
    assert seen == {"shape": (len(NAMES), 500), "names": NAMES, "sfreq": 250.0, "manual": ["O2"],
                    "settings": {"robust_max_iterations": 3}, "copy": False}
    from meg_qc.calculation.robust_reference import WORDS
    assert out.excluded == {"Fp1": [WORDS.get("flat", "flat"), WORDS.get("noisy", "noisy")]}
    assert out.details == {"iterations": 2}


def test_bipolar_pairs_are_channels_a_minus_b_at_their_midpoints():
    raw = _eeg(seconds=2.0)
    before = raw.get_data().copy()
    raw, out = _applied(raw, "bipolar", bipolar_pairs="Fp1-F7, F7-T7, Cz-Pz, Xx-Yy")
    assert out.pairs == ["Fp1-F7", "F7-T7", "Cz-Pz"] and out.channels == ["Fp1", "F7", "T7", "Cz", "Pz"]
    assert raw.ch_names == ["Fp1-F7", "F7-T7", "Cz-Pz"] and set(raw.get_channel_types()) == {"eeg"}
    assert out.details == {"pairs_from": "typed", "pairs_lacking": ["Xx-Yy"]}
    assert out.left_out == [n for n in NAMES if n not in ("Fp1", "F7", "T7", "Cz", "Pz")]
    assert np.allclose(raw.get_data()[0], before[NAMES.index("Fp1")] - before[NAMES.index("F7")])
    ends = [np.array(_eeg(seconds=1.0).info["chs"][NAMES.index(n)]["loc"][:3]) for n in ("Cz", "Pz")]
    assert np.allclose(raw.info["chs"][2]["loc"][:3], (ends[0] + ends[1]) / 2)


@pytest.mark.parametrize("pairs, why", [
    ("nearest", "no bipolar pair: the electrodes have no positions to find neighbors by"),
    ("Xx-Yy", "no bipolar pair: the recording has none of the pairs of bipolar_pairs = Xx-Yy"),
])
def test_no_bipolar_pair_is_said(pairs, why):
    raw, out = _applied(_eeg(seconds=2.0, placed=False), "bipolar", bipolar_pairs=pairs)
    assert out.not_possible == why


def test_the_default_pairs_are_longitudinal():
    raw, out = _applied(_eeg(seconds=2.0), "bipolar")
    assert out.details["pairs_from"] == "longitudinal" and "Fp1-F7" in out.pairs


@pytest.mark.parametrize("dig, sphere", [(True, "fitted by MNE to the head's digitized points"),
                                         (False, "fitted to the electrodes")])
def test_the_laplacian_stores_the_sphere_it_used(dig, sphere):
    raw, out = _applied(_eeg(seconds=2.0, dig=dig), "laplacian")
    assert out.applied == "laplacian" and out.unit == ref.CSD_UNIT and out.details["sphere"] == sphere
    assert set(raw.get_channel_types()) == {"csd"}
    if not dig:
        center, radius = ref._electrode_sphere(_eeg(seconds=1.0), NAMES)
        assert {k: v for k, v in out.details.items() if k != "sphere"} == ref._sphere_facts(center, radius)


def test_mne_failing_to_reference_keeps_the_recorded_reference(monkeypatch):
    monkeypatch.setattr(mne.io.RawArray, "set_eeg_reference", lambda *a, **k: (_ for _ in ()).throw(KeyError("x")))
    raw, out = _applied(_eeg(seconds=2.0), "average")
    assert out.not_possible == "MNE could not compute the reference (KeyError: 'x')"
    monkeypatch.setattr(mne, "set_bipolar_reference", lambda *a, **k: (_ for _ in ()).throw(KeyError("y")))
    raw, out = _applied(_eeg(seconds=2.0), "bipolar", bipolar_pairs="Fp1-F7")
    assert out.not_possible.startswith("MNE could not compute the bipolar reference (")


def test_eeg_json_is_inherited_over_two_levels_up_to_the_dataset_and_no_further(tmp_path):
    root = tmp_path / "ds"
    folder = root / "sub-01" / "ses-1" / "eeg"
    folder.mkdir(parents=True)
    (root / "dataset_description.json").write_text("{}")
    (tmp_path / "task-x_eeg.json").write_text(json.dumps({"EEGReference": "above the dataset"}))
    (root / "task-x_eeg.json").write_text(json.dumps({"EEGReference": "Cz", "Manufacturer": "maker"}))
    (root / "sub-01" / "sub-01_task-x_eeg.json").write_text(json.dumps({"Manufacturer": "subject's"}))
    (folder / "sub-01_ses-1_task-x_eeg.json").write_text("﻿" + json.dumps({"PowerLineFrequency": 50}),
                                                       encoding="utf-8")
    assert ref.recorded_reference(folder / "sub-01_ses-1_task-x_eeg.edf") == ("Cz", "sub-01_ses-1_task-x_eeg.json",
                                                                             "subject's")


@pytest.mark.parametrize("method", ["REST", "laplacian"])
def test_four_placed_electrodes_are_enough(method):
    raw, out = _applied(_eeg(["Fz", "Cz", "Pz", "C3"], seconds=4.0), method)
    assert out.applied == method and out.not_possible == "" and len(out.channels) == 4


def test_mne_failing_in_rest_or_the_laplacian_is_said_in_its_words(monkeypatch):
    def fail(*_a, **_k):
        raise RuntimeError("z")
    monkeypatch.setattr(ref, "_rest_forward", fail)
    _raw, out = _applied(_eeg(seconds=2.0), "REST")
    assert out.not_possible == "MNE could not compute REST's forward model (RuntimeError: z)"
    monkeypatch.undo()
    monkeypatch.setattr(mne.io.RawArray, "set_eeg_reference", fail)
    _raw, out = _applied(_eeg(seconds=2.0), "REST")
    assert out.not_possible == "MNE could not compute REST (RuntimeError: z)"
    monkeypatch.undo()
    monkeypatch.setattr(mne.preprocessing, "compute_current_source_density", fail)
    _raw, out = _applied(_eeg(seconds=2.0), "laplacian")
    assert out.not_possible == "MNE could not compute the surface Laplacian (RuntimeError: z)"


def test_a_bipolar_pair_holding_a_channel_marked_bad_is_made_all_the_same():
    raw = _eeg(seconds=2.0)
    raw.info["bads"] = ["F7"]
    raw, out = _applied(raw, "bipolar", bipolar_pairs="Fp1-F7, Fp2-F8")
    assert out.applied == "bipolar" and out.pairs == ["Fp1-F7", "Fp2-F8"] and "Fp1-F7" in raw.ch_names


def test_the_robust_average_reads_the_eeg_channels_only():
    raw = _eeg(seconds=20.0)
    extra = mne.io.RawArray(np.zeros((1, raw.n_times)), mne.create_info(["ECG"], raw.info["sfreq"], "ecg"),
                            verbose=False)
    raw.add_channels([extra], force_update_info=True)
    raw.reorder_channels(["ECG"] + NAMES)                  # a flat ECG first: read as an EEG row it would be Fp1
    _raw, out = _applied(raw, "robust_average")
    assert out.applied == "robust_average" and "ECG" not in out.channels and "Fp1" in out.channels
