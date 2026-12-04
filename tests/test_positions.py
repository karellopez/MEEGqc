"""Positions from the recording and from its dataset, and the Digitization
table (step M3.4, items D and E; ported from BIDS Manager's
``viz/data/positions.py``): the ``.pos`` and electrode files in every
spelling seen, the coordinate systems turned to MNE's head frame, a cap
numbered by banks never placed by an accidental 10-20 name, the order an
EEG recording's electrodes are placed in (its own, its dataset's, a
template by names, none), and the table: landmarks, coils, head shape,
electrodes, sensors with their orientation, the device, each with its
source, in the head frame. No test data: synthetic recordings and BIDS
folders."""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np

from meg_qc.calculation import positions as P
from meg_qc.calculation.initial_meg_qc import apply_eeg_montage, prepare_header_placed


# --------------------------------------------------------------------------- #
# The dataset's files
# --------------------------------------------------------------------------- #
def test_a_pos_file_in_every_spelling_seen(tmp_path):
    path = tmp_path / "sub-01_headshape.pos"
    path.write_text("6\n1 1.0 2.0 3.0\n2 4.0 5.0 6.0\nNasion 10 0 0\nnasion 12 0 0\nleft 0 7 0\n"
                    "RPA 0 -7 0\nHPI-N 9 0 1\nCz 0 0 9\n", encoding="utf-8")
    pos = P.read_pos(path)
    assert np.allclose(pos.points, [[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]])
    assert np.allclose(pos.landmarks["NAS"], [0.11, 0, 0])       # measured twice: the mean
    assert set(pos.landmarks) == {"NAS", "LPA", "RPA"}
    assert set(pos.coils) == {"HPI-N"} and set(pos.named) == {"Cz"}
    assert np.allclose(P.read_pos(path, scale=1e-3).points[0], [0.001, 0.002, 0.003])


def test_an_electrodes_table_in_its_units_or_judged_by_size(tmp_path):
    path = tmp_path / "e.tsv"
    path.write_text("name\tx\ty\tz\nA1\t10\t20\t30\nA2\tn/a\tn/a\tn/a\nA3\t0\t0\t0\n", encoding="utf-8")
    assert set(P.read_electrodes(path, 1e-3)) == {"A1"}
    assert np.allclose(P.read_electrodes(path, 1e-3)["A1"], [0.01, 0.02, 0.03])
    assert P.guess_scale(np.array([[90.0, 0, 0], [-90, 0, 0], [0, 90, 0]])) == 1e-3
    assert P.guess_scale(np.array([[9.0, 0, 0], [-9, 0, 0], [0, 9, 0]])) == 1e-2
    assert P.guess_scale(np.array([[0.09, 0, 0], [-0.09, 0, 0], [0, 0.09, 0]])) == 1.0


def test_coordinate_systems_are_turned_to_the_head_frame():
    trans, how = P.system_to_head("CapTrak")
    assert np.allclose(trans, np.eye(4)) and "head frame" in how
    trans, how = P.system_to_head("EEGLAB")
    assert np.allclose(P.apply(trans, [[1.0, 0, 0]]), [[0, 1.0, 0]])      # x to the nose -> y
    marks = {"NAS": [0.1, 0, 0], "LPA": [0, 0.07, 0], "RPA": [0, -0.07, 0]}
    trans, how = P.system_to_head("CTF", None, marks)
    out = P.apply(trans, [marks["NAS"], marks["LPA"], marks["RPA"]])
    assert np.allclose(out[0], [0, 0.1, 0]) and np.allclose(out[1], [-0.07, 0, 0]) and "landmarks" in how
    info = {"ctf_head_t": {"trans": np.diag([2.0, 2.0, 2.0, 1.0])}}
    trans, how = P.system_to_head("CTF", info)
    assert np.allclose(trans, np.diag([2.0, 2.0, 2.0, 1.0])) and how == "the recording's CTF frame"
    assert P.system_to_head("Other")[0] is None


def _standard(names):
    pos = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]
    return {n: np.asarray(pos[n]) for n in names}


def test_unstated_electrodes_are_turned_by_their_names_when_they_sit_where_their_names_say():
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
    truth = _standard(names)
    turn = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])          # a quarter turn: x to the nose
    turned = {n: turn @ v for n, v in truth.items()}
    trans, how = P.orient_unstated(turned)
    assert "10 10-20 names" in how
    for n in names:
        assert np.allclose(P.apply(trans, [turned[n]])[0], truth[n], atol=1e-6)


def test_a_bank_named_cap_is_never_placed_by_an_accidental_10_20_name():
    biosemi = [f"{bank}{k}" for bank in "ABCD" for k in range(1, 33)]
    egi = [f"E{k}" for k in range(1, 129)] + ["Cz"]
    assert P.bank_named(biosemi) and P.bank_named(egi)
    assert not P.bank_named(["Fp1", "Fp2", "C3", "C4", "O1", "O2", "T7", "T8", "P10", "F9"])
    assert not P.bank_named(["A1", "A2", "C3", "C4"])               # 10-20 names, no number above 10
    # Its electrodes, unstated, are turned by the cap's shape, never by its few 10-20 names.
    rng = np.random.default_rng(0)
    points = rng.normal(size=(128, 3))
    points[:, 2] = np.abs(points[:, 2])
    points = 0.09 * points / np.linalg.norm(points, axis=1, keepdims=True)
    positions = dict(zip(biosemi, points))
    _trans, how = P.orient_unstated(positions)
    assert how == "no coordinate system stated: turned by the cap's shape"


def _bids_eeg(root: Path, names, electrodes=None, system="CapTrak", units="m", scale=1.0, with_positions=False):
    """An EEG recording in a BIDS folder, with its electrode table and
    coordinate system when ``electrodes`` (name -> position, m) is given."""
    folder = root / "sub-01" / "eeg"
    folder.mkdir(parents=True)
    info = mne.create_info(names, 100.0, "eeg")
    raw = mne.io.RawArray(np.random.default_rng(1).normal(0, 1e-5, (len(names), 1000)), info, verbose=False)
    if with_positions:
        raw.set_montage(mne.channels.make_dig_montage(ch_pos=_standard(names), coord_frame="head"))
    path = folder / "sub-01_task-faces_eeg.fif"
    raw.save(path, verbose=False)
    if electrodes is not None:
        rows = "".join(f"{n}\t{v[0] / scale}\t{v[1] / scale}\t{v[2] / scale}\n" for n, v in electrodes.items())
        (folder / "sub-01_space-CapTrak_electrodes.tsv").write_text("name\tx\ty\tz\n" + rows, encoding="utf-8")
        (folder / "sub-01_space-CapTrak_coordsystem.json").write_text(json.dumps(
            {"EEGCoordinateSystem": system, "EEGCoordinateUnits": units}), encoding="utf-8")
    return str(path), raw


SETTINGS = {"montage": "auto", "reference_method": "average"}


def _placed(raw):
    return sum(P.has_position(raw.info["chs"][i]["loc"]) for i in range(len(raw.ch_names)))


def test_a_cap_s_electrodes_come_from_its_dataset(tmp_path):
    """The Face13 case: a BioSemi cap whose EDF holds no positions, its 128
    electrodes in the dataset's electrode table (CapTrak, millimeters)."""
    names = [f"{bank}{k}" for bank in "ABCD" for k in range(1, 33)]
    rng = np.random.default_rng(2)
    where = {n: 0.09 * v / np.linalg.norm(v) for n, v in zip(names, rng.normal(size=(128, 3)))}
    path, raw = _bids_eeg(tmp_path, names, where, units="mm", scale=1e-3)
    assert _placed(raw) == 0
    raw, placement = P.place_eeg(raw, path, SETTINGS, apply_eeg_montage)
    assert _placed(raw) == 128 and set(placement.sources.values()) == {P.DATASET}
    assert "128/128 channels from sub-01_space-CapTrak_electrodes.tsv (CapTrak, the head frame)" in placement.sentence
    for n in names[:5]:
        assert np.allclose(raw.info["chs"][raw.ch_names.index(n)]["loc"][:3], where[n], atol=1e-9)


def test_a_recording_s_own_positions_come_first(tmp_path):
    names = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"]
    other = {n: v * 1.1 for n, v in _standard(names).items()}
    path, raw = _bids_eeg(tmp_path, names, other, with_positions=True)
    before = np.array([raw.info["chs"][i]["loc"][:3].copy() for i in range(len(names))])
    raw, placement = P.place_eeg(raw, path, SETTINGS, apply_eeg_montage)
    assert set(placement.sources.values()) == {P.RECORDING}
    assert np.allclose([raw.info["chs"][i]["loc"][:3] for i in range(len(names))], before)


def test_without_positions_or_files_a_template_by_names_then_none(tmp_path):
    path, raw = _bids_eeg(tmp_path / "a", ["Fp1", "Fp2", "C3", "C4", "O1", "O2"])
    raw, placement = P.place_eeg(raw, path, SETTINGS, apply_eeg_montage)
    assert set(placement.sources.values()) == {P.TEMPLATE} and "colin27_1005" in placement.sentence
    path, raw = _bids_eeg(tmp_path / "b", [f"E{k}" for k in range(1, 30)] + ["Cz"])
    raw, placement = P.place_eeg(raw, path, SETTINGS, apply_eeg_montage)
    assert placement.sources == {} and _placed(raw) == 0
    assert "numbered by banks (E1 to E29)" in placement.sentence
    # A montage the settings name is applied as they ask.
    path, raw = _bids_eeg(tmp_path / "c", ["Fp1", "Fp2", "C3", "C4"], _standard(["Fp1", "Fp2", "C3", "C4"]))
    raw, placement = P.place_eeg(raw, path, {"montage": "colin27_1020"}, apply_eeg_montage)
    assert set(placement.sources.values()) == {P.TEMPLATE}


def test_the_header_steps_place_an_eeg_recording_s_electrodes(tmp_path):
    names = [f"A{k}" for k in range(1, 33)]
    rng = np.random.default_rng(3)
    where = {n: 0.09 * v / np.linalg.norm(v) for n, v in zip(names, rng.normal(size=(32, 3)))}
    path, raw = _bids_eeg(tmp_path, names, where)
    raw, channels, notes, placement = prepare_header_placed(raw, path, "EEG", SETTINGS)
    assert notes[0].startswith("EEG positions from the dataset: 32/32") and len(channels["eeg"]) == 32
    assert len(placement.sources) == 32


# --------------------------------------------------------------------------- #
# The Digitization table
# --------------------------------------------------------------------------- #
def _meg_info(ctf=False):
    """A MEG recording's information: two sensors, a rotated and moved
    device, and its digitization."""
    names = ["MEG0111", "MEG0112"]
    info = mne.create_info(names + ["EEG001"], 1000.0, ["mag", "grad", "eeg"])
    for k, ch in enumerate(info["chs"][:2]):
        ch["coil_type"] = (5001 if ctf else (3022, 3012)[k])
        ch["loc"][:3] = [0.01 * (k + 1), 0.0, 0.1]
        ch["loc"][3:12] = np.eye(3).ravel()
    info["chs"][2]["loc"][:3] = [0.0, 0.08, 0.05]
    angle = np.deg2rad(10)
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    dev_head = np.eye(4)
    dev_head[:3, :3] = rot
    dev_head[:3, 3] = [0.0, 0.01, -0.04]
    montage = mne.channels.make_dig_montage(nasion=[0, 0.1, 0], lpa=[-0.07, 0, 0], rpa=[0.07, 0, 0],
                                            hpi=np.array([[0.05, 0.05, 0.05], [-0.05, 0.05, 0.05]]),
                                            hsp=np.array([[0, 0, 0.1], [0, 0.05, 0.09], [0.03, 0.03, 0.1]]),
                                            coord_frame="head")
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", dev_head)
        info["dig"] = list(montage.dig)
        if ctf:
            info["ctf_head_t"] = mne.transforms.Transform("ctf_head", "head", np.eye(4))
    return info, dev_head


def test_the_digitization_table_of_a_meg_recording(tmp_path):
    info, dev_head = _meg_info()
    table = P.digitization(info, info, tmp_path / "sub-01_task-x_meg.fif", None,
                           {"MEG0111": "mag", "MEG0112": "grad", "EEG001": "eeg"})
    assert list(table.columns) == list(P.COLUMNS)
    kinds = table["kind"].tolist()
    assert kinds == ["landmark"] * 3 + ["head_coil"] * 2 + ["head_shape"] * 3 + ["electrode", "sensor", "sensor",
                                                                                "device"]
    marks = table[table["kind"] == "landmark"].set_index("name")
    assert np.allclose(marks.loc["NAS", ["x", "y", "z"]].astype(float), [0, 0.1, 0])
    sensor = table[table["name"] == "MEG0112"].iloc[0]
    # Position and axes through the device-to-head transform, the coil type as recorded.
    assert np.allclose(sensor[["x", "y", "z"]].astype(float), dev_head[:3, :3] @ [0.02, 0, 0.1] + dev_head[:3, 3])
    assert np.allclose(sensor[["ex_x", "ex_y", "ex_z"]].astype(float), dev_head[:3, 0])
    assert int(sensor["coil_type"]) == 3012 and sensor["channel_type"] == "grad" and sensor["frame"] == "head"
    device = table[table["kind"] == "device"].iloc[0]
    assert np.allclose(device[["x", "y", "z"]].astype(float), dev_head[:3, 3])
    assert np.allclose(device[["ez_x", "ez_y", "ez_z"]].astype(float), dev_head[:3, 2])
    assert set(table["source"]) == {P.RECORDING} and set(table["frame"]) == {"head"}


def test_a_ctf_recording_s_coils_are_coils_and_its_landmarks_the_dataset_s(tmp_path):
    info, _ = _meg_info(ctf=True)
    folder = tmp_path / "sub-01" / "meg"
    folder.mkdir(parents=True)
    (folder / "sub-01_headshape.pos").write_text(
        "5\n1 0 0 9\n2 0 4 8\n3 3 3 9\n4 1 1 9\n5 2 2 9\nnasion 10 0 0\nleft 0 7 0\nright 0 -7 0\n",
        encoding="utf-8")
    table = P.digitization(info, info, folder / "sub-01_task-x_meg.ds", None, {})
    coils = table[table["kind"] == "head_coil"]
    assert sorted(coils["name"]) == ["LPA", "NAS", "RPA"] and "head coils" in coils["source_detail"].iloc[0]
    marks = table[table["kind"] == "landmark"]
    assert set(marks["source"]) == {P.DATASET} and set(marks["source_detail"]) == {"sub-01_headshape.pos"}
    nas = marks.set_index("name").loc["NAS", ["x", "y", "z"]].astype(float)
    assert np.allclose(nas, [0.1, 0, 0])                   # through the recording's CTF transform (here identity)
    shape = table[table["kind"] == "head_shape"]
    assert len(shape) == 5 and set(shape["source"]) == {P.DATASET}   # more points than the file's three


def test_an_eeg_recording_s_electrodes_say_where_they_came_from(tmp_path):
    names = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"]
    path, raw = _bids_eeg(tmp_path, names)
    info_file = raw.info.copy()
    raw, placement = P.place_eeg(raw, path, SETTINGS, apply_eeg_montage)
    table = P.digitization(info_file, raw.info, path, placement, {n: "eeg" for n in names})
    electrodes = table[table["kind"] == "electrode"]
    assert len(electrodes) == 6 and set(electrodes["source"]) == {P.TEMPLATE}
    assert not (table["kind"] == "device").any() and not (table["kind"] == "sensor").any()
