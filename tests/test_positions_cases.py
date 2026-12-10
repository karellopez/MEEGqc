"""Positions cases the main tests (tests/test_positions.py) do not meet: the
landmarks a coordinate system file states (in the electrodes' system or
another), files that cannot be read, rows that are not positions, a
channel named with punctuation, and a dataset whose positions fail."""
from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np

from meg_qc.calculation import positions as P
from meg_qc.calculation.loading import apply_eeg_montage

NAMES = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "Cz"]
STANDARD = {n: np.asarray(v) for n, v in
            mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"].items() if n in NAMES}


def _bids(root: Path, coordsystem: dict, rows: str = "", names=NAMES):
    folder = root / "sub-01" / "eeg"
    folder.mkdir(parents=True)
    raw = mne.io.RawArray(np.zeros((len(names), 100)), mne.create_info(list(names), 100.0, "eeg"), verbose=False)
    path = folder / "sub-01_task-x_eeg.fif"
    raw.save(path, verbose=False)
    table = "".join(f"{n}\t{v[0] * 1000}\t{v[1] * 1000}\t{v[2] * 1000}\n" for n, v in STANDARD.items())
    (folder / "sub-01_space-CapTrak_electrodes.tsv").write_text("name\tx\ty\tz\n" + table + rows)
    (folder / "sub-01_space-CapTrak_coordsystem.json").write_text(json.dumps(coordsystem))
    return path, raw


def test_landmarks_stated_in_the_electrodes_system_come_with_them(tmp_path):
    marks = {"NAS": [0, 102, 0], "LPA": [-80, 0, -40], "RPA": [80, 0, -40]}
    path, raw = _bids(tmp_path, {"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "mm",
                                 "AnatomicalLandmarkCoordinates": {**marks, "Inion": "nowhere"},
                                 "AnatomicalLandmarkCoordinateSystem": "CapTrak"},
                      rows="junk\ta\tb\tc\nzero\t0\t0\t0\n")
    found = P.dataset_positions(path, raw.info)
    assert set(found.electrodes) == set(NAMES) and set(found.landmarks) == {"NAS", "LPA", "RPA"}
    assert found.landmarks_kind == "electrodes"
    assert np.allclose(found.landmarks["NAS"], [0, 0.102, 0], atol=1e-9)


def test_landmarks_of_another_system_are_left_to_the_coordinate_system_file(tmp_path):
    path, raw = _bids(tmp_path, {"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "mm",
                                 "AnatomicalLandmarkCoordinates": {"NAS": [0, 0.1, 0], "LPA": [-0.08, 0, 0],
                                                                   "RPA": [0.08, 0, 0]},
                                 "AnatomicalLandmarkCoordinateSystem": "CapTrak",
                                 "AnatomicalLandmarkCoordinateUnits": "m"})
    found = P.dataset_positions(path, raw.info)
    assert np.allclose(found.landmarks["LPA"], [-0.08, 0, 0], atol=1e-9)


def test_a_coordinate_system_file_that_cannot_be_read_states_nothing(tmp_path):
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "broken.json").write_text("{nope")
    (folder / "list.json").write_text("[1, 2]")
    assert P._read_json(folder / "broken.json") == {} and P._read_json(folder / "list.json") == {}
    assert P._read_json(None) == {} and P._landmarks_from({"AnatomicalLandmarkCoordinates": [1]}) == {}
    assert P._coordsystem_marks({"AnatomicalLandmarkCoordinateSystem": "CTF"}) == ("", {})


def test_an_electrode_table_without_name_or_coordinates_places_nothing(tmp_path):
    table = tmp_path / "e.tsv"
    table.write_text("label\tx\ty\n")
    assert P.read_electrodes(table) == {}
    table.write_text("")
    assert P.read_electrodes(table) == {}


def test_a_pos_file_s_lines_that_are_not_points_are_left_out():
    numbered, labeled = P._pos_points(["1 2 x", "1", "5 0.1 0.2 0.3", "6 nan 0 0", "nas 1 2 3"], 0.01)
    assert len(numbered) == 1 and np.allclose(numbered[0], [0.001, 0.002, 0.003])
    assert list(labeled) == ["nas"] and np.allclose(labeled["nas"][0], [0.01, 0.02, 0.03])


def test_a_sphere_through_too_few_or_degenerate_points_is_their_mean():
    pts = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert np.allclose(P.sphere_center(pts), pts.mean(axis=0))
    flat = np.array([[k, 0.0, 0.0] for k in range(6)])
    assert np.all(np.isfinite(P.sphere_center(flat)))


def test_a_dataset_whose_positions_fail_places_by_names_and_says_so(tmp_path, monkeypatch, capsys):
    path, raw = _bids(tmp_path, {"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "mm"})
    monkeypatch.setattr(P, "dataset_positions", lambda *a: (_ for _ in ()).throw(ValueError("odd table")))
    raw, placement = P.place_eeg(raw, str(path), {"montage": "auto"}, apply_eeg_montage)
    assert "The dataset's positions for sub-01_task-x_eeg.fif could not be read (ValueError: odd table)." \
        in capsys.readouterr().out
    assert set(placement.sources.values()) == {P.TEMPLATE}


def test_a_channel_named_with_punctuation_is_placed_by_its_plain_name(tmp_path):
    names = ["FP-1", "fp2", "C3", "C4", "O1", "O2", "Cz"]
    path, raw = _bids(tmp_path, {"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "mm"}, names=names)
    raw, placement = P.place_eeg(raw, str(path), {"montage": "auto"}, apply_eeg_montage)
    assert set(placement.sources.values()) == {P.DATASET}
    assert np.allclose(raw.info["chs"][0]["loc"][:3], STANDARD["Fp1"], atol=1e-6)
