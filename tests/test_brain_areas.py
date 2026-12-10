"""The brain areas of a cap numbered by banks, from where its electrodes are
(step 3.4b, item 2): BIDS Manager's projection and boundaries ported
(``meg_qc.calculation.brain_areas``), a BioSemi or EGI cap's areas never
taken from its accidental 10-20 names (its A1 was "Reference", its C bank
"Central"), and a cap named by the 10-20 system as it always was. Positions
from MNE's standard montages (head frame), no recording read."""
from __future__ import annotations

import math

import mne
import numpy as np
import pytest

from meg_qc.calculation import brain_areas as B
from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.calculation.objects import QC_channel
from meg_qc.calculation import lobes as calc_lobes
from meg_qc.calculation import settings_reading


def _montage(kind):
    """``{name: position}`` of MNE's standard montage ``kind`` in the head frame."""
    return {n: np.asarray(p, dtype=float) for n, p in mne.channels.make_standard_montage(kind).get_positions()["ch_pos"].items()}


# --------------------------------------------------------------------------- #
# The port
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("x, y, expected", [
    (0.0, 0.0, ("midline", "central")), (0.0, 0.5, ("midline", "frontal")), (0.0, -0.6, ("midline", "occipital")),
    (0.0, -0.2, ("midline", "parietal")), (-0.3, 0.6, ("left", "frontal")), (0.3, 0.6, ("right", "frontal")),
    (-0.8, 0.0, ("left", "temporal")), (0.8, 0.0, ("right", "temporal")), (-0.3, -0.3, ("left", "parietal")),
    (0.3, -0.7, ("right", "occipital")), (0.3, 0.1, ("right", "central")),
    # The boundaries, as BIDS Manager draws them (strict inequalities).
    (0.12, 0.0, ("right", "central")), (0.1199, 0.0, ("midline", "central")), (0.0, 0.35, ("midline", "central")),
    (0.0, 0.3501, ("midline", "frontal")), (0.0, -0.5, ("midline", "parietal")), (0.0, -0.5001, ("midline", "occipital")),
    (0.6, 0.0, ("right", "central")), (0.6001, 0.0, ("right", "temporal")), (0.0, -0.05, ("midline", "parietal")),
    (0.0, -0.0499, ("midline", "central")),
])
def test_a_projected_position_has_bids_manager_s_area(x, y, expected):
    assert B.side_and_lobe(x, y) == expected


@pytest.mark.parametrize("side, lobe, name", [
    ("left", "frontal", "Left Frontal"), ("right", "temporal", "Right Temporal"), ("midline", "parietal", "Parietal"),
    ("midline", "occipital", "Occipital"), ("left", "central", "Central"), ("midline", "central", "Central"),
    ("right", "central", "Central"),
])
def test_an_area_is_named_as_every_eeg_electrode_s(side, lobe, name):
    assert B.area_name(side, lobe) == name
    assert name in calc_lobes.EEG_LOBE_COLORS


def test_the_projection_is_mne_s_topographic_one():
    """On a sphere: the top at the origin, the equator at radius 1, +y the
    front, +x the right; a cap below the equator scaled to 0.95."""
    def on_sphere(polar_deg, azimuth_deg, center=(0.01, -0.02, 0.04), radius=0.09):
        polar, azimuth = math.radians(polar_deg), math.radians(azimuth_deg)
        return np.asarray(center) + radius * np.array([math.sin(polar) * math.cos(azimuth),
                                                       math.sin(polar) * math.sin(azimuth), math.cos(polar)])

    cap = [on_sphere(p, a) for p, a in [(0, 0), (45, 90), (45, -90), (90, 0), (90, 180), (60, 45), (30, 200)]]
    inside = B.project(cap[:3] + cap[5:])
    # Within the head's circle: not scaled; 45 degrees from the top at radius 0.5, 60 at 2/3.
    assert np.allclose(inside[0], 0, atol=1e-9)
    assert np.allclose(inside[1], [0, 0.5], atol=1e-9) and np.allclose(inside[2], [0, -0.5], atol=1e-9)
    assert np.allclose(inside[3], [2 / 3 * np.cos(np.pi / 4), 2 / 3 * np.sin(np.pi / 4)], atol=1e-9)
    # The equator reaches radius 1: beyond 0.95, so the whole cap is scaled, its shape kept.
    xy = B.project(cap)
    assert np.isclose(np.max(np.linalg.norm(xy, axis=1)), B.EDGE)
    assert np.allclose(xy[3], [B.EDGE, 0], atol=1e-9) and np.allclose(xy[4], [-B.EDGE, 0], atol=1e-9)
    assert np.allclose(xy[1], [0, 0.5 * B.EDGE], atol=1e-9)


def test_areas_by_position_put_the_10_20_places_where_their_names_say():
    """Left and right, front and back as the 10-20 names say them, from the
    positions alone (the colin27 10-20 template)."""
    positions = _montage("colin27_1020")
    areas = B.areas_by_position(positions)
    expected = {"Fp1": "Left Frontal", "Fp2": "Right Frontal", "Fpz": "Frontal", "F3": "Left Frontal",
                "F4": "Right Frontal", "T7": "Left Temporal", "T8": "Right Temporal", "C3": "Central",
                "C4": "Central", "Cz": "Central", "P3": "Left Parietal", "P4": "Right Parietal", "Pz": "Parietal",
                "O1": "Left Occipital", "O2": "Right Occipital", "Oz": "Occipital"}
    assert {n: areas[n] for n in expected} == expected


# --------------------------------------------------------------------------- #
# The calculation's brain areas
# --------------------------------------------------------------------------- #
def _channels(names, positions=None):
    chans = [QC_channel(name=n, type="eeg") for n in names]
    for ch in chans:
        p = (positions or {}).get(ch.name)
        ch.loc = np.r_[p, np.zeros(9)] if p is not None else np.zeros(12)
    return {"mag": [], "grad": [], "eeg": chans}


def _lobes(objs):
    return {ch.name: (ch.lobe, ch.lobe_color) for ch in objs["eeg"]}


def test_a_biosemi_cap_has_its_areas_by_position_never_by_its_names():
    positions = _montage("biosemi128")
    objs, said = calc_lobes.assign_channels_properties(_channels(list(positions), positions), "EEG", "EEG")
    lobes = _lobes(objs)
    expected = B.areas_by_position(positions)
    assert {n: lobe for n, (lobe, _c) in lobes.items()} == expected
    assert all(color == calc_lobes.EEG_LOBE_COLORS[lobe] for lobe, color in lobes.values())
    # Its A1 is not the left mastoid and its C bank is not the central row.
    assert lobes["A1"][0] != "Reference" and "Reference" not in {lobe for lobe, _c in lobes.values()}
    assert {lobes[f"C{k}"][0] for k in range(1, 33)} != {"Central"}
    assert "by banks" in said and "where each electrode is" in said
    # Every area of the head is reached, both sides and the midline.
    assert {"Left Frontal", "Right Frontal", "Left Temporal", "Right Temporal", "Left Parietal", "Right Parietal",
            "Left Occipital", "Right Occipital", "Central"} <= set(expected.values())


def test_an_egi_cap_has_its_areas_by_position():
    positions = _montage("GSN-HydroCel-129")
    lobes = _lobes(calc_lobes.assign_channels_properties(_channels(list(positions), positions), "EEG", "EEG")[0])
    assert {n: lobe for n, (lobe, _c) in lobes.items()} == B.areas_by_position(positions)
    assert "Extra" not in {lobe for lobe, _c in lobes.values()}


def test_a_bank_named_electrode_without_a_position_is_extra():
    positions = _montage("biosemi128")
    names = [f"A{k}" for k in range(1, 33)] + [f"B{k}" for k in range(1, 33)]
    placed = {n: positions[n] for n in names[:40]}
    objs, said = calc_lobes.assign_channels_properties(_channels(names, placed), "EEG", "EEG")
    lobes = _lobes(objs)
    assert {lobes[n][0] for n in names[40:]} == {"Extra"}
    assert {n: lobes[n][0] for n in names[:40]} == B.areas_by_position(placed)
    assert "24 of its 64 electrodes have no position" in said
    nothing = _lobes(calc_lobes.assign_channels_properties(_channels(names), "EEG", "EEG")[0])
    assert {lobe for lobe, _c in nothing.values()} == {"Extra"}


def test_a_10_20_cap_keeps_its_areas_by_name():
    """A cap named by the 10-20 system: the areas its names say, as before,
    wherever its electrodes are (none placed, or placed anywhere)."""
    names = ["Fp1", "Fpz", "F7", "FC5", "FT9", "C3", "Cz", "CP6", "T7", "T3", "TP10", "P4", "Pz", "PO8", "O1", "Iz",
             "A1", "A2", "M1", "Nz", "EXG1", "VEOG"]
    expected = {"Fp1": "Left Frontal", "Fpz": "Frontal", "F7": "Left Frontal", "FC5": "Left Frontal",
                "FT9": "Left Temporal", "C3": "Central", "Cz": "Central", "CP6": "Right Parietal",
                "T7": "Left Temporal", "T3": "Left Temporal", "TP10": "Right Temporal", "P4": "Right Parietal",
                "Pz": "Parietal", "PO8": "Right Occipital", "O1": "Left Occipital", "Iz": "Occipital",
                "A1": "Reference", "A2": "Reference", "M1": "Reference", "Nz": "Reference", "EXG1": "Extra",
                "VEOG": "Extra"}
    for positions in (None, {n: np.array([0.0, 0.0, 0.09]) for n in names}):
        objs, said = calc_lobes.assign_channels_properties(_channels(names, positions), "EEG", "EEG")
        assert {n: lobe for n, (lobe, _c) in _lobes(objs).items()} == expected
        assert said == "Color coding by brain region based on standard 10-20/10-10 EEG electrode nomenclature."


def test_initial_processing_places_a_bank_named_cap(tmp_path):
    """Through initial processing: a BioSemi recording holding its electrodes'
    positions gets its areas from them in its channel table (the positions are
    read before the areas are given)."""
    import os

    from meg_qc.outputs import Analysis, recording_from_raw

    montage = mne.channels.make_standard_montage("biosemi128")     # A1 to D32
    info = mne.create_info(montage.ch_names, 250.0, "eeg")
    raw = mne.io.RawArray(np.random.default_rng(2).normal(0, 1e-5, (128, 5000)), info, verbose=False)
    raw.set_montage(montage)
    path = tmp_path / "ds" / "sub-01" / "eeg" / "sub-01_task-rest_eeg.fif"
    path.parent.mkdir(parents=True)
    raw.save(path, verbose=False)
    settings = settings_reading.get_all_config_params(os.path.join(os.path.dirname(os.path.dirname(imq.__file__)), "settings",
                                                      "settings.ini"))
    analysis = Analysis(root=tmp_path / "out" / "MEEGqc", source=tmp_path / "out" / "MEEGqc", dataset=tmp_path / "ds")
    out = imq.initial_processing(settings["default"], settings["Filtering"], settings["Epoching"], str(path), analysis,
                                 recording_from_raw(str(path)), settings["EEG_settings"])
    table = out[13][0].content
    positions = {r["Name"]: np.array([r["Sensor_location_0"], r["Sensor_location_1"], r["Sensor_location_2"]], float)
                 for _, r in table.iterrows()}
    assert dict(zip(table["Name"], table["Lobe"])) == B.areas_by_position(positions)
    assert table.loc[table["Name"] == "A1", "Lobe"].item() != "Reference"
    assert "by banks" in out[16]
