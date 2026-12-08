"""The average head placed under a recording's electrodes by anatomy (M3.3c2m, E1; meg_qc/report/head_place.py): by the
recording's fiducials, else its electrodes' 10-20 names, else its cap's own layout, else none (the electrodes drawn
alone); never slid until the electrodes touch its scalp. Each path, and every montage MNE ships, checked by the 10-20
rule: the vertex and the equator electrodes at their places, no electrode by the eyes or the ear openings but those
a layout puts there."""
from __future__ import annotations

import mne
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from meg_qc.report import geometry as G
from meg_qc.report import head_place as HP
from meg_qc.report.figures.common import decoded

#: A turn and a shift a dataset's own frame may have (no coordinate system stated, a sphere's center ...).
TURN = Rotation.from_euler("xyz", [8, -5, 30], degrees=True).as_matrix()
SHIFT = np.array([0.01, -0.02, 0.03])


def _cap(name):
    ch, marks = HP.montage(name)
    names = list(ch)
    return names, np.array([ch[n] for n in names]), marks


def _rule(p, names) -> dict:
    """The rule's numbers, held to the 10-20 rule: (where an electrode stands for the vertex or the equator) at most
    10 mm from its own place on the drawn scalp, and no electrode by the eyes or ears beyond those a layout puts
    there."""
    r = HP.rule_check(p)
    for place in [r["vertex"]] + r["equator"]:
        if place is not None:
            assert place[3] <= 10.0, (place, r)
    assert r["near_eyes_or_ears"] == [], r
    return r


# ----------------------------------------------------------------------------------- each path


def test_fiducials_put_the_drawn_nasion_and_ears_on_the_recorded_ones_and_nothing_slides():
    """A recording with its fiducials (ds_eeg_example_1: MNE's standard_1005 on fsaverage's fiducials): the head is
    where the fiducials say, the 10-20 electrodes on their places; the sliding fit of 3.3c2 moved it 19 mm down and
    put Fpz, T7 and T8 15 to 17 mm off."""
    names, e, marks = _cap("standard_1020")
    p, why = HP.place_head(names, e, marks)
    assert why == "" and p.how == "fiducials" and np.allclose(p.shift, 0, atol=1e-12)
    for k, m in HP.fsaverage_marks().items():
        assert np.allclose(p.apply(m[None])[0], marks[k], atol=1e-9), k
    assert np.allclose(np.diag(p.matrix)[:2], 1.0, atol=1e-9) and abs(p.matrix[2, 2] - 1) <= HP.FIDUCIAL_RESIDUAL
    r = _rule(p, names)
    assert r["vertex"][2] <= 2 and all(q[2] <= 2 for q in r["equator"]), r
    drawn = dict(zip(p.names, p.drawn))
    for n in ("Fpz", "T7", "T8", "Fp1", "Fp2"):
        assert abs(drawn[n][2] - e[names.index(n)][2]) < 0.002, n
    assert "fiducials" in HP.placed_words(p)


def test_a_sphere_s_fiducials_are_not_believed_and_its_cap_goes_by_its_names():
    """ds007315's frame: an EEGLAB sphere (85 mm) whose 10-20 equator lies in the plane of its fiducials, which sit on
    the same circle. Placed by those fiducials T7 and T8 would land at the ear openings; placed by the names they
    stand 30 mm above them, at their places."""
    names, e, _marks = _cap("spherical_1020")
    d = e / np.linalg.norm(e, axis=1, keepdims=True)
    polar, az = np.arccos(np.clip(d[:, 2], -1, 1)), np.arctan2(d[:, 1], d[:, 0])
    polar = polar * 90 / 72                                   # the equator ring (polar 72 degrees) down to 90
    e = 0.085 * np.c_[np.sin(polar) * np.cos(az), np.sin(polar) * np.sin(az), np.cos(polar)]
    marks = {"NAS": np.array([0, 0.085, 0.0]), "LPA": np.array([-0.085, 0, 0.0]), "RPA": np.array([0.085, 0, 0.0])}
    assert HP.sphere_fiducials(marks) and HP.on_a_sphere(e)
    p, why = HP.place_head(names, e, marks)
    assert why == "" and p.how == "10-20 names" and p.on_sphere
    assert "fiducials are not used" in p.note
    r = _rule(p, names)
    drawn = dict(zip(p.names, p.drawn))
    ears = p.apply(np.array([HP.fsaverage_marks()["LPA"], HP.fsaverage_marks()["RPA"]]))
    assert min(np.linalg.norm(drawn["T7"] - ears[0]), np.linalg.norm(drawn["T8"] - ears[1])) > 0.025
    assert r["vertex"][2] <= 2
    # a cap with no 10-20 names (BioSemi's banks), whose names cannot contradict its sphere's fiducials: the
    # fiducials are still not believed, the cap goes by its own layout
    names, e, marks = _cap("biosemi128")
    assert HP.sphere_fiducials(marks)
    p, why = HP.place_head(names, e, marks)
    assert why == "" and p.how == "the biosemi128 cap's layout" and "fiducials are not used" in p.note
    _rule(p, names)


def test_a_cap_numbered_by_banks_goes_by_its_own_layout_turned_anywhere():
    """BioSemi 128 (A1 to D32, its A1 the vertex, never 10-20's earlobe) in a frame of its own: placed by MNE's
    template of the cap, A1 at the vertex, C17 at Fpz."""
    names, e, _marks = _cap("biosemi128")
    p, why = HP.place_head(names, e @ TURN.T + SHIFT, {})
    assert why == "" and p.how == "the biosemi128 cap's layout"
    r = _rule(p, names)
    assert r["vertex"][1] == "A1" and r["vertex"][2] <= 2
    assert {q[1] for q in r["equator"] if q} == {"C17", "D23", "A23", "B26"}


def test_what_nothing_places_is_drawn_alone_with_the_reason():
    names, e, _marks = _cap("biosemi128")
    rng = np.random.default_rng(0)
    shuffled = e[rng.permutation(len(e))]                      # a cap of its own layout under BioSemi's names (Face13)
    assert HP.place_head(names, shuffled, {}) == (None, "custom")
    assert HP.place_head(names[:7], e[:7], {}) == (None, "few")
    numbered = [f"X{k}" for k in range(40)]
    assert HP.place_head(numbered, e[:40], {}) == (None, "unknown")
    misplaced = _cap("standard_1020")
    shuffled = misplaced[1][rng.permutation(len(misplaced[1]))]
    assert HP.place_head(misplaced[0], shuffled, {}) == (None, "misfit")
    for why in ("few", "unknown", "custom", "misfit"):
        assert HP.WHY_ALONE[why].startswith("The electrodes alone")


def test_an_electrode_off_the_head_is_drawn_where_it_was_recorded_and_paints_nothing_on_the_scalp():
    """An ECG electrode on the chest (ds004837's EEG063, 118 mm from the scalp, which the first rule drew on the cheek)
    is drawn where it was recorded, the figure says so, and the measure on the scalp comes from the electrodes on
    it; a cap whose every electrode is off the head (MOUS's eight, 36 to 43 mm out) leaves the scalp its own color
    and its map opens on the colored electrodes."""
    names, e, marks = _cap("standard_1020")
    chest = np.array([-0.059, -0.066, -0.195])
    p, why = HP.place_head(names + ["ECG"], np.vstack([e, chest]), marks)
    assert why == "" and p.off_scalp == ["ECG"]
    assert np.allclose(p.drawn[-1], chest) and p.distances[-1] > HP.OFF_SCALP
    assert np.all(p.distances[:-1] < HP.OFF_SCALP), "every cap electrode on the scalp"
    assert "ECG lies 1" in HP.placed_words(p) and "drawn where it was recorded" in HP.placed_words(p)
    assert HP.rule_check(p)["near_eyes_or_ears"] == []
    s = _map(names + ["ECG"], np.vstack([e, chest]), p)
    field = s["data"][1]["field"]
    assert len(decoded(field["values"])) == len(names), "the field from the electrodes on the scalp"
    assert s["controls"][0]["title"] == "Color" and s["controls"][0]["active"] == 0

    away = chest + np.c_[np.arange(8) * 0.01, np.zeros(8), np.zeros(8)]
    eight = [f"EEG{k:03d}" for k in range(8)]
    q, why = HP.place_head(eight, away, marks)
    assert why == "" and q.off_scalp == eight and "8 electrodes lie" in HP.placed_words(q)
    s = _map(eight, away, q)
    reach = decoded(s["shared"][s["data"][1]["field"]["weights"]["$ref"]]["reach"])
    assert not reach.any(), "no electrode on the scalp: the scalp its own color"
    assert s["controls"][0]["active"] == 1, "the map opens on the colored electrodes"


def _map(names, at, placed) -> dict:
    """The 3-D map of electrodes ``names`` recorded ``at``, under the placement ``placed``."""
    from meg_qc.report.figures import maps as P

    sensors = [{"name": n, "kind": "eeg", "pos": q} for n, q in zip(names, at)]
    place = P.Place(sensors, {n: "eeg" for n in names}, {n: "Central" for n in names}, "")
    place.placed_head, place.head_ref, place.head_note = placed, "head-test", HP.placed_words(placed)
    return P.coils_3d([P.Layer("eeg", list(names), np.linspace(1.0, 9.0, len(names)), "STD", "uV", "EEG")], place)


# ----------------------------------------------------------------------------------- every montage MNE ships


@pytest.mark.parametrize("variant", ["no fiducials", "turned", "fiducials"])
@pytest.mark.parametrize("name", mne.channels.get_builtin_montages())
def test_every_montage_mne_ships_is_placed_by_the_10_20_rule(name, variant):
    """Every montage MNE ships (a newer MNE's too), as a dataset gives it without a coordinate system (its own frame,
    or turned and moved) and with its fiducials: placed, never a wrong drawing. Placed by its fiducials, the drawn
    nasion and ears are its own and each electrode is drawn where it is (on the scalp); placed by its names or its
    layout, the 10-20 rule holds."""
    names, e, marks = _cap(name)
    if variant == "turned":
        e = e @ TURN.T + SHIFT
    p, why = HP.place_head(names, e, marks if variant == "fiducials" else {})
    assert p is not None, why
    if p.how == "fiducials":
        for k, m in HP.fsaverage_marks().items():
            assert np.allclose(p.apply(m[None])[0], marks[k], atol=1e-6), k
        # drawn on the scalp where it was recorded: moved along the line from the head's center, never farther than
        # twice its distance to the scalp (a slope met obliquely) and a few millimeters
        moved = np.linalg.norm(p.drawn - e, axis=1)
        assert np.all(moved <= 2 * p.distances + HP.ABOVE_SCALP + 0.005), (name, (moved - p.distances).max())
        assert HP.rule_check(p)["near_eyes_or_ears"] == []
    else:
        _rule(p, names)
    assert np.median(p.distances) <= 0.020


# ----------------------------------------------------------------------------------- MEG


def _digitization(marks, points) -> pd.DataFrame:
    rows = [{"kind": "landmark", "name": k, "x": v[0], "y": v[1], "z": v[2]} for k, v in marks.items()]
    rows += [{"kind": "head_shape", "name": f"h{k}", "x": p[0], "y": p[1], "z": p[2]} for k, p in enumerate(points)]
    return pd.DataFrame(rows)


def test_a_meg_head_is_placed_by_the_fiducials_its_height_by_the_head_points():
    """The average head inside a MEG helmet: the digitized nasion and ears the drawn ones; its height fitted to the
    head points within its bound; without fiducials scaled as a whole (geometry.head_scale)."""
    marks = {"NAS": np.array([0, 0.1, 0.0]), "LPA": np.array([-0.075, 0, 0.0]), "RPA": np.array([0.075, 0, 0.0])}
    rr, tris = G.generic_head()
    start = HP.axis_scales(HP.fsaverage_marks(), marks)
    truth = rr * np.r_[start[:2], start[2] * 1.06]
    top = truth[truth[:, 2] > 0.03][::7]
    m, t = HP.meg_head(_digitization(marks, top))
    for k, v in HP.fsaverage_marks().items():
        assert np.allclose(m @ v + t, marks[k], atol=1e-9), k
    assert m[2, 2] == pytest.approx(start[2] * 1.06, rel=0.02)
    m, t = HP.meg_head(_digitization({}, top))
    assert np.allclose(m, np.eye(3) * G.head_scale(_digitization({}, top))) and not t.any()
