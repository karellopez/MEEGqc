"""A measure on a surface and on the sensors in 3-D (M3.3c2, A13; 3.3c2m: E2, G1, M1, M6, #35): every electrode a
small lit sphere on MNE's average head placed by anatomy (meg_qc/report/head_place.py), the measure painted over
the scalp where the electrodes are (the weights held once, the field spread by the page), a MEG map's field over its
helmet, the Color choice and the surface shown or hidden, the names, the QC marks facing the reader from any side
(meg_qc/report/head3d.py, figures/scalp.py, figures/helmet.py, figures/maps.py, figures/scene3d.py,
figures/names.py)."""
from __future__ import annotations

import numpy as np
import pytest

from meg_qc.report import geometry as G
from meg_qc.report import head3d as H
from meg_qc.report import head_place as HP
from meg_qc.report.figures import helmet as HM
from meg_qc.report.figures import maps as P
from meg_qc.report.figures import names as N
from meg_qc.report.figures import surface as SF
from meg_qc.report.figures import scene3d as V
from meg_qc.report.figures.common import decoded
from meg_qc.report.palette import ELECTRODE, HEAD_SKIN
from meg_qc.report.surfaces import cut_surface, subdivided


def _cap(name: str):
    ch, marks = HP.montage(name)
    names = list(ch)
    return names, np.array([ch[n] for n in names]), marks


def test_an_electrode_is_a_small_lit_sphere():
    unit, tris = H.icosphere()
    assert (len(unit), len(tris)) == (42, 80) and H.sphere_vertices() == 42
    assert np.allclose(np.linalg.norm(unit, axis=1), 1.0)
    corners = unit[tris]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert (np.einsum("ij,ij->i", normals, corners.mean(axis=1)) > 0).all(), "every triangle faces outward"
    sensors = [{"name": f"E{k}", "kind": "eeg", "pos": np.array([0.01 * k, 0.02, 0.09])} for k in range(3)]
    (t,) = H.sensor_meshes(sensors, {s["name"]: 0 for s in sensors}, 1)
    v = np.array(t.vertices)
    assert len(v) == 3 * 42 and len(t.i) == 3 * 80
    assert H.sphere_owners(t) == [0, 1, 2]
    for k, s in enumerate(sensors):
        radii = np.linalg.norm(v[42 * k:42 * (k + 1)] - s["pos"], axis=1)
        assert np.allclose(radii, H.ELECTRODE_RADIUS) and H.ELECTRODE_RADIUS == 0.004


def test_the_field_s_weights_spread_the_values_as_bids_manager_and_fade_beyond_the_sensors():
    """G1: each vertex the Gaussian-weighted mean of its nearest sensors (BIDS Manager's FieldSpread), a sensor without
    a value left out; full where the nearest sensor is within 0.7 of the spacing, the surface's own color from 1.2,
    a smooth step between (MNE's maps mask half a sensor distance beyond the sensors, BIDS Manager's cap ends under
    the lowest electrodes): the face and the neck far from every electrode stay skin."""
    names, e, marks = _cap("biosemi64")             # down to Fp1, Fpz and Fp2 in front (a cap of 64: no Nz)
    p, _ = HP.place_head(names, e, {})
    w = H.field_weights(p.vertices, p.drawn)
    assert w["index"].shape == (len(p.vertices), H.FIELD_NEIGHBORS) and w["weight"].dtype == np.float32
    flat = H.spread(w, np.full(len(names), 7.5))
    assert np.allclose(flat, 7.5)
    values = p.drawn[:, 0] * 100 + 3.0
    field = H.spread(w, values)
    assert values.min() - 1e-6 <= field.min() and field.max() <= values.max() + 1e-6
    holes = values.copy()
    holes[::2] = np.nan
    assert np.isfinite(H.spread(w, holes)).all(), "a sensor without a value is left out"
    assert H.spread(w, np.full(len(names), np.nan)) is None
    spacing = G.spacing_of(p.drawn)
    d = np.min(np.linalg.norm(p.vertices[:, None] - p.drawn[None], axis=2), axis=1) / spacing
    assert np.all(w["reach"][d <= H.FIELD_REACH[0]] == 1) and np.all(w["reach"][d >= H.FIELD_REACH[1]] == 0)
    between = (d > H.FIELD_REACH[0] + 0.01) & (d < H.FIELD_REACH[1] - 0.01)
    assert between.any() and np.all((w["reach"][between] > 0) & (w["reach"][between] < 1)), "a smooth edge, not a ring"
    face = p.apply(HP.fsaverage_eyes())
    eyes = np.argmin(np.linalg.norm(p.vertices[:, None] - face[None], axis=2), axis=0)
    assert np.all(w["reach"][eyes] == 0), "the eyes are skin"


def test_on_a_head_the_field_also_ends_at_the_electrodes_outline_so_a_sparse_cap_leaves_the_face_skin():
    """G1 on a sparse cap (the 19 electrodes of the 10-20 system, 60 to 70 mm apart, as ds_007181's and ds_007262's):
    the spacing alone painted the eyes from Fp1 and Fp2 (the reach there 0.93 and 1); the electrodes' outline, seen
    from the head's center as a topographic map projects it (MNE's mask), ends the field from 0.15 to 0.45 of the
    spacing beyond it, and changes nothing inside it."""
    ch, marks = HP.montage("standard_1020")
    classic = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8",
               "O1", "O2"]
    p, _ = HP.place_head(classic, np.array([ch[n] for n in classic]), marks)
    face = p.apply(HP.fsaverage_eyes())
    eyes = np.argmin(np.linalg.norm(p.vertices[:, None] - face[None], axis=2), axis=0)
    alone, outlined = H.field_weights(p.vertices, p.drawn), H.field_weights(p.vertices, p.drawn, p.shift)
    assert alone["reach"][eyes].min() > 0.5, "the spacing alone reaches the eyes"
    assert np.all(outlined["reach"][eyes] == 0), "the eyes are skin"
    o = H.outline_reach(p.vertices, p.drawn, p.shift, G.spacing_of(p.drawn))
    assert np.allclose(outlined["reach"], np.minimum(alone["reach"], o), atol=1e-6)
    near = np.argmin(np.linalg.norm(p.vertices[:, None] - p.drawn[None], axis=2), axis=0)
    assert np.all(o[near] == 1), "under every electrode the field shows in full"
    between = (o > 0) & (o < 1)
    assert between.any(), "a smooth edge, not a cut"
    assert np.all(H.outline_reach(p.vertices, p.drawn[:2], p.shift, 0.05) == 1), "two electrodes draw no outline"
    sensors = [{"name": n, "kind": "eeg", "pos": ch[n]} for n in classic]
    place = P.Place(sensors, {n: "eeg" for n in classic}, {n: "Central" for n in classic}, "")
    place.placed_head, place.head_ref, place.head_note = p, "head-test", HP.placed_words(p)
    s = P.coils_3d([P.Layer("eeg", classic, np.linspace(1.0, 9.0, len(classic)), "STD", "µV", "EEG")], place)
    reach = decoded(s["shared"][s["data"][1]["field"]["weights"]["$ref"]]["reach"])
    assert np.allclose(reach, outlined["reach"], atol=1e-6), "the EEG map's field ends at the outline"


def _place(name: str = "biosemi32", head: bool = True):
    names, e, marks = _cap(name)
    sensors = [{"name": n, "kind": "eeg", "pos": p} for n, p in zip(names, e)]
    place = P.Place(sensors, {n: "eeg" for n in names}, {n: "Central" for n in names}, "")
    if head:
        place.placed_head, _ = HP.place_head(names, e, marks)
        place.head_ref = "head-test"
        place.head_note = HP.placed_words(place.placed_head)
    else:
        place.head_note = HP.WHY_ALONE["few"].format(n=7)
    layer = P.Layer("eeg", names, np.linspace(1.0, 9.0, len(names)), "STD", "µV", "EEG")
    return place, layer, names


def test_an_eeg_map_paints_the_field_with_dark_spheres_on_it_and_one_color_bar_of_its_own():
    place, layer, names = _place()
    flags = P.Flags({"noisy": [names[3]]}, {"noisy": "Noisy channels"})
    s = P.coils_3d([layer], place, flags)
    dark, head, colored, plain, rims, holder = s["data"][:6]
    assert dark["color"] == ELECTRODE and "intensity" not in dark and dark.get("visible", True)
    assert head["$ref"] == "head-test" and "intensity" not in head, "the page colors the vertices"
    f = head["field"]
    weights = s["shared"][f["weights"]["$ref"]]
    assert len(decoded(weights["reach"])) == len(place.placed_head.vertices)
    assert np.allclose(decoded(f["values"]), layer.values, atol=1e-6) and f["base"] == HEAD_SKIN
    assert head["hovertemplate"] == "%{text}<extra></extra>" and f["near"].startswith("Scalp, between the electrodes")
    assert colored["visible"] is False and colored["intensity"]["times"] == 42 and not colored["showscale"]
    assert plain["color"] == HEAD_SKIN and plain["visible"] is False
    assert rims["color"] == ELECTRODE and rims["visible"] is False and rims["hoverinfo"] == "skip"
    assert holder["showscale"] and holder["opacity"] == 0 and holder["hoverinfo"] == "skip"
    assert (holder["cmin"], holder["cmax"]) == (colored["cmin"], colored["cmax"]) == (f["cmin"], f["cmax"])
    assert s["surface"] == {"surface_field": 1, "surface_plain": 3, "sensors_plain": 0, "sensors_colored": 2, "rims": 4}
    # the electrodes drawn where the placement put them (on the scalp)
    drawn = dict(zip(place.placed_head.names, place.placed_head.drawn))
    v = decoded(s["shared"]["sphere_x"])
    assert v[:42].mean() == pytest.approx(drawn[names[0]][0], abs=1e-6)
    # the QC mark: data the page draws over the scene (R4: it follows a turn), at its electrode's drawn sphere's middle,
    # pointing away from the electrodes' middle; never a trace of the scene
    mark = s["marks3d"][0]
    assert (mark["key"], mark["shape"], mark["color"], mark["names"]) == ("noisy", "circle", "@p:flag.noisy", [names[3]])
    assert len(s["data"]) == 6 and s["qc"]["traces"] == []
    at, normal = decoded(mark["at"]), decoded(mark["normal"])
    assert np.allclose(at, drawn[names[3]], atol=1e-5), "the middle of its drawn sphere"
    assert np.linalg.norm(normal) == pytest.approx(1.0, abs=1e-5)


def test_the_color_choice_and_the_surface_shown_or_hidden_set_the_traces():
    """The Style menu: Color (Head, Electrodes, Head and electrodes), Head (Shown, Hidden: the montage alone, the
    electrodes carrying the measure), Color map (with Reverse beside it on the page); the page sets the traces by the
    roles with :func:`scalp.surface_visible`."""
    place, layer, _names = _place()
    s = P.coils_3d([layer], place)
    titles = [c["title"] for c in s["controls"]]
    assert titles == ["Color", "Head", "Color map", "Names"]
    color = s["controls"][0]
    assert [b["label"] for b in color["buttons"]] == ["Head", "Electrodes", "Head and electrodes"]
    assert s["controls"][1]["surface"] == "shown" and color["surface"] == "color"
    assert s["controls"][2]["colormap"] == [1, 2, 5] or s["controls"][2]["colormap"] == [2, 5]
    roles = s["surface"]
    want = {(0, True): {1, 0}, (1, True): {2, 3}, (2, True): {1, 2, 4}}
    for (c, shown), on in want.items():
        assert {k for k, v in SF.surface_visible(roles, c, shown).items() if v} == on
    for c in range(3):
        assert {k for k, v in SF.surface_visible(roles, c, False).items() if v} == {2}, "the electrodes alone, colored"
    # the scene: its own outline, and the electrodes' alone for the head hidden
    f = s["frame3d"]
    assert f["outline"] == {"$ref": "outline_all"} and f["alone"]["outline"] == {"$ref": "outline_sensors"}
    assert "outline_all" in s["shared"] and "outline_sensors" in s["shared"]


def test_without_a_head_the_colored_spheres_are_drawn_alone_and_the_figure_says_why():
    place, layer, _names = _place(head=False)
    s = P.coils_3d([layer], place)
    assert len(s["data"]) == 1 and s["data"][0]["intensity"]["times"] == 42
    assert [c["title"] for c in s["controls"]] == ["Color map", "Names"]
    assert s["note_3d"].startswith("The electrodes alone") and "surface" not in s


def _meg_place(two: bool = False):
    """A MEGIN-like grid: locations on a cap, a magnetometer and two gradiometers at each, on a helmet."""
    rng = np.random.default_rng(1)
    d = rng.normal(size=(30, 3))
    d[:, 2] = np.abs(d[:, 2]) + 0.3
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    sensors = []
    for k, p in enumerate(d * 0.11):
        ez = p / np.linalg.norm(p)
        for suffix, kind in (("1", "mag"), ("2", "grad"), ("3", "grad")):
            sensors.append({"name": f"MEG{k:03d}{suffix}", "kind": kind, "coil": 3012, "pos": p, "ez": ez,
                            "ex": np.full(3, np.nan), "ey": np.full(3, np.nan)})
    types = {s["name"]: s["kind"] for s in sensors}
    rr, tris = subdivided(*_sphere(0.125))
    place = P.Place(sensors, types, {n: "Central" for n in types}, "Vectorview", helmet_ref="helmet",
                    head_ref="head-meg", helmet_mesh=(rr, tris))
    mags = [s["name"] for s in sensors if s["kind"] == "mag"]
    grads = [s["name"] for s in sensors if s["kind"] == "grad"]
    layers = [P.Layer("mag", mags, np.linspace(1, 9, len(mags)), "STD", "fT", "MAG")]
    if two:
        layers.insert(0, P.Layer("grad", grads, np.linspace(2, 8, len(grads)), "STD", "fT/cm", "GRAD"))
    return place, layers


def _sphere(r):
    v, f = H.icosphere(2)
    return v * r, f


def test_a_meg_map_paints_the_field_over_the_helmet_and_colors_the_coils_as_bids_manager_does():
    """M1: one type, the measure as a smooth field over the helmet where the coils are and each coil by its own value
    (BIDS Manager's default: Helmet and coils), the coils outlined; the Color choice; MAG and GRAD together: no field
    (one field cannot mix two units), each type its color bar."""
    place, layers = _meg_place()
    s = P.coils_3d(layers, place)
    plain, field, colored, glass, rims, holder, fade, head = s["data"][:8]
    # V2: beyond the coils the field fades to the theme's glass, see-through (its alpha in each vertex's color), drawn
    # as a trace of its own over the same mesh: the triangles wholly under the field opaque (their depth kept), the
    # others fading; together every triangle of the helmet once
    assert field["$ref"] == fade["$ref"] == "helmet" and field["opacity"] == 1.0
    assert fade["field"]["base"] == HM.GLASS == "@u:fg/0.24" and field["field"]["base"] == "@u:fg"
    tris = np.vstack([np.c_[decoded(x["i"]), decoded(x["j"]), decoded(x["k"])] for x in (field, fade)])
    assert sorted(map(tuple, tris.tolist())) == sorted(map(tuple, place.helmet_mesh[1].tolist()))
    assert len(decoded(field["i"])) and len(decoded(fade["i"])), "the field whole near the coils, fading below them"
    assert s["surface"]["surface_fade"] == 6 and SF.surface_visible(s["surface"], 0, True)[6] is True
    assert SF.surface_visible(s["surface"], 1, True)[6] is False
    assert glass["color"] == "@u:fg" and glass["opacity"] == HM.GLASS_OPACITY
    assert len(decoded(field["field"]["values"])) == 30, "one value per location"
    assert colored.get("visible", True) and not colored["showscale"] and holder["showscale"]
    assert plain["visible"] is False and glass["visible"] is False and rims.get("visible", True)
    assert head["$ref"] == "head-meg"
    color = s["controls"][0]
    assert [b["label"] for b in color["buttons"]] == ["Helmet", "Coils", "Helmet and coils"] and color["active"] == 2
    assert [c["title"] for c in s["controls"]] == ["Color", "Helmet", "Color map", "Head", "Names"]
    # the coils' outlines: each a dark copy of its tile, larger and a little behind it
    sh = s["shared"]
    assert colored["x"] == plain["x"] == {"$ref": "coil0_x"} and rims["i"] == {"$ref": "coil0_i"}, "geometry held once"
    v = np.c_[decoded(sh["outline0_x"]), decoded(sh["outline0_y"]), decoded(sh["outline0_z"])]
    c = np.c_[decoded(sh["coil0_x"]), decoded(sh["coil0_y"]), decoded(sh["coil0_z"])]
    assert len(v) == len(c) and np.linalg.norm(v[:4] - v[:4].mean(0), axis=1).mean() > np.linalg.norm(
        c[:4] - c[:4].mean(0), axis=1).mean()
    both = P.coils_3d(_meg_place(two=True)[1], place)
    assert not [t for t in both["data"] if "field" in t] and "surface" not in both
    assert sum(1 for t in both["data"] if t.get("showscale")) == 2


def test_every_3d_map_s_qc_marks_sit_on_their_own_sensor_part_facing_the_reader():
    """#35, R4: a MEGIN location's magnetometer and two gradiometers flagged: each mark at its own part of the square
    (its tile's center) with the coil's outward normal, as data the page draws over the scene with the camera the
    reader sees (during a turn too: a mark moved in the scene by a restyle stopped the turn)."""
    place, layers = _meg_place(two=True)
    flagged = ["MEG0001", "MEG0002", "MEG0003"]
    s = P.coils_3d(layers, place, P.Flags({"noisy": flagged}, {"noisy": "Noisy channels"}))
    assert "facing" not in s and s["qc"]["traces"] == [], "no mark in the scene"
    mark = s["marks3d"][0]
    centers = decoded(mark["at"]).reshape(-1, 3)
    assert mark["names"] == flagged and mark["label"] == "Noisy channels" and mark["shape"] == "circle"
    assert len(centers) == 3 and len({tuple(np.round(c, 6)) for c in centers}) == 3, "three parts, three centers"
    normals = decoded(mark["normal"]).reshape(-1, 3)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-5)
    flat = P.coils_3d(layers, place, P.Flags({"flat": flagged[:1]}, {"flat": "Flat channels"}))
    assert flat["marks3d"][0]["shape"] == "square" and flat["marks3d"][0]["color"] == "@p:flag.flat"


def test_names_are_short_and_held_where_their_sensors_are():
    """M6: BIDS Manager's compact names (the shared prefix and a CTF system's suffix left out, a location written
    once), in 2-D at the locations, in 3-D just beyond each sensor with its outward direction."""
    assert N.compact_names([["MEG0111"], ["MEG0112", "MEG0113"]]) == ["0111", "0112/3"]
    assert N.compact_names([["MLC11-4408"], ["MRC12-4408"]]) == ["MLC11", "MRC12"]
    assert N.compact_names([["A1"], ["A2"], ["B13"]]) == ["A1", "A2", "B13"], "never a bank's letter"
    assert N.compact_names([["Cz"], ["C3"]]) == ["Cz", "C3"]
    place, layer, names = _place()
    s = P.coils_3d([layer], place)
    n = s["names"]
    assert n["text"] == names and len(decoded(n["at"])) == 3 * len(names)
    at, out = decoded(n["at"]).reshape(-1, 3), decoded(n["normal"]).reshape(-1, 3)
    drawn = dict(zip(place.placed_head.names, place.placed_head.drawn))
    assert np.allclose(at[0], drawn[names[0]] + out[0] * N.OUTWARD, atol=1e-5)
    assert np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-5)
    two = P.map_2d(layer, place)
    assert two["names"]["text"] and [c for c in two["controls"] if c.get("names")]
    assert not [b for c in two["controls"] if c["title"] == "Sensors" for b in c["buttons"] if b["label"] == "Names"]


def test_a_map_s_scene_is_fixed_to_what_it_draws_and_its_camera_holds_it_whole_turned_to_any_side():
    """L1, every 3-D map (MEG too since 3.3c2m): the scene's ranges hold every vertex drawn and the room for the
    rims and the QC marks, its aspect is the data's own, the camera at the nearest distance at which the outline
    stays whole in a square figure turned to any side."""
    for place, layers in (_place()[:2], _meg_place()):
        layers = layers if isinstance(layers, list) else [layers]
        s = P.coils_3d(layers, place)
        scene, f = s["layout"]["scene"], s["frame3d"]
        tiles = H.sensor_meshes(P._placed(layers, place)[0], {n: 0 for n in layers[0].names}, 1)
        points = V.drawn_points(tiles, place)
        lo = np.array([scene[f"{a}axis"]["range"][0] for a in "xyz"])
        hi = np.array([scene[f"{a}axis"]["range"][1] for a in "xyz"])
        assert np.all(points.min(axis=0) - lo >= V.LIFT - 1e-6) and np.all(hi - points.max(axis=0) >= V.LIFT - 1e-6)
        assert scene["aspectmode"] == "manual" and max(scene["aspectratio"].values()) == 1.0
        outline = decoded(s["shared"][f["outline"]["$ref"]]).reshape(-1, 3)
        eye = np.array([scene["camera"]["eye"][a] for a in "xyz"])
        assert np.linalg.norm(eye) == pytest.approx(V.fit_distance(outline, eye, 1.0), rel=1e-4)


def test_every_head_is_lit_softly_from_above_one_look_for_eeg_and_meg():
    place, layer, _names = _place()
    heads = [t for t in P.coils_3d([layer], place)["data"] if t.get("$ref") == "head-test"]
    meg_place, layers = _meg_place()
    heads += [t for t in P.coils_3d(layers, meg_place)["data"] if t.get("$ref") == "head-meg"]
    assert len(heads) == 3
    for t in heads:
        assert {k: t[k] for k in H.HEAD_SHADING} == H.HEAD_SHADING


def _volume(v, f) -> float:
    return float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)


def test_the_average_head_ends_on_a_straight_closed_cut_under_its_neck():
    a, b = (np.array(x) for x in G.NECK_CUT)
    up = np.cross((1.0, 0.0, 0.0), b - a)
    up = (up if up[2] > 0 else -up) / np.linalg.norm(up)
    rr, tris = G.generic_head()
    side = (rr - a) @ up
    assert side.min() > -1e-9, "nothing below the cut"
    whole, whole_tris = G._fsaverage_head()
    assert 0.95 * _volume(whole, whole_tris) < _volume(rr, tris) < _volume(whole, whole_tris)
    v, f = (np.asarray(x) for x in H.icosphere(3))
    cv, cf = cut_surface(v, f, (0.0, 0.0, -0.5), (0.0, 0.0, 1.0))
    expected = 1 - np.pi * 0.5 ** 2 * (3 - 0.5) / 3 / (4 / 3 * np.pi)
    assert _volume(cv, cf) / _volume(v, f) == pytest.approx(expected, abs=0.005)
    sv, sf = subdivided(v, f)
    assert len(sf) == 4 * len(f) and _volume(sv, sf) == pytest.approx(_volume(v, f), rel=1e-9), "the shape kept"
