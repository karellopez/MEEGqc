"""EEG in 3-D (M3.3c2, A13): every electrode a small lit sphere, MNE's average head (fsaverage) placed by the
fiducials and scaled so the electrodes sit on its scalp, the measure painted over the scalp as BIDS Manager paints it,
QC marks that face the reader from any side (meg_qc/report/head3d.py, meg_qc/report/figures/scalp.py,
meg_qc/report/figures/maps.py)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from meg_qc.report import geometry as G
from meg_qc.report import head3d as H
from meg_qc.report.figures import scene3d as V
from meg_qc.report.figures import maps as P
from meg_qc.report.surfaces import cut_surface
from meg_qc.report.figures.common import HALO, decoded
from meg_qc.report.palette import ELECTRODE, HEAD_SKIN


def _cap(name: str):
    """A standard cap MNE ships, in the head frame its fiducials define: (names, positions, fiducials)."""
    import mne
    from mne.channels.montage import transform_to_head

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        pos = transform_to_head(mne.channels.make_standard_montage(name)).get_positions()
    names = list(pos["ch_pos"])
    return names, np.array([pos["ch_pos"][n] for n in names]), {"NAS": pos["nasion"], "LPA": pos["lpa"],
                                                                 "RPA": pos["rpa"]}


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


@pytest.mark.parametrize("cap", ["standard_1020", "biosemi64", "GSN-HydroCel-129"])
def test_the_average_head_is_placed_on_a_cap_with_its_electrodes_on_the_scalp(cap):
    """Each electrode's center is meant to sit 2 mm above the scalp (half its sphere shows). Measured on MNE's caps
    and on every EEG dataset of the test data: medians 1.5 to 2.3 mm, 90th percentiles at most 5.1 mm, the farthest
    at most 11.9 mm (the mastoid electrodes M1, M2, A1, under the ears, where the average head curves in toward
    the neck); the bounds leave a millimeter or so above those."""
    names, electrodes, marks = _cap(cap)
    fit = H.fit_head(electrodes, marks)
    assert fit is not None and fit.from_fiducials
    rr, tris = G.generic_head()
    assert np.array_equal(fit.triangles, tris), "fsaverage's own head, never a surface fitted to the electrodes"
    assert np.allclose(fit.vertices, rr * fit.scale + fit.shift)
    d = fit.distances * 1000
    assert len(d) == len(names)
    assert 1.0 <= np.median(d) <= 3.0 and np.percentile(d, 90) <= 6.0 and d.max() <= 13.0, (
        np.median(d), np.percentile(d, 90), d.max(), names[int(np.argmax(d))])
    assert np.allclose(H.surface_distances(electrodes, fit.vertices, fit.triangles), fit.distances)


def test_too_few_electrodes_place_no_head():
    _names, electrodes, marks = _cap("biosemi64")
    assert H.fit_head(electrodes[:H.MIN_ELECTRODES - 1], marks) is None
    assert H.fiducials(None) == {}


def test_the_measure_is_spread_over_the_scalp_as_bids_manager_spreads_it():
    _names, electrodes, marks = _cap("biosemi64")
    fit = H.fit_head(electrodes, marks)
    flat = H.scalp_field(fit.vertices, electrodes, np.full(len(electrodes), 7.5))
    assert flat.shape == (len(fit.vertices),) and np.allclose(flat, 7.5)
    values = electrodes[:, 0] * 100 + 3.0   # left to right
    field = H.scalp_field(fit.vertices, electrodes, values)
    assert values.min() - 1e-9 <= field.min() and field.max() <= values.max() + 1e-9
    nearest = np.argmin(np.linalg.norm(fit.vertices[:, None] - electrodes[None], axis=2), axis=0)
    assert np.corrcoef(field[nearest], values)[0, 1] > 0.98, "the field follows the electrodes under it"
    holes = values.copy()
    holes[::2] = np.nan
    assert np.isfinite(H.scalp_field(fit.vertices, electrodes, holes)).all(), "an electrode without a value is left out"
    assert H.scalp_field(fit.vertices, electrodes, np.full(len(electrodes), np.nan)) is None


def _place(fit: bool):
    names, electrodes, marks = _cap("biosemi32")
    sensors = [{"name": n, "kind": "eeg", "pos": p} for n, p in zip(names, electrodes)]
    place = P.Place(sensors, {n: "eeg" for n in names}, {n: "Central" for n in names}, "")
    if fit:
        place.head_fit = H.fit_head(electrodes, marks)
        place.head_ref = "head-test"
    else:
        place.head_note = "The electrodes alone: 7 placed electrodes are too few to place the average head on them."
    layer = P.Layer("eeg", names, np.linspace(1.0, 9.0, len(names)), "STD", "µV", "EEG")
    return place, layer, names


def test_an_eeg_map_paints_the_measure_on_the_scalp_with_dark_spheres_on_it():
    place, layer, names = _place(fit=True)
    flags = P.Flags({"noisy": [names[3]]}, {"noisy": "Noisy channels"})
    s = P.coils_3d([layer], place, flags)
    dark, head, colored, plain, rims = s["data"][:5]
    assert dark["color"] == ELECTRODE and "intensity" not in dark and dark.get("visible", True)
    assert head["$ref"] == "head-test" and len(decoded(head["intensity"])) == len(place.head_fit.vertices)
    assert "%{intensity" in head["hovertemplate"] and head["showscale"]
    assert colored["visible"] is False and colored["intensity"]["times"] == 42 and not colored["showscale"]
    assert np.allclose(decoded(colored["intensity"]["$each"]), layer.values)
    assert plain["color"] == HEAD_SKIN and plain["visible"] is False
    assert rims["color"] == ELECTRODE and rims["visible"] is False and rims["hoverinfo"] == "skip"
    # the spheres' geometry and hovers held once for both sphere traces, a hover per electrode
    assert dark["x"] == colored["x"] == {"$ref": "sphere_x"} and dark["text"] == colored["text"] == {"$ref": "sphere_text"}
    assert len(decoded(s["shared"]["sphere_x"])) == 42 * len(names)
    text = s["shared"]["sphere_text"]
    assert text["times"] == 42 and len(text["$each"]) == len(names) and text["$each"][0].startswith(f"{names[0]}, ")
    assert not [c for c in s["controls"] if c["title"] in ("Head", "Helmet", "Values on")]
    # the QC mark: the same open circle as MEG's, over a halo, in front of the electrode's sphere toward the camera
    # (L2: lifted outward, it stood beside its electrode at the head's edge), and the page told where to face it
    halo, mark = (t for t in s["data"][5:])
    assert halo["type"] == mark["type"] == "scatter3d" and mark["marker"]["symbol"] == "circle-open"
    assert halo["marker"]["color"] == HALO and halo["marker"]["size"] > mark["marker"]["size"]
    assert set(s["qc"]["traces"]) == {5, 6}
    at = np.array([decoded(mark[a])[0] for a in "xyz"])
    center = np.asarray(place.positions[names[3]], float)
    assert np.linalg.norm(at - center) == pytest.approx(V.LIFT, rel=1e-3) and V.LIFT > H.ELECTRODE_RADIUS
    f = s["frame3d"]
    camera = np.array(f["mid"]) + np.array([s["layout"]["scene"]["camera"]["eye"][a] for a in "xyz"]) * f["unit"]
    assert np.dot(at - center, camera - center) / (V.LIFT * np.linalg.norm(camera - center)) == pytest.approx(1, abs=1e-5)
    assert s["facing"]["lift"] == V.LIFT and [m[0] for m in s["facing"]["marks"]] == [[5, 6]]
    assert np.allclose(decoded(s["facing"]["marks"][0][1]), center, atol=1e-6)
    assert not [t for t in s["data"] if t["type"] == "mesh3d" and t.get("meta") == "qc"], "no ring meshes"


def test_an_eeg_head_s_scene_is_fixed_to_what_it_draws_and_its_camera_holds_it_whole_turned_to_any_side():
    """L1: the scene's ranges hold every vertex drawn (the head, the spheres) and the room around them for the rims
    and the QC marks, its aspect is the data's own, and the camera looks at the middle from the first direction at the
    nearest distance at which the head (its outline: the convex hull, shared) stays whole in a square figure turned to
    any side (the page fits it for the figure's own size: ``LAY.fitDistance``, the same numbers in Node)."""
    place, layer, names = _place(fit=True)
    s = P.coils_3d([layer], place)
    scene, f = s["layout"]["scene"], s["frame3d"]
    points = V.drawn_points(H.sensor_meshes(place.sensors, {n: 0 for n in names}, 1)[0], place)
    lo = np.array([scene[f"{a}axis"]["range"][0] for a in "xyz"])
    hi = np.array([scene[f"{a}axis"]["range"][1] for a in "xyz"])
    assert np.all(points.min(axis=0) - lo >= V.LIFT - 1e-6)
    assert np.all(hi - points.max(axis=0) >= V.LIFT - 1e-6)
    assert scene["aspectmode"] == "manual" and max(scene["aspectratio"].values()) == 1.0
    assert np.allclose([scene["aspectratio"][a] for a in "xyz"], (hi - lo) / (hi - lo).max(), atol=1e-6)
    assert np.allclose(f["mid"], (lo + hi) / 2, atol=1e-6) and f["unit"] == pytest.approx((hi - lo).max(), abs=2e-6)
    outline = decoded(s["shared"][f["outline"]["$ref"]]).reshape(-1, 3)
    inside = (points - np.array(f["mid"])) / f["unit"]
    from scipy.spatial import Delaunay
    assert (Delaunay(outline).find_simplex(inside * 0.999) >= 0).all(), "the outline holds everything drawn"
    eye = np.array([scene["camera"]["eye"][a] for a in "xyz"])
    d = np.linalg.norm(eye)
    assert np.allclose(eye / d, np.array(V.EYE) / np.linalg.norm(V.EYE), atol=1e-5)
    # turned to every side, nothing leaves the square figure and the head reaches the share it may take
    k = V.FILL * np.tan(V.FOV / 2)
    elevation = np.arcsin(eye[2] / d)
    reach = 0.0
    for az in np.radians(np.arange(0, 360, 1.0)):
        toward = np.array([np.cos(elevation) * np.cos(az), np.cos(elevation) * np.sin(az), np.sin(elevation)])
        right = np.array([-np.sin(az), np.cos(az), 0.0])
        up = np.cross(toward, right)
        depth = outline @ toward
        reach = max(reach, np.max(np.abs(outline @ right) / (d - depth)), np.max(np.abs(outline @ up) / (d - depth)))
    assert k * 0.99 < reach <= k * 1.003, (reach, k)
    meg = P.coils_3d([layer], P.Place(place.sensors, place.types, place.areas, "", helmet_ref="helmet"))
    assert "frame3d" not in meg and "facing" not in meg, "a MEG map's scene is left as it was (3.3c2m)"


def test_the_color_goes_on_the_head_the_electrodes_or_both_one_color_bar_each_time():
    """The Style menu's Color (the user's request): Head (the default), Electrodes or Head and electrodes; in each the
    sensors are drawn once, one color bar shows, the rims only with both, and the QC marks are untouched."""
    place, layer, names = _place(fit=True)
    s = P.coils_3d([layer], place, P.Flags({"noisy": [names[3]]}, {"noisy": "Noisy channels"}))
    (color,) = [c for c in s["controls"] if c["title"] == "Color"]
    assert color["group"] == "style" and color["active"] == 0
    assert [b["label"] for b in color["buttons"]] == ["Head", "Electrodes", "Head and electrodes"]
    names_of = {0: "electrodes", 1: "the measure over the scalp", 2: "EEG", 3: "average head (fsaverage)",
                4: "electrode rims"}
    want = {"Head": {"electrodes", "the measure over the scalp"},
            "Electrodes": {"EEG", "average head (fsaverage)"},
            "Head and electrodes": {"the measure over the scalp", "EEG", "electrode rims"}}
    for b in color["buttons"]:
        args, idx = b["args"]
        assert b["method"] == "restyle" and sorted(idx) == [0, 1, 2, 3, 4], "never a QC mark"
        shown = {names_of[i] for i, v in zip(idx, args["visible"]) if v}
        assert shown == want[b["label"]], b["label"]
        assert sum(args["showscale"]) == 1, "one color bar"
        assert all(args["visible"][k] for k, v in enumerate(args["showscale"]) if v), "the bar of a trace shown"
    # the default (Head) is how the traces are built
    built = {t["name"] for t in s["data"][:5] if t.get("visible", True)}
    assert built == want["Head"]
    head, colored = s["data"][1], s["data"][2]
    assert head["colorbar"] == colored["colorbar"] and (head["cmin"], head["cmax"]) == (colored["cmin"], colored["cmax"])
    (cmap,) = [c for c in s["controls"] if c["title"] == "Color map"]
    assert cmap["colormap"] == [1, 2], "the color map on the field and on the colored spheres"
    # the rims: one flat ring per electrode, around its sphere's middle, from inside it to a thin band beyond
    v = decoded(s["shared"]["rim_x"])
    assert len(v) == len(names) * 32 and len(decoded(s["shared"]["rim_i"])) == len(names) * 32
    rim = np.c_[decoded(s["shared"]["rim_x"]), decoded(s["shared"]["rim_y"]), decoded(s["shared"]["rim_z"])][:32]
    r = np.linalg.norm(rim - place.positions[names[0]], axis=1) / H.ELECTRODE_RADIUS
    assert np.allclose(sorted(set(np.round(r, 3))), H.RIM, atol=1e-3)


def test_the_color_choice_is_written_for_a_meg_map_too():
    """The same three choices for a helmet and its coils (the MEG side is built in the step after 3.3c2)."""
    from meg_qc.report.figures.scalp import color_control

    c = color_control("helmet", "coils", {"surface_field": 0, "surface_plain": 1, "sensors_plain": 2,
                                          "sensors_colored": 3, "rims": 4})
    assert [b["label"] for b in c["buttons"]] == ["Helmet", "Coils", "Helmet and coils"]
    assert c["buttons"][2]["args"][0]["visible"] == [True, False, False, True, True]


def test_without_a_head_the_colored_spheres_are_drawn_alone_and_the_figure_says_so():
    place, layer, _names = _place(fit=False)
    s = P.coils_3d([layer], place)
    assert len(s["data"]) == 1 and s["data"][0]["intensity"]["times"] == 42
    assert [c["title"] for c in s["controls"]] == ["Color map"]
    assert s["note_3d"].startswith("The electrodes alone")


def test_every_head_is_lit_softly_from_above_one_look_for_eeg_and_meg():
    """L4: the plain head of the Electrodes choice was lit from one side of the scene (plotly's own light), half of
    it dark brown when turned; every head (an EEG map's field and plain head, a MEG map's head) is lit from above,
    level from side to side, with one shading."""
    place, layer, _names = _place(fit=True)
    eeg = P.coils_3d([layer], place)
    heads = [t for t in eeg["data"] if t.get("$ref") == "head-test"]
    meg = P.coils_3d([layer], P.Place(place.sensors, place.types, place.areas, "", helmet_ref="helmet",
                                      head_ref="head-meg"))
    heads += [t for t in meg["data"] if t.get("$ref") == "head-meg"]
    assert len(heads) == 3
    for t in heads:
        light = t["lightposition"]
        assert light["x"] == 0 and light["z"] > abs(light["y"]) >= 0, "from above, level from side to side"
        assert {k: t[k] for k in H.HEAD_SHADING} == H.HEAD_SHADING
        assert t["lighting"]["ambient"] >= 0.6 and t["lighting"]["diffuse"] <= 0.5, "soft: the far side not dark"


def _volume(v, f) -> float:
    return float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6)


def test_the_average_head_ends_on_a_straight_closed_cut_under_its_neck():
    """L3: fsaverage's head ends under the neck in a few large, uneven triangles (a jagged edge in the 3-D maps); it is
    cut along a plane under the chin, the triangles the plane crosses cut on it, the opening closed flat."""
    a, b = (np.array(x) for x in G.NECK_CUT)
    up = np.cross((1.0, 0.0, 0.0), b - a)
    up = (up if up[2] > 0 else -up) / np.linalg.norm(up)
    rr, tris = G.generic_head()
    side = (rr - a) @ up
    assert side.min() > -1e-9, "nothing below the cut"
    on = np.abs(side) < 1e-9
    cap = [t for t in tris if on[t].sum() >= 2]
    assert on.sum() > 40 and len(cap) > 40, "a cut edge of many points, closed by a cap"
    whole, whole_tris = G._fsaverage_head()
    assert 0.95 * _volume(whole, whole_tris) < _volume(rr, tris) < _volume(whole, whole_tris), "closed, the neck's end off"
    # on a sphere: what is left of it is the volume the plane leaves (a spherical cap off), within the mesh's error
    v, f = (np.asarray(x) for x in H.icosphere(3))
    cv, cf = cut_surface(v, f, (0.0, 0.0, -0.5), (0.0, 0.0, 1.0))
    assert cv[:, 2].min() == pytest.approx(-0.5)
    expected = 1 - np.pi * 0.5 ** 2 * (3 - 0.5) / 3 / (4 / 3 * np.pi)
    assert _volume(cv, cf) / _volume(v, f) == pytest.approx(expected, abs=0.005)
