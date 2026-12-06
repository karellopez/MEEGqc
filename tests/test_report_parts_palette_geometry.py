"""The pieces of the report package (M3.3) that hold no page: the one definition of the reports' parts and the
selectors that choose them (meg_qc.report.parts), the colors (meg_qc.report.palette: contrast, the GQI's bands,
the brain areas apart, the midline areas of EEG and CTF distinct) and the geometry of the maps
(meg_qc.report.geometry: the projection, the interpolation through every sensor, the boxes, the zones, the
helmet and the generic head and their placement)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from meg_qc.report import geometry as G
from meg_qc.report import palette as C
from meg_qc.report import parts as P


# --------------------------------------------------------------------------- #
# Parts
# --------------------------------------------------------------------------- #
def test_every_part_has_its_entry_its_level_and_a_sentence():
    assert len({p.id for p in P.PARTS}) == len(P.PARTS)
    for part in P.PARTS:
        assert part.level in P.LEVELS and part.id.count(".") >= 1, part.id
        assert part.label and part.description.endswith("."), part.id
        assert part.entry in {e.id for e in P.entries(part.level)}, part.id
        assert part.role in ("measure", "flag", "gqi", "context"), part.id
    for level in P.LEVELS:
        names = [e.name for e in P.entries(level)]
        assert names[:3] == ["about", "overview", "findings"] and names[-1] == "gqi", level
        families = [n for n in names if n in P.FAMILY_KEYS]
        assert families == [k for k in P.FAMILY_KEYS if k in families], "the families in their order"
        if level == "subject":
            assert families == list(P.FAMILY_KEYS), "the subject report holds every family"
        assert P.selected(level) and all(P.BY_ID[i].level == level for i in P.selected(level))


@pytest.mark.parametrize("selector, ids", [
    ("subject.std.map", {"subject.std.map"}),
    ("subject.std", {p.id for p in P.PARTS if p.id.startswith("subject.std.")}),
    ("std", {p.id for p in P.PARTS if p.id.split(".")[1] == "std"}),
    ("std.map", {p.id for p in P.PARTS if p.id.endswith(".std.map")}),
    ("channel_epoch_map", {p.id for p in P.PARTS if p.id.endswith(".channel_epoch_map")}),
])
def test_a_selector_names_a_part_by_its_id_or_the_start_of_one_or_its_name(selector, ids):
    assert {p.id for p in P.matching(selector)} == ids and ids


def test_the_selection_builds_the_given_parts_without_the_skipped_with_the_added_and_the_required():
    required = {p.id for p in P.PARTS if p.level == "subject" and p.required}
    assert required == {"subject.about.information"}
    assert P.selected("subject", P.Selection(("psd",))) == {p.id for p in P.matching("psd", "subject")} | required
    skipped = P.selected("subject", P.Selection((), ("psd", "subject.about.information")))
    assert not [i for i in skipped if ".psd." in i] and required <= skipped, "the required part stays"
    optional = [p for p in P.PARTS if not p.default]
    assert optional and not {p.id for p in optional} & P.selected(optional[0].level)
    assert optional[0].id in P.selected(optional[0].level, P.Selection((), (), (optional[0].id,)))
    assert not P.holds_something("subject", P.Selection(("dataset.std",)))
    assert P.families("dataset", P.Selection(("psd", "std"))) == {"psd", "std"}


def test_a_selector_naming_no_part_is_refused_with_the_closest_ids():
    with pytest.raises(P.UnknownSelector) as refused:
        P.check(["psd", "subject.std.maps"])
    assert "subject.std.map" in str(refused.value)
    assert P.check([" psd ", "std", " "]) == ("psd", "std"), "a blank selector is no selector"


def test_the_list_of_parts_names_every_part_and_marks_qc_and_the_optional_ones():
    text = P.list_text()
    assert all(p.id in text for p in P.PARTS)
    assert text.count("[QC]") == sum(1 for p in P.PARTS if p.qc)
    assert [d["id"] for d in P.described()] == [p.id for p in P.PARTS]


def test_the_explanations_a_part_names_exist_and_every_subject_explanation_belongs_to_a_part():
    from meg_qc.plotting.explanations import EXPLANATIONS
    named = {e for p in P.PARTS for e in p.explanations}
    assert named <= set(EXPLANATIONS)
    assert {e.id for e in EXPLANATIONS.values() if "subject" in e.levels} <= named


# --------------------------------------------------------------------------- #
# Colors
# --------------------------------------------------------------------------- #
def test_text_and_data_colors_hold_their_contrast_in_every_mode():
    checks = C.checks()
    low_text = [row for row in checks["text"] if row[-1] < 4.5]
    low_data = [row for row in checks["data"] if row[-1] < 3.0]
    assert not low_text and not low_data, (low_text[:5], low_data[:5])
    assert all(step >= 0.08 for step in checks["gqi_steps"])
    assert all(row[-1] >= 0.1 for row in checks["apart"]), checks["apart"]


@pytest.mark.parametrize("value, word", [(None, "n/a"), (float("nan"), "n/a"), (0.0, "poor"), (49.99, "poor"),
                                          (50.0, "fair"), (70.0, "good"), (84.9, "good"), (85.0, "very good"),
                                          (100.0, "very good")])
def test_a_gqi_value_has_its_band_and_readable_text(value, word):
    got, color = C.gqi_band(value)
    assert got == word
    assert C.contrast(color, C.gqi_text_color(color)) >= 4.5 or word == "n/a"


def test_the_brain_areas_are_apart_and_the_midline_areas_have_their_own_colors():
    for name in C.PALETTES:
        areas = [a for a in C.AREAS if a in C.PALETTES[name]["area"] and a not in ("Extra", "EEG/EOG/ECG")]
        colors = [C.area_color(a, name) for a in areas]
        assert len(set(colors)) == len(colors), name
        midline = [C.area_color(a, name) for a in ("Frontal", "Central", "Parietal", "Occipital")]
        assert len(set(midline)) == 4 and C.area_color("Temporal", name) not in midline, name
        assert C.area_color("Somewhere else", name) == C.area_color("Extra", name)
    assert C.area_order(["Zeta", "Right Frontal", "Left Frontal", "Alpha"])[-2:] == ["Alpha", "Zeta"]


def test_the_page_receives_every_palette_in_both_modes_and_every_color_scale():
    page = C.page_json()
    assert set(page["palettes"]) == set(C.PALETTES) and page["default"] == C.DEFAULT_PALETTE
    for pal in page["palettes"].values():
        assert set(pal["light"]) == set(pal["dark"]) and pal["scales"]["topo"] in page["colormaps"]
    assert set(page["colormaps"]) == set(C.COLORMAP_NAMES)
    for scale in page["colormaps"].values():
        assert scale[0][0] == 0 and scale[-1][0] == 1


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def _cap(n=30, seed=4):
    rng = np.random.default_rng(seed)
    az = rng.uniform(0, 2 * np.pi, n)
    el = rng.uniform(0.15, 1.2, n)
    return np.column_stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]) * 0.09 + [0, 0, 0.04]


def test_the_projection_puts_every_sensor_in_the_head_with_the_top_at_its_center():
    pos = _cap()
    xy = G.fit_in_head(G.project(pos))
    assert np.all(G.inside_head(xy))
    top = int(np.argmax(pos[:, 2]))
    assert np.hypot(*xy[top]) == pytest.approx(np.min(np.hypot(xy[:, 0], xy[:, 1])), abs=0.05)


def test_the_interpolated_field_passes_through_every_sensor_s_value():
    xy = G.fit_in_head(G.project(_cap(40)))
    values = np.sin(3 * xy[:, 0]) + xy[:, 1] ** 2
    grid = G.TopoGrid(xy, size=161)
    image = grid.image(values)
    assert image.shape == (161, 161)
    assert np.isnan(image[0, 0]) and np.isfinite(image[80, 80]), "NaN outside the head, a value inside"
    from scipy.interpolate import CloughTocher2DInterpolator
    exact = CloughTocher2DInterpolator(grid.triangulation, grid.node_values(values))(xy)
    assert np.allclose(exact, values), "the field through the sensors' own values"
    lo, hi = G.value_range(values)
    assert lo < hi and G.value_range([2.0, 2.0]) == (2.0, 2.002)


def test_a_missing_value_is_filled_from_its_neighbors_and_rms_combines_a_pair():
    xy = G.fit_in_head(G.project(_cap(20)))
    grid = G.TopoGrid(xy)
    values = np.ones(20)
    values[5] = np.nan
    nodes = grid.node_values(values)
    assert np.allclose(nodes, 1.0)
    assert G.TopoGrid(xy).node_values([np.nan] * 20) is None
    assert G.combine_rms([3.0, 4.0]) == pytest.approx(np.sqrt(12.5))


def test_boxes_never_overlap_and_hold_one_cell_per_channel():
    xy = G.fit_in_head(G.project(_cap(22)))
    groups = [[f"S{i}"] for i in range(20)] + [["S20", "S21"], ["S22", "S23", "S24"]]
    boxes = G.box_layout(groups, xy)
    assert [len(b.cells) for b in boxes] == [len(g) for g in groups]
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            d = np.abs(np.subtract(boxes[a].center, boxes[b].center))
            assert d.max() >= (boxes[a].side + boxes[b].side) / 2 - 1e-6, (a, b)


def test_the_zones_of_the_areas_cover_the_head_once():
    xy = G.fit_in_head(G.project(_cap(40)))
    keys = ["Left" if x < 0 else "Right" for x in xy[:, 0]]
    zones = G.region_zones(xy, keys, G.circle(1.0, 64))
    assert set(zones) == {"Left", "Right"}

    def area(poly):
        x, y = poly[:, 0], poly[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    total = sum(area(np.asarray(p).reshape(-1, 2)) for polys in zones.values() for p in polys)
    assert total == pytest.approx(area(G.circle(1.0, 64)), rel=1e-6)


def _landmarks(scale):
    rows = [("landmark", "NAS", 0.0, 0.1140 * scale, 0.0), ("landmark", "LPA", -0.0825 * scale, 0.0, 0.0),
            ("landmark", "RPA", 0.0825 * scale, 0.0, 0.0)]
    return pd.DataFrame(rows, columns=["kind", "name", "x", "y", "z"])


@pytest.mark.parametrize("scale, expected", [(1.0, 1.0), (0.9, 0.9), (0.5, 0.7), (2.0, 1.2)])
def test_the_generic_head_is_scaled_to_the_recording_s_landmarks(scale, expected):
    assert G.head_scale(_landmarks(scale)) == pytest.approx(expected * G.HEAD_MARGIN, rel=1e-6)
    assert G.head_scale(None) == pytest.approx(0.92 * G.HEAD_MARGIN)


def test_the_helmets_and_the_head_come_from_mne_s_data():
    for system in ("TRIUX", "CTF", "KIT"):
        vertices, faces, label = G.helmet(system)
        assert vertices.shape[1] == 3 and faces.shape[1] == 3 and label
        assert faces.max() < len(vertices)
    vertices, faces = G.generic_head()
    assert vertices.shape[1] == 3 and 0.07 < np.ptp(vertices[:, 0]) / 2 < 0.1, "fsaverage's head, in meters"


def test_the_device_to_head_transform_is_read_from_the_digitization():
    dig = pd.DataFrame([{"kind": "device", "name": "device_to_head", "x": 0.0, "y": 0.01, "z": -0.04,
                         "ex_x": 1.0, "ex_y": 0.0, "ex_z": 0.0, "ey_x": 0.0, "ey_y": 1.0, "ey_z": 0.0,
                         "ez_x": 0.0, "ez_y": 0.0, "ez_z": 1.0}])
    trans = G.device_to_head(dig)
    assert np.allclose(G.apply(trans, [[0.0, 0.0, 0.1]]), [[0.0, 0.01, 0.06]])
    assert G.device_to_head(dig.iloc[0:0]) is None
