"""A MEG recording's map in 3-D (M3.3; the field on the helmet since 3.3c2m, M1): each coil a tile lying flat in its own
plane on MNE's helmet for the system, the average head (fsaverage's) inside it.

One channel type (:func:`coils_in_helmet`): as BIDS Manager draws it, the measure painted as a smooth field over the
helmet where the coils are (the coils' values spread over it, fading to the helmet's own color beyond them: G1) and
each coil colored by its own value, outlined so it stays visible on the field. The Style menu's Color chooses where
the color goes: the Helmet (the coils plain and dark), the Coils (the helmet plain glass) or both (BIDS Manager's,
the default); the Helmet shown or hidden; the Head shown or hidden (:func:`meg_qc.report.figures.surface.surface_controls`,
the page sets the traces). A planar gradiometer pair gives the field one value per location (the root mean square of
the pair, as the 2-D map). MAG and GRAD together: one field cannot mix two units, so each coil carries its own value,
each type with its color bar, on the glass helmet.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from meg_qc.report import geometry as G
from meg_qc.report import head3d as H
from meg_qc.report.figures import surface as SF
from meg_qc.report.figures.common import arr, color_bar, decoded, hover_line
from meg_qc.report.palette import ELECTRODE, HEAD_SKIN

#: MEG coils are flat tiles, their color as it is (EEG electrodes lit spheres: head3d.SPHERE_SHADING).
TILE_LIGHT = {"ambient": 0.95, "diffuse": 0.12, "specular": 0.0}
#: The helmet carrying the field: opaque where the field is (BIDS Manager's is 0.85, drawn in its own sorted passes;
#: plotly draws a see-through mesh's front and back faces in no order, which tore the field into shards), so the coils
#: read on it; beyond the coils it fades to glass (each vertex's color carries the alpha), and the plain helmet is
#: glass: the theme's ink at :data:`GLASS_OPACITY` (BIDS Manager's glass: its plot ink at 0.22 light, 0.28 dark), so
#: the head inside shows through it in every theme (a text color at full opacity hid a CTF helmet's face: V2).
FIELD_OPACITY = 1.0
GLASS_OPACITY = 0.24
GLASS = f"@u:fg/{GLASS_OPACITY}"


def coils_in_helmet(layers: Sequence, sensors: List[dict], tiles, place):
    """A MEG recording's 3-D map (see the module's text): (traces, controls, shared values, the traces' roles for
    the page; None with two types)."""
    if len(layers) == 1 and place.helmet_mesh is not None and tiles[0].vertices:
        return _with_field(layers[0], sensors, tiles[0], place)
    data, shared = _coil_meshes(layers, sensors, tiles, place)
    mesh_idx = list(range(len(data)))
    helmet_idx, head_idx = _helmet_and_head(data, place)
    controls = [{"title": "Color map", "group": "style", "colormap": mesh_idx, "active": 0}]
    return data, controls + _shown_or_hidden("Head", head_idx) + _shown_or_hidden("Helmet", helmet_idx), shared, None


def _with_field(layer, sensors: List[dict], t, place):
    """One type's coils and the field over the helmet (see the module's text)."""
    value_of = {n: float(layer.values[layer.names.index(n)]) for n in layer.names}
    rng = G.value_range(list(value_of.values())) or (0.0, 1.0)
    colored, geometry = _coil_mesh(layer, 0, t, sensors, value_of, place, False)
    colored["showscale"] = False
    plain = {k: v for k, v in colored.items() if k not in ("intensity", "intensitymode", "colorscale", "cmin", "cmax",
                                                           "colorbar")}
    plain.update(color=ELECTRODE, name="coils", visible=False)
    at, values = _locations(layer, sensors, value_of)
    vertices = place.helmet_mesh[0]
    field, shared = SF.field_trace(place.helmet_ref, vertices, at, values, rng, GLASS,
                                  (f"Helmet, between the coils: {layer.what}", layer.unit), "Helmet, beyond the coils")
    field.update(opacity=FIELD_OPACITY, lighting={"ambient": 0.8, "diffuse": 0.3, "specular": 0.05})
    field, fade = _whole_and_fading(field, place.helmet_mesh[1], decoded(next(iter(shared.values()))["reach"]))
    glass = {"type": "mesh3d", "$ref": place.helmet_ref, "color": "@u:fg", "opacity": GLASS_OPACITY,
             "hoverinfo": "skip", "name": "helmet", "showscale": False, "visible": False,
             "lighting": {"ambient": 0.7, "diffuse": 0.4, "specular": 0.1}}
    rims, outline = _rim_mesh(t, sensors)
    rims["name"] = "coil outlines"
    shared.update(geometry)
    shared.update(outline)
    data = [plain, field, colored, glass, rims, SF.scale_holder(vertices.mean(axis=0), rng, layer.what, layer.unit),
            fade]
    roles = {"surface_field": 1, "surface_plain": 3, "sensors_plain": 0, "sensors_colored": 2, "rims": 4,
             "surface_fade": 6}
    head_idx = None
    if place.head_ref:
        data.append(_head(place))
        head_idx = len(data) - 1
    return data, SF.surface_controls("helmet", "coils", [2, 5], default=2) + _shown_or_hidden("Head", head_idx), shared, roles


def _whole_and_fading(field: dict, triangles, reach) -> tuple:
    """The field over the helmet as two traces of its one mesh (the shared vertices, each its own triangles): those
    wholly under the field (every vertex at full reach) opaque, so the scene draws them with their depth, and those
    fading into the glass, see-through (each vertex's color carries its alpha). One trace holding both would be drawn
    whole in plotly's see-through pass, its front and back faces in no order: the far side's field in shards over the
    near side."""
    tris = np.asarray(triangles)
    whole = (np.asarray(reach) >= 1.0 - 1e-6)[tris].all(axis=1)

    def part(keep, base):
        idx = tris[keep]
        return dict(field, i=arr(idx[:, 0], "i4"), j=arr(idx[:, 1], "i4"), k=arr(idx[:, 2], "i4"),
                    field=dict(field["field"], base=base))
    return part(whole, "@u:fg"), dict(part(~whole, GLASS), name="the measure fading into the helmet's glass")


def _locations(layer, sensors: List[dict], value_of: Dict[str, float]):
    """The layer's sensor locations (m) and each one's value: a planar gradiometer pair's root mean square (as the 2-D
    map)."""
    by_loc: Dict[tuple, List[str]] = {}
    pos = {}
    for s in sensors:
        if s["name"] in value_of:
            key = tuple(np.round(np.asarray(s["pos"], float), 4))
            by_loc.setdefault(key, []).append(s["name"])
            pos[key] = np.asarray(s["pos"], float)
    keys = list(by_loc)
    values = [G.combine_rms([value_of[n] for n in by_loc[k]]) for k in keys]
    return np.array([pos[k] for k in keys]), np.array(values)


def _rim_mesh(t, sensors: List[dict]) -> dict:
    """Each coil outlined: a dark copy of its tile, an eighth larger, a little behind it (toward the helmet), so a
    coil colored by its value keeps its edge on a field of its own color: (trace, its vertices as shared values; its
    triangles the tiles' own)."""
    v = np.array(t.vertices, float)
    owners = np.array(t.owner)
    middle = np.mean([s["pos"] for s in sensors], axis=0)
    out = v.copy()
    for o in np.unique(owners):
        k = np.flatnonzero(owners == o)
        c = v[k].mean(axis=0)
        n = np.cross(v[k[1]] - v[k[0]], v[k[2]] - v[k[0]])
        n = n / (np.linalg.norm(n) or 1.0)
        if np.dot(n, c - middle) < 0:
            n = -n
        out[k] = c + (v[k] - c) * 1.12 - n * 0.0005
    shared = {f"outline0_{a}": arr(out[:, n], "f4") for n, a in enumerate("xyz")}
    trace = {"type": "mesh3d", **{a: {"$ref": f"outline0_{a}"} for a in "xyz"},
             **{a: {"$ref": f"coil0_{a}"} for a in "ijk"}, "color": ELECTRODE, "flatshading": True,
             "lighting": {"ambient": 1.0, "diffuse": 0.0, "specular": 0.0}, "hoverinfo": "skip", "showscale": False}
    return trace, shared


def _coil_meshes(layers: Sequence, sensors: List[dict], tiles, place):
    """A mesh of tiles per layer, each colored by its channel's value, with its color bar (two side by side): (traces,
    the tiles' geometry as shared values)."""
    value_of = {n: float(layer.values[layer.names.index(n)]) for layer in layers for n in layer.names}
    two = len(layers) > 1
    data, shared = [], {}
    for li, (layer, t) in enumerate(zip(layers, tiles)):
        if t.vertices:
            trace, geometry = _coil_mesh(layer, li, t, sensors, value_of, place, two)
            data.append(trace)
            shared.update(geometry)
    return data, shared


def _coil_mesh(layer, li: int, t, sensors: List[dict], value_of: Dict[str, float], place, two: bool):
    """One layer's tiles, each colored by its channel's value, with its color bar (the second beside the first):
    (trace, the tiles' geometry as shared values, held once on the page for every map of the same coils)."""
    v = np.array(t.vertices)
    owners = [sensors[o]["name"] for o in t.owner]
    rng = G.value_range([value_of[n] for n in layer.names]) or (0.0, 1.0)
    text = _hovers(layer, set(owners), value_of, place)
    geometry = {f"coil{li}_{a}": arr(v[:, n], "f4") for n, a in enumerate("xyz")}
    geometry.update({f"coil{li}_{a}": arr(getattr(t, a), "i4") for a in "ijk"})
    title = f"{layer.label} {layer.what}" if two else layer.what
    return {"type": "mesh3d", **{a: {"$ref": f"coil{li}_{a}"} for a in "xyzijk"},
            "intensity": arr([value_of[n] for n in owners], "f4"), "intensitymode": "vertex", "colorscale": "@cs:topo",
            "cmin": rng[0], "cmax": rng[1], **_shading(layer.ch_type), "text": [text[n] for n in owners],
            "hoverinfo": "text", "name": layer.label, "showscale": True,
            "colorbar": color_bar(title, layer.unit, length=0.6, two=two, index=li, below=True)}, geometry


def _hovers(layer, names, value_of: Dict[str, float], place) -> Dict[str, str]:
    """Each coil's hover: its channel's name, what it is, its brain area and its value."""
    return {n: hover_line(n, layer.ch_type, place.areas.get(n, ""), layer.what, value_of[n], layer.unit, place.system)
            for n in names}


def _shading(ch_type: str) -> dict:
    """A layer's shading: smooth and lit for EEG spheres, flat for MEG tiles."""
    if ch_type == "eeg":
        return dict(H.SPHERE_SHADING)
    return {"flatshading": True, "lighting": TILE_LIGHT}


def _head(place) -> dict:
    # opaque: a see-through surface draws its own back faces through itself, a weave over the head
    return {"type": "mesh3d", "$ref": place.head_ref, "color": HEAD_SKIN, "opacity": 1.0, "hoverinfo": "skip",
            "showscale": False, "name": "average head (fsaverage)", **H.HEAD_SHADING}


def _helmet_and_head(data: List[dict], place):
    """The helmet (see-through) and the head (opaque) added to ``data`` when the place has them; their places in
    it (None for one not drawn)."""
    helmet_idx = head_idx = None
    if place.helmet_ref:
        data.append({"type": "mesh3d", "$ref": place.helmet_ref, "color": "@u:fg", "opacity": GLASS_OPACITY,
                     "hoverinfo": "skip", "name": "helmet", "showscale": False,
                     "lighting": {"ambient": 0.7, "diffuse": 0.4, "specular": 0.1}})
        helmet_idx = len(data) - 1
    if place.head_ref:
        data.append(_head(place))
        head_idx = len(data) - 1
    return helmet_idx, head_idx


def _shown_or_hidden(title: str, idx: Optional[int]) -> List[dict]:
    """The buttons that show or hide one surface ([] when it is not drawn)."""
    if idx is None:
        return []
    return [{"title": title, "group": "style", "active": 0, "buttons": [
        {"label": "Shown", "method": "restyle", "args": [{"visible": True}, [idx]]},
        {"label": "Hidden", "method": "restyle", "args": [{"visible": False}, [idx]]}]}]


__all__ = ["FIELD_OPACITY", "GLASS_OPACITY", "TILE_LIGHT", "coils_in_helmet"]
