"""EEG in 3-D (M3.3c2, the user's requests of 2026-12-06 and 2026-12-08): the electrodes on the average head, as BIDS
Manager draws them (a MEG recording's coils on its helmet: :mod:`meg_qc.report.figures.helmet`; the parts both share:
:mod:`meg_qc.report.figures.surface`).

:func:`electrodes` gives an EEG recording's 3-D map (:func:`meg_qc.report.figures.maps.coils_3d` calls it): on MNE's
average head placed under the electrodes by anatomy (:func:`meg_qc.report.head_place.place_head`), the measure
painted over the scalp where the electrodes are (``surface.field_trace``), the electrodes small dark lit spheres on it.
Without a head the electrodes are drawn alone, each colored by its value. The MEG map (helmet and coils) is built the
same way by :mod:`meg_qc.report.figures.maps`.

Every such map's Style menu (:func:`meg_qc.report.figures.surface.surface_controls`) holds its Color (the user's request: the measure on the
surface, on the sensors, or on both, the sensors then outlined so each stays visible) and whether the surface is shown
(the montage alone: E2). The page sets the traces' visibility from the two (``surface`` in the spec: the traces'
roles), so hiding the surface leaves the sensors colored, and the Color choice then offers only what applies. One
color bar in every choice: a small trace of its own (``surface.scale_holder``), whose scale the Color map choice also
sets.

The field is computed by the page from each map's values and weights worked out once per surface and sensor layout
(:func:`meg_qc.report.head3d.field_weights`, a shared value), and fades to the surface's own color beyond the
sensors' reach (G1). The spheres' and rims' geometry is a shared value too (held once on the page for every map of
the same electrodes); their colors and hovers are given once per electrode and spread over each sphere's vertices by
the page ({"$each": values, "times": n}, meg_qc/report/assets/core.js). Its scene, camera and QC marks:
:mod:`meg_qc.report.figures.scene3d`.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from meg_qc.report import geometry as G
from meg_qc.report import head3d as H
from meg_qc.report.figures import surface as SF
from meg_qc.report.figures.common import arr, color_bar, hover_line
from meg_qc.report.palette import ELECTRODE, HEAD_SKIN

#: A sphere mesh's geometry keys (the shared values ``sphere_<key>``).
SPHERE_KEYS = ("x", "y", "z", "i", "j", "k")


def on_scalp(layers: Sequence, place) -> bool:
    """True for an EEG recording's map (one EEG layer, no helmet): its electrodes on the average head. ``layers``
    and ``place`` are the maps' (:class:`meg_qc.report.figures.maps.Layer`, :class:`~meg_qc.report.figures.maps.Place`),
    as in every function here."""
    return len(layers) == 1 and layers[0].ch_type == "eeg" and not place.helmet_ref


def electrodes(layer, sensors: List[dict], t, place):
    """The traces of an EEG recording's 3-D map (see the module's text), its controls, its shared values and the
    traces' roles (None without a head): on a head, the dark spheres, the field, the colored spheres (hidden), the
    plain head (hidden), the rims (hidden) and the color bar's trace."""
    names = [sensors[o]["name"] for o in H.sphere_owners(t)]
    values = np.array([float(layer.values[layer.names.index(n)]) for n in names])
    shared = _spheres(layer, names, values, t, place)
    refs = {a: {"$ref": f"sphere_{a}"} for a in SPHERE_KEYS + ("text",)}
    rng = G.value_range(values) or (0.0, 1.0)
    colored = dict(refs, type="mesh3d", intensity={"$each": arr(values, "f4"), "times": H.sphere_vertices()},
                   intensitymode="vertex", colorscale="@cs:topo", cmin=rng[0], cmax=rng[1], hoverinfo="text",
                   name=layer.label, showscale=True, colorbar=color_bar(layer.what, layer.unit, length=0.6, below=True),
                   **H.SPHERE_SHADING)
    if place.placed_head is None:
        return [colored], [{"title": "Color map", "group": "style", "colormap": [0], "active": 0}], shared, None
    dark = dict(refs, type="mesh3d", color=ELECTRODE, hoverinfo="text", name="electrodes", showscale=False,
                **H.SPHERE_SHADING)
    colored.update(visible=False, showscale=False)
    shared.update(_rims(sensors, names))
    field, weights, scalp_on = _field(layer, names, values, [sensors[o]["pos"] for o in H.sphere_owners(t)], place, rng)
    shared.update(weights)
    traces = [dark, dict(field, **H.HEAD_SHADING), colored, _plain_head(place), _rim_trace(),
              SF.scale_holder(place.placed_head.vertices.mean(axis=0), rng, layer.what, layer.unit)]
    roles = {"surface_field": 1, "surface_plain": 3, "sensors_plain": 0, "sensors_colored": 2, "rims": 4}
    return traces, SF.surface_controls("head", "electrodes", [2, 5], default=0 if scalp_on else 1), shared, roles


def _field(layer, names: List[str], values: np.ndarray, positions, place, rng):
    """The field over the scalp from the electrodes on it (one drawn off the head paints nothing there); with none on
    it, the scalp its own color everywhere: (trace, shared weights, whether any electrode is on the scalp)."""
    on = [k for k, n in enumerate(names) if n not in place.placed_head.off_scalp] or list(range(len(names)))
    scalp_on = len(on) < len(names) or not place.placed_head.off_scalp
    field, weights = SF.field_trace(place.head_ref, place.placed_head.vertices, np.array(positions)[on], values[on], rng,
                                    HEAD_SKIN, (f"Scalp, between the electrodes: {layer.what}", layer.unit),
                                    "Scalp, beyond the electrodes", reach=scalp_on, center=place.placed_head.shift)
    return field, weights, scalp_on


def _spheres(layer, names: List[str], values: np.ndarray, t, place) -> dict:
    """The spheres' geometry and hovers as shared values (a hover per electrode, given to each of its vertices)."""
    v = np.array(t.vertices)
    shared = {f"sphere_{a}": arr(v[:, n], "f4") for n, a in enumerate("xyz")}
    shared.update({f"sphere_{a}": arr(getattr(t, a), "i4") for a in "ijk"})
    shared["sphere_text"] = {"$each": [hover_line(n, "eeg", place.areas.get(n, ""), layer.what, values[k], layer.unit,
                                                  place.system) for k, n in enumerate(names)],
                             "times": H.sphere_vertices()}
    return shared


def _rim_trace() -> dict:
    """The electrodes' rims (their geometry: the shared rim values), hidden until both carry the measure."""
    return {"type": "mesh3d", **{a: {"$ref": f"rim_{a}"} for a in SPHERE_KEYS}, "color": ELECTRODE, "visible": False,
            "flatshading": True, "lighting": {"ambient": 1.0, "diffuse": 0.0, "specular": 0.0}, "hoverinfo": "skip",
            "showscale": False, "name": "electrode rims"}


def _rims(sensors: List[dict], names: List[str]) -> dict:
    """The electrodes' rims (in the spheres' order) as shared values, each facing away from the electrodes'
    center."""
    pos = {x["name"]: np.asarray(x["pos"], float) for x in sensors}
    centers = np.array([pos[n] for n in names])
    middle = G.sphere_center(centers) if len(centers) >= 4 else centers.mean(axis=0)
    v, tris = H.sensor_rims(centers, centers - middle)
    out = {f"rim_{a}": arr(v[:, n], "f4") for n, a in enumerate("xyz")}
    out.update({f"rim_{a}": arr(tris[:, n], "i4") for n, a in enumerate("ijk")})
    return out


def _plain_head(place) -> dict:
    """The average head in its own color, hidden until the electrodes carry the measure."""
    return {"type": "mesh3d", "$ref": place.head_ref, "color": HEAD_SKIN, "visible": False, "hoverinfo": "skip",
            "showscale": False, **H.HEAD_SHADING, "name": "average head (fsaverage)"}


__all__ = ["SPHERE_KEYS", "electrodes", "on_scalp"]
