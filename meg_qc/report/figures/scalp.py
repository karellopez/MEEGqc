"""EEG on the average head in 3-D (M3.3c2, the user's request of 2026-12-06), as BIDS Manager draws it.

:func:`electrodes` gives an EEG recording's 3-D map (:func:`meg_qc.report.figures.maps.coils_3d` calls it): on MNE's
average head placed on the electrodes (:func:`meg_qc.report.head3d.fit_head`), the measure painted over the scalp
(:func:`meg_qc.report.head3d.scalp_field`) with the electrodes as small dark lit spheres on it, shown first. Its Style
menu's Color (:func:`color_control`, the user's request) puts the measure on the Head (as BIDS Manager), on the
Electrodes (each sphere by its own value, on the plain head) or on both (the field and the spheres, each sphere
rimmed in dark, :func:`meg_qc.report.head3d.sensor_rims`); the color bar, the hovers and the QC marks are the same in
all three. Without a head the colored spheres are drawn alone. The spheres' and rims' geometry is a shared value
(held once on the page for every map of the same electrodes); their colors and hovers are given once per electrode
and spread over each sphere's vertices by the page ({"$each": values, "times": n}, meg_qc/report/assets/core.js). The
QC marks are the maps' own (:func:`meg_qc.report.figures.maps.coils_3d`).
Its scene, camera and QC marks: :mod:`meg_qc.report.figures.scene3d`.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from meg_qc.report import geometry as G
from meg_qc.report import head3d as H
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
    """The traces of an EEG recording's 3-D map (see the module's text), its controls and its shared values: on a
    head (dark spheres, the field, the colored spheres hidden, the plain head hidden), else the colored spheres."""
    names = [sensors[o]["name"] for o in H.sphere_owners(t)]
    values = np.array([float(layer.values[layer.names.index(n)]) for n in names])
    v = np.array(t.vertices)
    each = H.sphere_vertices()
    shared = {f"sphere_{a}": arr(v[:, n], "f4") for n, a in enumerate("xyz")}
    shared.update({f"sphere_{a}": arr(getattr(t, a), "i4") for a in "ijk"})
    shared["sphere_text"] = {"$each": [hover_line(n, "eeg", place.areas.get(n, ""), layer.what, values[k], layer.unit,
                                                  place.system) for k, n in enumerate(names)], "times": each}
    refs = {a: {"$ref": f"sphere_{a}"} for a in SPHERE_KEYS + ("text",)}
    rng = G.value_range(values) or (0.0, 1.0)
    colored = dict(refs, type="mesh3d", intensity={"$each": arr(values, "f4"), "times": each}, intensitymode="vertex",
                   colorscale="@cs:topo", cmin=rng[0], cmax=rng[1], hoverinfo="text", name=layer.label,
                   showscale=True, colorbar=color_bar(layer.what, layer.unit, length=0.6, below=True),
                   **H.SPHERE_SHADING)
    if place.head_fit is None:
        return [colored], [{"title": "Color map", "group": "style", "colormap": [0], "active": 0}], shared
    dark = dict(refs, type="mesh3d", color=ELECTRODE, hoverinfo="text", name="electrodes", showscale=False,
                **H.SPHERE_SHADING)
    colored.update(visible=False, showscale=False)
    shared.update(_rims(sensors, names))
    rims = {"type": "mesh3d", **{a: {"$ref": f"rim_{a}"} for a in SPHERE_KEYS}, "color": ELECTRODE, "visible": False,
            "flatshading": True, "lighting": {"ambient": 1.0, "diffuse": 0.0, "specular": 0.0}, "hoverinfo": "skip",
            "showscale": False, "name": "electrode rims"}
    traces = [dark, _field_head(layer, names, values, rng, place), colored, _plain_head(place), rims]
    idx = {"surface_field": 1, "surface_plain": 3, "sensors_plain": 0, "sensors_colored": 2, "rims": 4}
    return traces, [color_control("head", "electrodes", idx),
                    {"title": "Color map", "group": "style", "colormap": [1, 2], "active": 0}], shared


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


#: The three choices of :func:`color_control`, by where the measure is drawn: (on the surface, on the sensors).
COLOR_CHOICES = ((True, False), (False, True), (True, True))


def color_control(surface: str, sensors: str, idx: dict) -> dict:
    """A 3-D map's Color, in its Style menu: the measure on the ``surface`` (the head; a MEG map's helmet later) with
    the ``sensors`` plain and dark, on the sensors (each by its own value) with the surface plain, or on both, the
    sensors rimmed so each stays outlined on a field of its own color. ``idx`` gives the traces' places
    (surface_field, surface_plain, sensors_plain, sensors_colored, rims). One color bar in every choice: the
    surface's, or the sensors' when the surface is plain (the same scale)."""
    keys = sorted(idx, key=idx.get)
    labels = (surface.capitalize(), sensors.capitalize(), f"{surface.capitalize()} and {sensors}")
    buttons = []
    for label, (field, colored) in zip(labels, COLOR_CHOICES):
        visible = {"surface_field": field, "surface_plain": not field, "sensors_plain": not colored,
                   "sensors_colored": colored, "rims": field and colored}
        scale = {"surface_field": field, "sensors_colored": colored and not field}
        buttons.append({"label": label, "method": "restyle", "args": [
            {"visible": [visible[k] for k in keys], "showscale": [scale.get(k, False) for k in keys]},
            [idx[k] for k in keys]]})
    return {"title": "Color", "group": "style", "active": 0, "buttons": buttons}


def _field_head(layer, names: List[str], values: np.ndarray, rng, place) -> dict:
    """The average head colored by the measure spread over its scalp (:func:`meg_qc.report.head3d.scalp_field`),
    its color bar, and its hover reading the field where the pointer is."""
    pos = place.positions
    field = H.scalp_field(place.head_fit.vertices, [pos[n] for n in names], values)
    unit = f" {layer.unit}" if layer.unit else ""
    return {"type": "mesh3d", "$ref": place.head_ref, "intensity": arr(field, "f4"), "intensitymode": "vertex",
            "colorscale": "@cs:topo", "cmin": rng[0], "cmax": rng[1], "showscale": True,
            "colorbar": color_bar(layer.what, layer.unit, length=0.6, below=True), **H.HEAD_SHADING,
            "name": "the measure over the scalp",
            "hovertemplate": f"Scalp, between the electrodes: {layer.what} %{{intensity:.3~g}}{unit}<extra></extra>"}


def _plain_head(place) -> dict:
    """The average head in its own color, hidden until the electrodes carry the measure."""
    return {"type": "mesh3d", "$ref": place.head_ref, "color": HEAD_SKIN, "visible": False, "hoverinfo": "skip",
            "showscale": False, **H.HEAD_SHADING, "name": "average head (fsaverage)"}


__all__ = ["COLOR_CHOICES", "SPHERE_KEYS", "color_control", "electrodes", "on_scalp"]
