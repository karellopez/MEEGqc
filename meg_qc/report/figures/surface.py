"""A measure on a surface and on its sensors in 3-D (M3.3c2m: G1, E2, M1), the parts an EEG map
(:mod:`meg_qc.report.figures.scalp`, the head and its electrodes) and a MEG map (:mod:`meg_qc.report.figures.helmet`,
the helmet and its coils) share: the surface carrying the measure where the sensors are (:func:`field_trace`, the
weights held once on the page and the field spread there), the color bar's own trace (:func:`scale_holder`), and the
Style menu's choices of where the measure goes and whether the surface is shown (:func:`surface_controls`; the page
sets the traces by their roles as :func:`surface_visible` does).
"""
from __future__ import annotations

import hashlib
from typing import Dict, List

import numpy as np

from meg_qc.report import head3d as H
from meg_qc.report.figures.common import arr, color_bar


def field_trace(surface_ref: str, vertices, positions, values, rng, base: str, near, far: str, *, reach: bool = True,
                center=None):
    """A surface carrying the measure (``vertices`` drawn as the shared mesh ``surface_ref``): the values at the
    sensors (``positions``) and the weights the page spreads them with (a shared value, once per surface and sensor
    layout: :func:`meg_qc.report.head3d.field_weights`), the color scale's range, the surface's own color the field
    fades to beyond the sensors (``base``), and the hover's words: ``near`` (what, unit) where the field shows,
    ``far`` beyond; with the head's ``center``, also beyond the sensors' outline (an EEG head). Without ``reach`` (no
    sensor on the surface) the surface is its own color everywhere. (trace, shared values)"""
    w = H.field_weights(vertices, positions, center)
    if not reach:
        w["reach"] = np.zeros_like(w["reach"])
    name = "fieldw_" + hashlib.sha1(np.asarray(vertices, np.float32).tobytes() + np.asarray(positions, np.float32)
                                    .tobytes() + bytes([reach]) + np.asarray(center if center is not None else [],
                                                                             np.float32).tobytes()).hexdigest()[:10]
    shared = {name: {"k": w["k"], "index": arr(w["index"].ravel(), "i2" if len(positions) < 32000 else "i4"),
                     "weight": arr(w["weight"].ravel(), "f4"), "reach": arr(w["reach"], "f4")}}
    what, unit = near
    trace = {"type": "mesh3d", "$ref": surface_ref, "hovertemplate": "%{text}<extra></extra>",
             "name": "the measure over the surface", "showscale": False,
             "field": {"weights": {"$ref": name}, "values": arr(values, "f4"), "cmin": rng[0], "cmax": rng[1],
                       "scale": "topo", "base": base, "near": what, "unit": unit, "far": far}}
    return trace, shared


def scale_holder(at, rng, what: str, unit: str, *, two: bool = False, index: int = 0, label: str = "") -> dict:
    """The map's color bar: a trace of its own (a point-sized triangle inside the surface, never seen), shown in every
    Color choice, its scale the one the Color map choice sets."""
    x, y, z = (float(c) for c in np.asarray(at, float))
    title = f"{label} {what}" if two else what
    return {"type": "mesh3d", "x": [x, x, x], "y": [y, y, y], "z": [z, z, z], "i": [0], "j": [1], "k": [2],
            "intensity": [rng[0], rng[1], rng[0]], "colorscale": "@cs:topo", "cmin": rng[0], "cmax": rng[1],
            "showscale": True, "hoverinfo": "skip", "opacity": 0.0, "name": "color scale",
            "colorbar": color_bar(title, unit, length=0.6, two=two, index=index, below=True)}


#: The three choices of the Color control, by where the measure is drawn: (on the surface, on the sensors).
COLOR_CHOICES = ((True, False), (False, True), (True, True))


def surface_controls(surface: str, sensors: str, colormap: List[int], *, default: int = 0) -> List[dict]:
    """A 3-D map's Style menu choices for the measure's place: its Color (on the ``surface``, the head or a MEG map's
    helmet, the ``sensors`` plain and dark; on the sensors, each by its own value, the surface plain; or on both, the
    sensors rimmed so each stays outlined on a field of its own color: ``default`` the one it opens on), the surface
    Shown or Hidden (the sensors alone, colored), then the Color map of ``colormap`` (the traces carrying the scale).
    The page sets the traces from the two (page.js ``applySurface``, the spec's ``surface`` roles)."""
    labels = (surface.capitalize(), sensors.capitalize(), f"{surface.capitalize()} and {sensors}")
    return [{"title": "Color", "group": "style", "active": default, "surface": "color",
             "buttons": [{"label": lab, "method": "skip"} for lab in labels]},
            {"title": surface.capitalize(), "group": "style", "active": 0, "surface": "shown",
             "buttons": [{"label": "Shown", "method": "skip"}, {"label": "Hidden", "method": "skip"}]},
            {"title": "Color map", "group": "style", "colormap": colormap, "active": 0}]


def surface_visible(roles: Dict[str, int], color: int, shown: bool) -> Dict[int, bool]:
    """Which of a map's role traces are visible for a Color choice (its index in :data:`COLOR_CHOICES`) with the surface
    shown or hidden (hidden: the sensors alone, colored): what page.js ``applySurface`` sets."""
    field, colored = COLOR_CHOICES[color]
    if not shown:
        field, colored = False, True
    visible = {"surface_field": shown and field, "surface_plain": shown and not field, "sensors_plain": not colored,
               "sensors_colored": colored, "rims": shown and field and colored, "surface_fade": shown and field}
    return {roles[k]: v for k, v in visible.items() if k in roles}


__all__ = ["COLOR_CHOICES", "field_trace", "scale_holder", "surface_controls", "surface_visible"]
