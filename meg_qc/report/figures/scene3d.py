"""A 3-D map's scene and QC marks (M3.3c2, the lead's L1 and L2): an EEG head's scene fixed to what it draws, its
camera near enough for the head to fill its card and to stay whole turned to any side, and each QC mark in front of
its electrode, toward the reader.

* :func:`frame`: the scene's ranges and aspect from the head and the electrodes, and the camera at the nearest
  distance at which the head stays whole however it is turned about its vertical axis (the turntable), so it fills
  its card (:func:`fit_distance`, over the outline of what is drawn). The page sets that distance again for the
  figure's own size and after the reader tilts it (``frame3d``, assets/layout.js ``fitDistance``).
* :func:`facing`: each QC mark on the line from its electrode's center to the camera, so it is drawn on the
  electrode's middle from any side (a mark lifted outward stood beside its electrode at the head's edge); again by
  the page each time the head is turned (``LAY.facing``).
* :func:`flag_marks`: every 3-D map's QC marks (EEG on the average head as above; a MEG coil's on its tile; EEG in a
  helmet just outside its sphere).
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from meg_qc.report import geometry as G
from meg_qc.report import head3d as H
from meg_qc.report.figures.common import HALO, MARKS, add_trace, arr

#: plotly's field of view in 3-D (its camera's, vertical, radians) and the share of the figure's width and height the
#: head may take at most, turned to any side (the rest: a margin).
FOV = math.pi / 4
FILL = 0.92
#: The turntable's turns a fit holds the head whole in (degrees between them).
TURN_STEP = 5
#: The direction the head is seen from at first: in front, to its right, from above.
EYE = (1.35, 1.2, 0.75)
#: A QC mark's distance from its electrode's center toward the reader (m), on the line to the camera (so it is drawn on
#: the electrode's middle): clear of its own sphere and of the scalp rising beside an electrode on a slope (at 1.25
#: radii the scalp hid half a ring seen from above).
LIFT = 2.5 * H.ELECTRODE_RADIUS


def drawn_points(t, place) -> np.ndarray:
    """Every vertex an EEG map draws (m): its spheres' (``t``, :func:`meg_qc.report.head3d.sensor_meshes`) and its
    head's (``place``, :class:`meg_qc.report.figures.maps.Place`)."""
    parts = [np.asarray(t.vertices, float)]
    if place.head_fit is not None:
        parts.append(np.asarray(place.head_fit.vertices, float))
    return np.vstack(parts)


def frame(points: np.ndarray, pad: float = LIFT):
    """An EEG map's scene fixed to what it draws (``points``, m): its axes' ranges (the points' bounds and ``pad``
    around, which holds the rims and the QC marks: plotly does not draw what lies outside), its aspect (the data's own), the camera looking at the middle from
    :data:`EYE`'s direction at :func:`fit_distance` for a square figure; and what the page needs to set the distance
    for the figure's own size and to face the QC marks (``frame3d``): the middle, the data length of one of the
    camera's units (the longest span: plotly scales each axis to its aspect), :data:`FOV`, :data:`FILL` and
    :data:`TURN_STEP`. (scene layout, frame3d, the outline: the points' convex hull in the camera's units, around the
    middle, x y z after each other)"""
    from scipy.spatial import ConvexHull

    lo, hi = points.min(axis=0) - pad, points.max(axis=0) + pad
    mid, span = (lo + hi) / 2, hi - lo
    unit = float(span.max())
    hull = np.round((points[ConvexHull(points).vertices] - mid) / unit, 5)
    eye = np.array(EYE) / np.linalg.norm(EYE)
    eye = eye * fit_distance(hull, eye, 1.0)
    scene = {"aspectmode": "manual", "aspectratio": {a: round(float(v), 6) for a, v in zip("xyz", span / unit)},
             "dragmode": "turntable", "camera": {"eye": {a: round(float(v), 6) for a, v in zip("xyz", eye)},
                                                 "center": {"x": 0, "y": 0, "z": 0}, "up": {"x": 0, "y": 0, "z": 1}}}
    for i, a in enumerate("xyz"):
        scene[f"{a}axis"] = {"visible": False, "range": [round(float(lo[i]), 6), round(float(hi[i]), 6)]}
    frame3d = {"mid": [round(float(v), 6) for v in mid], "unit": round(unit, 6), "fov": FOV, "fill": FILL,
               "turn_step": TURN_STEP}
    return scene, frame3d, hull


def fit_distance(hull: np.ndarray, eye, aspect: float, fov: float = FOV, fill: float = FILL,
                 step: float = TURN_STEP) -> float:
    """The camera's nearest distance (its units) at which every point of ``hull`` (the camera's units, around what it
    looks at) falls within ``fill`` of a figure ``aspect`` (width over height) wide and high (``fov`` vertical), seen
    from ``eye``'s height (its elevation) and turned to every side about the vertical axis (every ``step`` degrees):
    a point ``lateral`` from the view's middle and ``depth`` nearer the camera needs depth + lateral / (fill times the
    tangent of the half view) (perspective, exact); the page's ``LAY.fitDistance``."""
    hull = np.asarray(hull, float).reshape(-1, 3)
    eye = np.asarray(eye, float)
    elevation = math.asin(max(-1.0, min(1.0, eye[2] / np.linalg.norm(eye))))
    ky = fill * math.tan(fov / 2)
    kx = ky * aspect
    need = 0.0
    for az in np.radians(np.arange(0.0, 360.0, step)):
        toward = np.array([math.cos(elevation) * math.cos(az), math.cos(elevation) * math.sin(az), math.sin(elevation)])
        right = np.array([-math.sin(az), math.cos(az), 0.0])
        depth = hull @ toward
        need = max(need, float(np.max(depth + np.abs(hull @ right) / kx)),
                   float(np.max(depth + np.abs(hull @ np.cross(toward, right)) / ky)))
    return need


def facing(centers: np.ndarray, frame3d: dict, eye, lift: float = LIFT) -> np.ndarray:
    """Each QC mark's place: its electrode's center moved ``lift`` toward the camera at ``eye`` (the camera's
    units; its place in the data is the middle and ``eye`` times the unit), so the mark is drawn on its electrode from
    any side; the page's ``LAY.facing``."""
    camera = np.asarray(frame3d["mid"], float) + np.asarray(eye, float) * frame3d["unit"]
    toward = camera - centers
    return centers + toward / np.linalg.norm(toward, axis=1, keepdims=True) * lift



def flag_marks(s: dict, sensors: List[dict], flags, tiles: List[G.Tiles]) -> None:
    """A 3-D map's QC marks (``flags``, :class:`meg_qc.report.figures.maps.Flags`): a ring or square over each flagged
    channel, over a bright halo (:func:`_mark_traces`), where :func:`_marks_at` puts it."""
    center_of, place_marks = _marks_at(s, sensors, tiles)
    for key, symbol, color in MARKS:
        flagged = [n for n in (flags.names.get(key) or []) if n in center_of]
        if not flagged:
            continue
        centers = np.array([center_of[n] for n in flagged])
        traces = _mark_traces(s, place_marks(flagged, centers), flagged, symbol, color, flags.labels.get(key, key))
        if "facing" in s:
            s["facing"]["marks"].append([traces, arr(centers.ravel(), "f4")])


def _marks_at(s: dict, sensors: List[dict], tiles: List[G.Tiles]):
    """Each channel's center and where its marks go (flagged names, their centers -> places): on an EEG electrode on
    the average head, in front of its sphere toward the reader (:func:`facing` for the figure's
    camera; the page faces them again each time the head is turned: ``facing``); on a MEG coil's own tile, its center
    lifted off the coil; on EEG electrodes in a helmet, just outside each sphere, away from the electrodes' center."""
    frame3d = s.get("frame3d")
    if frame3d:
        s["facing"] = {"lift": LIFT, "marks": []}
        eye = [s["layout"]["scene"]["camera"]["eye"][a] for a in "xyz"]
        return ({x["name"]: np.asarray(x["pos"], float) for x in sensors},
                lambda names, centers: facing(centers, frame3d, eye))
    center_of, offset_of = _mark_places(sensors, tiles)
    return center_of, lambda names, centers: centers + np.array([offset_of[n] for n in names])


def _mark_traces(s: dict, p: np.ndarray, flagged: List[str], symbol: str, color: str, label: str) -> List[int]:
    """One flag's marks at ``p`` (a halo, then the ring or square naming its channel in the hover): their traces."""
    common = {"type": "scatter3d", "x": arr(p[:, 0], "f4"), "y": arr(p[:, 1], "f4"), "z": arr(p[:, 2], "f4"),
              "mode": "markers", "showlegend": False, "name": label}
    halo = {"symbol": symbol, "size": 11, "color": HALO, "line": {"width": 6, "color": HALO}}
    mark = {"symbol": symbol, "size": 9, "color": color, "line": {"width": 3, "color": color}}
    return [add_trace(s, dict(common, hoverinfo="skip", marker=halo), qc=True),
            add_trace(s, dict(common, text=[f"{n}: {label}" for n in flagged], hoverinfo="text", marker=mark), qc=True)]


def _mark_places(sensors: List[dict], tiles: List[G.Tiles]):
    """Where each channel's mark goes: its center and the offset it is lifted by (an EEG electrode's mark just
    outside its sphere, away from the electrodes' center; a coil's off its tile, along its normal)."""
    if all(x["kind"] == "eeg" for x in sensors):
        pos = {x["name"]: np.asarray(x["pos"], float) for x in sensors}
        middle = G.sphere_center(np.array(list(pos.values()))) if len(pos) >= 4 else np.mean(list(pos.values()), 0)
        return pos, {n: _unit_normal(p - middle) * 1.6 * H.ELECTRODE_RADIUS for n, p in pos.items()}
    spacing = G.spacing_of(np.array([x["pos"] for x in sensors]))
    return _tile_centers(tiles, sensors), {x["name"]: _unit_normal(x.get("ez")) * spacing * 0.08 for x in sensors}


def _tile_centers(tiles: List[G.Tiles], sensors: List[dict]) -> Dict[str, np.ndarray]:
    """Each channel's tile center (the mean of its tile's vertices)."""
    center_of: Dict[str, np.ndarray] = {}
    for t in tiles:
        if not t.vertices:
            continue
        v = np.array(t.vertices)
        owners = np.array(t.owner)
        for o in np.unique(owners):
            center_of[sensors[o]["name"]] = v[owners == o].mean(axis=0)
    return center_of


def _unit_normal(ez) -> np.ndarray:
    """A coil's normal as a unit vector (zeros when unknown)."""
    ez = np.asarray(ez, dtype=float)
    return ez / np.linalg.norm(ez) if np.all(np.isfinite(ez)) and np.linalg.norm(ez) > 0 else np.zeros(3)


__all__ = ["EYE", "FILL", "FOV", "LIFT", "TURN_STEP", "drawn_points", "facing", "fit_distance", "flag_marks", "frame"]
