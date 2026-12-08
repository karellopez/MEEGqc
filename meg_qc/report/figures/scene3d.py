"""A 3-D map's scene and QC marks (M3.3c2, the lead's L1 and L2; every 3-D map since 3.3c2m, #35): the scene fixed to
what it draws, its camera near enough for the head or the helmet to fill its card and to stay whole turned to any side,
and each QC mark in front of its sensor, toward the reader.

* :func:`frame`: the scene's ranges and aspect from what is drawn (the head or the helmet and the sensors), and the
  camera at the nearest distance at which it stays whole however it is turned about its vertical axis (the
  turntable), so it fills its card (:func:`fit_distance`, over the outline of what is drawn; the sensors' own outline
  for a map whose surface is hidden). The page sets that distance again for the figure's own size, after the reader
  tilts it and when the surface is shown or hidden (``frame3d``, assets/layout.js ``fitDistance``), keeping the
  reader's zoom.
* :func:`facing`: each QC mark on the line from its sensor's center (an electrode's sphere, a coil's own tile: a
  MEGIN location's magnetometer and gradiometers each their part of the square) to the camera, so it is drawn on the
  sensor's middle from any side (a mark lifted outward stood beside its sensor at the edge); again by the page each
  time the map is turned (``LAY.facing``).
* :func:`flag_marks`: every 3-D map's QC marks, each over a bright halo.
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


def drawn_points(tiles, place) -> np.ndarray:
    """Every vertex a 3-D map draws (m): its sensors' (``tiles``, :func:`meg_qc.report.head3d.sensor_meshes`: spheres
    and coil tiles), the EEG head's and the MEG helmet's (``place``, :class:`meg_qc.report.figures.maps.Place`)."""
    parts = [sensor_points(tiles)]
    if place.placed_head is not None:
        parts.append(np.asarray(place.placed_head.vertices, float))
    if place.helmet_mesh is not None:
        parts.append(np.asarray(place.helmet_mesh[0], float))
    return np.vstack(parts)


def sensor_points(tiles) -> np.ndarray:
    """Every vertex of a 3-D map's sensors (m): what is drawn with the surface hidden."""
    return np.vstack([np.asarray(t.vertices, float).reshape(-1, 3) for t in tiles if t.vertices])


def frame(points: np.ndarray, sensors: np.ndarray, pad: float = LIFT):
    """A 3-D map's scene fixed to what it draws (``points``, m): its axes' ranges (the points' bounds and ``pad``
    around, which holds the rims and the QC marks: plotly does not draw what lies outside), its aspect (the data's
    own), the camera looking at the middle from :data:`EYE`'s direction at :func:`fit_distance` for a square figure;
    and what the page needs to set the distance for the figure's own size and to face the QC marks (``frame3d``): the
    middle, the data length of one of the camera's units (the longest span: plotly scales each axis to its aspect),
    :data:`FOV`, :data:`FILL`, :data:`TURN_STEP`, the outline of what is drawn (its convex hull in the camera's units
    around the middle) and, for the surface hidden, the ``sensors``' outline around their own middle (``alone``).
    (scene layout, frame3d, the outlines as shared values)"""
    lo, hi = points.min(axis=0) - pad, points.max(axis=0) + pad
    mid, span = (lo + hi) / 2, hi - lo
    unit = float(span.max())
    hull = _outline(points, mid, unit)
    alone_mid = (sensors.min(axis=0) + sensors.max(axis=0)) / 2
    eye = np.array(EYE) / np.linalg.norm(EYE)
    eye = eye * fit_distance(hull, eye, 1.0)
    scene = {"aspectmode": "manual", "aspectratio": {a: round(float(v), 6) for a, v in zip("xyz", span / unit)},
             "dragmode": "turntable", "camera": {"eye": {a: round(float(v), 6) for a, v in zip("xyz", eye)},
                                                 "center": {"x": 0, "y": 0, "z": 0}, "up": {"x": 0, "y": 0, "z": 1}}}
    for i, a in enumerate("xyz"):
        scene[f"{a}axis"] = {"visible": False, "range": [round(float(lo[i]), 6), round(float(hi[i]), 6)]}
    frame3d = {"mid": [round(float(v), 6) for v in mid], "unit": round(unit, 6), "fov": FOV, "fill": FILL,
               "turn_step": TURN_STEP, "outline": {"$ref": "outline_all"},
               "alone": {"outline": {"$ref": "outline_sensors"},
                         "center": [round(float(v), 6) for v in (alone_mid - mid) / unit]}}
    shared = {"outline_all": arr(hull.ravel(), "f4"), "outline_sensors": arr(_outline(sensors, alone_mid, unit).ravel(), "f4")}
    return scene, frame3d, shared


def _outline(points: np.ndarray, middle: np.ndarray, unit: float) -> np.ndarray:
    """The convex hull of ``points`` in the camera's units around ``middle``."""
    from scipy.spatial import ConvexHull

    return np.round((points[ConvexHull(points).vertices] - middle) / unit, 5)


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
        s["facing"]["marks"].append([traces, arr(centers.ravel(), "f4")])


def _marks_at(s: dict, sensors: List[dict], tiles: List[G.Tiles]):
    """Each channel's center (its own tile's or sphere's: a MEGIN location's magnetometer and gradiometers each their
    part of the square) and where its marks go: in front of it toward the reader (:func:`facing` for the figure's
    camera; the page faces them again each time the map is turned: ``facing``), so a mark is drawn on its sensor's
    middle from every side."""
    frame3d = s["frame3d"]
    s["facing"] = {"lift": LIFT, "marks": []}
    eye = [s["layout"]["scene"]["camera"]["eye"][a] for a in "xyz"]
    return sensor_centers(tiles, sensors), lambda names, centers: facing(centers, frame3d, eye)


def _mark_traces(s: dict, p: np.ndarray, flagged: List[str], symbol: str, color: str, label: str) -> List[int]:
    """One flag's marks at ``p`` (a halo, then the ring or square naming its channel in the hover): their traces."""
    common = {"type": "scatter3d", "x": arr(p[:, 0], "f4"), "y": arr(p[:, 1], "f4"), "z": arr(p[:, 2], "f4"),
              "mode": "markers", "showlegend": False, "name": label}
    halo = {"symbol": symbol, "size": 11, "color": HALO, "line": {"width": 6, "color": HALO}}
    mark = {"symbol": symbol, "size": 9, "color": color, "line": {"width": 3, "color": color}}
    return [add_trace(s, dict(common, hoverinfo="skip", marker=halo), qc=True),
            add_trace(s, dict(common, text=[f"{n}: {label}" for n in flagged], hoverinfo="text", marker=mark), qc=True)]


def sensor_centers(tiles: List[G.Tiles], sensors: List[dict]) -> Dict[str, np.ndarray]:
    """Each channel's drawn center: the mean of its tile's or its sphere's vertices."""
    center_of: Dict[str, np.ndarray] = {}
    for t in tiles:
        if not t.vertices:
            continue
        v = np.array(t.vertices)
        owners = np.array(t.owner)
        for o in np.unique(owners):
            center_of[sensors[o]["name"]] = v[owners == o].mean(axis=0)
    return center_of


__all__ = ["EYE", "FILL", "FOV", "LIFT", "TURN_STEP", "drawn_points", "facing", "fit_distance", "flag_marks", "frame", "sensor_centers", "sensor_points"]
