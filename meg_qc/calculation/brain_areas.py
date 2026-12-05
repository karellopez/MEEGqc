"""The brain area of each EEG electrode from where it is, for a cap whose
names say nothing of it: a cap numbered by banks (BioSemi's A1..D32, EGI's
E1..E129; :func:`meg_qc.calculation.positions.bank_named`). Such a cap shares
a few names with the 10-20 system by accident (its A1 is not the left
mastoid, its C bank is not the central row), so its areas are never taken
from its names.

BIDS Manager's reading (``bidsmgr/viz/compute/topomap.py``, the regions of
its sensor maps by position, and ``bidsmgr/viz/data/sensors.py``, the
projection), ported:

1. The electrodes' positions in MNE's head frame (+x through the right ear,
   +y through the nose, +z up), as
   :func:`meg_qc.calculation.positions.place_eeg` places them.
2. Projected as MNE's topographic maps are: azimuthal equidistant about the
   center of the sphere fitted to the electrodes, the top of that sphere at
   the origin and its equator at radius 1, so +y is the front and +x the
   right; a cap that reaches below the equator is scaled as a whole until
   its outermost electrode sits at radius 0.95.
3. An area from the projected ``(x, y)``: the side is the midline within
   0.12 of it, else left (x below 0) or right; the area is frontal in front
   of y = 0.35, occipital behind y = -0.5, else temporal beyond 0.6 to
   either side, else central in front of y = -0.05, else parietal.

The areas are named as the calculation names every EEG electrode's
(``Left Frontal``, ``Frontal`` on the midline, ``Central`` on either
side), so the reports color them alike. Qt-free and without MNE.
"""
from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np

from meg_qc.calculation.positions import sphere_center

#: The projected radius a cap is scaled down to when it reaches beyond the
#: head's circle (radius 1).
EDGE = 0.95
#: Within this of the midline (projected units) an electrode is on it.
MIDLINE = 0.12
#: The boundaries of the areas along the front-back axis and to the sides.
FRONTAL_FROM, OCCIPITAL_FROM, TEMPORAL_FROM, CENTRAL_FROM = 0.35, -0.5, 0.6, -0.05


def project(points) -> np.ndarray:
    """``points`` (n, 3) in the head frame, projected azimuthal equidistant
    about their sphere's center: (n, 2), the top of the sphere at the origin,
    its equator at radius 1, scaled into :data:`EDGE` when beyond it."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    v = p - sphere_center(p)
    r = np.linalg.norm(v, axis=1)
    r[r == 0] = 1.0
    polar = np.arccos(np.clip(v[:, 2] / r, -1.0, 1.0))
    azimuth = np.arctan2(v[:, 1], v[:, 0])
    xy = np.c_[np.cos(azimuth), np.sin(azimuth)] * (polar / (np.pi / 2))[:, None]
    radius = float(np.max(np.linalg.norm(xy, axis=1))) if len(xy) else 0.0
    return xy * (EDGE / radius) if radius > EDGE else xy


def side_and_lobe(x: float, y: float) -> Tuple[str, str]:
    """The side (left, right, midline) and lobe of a projected position."""
    side = "midline" if abs(x) < MIDLINE else ("left" if x < 0 else "right")
    if y > FRONTAL_FROM:
        lobe = "frontal"
    elif y < OCCIPITAL_FROM:
        lobe = "occipital"
    elif abs(x) > TEMPORAL_FROM:
        lobe = "temporal"
    elif y > CENTRAL_FROM:
        lobe = "central"
    else:
        lobe = "parietal"
    return side, lobe


def area_name(side: str, lobe: str) -> str:
    """The area as the calculation names an EEG electrode's: ``Central`` on
    either side, ``Frontal`` on the midline, ``Left Frontal`` beside it."""
    if lobe == "central":
        return "Central"
    if side == "midline":
        return lobe.capitalize()
    return f"{side.capitalize()} {lobe.capitalize()}"


def areas_by_position(positions: Mapping[str, np.ndarray]) -> Dict[str, str]:
    """Each electrode's area (:func:`area_name`) from its position in the
    head frame, ``{name: area}``; an empty mapping gives none."""
    names = list(positions)
    if not names:
        return {}
    xy = project([positions[n] for n in names])
    return {n: area_name(*side_and_lobe(float(x), float(y))) for n, (x, y) in zip(names, xy)}


__all__ = ["EDGE", "MIDLINE", "area_name", "areas_by_position", "project", "side_and_lobe"]
