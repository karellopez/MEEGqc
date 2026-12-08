"""Where sensors are drawn: the reports' 2-D and 3-D sensor geometry (M3.3).

Ported from BIDS Manager's sensor maps (read, never imported: ``bidsmgr/viz/
data/sensors.py``, ``bidsmgr/viz/compute/topomap.py``, ``bidsmgr/viz/meeg3d.py``,
rounds 2 to 6), the bar the reports' maps are held to:

* **2-D positions** (:func:`layout_2d`): MNE's Vectorview layout for a MEGIN
  (Neuromag, TRIUX) recording, its gradiometers at their location's
  magnetometer, fitted into the head circle; any other system's sensors (CTF,
  EEG) projected as MNE's topographic maps project them (azimuthal equidistant
  about the center of their sphere, the vertex at the middle, radius 1 at the
  equator), pulled in so every sensor is on the head.
* **The interpolated field** (:class:`TopoGrid`): Clough-Tocher interpolation
  (what MNE's maps use) on a Delaunay triangulation of the sensors and a ring of
  points on the head circle, so the map fills the head; :func:`contours` its
  lines.
* **Boxes by brain area** (:func:`box_layout`, :func:`region_zones`): one box per
  sensor location (a MEGIN location's two gradiometers above its magnetometer),
  moved apart until none overlaps, and the map divided into the brain areas'
  zones (each location's Voronoi cell, clipped to the boxes' rounded hull, an
  area's cells joined into one outlined polygon).
* **3-D** (:func:`helmet`, :func:`generic_head`, :func:`coil_tiles`): MNE's
  helmet for the system, fsaverage's head (MNE's average head, not the
  participant's) in the head frame, and each MEG coil as a tile lying flat in its
  own plane (a square per MEGIN magnetometer, its location's two gradiometers
  splitting it; a disc per round coil: CTF, KIT and 4D axial gradiometers). EEG
  electrodes are spheres on the average head: :mod:`meg_qc.report.head3d`.

Positions come from the calculation's Digitization table (MNE's head frame, in
meters) and its stored RawInfo; nothing is read from a recording.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------------- 2-D positions

#: The outermost projected sensor sits at most here (head circle 1).
PROJECTION_EDGE = 0.95
#: The outermost sensor of a system layout, fitted into the head.
LAYOUT_EDGE = 0.9


def head_outline(points: int = 101) -> Dict[str, np.ndarray]:
    """The head drawn under a 2-D map, radius 1, nose to +y: the circle, the nose and the ears as polylines."""
    t = np.linspace(0, 2 * np.pi, points)
    ear_y = np.array([0.09, 0.12, 0.10, 0.04, -0.06, -0.12, -0.13, -0.09])
    ear_x = np.array([0.995, 1.04, 1.07, 1.085, 1.08, 1.05, 1.01, 0.99])
    return {"head": np.c_[np.cos(t), np.sin(t)], "nose": np.array([[-0.09, 0.995], [0.0, 1.10], [0.09, 0.995]]),
            "right_ear": np.c_[ear_x, ear_y], "left_ear": np.c_[-ear_x, ear_y]}


def sphere_center(points) -> np.ndarray:
    """Least-squares center of a sphere through ``points``, as the calculation fits it
    (:func:`meg_qc.calculation.positions.sphere_center`: their mean for fewer than four or a degenerate fit); the
    origin for none."""
    from meg_qc.calculation.positions import sphere_center as fitted

    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return fitted(p) if len(p) else np.zeros(3)


def project(positions, center=None) -> np.ndarray:
    """Azimuthal equidistant projection about ``center`` (default: the center of the positions' own sphere),
    the vertex at the origin, radius 1 at the equator (MNE's topographic projection)."""
    p = np.asarray(positions, dtype=float).reshape(-1, 3)
    center = sphere_center(p) if center is None else np.asarray(center, dtype=float)
    v = p - center
    r = np.linalg.norm(v, axis=1)
    r[r == 0] = 1.0
    polar = np.arccos(np.clip(v[:, 2] / r, -1, 1))
    azimuth = np.arctan2(v[:, 1], v[:, 0])
    rho = polar / (np.pi / 2)
    return np.c_[rho * np.cos(azimuth), rho * np.sin(azimuth)]


def inside_head(xy) -> np.ndarray:
    """A projection scaled as a whole so the outermost sensor is at :data:`PROJECTION_EDGE`."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    radius = float(np.max(np.linalg.norm(xy, axis=1))) if len(xy) else 0.0
    return xy * (PROJECTION_EDGE / radius) if radius > PROJECTION_EDGE else xy


def fit_in_head(xy) -> np.ndarray:
    """Layout positions centered and scaled into the head circle (the outermost at :data:`LAYOUT_EDGE`)."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    centered = xy - (xy.min(axis=0) + xy.max(axis=0)) / 2
    radius = float(np.max(np.linalg.norm(centered, axis=1))) or 1.0
    return centered / radius * LAYOUT_EDGE


def layout_name(name: str) -> str:
    """A channel name as MNE's layouts write it: no spaces, no CTF system suffix (``MLC11-4408``)."""
    return re.sub(r"-\d+$", "", str(name).replace(" ", ""))


def location_mag(name: str) -> str:
    """The magnetometer of a MEGIN gradiometer's location (``MEG0112`` and ``MEG0113`` are at ``MEG0111``)."""
    plain = layout_name(name)
    return plain[:-1] + "1" if plain[-1:].isdigit() else plain


def _vectorview(info, mags: Sequence[str]) -> Optional[np.ndarray]:
    """MNE's Vectorview magnetometer layout positions for ``mags``, or None (not a MEGIN recording)."""
    import mne

    if info is None:
        return None
    try:
        layout = mne.channels.find_layout(info, ch_type="mag", exclude=[])
    except Exception:  # noqa: BLE001 - no layout for this system
        return None
    if layout is None or not str(layout.kind).startswith("Vectorview"):
        return None
    position = {layout_name(n): p for n, p in zip(layout.names, layout.pos)}
    rows = [position.get(layout_name(n)) for n in mags]
    if any(r is None for r in rows):
        return None
    box = np.asarray(rows, dtype=float)
    return box[:, :2] + box[:, 2:4] / 2


@dataclass(frozen=True)
class Layout2D:
    """2-D positions of channels in head units (head circle 1, +y the nose): by name, and where they came from."""

    xy: Dict[str, Tuple[float, float]]
    source: str


def layout_2d(names: Sequence[str], positions: Dict[str, np.ndarray], info=None) -> Layout2D:
    """2-D positions of ``names``: MNE's Vectorview layout (gradiometers at their magnetometer) when every
    name is a MEGIN channel it knows, else the projection of ``positions`` (name -> head-frame position)."""
    names = [n for n in names if n in positions]
    if not names:
        return Layout2D({}, "")
    megin = _megin_layout(names, info)
    if megin is not None:
        return megin
    xy = inside_head(project(np.array([positions[n] for n in names])))
    return Layout2D({n: tuple(p) for n, p in zip(names, xy)}, "the sensors projected as MNE projects them")


def _megin_layout(names: Sequence[str], info) -> Optional[Layout2D]:
    """MNE's Vectorview layout of MEGIN channels (gradiometers at their magnetometer); None when a name is not a
    MEGIN channel or the layout does not know it."""
    if not all(re.match(r"^MEG ?\d{4}$", n) for n in names):
        return None
    mags = list(dict.fromkeys(location_mag(n) for n in names))
    vv = _vectorview(info, mags)
    if vv is None:
        return None
    at = {m: tuple(p) for m, p in zip(mags, fit_in_head(vv))}
    return Layout2D({n: at[location_mag(n)] for n in names}, "MNE's Vectorview layout")


def locations(names: Sequence[str], xy: Dict[str, Tuple[float, float]]) -> List[List[str]]:
    """The channels grouped by location (the same 2-D position), in the order of ``names``."""
    groups: Dict[Tuple[float, float], List[str]] = {}
    for n in names:
        if n in xy:
            groups.setdefault((round(xy[n][0], 6), round(xy[n][1], 6)), []).append(n)
    return list(groups.values())


def combine_rms(values: Sequence[float]) -> float:
    """One value for a location's channels: the root mean square of the finite ones (as MNE maps gradiometer pairs)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.sqrt(np.mean(v * v))) if v.size else float("nan")


# ----------------------------------------------------------------------------------- the interpolated field

GRID = 128
RING_POINTS = 48
RING_NEIGHBORS = 4


def circle(radius: float = 1.0, points: int = RING_POINTS) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
    return radius * np.column_stack([np.cos(angles), np.sin(angles)])


class TopoGrid:
    """What the maps of one 2-D layout need, worked out once: the triangulation of the sensors and a ring of
    points on the head circle (each a fixed mix of its nearest sensors), and the grid points inside the head."""

    def __init__(self, xy, size: int = GRID):
        from scipy.spatial import Delaunay, cKDTree

        self.xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        self.size = size
        n = len(self.xy)
        ring = circle(1.0)
        self.axis = np.linspace(-1.0, 1.0, size)
        gx, gy = np.meshgrid(self.axis, self.axis)
        points = np.column_stack([gx.ravel(), gy.ravel()])
        self.inside = np.hypot(points[:, 0], points[:, 1]) <= 1.0
        self.targets = points[self.inside]
        k = max(1, min(RING_NEIGHBORS, n))
        dist, idx = cKDTree(self.xy).query(ring, k=k)
        dist = np.asarray(dist, dtype=float).reshape(len(ring), k)
        self.ring_index = np.asarray(idx).reshape(len(ring), k)
        inv = 1.0 / np.maximum(dist, 1e-6)
        self.ring_weight = inv / inv.sum(axis=1, keepdims=True)
        nodes = np.vstack([self.xy, ring])
        self.nearest = np.asarray(cKDTree(nodes).query(self.targets)[1], dtype=int)
        self.triangulation = Delaunay(nodes) if n >= 3 else None

    def node_values(self, values) -> Optional[np.ndarray]:
        from scipy.spatial import cKDTree

        v = np.array(values, dtype=float)
        known = np.isfinite(v)
        if not known.any():
            return None
        if not known.all():
            k = min(RING_NEIGHBORS, int(known.sum()))
            dist, idx = cKDTree(self.xy[known]).query(self.xy[~known], k=k)
            dist = np.asarray(dist, dtype=float).reshape(-1, k)
            idx = np.asarray(idx).reshape(-1, k)
            inv = 1.0 / np.maximum(dist, 1e-6)
            v[~known] = (inv * v[known][idx]).sum(axis=1) / inv.sum(axis=1)
        ring = (self.ring_weight * v[self.ring_index]).sum(axis=1)
        return np.concatenate([v, ring])

    def image(self, values) -> np.ndarray:
        """``values`` (one per sensor) as a ``(size, size)`` image, row 0 at y = -1, NaN outside the head."""
        from scipy.interpolate import CloughTocher2DInterpolator

        out = np.full(self.size * self.size, np.nan)
        nodes = self.node_values(values)
        if nodes is not None:
            if self.triangulation is None:
                inside = nodes[self.nearest]
            else:
                inside = CloughTocher2DInterpolator(self.triangulation, nodes)(self.targets)
                missing = ~np.isfinite(inside)
                inside[missing] = nodes[self.nearest[missing]]
            out[self.inside] = inside
        return out.reshape(self.size, self.size)


def contours(image, levels, axis) -> List[np.ndarray]:
    """Contour lines of ``image`` (row 0 at ``axis[0]``) at each of ``levels`` by marching squares: per level
    an ``(k, 4)`` array of segments ``x0, y0, x1, y1`` in the image's coordinates."""
    z = np.asarray(image, dtype=float)
    rows, cols = z.shape
    out = []
    a, b = z[:-1, :-1], z[:-1, 1:]
    c, d = z[1:, 1:], z[1:, :-1]
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
    r, q = np.nonzero(ok)
    a, b, c, d = a[ok], b[ok], c[ok], d[ok]
    edges = ((a, b, (q, r), (q + 1, r)), (b, c, (q + 1, r), (q + 1, r + 1)),
             (c, d, (q + 1, r + 1), (q, r + 1)), (d, a, (q, r + 1), (q, r)))
    step = (axis[-1] - axis[0]) / (len(axis) - 1)
    for level in levels:
        cross, points = [], []
        for v1, v2, p1, p2 in edges:
            crosses = (v1 > level) != (v2 > level)
            with np.errstate(invalid="ignore", divide="ignore"):
                t = np.where(crosses, (level - v1) / (v2 - v1), 0.0)
            points.append(np.column_stack([p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])]))
            cross.append(crosses)
        cross = np.column_stack(cross) if cross else np.zeros((0, 4), bool)
        pts = np.stack(points, axis=1) if points else np.zeros((0, 4, 2))
        n = cross.sum(axis=1)
        segs = []
        two = n == 2
        if two.any():
            order = np.argsort(~cross[two], axis=1, kind="stable")[:, :2]
            segs.append(np.take_along_axis(pts[two], order[:, :, None], axis=1).reshape(-1, 4))
        four = n == 4
        if four.any():
            p = pts[four]
            segs.append(np.column_stack([p[:, 0], p[:, 3]]))
            segs.append(np.column_stack([p[:, 1], p[:, 2]]))
        lines = np.vstack(segs) if segs else np.zeros((0, 4))
        out.append(axis[0] + lines * step)
    return out


def value_range(values) -> Optional[Tuple[float, float]]:
    """``(low, high)`` of a map: the 2nd and 98th percentiles of its finite values."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    lo, hi = (float(x) for x in np.percentile(v, [2, 98]))
    if hi <= lo:
        lo, hi = float(v.min()), float(v.max())
    if hi <= lo:
        hi = lo + (abs(lo) or 1.0) * 1e-3
    return lo, hi


# ----------------------------------------------------------------------------------- boxes and zones

BOX_SHARE = 0.92
BOX_PERCENTILE = 15


@dataclass(frozen=True)
class Box:
    """A sensor location drawn as a box: its center and side (head units) and one cell per channel."""

    center: Tuple[float, float]
    side: float
    channels: Tuple[str, ...]
    cells: Tuple[Tuple[float, float, float, float], ...]


def separate(xy, side: float, rounds: int = 60) -> np.ndarray:
    """Positions moved apart until no two squares of ``side`` about them overlap (each overlapping pair pushed
    apart, half each, along the axis it overlaps least)."""
    p = np.array(xy, dtype=float).reshape(-1, 2)
    for _ in range(rounds):
        d = p[:, None, :] - p[None, :, :]
        overlap = side - np.abs(d)
        both = (overlap[..., 0] > 1e-9) & (overlap[..., 1] > 1e-9)
        np.fill_diagonal(both, False)
        if not both.any():
            break
        push = np.zeros_like(p)
        for i, j in zip(*np.nonzero(np.triu(both))):
            axis = int(np.argmin(overlap[i, j]))
            sign = np.sign(d[i, j, axis]) or (1.0 if i < j else -1.0)
            step = overlap[i, j, axis] / 2.0 + 1e-6
            push[i, axis] += sign * step
            push[j, axis] -= sign * step
        p += push
    return p


def box_layout(groups: Sequence[Sequence[str]], xy) -> List[Box]:
    """Boxes for sensor locations: ``groups`` the channels at each location, ``xy`` their positions. One
    channel fills its box; two share it side by side; three put the first two side by side above the third."""
    from scipy.spatial import cKDTree

    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) >= 2:
        d, _ = cKDTree(xy).query(xy, k=2)
        side = BOX_SHARE * float(np.percentile(d[:, 1], BOX_PERCENTILE))
    else:
        side = 0.2
    xy = separate(xy, side * 1.06)
    h = side / 2.0
    out = []
    for names, (x, y) in zip(groups, xy):
        names = tuple(names)
        x0, x1, y0, y1 = x - h, x + h, y - h, y + h
        if len(names) == 1:
            cells = ((x0, y0, x1, y1),)
        elif len(names) == 2:
            cells = ((x0, y0, x, y1), (x, y0, x1, y1))
        elif len(names) == 3:
            cells = ((x0, y, x, y1), (x, y, x1, y1), (x0, y0, x1, y))
        else:
            width = side / len(names)
            cells = tuple((x0 + k * width, y0, x0 + (k + 1) * width, y1) for k in range(len(names)))
        out.append(Box((float(x), float(y)), float(side), names, cells))
    return out


def _ccw(polygon: np.ndarray) -> np.ndarray:
    x, y = polygon[:, 0], polygon[:, 1]
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return polygon if area >= 0 else polygon[::-1]


def clip_convex(subject, clip) -> np.ndarray:
    """The part of the convex polygon ``subject`` inside the convex polygon ``clip`` (Sutherland-Hodgman)."""
    out = _ccw(np.asarray(subject, dtype=float).reshape(-1, 2))
    edges = _ccw(np.asarray(clip, dtype=float).reshape(-1, 2))
    for a, b in zip(edges, np.roll(edges, -1, axis=0)):
        if not len(out):
            break
        edge = b - a
        side = edge[0] * (out[:, 1] - a[1]) - edge[1] * (out[:, 0] - a[0])
        kept = []
        for k in range(len(out)):
            p, q = out[k], out[(k + 1) % len(out)]
            sp, sq = side[k], side[(k + 1) % len(out)]
            if sp >= 0:
                kept.append(p)
            if (sp >= 0) != (sq >= 0):
                kept.append(p + sp / (sp - sq) * (q - p))
        out = np.asarray(kept, dtype=float).reshape(-1, 2)
    return out


def zone_cells(points, clip) -> List[np.ndarray]:
    """Each point's Voronoi cell clipped to the convex polygon ``clip`` (a ring of far points closes the
    outer cells)."""
    from scipy.spatial import Voronoi

    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if not len(p):
        return []
    clip = np.asarray(clip, dtype=float).reshape(-1, 2)
    center = p.mean(axis=0)
    reach = 10.0 * (float(np.max(np.linalg.norm(np.vstack([p, clip]) - center, axis=1))) + 1.0)
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    far = center + reach * np.column_stack([np.cos(angles), np.sin(angles)])
    voronoi = Voronoi(np.vstack([p, far]))
    cells = []
    for k in range(len(p)):
        region = voronoi.regions[voronoi.point_region[k]]
        if not region or -1 in region:
            cells.append(np.zeros((0, 2)))
            continue
        poly = voronoi.vertices[region]
        middle = poly.mean(axis=0)
        poly = poly[np.argsort(np.arctan2(poly[:, 1] - middle[1], poly[:, 0] - middle[0]))]
        cells.append(clip_convex(poly, clip))
    return cells


def region_zones(points, keys, clip) -> Dict[str, List[np.ndarray]]:
    """The map divided by area: for each key the outline of its points' clipped Voronoi cells joined (one polygon per
    piece, :func:`outlines`), as BIDS Manager joins a region's cells."""
    cells: Dict[str, List[np.ndarray]] = {}
    for cell, key in zip(zone_cells(points, clip), keys):
        if key and len(cell) >= 3:
            cells.setdefault(key, []).append(cell)
    return {key: outlines(c) for key, c in cells.items()}


def outlines(cells) -> List[np.ndarray]:
    """The outline of cells that share edges (each a polygon): every edge no two cells share, chained into loops
    (an outer one counterclockwise, a hole clockwise)."""
    edges: Dict[tuple, tuple] = {}
    for cell in cells:
        c = _ccw(np.asarray(cell, dtype=float))
        for a, b in zip(c, np.roll(c, -1, axis=0)):
            ka, kb = tuple(np.round(a, 7)), tuple(np.round(b, 7))
            if ka == kb:
                continue
            if (kb, ka) in edges:
                del edges[(kb, ka)]
            else:
                edges[(ka, kb)] = (a, b)
    nxt = {ka: kb for ka, kb in edges}
    loops = []
    while nxt:
        start, pts = next(iter(nxt)), []
        k = start
        while k in nxt:
            pts.append(k)
            k = nxt.pop(k)
        if len(pts) >= 3:
            loops.append(np.array(pts, dtype=float))
    return loops


def rounded_hull(xy, margin: float, points: int = RING_POINTS) -> np.ndarray:
    """The points' convex hull widened by ``margin`` with rounded corners (BIDS Manager's ``hull``: the hull of a disc
    of that radius around each point), ``points`` vertices evenly spaced along it: where a map's zones end."""
    from scipy.spatial import ConvexHull

    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(xy) < 3:
        return circle(1.0, points)
    corners = xy[ConvexHull(xy).vertices]
    disc = margin * circle(1.0, 24)
    cloud = (corners[:, None, :] + disc[None, :, :]).reshape(-1, 2)
    closed = np.vstack([cloud[ConvexHull(cloud).vertices], cloud[ConvexHull(cloud).vertices][:1]])
    at = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    wanted = np.linspace(0.0, at[-1], points, endpoint=False)
    return np.column_stack([np.interp(wanted, at, closed[:, 0]), np.interp(wanted, at, closed[:, 1])])


# ----------------------------------------------------------------------------------- 3-D

def _mne_data() -> str:
    import mne

    return os.path.join(os.path.dirname(mne.__file__), "data")


#: MNE's helmet surface for a system's name (meg_qc.systems names), the first match.
_HELMETS = (("CTF", "CTF_275.fif.gz"), ("KIT", "KIT.fif.gz"), ("Magnes 3600", "Magnes_3600wh.fif.gz"),
            ("Magnes 2500", "Magnes_2500wh.fif.gz"), ("Neuromag 122", "122m.fif.gz"), ("BabySQUID", "BabySQUID.fif.gz"),
            ("Kernel", "Kernel_Flux.fif.gz"))


def helmet(system: str) -> Tuple[np.ndarray, np.ndarray, str]:
    """MNE's helmet surface for ``system`` in the device frame: vertices (m), triangles and the file's name
    (306m, the MEGIN helmet, for any system it does not name)."""
    import mne
    from mne.io.constants import FIFF

    name = next((f for word, f in _HELMETS if word.lower() in str(system).lower()), "306m.fif.gz")
    surf = mne.read_bem_surfaces(os.path.join(_mne_data(), "helmets", name), s_id=FIFF.FIFFV_MNE_SURF_MEG_HELMET,
                                 verbose=False)
    return np.asarray(surf["rr"], float), np.asarray(surf["tris"], int), name.replace(".fif.gz", "")


#: Where fsaverage's head is cut under the neck (m, MNE's head frame): the plane through these two points, level from
#: side to side, from the back of the neck down to under the chin, 7 and 11 mm above the surface's own bottom (closed
#: by a few large, uneven triangles: a jagged edge), so the head ends on a straight, clean cut under its chin.
NECK_CUT = ((0.0, -0.085, -0.078), (0.0, 0.025, -0.112))


def generic_head() -> Tuple[np.ndarray, np.ndarray]:
    """fsaverage's head (MNE's average head, shipped with MNE) in MNE's head frame, cut under its neck
    (:data:`NECK_CUT`, :func:`meg_qc.report.surfaces.cut_surface`): vertices (m) and triangles (copies of the ones
    made once)."""
    rr, tris = _cut_head()
    return rr.copy(), tris.copy()


@lru_cache(maxsize=1)
def _cut_head() -> Tuple[np.ndarray, np.ndarray]:
    rr, tris = _fsaverage_head()
    from meg_qc.report.surfaces import cut_surface

    a, b = (np.array(x) for x in NECK_CUT)
    up = np.cross((1.0, 0.0, 0.0), b - a)
    return cut_surface(rr, tris, a, up if up[2] > 0 else -up)


def _fsaverage_head() -> Tuple[np.ndarray, np.ndarray]:
    """fsaverage's head surface in MNE's head frame: vertices (m) and triangles, as MNE ships it."""
    import mne

    surf = mne.read_bem_surfaces(os.path.join(_mne_data(), "fsaverage", "fsaverage-head.fif"), verbose=False)[0]
    trans = mne.read_trans(os.path.join(_mne_data(), "fsaverage", "fsaverage-trans.fif"))
    head_mri = np.asarray(trans["trans"], float)
    mri_head = np.linalg.inv(head_mri) if trans["from"] == 4 else head_mri
    rr = np.asarray(surf["rr"], float)
    return rr @ mri_head[:3, :3].T + mri_head[:3, 3], np.asarray(surf["tris"], int)


#: fsaverage's landmarks in MNE's head frame (m): the distance between its ears and from their middle to its nasion.
_FSAVERAGE_EARS = 0.1650
_FSAVERAGE_NOSE = 0.1140
#: The generic head is drawn this much smaller than the head it is scaled to, so it never reaches the sensors.
HEAD_MARGIN = 0.96


def head_scale(digitization) -> float:
    """How much to scale fsaverage's head so it is the size of the recording's: by the distance between the
    digitized ears (LPA, RPA) and from their middle to the nasion, as fsaverage's (MNE's head frame), else by the
    radius of the sphere through the head-shape points; 0.92 without either (an adult head inside the helmet);
    :data:`HEAD_MARGIN` smaller."""
    scale = 0.92
    if digitization is not None and not digitization.empty:
        rows = digitization[digitization["kind"].astype(str) == "landmark"]
        marks = {str(r["name"]): np.array([float(r["x"]), float(r["y"]), float(r["z"])]) for _i, r in rows.iterrows()}
        if {"LPA", "RPA", "NAS"} <= set(marks) and all(np.all(np.isfinite(v)) for v in marks.values()):
            ears = float(np.linalg.norm(marks["RPA"] - marks["LPA"]))
            nose = float(np.linalg.norm(marks["NAS"] - (marks["RPA"] + marks["LPA"]) / 2))
            if ears > 0.05 and nose > 0.05:
                scale = (ears / _FSAVERAGE_EARS + nose / _FSAVERAGE_NOSE) / 2
        else:
            pts = digitization[digitization["kind"].astype(str) == "head_shape"][["x", "y", "z"]].apply(
                lambda c: c.astype(float)).to_numpy()
            if len(pts) >= 30:
                center = sphere_center(pts)
                scale = float(np.median(np.linalg.norm(pts - center, axis=1))) / 0.095
    return float(np.clip(scale, 0.7, 1.2)) * HEAD_MARGIN


def apply(trans, points) -> np.ndarray:
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return p @ np.asarray(trans)[:3, :3].T + np.asarray(trans)[:3, 3]


#: Coil sizes as shares of the spacing between locations (BIDS Manager's ``meeg3d``).
MAG_HALF = 0.36
DISC_RADIUS = 0.36
#: Round coils (``coil_type & 0xFFFF``): CTF, KIT and 4D axial gradiometers and their magnetometers.
ROUND_COILS = range(4001, 8000)


def spacing_of(positions) -> float:
    """The median distance between sensor locations and their nearest neighbor (m)."""
    from scipy.spatial import cKDTree

    p = np.unique(np.round(np.asarray(positions, float).reshape(-1, 3), 4), axis=0)
    if len(p) < 2:
        return 0.03
    d, _ = cKDTree(p).query(p, k=2)
    return float(np.median(d[:, 1]))


@dataclass
class Tiles:
    """Triangles of the coil tiles of one layer: vertices, triangles and, per vertex, its channel's index."""

    vertices: List[np.ndarray]
    i: List[int]
    j: List[int]
    k: List[int]
    owner: List[int]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def coil_tiles(sensors: Sequence[dict], layer_of: Dict[str, int], n_layers: int, style: str = "tiles",
               lift: float = 0.0008) -> List[Tiles]:
    """The coil tiles of ``sensors`` (each a dict: name, kind ("mag", "grad", "eeg"), coil (coil type), pos (3),
    ex, ey, ez (its axes; NaN without)), one :class:`Tiles` per layer (``layer_of``: each name's layer).
    A location's magnetometer and gradiometers (MEGIN) share one square: the gradiometers split its upper half
    when the magnetometer is drawn too, else the whole of it; round coils are discs (EEG electrodes are drawn
    as spheres, :func:`meg_qc.report.head3d.sensor_meshes`)."""
    out = [Tiles([], [], [], [], []) for _ in range(n_layers)]
    if not sensors:
        return out
    positions = np.array([s["pos"] for s in sensors], dtype=float)
    spacing = spacing_of(positions)
    center = positions.mean(axis=0)
    by_loc: Dict[tuple, List[int]] = {}
    for idx, s in enumerate(sensors):
        by_loc.setdefault(tuple(np.round(s["pos"], 4)), []).append(idx)
    for members in by_loc.values():
        members = [m for m in members if sensors[m]["name"] in layer_of]
        if members:
            _location_tiles(out, sensors, members, layer_of, style, spacing, center, lift)
    return out


def _location_tiles(out: List[Tiles], sensors: Sequence[dict], members: List[int], layer_of: Dict[str, int],
                    style: str, spacing: float, center: np.ndarray, lift: float) -> None:
    """The tiles of one location's channels (see :func:`coil_tiles`), each on its own layer."""
    mags = [m for m in members if sensors[m]["kind"] == "mag"]
    grads = sorted((m for m in members if sensors[m]["kind"] == "grad"), key=lambda m: sensors[m]["name"])
    anchor = sensors[mags[0]] if mags else sensors[members[0]]
    c = np.asarray(anchor["pos"], float)
    ex, ey, ez = _coil_frame(anchor, center)
    if _round(sensors, members, style):
        for m in members:
            _disc(out[layer_of[sensors[m]["name"]]], m, c + ez * lift, ex, ey, DISC_RADIUS * spacing)
        return
    for m, a0, a1, b0, b1 in _squares(mags, grads, members, MAG_HALF * spacing):
        _quad(out[layer_of[sensors[m]["name"]]], m, c + ez * lift, ex, ey, a0, a1, b0, b1)


def _round(sensors: Sequence[dict], members: List[int], style: str) -> bool:
    """True when a location is drawn as discs: asked for, or a round coil (CTF, KIT, 4D)."""
    return style == "discs" or any((int(sensors[m].get("coil") or 0) & 0xFFFF) in ROUND_COILS for m in members)


def _squares(mags: List[int], grads: List[int], members: List[int], half: float):
    """Each channel's part of a location's square (owner, a0, a1, b0, b1 along its two axes): the magnetometer the
    lower half and the gradiometers the upper half side by side when both are drawn, the two gradiometers side by
    side, else the whole square."""
    if mags and grads:
        return [(mags[0], -half, half, -half, 0.0)] + [(g, -half + gi * half, gi * half, 0.0, half)
                                                        for gi, g in enumerate(grads[:2])]
    if grads:
        return [(g, -half + gi * half, gi * half, -half, half) for gi, g in enumerate(grads[:2])]
    return [(m, -half, half, -half, half) for m in members]


def _coil_frame(s: dict, center: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A coil's axes (ex, ey in its plane, ez its normal); an electrode, or a coil without a normal, faces away
    from the sensors' center."""
    ez = _unit(s.get("ez", np.full(3, np.nan)))
    if s["kind"] == "eeg" or not np.all(np.isfinite(ez)) or np.linalg.norm(ez) == 0:
        ez = _unit(np.asarray(s["pos"], float) - center)
    ex = _unit(s.get("ex", np.full(3, np.nan)))
    if not np.all(np.isfinite(ex)) or np.linalg.norm(ex) == 0 or abs(float(np.dot(ex, ez))) > 0.9:
        ex = _unit(np.cross(ez, [0.0, 0.0, 1.0]))
        if np.linalg.norm(ex) == 0:
            ex = np.array([1.0, 0.0, 0.0])
    ey = _unit(np.cross(ez, ex))
    ex = _unit(np.cross(ey, ez))
    return ex, ey, ez


def _quad(t: Tiles, owner: int, c: np.ndarray, ex: np.ndarray, ey: np.ndarray, a0: float, a1: float, b0: float,
          b1: float) -> None:
    """A rectangle (two triangles) around ``c`` in the plane of ``ex`` and ``ey``."""
    o = len(t.vertices)
    for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1)):
        t.vertices.append(c + ex * a + ey * b)
        t.owner.append(owner)
    t.i += [o, o]
    t.j += [o + 1, o + 2]
    t.k += [o + 2, o + 3]


def _disc(t: Tiles, owner: int, c: np.ndarray, ex: np.ndarray, ey: np.ndarray, radius: float, seg: int = 14) -> None:
    """A disc (a fan of ``seg`` triangles) around ``c`` in the plane of ``ex`` and ``ey``."""
    o = len(t.vertices)
    t.vertices.append(c)
    t.owner.append(owner)
    for k in range(seg):
        ang = 2 * np.pi * k / seg
        t.vertices.append(c + radius * (np.cos(ang) * ex + np.sin(ang) * ey))
        t.owner.append(owner)
    for k in range(seg):
        t.i.append(o)
        t.j.append(o + 1 + k)
        t.k.append(o + 1 + (k + 1) % seg)


def device_to_head(digitization) -> Optional[np.ndarray]:
    """The device-to-head transform the Digitization table holds (its ``device`` row), None without one."""
    if digitization is None or digitization.empty:
        return None
    rows = digitization[digitization["kind"].astype(str) == "device"]
    if rows.empty:
        return None
    r = rows.iloc[0]
    try:
        rot = np.column_stack([[float(r[f"{a}_{c}"]) for c in "xyz"] for a in ("ex", "ey", "ez")])
        t = np.array([float(r[c]) for c in "xyz"])
    except (TypeError, ValueError):
        return None
    if not (np.all(np.isfinite(rot)) and np.all(np.isfinite(t))):
        return None
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = t
    return out


def sensors_of(digitization, channels) -> List[dict]:
    """Every MEG sensor and EEG electrode the Digitization table places, as :func:`coil_tiles` takes them,
    typed as the calculation analyzes them (``channels``: name -> type)."""
    if digitization is None or digitization.empty:
        return []
    out = []
    for _i, r in digitization.iterrows():
        if str(r["kind"]) in ("sensor", "electrode"):
            sensor = _sensor(r, channels)
            if sensor is not None:
                out.append(sensor)
    return out


def _sensor(r, channels) -> Optional[dict]:
    """A Digitization row's sensor, as :func:`coil_tiles` takes it; None when not of an analyzed type or not placed."""
    name = str(r["name"])
    ch_type = channels.get(name) or str(r.get("channel_type") or "")
    if ch_type not in ("mag", "grad", "eeg"):
        return None
    pos = np.array([float(r[c]) for c in "xyz"], dtype=float)
    if not np.all(np.isfinite(pos)):
        return None
    axes = {a: np.array([_float(r.get(f"{a}_{c}")) for c in "xyz"]) for a in ("ex", "ey", "ez")}
    coil = r.get("coil_type")
    return {"name": name, "kind": ch_type, "coil": int(coil) if _finite(coil) else 0, "pos": pos, **axes}


def _float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _finite(value) -> bool:
    return np.isfinite(_float(value))


__all__ = ["BOX_SHARE", "Box", "DISC_RADIUS", "LAYOUT_EDGE", "Layout2D", "MAG_HALF", "NECK_CUT", "PROJECTION_EDGE",
           "ROUND_COILS", "Tiles", "TopoGrid", "apply", "box_layout", "circle", "clip_convex", "coil_tiles",
           "combine_rms", "contours", "device_to_head", "fit_in_head", "generic_head",
           "head_outline", "head_scale", "helmet", "inside_head", "layout_2d", "layout_name", "location_mag", "locations",
           "outlines", "project", "region_zones", "rounded_hull", "sensors_of", "separate", "spacing_of", "sphere_center", "value_range",
           "zone_cells"]
