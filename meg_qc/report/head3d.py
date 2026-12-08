"""EEG in 3-D (M3.3c2, the user's request of 2026-12-06): every electrode a small lit sphere on MNE's average head.

* :func:`sensor_meshes`: the meshes of a 3-D view's sensors, one :class:`~meg_qc.report.geometry.Tiles` per layer:
  MEG coils as their tiles (:func:`~meg_qc.report.geometry.coil_tiles`: MEGIN squares, CTF, KIT and 4D round
  coils), every EEG electrode a sphere of :data:`ELECTRODE_RADIUS` (an icosphere, :func:`icosphere`), as BIDS
  Manager draws them (``bidsmgr/viz/meeg3d.py``, ``Points``: 4 mm for EEG; read, never imported).
* :func:`fit_head`: fsaverage's head (:func:`~meg_qc.report.geometry.generic_head`, MNE's average head) in the
  recording's head frame, which its fiducials define as fsaverage's do (so it is placed by them), scaled along each
  axis so the electrodes sit on its scalp: the scales start from the fiducials (the distance between the ears and
  from their middle to the nasion, against fsaverage's; its own size without fiducials) and are fitted so each
  electrode's center lies :data:`ABOVE_SCALP` above the scalp, along the line from the head frame's origin (between
  the ears). The fit's distances (each electrode center's distance to the drawn scalp, :func:`surface_distances`)
  are kept with it. Too few electrodes, or a fit whose electrodes stay far from the scalp, give no head: the
  electrodes are drawn alone, and the figure says so. Never a surface fitted to the electrodes.
* :func:`scalp_field`: a measure painted over that head, as BIDS Manager paints it (``FieldSpread``): each vertex
  the Gaussian-weighted mean of its :data:`FIELD_NEIGHBORS` nearest electrodes, the weights' width a share
  (:data:`FIELD_WIDTH`) of the electrodes' spacing, so the field is smooth and has no bullseye at an electrode.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from meg_qc.report import geometry as G

#: An EEG electrode's sphere radius (m), as BIDS Manager draws them.
ELECTRODE_RADIUS = 0.004
#: Each electrode's center this far above the drawn scalp (m): half its sphere's radius, so three quarters of it
#: show on the head.
ABOVE_SCALP = 0.002
#: The fewest electrodes a head is fitted to (three scales need a cap's spread).
MIN_ELECTRODES = 8
#: The scalp the electrodes must reach: a fit whose median electrode lies farther from it than this (m) gives no
#: head.
FIT_LIMIT = 0.008
#: How an electrode's sphere is shaded: smooth and lit from above and in front, so it reads as round.
SPHERE_SHADING = {"flatshading": False, "lightposition": {"x": 1000, "y": 600, "z": 2000},
                  "lighting": {"ambient": 0.45, "diffuse": 0.75, "specular": 0.35, "roughness": 0.35, "fresnel": 0.15}}
#: How the average head is shaded (an EEG map's, plain or carrying the measure, and a MEG map's, one look): smooth and
#: lit softly from above, level from side to side (plotly's own light comes from one side of the scene, which left
#: the other half of a head turned toward the reader dark), so the measure's colors read as they are from every side.
HEAD_SHADING = {"flatshading": False, "lightposition": {"x": 0, "y": 600, "z": 2000},
                "lighting": {"ambient": 0.65, "diffuse": 0.45, "specular": 0.05, "roughness": 0.9}}
#: The scales a fit may take, around those it starts from.
SCALE_RANGE = (0.6, 1.5)
#: The shift a fit may take along each axis (m): a cap given on a sphere around its frame's origin (some recordings'
#: templates) sits about 40 mm lower on a real head, whose frame's origin is between the ears.
SHIFT_RANGE = 0.045


@lru_cache(maxsize=4)
def icosphere(subdivisions: int = 1):
    """A unit sphere: vertices (on the sphere) and triangles (outward), an icosahedron divided ``subdivisions``
    times (1: 42 vertices, 80 triangles)."""
    t = (1.0 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdivisions):
        verts, f = _subdivide(verts, f)
    return np.array(verts), np.array(f, dtype=int)


def _subdivide(verts: list, faces: list):
    """Each triangle split in four, the new vertices pushed onto the unit sphere."""
    middle = {}

    def mid(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in middle:
            p = verts[a] + verts[b]
            verts.append(p / np.linalg.norm(p))
            middle[key] = len(verts) - 1
        return middle[key]
    out = []
    for a, b, c in faces:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return verts, out


def sensor_meshes(sensors, layer_of: dict, n_layers: int, style: str = "tiles") -> list:
    """The meshes of ``sensors`` (as :func:`~meg_qc.report.geometry.coil_tiles` takes them), one Tiles per layer:
    MEG coils as their tiles, EEG electrodes as spheres."""
    out = _coil_tiles(sensors, layer_of, n_layers, style)
    for k, s in enumerate(sensors):
        if s["kind"] == "eeg" and s["name"] in layer_of:
            _sphere(out[layer_of[s["name"]]], k, np.asarray(s["pos"], float), ELECTRODE_RADIUS)
    return out


def _coil_tiles(sensors, layer_of: dict, n_layers: int, style: str) -> list:
    """The MEG coils' tiles (:func:`~meg_qc.report.geometry.coil_tiles`), their owners indexing ``sensors``."""
    meg = [s for s in sensors if s["kind"] != "eeg"]
    if not meg:
        return [G.Tiles([], [], [], [], []) for _ in range(n_layers)]
    out = G.coil_tiles(meg, layer_of, n_layers, style=style)
    index = {id(s): k for k, s in enumerate(sensors)}
    for t in out:
        t.owner = [index[id(meg[o])] for o in t.owner]
    return out


def sphere_vertices() -> int:
    """How many vertices an electrode's sphere has (its values and hovers come one per sphere, the page gives them
    to each of its vertices)."""
    return len(icosphere()[0])


def sphere_owners(t) -> list:
    """The owner of each sphere of a mesh of spheres alone (its vertices come one sphere at a time)."""
    return list(t.owner[::sphere_vertices()])


#: An electrode's rim, in sphere radii: a flat ring around the sphere's middle, facing away from the head, from inside
#: the sphere (hidden) to a thin band beyond it, so a sphere colored by its value stays outlined on a field of that
#: color.
RIM = (0.85, 1.3)


def sensor_rims(centers, outward, segments: int = 16):
    """The rims of spheres at ``centers`` (:data:`RIM`, each in the plane its ``outward`` direction faces): vertices
    and triangles (i, j, k), :data:`RIM` x :data:`ELECTRODE_RADIUS` across."""
    verts, tris = [], []
    a = 2 * np.pi * np.arange(segments) / segments
    for c, n in zip(np.asarray(centers, float), np.asarray(outward, float)):
        ez = n / np.linalg.norm(n) if np.linalg.norm(n) > 0 else np.array([0.0, 0.0, 1.0])
        ex = np.cross(ez, [0.0, 0.0, 1.0]) if abs(ez[2]) < 0.9 else np.cross(ez, [1.0, 0.0, 0.0])
        ex /= np.linalg.norm(ex)
        ring = np.cos(a)[:, None] * ex + np.sin(a)[:, None] * np.cross(ez, ex)
        o = len(verts)
        for d in ring:
            verts += [c + RIM[0] * ELECTRODE_RADIUS * d, c + RIM[1] * ELECTRODE_RADIUS * d]
        for k in range(segments):
            p0, p1, q0, q1 = o + 2 * k, o + 2 * k + 1, o + 2 * ((k + 1) % segments), o + 2 * ((k + 1) % segments) + 1
            tris += [(p0, p1, q0), (p1, q1, q0)]
    return np.array(verts).reshape(-1, 3), np.array(tris, dtype=int).reshape(-1, 3)


def _sphere(t, owner: int, center: np.ndarray, radius: float) -> None:
    """A sphere (an icosphere) around ``center`` added to ``t``."""
    unit, tris = icosphere()
    o = len(t.vertices)
    t.vertices += list(center + radius * unit)
    t.owner += [owner] * len(unit)
    t.i += list(o + tris[:, 0])
    t.j += list(o + tris[:, 1])
    t.k += list(o + tris[:, 2])


# ----------------------------------------------------------------------------------- the average head on EEG


@dataclass
class HeadFit:
    """fsaverage's head placed on a recording's electrodes: its vertices and triangles (head frame, m), its scale
    along each axis and its shift (m), whether the fiducials placed it, and each electrode center's distance to its
    scalp (m)."""

    vertices: np.ndarray
    triangles: np.ndarray
    scale: np.ndarray
    shift: np.ndarray
    from_fiducials: bool
    distances: np.ndarray


def fiducials(digitization) -> dict:
    """The anatomical landmarks (NAS, LPA, RPA) the Digitization table holds, by name (head frame, m)."""
    if digitization is None or digitization.empty:
        return {}
    rows = digitization[digitization["kind"].astype(str) == "landmark"]
    out = {}
    for _i, r in rows.iterrows():
        p = np.array([G._float(r[c]) for c in "xyz"])
        if np.all(np.isfinite(p)):
            out[str(r["name"])] = p
    return out


def start_scale(marks: dict) -> tuple:
    """The scales the fit starts from: the fiducials' against fsaverage's (x from the ears, y from the nasion, z
    their mean); fsaverage's own size without them. Returns (scale, from_fiducials)."""
    if {"LPA", "RPA", "NAS"} <= set(marks):
        ears = float(np.linalg.norm(marks["RPA"] - marks["LPA"]))
        nose = float(np.linalg.norm(marks["NAS"] - (marks["RPA"] + marks["LPA"]) / 2))
        if ears > 0.05 and nose > 0.05:
            sx, sy = ears / G._FSAVERAGE_EARS, nose / G._FSAVERAGE_NOSE
            return np.array([sx, sy, (sx + sy) / 2]), True
    return np.ones(3), False


#: The fits made, by electrodes and fiducials (a dataset's recordings share a cap): one fit each.
_FITS: dict = {}


def fit_head(electrodes, marks: dict) -> HeadFit | None:
    """fsaverage's head on the electrodes (see the module's text); None for fewer than :data:`MIN_ELECTRODES` or a
    fit whose median electrode lies more than :data:`FIT_LIMIT` from the scalp."""
    e = np.asarray(electrodes, float).reshape(-1, 3)
    key = (np.round(e, 5).tobytes(), tuple(sorted((k, np.round(v, 5).tobytes()) for k, v in marks.items())))
    if key not in _FITS:
        _FITS[key] = _fit(e, marks)
    return _FITS[key]


def _fit(e: np.ndarray, marks: dict) -> HeadFit | None:
    """The fit of :func:`fit_head`, made: three scales and a shift (the shift starts at none: the fiducials define
    both head frames alike; it absorbs a cap whose frame is off theirs)."""
    from scipy.optimize import least_squares

    if len(e) < MIN_ELECTRODES:
        return None
    rr, tris = G.generic_head()
    start, placed = start_scale(marks)

    def residuals(x):
        d = e - x[3:]
        r = np.linalg.norm(d, axis=1)
        return r - _radii(d / r[:, None] / x[:3], rr, tris) - ABOVE_SCALP
    lo = np.r_[start * SCALE_RANGE[0], -SHIFT_RANGE, -SHIFT_RANGE, -SHIFT_RANGE]
    hi = np.r_[start * SCALE_RANGE[1], SHIFT_RANGE, SHIFT_RANGE, SHIFT_RANGE]
    fit = least_squares(residuals, np.r_[start, 0.0, 0.0, 0.0], bounds=(lo, hi), loss="soft_l1", f_scale=0.005)
    vertices = rr * fit.x[:3] + fit.x[3:]
    distances = surface_distances(e, vertices, tris)
    if not np.isfinite(distances).all() or float(np.median(distances)) > FIT_LIMIT:
        return None
    return HeadFit(vertices, tris, fit.x[:3], fit.x[3:], placed, distances)


def _radii(dirs: np.ndarray, rr: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Along each ray from the origin (``dirs``, any length), the farthest crossing of the mesh, in multiples of
    the ray's own length (Moller-Trumbore); 0 where a ray crosses nothing."""
    v0 = rr[tris[:, 0]]
    e1 = rr[tris[:, 1]] - v0
    e2 = rr[tris[:, 2]] - v0
    p = np.cross(dirs[:, None, :], e2[None, :, :])
    det = np.einsum("mk,nmk->nm", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = -v0
    u = np.einsum("mk,nmk->nm", s, p) * inv
    q = np.cross(s, e1)
    w = (dirs @ q.T) * inv
    t = np.einsum("mk,mk->m", e2, q)[None, :] * inv
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0)
    return np.where(hit, t, 0.0).max(axis=1)


def surface_distances(points, vertices: np.ndarray, tris: np.ndarray, near: int = 24) -> np.ndarray:
    """Each point's distance to the mesh (the nearest point of the ``near`` triangles whose centers are nearest)."""
    from scipy.spatial import cKDTree

    pts = np.asarray(points, float).reshape(-1, 3)
    corners = vertices[tris]
    _d, idx = cKDTree(corners.mean(axis=1)).query(pts, k=min(near, len(tris)))
    best = np.full(len(pts), np.inf)
    for col in np.atleast_2d(idx.T if idx.ndim > 1 else idx[None, :]):
        a, b, c = corners[col, 0], corners[col, 1], corners[col, 2]
        best = np.minimum(best, np.linalg.norm(pts - _closest_on_triangle(pts, a, b, c), axis=1))
    return best


def _closest_on_triangle(p, a, b, c) -> np.ndarray:
    """The point of each triangle (a, b, c) nearest to each point p (Ericson's regions), row by row."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp, cp = p - b, p - c
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) > 1e-18, denom, 1e-18)
    v, w = vb / denom, vc / denom
    out = a + ab * v[:, None] + ac * w[:, None]
    # Ericson's regions in his order: the corners A and B, the edge AB, the corner C, the edges AC and BC
    regions = [
        (d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (vc <= 0) & (d1 >= 0) & (d3 <= 0),
        (d6 >= 0) & (d5 <= d6), (vb <= 0) & (d2 >= 0) & (d6 <= 0),
        (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)]
    t_ab = np.where(d1 - d3 != 0, d1 / np.where(d1 - d3 != 0, d1 - d3, 1), 0)
    t_ac = np.where(d2 - d6 != 0, d2 / np.where(d2 - d6 != 0, d2 - d6, 1), 0)
    t_bc = np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) / np.where((d4 - d3) + (d5 - d6) != 0,
                                                                     (d4 - d3) + (d5 - d6), 1), 0)
    picks = [a, b, a + ab * t_ab[:, None], c, a + ac * t_ac[:, None], b + (c - b) * t_bc[:, None]]
    done = np.zeros(len(p), bool)
    for mask, point in zip(regions, picks):
        use = mask & ~done
        out[use] = point[use]
        done |= use
    return out


# ----------------------------------------------------------------------------------- a measure over the scalp

#: The electrodes each scalp vertex takes its value from, and the weights' width as a share of the electrodes'
#: spacing (BIDS Manager's ``FIELD_NEIGHBOURS`` and ``FIELD_WIDTH``).
FIELD_NEIGHBORS = 8
FIELD_WIDTH = 0.7


def scalp_field(vertices, positions, values) -> np.ndarray | None:
    """The values at the electrodes (``positions``, ``values``) spread over the head's ``vertices``: each vertex the
    mean of its nearest electrodes with a value, weighted by a Gaussian of how much farther each is than the
    nearest (and, alike for all, of how far the nearest is, so a vertex far from every electrode still takes a
    mean). None when no electrode has a value."""
    from scipy.spatial import cKDTree

    p = np.asarray(positions, float).reshape(-1, 3)
    v = np.asarray(values, float).reshape(-1)
    known = np.isfinite(v)
    if not known.any():
        return None
    p, v = p[known], v[known]
    k = min(FIELD_NEIGHBORS, len(p))
    width = FIELD_WIDTH * G.spacing_of(p)
    dist, idx = cKDTree(p).query(np.asarray(vertices, float), k=k)
    dist, idx = np.asarray(dist, float).reshape(-1, k), np.asarray(idx).reshape(-1, k)
    weights = np.maximum(np.exp(-((dist - dist[:, :1]) / width) ** 2 - (dist[:, :1] / (4 * width)) ** 2), 1e-12)
    return (weights * v[idx]).sum(axis=1) / weights.sum(axis=1)


__all__ = ["ABOVE_SCALP", "ELECTRODE_RADIUS", "FIELD_NEIGHBORS", "FIELD_WIDTH", "FIT_LIMIT", "HEAD_SHADING", "HeadFit",
           "MIN_ELECTRODES", "RIM", "SPHERE_SHADING", "fiducials", "fit_head", "icosphere", "scalp_field", "sensor_meshes",
           "sensor_rims", "sphere_owners", "sphere_vertices", "start_scale", "surface_distances"]
