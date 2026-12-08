"""EEG in 3-D (M3.3c2, the user's request of 2026-12-06): every electrode a small lit sphere on MNE's average head.

* :func:`sensor_meshes`: the meshes of a 3-D view's sensors, one :class:`~meg_qc.report.geometry.Tiles` per layer:
  MEG coils as their tiles (:func:`~meg_qc.report.geometry.coil_tiles`: MEGIN squares, CTF, KIT and 4D round
  coils), every EEG electrode a sphere of :data:`ELECTRODE_RADIUS` (an icosphere, :func:`icosphere`), as BIDS
  Manager draws them (``bidsmgr/viz/meeg3d.py``, ``Points``: 4 mm for EEG; read, never imported).
* The average head they sit on is placed by anatomy: :mod:`meg_qc.report.head_place`; :func:`surface_distances`
  measures each electrode's distance to its scalp.
* :func:`field_weights`: how a measure is painted over a surface (the EEG head, a MEG helmet), as BIDS Manager
  paints it (``FieldSpread``): each vertex the Gaussian-weighted mean of its :data:`FIELD_NEIGHBORS` nearest
  sensors, the weights' width a share (:data:`FIELD_WIDTH`) of the sensors' spacing, so the field is smooth and has
  no bullseye at a sensor; the field fades to the surface's own color beyond the sensors' reach
  (:data:`FIELD_REACH`) and, on an EEG head, beyond the outline its electrodes draw (:data:`FIELD_OUTLINE`). The
  weights are worked out once per surface and sensor layout; the page spreads each map's
  values with them (:func:`spread` is the same arithmetic, for the tests).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from meg_qc.report import geometry as G

#: An EEG electrode's sphere radius (m), as BIDS Manager draws them.
ELECTRODE_RADIUS = 0.004
#: How an electrode's sphere is shaded: smooth and lit from above and in front, so it reads as round.
SPHERE_SHADING = {"flatshading": False, "lightposition": {"x": 1000, "y": 600, "z": 2000},
                  "lighting": {"ambient": 0.45, "diffuse": 0.75, "specular": 0.35, "roughness": 0.35, "fresnel": 0.15}}
#: How the average head is shaded (an EEG map's, plain or carrying the measure, and a MEG map's, one look): smooth and
#: lit softly from above, level from side to side (plotly's own light comes from one side of the scene, which left
#: the other half of a head turned toward the reader dark), so the measure's colors read as they are from every side.
HEAD_SHADING = {"flatshading": False, "lightposition": {"x": 0, "y": 600, "z": 2000},
                "lighting": {"ambient": 0.65, "diffuse": 0.45, "specular": 0.05, "roughness": 0.9}}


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


# ----------------------------------------------------------------------------------- a measure over a surface

#: The sensors each surface vertex takes its value from, and the weights' width as a share of the sensors' spacing
#: (BIDS Manager's ``FIELD_NEIGHBOURS`` and ``FIELD_WIDTH``).
FIELD_NEIGHBORS = 8
FIELD_WIDTH = 0.7
#: How far beyond the sensors a field is painted (G1), in the sensors' spacing (the median distance from each to its
#: nearest): in full where the nearest sensor is at most the first share away, the surface's own color from the
#: second, a smooth step between. MNE's topographic maps mask a field half a sensor distance beyond the sensors'
#: outline (``extrapolate="local"``), with a hard edge; BIDS Manager's EEG head is a cap that ends just under the
#: lowest electrodes. Inside a cap no point is farther than about 0.6 of the spacing from an electrode (the middle of
#: a gap in a square grid is 0.71 of it from four), so the field covers the cap whole and ends about one spacing
#: beyond its edge.
FIELD_REACH = (0.7, 1.2)
#: On an EEG head the field also ends beyond the outline its electrodes draw around themselves (their convex hull seen
#: from the head's center, projected about their middle direction as a topographic map projects them: MNE's mask,
#: which ends half a spacing beyond it): in full up to the first share of the spacing beyond it (so an electrode on
#: the outline has its field all around it), the surface's own color from the second. A sparse cap (19 electrodes,
#: 60 to 70 mm apart) otherwise painted the face: a spacing below Fp1 and Fp2 is the eyes.
FIELD_OUTLINE = (0.15, 0.45)


def field_weights(vertices, positions, center=None) -> dict:
    """What the page paints a field over a surface with, worked out once per surface and sensor layout (a shared
    value): each vertex's :data:`FIELD_NEIGHBORS` nearest sensors (``index``, one row per vertex) and their Gaussian
    weights (``weight``: BIDS Manager's ``FieldSpread``: a width a share of the sensors' spacing, relative to the
    nearest, so a vertex far from every sensor still takes a mean, and no bullseye at a sensor), and how much of the
    field shows at the vertex (``reach``: 1 to 0 by :data:`FIELD_REACH`; with the head's ``center``, also 0 beyond the
    sensors' outline: :data:`FIELD_OUTLINE`)."""
    from scipy.spatial import cKDTree

    p = np.asarray(positions, float).reshape(-1, 3)
    k = min(FIELD_NEIGHBORS, len(p))
    spacing = G.spacing_of(p)
    width = FIELD_WIDTH * spacing
    dist, idx = cKDTree(p).query(np.asarray(vertices, float), k=k)
    dist, idx = np.asarray(dist, float).reshape(-1, k), np.asarray(idx).reshape(-1, k)
    weights = np.maximum(np.exp(-((dist - dist[:, :1]) / width) ** 2 - (dist[:, :1] / (4 * width)) ** 2), 1e-12)
    near, far = FIELD_REACH
    t = np.clip((dist[:, 0] / spacing - near) / (far - near), 0.0, 1.0)
    reach = 1.0 - t * t * (3.0 - 2.0 * t)
    if center is not None:
        reach = np.minimum(reach, outline_reach(vertices, p, center, spacing))
    return {"k": int(k), "index": idx.astype(np.int32), "weight": weights.astype(np.float32),
            "reach": reach.astype(np.float32)}


def outline_reach(vertices, positions, center, spacing: float) -> np.ndarray:
    """How much of a field shows at each vertex by the sensors' outline (:data:`FIELD_OUTLINE`): 1 inside it and up
    to the first share of the spacing beyond it, 0 from the second, a smooth step between; every vertex 1 when the
    sensors draw no outline."""
    from scipy.spatial import ConvexHull, QhullError

    c = np.asarray(center, float)
    p, v = np.asarray(positions, float).reshape(-1, 3), np.asarray(vertices, float).reshape(-1, 3)
    axis = _unit(_unit(p - c).mean(axis=0)[None])[0]
    pe, pv = _flat(_unit(p - c), axis), _flat(_unit(v - c), axis)
    try:
        lines = ConvexHull(pe).equations
    except (QhullError, ValueError):
        return np.ones(len(v))
    beyond = np.maximum((pv @ lines[:, :2].T + lines[:, 2]).max(axis=1), 0.0) * np.median(np.linalg.norm(p - c, axis=1))
    near, far = FIELD_OUTLINE
    t = np.clip((beyond / spacing - near) / (far - near), 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _unit(d: np.ndarray) -> np.ndarray:
    return d / np.where(np.linalg.norm(d, axis=1, keepdims=True) > 0, np.linalg.norm(d, axis=1, keepdims=True), 1.0)


def _flat(u: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Unit directions in the plane of a topographic map about ``axis`` (the angle from it, in radians, as the
    distance from the middle: the azimuthal equidistant projection)."""
    e1 = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    theta = np.arccos(np.clip(u @ axis, -1.0, 1.0))
    phi = np.arctan2(u @ e2, u @ e1)
    return np.column_stack([theta * np.cos(phi), theta * np.sin(phi)])


def spread(weights: dict, values) -> np.ndarray | None:
    """The field at each vertex (what the page computes, core.js ``M.field``): the mean of its nearest sensors with a
    value by their weights; a vertex whose nearest sensors all lack one takes the mean of every sensor's value (as BIDS
    Manager's ``FieldSpread.spread``). None when no sensor has a value."""
    v = np.asarray(values, float).reshape(-1)
    if not np.isfinite(v).any():
        return None
    near = v[weights["index"]]
    known = np.isfinite(near)
    w = np.where(known, weights["weight"].astype(float), 0.0)
    total = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (w * np.where(known, near, 0.0)).sum(axis=1) / total
    out[total <= 0] = float(np.nanmean(v))
    return out


__all__ = ["ELECTRODE_RADIUS", "FIELD_NEIGHBORS", "FIELD_OUTLINE", "FIELD_WIDTH", "HEAD_SHADING", "FIELD_REACH", "RIM",
           "SPHERE_SHADING", "field_weights", "outline_reach", "icosphere", "spread", "sensor_meshes", "sensor_rims", "sphere_owners", "sphere_vertices", "surface_distances"]
