"""A closed surface cut by a plane (M3.3c2, L3): the average head ends on a straight, closed cut under its neck
(:func:`meg_qc.report.geometry.generic_head`), where fsaverage's own surface ends in a few large, uneven triangles.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def cut_surface(rr, tris, point, normal) -> Tuple[np.ndarray, np.ndarray]:
    """A closed surface cut by the plane through ``point`` across ``normal``: what lies on the normal's side kept, each
    triangle the plane crosses cut along it (the edge the plane's straight line, not the triangles' teeth), and the
    opening closed by a flat cap with vertices of its own (so the lighting keeps the edge sharp): vertices and
    triangles, in the surface's orientation."""
    rr = np.asarray(rr, float)
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    side = (rr - np.asarray(point, float)) @ normal
    side[np.abs(side) < 1e-12] = 1e-12
    verts, cut_at = [*rr], {}

    def on_plane(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key not in cut_at:
            verts.append(rr[i] + side[i] / (side[i] - side[j]) * (rr[j] - rr[i]))
            cut_at[key] = len(verts) - 1
        return cut_at[key]

    kept = []
    for tri in np.asarray(tris, int):
        kept += _cut_triangle(tri, side[tri] > 0, on_plane)
    return _capped(np.array(verts), np.array(kept, int), normal)


def _cut_triangle(tri, inside, on_plane) -> List[List[int]]:
    """A triangle's part on the kept side of the plane: itself, none, or one or two triangles ending on the plane
    (``on_plane(i, j)`` the vertex where edge i-j crosses it), in the triangle's own turning order."""
    n = int(inside.sum())
    if n in (0, 3):
        return [list(tri)] if n == 3 else []
    k = int(np.flatnonzero(inside if n == 1 else ~inside)[0])     # the vertex alone on its side
    a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
    ab, ac = on_plane(a, b), on_plane(a, c)
    return [[a, ab, ac]] if n == 1 else [[ab, b, c], [ab, c, ac]]


def _capped(verts: np.ndarray, tris: np.ndarray, normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The cut surface's unused vertices dropped and its opening closed: a fan from the middle of the opening's edge
    over each edge met once, turned against the surface's own (so the cap faces out, away from ``normal``)."""
    edges: Dict[Tuple[int, int], int] = {}
    for t in tris:
        for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            key = (min(i, j), max(i, j))
            edges[key] = edges.get(key, 0) + 1
    rim = [(j, i) for t in tris for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if edges[(min(i, j), max(i, j))] == 1]
    used = np.unique(tris)
    index = np.full(len(verts), -1)
    index[used] = np.arange(len(used))
    out_v, out_t = [verts[used]], [index[tris]]
    if rim:
        ring = np.unique(np.array(rim))
        copy = {v: len(used) + k for k, v in enumerate(ring)}
        middle = len(used) + len(ring)
        out_v += [verts[ring], verts[ring].mean(axis=0, keepdims=True)]
        out_t.append(np.array([[copy[i], copy[j], middle] for i, j in rim]))
    return np.vstack(out_v), np.vstack(out_t)


__all__ = ["cut_surface"]
