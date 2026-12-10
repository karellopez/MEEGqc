"""Where the average head goes under an EEG recording's electrodes (M3.3c2m, the user's request of 2026-12-08: the
electrodes "accurate in the head, not close to the eyes, ears or even in the forehead").

fsaverage's head (MNE's average head, :func:`meg_qc.report.geometry.generic_head`) is placed by ANATOMY, never by
sliding it until the electrodes touch its scalp (a cap so slid sat with its lowest ring at the eyes and the ear
openings). In this order:

* **Fiducials** (:func:`place_by_fiducials`): a recording's nasion and ears define its head frame as fsaverage's
  define fsaverage's, so fsaverage's fiducials go on the recording's exactly (a scale across and one front to back,
  and the small shift and shear a nasion not straight in front of the ears' middle asks for), so the drawn nasion
  and ears are the recorded ones; up, the mean of the two scales, adjusted only within :data:`FIDUCIAL_RESIDUAL` of
  it so the electrodes reach the scalp. No turn, no sliding. Fiducials that the electrodes' own names
  contradict (an EEGLAB sphere's, drawn at the equator of its electrodes) are not believed.
* **Names** (:func:`place_by_names`): each electrode with a 10-05 name has its place on fsaverage (MNE's
  ``standard_1005``, which lies on fsaverage's scalp in its head frame); an electrode of a cap numbered by banks
  (BioSemi A1 to D32, EGI E1 to E129) has its cap's place (MNE's template of that cap, matched by names: a
  spherical cap carried onto fsaverage by a thin-plate warp of the same sphere's 10-20 cap, BioSemi 64, onto
  ``standard_1005``; EGI's own head by its fiducials). The recording's cap is then turned, moved and scaled along
  each axis (:data:`SCALE_BOUNDS`) onto those places by least squares: the recording's frame may be any (a sphere's
  center, a cap turned by its shape), so it is turned and moved; its size is the head's; it is never warped, so the
  cap keeps its own shape. A cap whose electrodes do not sit where their names say (:data:`NAMES_LIMIT`) is not
  placed.
* Otherwise no head: the electrodes are drawn alone and the figure says why (:data:`WHY_ALONE`).

A MEG recording's average head inside the helmet is placed by its fiducials the same way (:func:`meg_head`), its
height fitted to the digitized head-shape points.

Each EEG electrode is then drawn on the scalp: along the line from the head's center (fsaverage's head frame origin,
between the ears), :data:`ABOVE_SCALP` above it (:func:`on_scalp`). How far each was from the scalp before is kept
(``distances``). An electrode farther than :data:`OFF_SCALP` from the scalp is not on the head (an ECG electrode on
the chest, an EOG pair digitized off the head): it is drawn where it was recorded, and the figure says so. :func:`rule_check` measures a placement by the 10-20 rule (the vertex, the equator, the eyes and
the ear openings): the tests and the step's record use it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from meg_qc.report import geometry as G

#: Each electrode's center this far above the drawn scalp (m): half its sphere's radius (4 mm), so three quarters of
#: it show on the head.
ABOVE_SCALP = 0.002
#: The fewest electrodes a head is placed under.
MIN_ELECTRODES = 8
#: The fewest electrodes with a place of their own (a 10-05 name, or a cap's) that place a head by names.
MIN_ANCHORS = 8
#: How far the height's scale may be adjusted (a share of it) so the electrodes reach the scalp, the fiducials kept.
FIDUCIAL_RESIDUAL = 0.10
#: The scales a cap placed by names may take (an adult head's size, a child's to a large adult's, against
#: fsaverage's).
SCALE_BOUNDS = (0.8, 1.25)
#: A cap is placed by names only when its electrodes sit this close to their places (the median, m), and fiducials
#: are believed only when, placed by them, the electrodes with a place sit within :data:`FIDUCIALS_LIMIT` of it.
NAMES_LIMIT = 0.015
FIDUCIALS_LIMIT = 0.02
#: Why a recording's electrodes are drawn alone, by the reason :func:`place_head` gives.
WHY_ALONE = {
    "few": "The electrodes alone: {n} placed electrodes are too few to place the average head under them.",
    "unknown": ("The electrodes alone: the recording gives no landmarks (nasion and ears), its electrodes have no "
                "10-20 names and its cap is not one whose layout MNE ships, so where it sits on a head is not "
                "known."),
    "misfit": ("The electrodes alone: the electrodes do not sit where their 10-20 names place them on a head, so "
               "where the cap sits on a head is not known."),
    "custom": ("The electrodes alone: the cap's electrodes are not where the layout MNE ships under their names puts "
               "them (a cap of its own layout), and the recording gives no landmarks (nasion and ears), so where the "
               "cap sits on a head is not known."),
}
#: The ear and mastoid electrodes, which the rule lets sit by the ears (lower case; 10-20's A1 and A2 are earlobes).
EAR_ELECTRODES = frozenset({"a1", "a2", "m1", "m2", "tp9", "tp10", "ft9", "ft10", "p9", "p10", "lm", "rm", "t9",
                            "t10"})
#: Fiducials of a sphere: a nasion this close to as far from the ears' middle as each ear (the three on one circle
#: about the origin, the ratio 0.5) are a spherical template's landmarks, not a head's (a head's nasion is 0.58 to
#: 0.78 of the distance between its ears away from their middle: every dataset of the test data).
SPHERE_FIDUCIALS = 0.52
#: Electrodes whose distances to the center of their sphere spread less than this share of its radius lie on a sphere:
#: a template's idealized cap, not one measured on a head (a head's spread by 5 to 9 percent: every cap measured or
#: drawn on a head that MNE ships).
ON_A_SPHERE = 0.005
#: A cap's electrode stands for a 10-20 place (the vertex, the equator) when its own place is this close to it (m).
EQUIVALENT = 0.010
#: An electrode farther than this from the placed head's scalp (m) is not on the head and is drawn where it was
#: recorded. A head's own scalp lies within 15 mm of the average head placed by its fiducials (the digitized head
#: points' 90th percentile in every MEG dataset of the test data) and a cap's electrodes 5 to 10 mm above it; the
#: electrodes of the test data measured on a head lie within 29 mm, those that are not (an ECG electrode on the chest,
#: EOG electrodes) 35 mm and more away.
OFF_SCALP = 0.030


def caps() -> List[str]:
    """Every montage MNE ships (a newer MNE's too), which a cap is matched against by its electrodes' names."""
    import mne

    return list(mne.channels.get_builtin_montages())


@lru_cache(maxsize=None)
def montage(name: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """MNE's built-in montage ``name`` in the head frame its fiducials define: (positions by name, the fiducials
    NAS, LPA, RPA), in meters."""
    import warnings

    import mne
    from mne.channels.montage import transform_to_head

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pos = transform_to_head(mne.channels.make_standard_montage(name)).get_positions()
    marks = {"NAS": pos["nasion"], "LPA": pos["lpa"], "RPA": pos["rpa"]}
    return ({k: np.asarray(v, float) for k, v in pos["ch_pos"].items()},
            {k: np.asarray(v, float) for k, v in marks.items()})


def ten_twenty() -> Dict[str, np.ndarray]:
    """Every 10-05 place on fsaverage's scalp (MNE's ``standard_1005``, head frame, m), by its lower-case name."""
    return {k.lower(): v for k, v in montage("standard_1005")[0].items()}


def fsaverage_marks() -> Dict[str, np.ndarray]:
    """fsaverage's fiducials in its head frame (m): ``standard_1005``'s, which are fsaverage's."""
    return montage("standard_1005")[1]


@lru_cache(maxsize=1)
def sphere_warp():
    """MNE's spherical caps (BioSemi's, Easycap's: one sphere and one frame) carried onto fsaverage: a thin-plate
    warp of BioSemi 64's 10-20 electrodes onto their ``standard_1005`` places (a sphere's equator is not a head's)."""
    from scipy.interpolate import RBFInterpolator

    cap, places = montage("biosemi64")[0], ten_twenty()
    names = [n for n in cap if n.lower() in places]
    return RBFInterpolator(np.array([cap[n] for n in names]), np.array([places[n.lower()] for n in names]),
                           kernel="thin_plate_spline")


def axis_scales(src: Dict[str, np.ndarray], dst: Dict[str, np.ndarray]) -> np.ndarray:
    """The scales along x, y and z that take fiducials ``src`` to ``dst``: between the ears, from their middle to the
    nasion, and up their mean (no fiducial says how tall a head is)."""
    def ears(m):
        return float(np.linalg.norm(m["RPA"] - m["LPA"]))

    def nose(m):
        return float(np.linalg.norm(m["NAS"] - (m["RPA"] + m["LPA"]) / 2))
    sx, sy = ears(dst) / ears(src), nose(dst) / nose(src)
    return np.array([sx, sy, (sx + sy) / 2])


def _caps_of(names: Sequence[str]) -> List[str]:
    """The caps MNE ships that name most of ``names`` (several when they name as many: the recording's positions
    decide among them, :func:`_place`); none when none names half."""
    hits = {cap: sum(n in montage(cap)[0] for n in names) for cap in caps()}
    best = max(hits.values(), default=0)
    return [cap for cap, got in hits.items() if got == best] if best and best >= len(names) / 2 else []


def places_of(names: Sequence[str], cap: Optional[str] = None) -> Tuple[Dict[str, np.ndarray], str]:
    """Each electrode's place on fsaverage that its name gives (head frame, m), and how: a 10-05 name's place; else (a
    cap numbered by banks, never read as 10-20 names: its A1 is not the earlobe; or numbered, or named by a maker)
    its cap's place (``cap``, else the first of :func:`_caps_of`), the cap's template carried onto fsaverage
    (:func:`sphere_warp` for one of MNE's spherical caps, its own fiducials for one drawn on a head). ({}, "") when no
    name gives a place."""
    from meg_qc.calculation.positions import bank_named

    if not bank_named(names):
        places = ten_twenty()
        named = {n: places[n.lower()] for n in names if n.lower() in places}
        if len(named) >= MIN_ANCHORS:
            return named, "10-20 names"
    cap = cap or next(iter(_caps_of(names)), None)
    return (_cap_places(names, cap), f"the {cap} cap's layout") if cap else ({}, "")


def _cap_places(names: Sequence[str], cap: str) -> Dict[str, np.ndarray]:
    """The places a cap's template gives its electrodes on fsaverage: a spherical cap (BioSemi's, Easycap's frame) by
    :func:`sphere_warp`, one drawn on a head by its fiducials."""
    pos, marks = montage(cap)
    named = [n for n in names if n in pos]
    p = np.array([pos[n] for n in named])
    if all(np.allclose(marks[k], montage("biosemi64")[1][k], atol=1e-3) for k in marks):
        return dict(zip(named, sphere_warp()(p)))
    return dict(zip(named, p * axis_scales(marks, fsaverage_marks())))


def sphere_fiducials(marks: Dict[str, np.ndarray]) -> bool:
    """True for fiducials drawn on a sphere with its electrodes (:data:`SPHERE_FIDUCIALS`), not a head's."""
    ears = float(np.linalg.norm(marks["RPA"] - marks["LPA"]))
    nose = float(np.linalg.norm(marks["NAS"] - (marks["RPA"] + marks["LPA"]) / 2))
    return ears > 0 and nose / ears < SPHERE_FIDUCIALS


def on_a_sphere(e: np.ndarray) -> bool:
    """True for electrodes on a sphere (:data:`ON_A_SPHERE`): a template's idealized cap."""
    from meg_qc.calculation.positions import sphere_center

    if len(e) < 4:
        return False
    r = np.linalg.norm(e - sphere_center(e), axis=1)
    return float(np.std(r)) < ON_A_SPHERE * float(np.mean(r))


@dataclass
class HeadPlacement:
    """fsaverage's head placed under a recording's electrodes: its vertices and triangles (the recording's head frame,
    m), the transform from fsaverage's frame (``matrix`` times a point, plus ``shift``), how it was placed
    (``how``: "fiducials" or the places' words), each electrode where it is drawn (``drawn``, on the scalp) and its
    distance to the scalp before (``distances``, m), the fiducials' fate (``note``)."""

    vertices: np.ndarray
    triangles: np.ndarray
    matrix: np.ndarray
    shift: np.ndarray
    how: str
    names: List[str]
    drawn: np.ndarray
    distances: np.ndarray
    note: str = ""
    places: Dict[str, np.ndarray] = field(default_factory=dict)
    #: The electrodes lie on a sphere (a template's cap) and are drawn at their places.
    on_sphere: bool = False
    #: The electrodes farther than :data:`OFF_SCALP` from the scalp, drawn where they were recorded.
    off_scalp: List[str] = field(default_factory=list)

    def apply(self, points) -> np.ndarray:
        """Points of fsaverage's head frame in the recording's."""
        return np.asarray(points, float).reshape(-1, 3) @ self.matrix.T + self.shift


def fiducials(digitization) -> Dict[str, np.ndarray]:
    """The anatomical landmarks (NAS, LPA, RPA) a Digitization table holds, by name (head frame, m)."""
    if digitization is None or digitization.empty:
        return {}
    rows = digitization[digitization["kind"].astype(str) == "landmark"]
    out = {}
    for _i, r in rows.iterrows():
        p = np.array([G._float(r[c]) for c in "xyz"])
        if np.all(np.isfinite(p)):
            out[str(r["name"])] = p
    return out


#: The placements made, by electrodes and fiducials (a dataset's recordings share a cap): one each.
_PLACED: dict = {}


def place_head(names: Sequence[str], electrodes, marks: Dict[str, np.ndarray]) -> Tuple[Optional[HeadPlacement], str]:
    """fsaverage's head under the electrodes (see the module's text): (the placement, "") or (None, the reason, a
    key of :data:`WHY_ALONE`)."""
    e = np.asarray(electrodes, float).reshape(-1, 3)
    key = (tuple(names), np.round(e, 5).tobytes(), tuple(sorted((k, np.round(v, 5).tobytes()) for k, v in marks.items())))
    if key not in _PLACED:
        _PLACED[key] = _place(list(names), e, marks)
    return _PLACED[key]


def _place(names: List[str], e: np.ndarray, marks: Dict[str, np.ndarray]):
    if len(e) < MIN_ELECTRODES:
        return None, "few"
    places, how = _best_places(names, e)
    anchors = [k for k, n in enumerate(names) if n in places]
    placed, note = _by_fiducials(names, e, marks, places, how, anchors)
    if placed is not None:
        return placed, ""
    if len(anchors) < MIN_ANCHORS:
        return None, "unknown"
    matrix, shift = place_by_names(np.array([places[names[k]] for k in anchors]), e[anchors])
    if _misfit(matrix, shift, names, e, places, anchors) > NAMES_LIMIT:
        return None, "custom" if how.startswith("the ") else "misfit"
    out = _placed(names, e, matrix, shift, how, places, anchors if on_a_sphere(e) else None)
    out.note = note
    return out, ""


def _by_fiducials(names, e, marks, places, how, anchors):
    """The placement by the recording's fiducials, or None and why they are not used ("" without fiducials). Only
    10-20 names can say the fiducials are not the head's (a cap matched by numbered names, EEG001 and the like, says
    nothing about where a head is)."""
    if not {"NAS", "LPA", "RPA"} <= set(marks):
        return None, ""
    if sphere_fiducials(marks):
        return None, ("The recording's fiducials are not used: they lie on one circle with its electrodes (a spherical "
                      "template's landmarks), not on a head.")
    matrix, shift = place_by_fiducials(e, marks)
    named = anchors if how == "10-20 names" else []
    miss = _misfit(matrix, shift, names, e, places, named)
    if len(named) < MIN_ANCHORS or miss <= FIDUCIALS_LIMIT:
        return _placed(names, e, matrix, shift, "fiducials", places), ""
    return None, (f"The recording's fiducials are not used: its electrodes' names place it {miss * 1000:.0f} mm away "
                  "from them (a template's landmarks, not the head's).")


def _best_places(names: List[str], e: np.ndarray):
    """:func:`places_of` the electrodes; when several of MNE's caps name them alike (EGI's 256 and GSN's), the one
    whose layout their positions fit best."""
    places, how = places_of(names)
    tied = _caps_of(names) if how.startswith("the ") else []
    if len(tied) < 2:
        return places, how
    fits = []
    for cap in tied:
        p, h = places_of(names, cap)
        k = [i for i, n in enumerate(names) if n in p]
        if len(k) >= MIN_ANCHORS:
            m, t = place_by_names(np.array([p[names[i]] for i in k]), e[k])
            fits.append((_misfit(m, t, names, e, p, k), p, h))
    return min(fits, key=lambda f: f[0])[1:] if fits else (places, how)


def _misfit(matrix, shift, names, e, places, anchors) -> float:
    """The median distance between the electrodes with a place and that place, placed by ``matrix`` and ``shift``."""
    if not anchors:
        return 0.0
    p = np.array([places[names[k]] for k in anchors]) @ matrix.T + shift
    return float(np.median(np.linalg.norm(p - e[anchors], axis=1)))


def place_by_fiducials(e: np.ndarray, marks: Dict[str, np.ndarray], above: float = ABOVE_SCALP
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """fsaverage's fiducials onto the recording's exactly, across and front to back (the plane's map that takes the
    three onto the three: a scale for each axis, and the small shift and shear a nasion not straight in front of the
    ears' middle asks for), so the drawn nasion and ears are the recorded ones; up (no fiducial says how tall a head
    is) the mean of the two scales, adjusted within :data:`FIDUCIAL_RESIDUAL` of it so the electrodes ``e`` reach
    the scalp, their centers ``above`` it (digitized head points: on it; along lines from the head frame's origin,
    least squares, robust): (matrix, shift)."""
    from scipy.optimize import least_squares

    src, dst = fsaverage_marks(), marks
    keys = ("NAS", "LPA", "RPA")
    a = np.array([[src[k][0], src[k][1], 1.0] for k in keys])
    plane = np.linalg.solve(a, np.array([[dst[k][0], dst[k][1]] for k in keys]))      # rows: x, y, 1
    start = axis_scales(src, dst)[2]
    matrix = np.eye(3)
    matrix[:2, :2] = plane[:2].T
    shift = np.r_[plane[2], 0.0]
    if len(e):
        rr, tris = G.generic_head()
        r = np.linalg.norm(e - shift, axis=1)
        dirs = (e - shift) / np.where(r > 0, r, 1.0)[:, None]

        def residuals(z):
            m = matrix.copy()
            m[2, 2] = z[0]
            return r - crossing(shift, dirs, rr @ m.T + shift, tris) - above
        lo, hi = start * (1 - FIDUCIAL_RESIDUAL), start * (1 + FIDUCIAL_RESIDUAL)
        start = least_squares(residuals, [start], bounds=([lo], [hi]), loss="soft_l1", f_scale=0.005).x[0]
    matrix[2, 2] = start
    return matrix, shift


def meg_head(digitization) -> Tuple[np.ndarray, np.ndarray]:
    """Where the average head goes inside a MEG recording's helmet (matrix, shift): by the recording's fiducials
    (:func:`place_by_fiducials`: the drawn nasion and ears the digitized ones), its height fitted to the digitized
    head-shape points (or, with fewer than ten, the EEG electrodes); without fiducials, scaled as a whole to the
    recording's head (:func:`meg_qc.report.geometry.head_scale`)."""
    marks = fiducials(digitization)
    if not {"NAS", "LPA", "RPA"} <= set(marks):
        return np.eye(3) * G.head_scale(digitization), np.zeros(3)
    kinds = digitization["kind"].astype(str)
    for kind, above in (("head_shape", 0.0), ("electrode", ABOVE_SCALP)):
        rows = digitization[kinds == kind][["x", "y", "z"]].apply(lambda c: c.astype(float)).to_numpy()
        rows = rows[np.isfinite(rows).all(axis=1)]
        if len(rows) >= 10:
            return place_by_fiducials(rows, marks, above)
    return place_by_fiducials(np.zeros((0, 3)), marks)


def place_by_names(places: np.ndarray, at: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The turn, the scales along fsaverage's axes (:data:`SCALE_BOUNDS`) and the shift that carry ``places``
    (fsaverage's frame) onto the electrodes ``at`` (least squares, robust: a mislabeled electrode pulls little):
    (matrix, shift)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    def residuals(x):
        return (Rotation.from_rotvec(x[:3]).apply(places * x[3:6]) + x[6:] - at).ravel()
    lo = np.r_[[-np.pi] * 3, [SCALE_BOUNDS[0]] * 3, [-0.3] * 3]
    hi = np.r_[[np.pi] * 3, [SCALE_BOUNDS[1]] * 3, [0.3] * 3]
    x0 = np.r_[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, at.mean(axis=0) - places.mean(axis=0)]
    x = least_squares(residuals, np.clip(x0, lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=0.01).x
    return Rotation.from_rotvec(x[:3]).as_matrix() @ np.diag(x[3:6]), x[6:]


def _placed(names, e, matrix, shift, how, places, sphere_anchors=None) -> HeadPlacement:
    """The placement: the head's vertices, each electrode drawn on the scalp and its distance to it before. A cap on a
    sphere (``sphere_anchors``: its electrodes with a place) is a template's, not a measured one, so its electrodes are
    drawn at their places: a thin-plate warp of the sphere onto the places (exact at each), on the placed head."""
    from scipy.interpolate import RBFInterpolator

    from meg_qc.report.head3d import surface_distances

    rr, tris = G.generic_head()
    vertices = rr @ matrix.T + shift
    at = e
    if sphere_anchors is not None:
        warp = RBFInterpolator(e[sphere_anchors], np.array([places[names[k]] for k in sphere_anchors]),
                               kernel="thin_plate_spline")
        at = warp(e) @ matrix.T + shift
    drawn, distances = on_scalp(at, shift, vertices, tris), surface_distances(e, vertices, tris)
    off = (distances > OFF_SCALP) & (sphere_anchors is None)
    drawn[off] = e[off]
    out = HeadPlacement(vertices, tris, matrix, shift, how, list(names), drawn, distances, places=places,
                        on_sphere=sphere_anchors is not None, off_scalp=[n for n, o in zip(names, off) if o])
    return out


def on_scalp(points, center, vertices: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Each point moved along the line from ``center`` to :data:`ABOVE_SCALP` above the scalp (the line's farthest
    crossing of it)."""
    p = np.asarray(points, float).reshape(-1, 3)
    d = p - center
    r = np.linalg.norm(d, axis=1)
    dirs = d / np.where(r > 0, r, 1.0)[:, None]
    return center + dirs * (crossing(center, dirs, vertices, tris) + ABOVE_SCALP)[:, None]


def crossing(origin, dirs: np.ndarray, vertices: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Along each unit direction from ``origin``, the distance to the mesh's farthest crossing (Moller-Trumbore); 0
    where a line crosses nothing."""
    v0 = vertices[tris[:, 0]] - origin
    e1 = vertices[tris[:, 1]] - vertices[tris[:, 0]]
    e2 = vertices[tris[:, 2]] - vertices[tris[:, 0]]
    p = np.cross(dirs[:, None, :], e2[None, :, :])
    det = np.einsum("mk,nmk->nm", e1, p)
    ok = np.abs(det) > 1e-15
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = -v0
    u = np.einsum("mk,nmk->nm", s, p) * inv
    q = np.cross(s, e1)
    w = (dirs @ q.T) * inv
    t = np.einsum("mk,mk->m", e2, q)[None, :] * inv
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0)
    return np.where(hit, t, 0.0).max(axis=1)


def placed_words(p: HeadPlacement) -> str:
    """The 3-D view's sentence: how the average head was placed (and why the recording's fiducials were not used)."""
    how = {"fiducials": "by the recording's fiducials (the nasion and the ears)",
           "10-20 names": "by its electrodes' 10-20 names"}.get(p.how, f"by {p.how}, matched by its electrodes' names")
    where = ("; its electrodes lie on a sphere (a template's cap, not measured on a head), so each is drawn at its "
             "place on the scalp" if p.on_sphere else "; each electrode is drawn on its scalp")
    if len(p.off_scalp) == len(p.names):
        where = ""
    return " ".join(x for x in (f"The average head (fsaverage, MNE's) is placed {how}{where}.", _off_words(p),
                                p.note) if x)


def _off_words(p: HeadPlacement) -> str:
    """The sentence on the electrodes drawn off the head ("" for none)."""
    mm = sorted(round(float(d) * 1000) for n, d in zip(p.names, p.distances) if n in p.off_scalp)
    if not mm:
        return ""
    then = ("; the values are painted on the scalp from the electrodes on it" if len(mm) < len(p.names) else
            ", each colored by its value")
    if len(mm) == 1:
        return f"{p.off_scalp[0]} lies {mm[0]} mm from the scalp, not on the head: it is drawn where it was recorded{then}."
    span = f"{mm[0]} mm" if mm[0] == mm[-1] else f"{mm[0]} to {mm[-1]} mm"
    return f"{len(mm)} electrodes lie {span} from the scalp, not on the head: they are drawn where they were recorded{then}."


# ----------------------------------------------------------------------------------- the 10-20 rule

#: Where fsaverage's eyes are looked for: the frontmost scalp point at these heights and sides (head frame, m;
#: the pupils 64 mm apart, 10 mm under the nasion).
EYE_LINE = (0.032, -0.010)
#: The 10-20 equator, by the places a cap may have there.
EQUATOR = (("Fpz", ("Fpz", "Fp1", "Fp2")), ("T7", ("T7", "T3")), ("Oz", ("Oz", "O1", "O2")), ("T8", ("T8", "T4")))


@lru_cache(maxsize=1)
def fsaverage_eyes() -> np.ndarray:
    """fsaverage's eyes (:data:`EYE_LINE`): the scalp's frontmost points on lines from behind the head (m)."""
    rr, tris = G.generic_head()
    x, z = EYE_LINE
    return np.array([[sx, -0.2 + crossing(np.array([sx, -0.2, z]), np.array([[0.0, 1.0, 0.0]]), rr, tris)[0], z]
                     for sx in (-x, x)])


def rule_check(p: HeadPlacement) -> dict:
    """The placement by the 10-20 rule: the vertex electrode's and the equator electrodes' distances to their places
    on the drawn scalp (fsaverage's 10-05 places carried with the head and put on its scalp as the electrodes are),
    each also to its own place (a cap's electrode standing for a 10-20 place: :func:`_rule_place`); every electrode
    within 15 mm of the eyes or the ear openings but the ear and mastoid electrodes and those whose own place is there
    (a net's face and ear electrodes: its layout puts them there) (name, mm); and the electrodes' distances to the
    scalp before they were put on it (median, 90th percentile, max, mm)."""
    center = p.shift

    def on(points):
        return on_scalp(p.apply(points), center, p.vertices, p.triangles)
    drawn = dict(zip(p.names, p.drawn))
    out = {"how": p.how, "vertex": _rule_place(p, "Cz", ("Cz",), drawn, on)}
    out["equator"] = [_rule_place(p, target, alts, drawn, on) for target, alts in EQUATOR]
    near = []
    for n, at in drawn.items():
        d = _near_face(on, at)
        own = _own_place(p, n)
        by_design = own is not None and _near_face(on, on(own[None])[0]) < 15 + BY_DESIGN_PLAY
        if d < 15 and n.lower() not in EAR_ELECTRODES and not by_design:
            near.append((n, round(d, 1)))
    out["near_eyes_or_ears"] = near
    d = p.distances * 1000
    out["scalp_mm"] = [round(float(np.median(d)), 2), round(float(np.percentile(d, 90)), 2), round(float(d.max()), 2)]
    return out


#: An electrode is by the face by its layout's design when its own place is within 15 mm of the eyes or the ear
#: openings, with this much play for the scalp it is drawn on (mm).
BY_DESIGN_PLAY = 3.0


def _own_place(p: HeadPlacement, name: str) -> Optional[np.ndarray]:
    """An electrode's own place on fsaverage: the one its placement gave it, else its 10-05 name's, else the place a
    montage MNE ships gives that name (an electrode beyond the 10-05 names: N1, iT3)."""
    own = p.places.get(name)
    if own is None and not p.how.startswith("the "):
        own = ten_twenty().get(name.lower())
    if own is None:
        holder = next((c for c in caps() if name in montage(c)[0]), None)
        own = places_of([name], holder)[0].get(name) if holder else None
    return None if own is None else np.asarray(own, float)


def _near_face(on, at) -> float:
    """How far a point is from the nearest of fsaverage's eyes and ear openings (``on`` puts them where the point's
    head has them), mm."""
    marks = fsaverage_marks()
    spots = on(np.vstack([fsaverage_eyes(), [marks["LPA"], marks["RPA"]]]))
    return float(np.linalg.norm(spots - np.asarray(at, float), axis=1).min()) * 1000


def _rule_place(p: HeadPlacement, target: str, alts, drawn: dict, on) -> Optional[tuple]:
    """(target, the electrode at it, its distance to the target's place on the drawn scalp, its distance to its own
    place there, mm): the electrode named for it (a 10-20 cap), else the electrode whose own place is within
    :data:`EQUIVALENT` of it (a cap's equivalent); None when the cap has none."""
    places = ten_twenty()
    named = {n.lower(): n for n in p.names}
    pick = next((named[a.lower()] for a in alts if a.lower() in named and not p.how.startswith("the ")), None)
    if pick is None and p.places:
        near = min(p.places, key=lambda k: float(np.linalg.norm(p.places[k] - places[target.lower()])))
        if np.linalg.norm(p.places[near] - places[target.lower()]) <= EQUIVALENT:
            pick = near
    if pick is None:
        return None
    own = p.places.get(pick, places.get(pick.lower()))
    to_target = float(np.linalg.norm(on(places[target.lower()][None])[0] - drawn[pick])) * 1000
    to_own = float(np.linalg.norm(on(own[None])[0] - drawn[pick])) * 1000 if own is not None else float("nan")
    return target, pick, round(to_target, 1), round(to_own, 1)


__all__ = ["ABOVE_SCALP", "BY_DESIGN_PLAY", "EAR_ELECTRODES", "EQUATOR", "EQUIVALENT", "FIDUCIALS_LIMIT",
           "FIDUCIAL_RESIDUAL", "MIN_ANCHORS", "MIN_ELECTRODES", "NAMES_LIMIT", "OFF_SCALP", "ON_A_SPHERE",
           "SCALE_BOUNDS", "SPHERE_FIDUCIALS", "WHY_ALONE", "HeadPlacement", "axis_scales", "caps", "crossing",
           "fiducials", "fsaverage_eyes", "fsaverage_marks", "meg_head", "montage", "on_a_sphere", "on_scalp",
           "place_by_fiducials", "place_by_names", "place_head", "placed_words", "places_of", "rule_check",
           "sphere_fiducials", "sphere_warp", "ten_twenty"]
