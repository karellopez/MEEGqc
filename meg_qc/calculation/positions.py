"""Where a recording's electrodes, sensors, head and landmarks are: the
recording's own digitization first, then what its BIDS dataset states
beside it, then a standard montage by the channels' names, else none, and
where each came from (step M3.4; the user's Face13 request).

A recording file is not the only place positions live. BIDS keeps them
beside it, and a reader that looks at the file alone places too few:

- ``*_electrodes.tsv`` with the ``*_coordsystem.json`` of its ``space``:
  where each EEG electrode is. A BioSemi or EGI cap's EDF holds no
  positions, and its names (A1..D32, E1..E129) are not 10-20 names, so the
  standard montage placed none of Face13's 128 or EEGEyeNet's 129.
- ``*_headshape.pos`` (CTF): the digitized head shape, the anatomical
  landmarks (``Nasion``/``LPA``/``RPA``, ``nasion``/``left``/``right``) and
  the head coils (``HPI-N``), in centimeters in the CTF frame.
- ``*_coordsystem.json``: ``AnatomicalLandmarkCoordinates``.

MNE's CTF reader names the head coils of the ``.hc`` file NAS, LPA and RPA
(cardinal points). Coils are often placed near the landmarks, not on them,
so here they are coils, and the landmarks are the dataset's, or none.

The reading of the dataset is BIDS Manager's (``bidsmgr/viz/data/positions.py``,
sensor maps round 5), ported: the coordinate system read and turned into
MNE's head frame (CapTrak and ElektaNeuromag are it; CTF by the recording's
own transform; EEGLAB and the other x-to-the-nose systems turned a quarter
about z, or placed by their landmarks; none stated: by the 10-20 names when
they sit where their names say, else by the cap's shape).

:func:`place_eeg` places an EEG recording's electrodes (the header step of
every reading of it); :func:`digitization` makes the recording's
Digitization table: landmarks, head coils, head-shape points, EEG
electrodes, MEG sensors with their orientation, the device-to-head
transform, each with where it came from, in MNE's head frame, in meters.

Qt-free.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

#: Meters per unit, as BIDS spells units.
SCALES = {"m": 1.0, "mm": 1e-3, "cm": 1e-2}
#: Coordinate systems whose axes ARE MNE's head frame (right, anterior,
#: superior, the origin between the preauricular points).
HEAD_FRAME_SYSTEMS = ("ElektaNeuromag", "CapTrak", "NeuromagElektaMEGIN")
#: Coordinate systems with x to the nose and y to the left ear (anterior,
#: left, superior): turned a quarter about z into the head frame.
ALS_SYSTEMS = ("CTF", "4DBti", "KitYokogawa", "ChietiItab", "EEGLAB", "EEGLAB-HJ")
#: How each landmark is spelled in a digitizer's file.
LANDMARK_NAMES = {
    "NAS": ("nas", "nasion", "nz", "fidnz"),
    "LPA": ("lpa", "left", "leftear", "fidt9", "al"),
    "RPA": ("rpa", "right", "rightear", "fidt10", "ar"),
}
#: Digitized head coils: ``HPI-N``, ``coil1``, ``hpi_1``.
_COIL = re.compile(r"^(hpi|coil|chpi)", re.IGNORECASE)
#: Electrodes oriented by their 10-05 names need at least this many names,
#: sitting within this of the standard places once fitted (m, RMS).
MIN_NAMED = 6
NAMED_MISFIT = 0.02
#: An EEG recording keeps its own positions when at least this share of its
#: EEG channels has one.
OWN_SHARE = 0.5
#: The sources of a position, as the Digitization table says them.
RECORDING, DATASET, TEMPLATE = "recording", "dataset", "template"


def _plain(name: str) -> str:
    return re.sub(r"[^0-9a-z]", "", str(name).lower())


def _landmark(label: str) -> str:
    key = _plain(label)
    for name, spellings in LANDMARK_NAMES.items():
        if key in spellings:
            return name
    return ""


# --------------------------------------------------------------------------- #
# The dataset's files
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class PosFile:
    """A CTF digitizer file (``*.pos``), in meters in the file's frame."""

    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    landmarks: dict = field(default_factory=dict)
    coils: dict = field(default_factory=dict)
    #: Points named otherwise (an EEG electrode ``Cz``).
    named: dict = field(default_factory=dict)


def _pos_points(lines: Sequence[str], scale: float):
    """The points of a ``.pos`` file's lines: the numbered ones, and the
    labeled ones by label (each measurement), the labels in their order."""
    numbered: List[np.ndarray] = []
    by_label: Dict[str, List[np.ndarray]] = {}
    for line in lines:
        parts = line.split()
        try:
            xyz = np.array([float(v) for v in parts[-3:]], dtype=float) * float(scale)
        except ValueError:
            continue
        if len(parts) < 4 or not np.all(np.isfinite(xyz)):
            continue
        if re.fullmatch(r"\d+", parts[-4]):
            numbered.append(xyz)
        else:
            by_label.setdefault(parts[-4], []).append(xyz)
    return numbered, by_label


def read_pos(path, scale: float = 1e-2) -> PosFile:
    """A ``.pos`` file: an optional first line with the count, then one point
    per line, ``label x y z`` or ``index label x y z`` (in centimeters unless
    ``scale`` says otherwise). Numbered points are the head shape; a point
    measured twice (CTF digitizes the fiducials twice) is their mean."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    numbered, by_label = _pos_points(lines, scale)
    landmarks: Dict[str, list] = {}
    coils: Dict[str, np.ndarray] = {}
    named: Dict[str, np.ndarray] = {}
    for label, measured in by_label.items():
        mean = np.mean(measured, axis=0)
        name = _landmark(label)
        if name:
            landmarks.setdefault(name, []).append(mean)
        elif _COIL.match(label):
            coils[label] = mean
        else:
            named[label] = mean
    return PosFile(points=np.asarray(numbered, dtype=float).reshape(-1, 3),
                   landmarks={k: np.mean(v, axis=0) for k, v in landmarks.items()},
                   coils=coils, named=named)


def guess_scale(points: np.ndarray) -> float:
    """Meters per unit of positions on a head, from their spread (a head is
    about 0.1 m across in meters, 10 in centimeters, 100 in millimeters)."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    if not len(p):
        return 1.0
    spread = float(np.median(np.linalg.norm(p - p.mean(axis=0), axis=1)))
    if spread > 20.0:
        return 1e-3
    if spread > 2.0:
        return 1e-2
    return 1.0


def _electrode_rows(rows: Sequence[str]) -> Dict[str, np.ndarray]:
    """name -> x, y, z (the file's units) of an electrode table's lines; rows
    without three numbers (or all three 0) left out."""
    head = [c.strip().lower() for c in rows[0].split("\t")]
    try:
        columns = [head.index(c) for c in ("name", "x", "y", "z")]
    except ValueError:
        return {}
    out: Dict[str, np.ndarray] = {}
    for row in rows[1:]:
        cells = row.split("\t")
        try:
            p = np.array([float(cells[c]) for c in columns[1:]], dtype=float)
        except (ValueError, IndexError):
            continue
        if np.all(np.isfinite(p)) and np.any(p):
            out[cells[columns[0]].strip()] = p
    return out


def read_electrodes(path, scale: Optional[float] = None) -> Dict[str, np.ndarray]:
    """``*_electrodes.tsv``: name -> position (m). Rows without a number in
    ``x``, ``y`` and ``z`` (or all three 0) are left out. ``scale`` (meters
    per unit) from the coordinate system file; without one it is judged from
    the sizes (:func:`guess_scale`)."""
    rows = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    out = _electrode_rows(rows) if rows else {}
    if not out:
        return {}
    factor = scale if scale is not None else guess_scale(np.asarray(list(out.values())))
    return {k: v * factor for k, v in out.items()}


# --------------------------------------------------------------------------- #
# Frames
# --------------------------------------------------------------------------- #
#: x anterior, y left -> x right, y anterior (a quarter turn about z).
_ALS_TO_RAS = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _affine(rotation: np.ndarray, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = translation
    return m


def apply(trans: np.ndarray, points) -> np.ndarray:
    """``points`` (n by 3) through the 4 by 4 transform ``trans``."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return p @ trans[:3, :3].T + trans[:3, 3]


def landmark_frame(nas, lpa, rpa) -> np.ndarray:
    """The transform into the head frame its landmarks define (origin
    between the preauricular points, +x through RPA, +y towards the nasion,
    +z up): MNE's ``get_ras_to_neuromag_trans``, for points already
    right-anterior-superior."""
    nas, lpa, rpa = (np.asarray(v, dtype=float) for v in (nas, lpa, rpa))
    right = rpa - lpa
    ex = right / (np.linalg.norm(right) or 1.0)
    origin = lpa + ex * float(np.dot(nas - lpa, ex))
    ey = nas - origin
    ey = ey / (np.linalg.norm(ey) or 1.0)
    ez = np.cross(ex, ey)
    rotation = np.vstack([ex, ey, ez])
    return _affine(rotation, -rotation @ origin)


def _by_landmarks(system: str, marks: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, str]:
    """The head frame NAS, LPA and RPA stated in ``system`` define (an
    x-to-the-nose system turned first)."""
    turn = _affine(_ALS_TO_RAS) if system in ALS_SYSTEMS else np.eye(4)
    ras = {k: apply(turn, v)[0] for k, v in marks.items()}
    return landmark_frame(ras["NAS"], ras["LPA"], ras["RPA"]) @ turn, \
        f"{system or 'its system'}, placed by its landmarks"


def _ctf_frame(system: str, info) -> Optional[np.ndarray]:
    """A CTF recording's own transform from its CTF frame to the head frame
    (the one its coils define); None for another system or without one."""
    ctf_head = info.get("ctf_head_t") if (system == "CTF" and info is not None) else None
    return None if ctf_head is None else np.asarray(ctf_head["trans"], dtype=float)


def system_to_head(system: str, info=None, landmarks: Optional[Mapping] = None
                   ) -> Tuple[Optional[np.ndarray], str]:
    """The transform from ``system`` to MNE's head frame, and how it was
    found (words), or ``(None, why not)``.

    CTF uses the recording's own transform (the head frame its coils
    define); landmarks stated in the same system define the frame for any
    other system; a head-frame system needs none; an x-to-the-nose system
    without landmarks is turned a quarter about z (its origin kept)."""
    system = (system or "").strip()
    ctf = _ctf_frame(system, info)
    if ctf is not None:
        return ctf, "the recording's CTF frame"
    marks = {k: np.asarray(v, dtype=float) for k, v in (landmarks or {}).items()}
    if system in HEAD_FRAME_SYSTEMS:
        return np.eye(4), f"{system}, the head frame"
    if all(k in marks for k in ("NAS", "LPA", "RPA")):
        return _by_landmarks(system, marks)
    if system in ALS_SYSTEMS:
        return _affine(_ALS_TO_RAS), f"{system} (x to the nose), turned to the head frame"
    return None, f"no way to place the {system or 'unstated'} coordinate system"


def sphere_center(p: np.ndarray) -> np.ndarray:
    """Least-squares center of a sphere through ``p`` (the mean for fewer
    than four points or a degenerate fit)."""
    if len(p) < 4:
        return p.mean(axis=0)
    a = np.c_[2 * p, np.ones(len(p))]
    b = (p ** 2).sum(axis=1)
    try:
        solution, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return p.mean(axis=0)
    center = solution[:3]
    return center if np.all(np.isfinite(center)) else p.mean(axis=0)


def _standard_1005() -> Dict[str, np.ndarray]:
    """The 10-05 positions MNE ships (head frame), by plain name."""
    import mne

    try:
        positions = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]
    except Exception:  # noqa: BLE001 - no template: orient by the cap's shape
        return {}
    return {_plain(k): np.asarray(v, dtype=float) for k, v in positions.items()}


def _turned_by_names(names: Sequence[str], p: np.ndarray) -> Optional[Tuple[np.ndarray, str]]:
    """A rigid fit of the electrodes with a 10-05 name onto the standard
    positions (the measured shape kept, only turned and moved), believed only
    when at least :data:`MIN_NAMED` names sit where their names say (RMS
    :data:`NAMED_MISFIT`): a cap numbered A1..D32 (BioSemi) shares names
    like C3 and A1 with the 10-20 system by accident, and fitting those turns
    the head. None when not believed."""
    lookup = _standard_1005()
    pairs = [(p[k], lookup[_plain(n)]) for k, n in enumerate(names) if _plain(n) in lookup]
    if len(pairs) < MIN_NAMED:
        return None
    a = np.asarray([q for q, _r in pairs])
    b = np.asarray([r for _q, r in pairs])
    a0, b0 = a.mean(axis=0), b.mean(axis=0)
    u, s, vt = np.linalg.svd((a - a0).T @ (b - b0))
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    rotation = (u @ np.diag([1.0, 1.0, d]) @ vt).T
    size = float(np.sum((a - a0) ** 2)) or 1.0
    scale = float(s[0] + s[1] + d * s[2]) / size
    misfit = (scale * (a - a0) @ rotation.T) - (b - b0)
    rms = float(np.sqrt(np.mean(np.sum(misfit ** 2, axis=1))))
    if rms <= NAMED_MISFIT and 0.5 <= scale <= 2.0:
        return _affine(rotation, b0 - rotation @ a0), f"turned to the head frame by its {len(pairs)} 10-20 names"
    return None


def _front_of(up: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """The cap's front: its longest horizontal axis, snapped to the file's own
    axis when within 20 degrees of one (caps are measured in an axis-aligned
    frame), pointing to that axis' positive end."""
    _u, _s, vt = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)
    front = vt[0] - up * float(vt[0] @ up)
    front = front / (np.linalg.norm(front) or 1.0)
    axis = int(np.argmax(np.abs(front)))
    if abs(front[axis]) > math.cos(math.radians(20.0)):
        front = np.eye(3)[axis]
        front = front - up * float(front @ up)
        return front / (np.linalg.norm(front) or 1.0)
    return -front if front[axis] < 0 else front


def orient_unstated(positions: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, str]:
    """A frame for electrodes whose coordinate system nobody stated: by their
    10-05 names when they sit where their names say (:func:`_turned_by_names`),
    else by the cap's shape (up where the cap is, front to back along its
    longest axis, the nose at that axis' positive end as every common system
    has it)."""
    names = list(positions)
    p = np.asarray([positions[n] for n in names], dtype=float)
    named = _turned_by_names(names, p)
    if named is not None:
        return named
    center = sphere_center(p)
    up = p.mean(axis=0) - center
    up = up / (np.linalg.norm(up) or 1.0)
    front = _front_of(up, (p - center) - np.outer((p - center) @ up, up))
    rotation = np.vstack([np.cross(front, up), front, up])
    return _affine(rotation, -rotation @ center), "no coordinate system stated: turned by the cap's shape"


_ENTITY = re.compile(r"(?:^|_)([a-zA-Z0-9]+)-([a-zA-Z0-9]+)")


def _entities(name: str) -> Dict[str, str]:
    stem = name.split(".", 1)[0]
    return dict(_ENTITY.findall(stem))


def beside(recording: Path, suffix: str, extensions=(".tsv",)) -> List[Path]:
    """The ``*_<suffix><ext>`` files beside ``recording`` that belong to it
    (every entity of theirs but ``space`` is the recording's), the most
    specific first."""
    recording = Path(recording)
    mine = _entities(recording.name)
    found = []
    try:
        candidates = sorted(recording.parent.iterdir())
    except OSError:
        return []
    for path in candidates:
        name = path.name
        if not any(name.endswith(f"_{suffix}{ext}") for ext in extensions):
            continue
        theirs = {k: v for k, v in _entities(name).items() if k != "space"}
        if all(mine.get(k) == v for k, v in theirs.items()):
            found.append((len(theirs), path))
    return [p for _n, p in sorted(found, key=lambda t: -t[0])]


def coordsystem_of(recording: Path, space: str = "") -> Optional[Path]:
    """The coordinate system file of ``recording`` (of ``space`` when the
    electrodes have one)."""
    found = beside(recording, "coordsystem", (".json",))
    if space:
        same = [p for p in found if _entities(p.name).get("space") == space]
        if same:
            return same[0]
    return found[0] if found else None


def _read_json(path: Optional[Path]) -> dict:
    if path is None:
        return {}
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _landmarks_from(meta: Mapping) -> dict:
    """``AnatomicalLandmarkCoordinates`` as NAS/LPA/RPA (unscaled)."""
    raw = meta.get("AnatomicalLandmarkCoordinates")
    out = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            name = _landmark(key)
            try:
                v = np.asarray(value, dtype=float).reshape(3)
            except (TypeError, ValueError):
                continue
            if name and np.all(np.isfinite(v)):
                out[name] = v
    return out


@dataclass(frozen=True, eq=False)
class DatasetPositions:
    """What the dataset states, in MNE's head frame (meters), and where each
    came from (words; empty when nothing)."""

    electrodes: dict = field(default_factory=dict)
    electrodes_from: str = ""
    head_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    head_points_from: str = ""
    landmarks: dict = field(default_factory=dict)
    landmarks_from: str = ""
    #: Where the landmarks were stated: ``electrodes`` (with the electrode
    #: table, in its system), ``pos`` (the digitizer's file) or
    #: ``coordsystem`` (copied into the coordinate system file, which a
    #: recording digitizing its own defers to).
    landmarks_kind: str = ""
    coils: dict = field(default_factory=dict)
    coils_from: str = ""
    #: The electrodes' positions replace the file's (a frame was found).
    electrodes_trusted: bool = True


def is_ctf(info) -> bool:
    """A CTF recording: its own CTF transform and CTF coils (the compensation
    grade lives in the upper 16 bits of a CTF coil type)."""
    if info is None or info.get("ctf_head_t") is None:
        return False
    return any((int(ch.get("coil_type", 0)) & 0xFFFF) in (5001, 5002, 5003, 5004)
               for ch in info.get("chs") or ())


def _eeg_system(meta: Mapping, space: str) -> Tuple[str, str]:
    """The coordinate system and units an EEG (or iEEG) coordinate system
    file states (the electrodes' ``space`` when it states no system)."""
    system = meta.get("EEGCoordinateSystem") or meta.get("iEEGCoordinateSystem") or space or ""
    units = meta.get("EEGCoordinateUnits") or meta.get("iEEGCoordinateUnits") or ""
    return str(system), str(units)


def _electrodes_in_head(electrodes: Mapping, system: str, marks: Mapping, info) -> Tuple[np.ndarray, str, bool]:
    """The transform of an electrode table to the head frame, how it was
    found, and whether it is trusted (a stated system or landmarks placed it;
    else the electrodes were oriented by their names or shape)."""
    trans, how = system_to_head(system, info, marks) if (system or marks) else (None, "")
    if trans is not None:
        return trans, how, True
    return (*orient_unstated(electrodes), False)


def _electrodes_of(recording: Path, info) -> dict:
    """The dataset's electrode table for ``recording``, turned to the head
    frame, with its landmarks when its coordinate system states them in its
    system (``DatasetPositions`` fields)."""
    for path in beside(recording, "electrodes"):
        space = _entities(path.name).get("space", "")
        system_file = coordsystem_of(recording, space)
        meta = _read_json(system_file)
        system, units = _eeg_system(meta, space)
        electrodes = read_electrodes(path, SCALES.get(units))
        if not electrodes:
            continue
        marks = _stated_landmarks(meta, system, units, electrodes)
        trans, how, trusted = _electrodes_in_head(electrodes, system, marks, info)
        out = {"electrodes_trusted": trusted, "electrodes": {k: apply(trans, v)[0] for k, v in electrodes.items()},
               "electrodes_from": f"{path.name} ({how})"}
        if marks:
            out.update(landmarks={k: apply(trans, v)[0] for k, v in marks.items()},
                       landmarks_from=(system_file or path).name, landmarks_kind="electrodes")
        return out
    return {}


def _stated_landmarks(meta: Mapping, system: str, units: str, electrodes: Mapping) -> dict:
    """The landmarks a coordinate system file states in the electrodes'
    system, in meters (its units, else the electrodes' judged scale)."""
    if str(meta.get("AnatomicalLandmarkCoordinateSystem") or system) != system:
        return {}
    raw_marks = _landmarks_from(meta)
    if not raw_marks:
        return {}
    scale = SCALES.get(str(meta.get("AnatomicalLandmarkCoordinateUnits") or units))
    factor = scale if scale is not None else guess_scale(np.asarray(list(electrodes.values())))
    return {k: v * factor for k, v in raw_marks.items()}


def _pos_into(out: dict, pos: PosFile, trans: np.ndarray, name: str) -> None:
    """A digitizer file's points, landmarks (unless stated already), coils and
    named points (unless electrodes were), through ``trans``, into ``out``."""
    def moved(points: Mapping) -> dict:
        return {k: apply(trans, v)[0] for k, v in points.items()}

    if len(pos.points):
        out.update(head_points=apply(trans, pos.points), head_points_from=name)
    if pos.landmarks and "landmarks" not in out:
        out.update(landmarks=moved(pos.landmarks), landmarks_from=name, landmarks_kind="pos")
    if pos.coils:
        out.update(coils=moved(pos.coils), coils_from=name)
    if pos.named and "electrodes" not in out:
        out.update(electrodes=moved(pos.named), electrodes_from=f"{name} (named points)")


def _head_shape_of(recording: Path, info, meta: Mapping, out: dict) -> None:
    """The dataset's digitized head (a CTF ``.pos``): its points, landmarks,
    coils and named points, turned to the head frame, into ``out``."""
    for path in beside(recording, "headshape", (".pos",)):
        system = str(meta.get("DigitizedHeadPointsCoordinateSystem") or "CTF")
        units = str(meta.get("DigitizedHeadPointsCoordinateUnits") or "cm")
        pos = read_pos(path, SCALES.get(units, 1e-2))
        trans, _how = system_to_head(system, info, pos.landmarks)
        if trans is not None:
            _pos_into(out, pos, trans, path.name)
        return


def _coordsystem_marks(meta: Mapping) -> Tuple[str, dict]:
    """The landmarks a coordinate system file states, in meters, with their
    system (``("", {})`` without a system, landmarks or units)."""
    system = str(meta.get("AnatomicalLandmarkCoordinateSystem") or "")
    marks = _landmarks_from(meta)
    scale = SCALES.get(str(meta.get("AnatomicalLandmarkCoordinateUnits") or ""))
    if not (marks and system and scale is not None):
        return "", {}
    return system, {k: v * scale for k, v in marks.items()}


def _coordsystem_landmarks(meta: Mapping, system_file: Optional[Path], info, out: dict) -> None:
    """The landmarks the coordinate system file states, in the head frame,
    into ``out`` when nothing else stated them."""
    system, marks = _coordsystem_marks(meta)
    if "landmarks" in out or not marks:
        return
    trans, _how = system_to_head(system, info, None if system == "CTF" else marks)
    if trans is not None:
        out.update(landmarks={k: apply(trans, v)[0] for k, v in marks.items()}, landmarks_from=system_file.name,
                   landmarks_kind="coordsystem")


def dataset_positions(recording, info=None) -> DatasetPositions:
    """Everything the dataset states about positions for ``recording``: its
    electrode table, its digitized head, its coordinate system's landmarks."""
    recording = Path(recording)
    out = _electrodes_of(recording, info)
    system_file = coordsystem_of(recording)
    meta = _read_json(system_file)
    _head_shape_of(recording, info, meta, out)
    if meta:
        _coordsystem_landmarks(meta, system_file, info, out)
    return DatasetPositions(**out)


# --------------------------------------------------------------------------- #
# An EEG recording's electrodes
# --------------------------------------------------------------------------- #
def has_position(loc) -> bool:
    """A channel's ``loc`` places it (finite, not the origin)."""
    p = np.asarray(loc[:3], dtype=float)
    return bool(np.all(np.isfinite(p)) and np.any(p))


#: A cap numbered by banks: a letter (or two) and a number, BioSemi's A1..D32
#: or EGI's E1..E129.
_BANK_NAME = re.compile(r"^([A-Za-z]{1,2})(\d+)$")


def bank_named(names: Sequence[str]) -> bool:
    """True when most of ``names`` number a cap by banks (A1..D32, E1..E129)
    rather than name 10-20 places: letters and a number, and some number above
    10, which no 10-20, 10-10 or 10-05 name has. Such a cap shares a few names
    with the 10-20 system by accident (C3, A1) and is never placed by them."""
    found = [_BANK_NAME.match(str(n).strip()) for n in names]
    found = [m for m in found if m]
    if not names or len(found) < len(names) / 2:
        return False
    return any(int(m.group(2)) > 10 for m in found)


@dataclass
class Placement:
    """Where an EEG recording's electrodes came from: per EEG channel its
    source (:data:`RECORDING`, :data:`DATASET`, :data:`TEMPLATE`, or absent:
    not placed), the words that say it, and the sentence the log says."""

    sources: Dict[str, str] = field(default_factory=dict)
    detail: Dict[str, str] = field(default_factory=dict)
    sentence: str = ""


def _eeg_indices(info) -> List[int]:
    import mne

    return [i for i in range(len(info["chs"])) if mne.channel_type(info, i) == "eeg"]


def _from_dataset(raw, path, idx: Sequence[int], own: Sequence[str], placement: Placement) -> bool:
    """The EEG channels of ``raw`` the dataset's electrode table names, placed
    (by name, else by name without punctuation and case), and said in
    ``placement``; False when the dataset places none."""
    try:
        found = dataset_positions(Path(path), raw.info)
    except Exception as exc:  # noqa: BLE001 - positions are an addition, never a reason to fail
        found = DatasetPositions()
        print(f"___MEGqc___: The dataset's positions for {Path(path).name} could not be read "
              f"({type(exc).__name__}: {exc}).")
    by_plain = {_plain(k): v for k, v in found.electrodes.items()}
    placed = 0
    for i in idx:
        ch = raw.info["chs"][i]
        pos = found.electrodes.get(ch["ch_name"], by_plain.get(_plain(ch["ch_name"])))
        if pos is None:
            continue
        ch["loc"][:3] = pos
        placement.sources[ch["ch_name"]] = DATASET
        placement.detail[ch["ch_name"]] = found.electrodes_from
        placed += 1
    if not placed:
        return False
    for name in own:
        placement.sources.setdefault(name, RECORDING)
        placement.detail.setdefault(name, "the recording's own positions")
    placement.sentence = f"EEG positions from the dataset: {placed}/{len(idx)} channels from {found.electrodes_from}."
    return True


def _by_names(raw, eeg_settings: dict, apply_montage, placement: Placement):
    """A standard montage by the channels' names (``apply_montage``), said in
    ``placement``."""
    raw, said = apply_montage(raw, eeg_settings)
    for i in _eeg_indices(raw.info):
        if has_position(raw.info["chs"][i]["loc"]):
            placement.sources[raw.info["chs"][i]["ch_name"]] = TEMPLATE
            placement.detail[raw.info["chs"][i]["ch_name"]] = said
    placement.sentence = said or "EEG positions not placed."
    return raw


def _banks(names: Sequence[str]) -> str:
    """The first and last of a cap's bank-numbered names, as the log says them."""
    banked = [n for n in names if _BANK_NAME.match(str(n).strip())]
    return f"{banked[0]} to {banked[-1]}"


def _own(raw, idx: Sequence[int], placement: Placement) -> Optional[List[str]]:
    """The EEG channels the recording places itself; said in ``placement``
    as the recording's own when they are at least :data:`OWN_SHARE` of them
    (then None: nothing more to place)."""
    own = [raw.info["chs"][i]["ch_name"] for i in idx if has_position(raw.info["chs"][i]["loc"])]
    if not own or len(own) < OWN_SHARE * len(idx):
        return own
    placement.sources = dict.fromkeys(own, RECORDING)
    placement.detail = dict.fromkeys(own, "the recording's own positions")
    placement.sentence = f"EEG positions from the recording itself ({len(own)}/{len(idx)} channels)."
    return None


def _not_by_banks(names: Sequence[str], placement: Placement) -> bool:
    """A cap numbered by banks (:func:`bank_named`) is never placed by an
    accidental 10-20 name: said in ``placement``; False for another cap."""
    if not bank_named(names):
        return False
    placement.sentence = (f"EEG positions not placed: the {len(names)} channels are numbered by banks "
                          f"({_banks(names)}), not named by the 10-20 system, and neither the recording nor its "
                          "dataset states their positions.")
    print(f"___MEGqc___: {placement.sentence}")
    return True


def place_eeg(raw, path, eeg_settings: Optional[dict], apply_montage) -> Tuple[object, Placement]:
    """Place an EEG recording's electrodes (in ``raw.info``, in place): its
    own positions when at least half its EEG channels have one; else those
    the dataset states for it (:func:`dataset_positions`: the electrode
    table, its coordinate system turned to the head frame); else a standard
    montage by the channels' names (``apply_montage(raw, eeg_settings)``,
    initial processing's: a ``[EEG] montage`` other than ``auto`` always), a
    cap numbered by banks (:func:`bank_named`) never by an accidental 10-20
    name; else none, said. Returns the recording (the montage may rename
    channels) and the :class:`Placement`."""
    settings = eeg_settings or {}
    placement = Placement()
    idx = _eeg_indices(raw.info)
    if not idx:
        placement.sentence = "No EEG channels found: no positions to place."
        return raw, placement
    if str(settings.get("montage", "auto")).strip().lower() != "auto":
        return _by_names(raw, settings, apply_montage, placement), placement
    own = _own(raw, idx, placement)
    if own is None or _from_dataset(raw, path, idx, own, placement):
        return raw, placement
    if _not_by_banks([raw.info["chs"][i]["ch_name"] for i in idx], placement):
        return raw, placement
    return _by_names(raw, settings, apply_montage, placement), placement


# --------------------------------------------------------------------------- #
# The Digitization table
# --------------------------------------------------------------------------- #
#: The columns of the Digitization table (desc Digitization), in order.
COLUMNS = ("kind", "name", "channel_type", "coil_type", "x", "y", "z", "ex_x", "ex_y", "ex_z",
           "ey_x", "ey_y", "ey_z", "ez_x", "ez_y", "ez_z", "frame", "source", "source_detail")
#: The kinds of row, in the table's order.
KINDS = ("landmark", "head_coil", "head_shape", "electrode", "sensor", "device")
_CARDINAL, _HPI, _EEG_POINT, _EXTRA = 1, 2, 3, 4
_LANDMARK_IDENT = {1: "LPA", 2: "NAS", 3: "RPA"}
_HEAD_FRAME = 4


def _row(kind: str, name: str, xyz, *, frame: str = "head", source: str = RECORDING, detail: str = "",
         channel_type: Optional[str] = None, coil_type: Optional[int] = None, axes=None) -> dict:
    x, y, z = (float(v) for v in np.asarray(xyz, dtype=float)[:3])
    row = {"kind": kind, "name": name, "channel_type": channel_type, "coil_type": coil_type,
           "x": x, "y": y, "z": z, "frame": frame, "source": source, "source_detail": detail or None}
    for k, axis in enumerate(("ex", "ey", "ez")):
        values = np.asarray(axes[k], dtype=float) if axes is not None else np.full(3, np.nan)
        for j, c in enumerate("xyz"):
            row[f"{axis}_{c}"] = float(values[j]) if np.isfinite(values[j]) else None
    return row


def _dig(info, kind: int) -> list:
    return [d for d in (info.get("dig") or []) if int(d["kind"]) == kind and int(d["coord_frame"]) == _HEAD_FRAME
            and np.all(np.isfinite(np.asarray(d["r"], dtype=float)))]


def _file_marks_and_coils(info_file) -> Tuple[dict, list]:
    """The recording's own landmarks and coils: its cardinal points, which a
    CTF recording's are its head coils, and its HPI points."""
    file_marks = {_LANDMARK_IDENT.get(int(d["ident"]), str(int(d["ident"]))): d["r"]
                  for d in _dig(info_file, _CARDINAL)}
    if is_ctf(info_file) and file_marks:
        return {}, [(name, r, RECORDING, "the recording's head coils (MNE reads a CTF recording's coils as its "
                                         "cardinal points)") for name, r in file_marks.items()]
    return file_marks, [(f"HPI-{int(d['ident'])}", d["r"], RECORDING, "the recording's digitization")
                        for d in _dig(info_file, _HPI)]


def _marks_and_coils(info_file, found: DatasetPositions) -> List[dict]:
    """The landmark and head coil rows: the dataset's landmarks over none or
    over a CTF recording's coils (never over the file's own digitization
    against a copy in the coordinate system file); the file's coils, else
    the dataset's."""
    file_marks, coils = _file_marks_and_coils(info_file)
    dataset = bool(found.landmarks) and not (file_marks and found.landmarks_kind == "coordsystem")
    marks = found.landmarks if dataset else file_marks
    source, detail = (DATASET, found.landmarks_from) if dataset else (RECORDING, "the recording's digitization")
    rows = [_row("landmark", n, marks[n], source=source, detail=detail) for n in ("NAS", "LPA", "RPA") if n in marks]
    coils = coils or [(name, r, DATASET, found.coils_from) for name, r in found.coils.items()]
    return rows + [_row("head_coil", name, r, source=source_, detail=detail_) for name, r, source_, detail_ in coils]


def _head_shape(info_file, found: DatasetPositions) -> List[dict]:
    """The head-shape rows: the dataset's points when it has more than the
    file, else the file's."""
    extra = _dig(info_file, _EXTRA)
    if len(found.head_points) > len(extra):
        return [_row("head_shape", str(k + 1), r, source=DATASET, detail=found.head_points_from)
                for k, r in enumerate(found.head_points)]
    return [_row("head_shape", str(k + 1), d["r"], detail="the recording's digitization") for k, d in enumerate(extra)]


def _electrodes(info, placement: Optional[Placement], types: Mapping[str, str]) -> List[dict]:
    """The EEG channels with a position, each with where it came from."""
    import mne

    sources = placement.sources if placement is not None else {}
    details = placement.detail if placement is not None else {}
    return [_row("electrode", ch["ch_name"], ch["loc"][:3], source=sources.get(ch["ch_name"], RECORDING),
                 detail=details.get(ch["ch_name"], "the recording's own positions"),
                 channel_type=types.get(ch["ch_name"], "eeg"))
            for i, ch in enumerate(info["chs"]) if mne.channel_type(info, i) == "eeg" and has_position(ch["loc"])]


def _sensors(info_file, types: Mapping[str, str]) -> List[dict]:
    """Each MEG sensor's position, axes and coil type, through the
    device-to-head transform (kept in the device's frame without one), and
    the device's row."""
    dev_head = info_file.get("dev_head_t")
    trans = np.asarray(dev_head["trans"], dtype=float) if dev_head is not None else np.eye(4)
    frame = "head" if dev_head is not None else "device"
    rotation = trans[:3, :3]
    rows = []
    for ch in info_file["chs"]:
        loc = np.asarray(ch["loc"], dtype=float)
        if int(ch["kind"]) != 1 or not np.all(np.isfinite(loc[:3])):
            continue
        axes = [rotation @ loc[3:6], rotation @ loc[6:9], rotation @ loc[9:12]]
        rows.append(_row("sensor", ch["ch_name"], apply(trans, loc[:3])[0], frame=frame,
                         channel_type=types.get(ch["ch_name"]), coil_type=int(ch["coil_type"]) & 0xFFFF, axes=axes,
                         detail="the recording's channel information"))
    if rows and dev_head is not None:
        rows.append(_row("device", "device_to_head", trans[:3, 3], axes=[rotation[:, 0], rotation[:, 1],
                                                                         rotation[:, 2]],
                         detail="the recording's device-to-head transform"))
    return rows


def digitization(info_file, info, path, placement: Optional[Placement] = None,
                 channel_types: Optional[Mapping[str, str]] = None):
    """The Digitization table of a recording (a pandas DataFrame, columns
    :data:`COLUMNS`): ``info_file`` as the recording's file reads (its
    digitization, its sensors and their coil types before MEEGqc retyped
    any), ``info`` as initial processing left it (the EEG electrodes it
    placed, ``placement`` saying where each came from), ``path`` the
    recording (its dataset's files are read for what the file lacks, as
    BIDS Manager's ``apply_positions`` rules: the dataset's landmarks over
    none or over a CTF recording's coils, its coils when the file has none,
    its head points when it has more). ``channel_types``: each channel's
    type as MEEGqc analyzes it (mag, grad, eeg). Everything in MNE's head
    frame, in meters; a MEG recording without a device-to-head transform
    keeps its sensors in the device's frame (``frame`` says which)."""
    import pandas as pd

    try:
        found = dataset_positions(Path(path), info_file)
    except Exception:  # noqa: BLE001 - positions are an addition, never a reason to fail
        found = DatasetPositions()
    types = dict(channel_types or {})
    rows = (_marks_and_coils(info_file, found) + _head_shape(info_file, found)
            + _electrodes(info, placement, types) + _sensors(info_file, types))
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    table["coil_type"] = table["coil_type"].astype("Int64")
    return table


__all__ = ["ALS_SYSTEMS", "COLUMNS", "DATASET", "DatasetPositions", "HEAD_FRAME_SYSTEMS", "KINDS",
           "LANDMARK_NAMES", "MIN_NAMED", "NAMED_MISFIT", "OWN_SHARE", "Placement", "PosFile", "RECORDING",
           "SCALES", "TEMPLATE", "apply", "bank_named", "beside", "coordsystem_of", "dataset_positions",
           "digitization", "guess_scale", "has_position", "is_ctf", "landmark_frame", "orient_unstated",
           "place_eeg", "read_electrodes", "read_pos", "sphere_center", "system_to_head"]
