"""The BIDS layout's coordinate system and head shape files of a recording,
made from its Digitization table (step M3.4; :mod:`meg_qc.bids_files`
writes them with the recording's other BIDS-defined files):

* ``<stem>_desc-meegqc_coordsystem.json``: the coordinate system every
  position of the table is in (MNE's head frame, which is the Neuromag head
  coordinate system, in meters), the anatomical landmarks and the head coils
  with their coordinate systems and units, and whether landmarks and head
  points were digitized;
* a MEG recording's ``<stem>_desc-meegqc_headshape.pos``: its head shape as a
  ``.pos`` text, the number of points first, then ``<index> x y z`` and
  ``<label> x y z`` (the landmarks and the coils).

BIDS's head shape rule allows no task and its coordinate system rule no run,
so ``.bidsignore`` lists those of the recordings that have them (the BIDS
layout's rule lines, :mod:`meg_qc.outputs.dataset_files`). Each sensor's
position and orientation and the device-to-head transform stay in the MEEGqc
table.
"""
from __future__ import annotations

from typing import List, Mapping, Optional, Tuple

import pandas as pd

from meg_qc.outputs import Found, header, read_pieces

#: A missing value, as BIDS writes it.
NA = "n/a"
PIECE_ROWS = 100_000


def _columns(found: Found, wanted) -> pd.DataFrame:
    """The columns of ``wanted`` the table has, as their text (verbatim)."""
    have = header(found)
    names = [c for c in wanted if c in have]
    if not names:
        return pd.DataFrame()
    with read_pieces(found, names, PIECE_ROWS) as pieces:
        return pd.concat(pieces, ignore_index=True)


def _number(text) -> float:
    text = "" if text is None else str(text)
    return float(text) if text not in ("", NA) else float("nan")


def say_without_digitization(files: Mapping[str, Found], recording, log) -> None:
    """Say it when a recording has no Digitization table (outputs of an
    earlier MEEGqc): it gets no coordinate system or head shape file."""
    if "Digitization" not in files:
        log(f"___MEGqc___: {recording.stem} has no Digitization table (computed by an earlier MEEGqc): no "
            "coordinate system or head shape file is written.")


#: The coordinate system every position of the Digitization table is in:
#: MNE's head frame, which is the Neuromag head coordinate system (RAS, the
#: origin between the preauricular points), in meters.
COORDINATE_SYSTEM = "ElektaNeuromag"
COORDINATE_UNITS = "m"
_FRAME_TEXT = ("MNE's head frame (the Neuromag head coordinates): +x through the right preauricular point, +y "
               "through the nasion, +z up, the origin between the preauricular points")


def _points(df: pd.DataFrame, kind: str) -> List[Tuple[str, List[float]]]:
    part = df[(df["kind"] == kind) & (df["frame"] == "head")]
    return [(str(name), [_number(x), _number(y), _number(z)])
            for name, x, y, z in zip(part["name"], part["x"], part["y"], part["z"])]


def _stated(points: List[Tuple[str, List[float]]], field: str) -> dict:
    """``<field>Coordinates`` and its coordinate system and units, when there
    are ``points``."""
    if not points:
        return {}
    return {f"{field}Coordinates": dict(points), f"{field}CoordinateSystem": COORDINATE_SYSTEM,
            f"{field}CoordinateUnits": COORDINATE_UNITS}


def _digitized(df: pd.DataFrame, landmarks) -> dict:
    """A MEG coordinate system's DigitizedLandmarks and DigitizedHeadPoints
    (with the head points' coordinate system and units when there are some)."""
    points = bool(((df["kind"] == "head_shape") & (df["frame"] == "head")).any())
    out = {"DigitizedLandmarks": bool(landmarks), "DigitizedHeadPoints": points}
    if points:
        out.update({"DigitizedHeadPointsCoordinateSystem": COORDINATE_SYSTEM,
                    "DigitizedHeadPointsCoordinateUnits": COORDINATE_UNITS})
    return out


def coordsystem(files: Mapping[str, Found], recording) -> Optional[Tuple[dict]]:
    """The coordinate system file of a recording, from its Digitization
    table: the system its positions are in, its anatomical landmarks and
    its head coils (with their coordinate systems and units), and, for MEG,
    whether head points and landmarks were digitized; None without the
    table."""
    found = files.get("Digitization")
    if found is None:
        return None
    df = _columns(found, ("kind", "name", "x", "y", "z", "frame", "source"))
    modality = {"eeg": "EEG"}.get(recording.modality, "MEG")
    sources = sorted({str(v) for v in df["source"] if str(v) not in ("", NA)})
    landmarks = _points(df, "landmark")
    out = {
        f"{modality}CoordinateSystem": COORDINATE_SYSTEM,
        f"{modality}CoordinateUnits": COORDINATE_UNITS,
        f"{modality}CoordinateSystemDescription": (
            f"{_FRAME_TEXT}. The positions of MEEGqc's Digitization table (desc-Digitization) beside this file, "
            "which also holds each sensor's position and orientation and the device-to-head transform; from "
            + ", ".join(sources or ["nothing"]) + "."),
        **_stated(landmarks, "AnatomicalLandmark"),
        **_stated(_points(df, "head_coil"), "HeadCoil"),
    }
    if modality == "MEG":
        out.update(_digitized(df, landmarks))
    return (out,)


def headshape(files: Mapping[str, Found], recording) -> Optional[Tuple[str]]:
    """The head shape file of a MEG recording, from its Digitization table:
    a ``.pos`` text, the number of points on its first line, then one point
    per line, ``<index> x y z`` (the head shape) and ``<label> x y z`` (the
    landmarks NAS, LPA, RPA and the head coils), in meters in the head frame
    (its coordinate system file says so); None without head points."""
    found = files.get("Digitization")
    if found is None or recording.modality != "meg":
        return None
    df = _columns(found, ("kind", "name", "x", "y", "z", "frame"))
    points = _points(df, "head_shape")
    if not points:
        return None
    lines = [str(len(points))]
    lines += [f"{k + 1} {x!r} {y!r} {z!r}" for k, (_name, (x, y, z)) in enumerate(points)]
    lines += [f"{name} {x!r} {y!r} {z!r}" for kind in ("landmark", "head_coil")
              for name, (x, y, z) in _points(df, kind)]
    return ("\n".join(lines) + "\n",)
