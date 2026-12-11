"""The digitization in 3-D, from the calculation's Digitization table (M3.3).

The helmet MNE ships for the system (placed by the recording's device-to-head
transform), every MEG sensor at its position lying flat in its own plane and
every EEG electrode as a small sphere, colored by brain area; the digitized head-shape
points; the anatomical landmarks (NAS, LPA, RPA) labeled; the head-position
coils; the head frame's axes. **No head surface**, neither fitted to the points
nor generic: the points are what was measured. A recording whose table holds no
digitization says so (:func:`facts`).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.report import geometry as G
from meg_qc.report import head3d as H
from meg_qc.report.figures.common import arr, hover_word, spec
from meg_qc.report.palette import area_order

#: What each source of a point is called.
SOURCE_WORDS = {"recording": "the recording", "dataset": "the dataset's files", "template": "a standard montage"}


def _points(table: pd.DataFrame, kind: str) -> Tuple[List[str], np.ndarray]:
    rows = table[table["kind"].astype(str) == kind]
    xyz = rows[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    ok = np.all(np.isfinite(xyz), axis=1)
    return rows["name"].astype(str).to_numpy()[ok].tolist(), xyz[ok]


def figure(table: Optional[pd.DataFrame], types: Dict[str, str], areas: Dict[str, str], system: str,
           helmet_ref: Optional[str], *, help: Optional[str] = None) -> Optional[dict]:
    if table is None or table.empty:
        return None
    data = _sensor_tiles(G.sensors_of(table, types), areas, system)
    if helmet_ref:
        data.append({"type": "mesh3d", "$ref": helmet_ref, "color": "@u:muted", "opacity": 0.12, "hoverinfo": "skip",
                     "name": "helmet", "showlegend": True, "showscale": False,
                     "lighting": {"ambient": 0.7, "diffuse": 0.4, "specular": 0.1}})
    data += _point_traces(table)
    if not data:
        return None
    data += _frame_axes()
    return spec(data, {"margin": {"l": 0, "r": 0, "t": 0, "b": 0}, "showlegend": True,
                       "legend": {"orientation": "v", "x": 0, "y": 1, "bgcolor": "@u:surface/0.85",
                                  "groupclick": "toggleitem"},
                       "scene": {"aspectmode": "data", "dragmode": "turntable", "xaxis": {"visible": False},
                                 "yaxis": {"visible": False}, "zaxis": {"visible": False},
                                 "camera": {"eye": {"x": 1.15, "y": 1.05, "z": 0.6}, "up": {"x": 0, "y": 0, "z": 1}}}},
                kind="Digitization 3D", size=((560, 480), (1100, 620)), help=help, three_d=True)


def _sensor_tiles(sensors: List[dict], areas: Dict[str, str], system: str) -> List[dict]:
    """Every sensor lying flat at its position, one mesh per brain area (in the areas' order), the first titled."""
    by_area, order, layer_of = _by_area(sensors, areas)
    kinds = {s["name"]: s["kind"] for s in sensors}
    data: List[dict] = []
    for li, (area, t) in enumerate(zip(order, H.sensor_meshes(sensors, layer_of, len(order)))):
        if not t.vertices:
            continue
        v = np.array(t.vertices)
        spheres = all(sensors[o]["kind"] == "eeg" for o in t.owner)
        owners = H.sphere_owners(t) if spheres else t.owner
        text = [f"{n}, {hover_word(kinds[n], system)} ({area})" for n in (sensors[o]["name"] for o in owners)]
        trace = {"type": "mesh3d", "x": arr(v[:, 0], "f4"), "y": arr(v[:, 1], "f4"), "z": arr(v[:, 2], "f4"),
                 "i": arr(t.i, "i4"), "j": arr(t.j, "i4"), "k": arr(t.k, "i4"), "color": f"@p:area.{area}",
                 **_lit(spheres), "text": {"$each": text, "times": H.sphere_vertices()} if spheres else text,
                 "hoverinfo": "text", "name": f"{area} ({len(by_area[area])})", "showlegend": True,
                 "legendgroup": "sensors"}
        if li == 0:
            trace["legendgrouptitle"] = {"text": f"{_sensor_word(kinds.values())} by brain area"}
        data.append(trace)
    return data


def _sensor_word(kinds) -> str:
    """What the legend calls the sensors: an EEG recording's are electrodes, a MEG recording's sensors (with its EEG
    channels, both)."""
    eeg = {k == "eeg" for k in kinds}
    return "Electrodes" if eeg == {True} else "Sensors and electrodes" if eeg == {True, False} else "Sensors"


def _lit(spheres: bool) -> dict:
    """A mesh's shading: the EEG electrodes' spheres lit to show they are round, the MEG coils flat."""
    if spheres:
        return dict(H.SPHERE_SHADING)
    return {"flatshading": True, "lighting": {"ambient": 0.9, "diffuse": 0.2, "specular": 0.0}}


def _by_area(sensors: List[dict], areas: Dict[str, str]):
    """The sensors' names by brain area, the areas in their order, and each sensor's layer (its area's place)."""
    by_area: Dict[str, List[str]] = {}
    for s in sensors:
        by_area.setdefault(areas.get(s["name"], "") or "Extra", []).append(s["name"])
    order = area_order(list(by_area))
    return by_area, order, {n: li for li, area in enumerate(order) for n in by_area[area]}


def _point_traces(table: pd.DataFrame) -> List[dict]:
    """The head-shape points, the landmarks (labeled) and the head-position coils the table holds."""
    data = []
    names, shape = _points(table, "head_shape")
    if len(shape):
        data.append({"type": "scatter3d", "x": arr(shape[:, 0], "f4"), "y": arr(shape[:, 1], "f4"),
                     "z": arr(shape[:, 2], "f4"), "mode": "markers", "marker": {"size": 2.6, "color": "@u:fg2"},
                     "name": f"head-shape points ({len(shape)})",
                     "hovertemplate": "head-shape point<br>%{x:.3f}, %{y:.3f}, %{z:.3f} m<extra></extra>"})
    names, marks = _points(table, "landmark")
    if len(marks):
        data.append({"type": "scatter3d", "x": arr(marks[:, 0]), "y": arr(marks[:, 1]), "z": arr(marks[:, 2]),
                     "mode": "markers+text", "text": names, "textposition": "top center",
                     "textfont": {"size": 13, "color": "@u:fg"},
                     "marker": {"size": 7, "color": "@p:flag.noisy", "symbol": "diamond"},
                     "name": "landmarks (" + ", ".join(names) + ")",
                     "hovertemplate": "%{text}<br>%{x:.3f}, %{y:.3f}, %{z:.3f} m<extra></extra>"})
    names, coils = _points(table, "head_coil")
    if len(coils):
        data.append({"type": "scatter3d", "x": arr(coils[:, 0]), "y": arr(coils[:, 1]), "z": arr(coils[:, 2]),
                     "mode": "markers", "text": names, "marker": {"size": 6, "color": "@p:metric.Head", "symbol": "square"},
                     "name": f"head-position coils ({len(coils)})",
                     "hovertemplate": "head coil %{text}<br>%{x:.3f}, %{y:.3f}, %{z:.3f} m<extra></extra>"})
    return data


def _frame_axes(reach: float = 0.035) -> List[dict]:
    """The head frame's three axes (R, A, S) from its origin, one legend entry; 3.5 cm long, so their labels end
    well inside the landmarks (about 7 to 10 cm out) and never meet theirs."""
    data = []
    for axis_, color, label in ((0, "@p:series.1", "R"), (1, "@p:series.2", "A"), (2, "@p:series.0", "S")):
        end = np.zeros(3)
        end[axis_] = reach
        data.append({"type": "scatter3d", "x": [0, end[0]], "y": [0, end[1]], "z": [0, end[2]], "mode": "lines+text",
                     "text": ["", label], "textfont": {"size": 12, "color": color}, "line": {"width": 5, "color": color},
                     "hoverinfo": "skip", "name": "head frame (R, A, S)", "legendgroup": "frame", "showlegend": axis_ == 0})
    return data


def facts(table: Optional[pd.DataFrame]) -> List[Tuple[str, str]]:
    """The digitization in words: what the table holds of each kind and where it came from."""
    if table is None or table.empty:
        return [("Digitization", "none: the recording holds no digitized points, landmarks or sensor positions")]
    out = []
    words = {"landmark": "Landmarks", "head_coil": "Head-position coils", "head_shape": "Head-shape points",
             "electrode": "EEG electrodes", "sensor": "MEG sensors"}
    for kind, label in words.items():
        rows = table[table["kind"].astype(str) == kind]
        if not rows.empty:
            out.append((label, _kind_words(rows, kind)))
        elif kind in ("landmark", "head_shape"):
            out.append((label, "none in the recording or the dataset"))
    return out + _frame_words(table)


def _kind_words(rows: pd.DataFrame, kind: str) -> str:
    """How many points of a kind, their names (landmarks), where they came from and how (as stored)."""
    sources = rows["source"].fillna("").astype(str).value_counts()
    detail = rows["source_detail"].dropna().astype(str)
    src = ", ".join(f"{n} from {SOURCE_WORDS.get(s, s or 'the recording')}" for s, n in sources.items())
    extra = f" ({detail.iloc[0]})" if len(detail) and kind in ("head_shape", "electrode", "landmark") else ""
    names = ", ".join(rows["name"].astype(str)) if kind == "landmark" else ""
    return f"{len(rows)}{': ' + names if names else ''}; {src}{extra}"


def _frame_words(table: pd.DataFrame) -> List[Tuple[str, str]]:
    """The frame the positions are in: the head's, by the recording's transform, or the device's without one."""
    frame = table["frame"].dropna().astype(str)
    if (table["kind"].astype(str) == "device").any():
        return [("Device to head", "the recording's device-to-head transform places the sensors and the helmet in "
                                   "the head frame")]
    if len(frame) and (frame == "device").any():
        return [("Frame", "the device's: the recording has no device-to-head transform")]
    return []


__all__ = ["SOURCE_WORDS", "facts", "figure"]
