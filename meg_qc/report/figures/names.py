"""Channel names beside the sensors of a map, in 2-D and in 3-D (M3.3c2m, M6), as BIDS Manager writes them.

A map's spec holds its names (:func:`names_2d`, :func:`names_3d`: one short label per sensor location, where it is);
the page writes them over the figure when the Style menu's Names choice (:data:`CONTROL`) is Shown: each on a halo of
the plot's color beside its sensor, nearest the reader first, one that would overlap a name already written or leave
the figure left out, and a line under the figure saying how many are written (BIDS Manager's corner note), again on
every turn, zoom and resize (page.js ``applyNames``). In 3-D only the sensors facing the reader are named.

The labels are BIDS Manager's ``compact_names`` (read, never imported: ``bidsmgr/viz/compute/topomap.py``): the prefix
every name shares left out when it is letters (``MEG``), a suffix every name shares left out when it is a CTF system's
number (``-4304``), and a location's channels written once (``0112/3``).
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Sequence

import numpy as np

from meg_qc.report.figures.common import arr

#: The Style menu's choice that writes the names (the page reads ``names``).
CONTROL = {"title": "Names", "group": "style", "active": 0, "names": True,
           "buttons": [{"label": "Hidden", "method": "skip"}, {"label": "Shown", "method": "skip"}]}
#: A 3-D name's place: this far beyond its sensor, along the sensor's outward direction (m).
OUTWARD = 0.006


def compact_names(groups: Sequence[Sequence[str]]) -> List[str]:
    """Short labels for sensor locations (``groups``: per location, its channel names): see the module's text."""
    groups = _without_system_suffix([list(g) for g in groups])
    prefix = _shared_prefix([n for g in groups for n in g])
    out = []
    for g in groups:
        names = [n[len(prefix):].strip() for n in g]
        stem = os.path.commonprefix(names) if len(names) > 1 else ""
        out.append("/".join([names[0]] + [n[len(stem):] or n for n in names[1:]]))
    return out


def _without_system_suffix(groups: List[List[str]]) -> List[List[str]]:
    """The names without the number a CTF system writes after every one (``-4304``: the same for all)."""
    flat = [n for g in groups for n in g]
    ends = {_suffix(n) for n in flat}
    suffix = ends.pop() if len(ends) == 1 else ""
    return [[n[:-len(suffix)] for n in g] for g in groups] if suffix else groups


def _suffix(name: str) -> str:
    """A name's system number (``-4304`` of ``MLC11-4304``), "" without one."""
    m = re.search(r"-\d+$", name)
    return m.group(0) if m else ""


def _shared_prefix(flat: List[str]) -> str:
    """The letters every name starts with (``MEG``), left out of the labels; never the whole of a name ("Cz" and "C3"
    share "C"), never one letter (BioSemi's banks), never when what follows is not a number."""
    prefix = os.path.commonprefix(flat) if len(flat) > 1 else ""
    prefix = re.match(r"[A-Za-z _-]*", prefix).group(0)
    if len(prefix.strip(" _-")) < 2 or any(len(n) <= len(prefix) for n in flat):
        return ""
    return prefix if re.search(r"[0-9]", "".join(n[len(prefix):][:1] for n in flat)) else ""


def names_2d(groups: Sequence[Sequence[str]], xy) -> dict:
    """A 2-D map's names: a label per location (``groups``) at its place (``xy``, the map's coordinates)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    return {"text": compact_names(groups), "x": arr(xy[:, 0], "f4"), "y": arr(xy[:, 1], "f4")}


def names_3d(sensors: List[dict], centers: Dict[str, np.ndarray], middle) -> dict:
    """A 3-D map's names: a label per sensor location (a MEGIN location's channels once), just beyond its sensor
    (``centers``: each channel's drawn center, m) along its outward direction (a coil's normal, else away from
    ``middle``), which the page also tests against the reader's direction."""
    by_loc: Dict[tuple, List[dict]] = {}
    for s in sensors:
        if s["name"] in centers:
            by_loc.setdefault(tuple(np.round(np.asarray(s["pos"], float), 4)), []).append(s)
    groups = [sorted((s["name"] for s in members), key=lambda n: (n[-1:] != "1", n)) for members in by_loc.values()]
    at, out = [], []
    for members, names in zip(by_loc.values(), groups):
        c = np.mean([centers[n] for n in names], axis=0)
        n = outward(members[0], c, np.asarray(middle, float))
        at.append(c + n * OUTWARD)
        out.append(n)
    at, out = np.array(at), np.array(out)
    return {"text": compact_names(groups), "at": arr(at.ravel(), "f4"), "normal": arr(out.ravel(), "f4")}


def outward(s: dict, c: np.ndarray, middle: np.ndarray) -> np.ndarray:
    """A sensor's outward direction: its coil's normal (pointing away from ``middle``), else from ``middle`` to it."""
    ez = np.asarray(s.get("ez", np.full(3, np.nan)), float)
    away = c - middle
    if s["kind"] != "eeg" and np.all(np.isfinite(ez)) and np.linalg.norm(ez) > 0:
        ez = ez / np.linalg.norm(ez)
        return ez if np.dot(ez, away) >= 0 else -ez
    return away / (np.linalg.norm(away) or 1.0)


__all__ = ["CONTROL", "OUTWARD", "compact_names", "names_2d", "names_3d", "outward"]
