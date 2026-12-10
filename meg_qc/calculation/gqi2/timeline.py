"""GQI 2's Muscle and Head motion families and the headline, usable data.

Muscle (9.3): the percent of time in muscle events, from the muscle metric's
own z-score trace (its ``Muscle`` table): the samples above its threshold
(``[Muscle] threshold_muscle``), with the gaps between them shorter than
``min_length_good`` filled, as MNE's ``annotate_muscle_zscore`` makes its
annotations. Not a count: GQI 1's "muscle events" count scored samples above
the threshold over the samples scored, a switch (plan 9.1, item 2; M3.0b
defect (4)), which GQI 1 keeps.

Head motion (MEG with head localization): the percent of time the head was
farther than ``[Head_movement] displacement_threshold_mm`` from where it
started, with the largest displacement and the mean framewise displacement,
as the head motion metric measured them.

Usable data, the headline: the percent of time and the percent of channels
free of every problem GQI 2 detected that costs data, each problem counted
once (their union): segments lost, muscle events, blinks and head farther
than the threshold, on a grid of :data:`GRID_STEP`; channels flat or
unusually variable. Line noise is not among them: a notch filter removes it
without losing time or channels (its family scores it).
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from meg_qc.calculation.gqi2.definitions import GRID_STEP


def _table(derivs: Sequence, name: str) -> Optional[pd.DataFrame]:
    found = next((d.content for d in derivs or () if getattr(d, "name", "") == name), None)
    return found if isinstance(found, pd.DataFrame) else None


def fill_short_gaps(mask: np.ndarray, shortest: int) -> np.ndarray:
    """``mask`` with every run of False shorter than ``shortest`` samples
    between two True runs made True."""
    out = mask.copy()
    on = np.flatnonzero(mask)
    if on.size < 2:
        return out
    gaps = np.flatnonzero(np.diff(on) > 1)
    for g in gaps:
        start, stop = on[g] + 1, on[g + 1]
        if stop - start < shortest:
            out[start:stop] = True
    return out


def muscle_mask(derivs: Sequence, threshold: float, min_length_good: float) -> Optional[Tuple[np.ndarray, float]]:
    """The muscle metric's samples in muscle events and their rate, from its
    ``Muscle`` table; None without one."""
    table = _table(derivs, "Muscle")
    if table is None or "scores_muscle" not in table or "data_times" not in table:
        return None
    scores = pd.to_numeric(table["scores_muscle"], errors="coerce").to_numpy(dtype=float)
    times = pd.to_numeric(table["data_times"], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(scores) & np.isfinite(times)
    scores, times = scores[keep], times[keep]
    if scores.size < 2:
        return None
    sfreq = 1.0 / float(np.median(np.diff(times)))
    mask = fill_short_gaps(scores > threshold, int(round(min_length_good * sfreq)))
    return mask, sfreq


def muscle_family(derivs: Sequence, muscle_settings: dict) -> dict:
    """The Muscle family's record (no ``status``: the caller says it)."""
    found = muscle_mask(derivs, float(muscle_settings["threshold_muscle"][0]),
                        float(muscle_settings.get("min_length_good", 0.2)))
    if found is None:
        return {"value": None}
    mask, sfreq = found
    return {"value": round(100.0 * float(mask.mean()), 4), "seconds": round(float(mask.sum()) / sfreq, 3),
            "threshold_z": float(muscle_settings["threshold_muscle"][0]),
            "min_length_good_s": float(muscle_settings.get("min_length_good", 0.2)),
            "intervals_s": _intervals(mask, sfreq)}


def _intervals(mask: np.ndarray, sfreq: float) -> list:
    """The runs of True of ``mask`` as ``[start, stop]`` seconds."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return [[round(a / sfreq, 3), round(b / sfreq, 3)] for a, b in zip(edges[::2], edges[1::2])]


def head_family(head_simple: Optional[dict], derivs: Sequence) -> dict:
    """The Head motion family's record from the head motion metric's
    simple metric and its ``HeadMotion`` table (no ``status``)."""
    head = head_simple or {}
    if "percent_time_above_displacement" not in head:
        return {"value": None, "why": str(head.get("reason") or head.get("description") or "")}
    table = _table(derivs, "HeadMotion")
    above = []
    if table is not None and "displacement" in table:
        threshold = float(head.get("displacement_threshold_mm", 5.0))
        t = pd.to_numeric(table["t"], errors="coerce").to_numpy(dtype=float)
        d = pd.to_numeric(table["displacement"], errors="coerce").to_numpy(dtype=float)
        above = [[round(float(x), 3), round(float(x) + 1.0, 3)] for x, y in zip(t, d) if y > threshold]
    return {"value": float(head["percent_time_above_displacement"]),
            "max_displacement_mm": head.get("max_displacement_mm"), "fd_mean_mm": head.get("fd_mean_mm"),
            "displacement_threshold_mm": head.get("displacement_threshold_mm"),
            "coverage_percent": head.get("coverage_percent"), "source": head.get("source"),
            "intervals_s": above}


def mark(grid: np.ndarray, intervals: Iterable) -> None:
    """Mark the grid bins ``intervals`` (seconds) cover."""
    for start, stop in intervals:
        grid[int(np.floor(start / GRID_STEP)):int(np.ceil(stop / GRID_STEP))] = True


def usable_time(duration_s: float, interval_lists: Iterable[Iterable]) -> Optional[float]:
    """The percent of the recording no interval of ``interval_lists`` covers."""
    bins = int(np.ceil(duration_s / GRID_STEP))
    if bins <= 0:
        return None
    grid = np.zeros(bins, dtype=bool)
    for intervals in interval_lists:
        mark(grid, intervals)
    return round(100.0 * (1.0 - grid[:bins].mean()), 4)


def usable_channels(total: int, bad: Iterable[str]) -> Optional[float]:
    """The percent of the ``total`` channels not among ``bad``."""
    return round(100.0 * (total - len(set(bad))) / total, 4) if total else None
