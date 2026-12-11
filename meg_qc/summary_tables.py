"""The numbers and the cells of MEEGqc's summaries: finite values, numpy's
quantiles without its loop over every slice (:func:`nan_quantile`), the
quantile profiles over channels, and the cells of a summary table (a missing
or non-finite number written ``n/a``).

The bottom of the summaries (:mod:`meg_qc.summaries`): every other summary
module uses these, and this one imports none of them.
"""
from __future__ import annotations

import contextlib
import math
import warnings
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

#: The quantiles the dataset tables give, in order.
QUANTILES = (("q05", 0.05), ("q25", 0.25), ("q50", 0.50), ("q75", 0.75), ("q95", 0.95))
#: The epoch profile fields, in EpochSummary's order.
PROFILE_FIELDS = ("q05", "q25", "q50", "q75", "q95", "mean", "top5")


def finite_values(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    return arr[np.isfinite(arr)]


def finite_or_nan(value: float) -> float:
    return float(value) if np.isfinite(value) else float("nan")


def nan_quantile(values, q, axis: int = 0) -> np.ndarray:
    """``np.nanquantile(values, q, axis=axis)``, the same numbers bit for bit,
    without numpy's loop over every one-dimensional slice.

    numpy computes a quantile that skips NaN slice by slice in Python
    (``apply_along_axis``): 240,000 slices for the heatmaps of one long
    recording, most of a dataset summary's time. This takes numpy's linear
    method as it is, every operation in its order: per slice the ``n``
    numbers sorted, the index ``(n - 1) * q``, its floor and the next index
    (both the last number at or above ``n - 1``), the weight ``index -
    floor``, and numpy's interpolation ``a + (b - a) * w``, ``b - (b - a) *
    (1 - w)`` from a weight of 0.5. A slice without a number gives NaN
    (its values are NaN; numpy warns too). numpy orders +0.0 and -0.0 as it
    happens to, so an array holding a -0.0 is left to numpy."""
    arr = np.moveaxis(np.asarray(values, dtype=float), axis, 0)
    flat = arr.reshape(arr.shape[0], -1)
    if np.any(np.signbit(flat) & (flat == 0)):
        return np.nanquantile(values, q, axis=axis)
    qs = np.asarray(q, dtype=float)
    ordered = np.sort(flat, axis=0)  # NaN last
    n = np.count_nonzero(~np.isnan(flat), axis=0)
    index = (n - 1) * qs.reshape(-1, 1)
    previous = np.floor(index)
    following = previous + 1
    above = index >= (n - 1)
    previous[above] = -1
    following[above] = -1
    below = index < 0
    previous[below] = 0
    following[below] = 0
    weight = index - previous
    last = np.maximum(n - 1, 0)
    columns = np.arange(flat.shape[1])
    a = ordered[np.where(previous < 0, last, previous).astype(np.intp), columns]
    b = ordered[np.where(following < 0, last, following).astype(np.intp), columns]
    with np.errstate(invalid="ignore"):  # inf - inf: NaN, as numpy's
        difference = b - a
        out = a + difference * weight
        upper = weight >= 0.5
        out[upper] = (b - difference * (1 - weight))[upper]
    return out.reshape(qs.shape + arr.shape[1:])


def profile_quantiles(matrix: np.ndarray) -> Dict[str, np.ndarray]:
    q = nan_quantile(matrix, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
    mean_ = np.nanmean(matrix, axis=0)
    top5 = np.full(matrix.shape[1], np.nan, dtype=float)
    for idx in range(matrix.shape[1]):
        col = finite_values(matrix[:, idx])
        if col.size == 0:
            continue
        k = min(5, col.size)
        top5[idx] = float(np.mean(np.sort(col)[-k:]))
    return {"q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4], "mean": mean_, "top5": top5}


def safe_dict(val):
    return val if isinstance(val, dict) else {}


# --------------------------------------------------------------------------- #
# A summary table's cells
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def quiet():
    """numpy's warnings about a slice with no number (a channel whose every
    epoch is missing, padded matrix cells): the value is NaN, written as
    ``n/a``, and a calculation's log has no use for the warning."""
    with warnings.catch_warnings():
        for message in ("All-NaN slice encountered", "Mean of empty slice", "Degrees of freedom <= 0"):
            warnings.filterwarnings("ignore", message=message, category=RuntimeWarning)
        yield


def na(value):
    """A cell or a JSON value: None for a missing or non-finite number."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def table(rows: List[Dict[str, object]], columns: Sequence[str]) -> pd.DataFrame:
    """A summary table: its columns in order, every missing value (and an
    empty text) written as ``n/a``, the BIDS rule for tables."""
    frame = pd.DataFrame([{c: na(r.get(c)) for c in columns} for r in rows], columns=list(columns),
                         dtype=object)
    frame = frame.where(frame.notna(), "n/a")
    return frame.where(frame != "", "n/a")
