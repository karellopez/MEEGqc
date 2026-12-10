"""The multi-dataset report's figure of the datasets side by side (M3.3c3).

:func:`dataset_means`: one row per dataset, a dot at the mean of its recordings' values of one quality metric (or one
share the thresholds flag, or the GQI) in its dataset's color, and a bar over the middle half of its recordings (from
their 25th to their 75th percentile), so a dataset whose recordings spread widely is told from one whose recordings
agree. The datasets keep the order they were given, the first at the top; the figure is as tall as its rows need, so
hundreds of datasets stay readable (each named on the left). The hover gives the dataset, its mean, its middle half
and how many recordings it holds.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from meg_qc.report.figures.common import arr, axis, num, spec

#: The height of a dataset's row (px).
ROW = 26


def dataset_means(rows: Sequence[Tuple[str, np.ndarray, str]], x_title: str, unit: str, *,
                  help: Optional[str] = None) -> Optional[dict]:
    """``rows``: (dataset, its recordings' values, its color); a dataset without a finite value is left out. None
    when no dataset has one."""
    kept = [k for k in (_summary(*row) for row in rows) if k is not None]
    if not kept:
        return None
    means, lo, hi = np.array([k[1:4] for k in kept], dtype=float).T
    data = [{"type": "scatter", "x": arr(means), "y": [k[0] for k in kept], "mode": "markers", "name": "Dataset mean",
             "marker": {"size": 11, "color": [k[5] for k in kept], "line": {"width": 1, "color": "@u:fg/0.55"}},
             "error_x": {"type": "data", "symmetric": False, "array": arr(hi - means), "arrayminus": arr(means - lo),
                         "color": "@u:fg2/0.7", "thickness": 3, "width": 0},
             "customdata": [_hover(k, unit) for k in kept], "hovertemplate": "%{customdata}<extra></extra>"}]
    height = max(200, ROW * len(kept) + 110)
    return spec(data, {"xaxis": axis(_titled(x_title, unit)),
                       "yaxis": {"automargin": True, "type": "category",
                                 # the first dataset at the top, half a row of room above and below the rows
                                 "range": [len(kept) - 0.4, -0.6]},
                       "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": False, "hovermode": "closest"},
                kind="Scatter", size=((300, height), (420, height)), help=help)


def _titled(title: str, unit: str) -> str:
    """The axis title with its unit, unless it names it already ("Muscle events per minute")."""
    return title + (f" ({unit})" if unit and not title.endswith(unit) else "")


def _summary(name: str, values, color: str) -> Optional[tuple]:
    """(dataset, mean, 25th and 75th percentile, count, color) of a dataset's finite values (None without one)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return (name, float(v.mean()), *np.percentile(v, [25, 75]), int(v.size), color) if v.size else None


def _hover(k: tuple, unit: str) -> str:
    """A dataset's hover: its mean over how many recordings and its middle half."""
    with_unit = f" {unit}" if unit else ""
    return (f"{k[0]}<br>mean of {k[4]} recording{'s' if k[4] != 1 else ''}: {num(k[1])}{with_unit}<br>middle half: "
            f"{num(k[2])} to {num(k[3])}{with_unit}")


__all__ = ["ROW", "dataset_means"]
