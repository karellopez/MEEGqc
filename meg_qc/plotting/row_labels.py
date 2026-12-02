"""The channel names of a channel x epoch map, stored once in its payload (M3.1h).

A channel x epoch map (the dataset-level reports' and the subject report's)
names each cell's channel in its hover (``Channel: %{customdata}``). plotly.js
reads a heatmap's hover data cell by cell, so the map's ``customdata`` holds
the channel's name in every cell of its row, and its controls (the "Heat
summary variant" and "Channel order" buttons) give it every variant again,
with the names its right profile shows: 61.8 % of a MOUS map's payload were
these names.

:func:`store_once` keeps each list of names once in the payload
(``rowLabels``): a list of names that is a ``customdata`` of the figure's
traces or of the data updates its controls give them, as text whose every row
is one name repeated over two columns or more. Each ``customdata`` that holds
such a list then names it instead: ``{"rowLabels": i}`` for the list itself
(a profile's names), ``{"rowLabels": i, "columns": n}`` for its rows each its
name repeated ``n`` times (a map's). The page's script puts them back before
plotly.js is given the figure or a control
(:data:`meg_qc.plotting.report_page.ROW_LABELS_JS`), so every hover and every
control gives what it gave. Nothing else is changed.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from meg_qc.plotting.control_arrays import data_updates

#: The key of a payload's lists of names, and the key a ``customdata`` names one by.
PAYLOAD_KEY = "rowLabels"
#: How many columns a ``customdata`` of rows each one name repeated has.
COLUMNS = "columns"

#: A place holding a ``customdata``: the dict or list holding it and its key or index.
_Place = Tuple[object, object]


def store_once(figure: dict, controls: List[dict]) -> list:
    """Take out of ``figure``'s traces and its ``controls`` (a payload's,
    changed in place) each list of names a ``customdata`` holds as rows of
    two columns or more (:mod:`meg_qc.plotting.row_labels`), and name it in
    every ``customdata`` that holds it. Returns the lists, in the order they
    are first held (empty when none is)."""
    found = [(place, _held(_get(place))) for place in _places(figure, controls)]
    index: Dict[tuple, int] = {}
    for _place, (names, columns) in found:
        if columns is not None and columns > 1:
            index.setdefault(names, len(index))
    for place, (names, columns) in found:
        if names in index:
            _set(place, _reference(index[names], columns))
    return [list(names) for names in index]


def _held(value) -> Tuple[Optional[tuple], Optional[int]]:
    """The names a ``customdata`` holds and its number of columns: rows of
    one name each (:func:`_rows`), a list of names (columns None), or
    neither (None, None)."""
    return _rows(value) or (_names(value), None)


def _reference(index: int, columns: Optional[int]) -> dict:
    """What a ``customdata`` holding the list ``index`` (as rows of
    ``columns`` columns, or as itself) names it by."""
    reference = {PAYLOAD_KEY: index}
    if columns is not None:
        reference[COLUMNS] = columns
    return reference


def _places(figure: dict, controls: List[dict]) -> Iterator[_Place]:
    """Every ``customdata`` of the figure: each trace's, and each entry of
    the data updates its restyle and update buttons give the traces."""
    for trace in figure.get("data") or []:
        if "customdata" in trace:
            yield trace, "customdata"
    for control in controls:
        for button in control.get("buttons", ()):
            for update, _traces in data_updates(button):
                values = update.get("customdata")
                if isinstance(values, list):
                    yield from ((values, place) for place in range(len(values)))


def _get(place: _Place):
    holder, key = place
    return holder[key]


def _set(place: _Place, value) -> None:
    holder, key = place
    holder[key] = value


def _rows(value) -> Optional[Tuple[tuple, int]]:
    """The names and the number of columns of text whose every row is one
    name repeated over its columns (a list of lists, or a numpy array of two
    dimensions); None for anything else."""
    rows = _as_list(value, 2)
    if not rows or not all(isinstance(row, list) and row for row in rows):
        return None
    columns = len(rows[0])
    if not all(_one_name(row, columns) for row in rows):
        return None
    return tuple(row[0] for row in rows), columns


def _one_name(row: list, columns: int) -> bool:
    """True when ``row`` is ``columns`` times one name."""
    return len(row) == columns and isinstance(row[0], str) and row.count(row[0]) == columns


def _names(value) -> Optional[tuple]:
    """A list of names (strings, as a list or a numpy array of one
    dimension); None for anything else."""
    names = _as_list(value, 1)
    if not names or not all(isinstance(name, str) for name in names):
        return None
    return tuple(names)


def _as_list(value, dimensions: int) -> Optional[list]:
    """``value`` as a list: a list as it is, a numpy array of
    ``dimensions`` dimensions as its ``tolist()``; None for anything else."""
    if isinstance(value, np.ndarray):
        return value.tolist() if value.ndim == dimensions else None
    return value if isinstance(value, list) else None
