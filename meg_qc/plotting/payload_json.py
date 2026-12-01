"""The JSON of a report figure's payload, as plotly writes it.

A report stores each figure as JSON in its page
(:mod:`meg_qc.plotting.lazy_figures`): the JSON of a copy of the figure
(``go.Figure(fig)``, whose keys plotly orders), written by plotly's
``PlotlyJSONEncoder`` (a numpy array in binary form since plotly 6, as a
list before; dates as text; a NaN or an infinity as null). Both are made
here, faster: the text every byte as plotly writes it, the copy with every
value of the figure.

The copy (:func:`page_copy`, :func:`page_json`) is made without what plotly
would check and copy again for nothing: the figure's update menus, which the
page draws as controls under the figure, and its template, given back to the
copy's JSON, with its numbers held in lists written as plotly writes arrays
(:mod:`meg_qc.plotting.trace_arrays`).

The text (:func:`payload_text`): plotly's encoder writes the JSON and then,
whenever the text holds the letters ``NaN`` or ``Infinity`` anywhere, parses
the whole text back and writes it again, so that a NaN or an infinity
becomes null. The letters turn up in a label, or by chance in the base64
text plotly makes of a numeric array (41 of the 225 figures of CamCAN's
three subject reports, each a few megabytes, none with a NaN), so most of
those second writings change nothing; :func:`payload_text` writes plotly's
text once where the second writing would give the same text.
"""

from __future__ import annotations

import json
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder

from meg_qc.plotting.trace_arrays import binary_arrays

SEPARATORS = (",", ":")

#: A figure's update menu: as its ``to_plotly_json()`` gives it, and the menu.
Menu = Tuple[Dict[str, object], object]


class PageCopy(NamedTuple):
    """The copy a figure is put into its page as (:func:`page_copy`)."""

    #: The copy, made with an empty template.
    figure: go.Figure
    #: The figure's update menus, taken out of the copy (each with its
    #: ``to_plotly_json()``), and those added: the controls drawn under it.
    menus: List[Menu]
    #: The figure's template as a copy holds it, put back into the copy's
    #: JSON (:func:`page_json`); None when the copy has the figure's.
    template: Optional[Dict[str, object]]


def page_copy(fig: go.Figure, *, with_menus: bool = False) -> PageCopy:
    """``go.Figure(fig)``, the copy a figure is put into its page as (its
    JSON is the copy's, whose keys plotly orders), made without what plotly
    would check and copy again for nothing: the figure's update menus
    (unless ``with_menus``), which the page draws as controls and never puts
    into the copy (the channel x epoch heatmaps' menus hold every variant of
    their data), and its template, a few hundred values checked again in
    every copy, given back to the copy's JSON in the place plotly gives it
    (:func:`page_json`). An empty template is copied as it is (plotly writes
    a copied empty template its own way)."""
    layout = fig.layout.to_plotly_json()
    menus = [] if with_menus or not fig.layout.updatemenus else list(zip(layout.pop("updatemenus"),
                                                                         fig.layout.updatemenus))
    template = _copied_template(layout["template"]) if layout.get("template") else None
    if template is not None:
        layout["template"] = {}
    return PageCopy(go.Figure(data=fig.data, layout=layout, frames=fig.frames), menus, template)


#: Templates as plotly copies them, by their JSON (:func:`_copied_template`).
_TEMPLATES: Dict[str, Dict[str, object]] = {}


def _copied_template(template: Dict[str, object]) -> Optional[Dict[str, object]]:
    """A figure's template (its ``to_plotly_json()``) as a copy of the figure
    holds it, checked by plotly once for every figure that has it (plotly
    orders a copy's keys: a figure's default template keeps the order it was
    read in); None for a template this cannot tell apart from another."""
    try:
        key = json.dumps(template)
    except (TypeError, ValueError):
        return None
    if key not in _TEMPLATES:
        _TEMPLATES[key] = go.layout.Template(template).to_plotly_json()
    return _TEMPLATES[key]


def page_json(page: PageCopy) -> Dict[str, object]:
    """The copy's ``to_plotly_json()`` with the figure's template, its
    traces' lists of numbers written as plotly writes their arrays
    (:func:`meg_qc.plotting.trace_arrays.binary_arrays`)."""
    figure = page.figure.to_plotly_json()
    binary_arrays(figure)
    if page.template is not None:
        figure["layout"]["template"] = page.template
    return figure


class _WrittenOnce(PlotlyJSONEncoder):
    """Plotly's encoder without its second writing; with ``allow_nan=False``
    it refuses a NaN or an infinity (ValueError) instead of writing one."""

    def encode(self, o):
        return json.JSONEncoder.encode(self, o)


_ONCE = _WrittenOnce(separators=SEPARATORS, allow_nan=False)

#: Values written as they are: no dict can be inside them.
_LEAVES = (str, int, float, type(None), np.generic)


def payload_text(payload) -> str:
    """``json.dumps(payload, cls=PlotlyJSONEncoder, separators=(",", ":"))``,
    the same text.

    A payload holding no NaN and no infinity is written once: plotly's
    second writing, which parses the text back, gives the text it parsed
    when every key of every dict in the payload is a string (a dict with the
    key 1 and the key "1" would come back with one of them). A payload with
    a NaN or an infinity, or one this cannot tell, is written by plotly's
    encoder itself."""
    try:
        text = _ONCE.encode(payload)
    except ValueError:  # a NaN or an infinity: plotly's encoder makes each null
        return json.dumps(payload, cls=PlotlyJSONEncoder, separators=SEPARATORS)
    if ("NaN" in text or "Infinity" in text) and not _string_keys_only(payload):
        return json.dumps(payload, cls=PlotlyJSONEncoder, separators=SEPARATORS)
    return text


def _string_keys_only(value) -> bool:
    """True when every dict in ``value`` (and in its dicts, lists, tuples
    and numpy arrays of objects) has only string keys and nothing in it is
    of a kind plotly's encoder turns into something else (a plotly object,
    a pandas value, a date): False when that cannot be told."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                return False
            children = item.values()
        elif isinstance(item, np.ndarray):
            children = item.flat if item.dtype == object else ()
        elif isinstance(item, (list, tuple)):
            children = item
        else:
            return False
        stack.extend(child for child in children if not isinstance(child, _LEAVES))
    return True
