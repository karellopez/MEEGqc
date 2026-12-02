"""What a page's Plot settings panel lists, written once in the page (M3.1h).

The Plot settings panel of every report page (the button at its top right:
``meg_qc.plotting.meg_qc_plots._PLOT_SETTINGS_JS``) lists the controls of the
page's figures by plot kind: of each figure it reads its kind and, of each of
its controls, the title and the buttons' labels. It read them from the
figures' payloads, so opening it parsed every payload of the page (MOUS's
dataset QA page: the JavaScript heap from 21 to 1,116 MB, every payload
element emptied). Each figure's :func:`entry` is kept as the figure is stored
(:mod:`meg_qc.plotting.lazy_figures`), and :func:`element_html` writes them
once in the page, in a JSON element of class ``plot-settings`` before the
templates and payloads: each different entry once, and each figure's by its
payload's id, so the panel reads what it lists for the figures of its page
(of its file, in a split folder: every file holds the element) without
reading a payload. A figure without a control is not in it: the panel lists
nothing of such a figure.

The panel groups the figures by kind and its options by the controls'
titles, named here for every figure as it goes into its page:
:func:`infer_figure_kind` (Topography 3D, Heatmap, Distribution, ...) and
:func:`infer_updatemenu_title` (a control common to many figures has one
title, so the panel shows it once and it drives them all).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import plotly.graph_objects as go

from meg_qc.plotting.payload_json import payload_text

#: The class of the page's element of what the panel lists.
ELEMENT_CLASS = "plot-settings"
#: The title of the axis-label size control (:mod:`meg_qc.plotting.lazy_figures`).
AXIS_SIZE_MENU = "Axis label/ticks size level"


def entry(kind: str, controls: List[dict]) -> Optional[str]:
    """What the panel lists of a figure of ``kind`` with ``controls`` (as a
    payload holds them): its kind and each control's title and buttons'
    labels, as JSON text; None for a figure without a control."""
    if not controls:
        return None
    listed = [{"title": control.get("title"),
               "buttons": [{"label": button.get("label")} for button in control.get("buttons", ())]}
              for control in controls]
    return payload_text({"kind": kind, "controls": listed})


def element_html(prefix: str, entries: Dict[str, str]) -> str:
    """The page's element of what the panel lists (``entries``: each
    figure's :func:`entry` by its payload's id, in the page's order): every
    different entry once (``entries``), and each figure's by its payload's
    id (``of``)."""
    texts: Dict[str, int] = {}
    of = {payload_id: texts.setdefault(text, len(texts)) for payload_id, text in entries.items()}
    body = '{"entries":[' + ",".join(texts) + '],"of":' + payload_text(of) + "}"
    body = body.replace("</", "<\\/")
    return f"<script id='{prefix}-plot-settings' class='{ELEMENT_CLASS}' type='application/json'>{body}</script>"


# ---------------------------------------------------------------------------
# What a control is called, and what kind of figure it controls
# ---------------------------------------------------------------------------

#: Words in a control's button labels and the title they give it, tried in
#: this order (the first that matches names the control).
_LABEL_TITLES = (
    ("heat:", "Heat summary variant"),
    ("top:", "Top profile summary"),
    ("right:", "Right profile summary"),
    ("cap", "3D cap display"),
)


def infer_updatemenu_title(menu, idx: int) -> str:
    """Infer a readable external control title from updatemenu semantics.

    Every control should get a descriptive title (never a generic "Figure
    control N") so the Plot settings panel can show and deduplicate it cleanly.
    Tried in order: the menu's own name, its buttons' labels, the properties
    its buttons change, a 1-8 size slider; else "Figure control <n>".
    """
    explicit = str(getattr(menu, "name", "") or "").strip()
    if explicit:
        return explicit
    buttons = list(getattr(menu, "buttons", []) or [])
    labels = _button_labels(buttons)
    arg_keys = _argument_keys(buttons)
    return (_title_from_labels(" ".join(label.lower() for label in labels)) or _title_from_properties(arg_keys)
            or _size_slider_title(labels, _button_methods(buttons), arg_keys) or f"Figure control {idx + 1}")


def _button_labels(buttons) -> List[str]:
    return [str(getattr(btn, "label", "") or "").strip() for btn in buttons]


def _button_methods(buttons) -> set:
    return {str(getattr(btn, "method", "") or "").lower() for btn in buttons}


def _argument_keys(buttons) -> set:
    """The properties the buttons change (the keys of their first argument)."""
    arg_keys: set[str] = set()
    for btn in buttons:
        args = getattr(btn, "args", None)
        if isinstance(args, (list, tuple)) and args and isinstance(args[0], dict):
            arg_keys.update(str(k) for k in args[0].keys())
    return arg_keys


def _title_from_labels(low: str) -> Optional[str]:
    """A title from the buttons' labels (lower case, joined), or None."""
    for word, title in _LABEL_TITLES:
        if word in low:
            return title
    if low.startswith("channels:") or "natural order" in low or "sorted (high" in low:
        return "Channel order"
    if "always show" in low or "show on hover" in low:
        return "Channel labels"
    return None


def _title_from_properties(arg_keys: set) -> Optional[str]:
    """A title from what the buttons change, or None."""
    if "xaxis.type" in arg_keys:
        return "X axis scale"
    if "yaxis.type" in arg_keys:
        return "Y axis scale"
    if any(("colorscale" in k) or ("reversescale" in k) for k in arg_keys):
        return "Color map"
    if "mode" in arg_keys:
        return "Channel labels"
    return None


def _size_slider_title(labels: List[str], methods: set, arg_keys: set) -> Optional[str]:
    """The title of a 1-8 size slider, or None when the buttons are not one."""
    if not (labels and all(label in {str(i) for i in range(1, 9)} for label in labels)):
        return None
    if "relayout" in methods:
        return AXIS_SIZE_MENU
    if "marker.size" in arg_keys:
        return "Dot size level"
    if "line.width" in arg_keys:
        return "Line thickness level"
    return "Style level"


#: Trace types that make a figure of a kind, tried in this order.
_KINDS_BY_TRACE_TYPE = (
    ({"scatter3d", "mesh3d", "surface", "cone"}, "Topography 3D"),
    ({"heatmap"}, "Heatmap"),
    ({"box", "violin", "histogram"}, "Distribution"),
)


def infer_figure_kind(fig: go.Figure) -> str:
    """Classify a figure into a coarse plot kind for the Plot settings
    per-type controls: Topography 3D / Topography 2D / Heatmap / Distribution /
    Line / spectrum / Other. Inferred from the figure's traces so no per-metric
    tagging is required.
    """
    data = list(getattr(fig, "data", []) or [])
    types = {str(getattr(t, "type", "") or "scatter").lower() for t in data}
    for kind_types, kind in _KINDS_BY_TRACE_TYPE:
        if types & kind_types:
            return kind
    if any(_colored_per_point(t) for t in data):
        return "Topography 2D"
    if any(_drawn_as_line(t) for t in data):
        return "Line / spectrum"
    return "Other"


def _colored_per_point(trace) -> bool:
    """2D topography: a scatter whose markers are color-mapped PER POINT
    (sensor values over positions), i.e. a color scale/bar AND an array of
    colors."""
    marker = getattr(trace, "marker", None)
    if marker is None:
        return False
    color = getattr(marker, "color", None)
    has_scale = (getattr(marker, "colorbar", None) is not None
                 or bool(getattr(marker, "showscale", None))
                 or getattr(marker, "colorscale", None) is not None)
    return bool(has_scale and color is not None and not isinstance(color, str))


def _drawn_as_line(trace) -> bool:
    """Line / spectrum: a scatter trace drawn with lines (PSD, amplitude
    curves)."""
    typ = str(getattr(trace, "type", "") or "scatter").lower()
    if typ not in ("scatter", "scattergl"):
        return False
    mode = str(getattr(trace, "mode", "") or "").lower()
    return "lines" in mode or ("markers" not in mode and "text" not in mode)
