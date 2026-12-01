"""The figures of a report page, drawn by the browser when they come into view.

Every report (the subject report, the dataset QA and QC reports, the
multi-dataset reports) puts its Plotly figures into its page here. Each figure
is stored in the page as a JSON payload (a ``<script type='application/json'>``
element, :func:`payload_script_tags_html`) beside a placeholder ``div``
(:func:`register_lazy_figure`); the page's script draws a figure when its tab
is shown, so a page of hundreds of figures opens at once. A figure's controls
(Plotly update menus) are taken out of the figure and drawn as buttons under
it (:func:`extract_figure_controls`), each named for what it changes
(:func:`infer_updatemenu_title`), and the page's Plot settings panel groups
the figures by kind (:func:`infer_figure_kind`).

One page is built at a time: :func:`start_page` empties the store and sets
what differs between the reports' pages: the prefix of the figures' ids, the
text shown where a figure could not be made, and the height of a figure that
sets none.
"""

from __future__ import annotations

import html
import json
import re
from itertools import count
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder

from meg_qc.plotting.style_controls import attach_matching_style_controls

#: The figures of the page being built: each payload's JSON, by payload id.
LAZY_PLOT_PAYLOADS: Dict[str, str] = {}

#: What the page being built sets (:func:`start_page`).
_page: Dict[str, object] = {}


def start_page(
    *,
    id_prefix: str = "lazy",
    empty_text: str = "No distribution is available for this section.",
    default_height: int = 640,
) -> None:
    """Start a report page: no figure stored, the figures numbered from 1.

    ``id_prefix`` begins every figure's ids (``<prefix>-plot-<n>`` for its
    placeholder, ``<prefix>-payload-<n>`` for its payload), ``empty_text`` is
    shown where a figure could not be made, ``default_height`` (pixels) is
    the height of a figure that sets none (:func:`figure_to_div`)."""
    LAZY_PLOT_PAYLOADS.clear()
    _page.update(id_prefix=id_prefix, empty_text=empty_text, default_height=default_height, numbers=count(1))


start_page()


def payload_script_tags_html() -> str:
    """Return inline JSON script tags for lazily rendered Plotly payloads."""
    return "".join(
        f"<script id='{payload_id}' type='application/json'>{payload_json}</script>"
        for payload_id, payload_json in LAZY_PLOT_PAYLOADS.items()
    )


def register_lazy_figure(fig: go.Figure, *, height_px: str, controls: Optional[List[Dict[str, object]]] = None) -> str:
    """Store ``fig`` as a payload of the page and return its placeholder: a
    ``div`` of ``height_px`` the page's script draws the figure into, and
    the panel its ``controls`` are drawn in."""
    number = next(_page["numbers"])
    fig_id = f"{_page['id_prefix']}-plot-{number}"
    payload_id = f"{_page['id_prefix']}-payload-{number}"
    payload_json = json.dumps(
        {
            "figure": fig.to_plotly_json(),
            "config": {"responsive": True, "displaylogo": False},
            "controls": controls or [],
            "kind": infer_figure_kind(fig),
        },
        cls=PlotlyJSONEncoder,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    LAZY_PLOT_PAYLOADS[payload_id] = payload_json
    return (
        "<div class='lazy-plot-wrap'>"
        f"<div id='{fig_id}' class='js-lazy-plot' data-payload-id='{payload_id}' "
        f"style='height:{height_px}; width:100%;'></div>"
        "<div class='plot-controls'></div>"
        "</div>"
    )


def figure_to_div(
    fig: Optional[go.Figure],
    *,
    include_axis_size_control: bool = True,
    include_plot_controls: bool = True,
) -> str:
    """A dataset-level report's figure in its page: its title as HTML above
    it, then the figure, drawn when shown, with its controls under it (with
    ``include_plot_controls`` the line and dot controls every figure with
    controls gets, as the subject report does; a figure that already has them
    keeps its own; with ``include_axis_size_control`` the axis-label size
    control). ``None`` (no figure) is the page's text for that."""
    if fig is None:
        return f"<p>{_page['empty_text']}</p>"
    fig_out = go.Figure(fig)

    # Zone 1: the title as an independent HTML block. Zone 2 (the legend)
    # stays inside the Plotly figure at y > 1; zone 3 (the plot) takes the
    # rest of the Plotly area.
    title_html = _title_html(fig_out)
    if include_plot_controls:
        attach_matching_style_controls(fig_out)
    if include_axis_size_control:
        attach_axis_label_size_controller(fig_out)
    controls = extract_figure_controls(fig_out) if include_plot_controls else []
    return title_html + register_lazy_figure(fig_out, height_px=_height_px(fig_out), controls=controls)


def _title_html(fig: go.Figure) -> str:
    """The figure's title as an HTML block ('' when it has none), taken out
    of the figure."""
    fig_title = fig.layout.title
    if not fig_title:
        return ""
    title_text = fig_title if isinstance(fig_title, str) else str(getattr(fig_title, "text", "") or "")
    if not title_text:
        return ""
    fig.update_layout(title=None)
    return f"<div class='fig-title'>{html.escape(title_text)}</div>"


def _height_px(fig: go.Figure) -> str:
    """The placeholder's height: the figure's, the page's default for a
    figure that sets none, at least 420 pixels."""
    height = fig.layout.height
    if height is None or (isinstance(height, (float, int)) and not np.isfinite(height)):
        height = _page["default_height"]
    return f"{int(max(420, float(height)))}px"


def extract_figure_controls(fig: go.Figure) -> List[Dict[str, object]]:
    """Extract Plotly updatemenus as external HTML controls and clear them from layout."""
    menus = list(fig.layout.updatemenus) if fig.layout.updatemenus else []
    controls: List[Dict[str, object]] = []
    if not menus:
        return controls

    for idx, menu in enumerate(menus):
        mj = menu.to_plotly_json() if hasattr(menu, "to_plotly_json") else dict(menu)
        raw_buttons = list(mj.get("buttons", []) or [])
        buttons: List[Dict[str, object]] = []
        for b in raw_buttons:
            if not isinstance(b, dict):
                continue
            buttons.append(
                {
                    "label": str(b.get("label", "")),
                    "method": str(b.get("method", "restyle")),
                    "args": b.get("args", []),
                }
            )
        if not buttons:
            continue
        controls.append(
            {
                "title": infer_updatemenu_title(menu, idx),
                "active": int(mj.get("active", 0) or 0),
                "buttons": buttons,
            }
        )

    # Important: update_layout(updatemenus=[]) may keep existing menus in
    # serialized layout; assign directly to clear them reliably.
    fig.layout.updatemenus = None
    return controls


# ---------------------------------------------------------------------------
# The axis-label size control
# ---------------------------------------------------------------------------

AXIS_SIZE_MENU = "Axis label/ticks size level"
#: Tick font size at each level (the axis titles are 2 points larger).
TICK_SIZE_BY_LEVEL = {1: 9, 2: 10, 3: 12, 4: 14, 5: 16, 6: 18, 7: 20, 8: 22}
_CARTESIAN_TYPES = {"scatter", "scattergl", "bar", "histogram", "box", "violin", "heatmap", "contour"}


def attach_axis_label_size_controller(fig: go.Figure, *, axes_from_traces: bool = False) -> None:
    """Add a numeric axis-label/ticks-size controller (levels 1 to 8) to a
    figure with axes, unless it has one.

    The figure's axes are those its layout names (``xaxis*``, ``yaxis*``,
    ``scene*``). ``axes_from_traces``: a figure whose layout names no axis but
    draws cartesian traces (scatter, bar, box, heatmap, ...) gets the control
    for its default x and y axes (the subject report's figures; the
    dataset-level reports' do not)."""
    if fig is None:
        return
    existing = list(fig.layout.updatemenus) if fig.layout.updatemenus else []
    if any(str(getattr(m, "name", "") or "") == AXIS_SIZE_MENU for m in existing):
        return
    axis_keys, scene_keys = _axes_of(fig, axes_from_traces)
    if (not axis_keys) and (not scene_keys):
        return
    existing.append(
        dict(
            name=AXIS_SIZE_MENU,
            type="buttons",
            direction="right",
            showactive=True,
            active=3,
            buttons=[dict(label=str(level), method="relayout", args=[_axis_relayout(level, axis_keys, scene_keys)])
                     for level in range(1, 9)],
        )
    )
    fig.update_layout(updatemenus=existing)


def _axes_of(fig: go.Figure, axes_from_traces: bool) -> Tuple[List[str], List[str]]:
    """The figure's 2-D axes and 3-D scenes, as its layout names them (with
    ``axes_from_traces``, x and y for cartesian traces when it names none)."""
    layout_dict = fig.to_plotly_json().get("layout", {})
    axis_keys = [k for k in layout_dict.keys() if str(k).startswith("xaxis") or str(k).startswith("yaxis")]
    scene_keys = [k for k in layout_dict.keys() if re.fullmatch(r"scene\d*", str(k) or "")]
    if not axis_keys and axes_from_traces and _draws_cartesian_traces(fig):
        axis_keys = ["xaxis", "yaxis"]
    return axis_keys, scene_keys


def _draws_cartesian_traces(fig: go.Figure) -> bool:
    return any(str(getattr(tr, "type", "") or "").lower() in _CARTESIAN_TYPES for tr in fig.data)


def _axis_relayout(level: int, axis_keys: Sequence[str], scene_keys: Sequence[str]) -> Dict[str, int]:
    """The relayout of one level: tick and title font sizes of every axis."""
    tick_sz = int(TICK_SIZE_BY_LEVEL.get(level, 14))
    title_sz = tick_sz + 2
    payload: Dict[str, int] = {}
    for key in axis_keys:
        payload[f"{key}.tickfont.size"] = tick_sz
        payload[f"{key}.title.font.size"] = title_sz
    for sk in scene_keys:
        payload[f"{sk}.xaxis.tickfont.size"] = tick_sz
        payload[f"{sk}.yaxis.tickfont.size"] = tick_sz
        payload[f"{sk}.zaxis.tickfont.size"] = tick_sz
        payload[f"{sk}.xaxis.title.font.size"] = title_sz
        payload[f"{sk}.yaxis.title.font.size"] = title_sz
        payload[f"{sk}.zaxis.title.font.size"] = title_sz
    return payload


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
