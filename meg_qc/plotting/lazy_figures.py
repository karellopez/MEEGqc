"""The figures of a report page, drawn by the browser when they come into view.

Every report (the subject report, the dataset QA and QC reports, the
multi-dataset reports) puts its Plotly figures into its page here. Each figure
is stored in the page as a JSON payload (a ``<script type='application/json'>``
element, :func:`payload_script_tags_html`) beside a placeholder ``div``
(:func:`figure_to_div`, :func:`register_with_controls`); the page's script
draws a figure when its tab is shown, so a page of hundreds of figures opens
at once. A figure's controls (Plotly update menus) are drawn as buttons under
it, not in it, each named for what it changes (:func:`infer_updatemenu_title`),
and the page's Plot settings panel groups the figures by kind
(:func:`infer_figure_kind`).

A figure goes into its page as a copy (``go.Figure(fig)``: its JSON is the
copy's, whose keys plotly orders), but the copy is made without the
figure's menus (:func:`meg_qc.plotting.payload_json.page_copy`) and the
controls added to them (the line, dot and axis-label size controls) are
never put into it (:func:`register_with_controls`): each pass of a menu
through plotly's validated setters copied and checked every menu of the
figure again, and a channel x epoch heatmap's menus hold every variant of
its data. The page is the same as when every menu went into the copy and
was taken out.

A figure's plot template (the same few in every figure of a page, a few
kilobytes each) is held once in the page, in a ``<script
class='plot-template' type='application/json'>`` element of its own: a
payload names it by that element's id in its layout's ``template``, and the
page's script puts it back into the figure before drawing it
(:data:`meg_qc.plotting.report_page.PLOT_TEMPLATE_JS`). The arrays a figure's
controls give its traces are written as plotly writes a trace's arrays
(:mod:`meg_qc.plotting.control_arrays`); with the report option
``values_once`` the arrays several traces of a figure hold are stored once in
its payload (:mod:`meg_qc.plotting.shared_values`), and with
``trace_envelope`` and ``heatmap_float32`` its long traces and heatmaps are
stored with less (:mod:`meg_qc.plotting.lossy_arrays`).

One page is built at a time: :func:`start_page` empties the store and sets
what differs between the reports' pages: the prefix of the figures' ids, the
text shown where a figure could not be made, the height of a figure that
sets none, and the report options it is built with.
"""

from __future__ import annotations

import html
import re
from itertools import chain, count
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go

from meg_qc.plotting import lossy_arrays, page_sections
from meg_qc.plotting.control_arrays import binary_controls
from meg_qc.plotting.payload_json import Menu, PageCopy, page_copy, page_json, payload_text
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.plotting.shared_values import PAYLOAD_KEY, store_once
from meg_qc.plotting.style_controls import matching_levels, menu_names, style_menus

#: The figures of the page being built: each payload's JSON, by payload id.
LAZY_PLOT_PAYLOADS: Dict[str, str] = {}
#: The plot templates of the page being built: each one's JSON, by the id of
#: its element (which a payload names it by).
LAZY_PLOT_TEMPLATES: Dict[str, str] = {}

#: What the page being built sets (:func:`start_page`).
_page: Dict[str, object] = {}


def start_page(
    *,
    id_prefix: str = "lazy",
    empty_text: str = "No distribution is available for this section.",
    default_height: int = 640,
    options: ReportOptions = ReportOptions(),
) -> None:
    """Start a report page: no figure stored, the figures numbered from 1.

    ``id_prefix`` begins every figure's ids (``<prefix>-plot-<n>`` for its
    placeholder, ``<prefix>-payload-<n>`` for its payload), ``empty_text`` is
    shown where a figure could not be made, ``default_height`` (pixels) is
    the height of a figure that sets none (:func:`figure_to_div`).
    ``options``: the report options the page is built with
    (:mod:`meg_qc.plotting.report_options`): with ``values_once`` each payload
    stores once the arrays several of its traces hold
    (:mod:`meg_qc.plotting.shared_values`; the page's script is then
    ``report_page.script_start_js(True)``), ``sections`` are the sections the
    page builds (:mod:`meg_qc.plotting.page_sections`), ``trace_envelope``
    and ``heatmap_float32`` store long traces and heatmaps with less
    (:mod:`meg_qc.plotting.lossy_arrays`)."""
    page_sections.start(options.sections)
    lossy_arrays.start(options)
    LAZY_PLOT_PAYLOADS.clear()
    LAZY_PLOT_TEMPLATES.clear()
    _page.update(id_prefix=id_prefix, empty_text=empty_text, default_height=default_height, numbers=count(1),
                 template_ids={}, values_once=options.values_once)


start_page()


def payload_script_tags_html() -> str:
    """The page's plot templates and figure payloads, each in its JSON
    script element: the templates first, then the payloads, joined once
    (most of a page: a second string of them would be held beside the
    first)."""
    templates = (f"<script id='{template_id}' class='plot-template' type='application/json'>{text}</script>"
                 for template_id, text in LAZY_PLOT_TEMPLATES.items())
    payloads = (f"<script id='{payload_id}' type='application/json'>{payload_json}</script>"
                for payload_id, payload_json in LAZY_PLOT_PAYLOADS.items())
    return "".join(chain(templates, payloads))


def _named_template(figure: dict) -> None:
    """The figure's template (its layout's, a non-empty dict) held once in
    the page: the figure names it by its element's id. Templates are told
    apart by their JSON, so two figures with equal templates name one."""
    layout = figure.get("layout")
    template = layout.get("template") if isinstance(layout, dict) else None
    if not template or not isinstance(template, dict):
        return
    text = payload_text(template).replace("</", "<\\/")
    ids = _page["template_ids"]
    if text not in ids:
        ids[text] = f"{_page['id_prefix']}-template-{len(ids) + 1}"
        LAZY_PLOT_TEMPLATES[ids[text]] = text
    layout["template"] = ids[text]


def _register_payload(figure: dict, kind: str, height_px: str, controls: List[Dict[str, object]]) -> str:
    """Store a figure (its ``to_plotly_json()``) as a payload of the page and
    return its placeholder: a ``div`` of ``height_px`` the page's script
    draws the figure into, and the panel its ``controls`` are drawn in. Its
    template is held once in the page (:func:`_named_template`); on a page
    started with ``trace_envelope`` or ``heatmap_float32`` its long traces and
    heatmaps are stored with less (:func:`meg_qc.plotting.lossy_arrays.reduce`);
    with ``values_once`` the arrays several of its traces hold are stored
    once (its payload's ``sharedArrays``)."""
    number = next(_page["numbers"])
    fig_id = f"{_page['id_prefix']}-plot-{number}"
    payload_id = f"{_page['id_prefix']}-payload-{number}"
    _named_template(figure)
    lossy_arrays.reduce(figure, controls)
    payload = {
        "figure": figure,
        "config": {"responsive": True, "displaylogo": False},
        "controls": controls,
        "kind": kind,
    }
    shared = store_once(figure) if _page["values_once"] else []
    if shared:
        payload[PAYLOAD_KEY] = shared
    payload_json = payload_text(payload).replace("</", "<\\/")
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
    transform: Optional[Callable[[go.Figure], None]] = None,
) -> str:
    """A dataset-level report's figure in its page: its title as HTML above
    it, then the figure, drawn when shown, with its controls under it (with
    ``include_plot_controls`` the line and dot controls every figure with
    controls gets, as the subject report does; a figure that already has them
    keeps its own; with ``include_axis_size_control`` the axis-label size
    control). ``None`` (no figure) is the page's text for that.
    ``transform``: a change made to the copy put into the page (the figure
    given is left as it is), as if made to a copy of ``fig`` given here."""
    if fig is None:
        return f"<p>{_page['empty_text']}</p>"
    page = page_copy(fig, with_menus=not include_plot_controls)
    if transform is not None:
        transform(page.figure)

    # Zone 1: the title as an independent HTML block. Zone 2 (the legend)
    # stays inside the Plotly figure at y > 1; zone 3 (the plot) takes the
    # rest of the Plotly area.
    title_html = _title_html(page.figure)
    height_px = _height_px(page.figure)
    if not include_plot_controls:  # the figure keeps its menus, the axis control with them
        if include_axis_size_control:
            attach_axis_label_size_controller(page.figure)
        return title_html + _register_payload(page_json(page), infer_figure_kind(page.figure), height_px, [])
    page.menus.extend(validated_menus(style_menus(page.figure, menu_names(menu for _, menu in page.menus),
                                                  **matching_levels(page.figure))))
    return title_html + register_with_controls(page, height_px=height_px, axis_size_control=include_axis_size_control)


def validated_menus(menus: Optional[Sequence[Dict[str, object]]]) -> List[Menu]:
    """Menus given as dicts, as a figure holds them (:data:`Menu`)."""
    return [(menu.to_plotly_json(), menu) for menu in map(go.layout.Updatemenu, menus or ())]


def register_with_controls(page: PageCopy, *, height_px: str, axis_size_control: bool = True) -> str:
    """Store a page's copy (:func:`page_copy`) as a payload of the page and
    return its placeholder, with its menus, its own and those added, drawn
    as controls under it (:func:`_controls`; the arrays they give its traces
    as plotly writes a trace's arrays,
    :func:`meg_qc.plotting.control_arrays.binary_controls`), and the
    axis-label size control (:func:`attach_axis_label_size_controller`) after
    them unless a menu is one, when ``axis_size_control``. Its payload is the
    figure's with those menus added and taken out: no menu in it (a page copy
    holds none)."""
    figure, menus = page_json(page), page.menus
    if axis_size_control and AXIS_SIZE_MENU not in menu_names(menu for _, menu in menus):
        menus = menus + validated_menus(_axis_size_menus(*_axes_in(figure.get("layout", {}), page.figure)))
    controls = _controls(menus)
    binary_controls(controls, figure.get("data") or [])
    return _register_payload(figure, infer_figure_kind(page.figure), height_px, controls)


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


def _controls(menus: Sequence[Menu]) -> List[Dict[str, object]]:
    """The controls drawn under a figure: one per menu with buttons, its
    title (:func:`infer_updatemenu_title`), active button and buttons."""
    controls: List[Dict[str, object]] = []
    for idx, (mj, menu) in enumerate(menus):
        buttons = [{"label": str(b.get("label", "")), "method": str(b.get("method", "restyle")),
                    "args": b.get("args", [])}
                   for b in list(mj.get("buttons", []) or []) if isinstance(b, dict)]
        if buttons:
            controls.append({"title": infer_updatemenu_title(menu, idx), "active": int(mj.get("active", 0) or 0),
                             "buttons": buttons})
    return controls


# ---------------------------------------------------------------------------
# The axis-label size control
# ---------------------------------------------------------------------------

AXIS_SIZE_MENU = "Axis label/ticks size level"
#: Tick font size at each level (the axis titles are 2 points larger).
TICK_SIZE_BY_LEVEL = {1: 9, 2: 10, 3: 12, 4: 14, 5: 16, 6: 18, 7: 20, 8: 22}
_CARTESIAN_TYPES = {"scatter", "scattergl", "bar", "histogram", "box", "violin", "heatmap", "contour"}


def attach_axis_label_size_controller(fig: go.Figure) -> None:
    """Add a numeric axis-label/ticks-size controller (levels 1 to 8) to a
    figure with axes, unless it has one.

    The figure's axes are those its layout names (``xaxis*``, ``yaxis*``,
    ``scene*``); a figure whose layout names no axis but draws cartesian
    traces (scatter, bar, box, heatmap, ...) gets the control for its default
    x and y axes."""
    if fig is None:
        return
    existing = list(fig.layout.updatemenus) if fig.layout.updatemenus else []
    if AXIS_SIZE_MENU in menu_names(existing):
        return
    menus = _axis_size_menus(*_axes_in(fig.to_plotly_json().get("layout", {}), fig))
    if menus:
        fig.update_layout(updatemenus=existing + menus)


def _axis_size_menus(axis_keys: Sequence[str], scene_keys: Sequence[str]) -> List[Dict[str, object]]:
    """The axis-label size control of these axes and scenes (none without
    any)."""
    if (not axis_keys) and (not scene_keys):
        return []
    return [
        dict(
            name=AXIS_SIZE_MENU,
            type="buttons",
            direction="right",
            showactive=True,
            active=3,
            buttons=[dict(label=str(level), method="relayout", args=[_axis_relayout(level, axis_keys, scene_keys)])
                     for level in range(1, 9)],
        )
    ]


def _axes_in(layout_dict: Dict[str, object], fig: go.Figure) -> Tuple[List[str], List[str]]:
    """The figure's 2-D axes and 3-D scenes, as its layout (``layout_dict``,
    its ``to_plotly_json()``) names them; x and y for cartesian traces when
    it names none."""
    axis_keys = [k for k in layout_dict.keys() if str(k).startswith("xaxis") or str(k).startswith("yaxis")]
    scene_keys = [k for k in layout_dict.keys() if re.fullmatch(r"scene\d*", str(k) or "")]
    if not axis_keys and _draws_cartesian_traces(fig):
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
