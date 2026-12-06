"""The figures of a report page, drawn by the browser when they come into view.

Every report (the subject report, the dataset QA and QC reports, the
multi-dataset reports) puts its Plotly figures into its page here. Each figure
is stored in the page as a JSON payload (a ``<script type='application/json'>``
element, :func:`payload_script_tags_html`) beside a placeholder ``div``
(:func:`figure_to_div`, :func:`register_with_controls`); the page's script
draws a figure when its tab is shown, so a page of hundreds of figures opens
at once. A figure's controls (Plotly update menus) are drawn as buttons under
it, not in it, each named for what it changes, and the page's Plot settings
panel groups the figures by kind (:mod:`meg_qc.plotting.settings_panel`, which
names both and writes what the panel lists once in the page).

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
(:mod:`meg_qc.plotting.control_arrays`), and a channel x epoch map's channel
names are stored once in its payload (:mod:`meg_qc.plotting.row_labels`);
with the report option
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
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go

from meg_qc.plotting import figure_help, lossy_arrays, page_sections, row_labels, settings_panel
from meg_qc.plotting.control_arrays import binary_controls
from meg_qc.plotting.payload_json import Menu, PageCopy, page_copy, page_json, payload_text
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.plotting.shared_values import PAYLOAD_KEY, store_once
from meg_qc.plotting.settings_panel import AXIS_SIZE_MENU, infer_figure_kind, infer_updatemenu_title
from meg_qc.plotting.style_controls import matching_levels, menu_names, style_menus

#: The figures of the page being built: each payload's JSON, by payload id.
LAZY_PLOT_PAYLOADS: Dict[str, str] = {}
#: The plot templates of the page being built: each one's JSON, by the id of
#: its element (which a payload names it by).
LAZY_PLOT_TEMPLATES: Dict[str, str] = {}
#: What the page's Plot settings panel lists of its figures with controls,
#: by payload id (:func:`meg_qc.plotting.settings_panel.entry`).
LAZY_PLOT_SETTINGS: Dict[str, str] = {}

#: What the page being built sets (:func:`start_page`).
_page: Dict[str, object] = {}
#: The ids of the figures' raw and normalized switches of the page being
#: built, numbered from 1 on each page (:func:`start_page`, :func:`toggle_id`).
_toggles: Dict[str, Iterator[str]] = {}


def start_page(
    *,
    id_prefix: str = "lazy",
    empty_text: str = "No distribution is available for this section.",
    default_height: int = 640,
    options: ReportOptions = ReportOptions(),
    level: str = "dataset",
) -> None:
    """Start a report page: no figure stored, the figures and the switches
    between a figure's raw and normalized views numbered from 1.

    ``id_prefix`` begins every figure's ids (``<prefix>-plot-<n>`` for its
    placeholder, ``<prefix>-payload-<n>`` for its payload), ``empty_text`` is
    shown where a figure could not be made, ``default_height`` (pixels) is
    the height of a figure that sets none (:func:`figure_to_div`).
    ``options``: the report options the page is built with
    (:mod:`meg_qc.plotting.report_options`): with ``values_once`` each payload
    stores once the arrays several of its traces hold
    (:mod:`meg_qc.plotting.shared_values`; the page's script is then
    ``report_page.script_start_js(True)``), ``parts``, ``skip_parts`` and
    ``add_parts`` choose the families the page builds at ``level`` ("dataset"
    or "multi"; :mod:`meg_qc.plotting.page_sections`), ``trace_envelope``
    and ``heatmap_float32`` store long traces and heatmaps with less
    (:mod:`meg_qc.plotting.lossy_arrays`)."""
    page_sections.start(options, level)
    lossy_arrays.start(options)
    figure_help.start()
    LAZY_PLOT_PAYLOADS.clear()
    LAZY_PLOT_TEMPLATES.clear()
    LAZY_PLOT_SETTINGS.clear()
    _toggles["names"] = (f"fig-toggle-{n}" for n in count(1))
    _page.update(id_prefix=id_prefix, empty_text=empty_text, default_height=default_height, numbers=count(1),
                 template_ids={}, values_once=options.values_once,
                 arguments=dict(id_prefix=id_prefix, empty_text=empty_text, default_height=default_height,
                                options=options, level=level))


start_page()


def page_arguments() -> Dict[str, object]:
    """What :func:`start_page` was given for the page being built."""
    return dict(_page["arguments"])


def figure_number() -> int:
    """The number of the page's next figure (its ids
    ``<prefix>-plot-<n>``, ``<prefix>-payload-<n>``)."""
    return next(_page["numbers"])


def toggle_id() -> str:
    """The id of a figure's switch between its raw and normalized views
    (``fig-toggle-<n>``): numbered from 1 on each page, so a page is the same
    whatever this process built before it."""
    return next(_toggles["names"])


def name_toggles(names: Iterator[str]) -> None:
    """Name the switches from now on with ``names`` (a part of a page built
    in a process of its own: :mod:`meg_qc.plotting.tab_processes`)."""
    _toggles["names"] = names


def payload_script_tags_html() -> str:
    """The page's plot templates and figure payloads, each in its JSON
    script element: what its Plot settings panel lists first
    (:func:`meg_qc.plotting.settings_panel.element_html`), then the
    explanations its figures' help lines use
    (:func:`meg_qc.plotting.figure_help.element_html`, none on a page without
    them), then the templates, then the payloads, joined once (most of a page:
    a second string of them would be held beside the first)."""
    templates = (f"<script id='{template_id}' class='plot-template' type='application/json'>{text}</script>"
                 for template_id, text in LAZY_PLOT_TEMPLATES.items())
    payloads = (f"<script id='{payload_id}' type='application/json'>{payload_json}</script>"
                for payload_id, payload_json in LAZY_PLOT_PAYLOADS.items())
    panel = settings_panel.element_html(_page["id_prefix"], LAZY_PLOT_SETTINGS)
    return "".join(chain((panel, figure_help.element_html(_page["id_prefix"])), templates, payloads))


def _named_template(figure: dict) -> None:
    """The figure's template (its layout's, a non-empty dict) held once in
    the page: the figure names it by its element's id. Templates are told
    apart by their JSON, so two figures with equal templates name one."""
    layout = figure.get("layout")
    template = layout.get("template") if isinstance(layout, dict) else None
    if not template or not isinstance(template, dict):
        return
    layout["template"] = template_id(payload_text(template).replace("</", "<\\/"))


def template_id(text: str) -> str:
    """The id of the element holding the template ``text`` (its JSON) in the
    page: the element that holds it, or a new one, numbered in the order the
    page's figures first name them."""
    ids = _page["template_ids"]
    if text not in ids:
        ids[text] = f"{_page['id_prefix']}-template-{len(ids) + 1}"
        LAZY_PLOT_TEMPLATES[ids[text]] = text
    return ids[text]


def _register_payload(figure: dict, kind: str, height_px: str, controls: List[Dict[str, object]]) -> str:
    """Store a figure (its ``to_plotly_json()``) as a payload of the page and
    return its placeholder: a ``div`` of ``height_px`` the page's script
    draws the figure into, and the panel its ``controls`` are drawn in. Its
    template is held once in the page (:func:`_named_template`); on a page
    started with ``trace_envelope`` or ``heatmap_float32`` its long traces and
    heatmaps are stored with less (:func:`meg_qc.plotting.lossy_arrays.reduce`);
    its channel names are stored once (its payload's ``rowLabels``); with
    ``values_once`` the arrays several of its traces hold are stored once
    (its payload's ``sharedArrays``). What the Plot settings panel lists of
    it is kept (:data:`LAZY_PLOT_SETTINGS`)."""
    number = figure_number()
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
    labels = row_labels.store_once(figure, controls)
    if labels:
        payload[row_labels.PAYLOAD_KEY] = labels
    shared = store_once(figure) if _page["values_once"] else []
    if shared:
        payload[PAYLOAD_KEY] = shared
    payload_json = payload_text(payload).replace("</", "<\\/")
    LAZY_PLOT_PAYLOADS[payload_id] = payload_json
    listed = settings_panel.entry(kind, controls)
    if listed:
        LAZY_PLOT_SETTINGS[payload_id] = listed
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
    title (:func:`infer_updatemenu_title`), active button and buttons (each
    with its ``args2`` when it has them: a channel x epoch map's data in its
    other channel order, which the page's script gives the map when that
    order is chosen, :data:`meg_qc.plotting.report_page.CONTROL_FORMS_JS`)."""
    controls: List[Dict[str, object]] = []
    for idx, (mj, menu) in enumerate(menus):
        buttons = [_button(b) for b in list(mj.get("buttons", []) or []) if isinstance(b, dict)]
        if buttons:
            controls.append({"title": infer_updatemenu_title(menu, idx), "active": int(mj.get("active", 0) or 0),
                             "buttons": buttons})
    return controls


def _button(button: dict) -> Dict[str, object]:
    """A control's button as its payload holds it: its label, method and
    arguments, and its ``args2`` when it has them."""
    kept = {"label": str(button.get("label", "")), "method": str(button.get("method", "restyle")),
            "args": button.get("args", [])}
    if "args2" in button:
        kept["args2"] = button["args2"]
    return kept


# ---------------------------------------------------------------------------
# The axis-label size control
# ---------------------------------------------------------------------------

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
