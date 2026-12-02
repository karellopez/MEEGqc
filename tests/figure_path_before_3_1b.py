"""How a figure went into its report page before step 3.1b of the plan
(MEEGQC_NEXT_ROUND_PLAN M3.1b), kept here as the tests' record of it: the
whole figure copied (``go.Figure(fig)``), each control put into the copy
through plotly's validated setters and taken out again, the payload written
by plotly's encoder. The reports build the same page since then without that
work (meg_qc.plotting.lazy_figures, meg_qc.plotting.payload_json), and
tests/test_lazy_figures.py compares the two.

Since step 3.1c every report gives the axis-label size control to a figure
whose layout names no axis but draws cartesian traces; before, only the
subject report did (``axes_from_traces``). The record keeps both ways: the
dataset-level page matches today's with ``axes_from_traces=True``.

Since step 3.1d a payload names its plot template, which the page holds
once, and holds its numbers in plotly's binary form where they were lists:
the tests compare a payload written today with this record's as the page
draws them (tests/payload_as_drawn.py).

Since step 3.1i a control's button keeps its ``args2`` (a channel x epoch
map's "Heat" button: its variant in the natural channel order), as today's
page does; the record keeps it the same way.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import settings_panel
from meg_qc.plotting.style_controls import attach_distribution_style_controls, matching_levels, menu_names

_CARTESIAN_TYPES = {"scatter", "scattergl", "bar", "histogram", "box", "violin", "heatmap", "contour"}


def attach_matching_style_controls(fig: go.Figure) -> None:
    """The line and dot controls at the levels the figure is drawn at."""
    if fig is None or not getattr(fig, "data", None):
        return
    attach_distribution_style_controls(fig, **matching_levels(fig))


def attach_axis_label_size_controller(fig: go.Figure, *, axes_from_traces: bool = False) -> None:
    """The axis-label size control put into the figure: for the axes its
    layout names, and with ``axes_from_traces`` (the subject report's way)
    for x and y when it names none but draws cartesian traces."""
    if fig is None:
        return
    existing = list(fig.layout.updatemenus) if fig.layout.updatemenus else []
    if settings_panel.AXIS_SIZE_MENU in menu_names(existing):
        return
    layout = fig.to_plotly_json().get("layout", {})
    axis_keys = [k for k in layout if str(k).startswith("xaxis") or str(k).startswith("yaxis")]
    scene_keys = [k for k in layout if re.fullmatch(r"scene\d*", str(k) or "")]
    if not axis_keys and axes_from_traces and any(
            str(getattr(tr, "type", "") or "").lower() in _CARTESIAN_TYPES for tr in fig.data):
        axis_keys = ["xaxis", "yaxis"]
    menus = lf._axis_size_menus(axis_keys, scene_keys)
    if menus:
        fig.update_layout(updatemenus=existing + menus)


def extract_figure_controls(fig: go.Figure) -> List[Dict[str, object]]:
    """The figure's update menus as the controls drawn under it, taken out
    of the figure."""
    menus = list(fig.layout.updatemenus) if fig.layout.updatemenus else []
    if not menus:
        return []
    controls: List[Dict[str, object]] = []
    for idx, menu in enumerate(menus):
        mj = menu.to_plotly_json()
        buttons = [dict({"label": str(b.get("label", "")), "method": str(b.get("method", "restyle")),
                         "args": b.get("args", [])}, **({"args2": b["args2"]} if "args2" in b else {}))
                   for b in list(mj.get("buttons", []) or []) if isinstance(b, dict)]
        if buttons:
            controls.append({"title": settings_panel.infer_updatemenu_title(menu, idx), "active": int(mj.get("active", 0) or 0),
                             "buttons": buttons})
    fig.layout.updatemenus = None
    return controls


def payload(fig_out: go.Figure, controls: Optional[List[Dict[str, object]]]) -> str:
    """A figure's payload as the page stored it: plotly's encoder."""
    return json.dumps({"figure": fig_out.to_plotly_json(), "config": {"responsive": True, "displaylogo": False},
                       "controls": controls or [], "kind": settings_panel.infer_figure_kind(fig_out)},
                      cls=PlotlyJSONEncoder, separators=(",", ":")).replace("</", "<\\/")


def placeholder(number: int, height: str, prefix: str = "lazy") -> str:
    """The placeholder of a page's figure ``number``."""
    return ("<div class='lazy-plot-wrap'>"
            f"<div id='{prefix}-plot-{number}' class='js-lazy-plot' data-payload-id='{prefix}-payload-{number}' "
            f"style='height:{height}; width:100%;'></div><div class='plot-controls'></div></div>")


def figure_to_div(fig, include_axis_size_control=True, include_plot_controls=True, axes_from_traces=False):
    """A dataset-level report's ``figure_to_div``: the page's first figure's
    div and its payload."""
    fig_out = go.Figure(fig)
    title_html = lf._title_html(fig_out)
    if include_plot_controls:
        attach_matching_style_controls(fig_out)
    if include_axis_size_control:
        attach_axis_label_size_controller(fig_out, axes_from_traces=axes_from_traces)
    controls = extract_figure_controls(fig_out) if include_plot_controls else []
    return title_html + placeholder(1, lf._height_px(fig_out)), payload(fig_out, controls)


def subject_figure(fig, min_height_px=520):
    """The subject report's ``_register_lazy_plotly_figure``: the page's first
    figure's div and its payload."""
    fig_out = go.Figure(fig)
    title = getattr(fig_out.layout, "title", None)
    if title is not None and getattr(title, "text", None):
        title_json = title.to_plotly_json()
        title_json.setdefault("y", 0.99)
        title_json.setdefault("yanchor", "top")
        pad = dict(title_json.get("pad", {}))
        pad["b"] = max(int(pad.get("b", 0)), 30)
        pad["t"] = max(int(pad.get("t", 0)), 8)
        title_json["pad"] = pad
        fig_out.update_layout(title=title_json)
        margin = fig_out.layout.margin.to_plotly_json() if fig_out.layout.margin else {}
        margin["t"] = max(int(margin.get("t", 80)), 132)
        fig_out.update_layout(margin=margin)
    attach_distribution_style_controls(fig_out)
    attach_axis_label_size_controller(fig_out, axes_from_traces=True)
    controls = extract_figure_controls(fig_out)
    height = fig_out.layout.height if isinstance(fig_out.layout.height, (int, float)) else 640
    return placeholder(1, f"{max(int(height), min_height_px)}px"), payload(fig_out, controls)
