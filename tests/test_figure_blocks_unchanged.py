"""3.1b: the dataset-level reports' figures built and put into their page
faster, every byte as before. Each "before" here is the code the reports ran
before 3.1b, written out; each test compares bytes.

* The normalized view of a figure block is the page's copy of the figure,
  normalized in place, where a whole copy was made, normalized and copied
  again (``_normalize_figure_for_mode``).
* A violin or box figure's subject-dot controls are added to its menus in
  one update, where three each validated every menu again.
* The figure details read the figure's layout alone."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from plotly.utils import PlotlyJSONEncoder

from meg_qc.plotting import distribution_figures as dfig
from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import meg_qc_dataset_plots as dsp
from meg_qc.plotting.style_controls import attach_distribution_style_controls
from meg_qc.summaries import robust_normalize


def _normalize_figure_for_mode_before(fig, mode):
    """meg_qc_dataset_plots._normalize_figure_for_mode before 3.1b."""
    out = go.Figure(fig)
    for tr in out.data:
        t = getattr(tr, "type", "")
        if mode in ("y", "auto"):
            if t in ("scatter", "scattergl", "violin", "box"):
                arr = dsp._trace_numeric(getattr(tr, "y", None))
                if arr is not None:
                    tr.y = robust_normalize(arr)
        if mode in ("x", "auto"):
            if t == "histogram":
                arr = dsp._trace_numeric(getattr(tr, "x", None))
                if arr is not None:
                    tr.x = robust_normalize(arr)
            elif mode == "x" and t in ("scatter", "scattergl"):
                arr = dsp._trace_numeric(getattr(tr, "x", None))
                if arr is not None:
                    tr.x = robust_normalize(arr)
        if mode in ("z", "auto") and t == "heatmap":
            z = np.asarray(getattr(tr, "z", np.array([])), dtype=float)
            if z.size:
                tr.z = robust_normalize(z.reshape(-1)).reshape(z.shape)
        if mode == "color" and t in ("scatter", "scattergl"):
            marker = getattr(tr, "marker", None)
            if marker is not None and getattr(marker, "color", None) is not None:
                arr = dsp._trace_numeric(marker.color)
                if arr is not None:
                    marker.color = robust_normalize(arr)
            arr = dsp._trace_numeric(getattr(tr, "customdata", None))
            if arr is not None:
                tr.customdata = robust_normalize(arr)
    if mode in ("y", "auto"):
        for axis_name in ("yaxis", "yaxis2", "yaxis3", "yaxis4", "yaxis5", "yaxis6"):
            axis = getattr(out.layout, axis_name, None)
            if axis is not None and getattr(axis, "title", None) is not None and getattr(axis.title, "text", None):
                axis.title.text = f"{axis.title.text} [normalized]"
    if mode == "x":
        for axis_name in ("xaxis", "xaxis2", "xaxis3", "xaxis4", "xaxis5", "xaxis6"):
            axis = getattr(out.layout, axis_name, None)
            if axis is not None and getattr(axis, "title", None) is not None and getattr(axis.title, "text", None):
                axis.title.text = f"{axis.title.text} [normalized]"
    return out


def _figure_block_before(fig, interpretation, norm_mode):
    """meg_qc_dataset_plots._figure_block before 3.1b (a normalized variant)."""
    auto_details = dsp._auto_figure_details(fig)
    detailed_note = f"{interpretation} {auto_details}".strip()
    norm_fig = _normalize_figure_for_mode_before(fig, norm_mode)
    toggle_id = lf.toggle_id()  # (3.1h: numbered by lazy_figures, as dsp._FIG_TOGGLE_COUNTER did before)
    raw_div = lf.figure_to_div(fig)
    norm_div = lf.figure_to_div(norm_fig)
    return (
        f"<div class='fig-switch' data-fig-toggle='{toggle_id}'>"
        f"<button class='fig-switch-btn active' data-target='{toggle_id}-raw'>Raw</button>"
        f"<button class='fig-switch-btn' data-target='{toggle_id}-norm'>Normalized</button>"
        f"</div>"
        f"<div id='{toggle_id}-raw' class='fig-view active'>{raw_div}</div>"
        f"<div id='{toggle_id}-norm' class='fig-view'>{norm_div}</div>"
        f"<p class='fig-note'><strong>How to interpret:</strong> {detailed_note} "
        "The normalized view applies a robust scaling (median/IQR) to improve comparability of shape across tasks without changing rank structure.</p>"
    )


def _points():
    return pd.DataFrame({"subject": ["01", "01", "02", "03", "04"], "task": ["rest", "smt", "rest", "rest", "smt"],
                         "condition_label": ["rest", "smt", "rest", "rest", "smt"],
                         "v": [1.0, 2.0, 1.5, np.nan, 2.6]})


_VALUES = {"rest": [1.0, 1.5, 2.5, 3.0, np.nan], "smt": [2.0, 2.2, 2.4, 9.0]}


def _scatter_colored():
    return go.Figure(go.Scatter(x=[0.0, 1.0, 2.0], y=[3.0, 1.0, 2.0], mode="markers",
                                marker={"color": [1.0, 5.0, 2.0], "colorscale": "Viridis", "showscale": True},
                                customdata=[[0.5], [1.5], [9.0]]),
                     layout={"title": "Colored", "xaxis": {"title": "x"}, "yaxis": {"title": "y"}})


FIGURES = {
    "box with subject dots": lambda: dsp.plot_box_with_subject_jitter(_VALUES, _points(), "v", "STD - boxplot", "fT"),
    "violin with subject dots": lambda: dsp.plot_violin_with_subject_jitter(_VALUES, _points(), "v", "STD - violin",
                                                                            "fT"),
    "histogram": lambda: dsp.plot_histogram_distribution(_VALUES, title="PtP - histogram", x_title="PtP (fT)"),
    "density": lambda: dsp.plot_density_distribution(_VALUES, title="PtP - density", x_title="PtP (fT)"),
    "heatmap": lambda: dsp.plot_heatmap_sorted_channels_windows(
        {"Median": np.arange(24, dtype=float).reshape(4, 6), "Mean": np.ones((3, 6))}, "STD", "STD (fT)"),
    "colored scatter": _scatter_colored,
    "scatter lines": lambda: go.Figure([go.Scatter(x=[0, 1, 2], y=[1, 4, 2], mode="lines"),
                                        go.Scatter(x=[5, 6], y=[1, 1], mode="lines")],
                                       layout={"xaxis": {"title": "Epoch"}, "yaxis2": {"title": "second"}}),
}
MODES = ("y", "x", "z", "color", "auto")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", list(FIGURES))
def test_a_figure_block_with_its_normalized_view_is_as_before(name, mode):
    fig = FIGURES[name]()
    lf.start_page()
    expected = _figure_block_before(fig, "Read it so.", mode)
    expected_payloads = dict(lf.LAZY_PLOT_PAYLOADS)
    lf.start_page()
    block = dsp._figure_block(fig, "Read it so.", normalized_variant=True, norm_mode=mode)
    toggle = re.compile(r"fig-toggle-\d+")
    assert toggle.sub("t", block) == toggle.sub("t", expected)
    assert lf.LAZY_PLOT_PAYLOADS == expected_payloads


def _attach_subject_dot_controls_before(fig, *, centered_trace_indices, side_trace_indices, side_x_by_level,
                                        default_level=dfig.DEFAULT_SIDE_LEVEL):
    """distribution_figures.attach_subject_dot_controls before 3.1b: three
    updates of the figure's menus."""
    attach_distribution_style_controls(fig, default_line_width=2.2, default_marker_size=8.0)
    for idx in centered_trace_indices:
        if 0 <= idx < len(fig.data):
            fig.data[idx].visible = True
    for idx in side_trace_indices:
        if 0 <= idx < len(fig.data):
            fig.data[idx].visible = False
    dfig.attach_dot_alignment_controller(fig, centered_trace_indices=centered_trace_indices,
                                         side_trace_indices=side_trace_indices, default_side=False)
    dfig.attach_side_displacement_controller(fig, side_trace_indices=side_trace_indices,
                                             side_x_by_level=side_x_by_level, default_level=default_level)
    return fig


def _dots(menus=()):
    fig = go.Figure([go.Box(y=[1, 2], line={"width": 2.0}), go.Scattergl(x=[0], y=[1], mode="markers"),
                     go.Scattergl(x=[0.2], y=[1], mode="markers"), go.Scattergl(x=[1], y=[2], mode="markers"),
                     go.Scattergl(x=[1.2], y=[2], mode="markers")],
                    layout={"title": "t", "updatemenus": list(menus)})
    side_x = {level: [np.array([level / 10]), np.array([1 + level / 10])] for level in range(1, 9)}
    return fig, side_x


@pytest.mark.parametrize("menus", [(), ({"name": "Dot placement", "buttons": [{"label": "a", "args": [{}]}]},),
                                   ({"name": "Line thickness level", "buttons": [{"label": "1", "args": [{}]}]},)],
                         ids=["no menu", "its own placement", "its own thickness"])
@pytest.mark.parametrize("side", [[2, 4], [2, 4, 9], []], ids=["two side traces", "a trace without positions",
                                                               "no side trace"])
def test_the_subject_dot_controls_are_as_before(menus, side):
    before, side_x = _dots(menus)
    _attach_subject_dot_controls_before(before, centered_trace_indices=[1, 3], side_trace_indices=side,
                                        side_x_by_level=side_x)
    after, side_x = _dots(menus)
    assert dfig.attach_subject_dot_controls(after, centered_trace_indices=[1, 3], side_trace_indices=side,
                                            side_x_by_level=side_x) is after
    assert json.dumps(after.to_plotly_json(), cls=PlotlyJSONEncoder) == json.dumps(before.to_plotly_json(),
                                                                                   cls=PlotlyJSONEncoder)


class _WholeFigureLayout:
    """A figure whose layout reads as ``_auto_figure_details`` read it before
    3.1b: from the whole figure serialized (``fig.to_plotly_json()``)."""

    def __init__(self, fig):
        self.data = fig.data
        self.layout = SimpleNamespace(to_plotly_json=lambda: fig.to_plotly_json()["layout"])


@pytest.mark.parametrize("name", list(FIGURES))
def test_the_figure_details_are_as_before(name):
    """_auto_figure_details reads the layout alone (it serialized the whole
    figure for it)."""
    fig = FIGURES[name]()
    fig.update_layout(xaxis2={"title": {"text": "Second x"}}, yaxis={"tickvals": np.arange(3.0)},
                      coloraxis={"colorbar": {"title": {"text": "z"}}})
    expected = dsp._auto_figure_details(_WholeFigureLayout(fig))
    assert dsp._auto_figure_details(fig) == expected
    assert "Second x" in expected and dsp._auto_figure_details(None) == ""
