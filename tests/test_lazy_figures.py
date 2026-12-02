"""meg_qc.plotting.lazy_figures: how every report puts a figure into its page
(the payload store, the placeholder, the controls drawn under a figure, the
title a control is given and the kind a figure is of). The values are those
the reports wrote before the four reports' copies became this module; the
way a figure went into its page before 3.1b is kept in
tests/figure_path_before_3_1b.py and compared with today's: since 3.1d a
payload names its plot template, held once in the page, and holds its
numbers in plotly's binary form, so payloads are compared as the page draws
them (tests/payload_as_drawn.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest
from plotly.utils import PlotlyJSONEncoder

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import settings_panel
from meg_qc.plotting.payload_json import page_copy


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


before = _load("figure_path_before_3_1b", Path(__file__).resolve().parent / "figure_path_before_3_1b.py")
drawn = _load("payload_as_drawn", Path(__file__).resolve().parent / "payload_as_drawn.py")


def _payload(div: str) -> dict:
    """The payload of the figure in ``div`` as the page draws it."""
    pid = re.search(r"data-payload-id='([^']+)'", div).group(1)
    return drawn.as_drawn(lf.LAZY_PLOT_PAYLOADS[pid], lf.LAZY_PLOT_TEMPLATES)


def _drawn_payload(number: int = 1) -> str:
    """The page's payload ``number`` as the page draws it, as JSON text (in
    its keys' order), to compare with a payload written another way."""
    return drawn.drawn_text(lf.LAZY_PLOT_PAYLOADS[f"lazy-payload-{number}"], lf.LAZY_PLOT_TEMPLATES)


def _with_control(fig: go.Figure, title: str):
    """A page's copy of ``fig`` with one menu named ``title`` added."""
    page = page_copy(fig)
    page.menus.extend(lf.validated_menus([{"name": title, "buttons": [{"label": "a", "args": [{}]}]}]))
    return page


def test_a_page_numbers_its_figures_from_one_with_its_prefix():
    lf.start_page(id_prefix="lazy-qc")
    first = lf.register_with_controls(page_copy(go.Figure()), height_px="420px")
    second = lf.register_with_controls(_with_control(go.Figure(), "t"), height_px="500px")
    assert first == ("<div class='lazy-plot-wrap'><div id='lazy-qc-plot-1' class='js-lazy-plot' "
                     "data-payload-id='lazy-qc-payload-1' style='height:420px; width:100%;'></div>"
                     "<div class='plot-controls'></div></div>")
    assert "id='lazy-qc-plot-2'" in second and "data-payload-id='lazy-qc-payload-2'" in second
    assert list(lf.LAZY_PLOT_PAYLOADS) == ["lazy-qc-payload-1", "lazy-qc-payload-2"]
    assert _payload(second)["controls"] == [
        {"title": "t", "active": 0, "buttons": [{"label": "a", "method": "restyle", "args": [{}]}]}]
    lf.start_page()
    assert lf.LAZY_PLOT_PAYLOADS == {}
    assert "id='lazy-plot-1'" in lf.register_with_controls(page_copy(go.Figure()), height_px="420px")


def test_a_payload_is_closed_tag_safe_and_listed_as_a_script():
    lf.start_page()
    fig = go.Figure(go.Scatter(x=[0, 1], y=[1, 2], name="</script>"))
    div = lf.register_with_controls(page_copy(fig), height_px="420px", axis_size_control=False)
    pid = re.search(r"data-payload-id='([^']+)'", div).group(1)
    assert "</script>" not in lf.LAZY_PLOT_PAYLOADS[pid]
    payload = _payload(div)
    assert list(payload) == ["figure", "config", "controls", "kind"]
    assert payload["config"] == {"responsive": True, "displaylogo": False}
    assert payload["controls"] == [] and payload["kind"] == "Line / spectrum"
    tags = lf.payload_script_tags_html()
    assert list(lf.LAZY_PLOT_TEMPLATES) == ["lazy-template-1"]  # plotly's default template, held once
    # 3.1h: what the Plot settings panel lists first (this figure has no control: nothing).
    assert tags == ("<script id='lazy-plot-settings' class='plot-settings' type='application/json'>"
                    '{"entries":[],"of":{}}</script>'
                    "<script id='lazy-template-1' class='plot-template' type='application/json'>"
                    f"{lf.LAZY_PLOT_TEMPLATES['lazy-template-1']}</script>"
                    f"<script id='{pid}' type='application/json'>{lf.LAZY_PLOT_PAYLOADS[pid]}</script>")


@pytest.mark.parametrize("page, empty, default", [
    ({}, "<p>No distribution is available for this section.</p>", "640px"),
    ({"id_prefix": "lazy-qc", "empty_text": "No data available for this panel.", "default_height": 620},
     "<p>No data available for this panel.</p>", "620px"),
])
def test_figure_to_div_follows_the_page(page, empty, default):
    lf.start_page(**page)
    assert lf.figure_to_div(None) == empty
    div = lf.figure_to_div(go.Figure(go.Bar(x=[1], y=[2]), layout={"title": {"text": "A <b>&"}}))
    assert div.startswith("<div class='fig-title'>A &lt;b&gt;&amp;</div><div class='lazy-plot-wrap'>")
    assert f"height:{default};" in div
    assert "text" not in _payload(div)["figure"]["layout"].get("title", {})
    tall = lf.figure_to_div(go.Figure(go.Bar(x=[1], y=[2]), layout={"height": 900}))
    low = lf.figure_to_div(go.Figure(go.Bar(x=[1], y=[2]), layout={"height": 200}))
    assert "height:900px;" in tall and "height:420px;" in low


def test_figure_to_div_controls():
    lf.start_page()
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"width": 3.0}),
                    layout={"xaxis": {"title": "x"}})
    with_all = _payload(lf.figure_to_div(fig))
    titles = [c["title"] for c in with_all["controls"]]
    assert titles == ["Line thickness level", "Axis label/ticks size level"]
    assert "updatemenus" not in with_all["figure"]["layout"]
    axis_only = _payload(lf.figure_to_div(fig, include_plot_controls=False))
    assert axis_only["controls"] == []
    assert [m["name"] for m in axis_only["figure"]["layout"]["updatemenus"]] == ["Axis label/ticks size level"]
    none = _payload(lf.figure_to_div(fig, include_plot_controls=False, include_axis_size_control=False))
    assert none["controls"] == [] and "updatemenus" not in none["figure"]["layout"]
    assert fig.layout.updatemenus == ()  # the given figure is left as it was


def test_the_axis_label_size_control():
    fig = go.Figure(go.Scatter(x=[0], y=[0]), layout={"xaxis": {"title": "x"}, "scene": {"xaxis": {"title": "x"}}})
    lf.attach_axis_label_size_controller(fig)
    (menu,) = fig.layout.updatemenus
    assert (menu.name, menu.type, menu.direction, menu.showactive, menu.active) == (
        "Axis label/ticks size level", "buttons", "right", True, 3)
    assert [b.label for b in menu.buttons] == [str(i) for i in range(1, 9)]
    assert menu.buttons[0].args[0] == {
        "xaxis.tickfont.size": 9, "xaxis.title.font.size": 11,
        "scene.xaxis.tickfont.size": 9, "scene.yaxis.tickfont.size": 9, "scene.zaxis.tickfont.size": 9,
        "scene.xaxis.title.font.size": 11, "scene.yaxis.title.font.size": 11, "scene.zaxis.title.font.size": 11}
    assert menu.buttons[7].args[0]["xaxis.tickfont.size"] == 22
    lf.attach_axis_label_size_controller(fig)  # a figure that has it keeps one
    assert len(fig.layout.updatemenus) == 1
    lf.attach_axis_label_size_controller(None)


def test_a_figure_without_axes_in_its_layout_that_draws_cartesian_traces_gets_the_control():
    """M3.1c item 8: such a figure got the control in the subject report only
    (``axes_from_traces``); every report gives it now, for x and y, through
    either path into the page. A figure of no cartesian trace gets none."""
    plain = go.Figure(go.Bar(x=[1], y=[2]))
    lf.attach_axis_label_size_controller(plain)
    (menu,) = plain.layout.updatemenus
    assert set(menu.buttons[3].args[0]) == {"xaxis.tickfont.size", "xaxis.title.font.size",
                                            "yaxis.tickfont.size", "yaxis.title.font.size"}
    pie = go.Figure(go.Pie(values=[1, 2]))
    lf.attach_axis_label_size_controller(pie)
    assert not pie.layout.updatemenus
    for page in ({}, {"id_prefix": "lazy-qc", "empty_text": "No data available for this panel.",
                      "default_height": 620}):  # the dataset QA (and multi-dataset) page, the QC page
        lf.start_page(**page)
        controls = _payload(lf.figure_to_div(go.Figure(go.Bar(x=[1], y=[2]))))["controls"]
        assert [c["title"] for c in controls] == ["Axis label/ticks size level"]
        assert set(controls[0]["buttons"][0]["args"][0]) == {"xaxis.tickfont.size", "xaxis.title.font.size",
                                                             "yaxis.tickfont.size", "yaxis.title.font.size"}
        assert _payload(lf.figure_to_div(go.Figure(go.Pie(values=[1, 2]))))["controls"] == []


def _menu(name="", labels=(), method="restyle", args0=None):
    return go.layout.Updatemenu(name=name or None, buttons=[
        {"label": label, "method": method, "args": [args0 if args0 is not None else {}]} for label in labels])


@pytest.mark.parametrize("menu, title", [
    (_menu(name="Own name", labels=["Heat: x"]), "Own name"),
    (_menu(labels=["Heat: median", "Heat: mean"]), "Heat summary variant"),
    (_menu(labels=["Top: Median"]), "Top profile summary"),
    (_menu(labels=["Right: Mean"]), "Right profile summary"),
    (_menu(labels=["Cap: Off", "Cap: On"]), "3D cap display"),
    (_menu(labels=["Channels: sorted"]), "Channel order"),
    (_menu(labels=["Natural order"]), "Channel order"),
    (_menu(labels=["Sorted (high to low)"]), "Channel order"),
    (_menu(labels=["Always show"]), "Channel labels"),
    (_menu(labels=["Show on hover"]), "Channel labels"),
    (_menu(labels=["linear", "log"], args0={"xaxis.type": "log"}), "X axis scale"),
    (_menu(labels=["linear", "log"], args0={"yaxis.type": "log"}), "Y axis scale"),
    (_menu(labels=["Viridis"], args0={"colorscale": "Viridis"}), "Color map"),
    (_menu(labels=["flip"], args0={"reversescale": True}), "Color map"),
    (_menu(labels=["names"], args0={"mode": "text"}), "Channel labels"),
    (_menu(labels=[str(i) for i in range(1, 9)], method="relayout"), "Axis label/ticks size level"),
    (_menu(labels=["1", "2"], args0={"marker.size": 4}), "Dot size level"),
    (_menu(labels=["1", "2"], args0={"line.width": 1}), "Line thickness level"),
    (_menu(labels=["1", "2"], args0={"opacity": 1}), "Style level"),
    (_menu(labels=["1", "9"], args0={"marker.size": 4}), "Figure control 4"),
    (_menu(labels=[]), "Figure control 4"),
    (_menu(labels=["Cap", "Heat: a"]), "Heat summary variant"),  # the first hint in the order wins
    (_menu(labels=["Channels: a", "cap"]), "3D cap display"),
])
def test_a_control_is_named_for_what_it_changes(menu, title):
    assert settings_panel.infer_updatemenu_title(menu, 3) == title


def test_a_figure_s_menus_are_buttons_under_it_and_not_in_it():
    fig = go.Figure(go.Scatter(x=[0], y=[0]))
    fig.update_layout(updatemenus=[_menu(labels=["Heat: a", "Heat: b"]), _menu(labels=[]),
                                   go.layout.Updatemenu(active=1, buttons=[{"label": "1", "args": [{"marker.size": 2}]}])])
    lf.start_page()
    payload = _payload(lf.register_with_controls(page_copy(fig), height_px="420px", axis_size_control=False))
    assert payload["controls"] == [
        {"title": "Heat summary variant", "active": 0,
         "buttons": [{"label": "Heat: a", "method": "restyle", "args": [{}]},
                     {"label": "Heat: b", "method": "restyle", "args": [{}]}]},
        {"title": "Dot size level", "active": 1,
         "buttons": [{"label": "1", "method": "restyle", "args": [{"marker.size": 2}]}]},
    ]
    assert "updatemenus" not in payload["figure"]["layout"]
    assert len(fig.layout.updatemenus) == 3  # the figure given keeps its menus
    assert _payload(lf.register_with_controls(page_copy(go.Figure()), height_px="420px"))["controls"] == []


@pytest.mark.parametrize("traces, kind", [
    ([go.Scatter3d(x=[0], y=[0], z=[0])], "Topography 3D"),
    ([go.Heatmap(z=[[1]]), go.Scatter3d(x=[0], y=[0], z=[0])], "Topography 3D"),
    ([go.Heatmap(z=[[1]]), go.Box(y=[1])], "Heatmap"),
    ([go.Violin(y=[1])], "Distribution"),
    ([go.Histogram(x=[1])], "Distribution"),
    ([go.Scatter(x=[0, 1], y=[0, 1], mode="markers", marker={"color": [1, 2], "colorscale": "Viridis"})],
     "Topography 2D"),
    ([go.Scatter(x=[0], y=[0], mode="markers", marker={"color": "red"})], "Other"),
    ([go.Scatter(x=[0], y=[0], mode="lines")], "Line / spectrum"),
    ([go.Scattergl(x=[0], y=[0])], "Line / spectrum"),
    ([go.Bar(x=[0], y=[0])], "Other"),
    ([go.Pie(values=[1])], "Other"),
    ([], "Other"),
])
def test_a_figure_s_kind_comes_from_its_traces(traces, kind):
    assert settings_panel.infer_figure_kind(go.Figure(traces)) == kind


# ---------------------------------------------------------------------------
# 3.1b: the same payload as the way every figure went into its page before
# (tests/figure_path_before_3_1b.py)
# ---------------------------------------------------------------------------

def _heatmap():
    from meg_qc.plotting.meg_qc_dataset_plots import plot_heatmap_sorted_channels_windows
    rng = np.random.default_rng(3)
    variants = {"Median": rng.lognormal(0, 0.3, (12, 9)), "Mean": rng.lognormal(0, 0.3, (10, 9)),
                "Upper tail": rng.lognormal(0, 0.3, (12, 7))}  # padded with NaN
    return plot_heatmap_sorted_channels_windows(variants, "STD per epoch", "STD (fT)",
                                                channel_names=[f"MEG{i:04d}" for i in range(12)])


def _violin_with_subject_dots():
    import pandas as pd

    from meg_qc.plotting.meg_qc_dataset_plots import plot_violin_with_subject_jitter
    points = pd.DataFrame({"subject": ["01", "01", "02", "03"], "task": ["rest", "smt", "rest", "rest"],
                           "condition_label": ["rest", "smt", "rest", "rest"], "v": [1.0, 2.0, 1.5, np.nan]})
    return plot_violin_with_subject_jitter({"rest": [1.0, 1.5, 2.5, 3.0], "smt": [2.0, 2.2, 2.4]}, points, "v",
                                           "STD - violin densities", "STD (fT)")


def _histogram():
    from meg_qc.plotting.meg_qc_dataset_plots import plot_histogram_distribution
    return plot_histogram_distribution({"rest": [1.0, 1.5, 2.5, 3.0], "smt": [2.0, 2.2, 2.4]},
                                       title="PtP - histogram", x_title="PtP (fT)")


def _with_menu(fig, **menu):
    fig.update_layout(updatemenus=[menu])
    return fig


def _figures():
    from plotly.subplots import make_subplots

    from meg_qc.plotting.universal_plots import add_log_buttons, switch_names_on_off
    sub = make_subplots(rows=2, cols=2)
    sub.add_trace(go.Scatter(x=[0, 1], y=[1, 2], mode="lines+markers"), row=2, col=2)
    sub.update_layout(title="Subplots", height=900)
    framed = go.Figure(go.Scatter(x=[0], y=[0]), frames=[go.Frame(data=[go.Scatter(x=[1], y=[1])], name="f")])
    lines = go.Figure([go.Scatter(x=[0, 1], y=[i, i + 1], mode="lines", line={"width": 0 if i == 0 else 1.5},
                                  name=f"ch{i}") for i in range(30)])
    lines.update_layout(title={"text": "Lines by lobe <b>&</b>", "pad": {"b": 5}}, margin={"t": 40},
                        xaxis_title="Time (s)")
    return {
        "heatmap": _heatmap(),
        "violin with subject dots": _violin_with_subject_dots(),
        "histogram": _histogram(),
        "lines with a title": lines,
        "log buttons": add_log_buttons(go.Figure(go.Scatter(x=[1, 2], y=[1, 10], mode="lines"))),
        "names on and off": switch_names_on_off(go.Figure(go.Scatter(x=[1], y=[1], mode="markers+text", text=["a"]))),
        "markers only": go.Figure(go.Scatter(x=[1, 2], y=[3, 4], mode="markers", marker={"size": 10})),
        "bar without axes in its layout": go.Figure(go.Bar(x=[1], y=[2])),
        "3-D": go.Figure(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers"), layout={"scene": {"xaxis": {"title": "x"}}}),
        "subplots": sub,
        "pie": go.Figure(go.Pie(values=[1, 2]), layout={"title": "Pie"}),
        "no trace": go.Figure(layout={"title": "Empty", "xaxis": {"title": "x"}}),
        "frames": framed,
        "an empty menu list": go.Figure(go.Scatter(x=[0], y=[0]), layout={"updatemenus": [], "xaxis": {"title": "x"}}),
        "its own axis control": _with_menu(go.Figure(go.Scatter(x=[0], y=[0])), name="Axis label/ticks size level",
                                           buttons=[{"label": "1", "method": "relayout", "args": [{}]}]),
        "its own thickness control": _with_menu(go.Figure(go.Scatter(x=[0], y=[0], mode="lines")),
                                                name="Line thickness level",
                                                buttons=[{"label": "1", "method": "restyle", "args": [{}]}]),
        "a menu without buttons": _with_menu(go.Figure(go.Scatter(x=[0], y=[0], mode="lines")), active=2),
        "an empty template": go.Figure(go.Scatter(x=[0], y=[0]), layout={"template": "none", "title": "t"}),
        "another template": go.Figure(go.Bar(x=[0], y=[1]), layout={"template": "plotly_dark"}),
        "a template changed": go.Figure(go.Scatter(x=[0], y=[0]),
                                        layout={"template": {"layout": {"font": {"size": 20}},
                                                             "data": {"scatter": [{"mode": "lines"}]}}}),
        "a template made empty": go.Figure(go.Scatter(x=[0], y=[0]), layout={"template": {}}),
    }


FIGURES = list(_figures())
_FLAGS = [(True, True), (True, False), (False, True), (False, False)]


#: The figures above whose layout names no axis but that draw cartesian
#: traces (and have no axis control of their own): since 3.1c (item 8) the
#: dataset-level pages give them the axis-label size control, as the subject
#: page did, so with that control the dataset-level page before 3.1b matches
#: today's only with the subject page's way (``axes_from_traces``).
WITHOUT_AXES_IN_THEIR_LAYOUT = {
    "log buttons", "names on and off", "markers only", "bar without axes in its layout", "frames",
    "its own thickness control", "a menu without buttons", "an empty template", "another template",
    "a template changed", "a template made empty"}


@pytest.mark.parametrize("flags", _FLAGS, ids=["all controls", "axis only", "plot only", "none"])
@pytest.mark.parametrize("name", FIGURES)
def test_figure_to_div_writes_what_it_wrote_before(name, flags):
    """3.1b: a figure is no longer copied with its menus, given its controls
    through plotly's setters and serialized to list its axes; its div is
    byte for byte what it was and its payload, read as the page draws it
    (3.1d: its template held once in the page, its numbers in binary form),
    is too (with 3.1c's axis-label size control on the figures that draw
    cartesian traces without axes in their layout,
    :data:`WITHOUT_AXES_IN_THEIR_LAYOUT`)."""
    fig = _figures()[name]
    lf.start_page()
    expected = before.figure_to_div(fig, include_plot_controls=flags[1], include_axis_size_control=flags[0],
                                    axes_from_traces=True)
    dataset_way = before.figure_to_div(fig, include_plot_controls=flags[1], include_axis_size_control=flags[0])
    assert (dataset_way != expected) == (flags[0] and name in WITHOUT_AXES_IN_THEIR_LAYOUT)
    # (copying a figure moves each trace's "type" last in the figure copied:
    # plotly's way, before as now)
    given = json.dumps(fig.to_plotly_json(), cls=PlotlyJSONEncoder)
    lf.start_page()
    div = lf.figure_to_div(fig, include_plot_controls=flags[1], include_axis_size_control=flags[0])
    assert (div, _drawn_payload()) == (expected[0], drawn.drawn_text(expected[1]))
    assert json.dumps(fig.to_plotly_json(), cls=PlotlyJSONEncoder) == given  # the figure given is left as it was


@pytest.mark.parametrize("name", FIGURES)
def test_the_subject_report_writes_what_it_wrote_before(name):
    from meg_qc.calculation.objects import QC_derivative
    from meg_qc.plotting import meg_qc_plots
    fig = _figures()[name]
    lf.start_page()
    expected_div, expected_payload = before.subject_figure(go.Figure(fig))
    expected_payload = drawn.drawn_text(expected_payload)
    lf.start_page()
    assert meg_qc_plots._register_lazy_plotly_figure(fig) == expected_div
    assert _drawn_payload() == expected_payload
    lf.start_page()
    block = meg_qc_plots._plot_block_from_derivative(QC_derivative(content=fig, name="n", content_type="plotly"))
    assert expected_div in block and _drawn_payload() == expected_payload


# ---------------------------------------------------------------------------
# 3.1c item 13: two invariants the speed of 3.1b rests on
# ---------------------------------------------------------------------------

def _template_figure():
    template = {"layout": {"font": {"size": 17}, "title": {"x": 0.2}, "xaxis": {"gridcolor": "#123456"}},
                "data": {"scatter": [{"mode": "lines"}], "bar": [{"opacity": 0.5}]}}
    return go.Figure([go.Scatter(x=[0, 1], y=[1, 2], name="a"), go.Bar(x=[0], y=[1])],
                     layout={"template": template, "title": {"text": "A title"}, "margin": {"t": 30}})


def test_building_a_page_never_changes_a_cached_template():
    """A template is checked once and the same dict given to the payload of
    every figure that has it (``payload_json._TEMPLATES``): a page that
    changed it while it built a figure (the title taken out, a view's
    transform, the subject page's title and margin, the controls) would give
    every later figure with that template the changed one."""
    from meg_qc.calculation.objects import QC_derivative
    from meg_qc.plotting import meg_qc_plots
    from meg_qc.plotting import payload_json as pj

    def text(value):
        return json.dumps(value, cls=PlotlyJSONEncoder)

    key = json.dumps(_template_figure().layout.to_plotly_json()["template"])
    copied = text(go.Figure(_template_figure()).to_plotly_json()["layout"]["template"])  # plotly's copy of it
    lf.start_page()
    lf.figure_to_div(_template_figure())
    assert text(pj._TEMPLATES[key]) == copied
    lf.figure_to_div(_template_figure(), include_plot_controls=False)
    lf.figure_to_div(_template_figure(), transform=lambda page: page.update_layout(xaxis_title="x", height=300))
    meg_qc_plots._register_lazy_plotly_figure(_template_figure())
    meg_qc_plots._plot_block_from_derivative(QC_derivative(content=_template_figure(), name="n",
                                                           content_type="plotly"))
    assert text(pj._TEMPLATES[key]) == copied, "building those pages left the cached template as it was"
    # A second figure with the same template, after them: the right template,
    # every byte as the way before 3.1b gives (the payload as the page draws it).
    lf.start_page()
    div = lf.figure_to_div(_template_figure())
    expected = before.figure_to_div(_template_figure(), axes_from_traces=True)
    assert (div, _drawn_payload()) == (expected[0], drawn.drawn_text(expected[1]))
    lf.start_page()
    expected = before.subject_figure(_template_figure())
    assert (meg_qc_plots._register_lazy_plotly_figure(_template_figure()),
            _drawn_payload()) == (expected[0], drawn.drawn_text(expected[1]))


@pytest.mark.parametrize("name", FIGURES)
def test_a_figure_block_built_twice_from_one_derivative_is_the_same_and_leaves_it_as_it_was(name):
    """The subject report takes the derivatives as they are since 3.1b (no
    deep copy): a block built from one must leave it as it was, so a second
    block from it is the same, byte for byte. (Plotly's copy of a figure
    moves each trace's "type" key last in the figure copied, 3.1b's defect c:
    the figure's values are compared, not its keys' order.)"""
    from meg_qc.calculation.objects import QC_derivative
    from meg_qc.plotting import meg_qc_plots
    fig = _figures()[name]
    deriv = QC_derivative(content=fig, name="n", content_type="plotly", description_for_user="d")
    given = json.dumps(deriv.content.to_plotly_json(), cls=PlotlyJSONEncoder, sort_keys=True)
    blocks = []
    for _ in range(2):
        lf.start_page()
        blocks.append((meg_qc_plots._plot_block_from_derivative(deriv), dict(lf.LAZY_PLOT_PAYLOADS),
                       dict(lf.LAZY_PLOT_TEMPLATES)))
    assert blocks[0] == blocks[1]
    assert deriv.content is fig
    assert json.dumps(deriv.content.to_plotly_json(), cls=PlotlyJSONEncoder, sort_keys=True) == given


# ---------------------------------------------------------------------------
# 3.1d: each plot template held once in the page
# ---------------------------------------------------------------------------

def test_a_page_holds_each_plot_template_once_and_its_payloads_name_it():
    lf.start_page(id_prefix="lazy-qc")
    white = [go.Figure(go.Scatter(x=[0, 1], y=[1, 2]), layout={"template": "plotly_white"}) for _ in range(2)]
    for fig in [white[0], go.Figure(go.Bar(x=[0], y=[1])), white[1]]:
        lf.figure_to_div(fig)
    assert list(lf.LAZY_PLOT_TEMPLATES) == ["lazy-qc-template-1", "lazy-qc-template-2"]
    named = [json.loads(text)["figure"]["layout"]["template"] for text in lf.LAZY_PLOT_PAYLOADS.values()]
    assert named == ["lazy-qc-template-1", "lazy-qc-template-2", "lazy-qc-template-1"]
    assert json.loads(lf.LAZY_PLOT_TEMPLATES["lazy-qc-template-1"])["layout"]["paper_bgcolor"] == "white"
    tags = lf.payload_script_tags_html()
    assert tags.index("lazy-qc-template-2") < tags.index("<script id='lazy-qc-payload-1'")  # the templates first
    # 3.1h: what the Plot settings panel lists before them, once.
    assert tags.startswith("<script id='lazy-qc-plot-settings' class='plot-settings' type='application/json'>")
    assert tags.count("class='plot-template'") == 2 and tags.count("type='application/json'") == 6
    lf.start_page()
    assert lf.LAZY_PLOT_TEMPLATES == {}


def test_a_figure_without_a_template_names_none():
    """A payload whose figure has no template, or an empty one, is written as
    it is (and drawn as it was)."""
    lf.start_page()
    for layout in ({}, {"template": {}}, {"title": "t"}):
        figure = {"data": [], "layout": dict(layout)}
        lf._register_payload(figure, "Other", "420px", [])
        assert figure["layout"] == layout
    assert lf.LAZY_PLOT_TEMPLATES == {}
    assert [json.loads(t)["figure"]["layout"] for t in lf.LAZY_PLOT_PAYLOADS.values()] == [{}, {"template": {}},
                                                                                            {"title": "t"}]


def test_each_page_numbers_its_switches_from_one(tmp_path):
    """M3.1i: the switches' ids (``lazy_figures.toggle_id``) are numbered
    from ``fig-toggle-1`` on each page a process builds (before 3.1i, on
    across every page it built: a page's bytes depended on the pages built
    before it in the same process)."""
    code = ("from meg_qc.plotting import lazy_figures as lf\n"
            "lf.start_page(); first = [lf.toggle_id(), lf.toggle_id()]\n"
            "lf.start_page(id_prefix='other'); print(*first, lf.toggle_id(), lf.toggle_id())\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "MEEGQC_SETTINGS_DIR": str(tmp_path / "settings")})
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["fig-toggle-1", "fig-toggle-2", "fig-toggle-1", "fig-toggle-2"]
