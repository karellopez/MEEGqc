"""meg_qc.plotting.lazy_figures: how every report puts a figure into its page
(the payload store, the placeholder, the controls drawn under a figure, the
title a control is given and the kind a figure is of). The values are those
the reports wrote before the four reports' copies became this module."""

from __future__ import annotations

import json
import re

import plotly.graph_objects as go
import pytest

from meg_qc.plotting import lazy_figures as lf


def _payload(div: str) -> dict:
    pid = re.search(r"data-payload-id='([^']+)'", div).group(1)
    return json.loads(lf.LAZY_PLOT_PAYLOADS[pid].replace("<\\/", "</"))


def test_a_page_numbers_its_figures_from_one_with_its_prefix():
    lf.start_page(id_prefix="lazy-qc")
    first = lf.register_lazy_figure(go.Figure(), height_px="420px")
    second = lf.register_lazy_figure(go.Figure(), height_px="500px", controls=[{"title": "t"}])
    assert first == ("<div class='lazy-plot-wrap'><div id='lazy-qc-plot-1' class='js-lazy-plot' "
                     "data-payload-id='lazy-qc-payload-1' style='height:420px; width:100%;'></div>"
                     "<div class='plot-controls'></div></div>")
    assert "id='lazy-qc-plot-2'" in second and "data-payload-id='lazy-qc-payload-2'" in second
    assert list(lf.LAZY_PLOT_PAYLOADS) == ["lazy-qc-payload-1", "lazy-qc-payload-2"]
    assert _payload(second)["controls"] == [{"title": "t"}]
    lf.start_page()
    assert lf.LAZY_PLOT_PAYLOADS == {}
    assert "id='lazy-plot-1'" in lf.register_lazy_figure(go.Figure(), height_px="420px")


def test_a_payload_is_closed_tag_safe_and_listed_as_a_script():
    lf.start_page()
    fig = go.Figure(go.Scatter(x=[0, 1], y=[1, 2], name="</script>"))
    div = lf.register_lazy_figure(fig, height_px="420px")
    pid = re.search(r"data-payload-id='([^']+)'", div).group(1)
    assert "</script>" not in lf.LAZY_PLOT_PAYLOADS[pid]
    payload = _payload(div)
    assert list(payload) == ["figure", "config", "controls", "kind"]
    assert payload["config"] == {"responsive": True, "displaylogo": False}
    assert payload["controls"] == [] and payload["kind"] == "Line / spectrum"
    tags = lf.payload_script_tags_html()
    assert tags == f"<script id='{pid}' type='application/json'>{lf.LAZY_PLOT_PAYLOADS[pid]}</script>"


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


def test_axes_from_traces_only_for_the_reports_that_ask():
    """A figure whose layout names no axis gets the control only with
    ``axes_from_traces`` (the subject report's figures), for x and y."""
    plain = go.Figure(go.Bar(x=[1], y=[2]))
    lf.attach_axis_label_size_controller(plain)
    assert not plain.layout.updatemenus
    lf.attach_axis_label_size_controller(plain, axes_from_traces=True)
    (menu,) = plain.layout.updatemenus
    assert set(menu.buttons[3].args[0]) == {"xaxis.tickfont.size", "xaxis.title.font.size",
                                            "yaxis.tickfont.size", "yaxis.title.font.size"}
    pie = go.Figure(go.Pie(values=[1, 2]))
    lf.attach_axis_label_size_controller(pie, axes_from_traces=True)
    assert not pie.layout.updatemenus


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
    assert lf.infer_updatemenu_title(menu, 3) == title


def test_extracted_controls_are_buttons_under_the_figure():
    fig = go.Figure(go.Scatter(x=[0], y=[0]))
    fig.update_layout(updatemenus=[_menu(labels=["Heat: a", "Heat: b"]), _menu(labels=[]),
                                   go.layout.Updatemenu(active=1, buttons=[{"label": "1", "args": [{"marker.size": 2}]}])])
    controls = lf.extract_figure_controls(fig)
    assert controls == [
        {"title": "Heat summary variant", "active": 0,
         "buttons": [{"label": "Heat: a", "method": "restyle", "args": [{}]},
                     {"label": "Heat: b", "method": "restyle", "args": [{}]}]},
        {"title": "Dot size level", "active": 1,
         "buttons": [{"label": "1", "method": "restyle", "args": [{"marker.size": 2}]}]},
    ]
    assert fig.layout.updatemenus == ()
    assert lf.extract_figure_controls(go.Figure()) == []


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
    assert lf.infer_figure_kind(go.Figure(traces)) == kind
