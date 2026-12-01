"""meg_qc.plotting.lazy_figures: how every report puts a figure into its page
(the payload store, the placeholder, the controls drawn under a figure, the
title a control is given and the kind a figure is of). The values are those
the reports wrote before the four reports' copies became this module."""

from __future__ import annotations

import json
import re

import numpy as np
import plotly.graph_objects as go
import pytest
from plotly.utils import PlotlyJSONEncoder

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting.style_controls import attach_distribution_style_controls, attach_matching_style_controls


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


# ---------------------------------------------------------------------------
# 3.1b: the same payload as the way every figure went into its page before
# ---------------------------------------------------------------------------

def _payload_before(fig_out: go.Figure, controls) -> str:
    """register_lazy_figure's payload before 3.1b: plotly's encoder."""
    return json.dumps({"figure": fig_out.to_plotly_json(), "config": {"responsive": True, "displaylogo": False},
                       "controls": controls or [], "kind": lf.infer_figure_kind(fig_out)},
                      cls=PlotlyJSONEncoder, separators=(",", ":")).replace("</", "<\\/")


def _placeholder(number: int, height: str) -> str:
    return ("<div class='lazy-plot-wrap'>"
            f"<div id='lazy-plot-{number}' class='js-lazy-plot' data-payload-id='lazy-payload-{number}' "
            f"style='height:{height}; width:100%;'></div><div class='plot-controls'></div></div>")


def _figure_to_div_before(fig, include_axis_size_control=True, include_plot_controls=True):
    """figure_to_div before 3.1b: the whole figure copied, each control put
    into it through plotly's validated setters, then taken out. Its div (the
    page's first figure) and payload."""
    fig_out = go.Figure(fig)
    title_html = lf._title_html(fig_out)
    if include_plot_controls:
        attach_matching_style_controls(fig_out)
    if include_axis_size_control:
        lf.attach_axis_label_size_controller(fig_out)
    controls = lf.extract_figure_controls(fig_out) if include_plot_controls else []
    return title_html + _placeholder(1, lf._height_px(fig_out)), _payload_before(fig_out, controls)


def _subject_figure_before(fig, min_height_px=520):
    """The subject report's _register_lazy_plotly_figure before 3.1b."""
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
    lf.attach_axis_label_size_controller(fig_out, axes_from_traces=True)
    controls = lf.extract_figure_controls(fig_out)
    height = fig_out.layout.height if isinstance(fig_out.layout.height, (int, float)) else 640
    return _placeholder(1, f"{max(int(height), min_height_px)}px"), _payload_before(fig_out, controls)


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


@pytest.mark.parametrize("flags", _FLAGS, ids=["all controls", "axis only", "plot only", "none"])
@pytest.mark.parametrize("name", FIGURES)
def test_figure_to_div_writes_what_it_wrote_before(name, flags):
    """3.1b: a figure is no longer copied with its menus, given its controls
    through plotly's setters and serialized to list its axes; its div and
    payload are byte for byte what they were."""
    fig = _figures()[name]
    lf.start_page()
    expected_div, expected_payload = _figure_to_div_before(fig, include_plot_controls=flags[1],
                                                           include_axis_size_control=flags[0])
    # (copying a figure moves each trace's "type" last in the figure copied:
    # plotly's way, before as now)
    given = json.dumps(fig.to_plotly_json(), cls=PlotlyJSONEncoder)
    lf.start_page()
    div = lf.figure_to_div(fig, include_plot_controls=flags[1], include_axis_size_control=flags[0])
    assert div == expected_div
    assert lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"] == expected_payload
    assert json.dumps(fig.to_plotly_json(), cls=PlotlyJSONEncoder) == given  # the figure given is left as it was


@pytest.mark.parametrize("name", FIGURES)
def test_the_subject_report_writes_what_it_wrote_before(name):
    from meg_qc.calculation.objects import QC_derivative
    from meg_qc.plotting import meg_qc_plots
    fig = _figures()[name]
    lf.start_page()
    expected_div, expected_payload = _subject_figure_before(go.Figure(fig))
    lf.start_page()
    assert meg_qc_plots._register_lazy_plotly_figure(fig) == expected_div
    assert lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"] == expected_payload
    lf.start_page()
    block = meg_qc_plots._plot_block_from_derivative(QC_derivative(content=fig, name="n", content_type="plotly"))
    assert expected_div in block and lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"] == expected_payload
