"""meg_qc.plotting.distribution_figures: the distribution figure parts the
dataset-level reports share (legend, subject dots' controls, a summary grid's
pooled strip and shared bar). The values are those the reports wrote before
their copies became this module."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest

from meg_qc.plotting import distribution_figures as df_


@pytest.mark.parametrize("color, alpha, rgba", [
    ("#1f77b4", 0.26, "rgba(31,119,180,0.260)"),
    (" #FFFFFF ", 1, "rgba(255,255,255,1.000)"),
    ("red", 0.5, "red"),
    ("#fff", 0.5, "#fff"),
])
def test_hex_to_rgba(color, alpha, rgba):
    assert df_.hex_to_rgba(color, alpha) == rgba


@pytest.mark.parametrize("n, top, height", [(0, 50, 620), (3, 50, 620), (4, 72, 620), (30, 280, 740)])
def test_the_legend_sits_above_the_plot_in_a_growing_margin(n, top, height):
    layout = df_.adaptive_legend_layout(n)
    assert layout == {
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0,
                   "font": {"size": 11}, "itemsizing": "constant", "tracegroupgap": 4},
        "margin": {"l": 55, "r": 30, "t": top, "b": 60},
        "height": height,
    }
    assert df_.adaptive_legend_layout(n, groupclick="togglegroup")["legend"]["groupclick"] == "togglegroup"


def _dots_figure():
    fig = go.Figure([go.Box(y=[1, 2]), go.Scattergl(x=[0], y=[1], visible=False),
                     go.Scattergl(x=[0.2], y=[1], visible=True), go.Scattergl(x=[1], y=[2]),
                     go.Scattergl(x=[1.2], y=[2])])
    side_x = {level: [np.array([level / 10]), np.array([1 + level / 10])] for level in range(1, 9)}
    return fig, side_x


def test_subject_dot_controls_show_the_centered_dots_and_offer_the_side_ones():
    fig, side_x = _dots_figure()
    out = df_.attach_subject_dot_controls(fig, centered_trace_indices=[1, 3], side_trace_indices=[2, 4, 9],
                                          side_x_by_level=side_x)
    assert out is fig
    assert [t.visible for t in fig.data] == [None, True, False, True, False]
    menus = {m.name: m for m in fig.layout.updatemenus}
    assert list(menus) == ["Line thickness level", "Dot placement"]
    placement = menus["Dot placement"]
    assert placement.active == 0 and [b.label for b in placement.buttons] == ["Centered dots", "Side dots"]
    assert placement.buttons[0].args[0] == {"visible": [True, True, False, False, False]}
    assert list(placement.buttons[0].args[1]) == [1, 3, 2, 4, 9]
    assert placement.buttons[1].args[0] == {"visible": [False, False, True, True, True]}
    # Three side traces but positions for two: no level gives every trace its positions.
    assert "Side displacement level" not in menus


def test_side_displacement_levels_and_the_level_a_figure_opens_at():
    fig, side_x = _dots_figure()
    df_.attach_side_displacement_controller(fig, side_trace_indices=[2, 4], side_x_by_level=side_x)
    (menu,) = fig.layout.updatemenus
    assert menu.active == 3 and [b.label for b in menu.buttons] == [str(i) for i in range(1, 9)]
    assert list(menu.buttons[0].args[1]) == [2, 4] and menu.buttons[0].args[0]["x"][1][0] == pytest.approx(1.1)
    fig2, _ = _dots_figure()
    df_.attach_side_displacement_controller(fig2, side_trace_indices=[2, 4],
                                            side_x_by_level={3: side_x[3], 5: side_x[5]}, default_level=9)
    (menu2,) = fig2.layout.updatemenus
    assert [b.label for b in menu2.buttons] == ["3", "5"] and menu2.active == 1
    df_.attach_side_displacement_controller(fig2, side_trace_indices=[2, 4], side_x_by_level=side_x)
    assert len(fig2.layout.updatemenus) == 1  # one of each, whatever is asked


def test_dot_controls_need_dots_and_a_figure():
    fig, side_x = _dots_figure()
    df_.attach_dot_alignment_controller(fig, centered_trace_indices=[], side_trace_indices=[2])
    df_.attach_dot_alignment_controller(go.Figure(), centered_trace_indices=[1], side_trace_indices=[2])
    df_.attach_side_displacement_controller(fig, side_trace_indices=[], side_x_by_level=side_x)
    df_.attach_dot_alignment_controller(None, centered_trace_indices=[1], side_trace_indices=[2])
    assert not fig.layout.updatemenus
    df_.attach_dot_alignment_controller(fig, centered_trace_indices=[1], side_trace_indices=[2], default_side=True)
    df_.attach_dot_alignment_controller(fig, centered_trace_indices=[1], side_trace_indices=[2])
    (menu,) = fig.layout.updatemenus
    assert menu.active == 1


def test_a_pooled_strip():
    fig = go.Figure()
    vals = np.array([1.0, 2.0, 4.0])
    df_.add_pooled_violin_and_box(fig, np.zeros(3), vals, "#2A6FBB", "all recordings (n=3)")
    violin, box = fig.data
    assert (violin.type, violin.name, violin.spanmode, violin.fillcolor, violin.width) == (
        "violin", "all recordings (n=3)", "hard", "rgba(42,111,187,0.220)", 0.78)
    assert (box.type, box.name, box.fillcolor, box.width, box.whiskerwidth) == (
        "box", "box", "rgba(0,0,0,0)", 0.22, 0.95)
    df_.pooled_strip_layout(fig, title="STD", y_label="fT", unit="datasets", n=3)
    assert fig.layout.xaxis.title.text == "Datasets" and fig.layout.xaxis.ticktext == ("all datasets",)
    assert fig.layout.height == 410 and [a.text for a in fig.layout.annotations] == ["N=3 datasets"]
    quiet = go.Figure()
    df_.pooled_strip_layout(quiet, title="t", y_label="y", unit="recordings", n=2, counts_annotation=False)
    assert quiet.layout.xaxis.title.text == "Recordings" and not quiet.layout.annotations


def test_the_shared_bar_of_a_summary_grid():
    bar = df_.summary_shared_controls_panel_html("g-1")
    assert bar.startswith("<div class='summary-shared-controls' data-summary-group='g-1'>")
    assert bar.count("data-summary-kind='line'") == 8 and bar.count("data-summary-kind='disp'") == 12
    assert "<button class='plot-control-btn active' data-summary-kind='line' data-level='4'>4</button>" in bar
    assert "<button class='plot-control-btn active' data-summary-kind='disp' data-level='1'>1</button>" in bar
    assert ("<button class='plot-control-btn active' data-summary-kind='dotvis' data-level='1'>Show dots</button>"
            in bar)
