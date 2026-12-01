"""Distribution figures the dataset-level reports share: their legend, the
subject dots beside a violin or a box and the controls that move them, the
pooled "all recordings" (or "all datasets") strip of a summary grid, and the
shared bar that sets the levels of every figure of such a grid.

Used by the dataset QA report (:mod:`meg_qc.plotting.meg_qc_dataset_plots`),
the dataset QC report (:mod:`meg_qc.plotting.meg_qc_dataset_qc_plots`) and
the multi-dataset report (:mod:`meg_qc.plotting.meg_qc_multi_dataset_plots`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

from meg_qc.plotting.style_controls import menu_names, style_menus


def hex_to_rgba(color: str, alpha: float) -> str:
    """``#rrggbb`` as ``rgba(r,g,b,alpha)``; any other color as it is."""
    c = str(color).strip()
    if c.startswith("#") and len(c) == 7:
        r = int(c[1:3], 16)
        g = int(c[3:5], 16)
        b = int(c[5:7], 16)
        return f"rgba({r},{g},{b},{float(alpha):.3f})"
    return c


def adaptive_legend_layout(n_entries: int, groupclick: str = "") -> dict:
    """Return Plotly ``legend`` + ``margin`` + ``height`` kwargs for
    non-overlapping title / legend / plot zones.

    The legend is **always horizontal**, placed above the plot area with
    ``y > 1`` so it lives in the top-margin band. The top margin grows
    dynamically to accommodate multi-row wrapping, so legend and plot
    content never overlap. The title is rendered as independent HTML above
    the figure (:func:`meg_qc.plotting.lazy_figures.figure_to_div`).
    ``groupclick``: Plotly's legend ``groupclick`` (none when empty).
    """
    entries_per_row = 3  # conservative for typical label widths
    n_rows = max(1, -(-n_entries // entries_per_row))
    legend_height_px = n_rows * 26 + 20
    margin_t = max(50, legend_height_px)
    d: dict = {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "left",
        "x": 0.0,
        "font": {"size": 11},
        "itemsizing": "constant",
        "tracegroupgap": 4,
    }
    if groupclick:
        d["groupclick"] = groupclick
    return {
        "legend": d,
        "margin": {"l": 55, "r": 30, "t": margin_t, "b": 60},
        "height": max(620, margin_t + 60 + 400),
    }


# ---------------------------------------------------------------------------
# Subject dots beside a violin or a box
# ---------------------------------------------------------------------------

#: How far beside its group a side dot sits, at each displacement level.
SIDE_DISPLACEMENT_BY_LEVEL = {1: 0.10, 2: 0.14, 3: 0.18, 4: 0.22, 5: 0.26, 6: 0.30, 7: 0.34, 8: 0.38}
#: The displacement level a figure opens at.
DEFAULT_SIDE_LEVEL = 4


def _has_menu(fig: go.Figure, name: str) -> bool:
    """True when the figure has an update menu named ``name``."""
    return name in menu_names(fig.layout.updatemenus or ())


def _add_menus(fig: go.Figure, menus: Sequence[Optional[dict]]) -> None:
    """Add the menus given (None: no menu) to the figure's, in one update."""
    added = [menu for menu in menus if menu is not None]
    if added:
        fig.update_layout(updatemenus=list(fig.layout.updatemenus or ()) + added)


def attach_dot_alignment_controller(
    fig: go.Figure,
    *,
    centered_trace_indices: Sequence[int],
    side_trace_indices: Sequence[int],
    default_side: bool = False,
) -> None:
    """Attach a controller to toggle subject dots between centered and side placement."""
    _add_menus(fig, [dot_alignment_menu(fig, centered_trace_indices=centered_trace_indices,
                                        side_trace_indices=side_trace_indices, default_side=default_side)])


def dot_alignment_menu(
    fig: go.Figure,
    *,
    centered_trace_indices: Sequence[int],
    side_trace_indices: Sequence[int],
    default_side: bool = False,
) -> Optional[dict]:
    """The "Dot placement" control (:func:`attach_dot_alignment_controller`),
    None when the figure has one or no dots to place."""
    if fig is None or not fig.data:
        return None
    centered = [int(i) for i in centered_trace_indices]
    side = [int(i) for i in side_trace_indices]
    if not centered or not side or _has_menu(fig, "Dot placement"):
        return None

    target_indices = centered + side
    centered_visible = [True] * len(centered) + [False] * len(side)
    side_visible = [False] * len(centered) + [True] * len(side)
    return dict(
        name="Dot placement",
        type="buttons",
        direction="right",
        showactive=True,
        active=1 if default_side else 0,
        buttons=[
            dict(
                label="Centered dots",
                method="restyle",
                args=[{"visible": centered_visible}, target_indices],
            ),
            dict(
                label="Side dots",
                method="restyle",
                args=[{"visible": side_visible}, target_indices],
            ),
        ],
    )


def attach_side_displacement_controller(
    fig: go.Figure,
    *,
    side_trace_indices: Sequence[int],
    side_x_by_level: Dict[int, List[np.ndarray]],
    default_level: int = 4,
) -> None:
    """Attach a controller to vary side-dot horizontal displacement (levels 1..8)."""
    _add_menus(fig, [side_displacement_menu(fig, side_trace_indices=side_trace_indices,
                                            side_x_by_level=side_x_by_level, default_level=default_level)])


def side_displacement_menu(
    fig: go.Figure,
    *,
    side_trace_indices: Sequence[int],
    side_x_by_level: Dict[int, List[np.ndarray]],
    default_level: int = 4,
) -> Optional[dict]:
    """The "Side displacement level" control
    (:func:`attach_side_displacement_controller`), None when the figure has
    one, no side dots or no level that gives every side trace its positions."""
    if fig is None or not fig.data:
        return None
    side_indices = [int(i) for i in side_trace_indices]
    if not side_indices or _has_menu(fig, "Side displacement level"):
        return None
    levels = _levels_with_positions(side_x_by_level, len(side_indices))
    if not levels:
        return None
    active = int(np.clip(int(default_level), min(levels), max(levels))) - 1
    active = max(0, min(active, len(levels) - 1))
    return dict(
        name="Side displacement level",
        type="buttons",
        direction="right",
        showactive=True,
        active=active,
        buttons=[
            dict(
                label=str(level),
                method="restyle",
                args=[{"x": side_x_by_level[level]}, side_indices],
            )
            for level in levels
        ],
    )


def _levels_with_positions(side_x_by_level: Dict[int, List[np.ndarray]], n_traces: int) -> List[int]:
    """The levels 1 to 8 that give every side trace its positions."""
    return [lv for lv in range(1, 9) if lv in side_x_by_level and len(side_x_by_level[lv]) == n_traces]


def attach_subject_dot_controls(
    fig: go.Figure,
    *,
    centered_trace_indices: Sequence[int],
    side_trace_indices: Sequence[int],
    side_x_by_level: Dict[int, List[np.ndarray]],
    default_level: int = DEFAULT_SIDE_LEVEL,
) -> go.Figure:
    """The controls of a distribution figure with subject dots: line and dot
    style levels, the dots centered on their group (shown) or beside it
    (hidden until chosen), and how far beside. Returns the figure.

    The three are added in one update of the figure's menus (each update
    validates every menu the figure holds again)."""
    style = style_menus(fig, menu_names(fig.layout.updatemenus or ()), default_line_width=2.2,
                        default_marker_size=8.0)
    for idx in centered_trace_indices:
        if 0 <= idx < len(fig.data):
            fig.data[idx].visible = True
    for idx in side_trace_indices:
        if 0 <= idx < len(fig.data):
            fig.data[idx].visible = False
    _add_menus(fig, list(style or []) + [
        dot_alignment_menu(fig, centered_trace_indices=centered_trace_indices,
                           side_trace_indices=side_trace_indices, default_side=False),
        side_displacement_menu(fig, side_trace_indices=side_trace_indices, side_x_by_level=side_x_by_level,
                               default_level=default_level),
    ])
    return fig


# ---------------------------------------------------------------------------
# A summary grid: its pooled strips and its shared bar
# ---------------------------------------------------------------------------

def add_pooled_violin_and_box(fig: go.Figure, x: np.ndarray, vals: np.ndarray, color: str, name: str) -> None:
    """The violin of all ``vals`` (named ``name``) and the box over it, at
    ``x``, of a summary grid's pooled strip."""
    fig.add_trace(
        go.Violin(
            x=x,
            y=vals,
            name=name,
            box_visible=False,
            meanline_visible=False,
            points=False,
            line={"width": 2.2, "color": color},
            fillcolor=hex_to_rgba(color, 0.22),
            opacity=0.70,
            width=0.78,
            spanmode="hard",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Box(
            x=x,
            y=vals,
            name="box",
            boxpoints=False,
            line={"width": 2.2, "color": color},
            marker={"color": color},
            fillcolor="rgba(0,0,0,0)",
            opacity=1.0,
            whiskerwidth=0.95,
            width=0.22,
            showlegend=False,
        )
    )


def pooled_strip_layout(fig: go.Figure, *, title: str, y_label: str, unit: str, n: int,
                        counts_annotation: bool = True) -> None:
    """The layout of a summary grid's pooled strip of ``n`` dots, one per
    ``unit`` ("recordings", "datasets"), with ``N=<n> <unit>`` in its corner
    when ``counts_annotation``."""
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title=unit.capitalize(),
        yaxis_title=y_label,
        template="plotly_white",
        margin={"l": 50, "r": 12, "t": 72, "b": 48},
        height=410,
    )
    fig.update_xaxes(tickmode="array", tickvals=[0.0], ticktext=[f"all {unit}"], range=[-0.55, 0.55])
    if counts_annotation:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.98,
            y=0.98,
            xanchor="right",
            yanchor="top",
            showarrow=False,
            text=f"N={n} {unit}",
            font={"size": 11, "color": "#2f4a68"},
        )


def summary_shared_controls_panel_html(summary_group_id: str) -> str:
    """Single shared controller panel for the summary-strip plots of a grid."""

    def _buttons(kind: str, *, n: int = 8, active_level: int = 4) -> str:
        return "".join(
            f"<button class='plot-control-btn{' active' if i == active_level else ''}' "
            f"data-summary-kind='{kind}' data-level='{i}'>{i}</button>"
            for i in range(1, n + 1)
        )

    return (
        f"<div class='summary-shared-controls' data-summary-group='{summary_group_id}'>"
        "<div class='plot-control-group'>"
        "<div class='plot-control-title'>Line thickness level</div>"
        f"<div class='plot-control-row'>{_buttons('line')}</div>"
        "</div>"
        "<div class='plot-control-group'>"
        "<div class='plot-control-title'>Dot size level</div>"
        f"<div class='plot-control-row'>{_buttons('dot')}</div>"
        "</div>"
        "<div class='plot-control-group'>"
        "<div class='plot-control-title'>Axis label/ticks size level</div>"
        f"<div class='plot-control-row'>{_buttons('axis')}</div>"
        "</div>"
        "<div class='plot-control-group'>"
        "<div class='plot-control-title'>Dot visibility</div>"
        "<div class='plot-control-row'>"
        "<button class='plot-control-btn active' data-summary-kind='dotvis' data-level='1'>Show dots</button>"
        "<button class='plot-control-btn' data-summary-kind='dotvis' data-level='0'>Hide dots</button>"
        "</div>"
        "</div>"
        "<div class='plot-control-group'>"
        "<div class='plot-control-title'>Dot displacement level</div>"
        f"<div class='plot-control-row'>{_buttons('disp', n=12, active_level=1)}</div>"
        "</div>"
        "</div>"
    )
