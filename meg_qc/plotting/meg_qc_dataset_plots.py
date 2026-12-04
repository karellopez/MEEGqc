"""Dataset-level QA plotting for MEGqc derivatives.

This module builds dataset-level QA HTML reports from the summaries the
MEGqc calculation stores (:mod:`meg_qc.summaries`): the dataset's, and each
recording's where a figure draws every recording's values. It reads them
through :mod:`meg_qc.outputs`, after making those missing or out of date
(outputs of an earlier version: :func:`meg_qc.summaries.prepare`), and
writes the report into the analysis folder
(``reports/desc-datasetQaReport_<modality>.html``). Nothing is
computed from the recordings' metric tables here.

Public entrypoint
-----------------
``make_dataset_plots_meg_qc(dataset_path, derivatives_base=None, n_jobs=1)``
"""

from __future__ import annotations

import datetime as dt
import os
import html
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from meg_qc.plotting.reference_sources import (
    contribution_html,
    describe_source,
    parse_plugin_references,
    remember_label,
    source_key,
    symbols_for,
)
from meg_qc.plotting.style_controls import (
    attach_distribution_style_controls as _attach_distribution_style_controls,
)
from meg_qc.plotting.plotly_bundle import plotly_js_html
from meg_qc.plotting.report_page import (
    subtabs_html,
    styles_end_and_loading_html,
    HTML_HEAD_START,
    REPORT_TOOLS_HTML,
    BODY_END_HTML,
    PAGE_SCRIPT_VARIABLES_JS,
    script_start_js,
    tab_row_html,
    PAGE_CSS,
    EXTERNAL_CONTROLS_JS,
    FIGURE_VARIANT_JS,
    GRID_TOGGLE_JS,
    HIDE_LOADING_JS,
    LAZY_RENDER_JS,
    PLOTLY_CONTROL_ACTION_JS,
    RESIZE_AND_OPEN_JS,
    SUBTAB_JS,
    SUBTAB_START_JS,
    SUMMARY_BUTTON_JS,
    SUMMARY_GRID_CSS,
    SUMMARY_STATE_JS,
    TABLE_CSS,
    TAB_ACTIVATE_JS,
)
from plotly.subplots import make_subplots

import meg_qc
from meg_qc.outputs import Analysis, Inventory, analysis_for, listed_as, path_for, report_path, scan, write
from meg_qc.outputs.location import NON_PROFILE
from meg_qc.plotting.topomap_2d import make_flat_topomap_figure, BLUE_RED_COLORSCALE
from meg_qc.plotting.universal_plots import _add_colormap_menu_3d, _add_solid_cap_toggle_to_3d_figure
from meg_qc.summaries import (
    CH_TYPES,
    METRICS,
    PROFILE_FIELDS,
    DatasetView,
    RunMetricRow,
    SensorLayout,
    TopomapPayload,
    calculation_inventory,
    finite_values,
    mains_frequency,
    muscle_profile_quantiles,
    pad_matrix,
    prepare,
    provenance_note,
    read_dataset,
    robust_normalize,
    run_records,
)
# Shared "Plot settings" panel (issue #136): one source of truth for the panel
# CSS/HTML/JS, figure-kind classification, and control-title inference, reused
# across the subject / dataset / multi-dataset reports.
from meg_qc.plotting.meg_qc_plots import (
    _PLOT_SETTINGS_CSS,
    _PLOT_SETTINGS_HTML,
    _PLOT_SETTINGS_JS,
    latest_settings_snapshot,
)
from meg_qc.plotting.lazy_figures import figure_to_div, payload_script_tags_html, start_page, toggle_id
from meg_qc.plotting.tab_processes import tab_contents, workers_for
from meg_qc.plotting import figure_help
from meg_qc.plotting.page_sections import PROVENANCE, builds, kept, note_html
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.plotting.report_split import write_report
from meg_qc.plotting.distribution_figures import (
    DEFAULT_SIDE_LEVEL,
    SIDE_DISPLACEMENT_BY_LEVEL,
    adaptive_legend_layout,
    add_pooled_violin_and_box,
    attach_subject_dot_controls,
    hex_to_rgba,
    pooled_strip_layout,
    summary_shared_controls_panel_html,
)


MODULES = ("STD", "PTP", "PSD", "ECG", "EOG", "Muscle")
MAX_POINTS_ECDF = 2500
MAX_POINTS_PROFILE = 2000
MAX_POINTS_VIOLIN = 3000
MAX_POINTS_SCATTER = 3500
MAX_HEATMAP_WINDOWS = 900
MAX_HEATMAP_CHANNELS = 350
MAX_RECORDINGS_OVERVIEW = 2200
MAX_SUBJECT_LINES = 160
TESLA_TO_PICO = 1e12


#: The report sections (meg_qc.plotting.report_options.SECTIONS) of the
#: dataset QA report's labels (and the multi-dataset QA report's, which uses
#: them): a metric's sub-tab, card, topographic map, profile or cumulative
#: distribution is built only when its section is (the report option
#: ``sections``). The header, the overview's tables and heatmaps, the
#: provenance and the Settings tab are always built.
SECTION_OF = {
    "STD": "std",
    "PtP": "ptp",
    "PSD": "psd",
    "PSD mains ratio": "psd",
    "ECG": "ecg",
    "ECG correlation": "ecg",
    "EOG": "eog",
    "EOG correlation": "eog",
    "Muscle": "muscle",
    "Muscle score": "muscle",
    "Head motion": "head",
}
#: The summary strip's environmental and hardware noise; the others are physiological.
_ENVIRONMENTAL = ("STD", "PtP", "PSD")


@dataclass
class ChTypeAccumulator:
    subjects: set = field(default_factory=set)
    run_count: int = 0
    #: The units of the recordings' STD and PtP values (DatasetRecordings'
    #: ``units``: fT/cm for planar gradiometers, fT for axial ones).
    amplitude_units: set = field(default_factory=set)
    runs_by_condition: Counter = field(default_factory=Counter)
    module_present: Counter = field(default_factory=Counter)
    module_missing: Counter = field(default_factory=Counter)

    std_dist_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    std_dist_mean_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    std_dist_upper_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    std_window_profiles: List[Dict[str, np.ndarray]] = field(default_factory=list)
    std_window_profiles_by_condition: Dict[str, List[Dict[str, np.ndarray]]] = field(default_factory=lambda: defaultdict(list))

    ptp_dist_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    ptp_dist_mean_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    ptp_dist_upper_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    ptp_window_profiles: List[Dict[str, np.ndarray]] = field(default_factory=list)
    ptp_window_profiles_by_condition: Dict[str, List[Dict[str, np.ndarray]]] = field(default_factory=lambda: defaultdict(list))

    psd_ratio_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    psd_harmonics_ratio_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    psd_profiles: List[Dict[str, np.ndarray]] = field(default_factory=list)
    psd_profiles_by_condition: Dict[str, List[Dict[str, np.ndarray]]] = field(default_factory=lambda: defaultdict(list))

    ecg_corr_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    eog_corr_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))

    muscle_scalar_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    muscle_mean_by_condition: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    # Each recording's highest muscle z-score in each second (its
    # MuscleProfile), as (first second, maxima): every recording's, and by task.
    muscle_seconds: List[Tuple[int, np.ndarray]] = field(default_factory=list)
    muscle_seconds_by_condition: Dict[str, List[Tuple[int, np.ndarray]]] = field(
        default_factory=lambda: defaultdict(list))
    # The quantiles over recordings of those, second by second
    # (meg_qc.summaries.muscle_profile_quantiles; DatasetMuscleProfile): over
    # every recording, and by task.
    muscle_profile: Optional[Dict[str, np.ndarray]] = None
    muscle_profile_by_condition: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)

    std_subject_profiles: Dict[str, List[Dict[str, np.ndarray]]] = field(default_factory=lambda: defaultdict(list))
    ptp_subject_profiles: Dict[str, List[Dict[str, np.ndarray]]] = field(default_factory=lambda: defaultdict(list))
    run_rows: List[RunMetricRow] = field(default_factory=list)

    # The channels x epochs maps of each task, over its recordings (the
    # dataset's matrices, DatasetSTDs / DatasetPtPsManual): {"Median": ...,
    # "Mean": ..., "Upper tail": ...}, one row per channel of
    # *_channels_by_condition.
    std_heatmap_variants_by_condition: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    ptp_heatmap_variants_by_condition: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    # The epochs of each recording's STD / PtP table, by task and run key.
    std_epochs_by_condition: Dict[str, Dict[str, int]] = field(default_factory=dict)
    ptp_epochs_by_condition: Dict[str, Dict[str, int]] = field(default_factory=dict)
    # The channel of every row of the maps above, per task: every recording's
    # rows were put in this order BY CHANNEL NAME before they were combined.
    std_channels_by_condition: Dict[str, List[str]] = field(default_factory=dict)
    ptp_channels_by_condition: Dict[str, List[str]] = field(default_factory=dict)

    std_topomap_by_condition: Dict[str, TopomapPayload] = field(default_factory=dict)
    ptp_topomap_by_condition: Dict[str, TopomapPayload] = field(default_factory=dict)
    psd_topomap_by_condition: Dict[str, TopomapPayload] = field(default_factory=dict)
    ecg_topomap_by_condition: Dict[str, TopomapPayload] = field(default_factory=dict)
    eog_topomap_by_condition: Dict[str, TopomapPayload] = field(default_factory=dict)
    std_topomap_count_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    ptp_topomap_count_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    psd_topomap_count_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    ecg_topomap_count_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    eog_topomap_count_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)

    #: The summary files read (:class:`meg_qc.outputs.Found`), listed by the
    #: Settings tab.
    sources: set = field(default_factory=set)


def _normalize_profile_quantiles(profile: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    fields = ["q05", "q25", "q50", "q75", "q95", "top5"]
    all_values = []
    for quantile in fields:
        if quantile in profile:
            all_values.append(np.asarray(profile[quantile], dtype=float).reshape(-1))
    if not all_values:
        return dict(profile)

    pool = finite_values(np.concatenate(all_values))
    if pool.size == 0:
        return dict(profile)
    center = float(np.nanmedian(pool))
    q25, q75 = np.nanquantile(pool, [0.25, 0.75])
    scale = float(q75 - q25)
    if (not np.isfinite(scale)) or scale <= np.finfo(float).eps:
        std = float(np.nanstd(pool))
        scale = std if std > np.finfo(float).eps else 1.0

    out = {}
    for key, vals in profile.items():
        arr = np.asarray(vals, dtype=float)
        if key in fields:
            out[key] = (arr - center) / scale
        else:
            out[key] = arr
    return out


def _coverage_sentence(payload: Optional[TopomapPayload]) -> str:
    """A sentence for under a topography whose channels were not all in
    every recording, else an empty string."""
    if payload is None:
        return ""
    n = len(payload.layout.names)
    partial = sum(1 for note in _coverage_notes(payload, n) if note)
    if not partial:
        return ""
    return (f" {partial} channel(s) are missing from some recordings: each shows the mean "
            "of the recordings that have it (the hover says how many).")


def _coverage_notes(payload: TopomapPayload, n: int) -> List[str]:
    """For each of the payload's first ``n`` channels, `` (mean of k of K
    recordings)`` when it was in fewer recordings than the best covered
    channel, else an empty string."""
    rec = payload.recordings
    if rec is None:
        return [""] * n
    rec = np.asarray(rec, dtype=float).reshape(-1)
    if rec.size < n or not np.any(rec[:n] > 0):
        return [""] * n
    most = float(np.nanmax(rec[:n]))
    return [
        f" (mean of {int(k)} of {int(most)} recordings)" if 0 < k < most else ""
        for k in rec[:n]
    ]


def _aggregate_window_profiles(profiles: List[Dict[str, np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
    if not profiles:
        return None

    max_len = max(len(p["q50"]) for p in profiles)
    if max_len == 0:
        return None

    def _stack(field: str) -> np.ndarray:
        arr = np.full((len(profiles), max_len), np.nan, dtype=float)
        for i, prof in enumerate(profiles):
            vals = np.asarray(prof[field], dtype=float).reshape(-1)
            if vals.size == 0:
                continue
            arr[i, : len(vals)] = vals
        return np.nanmedian(arr, axis=0)

    agg = {
        "x": np.arange(max_len, dtype=int),
        "q05": _stack("q05"),
        "q25": _stack("q25"),
        "q50": _stack("q50"),
        "q75": _stack("q75"),
        "q95": _stack("q95"),
    }
    if any("mean" in p for p in profiles):
        agg["mean"] = _stack("mean")
    if any("top5" in p for p in profiles):
        agg["top5"] = _stack("top5")
    return agg


def _aggregate_psd_profiles(profiles: List[Dict[str, np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
    if not profiles:
        return None

    ref = max(profiles, key=lambda p: len(p["freqs"]))
    ref_freqs = finite_values(ref["freqs"])
    if ref_freqs.size == 0:
        return None

    def _to_ref_grid(freqs: np.ndarray, values: np.ndarray) -> np.ndarray:
        freqs = finite_values(freqs)
        values = np.asarray(values, dtype=float).reshape(-1)
        if freqs.size == 0 or values.size == 0:
            return np.full(ref_freqs.shape, np.nan, dtype=float)

        # Keep only finite pairs and ensure increasing x for interpolation.
        pair_mask = np.isfinite(freqs) & np.isfinite(values[: len(freqs)])
        x = freqs[pair_mask]
        y = values[: len(freqs)][pair_mask]
        if x.size == 0:
            return np.full(ref_freqs.shape, np.nan, dtype=float)

        order = np.argsort(x)
        x = x[order]
        y = y[order]

        if x.size == ref_freqs.size and np.allclose(x, ref_freqs):
            return y
        return np.interp(ref_freqs, x, y, left=np.nan, right=np.nan)

    def _stack(field: str) -> np.ndarray:
        arr = np.full((len(profiles), ref_freqs.size), np.nan, dtype=float)
        for i, prof in enumerate(profiles):
            arr[i, :] = _to_ref_grid(prof["freqs"], prof[field])
        return np.nanmedian(arr, axis=0)

    out = {
        "x": ref_freqs,
        "q05": _stack("q05"),
        "q25": _stack("q25"),
        "q50": _stack("q50"),
        "q75": _stack("q75"),
        "q95": _stack("q95"),
    }
    if any("top5" in p for p in profiles):
        out["top5"] = _stack("top5")
    return out


def _epoch_consistency_notes(
    epochs_by_condition: Dict[str, Dict[str, int]],
) -> Dict[str, str]:
    """Build per-condition note describing whether epoch counts are aligned
    (``epochs_by_condition``: each recording's epochs, by task and run key)."""
    notes: Dict[str, str] = {}
    for cond, epochs in epochs_by_condition.items():
        counts = sorted({int(n) for n in epochs.values() if int(n) > 0})
        if not counts:
            continue
        if len(counts) == 1:
            notes[cond] = (
                f"Epoch counts are aligned across recordings in this task "
                f"(n_epochs={counts[0]})."
            )
        else:
            span = ", ".join(str(c) for c in counts)
            notes[cond] = (
                f"Epoch counts vary across recordings in this task ({span}). "
                "Matrices are padded during aggregation; padded cells are excluded "
                "from matrix statistics."
            )
    return notes


def _ecdf(values: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    arr = finite_values(values)
    if arr.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    x = np.sort(arr)
    y = np.arange(1, x.size + 1, dtype=float) / float(x.size)
    return x, y


def _downsample_indices(length: int, max_points: int) -> np.ndarray:
    if length <= max_points:
        return np.arange(length, dtype=int)
    idx = np.linspace(0, length - 1, num=max_points, dtype=int)
    return np.unique(idx)


def _make_ecdf_figure(values_by_condition: Dict[str, List[float]], title: str, x_title: str) -> Optional[go.Figure]:
    fig = go.Figure()
    for label in sorted(values_by_condition):
        x, y = _ecdf(values_by_condition[label])
        if x.size == 0:
            continue
        keep = _downsample_indices(x.size, MAX_POINTS_ECDF)
        x = x[keep]
        y = y[keep]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"{label} (n={x.size})",
                line={"width": 2},
            )
        )

    if not fig.data:
        return None

    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title=x_title,
        yaxis_title="ECDF",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0, "font": {"size": 11}},
        margin={"l": 55, "r": 30, "t": 50, "b": 50},
    )
    return fig


def _task_violin(label: str, values, **style) -> Optional[go.Violin]:
    """One task's violin (with its box) of its finite ``values``, at most
    MAX_POINTS_VIOLIN of them, drawn with ``style``; None when it has none."""
    vals = finite_values(values)
    if vals.size == 0:
        return None
    keep = _downsample_indices(vals.size, MAX_POINTS_VIOLIN)
    vals = vals[keep]
    return go.Violin(
        x=np.repeat(label, vals.size),
        y=vals,
        name=f"{label} (n={vals.size})",
        box_visible=True,
        meanline_visible=False,
        points=False,
        **style,
    )


def plot_violin_channel_distribution(
    values_by_condition: Dict[str, List[float]],
    title: str,
    y_title: str,
) -> Optional[go.Figure]:
    fig = go.Figure()
    for label in sorted(values_by_condition):
        trace = _task_violin(label, values_by_condition[label], line={"width": 1.1})
        if trace is not None:
            fig.add_trace(trace)

    if not fig.data:
        return None
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title="Task",
        yaxis_title=y_title,
        template="plotly_white",
        violinmode="group",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0, "font": {"size": 11}},
        margin={"l": 55, "r": 30, "t": 50, "b": 50},
    )
    return fig


def plot_quantile_band_timecourse(
    quantiles: Dict[str, np.ndarray],
    title: str,
    x_title: str,
    y_title: str,
) -> Optional[go.Figure]:
    if quantiles is None:
        return None

    x = np.asarray(quantiles["x"], dtype=float)
    q05 = np.asarray(quantiles["q05"], dtype=float)
    q25 = np.asarray(quantiles["q25"], dtype=float)
    q50 = np.asarray(quantiles["q50"], dtype=float)
    q75 = np.asarray(quantiles["q75"], dtype=float)
    q95 = np.asarray(quantiles["q95"], dtype=float)
    top5 = np.asarray(quantiles["top5"], dtype=float) if "top5" in quantiles else None

    valid = np.isfinite(x) & (
        np.isfinite(q05) | np.isfinite(q25) | np.isfinite(q50) | np.isfinite(q75) | np.isfinite(q95)
    )
    if not np.any(valid):
        return None
    x = x[valid]
    q05 = q05[valid]
    q25 = q25[valid]
    q50 = q50[valid]
    q75 = q75[valid]
    q95 = q95[valid]
    if top5 is not None:
        top5 = top5[valid]

    keep = _downsample_indices(x.size, MAX_POINTS_PROFILE)
    x = x[keep]
    q05 = q05[keep]
    q25 = q25[keep]
    q50 = q50[keep]
    q75 = q75[keep]
    q95 = q95[keep]
    if top5 is not None:
        top5 = top5[keep]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x, y=q95, mode="lines", line={"width": 0, "color": "rgba(0,0,0,0)"},
            showlegend=False, hoverinfo="skip"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=q05,
            mode="lines",
            line={"width": 0, "color": "rgba(0,0,0,0)"},
            fill="tonexty",
            fillcolor="rgba(88, 166, 255, 0.20)",
            name="Middle 90% of channels",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=q75, mode="lines", line={"width": 0, "color": "rgba(0,0,0,0)"},
            showlegend=False, hoverinfo="skip"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=q25,
            mode="lines",
            line={"width": 0, "color": "rgba(0,0,0,0)"},
            fill="tonexty",
            fillcolor="rgba(30, 136, 229, 0.28)",
            name="Middle 50% of channels (IQR)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=q50,
            mode="lines",
            line={"width": 2.3, "color": "#164B84"},
            name="Median across channels",
        )
    )
    if top5 is not None and np.any(np.isfinite(top5)):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=top5,
                mode="lines",
                line={"width": 1.8, "color": "#D1495B", "dash": "dash"},
                name="Mean of top 5 channels",
            )
        )

    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title=x_title,
        yaxis_title=y_title,
        template="plotly_white",
        margin={"l": 55, "r": 20, "t": 65, "b": 50},
    )
    return fig


def _make_quantile_band_figure(
    quantiles: Dict[str, np.ndarray],
    title: str,
    x_title: str,
    y_title: str,
) -> Optional[go.Figure]:
    return plot_quantile_band_timecourse(quantiles, title, x_title, y_title)


def plot_psd_median_band(
    psd_quantiles: Dict[str, np.ndarray],
    title: str,
) -> Optional[go.Figure]:
    if psd_quantiles is None:
        return None
    fig = plot_quantile_band_timecourse(
        psd_quantiles,
        title=title,
        x_title="Frequency (Hz)",
        y_title="Amplitude spectral density",
    )
    if fig is None:
        return None

    freqs = np.asarray(psd_quantiles["x"], dtype=float)
    q50 = np.asarray(psd_quantiles["q50"], dtype=float)
    mains = mains_frequency(freqs, q50)
    finite_freqs = finite_values(freqs)
    if mains is not None and finite_freqs.size:
        max_freq = float(np.nanmax(finite_freqs))
        harmonic = mains
        first = True
        while harmonic <= max_freq + 0.5:
            fig.add_vline(
                x=float(harmonic),
                line_width=1.2,
                line_dash="dot",
                line_color="rgba(108,117,125,0.60)",
            )
            if first:
                fig.add_annotation(
                    x=float(harmonic),
                    y=1.02,
                    yref="paper",
                    showarrow=False,
                    text=f"Mains frequency ({int(round(mains))} Hz)",
                    font={"size": 11, "color": "#495057"},
                    xanchor="left",
                )
                first = False
            harmonic += mains

    positive = np.isfinite(q50) & (q50 > 0)
    if np.any(positive):
        fig.update_yaxes(type="log")
    return fig


def _robust_bounds(values: np.ndarray) -> Optional[Tuple[float, float]]:
    vals = finite_values(values)
    if vals.size == 0:
        return None
    lo, hi = np.nanquantile(vals, [0.02, 0.98])
    if not np.isfinite(lo) or not np.isfinite(hi):
        return None
    if lo == hi:
        hi = lo + np.finfo(float).eps
    return float(lo), float(hi)


def plot_heatmap_sorted_channels_windows(
    matrix: np.ndarray | Dict[str, np.ndarray],
    title: str,
    color_title: str,
    summary_mode: str = "median",
    channel_names: Optional[Sequence[str]] = None,
) -> Optional[go.Figure]:
    """Render a channel-by-epoch heatmap with top/right summary controls.

    Parameters
    ----------
    matrix
        Either one matrix (``channels x epochs``) or a dict with multiple
        condition-level variants keyed by labels such as ``Median``, ``Mean``,
        ``Upper tail``.
    """
    if isinstance(matrix, dict):
        raw_variants = {
            str(label): np.asarray(arr, dtype=float)
            for label, arr in matrix.items()
            if np.asarray(arr).ndim == 2 and np.asarray(arr).size > 0
        }
    else:
        arr = np.asarray(matrix, dtype=float)
        raw_variants = {"Median": arr} if arr.ndim == 2 and arr.size > 0 else {}
    if not raw_variants:
        return None

    ordered_labels = [lbl for lbl in ("Median", "Mean", "Upper tail") if lbl in raw_variants]
    ordered_labels.extend([lbl for lbl in raw_variants.keys() if lbl not in ordered_labels])
    base_label = "Median" if "Median" in raw_variants else ordered_labels[0]

    n_rows = max(arr.shape[0] for arr in raw_variants.values())
    n_cols = max(arr.shape[1] for arr in raw_variants.values())
    padded = {label: pad_matrix(arr, n_rows, n_cols) for label, arr in raw_variants.items()}
    if channel_names is not None:
        supplied = [str(n) for n in channel_names]
    else:
        supplied = []
    if len(supplied) < n_rows:
        supplied = supplied + [f"channel-{idx:04d}" for idx in range(len(supplied), n_rows)]
    base_channel_names = np.asarray(supplied[:n_rows], dtype=object)

    base = padded[base_label]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if summary_mode == "upper_tail":
            base_summary = np.nanquantile(base, 0.95, axis=1)
        else:
            base_summary = np.nanmedian(base, axis=1)
    order = np.argsort(np.nan_to_num(base_summary, nan=-np.inf))[::-1]
    natural_order = np.arange(n_rows, dtype=int)

    row_keep = _downsample_indices(n_rows, MAX_HEATMAP_CHANNELS)
    col_keep = _downsample_indices(n_cols, MAX_HEATMAP_WINDOWS)

    def _payload_for(arr: np.ndarray, ch_order: np.ndarray) -> Dict[str, np.ndarray]:
        arr_sorted = arr[ch_order, :]
        z = arr_sorted[row_keep][:, col_keep]
        x = np.arange(n_cols, dtype=int)[col_keep]
        y = np.arange(n_rows, dtype=int)[row_keep]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            top_q05 = np.nanquantile(arr_sorted[:, col_keep], 0.05, axis=0)
            top_q25 = np.nanquantile(arr_sorted[:, col_keep], 0.25, axis=0)
            top_q50 = np.nanmedian(arr_sorted[:, col_keep], axis=0)
            top_q75 = np.nanquantile(arr_sorted[:, col_keep], 0.75, axis=0)
            top_q95 = np.nanquantile(arr_sorted[:, col_keep], 0.95, axis=0)
            top_mean = np.nanmean(arr_sorted[:, col_keep], axis=0)

            right_q05 = np.nanquantile(arr_sorted[row_keep, :], 0.05, axis=1)
            right_q25 = np.nanquantile(arr_sorted[row_keep, :], 0.25, axis=1)
            right_q50 = np.nanmedian(arr_sorted[row_keep, :], axis=1)
            right_q75 = np.nanquantile(arr_sorted[row_keep, :], 0.75, axis=1)
            right_q95 = np.nanquantile(arr_sorted[row_keep, :], 0.95, axis=1)
            right_mean = np.nanmean(arr_sorted[row_keep, :], axis=1)

        sorted_names = base_channel_names[ch_order]
        row_names = sorted_names[row_keep]
        heat_custom = np.tile(np.asarray(row_names, dtype=object)[:, None], (1, x.size))

        return {
            "x": x,
            "y": y,
            "z": z,
            "heat_custom": heat_custom,
            "right_custom": np.asarray(row_names, dtype=object),
            "top_q05": top_q05,
            "top_q25": top_q25,
            "top_q50": top_q50,
            "top_q75": top_q75,
            "top_q95": top_q95,
            "top_mean": top_mean,
            "right_q05": right_q05,
            "right_q25": right_q25,
            "right_q50": right_q50,
            "right_q75": right_q75,
            "right_q95": right_q95,
            "right_mean": right_mean,
        }

    payload_by_label = {label: _payload_for(padded[label], order) for label in ordered_labels}
    # Natural-order payloads for the channel order toggle.
    nat_payload_by_label = {label: _payload_for(padded[label], natural_order) for label in ordered_labels}
    z_all = np.concatenate(
        [vals["z"][np.isfinite(vals["z"])] for vals in payload_by_label.values() if np.any(np.isfinite(vals["z"]))],
        axis=0,
    ) if any(np.any(np.isfinite(vals["z"])) for vals in payload_by_label.values()) else np.array([], dtype=float)
    bounds = _robust_bounds(z_all)
    if bounds is None:
        return None
    zmin, zmax = bounds

    first = payload_by_label[ordered_labels[0]]
    fig = make_subplots(
        rows=2,
        cols=2,
        row_heights=[0.24, 0.76],
        column_widths=[0.86, 0.14],
        specs=[[{"type": "xy"}, {"type": "xy"}], [{"type": "heatmap"}, {"type": "xy"}]],
        vertical_spacing=0.18,
        horizontal_spacing=0.04,
    )

    # Top panel (epoch profile with quantile bands).
    fig.add_trace(go.Scatter(x=first["x"], y=first["top_q95"], mode="lines", line=dict(width=0), name="Middle 90% of channels", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=first["x"], y=first["top_q05"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(31,119,180,0.15)", name="Middle 90% of channels", hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=first["x"], y=first["top_q75"], mode="lines", line=dict(width=0), name="Middle 50% of channels", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=first["x"], y=first["top_q25"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(31,119,180,0.34)", name="Middle 50% of channels", hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=first["x"], y=first["top_q50"], mode="lines", line=dict(color="#0B3D91", width=2.4), name="Median across channels", hovertemplate="Epoch: %{x}<br>Median: %{y:.3g}<extra></extra>", visible=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=first["x"], y=first["top_mean"], mode="lines", line=dict(color="#D35400", width=2.4), name="Mean across channels", hovertemplate="Epoch: %{x}<br>Mean: %{y:.3g}<extra></extra>", visible=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=first["x"], y=first["top_q95"], mode="lines", line=dict(color="#8E44AD", width=2.4), name="Upper tail (q95) across channels", hovertemplate="Epoch: %{x}<br>Upper tail: %{y:.3g}<extra></extra>", visible=False), row=1, col=1)

    # Heatmap panel.
    fig.add_trace(
        go.Heatmap(
            z=first["z"],
            x=first["x"],
            y=first["y"],
            customdata=first["heat_custom"],
            coloraxis="coloraxis",
            hovertemplate="Channel: %{customdata}<br>Epoch: %{x}<br>Value: %{z:.3g}<extra></extra>",
            name="Channel x epoch heatmap",
            showscale=False,
        ),
        row=2,
        col=1,
    )

    # Right panel (channel profile with quantile bands).
    fig.add_trace(go.Scatter(x=first["right_q95"], y=first["y"], mode="lines", line=dict(width=0), name="Middle 90% of epochs", showlegend=False, hoverinfo="skip"), row=2, col=2)
    fig.add_trace(go.Scatter(x=first["right_q05"], y=first["y"], mode="lines", line=dict(width=0), fill="tonextx", fillcolor="rgba(31,119,180,0.15)", name="Middle 90% of epochs", showlegend=False, hoverinfo="skip"), row=2, col=2)
    fig.add_trace(go.Scatter(x=first["right_q75"], y=first["y"], mode="lines", line=dict(width=0), name="Middle 50% of epochs", showlegend=False, hoverinfo="skip"), row=2, col=2)
    fig.add_trace(go.Scatter(x=first["right_q25"], y=first["y"], mode="lines", line=dict(width=0), fill="tonextx", fillcolor="rgba(31,119,180,0.34)", name="Middle 50% of epochs", showlegend=False, hoverinfo="skip"), row=2, col=2)
    fig.add_trace(go.Scatter(x=first["right_q50"], y=first["y"], customdata=first["right_custom"], mode="lines", line=dict(color="#17A589", width=2.1), hovertemplate="Channel: %{customdata}<br>Median across epochs: %{x:.3g}<extra></extra>", showlegend=False, visible=True), row=2, col=2)
    fig.add_trace(go.Scatter(x=first["right_mean"], y=first["y"], customdata=first["right_custom"], mode="lines", line=dict(color="#D35400", width=2.1), hovertemplate="Channel: %{customdata}<br>Mean across epochs: %{x:.3g}<extra></extra>", showlegend=False, visible=False), row=2, col=2)
    fig.add_trace(go.Scatter(x=first["right_q95"], y=first["y"], customdata=first["right_custom"], mode="lines", line=dict(color="#8E44AD", width=2.1), hovertemplate="Channel: %{customdata}<br>Upper tail (q95) across epochs: %{x:.3g}<extra></extra>", showlegend=False, visible=False), row=2, col=2)

    trace_indices = list(range(15))

    metric_short = "STD" if "std" in color_title.lower() else ("PtP" if "ptp" in color_title.lower() else color_title)
    _ct = color_title.lower()
    if "mixed" in _ct:
        unit_short = "mixed fT"
    elif "ft/cm" in _ct:
        unit_short = "fT/cm"
    elif "ft" in _ct:
        unit_short = "fT"
    elif "µv" in _ct or "uv" in _ct:
        unit_short = "µV"
    else:
        unit_short = ""
    side_title = f"{metric_short} ({unit_short})" if unit_short else str(metric_short)
    colorbar_title = str(metric_short)

    variant_menus, order_menu = _channel_menus(ordered_labels, payload_by_label, nat_payload_by_label, trace_indices)
    menus = variant_menus

    menus.append(_profile_summary_menu("Top", -0.32, [4, 5, 6]))
    menus.append(
        dict(
            name="Line thickness level",
            type="buttons",
            direction="right",
            x=0.00,
            y=-0.60,
            xanchor="left",
            yanchor="top",
            showactive=True,
            active=1,
            bgcolor="#F3F8FE",
            bordercolor="#2B6CB0",
            borderwidth=1.8,
            font=dict(size=14, color="#0F3D6E"),
            pad=dict(r=16, t=10, l=14, b=10),
            buttons=[
                dict(
                    label=f"   {level}   ",
                    method="restyle",
                    args=[{"line.width": [float(level)] * 6}, [4, 5, 6, 12, 13, 14]],
                )
                for level in range(1, 9)
            ],
        )
    )
    menus.append(_profile_summary_menu("Right", -0.46, [12, 13, 14]))

    menus.append(order_menu)

    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_yaxes(title_text=side_title, row=1, col=1, automargin=True, title_standoff=10)
    fig.update_xaxes(title_text="Epoch index", row=2, col=1)
    fig.update_yaxes(title_text="Sorted channel index", row=2, col=1, autorange="reversed", automargin=True, title_standoff=10)
    fig.update_xaxes(visible=False, row=1, col=2)
    fig.update_yaxes(visible=False, row=1, col=2)
    fig.update_xaxes(title_text=side_title, row=2, col=2)
    fig.update_yaxes(showticklabels=False, row=2, col=2, autorange="reversed")

    fig.update_layout(
        title={"text": title, "x": 0.5, "y": 0.97, "xanchor": "center", "yanchor": "top"},
        template="plotly_white",
        margin={"l": 70, "r": 55, "t": 165, "b": 400},
        height=1020,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.06, "xanchor": "left", "x": 0, "font": {"size": 11}},
        coloraxis={
            "colorscale": "Viridis",
            "cmin": float(zmin),
            "cmax": float(zmax),
            "colorbar": {"title": colorbar_title, "x": 1.02, "len": 0.86},
        },
        updatemenus=menus,
    )
    return fig


def _variant_restyle_args(payload: Dict[str, np.ndarray]) -> Dict[str, List[object]]:
    """Build one restyle payload for all heatmap/top/right traces.

    Using direct restyle updates avoids intermittent redraw issues from
    frame animation in very large HTML reports.
    """
    none = None
    return {
        "x": [
            payload["x"],  # top q95
            payload["x"],  # top q05
            payload["x"],  # top q75
            payload["x"],  # top q25
            payload["x"],  # top median
            payload["x"],  # top mean
            payload["x"],  # top upper-tail
            payload["x"],  # heatmap
            payload["right_q95"],  # right q95
            payload["right_q05"],  # right q05
            payload["right_q75"],  # right q75
            payload["right_q25"],  # right q25
            payload["right_q50"],  # right median
            payload["right_mean"],  # right mean
            payload["right_q95"],  # right upper-tail
        ],
        "y": [
            payload["top_q95"],
            payload["top_q05"],
            payload["top_q75"],
            payload["top_q25"],
            payload["top_q50"],
            payload["top_mean"],
            payload["top_q95"],
            payload["y"],
            payload["y"],
            payload["y"],
            payload["y"],
            payload["y"],
            payload["y"],
            payload["y"],
            payload["y"],
        ],
        "z": [
            none,
            none,
            none,
            none,
            none,
            none,
            none,
            payload["z"],
            none,
            none,
            none,
            none,
            none,
            none,
            none,
        ],
        "customdata": [
            none,
            none,
            none,
            none,
            none,
            none,
            none,
            payload["heat_custom"],
            none,
            none,
            none,
            none,
            payload["right_custom"],
            payload["right_custom"],
            payload["right_custom"],
        ],
    }


def _channel_menus(ordered_labels: List[str], sorted_by_label: dict, natural_by_label: dict,
                   traces: List[int]) -> Tuple[List[dict], dict]:
    """A channel x epoch map's "Heat" buttons (a menu when it has more than
    one variant: none otherwise) and its "Channels" buttons, from each
    variant's data in the sorted and the natural channel order
    (:func:`_variant_button`, :func:`_order_button`)."""
    variants = []
    if len(ordered_labels) > 1:
        variants.append(dict(
            type="buttons",
            direction="right",
            x=0.00,
            y=-0.18,
            xanchor="left",
            yanchor="top",
            showactive=True,
            bgcolor="#EAF4FF",
            bordercolor="#1F5D9C",
            borderwidth=2.0,
            font=dict(size=14, color="#0F3D6E"),
            pad=dict(r=16, t=10, l=14, b=10),
            buttons=[_variant_button(label, None if label == ordered_labels[0] else
                                     _variant_restyle_args(sorted_by_label[label]),
                                     _variant_restyle_args(natural_by_label[label]), traces)
                     for label in ordered_labels],
        ))
    orders = (("   Channels: Sorted (high→low)   ", "Sorted channel index", sorted_by_label),
              ("   Channels: Natural order   ", "Channel index (original)", natural_by_label))
    order_menu = dict(
        type="buttons",
        direction="right",
        x=0.00,
        y=-0.74,
        xanchor="left",
        yanchor="top",
        showactive=True,
        bgcolor="#FFF8E1",
        bordercolor="#D4A017",
        borderwidth=1.8,
        font=dict(size=14, color="#7B6B1A"),
        pad=dict(r=16, t=10, l=14, b=10),
        buttons=[_order_button(order, label, title, None if variants else
                               _variant_restyle_args(by_label[ordered_labels[0]]), traces)
                 for order, (label, title, by_label) in enumerate(orders)],
    )
    return variants, order_menu


def _variant_button(label: str, sorted_args: Optional[dict], natural_args: dict, traces: List[int]) -> dict:
    """A channel x epoch map's "Heat" button: the variant ``label`` in both
    channel orders, sorted as its ``args`` (none for the variant the map is
    drawn with: the map's own data) and natural as its ``args2``. The page's
    script gives the map the one the "Channels" buttons chose
    (:data:`meg_qc.plotting.report_page.CONTROL_FORMS_JS`), so every variant
    is reached in either order and the map shows what both buttons say."""
    button = dict(label=f"   Heat: {label}   ", method="restyle", args2=[natural_args, traces])
    if sorted_args is not None:
        button["args"] = [sorted_args, traces]
    return button


def _order_button(order: int, label: str, title: str, data: Optional[dict], traces: List[int]) -> dict:
    """A channel x epoch map's "Channels" button giving the channel order
    ``order`` (0 sorted, 1 natural) and the axis ``title`` it names: with heat
    variants a "skip" button (``[order, layout]``) the page's script reads,
    giving the variant shown in that order; with one variant, its ``data``
    in that order."""
    layout = {"yaxis3.title.text": title}
    if data is None:
        return dict(label=label, method="skip", args=[order, layout])
    return dict(label=label, method="update", args=[data, layout, traces])


def _profile_summary_menu(side: str, y: float, trace_indices: List[int]) -> dict:
    """The buttons choosing the summary (median, mean, upper tail) the
    heatmap's ``side`` profile ("Top", "Right") shows, at height ``y``."""
    return dict(
        type="buttons",
        direction="right",
        x=0.00,
        y=y,
        xanchor="left",
        yanchor="top",
        showactive=True,
        bgcolor="#F3F8FE",
        bordercolor="#2B6CB0",
        borderwidth=1.8,
        font=dict(size=14, color="#0F3D6E"),
        pad=dict(r=16, t=10, l=14, b=10),
        buttons=[
            dict(label=f"   {side}: Median   ", method="restyle", args=[{"visible": [True, False, False]}, trace_indices]),
            dict(label=f"   {side}: Mean   ", method="restyle", args=[{"visible": [False, True, False]}, trace_indices]),
            dict(label=f"   {side}: Upper tail   ", method="restyle",
                 args=[{"visible": [False, False, True]}, trace_indices]),
        ],
    )


def plot_topomap_if_available(
    payload: Optional[TopomapPayload],
    title: str,
    color_title: str,
) -> Optional[go.Figure]:
    """Render the classic flattened (nose-up) interpolated topomap.

    Uses the shared 2D renderer (azimuthal projection of the 3D sensor
    geometry + interpolated field + sensor markers) so group and subject
    reports look identical. Falls back to the available 2D coordinates when
    the layout carries no Z column.
    """
    if payload is None:
        return None
    x = np.asarray(payload.layout.x, dtype=float).reshape(-1)
    y = np.asarray(payload.layout.y, dtype=float).reshape(-1)
    z = getattr(payload.layout, "z", None)
    z = None if z is None else np.asarray(z, dtype=float).reshape(-1)
    values = np.asarray(payload.values, dtype=float).reshape(-1)
    names = list(payload.layout.names)

    n = min(x.size, y.size, values.size, len(names))
    if z is not None:
        n = min(n, z.size)
    if n < 3:
        return None
    x, y, values, names = x[:n], y[:n], values[:n], names[:n]
    if z is not None:
        z = z[:n]

    hover = [f"{nm}{note}<br>value={v:.3g}"
             for nm, note, v in zip(names, _coverage_notes(payload, n), values)]
    return make_flat_topomap_figure(
        x, y, z, values, names,
        color_title=color_title,
        title=title,
        hovertext=hover,
    )


def plot_topomap_3d_if_available(
    payload: Optional[TopomapPayload],
    title: str,
    color_title: str,
) -> Optional[go.Figure]:
    """Render a 3D channel-position topomap aligned to sensor geometry.

    The rendering mirrors the single-run MEGqc 3D convention:
    - preserve the physical point-cloud geometry (centered only),
    - group exact same sensor coordinates into one marker (common for Elekta
      grad pairs), averaging values per location,
    - keep channel identities in hover text.
    """
    if payload is None:
        return None
    x = np.asarray(payload.layout.x, dtype=float).reshape(-1)
    y = np.asarray(payload.layout.y, dtype=float).reshape(-1)
    z_raw = np.asarray(payload.layout.z, dtype=float).reshape(-1) if payload.layout.z is not None else None
    values = np.asarray(payload.values, dtype=float).reshape(-1)
    if z_raw is not None:
        n = min(x.size, y.size, z_raw.size, values.size, len(payload.layout.names))
    else:
        n = min(x.size, y.size, values.size, len(payload.layout.names))
    if n < 3:
        return None

    x = x[:n]
    y = y[:n]
    values = values[:n]
    names = np.asarray(payload.layout.names[:n], dtype=object)
    notes = np.asarray(_coverage_notes(payload, n), dtype=object)
    if z_raw is not None:
        z_raw = z_raw[:n]
        mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z_raw) & np.isfinite(values)
    else:
        mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(values)
    if np.sum(mask) < 3:
        return None

    x = x[mask]
    y = y[mask]
    values = values[mask]
    names = names[mask]
    notes = notes[mask]

    if z_raw is not None:
        z = z_raw[mask]
    else:
        # Fallback pseudo-depth if true z is unavailable.
        xr = x - float(np.nanmean(x))
        yr = y - float(np.nanmean(y))
        scale = float(np.nanmax(np.sqrt(xr ** 2 + yr ** 2)))
        if (not np.isfinite(scale)) or scale <= np.finfo(float).eps:
            scale = 1.0
        xn = xr / scale
        yn = yr / scale
        radial2 = np.clip(xn ** 2 + yn ** 2, 0.0, 1.0)
        z = np.sqrt(1.0 - radial2)

    # Group identical locations (Elekta grad pairs) and average per-location value.
    coords = np.column_stack([x, y, z])
    rounded = np.round(coords, decimals=6)
    _, inv = np.unique(rounded, axis=0, return_inverse=True)
    xg: List[float] = []
    yg: List[float] = []
    zg: List[float] = []
    vg: List[float] = []
    hover: List[str] = []
    for key in np.unique(inv):
        idx = np.where(inv == key)[0]
        if idx.size == 0:
            continue
        xg.append(float(np.nanmean(x[idx])))
        yg.append(float(np.nanmean(y[idx])))
        zg.append(float(np.nanmean(z[idx])))
        vg.append(float(np.nanmean(values[idx])))
        hover_lines = [f"{names[i]}{notes[i]}: {values[i]:.3g}" for i in idx]
        hover.append("<br>".join(hover_lines))

    if len(xg) < 3:
        return None

    xg_arr = np.asarray(xg, dtype=float)
    yg_arr = np.asarray(yg, dtype=float)
    zg_arr = np.asarray(zg, dtype=float)
    vg_arr = np.asarray(vg, dtype=float)

    # Center the cloud while keeping physical geometry and orientation.
    xg_arr = xg_arr - float(np.nanmean(xg_arr))
    yg_arr = yg_arr - float(np.nanmean(yg_arr))
    zg_arr = zg_arr - float(np.nanmean(zg_arr))

    fig = go.Figure(
        go.Scatter3d(
            x=xg_arr,
            y=yg_arr,
            z=zg_arr,
            mode="markers",
            text=hover,
            hovertemplate="%{text}<br>Grouped value: %{marker.color:.3g}<extra></extra>",
            marker={
                "size": 9.5,
                "color": vg_arr,
                # Match the subject report's default convention (high=red, low=blue);
                # the color-map dropdown added below lets users switch palettes.
                "colorscale": BLUE_RED_COLORSCALE,
                "reversescale": False,
                "showscale": True,
                "colorbar": {"title": color_title, "x": 0.95, "len": 0.82},
                "line": {"width": 0.3, "color": "#2F3E46"},
                "opacity": 0.90,
            },
            showlegend=False,
        )
    )
    fig.update_layout(
        height=860,
        title={"text": title, "x": 0.5, "y": 0.98, "xanchor": "center", "yanchor": "top"},
        template="plotly_white",
        margin={"l": 24, "r": 24, "t": 38, "b": 16},
        scene={
            "domain": {"x": [0.02, 0.90], "y": [0.0, 1.0]},
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
            "aspectmode": "data",
            "camera": {"eye": {"x": 1.35, "y": 1.25, "z": 0.78}},
        },
    )
    _add_solid_cap_toggle_to_3d_figure(fig, xg_arr, yg_arr, zg_arr)
    # The sensor markers are trace 0 (the cap mesh is added afterwards), so the
    # color-map dropdown restyles trace 0 — same controls as the subject report.
    _add_colormap_menu_3d(fig, 0)
    return fig


def _trace_numeric(values) -> Optional[np.ndarray]:
    if values is None:
        return None
    try:
        arr = np.asarray(values, dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size == 0:
        return None
    if not np.any(np.isfinite(arr)):
        return None
    return arr


_NORMALIZED_ATTRIBUTES = (
    # (modes, trace types, attribute): the values a mode scales.
    (("y", "auto"), ("scatter", "scattergl", "violin", "box"), "y"),
    (("x", "auto"), ("histogram",), "x"),
    (("x",), ("scatter", "scattergl"), "x"),
    (("color",), ("scatter", "scattergl"), "customdata"),
)


def _normalize_in_place(fig: go.Figure, mode: str) -> None:
    """Normalize a copy of a Plotly figure for UI toggles: ``fig``, the copy
    put into the page (:func:`meg_qc.plotting.lazy_figures.figure_to_div`'s
    ``transform``), changed in place.

    The goal is visual comparability, not replacement of raw values. We only
    transform coordinates relevant to the requested mode and keep structure,
    labels, and trace grouping intact so users can switch views consistently.
    """
    for tr in fig.data:
        _normalize_trace(tr, mode)
    if mode in ("y", "auto"):
        _mark_normalized_axes(fig.layout, "yaxis")
    if mode == "x":
        _mark_normalized_axes(fig.layout, "xaxis")


def _normalize_trace(tr, mode: str) -> None:
    """One trace's values scaled for ``mode`` (:func:`robust_normalize`)."""
    t = getattr(tr, "type", "")
    if mode == "color" and t in ("scatter", "scattergl") and getattr(tr, "marker", None) is not None:
        _scale(tr.marker, "color")
    for modes, types, attribute in _NORMALIZED_ATTRIBUTES:
        if mode in modes and t in types:
            _scale(tr, attribute)
    if mode in ("z", "auto") and t == "heatmap":
        z = np.asarray(getattr(tr, "z", np.array([])), dtype=float)
        if z.size:
            tr.z = robust_normalize(z.reshape(-1)).reshape(z.shape)


def _scale(obj, attribute: str) -> None:
    """``obj``'s ``attribute`` scaled (:func:`robust_normalize`) where it
    holds a finite number."""
    arr = _trace_numeric(getattr(obj, attribute, None))
    if arr is not None:
        setattr(obj, attribute, robust_normalize(arr))


def _mark_normalized_axes(layout, prefix: str) -> None:
    """``[normalized]`` after the titles of the axes ``prefix`` to
    ``prefix6`` (``yaxis`` ... ``yaxis6``)."""
    for axis_name in [prefix] + [f"{prefix}{i}" for i in range(2, 7)]:
        axis = getattr(layout, axis_name, None)
        if axis is not None and getattr(axis, "title", None) is not None and getattr(axis.title, "text", None):
            axis.title.text = f"{axis.title.text} [normalized]"


def _auto_figure_details(fig: Optional[go.Figure]) -> str:
    if fig is None:
        return ""

    layout = fig.layout.to_plotly_json()
    title_text = ""
    title_obj = layout.get("title", {})
    if isinstance(title_obj, dict):
        title_text = str(title_obj.get("text", "") or "")

    x_titles = []
    y_titles = []
    for key, val in layout.items():
        if key.startswith("xaxis") and isinstance(val, dict):
            t = val.get("title", {})
            if isinstance(t, dict) and t.get("text"):
                x_titles.append(str(t.get("text")))
        if key.startswith("yaxis") and isinstance(val, dict):
            t = val.get("title", {})
            if isinstance(t, dict) and t.get("text"):
                y_titles.append(str(t.get("text")))
    x_titles = sorted(set(x_titles))
    y_titles = sorted(set(y_titles))

    trace_types = [getattr(tr, "type", "") for tr in fig.data]
    has_heatmap = any(t == "heatmap" for t in trace_types)
    has_violin = any(t == "violin" for t in trace_types)
    has_hist = any(t == "histogram" for t in trace_types)
    has_table = any(t == "table" for t in trace_types)
    scatter_modes = [str(getattr(tr, "mode", "")) for tr in fig.data if getattr(tr, "type", "") in ("scatter", "scattergl")]
    has_lines = any("lines" in m for m in scatter_modes)
    has_markers = any("markers" in m for m in scatter_modes)

    color_title = None
    for tr in fig.data:
        marker = getattr(tr, "marker", None)
        if marker is not None and getattr(marker, "colorbar", None) is not None:
            cb = marker.colorbar
            if getattr(cb, "title", None) is not None and getattr(cb.title, "text", None):
                color_title = str(cb.title.text)
                break
        if getattr(tr, "colorbar", None) is not None:
            cb = tr.colorbar
            if getattr(cb, "title", None) is not None and getattr(cb.title, "text", None):
                color_title = str(cb.title.text)
                break

    all_axis_text = " | ".join(x_titles + y_titles + ([color_title] if color_title else []))
    context_blob = f"{title_text} | {all_axis_text}".lower()
    looks_global = any(tok in context_blob for tok in ("global", "across subjects", "all recordings", "pooled", "all channels"))
    looks_subject = any(tok in context_blob for tok in ("subject", "recording", "fingerprint", "drill-down", "within-subject"))

    details = []
    if x_titles:
        details.append(f"X-axis encodes {', '.join(x_titles)}.")
    if y_titles:
        details.append(f"Y-axis encodes {', '.join(y_titles)}.")
    if color_title:
        details.append(f"The color scale encodes {color_title}.")

    if has_violin:
        details.append(
            "In violin views, each violin is a full empirical distribution; violin width reflects density, and jittered points represent recording-level values with subject identity in hover text."
        )
    if has_hist:
        details.append(
            "In histogram views, bars show probability density and the smooth overlaid curve is a kernel density estimate of the same observations."
        )
    if has_heatmap:
        details.append(
            "In heatmaps, each cell is one channel-by-epoch value. Vertical stripe patterns indicate simultaneous across-channel shifts by epoch, while isolated horizontal structure indicates channel-specific burden."
        )
    if has_lines:
        details.append(
            "In line/band profiles, the central line is the median trend and shaded envelopes indicate spread (IQR and 5-95% where present), so widening bands reflect increased cross-channel variability."
        )
    if has_markers and not has_violin and not has_hist and not has_table:
        details.append(
            "In scatter views, each point is one recording-level summary. Outlying points indicate recordings with atypical metric combinations relative to the cohort cloud."
        )
    if has_table:
        details.append(
            "In tables, each row corresponds to one subject/recording entity and each column is a robust metric summary in native units."
        )

    if "std" in context_blob:
        details.append(
            "STD summarizes channel variability amplitude per epoch; stable cohorts usually show gradual epoch trends, while heavy upper tails indicate a subset of channels with larger variability."
        )
    if "ptp" in context_blob:
        details.append(
            "PtP summarizes excursion amplitude. A heavy upper tail indicates channels with larger peak-to-peak bursts than the cohort median."
        )
    if "psd" in context_blob or "frequency" in context_blob or "mains" in context_blob:
        details.append(
            "PSD-based plots use frequency in Hz on the x-axis. Peaks of the amplitude spectral density around the mains frequency and its harmonics indicate narrow-band dominance in spectral content."
        )
    if "ecg" in context_blob or "eog" in context_blob or "|r|" in context_blob or "corr" in context_blob:
        details.append(
            "Correlation magnitude plots are unitless (|r|). Higher values indicate stronger temporal similarity between channel signals and physiological reference traces."
        )
    if "muscle" in context_blob or "z-score" in context_blob:
        details.append(
            "Muscle score is unitless (z-score). Elevated upper-tail epochs indicate brief high-frequency burden, while persistently elevated profiles indicate sustained high-frequency activity."
        )

    if looks_global:
        details.append(
            "This is a global pooled view: it summarizes the cohort footprint and should not be interpreted as subject identification."
        )
    if looks_subject:
        details.append(
            "This is a subject-aware view: it supports locating outlying subjects/recordings, but it does not by itself determine downstream handling."
        )

    if not details:
        details.append(
            "Interpret values using axis titles and hover text: these define units, entities, and the aggregation level of each visual element."
        )
    return " ".join(details)


def _figure_block(
    fig: Optional[go.Figure],
    interpretation: str,
    *,
    normalized_variant: bool = False,
    norm_mode: str = "y",
    explanation: Optional[str] = None,
) -> str:
    """Build one HTML figure block with interpretation text.

    When ``normalized_variant`` is enabled, we emit paired raw/normalized views
    controlled by a lightweight client-side toggle. Each block gets a unique id
    so toggles remain independent even in deeply nested tab layouts.
    ``explanation``: the id of the figure's explanation, shown under it as its
    "How to read this" line (:func:`meg_qc.plotting.figure_help.help_html`;
    none without one).
    """
    auto_details = _auto_figure_details(fig)
    detailed_note = f"{interpretation} {auto_details}".strip()
    help_line = figure_help.help_html(explanation) if fig is not None else ""
    if (not normalized_variant) or fig is None:
        return (
            f'<div class="fig">{figure_to_div(fig)}</div>{help_line}'
            f'<p class="fig-note"><strong>How to interpret:</strong> {detailed_note}</p>'
        )

    switch_id = toggle_id()
    raw_div = figure_to_div(fig)
    norm_div = figure_to_div(fig, transform=lambda copy: _normalize_in_place(copy, norm_mode))
    return (
        f"<div class='fig-switch' data-fig-toggle='{switch_id}'>"
        f"<button class='fig-switch-btn active' data-target='{switch_id}-raw'>Raw</button>"
        f"<button class='fig-switch-btn' data-target='{switch_id}-norm'>Normalized</button>"
        f"</div>"
        f"<div id='{switch_id}-raw' class='fig-view active'>{raw_div}</div>"
        f"<div id='{switch_id}-norm' class='fig-view'>{norm_div}</div>{help_line}"
        f"<p class='fig-note'><strong>How to interpret:</strong> {detailed_note} "
        "The normalized view applies a robust scaling (median/IQR) to improve comparability of shape across tasks without changing rank structure.</p>"
    )


def _condition_figure_blocks(
    figures_by_condition: Dict[str, Optional[go.Figure]],
    interpretation: str,
    *,
    interpretation_by_condition: Optional[Dict[str, str]] = None,
    normalized_variant: bool = False,
    norm_mode: str = "y",
    empty_text: str = "No distribution is available for this section.",
) -> str:
    """Each condition's figure (by name) with its heading and note
    (``interpretation``, then the condition's own); ``empty_text`` when no
    condition has a figure."""
    chunks = []
    for condition in sorted(figures_by_condition):
        fig = figures_by_condition[condition]
        if fig is None:
            continue
        chunks.append(f"<h4>{condition}</h4>")
        note = interpretation
        if interpretation_by_condition is not None and condition in interpretation_by_condition:
            note = f"{interpretation} {interpretation_by_condition[condition]}"
        chunks.append(
            _figure_block(
                fig,
                note,
                normalized_variant=normalized_variant,
                norm_mode=norm_mode,
            )
        )
    return "".join(chunks) if chunks else f"<p>{empty_text}</p>"


def _topomap_blocks(
    payloads_by_condition: Dict[str, TopomapPayload],
    title_prefix: str,
    color_title: str,
    interpretation: str,
    *,
    normalized_variant: bool = False,
) -> str:
    chunks: List[str] = []
    for idx, (cond, payload) in enumerate(sorted(payloads_by_condition.items())):
        cond_interpretation = interpretation + _coverage_sentence(payload)
        fig_2d = plot_topomap_if_available(
            payload,
            title=f"{title_prefix} ({cond})",
            color_title=color_title,
        )
        fig_3d = plot_topomap_3d_if_available(
            payload,
            title=f"{title_prefix} (3D) ({cond})",
            color_title=color_title,
        )
        tabs: List[Tuple[str, str]] = []
        if fig_2d is not None:
            tabs.append(
                (
                    "2D",
                    _figure_block(
                        fig_2d,
                        cond_interpretation,
                        normalized_variant=normalized_variant,
                        norm_mode="color",
                    ),
                )
            )
        if fig_3d is not None:
            tabs.append(
                (
                    "3D",
                    _figure_block(
                        fig_3d,
                        cond_interpretation,
                        normalized_variant=normalized_variant,
                        norm_mode="color",
                    ),
                )
            )
        if not tabs:
            continue
        chunks.append(f"<h4>{cond}</h4>")
        chunks.append(subtabs_html(f"topomap-view-{idx}-{re.sub(r'[^a-z0-9]+','-',cond.lower())}", tabs, level=4))

    if not chunks:
        return "<p>Topographic maps not shown: channel positions not available in stored outputs.</p>"
    return "".join(chunks)


def _load_settings_snapshot(inventory: Inventory) -> dict:
    """Structured, QA-safe snapshot of the settings used for this analysis.

    Delegates to the shared renderer in ``universal_plots`` so the QA dataset (and
    multi-dataset) reports show the same elegant card view as the subject report.
    It parses *whatever* sections exist in the settings copy the calculation
    saved last (the newest by the stamp in its name, decision D10; the
    package's default settings when there is none) while hiding QC-threshold
    keys from the QA view.
    """
    from meg_qc.plotting.universal_plots import (
        default_settings_path,
        parse_ini_settings_to_sections,
        QA_DISALLOWED_TOKENS,
    )
    snapshot = latest_settings_snapshot(inventory)
    settings_path = snapshot.path if snapshot is not None else default_settings_path()
    return parse_ini_settings_to_sections(settings_path, disallowed_tokens=QA_DISALLOWED_TOKENS)


def _summary_table_html(acc: ChTypeAccumulator) -> str:
    rows = []
    for module in MODULES:
        rows.append(
            "<tr>"
            f"<td>{module}</td>"
            f"<td>{acc.module_present.get(module, 0)}</td>"
            f"<td>{acc.module_missing.get(module, 0)}</td>"
            "</tr>"
        )
    module_table = (
        "<table>"
        "<thead><tr><th>Module</th><th>Available n</th><th>Missing n</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )

    condition_rows = []
    for cond, n_runs in sorted(acc.runs_by_condition.items(), key=lambda x: x[0]):
        condition_rows.append(f"<tr><td>{cond}</td><td>{n_runs}</td></tr>")
    condition_table = (
        "<table>"
        "<thead><tr><th>Task</th><th>Recordings</th></tr></thead>"
        f"<tbody>{''.join(condition_rows)}</tbody>"
        "</table>"
    )

    return (
        "<div class='summary-grid'>"
        "<div class='tile'>"
        f"<h3>Dataset summary</h3>"
        f"<p><strong>N subjects:</strong> {len(acc.subjects)}</p>"
        f"<p><strong>N recordings:</strong> {acc.run_count}</p>"
        "</div>"
        "<div class='tile'>"
        "<h3>Recordings per task</h3>"
        f"{condition_table}"
        "</div>"
        "<div class='tile'>"
        "<h3>Missingness per module</h3>"
        f"{module_table}"
        "</div>"
        "</div>"
    )


def _machine_readable_rows(tab_accumulators: Dict[str, "ChTypeAccumulator"]) -> List[str]:
    """Union of machine-readable derivative paths consumed across all tabs:
    each relative to the analysis folder and POSIX (``Found.relpath``), never
    a native absolute path (CROSS_PLATFORM_RULES 1.1, 1.6)."""
    sources: set = set()
    for acc in tab_accumulators.values():
        sources |= set(getattr(acc, "sources", set()) or set())
    return list(dict.fromkeys(f.relpath for f in sorted(sources, key=listed_as)))


def _plot_summary_distribution_recordings(
    df: pd.DataFrame,
    value_col: str,
    *,
    title: str,
    y_label: str,
    color: str = "#2A6FBB",
    enable_style_controls: bool = True,
    show_counts_annotation: bool = True,
) -> Optional[go.Figure]:
    """One-panel pooled distribution where each dot is one recording."""
    if df.empty or value_col not in df.columns:
        return None
    vals = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(vals)
    if not np.any(mask):
        return None
    data = df.loc[mask].copy()
    vals = vals[mask]
    if vals.size == 0:
        return None

    x_center = np.zeros(vals.size, dtype=float)
    rng = np.random.default_rng(17)
    x_jitter = x_center + rng.uniform(-0.10, 0.10, size=vals.size)
    if "hover_entities" in data.columns:
        hover = data["hover_entities"].astype(str).to_numpy()
    else:
        hover = (
            "sub=" + data.get("subject", "n/a").astype(str)
            + "<br>task=" + data.get("task", "n/a").astype(str)
            + "<br>run=" + data.get("run", "n/a").astype(str)
            + "<br>channel_type=" + data.get("channel_type", "n/a").astype(str)
        ).to_numpy()
    subject_codes = pd.Categorical(data.get("subject", pd.Series(["n/a"] * len(data))).astype(str)).codes.astype(float)
    _sc_min = float(subject_codes.min()) if subject_codes.size > 0 else 0.0
    _sc_max = float(subject_codes.max()) if subject_codes.size > 0 else 1.0
    if _sc_min == _sc_max:
        _sc_max = _sc_min + 1.0  # prevent degenerate colorscale (cmin==cmax → NaN in WebGL)
    fig = go.Figure()
    add_pooled_violin_and_box(fig, x_center, vals, color, f"all recordings (n={vals.size})")
    # For ECG/EOG panels the value depends on which reference signal was used
    # (a recorded channel, an MNE reconstruction, or a plugin's synthetic
    # component such as MEGnet's). Those are not directly comparable, so mark
    # them with distinct symbols: a reader can then see at a glance whether the
    # synthetic points sit in a different part of the distribution. Color still encodes
    # subject, as before, so nothing is lost.
    _prov_col = None
    if value_col.startswith("ecg_"):
        _prov_col = "ecg_signal_source"
    elif value_col.startswith("eog_"):
        _prov_col = "eog_signal_source"

    marker = {
        "size": 8.0,
        "color": subject_codes,
        "colorscale": "Turbo",
        "cmin": _sc_min,
        "cmax": _sc_max,
        "opacity": 0.76,
        "line": {"width": 0.35, "color": "rgba(20,20,20,0.5)"},
        "showscale": False,
    }
    prov_labels = None
    if _prov_col is not None and _prov_col in data.columns:
        prov_labels = data[_prov_col].astype(str).to_numpy()
        sym_by_source = symbols_for(prov_labels)
        symbols = [sym_by_source.get(source_key(s), "x-thin") for s in prov_labels]
        if len(set(symbols)) > 1 or symbols[:1] != ["circle"]:
            marker["symbol"] = symbols

    if prov_labels is not None:
        customdata = np.stack([hover, prov_labels], axis=-1)
        hovertemplate = ("%{customdata[0]}<br>value=%{y:.3g}"
                         "<br>reference: %{customdata[1]}<extra></extra>")
    else:
        customdata = np.stack([hover], axis=-1)
        hovertemplate = "%{customdata[0]}<br>value=%{y:.3g}<extra></extra>"

    fig.add_trace(
        go.Scattergl(
            x=x_jitter,
            y=vals,
            mode="markers",
            marker=marker,
            customdata=customdata,
            hovertemplate=hovertemplate,
            name="recordings",
            showlegend=False,
        )
    )
    if prov_labels is not None:
        sym = symbols_for(prov_labels)
        if len(sym) > 1:
            for s, symbol in sym.items():
                fig.add_trace(go.Scatter(
                    x=[None], y=[None], mode="markers",
                    marker={"size": 9, "symbol": symbol, "color": "#555"},
                    name=describe_source(s, short=True), showlegend=True))
            fig.update_layout(legend={"orientation": "h", "yanchor": "bottom",
                                      "y": 1.02, "x": 0, "font": {"size": 10}})
    pooled_strip_layout(fig, title=title, y_label=y_label, unit="recordings", n=vals.size,
                        counts_annotation=show_counts_annotation)
    if enable_style_controls:
        _attach_distribution_style_controls(fig, default_line_width=2.2, default_marker_size=8.0)
    return fig


def _pooled_topomap_payload(
    payloads_by_condition: Dict[str, TopomapPayload],
    counts_by_condition: Optional[Dict[str, np.ndarray]] = None,
) -> Optional[TopomapPayload]:
    """Pool condition-level topomap values into one weighted channel map."""
    if not payloads_by_condition:
        return None

    weighted_sum: Dict[str, float] = {}
    weight_sum: Dict[str, float] = {}
    coords: Dict[str, Tuple[float, float, float]] = {}
    order: List[str] = []
    has_any_z = False

    for cond, payload in payloads_by_condition.items():
        if payload is None:
            continue
        names = list(payload.layout.names)
        vals = np.asarray(payload.values, dtype=float).reshape(-1)
        x = np.asarray(payload.layout.x, dtype=float).reshape(-1)
        y = np.asarray(payload.layout.y, dtype=float).reshape(-1)
        z = np.asarray(payload.layout.z, dtype=float).reshape(-1) if payload.layout.z is not None else None
        cnt = None
        if counts_by_condition is not None and cond in counts_by_condition:
            cnt = np.asarray(counts_by_condition[cond], dtype=float).reshape(-1)

        n = min(len(names), vals.size, x.size, y.size, (z.size if z is not None else len(names)))
        if cnt is not None:
            n = min(n, cnt.size)
        if n <= 0:
            continue

        for idx in range(n):
            name = str(names[idx])
            val = float(vals[idx])
            if not np.isfinite(val):
                continue
            w = float(cnt[idx]) if (cnt is not None and np.isfinite(cnt[idx]) and float(cnt[idx]) > 0) else 1.0
            weighted_sum[name] = weighted_sum.get(name, 0.0) + val * w
            weight_sum[name] = weight_sum.get(name, 0.0) + w
            if name not in coords:
                zi = float(z[idx]) if (z is not None and np.isfinite(z[idx])) else np.nan
                if np.isfinite(zi):
                    has_any_z = True
                coords[name] = (float(x[idx]), float(y[idx]), zi)
                order.append(name)

    keep = [name for name in order if name in weight_sum and weight_sum[name] > 0]
    if not keep:
        return None

    vals_out = np.asarray([weighted_sum[name] / weight_sum[name] for name in keep], dtype=float)
    x_out = np.asarray([coords[name][0] for name in keep], dtype=float)
    y_out = np.asarray([coords[name][1] for name in keep], dtype=float)
    z_out = np.asarray([coords[name][2] for name in keep], dtype=float) if has_any_z else None
    if z_out is not None and not np.any(np.isfinite(z_out)):
        z_out = None

    return TopomapPayload(
        layout=SensorLayout(x=x_out, y=y_out, names=list(keep), z=z_out),
        values=vals_out,
        recordings=(np.asarray([weight_sum[name] for name in keep], dtype=float)
                    if counts_by_condition is not None else None),
    )


def reference_provenance_summary(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """Count recordings by ECG/EOG signal provenance.

    Returns ``{"ECG": {source: n_recordings}, "EOG": {...}}`` counting each
    recording once (a recording contributes one row per channel type, so rows
    are de-duplicated on run_key first).
    """
    out: Dict[str, Dict[str, int]] = {"ECG": {}, "EOG": {}}
    if df is None or df.empty:
        return out
    base = df.drop_duplicates(subset=["run_key"]) if "run_key" in df.columns else df
    for label, col in (("ECG", "ecg_signal_source"), ("EOG", "eog_signal_source")):
        if col not in base.columns:
            continue
        counts = base[col].astype(str).replace({"": "n/a", "None": "n/a"}).value_counts()
        out[label] = {str(k): int(v) for k, v in counts.items() if str(k) != "n/a"}
    return out


def _reference_provenance_html(df: pd.DataFrame, *, scope_label: str = "") -> str:
    """Render the ECG/EOG provenance breakdown as a small table."""
    summary = reference_provenance_summary(df)
    if not summary["ECG"] and not summary["EOG"]:
        return ""
    rows = []
    for label in ("ECG", "EOG"):
        counts = summary.get(label) or {}
        if not counts:
            continue
        total = sum(counts.values())
        parts = []
        for src, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            pct = 100.0 * n / total if total else 0.0
            parts.append(f"{describe_source(src)}: <strong>{n}</strong> ({pct:.0f}%)")
        rows.append(f"<tr><td>{label}</td><td>{' &nbsp;·&nbsp; '.join(parts)}</td>"
                    f"<td>{total}</td></tr>")
    if not rows:
        return ""

    # One line per reference plugin (e.g. MEGnet): how many recordings ended up
    # using its signal. Without it, a run where the plugin failed on every
    # recording looks identical in the report to one where it was never on.
    base = df.drop_duplicates(subset=["run_key"]) if "run_key" in df.columns else df
    avail = contribution_html(base, ("ecg_signal_source", "eog_signal_source"))
    agreement = plugin_agreement_summary(df)
    agreement_html = ""
    if agreement:
        tolerance = {"ECG": "80 ms", "EOG": "250 ms"}
        body = "".join(
            f"<tr><td>{html.escape(describe_source(src))}</td><td>{kind}</td><td>{n}</td>"
            f"<td>{100 * prec:.0f} %</td><td>{100 * rec:.0f} %</td><td>{100 * low:.0f} %</td>"
            f"<td>{tolerance.get(kind, '')}</td></tr>"
            for src, kind, n, prec, rec, low in agreement)
        agreement_html = (
            "<h3>Agreement with the recorded references</h3>"
            "<table class='meta-table'><thead><tr><th>Plugin</th><th>Metric</th>"
            "<th>Recordings compared</th><th>Its events matching the recorded ones (median)</th>"
            "<th>Recorded events it found (median)</th><th>Lowest</th><th>Within</th></tr></thead>"
            "<tbody>" + body + "</tbody></table>"
            "<p class='summary-shared-note'>Where a recording has both a recorded (or "
            "reconstructed) reference and a plugin's, their events are matched: a plugin "
            "that finds most of the recorded heartbeats or blinks, and little else, can be "
            "trusted on the recordings that have no channel.</p>")

    return (
        "<section><h2>ECG/EOG signal provenance" + (f" - {scope_label}" if scope_label else "") + "</h2>"
        + avail +
        "<table class='meta-table'><thead><tr><th>Metric</th>"
        "<th>Where the reference signal came from</th><th>Recordings</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
        "<p class='summary-shared-note'><strong>How to read this:</strong> ECG and EOG quality "
        "metrics are computed against a reference signal. That signal is ideally a recorded "
        "channel; when none exists MEEGqc reconstructs one from the MEG sensors, and a plugin "
        "such as MEGnet can supply a synthetic component instead. Values derived from reconstructed or synthetic "
        "references are not directly comparable with values from a recorded channel, so a dataset "
        "dominated by one provenance should be interpreted accordingly.</p>"
        + agreement_html + "</section>"
    )


def _run_rows_dataframe(rows: List[RunMetricRow]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    for row in rows:  # plugin display names read from the recordings' tables
        remember_label(source_key(row.ecg_signal_source), row.ecg_signal_source_label)
        remember_label(source_key(row.eog_signal_source), row.eog_signal_source_label)
        for source, label in parse_plugin_references(row.plugin_references).items():
            remember_label(source, label)
    df = pd.DataFrame([row.__dict__ for row in rows])
    numeric_cols = [
        "std_mean", "std_median", "std_upper_tail", "std_median_norm", "std_upper_tail_norm",
        "ptp_mean", "ptp_median", "ptp_upper_tail", "ptp_median_norm", "ptp_upper_tail_norm",
        "mains_ratio", "mains_harmonics_ratio", "ecg_mean_abs_corr", "ecg_p95_abs_corr",
        "eog_mean_abs_corr", "eog_p95_abs_corr", "muscle_mean", "muscle_median", "muscle_p95",
        "head_max_displacement", "head_fd_mean", "head_fd_percent", "head_max_rotation",
        "head_origin_x", "head_origin_y", "head_origin_z",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["subject", "session", "task", "run", "condition", "acquisition", "recording", "processing", "channel_type"]:
        if col in df.columns:
            df[col] = df[col].fillna("n/a").astype(str)

    def _cond_display(row: pd.Series) -> str:
        parts = []
        if row["task"] != "n/a":
            parts.append(row["task"])
        return ", ".join(parts) if parts else "all recordings"

    df["condition_label"] = df.apply(_cond_display, axis=1)
    df["hover_entities"] = (
        "sub=" + df["subject"]
        + "<br>ses=" + df["session"]
        + "<br>task=" + df["task"]
        + "<br>run=" + df["run"]
        + "<br>acq=" + df["acquisition"]
        + "<br>recording=" + df["recording"]
        + "<br>proc=" + df["processing"]
        + "<br>channel_type=" + df["channel_type"]
        + "<br>run_key=" + df["run_key"].astype(str)
    )
    return df


def _subject_color_map(subjects: List[str]) -> Dict[str, str]:
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
        "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#003f5c", "#58508d",
        "#bc5090", "#ff6361", "#ffa600", "#2f4b7c", "#665191", "#a05195",
        "#d45087", "#f95d6a", "#ff7c43", "#ffa600",
    ]
    out = {}
    for idx, subject in enumerate(sorted(subjects)):
        out[subject] = palette[idx % len(palette)]
    return out


def _condition_symbol_map(conditions: List[str]) -> Dict[str, str]:
    symbols = ["circle", "diamond", "square", "cross", "triangle-up", "triangle-down", "x", "star"]
    out = {}
    for idx, cond in enumerate(sorted(conditions)):
        out[cond] = symbols[idx % len(symbols)]
    return out


def plot_subject_condition_violin(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    y_label: str,
) -> Optional[go.Figure]:
    if df.empty or value_col not in df.columns:
        return None
    data = df.loc[np.isfinite(df[value_col])].copy()
    if data.empty:
        return None

    fig = go.Figure()
    for label in sorted(data["condition_label"].unique()):
        vals = data.loc[data["condition_label"] == label, value_col].to_numpy(dtype=float)
        trace = _task_violin(label, vals, line={"width": 1.0}, opacity=0.45)
        if trace is not None:
            fig.add_trace(trace)

    subject_codes = pd.Categorical(data["subject"]).codes.astype(float)
    keep_points = _downsample_indices(len(data), min(MAX_POINTS_SCATTER, len(data)))
    scatter_data = data.iloc[keep_points]
    scatter_codes = subject_codes[keep_points]
    fig.add_trace(
        go.Scattergl(
            x=scatter_data["condition_label"],
            y=scatter_data[value_col],
            mode="markers",
            name="Recording summaries",
            marker={
                "size": 6,
                "color": scatter_codes,
                "colorscale": "Turbo",
                "opacity": 0.72,
                "line": {"width": 0.35, "color": "rgba(24,24,24,0.45)"},
                "showscale": False,
            },
            customdata=np.stack([scatter_data["hover_entities"]], axis=-1),
            hovertemplate="%{customdata[0]}<br>value=%{y:.3g}<extra></extra>",
            showlegend=False,
        )
    )

    if not fig.data:
        return None
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title="Task",
        yaxis_title=y_label,
        template="plotly_white",
        violinmode="group",
        margin={"l": 55, "r": 20, "t": 65, "b": 50},
    )
    return fig


def plot_run_fingerprint_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str,
) -> Optional[go.Figure]:
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return None
    data = df.loc[np.isfinite(df[x_col]) & np.isfinite(df[y_col])].copy()
    if data.empty:
        return None

    symbol_map = _condition_symbol_map(sorted(data["condition_label"].unique()))
    subject_map = _subject_color_map(sorted(data["subject"].astype(str).unique().tolist()))
    keep_points = _downsample_indices(len(data), min(MAX_POINTS_SCATTER, len(data)))
    data = data.iloc[keep_points].copy()

    fig = go.Figure()
    for cond in sorted(symbol_map):
        dcond = data.loc[data["condition_label"] == cond].copy()
        if dcond.empty:
            continue
        # One trace per task label enables native legend filtering (click to hide
        # all points for that task).
        fig.add_trace(
            go.Scattergl(
                x=dcond[x_col],
                y=dcond[y_col],
                mode="markers",
                name=cond,
                legendgroup=f"task-{cond}",
                marker={
                    "size": 8,
                    "symbol": symbol_map[cond],
                    "color": [subject_map.get(str(s), "#4F6F84") for s in dcond["subject"].astype(str)],
                    "line": {"width": 0.6, "color": "#2b2d42"},
                    "opacity": 0.86,
                    "showscale": False,
                },
                customdata=np.stack([dcond["hover_entities"]], axis=-1),
                hovertemplate="%{customdata[0]}<br>task="
                + cond
                + "<br>x=%{x:.3g}<br>y=%{y:.3g}<extra></extra>",
                showlegend=True,
            )
        )

    if not fig.data:
        return None
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_white",
        margin={"l": 55, "r": 30, "t": 50, "b": 50},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0, "font": {"size": 11}},
    )
    return fig


def plot_subject_ranking_table(df: pd.DataFrame, title: str) -> Optional[go.Figure]:
    if df.empty:
        return None

    def _p95(series: pd.Series) -> float:
        vals = finite_values(series.to_numpy(dtype=float))
        return float(np.nanquantile(vals, 0.95)) if vals.size else np.nan

    grouped = df.groupby("subject", dropna=False).agg(
        n_recordings=("run_key", "nunique"),
        std_p95=("std_upper_tail", _p95),
        ptp_p95=("ptp_upper_tail", _p95),
        mains_mean=("mains_ratio", "mean"),
        muscle_p95=("muscle_p95", _p95),
        eog_mean=("eog_mean_abs_corr", "mean"),
        ecg_mean=("ecg_mean_abs_corr", "mean"),
    ).reset_index()

    if grouped.empty:
        return None

    grouped = grouped.sort_values(
        by=["std_p95", "ptp_p95", "mains_mean", "muscle_p95", "eog_mean", "ecg_mean"],
        ascending=[False, False, False, False, False, False],
    ).reset_index(drop=True)
    grouped.insert(0, "rank", np.arange(1, len(grouped) + 1))

    display_cols = ["rank", "subject", "n_recordings", "std_p95", "ptp_p95", "mains_mean", "muscle_p95", "eog_mean", "ecg_mean"]
    header = ["Rank", "Subject", "N recordings", "STD p95", "PtP p95", "Mains mean", "Muscle p95", "EOG |r| mean", "ECG |r| mean"]
    cells = []
    for col in display_cols:
        if col in ("rank", "subject", "n_recordings"):
            cells.append(grouped[col].tolist())
        else:
            cells.append([f"{v:.3g}" if np.isfinite(v) else "n/a" for v in grouped[col].to_numpy(dtype=float)])

    fig = go.Figure(
        data=[
            go.Table(
                header={"values": header, "fill_color": "#eef5fd", "align": "left"},
                cells={"values": cells, "fill_color": "#ffffff", "align": "left"},
            )
        ]
    )
    fig.update_layout(
        title={"text": title, "x": 0.5},
        margin={"l": 20, "r": 20, "t": 70, "b": 20},
    )
    return fig


def plot_subject_metric_heatmap(df: pd.DataFrame, title: str) -> Optional[go.Figure]:
    if df.empty:
        return None
    metrics = {
        "STD p95": "std_upper_tail",
        "PtP p95": "ptp_upper_tail",
        "Mains mean": "mains_ratio",
        "Muscle p95": "muscle_p95",
        "EOG |r| mean": "eog_mean_abs_corr",
        "ECG |r| mean": "ecg_mean_abs_corr",
    }
    agg = df.groupby("subject", dropna=False).agg({col: "median" for col in metrics.values()})
    if agg.empty:
        return None

    raw = np.full((agg.shape[0], len(metrics)), np.nan, dtype=float)
    z = np.full((agg.shape[0], len(metrics)), np.nan, dtype=float)
    for idx, col in enumerate(metrics.values()):
        raw[:, idx] = agg[col].to_numpy(dtype=float)
        # Normalize per metric column for comparability across heterogeneous units.
        z[:, idx] = robust_normalize(raw[:, idx])

    bounds = _robust_bounds(z)
    zmin = bounds[0] if bounds is not None else None
    zmax = bounds[1] if bounds is not None else None

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(metrics.keys()),
            y=agg.index.tolist(),
            colorscale="Viridis",
            zmin=zmin,
            zmax=zmax,
            colorbar={"title": "Normalized value (robust z)"},
            # Keep raw values in hover so users retain physical interpretability.
            customdata=np.stack([raw], axis=-1),
            hovertemplate="subject=%{y}<br>metric=%{x}<br>raw=%{customdata[0]:.3g}<br>normalized=%{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title="Metric",
        yaxis_title="Subject",
        template="plotly_white",
        margin={"l": 70, "r": 20, "t": 65, "b": 50},
    )
    fig.update_xaxes(tickangle=-22)
    return fig


def plot_subject_condition_effect(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    y_label: str,
) -> Optional[go.Figure]:
    if df.empty or metric_col not in df.columns:
        return None
    data = df.loc[np.isfinite(df[metric_col])].copy()
    if data.empty:
        return None
    pivot = data.pivot_table(
        index="subject",
        columns="condition_label",
        values=metric_col,
        aggfunc="median",
    )
    if pivot.shape[1] < 2:
        return None
    conditions = list(pivot.columns)
    color_map = _subject_color_map(list(pivot.index))

    fig = go.Figure()
    for subject in pivot.index:
        vals = pivot.loc[subject].to_numpy(dtype=float)
        if np.sum(np.isfinite(vals)) < 2:
            continue
        fig.add_trace(
            go.Scatter(
                x=conditions,
                y=vals,
                mode="lines+markers",
                name=f"sub-{subject}",
                line={"width": 1.2, "color": color_map[subject]},
                marker={"size": 6},
                showlegend=False,
                hovertemplate=f"sub={subject}<br>task=%{{x}}<br>value=%{{y:.3g}}<extra></extra>",
            )
        )

    if not fig.data:
        return None
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title="Task",
        yaxis_title=y_label,
        template="plotly_white",
        margin={"l": 55, "r": 20, "t": 65, "b": 50},
    )
    return fig


def _values_with_task_agnostic(values_by_condition: Dict[str, List[float]]) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {"all tasks": []}
    for cond, vals in sorted(values_by_condition.items()):
        finite = finite_values(vals).tolist()
        out[cond] = finite
        out["all tasks"].extend(finite)
    if not out["all tasks"]:
        del out["all tasks"]
    return out


def _run_values_by_condition(df: pd.DataFrame, value_col: str) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = defaultdict(list)
    if df.empty or value_col not in df.columns:
        return {}
    values = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=float)
    labels = df["condition_label"].astype(str).tolist() if "condition_label" in df.columns else ["all recordings"] * len(df)
    for label, val in zip(labels, values):
        if np.isfinite(val):
            out[label].append(float(val))
    return dict(out)


def _epoch_values_from_profiles(
    profiles_by_condition: Dict[str, List[Dict[str, np.ndarray]]],
    field: str = "q50",
) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = defaultdict(list)
    for cond, profiles in profiles_by_condition.items():
        for prof in profiles:
            if field not in prof:
                continue
            out[cond].extend(finite_values(prof[field]).tolist())
    return dict(out)


def _kde_curve(values: np.ndarray, n_points: int = 220) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    vals = finite_values(values)
    if vals.size < 2:
        return None
    vmin = float(np.nanmin(vals))
    vmax = float(np.nanmax(vals))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        return None
    std = float(np.nanstd(vals))
    iqr = float(np.nanquantile(vals, 0.75) - np.nanquantile(vals, 0.25))
    scale = std if std > 0 else iqr / 1.34
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        return None
    bw = 1.06 * scale * (vals.size ** (-1.0 / 5.0))
    bw = max(bw, np.finfo(float).eps)
    x = np.linspace(vmin, vmax, num=n_points)
    u = (x[:, None] - vals[None, :]) / bw
    y = np.exp(-0.5 * (u ** 2)).sum(axis=1) / (vals.size * bw * np.sqrt(2.0 * np.pi))
    return x, y


# ---------------------------------------------------------------------------
# Legend layout helper — guarantees title is never covered
# ---------------------------------------------------------------------------

# Entries ≤ this: legend to the right of the plot (vertical, outside).
# Entries >  this: legend below the plot with extra bottom margin.
# In both cases the top margin is fixed so the title has its own space.


def plot_histogram_distribution(
    values_by_group: Dict[str, List[float]],
    title: str,
    x_title: str,
) -> Optional[go.Figure]:
    fig = go.Figure()
    density_curves = []
    for idx, label in enumerate(sorted(values_by_group)):
        vals = finite_values(values_by_group[label])
        if vals.size == 0:
            continue
        keep = _downsample_indices(vals.size, MAX_POINTS_VIOLIN)
        vals = vals[keep]
        color = _GROUP_PALETTE[idx % len(_GROUP_PALETTE)]
        density_curves.append((label, vals, color))
        fig.add_trace(
            go.Histogram(
                x=vals,
                name=f"{label} (n={vals.size})",
                histnorm="probability density",
                opacity=1.0,
                marker={
                    "color": hex_to_rgba(color, 0.34),
                    "line": {"width": 1.2, "color": color},
                },
                nbinsx=55,
            )
        )
    for label, vals, color in density_curves:
        kde = _kde_curve(vals)
        if kde is None:
            continue
        x, y = kde
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"{label} density",
                line={"width": 2.6, "color": color},
            )
        )
    if not fig.data:
        return None
    n_legend_entries = len([t for t in fig.data if getattr(t, "showlegend", False)])
    layout_kw = adaptive_legend_layout(max(n_legend_entries, len(sorted(values_by_group))))
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title=x_title,
        yaxis_title="Density",
        barmode="overlay",
        template="plotly_white",
        **layout_kw,
    )
    _attach_distribution_style_controls(fig, default_line_width=2.6, default_marker_size=8.0)
    return fig


def plot_density_distribution(
    values_by_group: Dict[str, List[float]],
    title: str,
    x_title: str,
) -> Optional[go.Figure]:
    fig = go.Figure()
    for label in sorted(values_by_group):
        vals = finite_values(values_by_group[label])
        if vals.size < 2:
            continue
        keep = _downsample_indices(vals.size, MAX_POINTS_VIOLIN)
        vals = vals[keep]
        kde = _kde_curve(vals)
        if kde is None:
            continue
        x, y = kde
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"{label} (n={vals.size})", line={"width": 2.6}))
    if not fig.data:
        return None
    layout_kw = adaptive_legend_layout(len(sorted(values_by_group)))
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title=x_title,
        yaxis_title="Density",
        template="plotly_white",
        **layout_kw,
    )
    _attach_distribution_style_controls(fig, default_line_width=2.6, default_marker_size=8.0)
    return fig


#: The groups' colors in a dataset QA distribution figure, in order.
_GROUP_PALETTE = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#17becf",
    "#8c564b",
    "#e377c2",
]


def _groups_with_values(values_by_group: Dict[str, List[float]]) -> List[str]:
    """The groups that have a finite value, in their order."""
    return [k for k in values_by_group if finite_values(values_by_group[k]).size > 0]


def _group_values(values_by_group: Dict[str, List[float]], label: str, idx: int) -> Tuple[np.ndarray, str, str]:
    """A group's finite values (at most MAX_POINTS_VIOLIN of them), its color
    and its legend group."""
    vals = finite_values(values_by_group[label])
    keep = _downsample_indices(vals.size, MAX_POINTS_VIOLIN)
    return vals[keep], _GROUP_PALETTE[idx % len(_GROUP_PALETTE)], f"group::{label}"


def plot_violin_with_subject_jitter(
    values_by_group: Dict[str, List[float]],
    points_df: pd.DataFrame,
    point_col: str,
    title: str,
    y_title: str,
    *,
    show_density_ridge: bool = True,
    spanmode: str = "soft",
) -> Optional[go.Figure]:
    def add_violin(fig: go.Figure, vals: np.ndarray, x: float, label: str, color: str, group_id: str) -> None:
        fig.add_trace(
            go.Violin(
                x=np.full(vals.size, x, dtype=float),
                y=vals,
                name=f"{label} (n={vals.size})",
                box_visible=True,
                meanline_visible=False,
                points=False,
                spanmode=spanmode,
                line={"width": 2.0, "color": color},
                opacity=0.45,
                legendgroup=group_id,
                showlegend=True,
            )
        )
        if show_density_ridge:
            _add_density_ridge(fig, vals, x, color, group_id, label, y_title)

    return _groups_with_subject_dots(values_by_group, add_violin, points_df, point_col, title, y_title)


def _add_density_ridge(fig: go.Figure, vals: np.ndarray, x: float, color: str, group_id: str, label: str,
                       y_title: str) -> None:
    """The group's density as a line beside its violin (none when it has no
    density)."""
    kde = _kde_curve(vals)
    if kde is not None:
        kde_x, kde_y = kde
        y_max = float(np.nanmax(kde_y))
        if np.isfinite(y_max) and y_max > 0:
            ridge_x = x + 0.18 + 0.22 * (kde_y / y_max)
            fig.add_trace(
                go.Scatter(
                    x=ridge_x,
                    y=kde_x,
                    mode="lines",
                    line={"width": 2.4, "color": color},
                    opacity=0.9,
                    legendgroup=group_id,
                    showlegend=False,
                    hovertemplate=f"{label}<br>{y_title}=%{{y:.3g}}<br>density=%{{customdata:.3g}}<extra></extra>",
                    customdata=kde_y,
                )
            )


def plot_box_with_subject_jitter(
    values_by_group: Dict[str, List[float]],
    points_df: pd.DataFrame,
    point_col: str,
    title: str,
    y_title: str,
) -> Optional[go.Figure]:
    """Boxplot view with the same subject-level jitter overlay used in violin views."""
    def add_box(fig: go.Figure, vals: np.ndarray, x: float, label: str, color: str, group_id: str) -> None:
        fig.add_trace(
            go.Box(
                x=np.full(vals.size, x, dtype=float),
                y=vals,
                name=f"{label} (n={vals.size})",
                boxpoints=False,
                line={"width": 2.0, "color": color},
                marker={"color": color},
                fillcolor=hex_to_rgba(color, 0.26),
                opacity=0.9,
                legendgroup=group_id,
                showlegend=True,
            )
        )

    return _groups_with_subject_dots(values_by_group, add_box, points_df, point_col, title, y_title)


def _groups_with_subject_dots(values_by_group: Dict[str, List[float]], add_group, points_df: pd.DataFrame,
                              point_col: str, title: str, y_title: str) -> Optional[go.Figure]:
    """A violin or box figure: each group with a finite value drawn by
    ``add_group(fig, values, x, label, color, legend group)``, with one dot
    per subject and group (:func:`_subject_points`), its layout and its
    controls; None when no group has a value."""
    labels = _groups_with_values(values_by_group)
    if not labels:
        return None
    xpos = {label: float(i) for i, label in enumerate(labels)}
    fig = go.Figure()
    for idx, label in enumerate(labels):
        vals, color, group_id = _group_values(values_by_group, label, idx)
        add_group(fig, vals, xpos[label], label, color, group_id)
    points_data = _subject_points(points_df, point_col, labels)
    centered, side, side_x_by_level = _add_subject_dots(fig, points_data, labels, xpos)
    layout_kw = adaptive_legend_layout(len(labels), groupclick="togglegroup")
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title="Task",
        yaxis_title=y_title,
        template="plotly_white",
        **layout_kw,
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=[xpos[l] for l in labels],
        ticktext=labels,
        range=[-0.5, len(labels) - 0.1 + (0.50 if side else 0.0)],
    )
    return attach_subject_dot_controls(fig, centered_trace_indices=centered, side_trace_indices=side,
                                       side_x_by_level=side_x_by_level)


def _subject_points(points_df: pd.DataFrame, point_col: str, labels: List[str]) -> pd.DataFrame:
    """Subject points: one robust value (the median) per subject per
    condition label, and per subject over all tasks; only of ``labels``."""
    if points_df.empty or point_col not in points_df.columns or "subject" not in points_df.columns:
        return pd.DataFrame()
    tmp = points_df.loc[np.isfinite(points_df[point_col])].copy()
    tmp["condition_label"] = tmp.get("condition_label", "all recordings").astype(str)
    tmp["subject"] = tmp["subject"].fillna("n/a").astype(str)
    tmp["task"] = tmp.get("task", "n/a").fillna("n/a").astype(str)

    recs = [_subject_point(str(label), label, subject, group, point_col)
            for (label, subject), group in tmp.groupby(["condition_label", "subject"], dropna=False)]
    recs += [_subject_point("all tasks", "all tasks", subject, group, point_col)
             for subject, group in tmp.groupby("subject", dropna=False)]
    points_data = pd.DataFrame([rec for rec in recs if rec is not None], columns=["label", "value", "subject", "hover"])
    return points_data.loc[points_data["label"].isin(labels)]


def _subject_point(label: str, task: str, subject, group: pd.DataFrame, point_col: str) -> Optional[tuple]:
    """(label, value, subject, hover) of one subject's recordings in
    ``group``: their median (None when none is finite)."""
    vals = pd.to_numeric(group[point_col], errors="coerce").to_numpy(dtype=float)
    vals = finite_values(vals)
    if vals.size == 0:
        return None
    value = float(np.nanmedian(vals))
    tasks = sorted({t for t in group["task"].tolist() if t != "n/a"})
    hover = (
        f"sub={subject}"
        f"<br>task={task}"
        f"<br>n_recordings={len(group)}"
        + (f"<br>tasks={', '.join(tasks)}" if tasks else "")
        + f"<br>value={value:.3g}"
    )
    return (label, value, str(subject), hover)


def _add_subject_dots(fig: go.Figure, points_data: pd.DataFrame, labels: List[str],
                      xpos: Dict[str, float]) -> Tuple[List[int], List[int], Dict[int, List[np.ndarray]]]:
    """Each group's subject dots twice: centered on the group (shown) and
    beside it (hidden), with the side dots' positions at every displacement
    level. Returns the centered traces, the side traces and those positions."""
    centered_trace_indices: List[int] = []
    side_trace_indices: List[int] = []
    side_x_by_level: Dict[int, List[np.ndarray]] = {level: [] for level in range(1, 9)}
    if points_data.empty:
        return centered_trace_indices, side_trace_indices, side_x_by_level
    keep = _downsample_indices(len(points_data), min(MAX_POINTS_SCATTER, len(points_data)))
    points_data = points_data.iloc[keep].copy()
    points_data["subj_code"] = pd.Categorical(points_data["subject"]).codes.astype(float)
    rng = np.random.default_rng(0)
    for label in labels:
        group_points = points_data.loc[points_data["label"] == label].copy()
        if group_points.empty:
            continue
        x_center = np.full(group_points.shape[0], xpos[label], dtype=float)
        x_center = x_center + rng.uniform(-0.08, 0.08, size=x_center.size)
        side_jitter = rng.uniform(-0.06, 0.06, size=x_center.size)
        x_side_levels = {
            level: (np.full(group_points.shape[0], xpos[label] + offset, dtype=float) + side_jitter)
            for level, offset in SIDE_DISPLACEMENT_BY_LEVEL.items()
        }
        fig.add_trace(_subject_dot_trace(x_center, group_points, label, opacity=0.7, visible=True))
        centered_trace_indices.append(len(fig.data) - 1)
        fig.add_trace(_subject_dot_trace(x_side_levels[DEFAULT_SIDE_LEVEL], group_points, label, opacity=0.72,
                                         visible=False))
        side_trace_indices.append(len(fig.data) - 1)
        for level in range(1, 9):
            side_x_by_level[level].append(x_side_levels[level])
    return centered_trace_indices, side_trace_indices, side_x_by_level


def _subject_dot_trace(x: np.ndarray, group_points: pd.DataFrame, label: str, *, opacity: float,
                       visible: bool) -> go.Scattergl:
    """One group's subject dots at ``x``, colored by subject."""
    return go.Scattergl(
        x=x,
        y=group_points["value"],
        mode="markers",
        marker={
            "size": 8.0,
            "color": group_points["subj_code"],
            "colorscale": "Turbo",
            "opacity": opacity,
            "line": {"width": 0.35, "color": "rgba(20,20,20,0.5)"},
            "showscale": False,
        },
        customdata=np.stack([group_points["hover"]], axis=-1),
        hovertemplate="%{customdata[0]}<br>value=%{y:.3g}<extra></extra>",
        legendgroup=f"group::{label}",
        showlegend=False,
        visible=visible,
    )


def plot_recording_metric_heatmap(
    df: pd.DataFrame,
    metric_specs: Sequence[Tuple[str, str]],
    title: str,
) -> Optional[go.Figure]:
    if df.empty:
        return None

    valid_specs = [(col, label) for col, label in metric_specs if col in df.columns]
    if not valid_specs:
        return None

    data = df.copy()
    z_cols = []
    raw_cols = []
    labels = []
    for col, label in valid_specs:
        vals = pd.to_numeric(data[col], errors="coerce").to_numpy(dtype=float)
        raw_cols.append(vals)
        # Per-metric robust normalization improves visual contrast in mixed-unit matrices.
        z_cols.append(robust_normalize(vals))
        labels.append(label)

    z = np.column_stack(z_cols)
    raw = np.column_stack(raw_cols)
    row_score = np.nanmean(z, axis=1)
    finite_row = np.any(np.isfinite(z), axis=1)
    if not np.any(finite_row):
        return None

    idx = np.where(finite_row)[0]
    tmp = data.iloc[idx].copy()
    tmp["__row_score__"] = row_score[idx]
    tmp["__orig_idx__"] = idx
    sort_cols = [c for c in ["subject", "session", "task", "condition", "run"] if c in tmp.columns]
    if sort_cols:
        tmp = tmp.sort_values(sort_cols + ["__row_score__"], ascending=[True] * len(sort_cols) + [False], kind="mergesort")
    else:
        tmp = tmp.sort_values("__row_score__", ascending=False, kind="mergesort")
    if len(tmp) > MAX_RECORDINGS_OVERVIEW:
        tmp = tmp.iloc[:MAX_RECORDINGS_OVERVIEW]

    order = tmp["__orig_idx__"].to_numpy(dtype=int)
    z = z[order, :]
    raw = raw[order, :]
    ordered_data = data.iloc[order].reset_index(drop=True)
    y = ordered_data["run_key"].fillna("n/a").astype(str).tolist()
    if len(y) != z.shape[0]:
        y = [f"recording_{idx}" for idx in range(z.shape[0])]
    show_ticklabels = len(y) <= 120

    bounds = _robust_bounds(z)
    zmin = bounds[0] if bounds is not None else None
    zmax = bounds[1] if bounds is not None else None

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=y,
            colorscale="Viridis",
            zmin=zmin,
            zmax=zmax,
            colorbar={"title": "Normalized value (robust z)"},
            customdata=np.stack([raw], axis=-1),
            hovertemplate="recording=%{y}<br>metric=%{x}<br>raw=%{customdata[0]:.3g}<br>normalized=%{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title="QA metric summary",
        yaxis_title="Recordings (organized by subject / task / run)",
        template="plotly_white",
        margin={"l": 65, "r": 20, "t": 65, "b": 55},
        height=620,
    )
    fig.update_xaxes(tickangle=-25)
    fig.update_yaxes(showticklabels=show_ticklabels)
    return fig


def plot_condition_effect_grid(
    df: pd.DataFrame,
    metric_specs: Sequence[Tuple[str, str]],
    title: str,
) -> Optional[go.Figure]:
    if df.empty:
        return None
    conditions = sorted(df["condition_label"].unique())
    if len(conditions) < 2:
        return None

    valid_specs = [(col, label) for col, label in metric_specs if col in df.columns]
    if not valid_specs:
        return None

    n = len(valid_specs)
    cols = 3
    rows = int(np.ceil(n / cols))
    all_subjects = sorted(df["subject"].dropna().astype(str).unique().tolist())
    color_map = _subject_color_map(all_subjects)
    show_subject_legend = len(all_subjects) <= 10
    subplot_titles = [re.sub(r"\s*\([^)]*\)", "", label).strip() for _, label in valid_specs]
    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.06,
        vertical_spacing=0.20,
    )

    for idx, (metric_col, y_label) in enumerate(valid_specs):
        pivot = df.pivot_table(
            index="subject",
            columns="condition_label",
            values=metric_col,
            aggfunc="median",
        )
        if pivot.empty:
            continue
        pivot = pivot.reindex(columns=conditions)
        pivot = pivot.dropna(how="all")
        if pivot.empty:
            continue

        subject_var = pivot.var(axis=1, skipna=True).fillna(-np.inf)
        selected_subjects = subject_var.sort_values(ascending=False).index.tolist()
        if len(selected_subjects) > MAX_SUBJECT_LINES:
            selected_subjects = selected_subjects[:MAX_SUBJECT_LINES]

        row_i = idx // cols + 1
        col_i = idx % cols + 1
        for subject in selected_subjects:
            vals = pivot.loc[subject].to_numpy(dtype=float)
            finite = np.isfinite(vals)
            if np.sum(finite) < 2:
                continue
            fig.add_trace(
                go.Scatter(
                    x=[conditions[i] for i in range(len(conditions)) if finite[i]],
                    y=vals[finite],
                    mode="lines+markers",
                    line={"width": 1.0, "color": color_map.get(str(subject), "#4F6F84")},
                    marker={"size": 4.5, "color": color_map.get(str(subject), "#4F6F84")},
                    name=f"sub-{subject}",
                    legendgroup=f"sub-{subject}",
                    showlegend=(show_subject_legend and idx == 0),
                    hovertemplate=f"sub={subject}<br>task=%{{x}}<br>value=%{{y:.3g}}<extra></extra>",
                ),
                row=row_i,
                col=col_i,
            )

        median_vals = np.nanmedian(pivot.to_numpy(dtype=float), axis=0)
        fig.add_trace(
            go.Scatter(
                x=conditions,
                y=median_vals,
                mode="lines+markers",
                line={"width": 2.8, "color": "#0A2F51"},
                marker={"size": 6, "color": "#0A2F51"},
                name="Median subject profile",
                legendgroup="median-profile",
                showlegend=(idx == 0),
                hovertemplate="task=%{x}<br>median=%{y:.3g}<extra></extra>",
            ),
            row=row_i,
            col=col_i,
        )
        if row_i == rows:
            fig.update_xaxes(title_text="Task", row=row_i, col=col_i)
        else:
            fig.update_xaxes(title_text="", row=row_i, col=col_i)

        short_y = y_label
        if col_i > 1:
            short_y = ""
        fig.update_yaxes(title_text=short_y, row=row_i, col=col_i)

    fig.update_layout(
        title={"text": title, "x": 0.5},
        template="plotly_white",
        margin={"l": 54, "r": 20, "t": 126, "b": 230},
        height=max(640, 360 * rows),
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.28,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
            "tracegroupgap": 6,
        },
    )
    fig.update_annotations(font={"size": 13})
    return fig


def plot_condition_effect_single(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    y_label: str,
) -> Optional[go.Figure]:
    """Render one subject-profile condition plot for a single metric."""
    if df.empty or metric_col not in df.columns:
        return None
    conditions = sorted(df["condition_label"].unique())
    if len(conditions) < 2:
        return None

    pivot = df.pivot_table(
        index="subject",
        columns="condition_label",
        values=metric_col,
        aggfunc="median",
    )
    if pivot.empty:
        return None
    pivot = pivot.reindex(columns=conditions)
    pivot = pivot.dropna(how="all")
    if pivot.empty:
        return None

    subject_var = pivot.var(axis=1, skipna=True).fillna(-np.inf)
    selected_subjects = subject_var.sort_values(ascending=False).index.tolist()
    if len(selected_subjects) > MAX_SUBJECT_LINES:
        selected_subjects = selected_subjects[:MAX_SUBJECT_LINES]

    all_subjects = sorted(pivot.index.astype(str).tolist())
    color_map = _subject_color_map(all_subjects)
    show_subject_legend = len(selected_subjects) <= 10

    fig = go.Figure()
    for subject in selected_subjects:
        vals = pivot.loc[subject].to_numpy(dtype=float)
        finite = np.isfinite(vals)
        if np.sum(finite) < 2:
            continue
        s = str(subject)
        fig.add_trace(
            go.Scatter(
                x=[conditions[i] for i in range(len(conditions)) if finite[i]],
                y=vals[finite],
                mode="lines+markers",
                line={"width": 1.2, "color": color_map.get(s, "#4F6F84")},
                marker={"size": 5, "color": color_map.get(s, "#4F6F84")},
                name=f"sub-{s}",
                legendgroup=f"sub-{s}",
                showlegend=show_subject_legend,
                hovertemplate=f"sub={s}<br>task=%{{x}}<br>value=%{{y:.3g}}<extra></extra>",
            )
        )

    median_vals = np.nanmedian(pivot.to_numpy(dtype=float), axis=0)
    fig.add_trace(
        go.Scatter(
            x=conditions,
            y=median_vals,
            mode="lines+markers",
            line={"width": 3.0, "color": "#0A2F51"},
            marker={"size": 7, "color": "#0A2F51"},
            name="Median subject profile",
            legendgroup="median-profile",
            showlegend=True,
            hovertemplate="task=%{x}<br>median=%{y:.3g}<extra></extra>",
        )
    )

    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title="Task",
        yaxis_title=y_label,
        template="plotly_white",
        margin={"l": 62, "r": 22, "t": 78, "b": 80},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
    )
    return fig


def plot_subject_epoch_small_multiples(
    profiles_by_subject: Dict[str, List[Dict[str, np.ndarray]]],
    subject_scores: Dict[str, float],
    title: str,
    y_label: str,
    top_n: int = 12,
) -> Optional[go.Figure]:
    if not profiles_by_subject:
        return None

    subjects = [s for s, profiles in profiles_by_subject.items() if profiles]
    if not subjects:
        return None
    subjects = sorted(
        subjects,
        key=lambda s: subject_scores.get(s, float("-inf")),
        reverse=True,
    )
    selected = subjects[:top_n]
    n = len(selected)
    if n == 0:
        return None
    cols = 3
    rows = int(np.ceil(n / cols))
    subplot_titles = [
        f"sub-{sub} (n={len(profiles_by_subject[sub])})"
        for sub in selected
    ]
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=subplot_titles, horizontal_spacing=0.08, vertical_spacing=0.1)

    for idx, subject in enumerate(selected):
        profile = _aggregate_window_profiles(profiles_by_subject[subject])
        if profile is None:
            continue
        r = idx // cols + 1
        c = idx % cols + 1

        x = np.asarray(profile["x"], dtype=float)
        q05 = np.asarray(profile["q05"], dtype=float)
        q25 = np.asarray(profile["q25"], dtype=float)
        q50 = np.asarray(profile["q50"], dtype=float)
        q75 = np.asarray(profile["q75"], dtype=float)
        q95 = np.asarray(profile["q95"], dtype=float)
        keep = _downsample_indices(x.size, MAX_POINTS_PROFILE)
        x = x[keep]
        q05 = q05[keep]
        q25 = q25[keep]
        q50 = q50[keep]
        q75 = q75[keep]
        q95 = q95[keep]

        fig.add_trace(go.Scatter(x=x, y=q95, mode="lines", line={"width": 0, "color": "rgba(0,0,0,0)"}, showlegend=False, hoverinfo="skip"), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=q05, mode="lines", line={"width": 0, "color": "rgba(0,0,0,0)"}, fill="tonexty", fillcolor="rgba(88,166,255,0.16)", showlegend=False), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=q75, mode="lines", line={"width": 0, "color": "rgba(0,0,0,0)"}, showlegend=False, hoverinfo="skip"), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=q25, mode="lines", line={"width": 0, "color": "rgba(0,0,0,0)"}, fill="tonexty", fillcolor="rgba(30,136,229,0.22)", showlegend=False), row=r, col=c)
        fig.add_trace(go.Scatter(x=x, y=q50, mode="lines", line={"width": 1.7, "color": "#164B84"}, showlegend=False), row=r, col=c)

        fig.update_xaxes(title_text="Epoch index", row=r, col=c)
        fig.update_yaxes(title_text=y_label, row=r, col=c)

    fig.update_layout(
        title={"text": title, "x": 0.5},
        template="plotly_white",
        margin={"l": 40, "r": 20, "t": 80, "b": 40},
        height=max(420, 260 * rows),
    )
    return fig


def _normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=float)
    flat = robust_normalize(arr.reshape(-1))
    return flat.reshape(arr.shape)


def _concat_topomap_payload(
    existing: Optional[TopomapPayload],
    incoming: TopomapPayload,
    name_prefix: str = "",
) -> TopomapPayload:
    in_names = [f"{name_prefix}{n}" for n in incoming.layout.names]
    if existing is None:
        return TopomapPayload(
            layout=SensorLayout(
                x=np.asarray(incoming.layout.x, dtype=float),
                y=np.asarray(incoming.layout.y, dtype=float),
                names=in_names,
                z=(np.asarray(incoming.layout.z, dtype=float) if incoming.layout.z is not None else None),
            ),
            values=np.asarray(incoming.values, dtype=float),
            recordings=(np.asarray(incoming.recordings, dtype=float)
                        if incoming.recordings is not None else None),
        )
    z_left = np.asarray(existing.layout.z, dtype=float) if existing.layout.z is not None else np.full(existing.layout.x.shape, np.nan, dtype=float)
    z_right = np.asarray(incoming.layout.z, dtype=float) if incoming.layout.z is not None else np.full(np.asarray(incoming.layout.x, dtype=float).shape, np.nan, dtype=float)
    return TopomapPayload(
        layout=SensorLayout(
            x=np.concatenate([np.asarray(existing.layout.x, dtype=float), np.asarray(incoming.layout.x, dtype=float)]),
            y=np.concatenate([np.asarray(existing.layout.y, dtype=float), np.asarray(incoming.layout.y, dtype=float)]),
            names=list(existing.layout.names) + in_names,
            z=np.concatenate([z_left, z_right]),
        ),
        values=np.concatenate([np.asarray(existing.values, dtype=float), np.asarray(incoming.values, dtype=float)]),
        recordings=(
            np.concatenate([np.asarray(existing.recordings, dtype=float),
                            np.asarray(incoming.recordings, dtype=float)])
            if existing.recordings is not None and incoming.recordings is not None else None
        ),
    )


def _vstack_nan_padded(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Stack 2D matrices by rows, padding shorter epoch dimension with NaN."""
    a = np.atleast_2d(np.asarray(left, dtype=float))
    b = np.atleast_2d(np.asarray(right, dtype=float))

    if a.size == 0:
        return b
    if b.size == 0:
        return a

    n_cols = max(a.shape[1], b.shape[1])
    if a.shape[1] < n_cols:
        a = np.pad(a, ((0, 0), (0, n_cols - a.shape[1])), mode="constant", constant_values=np.nan)
    if b.shape[1] < n_cols:
        b = np.pad(b, ((0, 0), (0, n_cols - b.shape[1])), mode="constant", constant_values=np.nan)

    return np.vstack([a, b])


def _stacked_variants(by_type: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """One task's MAG and GRAD maps (``{"Median": ..., ...}`` of each type
    there is) as one: each variant's MAG rows, then its GRAD rows, the
    shorter padded with NaN epochs (:func:`_vstack_nan_padded`)."""
    out: Dict[str, np.ndarray] = {}
    for variants in by_type.values():
        for label, matrix in variants.items():
            out[label] = _vstack_nan_padded(out[label], matrix) if label in out else np.asarray(matrix, dtype=float)
    return out


def _combined_muscle(parts: Sequence[Tuple[Optional[Dict[str, np.ndarray]], List[Tuple[int, np.ndarray]]]]):
    """The muscle profile over the recordings of MAG and GRAD together:
    ``parts`` holds each type's (stored profile, the recordings' per-second
    profiles). The stored one when one type has muscle scores; computed
    over both types' recordings (:func:`meg_qc.summaries.muscle_profile_quantiles`)
    when both have, which the dataset summaries do not hold."""
    present = [(profile, members) for profile, members in parts if members]
    if not present:
        return None
    if len(present) == 1:
        return present[0][0]
    return muscle_profile_quantiles([member for _profile, members in present for member in members])


#: The channel types the combined MEG view is made of, in its order. EEG is
#: not one of them: it has other physical units.
MEG_ONLY_TYPES = ("mag", "grad")

#: What the combined view takes from each type as it is: counts and sets
#: (``update``), lists (``extend``) and lists by task or subject (each
#: list ``extend``-ed).
_UPDATED = ("subjects", "module_present", "module_missing", "sources")
_EXTENDED = ("std_window_profiles", "ptp_window_profiles", "psd_profiles", "muscle_seconds")
_EXTENDED_BY_KEY = (
    "std_window_profiles_by_condition", "ptp_window_profiles_by_condition",
    "psd_ratio_by_condition", "psd_harmonics_ratio_by_condition", "psd_profiles_by_condition",
    "ecg_corr_by_condition", "eog_corr_by_condition",
    "muscle_scalar_by_condition", "muscle_mean_by_condition", "muscle_seconds_by_condition",
    "std_subject_profiles", "ptp_subject_profiles",
)
#: The channel distributions by task: the combined view takes each type's
#: finite values only.
_FINITE_BY_CONDITION = (
    "std_dist_by_condition", "std_dist_mean_by_condition", "std_dist_upper_by_condition",
    "ptp_dist_by_condition", "ptp_dist_mean_by_condition", "ptp_dist_upper_by_condition",
)
#: The metrics whose topographies are combined (``<metric>_topomap_by_condition``).
_TOPOMAP_METRICS = ("std", "ptp", "psd", "ecg", "eog")


def _add_channel_lists(combined: ChTypeAccumulator, types: Sequence[Tuple[str, ChTypeAccumulator]]) -> None:
    """The combined channel list of each task (``mag_<name>``..., then
    ``grad_<name>``...), which names every row of the stacked maps."""
    for prefix in ("std", "ptp"):
        lists = getattr(combined, f"{prefix}_channels_by_condition")
        for ch_type, acc in types:
            for cond, names in getattr(acc, f"{prefix}_channels_by_condition").items():
                lists.setdefault(cond, []).extend(f"{ch_type}_{name}" for name in names)


def _add_type(combined: ChTypeAccumulator, ch_type: str, acc: ChTypeAccumulator) -> None:
    """Add one type's accumulator ``acc`` to the ``combined`` view: its
    counts, sets and lists as they are, its distributions' finite values,
    and its topographies beside the other type's (channels named
    ``<ch_type>_<name>``)."""
    for name in _UPDATED:
        getattr(combined, name).update(getattr(acc, name))
    for name in _EXTENDED:
        getattr(combined, name).extend(getattr(acc, name))
    for name in _EXTENDED_BY_KEY:
        merged = getattr(combined, name)
        for key, values in getattr(acc, name).items():
            merged[key].extend(values)
    for name in _FINITE_BY_CONDITION:
        merged = getattr(combined, name)
        for cond, values in getattr(acc, name).items():
            merged[cond].extend(finite_values(values).tolist())
    for metric in _TOPOMAP_METRICS:
        merged = getattr(combined, f"{metric}_topomap_by_condition")
        for cond, payload in getattr(acc, f"{metric}_topomap_by_condition").items():
            merged[cond] = _concat_topomap_payload(merged.get(cond), payload, name_prefix=f"{ch_type}_")


def _most_epochs(per_type: Sequence[Dict[str, Dict[str, int]]], cond: str) -> Dict[str, int]:
    """How many epochs each recording of task ``cond`` has over the types
    (``per_type``: each type's epochs by task and run key): its stacked
    matrix has the epochs of its longer type."""
    merged: Dict[str, int] = {}
    for epochs in per_type:
        for key, n in epochs.get(cond, {}).items():
            merged[key] = max(merged.get(key, 0), int(n))
    return merged


def _stack_maps(combined: ChTypeAccumulator, types: Sequence[Tuple[str, ChTypeAccumulator]], prefix: str) -> None:
    """The ``prefix`` (``std`` or ``ptp``) channels x epochs maps of each
    task, the types' maps one above the other (:func:`_stacked_variants`),
    and the epochs of each recording, in the order of the tasks' names."""
    maps = [(ch_type, getattr(acc, f"{prefix}_heatmap_variants_by_condition")) for ch_type, acc in types]
    epochs = [getattr(acc, f"{prefix}_epochs_by_condition") for _, acc in types]
    conditions = set()
    for (_, by_task), counts in zip(maps, epochs):
        conditions |= set(by_task) | set(counts)
    for cond in sorted(conditions):
        by_type = {ch_type: by_task[cond] for ch_type, by_task in maps if cond in by_task}
        if by_type:
            getattr(combined, f"{prefix}_heatmap_variants_by_condition")[cond] = _stacked_variants(by_type)
        merged = _most_epochs(epochs, cond)
        if merged:
            getattr(combined, f"{prefix}_epochs_by_condition")[cond] = merged


def _add_muscle_profiles(combined: ChTypeAccumulator, present: Sequence[ChTypeAccumulator]) -> None:
    """The muscle profile over every recording and over each task's
    (:func:`_combined_muscle`); a task without one gets none."""
    combined.muscle_profile = _combined_muscle([(acc.muscle_profile, acc.muscle_seconds) for acc in present])
    for cond in combined.muscle_seconds_by_condition:
        profile = _combined_muscle([(acc.muscle_profile_by_condition.get(cond),
                                     acc.muscle_seconds_by_condition.get(cond, [])) for acc in present])
        if profile is not None:
            combined.muscle_profile_by_condition[cond] = profile


def _count_runs(combined: ChTypeAccumulator, acc_by_type: Dict[str, ChTypeAccumulator]) -> None:
    """The run rows of MAG and GRAD, and how many runs there are in all and
    by task, a run counted once whatever its types."""
    rows = []
    for ch_type in MEG_ONLY_TYPES:
        rows.extend(acc_by_type[ch_type].run_rows)
    df = _run_rows_dataframe(rows)
    if df.empty:
        combined.run_count = 0
        return
    combined.run_rows.extend(rows)
    run_level = df.drop_duplicates(subset=["run_key", "condition_label"])
    combined.run_count = int(run_level["run_key"].nunique())
    for cond, n in run_level["condition_label"].value_counts().to_dict().items():
        combined.runs_by_condition[str(cond)] += int(n)


def tab_accumulators_of(acc_by_type: Dict[str, ChTypeAccumulator]) -> Dict[str, ChTypeAccumulator]:
    """A report's tabs from a dataset's accumulators by channel type, those
    with data only: Combined (mag+grad) when MAG or GRAD has data
    (:func:`_combine_accumulators`), then MAG, GRAD and EEG."""
    combined_acc = _combine_accumulators(acc_by_type)
    tab_accumulators: Dict[str, ChTypeAccumulator] = {}
    if acc_by_type["mag"].run_count > 0 or acc_by_type["grad"].run_count > 0:
        tab_accumulators["Combined (mag+grad)"] = combined_acc
    if acc_by_type["mag"].run_count > 0:
        tab_accumulators["MAG"] = acc_by_type["mag"]
    if acc_by_type["grad"].run_count > 0:
        tab_accumulators["GRAD"] = acc_by_type["grad"]
    if acc_by_type["eeg"].run_count > 0:
        tab_accumulators["EEG"] = acc_by_type["eeg"]
    return tab_accumulators


def _combine_accumulators(acc_by_type: Dict[str, ChTypeAccumulator]) -> ChTypeAccumulator:
    """Merge MAG and GRAD accumulators into a cumulative all-channel view.

    This is intentionally cumulative (channel concatenation), not unit
    harmonization. Matrix-like payloads are row-stacked with epoch padding so
    combined tabs can preserve all available channels from each type.

    Only MEG channel types (mag, grad) are merged here. EEG is excluded
    because it has different physical units and should not be mixed into the
    MEG combined view.

    The channels x epochs maps of each task are the types' maps one above the
    other (MAG rows, then GRAD rows). Until 2.3b each recording's MAG and
    GRAD matrices were stacked first and the maps made over those; every
    cell is the same, as each type's matrices were first padded to the
    type's full channel list, so GRAD rows start at the same row in every
    recording.
    """
    combined = ChTypeAccumulator()
    types = [(ch_type, acc_by_type[ch_type]) for ch_type in MEG_ONLY_TYPES if ch_type in acc_by_type]
    _add_channel_lists(combined, types)
    for ch_type, acc in types:
        _add_type(combined, ch_type, acc)
    for prefix in ("std", "ptp"):
        _stack_maps(combined, types, prefix)
    _add_muscle_profiles(combined, [acc for _, acc in types])
    _count_runs(combined, acc_by_type)
    for _ch_type, acc in types:
        combined.amplitude_units |= acc.amplitude_units
    return combined


def _build_global_qa_section(acc: ChTypeAccumulator, tab_name: str, amplitude_unit: str, is_combined: bool) -> str:
    suffix = " (all channels)" if is_combined else ""

    std_violin = plot_violin_channel_distribution(
        acc.std_dist_by_condition,
        f"STD channel distribution by task{suffix}",
        f"STD summary ({amplitude_unit})",
    )
    std_profile = plot_quantile_band_timecourse(
        _aggregate_window_profiles(acc.std_window_profiles),
        f"STD epoch profile (channel quantile bands){suffix}",
        "Global pooled epoch index",
        f"STD ({amplitude_unit})",
    )
    std_heatmap_variants = acc.std_heatmap_variants_by_condition
    std_epoch_notes = _epoch_consistency_notes(acc.std_epochs_by_condition)
    std_heatmaps = {
        cond: plot_heatmap_sorted_channels_windows(
            variants,
            title=f"STD channel-by-epoch footprint ({cond}){suffix}",
            color_title=f"STD ({amplitude_unit})",
            summary_mode="median",
            channel_names=acc.std_channels_by_condition.get(cond),
        )
        for cond, variants in sorted(std_heatmap_variants.items())
    }
    std_topomaps = _topomap_blocks(
        payloads_by_condition=acc.std_topomap_by_condition,
        title_prefix=f"STD spatial footprint (median over epochs){suffix}",
        color_title=f"STD ({amplitude_unit})",
        interpretation=(
            f"Axes: spatial coordinates from stored channel geometry; color in {amplitude_unit}. "
            "Each marker is one channel summary aggregated across recordings in this task (Global QA). "
            "Typical appearance: smooth spatial gradients. Suspicious appearance: localized hotspots. "
            "Limitation: Global QA does not identify subjects."
        ),
    )

    ptp_violin = plot_violin_channel_distribution(
        acc.ptp_dist_by_condition,
        f"PtP channel distribution by task{suffix}",
        f"PtP summary ({amplitude_unit})",
    )
    ptp_profile = plot_quantile_band_timecourse(
        _aggregate_window_profiles(acc.ptp_window_profiles),
        f"PtP epoch profile (channel quantile bands){suffix}",
        "Global pooled epoch index",
        f"PtP amplitude ({amplitude_unit})",
    )
    ptp_heatmap_variants = acc.ptp_heatmap_variants_by_condition
    ptp_epoch_notes = _epoch_consistency_notes(acc.ptp_epochs_by_condition)
    ptp_heatmaps = {
        cond: plot_heatmap_sorted_channels_windows(
            variants,
            title=f"PtP channel-by-epoch footprint ({cond}){suffix}",
            color_title=f"PtP ({amplitude_unit})",
            summary_mode="upper_tail",
            channel_names=acc.ptp_channels_by_condition.get(cond),
        )
        for cond, variants in sorted(ptp_heatmap_variants.items())
    }
    ptp_topomaps = _topomap_blocks(
        payloads_by_condition=acc.ptp_topomap_by_condition,
        title_prefix=f"PtP spatial footprint (95th percentile over epochs){suffix}",
        color_title=f"PtP ({amplitude_unit})",
        interpretation=(
            f"Axes: spatial coordinates from stored channel geometry; color in {amplitude_unit}. "
            "Marker color shows per-channel upper-tail PtP amplitude aggregated across recordings in this task (Global QA). "
            "Typical appearance: moderate spatial spread. Suspicious appearance: persistent hotspots. "
            "Limitation: Global QA does not identify subjects."
        ),
    )

    psd_profile = plot_psd_median_band(
        _aggregate_psd_profiles(acc.psd_profiles),
        "PSD median profile with channel quantile bands",
    )
    psd_violin = plot_violin_channel_distribution(
        acc.psd_ratio_by_condition,
        "Mains relative amplitude distribution by task",
        "Mains relative amplitude (unitless)",
    )
    psd_topomaps = _topomap_blocks(
        payloads_by_condition=acc.psd_topomap_by_condition,
        title_prefix="Mains relative amplitude spatial footprint",
        color_title="Mains ratio",
        interpretation=(
            "Axes: spatial coordinates from stored channel geometry; color is the unitless relative amplitude. "
            "Each marker is one channel aggregated across recordings in this task (Global QA). "
            "Typical appearance: mild spatial variation. Suspicious appearance: strong localized hotspots. "
            "Limitation: Global QA does not identify subjects."
        ),
    )

    ecg_violin = plot_violin_channel_distribution(
        acc.ecg_corr_by_condition,
        "ECG correlation magnitude distribution by task",
        "|r| (unitless)",
    )
    eog_violin = plot_violin_channel_distribution(
        acc.eog_corr_by_condition,
        "EOG correlation magnitude distribution by task",
        "|r| (unitless)",
    )
    muscle_profile = plot_quantile_band_timecourse(
        acc.muscle_profile,
        "Muscle score profile (highest z-score in each second)",
        MUSCLE_SECOND_AXIS,
        "Muscle score (z-score, unitless)",
    )
    muscle_violin = plot_violin_channel_distribution(
        acc.muscle_scalar_by_condition,
        "Muscle upper-tail distribution by task",
        "Muscle score (z-score, unitless)",
    )

    std_ecdf = _make_ecdf_figure(acc.std_dist_by_condition, f"STD ECDF{suffix}", f"STD ({amplitude_unit})")
    ptp_ecdf = _make_ecdf_figure(acc.ptp_dist_by_condition, f"PtP ECDF{suffix}", f"PtP ({amplitude_unit})")
    psd_ecdf = _make_ecdf_figure(acc.psd_ratio_by_condition, "Mains relative amplitude ECDF", "Mains ratio")
    ecg_ecdf = _make_ecdf_figure(acc.ecg_corr_by_condition, "ECG |r| ECDF", "|r|")
    eog_ecdf = _make_ecdf_figure(acc.eog_corr_by_condition, "EOG |r| ECDF", "|r|")
    muscle_ecdf = _make_ecdf_figure(acc.muscle_scalar_by_condition, "Muscle score ECDF", "Muscle score")

    std_heatmap_blocks = _condition_figure_blocks(
        std_heatmaps,
        (
            f"Axes: x is epoch index, y is sorted channel index; color is STD in {amplitude_unit}. "
            "Each heatmap cell represents the STD of one channel in one epoch, aggregated across recordings. "
            "Typical appearance: moderate contrast without persistent vertical stripes. "
            "Suspicious appearance: repeated vertical stripes and heavy upper tails. "
            "Global pooled epoch index is not aligned in time across recordings."
        ),
        interpretation_by_condition=std_epoch_notes,
    )
    ptp_heatmap_blocks = _condition_figure_blocks(
        ptp_heatmaps,
        (
            f"Axes: x is epoch index, y is sorted channel index; color is PtP amplitude in {amplitude_unit}. "
            "Heatmap cell = PtP value for one channel in one epoch, aggregated across recordings. "
            "Typical appearance: moderate spread. Suspicious appearance: strong upper-tail bursts and vertical stripes. "
            "Global pooled epoch index is not aligned in time across recordings."
        ),
        interpretation_by_condition=ptp_epoch_notes,
    )

    return (
        "<section>"
        "<h2>Global QA</h2>"
        "<p>Aggregated distributions/footprints across all recordings in this dataset (all subjects x all runs).</p>"
        "<div class='metric-block'>"
        "<h3>STD</h3>"
        + _figure_block(
            std_violin,
            (
                f"Y-axis is STD in {amplitude_unit}; x-axis is task. "
                "Each observation represents one channel summarized across epochs for one recording. "
                "Typical appearance: compact distribution with moderate upper tail. "
                "Suspicious appearance: heavy upper tail where few channels dominate. Global QA does not identify subjects."
            ),
        )
        + _figure_block(
            std_profile,
            (
                f"Y-axis is STD in {amplitude_unit}; x-axis is global pooled epoch index. "
                "This profile is computed per epoch by pooling channels across recordings (global footprint). "
                "Typical appearance: stable median with moderate band width. Suspicious appearance: persistent wide bands or repeated peaks. "
                "Global pooled epoch index is not aligned in time across recordings."
            ),
        )
        + std_heatmap_blocks
        + std_topomaps
        + "</div>"
        "<div class='metric-block'>"
        "<h3>PtP</h3>"
        + _figure_block(
            ptp_violin,
            (
                f"Y-axis is PtP amplitude in {amplitude_unit}; x-axis is task. "
                "Each observation represents one channel summarized across epochs for one recording. "
                "Typical appearance: moderate spread. Suspicious appearance: heavy upper tail and task-dependent broadening."
            ),
        )
        + _figure_block(
            ptp_profile,
            (
                f"Y-axis is PtP amplitude in {amplitude_unit}; x-axis is global pooled epoch index. "
                "Line = median across channels per epoch; bands = IQR and 5-95% across channels. "
                "Typical appearance: stable median and moderate band width. Suspicious appearance: bursty upper tails."
            ),
        )
        + ptp_heatmap_blocks
        + ptp_topomaps
        + "</div>"
        "<div class='metric-block'>"
        "<h3>PSD</h3>"
        + _figure_block(
            psd_profile,
            (
                "X-axis is frequency in Hz; y-axis is the amplitude spectral density. "
                "Each profile summarizes channels pooled across recordings (Global QA). "
                "Typical appearance: smooth broad-band shape. Suspicious appearance: strong mains peaks and harmonics."
            ),
        )
        + _figure_block(
            psd_violin,
            (
                "Y-axis is mains relative amplitude (unitless). "
                "Each observation represents one channel summarized for one recording. "
                "Typical appearance: moderate distribution. Suspicious appearance: heavy upper tail with strong mains contribution."
            ),
        )
        + psd_topomaps
        + "</div>"
        "<div class='metric-block'>"
        "<h3>ECG / EOG</h3>"
        + _figure_block(
            ecg_violin,
            (
                "Y-axis is |r| (unitless). Each observation represents one channel summary for one recording. "
                "Typical appearance: moderate correlation magnitude distribution. Suspicious appearance: broad upper tails."
            ),
        )
        + _figure_block(
            eog_violin,
            (
                "Y-axis is |r| (unitless). Each observation represents one channel summary for one recording. "
                "Typical appearance: moderate correlation magnitude distribution. Suspicious appearance: pronounced upper tails and spatial hotspots."
            ),
        )
        + "</div>"
        "<div class='metric-block'>"
        "<h3>Muscle</h3>"
        + _figure_block(
            muscle_profile,
            (
                "Y-axis is muscle score (z-score, unitless); x-axis is global pooled epoch index. "
                "Line = median across channels per epoch; bands = IQR and 5-95% across channels. "
                "Typical appearance: stable profile. Suspicious appearance: sustained high upper tail and bursts."
            ),
        )
        + _figure_block(
            muscle_violin,
            (
                "Y-axis is muscle score (z-score, unitless). "
                "Each observation is one recording-level upper-tail summary. "
                "Typical appearance: compact distribution. Suspicious appearance: heavy upper tail."
            ),
        )
        + "</div>"
        "<div class='metric-block'>"
        "<h3>QA Distributions (Statistical)</h3>"
        + _figure_block(std_ecdf, "ECDF of global channel summaries. Right-shifted curves indicate larger values.")
        + _figure_block(ptp_ecdf, "ECDF of global channel summaries. Right-shifted curves indicate larger values.")
        + _figure_block(psd_ecdf, "ECDF of global mains relative amplitude by channel.")
        + _figure_block(ecg_ecdf, "ECDF of global ECG correlation magnitude by channel.")
        + _figure_block(eog_ecdf, "ECDF of global EOG correlation magnitude by channel.")
        + _figure_block(muscle_ecdf, "ECDF of global recording-level muscle summaries.")
        + "</div>"
        "</section>"
    )


def _subject_scores_from_df(df: pd.DataFrame, metric_col: str) -> Dict[str, float]:
    if df.empty or metric_col not in df.columns:
        return {}
    out = {}
    for subject, group in df.groupby("subject"):
        vals = finite_values(group[metric_col].to_numpy(dtype=float))
        out[str(subject)] = float(np.nanmedian(vals)) if vals.size else float("nan")
    return out


def _build_subject_qa_section(acc: ChTypeAccumulator, tab_name: str, amplitude_unit: str) -> str:
    df = _run_rows_dataframe(acc.run_rows)
    if df.empty:
        return "<section><h2>Subject QA</h2><p>No recording-level summaries are available.</p></section>"

    std_violin = plot_subject_condition_violin(
        df, "std_median",
        "STD by task with subject-aware points",
        f"STD ({amplitude_unit})",
    )
    ptp_violin = plot_subject_condition_violin(
        df, "ptp_upper_tail",
        "PtP by task with subject-aware points",
        f"PtP ({amplitude_unit})",
    )
    ecg_violin = plot_subject_condition_violin(
        df, "ecg_mean_abs_corr",
        "ECG correlation magnitude by task with subject-aware points",
        "|r| (unitless)",
    )
    eog_violin = plot_subject_condition_violin(
        df, "eog_mean_abs_corr",
        "EOG correlation magnitude by task with subject-aware points",
        "|r| (unitless)",
    )
    mains_violin = plot_subject_condition_violin(
        df, "mains_ratio",
        "Mains relative amplitude by task with subject-aware points",
        "Mains ratio (unitless)",
    )

    std_scatter = plot_run_fingerprint_scatter(
        df,
        "std_median",
        "std_upper_tail",
        "Recording fingerprint scatter (STD)",
        f"Median channel STD per recording ({amplitude_unit})",
        f"Upper-tail channel STD per recording ({amplitude_unit})",
    )
    ptp_scatter = plot_run_fingerprint_scatter(
        df,
        "ptp_median",
        "ptp_upper_tail",
        "Recording fingerprint scatter (PtP)",
        f"Median channel PtP per recording ({amplitude_unit})",
        f"Upper-tail channel PtP per recording ({amplitude_unit})",
    )
    mains_scatter = plot_run_fingerprint_scatter(
        df,
        "mains_ratio",
        "mains_harmonics_ratio",
        "Recording fingerprint scatter (PSD mains)",
        "Mains relative amplitude (unitless)",
        "Harmonics relative amplitude (unitless)",
    )
    ecg_scatter = plot_run_fingerprint_scatter(
        df,
        "ecg_mean_abs_corr",
        "ecg_p95_abs_corr",
        "Recording fingerprint scatter (ECG)",
        "Mean |ECG correlation| per recording",
        "p95 |ECG correlation| per recording",
    )
    eog_scatter = plot_run_fingerprint_scatter(
        df,
        "eog_mean_abs_corr",
        "eog_p95_abs_corr",
        "Recording fingerprint scatter (EOG)",
        "Mean |EOG correlation| per recording",
        "p95 |EOG correlation| per recording",
    )
    muscle_scatter = plot_run_fingerprint_scatter(
        df,
        "muscle_median",
        "muscle_p95",
        "Recording fingerprint scatter (Muscle)",
        "Median muscle score per recording",
        "p95 muscle score per recording",
    )

    ranking = plot_subject_ranking_table(df, "Subject ranking by robust QA summaries")
    metric_heatmap = plot_subject_metric_heatmap(df, "Subject-by-metric normalized summary heatmap")
    condition_effect = plot_subject_condition_effect(
        df,
        metric_col="std_median",
        title="Task effect per subject (STD median)",
        y_label=f"STD ({amplitude_unit})",
    )

    std_subject_profiles = plot_subject_epoch_small_multiples(
        acc.std_subject_profiles,
        _subject_scores_from_df(df, "std_upper_tail"),
        "Per-subject STD epoch profile small multiples (top 12 by upper-tail summary)",
        y_label=f"STD ({amplitude_unit})",
        top_n=12,
    )
    ptp_subject_profiles = plot_subject_epoch_small_multiples(
        acc.ptp_subject_profiles,
        _subject_scores_from_df(df, "ptp_upper_tail"),
        "Per-subject PtP epoch profile small multiples (top 12 by upper-tail summary)",
        y_label=f"PtP ({amplitude_unit})",
        top_n=12,
    )

    return (
        "<section>"
        "<h2>Subject QA</h2>"
        "<p>Subject-aware summaries highlight recordings/subjects with atypical distributions without applying thresholds.</p>"
        "<div class='metric-block'>"
        "<h3>Subject-aware distributions</h3>"
        + _figure_block(
            std_violin,
            (
                f"Y-axis is STD in {amplitude_unit}; x-axis is task. "
                "Each point represents one recording summary and hover includes BIDS entities. "
                "Typical appearance: moderate spread per task. Suspicious appearance: heavy upper tails or subject clusters away from peers."
            ),
        )
        + _figure_block(
            ptp_violin,
            (
                f"Y-axis is PtP in {amplitude_unit}; x-axis is task. "
                "Each point represents one recording summary and is colored by subject. "
                "Typical appearance: compact subject overlap. Suspicious appearance: repeated subject-specific upper tails."
            ),
        )
        + _figure_block(ecg_violin, "Y-axis is |r| (unitless); each point is one recording summary. Look for consistent subject-level shifts.")
        + _figure_block(eog_violin, "Y-axis is |r| (unitless); each point is one recording summary. Look for task-specific and subject-specific shifts.")
        + _figure_block(mains_violin, "Y-axis is mains ratio (unitless); each point is one recording summary. Heavy upper tails indicate stronger mains burden.")
        + "</div>"
        "<div class='metric-block'>"
        "<h3>Recording fingerprint scatter</h3>"
        + _figure_block(
            std_scatter,
            (
                "Each point = one recording (sub x task x run), colored by subject and symbolized by task. "
                "Axes represent central and upper-tail STD summaries. "
                "Typical appearance: compact cloud with moderate spread. Suspicious appearance: isolated points with strong upper-tail displacement."
            ),
        )
        + _figure_block(ptp_scatter, "Each point = one recording. Axes represent central and upper-tail PtP summaries.")
        + _figure_block(mains_scatter, "Each point = one recording. Axes summarize mains and harmonics relative amplitude.")
        + _figure_block(ecg_scatter, "Each point = one recording. Axes summarize mean and upper-tail ECG correlation magnitude.")
        + _figure_block(eog_scatter, "Each point = one recording. Axes summarize mean and upper-tail EOG correlation magnitude.")
        + _figure_block(muscle_scatter, "Each point = one recording. Axes summarize median and upper-tail muscle scores.")
        + "</div>"
        "<div class='metric-block'>"
        "<h3>Subject ranking and footprints</h3>"
        + _figure_block(
            ranking,
            (
                "Table values are robust per-subject summaries with recording counts. "
                "This table ranks distribution footprints only and does not imply binary decisions."
            ),
        )
        + _figure_block(
            std_subject_profiles,
            (
                f"Each panel shows one subject: median and quantile bands across channels per epoch (STD in {amplitude_unit}). "
                "Panels are limited to top 12 subjects by upper-tail summary for scalability."
            ),
        )
        + _figure_block(
            ptp_subject_profiles,
            (
                f"Each panel shows one subject: median and quantile bands across channels per epoch (PtP in {amplitude_unit}). "
                "Panels are limited to top 12 subjects by upper-tail summary for scalability."
            ),
        )
        + _figure_block(metric_heatmap, "Rows are subjects and columns are metrics. Values are normalized summaries (z-score) for quick multi-metric comparison.")
        + _figure_block(condition_effect, "Paired condition lines per subject help visualize task-related shifts in summary metrics.")
        + "</div>"
        "</section>"
    )


def summary_card_html(df: pd.DataFrame, col: str, metric_name: str, y_label: str, color: str, n_channels: str) -> str:
    """One card of a summary strip: the metric's recordings (column ``col``
    of the run table ``df``) as a pooled strip, under their counts."""
    vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float) if col in df.columns else np.array([])
    n_rec = int(np.isfinite(vals).sum())
    fig = _plot_summary_distribution_recordings(
        df,
        col,
        title=metric_name,
        y_label=y_label,
        color=color,
        enable_style_controls=False,
        show_counts_annotation=False,
    )
    return (
        "<div class='summary-dist-card'>"
        + f"<div class='summary-card-meta'>N recordings={n_rec}; N channels={n_channels}</div>"
        + "<div class='fig summary-strip-fig'>"
        + figure_to_div(fig, include_axis_size_control=False, include_plot_controls=False)
        + "</div>"
        + "</div>"
    )


def noise_category_blocks_html(metric_defs: Sequence[tuple], cards_html) -> str:
    """A summary strip's two blocks of cards: environmental/hardware noise
    (STD, PtP and PSD of ``metric_defs``, each named first) and physiological
    noise (the others), each a grid of ``cards_html(<its metrics>)``; a block
    without a metric (the report option ``sections``) is left out."""
    blocks = (("Environmental/Hardware noise", [d for d in metric_defs if d[0] in _ENVIRONMENTAL]),
              ("Physiological noise", [d for d in metric_defs if d[0] not in _ENVIRONMENTAL]))
    return "".join("<div class='summary-category-block'>" f"<h3>{title}</h3>" + cards_html(defs) + "</div>"
                   for title, defs in blocks if defs)


def _named(item) -> str:
    """The label of an enumerated (index, (label, ...)) item."""
    return item[1][0]


def _head_motion_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One row per recording with head motion, and how far its mean head
    position lies from the median position of its subject's recordings."""
    if df.empty or "head_max_displacement" not in df.columns:
        return pd.DataFrame()
    head = df[np.isfinite(pd.to_numeric(df["head_max_displacement"], errors="coerce"))]
    if head.empty:
        return head
    head = head.drop_duplicates("run_key").copy()
    origin = head[["head_origin_x", "head_origin_y", "head_origin_z"]].to_numpy(dtype=float)
    usual = head.groupby("subject")[["head_origin_x", "head_origin_y", "head_origin_z"]].transform("median")
    head["head_from_usual"] = np.linalg.norm(origin - usual.to_numpy(dtype=float), axis=1)
    many = head.groupby("subject")["run_key"].transform("count") > 1
    head.loc[~many.to_numpy(), "head_from_usual"] = np.nan
    return head


def _head_motion_cards(df: pd.DataFrame, summary_group_id: str) -> str:
    """The summary strip's head motion block, or nothing without head motion
    (or with the head motion section left out, the report option ``sections``)."""
    head = _head_motion_frame(df) if builds(SECTION_OF["Head motion"]) else pd.DataFrame()
    if head.empty:
        return ""
    defs = [
        ("Head displacement", "head_max_displacement", "Largest displacement (mm)", "#4C6A92"),
        ("Framewise displacement", "head_fd_mean", "Mean FD (mm)", "#6D597A"),
        ("Movement seconds", "head_fd_percent", "Seconds above FD threshold (%)", "#B56576"),
        ("Head rotation", "head_max_rotation", "Largest rotation (degrees)", "#355070"),
        ("Position between runs", "head_from_usual", "Distance from the subject's usual position (mm)", "#2A9D8F"),
    ]
    cards = []
    for name, col, y_label, color in defs:
        vals = pd.to_numeric(head[col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(vals).any():
            continue
        fig = _plot_summary_distribution_recordings(
            head, col, title=name, y_label=y_label, color=color,
            enable_style_controls=False, show_counts_annotation=False)
        n_rec = int(np.isfinite(vals).sum())
        n_sub = int(head.loc[np.isfinite(vals), "subject"].nunique())
        cards.append(
            "<div class='summary-dist-card'>"
            + f"<div class='summary-card-meta'>N recordings={n_rec}; N subjects={n_sub}</div>"
            + "<div class='fig summary-strip-fig'>"
            + figure_to_div(fig, include_axis_size_control=False, include_plot_controls=False)
            + "</div></div>")
    if not cards:
        return ""
    return ("<div class='summary-category-block'><h3>Head motion</h3>"
            f"<div class='summary-dist-grid' data-summary-group='{summary_group_id}'>"
            + "".join(cards) + "</div></div>")


def _build_summary_distributions_section(
    acc: ChTypeAccumulator,
    amplitude_unit: str,
    is_combined: bool,
    *,
    tab_token: str = "tab",
) -> str:
    """Quick pooled distributions and pooled topomaps across all recordings."""
    df = _run_rows_dataframe(acc.run_rows)
    if df.empty:
        return (
            "<section>"
            "<h2>Summary distributions</h2>"
            "<p>No run-level summaries are available for this tab.</p>"
            "</section>"
        )

    summary_group_id = f"summary-dist-{tab_token}"
    def _finite_count_map(values_by_condition: Dict[str, List[float]]) -> int:
        total = 0
        for vals in values_by_condition.values():
            arr = np.asarray(vals, dtype=float).reshape(-1)
            total += int(np.isfinite(arr).sum())
        return int(total)

    std_nch_total = _finite_count_map(acc.std_dist_by_condition)
    ptp_nch_total = _finite_count_map(acc.ptp_dist_by_condition)
    psd_nch_total = _finite_count_map(acc.psd_ratio_by_condition)
    ecg_nch_total = _finite_count_map(acc.ecg_corr_by_condition)
    eog_nch_total = _finite_count_map(acc.eog_corr_by_condition)
    muscle_nch_total = _finite_count_map(acc.muscle_scalar_by_condition)
    metric_defs = [
        ("STD", "std_mean", f"STD ({amplitude_unit})", "#2A6FBB", std_nch_total),
        ("PtP", "ptp_mean", f"PtP ({amplitude_unit})", "#2B9348", ptp_nch_total),
        ("PSD", "mains_ratio", "Mains relative amplitude", "#E07A00", psd_nch_total),
        ("ECG", "ecg_mean_abs_corr", "ECG |r| mean", "#C23B22", ecg_nch_total),
        ("EOG", "eog_mean_abs_corr", "EOG |r| mean", "#7B5CC4", eog_nch_total),
        ("Muscle", "muscle_mean", "Muscle mean score", "#0B8F8C", muscle_nch_total),
    ]
    metric_defs = kept(metric_defs, SECTION_OF)

    def _metric_cards(defs: Sequence[Tuple[str, str, str, str, Optional[int]]]) -> str:
        cards = [summary_card_html(df, col, metric_name, y_label, color, str(int(nch_total)) if int(nch_total) > 0 else "n/a")
                 for metric_name, col, y_label, color, nch_total in defs]
        return f"<div class='summary-dist-grid' data-summary-group='{summary_group_id}'>" + "".join(cards) + "</div>"

    topo_specs = [
        ("STD", acc.std_topomap_by_condition, acc.std_topomap_count_by_condition, f"STD ({amplitude_unit})"),
        ("PtP", acc.ptp_topomap_by_condition, acc.ptp_topomap_count_by_condition, f"PtP ({amplitude_unit})"),
        ("PSD", acc.psd_topomap_by_condition, acc.psd_topomap_count_by_condition, "Mains relative amplitude"),
        ("ECG", acc.ecg_topomap_by_condition, acc.ecg_topomap_count_by_condition, "ECG |r| mean"),
        ("EOG", acc.eog_topomap_by_condition, acc.eog_topomap_count_by_condition, "EOG |r| mean"),
        ("Muscle", {}, None, "Muscle mean score"),
    ]
    topo_tabs: List[Tuple[str, str]] = []
    for idx, (metric_name, payloads, counts, color_title) in kept(enumerate(topo_specs), SECTION_OF, _named):
        pooled = _pooled_topomap_payload(payloads, counts)
        if pooled is None:
            topo_tabs.append((metric_name, "<p>Topographic maps are not available for this metric in stored outputs.</p>"))
            continue
        fig2d = plot_topomap_if_available(
            pooled,
            title=f"{metric_name} pooled channel footprint",
            color_title=color_title,
        )
        fig3d = plot_topomap_3d_if_available(
            pooled,
            title=f"{metric_name} pooled channel footprint (3D)",
            color_title=color_title,
        )
        views: List[Tuple[str, str]] = []
        if fig2d is not None:
            views.append(
                (
                    "2D",
                    _figure_block(
                        fig2d,
                        "Each channel value is pooled across all recordings and tasks in this tab.",
                    ),
                )
            )
        if fig3d is not None:
            views.append(
                (
                    "3D",
                    _figure_block(
                        fig3d,
                        "3D view of pooled channel values across all recordings and tasks in this tab.",
                    ),
                )
            )
        topo_tabs.append(
            (
                metric_name,
                subtabs_html(
                    f"summary-topo-{tab_token}-{re.sub(r'[^a-z0-9]+', '-', metric_name.lower())}-{idx}",
                    views,
                    level=3,
                ) if views else "<p>Topographic maps are not available for this metric.</p>",
            )
        )

    head_block = _head_motion_cards(df, summary_group_id)
    return (
        "<section>"
        "<h2>Summary distributions</h2>"
        "<p>Task-agnostic compact summary strip.</p>"
        f"<div data-summary-group='{summary_group_id}'>"
        + noise_category_blocks_html(metric_defs, _metric_cards)
        + head_block
        + "</div>"
        + summary_shared_controls_panel_html(summary_group_id)
        + (
            "<div class='summary-shared-note'><strong>How to interpret:</strong> "
            "Each panel is one metric. One dot is one recording summary (subject x task x run); hover shows recording entities. "
            "Violin + box represent pooled recording distribution. "
            "Units: STD/PtP use amplitude units shown on each y-axis, PSD is mains relative amplitude, ECG/EOG are |r| magnitudes, and Muscle is score."
            + (" Head motion (recordings with continuous head localization): the largest "
               "distance of the head origin from where it started, the mean framewise "
               "displacement between consecutive seconds (MRIQC's measure), the share of "
               "seconds above the FD threshold, the largest rotation, and how far each "
               "recording's mean head position lies from the median of its subject's "
               "recordings (runs far apart need a head-position transformation before "
               "they are combined)." if head_block else "")
            + "</div>"
        )
        + "<h3>Pooled channel topomaps</h3>"
        + subtabs_html(f"summary-topo-main-{tab_token}", topo_tabs, level=2)
        + "</section>"
    )


def _build_cohort_overview_section(acc: ChTypeAccumulator, amplitude_unit: str, is_combined: bool) -> str:
    df = _run_rows_dataframe(acc.run_rows)
    token = "combined" if is_combined else ("grad" if "/m" in amplitude_unit else "mag")

    suffix = " (all channels)" if is_combined else ""
    amp_label = "all channels" if is_combined else amplitude_unit
    metric_specs = [
        ("std_upper_tail", f"STD upper tail ({amp_label})"),
        ("ptp_upper_tail", f"PtP upper tail ({amp_label})"),
        ("mains_ratio", "Mains relative amplitude"),
        ("ecg_p95_abs_corr", "ECG |r| upper tail"),
        ("eog_p95_abs_corr", "EOG |r| upper tail"),
        ("muscle_p95", "Muscle upper tail"),
    ]
    if df.empty:
        return (
            "<section><h2>Cohort QA overview</h2>"
            + _summary_table_html(acc)
            + "</section>"
        )

    overview_heatmap = plot_recording_metric_heatmap(df, metric_specs=metric_specs, title=f"Recording-by-metric cohort overview{suffix}")
    subject_matrix = plot_subject_metric_heatmap(df, f"Subject-by-metric normalized summary matrix{suffix} (raw values on hover)")
    ranking = plot_subject_ranking_table(df, "Subject ranking by robust summary footprint")

    heatmap_tabs = subtabs_html(
        f"cohort-heatmaps-{token}",
        [
            (
                "Recording-by-metric",
                _figure_block(
                    overview_heatmap,
                    (
                        "Rows are recordings and columns are metric summaries. "
                        "Color is robustly normalized for readability across mixed scales; hover reports the raw value in metric units."
                    ),
                ),
            ),
            (
                "Subject-by-metric",
                _figure_block(
                    subject_matrix,
                    (
                        "Rows are subjects and columns are metrics. "
                        "Color is normalized per metric to support cross-metric contrast; hover keeps raw summaries."
                    ),
                ),
            ),
        ],
        level=2,
    )
    profile_tabs = _epoch_profile_tabs(acc, df, token, suffix, amplitude_unit)

    return (
        "<section>"
        "<h2>Cohort QA overview</h2>"
        "<p>This section merges cohort metadata, ranking, normalized cohort maps, and top subject epoch footprints for integrated QA triage.</p>"
        + _summary_table_html(acc)
        + _figure_block(
            ranking,
            (
                "Rows are subjects ranked by robust aggregated summaries and recording count. "
                "Higher rank indicates larger relative burden across one or more metrics."
            ),
        )
        + "<h3>Cohort matrices</h3>"
        + heatmap_tabs
        + profile_tabs
        + "</section>"
    )


def _epoch_profile_tabs(acc: ChTypeAccumulator, df: pd.DataFrame, token: str, suffix: str,
                        amplitude_unit: str) -> str:
    """The cohort overview's top subject epoch profiles of STD and PtP, under
    their heading: those of the sections the page builds (nothing when
    neither is)."""
    specs = kept([("STD", acc.std_subject_profiles, "std_upper_tail"),
                  ("PtP", acc.ptp_subject_profiles, "ptp_upper_tail")], SECTION_OF)
    if not specs:
        return ""
    tabs = [(name, _figure_block(
        plot_subject_epoch_small_multiples(profiles, _subject_scores_from_df(df, column),
                                           f"Top subject epoch profiles ({name}){suffix}",
                                           y_label=f"{name} ({amplitude_unit})", top_n=12),
        f"Each panel is one subject, showing epoch-wise channel quantile bands for {name}. Panels are ordered "
        "by subject upper-tail summary.")) for name, profiles, column in specs]
    return "<h3>Top subject epoch profiles</h3>" + subtabs_html(f"cohort-profiles-{token}", tabs, level=2)


def _build_condition_effect_section(acc: ChTypeAccumulator, amplitude_unit: str, is_combined: bool) -> str:
    df = _run_rows_dataframe(acc.run_rows)
    if df.empty:
        return "<section><h2>QA metrics across tasks</h2><p>No task comparison is available.</p></section>"

    if "condition_label" not in df.columns or df["condition_label"].nunique() < 2:
        return "<section><h2>QA metrics across tasks</h2><p>Task comparison requires at least two task labels.</p></section>"

    suffix = " (all channels)" if is_combined else ""
    token = "combined" if is_combined else ("grad" if "/m" in amplitude_unit else "mag")

    def _variant_order(default_label: str) -> List[str]:
        base = ["Median", "Mean", "Upper tail"]
        return [default_label] + [lbl for lbl in base if lbl != default_label]

    metric_defs = [
        {
            "name": "STD",
            "default": "Median",
            "variants": {
                "Median": ("std_median", f"STD median ({amplitude_unit})"),
                "Mean": ("std_mean", f"STD mean ({amplitude_unit})"),
                "Upper tail": ("std_upper_tail", f"STD upper tail ({amplitude_unit})"),
            },
        },
        {
            "name": "PtP",
            "default": "Upper tail",
            "variants": {
                "Median": ("ptp_median", f"PtP median ({amplitude_unit})"),
                "Mean": ("ptp_mean", f"PtP mean ({amplitude_unit})"),
                "Upper tail": ("ptp_upper_tail", f"PtP upper tail ({amplitude_unit})"),
            },
        },
        {
            "name": "PSD mains ratio",
            "default": "Mean",
            "variants": {
                "Median": ("mains_ratio", "Mains relative amplitude"),
                "Mean": ("mains_ratio", "Mains relative amplitude"),
                "Upper tail": ("mains_harmonics_ratio", "Harmonics relative amplitude"),
            },
        },
        {
            "name": "ECG correlation",
            "default": "Mean",
            "variants": {
                "Median": ("ecg_mean_abs_corr", "ECG |r| median proxy"),
                "Mean": ("ecg_mean_abs_corr", "ECG |r| mean"),
                "Upper tail": ("ecg_p95_abs_corr", "ECG |r| upper tail"),
            },
        },
        {
            "name": "EOG correlation",
            "default": "Mean",
            "variants": {
                "Median": ("eog_mean_abs_corr", "EOG |r| median proxy"),
                "Mean": ("eog_mean_abs_corr", "EOG |r| mean"),
                "Upper tail": ("eog_p95_abs_corr", "EOG |r| upper tail"),
            },
        },
        {
            "name": "Muscle score",
            "default": "Median",
            "variants": {
                "Median": ("muscle_median", "Muscle median"),
                "Mean": ("muscle_mean", "Muscle mean"),
                "Upper tail": ("muscle_p95", "Muscle upper tail"),
            },
        },
    ]

    metric_tabs: List[Tuple[str, str]] = []
    for metric in kept(metric_defs, SECTION_OF, _name_of):
        metric_name = str(metric["name"])
        variants = metric["variants"]
        default = str(metric["default"])
        variant_tabs: List[Tuple[str, str]] = []
        for variant_label in _variant_order(default):
            col, y_label = variants.get(variant_label, ("", ""))
            fig = plot_condition_effect_single(
                df,
                metric_col=col,
                title=f"{metric_name} across tasks{suffix} [{variant_label}]",
                y_label=y_label,
            )
            interpretation = (
                f"Each thin line is one subject profile across task labels for the {variant_label.lower()} summary. "
                "The dark line is the cohort median profile across subjects. "
                "Consistent separation between task labels indicates a task-linked shift in this QA summary."
            )
            variant_tabs.append((variant_label, _figure_block(fig, interpretation)))
        metric_tabs.append(
            (
                metric_name,
                subtabs_html(
                    f"task-effect-{token}-{re.sub(r'[^a-z0-9]+', '-', metric_name.lower())}",
                    variant_tabs,
                    level=3,
                ),
            )
        )

    return (
        "<section>"
        "<h2>QA metrics across tasks</h2>"
        "<p>One tab per metric. Inside each metric, switch between median, mean, and upper-tail summaries to inspect how subject trajectories change across task labels.</p>"
        + subtabs_html(f"task-effects-main-{token}", metric_tabs, level=2)
        + "</section>"
    )


def _name_of(metric: dict) -> str:
    return metric["name"]


def _build_metric_details_section(acc: ChTypeAccumulator, amplitude_unit: str, is_combined: bool) -> str:
    suffix = " (all channels)" if is_combined else ""
    df = _run_rows_dataframe(acc.run_rows)
    tab_token = "combined" if is_combined else ("grad" if "/m" in amplitude_unit else "mag")

    VariantSpec = Tuple[str, Dict[str, List[float]], str]

    def _count_map_values(values_map: Dict[str, List[float]]) -> int:
        return int(sum(finite_values(vals).size for vals in values_map.values()))

    def _panel_counts_html(
        point_col: str,
        rec_values: Dict[str, List[float]],
        ch_values: Dict[str, List[float]],
        epoch_values: Dict[str, List[float]],
    ) -> str:
        if (point_col in df.columns) and (not df.empty):
            finite_mask = np.isfinite(pd.to_numeric(df[point_col], errors="coerce").to_numpy(dtype=float))
            dff = df.loc[finite_mask].copy()
        else:
            dff = df.copy()
        n_subjects = int(dff["subject"].nunique()) if ("subject" in dff.columns and not dff.empty) else 0
        n_runs = int(dff["run_key"].nunique()) if ("run_key" in dff.columns and not dff.empty) else 0
        n_channels = _count_map_values(ch_values)
        n_epochs = _count_map_values(epoch_values)
        n_recording_values = _count_map_values(rec_values)
        return (
            f"<strong>Counts:</strong> N subjects={n_subjects}, N recordings={n_runs}, "
            f"N recording values={n_recording_values}, N channels={n_channels}, N epochs={n_epochs}."
        )

    def _panel_subtitle(panel_label: str, formula_text: str, counts_html: str) -> str:
        return (
            "<div class='fig-note'>"
            f"<strong>{panel_label} summary definition:</strong> {formula_text}<br>"
            f"{counts_html}"
            "</div>"
        )

    def _variant_tabs(
        group_id: str,
        values_map: Dict[str, List[float]],
        point_col: str,
        variant_label: str,
        title_prefix: str,
        value_label: str,
    ) -> str:
        vals = _values_with_task_agnostic(values_map)
        if not vals:
            return "<p>No values are available for this variant.</p>"
        point_col_safe = point_col if point_col in df.columns else "__none__"
        box_raw = plot_box_with_subject_jitter(
            vals,
            df,
            point_col=point_col_safe,
            title=f"{title_prefix} - boxplot",
            y_title=value_label,
        )
        violin_density = plot_violin_with_subject_jitter(
            vals,
            df,
            point_col=point_col_safe,
            title=f"{title_prefix} - violin densities",
            y_title=value_label,
            show_density_ridge=True,
            spanmode="soft",
        )
        hist = plot_histogram_distribution(
            vals,
            title=f"{title_prefix} - histogram",
            x_title=value_label,
        )
        dens = plot_density_distribution(
            vals,
            title=f"{title_prefix} - density",
            x_title=value_label,
        )
        return subtabs_html(
            group_id,
            [
                (
                    "Boxplot",
                    _figure_block(
                        box_raw,
                        (
                            "Each box summarizes the pooled empirical spread for the selected group (median, quartiles, and whiskers). "
                            f"Jittered dots show one robust value per subject for the selected {variant_label.lower()} summary "
                            "(median over available runs). "
                            f"Units: {value_label}."
                        ),
                        normalized_variant=True,
                        norm_mode="y",
                    ),
                ),
                (
                    "Violin densities",
                    _figure_block(
                        violin_density,
                        (
                            "Density-smoothed violin variant of the same values. "
                            f"Jittered dots show one robust value per subject for the selected {variant_label.lower()} summary. "
                            f"Units: {value_label}."
                        ),
                        normalized_variant=True,
                        norm_mode="y",
                    ),
                ),
                (
                    "Histogram",
                    _figure_block(
                        hist,
                        f"Histogram variant of the same summary values. Units: {value_label}.",
                        normalized_variant=True,
                        norm_mode="x",
                    ),
                ),
                (
                    "Density",
                    _figure_block(
                        dens,
                        f"Kernel-density variant of the same summary values. Units: {value_label}.",
                        normalized_variant=True,
                        norm_mode="x",
                    ),
                ),
            ],
            level=4,
        )

    def _ordered_variant_specs(
        default_label: str,
        values_by_label: Dict[str, Dict[str, List[float]]],
        point_col_by_label: Dict[str, str],
    ) -> List[VariantSpec]:
        ordered = [default_label] + [label for label in ("Median", "Mean", "Upper tail") if label != default_label]
        specs: List[VariantSpec] = []
        for label in ordered:
            specs.append((label, values_by_label.get(label, {}), point_col_by_label.get(label, "")))
        return specs

    def _summary_variant_tabs(
        group_id: str,
        variants: List[VariantSpec],
        title_prefix: str,
        value_label: str,
    ) -> str:
        items: List[Tuple[str, str]] = []
        for idx, (variant_label, values_map, variant_point_col) in enumerate(variants):
            items.append(
                (
                    variant_label,
                    _variant_tabs(
                        f"{group_id}-variant-{idx}",
                        values_map,
                        point_col=variant_point_col,
                        variant_label=variant_label,
                        title_prefix=f"{title_prefix} [{variant_label}]",
                        value_label=value_label,
                    ),
                )
            )
        return subtabs_html(group_id, items, level=4)

    def _metric_panel(
        metric_name: str,
        rec_variants: List[VariantSpec],
        ch_variants: List[VariantSpec],
        epoch_variants: List[VariantSpec],
        unit_label: str,
        formula_a: str,
        formula_b: str,
        formula_c: str,
        heatmap_matrices_by_condition: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        heatmap_epoch_notes: Optional[Dict[str, str]] = None,
        topomap_payloads: Optional[Dict[str, TopomapPayload]] = None,
        fingerprint_spec: Optional[Tuple[str, str, str, str]] = None,
        heatmap_channels: Optional[Dict[str, List[str]]] = None,
    ) -> str:
        rec_default = rec_variants[0][1] if rec_variants else {}
        ch_default = ch_variants[0][1] if ch_variants else {}
        epoch_default = epoch_variants[0][1] if epoch_variants else {}
        point_col_default = rec_variants[0][2] if rec_variants else ""
        counts_html = _panel_counts_html(point_col_default, rec_default, ch_default, epoch_default)

        dist_tabs = subtabs_html(
            f"dist-{metric_name.lower()}-{tab_token}",
            [
                (
                    "A: Recording distributions",
                    _panel_subtitle("A", formula_a, counts_html)
                    + _summary_variant_tabs(
                        f"var-{metric_name.lower()}-a-{tab_token}",
                        rec_variants,
                        title_prefix=f"{metric_name} recording distribution{suffix}",
                        value_label=unit_label,
                    ),
                ),
                (
                    "B: Epochs per channel",
                    _panel_subtitle("B", formula_b, counts_html)
                    + _summary_variant_tabs(
                        f"var-{metric_name.lower()}-b-{tab_token}",
                        ch_variants,
                        title_prefix=f"{metric_name} epochs-per-channel distribution{suffix}",
                        value_label=unit_label,
                    ),
                ),
                (
                    "C: Channels per epoch",
                    _panel_subtitle("C", formula_c, counts_html)
                    + _summary_variant_tabs(
                        f"var-{metric_name.lower()}-c-{tab_token}",
                        epoch_variants,
                        title_prefix=f"{metric_name} channels-per-epoch distribution{suffix}",
                        value_label=unit_label,
                    ),
                ),
            ],
            level=3,
        )

        blocks = [f"<div class='metric-block'><h3>{metric_name}</h3>{dist_tabs}</div>"]

        if heatmap_matrices_by_condition:
            heatmap_figures = {
                cond: plot_heatmap_sorted_channels_windows(
                    variants,
                    title=f"{metric_name} channel-epoch map ({cond}){suffix}",
                    color_title=unit_label,
                    summary_mode=("upper_tail" if metric_name.lower().startswith("ptp") else "median"),
                    channel_names=(heatmap_channels or {}).get(cond),
                )
                for cond, variants in sorted(heatmap_matrices_by_condition.items())
            }
            blocks.append(
                "<h4>Channel x epoch maps</h4>"
                + _condition_figure_blocks(
                    heatmap_figures,
                    (
                        "Heatmap cell is one channel-by-epoch value. "
                        "Bottom buttons switch heatmap variant (median/mean/upper tail) and "
                        "independently switch top/right profile central summaries."
                    ),
                    interpretation_by_condition=heatmap_epoch_notes,
                    normalized_variant=True,
                    norm_mode="z",
                )
            )

        if topomap_payloads is not None:
            blocks.append(
                _topomap_blocks(
                    payloads_by_condition=topomap_payloads,
                    title_prefix=f"{metric_name} topographic footprint{suffix}",
                    color_title=unit_label,
                    interpretation=(
                        "Each point is a channel-level summary value. "
                        "For Elekta systems, overlapping triplets are visually spread so 1 magnetometer and 2 gradiometer values can be inspected."
                    ),
                    normalized_variant=True,
                )
            )

        if fingerprint_spec is not None:
            x_col, y_col, x_label, y_label = fingerprint_spec
            fingerprint = plot_run_fingerprint_scatter(
                df,
                x_col=x_col,
                y_col=y_col,
                title=f"Recording fingerprint ({metric_name}){suffix}",
                x_label=x_label,
                y_label=y_label,
            )
            blocks.append(
                _figure_block(
                    fingerprint,
                    (
                        "Each point is one recording (subject x task x run). "
                        "X and Y summarize central and upper-tail dimensions for this metric to expose recording-level spread."
                    ),
                )
            )

        return "".join(blocks)

    def _std_panel() -> str:
        std_heatmap_by_condition = acc.std_heatmap_variants_by_condition
        std_heatmap_epoch_notes = _epoch_consistency_notes(acc.std_epochs_by_condition)
        return _metric_panel(
            metric_name="STD",
            rec_variants=_ordered_variant_specs(
                "Median",
                {
                    "Median": _run_values_by_condition(df, "std_median"),
                    "Mean": _run_values_by_condition(df, "std_mean"),
                    "Upper tail": _run_values_by_condition(df, "std_upper_tail"),
                },
                {"Median": "std_median", "Mean": "std_mean", "Upper tail": "std_upper_tail"},
            ),
            ch_variants=_ordered_variant_specs(
                "Median",
                {
                    "Median": acc.std_dist_by_condition,
                    "Mean": acc.std_dist_mean_by_condition,
                    "Upper tail": acc.std_dist_upper_by_condition,
                },
                {"Median": "std_median", "Mean": "std_mean", "Upper tail": "std_upper_tail"},
            ),
            epoch_variants=_ordered_variant_specs(
                "Median",
                {
                    "Median": _epoch_values_from_profiles(acc.std_window_profiles_by_condition, field="q50"),
                    "Mean": _epoch_values_from_profiles(acc.std_window_profiles_by_condition, field="mean"),
                    "Upper tail": _epoch_values_from_profiles(acc.std_window_profiles_by_condition, field="q95"),
                },
                {"Median": "std_median", "Mean": "std_mean", "Upper tail": "std_upper_tail"},
            ),
            unit_label=f"STD ({amplitude_unit})",
            formula_a="Median: median_c(median_t STD[c,t]); Mean: mean_c(mean_t STD[c,t]); Upper tail: q95_c(q95_t STD[c,t]).",
            formula_b="Median: median_t STD[c,t] per channel c; Mean: mean_t STD[c,t] per channel c; Upper tail: q95_t STD[c,t] per channel c.",
            formula_c="Median: median_c STD[c,t] per epoch t; Mean: mean_c STD[c,t] per epoch t; Upper tail: q95_c STD[c,t] per epoch t.",
            heatmap_matrices_by_condition=std_heatmap_by_condition,
            heatmap_epoch_notes=std_heatmap_epoch_notes,
            topomap_payloads=acc.std_topomap_by_condition,
            heatmap_channels=acc.std_channels_by_condition,
            fingerprint_spec=(
                "std_median",
                "std_upper_tail",
                f"Median channel STD per recording ({amplitude_unit})",
                f"Upper-tail channel STD per recording ({amplitude_unit})",
            ),
        )

    def _ptp_panel() -> str:
        ptp_heatmap_by_condition = acc.ptp_heatmap_variants_by_condition
        ptp_heatmap_epoch_notes = _epoch_consistency_notes(acc.ptp_epochs_by_condition)
        return _metric_panel(
            metric_name="PtP",
            rec_variants=_ordered_variant_specs(
                "Upper tail",
                {
                    "Median": _run_values_by_condition(df, "ptp_median"),
                    "Mean": _run_values_by_condition(df, "ptp_mean"),
                    "Upper tail": _run_values_by_condition(df, "ptp_upper_tail"),
                },
                {"Median": "ptp_median", "Mean": "ptp_mean", "Upper tail": "ptp_upper_tail"},
            ),
            ch_variants=_ordered_variant_specs(
                "Upper tail",
                {
                    "Median": acc.ptp_dist_by_condition,
                    "Mean": acc.ptp_dist_mean_by_condition,
                    "Upper tail": acc.ptp_dist_upper_by_condition,
                },
                {"Median": "ptp_median", "Mean": "ptp_mean", "Upper tail": "ptp_upper_tail"},
            ),
            epoch_variants=_ordered_variant_specs(
                "Upper tail",
                {
                    "Median": _epoch_values_from_profiles(acc.ptp_window_profiles_by_condition, field="q50"),
                    "Mean": _epoch_values_from_profiles(acc.ptp_window_profiles_by_condition, field="mean"),
                    "Upper tail": _epoch_values_from_profiles(acc.ptp_window_profiles_by_condition, field="q95"),
                },
                {"Median": "ptp_median", "Mean": "ptp_mean", "Upper tail": "ptp_upper_tail"},
            ),
            unit_label=f"PtP ({amplitude_unit})",
            formula_a="Upper tail (default): q95_c(q99_t PtP[c,t]); Mean: mean_c(mean_t PtP[c,t]); Median: median_c(q95_t PtP[c,t]).",
            formula_b="Upper tail (default): q99_t PtP[c,t] per channel c; Mean: mean_t PtP[c,t] per channel c; Median: stored central channel summary per c.",
            formula_c="Upper tail (default): q95_c PtP[c,t] per epoch t; Mean: mean_c PtP[c,t] per epoch t; Median: median_c PtP[c,t] per epoch t.",
            heatmap_matrices_by_condition=ptp_heatmap_by_condition,
            heatmap_epoch_notes=ptp_heatmap_epoch_notes,
            topomap_payloads=acc.ptp_topomap_by_condition,
            heatmap_channels=acc.ptp_channels_by_condition,
            fingerprint_spec=(
                "ptp_median",
                "ptp_upper_tail",
                f"Median channel PtP per recording ({amplitude_unit})",
                f"Upper-tail channel PtP per recording ({amplitude_unit})",
            ),
        )

    def _psd_panel() -> str:
        return _metric_panel(
            metric_name="PSD mains ratio",
            rec_variants=_ordered_variant_specs(
                "Mean",
                {
                    "Median": _run_values_by_condition(df, "mains_ratio"),
                    "Mean": _run_values_by_condition(df, "mains_ratio"),
                    "Upper tail": _run_values_by_condition(df, "mains_harmonics_ratio"),
                },
                {"Median": "mains_ratio", "Mean": "mains_ratio", "Upper tail": "mains_harmonics_ratio"},
            ),
            ch_variants=_ordered_variant_specs(
                "Mean",
                {
                    "Median": acc.psd_ratio_by_condition,
                    "Mean": acc.psd_ratio_by_condition,
                    "Upper tail": acc.psd_harmonics_ratio_by_condition,
                },
                {"Median": "mains_ratio", "Mean": "mains_ratio", "Upper tail": "mains_harmonics_ratio"},
            ),
            epoch_variants=_ordered_variant_specs("Mean", {"Median": {}, "Mean": {}, "Upper tail": {}}, {"Median": "mains_ratio", "Mean": "mains_ratio", "Upper tail": "mains_harmonics_ratio"}),
            unit_label="Relative amplitude (unitless)",
            formula_a="Mean/Median: mean_c mains_ratio[c]; Upper tail: mean_c harmonics_ratio[c].",
            formula_b="Mean/Median: mains_ratio[c] per channel c; Upper tail: harmonics_ratio[c] per channel c.",
            formula_c="Not available: epoch-wise PSD summaries are not stored in run derivatives.",
            topomap_payloads=acc.psd_topomap_by_condition,
            fingerprint_spec=(
                "mains_ratio",
                "mains_harmonics_ratio",
                "Mains relative amplitude per recording",
                "Harmonics relative amplitude per recording",
            ),
        ) + _condition_figure_blocks(
            {
                cond: plot_psd_median_band(_aggregate_psd_profiles(profiles), title=f"PSD profile ({cond})")
                for cond, profiles in sorted(acc.psd_profiles_by_condition.items())
            },
            "Line and quantile bands summarize channel PSD profiles by task (frequency in Hz).",
            normalized_variant=True,
            norm_mode="y",
        )

    def _ecg_panel() -> str:
        return _metric_panel(
            metric_name="ECG correlation",
            rec_variants=_ordered_variant_specs(
                "Mean",
                {
                    "Median": _run_values_by_condition(df, "ecg_mean_abs_corr"),
                    "Mean": _run_values_by_condition(df, "ecg_mean_abs_corr"),
                    "Upper tail": _run_values_by_condition(df, "ecg_p95_abs_corr"),
                },
                {"Median": "ecg_mean_abs_corr", "Mean": "ecg_mean_abs_corr", "Upper tail": "ecg_p95_abs_corr"},
            ),
            ch_variants=_ordered_variant_specs(
                "Mean",
                {
                    "Median": acc.ecg_corr_by_condition,
                    "Mean": acc.ecg_corr_by_condition,
                    "Upper tail": acc.ecg_corr_by_condition,
                },
                {"Median": "ecg_mean_abs_corr", "Mean": "ecg_mean_abs_corr", "Upper tail": "ecg_p95_abs_corr"},
            ),
            epoch_variants=_ordered_variant_specs("Mean", {"Median": {}, "Mean": {}, "Upper tail": {}}, {"Median": "ecg_mean_abs_corr", "Mean": "ecg_mean_abs_corr", "Upper tail": "ecg_p95_abs_corr"}),
            unit_label="|r| (unitless)",
            formula_a="Mean/Median: mean_c |r[c]|; Upper tail: q95_c |r[c]|.",
            formula_b="Channel values are |r[c]|. Median and mean variants coincide with stored channel-level magnitudes.",
            formula_c="Not available: epoch-wise ECG channel summaries are not stored in run derivatives.",
            topomap_payloads=acc.ecg_topomap_by_condition,
            fingerprint_spec=(
                "ecg_mean_abs_corr",
                "ecg_p95_abs_corr",
                "Mean |ECG correlation| per recording",
                "Upper-tail |ECG correlation| per recording",
            ),
        )

    def _eog_panel() -> str:
        return _metric_panel(
            metric_name="EOG correlation",
            rec_variants=_ordered_variant_specs(
                "Mean",
                {
                    "Median": _run_values_by_condition(df, "eog_mean_abs_corr"),
                    "Mean": _run_values_by_condition(df, "eog_mean_abs_corr"),
                    "Upper tail": _run_values_by_condition(df, "eog_p95_abs_corr"),
                },
                {"Median": "eog_mean_abs_corr", "Mean": "eog_mean_abs_corr", "Upper tail": "eog_p95_abs_corr"},
            ),
            ch_variants=_ordered_variant_specs(
                "Mean",
                {
                    "Median": acc.eog_corr_by_condition,
                    "Mean": acc.eog_corr_by_condition,
                    "Upper tail": acc.eog_corr_by_condition,
                },
                {"Median": "eog_mean_abs_corr", "Mean": "eog_mean_abs_corr", "Upper tail": "eog_p95_abs_corr"},
            ),
            epoch_variants=_ordered_variant_specs("Mean", {"Median": {}, "Mean": {}, "Upper tail": {}}, {"Median": "eog_mean_abs_corr", "Mean": "eog_mean_abs_corr", "Upper tail": "eog_p95_abs_corr"}),
            unit_label="|r| (unitless)",
            formula_a="Mean/Median: mean_c |r[c]|; Upper tail: q95_c |r[c]|.",
            formula_b="Channel values are |r[c]|. Median and mean variants coincide with stored channel-level magnitudes.",
            formula_c="Not available: epoch-wise EOG channel summaries are not stored in run derivatives.",
            topomap_payloads=acc.eog_topomap_by_condition,
            fingerprint_spec=(
                "eog_mean_abs_corr",
                "eog_p95_abs_corr",
                "Mean |EOG correlation| per recording",
                "Upper-tail |EOG correlation| per recording",
            ),
        )

    def _muscle_panel() -> str:
        muscle_epoch_profiles = muscle_second_profiles(acc)
        return _metric_panel(
            metric_name="Muscle score",
            rec_variants=_ordered_variant_specs(
                "Median",
                {
                    "Median": _run_values_by_condition(df, "muscle_median"),
                    "Mean": _run_values_by_condition(df, "muscle_mean"),
                    "Upper tail": _run_values_by_condition(df, "muscle_p95"),
                },
                {"Median": "muscle_median", "Mean": "muscle_mean", "Upper tail": "muscle_p95"},
            ),
            ch_variants=_ordered_variant_specs(
                "Median",
                {
                    "Median": _run_values_by_condition(df, "muscle_median"),
                    "Mean": _run_values_by_condition(df, "muscle_mean"),
                    "Upper tail": _run_values_by_condition(df, "muscle_p95"),
                },
                {"Median": "muscle_median", "Mean": "muscle_mean", "Upper tail": "muscle_p95"},
            ),
            epoch_variants=_ordered_variant_specs(
                "Median",
                {
                    "Median": _epoch_values_from_profiles(muscle_epoch_profiles, field="q50"),
                    "Mean": _epoch_values_from_profiles(muscle_epoch_profiles, field="mean"),
                    "Upper tail": _epoch_values_from_profiles(muscle_epoch_profiles, field="q95"),
                },
                {"Median": "muscle_median", "Mean": "muscle_mean", "Upper tail": "muscle_p95"},
            ),
            unit_label="Muscle score (z-score)",
            formula_a="Median: median_t score[t] per run; Mean: mean_t score[t] per run; Upper tail: q95_t score[t] per run.",
            formula_b="Stored run-level summaries are reused (single channel-agnostic muscle score sequence per run).",
            formula_c=("Values are each second's highest score, max over t in second s of score[t], per run; "
                       "Median/Mean/Upper tail are computed across the pooled seconds."),
            fingerprint_spec=(
                "muscle_median",
                "muscle_p95",
                "Median muscle score per recording",
                "Upper-tail muscle score per recording",
            ),
        ) + _condition_figure_blocks(
            {
                cond: plot_quantile_band_timecourse(
                    profile,
                    title=f"Muscle score envelope per second ({cond})",
                    x_title=MUSCLE_SECOND_AXIS,
                    y_title="Muscle score (z-score)",
                )
                for cond, profile in sorted(acc.muscle_profile_by_condition.items())
            },
            ("Muscle score per second by task: median and quantile bands over recordings of each "
             "second's highest z-score, recordings lined up by time."),
            normalized_variant=True,
            norm_mode="y",
        )

    panels = kept([("STD", _std_panel), ("PtP", _ptp_panel), ("PSD", _psd_panel), ("ECG", _ecg_panel),
                   ("EOG", _eog_panel), ("Muscle", _muscle_panel)], SECTION_OF)
    return metric_details_section_html(
        f"metric-main-{tab_token}",
        [(label, panel()) for label, panel in panels],
        "Each metric has three distribution panels (A/B/C), summary variants (default metric summary first, then the two alternatives), and recording fingerprint scatter for recording-level spread. STD and PtP also include channel-epoch heatmap variants.",
    )


def metric_details_section_html(group_id: str, panels: Sequence[Tuple[str, str]], intro: str) -> str:
    """The "QA metrics details" section: ``intro``, then one sub-tab per
    metric (``panels``: (metric, panel) pairs of STD, PtP, PSD, ECG, EOG,
    Muscle, in that order, those of the sections the page builds)."""
    metric_tabs = subtabs_html(group_id, list(panels), level=2)
    return (
        "<section>"
        "<h2>QA metrics details</h2>"
        f"<p>{intro}</p>"
        + metric_tabs
        + "</section>"
    )


def _build_subject_drilldown_section(acc: ChTypeAccumulator, amplitude_unit: str) -> str:
    df = _run_rows_dataframe(acc.run_rows)
    if df.empty:
        return "<section><h2>Subject Drill-down</h2><p>No subject-aware details are available.</p></section>"

    std_scatter = plot_run_fingerprint_scatter(
        df,
        "std_median",
        "std_upper_tail",
        "Recording fingerprint (STD)",
        f"Median channel STD per recording ({amplitude_unit})",
        f"Upper-tail channel STD per recording ({amplitude_unit})",
    )
    ptp_scatter = plot_run_fingerprint_scatter(
        df,
        "ptp_median",
        "ptp_upper_tail",
        "Recording fingerprint (PtP)",
        f"Median channel PtP per recording ({amplitude_unit})",
        f"Upper-tail channel PtP per recording ({amplitude_unit})",
    )
    mains_scatter = plot_run_fingerprint_scatter(
        df,
        "mains_ratio",
        "mains_harmonics_ratio",
        "Recording fingerprint (PSD mains/harmonics)",
        "Mains relative amplitude",
        "Harmonics relative amplitude",
    )
    ecg_scatter = plot_run_fingerprint_scatter(
        df,
        "ecg_mean_abs_corr",
        "ecg_p95_abs_corr",
        "Recording fingerprint (ECG)",
        "Mean |ECG correlation| per recording",
        "p95 |ECG correlation| per recording",
    )
    eog_scatter = plot_run_fingerprint_scatter(
        df,
        "eog_mean_abs_corr",
        "eog_p95_abs_corr",
        "Recording fingerprint (EOG)",
        "Mean |EOG correlation| per recording",
        "p95 |EOG correlation| per recording",
    )
    muscle_scatter = plot_run_fingerprint_scatter(
        df,
        "muscle_median",
        "muscle_p95",
        "Recording fingerprint (Muscle)",
        "Median muscle score per recording",
        "p95 muscle score per recording",
    )
    metric_heatmap = plot_subject_metric_heatmap(df, "Subject-by-metric normalized summary matrix (raw values on hover)")
    std_profiles = plot_subject_epoch_small_multiples(
        acc.std_subject_profiles,
        _subject_scores_from_df(df, "std_upper_tail"),
        "Subject epoch profiles (STD, top 12 by upper-tail summary)",
        y_label=f"STD ({amplitude_unit})",
        top_n=12,
    )
    ptp_profiles = plot_subject_epoch_small_multiples(
        acc.ptp_subject_profiles,
        _subject_scores_from_df(df, "ptp_upper_tail"),
        "Subject epoch profiles (PtP, top 12 by upper-tail summary)",
        y_label=f"PtP ({amplitude_unit})",
        top_n=12,
    )

    return (
        "<section>"
        "<h2>Subject Drill-down</h2>"
        "<p>These plots isolate recording and subject fingerprints after cohort-level triage.</p>"
        + _figure_block(
            std_scatter,
            "Each point is one recording. X is central summary and Y is upper-tail summary for STD.",
        )
        + _figure_block(
            ptp_scatter,
            "Each point is one recording. X is central summary and Y is upper-tail summary for PtP.",
        )
        + _figure_block(
            mains_scatter,
            "Each point is one recording. Axes summarize mains and harmonics relative amplitude.",
        )
        + _figure_block(
            ecg_scatter,
            "Each point is one recording. Axes summarize central and upper-tail ECG correlation magnitude.",
        )
        + _figure_block(
            eog_scatter,
            "Each point is one recording. Axes summarize central and upper-tail EOG correlation magnitude.",
        )
        + _figure_block(
            muscle_scatter,
            "Each point is one recording. Axes summarize central and upper-tail muscle score burden.",
        )
        + _figure_block(
            metric_heatmap,
            "Rows are subjects; columns are metrics; color is normalized for readability and hover shows raw metric summaries.",
        )
        + _figure_block(
            std_profiles,
            "Each panel shows one subject. Line and bands summarize channel quantiles across epochs (STD).",
        )
        + _figure_block(
            ptp_profiles,
            "Each panel shows one subject. Line and bands summarize channel quantiles across epochs (PtP).",
        )
        + "</section>"
    )


def _build_statistical_appendix_section(acc: ChTypeAccumulator, amplitude_unit: str, is_combined: bool) -> str:
    suffix = " (all channels)" if is_combined else ""
    specs = kept([
        ("STD", acc.std_dist_by_condition, f"STD ECDF{suffix}", f"STD ({amplitude_unit})",
         "Cumulative distribution of channel-level STD summaries."),
        ("PtP", acc.ptp_dist_by_condition, f"PtP ECDF{suffix}", f"PtP ({amplitude_unit})",
         "Cumulative distribution of channel-level PtP summaries."),
        ("PSD", acc.psd_ratio_by_condition, "Mains relative amplitude ECDF", "Mains ratio",
         "Cumulative distribution of mains relative amplitude summaries."),
        ("ECG", acc.ecg_corr_by_condition, "ECG |r| ECDF", "|r|",
         "Cumulative distribution of ECG correlation magnitude summaries."),
        ("EOG", acc.eog_corr_by_condition, "EOG |r| ECDF", "|r|",
         "Cumulative distribution of EOG correlation magnitude summaries."),
        ("Muscle", acc.muscle_scalar_by_condition, "Muscle score ECDF", "Muscle score",
         "Cumulative distribution of recording-level muscle summaries."),
    ], SECTION_OF)

    return (
        "<section>"
        "<h2>Cumulative distributions</h2>"
        "<p>Supplementary distribution views for readers who prefer cumulative representations.</p>"
        + "".join(_figure_block(_make_ecdf_figure(values, title, x_title), text)
                  for _name, values, title, x_title, text in specs)
        + "</section>"
    )


def gradiometer_unit(units: set) -> str:
    """How the reports name the units of gradiometer values whose recordings
    hold ``units`` (DatasetRecordings' ``units``): fT/cm for planar
    gradiometers (MEGIN), fT for axial ones (CTF, 4D, KIT), both said when a
    report holds both."""
    found = {str(u) for u in units}
    if found == {"fT"}:
        return "femtoTesla (fT)"
    if "fT" in found:
        return "fT/cm for planar and fT for axial gradiometers"
    return "femtoTesla/cm (fT/cm)"


def _build_tab_content(tab_name: str, acc: ChTypeAccumulator, is_combined: bool) -> str:
    tab_token = re.sub(r"[^a-z0-9]+", "-", tab_name.lower())
    if is_combined:
        amplitude_unit = "mixed fT-based MEG units (all channels)"
    elif tab_name.upper() == "MAG":
        amplitude_unit = "femtoTesla (fT)"
    elif tab_name.upper() == "EEG":
        amplitude_unit = "microVolts (µV)"
    else:
        amplitude_unit = gradiometer_unit(acc.amplitude_units)

    combined_notice = ""
    if is_combined:
        df = _run_rows_dataframe(acc.run_rows)
        mag_rows = int(df.loc[df["channel_type"] == "mag", "run_key"].nunique()) if (not df.empty and "channel_type" in df.columns and "run_key" in df.columns) else 0
        grad_rows = int(df.loc[df["channel_type"] == "grad", "run_key"].nunique()) if (not df.empty and "channel_type" in df.columns and "run_key" in df.columns) else 0
        n_subjects = int(df["subject"].nunique()) if (not df.empty and "subject" in df.columns) else 0
        combined_notice = (
            "<section>"
            "<h2>Combined Channel-Type Context</h2>"
            f"<p><strong>Per-type run counts:</strong> MAG={mag_rows}, GRAD={grad_rows}; <strong>N subjects:</strong> {n_subjects}.</p>"
            "<p><strong>Unit warning:</strong> The combined tab is cumulative across channel types (MAG + GRAD). "
            "Amplitude metrics therefore mix fT and fT/cm footprints. Use MAG and GRAD tabs for strict unit-specific interpretation.</p>"
            "</section>"
        )

    sections = [
        (
            "Summary distributions",
            _build_summary_distributions_section(
                acc,
                amplitude_unit=amplitude_unit,
                is_combined=is_combined,
                tab_token=tab_token,
            ),
        ),
        ("Cohort QA overview", _build_cohort_overview_section(acc, amplitude_unit=amplitude_unit, is_combined=is_combined)),
        ("QA metrics across tasks", _build_condition_effect_section(acc, amplitude_unit=amplitude_unit, is_combined=is_combined)),
        ("QA metrics details", _build_metric_details_section(acc, amplitude_unit=amplitude_unit, is_combined=is_combined)),
        ("Cumulative distributions", _build_statistical_appendix_section(acc, amplitude_unit=amplitude_unit, is_combined=is_combined)),
    ]

    sections += _provenance_sections(acc)

    group_id = f"main-{re.sub(r'[^a-z0-9]+', '-', tab_name.lower())}"
    return combined_notice + subtabs_html(group_id, sections, level=1)


def _provenance_sections(acc: ChTypeAccumulator) -> List[Tuple[str, str]]:
    """The tab's ECG/EOG signal provenance sub-tab: how many recordings used a
    real channel, an MNE reconstruction, or a plugin's synthetic component
    (e.g. MEGnet's). The calculation module records this per recording;
    without surfacing it here a plugin's contribution is invisible above the
    single-recording report. None when it has nothing to show, or when the
    page builds neither ECG nor EOG (it belongs to both)."""
    if not builds(PROVENANCE):
        return []
    try:
        prov_html = _reference_provenance_html(_run_rows_dataframe(acc.run_rows))
    except Exception:
        prov_html = ""
    return [("ECG/EOG signal provenance", prov_html)] if prov_html else []


def _build_report_html(
    dataset_name: str,
    tab_accumulators: Dict[str, ChTypeAccumulator],
    settings_snapshot: dict,
    provenance: str = "",
    report_options: ReportOptions = ReportOptions(),
    n_jobs: int = 1,
) -> str:
    """Compose the self-contained HTML report (tabs + plots + client JS).
    ``provenance``: the sentence saying the recordings were computed by
    different MEEGqc versions or settings (:func:`meg_qc.summaries.provenance_note`);
    ``report_options``: how it is built (:mod:`meg_qc.plotting.report_options`:
    ``values_once``, :mod:`meg_qc.plotting.shared_values`; ``sections``,
    :data:`SECTION_OF`; a page built with any option not its default says so
    under its header; ``tabs_side_by_side``, its top tabs built side by side,
    at most ``n_jobs`` at a time: :mod:`meg_qc.plotting.tab_processes`)."""
    from meg_qc.plotting.universal_plots import build_settings_tab_html, SETTINGS_TAB_CSS as settings_css
    values_once = report_options.values_once
    start_page(options=report_options)
    generated = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    version = getattr(meg_qc, "__version__", "unknown")
    tab_order = ["Combined (mag+grad)", "MAG", "GRAD", "EEG"]
    available_tabs = [tab for tab in tab_order if tab in tab_accumulators and tab_accumulators[tab].run_count > 0]
    if not available_tabs:
        available_tabs = [tab for tab in tab_order if tab in tab_accumulators]

    tab_buttons = []
    tab_divs = []
    contents = tab_contents(_build_tab_content,
                            [(tab, tab_accumulators[tab], tab == "Combined (mag+grad)") for tab in available_tabs],
                            workers_for(report_options, n_jobs, len(available_tabs)))
    for idx, (tab, content) in enumerate(zip(available_tabs, contents)):
        tab_id = f"tab-{idx}"
        active_class = " active" if idx == 0 else ""
        tab_buttons.append(f"<button class='tab-btn{active_class}' data-target='{tab_id}'>{tab}</button>")
        tab_divs.append(f"<div id='{tab_id}' class='tab-content{active_class}'>{content}</div>")

    # Dedicated Settings tab (snapshot + machine-readable input subsection),
    # mirroring the subject report's layout.
    settings_tab_id = f"tab-{len(available_tabs)}"
    settings_content = build_settings_tab_html(
        [(None, settings_snapshot)],
        intro="The QA-safe parameters used to compute this report.",
        machine_readable_rows=_machine_readable_rows(tab_accumulators),
        machine_readable_intro="The dataset's and its recordings' summaries this report was drawn from.",
    )
    tab_buttons.append(f"<button class='tab-btn' data-target='{settings_tab_id}'>Settings</button>")
    tab_divs.append(f"<div id='{settings_tab_id}' class='tab-content'>{settings_content}</div>")

    lazy_payload_scripts = payload_script_tags_html()
    help_css, help_js = figure_help.page_css(), figure_help.page_js()

    return f"""
{HTML_HEAD_START}
  <title>QA dataset report {dataset_name}</title>
  {plotly_js_html()}
{PAGE_CSS}
{TABLE_CSS}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 12px;
    }}
{SUMMARY_GRID_CSS}
    .tile {{
      border: 1px solid #d9e7f8;
      border-radius: 10px;
      padding: 10px;
      background: #fbfdff;
    }}
{styles_end_and_loading_html(settings_css, _PLOT_SETTINGS_CSS + help_css, _PLOT_SETTINGS_HTML)}
          <h1>MEEGqc QA dataset report: {dataset_name}</h1>
          <p><strong>Generated:</strong> {generated}</p>
          <p><strong>MEEGqc version:</strong> {version}</p>
          <p><strong>Epoch label:</strong> epochs</p>
        </div>
      </div>
      {_provenance_html(provenance)}{note_html(report_options, SECTION_OF.values())}<p><strong>Important:</strong> Cohort QA overview combines global cohort footprints and subject-aware summaries; metric-level panels preserve recording identity in hover text.</p>
{REPORT_TOOLS_HTML}
{tab_row_html("".join(tab_buttons))}
      {"".join(tab_divs)}
{BODY_END_HTML}
  {lazy_payload_scripts}
{script_start_js(values_once)}
      // Top-level tab activation and responsive plot resizing.
{PAGE_SCRIPT_VARIABLES_JS}

      function getPayloadFromScript(payloadId) {{
        if (!payloadId) {{
          return null;
        }}
        if (lazyPayloadCache[payloadId]) {{
          return lazyPayloadCache[payloadId];
        }}
        const payloadEl = document.getElementById(payloadId);
        if (!payloadEl || !payloadEl.textContent) {{
          return null;
        }}
        try {{
          const payload = withPlotTemplate(JSON.parse(payloadEl.textContent));
          lazyPayloadCache[payloadId] = payload;
          // Release parsed JSON text from DOM memory after first use.
          payloadEl.textContent = '';
          if (payloadEl.parentNode) {{
            payloadEl.parentNode.removeChild(payloadEl);
          }}
          return payload;
        }} catch (err) {{
          return null;
        }}
      }}
{HIDE_LOADING_JS}
{PLOTLY_CONTROL_ACTION_JS}
{EXTERNAL_CONTROLS_JS}
      function applySummaryState(groupId, scopeRoot) {{
{SUMMARY_STATE_JS}
      }}

      function bindSummarySharedControls(scopeRoot) {{
        const scope = scopeRoot || document;
        const panels = Array.from(scope.querySelectorAll('.summary-shared-controls'));
        panels.forEach((panel) => {{
          if (panel.dataset.bound === '1') return;
          panel.dataset.bound = '1';
          const groupId = panel.dataset.summaryGroup;
          if (!groupId) return;
          if (!summaryStyleState[groupId]) {{
            summaryStyleState[groupId] = {{line: 4, dot: 4, axis: 4, dotvis: 1, disp: 1}};
          }}
          Array.from(panel.querySelectorAll('.plot-control-btn[data-summary-kind]')).forEach((btn) => {{
            btn.addEventListener('click', () => {{
{SUMMARY_BUTTON_JS}
              applySummaryState(groupId, scope);
            }});
          }});
          applySummaryState(groupId, scope);
          if (typeof __psRegisterSharedBar === 'function') {{ __psRegisterSharedBar(panel); }}
        }});
      }}

{LAZY_RENDER_JS}
{_PLOT_SETTINGS_JS}
{GRID_TOGGLE_JS}
{TAB_ACTIVATE_JS}
      buttons.forEach(btn => {{
        btn.addEventListener('click', () => activate(btn.dataset.target));
      }});
      if (buttons.length > 0) {{
        activate(buttons[0].dataset.target);
      }}
      if (gridToggleBtn) {{
        updateGridButtonState();
        gridToggleBtn.addEventListener('click', () => {{
          gridsVisible = !gridsVisible;
          applyGridState(gridsVisible, document);
          updateGridButtonState();
        }});
      }}
{SUBTAB_JS}
{SUBTAB_START_JS}
      // Per-figure raw/normalized toggles.
{FIGURE_VARIANT_JS}
      Array.from(document.querySelectorAll('.fig-switch')).forEach((sw) => {{
        const toggleId = sw.dataset.figToggle;
        Array.from(sw.querySelectorAll('.fig-switch-btn')).forEach((btn) => {{
          btn.addEventListener('click', () => activateFigVariant(toggleId, btn.dataset.target));
        }});
        const first = sw.querySelector('.fig-switch-btn');
        if (first) activateFigVariant(toggleId, first.dataset.target);
      }});
{RESIZE_AND_OPEN_JS}{help_js}
    }})();
  </script>
</body>
</html>
"""


def plugin_agreement_summary(df: pd.DataFrame) -> List[Tuple[str, str, int, float, float, float]]:
    """``(source, kind, recordings, median precision, median recall, lowest
    recall)`` over the recordings where a plugin's events could be compared
    with the recording's own reference."""
    if df is None or df.empty or "plugin_agreement" not in df.columns:
        return []
    base = df.drop_duplicates(subset=["run_key"]) if "run_key" in df.columns else df
    values: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    for text in base["plugin_agreement"].fillna("").astype(str):
        for item in filter(None, text.split(";")):
            try:
                source, kind, prec, rec = item.split(":")
                values[(source, kind)].append((float(prec), float(rec)))
            except ValueError:
                continue
    out = []
    for (source, kind), pairs in sorted(values.items()):
        arr = np.asarray(pairs, dtype=float)
        out.append((source, kind, len(pairs), float(np.median(arr[:, 0])),
                    float(np.median(arr[:, 1])), float(np.min(arr[:, 1]))))
    return out


#: The report's modules (the "Missingness per module" table), by the metric
#: a recording's Summary names (meg_qc.summaries.METRICS).
_MODULE_OF = dict(zip(METRICS, MODULES))
#: The x axis of the muscle profiles: the seconds of each recording's
#: analyzed signal (the muscle scores' time 0 is its start, after any crop).
MUSCLE_SECOND_AXIS = "Seconds from the start of the analyzed signal"
#: The text fields of a recording's row whose empty value a summary table
#: writes n/a (the others are n/a when not known).
_EMPTY_WHEN_NA = ("ecg_signal_source_label", "eog_signal_source_label", "plugin_references",
                  "plugin_agreement")
#: Each topography's per-channel value in DatasetChannels, by the
#: accumulator's prefix.
_TOPOMAP_VALUES = (("std", "std_median"), ("ptp", "ptp_q95"), ("psd", "mains_ratio"),
                   ("ecg", "ecg_abs_r"), ("eog", "eog_abs_r"))


def _normalize_n_jobs(n_jobs: int) -> int:
    try:
        n_jobs = int(n_jobs)
    except Exception as exc:
        raise ValueError(f"n_jobs must be an integer, got {n_jobs!r}") from exc
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be 0. Use 1 for sequential or -1 for all cores.")
    return n_jobs


def _condition_of_task(task) -> str:
    """What the report groups by (``condition_label``): the task, or "all
    recordings" for recordings without one (a summary table's task n/a, a
    matrix's empty task)."""
    task = str(task)
    return task if task not in ("", "n/a") else "all recordings"


def _run_row(row: Dict[str, object]) -> RunMetricRow:
    """A recording's row (:class:`meg_qc.summaries.RunMetricRow`) from its
    DatasetRecordings row: the values as the reports computed them."""
    values = {name: row[name] for name in RunMetricRow.__dataclass_fields__}
    for name in _EMPTY_WHEN_NA:
        if values[name] == "n/a":
            values[name] = ""
    return RunMetricRow(**values)


def _add_finite(target: Dict[str, List[float]], condition: str, values) -> None:
    """The finite numbers of ``values`` added to a condition's pooled list;
    a list with none is not made."""
    finite = finite_values(values)
    if finite.size:
        target[condition].extend(finite.tolist())


def _profile(table: Optional[pd.DataFrame], ch_type: str, prefix: str, n: Optional[int] = None,
             column: str = "") -> Dict[str, np.ndarray]:
    """A recording's profile of one channel type from its EpochSummary (the
    first ``n`` epochs, columns ``<prefix>_q05`` ...) or its PSDProfile
    (columns ``q05`` ..., with the frequencies as ``freqs``)."""
    rows = table[table["type"] == ch_type] if table is not None else pd.DataFrame()
    if n is not None:
        rows = rows.iloc[:n]
    out = {name: rows[f"{prefix}{name}"].to_numpy(dtype=float) for name in PROFILE_FIELDS}
    if column:
        out["freqs"] = rows[column].to_numpy(dtype=float)
    return out


def _metrics_of(row: Dict[str, object]) -> set:
    """The metrics of a DatasetRecordings row (its ``metrics`` text)."""
    return set(str(row["metrics"]).split(",")) - {"", "n/a"}


def _payloads(view: DatasetView, rows: Sequence[Dict[str, object]], ch_type: str, value: str,
              metric: str) -> Dict[str, TopomapPayload]:
    """One value's topography per task, as the report merged the recordings
    (:func:`meg_qc.summaries.add_to_topomap_mean`): each channel where it
    first appears over the task's recordings that have ``metric``'s values
    of the type (``rows``: DatasetRecordings, the report's order), at the
    position that recording gives it, with its mean and count of recordings
    from DatasetChannels. The order and positions come from the recordings'
    ChannelSummary, because the dataset table lists a channel once for all
    its values: the first recording with STD values need not be the first
    with ECG values."""
    out: Dict[str, TopomapPayload] = {}
    if view.channels is None or view.channels.empty:
        return out
    layouts: Dict[str, Tuple[List[str], Dict[str, Tuple[float, float, float]]]] = {}
    for row in rows:
        recording = view.by_recording.get(row["run_key"])
        if row["channel_type"] != ch_type or metric not in _metrics_of(row) or recording is None \
                or recording.channels is None:
            continue
        part = recording.channels[recording.channels["type"] == ch_type]
        if len(part) < 3:  # as add_to_topomap_mean: no topography of fewer channels
            continue
        names, where = layouts.setdefault(row["condition_label"], ([], {}))
        for name, x, y, z in zip(part["name"].astype(str), part["x"], part["y"], part["z"]):
            if name not in where:
                names.append(name)
                where[name] = (float(x), float(y), float(z))
    part = view.channels[(view.channels["type"] == ch_type) & view.channels[f"{value}_recordings"].notna()]
    for condition, (names, where) in layouts.items():
        means = part[part["task"].map(_condition_of_task) == condition].set_index("name").reindex(names)
        # The metric tables always hold the third position (Sensor_location_2),
        # so a topography always has z, NaN where a channel has no position.
        out[condition] = TopomapPayload(
            layout=SensorLayout(x=np.asarray([where[name][0] for name in names], dtype=float),
                                y=np.asarray([where[name][1] for name in names], dtype=float),
                                names=list(names), z=np.asarray([where[name][2] for name in names], dtype=float)),
            values=means[f"{value}_mean"].to_numpy(dtype=float),
            recordings=means[f"{value}_recordings"].to_numpy(dtype=float),
        )
    return out


def _matrix(table: pd.DataFrame, ch_type: str, n_epochs: int) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """One channel type's channels x epochs maps of a task (DatasetSTDs or
    DatasetPtPsManual) and the channel of each row; ``n_epochs``: the most
    epochs a recording of the task has (the table's columns go as far as the
    longest type's)."""
    rows = table[table["type"] == ch_type]
    columns = [f"epoch_{e}" for e in range(n_epochs)]
    variants = {label: rows[rows["statistic"] == statistic][columns].to_numpy(dtype=float)
                for statistic, label in (("median", "Median"), ("mean", "Mean"), ("q95", "Upper tail"))}
    return variants, rows[rows["statistic"] == "median"]["name"].astype(str).tolist()


def _muscle_rows(muscle: pd.DataFrame, ch_type: str, scope: str, condition: str = "") -> Optional[Dict[str, np.ndarray]]:
    """A muscle profile over recordings from DatasetMuscleProfile: ``x`` the
    seconds, ``q05`` to ``q95``, ``recordings``."""
    rows = muscle[(muscle["type"] == ch_type) & (muscle["scope"] == scope)]
    if scope == "task":
        rows = rows[rows["task"].map(_condition_of_task) == condition]
    if rows.empty:
        return None
    return {"x": rows["second"].to_numpy(dtype=float),
            **{label: rows[label].to_numpy(dtype=float) for label in ("q05", "q25", "q50", "q75", "q95")},
            "recordings": rows["recordings"].to_numpy(dtype=float)}


def muscle_second_profiles(acc: ChTypeAccumulator) -> Dict[str, List[Dict[str, np.ndarray]]]:
    """Each recording's highest muscle z-score of each second, by task, as
    the epoch-value panels take a profile (``q50``, ``mean`` and ``q95`` all
    those values): the seconds pooled over recordings."""
    return {cond: [{"q50": maxima, "mean": maxima, "q95": maxima} for _first, maxima in members]
            for cond, members in acc.muscle_seconds_by_condition.items()}


def accumulators_from_summaries(view: DatasetView) -> Dict[str, ChTypeAccumulator]:
    """One modality's accumulators, per channel type, read from its
    summaries (:class:`meg_qc.summaries.DatasetView`): what the report draws.

    Per recording, in the report's order (DatasetRecordings), the values a
    figure draws for each recording: its channels (ChannelSummary), its
    epoch profiles (EpochSummary), its PSD profile (PSDProfile), its
    per-second muscle profile (MuscleProfile) and its row; over the
    recordings, what the dataset summaries hold: the topographies' means
    (DatasetChannels, their channels in the order and at the positions the
    recordings' ChannelSummary give them: :func:`_payloads`), the channels x
    epochs maps of each task (Dataset{STDs,PtPsManual}) and the muscle
    profile per second (DatasetMuscleProfile). The numbers are the ones the
    report computed from the metric tables until 2.3b, read back exactly
    (the muscle profiles are per second since); nothing is computed here."""
    acc_by_type: Dict[str, ChTypeAccumulator] = {ch: ChTypeAccumulator() for ch in CH_TYPES}
    # The tasks in the order their recordings come, per channel type and metric.
    order: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    rows = view.recordings.to_dict("records")
    for row in rows:
        ch_type = row["channel_type"]
        recording = view.by_recording.get(row["run_key"])
        if ch_type not in acc_by_type or recording is None:
            continue
        acc = acc_by_type[ch_type]
        condition = row["condition_label"]
        subject = row["subject"]
        metrics = _metrics_of(row)
        for metric in metrics:
            if condition not in order[(ch_type, metric)]:
                order[(ch_type, metric)].append(condition)
        acc.run_count += 1
        if subject != "n/a":
            acc.subjects.add(subject)
        acc.amplitude_units |= {str(row.get("units", "n/a"))} - {"n/a"}
        acc.runs_by_condition[condition] += 1
        table = recording.channels
        channels = table[table["type"] == ch_type] if table is not None else pd.DataFrame(
            columns=["std_median", "std_mean", "std_q95", "ptp_q95", "ptp_mean", "ptp_q99", "mains_ratio",
                     "mains_harmonics_ratio", "ecg_abs_r", "eog_abs_r"])

        for prefix, central, mean_, upper in (("std", "std_median", "std_mean", "std_q95"),
                                              ("ptp", "ptp_q95", "ptp_mean", "ptp_q99")):
            if prefix not in metrics:
                continue
            _add_finite(getattr(acc, f"{prefix}_dist_by_condition"), condition, channels[central])
            _add_finite(getattr(acc, f"{prefix}_dist_mean_by_condition"), condition, channels[mean_])
            _add_finite(getattr(acc, f"{prefix}_dist_upper_by_condition"), condition, channels[upper])
            n = int(row[f"{prefix}_n_epochs"])
            profile = _profile(recording.epochs, ch_type, f"{prefix}_", n)
            getattr(acc, f"{prefix}_window_profiles").append(profile)
            getattr(acc, f"{prefix}_window_profiles_by_condition")[condition].append(profile)
            getattr(acc, f"{prefix}_epochs_by_condition").setdefault(condition, {})[row["run_key"]] = n
            if subject != "n/a":
                getattr(acc, f"{prefix}_subject_profiles")[subject].append(profile)
        if "psd" in metrics:
            _add_finite(acc.psd_ratio_by_condition, condition, channels["mains_ratio"])
            _add_finite(acc.psd_harmonics_ratio_by_condition, condition, channels["mains_harmonics_ratio"])
            profile = _profile(recording.psd, ch_type, "", column="frequency")
            acc.psd_profiles.append(profile)
            acc.psd_profiles_by_condition[condition].append(profile)
        if "ecg" in metrics:
            _add_finite(acc.ecg_corr_by_condition, condition, channels["ecg_abs_r"])
        if "eog" in metrics:
            _add_finite(acc.eog_corr_by_condition, condition, channels["eog_abs_r"])
        if "muscle" in metrics:
            acc.muscle_mean_by_condition[condition].append(float(row["muscle_mean"]))
            acc.muscle_scalar_by_condition[condition].append(float(row["muscle_p95"]))
            # Its MuscleProfile is of the type its scores are of: this one.
            if recording.muscle is not None:
                member = (recording.muscle[1], recording.muscle[2])
                acc.muscle_seconds.append(member)
                acc.muscle_seconds_by_condition[condition].append(member)

        acc.run_rows.append(_run_row(row))
        for metric, module in _MODULE_OF.items():
            if metric in metrics:
                acc.module_present[module] += 1
            else:
                acc.module_missing[module] += 1

    for ch_type, acc in acc_by_type.items():
        if acc.run_count == 0:
            continue
        acc.sources.update(view.files)
        for prefix, value in _TOPOMAP_VALUES:
            payloads = _payloads(view, rows, ch_type, value, prefix)
            setattr(acc, f"{prefix}_topomap_by_condition", payloads)
            setattr(acc, f"{prefix}_topomap_count_by_condition",
                    {cond: payload.recordings for cond, payload in payloads.items()})
        for prefix, matrix in (("std", "STDs"), ("ptp", "PtPsManual")):
            epochs = getattr(acc, f"{prefix}_epochs_by_condition")
            for condition in order[(ch_type, prefix)]:
                table = next((t for (task, name), t in view.matrices.items()
                              if name == matrix and _condition_of_task(task) == condition), None)
                if table is None or condition not in epochs:
                    continue
                variants, names = _matrix(table, ch_type, max(epochs[condition].values()))
                if names:
                    getattr(acc, f"{prefix}_heatmap_variants_by_condition")[condition] = variants
                    getattr(acc, f"{prefix}_channels_by_condition")[condition] = names
        if view.muscle is not None and acc.muscle_seconds:
            acc.muscle_profile = _muscle_rows(view.muscle, ch_type, "dataset")
            for condition in acc.muscle_seconds_by_condition:
                profile = _muscle_rows(view.muscle, ch_type, "task", condition)
                if profile is not None:
                    acc.muscle_profile_by_condition[condition] = profile
    return acc_by_type


def accumulators_of(analysis: Analysis, dataset: str = "this dataset",
                    ) -> Tuple[Dict[str, ChTypeAccumulator], Dict[str, str]]:
    """The report's accumulators of an analysis, per channel type (MAG and
    GRAD from its MEG summaries, EEG from its EEG ones), and per modality
    the sentence saying its recordings were computed by different MEEGqc
    versions or settings ("" when not; ``dataset``: how it names the
    dataset). Its summaries must be ready (:func:`meg_qc.summaries.prepare`)."""
    inventory = calculation_inventory(analysis)
    acc_by_type: Dict[str, ChTypeAccumulator] = {ch: ChTypeAccumulator() for ch in CH_TYPES}
    provenance: Dict[str, str] = {}
    for modality, types in (("meg", ("mag", "grad")), ("eeg", ("eeg",))):
        view = read_dataset(inventory, modality)
        if view is None:
            continue
        accs = accumulators_from_summaries(view)
        for ch_type in types:
            acc_by_type[ch_type] = accs[ch_type]
        provenance[modality] = provenance_note(view.recordings, dataset)
    return acc_by_type, provenance


def _provenance_html(sentence: str) -> str:
    """The version sentence near the top of a dataset report (nothing when
    one version and one settings snapshot computed every recording)."""
    return f"<p><strong>Versions:</strong> {html.escape(sentence)}</p>" if sentence else ""


def _write_dataset_report(analysis: Analysis, report_html: str, modality: str,
                          output_report_path: Optional[str], split: bool = False) -> Path:
    """Write one modality's dataset QA report: into the analysis folder
    (:func:`meg_qc.outputs.write`), or where ``output_report_path`` says;
    ``split`` (the report option ``split_output``): as a folder
    (:mod:`meg_qc.plotting.report_split`)."""
    if not output_report_path:
        return write_report(report_html, path_for(analysis, "dataset_qa_report", modality=modality), split,
                            lambda page: write(analysis, "dataset_qa_report", page, modality=modality))
    default_name = path_for(analysis, "dataset_qa_report", modality=modality).name
    return write_report(report_html, report_path(output_report_path, modality, default_name), split)


def make_dataset_plots_meg_qc(
    dataset_path: str,
    derivatives_base: Optional[str] = None,
    n_jobs: int = 1,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    output_report_path: Optional[str] = None,
    output_layout: str = "bids",
    report_options: ReportOptions = ReportOptions(),
) -> Dict[str, Path]:
    """Build dataset-level QA reports from saved per-run derivatives.

    Parameters
    ----------
    dataset_path : str
        Path to the BIDS dataset.
    derivatives_base : str, optional
        Optional external parent directory for derivatives, matching the
        behavior of the main MEGqc plotting pipeline.
    n_jobs : int
        Number of worker processes that make the recordings' summaries the
        report needs when outputs of an earlier version lack them. Use ``1``
        for sequential mode, or ``-1`` to use all available cores.
    analysis_mode : str
        Analysis root selection mode (``non-profile``, ``new-profile``, ``reuse-profile``, ``latest-profile``).
        Plotting typically uses ``non-profile`` or ``reuse-profile``/``latest-profile``.
    analysis_id : str, optional
        Profile ID used with ``analysis_mode='reuse-profile'``.
    output_layout : str
        ``"bids"`` preserves the existing external tree. ``"literal"`` uses
        ``derivatives_base`` as the folder containing ``MEEGqc``.
    report_options : ReportOptions
        How the report is built (:mod:`meg_qc.plotting.report_options`).

    Returns
    -------
    dict
        Mapping ``{"report": Path(...)}`` for the generated dataset-level HTML.
    """

    # Where the report goes (root) and where the calculation is read (source:
    # the dataset's own outputs when an output folder holds none, D4).
    analysis = analysis_for(dataset_path, derivatives_base, output_layout, analysis_mode, analysis_id,
                            create=True)
    dataset_name = os.path.basename(os.path.normpath(dataset_path))
    if Path(analysis.source) != Path(analysis.root):
        print(f"___MEGqc___: Group QA: Scenario C: reading calculation from original dataset: "
              f"{analysis.source}")

    n_jobs = _normalize_n_jobs(n_jobs)
    inventory = scan(analysis)
    if not run_records(inventory):
        print(f"___MEGqc___: Group QA: no run-level TSV derivatives found in {analysis.source}")
        return {}

    prepare(analysis, n_jobs=n_jobs, log=print, who="Group QA")
    acc_by_type, provenance = accumulators_of(analysis)

    settings_snapshot = _load_settings_snapshot(inventory)
    tab_accumulators = tab_accumulators_of(acc_by_type)
    if all(acc.run_count == 0 for acc in tab_accumulators.values()):
        print("___MEGqc___: Group QA: no reports were generated.")
        return {}

    # ── Per-modality separate HTML reports (no combined agnostic report) ──
    # MEG report: Combined + MAG + GRAD tabs (only if any MEG data exists)
    meg_accs = {k: v for k, v in tab_accumulators.items()
                if k in ("Combined (mag+grad)", "MAG", "GRAD")}
    written: Dict[str, Path] = {}
    if any(acc.run_count > 0 for acc in meg_accs.values()):
        meg_html = _build_report_html(
            dataset_name=dataset_name,
            tab_accumulators=meg_accs,
            settings_snapshot=settings_snapshot,
            provenance=provenance.get("meg", ""),
            report_options=report_options,
            n_jobs=n_jobs,
        )
        written["meg"] = _write_dataset_report(analysis, meg_html, "meg", output_report_path,
                                               report_options.split_output)
        print(f"___MEGqc___:   MEG report: {written['meg']}")

    # EEG report: EEG tab only (only if EEG data exists)
    eeg_acc = tab_accumulators.get("EEG")
    if eeg_acc is not None and eeg_acc.run_count > 0:
        eeg_html = _build_report_html(
            dataset_name=dataset_name,
            tab_accumulators={"EEG": eeg_acc},
            settings_snapshot=settings_snapshot,
            provenance=provenance.get("eeg", ""),
            report_options=report_options,
            n_jobs=n_jobs,
        )
        written["eeg"] = _write_dataset_report(analysis, eeg_html, "eeg", output_report_path,
                                               report_options.split_output)
        print(f"___MEGqc___:   EEG report: {written['eeg']}")

    # The primary report: MEG's when there is one.
    return {"report": written.get("meg") or written.get("eeg")}
