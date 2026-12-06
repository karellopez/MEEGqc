"""Multi-sample QA dataset reporting for MEGqc derivatives.

This module builds one HTML report that compares two or more datasets while
reusing the same derivative-loading and run-level aggregation logic as the
single-dataset report.

Design rules implemented here
-----------------------------
1) Cohort QA overview and QA metrics across tasks use one subtab per dataset.
2) QA metrics details merges datasets in shared distribution/fingerprint plots;
   heatmaps and topographic maps are shown in dataset-specific subtabs.
3) Cumulative distributions combines all datasets and tasks in the same ECDF
   plots.
"""

from __future__ import annotations

import datetime as dt
import html
import os
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import meg_qc
from meg_qc.outputs import Analysis, analysis_for, path_for, report_path, scan, write
from meg_qc.outputs.kinds import STAMP_FORMAT
from meg_qc.outputs.location import NON_PROFILE, holding_meegqc_folder, stored_path
from meg_qc.plotting.reference_sources import contribution_html, describe_source
from meg_qc.plotting.lazy_figures import figure_to_div, payload_script_tags_html, start_page
from meg_qc.plotting.tab_processes import tab_contents, workers_for
from meg_qc.plotting import figure_help
from meg_qc.plotting.page_sections import PROVENANCE, builds, kept, note_html
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.plotting.report_split import write_report
from meg_qc.plotting.distribution_figures import (
    adaptive_legend_layout,
    add_pooled_violin_and_box,
    pooled_strip_layout,
    summary_shared_controls_panel_html,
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
    CONTROLS_AND_SUMMARY_BARS_JS,
    CONTROL_FORMS_JS,
    FIGURE_VARIANT_JS,
    GRID_TOGGLE_JS,
    HIDE_LOADING_JS,
    LAZY_RENDER_JS,
    PLOTLY_CONTROL_RUN_JS,
    RESIZE_AND_OPEN_JS,
    SUBTAB_JS,
    SUBTAB_START_JS,
    SUMMARY_GRID_CSS,
    TABLE_CSS,
    TAB_ACTIVATE_JS,
)
from meg_qc.plotting.meg_qc_dataset_plots import (
    ChTypeAccumulator,
    _build_cohort_overview_section,
    _build_condition_effect_section,
    tab_accumulators_of,
    _run_values_by_condition,
    SECTION_OF,
    metric_details_section_html,
    noise_category_blocks_html,
    summary_card_html,
    _condition_figure_blocks,
    _epoch_consistency_notes,
    _epoch_values_from_profiles,
    _figure_block,
    _load_settings_snapshot,
    _make_ecdf_figure,
    _normalize_n_jobs,
    _pooled_topomap_payload,
    _run_rows_dataframe,
    accumulators_of,
    gradiometer_unit,
    muscle_second_profiles,
    plot_density_distribution,
    plot_box_with_subject_jitter,
    plot_heatmap_sorted_channels_windows,
    plot_topomap_3d_if_available,
    plot_histogram_distribution,
    plot_topomap_if_available,
    plot_violin_with_subject_jitter,
)
# Shared "Plot settings" panel (issue #136) - one source of truth across reports.
from meg_qc.summaries import TopomapPayload, finite_values, prepare, run_records
from meg_qc.plotting.meg_qc_plots import (
    _PLOT_SETTINGS_CSS,
    _PLOT_SETTINGS_HTML,
    _PLOT_SETTINGS_JS,
)

MAX_POINTS_SCATTER = 4000


@dataclass
class SampleBundle:
    """Container with all information needed for one dataset sample."""

    sample_id: str
    dataset_path: str
    #: Where its reports go (``analysis.root``) and its calculation is read.
    analysis: Analysis
    #: The dataset and the folder holding the MEEGqc folder it was read from,
    #: as the report names them (relative, POSIX: :func:`_shown_folder`).
    dataset_shown: str
    derivatives_shown: str
    settings_snapshot: dict
    tab_accumulators: Dict[str, ChTypeAccumulator]
    #: Per modality, the sentence saying the dataset's recordings were
    #: computed by different MEEGqc versions or settings ("" when not).
    provenance: Dict[str, str]


def _named(item) -> str:
    """The label of an enumerated (index, (label, ...)) item."""
    return item[1][0]


def _sanitize_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")
    return token or "item"


def _safe_sample_id(dataset_path: str) -> str:
    return _sanitize_token(os.path.basename(os.path.normpath(dataset_path)))


def _shown_folder(folder: Path, *bases: Optional[Path]) -> str:
    """How the report names ``folder`` (a dataset, or the folder holding its
    MEEGqc folder): POSIX, from the parent of the first of ``bases`` (the
    dataset, the output folder given) that holds it, so it starts with that
    folder's name (``ds_1``, ``ds_1/derivatives``, ``out/ds_1/derivatives``);
    its name alone when none does. Never an absolute path: it means nothing
    once the report is moved or read elsewhere (CROSS_PLATFORM_RULES 1.1, 1.6)."""
    for base in bases:
        if base is not None and (folder == base or base in folder.parents):
            return stored_path(folder, base.parent)
    return folder.name


def _strip_outer_section(html: str) -> str:
    txt = str(html)
    match = re.match(r"^\s*<section>(.*)</section>\s*$", txt, flags=re.S)
    if match:
        txt = match.group(1)
    txt = re.sub(r"^\s*<h2>.*?</h2>\s*", "", txt, count=1, flags=re.S)
    return txt


def _collect_sample_bundle(
    dataset_path: str,
    derivatives_base: Optional[str] = None,
    n_jobs: int = 1,
    output_layout: str = "bids",
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
) -> Optional[SampleBundle]:
    """Load one dataset into MAG/GRAD/combined accumulators, read from its
    summaries (made first when missing or out of date)."""
    # Where the reports go (root) and where the calculation is read (source:
    # the dataset's own outputs when an output folder holds none, D4).
    analysis = analysis_for(dataset_path, derivatives_base, output_layout, analysis_mode, analysis_id,
                            create=True)
    sample_id = _safe_sample_id(dataset_path)
    if Path(analysis.source) != Path(analysis.root):
        print(f"___MEGqc___: Multi-sample QA: Scenario C: "
              f"reading calculation from original dataset: {analysis.source}")

    inventory = scan(analysis)
    if not run_records(inventory):
        print(f"___MEGqc___: Multi-sample QA: skipping {sample_id}, no run TSV derivatives found "
              f"in {analysis.source}.")
        return None

    prepare(analysis, n_jobs=n_jobs, log=print, who=f"Multi-sample QA: {sample_id}")
    acc_by_type, provenance = accumulators_of(analysis, sample_id)

    tab_accumulators = tab_accumulators_of(acc_by_type)
    if all(acc.run_count == 0 for acc in tab_accumulators.values()):
        print(f"___MEGqc___: Multi-sample QA: skipping {sample_id}, no usable run summaries.")
        return None

    dataset = Path(dataset_path)
    output = Path(derivatives_base) if derivatives_base is not None else None
    # The folder holding the MEEGqc folder the calculation was read from.
    derivatives = Path(holding_meegqc_folder(analysis.source) or analysis.source).parent
    return SampleBundle(
        sample_id=sample_id,
        dataset_path=dataset_path,
        analysis=analysis,
        dataset_shown=_shown_folder(dataset, dataset),
        derivatives_shown=_shown_folder(derivatives, dataset, output),
        settings_snapshot=_load_settings_snapshot(inventory),
        tab_accumulators=tab_accumulators,
        provenance=provenance,
    )


def _tab_dataframe(bundles: Sequence[SampleBundle], tab_name: str) -> pd.DataFrame:
    """Stack run-level summaries for one channel-type tab across datasets."""
    frames: List[pd.DataFrame] = []
    for bundle in bundles:
        acc = bundle.tab_accumulators.get(tab_name)
        if acc is None or not acc.run_rows:
            continue
        df = _run_rows_dataframe(acc.run_rows)
        if df.empty:
            continue
        df = df.copy()
        df["sample_id"] = bundle.sample_id
        df["subject_original"] = df["subject"].astype(str)
        df["subject"] = df["sample_id"].astype(str) + "::" + df["subject"].astype(str)
        df["run_key"] = (
            df["sample_id"].astype(str)
            + "::"
            + df["run_key"].astype(str)
            + "::"
            + df["channel_type"].astype(str)
        )
        if "task" not in df.columns:
            df["task"] = "n/a"
        if "condition_label" not in df.columns:
            df["condition_label"] = "all recordings"
        df["task_label"] = np.where(df["task"].astype(str) != "n/a", df["task"].astype(str), df["condition_label"].astype(str))
        if "hover_entities" in df.columns:
            df["hover_entities"] = "sample=" + df["sample_id"].astype(str) + "<br>" + df["hover_entities"].astype(str)
        else:
            df["hover_entities"] = (
                "sample="
                + df["sample_id"].astype(str)
                + "<br>subject="
                + df["subject_original"].astype(str)
                + "<br>task="
                + df["task"].astype(str)
                + "<br>run="
                + df["run"].astype(str)
            )
        frames.append(df)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _condition_symbol_map(conditions: Sequence[str]) -> Dict[str, str]:
    symbols = ["circle", "diamond", "square", "cross", "triangle-up", "triangle-down", "x", "star"]
    return {str(cond): symbols[idx % len(symbols)] for idx, cond in enumerate(sorted(set(str(c) for c in conditions)))}


def _sample_color_map(sample_ids: Sequence[str]) -> Dict[str, str]:
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#003f5c", "#58508d", "#bc5090", "#ff6361", "#ffa600",
    ]
    uniq = sorted(set(str(s) for s in sample_ids))
    return {sid: palette[idx % len(palette)] for idx, sid in enumerate(uniq)}


def plot_run_fingerprint_scatter_by_sample(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str,
    y_label: str,
) -> Optional[go.Figure]:
    """Run fingerprint with sample colors and task legend filtering."""
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return None
    data = df.loc[np.isfinite(df[x_col]) & np.isfinite(df[y_col])].copy()
    if data.empty:
        return None

    symbol_map = _condition_symbol_map(data["condition_label"].astype(str).tolist())
    sample_map = _sample_color_map(data["sample_id"].astype(str).tolist())

    fig = go.Figure()
    for cond in sorted(symbol_map):
        dcond = data.loc[data["condition_label"].astype(str) == cond].copy()
        if dcond.empty:
            continue
        keep = np.arange(len(dcond), dtype=int)
        if len(dcond) > MAX_POINTS_SCATTER:
            keep = np.linspace(0, len(dcond) - 1, num=MAX_POINTS_SCATTER, dtype=int)
            keep = np.unique(keep)
            dcond = dcond.iloc[keep].copy()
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
                    "color": [sample_map.get(str(s), "#4F6F84") for s in dcond["sample_id"].astype(str)],
                    "line": {"width": 0.6, "color": "#2b2d42"},
                    "opacity": 0.86,
                    "showscale": False,
                },
                customdata=np.stack([dcond["hover_entities"]], axis=-1),
                hovertemplate="%{customdata[0]}<br>task=" + cond + "<br>x=%{x:.3g}<br>y=%{y:.3g}<extra></extra>",
                showlegend=True,
            )
        )

    if not fig.data:
        return None
    legend_kw = adaptive_legend_layout(len(fig.data))
    fig.update_layout(
        title={"text": title, "x": 0.5},
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_white",
        **legend_kw,
    )
    return fig


def _run_values_labeled(df: pd.DataFrame, value_col: str) -> Dict[str, List[float]]:
    """Build value groups as: '<sample> | <task>' plus '<sample> | all tasks'."""
    out: Dict[str, List[float]] = defaultdict(list)
    if df.empty or value_col not in df.columns or "sample_id" not in df.columns:
        return {}

    vals = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=float)
    sample_ids = df["sample_id"].astype(str).tolist()
    conds = df["condition_label"].astype(str).tolist() if "condition_label" in df.columns else ["all recordings"] * len(df)

    for sample_id, cond, val in zip(sample_ids, conds, vals):
        if not np.isfinite(val):
            continue
        cond_label = f"{sample_id} | {cond}"
        all_label = f"{sample_id} | all tasks"
        out[cond_label].append(float(val))
        out[all_label].append(float(val))
    return dict(out)


def _label_sample_condition_values(sample_id: str, values_by_condition: Dict[str, List[float]]) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = defaultdict(list)
    all_vals: List[float] = []
    for cond, vals in sorted(values_by_condition.items(), key=lambda x: str(x[0])):
        arr = finite_values(vals)
        if arr.size == 0:
            continue
        label = f"{sample_id} | {cond}"
        out[label].extend(arr.tolist())
        all_vals.extend(arr.tolist())
    if all_vals:
        out[f"{sample_id} | all tasks"].extend(all_vals)
    return dict(out)


def _collect_labeled_values_from_bundles(
    bundles: Sequence[SampleBundle],
    tab_name: str,
    extractor: Callable[[ChTypeAccumulator], Dict[str, List[float]]],
) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = defaultdict(list)
    for bundle in bundles:
        acc = bundle.tab_accumulators.get(tab_name)
        if acc is None:
            continue
        labeled = _label_sample_condition_values(bundle.sample_id, extractor(acc))
        for label, vals in labeled.items():
            out[label].extend(vals)
    return dict(out)


def _subject_points_labeled(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """One subject point per sample-task and per sample-all_tasks."""
    if df.empty or value_col not in df.columns or "sample_id" not in df.columns or "subject" not in df.columns:
        return pd.DataFrame()

    tmp = df.copy()
    tmp[value_col] = pd.to_numeric(tmp[value_col], errors="coerce")
    tmp = tmp.loc[np.isfinite(tmp[value_col])].copy()
    if tmp.empty:
        return pd.DataFrame()

    recs: List[dict] = []

    by_cond = tmp.groupby(["sample_id", "condition_label", "subject"], dropna=False)
    for (sample_id, cond, subject), group in by_cond:
        vals = pd.to_numeric(group[value_col], errors="coerce").to_numpy(dtype=float)
        vals = finite_values(vals)
        if vals.size == 0:
            continue
        tasks = sorted({str(t) for t in group.get("task", pd.Series([], dtype=str)).astype(str).tolist() if str(t) != "n/a"})
        val = float(np.nanmedian(vals))
        recs.append(
            {
                "condition_label": f"{sample_id} | {cond}",
                "subject": str(subject),
                "task": ",".join(tasks) if tasks else "n/a",
                value_col: val,
                "hover_entities": (
                    f"sample={sample_id}<br>subject={subject}<br>task={cond}<br>n_recordings={len(group)}"
                    + (f"<br>tasks={', '.join(tasks)}" if tasks else "")
                    + f"<br>value={val:.3g}"
                ),
            }
        )

    by_all = tmp.groupby(["sample_id", "subject"], dropna=False)
    for (sample_id, subject), group in by_all:
        vals = pd.to_numeric(group[value_col], errors="coerce").to_numpy(dtype=float)
        vals = finite_values(vals)
        if vals.size == 0:
            continue
        tasks = sorted({str(t) for t in group.get("task", pd.Series([], dtype=str)).astype(str).tolist() if str(t) != "n/a"})
        val = float(np.nanmedian(vals))
        recs.append(
            {
                "condition_label": f"{sample_id} | all tasks",
                "subject": str(subject),
                "task": ",".join(tasks) if tasks else "n/a",
                value_col: val,
                "hover_entities": (
                    f"sample={sample_id}<br>subject={subject}<br>task=all tasks<br>n_recordings={len(group)}"
                    + (f"<br>tasks={', '.join(tasks)}" if tasks else "")
                    + f"<br>value={val:.3g}"
                ),
            }
        )

    if not recs:
        return pd.DataFrame()
    return pd.DataFrame(recs)


def _distribution_views(
    values_map: Dict[str, List[float]],
    points_df: pd.DataFrame,
    point_col: str,
    *,
    title_prefix: str,
    value_label: str,
    tab_id: str,
) -> str:
    if not values_map:
        return "<p>No values are available for this panel.</p>"

    box_raw = plot_box_with_subject_jitter(
        values_map,
        points_df,
        point_col=point_col,
        title=f"{title_prefix} - boxplot",
        y_title=value_label,
    )
    violin_density = plot_violin_with_subject_jitter(
        values_map,
        points_df,
        point_col=point_col,
        title=f"{title_prefix} - violin densities",
        y_title=value_label,
        show_density_ridge=True,
        spanmode="soft",
    )
    hist = plot_histogram_distribution(
        values_map,
        title=f"{title_prefix} - histogram",
        x_title=value_label,
    )
    dens = plot_density_distribution(
        values_map,
        title=f"{title_prefix} - density",
        x_title=value_label,
    )

    return subtabs_html(
        tab_id,
        [
            (
                "Boxplot",
                _figure_block(
                    box_raw,
                    (
                        "Each box is one dataset-task group summarizing median, quartiles, and whiskers. "
                        "Labels include '<dataset> | <task>' and '<dataset> | all tasks'. "
                        "Jittered dots are one robust subject summary for the selected variant."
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
                        "Density-smoothed violin version of the same dataset-task groups. "
                        "Jittered dots are one robust subject summary for the selected variant."
                    ),
                    normalized_variant=True,
                    norm_mode="y",
                ),
            ),
            (
                "Histogram",
                _figure_block(
                    hist,
                    "Histogram + density view of the same distribution groups.",
                    normalized_variant=True,
                    norm_mode="x",
                ),
            ),
            (
                "Density",
                _figure_block(
                    dens,
                    "Kernel-density view of the same distribution groups.",
                    normalized_variant=True,
                    norm_mode="x",
                ),
            ),
        ],
        level=4,
    )


def _run_values_by_condition_from_acc(acc: ChTypeAccumulator, value_col: str) -> Dict[str, List[float]]:
    df = _run_rows_dataframe(acc.run_rows)
    return _run_values_by_condition(df, value_col)


def _ordered_variants(default_label: str) -> List[str]:
    ordered = [str(default_label)]
    for label in ["Median", "Mean", "Upper tail"]:
        if label != default_label:
            ordered.append(label)
    return ordered


def _build_metric_panel(
    bundles: Sequence[SampleBundle],
    tab_name: str,
    df_all: pd.DataFrame,
    *,
    metric_name: str,
    value_label: str,
    default_variant: str,
    run_col_by_variant: Dict[str, str],
    channel_extractor_by_variant: Dict[str, Callable[[ChTypeAccumulator], Dict[str, List[float]]]],
    epoch_extractor_by_variant: Dict[str, Callable[[ChTypeAccumulator], Dict[str, List[float]]]],
    formula_a: str,
    formula_b: str,
    formula_c: str,
    fingerprint_spec: Optional[Tuple[str, str, str, str]] = None,
    heatmap_variants_getter: Optional[Callable[[ChTypeAccumulator], Dict[str, Dict[str, np.ndarray]]]] = None,
    heatmap_epoch_notes_getter: Optional[Callable[[ChTypeAccumulator], Dict[str, str]]] = None,
    heatmap_channels_getter: Optional[Callable[[ChTypeAccumulator], Dict[str, List[str]]]] = None,
    topomap_attr: Optional[str] = None,
    tab_token: str = "tab",
) -> str:
    ordered = _ordered_variants(default_variant)

    def _panel_variant_tabs(
        panel_key: str,
        values_getter: Callable[[str], Dict[str, List[float]]],
        title_stub: str,
    ) -> str:
        tabs: List[Tuple[str, str]] = []
        for variant in ordered:
            vals = values_getter(variant)
            point_col = run_col_by_variant.get(variant, run_col_by_variant.get(default_variant, ""))
            points = _subject_points_labeled(df_all, point_col)
            tabs.append(
                (
                    variant,
                    _distribution_views(
                        vals,
                        points,
                        point_col=point_col,
                        title_prefix=f"{metric_name} {title_stub} [{variant}]",
                        value_label=value_label,
                        tab_id=f"{tab_token}-{_sanitize_token(metric_name)}-{panel_key}-{_sanitize_token(variant)}",
                    ),
                )
            )
        return subtabs_html(
            f"{tab_token}-{_sanitize_token(metric_name)}-{panel_key}-variants",
            tabs,
            level=4,
        )

    panel_a = (
        "<div class='fig-note'><strong>A summary definition:</strong> "
        + formula_a
        + "</div>"
        + _panel_variant_tabs(
            "A",
            lambda variant: _run_values_labeled(df_all, run_col_by_variant.get(variant, "")),
            "recording distribution",
        )
    )
    panel_b = (
        "<div class='fig-note'><strong>B summary definition:</strong> "
        + formula_b
        + "</div>"
        + _panel_variant_tabs(
            "B",
            lambda variant: _collect_labeled_values_from_bundles(
                bundles,
                tab_name,
                channel_extractor_by_variant.get(variant, lambda _acc: {}),
            ),
            "epochs-per-channel distribution",
        )
    )
    panel_c = (
        "<div class='fig-note'><strong>C summary definition:</strong> "
        + formula_c
        + "</div>"
        + _panel_variant_tabs(
            "C",
            lambda variant: _collect_labeled_values_from_bundles(
                bundles,
                tab_name,
                epoch_extractor_by_variant.get(variant, lambda _acc: {}),
            ),
            "channels-per-epoch distribution",
        )
    )

    dist_tabs = subtabs_html(
        f"{tab_token}-{_sanitize_token(metric_name)}-dist-panels",
        [
            ("A: Recording distributions", panel_a),
            ("B: Epochs per channel", panel_b),
            ("C: Channels per epoch", panel_c),
        ],
        level=3,
    )

    chunks = [f"<div class='metric-block'><h3>{metric_name}</h3>{dist_tabs}"]

    if fingerprint_spec is not None:
        x_col, y_col, x_label, y_label = fingerprint_spec
        fp_fig = plot_run_fingerprint_scatter_by_sample(
            df_all,
            x_col=x_col,
            y_col=y_col,
            title=f"Run fingerprint ({metric_name})",
            x_label=x_label,
            y_label=y_label,
        )
        chunks.append(
            _figure_block(
                fp_fig,
                (
                    "Each point is one recording. Color encodes dataset and legend toggles task groups. "
                    "Use this view to compare recording-level spread across datasets in the same metric space."
                ),
            )
        )

    if heatmap_variants_getter is not None:
        sample_tabs: List[Tuple[str, str]] = []
        for bundle in bundles:
            acc = bundle.tab_accumulators.get(tab_name)
            if acc is None:
                continue
            matrices_by_condition = heatmap_variants_getter(acc)
            if not matrices_by_condition:
                continue
            notes = heatmap_epoch_notes_getter(acc) if heatmap_epoch_notes_getter is not None else None
            figures = {
                cond: plot_heatmap_sorted_channels_windows(
                    variants,
                    title=f"{metric_name} channel-epoch map ({cond})",
                    color_title=value_label,
                    summary_mode=("upper_tail" if metric_name.lower().startswith("ptp") else "median"),
                    channel_names=(heatmap_channels_getter(acc).get(cond)
                                   if heatmap_channels_getter is not None else None),
                )
                for cond, variants in sorted(matrices_by_condition.items())
            }
            sample_tabs.append(
                (
                    bundle.sample_id,
                    _condition_figure_blocks(
                        figures,
                        (
                            "Heatmap cell = one channel-by-epoch value. "
                            "Bottom buttons switch heatmap variant (median/mean/upper tail) and "
                            "independently switch top/right profile central summaries."
                        ),
                        interpretation_by_condition=notes,
                        normalized_variant=True,
                        norm_mode="z",
                        empty_text="No figures are available for this panel.",
                    ),
                )
            )
        if sample_tabs:
            chunks.append("<h4>Heatmaps by dataset</h4>" + subtabs_html(
                f"{tab_token}-{_sanitize_token(metric_name)}-heatmaps-by-dataset",
                sample_tabs,
                level=3,
            ))

    if topomap_attr is not None:
        sample_tabs = []
        for bundle in bundles:
            acc = bundle.tab_accumulators.get(tab_name)
            if acc is None:
                continue
            payloads: Dict[str, TopomapPayload] = getattr(acc, topomap_attr, {})
            cond_tabs: List[Tuple[str, str]] = []
            for idx, (cond, payload) in enumerate(sorted(payloads.items())):
                fig_2d = plot_topomap_if_available(
                    payload,
                    title=f"{metric_name} topographic footprint ({cond})",
                    color_title=value_label,
                )
                fig_3d = plot_topomap_3d_if_available(
                    payload,
                    title=f"{metric_name} topographic footprint (3D) ({cond})",
                    color_title=value_label,
                )
                view_tabs: List[Tuple[str, str]] = []
                if fig_2d is not None:
                    view_tabs.append(
                        (
                            "2D",
                            _figure_block(
                                fig_2d,
                                (
                                    "Each marker is one channel summary value. For Elekta triplets, overlapping points are spread "
                                    "to preserve one MAG and two GRAD channel values."
                                ),
                                normalized_variant=True,
                                norm_mode="color",
                            ),
                        )
                    )
                if fig_3d is not None:
                    view_tabs.append(
                        (
                            "3D",
                            _figure_block(
                                fig_3d,
                                (
                                    "3D view of the same channel summaries. Rotate to inspect spatial clustering while keeping "
                                    "the same value scale as the 2D map."
                                ),
                                normalized_variant=True,
                                norm_mode="color",
                            ),
                        )
                    )
                if not view_tabs:
                    continue
                cond_tabs.append(
                    (
                        cond,
                        subtabs_html(
                            f"{tab_token}-{_sanitize_token(metric_name)}-topo-{bundle.sample_id}-{idx}",
                            view_tabs,
                            level=4,
                        ),
                    )
                )
            html = subtabs_html(
                f"{tab_token}-{_sanitize_token(metric_name)}-topo-conds-{bundle.sample_id}",
                cond_tabs,
                level=3,
            ) if cond_tabs else "<p>Topographic maps not shown: channel positions not available in stored outputs.</p>"
            sample_tabs.append((bundle.sample_id, html))
        if sample_tabs:
            chunks.append("<h4>Topographic maps by dataset</h4>" + subtabs_html(
                f"{tab_token}-{_sanitize_token(metric_name)}-topo-by-dataset",
                sample_tabs,
                level=3,
            ))

    chunks.append("</div>")
    return "".join(chunks)


def _build_multi_metric_details_section(
    bundles: Sequence[SampleBundle],
    tab_name: str,
    amplitude_unit: str,
    is_combined: bool,
    tab_token: str,
) -> str:
    df_all = _tab_dataframe(bundles, tab_name)
    if df_all.empty:
        return "<section><h2>QA metrics details</h2><p>No run-level summaries are available.</p></section>"

    def _std_epoch_map(acc: ChTypeAccumulator, field: str) -> Dict[str, List[float]]:
        return _epoch_values_from_profiles(acc.std_window_profiles_by_condition, field=field)

    def _ptp_epoch_map(acc: ChTypeAccumulator, field: str) -> Dict[str, List[float]]:
        return _epoch_values_from_profiles(acc.ptp_window_profiles_by_condition, field=field)

    def _muscle_epoch_map(acc: ChTypeAccumulator, field: str) -> Dict[str, List[float]]:
        return _epoch_values_from_profiles(muscle_second_profiles(acc), field=field)

    def _std_panel() -> str:
        return _build_metric_panel(
            bundles,
            tab_name,
            df_all,
            metric_name="STD",
            value_label=f"STD ({amplitude_unit})",
            default_variant="Median",
            run_col_by_variant={"Median": "std_median", "Mean": "std_mean", "Upper tail": "std_upper_tail"},
            channel_extractor_by_variant={
                "Median": lambda acc: acc.std_dist_by_condition,
                "Mean": lambda acc: acc.std_dist_mean_by_condition,
                "Upper tail": lambda acc: acc.std_dist_upper_by_condition,
            },
            epoch_extractor_by_variant={
                "Median": lambda acc: _std_epoch_map(acc, "q50"),
                "Mean": lambda acc: _std_epoch_map(acc, "mean"),
                "Upper tail": lambda acc: _std_epoch_map(acc, "q95"),
            },
            formula_a="Median: median_c(median_t STD[c,t]); Mean: mean_c(mean_t STD[c,t]); Upper tail: q95_c(q95_t STD[c,t]).",
            formula_b="Median: median_t STD[c,t] per channel; Mean: mean_t STD[c,t] per channel; Upper tail: q95_t STD[c,t] per channel.",
            formula_c="Median: median_c STD[c,t] per epoch; Mean: mean_c STD[c,t] per epoch; Upper tail: q95_c STD[c,t] per epoch.",
            fingerprint_spec=(
                "std_median",
                "std_upper_tail",
                f"Median channel STD per recording ({amplitude_unit})",
                f"Upper-tail channel STD per recording ({amplitude_unit})",
            ),
            heatmap_variants_getter=lambda acc: acc.std_heatmap_variants_by_condition,
            heatmap_epoch_notes_getter=lambda acc: _epoch_consistency_notes(acc.std_epochs_by_condition),
            heatmap_channels_getter=lambda acc: acc.std_channels_by_condition,
            topomap_attr="std_topomap_by_condition",
            tab_token=tab_token,
        )

    def _ptp_panel() -> str:
        return _build_metric_panel(
            bundles,
            tab_name,
            df_all,
            metric_name="PtP",
            value_label=f"PtP ({amplitude_unit})",
            default_variant="Upper tail",
            run_col_by_variant={"Median": "ptp_median", "Mean": "ptp_mean", "Upper tail": "ptp_upper_tail"},
            channel_extractor_by_variant={
                "Median": lambda acc: acc.ptp_dist_by_condition,
                "Mean": lambda acc: acc.ptp_dist_mean_by_condition,
                "Upper tail": lambda acc: acc.ptp_dist_upper_by_condition,
            },
            epoch_extractor_by_variant={
                "Median": lambda acc: _ptp_epoch_map(acc, "q50"),
                "Mean": lambda acc: _ptp_epoch_map(acc, "mean"),
                "Upper tail": lambda acc: _ptp_epoch_map(acc, "q95"),
            },
            formula_a="Upper tail (default): q95_c(q99_t PtP[c,t]); Mean: mean_c(mean_t PtP[c,t]); Median: median_c(q95_t PtP[c,t]).",
            formula_b="Upper tail (default): q99_t PtP[c,t] per channel; Mean: mean_t PtP[c,t] per channel; Median: stored central channel summary.",
            formula_c="Upper tail (default): q95_c PtP[c,t] per epoch; Mean: mean_c PtP[c,t] per epoch; Median: median_c PtP[c,t] per epoch.",
            fingerprint_spec=(
                "ptp_median",
                "ptp_upper_tail",
                f"Median channel PtP per recording ({amplitude_unit})",
                f"Upper-tail channel PtP per recording ({amplitude_unit})",
            ),
            heatmap_variants_getter=lambda acc: acc.ptp_heatmap_variants_by_condition,
            heatmap_epoch_notes_getter=lambda acc: _epoch_consistency_notes(acc.ptp_epochs_by_condition),
            heatmap_channels_getter=lambda acc: acc.ptp_channels_by_condition,
            topomap_attr="ptp_topomap_by_condition",
            tab_token=tab_token,
        )

    def _psd_panel() -> str:
        return _build_metric_panel(
            bundles,
            tab_name,
            df_all,
            metric_name="PSD mains ratio",
            value_label="Relative amplitude (unitless)",
            default_variant="Mean",
            run_col_by_variant={"Median": "mains_ratio", "Mean": "mains_ratio", "Upper tail": "mains_harmonics_ratio"},
            channel_extractor_by_variant={
                "Median": lambda acc: acc.psd_ratio_by_condition,
                "Mean": lambda acc: acc.psd_ratio_by_condition,
                "Upper tail": lambda acc: acc.psd_harmonics_ratio_by_condition,
            },
            epoch_extractor_by_variant={"Median": lambda _acc: {}, "Mean": lambda _acc: {}, "Upper tail": lambda _acc: {}},
            formula_a="Mean/Median: mean_c mains_ratio[c]; Upper tail: mean_c harmonics_ratio[c].",
            formula_b="Mean/Median: mains_ratio[c] per channel; Upper tail: harmonics_ratio[c] per channel.",
            formula_c="Not available: epoch-wise PSD summaries are not stored.",
            fingerprint_spec=(
                "mains_ratio",
                "mains_harmonics_ratio",
                "Mains relative amplitude per recording",
                "Harmonics relative amplitude per recording",
            ),
            topomap_attr="psd_topomap_by_condition",
            tab_token=tab_token,
        )

    def _ecg_panel() -> str:
        return _build_metric_panel(
            bundles,
            tab_name,
            df_all,
            metric_name="ECG correlation",
            value_label="|r| (unitless)",
            default_variant="Mean",
            run_col_by_variant={"Median": "ecg_mean_abs_corr", "Mean": "ecg_mean_abs_corr", "Upper tail": "ecg_p95_abs_corr"},
            channel_extractor_by_variant={
                "Median": lambda acc: acc.ecg_corr_by_condition,
                "Mean": lambda acc: acc.ecg_corr_by_condition,
                "Upper tail": lambda acc: acc.ecg_corr_by_condition,
            },
            epoch_extractor_by_variant={"Median": lambda _acc: {}, "Mean": lambda _acc: {}, "Upper tail": lambda _acc: {}},
            formula_a="Mean/Median: mean_c |r[c]|; Upper tail: q95_c |r[c]|.",
            formula_b="Channel values are |r[c]|; median and mean variants coincide in stored outputs.",
            formula_c="Not available: epoch-wise ECG summaries are not stored.",
            fingerprint_spec=(
                "ecg_mean_abs_corr",
                "ecg_p95_abs_corr",
                "Mean |ECG correlation| per recording",
                "Upper-tail |ECG correlation| per recording",
            ),
            topomap_attr="ecg_topomap_by_condition",
            tab_token=tab_token,
        )

    def _eog_panel() -> str:
        return _build_metric_panel(
            bundles,
            tab_name,
            df_all,
            metric_name="EOG correlation",
            value_label="|r| (unitless)",
            default_variant="Mean",
            run_col_by_variant={"Median": "eog_mean_abs_corr", "Mean": "eog_mean_abs_corr", "Upper tail": "eog_p95_abs_corr"},
            channel_extractor_by_variant={
                "Median": lambda acc: acc.eog_corr_by_condition,
                "Mean": lambda acc: acc.eog_corr_by_condition,
                "Upper tail": lambda acc: acc.eog_corr_by_condition,
            },
            epoch_extractor_by_variant={"Median": lambda _acc: {}, "Mean": lambda _acc: {}, "Upper tail": lambda _acc: {}},
            formula_a="Mean/Median: mean_c |r[c]|; Upper tail: q95_c |r[c]|.",
            formula_b="Channel values are |r[c]|; median and mean variants coincide in stored outputs.",
            formula_c="Not available: epoch-wise EOG summaries are not stored.",
            fingerprint_spec=(
                "eog_mean_abs_corr",
                "eog_p95_abs_corr",
                "Mean |EOG correlation| per recording",
                "Upper-tail |EOG correlation| per recording",
            ),
            topomap_attr="eog_topomap_by_condition",
            tab_token=tab_token,
        )

    def _muscle_panel() -> str:
        return _build_metric_panel(
            bundles,
            tab_name,
            df_all,
            metric_name="Muscle score",
            value_label="Muscle score (z-score)",
            default_variant="Median",
            run_col_by_variant={"Median": "muscle_median", "Mean": "muscle_mean", "Upper tail": "muscle_p95"},
            channel_extractor_by_variant={
                "Median": lambda acc: _run_values_by_condition_from_acc(acc, "muscle_median"),
                "Mean": lambda acc: _run_values_by_condition_from_acc(acc, "muscle_mean"),
                "Upper tail": lambda acc: _run_values_by_condition_from_acc(acc, "muscle_p95"),
            },
            epoch_extractor_by_variant={
                "Median": lambda acc: _muscle_epoch_map(acc, "q50"),
                "Mean": lambda acc: _muscle_epoch_map(acc, "mean"),
                "Upper tail": lambda acc: _muscle_epoch_map(acc, "q95"),
            },
            formula_a="Median: median_t score[t] per run; Mean: mean_t score[t] per run; Upper tail: q95_t score[t] per run.",
            formula_b="Stored run-level summaries are reused for this panel (single channel-agnostic score sequence per run).",
            formula_c=("Values are each second's highest score, max over t in second s of score[t], per run; "
                       "variants summarize the pooled seconds."),
            fingerprint_spec=(
                "muscle_median",
                "muscle_p95",
                "Median muscle score per recording",
                "Upper-tail muscle score per recording",
            ),
            tab_token=tab_token,
        )

    panels = kept([("STD", _std_panel), ("PtP", _ptp_panel), ("PSD", _psd_panel), ("ECG", _ecg_panel),
                   ("EOG", _eog_panel), ("Muscle", _muscle_panel)], SECTION_OF)
    return metric_details_section_html(
        f"multi-metric-details-{tab_token}",
        [(label, panel()) for label, panel in panels],
        "Distribution and fingerprint plots merge all datasets in shared metric views. "
        "Heatmaps and topographic maps are organized in dataset-specific subtabs.",
    )


def _build_multi_cumulative_section(
    bundles: Sequence[SampleBundle],
    tab_name: str,
    amplitude_unit: str,
) -> str:
    specs = kept([
        ("STD", lambda acc: acc.std_dist_by_condition, "STD ECDF (all datasets/tasks)", f"STD ({amplitude_unit})",
         "Cumulative distribution of channel-level STD summaries across all datasets/tasks."),
        ("PtP", lambda acc: acc.ptp_dist_by_condition, "PtP ECDF (all datasets/tasks)", f"PtP ({amplitude_unit})",
         "Cumulative distribution of channel-level PtP summaries across all datasets/tasks."),
        ("PSD", lambda acc: acc.psd_ratio_by_condition, "Mains relative amplitude ECDF (all datasets/tasks)",
         "Mains ratio", "Cumulative distribution of mains relative amplitude across all datasets/tasks."),
        ("ECG", lambda acc: acc.ecg_corr_by_condition, "ECG |r| ECDF (all datasets/tasks)", "|r|",
         "Cumulative distribution of ECG correlation magnitudes across all datasets/tasks."),
        ("EOG", lambda acc: acc.eog_corr_by_condition, "EOG |r| ECDF (all datasets/tasks)", "|r|",
         "Cumulative distribution of EOG correlation magnitudes across all datasets/tasks."),
        ("Muscle", lambda acc: acc.muscle_scalar_by_condition, "Muscle score ECDF (all datasets/tasks)",
         "Muscle score", "Cumulative distribution of muscle-score summaries across all datasets/tasks."),
    ], SECTION_OF)

    return (
        "<section>"
        "<h2>Cumulative distributions</h2>"
        "<p>Each curve corresponds to one '<dataset> | <task>' group plus '<dataset> | all tasks'.</p>"
        + "".join(_figure_block(_make_ecdf_figure(_collect_labeled_values_from_bundles(bundles, tab_name, values),
                                                  title, x_title), text)
                  for _name, values, title, x_title, text in specs)
        + "</section>"
    )


def _summary_metrics(amplitude_unit: str) -> List[Tuple[str, str, str, str]]:
    """The summary strip's metrics: (name, run-table column, axis label,
    color), those of the sections the page builds."""
    return kept([
        ("STD", "std_mean", f"STD ({amplitude_unit})", "#2A6FBB"),
        ("PtP", "ptp_mean", f"PtP ({amplitude_unit})", "#2B9348"),
        ("PSD", "mains_ratio", "Mains relative amplitude", "#E07A00"),
        ("ECG", "ecg_mean_abs_corr", "ECG |r| mean", "#C23B22"),
        ("EOG", "eog_mean_abs_corr", "EOG |r| mean", "#7B5CC4"),
        ("Muscle", "muscle_mean", "Muscle mean score", "#0B8F8C"),
    ], SECTION_OF)


def _summary_distribution_cards_html(
    df: pd.DataFrame,
    *,
    amplitude_unit: str,
    summary_group_id: str,
    channels_by_metric: Dict[str, str],
) -> str:
    metric_defs = _summary_metrics(amplitude_unit)

    def _cards_for(defs: Sequence[Tuple[str, str, str, str]]) -> str:
        cards = [summary_card_html(df, col, metric_name, y_label, color, channels_by_metric.get(metric_name, "n/a"))
                 for metric_name, col, y_label, color in defs]
        return f"<div class='summary-dist-grid' data-summary-group='{summary_group_id}'>" + "".join(cards) + "</div>"

    return (
        noise_category_blocks_html(metric_defs, _cards_for)
        + summary_shared_controls_panel_html(summary_group_id)
        + (
            "<div class='summary-shared-note'><strong>How to interpret:</strong> "
            "Each panel is one metric. One dot is one recording summary (subject x task x run); hover shows recording entities. "
            "Violin + box represent pooled recording distribution. "
            "Units: STD/PtP use amplitude units shown on each y-axis, PSD is mains relative amplitude, ECG/EOG are |r| magnitudes, and Muscle is score."
            "</div>"
        )
    )


def _plot_summary_distribution_datasets(
    df: pd.DataFrame,
    value_col: str,
    *,
    title: str,
    y_label: str,
    color: str = "#2A6FBB",
) -> Optional["go.Figure"]:
    """One-panel distribution where each dot is one *dataset*.

    The dot is the mean of that dataset's recording-level values, so datasets
    are comparable regardless of how many recordings each contributes. Hover
    shows the dataset id, its recording count and the spread of its values.
    """
    if df.empty or value_col not in df.columns or "sample_id" not in df.columns:
        return None

    work = df[["sample_id", value_col]].copy()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.loc[np.isfinite(work[value_col].to_numpy(dtype=float))]
    if work.empty:
        return None

    grouped = work.groupby(work["sample_id"].astype(str))[value_col]
    stats = grouped.agg(["mean", "std", "count", "min", "max"]).reset_index()
    stats = stats.rename(columns={"sample_id": "dataset"}).sort_values("dataset")
    vals = stats["mean"].to_numpy(dtype=float)
    if vals.size == 0:
        return None

    hover = [
        f"dataset={row.dataset}"
        f"<br>mean={row.mean:.4g}"
        + (f"<br>sd={row.std:.4g}" if np.isfinite(row.std) else "")
        + f"<br>n recordings={int(row.count)}"
        f"<br>range=[{row.min:.4g}, {row.max:.4g}]"
        for row in stats.itertuples()
    ]

    x_center = np.zeros(vals.size, dtype=float)
    rng = np.random.default_rng(17)
    x_jitter = x_center + rng.uniform(-0.10, 0.10, size=vals.size)
    ds_codes = np.arange(vals.size, dtype=float)
    _cmin = float(ds_codes.min())
    _cmax = float(ds_codes.max()) if ds_codes.size > 1 else _cmin + 1.0

    fig = go.Figure()
    if vals.size > 1:
        add_pooled_violin_and_box(fig, x_center, vals, color, f"all datasets (n={vals.size})")
    fig.add_trace(
        go.Scattergl(
            x=x_jitter,
            y=vals,
            mode="markers",
            marker={
                "size": 11.0,
                "color": ds_codes,
                "colorscale": "Turbo",
                "cmin": _cmin,
                "cmax": _cmax,
                "opacity": 0.85,
                "line": {"width": 0.6, "color": "rgba(20,20,20,0.6)"},
                "showscale": False,
            },
            customdata=np.stack([np.asarray(hover, dtype=object)], axis=-1),
            hovertemplate="%{customdata[0]}<extra></extra>",
            name="datasets",
            showlegend=False,
        )
    )
    pooled_strip_layout(fig, title=title, y_label=y_label, unit="datasets", n=vals.size)
    return fig


def _summary_distribution_dataset_cards_html(
    df: pd.DataFrame,
    *,
    amplitude_unit: str,
    summary_group_id: str,
) -> str:
    """Cards for the 'Dataset means' tab: one dot per dataset."""
    metric_defs = _summary_metrics(amplitude_unit)

    def _cards_for(defs: Sequence[Tuple[str, str, str, str]]) -> str:
        cards: List[str] = []
        for metric_name, col, y_label, color in defs:
            fig = _plot_summary_distribution_datasets(
                df, col, title=metric_name, y_label=y_label, color=color
            )
            if fig is None:
                n_ds = 0
                body = "<p>No dataset-level values available for this metric.</p>"
            else:
                sub = df[["sample_id", col]].copy() if col in df.columns else pd.DataFrame()
                if sub.empty:
                    n_ds = 0
                else:
                    sub[col] = pd.to_numeric(sub[col], errors="coerce")
                    sub = sub.loc[np.isfinite(sub[col].to_numpy(dtype=float))]
                    n_ds = int(sub["sample_id"].astype(str).nunique())
                body = (
                    "<div class='fig summary-strip-fig'>"
                    + figure_to_div(fig, include_axis_size_control=False, include_plot_controls=False)
                    + "</div>"
                )
            cards.append(
                "<div class='summary-dist-card'>"
                + f"<div class='summary-card-meta'>N datasets={n_ds}</div>"
                + body
                + "</div>"
            )
        return f"<div class='summary-dist-grid' data-summary-group='{summary_group_id}'>" + "".join(cards) + "</div>"

    return (
        "<div class='summary-category-block'>"
        "<h3>Environmental/Hardware noise</h3>"
        + _cards_for(metric_defs[:3])
        + "</div>"
        "<div class='summary-category-block'>"
        "<h3>Physiological noise</h3>"
        + _cards_for(metric_defs[3:])
        + "</div>"
        # The same shared bar as every other summary grid, so these plots have
        # controls and follow the report's Plot settings.
        + summary_shared_controls_panel_html(summary_group_id)
        + (
            "<div class='summary-shared-note'><strong>How to interpret:</strong> "
            "Each panel is one metric and <strong>one dot is one dataset</strong>: the mean over all of that "
            "dataset's recording-level summaries. Hover shows the dataset id, its recording count, the "
            "standard deviation across its recordings and their range. Violin + box describe the spread "
            "<em>between</em> datasets, so a dataset sitting far from the bulk is an outlier relative to the "
            "rest of the collection rather than to individual recordings. "
            "Units: STD/PtP use amplitude units shown on each y-axis, PSD is mains relative amplitude, "
            "ECG/EOG are |r| magnitudes, and Muscle is score."
            "</div>"
        )
    )


def _build_multi_reference_provenance_section(
    bundles: Sequence[SampleBundle],
    tab_name: str,
) -> str:
    """Per-dataset + pooled ECG/EOG provenance for the multi-dataset report."""
    df_all = _tab_dataframe(bundles, tab_name)
    if df_all.empty:
        return ""
    if not any(c in df_all.columns for c in ("ecg_signal_source", "eog_signal_source")):
        return ""

    sources = sorted(
        {str(v) for c in ("ecg_signal_source", "eog_signal_source") if c in df_all.columns
         for v in df_all[c].astype(str).unique() if str(v) not in ("n/a", "", "None")}
    )
    if not sources:
        return ""

    def _row(label: str, dff: pd.DataFrame) -> str:
        cells = [f"<td>{label}</td>"]
        base = dff.drop_duplicates(subset=["run_key"]) if "run_key" in dff.columns else dff
        for metric, col in (("ECG", "ecg_signal_source"), ("EOG", "eog_signal_source")):
            if col not in base.columns:
                cells.append("<td>n/a</td>")
                continue
            vals = base[col].astype(str)
            vals = vals[~vals.isin(["n/a", "", "None"])]
            total = int(vals.shape[0])
            if total == 0:
                cells.append("<td>n/a</td>")
                continue
            counts = vals.value_counts()
            parts = [f"{describe_source(s, short=True)} {int(n)} ({100.0*int(n)/total:.0f}%)"
                     for s, n in counts.items()]
            cells.append("<td>" + " &nbsp;·&nbsp; ".join(parts) + f" <em>[n={total}]</em></td>")
        return "<tr>" + "".join(cells) + "</tr>"

    rows = [_row("<strong>All datasets</strong>", df_all)]
    for bundle in bundles:
        dff = df_all.loc[df_all["sample_id"].astype(str) == bundle.sample_id]
        if dff.empty:
            continue
        rows.append(_row(bundle.sample_id, dff))

    # Each reference plugin's use across the whole collection: without this a
    # run where a plugin (e.g. MEGnet) failed everywhere looks the same as one
    # where it was never on.
    base_all = (df_all.drop_duplicates(subset=["run_key", "sample_id"])
                if {"run_key", "sample_id"}.issubset(df_all.columns) else df_all)
    avail = contribution_html(base_all, ("ecg_signal_source", "eog_signal_source"),
                              scope="in this collection", group_col="sample_id",
                              n_groups=len(bundles))

    return (
        "<section><h2>ECG/EOG signal provenance</h2>" + avail +
        "<table class='meta-table'><thead><tr><th>Dataset</th>"
        "<th>ECG reference</th><th>EOG reference</th></tr></thead><tbody>"
        + "".join(rows) +
        "</tbody></table>"
        "<p class='summary-shared-note'><strong>How to read this:</strong> ECG and EOG metrics are "
        "computed against a reference signal. Ideally that is a recorded channel; when none exists "
        "MEEGqc reconstructs one from the MEG sensors, and a plugin such as MEGnet can supply a synthetic component "
        "instead. Values computed against reconstructed or synthetic references are not directly "
        "comparable with those from a recorded channel, so when comparing datasets check that they "
        "share a provenance before reading anything into a difference in their ECG/EOG dots."
        "</p></section>"
    )


def _build_multi_summary_distributions_section(
    bundles: Sequence[SampleBundle],
    tab_name: str,
    *,
    amplitude_unit: str,
    is_combined: bool,
    tab_token: str,
) -> str:
    """Summary distributions for multi-dataset QA (pooled + per-dataset subtabs)."""
    df_all = _tab_dataframe(bundles, tab_name)
    if df_all.empty:
        return "<section><h2>Summary distributions</h2><p>No run-level summaries are available.</p></section>"

    dist_tabs: List[Tuple[str, str]] = []
    base_group_token = f"multi-summary-dist-{tab_token}"

    def _ch_count_map_for_acc(acc: ChTypeAccumulator) -> Dict[str, int]:
        def _finite_count(values_by_condition: Dict[str, List[float]]) -> int:
            total = 0
            for vals in values_by_condition.values():
                arr = np.asarray(vals, dtype=float).reshape(-1)
                total += int(np.isfinite(arr).sum())
            return int(total)

        return {
            "STD": _finite_count(acc.std_dist_by_condition),
            "PtP": _finite_count(acc.ptp_dist_by_condition),
            "PSD": _finite_count(acc.psd_ratio_by_condition),
            "ECG": _finite_count(acc.ecg_corr_by_condition),
            "EOG": _finite_count(acc.eog_corr_by_condition),
            "Muscle": _finite_count(acc.muscle_scalar_by_condition),
        }

    pooled_counts_raw: Dict[str, List[int]] = defaultdict(list)
    for bundle in bundles:
        acc = bundle.tab_accumulators.get(tab_name)
        if acc is None:
            continue
        for metric, n_ch in _ch_count_map_for_acc(acc).items():
            if int(n_ch) > 0:
                pooled_counts_raw[metric].append(int(n_ch))

    pooled_channels_by_metric: Dict[str, str] = {}
    for metric in ["STD", "PtP", "PSD", "ECG", "EOG", "Muscle"]:
        vals = pooled_counts_raw.get(metric, [])
        if not vals:
            pooled_channels_by_metric[metric] = "n/a"
        else:
            pooled_channels_by_metric[metric] = str(int(np.sum(vals)))

    dist_tabs.append(
        (
            "Pooled sample",
            _summary_distribution_cards_html(
                df_all,
                amplitude_unit=amplitude_unit,
                summary_group_id=f"{base_group_token}-pooled",
                channels_by_metric=pooled_channels_by_metric,
            ),
        )
    )
    # One dot per dataset (mean of that dataset's recordings), so the whole
    # collection can be compared at a glance instead of dataset-by-dataset.
    dist_tabs.append(
        (
            "Dataset means",
            _summary_distribution_dataset_cards_html(
                df_all,
                amplitude_unit=amplitude_unit,
                summary_group_id=f"{base_group_token}-datasetmeans",
            ),
        )
    )
    for bundle in bundles:
        dff = df_all.loc[df_all["sample_id"].astype(str) == bundle.sample_id].copy()
        if dff.empty:
            continue
        acc = bundle.tab_accumulators.get(tab_name)
        channel_map_int = _ch_count_map_for_acc(acc) if acc is not None else {}
        channel_map = {k: (str(int(v)) if int(v) > 0 else "n/a") for k, v in channel_map_int.items()}
        dist_tabs.append(
            (
                bundle.sample_id,
                _summary_distribution_cards_html(
                    dff,
                    amplitude_unit=amplitude_unit,
                    summary_group_id=f"{base_group_token}-{_sanitize_token(bundle.sample_id)}",
                    channels_by_metric=channel_map,
                ),
            )
        )

    topo_specs = [
        ("STD", "std_topomap_by_condition", "std_topomap_count_by_condition", f"STD ({amplitude_unit})"),
        ("PtP", "ptp_topomap_by_condition", "ptp_topomap_count_by_condition", f"PtP ({amplitude_unit})"),
        ("PSD", "psd_topomap_by_condition", "psd_topomap_count_by_condition", "Mains relative amplitude"),
        ("ECG", "ecg_topomap_by_condition", "ecg_topomap_count_by_condition", "ECG |r| mean"),
        ("EOG", "eog_topomap_by_condition", "eog_topomap_count_by_condition", "EOG |r| mean"),
        ("Muscle", "", "", "Muscle mean score"),
    ]
    sample_topo_tabs: List[Tuple[str, str]] = []
    for bundle in bundles:
        acc = bundle.tab_accumulators.get(tab_name)
        if acc is None:
            continue
        metric_tabs: List[Tuple[str, str]] = []
        for idx, (metric_name, payload_attr, count_attr, color_title) in kept(enumerate(topo_specs), SECTION_OF,
                                                                              _named):
            if not payload_attr:
                metric_tabs.append((metric_name, "<p>Topographic maps are not available for this metric in stored outputs.</p>"))
                continue
            payloads = getattr(acc, payload_attr, {})
            counts = getattr(acc, count_attr, {}) if count_attr else None
            pooled = _pooled_topomap_payload(payloads, counts)
            if pooled is None:
                metric_tabs.append((metric_name, "<p>Topographic maps are not available for this metric in stored outputs.</p>"))
                continue
            fig2d = plot_topomap_if_available(
                pooled,
                title=f"{metric_name} pooled channel footprint ({bundle.sample_id})",
                color_title=color_title,
            )
            fig3d = plot_topomap_3d_if_available(
                pooled,
                title=f"{metric_name} pooled channel footprint (3D) ({bundle.sample_id})",
                color_title=color_title,
            )
            views: List[Tuple[str, str]] = []
            if fig2d is not None:
                views.append(("2D", _figure_block(fig2d, "Each channel value is pooled across all recordings and tasks for this dataset.")))
            if fig3d is not None:
                views.append(("3D", _figure_block(fig3d, "3D view of the same pooled channel values for this dataset.")))
            metric_tabs.append(
                (
                    metric_name,
                    subtabs_html(
                        f"multi-summary-topo-{tab_token}-{bundle.sample_id}-{re.sub(r'[^a-z0-9]+', '-', metric_name.lower())}-{idx}",
                        views,
                        level=4,
                    ) if views else "<p>Topographic maps are not available for this metric.</p>",
                )
            )
        sample_topo_tabs.append(
            (
                bundle.sample_id,
                subtabs_html(
                    f"multi-summary-topo-metric-{tab_token}-{bundle.sample_id}",
                    metric_tabs,
                    level=3,
                ),
            )
        )

    topo_html = subtabs_html(f"multi-summary-topo-samples-{tab_token}", sample_topo_tabs, level=2) if sample_topo_tabs else "<p>Topographic maps are not available.</p>"

    return (
        "<section>"
        "<h2>Summary distributions</h2>"
        "<p>Task-agnostic compact view. One dot equals one recording summary; hover contains recording entities.</p>"
        + subtabs_html(f"multi-summary-dist-{tab_token}", dist_tabs, level=2)
        + "<h3>Pooled channel topomaps by dataset</h3>"
        + topo_html
        + "</section>"
    )


def _build_dataset_subtab_section(
    bundles: Sequence[SampleBundle],
    tab_name: str,
    *,
    section_title: str,
    section_intro: str,
    section_builder: Callable[[ChTypeAccumulator, str, bool], str],
    amplitude_unit: str,
    is_combined: bool,
    tab_token: str,
) -> str:
    sample_tabs: List[Tuple[str, str]] = []
    for bundle in bundles:
        acc = bundle.tab_accumulators.get(tab_name)
        if acc is None or acc.run_count == 0:
            continue
        section_html = section_builder(acc, amplitude_unit, is_combined)
        sample_tabs.append((bundle.sample_id, _strip_outer_section(section_html)))

    if not sample_tabs:
        return f"<section><h2>{section_title}</h2><p>No dataset content is available for this tab.</p></section>"

    return (
        "<section>"
        f"<h2>{section_title}</h2>"
        f"<p>{section_intro}</p>"
        + subtabs_html(
            f"multi-{tab_token}-{_sanitize_token(section_title)}-datasets",
            sample_tabs,
            level=2,
        )
        + "</section>"
    )


def _build_tab_content(
    bundles: Sequence[SampleBundle],
    tab_name: str,
) -> str:
    is_combined = tab_name == "Combined (mag+grad)"
    if is_combined:
        amplitude_unit = "mixed fT-based MEG units (all channels)"
        tab_token = "combined"
    elif tab_name == "MAG":
        amplitude_unit = "femtoTesla (fT)"
        tab_token = "mag"
    elif tab_name == "EEG":
        amplitude_unit = "microVolts (µV)"
        tab_token = "eeg"
    else:
        amplitude_unit = gradiometer_unit(set().union(*[
            bundle.tab_accumulators[tab_name].amplitude_units for bundle in bundles
            if tab_name in bundle.tab_accumulators]))
        tab_token = "grad"

    cohort_section = _build_dataset_subtab_section(
        bundles,
        tab_name,
        section_title="Cohort QA overview",
        section_intro="Same cohort QA view as the single-dataset report, shown per dataset.",
        section_builder=lambda acc, unit, combined: _build_cohort_overview_section(acc, amplitude_unit=unit, is_combined=combined),
        amplitude_unit=amplitude_unit,
        is_combined=is_combined,
        tab_token=tab_token,
    )

    tasks_section = _build_dataset_subtab_section(
        bundles,
        tab_name,
        section_title="QA metrics across tasks",
        section_intro="Same task profiles as the single-dataset report, shown per dataset.",
        section_builder=lambda acc, unit, combined: _build_condition_effect_section(acc, amplitude_unit=unit, is_combined=combined),
        amplitude_unit=amplitude_unit,
        is_combined=is_combined,
        tab_token=tab_token,
    )

    details_section = _build_multi_metric_details_section(
        bundles,
        tab_name,
        amplitude_unit=amplitude_unit,
        is_combined=is_combined,
        tab_token=tab_token,
    )

    cumulative_section = _build_multi_cumulative_section(
        bundles,
        tab_name,
        amplitude_unit=amplitude_unit,
    )

    sections = [
        (
            "Summary distributions",
            _build_multi_summary_distributions_section(
                bundles,
                tab_name,
                amplitude_unit=amplitude_unit,
                is_combined=is_combined,
                tab_token=tab_token,
            ),
        ),
        ("Cohort QA overview", cohort_section),
        ("QA metrics across tasks", tasks_section),
        ("QA metrics details", details_section),
        ("Cumulative distributions", cumulative_section),
    ]

    # ECG/EOG provenance: how many recordings used a real channel, an MNE
    # reconstruction, or a plugin's synthetic component - per dataset and pooled.
    # Without this, a plugin such as MEGnet is invisible above the single-recording report even
    # though the calculation module records it for every recording.
    # It belongs to ECG and EOG: built when the page builds either.
    prov_html = _build_multi_reference_provenance_section(bundles, tab_name) if builds(PROVENANCE) else ""
    if prov_html:
        sections.append(("ECG/EOG signal provenance", prov_html))

    return subtabs_html(f"multi-main-{tab_token}", sections, level=1)


def _tab_bundles(bundles: Sequence[SampleBundle], tab_name: str) -> List[SampleBundle]:
    """The datasets as a top tab's process is given them: each with that
    tab's accumulator only (what :func:`_build_tab_content` reads of them,
    with its ``sample_id``), nothing else of its own."""
    return [replace(bundle, settings_snapshot={}, provenance={},
                    tab_accumulators={name: acc for name, acc in bundle.tab_accumulators.items() if name == tab_name})
            for bundle in bundles]


def _provenance_html(bundles: Sequence[SampleBundle], modality_label: str) -> str:
    """For each dataset whose recordings were computed by different MEEGqc
    versions or settings, the sentence saying so (nothing when none is)."""
    modality = str(modality_label).lower()
    sentences = [bundle.provenance.get(modality, "") for bundle in bundles]
    return "".join(f"<p><strong>Versions:</strong> {html.escape(s)}</p>" for s in sentences if s)


def _build_multi_dataset_report_html(
    bundles: Sequence[SampleBundle],
    tab_order: Sequence[str],
    modality_label: str = "",
    report_options: ReportOptions = ReportOptions(),
    n_jobs: int = 1,
) -> str:
    """``report_options``: how the page is built (:mod:`meg_qc.plotting.report_options`:
    ``values_once``, :mod:`meg_qc.plotting.shared_values`; ``sections``, the
    dataset QA report's ``SECTION_OF``; a page built with any option not its
    default says so under its header; ``tabs_side_by_side``, its top tabs
    built side by side, at most ``n_jobs`` at a time, each given only its own
    accumulators: :mod:`meg_qc.plotting.tab_processes`)."""
    from meg_qc.plotting.universal_plots import build_settings_tab_html, SETTINGS_TAB_CSS as settings_css
    values_once = report_options.values_once
    start_page(options=report_options, level="multi")
    generated = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    version = getattr(meg_qc, "__version__", "unknown")
    # Title/"Datasets" line list only the datasets actually compared in THIS
    # (per-modality) report — the caller passes the modality-specific bundles.
    sample_names = ", ".join(bundle.sample_id for bundle in bundles)
    title_suffix = f" ({modality_label})" if modality_label else ""

    tab_buttons = []
    tab_divs = []
    workers = workers_for(report_options, n_jobs, len(tab_order))
    contents = tab_contents(_build_tab_content,
                            [(_tab_bundles(bundles, tab) if workers > 1 else bundles, tab) for tab in tab_order],
                            workers)
    for idx, (tab, content) in enumerate(zip(tab_order, contents)):
        tab_id = f"tab-{idx}"
        active_class = " active" if idx == 0 else ""
        tab_buttons.append(f"<button class='tab-btn{active_class}' data-target='{tab_id}'>{tab}</button>")
        tab_divs.append(f"<div id='{tab_id}' class='tab-content{active_class}'>{content}</div>")

    # Dedicated Settings tab: each dataset's QA-safe settings snapshot plus the
    # machine-readable dataset/derivatives paths (kept out of the page body so
    # nothing overflows its box).
    settings_pairs = [(bundle.sample_id, bundle.settings_snapshot) for bundle in bundles]
    mr_rows = [
        f"{bundle.sample_id}: dataset={bundle.dataset_shown}, derivatives={bundle.derivatives_shown}"
        for bundle in bundles
    ]
    settings_tab_id = f"tab-{len(tab_order)}"
    settings_content = build_settings_tab_html(
        settings_pairs,
        intro="The QA-safe parameters used to compute each dataset in this comparison.",
        machine_readable_rows=mr_rows,
        machine_readable_intro="Dataset and derivatives paths consumed for this report.",
    )
    tab_buttons.append(f"<button class='tab-btn' data-target='{settings_tab_id}'>Settings</button>")
    tab_divs.append(f"<div id='{settings_tab_id}' class='tab-content'>{settings_content}</div>")

    lazy_payload_scripts = payload_script_tags_html()
    help_css, help_js = figure_help.page_css(), figure_help.page_js()

    return f"""
{HTML_HEAD_START}
  <title>QA multi-dataset report{title_suffix}</title>
  {plotly_js_html()}
{PAGE_CSS}
{SUMMARY_GRID_CSS}
    ul {{ margin: 6px 0 0 16px; }}
{TABLE_CSS}
{styles_end_and_loading_html(settings_css, _PLOT_SETTINGS_CSS + help_css, _PLOT_SETTINGS_HTML)}
          <h1>MEEGqc QA multi-dataset report{title_suffix}</h1>
          <p><strong>Generated:</strong> {generated}</p>
          <p><strong>MEEGqc version:</strong> {version}</p>
          <p><strong>Datasets:</strong> {sample_names}</p>
          {_provenance_html(bundles, modality_label)}{note_html(report_options, SECTION_OF.values())}<p><strong>Important:</strong> This report mirrors the group QA structure while comparing multiple datasets within each channel-type tab. Dataset paths and settings snapshots are in the dedicated <em>Settings</em> tab.</p>
        </div>
      </div>
{REPORT_TOOLS_HTML}
{tab_row_html("".join(tab_buttons))}
      {"".join(tab_divs)}
{BODY_END_HTML}
  {lazy_payload_scripts}
{script_start_js(values_once)}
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
          payloadEl.textContent = '';
          if (payloadEl.parentNode) {{
            payloadEl.parentNode.removeChild(payloadEl);
          }}
          return payload;
        }} catch (err) {{
          return null;
        }}
      }}
{HIDE_LOADING_JS}{CONTROL_FORMS_JS}

      function runPlotlyControlAction(plotEl, control) {{
        if (typeof Plotly === 'undefined' || !plotEl || !control) {{
          return;
        }}
{PLOTLY_CONTROL_RUN_JS}
      }}
{CONTROLS_AND_SUMMARY_BARS_JS}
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


def make_multi_dataset_plots_meg_qc(
    dataset_paths: Sequence[str],
    derivatives_bases: Optional[Sequence[Optional[str]]] = None,
    output_report_path: Optional[str] = None,
    n_jobs: int = 1,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    output_layout: str = "bids",
    report_options: ReportOptions = ReportOptions(),
) -> Dict[str, Path]:
    """Build one HTML report comparing multiple MEGqc datasets.

    Parameters
    ----------
    dataset_paths
        Paths to two or more BIDS datasets.
    derivatives_bases
        Optional list (same length as ``dataset_paths``) of external derivatives
        parent folders. Use ``None`` for default in-dataset derivatives.
    output_report_path
        Optional explicit output path for the final HTML report.
    n_jobs
        Number of worker processes that make a dataset's recording summaries
        when outputs of an earlier version lack them. Use ``1`` for
        sequential mode, or ``-1`` for all cores.
    analysis_mode
        Analysis root selection mode (``non-profile``, ``new-profile``, ``reuse-profile``, ``latest-profile``).
    analysis_id
        Profile ID used with ``analysis_mode='reuse-profile'``.
    output_layout
        External output layout used to resolve every entry in
        ``derivatives_bases``.
    report_options
        How the report is built (:mod:`meg_qc.plotting.report_options`).

    Returns
    -------
    dict
        Mapping ``{"report": Path(...)}`` for the generated report.
    """
    n_jobs = _normalize_n_jobs(n_jobs)
    if not dataset_paths:
        print("___MEGqc___: Multi-sample QA: no datasets were provided.")
        return {}
    if len(dataset_paths) < 2:
        print("___MEGqc___: Multi-sample QA: provide at least two datasets for comparison.")
        return {}

    if derivatives_bases is None:
        derivatives_bases = [None] * len(dataset_paths)
    if len(derivatives_bases) != len(dataset_paths):
        raise ValueError("derivatives_bases must be None or have same length as dataset_paths")

    bundles: List[SampleBundle] = []
    for ds_path, der_base in zip(dataset_paths, derivatives_bases):
        bundle = _collect_sample_bundle(
            ds_path,
            der_base,
            n_jobs=n_jobs,
            output_layout=output_layout,
            analysis_mode=analysis_mode,
            analysis_id=analysis_id,
        )
        if bundle is not None:
            bundles.append(bundle)

    if len(bundles) < 2:
        print("___MEGqc___: Multi-sample QA: fewer than two datasets had usable derivatives.")
        return {}

    # ── Classify bundles by modality ──────────────────────────────────
    meg_tabs_all = ["Combined (mag+grad)", "MAG", "GRAD"]
    eeg_tabs_all = ["EEG"]

    def _bundle_has_modality(b, tab_name):
        acc = b.tab_accumulators.get(tab_name)
        return acc is not None and acc.run_count > 0

    meg_bundles = [b for b in bundles if any(_bundle_has_modality(b, t) for t in meg_tabs_all)]
    eeg_bundles = [b for b in bundles if _bundle_has_modality(b, "EEG")]

    # Determine primary reports dir and naming.
    # Filenames stay generic (no dataset list — long names break some file
    # systems) and carry a unique run id so repeated runs never collide and the
    # name is identical across platforms.
    run_id = dt.datetime.now().strftime(STAMP_FORMAT)

    def _write_report(report_html: str, modality: str) -> Path:
        """Into the first dataset's analysis folder; or where the path given
        says, as a dataset's report: beside it with the modality in the name
        (``report_meg.html``), or in it when it is a folder (no folder of
        the modality's)."""
        split = report_options.split_output
        if output_report_path is None:
            return write_report(report_html, path_for(bundles[0].analysis, "multi_qa_report", stamp=run_id,
                                                      modality=modality), split,
                                lambda page: write(bundles[0].analysis, "multi_qa_report", page, stamp=run_id,
                                                   modality=modality))
        default_name = path_for(bundles[0].analysis, "multi_qa_report", stamp=run_id, modality=modality).name
        return write_report(report_html, report_path(output_report_path, modality, default_name), split)

    result = {}

    # ── MEG multi-dataset report ───────────────────────────────────────
    if len(meg_bundles) >= 2:
        # Include MEG tabs that any bundle provides — tabs with missing data in
        # some bundles will show a "no data" placeholder rather than disappearing.
        meg_shared = [t for t in meg_tabs_all
                      if any(_bundle_has_modality(b, t) for b in meg_bundles)]
        if meg_shared:
            meg_html = _build_multi_dataset_report_html(meg_bundles, meg_shared, modality_label="MEG",
                                                         report_options=report_options, n_jobs=n_jobs)
            meg_path = _write_report(meg_html, "meg")
            result["meg_report"] = meg_path
            print(f"___MEGqc___: Multi-sample MEG QA report created: {meg_path}")
            meg_ids = [b.sample_id for b in meg_bundles]
            excluded = [b.sample_id for b in bundles if b not in meg_bundles]
            if excluded:
                print(f"___MEGqc___:   MEG comparison includes [{', '.join(meg_ids)}], excludes [{', '.join(excluded)}] (no MEG data)")
        else:
            print("___MEGqc___: Multi-sample QA: MEG datasets found but no shared MEG tabs across them.")
    elif len(meg_bundles) == 1:
        print(f"___MEGqc___: Multi-sample QA: only one MEG dataset ({meg_bundles[0].sample_id}), skipping MEG comparison.")

    # ── EEG multi-dataset report ───────────────────────────────────────
    if len(eeg_bundles) >= 2:
        eeg_html = _build_multi_dataset_report_html(eeg_bundles, eeg_tabs_all, modality_label="EEG",
                                                    report_options=report_options, n_jobs=n_jobs)
        eeg_path = _write_report(eeg_html, "eeg")
        result["eeg_report"] = eeg_path
        print(f"___MEGqc___: Multi-sample EEG QA report created: {eeg_path}")
        eeg_ids = [b.sample_id for b in eeg_bundles]
        excluded = [b.sample_id for b in bundles if b not in eeg_bundles]
        if excluded:
            print(f"___MEGqc___:   EEG comparison includes [{', '.join(eeg_ids)}], excludes [{', '.join(excluded)}] (no EEG data)")
    elif len(eeg_bundles) == 1:
        print(f"___MEGqc___: Multi-sample QA: only one EEG dataset ({eeg_bundles[0].sample_id}), skipping EEG comparison.")

    # ── No combined agnostic report — only per-modality reports ──────
    if not result:
        print("___MEGqc___: Multi-sample QA: could not produce any comparison reports.")

    return result
