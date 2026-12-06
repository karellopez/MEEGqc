"""Dataset-level QC plotting from Global Quality Index summary tables.

This module builds an interactive HTML QC report from the per-modality GQI
tables (``desc-GlobalQualityIndexAttempt<N>_<modality>.tsv``) produced by the
GQI calculation pipeline, found through :mod:`meg_qc.outputs` with the forms
released versions wrote (the combined table of 0.7.x included).

Public entrypoint
-----------------
``make_dataset_qc_plots_meg_qc(dataset_path, input_tsv=None, output_html=None,\n                              attempt=None, derivatives_base=None)``
"""

from __future__ import annotations

import datetime as dt
import html
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from meg_qc.plotting.reference_sources import (
    contribution_html,
    describe_source,
    format_plugin_references,
    label_for,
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
    HTML_HEAD_START,
    REPORT_TOOLS_HTML,
    BODY_END_HTML,
    PAGE_SCRIPT_VARIABLES_JS,
    script_start_js,
    tab_row_html,
    CONTROLS_AND_SUMMARY_BARS_JS,
    CONTROL_BUTTON_CSS,
    LAZY_TEARDOWN_JS,
    LOADING_CARD_CSS,
    LOADING_SCREEN_CSS,
    PLOTLY_CONTROL_ACTION_JS,
    SUBTAB_BUTTON_CSS,
    SUBTAB_SWITCH_JS,
    SUMMARY_GRID_CSS,
    TAB_BUTTON_CSS,
    TOOL_BUTTON_CSS,
)

# Shared "Plot settings" panel (issue #136) - one source of truth across reports.
from meg_qc.plotting.meg_qc_plots import (
    _PLOT_SETTINGS_CSS,
    _PLOT_SETTINGS_HTML,
    _PLOT_SETTINGS_JS,
)
from meg_qc.plotting.lazy_figures import figure_to_div, payload_script_tags_html, start_page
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

import meg_qc
from meg_qc.outputs import (
    Analysis, Found, Inventory, analysis_for, gqi_of, listed_name, names_a_file, path_for, read, report_path,
    scan, select, write,
)
from meg_qc.outputs.kinds import CURRENT, MODALITIES, STAMP_FORMAT
from meg_qc.outputs.location import (
    NON_PROFILE,
    dataset_derivatives_output,
    stored_path,
    validate_literal_dataset_names,
)
from meg_qc.summaries import CH_TYPES, TYPES_OF, calculation_inventory, prepare, provenance_note, recordings_table


METRIC_ORDER = ("GQI", "STD", "PtP", "PSD", "ECG", "EOG", "Muscle")
#: The report sections (meg_qc.plotting.report_options.SECTIONS) of the
#: QC reports' metrics (dataset and multi-dataset): a metric's sub-tab and
#: summary card are built only when its section is (the report option
#: ``sections``). The GQI, the overview's tables, the provenance and the
#: Settings tab are always built.
SECTION_OF = {"STD": "std", "PtP": "ptp", "PSD": "psd", "ECG": "ecg", "EOG": "eog", "Muscle": "muscle"}
TOP_TABS = ("Combined (mag+grad)", "MAG", "GRAD", "EEG")

@dataclass(frozen=True)
class ComponentSpec:
    """One plottable scalar component inside a QC metric tab."""

    key: str
    label: str
    unit: str
    mag_col: Optional[str] = None
    grad_col: Optional[str] = None
    eeg_col: Optional[str] = None
    global_col: Optional[str] = None


@dataclass
class QCDatasetBundle:
    """Resolved and loaded inputs for one dataset QC report source."""

    dataset_path: str
    dataset_name: str
    derivatives_root: str
    #: Where its reports go (``analysis.root``) and its inputs are read.
    analysis: Analysis
    tsv_path: Path
    cfg_path: Optional[Path]
    #: How the report names the table and the settings it read: relative to
    #: the analysis folder, POSIX (``Found.relpath``), never absolute.
    tsv_shown: str
    cfg_shown: Optional[str]
    attempt: Optional[int]
    df: pd.DataFrame
    general_settings_snapshot: dict
    gqi_settings_snapshot: dict
    #: Per modality, the dataset's DatasetRecordings (meg_qc.summaries): what
    #: says which MEEGqc versions and settings computed its recordings.
    recordings: Dict[str, pd.DataFrame]


COMPONENTS: Dict[str, List[ComponentSpec]] = {
    "GQI": [
        ComponentSpec("gqi", "Global Quality Index", "% quality", global_col="GQI"),
        ComponentSpec("pen_ch", "Variability penalty", "penalty units", global_col="GQI_penalty_ch"),
        ComponentSpec("pen_corr", "Correlational penalty", "penalty units", global_col="GQI_penalty_corr"),
        ComponentSpec("pen_mus", "Muscle penalty", "penalty units", global_col="GQI_penalty_mus"),
        ComponentSpec("pen_psd", "PSD penalty", "penalty units", global_col="GQI_penalty_psd"),
        ComponentSpec("gqi_std", "GQI STD component", "%", global_col="GQI_std_pct"),
        ComponentSpec("gqi_ptp", "GQI PtP component", "%", global_col="GQI_ptp_pct"),
        ComponentSpec("gqi_ecg", "GQI ECG component", "%", global_col="GQI_ecg_pct"),
        ComponentSpec("gqi_eog", "GQI EOG component", "%", global_col="GQI_eog_pct"),
        ComponentSpec("gqi_mus", "GQI muscle component", "%", global_col="GQI_muscle_pct"),
        ComponentSpec("gqi_psd", "GQI PSD-noise component", "%", global_col="GQI_psd_noise_pct"),
    ],
    "STD": [
        ComponentSpec(
            "std_ts_noisy",
            "Time-series noisy channels",
            "% channels",
            mag_col="STD_ts_noisy_channels_mag_percentage",
            grad_col="STD_ts_noisy_channels_grad_percentage",
            eeg_col="STD_ts_noisy_channels_eeg_percentage",
        ),
        ComponentSpec(
            "std_ts_flat",
            "Time-series flat channels",
            "% channels",
            mag_col="STD_ts_flat_channels_mag_percentage",
            grad_col="STD_ts_flat_channels_grad_percentage",
            eeg_col="STD_ts_flat_channels_eeg_percentage",
        ),
        ComponentSpec(
            "std_ep_noisy",
            "Noisy epochs",
            "% epochs",
            mag_col="STD_ep_mag_noisy_percentage",
            grad_col="STD_ep_grad_noisy_percentage",
            eeg_col="STD_ep_eeg_noisy_percentage",
        ),
        ComponentSpec(
            "std_ep_flat",
            "Flat epochs",
            "% epochs",
            mag_col="STD_ep_mag_flat_percentage",
            grad_col="STD_ep_grad_flat_percentage",
            eeg_col="STD_ep_eeg_flat_percentage",
        ),
    ],
    "PtP": [
        ComponentSpec(
            "ptp_ts_noisy",
            "Time-series noisy channels",
            "% channels",
            mag_col="PTP_ts_noisy_channels_mag_percentage",
            grad_col="PTP_ts_noisy_channels_grad_percentage",
            eeg_col="PTP_ts_noisy_channels_eeg_percentage",
        ),
        ComponentSpec(
            "ptp_ts_flat",
            "Time-series flat channels",
            "% channels",
            mag_col="PTP_ts_flat_channels_mag_percentage",
            grad_col="PTP_ts_flat_channels_grad_percentage",
            eeg_col="PTP_ts_flat_channels_eeg_percentage",
        ),
        ComponentSpec(
            "ptp_ep_noisy",
            "Noisy epochs",
            "% epochs",
            mag_col="PTP_ep_mag_noisy_percentage",
            grad_col="PTP_ep_grad_noisy_percentage",
            eeg_col="PTP_ep_eeg_noisy_percentage",
        ),
        ComponentSpec(
            "ptp_ep_flat",
            "Flat epochs",
            "% epochs",
            mag_col="PTP_ep_mag_flat_percentage",
            grad_col="PTP_ep_grad_flat_percentage",
            eeg_col="PTP_ep_eeg_flat_percentage",
        ),
    ],
    "PSD": [
        ComponentSpec(
            "psd_noise",
            "PSD noise burden",
            "% relative amplitude",
            mag_col="PSD_noise_mag_percentage",
            grad_col="PSD_noise_grad_percentage",
            eeg_col="PSD_noise_eeg_percentage",
        ),
    ],
    "ECG": [
        ComponentSpec(
            "ecg_high_corr",
            "High-correlation channels",
            "% channels",
            mag_col="ECG_mag_high_corr_percentage",
            grad_col="ECG_grad_high_corr_percentage",
            eeg_col="ECG_eeg_high_corr_percentage",
        ),
    ],
    "EOG": [
        ComponentSpec(
            "eog_high_corr",
            "High-correlation channels",
            "% channels",
            mag_col="EOG_mag_high_corr_percentage",
            grad_col="EOG_grad_high_corr_percentage",
            eeg_col="EOG_eeg_high_corr_percentage",
        ),
    ],
    "Muscle": [
        ComponentSpec("muscle_events", "Muscle events", "event count", global_col="Muscle_events_num"),
        ComponentSpec("muscle_rate", "Muscle event rate", "% of events", global_col="__muscle_event_rate_pct"),
        ComponentSpec("gqi_muscle_component", "GQI muscle component", "%", global_col="GQI_muscle_pct"),
    ],
}


# ---------------------------------------------------------------------------
# Input discovery
# ---------------------------------------------------------------------------


def _attempt_from_name(path: Path) -> Optional[int]:
    """The attempt of a GQI table the user names (``--input_tsv``), from its
    name ``desc-GlobalQualityIndexAttempt<N>``. The analysis's own tables are
    found by kind and carry their attempt (:func:`_attempt_of`)."""
    match = re.search(r"Attempt(\d+)", path.name)
    return int(match.group(1)) if match else None


def _attempt_of(found: Found) -> Optional[int]:
    value = found.param("attempt")
    return int(value) if value else None


def _user_table(path: Path, attempt: Optional[int]) -> Found:
    """The GQI table the user names (``--input_tsv``), read as the analysis's
    own tables are although no scan found it: the attempt its name says, the
    modality from its column, name or folder (:func:`_load_one_dataset_bundle`)."""
    return Found("gqi_table", path, path.name, None,
                 (("attempt", "" if attempt is None else str(attempt)), ("modality", "")), "meegqc", CURRENT)


def _latest_attempt_table(tables: Sequence[Found]) -> Optional[Found]:
    """The table of the latest attempt (of two, the newest file)."""
    if not tables:
        return None
    return sorted(tables, key=lambda f: (_attempt_of(f) or -1, f.path.stat().st_mtime), reverse=True)[0]


def _attempt_tables(tables: Sequence[Found], attempt: Optional[int] = None) -> List[Found]:
    """Every modality's table of ``attempt`` (the latest when None), by name."""
    if not tables:
        return []
    if attempt is None:
        attempt = max(_attempt_of(f) or 0 for f in tables)
        chosen = [f for f in tables if (_attempt_of(f) or 0) == attempt]
    else:
        chosen = [f for f in tables if _attempt_of(f) == attempt]
    return sorted(chosen, key=listed_name)


def _resolve_inputs(
    analysis: Analysis,
    inventory: Inventory,
    input_tsv: Optional[str],
    attempt: Optional[int],
):
    """The table the report is made from (the user's, else the latest or the
    requested attempt's), how the report names it, the attempt's settings,
    the attempt, and the tables to load, each with its modality: the user's
    file alone (modality None: from its column, name or folder), else every
    modality's table of that attempt."""
    folder, tables, settings = gqi_of(analysis, inventory)
    if folder != Path(analysis.root) and tables:
        print("___MEGqc___: QC dataset report: Scenario C: "
              f"reading GQI from original dataset: {folder}")
    if input_tsv:
        tsv_path = Path(input_tsv)
        if not tsv_path.exists():
            raise FileNotFoundError(f"Input TSV does not exist: {tsv_path}")
        tsv_shown = stored_path(tsv_path, folder)
        resolved_attempt = _attempt_from_name(tsv_path)
        # The table the user names is the one the report draws, whatever
        # the analysis holds of the attempt its name says.
        to_load = [(_user_table(tsv_path, resolved_attempt), None)]
    else:
        if attempt is not None:
            candidates = _attempt_tables(tables, attempt)
            if not candidates:
                raise FileNotFoundError(f"Requested attempt {attempt} not found in {folder}")
            chosen = candidates[0]
        else:
            chosen = _latest_attempt_table(tables)
            if chosen is None:
                raise FileNotFoundError(f"No desc-GlobalQualityIndexAttempt*_*.tsv found in {folder}")
        tsv_path, tsv_shown, resolved_attempt = chosen.path, chosen.relpath, _attempt_of(chosen)
        to_load = [(f, f.param("modality")) for f in _attempt_tables(tables, resolved_attempt)]
    cfg = None
    if resolved_attempt is not None:
        cfg = next((f for f in settings if _attempt_of(f) == resolved_attempt), None)
    return tsv_path, tsv_shown, cfg, resolved_attempt, to_load


#: A run folded into the QC table's task: "facerecognition (run-01)".
_RUN_IN_TASK = re.compile(r"\s*\(run-([^)]+)\)\s*$")


def _label(value) -> str:
    """An entity label as a row holds it, "" for none."""
    text = str(value or "").strip()
    return "" if text in ("n/a", "nan", "None", "unknown", "") else text


def _recording_key(row) -> Tuple[str, str, str, str]:
    """``(subject, session, task, run)`` of a row of the QC table or of
    DatasetRecordings, the same for both. The QC table does not use the
    shape of the BIDS file names: its subject is "sub-02", not "02", and it
    has no run column (the run is folded into the task as "facerecognition
    (run-01)")."""
    subj = _label(row.get("subject")).removeprefix("sub-")
    sess = _label(row.get("session")).removeprefix("ses-")
    task = _label(row.get("task"))
    run = _label(row.get("run"))
    m = _RUN_IN_TASK.search(task)
    if m:
        task = _RUN_IN_TASK.sub("", task).strip()
        if not run:
            run = m.group(1)
    return (subj or "n/a", sess, task, run.removeprefix("run-"))


def _attach_signal_provenance(df: pd.DataFrame, inventory: Inventory) -> pd.DataFrame:
    """Add ecg_signal_source / eog_signal_source to a QC table.

    GQI tables written since MEEGqc 1.3 carry these columns; older ones do
    not record where the ECG/EOG reference signal came from. Each
    recording's Summary (:mod:`meg_qc.summaries`) holds it, as its ECG/EOG
    reference tables record it, so those are matched back on the
    recording's subject, session, task and run, which gives the same values
    for new tables and fills old ones. ``inventory``: the calculation's,
    with its summaries (:func:`meg_qc.summaries.calculation_inventory`).
    Recordings with no match keep "n/a" - the column is additive and never
    removes rows.
    """
    if df is None or df.empty:
        return df
    for col in ("ecg_signal_source", "eog_signal_source"):
        if col not in df.columns:
            df[col] = "n/a"
    if "plugin_references" not in df.columns:
        df["plugin_references"] = ""

    summaries = []
    for summary_file in select(inventory, "recording_summary"):
        try:
            summary = read(summary_file)
        except Exception:
            continue
        entities = summary.get("entities") or {}
        key = (entities.get("sub") or "n/a", entities.get("ses") or "", entities.get("task") or "",
               entities.get("run") or "")
        summaries.append((key, summary, summary.get("recording_values") or {}))
    found: Dict[Tuple[str, str, str, str], Dict[str, object]] = {}
    for metric, col in (("ecg", "ecg_signal_source"), ("eog", "eog_signal_source")):
        # The recording's own reference (a plugin's, desc-ECGchannelmegnet,
        # must not overwrite the primary one's source), when it has one.
        for key, summary, values in summaries:
            if summary.get(metric):
                source = values.get(col) or "n/a"
                remember_label(source_key(source), values.get(f"{col}_label") or "")
                found.setdefault(key, {})[col] = source
    # A plugin's own reference (desc-ECGchannelmegnet): analyzed for the
    # recording whether or not it replaced the recorded one.
    for key, _summary, values in summaries:
        for source, label in parse_plugin_references(values.get("plugin_references")).items():
            remember_label(source, label)
            found.setdefault(key, {}).setdefault("plugin_references", {})[source] = label_for(source)
    if not found:
        return df

    keys = df.apply(_recording_key, axis=1)
    for col in ("ecg_signal_source", "eog_signal_source", "plugin_references"):
        values = []
        for k in keys:
            hit = found.get(k)
            if hit is None:                      # ignore session if it differs
                hit = next((v for kk, v in found.items()
                            if kk[0] == k[0] and kk[2] == k[2] and kk[3] == k[3]), None)
            if hit is None:                      # last resort: subject + task
                hit = next((v for kk, v in found.items()
                            if kk[0] == k[0] and kk[2] == k[2]), None)
            value = (hit or {}).get(col, "" if col == "plugin_references" else "n/a")
            values.append(format_plugin_references(value) if isinstance(value, dict) else value)
        df[col] = values
    return df


def _load_one_dataset_bundle(
    dataset_path: str,
    *,
    derivatives_base: Optional[str],
    input_tsv: Optional[str],
    attempt: Optional[int],
    output_layout: str = "bids",
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
) -> QCDatasetBundle:
    # Where the reports go (root) and where the calculation is read (source:
    # the dataset's own outputs when an output folder holds none, D4).
    analysis = analysis_for(dataset_path, derivatives_base, output_layout, analysis_mode, analysis_id,
                            create=True)
    inventory = scan(analysis)
    tsv_path, tsv_shown, cfg, resolved_attempt, to_load = _resolve_inputs(
        analysis, inventory, input_tsv, attempt)

    # Every modality's table of this attempt, concatenated.
    dfs = []
    for table, modality in to_load:
        # Keep BIDS entity labels as strings so leading zeros survive
        # (e.g. session "01" must not be parsed to the integer 1 -> "ses-1").
        df_part = read(table, dtype={"session": str, "subject": str, "run": str})
        # Tag modality from the table's kind (or, for the user's own file,
        # from its name or folder)
        if "modality" not in df_part.columns:
            tname = table.path.name.lower()
            tparent = table.path.parent.name.lower()
            if modality:
                df_part["modality"] = modality
            elif "_eeg" in tname or tparent == "eeg":
                df_part["modality"] = "eeg"
            elif "_meg" in tname or tparent == "meg":
                df_part["modality"] = "meg"
            else:
                df_part["modality"] = "unknown"
        dfs.append(df_part)

    df_raw = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    df = _prepare_table(df_raw)
    dataset_name = os.path.basename(os.path.normpath(dataset_path))
    df["dataset"] = dataset_name
    df["dataset_path"] = dataset_path
    # The QC table is built from the GQI summaries, which do not carry the
    # ECG/EOG provenance. Join it in from the recordings' summaries so the QC
    # report can show whether a metric rests on a recorded channel, an MNE
    # reconstruction, or a plugin's synthetic component (e.g. MEGnet's).
    prepare(analysis, log=print, who="QC dataset report")
    calculation = calculation_inventory(analysis)
    df = _attach_signal_provenance(df, calculation)
    recordings = {m: t for m in MODALITIES if (t := recordings_table(calculation, m)) is not None}
    df = _with_channel_counts(df, recordings)

    cfg_path = cfg.path if cfg is not None else None
    return QCDatasetBundle(
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        derivatives_root=str((analysis.holder or analysis.root).parent),
        analysis=analysis,
        tsv_path=tsv_path,
        cfg_path=cfg_path,
        tsv_shown=tsv_shown,
        cfg_shown=cfg.relpath if cfg is not None else None,
        attempt=resolved_attempt,
        df=df,
        general_settings_snapshot=_general_settings_snapshot(inventory),
        gqi_settings_snapshot=_config_snapshot(cfg),
        recordings=recordings,
    )


def _source_rows(bundle: QCDatasetBundle) -> List[str]:
    """The report's machine-readable lines: the GQI table and settings it
    read, as they are named in the analysis folder (relative, POSIX)."""
    config = bundle.cfg_shown if bundle.cfg_shown is not None else "No matched config file found"
    return [f"{bundle.dataset_name}: tsv={bundle.tsv_shown}", f"{bundle.dataset_name}: config={config}"]


# ---------------------------------------------------------------------------
# Data adapters
# ---------------------------------------------------------------------------


def _coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _prepare_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    if "subject" not in out.columns:
        out["subject"] = "n/a"
    if "task" not in out.columns:
        out["task"] = "unknown"

    out["subject"] = out["subject"].fillna("n/a").astype(str)
    out["task"] = out["task"].fillna("unknown").astype(str)
    out["task_label"] = out["task"].astype(str)  # Clean label: just the task name (e.g. 'rest', not 'task=rest')

    # A ses-<label> component keeps two sessions of the same subject/task/run
    # apart in the recording label (empty for datasets without sessions).
    if "session" in out.columns:
        out["session"] = out["session"].fillna("").astype(str)
        _ses = out["session"].apply(
            lambda s: f"|ses-{s}" if s not in ("n/a", "nan", "") else ""
        )
    else:
        _ses = ""

    # Build recording_label: sub [+ ses] + task [+ run when present] — uniquely identifies a BIDS recording
    if "run" in out.columns:
        out["run"] = out["run"].fillna("n/a").astype(str)
        out["recording_label"] = out.apply(
            lambda r: (
                r["subject"]
                + (f"|ses-{r['session']}" if str(r.get("session", "")) not in ("n/a", "nan", "") else "")
                + "|" + r["task_label"]
                + (f"|run-{r['run']}" if r["run"] not in ("n/a", "nan", "") else "")
            ),
            axis=1,
        )
    else:
        out["recording_label"] = out["subject"] + _ses + "|" + out["task_label"]

    if {"Muscle_events_num", "Muscle_events_total"}.issubset(out.columns):
        num = _coerce_numeric(out["Muscle_events_num"])
        den = _coerce_numeric(out["Muscle_events_total"])
        out["__muscle_event_rate_pct"] = np.where(
            np.isfinite(num) & np.isfinite(den) & (den > 0),
            100.0 * num / den,
            np.nan,
        )
    else:
        out["__muscle_event_rate_pct"] = np.nan

    return out


def _series_for_component(df: pd.DataFrame, spec: ComponentSpec, view: str) -> pd.Series:
    """Return one numeric series for a metric component and channel-type view."""

    def _from_col(col: Optional[str]) -> pd.Series:
        if col is None or col not in df.columns:
            return pd.Series(np.nan, index=df.index, dtype=float)
        return _coerce_numeric(df[col])

    if view == "mag":
        s = _from_col(spec.mag_col)
        if s.notna().any():
            return s
        if spec.global_col:
            return _from_col(spec.global_col)
        return s

    if view == "grad":
        s = _from_col(spec.grad_col)
        if s.notna().any():
            return s
        if spec.global_col:
            return _from_col(spec.global_col)
        return s

    if view == "eeg":
        s = _from_col(spec.eeg_col)
        if s.notna().any():
            return s
        if spec.global_col:
            return _from_col(spec.global_col)
        return s

    # combined: average mag/grad if possible, else fallback.
    sm = _from_col(spec.mag_col)
    sg = _from_col(spec.grad_col)
    if sm.notna().any() and sg.notna().any():
        both = pd.concat([sm, sg], axis=1)
        return both.mean(axis=1, skipna=True)
    if sm.notna().any():
        return sm
    if sg.notna().any():
        return sg
    if spec.global_col:
        return _from_col(spec.global_col)
    return pd.Series(np.nan, index=df.index, dtype=float)


def _component_frame(df: pd.DataFrame, spec: ComponentSpec, view: str) -> pd.DataFrame:
    vals = _series_for_component(df, spec, view)
    base_cols = ["subject", "task", "task_label", "recording_label"]
    if "dataset" in df.columns:
        base_cols.append("dataset")
    # Keep ECG/EOG provenance so the per-recording panels can mark each dot by
    # the reference signal that produced it.
    for _prov in ("ecg_signal_source", "eog_signal_source"):
        if _prov in df.columns:
            base_cols.append(_prov)
    out = df[base_cols].copy()
    out["value"] = vals
    out = out.loc[np.isfinite(out["value"])].copy()
    return out


def _summary_component_frame(df: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    base_cols = ["subject", "task", "task_label", "recording_label"]
    if "dataset" in df.columns:
        base_cols.append("dataset")
    # Keep ECG/EOG provenance so the per-recording panels can mark each dot by
    # the reference signal that produced it.
    for _prov in ("ecg_signal_source", "eog_signal_source"):
        if _prov in df.columns:
            base_cols.append(_prov)
    out = df[base_cols].copy()
    out["value"] = pd.to_numeric(values, errors="coerce")
    out = out.loc[np.isfinite(out["value"])].copy()
    return out


def _with_all_tasks(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    all_rows = out.copy()
    all_rows["task_label"] = "all tasks"
    return pd.concat([all_rows, out], ignore_index=True)


def _with_all_tasks_by_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Expanded labels for multi-dataset distributions.

    Includes:
    - per-dataset all-tasks distributions
    - per-dataset per-task distributions
    - pooled all-datasets all-tasks distribution
    """
    if df.empty:
        return df
    out = df.copy()
    out["dataset"] = out.get("dataset", "dataset").astype(str)
    out["task_label"] = out.get("task_label", "unknown").astype(str)

    per_task = out.copy()
    per_task["task_label"] = per_task["dataset"] + " | " + per_task["task_label"]
    per_task["__group_kind"] = "dataset_task"
    per_task["__group_dataset"] = per_task["dataset"].astype(str)
    per_task["__group_task"] = per_task["task"].astype(str)

    per_dataset_all = out.copy()
    per_dataset_all["task_label"] = per_dataset_all["dataset"] + " | all tasks"
    per_dataset_all["__group_kind"] = "dataset_all"
    per_dataset_all["__group_dataset"] = per_dataset_all["dataset"].astype(str)
    per_dataset_all["__group_task"] = "all tasks"

    pooled = out.copy()
    pooled["task_label"] = "all datasets | all tasks"
    pooled["__group_kind"] = "pooled"
    pooled["__group_dataset"] = "all datasets"
    pooled["__group_task"] = "all tasks"
    return pd.concat([pooled, per_dataset_all, per_task], ignore_index=True)


def _has_channel_type_data(df: pd.DataFrame, view: str) -> bool:
    """True when a channel-type view has at least one finite metric column."""
    if view not in {"mag", "grad", "eeg"}:
        return True
    cols: List[str] = []
    for specs in COMPONENTS.values():
        for spec in specs:
            if view == "mag":
                col = spec.mag_col
            elif view == "grad":
                col = spec.grad_col
            elif view == "eeg":
                col = spec.eeg_col
            else:
                col = None
            if col:
                cols.append(col)
    for col in cols:
        if col in df.columns and np.isfinite(_coerce_numeric(df[col])).any():
            return True
    return False


def _has_modality(df: pd.DataFrame, modality: str) -> bool:
    """True when the dataframe contains rows belonging to *modality*.

    Uses the ``modality`` column (tagged from TSV filename / parent directory)
    as the authoritative source so that a MEG file which happens to contain a
    few EEG channels is *not* mistaken for an EEG recording.

    Falls back to :func:`_has_channel_type_data` only for legacy combined TSVs
    that have no ``modality`` column or where every row is ``"unknown"``.
    """
    if "modality" in df.columns:
        known = df.loc[df["modality"].isin({"meg", "eeg", "ieeg"})]
        if not known.empty:
            return bool(known["modality"].eq(modality).any())
    # Legacy / unknown fallback
    if modality == "meg":
        return _has_channel_type_data(df, "mag") or _has_channel_type_data(df, "grad")
    if modality == "eeg":
        return _has_channel_type_data(df, "eeg")
    return False


def _filter_by_modality(df: pd.DataFrame, modality: str) -> pd.DataFrame:
    """Return only rows belonging to *modality*, or the full df for legacy data.

    When the ``modality`` column exists and has at least one non-unknown entry
    the df is filtered to the requested modality.  This prevents MEG rows from
    polluting an EEG report (and vice-versa) even when both modalities are
    present in a concatenated dataframe.
    """
    if "modality" in df.columns:
        known = df.loc[df["modality"].isin({"meg", "eeg", "ieeg"})]
        if not known.empty:
            filtered = df.loc[df["modality"] == modality]
            return filtered if not filtered.empty else df
    return df


def _group_order(df: pd.DataFrame) -> List[str]:
    if "__group_kind" in df.columns:
        keys = (
            df[["task_label", "__group_kind", "__group_dataset", "__group_task"]]
            .drop_duplicates()
            .copy()
        )
        rank = {"pooled": 0, "dataset_all": 1, "dataset_task": 2}
        keys["__rank"] = keys["__group_kind"].map(rank).fillna(99).astype(int)
        keys = keys.sort_values(
            by=["__rank", "__group_dataset", "__group_task", "task_label"],
            kind="stable",
        )
        return keys["task_label"].astype(str).tolist()

    groups = sorted(set(df["task_label"].astype(str).tolist()))
    if "all tasks" in groups:
        groups.remove("all tasks")
        return ["all tasks", *groups]
    return groups


def _palette(labels: Sequence[str]) -> Dict[str, str]:
    base = [
        "#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2",
        "#FF9DA6", "#9D755D", "#BAB0AC", "#1F77B4", "#2CA02C", "#D62728",
    ]
    return {label: base[i % len(base)] for i, label in enumerate(labels)}


def _row_means(*series: pd.Series) -> pd.Series:
    """Each row's mean of the series' values that are not NaN, NaN where
    all are: ``np.nanmean`` of their columns (the same arithmetic: the sum
    of the values not NaN over their count), without its "Mean of empty
    slice" warning for a row without values (a recording with neither noisy
    nor flat percentages in a view). The index is the first series'."""
    values = np.column_stack([s.to_numpy(dtype=float) for s in series])
    held = ~np.isnan(values)
    totals = np.where(held, values, 0.0).sum(axis=1)
    counts = held.sum(axis=1)
    means = np.divide(totals, counts, out=np.full(len(totals), np.nan), where=counts > 0)
    return pd.Series(means, index=series[0].index)


def _summary_distribution_components(df: pd.DataFrame, view: str) -> List[Tuple[str, str, pd.DataFrame]]:
    """Return summary component dataframes (one recording = one row)."""
    gqi = _summary_component_frame(df, _series_for_component(df, COMPONENTS["GQI"][0], view))
    std_noisy = _series_for_component(df, COMPONENTS["STD"][0], view)
    std_flat = _series_for_component(df, COMPONENTS["STD"][1], view)
    std = _summary_component_frame(df, _row_means(std_noisy, std_flat))

    ptp_noisy = _series_for_component(df, COMPONENTS["PtP"][0], view)
    ptp_flat = _series_for_component(df, COMPONENTS["PtP"][1], view)
    ptp = _summary_component_frame(df, _row_means(ptp_noisy, ptp_flat))

    psd = _summary_component_frame(df, _series_for_component(df, COMPONENTS["PSD"][0], view))
    ecg = _summary_component_frame(df, _series_for_component(df, COMPONENTS["ECG"][0], view))
    eog = _summary_component_frame(df, _series_for_component(df, COMPONENTS["EOG"][0], view))
    muscle = _summary_component_frame(df, _series_for_component(df, COMPONENTS["Muscle"][0], view))

    return kept([
        ("GQI", "GQI (%)", gqi),
        ("STD", "STD pooled noisy/flat channels (% channels)", std),
        ("PtP", "PtP pooled noisy/flat channels (% channels)", ptp),
        ("PSD", "PSD noise burden (% relative amplitude)", psd),
        ("ECG", "ECG high-correlation channels (% channels)", ecg),
        ("EOG", "EOG high-correlation channels (% channels)", eog),
        ("Muscle", "Muscle events (count)", muscle),
    ], SECTION_OF)


# ---------------------------------------------------------------------------
# Plot builders
# ---------------------------------------------------------------------------


def _gaussian_kde_line(values: np.ndarray, n_points: int = 240) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return None
    vmin = float(np.nanmin(vals))
    vmax = float(np.nanmax(vals))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return None
    if vmax <= vmin:
        vmax = vmin + 1.0

    std = float(np.nanstd(vals))
    bw = 1.06 * std * (vals.size ** (-1.0 / 5.0)) if std > 0 else 0.3
    bw = max(float(bw), max(abs(vmin), abs(vmax), 1.0) * 1e-3)

    x = np.linspace(vmin, vmax, n_points)
    diff = (x[:, None] - vals[None, :]) / bw
    y = np.exp(-0.5 * diff ** 2).sum(axis=1) / (vals.size * bw * np.sqrt(2.0 * np.pi))
    return x, y


def plot_violin_with_subject_points(
    df: pd.DataFrame,
    title: str,
    y_label: str,
    multi_dataset_mode: bool = False,
) -> Optional[go.Figure]:
    return _task_figure_with_subject_points(df, title, y_label, multi_dataset_mode, _add_violin_and_box,
                                            {"violinmode": "group"})


def _add_violin_and_box(fig: go.Figure, group: str, vals: np.ndarray, x: float, color: str) -> None:
    """A task group's violin, with its box over it."""
    group_id = f"group::{group}"
    fig.add_trace(
        go.Violin(
            x=np.full(vals.size, x, dtype=float),
            y=vals,
            name=f"{group} (n={vals.size})",
            legendgroup=group_id,
            box_visible=True,
            meanline_visible=False,
            points=False,
            line={"color": color, "width": 2.0},
            fillcolor=color,
            opacity=0.38,
            width=0.82,
            spanmode="soft",
            hovertemplate="group=" + group + "<br>value=%{y:.3g}<extra></extra>",
        )
    )
    # Add explicit box/whisker overlay so min/max/median are clearly visible
    # in the violin view, matching the interpretability of the boxplot panel.
    fig.add_trace(
        go.Box(
            x=np.full(vals.size, x, dtype=float),
            y=vals,
            name=f"{group} box",
            legendgroup=group_id,
            showlegend=False,
            boxpoints=False,
            line={"color": color, "width": 2.0},
            marker={"color": color},
            fillcolor="rgba(0,0,0,0)",
            opacity=1.0,
            whiskerwidth=0.9,
            width=0.20,
            hovertemplate="group=" + group + "<br>value=%{y:.3g}<extra></extra>",
        )
    )


def plot_box_with_subject_points(
    df: pd.DataFrame,
    title: str,
    y_label: str,
    multi_dataset_mode: bool = False,
) -> Optional[go.Figure]:
    return _task_figure_with_subject_points(df, title, y_label, multi_dataset_mode, _add_box,
                                            {"boxmode": "overlay"})


def _add_box(fig: go.Figure, group: str, vals: np.ndarray, x: float, color: str) -> None:
    """A task group's box."""
    fig.add_trace(
        go.Box(
            x=np.full(vals.size, x, dtype=float),
            y=vals,
            name=f"{group} (n={vals.size})",
            legendgroup=f"group::{group}",
            boxpoints=False,
            line={"color": color, "width": 2.0},
            marker={"color": color},
            fillcolor=hex_to_rgba(color, 0.26),
            opacity=0.9,
            hovertemplate="group=" + group + "<br>value=%{y:.3g}<extra></extra>",
        )
    )


def _task_figure_with_subject_points(df: pd.DataFrame, title: str, y_label: str, multi_dataset_mode: bool,
                                     add_group, mode: Dict[str, str]) -> Optional[go.Figure]:
    """One distribution per task group (drawn by ``add_group``: violin or
    box) with one dot per subject and group, its layout (``mode``: how
    Plotly sets the groups' traces side by side) and its controls."""
    if df.empty:
        return None
    expanded = _with_all_tasks_by_dataset(df) if multi_dataset_mode else _with_all_tasks(df)
    groups = _group_order(expanded)
    colors = _palette(groups)
    labels = _groups_with_values(expanded, groups)
    if not labels:
        return None
    xpos = {label: float(i) for i, label in enumerate(labels)}

    fig = go.Figure()
    for group in labels:
        vals = _finite_group_values(expanded, group)
        if vals.size:
            add_group(fig, group, vals, xpos[group], colors[group])
    points_df = _subject_points(expanded, xpos)
    centered, side, side_x_by_level = _add_subject_dots(fig, points_df, labels, xpos)
    fig.update_layout(
        title={"text": title, "x": 0.5, "y": 0.98, "xanchor": "center"},
        template="plotly_white",
        xaxis_title="Task",
        yaxis_title=y_label,
        **adaptive_legend_layout(len(labels), groupclick="togglegroup"),
        **mode,
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=[xpos[l] for l in labels],
        ticktext=labels,
        range=[-0.5, len(labels) - 0.2 + (0.50 if side else 0.0)],
    )
    return attach_subject_dot_controls(fig, centered_trace_indices=centered, side_trace_indices=side,
                                       side_x_by_level=side_x_by_level)


def _groups_with_values(expanded: pd.DataFrame, groups: List[str]) -> List[str]:
    """The task groups with a finite value, in their order."""
    return [label for label in groups if np.isfinite(expanded.loc[expanded["task_label"] == label, "value"]).any()]


def _finite_group_values(expanded: pd.DataFrame, group: str) -> np.ndarray:
    """A task group's finite values."""
    g = expanded.loc[expanded["task_label"] == group].copy()
    vals = pd.to_numeric(g["value"], errors="coerce").to_numpy(dtype=float)
    return vals[np.isfinite(vals)]


def _subject_points(expanded: pd.DataFrame, xpos: Dict[str, float]) -> pd.DataFrame:
    """Subject dots: one robust value (the median) per subject per task
    group (subjects told apart by dataset), with independent subject colors."""
    subject_rows: List[Tuple[str, float, str, str]] = []
    tmp = expanded.loc[np.isfinite(pd.to_numeric(expanded["value"], errors="coerce"))].copy()
    tmp["subject"] = tmp["subject"].fillna("n/a").astype(str)
    if "dataset" in tmp.columns:
        tmp["dataset"] = tmp["dataset"].fillna("dataset").astype(str)
    else:
        tmp["dataset"] = "dataset"
    tmp["task"] = tmp["task"].fillna("unknown").astype(str)
    tmp["recording_label"] = tmp["recording_label"].fillna("n/a").astype(str)
    for (group, dataset, subject), grp in tmp.groupby(["task_label", "dataset", "subject"], dropna=False):
        vals = pd.to_numeric(grp["value"], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0 or group not in xpos:
            continue
        value = float(np.nanmedian(vals))
        runs = sorted(set(grp["recording_label"].astype(str).tolist()))
        subject_rows.append(
            (
                str(group),
                value,
                f"{dataset}|{subject}",
                f"dataset={dataset}<br>subject={subject}<br>task_group={group}<br>n_rows={len(grp)}"
                + (f"<br>records={', '.join(runs[:4])}" + ("..." if len(runs) > 4 else "") if runs else "")
                + f"<br>value={value:.3g}",
            )
        )
    return pd.DataFrame(subject_rows, columns=["label", "value", "subject", "hover"])


def _add_subject_dots(fig: go.Figure, points_df: pd.DataFrame, labels: List[str],
                      xpos: Dict[str, float]) -> Tuple[List[int], List[int], Dict[int, List[np.ndarray]]]:
    """Each group's subject dots twice: centered on the group (shown) and
    beside it (hidden), with the side dots' positions at every displacement
    level. Returns the centered traces, the side traces and those positions."""
    centered_trace_indices: List[int] = []
    side_trace_indices: List[int] = []
    side_x_by_level: Dict[int, List[np.ndarray]] = {level: [] for level in range(1, 9)}
    if points_df.empty:
        return centered_trace_indices, side_trace_indices, side_x_by_level
    points_df["subj_code"] = pd.Categorical(points_df["subject"]).codes.astype(float)
    rng = np.random.default_rng(7)
    for label in labels:
        gp = points_df.loc[points_df["label"] == label].copy()
        if gp.empty:
            continue
        x_center = np.full(gp.shape[0], xpos[label], dtype=float)
        x_center = x_center + rng.uniform(-0.08, 0.08, size=x_center.size)
        side_jitter = rng.uniform(-0.06, 0.06, size=x_center.size)
        x_side_levels = {
            level: (np.full(gp.shape[0], xpos[label] + offset, dtype=float) + side_jitter)
            for level, offset in SIDE_DISPLACEMENT_BY_LEVEL.items()
        }
        fig.add_trace(_subject_dot_trace(x_center, gp, label, visible=True))
        centered_trace_indices.append(len(fig.data) - 1)
        fig.add_trace(_subject_dot_trace(x_side_levels[DEFAULT_SIDE_LEVEL], gp, label, visible=False))
        side_trace_indices.append(len(fig.data) - 1)
        for level in range(1, 9):
            side_x_by_level[level].append(x_side_levels[level])
    return centered_trace_indices, side_trace_indices, side_x_by_level


def _subject_dot_trace(x: np.ndarray, gp: pd.DataFrame, label: str, *, visible: bool) -> go.Scattergl:
    """One group's subject dots at ``x``, colored by subject."""
    return go.Scattergl(
        x=x,
        y=gp["value"].to_numpy(dtype=float),
        mode="markers",
        marker={
            "size": 8.0,
            "color": gp["subj_code"].to_numpy(dtype=float),
            "colorscale": "Turbo",
            "opacity": 0.78,
            "line": {"width": 0.4, "color": "rgba(20,20,20,0.55)"},
            "showscale": False,
        },
        customdata=np.stack([gp["hover"].to_numpy()], axis=-1),
        hovertemplate="%{customdata[0]}<extra></extra>",
        legendgroup=f"group::{label}",
        showlegend=False,
        visible=visible,
    )


def _task_groups(df: pd.DataFrame) -> Optional[Tuple[pd.DataFrame, List[str], Dict[str, str]]]:
    """The values by task group (each dataset's groups apart when the table
    holds several datasets), the groups in their order and their colors;
    None for an empty table."""
    if df.empty:
        return None
    multi_dataset_mode = "dataset" in df.columns and (df["dataset"].astype(str).nunique() > 1)
    expanded = _with_all_tasks_by_dataset(df) if multi_dataset_mode else _with_all_tasks(df)
    groups = _group_order(expanded)
    return expanded, groups, _palette(groups)


def plot_histogram_by_task(df: pd.DataFrame, title: str, x_label: str) -> Optional[go.Figure]:
    grouped = _task_groups(df)
    if grouped is None:
        return None
    expanded, groups, colors = grouped

    fig = go.Figure()
    for group in groups:
        g = expanded.loc[expanded["task_label"] == group]
        vals = g["value"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        group_id = f"group::{group}"
        fig.add_trace(
            go.Histogram(
                x=vals,
                name=f"{group} (n={vals.size})",
                legendgroup=group_id,
                marker={
                    "color": hex_to_rgba(colors[group], 0.34),
                    "line": {"width": 1.2, "color": colors[group]},
                },
                opacity=1.0,
                histnorm="probability density",
                hovertemplate="group=" + group + "<br>value=%{x:.3g}<br>density=%{y:.3g}<extra></extra>",
            )
        )
        kde = _gaussian_kde_line(vals)
        if kde is not None:
            kx, ky = kde
            fig.add_trace(
                go.Scatter(
                    x=kx,
                    y=ky,
                    mode="lines",
                    name=f"{group} density",
                    legendgroup=group_id,
                    showlegend=False,
                    line={"color": colors[group], "width": 2.8},
                    hovertemplate="group=" + group + "<br>value=%{x:.3g}<br>density=%{y:.3g}<extra></extra>",
                )
            )

    fig.update_layout(
        title={"text": title, "x": 0.5, "y": 0.98, "xanchor": "center"},
        template="plotly_white",
        xaxis_title=x_label,
        yaxis_title="Density",
        barmode="overlay",
        **adaptive_legend_layout(len(groups), groupclick="togglegroup"),
    )
    _attach_distribution_style_controls(fig, default_line_width=2.8, default_marker_size=8.0)
    return fig


def plot_density_by_task(df: pd.DataFrame, title: str, x_label: str) -> Optional[go.Figure]:
    grouped = _task_groups(df)
    if grouped is None:
        return None
    expanded, groups, colors = grouped

    fig = go.Figure()
    for group in groups:
        vals = expanded.loc[expanded["task_label"] == group, "value"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        kde = _gaussian_kde_line(vals)
        if kde is None:
            continue
        x, y = kde
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                name=f"{group} (n={vals.size})",
                legendgroup=group,
                line={"color": colors[group], "width": 2.8},
                hovertemplate="group=" + group + "<br>value=%{x:.3g}<br>density=%{y:.3g}<extra></extra>",
            )
        )

    fig.update_layout(
        title={"text": title, "x": 0.5, "y": 0.98, "xanchor": "center"},
        template="plotly_white",
        xaxis_title=x_label,
        yaxis_title="Kernel density",
        **adaptive_legend_layout(len(fig.data), groupclick="togglegroup"),
    )
    _attach_distribution_style_controls(fig, default_line_width=2.8, default_marker_size=8.0)
    return fig


def _qc_prov_column_for(title: str) -> Optional[str]:
    """Which provenance column applies to a QC panel, if any."""
    t = (title or "").strip().upper()
    if t == "ECG":
        return "ecg_signal_source"
    if t == "EOG":
        return "eog_signal_source"
    return None


def _qc_marker_with_provenance(data: pd.DataFrame, title: str, marker: dict) -> dict:
    """Mark ECG/EOG dots by which reference signal produced them.

    Color keeps encoding subject; only the symbol changes, so a reader can see
    whether a plugin's synthetic points (e.g. MEGnet's) sit apart from recorded ones. Non-ECG/EOG
    panels are returned untouched.
    """
    col = _qc_prov_column_for(title)
    if col is None or col not in data.columns:
        return marker
    labels = data[col].astype(str).to_numpy()
    if len({str(x) for x in labels}) <= 1 and str(labels[0] if len(labels) else "") in ("n/a", ""):
        return marker
    marker = dict(marker)
    symbols = symbols_for(labels)
    marker["symbol"] = [symbols.get(source_key(s), "x-thin") for s in labels]
    return marker


def _qc_add_provenance_legend(fig, data: pd.DataFrame, title: str) -> None:
    """Legend explaining the ECG/EOG marker symbols, when more than one is used."""
    col = _qc_prov_column_for(title)
    if col is None or col not in data.columns:
        return
    symbols = symbols_for(data[col].astype(str))
    if len(symbols) <= 1:
        return
    for s, symbol in symbols.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker={"size": 9, "symbol": symbol, "color": "#555"},
            name=describe_source(s, short=True), showlegend=True))
    fig.update_layout(legend={"orientation": "h", "yanchor": "bottom",
                              "y": 1.02, "x": 0, "font": {"size": 10}})


def _qc_provenance_section_html(df: pd.DataFrame, *, multi: bool) -> str:
    """ECG/EOG provenance for the QC report (dataset or multi-dataset)."""
    if df is None or df.empty:
        return ""
    cols = [c for c in ("ecg_signal_source", "eog_signal_source") if c in df.columns]
    if not cols:
        return ""
    base = df.drop_duplicates(subset=["recording_label", "dataset"]) \
        if {"recording_label", "dataset"}.issubset(df.columns) else df
    def _cells(dff: pd.DataFrame) -> str:
        out = []
        for col in ("ecg_signal_source", "eog_signal_source"):
            if col not in dff.columns:
                out.append("<td>n/a</td>")
                continue
            vals = dff[col].astype(str)
            vals = vals[~vals.isin(["n/a", "", "None", "nan"])]
            if vals.empty:
                out.append("<td>n/a</td>")
                continue
            total = int(vals.shape[0])
            parts = [f"{describe_source(s, short=True)} {int(n)} ({100.0*int(n)/total:.0f}%)"
                     for s, n in vals.value_counts().items()]
            out.append("<td>" + " &nbsp;·&nbsp; ".join(parts) + f" <em>[n={total}]</em></td>")
        return "".join(out)

    rows = [f"<tr><td><strong>{'All datasets' if multi else 'This dataset'}</strong></td>{_cells(base)}</tr>"]
    if multi and "dataset" in base.columns:
        for ds in sorted(base["dataset"].astype(str).unique()):
            rows.append(f"<tr><td>{ds}</td>{_cells(base.loc[base['dataset'].astype(str) == ds])}</tr>")

    avail = contribution_html(base, cols)

    return (
        "<section><h2>ECG/EOG signal provenance</h2>" + avail +
        "<table class='meta-table'><thead><tr><th>Scope</th><th>ECG reference</th>"
        "<th>EOG reference</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        "<p class='summary-shared-note'><strong>How to read this:</strong> ECG and EOG QC values are "
        "computed against a reference signal - ideally a recorded channel, otherwise a reconstruction "
        "MNE derives from the MEG sensors or a synthetic component from a plugin such as MEGnet. Values from different "
        "provenances are not directly comparable, so check that datasets share a provenance before "
        "reading anything into a difference between them.</p></section>"
    )


def _plot_summary_distribution_datasets_qc(
    df_value: pd.DataFrame,
    *,
    title: str,
    y_label: str,
    color: str = "#2A6FBB",
) -> Optional[go.Figure]:
    """One-panel QC distribution where each dot is one *dataset*.

    The dot sits at the mean of that dataset's recording-level values, so
    datasets compare on equal footing no matter how many recordings each
    contributes. Mirrors the QA report's "Dataset means" tab.
    """
    if df_value.empty or "value" not in df_value.columns or "dataset" not in df_value.columns:
        return None
    work = df_value[["dataset", "value"]].copy()
    work["value"] = pd.to_numeric(work["value"], errors="coerce")
    work = work.loc[np.isfinite(work["value"].to_numpy(dtype=float))]
    if work.empty:
        return None

    stats = (work.groupby(work["dataset"].astype(str))["value"]
             .agg(["mean", "std", "count", "min", "max"]).reset_index()
             .rename(columns={"dataset": "ds"}).sort_values("ds"))
    vals = stats["mean"].to_numpy(dtype=float)
    if vals.size == 0:
        return None

    hover = [
        f"dataset={r.ds}<br>mean={r.mean:.4g}"
        + (f"<br>sd={r.std:.4g}" if np.isfinite(r.std) else "")
        + f"<br>n recordings={int(r.count)}<br>range=[{r.min:.4g}, {r.max:.4g}]"
        for r in stats.itertuples()
    ]
    x0 = np.zeros(vals.size, dtype=float)
    rng = np.random.default_rng(17)
    xj = x0 + rng.uniform(-0.10, 0.10, size=vals.size)
    codes = np.arange(vals.size, dtype=float)

    fig = go.Figure()
    if vals.size > 1:
        fig.add_trace(go.Violin(
            x=x0, y=vals, name=f"all datasets (n={vals.size})", box_visible=False,
            meanline_visible=False, points=False, line={"width": 2.2, "color": color},
            fillcolor=hex_to_rgba(color, 0.22), opacity=0.70, width=0.78,
            spanmode="hard", showlegend=False))
        fig.add_trace(go.Box(
            x=x0, y=vals, name="box", boxpoints=False,
            line={"width": 2.2, "color": color}, marker={"color": color},
            fillcolor="rgba(0,0,0,0)", opacity=1.0, whiskerwidth=0.95,
            width=0.22, showlegend=False))
    fig.add_trace(go.Scattergl(
        x=xj, y=vals, mode="markers",
        marker={"size": 11.0, "color": codes, "colorscale": "Turbo",
                "cmin": float(codes.min()),
                "cmax": float(codes.max()) if codes.size > 1 else float(codes.min()) + 1.0,
                "opacity": 0.85, "line": {"width": 0.6, "color": "rgba(20,20,20,0.6)"},
                "showscale": False},
        customdata=np.stack([np.asarray(hover, dtype=object)], axis=-1),
        hovertemplate="%{customdata[0]}<extra></extra>",
        name="datasets", showlegend=False))
    fig.update_layout(
        title={"text": title, "x": 0.5}, xaxis_title="Datasets", yaxis_title=y_label,
        template="plotly_white", margin={"l": 50, "r": 12, "t": 72, "b": 48}, height=410)
    fig.update_xaxes(tickmode="array", tickvals=[0.0], ticktext=["all datasets"], range=[-0.55, 0.55])
    fig.add_annotation(xref="paper", yref="paper", x=0.98, y=0.98, xanchor="right",
                       yanchor="top", showarrow=False, text=f"N={vals.size} datasets",
                       font={"size": 11, "color": "#2f4a68"})
    return fig


def _summary_distribution_dataset_grid_html(
    df_view: pd.DataFrame,
    *,
    view: str,
    summary_group_id: str,
) -> str:
    """Cards for the QC 'Dataset means' tab: one dot per dataset."""
    metric_colors = {
        "GQI": "#2A6FBB", "STD": "#2B9348", "PtP": "#E07A00",
        "PSD": "#C23B22", "ECG": "#7B5CC4", "EOG": "#0B8F8C", "Muscle": "#8D6E63",
    }
    cards: List[str] = []
    for metric_name, y_label, frame in _summary_distribution_components(df_view, view=view):
        fig = _plot_summary_distribution_datasets_qc(
            frame, title=metric_name, y_label=y_label,
            color=metric_colors.get(metric_name, "#2A6FBB"))
        if fig is None:
            n_ds, body = 0, "<p>No dataset-level values available for this metric.</p>"
        else:
            n_ds = int(frame["dataset"].astype(str).nunique()) if "dataset" in frame.columns else 0
            body = ("<div class='fig summary-strip-fig'>"
                    + figure_to_div(fig, include_axis_size_control=False, include_plot_controls=False)
                    + "</div>")
        cards.append("<div class='summary-dist-card'>"
                     + f"<div class='summary-card-meta'>N datasets={n_ds}</div>"
                     + body + "</div>")
    return (
        f"<div class='summary-dist-grid' data-summary-group='{summary_group_id}'>"
        + "".join(cards) + "</div>"
        # The same shared bar as every other summary grid, so these plots have
        # controls and follow the report's Plot settings.
        + summary_shared_controls_panel_html(summary_group_id)
        + "<div class='summary-shared-note'><strong>How to interpret:</strong> "
        "Each panel is one QC metric and <strong>one dot is one dataset</strong>: the mean over "
        "all of that dataset's recording-level values. Hover shows the dataset id, its recording "
        "count, the standard deviation across its recordings and their range. Violin and box "
        "describe the spread <em>between</em> datasets, so a dot far from the bulk marks a dataset "
        "that is unusual relative to the rest of the collection rather than to individual recordings."
        "</div>"
    )


def _plot_summary_distribution_recordings_qc(
    df_value: pd.DataFrame,
    *,
    title: str,
    y_label: str,
    color: str = "#2A6FBB",
    enable_style_controls: bool = True,
    show_counts_annotation: bool = True,
) -> Optional[go.Figure]:
    """One pooled box+violin where each dot is one recording row."""
    if df_value.empty or "value" not in df_value.columns:
        return None
    vals = pd.to_numeric(df_value["value"], errors="coerce").to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    data = df_value.loc[np.isfinite(pd.to_numeric(df_value["value"], errors="coerce"))].copy()

    x0 = np.zeros(vals.size, dtype=float)
    rng = np.random.default_rng(23)
    xj = x0 + rng.uniform(-0.10, 0.10, size=vals.size)
    subj_keys = (
        data["dataset"].astype(str)
        + "::"
        + data["subject"].astype(str)
    )
    subj_codes = pd.Categorical(subj_keys).codes.astype(float)
    _c_min = float(subj_codes.min()) if subj_codes.size > 0 else 0.0
    _c_max = float(subj_codes.max()) if subj_codes.size > 0 else 1.0
    if _c_min == _c_max:
        _c_max = _c_min + 1.0  # prevent degenerate colorscale (cmin==cmax → NaN in WebGL)
    hover = (
        "dataset=" + data["dataset"].astype(str)
        + "<br>subject=" + data["subject"].astype(str)
        + "<br>task=" + data["task"].astype(str)
        + "<br>recording=" + data["recording_label"].astype(str)
        + "<br>value=" + pd.to_numeric(data["value"], errors="coerce").map(lambda v: f"{float(v):.3g}" if np.isfinite(v) else "n/a")
    ).to_numpy()

    fig = go.Figure()
    add_pooled_violin_and_box(fig, x0, vals, color, f"all recordings (n={vals.size})")
    fig.add_trace(
        go.Scattergl(
            x=xj,
            y=vals,
            mode="markers",
            marker=_qc_marker_with_provenance(
                data, title,
                {
                    "size": 8.0,
                    "color": subj_codes,
                    "colorscale": "Turbo",
                    "cmin": _c_min,
                    "cmax": _c_max,
                    "opacity": 0.76,
                    "line": {"width": 0.35, "color": "rgba(20,20,20,0.5)"},
                    "showscale": False,
                },
            ),
            customdata=np.stack([hover], axis=-1),
            hovertemplate="%{customdata[0]}<extra></extra>",
            name="recordings",
            showlegend=False,
        )
    )
    _qc_add_provenance_legend(fig, data, title)
    pooled_strip_layout(fig, title=title, y_label=y_label, unit="recordings", n=vals.size,
                        counts_annotation=show_counts_annotation)
    if enable_style_controls:
        _attach_distribution_style_controls(fig, default_line_width=2.2, default_marker_size=8.0)
    return fig


#: The channel types a view of the QC report counts: the modality's own
#: (a MEG view never counts a recording's EEG channels); the combined view
#: counts mag and grad, each once.
_VIEW_TYPES = {"mag": ("mag",), "grad": ("grad",), "eeg": ("eeg",)}
_COMBINED_TYPES = ("mag", "grad")
#: The columns of the QC table that estimate a recording's channels of a
#: type when its summaries do not count them, tried in this order: the
#: channels the ECG and the EOG metrics correlated (none without a
#: reference), then the noisy and flat channels' number over their percent
#: (none when no channel is noisy or flat).
_ESTIMATES = (("total", "ECG_{t}_total_channels"), ("total", "EOG_{t}_total_channels"),
              ("ratio", "STD_ts_noisy_channels_{t}"), ("ratio", "PTP_ts_noisy_channels_{t}"),
              ("ratio", "STD_ts_flat_channels_{t}"), ("ratio", "PTP_ts_flat_channels_{t}"))


def _channel_counts(recordings: Dict[str, pd.DataFrame]) -> Dict[Tuple[str, Tuple[str, str, str, str]],
                                                                  Dict[str, float]]:
    """Each recording's channels per type, as its dataset summaries count
    them (DatasetRecordings' ``n_channels``), by its modality and the key a
    row of the QC table is matched on (:func:`_recording_key`). Every type
    of the modality is there, 0 for one the recording has no channel of. A
    key that recordings with other counts share (an acq or proc label the
    QC table does not hold) is left out: its count is not known."""
    counts: Dict[Tuple[str, Tuple[str, str, str, str]], Dict[str, float]] = {}
    clashes = set()
    for modality, table in recordings.items():
        if table is None or table.empty:
            continue
        for _run, rows in table.groupby("run_key", sort=False):
            key = (modality, _recording_key(rows.iloc[0]))
            per_type = dict.fromkeys(TYPES_OF.get(modality, ()), 0.0)
            per_type.update(zip(rows["channel_type"], pd.to_numeric(rows["n_channels"], errors="coerce")))
            if counts.setdefault(key, per_type) != per_type:
                clashes.add(key)
    return {key: value for key, value in counts.items() if key not in clashes}


def _with_channel_counts(df: pd.DataFrame, recordings: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The QC table with each recording's channels per type its summaries
    count (``__n_channels_<type>``, :func:`_channel_counts`); NaN for a
    recording they do not hold (the QC report then estimates them)."""
    if df is None or df.empty:
        return df
    counts = _channel_counts(recordings)
    found = [counts.get((str(modality), key), {})
             for modality, key in zip(df.get("modality", pd.Series("", index=df.index)),
                                      df.apply(_recording_key, axis=1))]
    for ch_type in CH_TYPES:
        df[f"__n_channels_{ch_type}"] = [values.get(ch_type, np.nan) for values in found]
    return df


def _cell(row: pd.Series, column: str) -> Optional[float]:
    """A row's number in ``column``; None when it has none."""
    value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
    return float(value) if np.isfinite(value) else None


def _estimated_channels(row: pd.Series, ch_type: str) -> Optional[float]:
    """A recording's channels of a type estimated from its QC row
    (:data:`_ESTIMATES`, the first that gives a number); None when none
    does."""
    for form, column in _ESTIMATES:
        column = column.format(t=ch_type)
        if form == "total":
            value = _cell(row, column) or None  # 0: the metric had no reference, no count
        else:
            num, pct = _cell(row, f"{column}_num"), _cell(row, f"{column}_percentage")
            ratio = num / (pct / 100.0) if num is not None and pct is not None and pct > 0 else np.nan
            value = float(ratio) if np.isfinite(ratio) and ratio > 0 else None
        if value is not None:
            return value
    return None


def _recording_channels(row: pd.Series, view: str) -> Optional[int]:
    """The channels a recording (its QC row) has of the types ``view``
    counts: those its summaries count, else estimated (outputs whose
    summaries do not hold the recording); None when neither is known."""
    types = _VIEW_TYPES.get(view, _COMBINED_TYPES)
    counted = [_cell(row, f"__n_channels_{ch_type}") for ch_type in types]
    if None not in counted:
        return int(round(sum(counted)))
    estimated = [value for value in (_estimated_channels(row, ch_type) for ch_type in types) if value is not None]
    return int(round(sum(estimated))) if estimated else None


def _card_channels(df_view: pd.DataFrame, frame: pd.DataFrame, view: str) -> Optional[int]:
    """The channels of the recordings a summary card shows (``frame``, rows
    of ``df_view``); None when any of them has no count: the card says no
    number it cannot know."""
    totals = [_recording_channels(df_view.loc[idx], view) for idx in frame.index]
    if not totals or None in totals:
        return None
    return int(sum(totals))


def _summary_distribution_grid_html(
    df_view: pd.DataFrame,
    *,
    view: str,
    view_label: str,
    summary_group_id: str,
) -> str:
    cards_gqi: List[str] = []
    cards_env: List[str] = []
    cards_phys: List[str] = []
    metric_colors = {
        "GQI": "#2A6FBB",
        "STD": "#2B9348",
        "PtP": "#E07A00",
        "PSD": "#C23B22",
        "ECG": "#7B5CC4",
        "EOG": "#0B8F8C",
        "Muscle": "#8D6E63",
    }
    for metric_name, y_label, frame in _summary_distribution_components(df_view, view=view):
        vals = _coerce_numeric(frame["value"]) if "value" in frame.columns else pd.Series(dtype=float)
        n_rec = int(np.isfinite(vals.to_numpy(dtype=float)).sum())
        frame_ch_total = _card_channels(df_view, frame, view)
        n_ch = "n/a" if frame_ch_total is None else str(int(frame_ch_total))
        fig = _plot_summary_distribution_recordings_qc(
            frame,
            title=metric_name,
            y_label=y_label,
            color=metric_colors.get(metric_name, "#2A6FBB"),
            enable_style_controls=False,
            show_counts_annotation=False,
        )
        card = (
            "<div class='summary-dist-card'>"
            + f"<div class='summary-card-meta'>N recordings={n_rec}; N channels={n_ch}</div>"
            + "<div class='fig summary-strip-fig'>"
            + figure_to_div(fig, include_axis_size_control=False, include_plot_controls=False)
            + "</div>"
            + "</div>"
        )
        if metric_name == "GQI":
            cards_gqi.append(card)
        elif metric_name in {"STD", "PtP", "PSD"}:
            cards_env.append(card)
        else:
            cards_phys.append(card)
    if not cards_gqi and not cards_env and not cards_phys:
        return "<p>No summary distributions available.</p>"
    return (
        (
            "<div class='summary-category-block'><h3>Global quality index</h3>"
            + f"<div class='summary-dist-grid' data-summary-group='{summary_group_id}'>"
            + "".join(cards_gqi)
            + "</div></div>"
            if cards_gqi
            else ""
        )
        + (
            "<div class='summary-category-block'><h3>Environmental/Hardware noise</h3>"
            + f"<div class='summary-dist-grid' data-summary-group='{summary_group_id}'>"
            + "".join(cards_env)
            + "</div></div>"
            if cards_env
            else ""
        )
        + (
            "<div class='summary-category-block'><h3>Physiological noise</h3>"
            + f"<div class='summary-dist-grid' data-summary-group='{summary_group_id}'>"
            + "".join(cards_phys)
            + "</div></div>"
            if cards_phys
            else ""
        )
        + summary_shared_controls_panel_html(summary_group_id)
        + (
            "<div class='summary-shared-note'><strong>How to interpret:</strong> "
            "Each panel is one QC metric. One dot is one recording row (subject x task); hover shows entities. "
            "Violin + box represent pooled recording distribution. "
            "QC summary units are shown on each y-axis (percentages, burden units, or event counts)."
            "</div>"
        )
    )


def plot_task_profiles(df: pd.DataFrame, title: str, y_label: str) -> Optional[go.Figure]:
    if df.empty:
        return None
    ordered_tasks = sorted(set(df["task_label"].astype(str).tolist()))
    if not ordered_tasks:
        return None
    subject_ids = sorted(set(df["subject"].astype(str).tolist()))
    colors = _palette(subject_ids)

    fig = go.Figure()
    for subject in subject_ids:
        sub = df.loc[df["subject"] == subject]
        vals_by_task = {}
        for task in ordered_tasks:
            vals = _coerce_numeric(sub.loc[sub["task_label"] == task, "value"]).to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            vals_by_task[task] = float(np.mean(vals)) if vals.size else np.nan
        y = np.array([vals_by_task[t] for t in ordered_tasks], dtype=float)
        if not np.any(np.isfinite(y)):
            continue
        fig.add_trace(
            go.Scatter(
                x=ordered_tasks,
                y=y,
                mode="lines+markers",
                line={"width": 1.6, "color": colors[subject]},
                marker={"size": 6},
                name=subject,
                legendgroup=subject,
                showlegend=False,
                hovertemplate="subject=" + subject + "<br>task=%{x}<br>value=%{y:.3g}<extra></extra>",
            )
        )

    med = []
    for task in ordered_tasks:
        vals = _coerce_numeric(df.loc[df["task_label"] == task, "value"]).to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        med.append(np.nanmedian(vals) if vals.size else np.nan)
    fig.add_trace(
        go.Scatter(
            x=ordered_tasks,
            y=med,
            mode="lines+markers",
            line={"width": 3.2, "color": "#0B3D91"},
            marker={"size": 7},
            name="Cohort median",
            showlegend=True,
            hovertemplate="task=%{x}<br>median=%{y:.3g}<extra></extra>",
        )
    )

    fig.update_layout(
        title={"text": title, "x": 0.5, "y": 0.98, "xanchor": "center"},
        template="plotly_white",
        xaxis_title="Task",
        yaxis_title=y_label,
        **adaptive_legend_layout(1),
    )
    return fig


def plot_subject_task_heatmap(df: pd.DataFrame, title: str, color_title: str) -> Optional[go.Figure]:
    if df.empty:
        return None
    pivot = (
        df.pivot_table(index="subject", columns="task_label", values="value", aggfunc="mean")
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    if pivot.empty:
        return None
    z = pivot.to_numpy(dtype=float)
    x = list(pivot.columns)
    y = list(pivot.index)
    custom = np.empty(z.shape + (2,), dtype=object)
    for i, subj in enumerate(y):
        for j, task in enumerate(x):
            custom[i, j, 0] = subj
            custom[i, j, 1] = task

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x,
            y=y,
            customdata=custom,
            colorscale="Viridis",
            colorbar={"title": color_title},
            hovertemplate="subject=%{customdata[0]}<br>task=%{customdata[1]}<br>value=%{z:.3g}<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": title, "x": 0.5, "y": 0.98, "xanchor": "center"},
        template="plotly_white",
        xaxis_title="Task",
        yaxis_title="Subject",
        margin={"l": 70, "r": 40, "t": 90, "b": 60},
        height=max(560, 28 * len(y) + 220),
    )
    return fig


def _subject_ranking_table_html(df: pd.DataFrame, title: str, value_label: str) -> str:
    if df.empty:
        return "<p>No subject ranking available.</p>"
    grp = df.groupby("subject", dropna=False)
    tab = pd.DataFrame(
        {
            "subject": grp["subject"].first(),
            "n_tasks": grp["task_label"].nunique(),
            "mean": grp["value"].mean(),
            "median": grp["value"].median(),
            "upper_tail_p95": grp["value"].quantile(0.95),
        }
    ).reset_index(drop=True)
    tab = tab.sort_values("upper_tail_p95", ascending=False)
    rows: List[str] = []
    for _, r in tab.iterrows():
        mean_txt = f"{r['mean']:.3g}" if np.isfinite(r["mean"]) else "n/a"
        median_txt = f"{r['median']:.3g}" if np.isfinite(r["median"]) else "n/a"
        p95_txt = f"{r['upper_tail_p95']:.3g}" if np.isfinite(r["upper_tail_p95"]) else "n/a"
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(r['subject']))}</td>"
            f"<td>{int(r['n_tasks'])}</td>"
            f"<td>{mean_txt}</td>"
            f"<td>{median_txt}</td>"
            f"<td>{p95_txt}</td>"
            + "</tr>"
        )
    return (
        "<div class='fig'>"
        f"<h4>{html.escape(title)}</h4>"
        "<div class='ranking-scroll'>"
        "<table class='ranking-table'>"
        "<thead><tr>"
        "<th>Subject</th>"
        "<th>N tasks</th>"
        f"<th>Mean ({html.escape(value_label)})</th>"
        f"<th>Median ({html.escape(value_label)})</th>"
        f"<th>p95 ({html.escape(value_label)})</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
        "</div>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# HTML helpers (lazy loading + tabs)
# ---------------------------------------------------------------------------


def _figure_block(fig: Optional[go.Figure], interpretation: str, *, explanation: Optional[str] = None) -> str:
    """A figure, its "How to read this" line (``explanation``: the id of its
    explanation, :func:`meg_qc.plotting.figure_help.help_html`; none without
    one) and its interpretation text."""
    help_line = figure_help.help_html(explanation) if fig is not None else ""
    return (
        f"<div class='fig'>{figure_to_div(fig)}</div>{help_line}"
        f"<p class='fig-note'><strong>How to interpret:</strong> {interpretation}</p>"
    )


def _config_snapshot(cfg: Optional[Found]) -> dict:
    """Structured snapshot of the attempt-matched GQI config (full QC view).

    Uses the shared parser so the QC report renders the same elegant card view
    as every other report, parsing whatever sections exist in the file.
    """
    from meg_qc.plotting.universal_plots import parse_ini_settings_to_sections
    return parse_ini_settings_to_sections(cfg)


def _general_settings_snapshot(inventory: Inventory) -> dict:
    """Structured, QA-safe snapshot of the general MEGqc settings ini.

    Same source the QA report uses (the settings copy the calculation saved
    last, by the stamp in its name); QC-threshold keys stay hidden from this
    view.
    """
    from meg_qc.plotting.meg_qc_plots import latest_settings_snapshot
    from meg_qc.plotting.universal_plots import (
        default_settings_path,
        parse_ini_settings_to_sections,
        QA_DISALLOWED_TOKENS,
    )
    snapshot = latest_settings_snapshot(inventory)
    return parse_ini_settings_to_sections(snapshot if snapshot is not None else default_settings_path(),
                                          disallowed_tokens=QA_DISALLOWED_TOKENS)


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _summary_table_html(df: pd.DataFrame, selected_cols: Sequence[str]) -> str:
    n_subjects = int(df["subject"].nunique()) if "subject" in df.columns else 0
    n_rows = int(len(df))
    tasks = sorted(set(df.get("task_label", pd.Series(dtype=str)).astype(str).tolist()))

    rows = []
    for col in selected_cols:
        if col not in df.columns:
            rows.append(f"<tr><td>{col}</td><td>0</td><td>{n_rows}</td></tr>")
            continue
        s = _coerce_numeric(df[col])
        avail = int(np.isfinite(s).sum())
        rows.append(f"<tr><td>{col}</td><td>{avail}</td><td>{max(0, n_rows-avail)}</td></tr>")

    task_rows = []
    if "task_label" in df.columns and "subject" in df.columns:
        grouped = (
            df.groupby("task_label", dropna=False)
            .agg(n_subjects=("subject", "nunique"), n_rows=("task_label", "size"))
            .reset_index()
            .sort_values("task_label")
        )
        for _, row in grouped.iterrows():
            task_rows.append(
                f"<tr><td>{html.escape(str(row['task_label']))}</td>"
                f"<td>{int(row['n_subjects'])}</td>"
                f"<td>{int(row['n_rows'])}</td></tr>"
            )
    task_table = (
        "<table><thead><tr><th>Task</th><th>N subjects</th><th>N rows</th></tr></thead>"
        f"<tbody>{''.join(task_rows) if task_rows else '<tr><td colspan=3>n/a</td></tr>'}</tbody></table>"
    )

    return (
        "<div class='summary-grid'>"
        "<div class='tile'>"
        f"<h3>Dataset summary</h3><p><strong>N subjects:</strong> {n_subjects}</p>"
        f"<p><strong>N task-level rows:</strong> {n_rows}</p>"
        f"<p><strong>Tasks:</strong> {', '.join(tasks) if tasks else 'n/a'}</p>"
        "</div>"
        "<div class='tile'><h3>Subjects per task</h3>"
        f"{task_table}</div>"
        "<div class='tile'><h3>Column availability</h3>"
        "<table><thead><tr><th>Column</th><th>Available n</th><th>Missing n</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        "</div>"
    )


def _metric_component_panel(
    df_view: pd.DataFrame,
    spec: ComponentSpec,
    view_label: str,
    metric_name: str,
    dataset_order: Optional[Sequence[str]] = None,
) -> str:
    if df_view.empty:
        return "<p>No data available for this component.</p>"
    multi_dataset_mode = "dataset" in df_view.columns and (df_view["dataset"].astype(str).nunique() > 1)

    boxplot = plot_box_with_subject_points(
        df_view,
        title=f"{spec.label} by task ({view_label}) - boxplot",
        y_label=f"{spec.label} ({spec.unit})",
        multi_dataset_mode=multi_dataset_mode,
    )
    violin = plot_violin_with_subject_points(
        df_view,
        title=f"{spec.label} by task ({view_label}) - violin densities",
        y_label=f"{spec.label} ({spec.unit})",
        multi_dataset_mode=multi_dataset_mode,
    )
    hist = plot_histogram_by_task(
        df_view,
        title=f"{spec.label} by task ({view_label}) - histogram",
        x_label=f"{spec.label} ({spec.unit})",
    )
    density = plot_density_by_task(
        df_view,
        title=f"{spec.label} by task ({view_label}) - density",
        x_label=f"{spec.label} ({spec.unit})",
    )
    profile = plot_task_profiles(
        df_view,
        title=f"Within-subject profiles across tasks ({view_label})",
        y_label=f"{spec.label} ({spec.unit})",
    )
    ranking_html = _subject_ranking_table_html(
        df_view,
        title=f"Subject ranking by {spec.label} ({view_label})",
        value_label=spec.unit,
    )

    dist_tabs = subtabs_html(
        f"dist-{spec.key}-{view_label.lower().replace(' ', '-')}",
        [
            (
                "Boxplot",
                _figure_block(
                    boxplot,
                    (
                        f"X-axis is task. Y-axis is {spec.label} in {spec.unit}. "
                        "Each box summarizes the empirical spread (median, quartiles, whiskers) for one task-level group. "
                        "Jittered dots are one robust subject summary per task group and are colored by subject identity."
                    ),
                ),
            ),
            (
                "Violin densities",
                _figure_block(
                    violin,
                    (
                        f"X-axis is task. Y-axis is {spec.label} in {spec.unit}. "
                        f"Each violin shows the full task-level distribution across subject-task rows; wider segments indicate higher density. "
                        "Jittered dots are one robust value per subject per task group (median if multiple rows exist) and are colored by subject identity."
                    ),
                ),
            ),
            (
                "Histogram",
                _figure_block(
                    hist,
                    (
                        f"X-axis is {spec.label} ({spec.unit}); Y-axis is probability density. "
                        "Bars compare task-wise empirical distributions. "
                        "Separation between task histograms indicates task-linked differences in QC burden."
                    ),
                ),
            ),
            (
                "Density",
                _figure_block(
                    density,
                    (
                        f"X-axis is {spec.label} ({spec.unit}); Y-axis is kernel density estimate. "
                        "Curves summarize distribution shape per task. "
                        "Broad or multi-peaked curves indicate high between-subject variability."
                    ),
                ),
            ),
        ],
        level=4,
    )

    detail_panels: str
    if multi_dataset_mode:
        profile_ds_tabs: List[Tuple[str, str]] = []
        ranking_ds_tabs: List[Tuple[str, str]] = []
        ds_iter = list(dataset_order) if dataset_order else sorted(df_view["dataset"].astype(str).unique())
        for ds in ds_iter:
            ds_df = df_view.loc[df_view["dataset"].astype(str) == ds].copy()
            if ds_df.empty:
                msg = f"<p>Dataset <strong>{html.escape(str(ds))}</strong> has no values for {spec.label} in {view_label} view.</p>"
                profile_ds_tabs.append((str(ds), msg))
                ranking_ds_tabs.append((str(ds), msg))
                continue
            ds_profile = plot_task_profiles(
                ds_df,
                title=f"Within-subject profiles across tasks ({view_label}) - {ds}",
                y_label=f"{spec.label} ({spec.unit})",
            )
            ds_ranking_html = _subject_ranking_table_html(
                ds_df,
                title=f"Subject ranking by {spec.label} ({view_label}) - {ds}",
                value_label=spec.unit,
            )
            profile_ds_tabs.append(
                (
                    ds,
                    _figure_block(
                        ds_profile,
                        (
                            f"X-axis is task; Y-axis is {spec.label} ({spec.unit}). "
                            "Thin lines are within-subject trajectories and thick line is cohort median for this dataset only."
                        ),
                    ),
                )
            )
            ranking_ds_tabs.append(
                (
                    ds,
                    ds_ranking_html
                    + (
                        "<p class='fig-note'><strong>How to interpret:</strong> "
                        f"Scroll the ranking table to inspect subjects with highest upper-tail (p95) {spec.label} within dataset {ds}.</p>"
                    ),
                )
            )
        detail_panels = subtabs_html(
            f"detail-datasets-view-{spec.key}-{view_label.lower().replace(' ', '-')}",
            [
                (
                    "Within-subject profiles across tasks",
                    subtabs_html(
                        f"detail-datasets-profile-{spec.key}-{view_label.lower().replace(' ', '-')}",
                        profile_ds_tabs,
                        level=5,
                    ),
                ),
                (
                    "Subject ranking table",
                    subtabs_html(
                        f"detail-datasets-ranking-{spec.key}-{view_label.lower().replace(' ', '-')}",
                        ranking_ds_tabs,
                        level=5,
                    ),
                ),
            ],
            level=4,
        )
    else:
        detail_panels = (
            _figure_block(
                profile,
                (
                    f"X-axis is task; Y-axis is {spec.label} ({spec.unit}). "
                    "Thin lines are within-subject trajectories across tasks; the thick line is cohort median per task. "
                    "Use this panel to separate subject-specific shifts from cohort-level task effects."
                ),
            )
            + ranking_html
            + (
                "<p class='fig-note'><strong>How to interpret:</strong> "
                f"The ranking table is scrollable and lists subjects ordered by upper-tail (p95) {spec.label} across tasks. "
                f"Columns show mean, median, and p95 in {spec.unit}; use it to prioritize subject-level QC follow-up.</p>"
            )
        )

    return (
        "<div class='metric-block'>"
        f"<h4>{spec.label}</h4>"
        f"<p><strong>Unit:</strong> {spec.unit}</p>"
        + dist_tabs
        + detail_panels
        + "</div>"
    )


def _metric_tab_content(df: pd.DataFrame, metric_name: str, view: str, view_label: str) -> str:
    specs = COMPONENTS.get(metric_name, [])
    if not specs:
        return "<p>No metric definition available.</p>"

    comp_tabs: List[Tuple[str, str]] = []
    dataset_order = (
        sorted(df["dataset"].astype(str).unique())
        if ("dataset" in df.columns and df["dataset"].astype(str).nunique() > 1)
        else None
    )
    for spec in specs:
        comp_df = _component_frame(df, spec, view=view)
        if comp_df.empty:
            continue
        comp_tabs.append(
            (
                spec.label,
                _metric_component_panel(comp_df, spec, view_label, metric_name, dataset_order=dataset_order),
            )
        )

    if not comp_tabs:
        return "<p>No available columns for this metric in the selected attempt.</p>"

    return subtabs_html(
        f"metric-{metric_name.lower()}-{view}",
        comp_tabs,
        level=3,
    )


def _build_summary_distributions_section_qc(df: pd.DataFrame, *, view: str, view_label: str) -> str:
    """First-level QC summary distributions (single or multi-dataset)."""
    if df.empty:
        return "<section><h2>Summary distributions</h2><p>No QC rows available for this view.</p></section>"

    multi_dataset = "dataset" in df.columns and (df["dataset"].astype(str).nunique() > 1)
    if multi_dataset:
        tabs: List[Tuple[str, str]] = [
            (
                "Pooled sample",
                _summary_distribution_grid_html(
                    df,
                    view=view,
                    view_label=view_label,
                    summary_group_id=f"qc-summary-strip-{re.sub(r'[^a-z0-9]+','-',view_label.lower())}-pooled",
                ),
            )
        ]
        # One dot per dataset (mean of that dataset's recordings), so the whole
        # collection can be compared at a glance instead of dataset-by-dataset.
        tabs.append(
            (
                "Dataset means",
                _summary_distribution_dataset_grid_html(
                    df,
                    view=view,
                    summary_group_id=f"qc-summary-strip-{re.sub(r'[^a-z0-9]+','-',view_label.lower())}-datasetmeans",
                ),
            )
        )
        for ds in sorted(df["dataset"].astype(str).unique()):
            ds_df = df.loc[df["dataset"].astype(str) == ds].copy()
            tabs.append(
                (
                    ds,
                    _summary_distribution_grid_html(
                        ds_df,
                        view=view,
                        view_label=f"{view_label} - {ds}",
                        summary_group_id=f"qc-summary-strip-{re.sub(r'[^a-z0-9]+','-',view_label.lower())}-{re.sub(r'[^a-z0-9]+','-',ds.lower())}",
                    ),
                )
            )
        body = subtabs_html(
            f"qc-summary-dist-{re.sub(r'[^a-z0-9]+','-',view_label.lower())}",
            tabs,
            level=2,
        )
    else:
        body = _summary_distribution_grid_html(
            df,
            view=view,
            view_label=view_label,
            summary_group_id=f"qc-summary-strip-{re.sub(r'[^a-z0-9]+','-',view_label.lower())}",
        )

    return (
        "<section>"
        "<h2>Summary distributions</h2>"
        "<p>Compact pooled QC screen. Each dot is one recording row; hover reveals dataset/subject/task entities.</p>"
        + body
        + "</section>"
    )


def _view_of(top_tab: str) -> str:
    """The channel-type view a top tab shows: combined, mag, eeg, else grad."""
    if top_tab == "Combined (mag+grad)":
        return "combined"
    if top_tab == "MAG":
        return "mag"
    if top_tab == "EEG":
        return "eeg"
    return "grad"


def _tab_has_data(df: pd.DataFrame, top_tab: str) -> bool:
    """True when the table holds values of the tab's channel type (the
    combined tab: of magnetometers or gradiometers)."""
    view = _view_of(top_tab)
    if view == "combined":
        return _has_channel_type_data(df, "mag") or _has_channel_type_data(df, "grad")
    return _has_channel_type_data(df, view)


def _overview_columns(view: str) -> List[str]:
    """The columns a view's Cohort QC overview lists (its summary table and
    column availability), sorted: those of its own channel types (the EEG
    view its EEG columns; the MEG views, combined, MAG and GRAD, those of
    magnetometers and gradiometers) and the columns of every type."""
    def own(spec: ComponentSpec) -> Tuple[Optional[str], ...]:
        return (spec.eeg_col,) if view == "eeg" else (spec.mag_col, spec.grad_col)

    return sorted({c for specs in COMPONENTS.values() for spec in specs for c in (*own(spec), spec.global_col) if c})


def _tab_content(
    df: pd.DataFrame,
    top_tab: str,
) -> str:
    view = _view_of(top_tab)

    has_view_data = _has_channel_type_data(df, view) if view in {"mag", "grad", "eeg"} else True
    metric_tabs: List[Tuple[str, str]] = []
    if has_view_data:
        for metric in kept(METRIC_ORDER, SECTION_OF, str):
            metric_tabs.append((metric, _metric_tab_content(df, metric, view=view, view_label=top_tab)))
    else:
        metric_tabs.append(
            (
                "No data",
                (
                    "<section><h2>Channel-type availability</h2>"
                    f"<p>This dataset has no {view.upper()} information in the loaded QC TSV columns, so metric panels are not available for this tab.</p>"
                    "</section>"
                ),
            )
        )

    selected_cols = _overview_columns(view)

    overview_html = (
        "<section>"
        "<h2>Cohort QC overview</h2>"
        "<p><strong>Purpose:</strong> summarize QC percentages and burdens for the selected channel-type view before diving into per-metric panels. "
        "The settings snapshots and machine-readable inputs are gathered in the dedicated <em>Settings</em> tab.</p>"
        + _summary_table_html(df, selected_cols)
        + "</section>"
    )

    metrics_html = (
        "<section>"
        "<h2>QC metrics details</h2>"
        "<p><strong>Important:</strong> each metric panel provides distribution views, subject trajectories, and ranking to complement QA with explicit QC burden summaries.</p>"
        + subtabs_html(f"top-{re.sub(r'[^a-z0-9]+','-',top_tab.lower())}", metric_tabs, level=2)
        + "</section>"
    )

    return subtabs_html(
        f"qc-sections-{re.sub(r'[^a-z0-9]+','-',top_tab.lower())}",
        [
            ("Summary distributions", _build_summary_distributions_section_qc(df, view=view, view_label=top_tab)),
            ("Cohort QC overview", overview_html),
            ("QC metrics details", metrics_html),
        ] + (
            [("ECG/EOG signal provenance", _prov)]  # it belongs to ECG and EOG: built when either is
            if builds(PROVENANCE) and (_prov := _qc_provenance_section_html(
                df, multi=("dataset" in df.columns and df["dataset"].astype(str).nunique() > 1)))
            else []
        ),
        level=1,
    )


def _tab_contents(df: pd.DataFrame, tabs: Sequence[str], options: ReportOptions, n_jobs: int) -> List[str]:
    """Each top tab's content (:func:`_tab_content`), built side by side with
    the option ``tabs_side_by_side`` (at most ``n_jobs`` at a time:
    :mod:`meg_qc.plotting.tab_processes`)."""
    return tab_contents(_tab_content, [(df, tab) for tab in tabs], workers_for(options, n_jobs, len(tabs)))


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def _build_report_html(
    report_name: str,
    df: pd.DataFrame,
    source_rows: Sequence[str],
    attempt_text: str,
    general_settings_snapshots: Dict[str, dict],
    gqi_settings_snapshots: Dict[str, dict],
    allowed_tabs: Optional[Sequence[str]] = None,
    provenance: Sequence[str] = (),
    report_options: ReportOptions = ReportOptions(),
    n_jobs: int = 1,
    level: str = "dataset",
) -> str:
    """``provenance``: the sentences saying a dataset's recordings were
    computed by different MEEGqc versions or settings
    (:func:`meg_qc.summaries.provenance_note`), shown near the top;
    ``report_options``: how the page is built (:mod:`meg_qc.plotting.report_options`:
    ``values_once``, :mod:`meg_qc.plotting.shared_values`; ``parts`` at
    ``level`` ("dataset" or "multi"), :data:`SECTION_OF`; a page built with any option not its default says so
    under its header; ``tabs_side_by_side``, its top tabs built side by side,
    at most ``n_jobs`` at a time: :mod:`meg_qc.plotting.tab_processes`)."""
    from meg_qc.plotting.universal_plots import build_settings_tab_html, SETTINGS_TAB_CSS as settings_css
    values_once = report_options.values_once
    start_page(id_prefix="lazy-qc", empty_text="No data available for this panel.", default_height=620,
               options=report_options, level=level)
    generated = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    version = getattr(meg_qc, "__version__", "unknown")

    # The tabs: those of the caller's selection (the modality's), else every
    # tab, whose channel type has values in the table (no MAG tab for
    # recordings without magnetometers); all of them when none has.
    tabs_to_use = list(allowed_tabs) if allowed_tabs is not None else list(TOP_TABS)
    active_tabs = [top_tab for top_tab in tabs_to_use if _tab_has_data(df, top_tab)] or tabs_to_use

    tab_buttons = []
    tab_panels = []
    for idx, (top_tab, content) in enumerate(zip(active_tabs, _tab_contents(df, active_tabs, report_options,
                                                                            n_jobs))):
        tab_id = f"qc-top-tab-{idx}"
        active = " active" if idx == 0 else ""
        tab_buttons.append(f"<button class='tab-btn{active}' data-target='{tab_id}'>{top_tab}</button>")
        tab_panels.append(f"<div id='{tab_id}' class='tab-content{active}'>{content}</div>")

    # Dedicated Settings tab: general + GQI snapshots per dataset, plus the
    # machine-readable input subsection (moved out of the page body so it never
    # overflows its box).
    settings_pairs = []
    for ds_name in sorted(general_settings_snapshots):
        settings_pairs.append((f"General settings: {ds_name}", general_settings_snapshots[ds_name]))
    for ds_name in sorted(gqi_settings_snapshots):
        settings_pairs.append((f"GQI attempt settings: {ds_name}", gqi_settings_snapshots[ds_name]))
    settings_tab_id = f"qc-top-tab-{len(active_tabs)}"
    settings_content = build_settings_tab_html(
        settings_pairs,
        intro="General MEEGqc settings (QA-safe) and the GQI attempt configuration used for this QC report.",
        machine_readable_rows=list(source_rows),
        machine_readable_intro="QC TSV derivatives and config files consumed to build this report.",
    )
    tab_buttons.append(f"<button class='tab-btn' data-target='{settings_tab_id}'>Settings</button>")
    tab_panels.append(f"<div id='{settings_tab_id}' class='tab-content'>{settings_content}</div>")

    lazy_payload_scripts = payload_script_tags_html()
    help_css, help_js = figure_help.page_css(), figure_help.page_js()

    return f"""
{HTML_HEAD_START}
  <title>QC dataset report {report_name}</title>
  {plotly_js_html()}
  <style>
    body {{
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      margin: 0;
      color: #1a1a1a;
      background: linear-gradient(135deg, #f6fbff, #edf6ff 45%, #f9fcff);
    }}
    main {{ max-width: 1360px; margin: 0 auto; padding: 28px 24px 56px; }}
    h1, h2, h3, h4 {{ margin: 0 0 10px; }}
    h1 {{ font-size: 30px; letter-spacing: 0.2px; }}
    h2 {{ margin-top: 24px; font-size: 22px; }}
    h3 {{ margin-top: 12px; font-size: 18px; }}
    h4 {{ margin-top: 14px; font-size: 15px; color: #284b63; }}
    .report-header {{ display: flex; gap: 14px; align-items: flex-start; justify-content: space-between; flex-wrap: wrap; }}
    section {{
      background: rgba(255, 255, 255, 0.90);
      border: 1px solid #dce9f7;
      border-radius: 14px;
      padding: 16px 16px 10px;
      margin-top: 16px;
      box-shadow: 0 6px 24px rgba(5, 45, 79, 0.06);
    }}
    .metric-block {{ border-top: 1px solid #e7eef8; margin-top: 14px; padding-top: 12px; }}
    pre {{
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      word-break: break-word;
      background: #f4f8fd;
      border: 1px solid #d8e4f3;
      border-radius: 8px;
      padding: 10px;
      font-size: 12px;
    }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
    th, td {{ border: 1px solid #d5e3f3; padding: 7px 8px; text-align: left; vertical-align: top; }}
    th {{ background: #e7f1ff; color: #224c78; }}
    .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
{SUMMARY_GRID_CSS}
    .tile {{ border: 1px solid #d9e7f8; border-radius: 10px; padding: 10px; background: #fbfdff; }}
    .fig {{ border-top: 1px solid #e7eef8; margin-top: 10px; padding-top: 10px; overflow: visible; }}
    .fig-title {{
      font-size: 16px;
      font-weight: 700;
      color: #1a3a5c;
      text-align: center;
      padding: 10px 8px 2px;
      line-height: 1.3;
    }}
    .fig .js-plotly-plot {{ width: 100% !important; }}
    .lazy-plot-wrap {{ width: 100%; }}
    .plot-controls {{
      margin-top: 10px;
      padding: 10px 12px 12px;
      border: 1px solid #c7dbf2;
      border-radius: 10px;
      background: #f4f9ff;
      display: none;
    }}
    .plot-controls.active {{ display: block; }}
    .plot-control-group {{ margin-bottom: 10px; }}
    .plot-control-group:last-child {{ margin-bottom: 0; }}
    .plot-control-title {{
      font-size: 12px;
      font-weight: 700;
      color: #21486f;
      margin-bottom: 6px;
      letter-spacing: 0.1px;
    }}
    .plot-control-row {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
{CONTROL_BUTTON_CSS}
    .fig-note {{ margin: 6px 2px 14px; font-size: 13px; line-height: 1.45; color: #2a425f; }}
    .tab-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
{TAB_BUTTON_CSS}
    .tab-btn.active {{ background: #1d4ed8; border-color: #1d4ed8; color: #ffffff; font-weight: 700; }}
    .tab-content {{ display: none; margin-top: 8px; }}
    .tab-content.active {{ display: block; }}
    .subtab-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 10px; }}
    .subtab-group {{ border: 1px solid #d8e6f7; border-radius: 12px; padding: 10px 10px 8px; margin-top: 10px; }}
    .subtab-group.level-1 {{ background: #dbeafe; border-color: #7fb0ea; }}
    .subtab-group.level-2 {{ background: #ecf5ff; border-color: #a8c8ee; }}
    .subtab-group.level-3 {{ background: #f5f9ff; border-color: #c1d8f2; }}
    .subtab-group.level-4 {{ background: #ffffff; border-color: #d9e6f7; }}
    .subtab-group.level-1 > .subtab-row .subtab-btn {{ background: #cfe3ff; border-color: #79a9e4; font-weight: 600; }}
    .subtab-group.level-2 > .subtab-row .subtab-btn {{ background: #e2efff; border-color: #9fc2e8; }}
    .subtab-group.level-3 > .subtab-row .subtab-btn {{ background: #edf5ff; border-color: #b2cfea; }}
{SUBTAB_BUTTON_CSS}
    .subtab-btn.active {{ background: #cfe3ff; border-color: #79a9e4; color: #16a34a; font-weight: 700; }}
    .ranking-scroll {{
      max-height: 520px;
      overflow-y: auto;
      border: 1px solid #d7e5f7;
      border-radius: 10px;
      background: #ffffff;
    }}
    .ranking-table {{ width: 100%; border-collapse: collapse; margin-top: 0; }}
    .ranking-table thead th {{
      position: sticky;
      top: 0;
      z-index: 1;
      background: #e7f1ff;
      color: #1f3f61;
    }}
    .ranking-table td, .ranking-table th {{ padding: 7px 9px; border: 1px solid #d5e3f3; }}
    .subtab-content {{ display: none; }}
    .subtab-content.active {{ display: block; }}
    .report-tools {{ display: flex; gap: 8px; margin-top: 8px; flex-wrap: wrap; }}
{TOOL_BUTTON_CSS}
    .tool-btn.active {{ background: #1d4ed8; border-color: #1d4ed8; color: #ffffff; }}
{LOADING_SCREEN_CSS}
    .loading-overlay.hidden {{ opacity: 0; pointer-events: none; }}
{LOADING_CARD_CSS}
    .loading-title {{ font-weight: 700; color: #1e3a5f; margin-bottom: 4px; }}
    .loading-subtitle {{ color: #334e68; font-size: 13px; }}
    @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
{settings_css}
{_PLOT_SETTINGS_CSS}{help_css}
  </style>
</head>
<body>
  {_PLOT_SETTINGS_HTML}
  <div id="report-loading-overlay" class="loading-overlay">
    <div class="loading-card">
      <div class="loading-spinner"></div>
      <div class="loading-title">Loading QC report</div>
      <div class="loading-subtitle">Rendering visible figures...</div>
    </div>
  </div>
  <main>
    <section>
      <div class="report-header">
        <div>
          <h1>MEEGqc QC dataset report: {report_name}</h1>
          <p><strong>Generated:</strong> {generated}</p>
          <p><strong>MEEGqc version:</strong> {version}</p>
          <p><strong>Attempt selection:</strong> {html.escape(attempt_text)}</p>
          {"".join(f"<p><strong>Versions:</strong> {html.escape(text)}</p>" for text in provenance if text)}{note_html(report_options, SECTION_OF.values())}<p><strong>Important:</strong> this QC report complements QA views with burden percentages and ranking summaries per metric.</p>
        </div>
      </div>
{REPORT_TOOLS_HTML}
{tab_row_html(''.join(tab_buttons))}
      {''.join(tab_panels)}
{BODY_END_HTML}
  {lazy_payload_scripts}
{script_start_js(values_once)}
{PAGE_SCRIPT_VARIABLES_JS}

      function getPayloadFromScript(payloadId) {{
        if (!payloadId) return null;
        if (lazyPayloadCache[payloadId]) return lazyPayloadCache[payloadId];
        const payloadEl = document.getElementById(payloadId);
        if (!payloadEl || !payloadEl.textContent) return null;
        try {{
          const payload = withPlotTemplate(JSON.parse(payloadEl.textContent));
          lazyPayloadCache[payloadId] = payload;
          payloadEl.textContent = '';
          if (payloadEl.parentNode) payloadEl.parentNode.removeChild(payloadEl);
          return payload;
        }} catch (err) {{
          return null;
        }}
      }}

      function hideLoadingOverlay() {{
        if (!loadingOverlay || loadingOverlay.dataset.hidden === '1') return;
        loadingOverlay.dataset.hidden = '1';
        loadingOverlay.classList.add('hidden');
        window.setTimeout(() => {{
          if (loadingOverlay && loadingOverlay.parentNode) loadingOverlay.parentNode.removeChild(loadingOverlay);
        }}, 260);
      }}
{PLOTLY_CONTROL_ACTION_JS}
{CONTROLS_AND_SUMMARY_BARS_JS}
      function renderLazyInScope(scopeRoot) {{
        if (typeof Plotly === 'undefined') return Promise.resolve();
        const scope = scopeRoot || document;
        const placeholders = Array.from(scope.querySelectorAll('.js-lazy-plot'));
        const renderPromises = [];
        placeholders.forEach((el) => {{
          if (el.dataset.rendered === '1') return;
          if (el.offsetParent === null) return;
          const payloadId = el.dataset.payloadId;
          const payload = getPayloadFromScript(payloadId);
          if (!payload || !payload.figure) return;
          try {{
            const p = Plotly.newPlot(el, payload.figure.data || [], payload.figure.layout || {{}}, payload.config || {{responsive: true, displaylogo: false}});
            const post = (p && typeof p.then === 'function') ? p : Promise.resolve(p);
            const withControls = post.then(() => {{
              renderExternalControls(el, payload.controls || [], payload.kind || 'Other');
            }});
            el.dataset.rendered = '1';
            renderPromises.push(withControls.catch(() => undefined));
          }} catch (err) {{}}
        }});
        return renderPromises.length ? Promise.all(renderPromises).then(() => undefined) : Promise.resolve();
      }}
{LAZY_TEARDOWN_JS}
{_PLOT_SETTINGS_JS}
      function applyGridToPlot(plotEl, show) {{
        if (typeof Plotly === 'undefined' || !plotEl) return;
        const layout = plotEl.layout || {{}};
        const axisKeys = Object.keys(layout).filter((k) => k.startsWith('xaxis') || k.startsWith('yaxis'));
        const relayoutUpdate = {{}};
        if (axisKeys.length === 0) {{
          relayoutUpdate['xaxis.showgrid'] = show;
          relayoutUpdate['yaxis.showgrid'] = show;
        }} else {{
          axisKeys.forEach((k) => {{ relayoutUpdate[`${{k}}.showgrid`] = show; }});
        }}
        try {{ Plotly.relayout(plotEl, relayoutUpdate); }} catch (err) {{}}
      }}

      function applyGridState(show, scopeRoot) {{
        const scope = scopeRoot || document;
        const plots = Array.from(scope.querySelectorAll('.js-plotly-plot'));
        plots.forEach((plotEl) => applyGridToPlot(plotEl, show));
      }}

      function resizePlots(targetId) {{
        if (typeof Plotly === 'undefined') return Promise.resolve();
        const root = document.getElementById(targetId);
        if (!root) return Promise.resolve();
        return renderLazyInScope(root).then(() => {{
          bindSummarySharedControls(root);
          const plots = Array.from(root.querySelectorAll('.js-plotly-plot'));
          plots.forEach((plotEl) => {{ try {{ Plotly.Plots.resize(plotEl); }} catch (err) {{}} }});
          if (!gridsVisible) applyGridState(false, root);
        }});
      }}

      function activate(targetId) {{
        const activePrev = tabs.find(t => t.classList.contains('active'));
        if (activePrev && activePrev.id !== targetId) {{
          teardownLazyInScope(activePrev);
        }}
        tabs.forEach(t => t.classList.toggle('active', t.id === targetId));
        buttons.forEach(b => b.classList.toggle('active', b.dataset.target === targetId));
        window.requestAnimationFrame(() => {{
          resizePlots(targetId).then(() => window.setTimeout(() => resizePlots(targetId), 120));
        }});
      }}

      buttons.forEach(btn => btn.addEventListener('click', () => activate(btn.dataset.target)));
      if (buttons.length > 0) activate(buttons[0].dataset.target);

      if (gridToggleBtn) {{
        gridToggleBtn.addEventListener('click', () => {{
          gridsVisible = !gridsVisible;
          applyGridState(gridsVisible, document);
          gridToggleBtn.textContent = gridsVisible ? 'Hide grids' : 'Show grids';
          gridToggleBtn.classList.toggle('active', gridsVisible);
        }});
      }}

      function activateSubtab(groupId, targetId) {{
{SUBTAB_SWITCH_JS}
        if (activePanel) renderLazyInScope(activePanel);
        const activeTop = tabs.find(t => t.classList.contains('active'));
        if (activeTop) window.requestAnimationFrame(() => resizePlots(activeTop.id));
      }}

      const subButtonsAll = Array.from(document.querySelectorAll('.subtab-btn'));
      const seenGroups = new Set();
      subButtonsAll.forEach(btn => {{
        const groupId = btn.dataset.tabGroup;
        if (!groupId) return;
        btn.addEventListener('click', () => activateSubtab(groupId, btn.dataset.target));
        seenGroups.add(groupId);
      }});
      seenGroups.forEach(groupId => {{
        const firstBtn = document.querySelector(`.subtab-btn[data-tab-group="${{groupId}}"]`);
        if (firstBtn) activateSubtab(groupId, firstBtn.dataset.target);
      }});

      bindSummarySharedControls(document);

      window.addEventListener('resize', () => {{
        const active = tabs.find(t => t.classList.contains('active'));
        if (active) resizePlots(active.id);
      }});

      window.requestAnimationFrame(() => {{
        const active = tabs.find(t => t.classList.contains('active'));
        const p = active ? resizePlots(active.id) : Promise.resolve();
        p.then(() => window.setTimeout(hideLoadingOverlay, 120)).catch(() => hideLoadingOverlay());
      }});{help_js}
    }})();
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _combined_report(output_html: Optional[str], **page) -> Optional[Path]:
    """The report of both modalities, built (:func:`_build_report_html` with
    ``page``) and written only where the path given names a file (into a
    folder, as into the analysis folder, only the per-modality reports go):
    its path; None, and nothing built or written, without a path or for a
    folder. Each page starts its own figures (``start_page``), so the
    per-modality pages are the same whether this one was built or not."""
    if not output_html or not names_a_file(output_html):
        return None
    return _write_combined_report(_build_report_html(**page), output_html, page["report_options"].split_output)


def _write_combined_report(report_html: str, output_html: str, split: bool = False) -> Path:
    """Write the report of both modalities at the file path given (``split``,
    the report option ``split_output``: as a folder,
    :mod:`meg_qc.plotting.report_split`)."""
    return write_report(report_html, Path(output_html), split)


def _write_qc_report(bundle: QCDatasetBundle, report_html: str, modality: str,
                     output_html: Optional[str], split: bool = False) -> Path:
    """Write one modality's QC report of ``bundle``'s attempt: into its
    analysis folder (:func:`meg_qc.outputs.write`), or where ``output_html``
    says; ``split`` (the report option ``split_output``): as a folder
    (:mod:`meg_qc.plotting.report_split`)."""
    default = path_for(bundle.analysis, "dataset_qc_report", attempt=bundle.attempt, modality=modality)
    if not output_html:
        return write_report(report_html, default, split,
                            lambda page: write(bundle.analysis, "dataset_qc_report", page, attempt=bundle.attempt,
                                               modality=modality))
    return write_report(report_html, report_path(output_html, modality, default.name), split)


def make_dataset_qc_plots_meg_qc(
    dataset_path: str,
    input_tsv: Optional[str] = None,
    output_html: Optional[str] = None,
    attempt: Optional[int] = None,
    derivatives_base: Optional[str] = None,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    output_layout: str = "bids",
    report_options: ReportOptions = ReportOptions(),
    n_jobs: int = 1,
) -> Optional[Path]:
    """Build one dataset-level QC HTML report from GQI summary TSV.

    Parameters
    ----------
    dataset_path
        BIDS dataset root.
    input_tsv
        Optional explicit GQI TSV path. If omitted, latest attempt is used.
    output_html
        Optional explicit output HTML path.
    attempt
        Optional attempt number (used only when ``input_tsv`` is omitted).
    derivatives_base
        Optional external derivatives parent root (same convention as QA CLI).
    analysis_mode
        Analysis root selection mode (``non-profile``, ``new-profile``, ``reuse-profile``, ``latest-profile``).
    analysis_id
        Profile ID used with ``analysis_mode='reuse-profile'``.
    output_layout
        ``"bids"`` preserves the existing external tree. ``"literal"`` uses
        ``derivatives_base`` as the folder containing ``MEEGqc``.
    report_options
        How the report is built (:mod:`meg_qc.plotting.report_options`).
    n_jobs
        The plotting's number of jobs: how many of a page's top tabs are
        built side by side with the report option ``tabs_side_by_side``
        (-1: one per tab, at most the machine's cores).

    Returns
    -------
    Path or None
        Path to generated HTML report, or ``None`` when generation fails.
    """
    try:
        bundle = _load_one_dataset_bundle(
            dataset_path=dataset_path,
            derivatives_base=derivatives_base,
            input_tsv=input_tsv,
            attempt=attempt,
            output_layout=output_layout,
            analysis_mode=analysis_mode,
            analysis_id=analysis_id,
        )
    except Exception as exc:
        print(f"___MEGqc___: QC dataset report: unable to resolve inputs: {exc}")
        return None

    out_path = _combined_report(
        output_html,
        report_name=bundle.dataset_name,
        df=bundle.df,
        source_rows=_source_rows(bundle),
        attempt_text=str(bundle.attempt) if bundle.attempt is not None else "n/a",
        general_settings_snapshots={bundle.dataset_name: bundle.general_settings_snapshot},
        gqi_settings_snapshots={bundle.dataset_name: bundle.gqi_settings_snapshot},
        report_options=report_options,
        n_jobs=n_jobs,
    )
    if out_path:
        print(f"___MEGqc___: QC dataset report created: {out_path}")

    print(f"___MEGqc___: Source TSV used: {bundle.tsv_path}")
    if bundle.cfg_path is not None:
        print(f"___MEGqc___: Config snapshot used: {bundle.cfg_path}")
    else:
        print("___MEGqc___: Config snapshot used: none found for selected attempt")
    print(f"___MEGqc___: Derivatives root: {bundle.derivatives_root}")

    # ── Per-modality separate HTML reports ──────────────────────────────
    _common_src = _source_rows(bundle)
    _common_kw = dict(
        attempt_text=str(bundle.attempt) if bundle.attempt is not None else "n/a",
        general_settings_snapshots={bundle.dataset_name: bundle.general_settings_snapshot},
        gqi_settings_snapshots={bundle.dataset_name: bundle.gqi_settings_snapshot},
        report_options=report_options,
        n_jobs=n_jobs,
    )

    # MEG-only report (Combined+MAG+GRAD) — only if this dataset has MEG recordings.
    # _has_modality uses the BIDS 'modality' column (set from TSV subfolder/filename)
    # so MEG files containing a few EEG channels are NOT counted as EEG datasets.
    has_meg = _has_modality(bundle.df, "meg")
    if has_meg:
        meg_df = _filter_by_modality(bundle.df, "meg")
        meg_html = _build_report_html(
            report_name=bundle.dataset_name, df=meg_df, source_rows=_common_src,
            allowed_tabs=["Combined (mag+grad)", "MAG", "GRAD"], **_common_kw,
            provenance=[provenance_note(bundle.recordings.get("meg"))],
        )
        meg_path = _write_qc_report(bundle, meg_html, "meg", output_html, report_options.split_output)
        print(f"___MEGqc___:   MEG QC report: {meg_path}")

    # EEG-only report — only if this dataset has genuine EEG recordings.
    has_eeg = _has_modality(bundle.df, "eeg")
    if has_eeg:
        eeg_df = _filter_by_modality(bundle.df, "eeg")
        eeg_html = _build_report_html(
            report_name=bundle.dataset_name, df=eeg_df, source_rows=_common_src,
            allowed_tabs=["EEG"], **_common_kw,
            provenance=[provenance_note(bundle.recordings.get("eeg"))],
        )
        eeg_path = _write_qc_report(bundle, eeg_html, "eeg", output_html, report_options.split_output)
        print(f"___MEGqc___:   EEG QC report: {eeg_path}")

    if out_path:
        return out_path
    # Return primary per-modality path
    if has_meg:
        return meg_path
    if has_eeg:
        return eeg_path
    return None


def make_dataset_qc_plots_multi_meg_qc(
    dataset_paths: Sequence[str],
    output_html: Optional[str] = None,
    attempt: Optional[int] = None,
    derivatives_base: Optional[str] = None,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    output_layout: str = "bids",
    report_options: ReportOptions = ReportOptions(),
    n_jobs: int = 1,
) -> Optional[Path]:
    """Build one multi-dataset QC HTML report from multiple GQI summary TSVs,
    built with ``report_options`` (:mod:`meg_qc.plotting.report_options`;
    ``n_jobs``: the plotting's number of jobs, which bounds how many of a
    page's top tabs are built side by side with ``tabs_side_by_side``)."""
    if not dataset_paths:
        print("___MEGqc___: QC multi report: no datasets provided.")
        return None

    validate_literal_dataset_names(dataset_paths, output_layout)

    bundles: List[QCDatasetBundle] = []
    skipped: List[str] = []
    for ds in dataset_paths:
        dataset_base = dataset_derivatives_output(
            derivatives_base,
            ds,
            output_layout,
            multiple_datasets=len(dataset_paths) > 1,
        )
        try:
            bundle = _load_one_dataset_bundle(
                dataset_path=ds,
                derivatives_base=dataset_base,
                input_tsv=None,
                attempt=attempt,
                output_layout=output_layout,
                analysis_mode=analysis_mode,
                analysis_id=analysis_id,
            )
        except Exception as exc:
            # One dataset without QC output (calculation still running, timed
            # out, or failed) must not discard the whole comparison. Skip it,
            # record it, and report on the rest.
            print(f"___MEGqc___: QC multi report: skipping dataset '{ds}': {exc}")
            skipped.append(f"{os.path.basename(str(ds).rstrip('/'))}: {exc}")
            continue
        bundles.append(bundle)

    if not bundles:
        print("___MEGqc___: QC multi report: no dataset could be loaded; nothing to compare.")
        return None
    if len(bundles) < 2:
        print(f"___MEGqc___: QC multi report: only {len(bundles)} dataset loaded "
              f"({len(skipped)} skipped); a multi-dataset comparison needs at least 2.")
        return None
    if skipped:
        print(f"___MEGqc___: QC multi report: {len(bundles)} dataset(s) included, "
              f"{len(skipped)} skipped: {'; '.join(skipped[:5])}"
              f"{' ...' if len(skipped) > 5 else ''}")

    df_all = pd.concat([b.df for b in bundles], ignore_index=True)
    names = [b.dataset_name for b in bundles]
    report_name = " + ".join(names)
    source_rows: List[str] = []
    for b in bundles:
        source_rows.extend(_source_rows(b))
    attempts = sorted({str(b.attempt) if b.attempt is not None else "n/a" for b in bundles})
    attempt_text = ", ".join(attempts)
    general_snapshots = {b.dataset_name: b.general_settings_snapshot for b in bundles}
    gqi_snapshots = {b.dataset_name: b.gqi_settings_snapshot for b in bundles}

    out_path = _combined_report(
        output_html,
        report_name=report_name,
        df=df_all,
        source_rows=source_rows,
        attempt_text=attempt_text,
        general_settings_snapshots=general_snapshots,
        gqi_settings_snapshots=gqi_snapshots,
        report_options=report_options,
        n_jobs=n_jobs,
    )
    if out_path:
        print(f"___MEGqc___: QC multi-dataset report created: {out_path}")
    for b in bundles:
        print(f"___MEGqc___:   {b.dataset_name} -> {b.tsv_path}")

    # ── Per-modality separate HTML reports ──────────────────────────────
    # Per-modality reports beside the report path given (or in the folder
    # given), or in the first dataset's analysis folder when no output was given.
    # Generic filename (no dataset list — long names break some file systems)
    # plus the GQI attempt and a unique run id so repeated runs never collide
    # and names are identical across operating systems.
    run_id = dt.datetime.now().strftime(STAMP_FORMAT)

    def _write_multi(report_html: str, modality: str) -> Path:
        """Into the first dataset's analysis folder; or where the path given
        says, as a dataset's report: beside it with the modality in the name
        (``report_meg.html``), or in it when it is a folder."""
        values = dict(attempt=attempt, stamp=run_id, modality=modality)
        default = path_for(bundles[0].analysis, "multi_qc_report", **values)
        if not output_html:
            return write_report(report_html, default, report_options.split_output,
                                lambda page: write(bundles[0].analysis, "multi_qc_report", page, **values))
        return write_report(report_html, report_path(output_html, modality, default.name),
                            report_options.split_output)

    def _modality_subset(modality_df):
        """Restrict title/sources/snapshots to the datasets actually present in
        this modality, so a MEG report never lists EEG-only datasets (and vice
        versa)."""
        if "dataset" in modality_df.columns:
            present = set(modality_df["dataset"].astype(str).unique())
        else:
            present = set(names)
        sub_names = [n for n in names if n in present] or list(names)
        sub_report_name = " + ".join(sub_names)
        sub_source_rows = [r for r in source_rows if any(r.startswith(f"{n}:") for n in sub_names)]
        sub_general = {k: v for k, v in general_snapshots.items() if k in present}
        sub_gqi = {k: v for k, v in gqi_snapshots.items() if k in present}
        return sub_report_name, sub_source_rows, sub_general, sub_gqi

    # Use BIDS modality column for authoritative MEG/EEG classification.
    # _has_modality checks the 'modality' column set from TSV subfolder/filename,
    # so MEG datasets that contain a few EEG channels do NOT appear in EEG reports.
    has_meg = _has_modality(df_all, "meg")
    if has_meg:
        meg_df = _filter_by_modality(df_all, "meg")
        meg_name, meg_src, meg_gen, meg_gqi = _modality_subset(meg_df)
        meg_html = _build_report_html(
            report_name=meg_name, df=meg_df,
            source_rows=meg_src, attempt_text=attempt_text,
            general_settings_snapshots=meg_gen, gqi_settings_snapshots=meg_gqi,
            allowed_tabs=["Combined (mag+grad)", "MAG", "GRAD"],
            provenance=[provenance_note(b.recordings.get("meg"), b.dataset_name) for b in bundles],
            report_options=report_options, n_jobs=n_jobs, level="multi",
        )
        meg_path = _write_multi(meg_html, "meg")
        print(f"___MEGqc___:   MEG QC multi report: {meg_path}")
        if out_path is None:
            out_path = meg_path

    has_eeg = _has_modality(df_all, "eeg")
    if has_eeg:
        eeg_df = _filter_by_modality(df_all, "eeg")
        eeg_name, eeg_src, eeg_gen, eeg_gqi = _modality_subset(eeg_df)
        eeg_html = _build_report_html(
            report_name=eeg_name, df=eeg_df,
            source_rows=eeg_src, attempt_text=attempt_text,
            general_settings_snapshots=eeg_gen, gqi_settings_snapshots=eeg_gqi,
            allowed_tabs=["EEG"],
            provenance=[provenance_note(b.recordings.get("eeg"), b.dataset_name) for b in bundles],
            report_options=report_options, n_jobs=n_jobs, level="multi",
        )
        eeg_path = _write_multi(eeg_html, "eeg")
        print(f"___MEGqc___:   EEG QC multi report: {eeg_path}")
        if out_path is None:
            out_path = eeg_path

    return out_path
