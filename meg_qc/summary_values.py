"""What the reports derive from one recording: the recording's own values
(its ECG and EOG reference sources, the plugins, its head motion) and, per
channel type, the parts each metric gives (:class:`TypeValues`, made by
:func:`meg_qc.summaries.type_values`) with the recording's row of the dataset
tables (:class:`RunMetricRow`).

Part of the summaries (:mod:`meg_qc.summaries`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.outputs import Found, read
from meg_qc.plotting.reference_sources import (
    first_row, format_plugin_references, plugin_references_in, remember_label, source_key,
)
from meg_qc.summary_records import CH_TYPES, TYPES_OF, RecordingTables, RunMeta, RunRecord
from meg_qc.summary_tables import finite_or_nan, finite_values

def mains_peak_ratio(psd: np.ndarray, freqs: np.ndarray) -> Optional[np.ndarray]:
    """Per channel, the PSD at the mains peak (the strongest median PSD
    between 45 and 65 Hz) over the channel's median PSD from 1 to 40 Hz away
    from it: what the subject report's PSD topographies show. None when the
    PSD holds no number."""
    if psd.size == 0 or np.isnan(psd).all():
        return None

    mains_mask = (freqs >= 45.0) & (freqs <= 65.0)
    if np.any(mains_mask):
        mains_band = psd[:, mains_mask]
        mains_freqs = freqs[mains_mask]
        mains_idx_local = int(np.nanargmax(np.nanmedian(mains_band, axis=0)))
        mains_freq = float(mains_freqs[mains_idx_local])
        mains_idx = int(np.where(mains_mask)[0][mains_idx_local])
    else:
        mains_idx = int(np.nanargmax(np.nanmedian(psd, axis=0)))
        mains_freq = float(freqs[mains_idx])

    baseline_mask = (freqs >= 1.0) & (freqs <= 40.0) & ((freqs < mains_freq - 2.0) | (freqs > mains_freq + 2.0))
    if np.any(baseline_mask):
        baseline = np.nanmedian(psd[:, baseline_mask], axis=1)
    else:
        baseline = np.nanmedian(psd, axis=1)

    eps = np.nanmedian(np.abs(psd)) * 1e-9 + 1e-30
    return psd[:, mains_idx] / (baseline + eps)


def reference_signal_source(found: Optional[Found]) -> Tuple[str, str]:
    """Where a recording's ECG/EOG reference came from, and the plugin's
    display name, from the first data row of its ``desc-ECGchannel`` /
    ``desc-EOGchannel`` table.

    The calculation module writes ``signal_source`` on the first data row
    ("recorded", "mne_reconstructed" or a plugin's name, e.g. "megnet", with
    its display name in ``signal_source_label``). Only that first row carries
    it, so the whole file is not needed. ``("n/a", "")`` when the file is
    missing or does not carry the column, which is the case for outputs
    produced before provenance was recorded. A display name read is noted
    for the reports (:func:`meg_qc.plotting.reference_sources.remember_label`).
    """
    if found is None:
        return "n/a", ""
    value = "n/a"
    row = first_row(found)
    for col in ("signal_source", "recorded_or_reconstructed"):
        if row.get(col, "").strip():
            value = row[col].strip()
            break
    label = row.get("signal_source_label", "").strip()
    if label:
        remember_label(source_key(value), label)
    return value, label


_AGREEMENT_DESC = re.compile(r"^(ECG|EOG)channel([a-z][a-z0-9]*)$")


def plugin_agreement(files: Dict[str, Found]) -> str:
    """Each plugin reference's agreement with the recording's own reference,
    from the first row of its ``desc-<kind>channel<plugin>`` table."""
    parts = []
    for desc, found in sorted(files.items()):
        match = _AGREEMENT_DESC.match(str(desc))
        if not match:
            continue
        try:
            row = read(found, rows=1)
        except Exception:
            continue
        if {"agreement_precision", "agreement_recall"} <= set(row.columns):
            prec, rec = row["agreement_precision"].iloc[0], row["agreement_recall"].iloc[0]
            if pd.notna(prec) and pd.notna(rec):
                parts.append(f"{match.group(2)}:{match.group(1)}:{float(prec):.4f}:{float(rec):.4f}")
    return ";".join(parts)


def head_fd_threshold(df: pd.DataFrame) -> float:
    """The framewise displacement threshold a ``desc-HeadMotion`` table holds
    (its column ``fd_threshold_mm``, first row), NaN when it holds none: the
    calculation always writes it, outputs of other versions or layouts may
    not, and no other value is assumed in its place."""
    if "fd_threshold_mm" not in df.columns:
        return np.nan
    found = pd.to_numeric(df["fd_threshold_mm"], errors="coerce").dropna()
    return float(found.iloc[0]) if len(found) else np.nan


def _fd_values(df: pd.DataFrame) -> Dict[str, float]:
    """The mean framewise displacement and the share of seconds above the
    table's threshold (NaN without the column ``fd``, or without a threshold:
    :func:`head_fd_threshold`)."""
    fd = pd.to_numeric(df["fd"], errors="coerce").to_numpy(dtype=float)[1:] if "fd" in df.columns else np.empty(0)
    thr = head_fd_threshold(df)
    return {"head_fd_mean": float(np.nanmean(fd)) if fd.size else np.nan,
            "head_fd_percent": float(100.0 * np.nanmean(fd > thr)) if fd.size and np.isfinite(thr) else np.nan}


def head_motion_summary(found: Found) -> Dict[str, float]:
    """A recording's head motion in a few numbers, from its ``desc-HeadMotion``
    table (one row per second): largest displacement from the start, mean
    framewise displacement, share of seconds above the FD threshold, largest
    rotation, and the mean position of the head origin in the device."""
    try:
        df = read(found)
    except Exception:
        return {}
    if df.empty or "displacement" not in df.columns:
        return {}
    out = {
        "head_max_displacement": float(np.nanmax(df["displacement"])),
        **_fd_values(df),
        "head_max_rotation": float(np.nanmax(df["rotation"])) if "rotation" in df.columns else np.nan,
    }
    for axis in "xyz":
        col = f"origin_{axis}"
        out[f"head_{col}"] = float(np.nanmean(df[col])) if col in df.columns else np.nan
    return out


# --------------------------------------------------------------------------- #
# A recording's values, per channel type
# --------------------------------------------------------------------------- #
@dataclass
class RunMetricRow:
    run_key: str
    subject: str
    session: str
    task: str
    run: str
    condition: str
    acquisition: str
    recording: str
    processing: str
    channel_type: str
    std_mean: float = np.nan
    std_median: float = np.nan
    std_upper_tail: float = np.nan
    std_median_norm: float = np.nan
    std_upper_tail_norm: float = np.nan
    ptp_mean: float = np.nan
    ptp_median: float = np.nan
    ptp_upper_tail: float = np.nan
    ptp_median_norm: float = np.nan
    ptp_upper_tail_norm: float = np.nan
    mains_ratio: float = np.nan
    mains_harmonics_ratio: float = np.nan
    ecg_mean_abs_corr: float = np.nan
    ecg_p95_abs_corr: float = np.nan
    eog_mean_abs_corr: float = np.nan
    eog_p95_abs_corr: float = np.nan
    muscle_mean: float = np.nan
    muscle_median: float = np.nan
    muscle_p95: float = np.nan
    # Where the ECG/EOG reference signal came from for this recording:
    # "recorded" (a real ECG/EOG channel), "mne_reconstructed" (rebuilt by MNE
    # from the MEG channels) or a plugin's name such as "megnet" (a synthetic
    # component picked by MEGnet). Written per recording by the calculation module; surfaced here so
    # dataset- and multi-dataset-level reports can show how much of their
    # physiological QC rests on synthetic signals.
    ecg_signal_source: str = "n/a"
    eog_signal_source: str = "n/a"
    # A plugin's display name ("MEGnet"), read from the recording's reference
    # table, so the report can name the plugin even where it is not
    # installed.
    ecg_signal_source_label: str = ""
    eog_signal_source_label: str = ""
    # Plugins whose own reference was analyzed for this recording (beside the
    # recorded one or instead of it): "megnet:MEGnet".
    plugin_references: str = ""
    # Head motion of the recording (desc-HeadMotion; one value per recording,
    # repeated on its rows of each channel type).
    head_max_displacement: float = np.nan
    head_fd_mean: float = np.nan
    head_fd_percent: float = np.nan
    head_max_rotation: float = np.nan
    head_origin_x: float = np.nan
    head_origin_y: float = np.nan
    head_origin_z: float = np.nan
    # How far a plugin's events agreed with the recorded (or reconstructed)
    # reference of the same recording: "megnet:ECG:0.98:0.95;megnet:EOG:..."
    # (source, kind, precision, recall).
    plugin_agreement: str = ""


#: The scalar fields of :class:`RunMetricRow` that hold one channel type's
#: values (the others are the recording's and repeat on each of its rows).
TYPE_SCALARS = (
    "std_mean", "std_median", "std_upper_tail", "std_median_norm", "std_upper_tail_norm",
    "ptp_mean", "ptp_median", "ptp_upper_tail", "ptp_median_norm", "ptp_upper_tail_norm",
    "mains_ratio", "mains_harmonics_ratio", "ecg_mean_abs_corr", "ecg_p95_abs_corr",
    "eog_mean_abs_corr", "eog_p95_abs_corr", "muscle_mean", "muscle_median", "muscle_p95",
)


#: The recording's own fields of :class:`RunMetricRow` (:func:`shared_values`).
RECORDING_SCALARS = (
    "ecg_signal_source", "eog_signal_source", "ecg_signal_source_label", "eog_signal_source_label",
    "plugin_references", "head_max_displacement", "head_fd_mean", "head_fd_percent",
    "head_max_rotation", "head_origin_x", "head_origin_y", "head_origin_z", "plugin_agreement",
)


@dataclass
class AmplitudeValues:
    """STD or PtP of one channel type of one recording, as the dataset
    reports derive them from its channels x epochs table."""

    #: Channels x epochs, in display units (:func:`amplitude_scale_unit`).
    matrix: np.ndarray
    names: List[str]
    #: Per channel over epochs: the median (STD) or the 95th percentile (PtP).
    per_channel: np.ndarray
    #: Per channel, the mean over epochs.
    mean: np.ndarray
    #: Per channel over epochs: the 95th (STD) or the 99th percentile (PtP).
    upper: np.ndarray
    #: The recording's values: the median over channels of ``per_channel``,
    #: the 95th percentile over channels of ``upper`` (of ``per_channel``
    #: when no upper value is finite), the mean of ``mean``, and the median
    #: and 95th percentile of ``per_channel`` robustly normalized. NaN when
    #: no channel has a finite value.
    central: float
    upper_tail: float
    mean_of_means: float
    median_norm: float
    upper_tail_norm: float
    #: Per epoch, quantiles over channels (``q05`` to ``q95``, ``mean``,
    #: ``top5``: the mean of the five largest).
    profile: Dict[str, np.ndarray]


@dataclass
class PsdValues:
    """The PSD of one channel type of one recording, as the reports derive it."""

    freqs: np.ndarray
    #: Channels x frequencies, in the table's units.
    matrix: np.ndarray
    names: List[str]
    #: Per channel: the share of its amplitude spectrum (the sum of its
    #: amplitude spectral density) within 1 Hz of the mains frequency, and of
    #: its harmonics (:func:`mains_and_harmonics_ratio`).
    mains: np.ndarray
    harmonics: np.ndarray
    #: Per frequency, quantiles over channels, with ``freqs``.
    profile: Dict[str, np.ndarray]


@dataclass
class TypeValues:
    """Everything the dataset reports derive from one recording for one
    channel type: the parts each metric gives (None or empty when the metric
    has no table for this type) and the recording's row."""

    ch_type: str
    std: Optional[AmplitudeValues]
    ptp: Optional[AmplitudeValues]
    psd: Optional[PsdValues]
    #: Per channel, |r| with the ECG / EOG reference (None: no table).
    ecg: Optional[np.ndarray]
    eog: Optional[np.ndarray]
    #: The muscle z-scores (finite, in order), when computed on this type.
    muscle: Optional[np.ndarray]
    row: RunMetricRow


def recording_types(record: RunRecord, tables: RecordingTables) -> List[str]:
    """The channel types a recording's tables hold values of, in
    :data:`CH_TYPES` order, without the types of the other modality."""
    present = set(tables.std_data) | set(tables.ptp_data) | set(tables.psd_data)
    present |= set(tables.ecg_raw_data) | set(tables.eog_raw_data) | set(tables.muscle_data)
    allowed = TYPES_OF.get(record.meta.bids_suffix, CH_TYPES)
    return [t for t in CH_TYPES if t in present and t in allowed]


def shared_values(record: RunRecord) -> Dict[str, object]:
    """The recording's own fields of its rows (:data:`RECORDING_SCALARS`):
    its ECG and EOG reference sources, the plugins whose reference was
    analyzed, its head motion, the plugins' agreement."""
    files = record.found
    ecg_source, ecg_label = reference_signal_source(files.get("ECGchannel"))
    eog_source, eog_label = reference_signal_source(files.get("EOGchannel"))
    return dict(
        ecg_signal_source=ecg_source,
        eog_signal_source=eog_source,
        ecg_signal_source_label=ecg_label,
        eog_signal_source_label=eog_label,
        plugin_references=format_plugin_references(plugin_references_in(
            files, lambda desc: reference_signal_source(files[desc])[1])),
        **(head_motion_summary(files["HeadMotion"]) if "HeadMotion" in files else {}),
        plugin_agreement=plugin_agreement(files),
    )


def metric_row(meta: RunMeta, ch_type: str, shared: Dict[str, object]) -> RunMetricRow:
    """A recording's row for one channel type, its values not yet set
    (``shared``: :func:`shared_values` of the recording)."""
    return RunMetricRow(
        run_key=meta.run_key,
        subject=meta.subject,
        session=meta.session,
        task=meta.task,
        run=meta.run,
        condition=meta.condition,
        acquisition=meta.acquisition,
        recording=meta.recording,
        processing=meta.processing,
        channel_type=ch_type,
        **shared,
    )


def reference_values(data: Dict[str, np.ndarray], ch_type: str, metric: str,
                     row: RunMetricRow) -> Optional[np.ndarray]:
    """Each channel's |r| with the ECG or EOG reference (``metric``: ``ecg``,
    ``eog``) of one channel type (None: no table for it), their mean and 95th
    percentile put in ``row``."""
    if ch_type not in data:
        return None
    values = np.asarray(data[ch_type], dtype=float)
    vals = finite_values(values)
    if vals.size:
        setattr(row, f"{metric}_mean_abs_corr", finite_or_nan(np.nanmean(vals)))
        setattr(row, f"{metric}_p95_abs_corr", finite_or_nan(np.nanquantile(vals, 0.95)))
    return values


def muscle_values(data: Dict[str, np.ndarray], ch_type: str, row: RunMetricRow) -> Optional[np.ndarray]:
    """The muscle z-scores computed on one channel type (finite, in order;
    None when they were computed on another), their mean, median and 95th
    percentile put in ``row``."""
    if ch_type not in data:
        return None
    muscle = finite_values(data[ch_type])
    if muscle.size:
        row.muscle_mean = finite_or_nan(np.nanmean(muscle))
        row.muscle_median = finite_or_nan(np.nanmedian(muscle))
        row.muscle_p95 = finite_or_nan(np.nanquantile(muscle, 0.95))
    return muscle
