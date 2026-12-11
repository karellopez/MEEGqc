"""The summaries of MEEGqc's results: what the reports derive from each
recording and from each dataset, computed by ONE definition and stored by the
calculation (roadmap 2.3, MEEGQC_NEXT_ROUND_PLAN section 13).

A recording's summaries are written by the recording's worker right after its
metrics, from the metric files it has just written
(:func:`write_recording_summaries`): ``desc-ChannelSummary``,
``desc-EpochSummary``, ``desc-MuscleProfile``, ``desc-PSDProfile`` and
``desc-Summary`` (what each holds: :mod:`meg_qc.summary_recording`).

A dataset's summaries, one set per modality at the top of the results folder,
are built from its recordings' summaries (and their STD and PtP tables for
the matrices) at the end of every calculation run, again whenever they are
stale (:func:`meg_qc.summary_freshness.dataset_stale`):
``desc-DatasetRecordings``, ``desc-DatasetChannels``,
``desc-DatasetMuscleProfile``, ``[task-<task>_]desc-Dataset{STDs,PtPsManual}``
(:mod:`meg_qc.summary_dataset`) and the index ``desc-DatasetSummaryIndex``.
:func:`summarize` does both for an analysis folder; the command
``meegqc-summarize`` runs it on outputs written by earlier versions, without
computing a metric again.

Every number is computed by the functions the dataset reports used to hold:
the same operations in the same order, so a summary equals what a report
computed from the metric files. The dataset QA, dataset QC and multi-dataset
reports read the summaries (:mod:`meg_qc.summary_reading`) and compute
nothing from the metric tables. Amplitudes are in the units the dataset
reports draw (:func:`meg_qc.systems.amplitude_scale_unit`: fT for
magnetometers, fT/cm for gradiometers, µV for EEG), named in each table's
``units`` column; like the dataset reports, :func:`amplitude_values` scales
every gradiometer as a planar one, axial (CTF) ones too (reported in the
plan, 2.3a: fixing it there fixes both).

The parts, by purpose, each importing only those before it:
:mod:`meg_qc.summary_tables` (numbers and cells), :mod:`meg_qc.summary_records`
(a recording's files and tables), :mod:`meg_qc.summary_values` (what is
derived from one recording), :mod:`meg_qc.summary_recording` (a recording's
summary files), :mod:`meg_qc.summary_dataset` (a dataset's),
:mod:`meg_qc.summary_freshness` (whether they are up to date). This module
holds what the calculation and the reports call by its name: the measures the
Global Quality Index scores, the mains frequency, the robust normalization,
:func:`numbers`, the provenance and the making of every summary. Above it,
:mod:`meg_qc.summary_reading` is what the dataset reports read.

Qt-free; reads and writes only through :mod:`meg_qc.outputs`.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import meg_qc
from meg_qc.outputs import Analysis, Found, Inventory, Recording, read, scan, select, write, write_beside
from meg_qc.outputs.columns import names as column_names
from meg_qc.outputs.kinds import MODALITIES, fill
from meg_qc.outputs.kinds import kind as output_kind
from meg_qc.summary_dataset import (
    DATASET_MATRICES, TaskMatrices, dataset_channels, dataset_muscle_profile, dataset_recordings, dataset_sources,
    of_recording, summarized_records,
)
from meg_qc.summary_freshness import absent_in, dataset_stale, settings_of, summaries_fresh
from meg_qc.summary_gqi2 import KEY as GQI2_KEY
from meg_qc.summary_gqi2 import gqi2_block
from meg_qc.summary_recording import (
    SUMMARY_FORMAT, channel_summary, epoch_summary, flag_tables, muscle_profile, psd_profile, sha256_of,
    simple_metrics, summary_content,
)
from meg_qc.summary_records import (
    RecordingTables, RunRecord, add_to_records, condition_of, matrices_of, read_recording_tables, record_key,
    row_names, run_records, task_of,
)
from meg_qc.summary_tables import (
    finite_or_nan, finite_values, na, nan_quantile, profile_quantiles, quiet, safe_dict,
)
from meg_qc.summary_values import (
    AmplitudeValues, PsdValues, RunMetricRow, TypeValues, metric_row, muscle_values, recording_types,
    reference_values, shared_values,
)
from meg_qc.systems import amplitude_scale_unit



# --------------------------------------------------------------------------- #
# The measures the Global Quality Index scores (GQI 1)
# --------------------------------------------------------------------------- #
#: The absolute correlation above which a channel counts as highly correlated
#: with the ECG or EOG when the settings give none (``[GlobalQualityIndex]
#: correlation_threshold``; fixed at it in MEEGqc 1.2.0 and earlier).
CORRELATION_THRESHOLD = 0.8


def noise_power_percent(psd_global: dict, sensor_type: str) -> Optional[float]:
    """The share of the amplitude spectrum, in percent, of the noise
    frequencies found in the average amplitude spectral density of
    ``sensor_type``'s channels (summed over the frequencies); None when the
    PSD found none for it."""
    details = safe_dict(safe_dict(safe_dict(psd_global).get(sensor_type)).get("details"))
    if not details:
        return None
    return sum(d.get("percent_of_this_noise_ampl_relative_to_all_signal_global", 0) for d in details.values())


def bad_channel_percent(section: dict) -> Optional[float]:
    """The mean, over channel types, of the percent of noisy and of flat
    channels a whole-recording STD or PtP section records; None without any."""
    section = safe_dict(section)
    vals = []
    for st in ["mag", "grad", "eeg"]:
        st_data = safe_dict(section.get(st))
        if st_data:
            vals.append(st_data.get("percent_of_noisy_ch"))
            vals.append(st_data.get("percent_of_flat_ch"))
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def high_correlations(data: dict, section: str, contamination_key: str,
                      threshold: float = CORRELATION_THRESHOLD) -> List[Tuple[str, int, int, float]]:
    """``(sensor type, channels with |r| above threshold, channels, percent)``
    for each sensor type of an ECG or EOG section of a SimpleMetrics file
    (``threshold``: ``[GlobalQualityIndex] correlation_threshold``)."""
    out = []
    for sensor_type in ["mag", "grad", "eeg"]:
        entries = data.get(section)
        entries = safe_dict(entries)
        entries = safe_dict(entries.get(contamination_key))
        entries = safe_dict(entries.get(sensor_type))
        entries = safe_dict(entries.get("details"))
        total = len(entries)
        high_corr = sum(
            1
            for _, pair in entries.items()
            if isinstance(pair, (list, tuple)) and pair and abs(pair[0]) > threshold
        )
        percent = 100 * high_corr / total if total > 0 else 0
        out.append((sensor_type, high_corr, total, percent))
    return out


#: The parts of a SimpleMetrics file that hold values per channel type: a
#: type the recording has holds its values there, a type it lacks null.
_PER_TYPE_PARTS = (("STD", "STD_all_time_series"), ("STD", "STD_epoch"), ("PSD", "PSD_global"),
                   ("PSD", "PSD_local"), ("PTP_MANUAL", "ptp_manual_all"), ("PTP_MANUAL", "ptp_manual_epoch"),
                   ("ECG", "all_channels_ranked_by_ECG_contamination_level"),
                   ("EOG", "all_channels_ranked_by_EOG_contamination_level"))


def channel_types_of(data: dict) -> Optional[set]:
    """The channel types (``mag``, ``grad``, ``eeg``) a recording has, from
    its SimpleMetrics content ``data``: those with values in a part that
    holds values per type. None when no such part was computed (nothing
    says which types it has)."""
    parts = [safe_dict(safe_dict(data.get(metric)).get(part)) for metric, part in _PER_TYPE_PARTS]
    parts = [part for part in parts if part]
    if not parts:
        return None
    return {ch_type for ch_type in ("mag", "grad", "eeg") if any(part.get(ch_type) for part in parts)}


def mean_or_none(percents) -> Optional[float]:
    """The mean of the values that are not None; None when there are none."""
    vals = [p for p in percents if p is not None]
    return mean(vals) if vals else None


def muscle_percent(muscle: dict) -> Optional[float]:
    """The muscle events per scored value, in percent (the GQI's muscle
    measure; ``total_number_of_events`` holds the number of scored samples)."""
    muscle = safe_dict(muscle)
    total_events = muscle.get("total_number_of_events")
    muscle_events = safe_dict(muscle.get("zscore_thresholds")).get("number_muscle_events")
    if muscle_events is not None and total_events is not None:
        return 100.0 * muscle_events / total_events if total_events else float(muscle_events)
    return None


def gqi_measures(data: dict, threshold: float = CORRELATION_THRESHOLD) -> Dict[str, Optional[float]]:
    """What the Global Quality Index scores, before its grading: the GQI's
    ``GQI_metrics`` of a recording's SimpleMetrics content ``data``, the
    ECG and EOG percents with ``threshold`` (``[GlobalQualityIndex]
    correlation_threshold``)."""
    std_pct = bad_channel_percent(data["STD"].get("STD_all_time_series")) if data.get("STD") else None
    ptp_pct = bad_channel_percent(data["PTP_MANUAL"].get("ptp_manual_all")) if data.get("PTP_MANUAL") else None
    bad = [v for v in (std_pct, ptp_pct) if v is not None]
    return {
        "bad_pct": mean(bad) if bad else None,
        "std_pct": std_pct,
        "ptp_pct": ptp_pct,
        "ecg_pct": mean_or_none(_contamination_percents(data, "ECG", threshold)),
        "eog_pct": mean_or_none(_contamination_percents(data, "EOG", threshold)),
        "muscle_pct": muscle_percent(data.get("MUSCLE")),
        "psd_noise_pct": _noise_percent(data),
    }


def _contamination_percents(data: dict, section: str, threshold: float) -> List[float]:
    """Per sensor type, the percent of channels above ``threshold`` in the
    ECG or EOG ``section`` of a SimpleMetrics content (:func:`high_correlations`);
    empty when the section has none."""
    if not data.get(section):
        return []
    key = f"all_channels_ranked_by_{section}_contamination_level"
    return [p for _t, _h, _n, p in high_correlations(data, section, key, threshold)]


def _noise_percent(data: dict) -> Optional[float]:
    """The mean over sensor types of :func:`noise_power_percent` of a
    SimpleMetrics content; None when the PSD found noise for none."""
    psd_global = safe_dict(safe_dict(data.get("PSD")).get("PSD_global"))
    noise = [noise_power_percent(psd_global, t) for t in ("mag", "grad", "eeg")]
    noise_values = [v for v in noise if v is not None]
    return mean(noise_values) if noise_values else None


def gqi_block(simple: dict, threshold: float) -> Dict[str, object]:
    """A Summary's ``gqi_measures``: :func:`gqi_measures` of a recording's
    SimpleMetrics content ``simple`` with the ``correlation_threshold`` they
    were counted with; empty without the content."""
    if not simple:
        return {}
    return {**{name: na(value) for name, value in gqi_measures(simple, threshold).items()},
            "correlation_threshold": threshold}

# --------------------------------------------------------------------------- #
# What the reports derive from one recording, per channel type
# --------------------------------------------------------------------------- #
def robust_normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.full(arr.shape, np.nan, dtype=float)
    core = arr[finite]
    center = float(np.nanmedian(core))
    q25, q75 = np.nanquantile(core, [0.25, 0.75])
    scale = float(q75 - q25)
    if (not np.isfinite(scale)) or scale <= np.finfo(float).eps:
        std = float(np.nanstd(core))
        scale = std if std > np.finfo(float).eps else 1.0
    out = np.full(arr.shape, np.nan, dtype=float)
    out[finite] = (arr[finite] - center) / scale
    return out


def mains_ratio(psd: np.ndarray, freqs: np.ndarray, dropna: bool = True) -> np.ndarray:
    if psd.size == 0 or freqs.size == 0:
        return np.array([], dtype=float)

    fmax = float(np.nanmax(freqs))
    if not np.isfinite(fmax) or fmax <= 0:
        return np.array([], dtype=float)

    mask = _mains_mask(freqs, fmax)
    if mask is None:
        return np.array([], dtype=float)

    total = np.nansum(psd, axis=1)
    mains = np.nansum(psd[:, mask], axis=1)
    ratio = mains / np.maximum(total, np.finfo(float).eps)
    return finite_values(ratio) if dropna else ratio


def _mains_mask(freqs: np.ndarray, fmax: float) -> Optional[np.ndarray]:
    """The frequencies within 1 Hz of 50 or 60 Hz or a harmonic up to
    ``fmax``; None when there is none."""
    targets = []
    for base in (50.0, 60.0):
        harmonic = base
        while harmonic <= fmax + 1.0:
            targets.append(harmonic)
            harmonic += base

    if not targets:
        return None

    mask = np.zeros(freqs.shape, dtype=bool)
    for target in targets:
        mask |= np.abs(freqs - target) <= 1.0
    return mask if np.any(mask) else None


def mains_and_harmonics_ratio(psd: np.ndarray, freqs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    psd = np.asarray(psd, dtype=float)
    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    if psd.size == 0 or freqs.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    ref_profile = np.nanmedian(psd, axis=0)
    mains_base = mains_frequency(freqs, ref_profile)
    if mains_base is None:
        fallback = mains_ratio(psd, freqs, dropna=False)
        return fallback, np.full(fallback.shape, np.nan, dtype=float)

    mains_mask = np.abs(freqs - mains_base) <= 1.0
    harmonic_mask = np.zeros(freqs.shape, dtype=bool)
    harmonic = mains_base * 2.0
    fmax = float(np.nanmax(freqs))
    while harmonic <= fmax + 0.5:
        harmonic_mask |= np.abs(freqs - harmonic) <= 1.0
        harmonic += mains_base

    total = np.nansum(psd, axis=1)
    denom = np.maximum(total, np.finfo(float).eps)
    mains = np.nansum(psd[:, mains_mask], axis=1) / denom
    harmonics = np.nansum(psd[:, harmonic_mask], axis=1) / denom
    return mains, harmonics


def mains_frequency(freqs: np.ndarray, psd_q50: np.ndarray) -> Optional[float]:
    freqs = np.asarray(freqs, dtype=float).reshape(-1)
    psd_q50 = np.asarray(psd_q50, dtype=float).reshape(-1)
    if freqs.size == 0 or psd_q50.size == 0:
        return None

    n = min(freqs.size, psd_q50.size)
    freqs = freqs[:n]
    psd_q50 = psd_q50[:n]
    finite = np.isfinite(freqs) & np.isfinite(psd_q50)
    if not np.any(finite):
        return None
    freqs = freqs[finite]
    psd_q50 = psd_q50[finite]

    candidate_scores: Dict[float, float] = {}
    for base in (50.0, 60.0):
        band = (freqs >= base - 3.0) & (freqs <= base + 3.0)
        if np.any(band):
            candidate_scores[base] = float(np.nanmax(psd_q50[band]))
    if not candidate_scores:
        return None
    return max(candidate_scores.items(), key=lambda item: item[1])[0]


def amplitude_values(matrix: np.ndarray, names: Sequence[str], metric: str, ch_type: str,
                     system: Optional[str] = None) -> AmplitudeValues:
    """:class:`AmplitudeValues` of an STD (``metric`` "std") or PtP ("ptp")
    channels x epochs matrix in SI units, scaled to the display units of
    ``ch_type`` on ``system`` (:func:`amplitude_scale_unit`)."""
    scale, _ = amplitude_scale_unit(ch_type, system)
    scaled = np.asarray(matrix, dtype=float) * scale
    if metric == "std":
        per_channel = np.nanmedian(scaled, axis=1)
        mean_all = np.nanmean(scaled, axis=1)
        upper = nan_quantile(scaled, 0.95, axis=1)
    else:
        per_channel = nan_quantile(scaled, 0.95, axis=1)
        mean_all = np.nanmean(scaled, axis=1)
        upper = nan_quantile(scaled, 0.99, axis=1)
    norm = robust_normalize(per_channel)
    default = finite_values(per_channel)
    means = finite_values(mean_all)
    uppers = finite_values(upper)
    central = upper_tail = mean_of_means = median_norm = upper_tail_norm = float("nan")
    if default.size:
        central = finite_or_nan(float(np.nanmedian(default)))
        upper_tail = finite_or_nan(float(np.nanquantile(uppers if uppers.size else default, 0.95)))
    if means.size:
        mean_of_means = finite_or_nan(np.nanmean(means))
    norm_finite = finite_values(norm)
    if norm_finite.size:
        median_norm = finite_or_nan(np.nanmedian(norm_finite))
        upper_tail_norm = finite_or_nan(np.nanquantile(norm_finite, 0.95))
    return AmplitudeValues(
        matrix=scaled, names=list(names), per_channel=per_channel, mean=mean_all, upper=upper,
        central=central, upper_tail=upper_tail, mean_of_means=mean_of_means,
        median_norm=median_norm, upper_tail_norm=upper_tail_norm, profile=profile_quantiles(scaled),
    )


def type_values(record: RunRecord, tables: RecordingTables, ch_type: str,
                shared: Dict[str, object]) -> TypeValues:
    """:class:`TypeValues` of one channel type of one recording (``shared``:
    :func:`meg_qc.summary_values.shared_values` of it)."""
    row = metric_row(record.meta, ch_type, shared)
    std = _amplitude(tables.std_data, tables.std_names, "std", ch_type, tables.system, row)
    ptp = _amplitude(tables.ptp_data, tables.ptp_names, "ptp", ch_type, tables.system, row)
    psd = _psd_values(tables, ch_type, row)
    ecg = reference_values(tables.ecg_raw_data, ch_type, "ecg", row)
    eog = reference_values(tables.eog_raw_data, ch_type, "eog", row)
    muscle = muscle_values(tables.muscle_data, ch_type, row)
    return TypeValues(ch_type, std, ptp, psd, ecg, eog, muscle, row)


def _amplitude(data: Dict[str, np.ndarray], names: Dict[str, List[str]], metric: str, ch_type: str,
               system: Optional[str], row: RunMetricRow) -> Optional[AmplitudeValues]:
    """:func:`amplitude_values` of ``ch_type``'s STD or PtP matrix
    (``metric``: ``std``, ``ptp``), its recording's values put in ``row``;
    None without the matrix."""
    if ch_type not in data:
        return None
    values = amplitude_values(data[ch_type], row_names(names, data, ch_type), metric, ch_type, system)
    setattr(row, f"{metric}_median", values.central)
    setattr(row, f"{metric}_upper_tail", values.upper_tail)
    setattr(row, f"{metric}_mean", values.mean_of_means)
    setattr(row, f"{metric}_median_norm", values.median_norm)
    setattr(row, f"{metric}_upper_tail_norm", values.upper_tail_norm)
    return values


def _psd_values(tables: RecordingTables, ch_type: str, row: RunMetricRow) -> Optional[PsdValues]:
    """``ch_type``'s :class:`PsdValues`, the mean mains and harmonics ratios
    put in ``row``; None without its PSD."""
    if ch_type not in tables.psd_data:
        return None
    freqs, matrix = tables.psd_data[ch_type]
    ratios_all, harmonics_all = mains_and_harmonics_ratio(matrix, freqs)
    ratios = finite_values(ratios_all)
    if ratios.size:
        row.mains_ratio = finite_or_nan(np.nanmean(ratios))
    harmonics = finite_values(harmonics_all)
    if harmonics.size:
        row.mains_harmonics_ratio = finite_or_nan(np.nanmean(harmonics))
    quant = profile_quantiles(matrix)
    quant["freqs"] = freqs
    return PsdValues(freqs=freqs, matrix=matrix, names=list(tables.psd_names.get(ch_type, [])),
                     mains=ratios_all, harmonics=harmonics_all, profile=quant)

# --------------------------------------------------------------------------- #
# Reading a summary table
# --------------------------------------------------------------------------- #
def numbers(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """``frame`` (a summary table read as text, ``read(found, verbatim=True)``)
    with ``columns`` as numbers, each the exact value the file holds (Python's
    ``float``); ``n/a`` and empty cells are NaN.

    Not ``pd.to_numeric`` nor ``read_csv``'s default parser: they are off by
    one unit in the last place for about a third of the numbers a table
    holds (measured: 92,506 of 300,000), so a summary read with them would
    not hold what was written. ``read_csv(..., float_precision="round_trip")``
    is exact too."""
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = np.array([np.nan if str(v).strip() in ("", "n/a") else float(v)
                                    for v in out[column]], dtype=float)
    return out


def channel_table(found: Optional[Found]) -> pd.DataFrame:
    if found is None:
        return pd.DataFrame(columns=column_names("channel_summary"))
    return numbers(read(found, verbatim=True),
                   [c for c in column_names("channel_summary") if c not in ("name", "type", "lobe", "units")])


def read_muscle_profile(found: Optional[Found]) -> Optional[Tuple[str, int, np.ndarray]]:
    if found is None:
        return None
    table = numbers(read(found, verbatim=True), ["second", "zscore_max"])
    if table.empty:
        return None
    return (str(table["type"].iloc[0]), int(table["second"].iloc[0]),
            table["zscore_max"].to_numpy(dtype=float))


# --------------------------------------------------------------------------- #
# Where a recording's metrics came from
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Provenance:
    """What computed a recording's metrics: the MEEGqc version, the SHA-256
    of the settings snapshot (None when not known) and the correlation
    threshold the settings give (``[GlobalQualityIndex]
    correlation_threshold``; the default when not known)."""

    meegqc_version: Optional[str]
    settings_sha256: Optional[str]
    correlation_threshold: float = CORRELATION_THRESHOLD


def settings_sha256(data: bytes) -> str:
    """The SHA-256 (hex) of a settings snapshot's bytes."""
    return hashlib.sha256(data).hexdigest()


def provenance_of(inventory: Inventory, recording: Recording) -> Provenance:
    """What computed a recording's metrics, as an analysis folder records it:
    the version its profile manifest names (``meg_qc_version``, the last
    version that ran a calculation there; written since 0.7.0), and the
    settings snapshot that lists the recording's raw file (the newest when
    several do)."""
    version = None
    manifest = select(inventory, "profile_manifest")
    if manifest:
        try:
            version = read(manifest[0]).get("meg_qc_version")
        except Exception:
            version = None
    snapshot = settings_of(inventory, recording)
    if snapshot is None:
        return Provenance(version, None)
    return Provenance(version, sha256_of(snapshot), correlation_threshold_in(snapshot))


def correlation_threshold_in(snapshot: Found) -> float:
    """``[GlobalQualityIndex] correlation_threshold`` of a settings snapshot;
    :data:`CORRELATION_THRESHOLD` when it has none (snapshots of MEEGqc 1.2.0
    and earlier: the threshold was fixed at it) or it cannot be read."""
    import configparser

    try:
        config = configparser.ConfigParser()
        config.read_string(read(snapshot))
        text = config.get("GlobalQualityIndex", "correlation_threshold", fallback="")
        value = float(text) if str(text).strip() else CORRELATION_THRESHOLD
    except Exception:
        return CORRELATION_THRESHOLD
    return value if 0.0 <= value <= 1.0 else CORRELATION_THRESHOLD


# --------------------------------------------------------------------------- #
# A recording's summaries
# --------------------------------------------------------------------------- #
def record_of(founds: Iterable[Found]) -> RunRecord:
    """The record of ONE recording from its files (those a worker has just
    written, :func:`meg_qc.outputs.found_for`)."""
    records: Dict[str, RunRecord] = {}
    for found in founds:
        add_to_records(records, found)
    if len(records) != 1:
        raise ValueError(f"the files given are of {len(records)} recordings, not of one")
    return next(iter(records.values()))


def recording_summary(record: RunRecord, tables: RecordingTables, values: Dict[str, TypeValues],
                      shared: Dict[str, object], provenance: Provenance) -> dict:
    """The Summary (JSON) of a recording: its scalars
    (:data:`meg_qc.summary_recording.SUMMARY_KEYS`), the measures GQI 1
    scores, then GQI 2's family measures (:func:`meg_qc.summary_gqi2.gqi2_block`)
    last; ``shared``: :func:`meg_qc.summary_values.shared_values` of it."""
    simple = simple_metrics(record)
    summary = summary_content(record, tables, values, shared, provenance, simple)
    summary["gqi_measures"] = gqi_block(simple, provenance.correlation_threshold)
    summary[GQI2_KEY] = gqi2_block(record.files.get("FamilyMeasures"))
    return summary


def recording_summaries(record: RunRecord, provenance: Provenance,
                        tables: Optional[RecordingTables] = None) -> Dict[str, object]:
    """A recording's summaries, by kind (a kind left out has nothing to
    summarize: no STD or PtP table for the epochs, no muscle scores)."""
    tables = read_recording_tables(record) if tables is None else tables
    shared = shared_values(record)
    values = {t: type_values(record, tables, t, shared) for t in recording_types(record, tables)}
    flags = {t: flag_tables(record, t) for t in values}
    out: Dict[str, object] = {}
    for kind, content in (("channel_summary", channel_summary(record, tables, values, flags)),
                          ("epoch_summary", epoch_summary(record, values, flags, tables.system)),
                          ("muscle_profile", muscle_profile(tables)),
                          ("psd_profile", psd_profile(values))):
        if content is not None:
            out[kind] = content
    out["recording_summary"] = recording_summary(record, tables, values, shared, provenance)
    return out


def write_recording_summaries(record: RunRecord, provenance: Provenance) -> List[Path]:
    """Write a recording's summaries beside its results (in the folder they
    are in, whichever layout or released form wrote them). A summary kind
    the recording has nothing for is removed when an earlier one is there."""
    anchor = record.files.get("SimpleMetrics") or next(iter(record.found.values()))
    with quiet():
        summaries = recording_summaries(record, provenance)
    written = [write_beside(anchor, kind, content) for kind, content in summaries.items()]
    for kind in ("channel_summary", "epoch_summary", "muscle_profile", "psd_profile"):
        old = record.files.get(fill(output_kind(kind).desc, {}))
        if kind not in summaries and old is not None:
            Path(old.path).unlink(missing_ok=True)
    return written


# --------------------------------------------------------------------------- #
# A dataset's summaries
# --------------------------------------------------------------------------- #
def dataset_matrices(records: List[RunRecord]) -> Dict[Tuple[str, str], pd.DataFrame]:
    """The task-level matrices: per task and matrix (STDs, PtPsManual), the
    median, mean and 95th percentile over the task's recordings of their
    channels x epochs matrices, channel by channel name
    (:func:`meg_qc.summary_dataset.matrix_variants`, the dataset report's
    heatmaps)."""
    matrices = TaskMatrices()
    for record in records:
        if not any(desc in record.found for desc in DATASET_MATRICES):
            continue
        tables = matrices_of(record)
        condition = condition_of(record.meta)
        matrices.tasks[condition] = task_of(record)
        for ch_type in recording_types(record, tables):
            for matrix_name, data, names, metric in (
                    ("STDs", tables.std_data, tables.std_names, "std"),
                    ("PtPsManual", tables.ptp_data, tables.ptp_names, "ptp")):
                if ch_type in data:
                    a = amplitude_values(data[ch_type], row_names(names, data, ch_type), metric, ch_type,
                                         tables.system)
                    matrices.add((condition, matrix_name, ch_type), a.names, a.matrix,
                                 amplitude_scale_unit(ch_type, tables.system)[1])
    return matrices.tables()


def dataset_summaries(inventory: Inventory, modality: str) -> Dict[Tuple[str, Tuple], object]:
    """A modality's dataset summaries, by (kind, values), with the index
    last; built from the recordings that have a Summary."""
    records = summarized_records(inventory, modality)
    summaries = [read(of_recording(inventory, record.recording, "recording_summary")) for record in records]
    channel_tables = {record_key(record.recording): channel_table(of_recording(inventory, record.recording,
                                                                                "channel_summary"))
                      for record in records}
    metrics = {record_key(record.recording): {t: v.get("metrics") or () for t, v in
                                              (summary.get("channel_types") or {}).items()}
               for record, summary in zip(records, summaries)}
    out: Dict[Tuple[str, Tuple], object] = {}
    out[("dataset_recordings", ())] = dataset_recordings(summaries)
    channels = dataset_channels(records, channel_tables, metrics)
    if channels is not None:
        out[("dataset_channels", ())] = channels
    muscle = dataset_muscle_profile(records, _muscle_profiles(inventory, records))
    if muscle is not None:
        out[("dataset_muscle_profile", ())] = muscle
    for (task, matrix_name), frame in dataset_matrices(records).items():
        out[("dataset_matrix", (("task", task), ("matrix", matrix_name)))] = frame
    out[("dataset_summary_index", ())] = _summary_index(inventory, records, summaries, modality, list(out))
    return out


def _muscle_profiles(inventory: Inventory, records: List[RunRecord]) -> Dict[str, Tuple[str, int, np.ndarray]]:
    """Each recording's MuscleProfile (:func:`read_muscle_profile`), by its
    record key; a recording without one is left out."""
    profiles = {}
    for record in records:
        profile = read_muscle_profile(of_recording(inventory, record.recording, "muscle_profile"))
        if profile is not None:
            profiles[record_key(record.recording)] = profile
    return profiles


def _summary_index(inventory: Inventory, records: List[RunRecord], summaries: List[dict], modality: str,
                   files: List[Tuple[str, Tuple]]) -> dict:
    """The DatasetSummaryIndex: this version and form, each recording with
    what computed it and the hashes of the files it was built from, and the
    dataset summaries written (``files``: their kinds and values)."""
    index_rows = [{"recording": record.recording.stem, "meegqc_version": summary.get("meegqc_version"),
                   "settings_sha256": summary.get("settings_sha256"),
                   "sources": dataset_sources(inventory, record.recording)}
                  for record, summary in zip(records, summaries)]
    return {
        "meegqc_version": meg_qc.__version__,
        "summary_format": SUMMARY_FORMAT,
        "modality": modality,
        "settings_sha256": sorted({r["settings_sha256"] for r in index_rows if r["settings_sha256"]}),
        "meegqc_versions": sorted({r["meegqc_version"] for r in index_rows if r["meegqc_version"]}),
        "recordings": index_rows,
        "files": [{"kind": kind, **dict(values)} for kind, values in files],
    }


def write_dataset_summaries(analysis: Analysis, inventory: Inventory, modality: str) -> List[Path]:
    """Build and write a modality's dataset summaries; dataset summaries of
    the modality an earlier build wrote and this one does not (a task no
    recording has any more) are removed."""
    with quiet():
        summaries = dataset_summaries(inventory, modality)
    written = []
    for (kind, values), content in summaries.items():
        written.append(write(analysis, kind, content, modality=modality, **dict(values)))
    kept = {Path(p) for p in written}
    for found in select(inventory, "dataset_matrix", modality=modality):
        if Path(found.path) not in kept and Path(found.path).parent == Path(written[0]).parent:
            Path(found.path).unlink(missing_ok=True)
    return written


# --------------------------------------------------------------------------- #
# An analysis folder
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Summarized:
    """What :func:`summarize` did in one analysis folder."""

    analysis: Analysis
    #: Recordings whose summaries were written (their names).
    recordings: Tuple[str, ...] = ()
    #: Recordings whose summaries could not be made: (name, why).
    failed: Tuple[Tuple[str, str], ...] = ()
    #: Modalities whose dataset summaries were built, with why.
    datasets: Tuple[Tuple[str, str], ...] = ()
    #: Every file written.
    files: Tuple[Path, ...] = ()
    #: Recordings summarized without a part their outputs lack, computed by
    #: an earlier MEEGqc (:func:`absent_parts`): (name, the parts).
    absent: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()


def _summarize_recording(record: RunRecord, provenance: Provenance) -> Tuple[List[Path], Optional[str]]:
    """One recording's summaries written (:func:`write_recording_summaries`),
    or why they could not be: what a worker of :func:`summarize` does."""
    try:
        return write_recording_summaries(record, provenance), None
    except Exception as exc:
        return [], f"{type(exc).__name__}: {exc}"


def _summarized_in_workers(work: List[Tuple[RunRecord, Provenance]], n_jobs: int,
                           log: Callable[[str], None]) -> List[Tuple[List[Path], Optional[str]]]:
    """:func:`_summarize_recording` of each item, in ``n_jobs`` worker
    processes when there is more than one item, in the items' order. Each
    recording writes only its own files, so the files are the same whatever
    the number of workers. When the workers fail (one that died takes the
    pool with it, CROSS_PLATFORM_RULES 3.1), the recordings are summarized
    here, one after the other."""
    if n_jobs != 1 and len(work) > 1:
        try:
            from joblib import Parallel, delayed
            return list(Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(_summarize_recording)(record, provenance) for record, provenance in work))
        except Exception as exc:
            log(f"___MEGqc___: Summarizing in {n_jobs} workers failed ({type(exc).__name__}: {exc}); "
                "summarizing one recording after the other.")
    return [_summarize_recording(record, provenance) for record, provenance in work]


def summarize(analysis: Analysis, *, rebuild: bool = False,
              known: Optional[Dict[str, Provenance]] = None,
              log: Callable[[str], None] = print, n_jobs: int = 1) -> Summarized:
    """Write what is missing or out of date of an analysis folder's
    summaries: each recording's (those without, of another form or computed
    again since; ``rebuild``: every recording's), from its metric files, in
    ``n_jobs`` workers, then each modality's dataset summaries when
    :func:`dataset_stale` says so (or ``rebuild``). No metric is computed.
    A recording's provenance is ``known[<recording name>]`` when the caller
    knows it (the run that has just computed it), else what the folder
    records (:func:`provenance_of`)."""
    known = known or {}
    inventory = scan(analysis)
    records = run_records(inventory)
    work, failed = _work(records, inventory, known, rebuild, log)
    done, files = [], []
    for (record, _provenance), (written, error) in zip(work, _summarized_in_workers(work, n_jobs, log)):
        if error is None:
            files += written
            done.append(record.recording.stem)
        else:
            failed.append((record.recording.stem, error))
            log(f"___MEGqc___: The summaries of {record.recording.stem} could not be made: {error}")
    if done:
        inventory = scan(analysis)
    datasets, dataset_files = _dataset_summaries_due(analysis, inventory, rebuild)
    return Summarized(analysis, tuple(done), tuple(failed), tuple(datasets), tuple(files + dataset_files),
                      absent_in(records, done))


def _work(records: Dict[str, RunRecord], inventory: Inventory, known: Dict[str, Provenance], rebuild: bool,
          log: Callable[[str], None]) -> Tuple[List[Tuple[RunRecord, Provenance]], List[Tuple[str, str]]]:
    """The recordings :func:`summarize` summarizes, each with its provenance,
    in the order of their keys, and those whose provenance could not be
    read, with why (said in the log)."""
    work, failed = [], []
    for key in sorted(records):
        record = records[key]
        if not rebuild and summaries_fresh(record):
            continue
        try:
            work.append((record, known.get(record.recording.stem) or provenance_of(inventory, record.recording)))
        except Exception as exc:
            failed.append((record.recording.stem, f"{type(exc).__name__}: {exc}"))
            log(f"___MEGqc___: The summaries of {record.recording.stem} could not be made: "
                f"{type(exc).__name__}: {exc}")
    return work, failed


def _dataset_summaries_due(analysis: Analysis, inventory: Inventory,
                           rebuild: bool) -> Tuple[List[Tuple[str, str]], List[Path]]:
    """Each modality's dataset summaries written when they are stale
    (:func:`meg_qc.summary_freshness.dataset_stale`) or ``rebuild`` asks for
    them: the modalities with why, and the files written."""
    datasets, files = [], []
    for modality in MODALITIES:
        has = any(f.recording.modality == modality for f in select(inventory, "recording_summary"))
        reason = "rebuild asked for" if (rebuild and has) else dataset_stale(inventory, modality)
        if reason is None:
            continue
        files += write_dataset_summaries(analysis, inventory, modality)
        datasets.append((modality, reason))
    return datasets, files
