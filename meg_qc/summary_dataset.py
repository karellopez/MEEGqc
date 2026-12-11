"""A dataset's summaries (one set per modality at the top of the results
folder), built from its recordings' summaries: ``desc-DatasetRecordings``
(:func:`dataset_recordings`), ``desc-DatasetChannels``
(:func:`dataset_channels`), ``desc-DatasetMuscleProfile``
(:func:`dataset_muscle_profile`) and the task matrices
``[task-<task>_]desc-Dataset{STDs,PtPsManual}`` (:func:`matrix_tables`, of
the matrices :func:`meg_qc.summaries.dataset_matrices` lines up), with the
running means, quantiles and matrices they are computed with, as the dataset
reports computed them.

Part of the summaries (:mod:`meg_qc.summaries`, which writes them).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from meg_qc.outputs import Found, Inventory, Recording, select
from meg_qc.outputs.columns import names as column_names
from meg_qc.summary_gqi2 import KEY as GQI2_KEY
from meg_qc.summary_gqi2 import gqi2_columns
from meg_qc.summary_recording import sha256_of
from meg_qc.summary_records import (
    CH_TYPES, RunRecord, SensorLayout, TopomapPayload, add_to_records, condition_of, record_key, run_meta,
    run_records, task_of,
)
from meg_qc.summary_tables import QUANTILES, nan_quantile, table
from meg_qc.systems import amplitude_scale_unit

#: The matrices a dataset averages: the recording tables they come from.
DATASET_MATRICES = ("STDs", "PtPsManual")


#: The per-channel values a dataset's channel table averages (the dataset
#: topographies), with the metric each comes from.
_CHANNEL_MEANS = ("std_median", "ptp_q95", "mains_ratio", "ecg_abs_r", "eog_abs_r", "aperiodic_exponent")


_METRIC_OF = {"std_median": "std", "ptp_q95": "ptp", "mains_ratio": "psd", "ecg_abs_r": "ecg",
              "aperiodic_exponent": "psd",
              "eog_abs_r": "eog"}


#: The files of a recording a dataset's summaries are built from, by kind.
_DATASET_SOURCES = ("recording_summary", "channel_summary", "epoch_summary", "muscle_profile",
                    "std_per_channel", "ptp_per_channel")


# --------------------------------------------------------------------------- #
# A dataset's recordings
# --------------------------------------------------------------------------- #
def of_recording(inventory: Inventory, recording: Recording, kind: str) -> Optional[Found]:
    found = select(inventory, kind, recording=recording)
    return found[0] if found else None


def summarized_records(inventory: Inventory, modality: str) -> List[RunRecord]:
    """The modality's recordings that have a Summary, in the reports' order
    (by :func:`record_key`)."""
    records = run_records(inventory)
    with_summary = {}
    for found in select(inventory, "recording_summary"):
        rec = found.recording
        if rec.modality != modality:
            continue
        key = record_key(rec)
        record = records.get(key)
        if record is None:
            record = RunRecord(meta=run_meta(rec), recording=rec)
            add_to_records({key: record}, found)
        with_summary[key] = record
    return [with_summary[key] for key in sorted(with_summary)]


def dataset_sources(inventory: Inventory, recording: Recording) -> Dict[str, Optional[str]]:
    return {kind: sha256_of(of_recording(inventory, recording, kind)) for kind in _DATASET_SOURCES}


def dataset_recordings(summaries: List[dict]) -> pd.DataFrame:
    """The DatasetRecordings table: one row per recording and channel type,
    from the recordings' Summary files (in the reports' order); GQI 2's
    family measures in its ``gqi2_*`` columns (:func:`meg_qc.summary_gqi2.gqi2_columns`)."""
    rows = []
    for summary in summaries:
        base = _recording_columns(summary)
        for ch_type in CH_TYPES:
            values = (summary.get("channel_types") or {}).get(ch_type)
            if values is None:
                continue
            rows.append({**base, "channel_type": ch_type, **values,
                         "metrics": ",".join(values.get("metrics") or []),
                         **gqi2_columns(summary.get(GQI2_KEY), ch_type)})
    return table(rows, column_names("dataset_recordings"))


#: The columns of DatasetRecordings that hold an entity's label, with the entity.
_ENTITY_COLUMNS = (("subject", "sub"), ("session", "ses"), ("task", "task"), ("run", "run"), ("acquisition", "acq"),
                   ("recording", "recording"), ("processing", "proc"))
#: The columns of DatasetRecordings a Summary holds under the same name.
_SUMMARY_COLUMNS = ("condition_label", "system", "duration_s", "meegqc_version", "settings_sha256")


def _recording_columns(summary: dict) -> Dict[str, object]:
    """A recording's own columns of DatasetRecordings, on each of its rows,
    from its Summary: its entities, what computed it, its own values, the
    measures the GQI scores (``gqi_*``) and its references' events."""
    return {
        "run_key": summary.get("recording"),
        **_entity_columns(summary.get("entities", {})),
        **{name: summary.get(name) for name in _SUMMARY_COLUMNS},
        **(summary.get("recording_values") or {}),
        **{f"gqi_{k}": v for k, v in (summary.get("gqi_measures") or {}).items()},
        **_event_columns(summary),
    }


def _entity_columns(entities: Dict[str, str]) -> Dict[str, str]:
    """A recording's entity labels (``n/a`` for one its name lacks) and its
    condition: its acquisition, else its processing, else its recording label."""
    condition = entities.get("acq") or entities.get("proc") or entities.get("recording") or "n/a"
    return {**{column: entities.get(key) or "n/a" for column, key in _ENTITY_COLUMNS}, "condition": condition}


def _event_columns(summary: dict) -> Dict[str, object]:
    """The events a recording's ECG and EOG references and its muscle
    z-scores found, from its Summary."""
    out: Dict[str, object] = {}
    for metric in ("ecg", "eog"):
        block = summary.get(metric) or {}
        out[f"{metric}_n_events"] = block.get("n_events")
        out[f"{metric}_events_rate_per_min"] = block.get("events_rate_per_min")
    out["muscle_n_events"] = (summary.get("muscle") or {}).get("n_events")
    return out

# --------------------------------------------------------------------------- #
# Per channel: the dataset topographies
# --------------------------------------------------------------------------- #
def channel_rows(index: List[str], names: Sequence[str]) -> np.ndarray:
    """The position in ``index`` of each channel in ``names``.

    ``index`` is the channel order a condition's per-channel arrays share; a
    name it does not hold yet is appended to it (so it only grows at its end,
    and an array aligned to it earlier stays right once padded at the end).
    """
    positions = {name: i for i, name in enumerate(index)}
    rows = np.empty(len(names), dtype=int)
    for i, name in enumerate(names):
        name = str(name)
        if name not in positions:
            positions[name] = len(index)
            index.append(name)
        rows[i] = positions[name]
    return rows


def rows_at(matrix: np.ndarray, rows: np.ndarray, n_rows: int, fill: float = np.nan) -> np.ndarray:
    """``matrix`` (one row per channel, in its own recording's order) with
    row i at row ``rows[i]`` of an ``n_rows``-row matrix; the rows of
    channels this recording does not have hold ``fill``."""
    arr = np.atleast_2d(np.asarray(matrix, dtype=float))
    n = min(arr.shape[0], len(rows))
    out = np.full((n_rows, arr.shape[1]), fill, dtype=float)
    out[np.asarray(rows[:n], dtype=int)] = arr[:n]
    return out


def merged_topomap(
    a: Optional[TopomapPayload],
    a_counts: Optional[np.ndarray],
    b: TopomapPayload,
    b_counts: np.ndarray,
) -> Tuple[TopomapPayload, np.ndarray]:
    """Two running means of per-channel values, combined channel by channel
    NAME: each mean weighted by how many recordings it holds (``*_counts``).

    A channel in only one of them keeps that one's mean and count; a channel
    new to ``a`` is appended with ``b``'s position. Positions of channels in
    both are ``a``'s. The result's ``recordings`` is its counts.
    """
    b_names = [str(n) for n in b.layout.names]
    b_vals = np.asarray(b.values, dtype=float).reshape(-1)
    b_cnt = np.asarray(b_counts, dtype=float).reshape(-1)
    if a is None:
        z = np.asarray(b.layout.z, dtype=float).copy() if b.layout.z is not None else None
        merged = TopomapPayload(
            layout=SensorLayout(
                x=np.asarray(b.layout.x, dtype=float).copy(),
                y=np.asarray(b.layout.y, dtype=float).copy(),
                names=b_names,
                z=z,
            ),
            values=b_vals.copy(),
            recordings=b_cnt.copy(),
        )
        return merged, b_cnt.copy()

    names = [str(n) for n in a.layout.names]
    n_old = len(names)
    rows = channel_rows(names, b_names)
    n = len(names)
    new = rows >= n_old

    def _grown(values, fill: float) -> np.ndarray:
        out = np.full(n, fill, dtype=float)
        vals = np.asarray(values, dtype=float).reshape(-1)[:n_old]
        out[: vals.size] = vals
        return out

    x = _grown(a.layout.x, np.nan)
    y = _grown(a.layout.y, np.nan)
    x[rows[new]] = np.asarray(b.layout.x, dtype=float).reshape(-1)[new]
    y[rows[new]] = np.asarray(b.layout.y, dtype=float).reshape(-1)[new]
    z = None
    if a.layout.z is not None or b.layout.z is not None:
        z = _grown(a.layout.z if a.layout.z is not None else [], np.nan)
        if b.layout.z is not None:
            z[rows[new]] = np.asarray(b.layout.z, dtype=float).reshape(-1)[new]

    a_vals = _grown(a.values, np.nan)
    a_cnt = _grown(a_counts if a_counts is not None else np.isfinite(a.values), 0.0)
    num = np.where(np.isfinite(a_vals), a_vals, 0.0) * a_cnt
    den = a_cnt.copy()
    np.add.at(num, rows, np.where(np.isfinite(b_vals), b_vals, 0.0) * b_cnt)
    np.add.at(den, rows, b_cnt)
    out = np.full(n, np.nan, dtype=float)
    np.divide(num, np.maximum(den, np.finfo(float).eps), out=out, where=den > 0)
    merged = TopomapPayload(
        layout=SensorLayout(x=x, y=y, names=names, z=z),
        values=out,
        recordings=den.copy(),
    )
    return merged, den


def add_to_topomap_mean(
    payloads_by_condition: Dict[str, TopomapPayload],
    counts_by_condition: Dict[str, np.ndarray],
    condition: str,
    layout: Optional[SensorLayout],
    values: np.ndarray,
) -> None:
    """Add one recording's per-channel values (``values[i]`` belongs to
    ``layout.names[i]``) to the condition's running mean, channel by channel
    NAME.

    Recordings list their channels in their own order and need not have the
    same channels: each channel's mean is over the recordings with a finite
    value for it (the count is kept per channel, also on the payload as
    ``recordings``), and a channel first seen in a later recording is added
    at its position. Until 1.14 values were added by position and the first
    recording's names kept, so a dataset topography could show a value at
    another channel.
    """
    if layout is None:
        return
    vals = np.asarray(values, dtype=float).reshape(-1)
    n = min(vals.size, layout.x.size, layout.y.size, len(layout.names))
    if n < 3:
        return
    vals = vals[:n]
    finite = np.isfinite(vals)
    one = TopomapPayload(
        layout=SensorLayout(
            x=np.asarray(layout.x[:n], dtype=float),
            y=np.asarray(layout.y[:n], dtype=float),
            names=[str(name) for name in layout.names[:n]],
            z=(np.asarray(layout.z[:n], dtype=float) if layout.z is not None else None),
        ),
        values=np.where(finite, vals, np.nan),
    )
    merged, counts = merged_topomap(
        payloads_by_condition.get(condition),
        counts_by_condition.get(condition),
        one,
        finite.astype(float),
    )
    payloads_by_condition[condition] = merged
    counts_by_condition[condition] = counts


def _note_units(units_of: Dict[Tuple[str, str, str], str], part: pd.DataFrame, condition: str,
                ch_type: str) -> None:
    """Each channel's units, as the first recording that has it gives them."""
    units = part["units"].astype(str) if "units" in part.columns else []
    for name, unit in zip(part["name"].astype(str), units):
        units_of.setdefault((condition, ch_type, name), unit)


def _means_of(part: pd.DataFrame, has) -> List[str]:
    """The values of :data:`_CHANNEL_MEANS` a recording's channel table
    adds to the dataset's means: those of a metric it has values of, and a
    column it holds (summaries of an earlier form lack the newer ones)."""
    return [value for value in _CHANNEL_MEANS if _METRIC_OF[value] in has and value in part.columns]


def dataset_channels(records: List[RunRecord], tables: Dict[str, pd.DataFrame],
                     metrics: Dict[str, Dict[str, Sequence[str]]]) -> Optional[pd.DataFrame]:
    """The DatasetChannels table: per task, channel type and channel, the
    mean over recordings the dataset topographies show (computed as the
    report computed them: :func:`add_to_topomap_mean`, in the reports'
    order), how many recordings have a value, and quantiles over them.

    ``metrics``: by record key and channel type, the metrics with values of
    it (the Summary's): a recording adds to a value's mean when it has that
    metric's values for the channel type, as the reports had it. A
    recording's metric tables list the same channels of a type in the same
    order (the calculation makes them from one channel list), so the rows of
    its ChannelSummary are each table's channels; the rows here are in the
    order the topographies list them: each channel where it first appears
    over the recordings, in the reports' order."""
    means = _ChannelMeans()
    for record in records:
        key = record_key(record.recording)
        frame = tables.get(key)
        if frame is None or frame.empty:
            continue
        condition = condition_of(record.meta)
        means.tasks[condition] = task_of(record)
        for ch_type in CH_TYPES:
            part = frame[frame["type"] == ch_type]
            if not part.empty:
                means.add(part, condition, ch_type, set(metrics.get(key, {}).get(ch_type, ())))
    rows = []
    for condition in sorted(means.tasks):
        for ch_type in CH_TYPES:
            rows += means.rows(condition, ch_type)
    if not rows:
        return None
    return table(rows, column_names("dataset_channels"))


@dataclass
class _ChannelMeans:
    """The dataset topographies as :func:`dataset_channels` builds them: per
    (task, channel type, value) the running mean over recordings
    (``payloads`` and ``counts``, :func:`add_to_topomap_mean`), per channel
    every recording's number (``pooled``), each channel's units and each
    task's label."""

    payloads: Dict[Tuple[str, str, str], Dict[str, TopomapPayload]] = field(
        default_factory=lambda: defaultdict(dict))
    counts: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = field(default_factory=lambda: defaultdict(dict))
    pooled: Dict[Tuple[str, str, str, str], List[float]] = field(default_factory=lambda: defaultdict(list))
    units_of: Dict[Tuple[str, str, str], str] = field(default_factory=dict)
    tasks: Dict[str, str] = field(default_factory=dict)

    def add(self, part: pd.DataFrame, condition: str, ch_type: str, has: set) -> None:
        """One recording's channels of one type (``part`` of its ChannelSummary;
        ``has``: the metrics it has values of)."""
        _note_units(self.units_of, part, condition, ch_type)
        layout = SensorLayout(x=part["x"].to_numpy(dtype=float), y=part["y"].to_numpy(dtype=float),
                              names=part["name"].astype(str).tolist(), z=part["z"].to_numpy(dtype=float))
        for value in _means_of(part, has):
            column = part[value].to_numpy(dtype=float)
            add_to_topomap_mean(self.payloads[(condition, ch_type, value)], self.counts[(condition, ch_type, value)],
                                condition, layout, column)
            for name, number in zip(layout.names, column):
                if np.isfinite(number):
                    self.pooled[(condition, ch_type, value, name)].append(float(number))

    def _payload(self, condition: str, ch_type: str, value: str) -> Optional[TopomapPayload]:
        return self.payloads.get((condition, ch_type, value), {}).get(condition)

    def places(self, condition: str, ch_type: str) -> Dict[str, Tuple[float, float, float]]:
        """Each channel of a task and type, where it first appears over the
        values' topographies, in that order."""
        where: Dict[str, Tuple[float, float, float]] = {}
        for value in _CHANNEL_MEANS:
            payload = self._payload(condition, ch_type, value)
            if payload is None:
                continue
            z = payload.layout.z
            for i, name in enumerate(payload.layout.names):
                if name not in where:
                    where[name] = (payload.layout.x[i], payload.layout.y[i],
                                   z[i] if z is not None else np.nan)
        return where

    def rows(self, condition: str, ch_type: str) -> List[Dict[str, object]]:
        """The DatasetChannels rows of a task and channel type."""
        where = self.places(condition, ch_type)
        _, units = amplitude_scale_unit(ch_type)
        rows = []
        for name, (x, y, z) in where.items():
            # The units of the recordings that have the channel (their
            # system's: fT for axial gradiometers), else the type's.
            row = {"task": self.tasks[condition] or None, "type": ch_type, "name": name, "x": x, "y": y,
                   "z": z, "units": self.units_of.get((condition, ch_type, name), units)}
            for value in _CHANNEL_MEANS:
                row.update(self._cells(condition, ch_type, value, name))
            rows.append(row)
        return rows

    def _cells(self, condition: str, ch_type: str, value: str, name: str) -> Dict[str, object]:
        """A channel's mean of ``value``, the recordings it is over and the
        quantiles over them; nothing when no recording has the value for it."""
        payload = self._payload(condition, ch_type, value)
        if payload is None or name not in payload.layout.names:
            return {}
        i = payload.layout.names.index(name)
        numbers_ = self.pooled.get((condition, ch_type, value, name), [])
        cells: Dict[str, object] = {f"{value}_mean": payload.values[i],
                                    f"{value}_recordings": int(payload.recordings[i])}
        for label, q in QUANTILES:
            cells[f"{value}_{label}"] = float(np.quantile(numbers_, q)) if numbers_ else None
        return cells


# --------------------------------------------------------------------------- #
# Per second: the muscle profiles
# --------------------------------------------------------------------------- #
def muscle_quantiles(profiles: List[np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
    """Quantiles over recordings of their muscle profiles, position by
    position (the profiles start at the same position)."""
    if not profiles:
        return None

    max_len = max(len(p) for p in profiles)
    if max_len == 0:
        return None

    arr = np.full((len(profiles), max_len), np.nan, dtype=float)
    for i, profile in enumerate(profiles):
        vals = np.asarray(profile, dtype=float).reshape(-1)
        if vals.size == 0:
            continue
        arr[i, : len(vals)] = vals

    return {
        "x": np.arange(max_len, dtype=int),
        "q05": nan_quantile(arr, 0.05, axis=0),
        "q25": nan_quantile(arr, 0.25, axis=0),
        "q50": nan_quantile(arr, 0.50, axis=0),
        "q75": nan_quantile(arr, 0.75, axis=0),
        "q95": nan_quantile(arr, 0.95, axis=0),
    }


def muscle_profile_quantiles(members: Sequence[Tuple[int, np.ndarray]]) -> Optional[Dict[str, np.ndarray]]:
    """Quantiles over recordings of their per-second muscle profiles
    (``(first second, highest z-score of each second)`` of each, in the
    reports' order), lined up by second (:func:`muscle_quantiles`): ``x``
    the seconds, ``q05`` to ``q95``, and ``recordings``, how many have a
    number in each second. A second no recording has a number in is NaN."""
    if not members:
        return None
    start = min(first for first, _ in members)
    aligned = [np.concatenate([np.full(first - start, np.nan), maxima]) for first, maxima in members]
    quantiles = muscle_quantiles(aligned)
    if quantiles is None:
        return None
    stack = np.full((len(aligned), len(quantiles["x"])), np.nan)
    for i, profile in enumerate(aligned):
        stack[i, :len(profile)] = profile
    quantiles["x"] = start + quantiles["x"]
    quantiles["recordings"] = np.isfinite(stack).sum(axis=0)
    return quantiles


def dataset_muscle_profile(records: List[RunRecord],
                           profiles: Dict[str, Tuple[str, int, np.ndarray]]) -> Optional[pd.DataFrame]:
    """The DatasetMuscleProfile table: quantiles over recordings of the
    highest muscle z-score in each second (:func:`muscle_quantiles`), for
    each task and for every recording, by the channel type scored."""
    groups: Dict[Tuple[str, str, str], List[Tuple[int, np.ndarray]]] = defaultdict(list)
    for record in records:
        profile = profiles.get(record_key(record.recording))
        if profile is None:
            continue
        ch_type, first, maxima = profile
        groups[("task", task_of(record), ch_type)].append((first, maxima))
        groups[("dataset", "", ch_type)].append((first, maxima))
    rows = []
    order = sorted(groups, key=lambda g: (g[0] != "task", g[1], CH_TYPES.index(g[2]) if g[2] in CH_TYPES else 9))
    for scope, task, ch_type in order:
        quantiles = muscle_profile_quantiles(groups[(scope, task, ch_type)])
        if quantiles is None:
            continue
        for i, second in enumerate(quantiles["x"]):
            row = {"scope": scope, "task": task or None, "type": ch_type, "second": int(second),
                   "recordings": int(quantiles["recordings"][i])}
            for label, _q in QUANTILES:
                row[label] = quantiles[label][i]
            rows.append(row)
    if not rows:
        return None
    return table(rows, column_names("dataset_muscle_profile"))


# --------------------------------------------------------------------------- #
# Per task: the channels x epochs matrices
# --------------------------------------------------------------------------- #
def pad_matrix(matrix: np.ndarray, n_rows: int, n_cols: int) -> np.ndarray:
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        return np.full((n_rows, n_cols), np.nan, dtype=float)
    out = np.full((n_rows, n_cols), np.nan, dtype=float)
    r = min(n_rows, arr.shape[0])
    c = min(n_cols, arr.shape[1])
    out[:r, :c] = arr[:r, :c]
    return out


def matrix_variants(
    run_matrices_by_condition: Dict[str, List[np.ndarray]],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Aggregate one condition-level matrix per summary variant.

    Output structure is:
    ``{condition: {"Median": matrix, "Mean": matrix, "Upper tail": matrix}}``.
    All variants for a condition share the same shape, so epoch axis stays
    stable while users switch between variants.
    """
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for cond, matrices in run_matrices_by_condition.items():
        mats = [np.asarray(m, dtype=float) for m in matrices if np.asarray(m).ndim == 2 and np.asarray(m).size > 0]
        if not mats:
            continue
        n_rows = max(m.shape[0] for m in mats)
        n_cols = max(m.shape[1] for m in mats)
        stack = np.full((len(mats), n_rows, n_cols), np.nan, dtype=float)
        for idx, mat in enumerate(mats):
            stack[idx, :, :] = pad_matrix(mat, n_rows, n_cols)
        out[cond] = {
            "Median": np.nanmedian(stack, axis=0),
            "Mean": np.nanmean(stack, axis=0),
            "Upper tail": nan_quantile(stack, 0.95, axis=0),
        }
    return out


@dataclass
class TaskMatrices:
    """The task matrices as :func:`meg_qc.summaries.dataset_matrices` builds
    them: per (task, matrix, channel type) each recording's channels x epochs
    matrix with its rows at the channels' places in ``index`` (channel by
    channel NAME, :func:`channel_rows`), each channel's units and each task's
    label."""

    aligned: Dict[Tuple[str, str, str], List[np.ndarray]] = field(default_factory=lambda: defaultdict(list))
    index: Dict[Tuple[str, str, str], List[str]] = field(default_factory=dict)
    units_of: Dict[Tuple[str, str, str], str] = field(default_factory=dict)
    tasks: Dict[str, str] = field(default_factory=dict)

    def add(self, key: Tuple[str, str, str], names: Sequence[str], matrix: np.ndarray, units: str) -> None:
        """One recording's matrix of ``key`` (task, matrix, channel type), the
        channel of each row in ``names``, in ``units`` (a channel keeps the
        units of the first recording that has it)."""
        condition, matrix_name, _ch_type = key
        self.units_of.update(dict.fromkeys(((condition, matrix_name, name) for name in names
                                            if (condition, matrix_name, name) not in self.units_of), units))
        channels = self.index.setdefault(key, [])
        rows = channel_rows(channels, names)
        self.aligned[key].append(rows_at(matrix, rows, len(channels)))

    def tables(self) -> Dict[Tuple[str, str], pd.DataFrame]:
        """The task matrices, by (task, matrix): per task and matrix (STDs,
        PtPsManual), the median, mean and 95th percentile over the task's
        recordings (:func:`matrix_variants`, the dataset report's heatmaps)."""
        out: Dict[Tuple[str, str], pd.DataFrame] = {}
        for condition in sorted(self.tasks):
            for matrix_name in DATASET_MATRICES:
                frame = self._table(condition, matrix_name)
                if frame is not None:
                    out[(self.tasks[condition], matrix_name)] = frame
        return out

    def _table(self, condition: str, matrix_name: str) -> Optional[pd.DataFrame]:
        rows = []
        n_cols = 0
        for ch_type in CH_TYPES:
            key = (condition, matrix_name, ch_type)
            if key not in self.aligned:
                continue
            variants = matrix_variants({condition: self.aligned[key]}).get(condition)
            if variants is None:
                continue
            for statistic, variant in (("median", "Median"), ("mean", "Mean"), ("q95", "Upper tail")):
                matrix = variants[variant]
                n_cols = max(n_cols, matrix.shape[1])
                for name, values in zip(self.index[key], matrix):
                    # The units of the recordings the channel is of (fT
                    # for an axial gradiometer, fT/cm for a planar one).
                    units = self.units_of[(condition, matrix_name, name)]
                    rows.append({"type": ch_type, "name": name, "statistic": statistic, "units": units,
                                 **{f"epoch_{e}": v for e, v in enumerate(values)}})
        if not rows:
            return None
        columns = ["type", "name", "statistic", "units"] + [f"epoch_{e}" for e in range(n_cols)]
        return table(rows, columns)
