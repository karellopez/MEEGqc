"""The dataset reports' computation as it was before they read the
summaries (MEEGqc ``f6a6af1f``, roadmap 2.3a): the reference the stored
summaries and the reports' data are checked against (roadmap 2.3b).

Until 2.3b the dataset QA and multi-dataset reports read every recording's
metric tables and computed their figures' data here, recording by recording
(``_update_accumulator_for_loaded_run``), then stacked MAG and GRAD for the
Combined tab (``_combine_accumulators``). The reports now read what the
calculation stores (:mod:`meg_qc.summaries`); this copy, verbatim but for
this docstring, the imports and :func:`accumulators_from_tables`, is kept
only as the tests' oracle: what the reports' data must equal, number for
number. Not imported by MEEGqc.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.plotting.reference_sources import parse_plugin_references, remember_label, source_key
from meg_qc.summaries import type_values
from meg_qc.summary_dataset import add_to_topomap_mean, channel_rows, matrix_variants, rows_at
from meg_qc.summary_records import (
    CH_TYPES, RecordingTables, RunRecord, SensorLayout, TopomapPayload, condition_of, read_recording_tables,
)
from meg_qc.summary_tables import finite_values
from meg_qc.summary_values import RunMetricRow, shared_values


@dataclass
class ChTypeAccumulator:
    subjects: set = field(default_factory=set)
    run_count: int = 0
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
    muscle_profiles: List[np.ndarray] = field(default_factory=list)
    muscle_profiles_by_condition: Dict[str, List[np.ndarray]] = field(default_factory=lambda: defaultdict(list))

    std_subject_profiles: Dict[str, List[Dict[str, np.ndarray]]] = field(default_factory=lambda: defaultdict(list))
    ptp_subject_profiles: Dict[str, List[Dict[str, np.ndarray]]] = field(default_factory=lambda: defaultdict(list))
    run_rows: List[RunMetricRow] = field(default_factory=list)

    std_heatmap_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    std_heatmap_score_by_condition: Dict[str, float] = field(default_factory=dict)
    std_heatmap_score_history: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    std_heatmap_upper_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    std_heatmap_upper_score_by_condition: Dict[str, float] = field(default_factory=dict)
    std_heatmap_sum_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    std_heatmap_count_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    std_heatmap_runs_by_condition: Dict[str, List[np.ndarray]] = field(default_factory=lambda: defaultdict(list))
    std_epoch_counts_by_condition: Dict[str, List[int]] = field(default_factory=lambda: defaultdict(list))

    ptp_heatmap_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    ptp_heatmap_score_by_condition: Dict[str, float] = field(default_factory=dict)
    ptp_heatmap_score_history: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    ptp_heatmap_upper_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    ptp_heatmap_upper_score_by_condition: Dict[str, float] = field(default_factory=dict)
    ptp_heatmap_sum_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    ptp_heatmap_count_by_condition: Dict[str, np.ndarray] = field(default_factory=dict)
    ptp_heatmap_runs_by_condition: Dict[str, List[np.ndarray]] = field(default_factory=lambda: defaultdict(list))
    ptp_epoch_counts_by_condition: Dict[str, List[int]] = field(default_factory=lambda: defaultdict(list))

    # The channel of every row of the STD / PtP matrices above, per condition:
    # every recording's rows are put in this order BY CHANNEL NAME before they
    # are combined (a recording lists its channels in its own order, and need
    # not have the same ones). A channel first seen in a later recording is
    # appended, so a matrix stored earlier stays right once padded at its end.
    std_channels_by_condition: Dict[str, List[str]] = field(default_factory=dict)
    ptp_channels_by_condition: Dict[str, List[str]] = field(default_factory=dict)
    # The recording (run key) of each matrix in *_heatmap_runs_by_condition,
    # so MAG and GRAD matrices of the same recording are stacked together.
    std_heatmap_run_keys_by_condition: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    ptp_heatmap_run_keys_by_condition: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))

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

    #: The recordings' files read (:class:`meg_qc.outputs.Found`), listed by
    #: the Settings tab.
    sources: set = field(default_factory=set)


def _pad_rows(matrix: np.ndarray, n_rows: int, fill: float = np.nan) -> np.ndarray:
    """``matrix`` with ``fill`` rows added at its end up to ``n_rows`` rows."""
    arr = np.atleast_2d(np.asarray(matrix, dtype=float))
    if arr.size == 0 or arr.shape[0] >= n_rows:
        return arr
    return np.vstack([arr, np.full((n_rows - arr.shape[0], arr.shape[1]), fill, dtype=float)])


def _update_representative_matrix(
    matrix_by_condition: Dict[str, np.ndarray],
    score_by_condition: Dict[str, float],
    score_history: Dict[str, List[float]],
    condition_label: str,
    matrix: np.ndarray,
    run_score: float,
) -> None:
    if matrix.size == 0 or not np.isfinite(run_score):
        return

    history = score_history[condition_label]
    history.append(float(run_score))
    finite_history = finite_values(history)
    if finite_history.size == 0:
        return
    target = float(np.nanmedian(finite_history))

    if condition_label not in matrix_by_condition:
        matrix_by_condition[condition_label] = np.asarray(matrix, dtype=float)
        score_by_condition[condition_label] = float(run_score)
        return

    prev_score = score_by_condition.get(condition_label, np.nan)
    if (not np.isfinite(prev_score)) or abs(run_score - target) <= abs(prev_score - target):
        matrix_by_condition[condition_label] = np.asarray(matrix, dtype=float)
        score_by_condition[condition_label] = float(run_score)


def _update_upper_tail_matrix(
    matrix_by_condition: Dict[str, np.ndarray],
    score_by_condition: Dict[str, float],
    condition_label: str,
    matrix: np.ndarray,
    run_score: float,
) -> None:
    """Keep the matrix with the largest run-level upper-tail score per condition."""
    if matrix.size == 0 or not np.isfinite(run_score):
        return
    prev = score_by_condition.get(condition_label, float("-inf"))
    if condition_label not in matrix_by_condition or (not np.isfinite(prev)) or run_score >= prev:
        matrix_by_condition[condition_label] = np.asarray(matrix, dtype=float)
        score_by_condition[condition_label] = float(run_score)


def _accumulate_matrix_mean(
    sum_by_condition: Dict[str, np.ndarray],
    count_by_condition: Dict[str, np.ndarray],
    condition_label: str,
    matrix: np.ndarray,
) -> None:
    """Accumulate sum/count matrices with zero padding for ragged epoch sizes.

    Different recordings can have different numbers of channels/epochs. We pad
    to the current max shape and maintain sum/count separately so downstream
    means are unbiased and missing cells remain undefined.
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        return
    vals = np.nan_to_num(arr, nan=0.0)
    cnt = np.isfinite(arr).astype(float)

    if condition_label not in sum_by_condition:
        sum_by_condition[condition_label] = vals
        count_by_condition[condition_label] = cnt
        return

    prev_sum = sum_by_condition[condition_label]
    prev_cnt = count_by_condition[condition_label]
    n_rows = max(prev_sum.shape[0], vals.shape[0])
    n_cols = max(prev_sum.shape[1], vals.shape[1])

    def _pad(a: np.ndarray) -> np.ndarray:
        if a.shape == (n_rows, n_cols):
            return a
        return np.pad(a, ((0, n_rows - a.shape[0]), (0, n_cols - a.shape[1])), mode="constant", constant_values=0.0)

    sum_by_condition[condition_label] = _pad(prev_sum) + _pad(vals)
    count_by_condition[condition_label] = _pad(prev_cnt) + _pad(cnt)


def _mean_matrix_from_sum_count(sum_matrix: np.ndarray, count_matrix: np.ndarray) -> np.ndarray:
    s = np.asarray(sum_matrix, dtype=float)
    c = np.asarray(count_matrix, dtype=float)
    if s.shape != c.shape or s.size == 0:
        return np.array([], dtype=float)
    out = np.full(s.shape, np.nan, dtype=float)
    np.divide(s, np.maximum(c, np.finfo(float).eps), out=out, where=c > 0)
    return out


def _mean_matrices_by_condition(
    sum_by_condition: Dict[str, np.ndarray],
    count_by_condition: Dict[str, np.ndarray],
    include_all_tasks: bool = True,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for cond, sum_mat in sum_by_condition.items():
        cnt = count_by_condition.get(cond)
        if cnt is None:
            continue
        mean_mat = _mean_matrix_from_sum_count(sum_mat, cnt)
        if mean_mat.size:
            out[cond] = mean_mat

    if include_all_tasks and out:
        sum_total = None
        cnt_total = None
        for cond in out.keys():
            s = np.asarray(sum_by_condition[cond], dtype=float)
            c = np.asarray(count_by_condition[cond], dtype=float)
            if sum_total is None:
                sum_total = s
                cnt_total = c
                continue

            n_rows = max(sum_total.shape[0], s.shape[0])
            n_cols = max(sum_total.shape[1], s.shape[1])

            def _pad(a: np.ndarray) -> np.ndarray:
                if a.shape == (n_rows, n_cols):
                    return a
                return np.pad(a, ((0, n_rows - a.shape[0]), (0, n_cols - a.shape[1])), mode="constant", constant_values=0.0)

            sum_total = _pad(sum_total) + _pad(s)
            cnt_total = _pad(cnt_total) + _pad(c)

        if sum_total is not None and cnt_total is not None:
            all_mean = _mean_matrix_from_sum_count(sum_total, cnt_total)
            if all_mean.size:
                out = {"all tasks": all_mean, **out}
    return out


def _heatmap_variants_by_condition_from_acc(
    run_matrices_by_condition: Dict[str, List[np.ndarray]],
    representative_by_condition: Dict[str, np.ndarray],
    sum_by_condition: Dict[str, np.ndarray],
    count_by_condition: Dict[str, np.ndarray],
    upper_by_condition: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Return per-condition matrix variants without creating an all-tasks matrix."""
    variants = matrix_variants(run_matrices_by_condition)
    if variants:
        return variants

    mean_mats = _mean_matrices_by_condition(sum_by_condition, count_by_condition, include_all_tasks=False)
    conditions = sorted(
        set(representative_by_condition.keys())
        | set(mean_mats.keys())
        | set(upper_by_condition.keys())
    )
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for cond in conditions:
        by_variant: Dict[str, np.ndarray] = {}
        if cond in representative_by_condition:
            by_variant["Median"] = np.asarray(representative_by_condition[cond], dtype=float)
        if cond in mean_mats:
            by_variant["Mean"] = np.asarray(mean_mats[cond], dtype=float)
        if cond in upper_by_condition:
            by_variant["Upper tail"] = np.asarray(upper_by_condition[cond], dtype=float)
        if by_variant:
            out[cond] = by_variant
    return out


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


def _combine_accumulators(acc_by_type: Dict[str, ChTypeAccumulator]) -> ChTypeAccumulator:
    """Merge MAG and GRAD accumulators into a cumulative all-channel view.

    This is intentionally cumulative (channel concatenation), not unit
    harmonization. Matrix-like payloads are row-stacked with epoch padding so
    combined tabs can preserve all available channels from each type.

    Only MEG channel types (mag, grad) are merged here. EEG is excluded
    because it has different physical units and should not be mixed into the
    MEG combined view.
    """
    MEG_ONLY_TYPES = ("mag", "grad")
    combined = ChTypeAccumulator()
    std_runs_by_cond_by_type: Dict[str, Dict[str, List[np.ndarray]]] = {
        ch: defaultdict(list) for ch in MEG_ONLY_TYPES
    }
    ptp_runs_by_cond_by_type: Dict[str, Dict[str, List[np.ndarray]]] = {
        ch: defaultdict(list) for ch in MEG_ONLY_TYPES
    }
    # Each type's matrices are first padded to that type's full channel list
    # (a recording may lack channels a later one has), so the GRAD rows start
    # at the same row in every matrix and the combined channel list
    # (mag_<name>..., then grad_<name>...) names every row.
    for prefix in ("std", "ptp"):
        lists = getattr(combined, f"{prefix}_channels_by_condition")
        for ch_type in MEG_ONLY_TYPES:
            if ch_type not in acc_by_type:
                continue
            for cond, names in getattr(acc_by_type[ch_type], f"{prefix}_channels_by_condition").items():
                lists.setdefault(cond, []).extend(f"{ch_type}_{name}" for name in names)

    def _n_rows(acc: ChTypeAccumulator, prefix: str, cond: str) -> int:
        return len(getattr(acc, f"{prefix}_channels_by_condition").get(cond, []))

    for ch_type in MEG_ONLY_TYPES:
        if ch_type not in acc_by_type:
            continue
        acc = acc_by_type[ch_type]
        combined.subjects.update(acc.subjects)
        combined.module_present.update(acc.module_present)
        combined.module_missing.update(acc.module_missing)
        combined.sources.update(acc.sources)

        for cond, vals in acc.std_dist_by_condition.items():
            combined.std_dist_by_condition[cond].extend(finite_values(vals).tolist())
        for cond, vals in acc.std_dist_mean_by_condition.items():
            combined.std_dist_mean_by_condition[cond].extend(finite_values(vals).tolist())
        for cond, vals in acc.std_dist_upper_by_condition.items():
            combined.std_dist_upper_by_condition[cond].extend(finite_values(vals).tolist())
        for cond, mats in acc.std_heatmap_runs_by_condition.items():
            keys = acc.std_heatmap_run_keys_by_condition.get(cond, [])
            for idx, mat in enumerate(mats):
                key = keys[idx] if idx < len(keys) else f"#{idx}"
                std_runs_by_cond_by_type[ch_type][cond].append(
                    (key, _pad_rows(mat, _n_rows(acc, "std", cond))))
        for cond, vals in acc.ptp_dist_by_condition.items():
            combined.ptp_dist_by_condition[cond].extend(finite_values(vals).tolist())
        for cond, vals in acc.ptp_dist_mean_by_condition.items():
            combined.ptp_dist_mean_by_condition[cond].extend(finite_values(vals).tolist())
        for cond, vals in acc.ptp_dist_upper_by_condition.items():
            combined.ptp_dist_upper_by_condition[cond].extend(finite_values(vals).tolist())
        for cond, mats in acc.ptp_heatmap_runs_by_condition.items():
            keys = acc.ptp_heatmap_run_keys_by_condition.get(cond, [])
            for idx, mat in enumerate(mats):
                key = keys[idx] if idx < len(keys) else f"#{idx}"
                ptp_runs_by_cond_by_type[ch_type][cond].append(
                    (key, _pad_rows(mat, _n_rows(acc, "ptp", cond))))

        for profile in acc.std_window_profiles:
            combined.std_window_profiles.append(profile)
        for profile in acc.ptp_window_profiles:
            combined.ptp_window_profiles.append(profile)
        for cond, profiles in acc.std_window_profiles_by_condition.items():
            for profile in profiles:
                combined.std_window_profiles_by_condition[cond].append(profile)
        for cond, profiles in acc.ptp_window_profiles_by_condition.items():
            for profile in profiles:
                combined.ptp_window_profiles_by_condition[cond].append(profile)

        for cond, matrix in acc.std_heatmap_by_condition.items():
            matrix = _pad_rows(matrix, _n_rows(acc, "std", cond))
            # Representative matrices are merged by concatenating channel rows.
            # Epoch axis may differ across runs/ch-types, so we pad columns.
            if cond in combined.std_heatmap_by_condition:
                combined.std_heatmap_by_condition[cond] = _vstack_nan_padded(
                    combined.std_heatmap_by_condition[cond],
                    matrix,
                )
            else:
                combined.std_heatmap_by_condition[cond] = np.asarray(matrix, dtype=float)
        for cond, matrix in acc.std_heatmap_upper_by_condition.items():
            matrix = _pad_rows(matrix, _n_rows(acc, "std", cond))
            if cond in combined.std_heatmap_upper_by_condition:
                combined.std_heatmap_upper_by_condition[cond] = _vstack_nan_padded(
                    combined.std_heatmap_upper_by_condition[cond],
                    matrix,
                )
            else:
                combined.std_heatmap_upper_by_condition[cond] = np.asarray(matrix, dtype=float)
        for cond, sum_matrix in acc.std_heatmap_sum_by_condition.items():
            n_rows = _n_rows(acc, "std", cond)
            count_matrix = _pad_rows(
                acc.std_heatmap_count_by_condition.get(cond, np.zeros_like(sum_matrix, dtype=float)),
                n_rows, fill=0.0)
            sum_matrix = _pad_rows(sum_matrix, n_rows, fill=0.0)
            if cond in combined.std_heatmap_sum_by_condition:
                combined.std_heatmap_sum_by_condition[cond] = _vstack_nan_padded(
                    combined.std_heatmap_sum_by_condition[cond],
                    sum_matrix,
                )
                combined.std_heatmap_count_by_condition[cond] = _vstack_nan_padded(
                    combined.std_heatmap_count_by_condition[cond],
                    count_matrix,
                )
            else:
                combined.std_heatmap_sum_by_condition[cond] = np.asarray(sum_matrix, dtype=float)
                combined.std_heatmap_count_by_condition[cond] = np.asarray(count_matrix, dtype=float)
        for cond, matrix in acc.ptp_heatmap_by_condition.items():
            matrix = _pad_rows(matrix, _n_rows(acc, "ptp", cond))
            if cond in combined.ptp_heatmap_by_condition:
                combined.ptp_heatmap_by_condition[cond] = _vstack_nan_padded(
                    combined.ptp_heatmap_by_condition[cond],
                    matrix,
                )
            else:
                combined.ptp_heatmap_by_condition[cond] = np.asarray(matrix, dtype=float)
        for cond, matrix in acc.ptp_heatmap_upper_by_condition.items():
            matrix = _pad_rows(matrix, _n_rows(acc, "ptp", cond))
            if cond in combined.ptp_heatmap_upper_by_condition:
                combined.ptp_heatmap_upper_by_condition[cond] = _vstack_nan_padded(
                    combined.ptp_heatmap_upper_by_condition[cond],
                    matrix,
                )
            else:
                combined.ptp_heatmap_upper_by_condition[cond] = np.asarray(matrix, dtype=float)
        for cond, sum_matrix in acc.ptp_heatmap_sum_by_condition.items():
            n_rows = _n_rows(acc, "ptp", cond)
            count_matrix = _pad_rows(
                acc.ptp_heatmap_count_by_condition.get(cond, np.zeros_like(sum_matrix, dtype=float)),
                n_rows, fill=0.0)
            sum_matrix = _pad_rows(sum_matrix, n_rows, fill=0.0)
            if cond in combined.ptp_heatmap_sum_by_condition:
                combined.ptp_heatmap_sum_by_condition[cond] = _vstack_nan_padded(
                    combined.ptp_heatmap_sum_by_condition[cond],
                    sum_matrix,
                )
                combined.ptp_heatmap_count_by_condition[cond] = _vstack_nan_padded(
                    combined.ptp_heatmap_count_by_condition[cond],
                    count_matrix,
                )
            else:
                combined.ptp_heatmap_sum_by_condition[cond] = np.asarray(sum_matrix, dtype=float)
                combined.ptp_heatmap_count_by_condition[cond] = np.asarray(count_matrix, dtype=float)

        for cond, vals in acc.psd_ratio_by_condition.items():
            combined.psd_ratio_by_condition[cond].extend(vals)
        for cond, vals in acc.psd_harmonics_ratio_by_condition.items():
            combined.psd_harmonics_ratio_by_condition[cond].extend(vals)
        combined.psd_profiles.extend(acc.psd_profiles)
        for cond, profiles in acc.psd_profiles_by_condition.items():
            combined.psd_profiles_by_condition[cond].extend(profiles)
        for cond, vals in acc.ecg_corr_by_condition.items():
            combined.ecg_corr_by_condition[cond].extend(vals)
        for cond, vals in acc.eog_corr_by_condition.items():
            combined.eog_corr_by_condition[cond].extend(vals)
        for cond, vals in acc.muscle_scalar_by_condition.items():
            combined.muscle_scalar_by_condition[cond].extend(vals)
        for cond, vals in acc.muscle_mean_by_condition.items():
            combined.muscle_mean_by_condition[cond].extend(vals)
        combined.muscle_profiles.extend(acc.muscle_profiles)
        for cond, profiles in acc.muscle_profiles_by_condition.items():
            combined.muscle_profiles_by_condition[cond].extend(profiles)

        for subject, profiles in acc.std_subject_profiles.items():
            for profile in profiles:
                combined.std_subject_profiles[subject].append(profile)
        for subject, profiles in acc.ptp_subject_profiles.items():
            for profile in profiles:
                combined.ptp_subject_profiles[subject].append(profile)

        topomap_pairs = [
            (acc.std_topomap_by_condition, combined.std_topomap_by_condition),
            (acc.ptp_topomap_by_condition, combined.ptp_topomap_by_condition),
            (acc.psd_topomap_by_condition, combined.psd_topomap_by_condition),
            (acc.ecg_topomap_by_condition, combined.ecg_topomap_by_condition),
            (acc.eog_topomap_by_condition, combined.eog_topomap_by_condition),
        ]
        for src, dst in topomap_pairs:
            for cond, payload in src.items():
                dst[cond] = _concat_topomap_payload(dst.get(cond), payload, name_prefix=f"{ch_type}_")

    def _merge_type_run_matrices(
        by_type: Dict[str, Dict[str, List[Tuple[str, np.ndarray]]]],
        prefix: str,
    ) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, List[str]]]:
        """One matrix per recording: its MAG rows, then its GRAD rows, the
        two types of the SAME recording (by run key). A recording without
        MAG gets empty MAG rows, so its GRAD rows are where every other
        recording's are."""
        out: Dict[str, List[np.ndarray]] = defaultdict(list)
        out_keys: Dict[str, List[str]] = defaultdict(list)
        conditions = set(by_type.get("mag", {}).keys()) | set(by_type.get("grad", {}).keys())
        for cond in sorted(conditions):
            mag_runs = dict(by_type.get("mag", {}).get(cond, []))
            grad_runs = dict(by_type.get("grad", {}).get(cond, []))
            n_mag = _n_rows(acc_by_type["mag"], prefix, cond) if "mag" in acc_by_type else 0
            for key in dict.fromkeys(list(mag_runs) + list(grad_runs)):
                mag, grad = mag_runs.get(key), grad_runs.get(key)
                if mag is not None and grad is not None:
                    out[cond].append(_vstack_nan_padded(mag, grad))
                elif mag is not None:
                    out[cond].append(np.asarray(mag, dtype=float))
                else:
                    grad = np.atleast_2d(np.asarray(grad, dtype=float))
                    out[cond].append(np.vstack([np.full((n_mag, grad.shape[1]), np.nan), grad]))
                out_keys[cond].append(key)
        return out, out_keys

    std_runs, std_keys = _merge_type_run_matrices(std_runs_by_cond_by_type, "std")
    ptp_runs, ptp_keys = _merge_type_run_matrices(ptp_runs_by_cond_by_type, "ptp")
    combined.std_heatmap_runs_by_condition = defaultdict(list, std_runs)
    combined.ptp_heatmap_runs_by_condition = defaultdict(list, ptp_runs)
    combined.std_heatmap_run_keys_by_condition = defaultdict(list, std_keys)
    combined.ptp_heatmap_run_keys_by_condition = defaultdict(list, ptp_keys)
    for cond, mats in combined.std_heatmap_runs_by_condition.items():
        combined.std_epoch_counts_by_condition[cond].extend([int(np.asarray(m).shape[1]) for m in mats if np.asarray(m).ndim == 2])
    for cond, mats in combined.ptp_heatmap_runs_by_condition.items():
        combined.ptp_epoch_counts_by_condition[cond].extend([int(np.asarray(m).shape[1]) for m in mats if np.asarray(m).ndim == 2])

    rows = []
    for ch_type in ("mag", "grad"):
        rows.extend(acc_by_type[ch_type].run_rows)
    df = _run_rows_dataframe(rows)
    if not df.empty:
        combined.run_rows.extend(rows)
        run_level = df.drop_duplicates(subset=["run_key", "condition_label"])
        combined.run_count = int(run_level["run_key"].nunique())
        cond_counts = run_level["condition_label"].value_counts().to_dict()
        for cond, count in cond_counts.items():
            combined.runs_by_condition[str(cond)] += int(count)
    else:
        combined.run_count = 0

    return combined


def _update_accumulator_for_loaded_run(
    acc_by_type: Dict[str, ChTypeAccumulator],
    record: RunRecord,
    loaded: RecordingTables,
) -> None:
    """Add one recording to the accumulators: its values for each channel
    type are computed by :func:`meg_qc.summaries.type_values` (what the
    calculation stores as the recording's summaries), and gathered here by
    the recording's task."""
    files = record.found
    condition = condition_of(record.meta)
    layout_cache = loaded.layout_cache
    shared = shared_values(record)

    def _layout_by_desc(desc: str) -> Dict[str, SensorLayout]:
        if desc not in files:
            return {}
        return layout_cache.get(desc, {})

    run_ch_types = set()
    run_ch_types.update(loaded.std_data.keys())
    run_ch_types.update(loaded.ptp_data.keys())
    run_ch_types.update(loaded.psd_data.keys())
    run_ch_types.update(loaded.ecg_raw_data.keys())
    run_ch_types.update(loaded.eog_raw_data.keys())
    run_ch_types.update(loaded.muscle_data.keys())

    for ch_type in run_ch_types:
        if ch_type not in CH_TYPES:
            continue

        # ── BIDS modality guard ───────────────────────────────────────────────
        # The BIDS suffix of the derivative file (stored in record.meta.bids_suffix)
        # is the authoritative signal for which modality this recording belongs to.
        # A MEG recording (_meg.tsv) may contain embedded EEG channels, but those
        # must NOT be counted as EEG-modality data.  Conversely, an EEG recording
        # (_eeg.tsv) should never produce mag/grad channel rows.
        _bids_sfx = record.meta.bids_suffix
        if _bids_sfx == "meg" and ch_type == "eeg":
            continue  # EEG channels inside a MEG recording → skip
        if _bids_sfx == "eeg" and ch_type in ("mag", "grad"):
            continue  # MEG channel types inside an EEG recording → skip

        acc = acc_by_type[ch_type]
        acc.run_count += 1
        if record.meta.subject != "n/a":
            acc.subjects.add(record.meta.subject)
        acc.runs_by_condition[condition] += 1

        module_seen = {module: False for module in MODULES}
        # Amplitudes in display units per channel type (mag -> fT, grad ->
        # fT/cm (planar) or fT (axial), eeg -> µV), see amplitude_scale_unit.
        values = type_values(record, loaded, ch_type, shared)
        row = values.row

        if values.std is not None:
            std = values.std
            # The same rows in the condition's channel order (by name): what
            # is combined across recordings channel by channel.
            std_index = acc.std_channels_by_condition.setdefault(condition, [])
            std_rows = channel_rows(std_index, std.names)
            aligned = rows_at(std.matrix, std_rows, len(std_index))
            # Channel scalar summaries are used for distribution views.
            ch_summary_default = finite_values(std.per_channel)
            ch_summary_mean = finite_values(std.mean)
            ch_summary_upper = finite_values(std.upper)
            if ch_summary_default.size:
                acc.std_dist_by_condition[condition].extend(ch_summary_default.tolist())
                _update_representative_matrix(
                    acc.std_heatmap_by_condition,
                    acc.std_heatmap_score_by_condition,
                    acc.std_heatmap_score_history,
                    condition,
                    aligned,
                    std.central,
                )
                _update_upper_tail_matrix(
                    acc.std_heatmap_upper_by_condition,
                    acc.std_heatmap_upper_score_by_condition,
                    condition,
                    aligned,
                    std.upper_tail,
                )
            if ch_summary_mean.size:
                acc.std_dist_mean_by_condition[condition].extend(ch_summary_mean.tolist())
            if ch_summary_upper.size:
                acc.std_dist_upper_by_condition[condition].extend(ch_summary_upper.tolist())
            # Profile quantiles preserve epoch structure with channel collapse.
            acc.std_window_profiles.append(std.profile)
            acc.std_window_profiles_by_condition[condition].append(std.profile)
            _accumulate_matrix_mean(
                acc.std_heatmap_sum_by_condition,
                acc.std_heatmap_count_by_condition,
                condition,
                aligned,
            )
            acc.std_heatmap_runs_by_condition[condition].append(aligned)
            acc.std_heatmap_run_keys_by_condition[condition].append(record.meta.run_key)
            acc.std_epoch_counts_by_condition[condition].append(int(std.matrix.shape[1]))
            if record.meta.subject != "n/a":
                acc.std_subject_profiles[record.meta.subject].append(std.profile)
            add_to_topomap_mean(
                acc.std_topomap_by_condition,
                acc.std_topomap_count_by_condition,
                condition,
                _layout_by_desc("STDs").get(ch_type),
                std.per_channel,
            )
            acc.sources.add(files["STDs"])
            module_seen["STD"] = True

        if values.ptp is not None:
            ptp = values.ptp
            ptp_index = acc.ptp_channels_by_condition.setdefault(condition, [])
            ptp_rows = channel_rows(ptp_index, ptp.names)
            aligned = rows_at(ptp.matrix, ptp_rows, len(ptp_index))
            ch_summary_default = finite_values(ptp.per_channel)
            ch_summary_mean = finite_values(ptp.mean)
            ch_summary_upper = finite_values(ptp.upper)
            if ch_summary_default.size:
                acc.ptp_dist_by_condition[condition].extend(ch_summary_default.tolist())
                _update_representative_matrix(
                    acc.ptp_heatmap_by_condition,
                    acc.ptp_heatmap_score_by_condition,
                    acc.ptp_heatmap_score_history,
                    condition,
                    aligned,
                    ptp.central,
                )
                _update_upper_tail_matrix(
                    acc.ptp_heatmap_upper_by_condition,
                    acc.ptp_heatmap_upper_score_by_condition,
                    condition,
                    aligned,
                    ptp.upper_tail,
                )
            if ch_summary_mean.size:
                acc.ptp_dist_mean_by_condition[condition].extend(ch_summary_mean.tolist())
            if ch_summary_upper.size:
                acc.ptp_dist_upper_by_condition[condition].extend(ch_summary_upper.tolist())
            acc.ptp_window_profiles.append(ptp.profile)
            acc.ptp_window_profiles_by_condition[condition].append(ptp.profile)
            _accumulate_matrix_mean(
                acc.ptp_heatmap_sum_by_condition,
                acc.ptp_heatmap_count_by_condition,
                condition,
                aligned,
            )
            acc.ptp_heatmap_runs_by_condition[condition].append(aligned)
            acc.ptp_heatmap_run_keys_by_condition[condition].append(record.meta.run_key)
            acc.ptp_epoch_counts_by_condition[condition].append(int(ptp.matrix.shape[1]))
            if record.meta.subject != "n/a":
                acc.ptp_subject_profiles[record.meta.subject].append(ptp.profile)
            if loaded.ptp_desc is not None:
                add_to_topomap_mean(
                    acc.ptp_topomap_by_condition,
                    acc.ptp_topomap_count_by_condition,
                    condition,
                    _layout_by_desc(loaded.ptp_desc).get(ch_type),
                    ptp.per_channel,
                )
            if "PtPsManual" in files:
                acc.sources.add(files["PtPsManual"])
            module_seen["PTP"] = True

        if values.psd is not None:
            psd = values.psd
            ratios = finite_values(psd.mains)
            if ratios.size:
                acc.psd_ratio_by_condition[condition].extend(ratios.tolist())
            harmonics = finite_values(psd.harmonics)
            if harmonics.size:
                acc.psd_harmonics_ratio_by_condition[condition].extend(harmonics.tolist())
            acc.psd_profiles.append(psd.profile)
            acc.psd_profiles_by_condition[condition].append(psd.profile)
            add_to_topomap_mean(
                acc.psd_topomap_by_condition,
                acc.psd_topomap_count_by_condition,
                condition,
                _layout_by_desc("PSDs").get(ch_type),
                psd.mains,
            )
            acc.sources.add(files["PSDs"])
            module_seen["PSD"] = True

        if values.ecg is not None:
            vals = finite_values(values.ecg)
            if vals.size:
                acc.ecg_corr_by_condition[condition].extend(vals.tolist())
            add_to_topomap_mean(
                acc.ecg_topomap_by_condition,
                acc.ecg_topomap_count_by_condition,
                condition,
                _layout_by_desc("ECGs").get(ch_type),
                values.ecg,
            )
            acc.sources.add(files["ECGs"])
            module_seen["ECG"] = True

        if values.eog is not None:
            vals = finite_values(values.eog)
            if vals.size:
                acc.eog_corr_by_condition[condition].extend(vals.tolist())
            add_to_topomap_mean(
                acc.eog_topomap_by_condition,
                acc.eog_topomap_count_by_condition,
                condition,
                _layout_by_desc("EOGs").get(ch_type),
                values.eog,
            )
            acc.sources.add(files["EOGs"])
            module_seen["EOG"] = True

        if values.muscle is not None:
            scores = values.muscle
            if scores.size:
                acc.muscle_profiles.append(scores)
                acc.muscle_profiles_by_condition[condition].append(scores)
                acc.muscle_mean_by_condition[condition].append(float(np.nanmean(scores)))
                acc.muscle_scalar_by_condition[condition].append(
                    float(np.nanquantile(scores, 0.95))
                )
            acc.sources.add(files["Muscle"])
            module_seen["Muscle"] = True

        acc.run_rows.append(row)

        for module in MODULES:
            if module_seen[module]:
                acc.module_present[module] += 1
            else:
                acc.module_missing[module] += 1


def accumulators_from_tables(run_records: Dict[str, RunRecord]) -> Dict[str, ChTypeAccumulator]:
    """The accumulators the reports built until 2.3b from the recordings'
    metric tables, one recording after the other in the reports' order (the
    sequential path of ``_build_accumulators_for_runs``)."""
    acc_by_type: Dict[str, ChTypeAccumulator] = {ch: ChTypeAccumulator() for ch in CH_TYPES}
    for key in sorted(run_records):
        record = run_records[key]
        _update_accumulator_for_loaded_run(acc_by_type, record, read_recording_tables(record))
    return acc_by_type


# --- frozen with the oracle (3.3c3): the dataset report's module list and its recording rows' table, as
# meg_qc.plotting.meg_qc_dataset_plots had them before the old dataset-level report code was deleted ---
MODULES = ("STD", "PTP", "PSD", "ECG", "EOG", "Muscle")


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
