"""What the dataset report's combined MAG and GRAD view holds
(:func:`meg_qc.plotting.meg_qc_dataset_plots._combine_accumulators`),
every field of it, for accumulators that fill every field.

The expected values are what the function made before it was split into
small functions (2026-11-30): each field in its order, each mapping's keys
in their order, every array's shape and values (NaN as "nan")."""
import dataclasses
import math
from collections import Counter

import numpy as np
import pytest

from meg_qc.plotting.meg_qc_dataset_plots import ChTypeAccumulator, _combine_accumulators
from meg_qc.summaries import RunMetricRow, SensorLayout, TopomapPayload


def _canonical(value):
    """``value`` as plain lists, numbers and strings, in its order (a set
    sorted), so two values compare equal only when they hold the same."""
    if isinstance(value, RunMetricRow):
        return ["row", value.run_key, value.channel_type]
    if dataclasses.is_dataclass(value):
        return {f.name: _canonical(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, np.ndarray):
        return ["array", list(value.shape), [_canonical(v) for v in value.reshape(-1).tolist()]]
    if isinstance(value, dict):
        return [type(value).__name__, [[k, _canonical(v)] for k, v in value.items()]]
    if isinstance(value, set):
        return sorted(_canonical(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, (np.integer, np.floating)):
        return _canonical(value.item())
    return value


def _payload(names, values, z=True, recordings=True):
    n = len(names)
    return TopomapPayload(
        layout=SensorLayout(x=np.arange(n, dtype=float), y=np.arange(n, dtype=float) + 10, names=list(names),
                            z=(np.arange(n, dtype=float) + 20) if z else None),
        values=np.asarray(values, dtype=float),
        recordings=np.full(n, 2.0) if recordings else None)


def _row(key, task, ch_type):
    return RunMetricRow(run_key=key, subject="01", session="n/a", task=task, run="1", condition=task,
                        acquisition="n/a", recording="n/a", processing="n/a", channel_type=ch_type)


def _filled(ch_type, scale):
    """An accumulator of ``ch_type`` with something in every field, its
    numbers scaled by ``scale`` so the two types' values differ."""
    acc = ChTypeAccumulator()
    s = float(scale)
    acc.subjects.update({f"sub-{ch_type}", "sub-shared"})
    acc.run_count = 99  # not combined: the combined count comes from the run rows
    acc.runs_by_condition.update({"rest": 5})
    acc.module_present.update({"STD": 2, ch_type: 1})
    acc.module_missing.update({"ECG": 1})
    acc.sources.update({f"{ch_type}-summary.tsv", "shared.tsv"})
    for prefix in ("std", "ptp"):
        getattr(acc, f"{prefix}_dist_by_condition")["rest"].extend([1 * s, np.nan, 2 * s])
        getattr(acc, f"{prefix}_dist_by_condition")[f"only_{ch_type}"].extend([np.inf, 3 * s])
        getattr(acc, f"{prefix}_dist_mean_by_condition")["rest"].extend([4 * s])
        getattr(acc, f"{prefix}_dist_upper_by_condition")["rest"].extend([5 * s, np.nan])
        getattr(acc, f"{prefix}_window_profiles").append({"q50": np.array([s, 2 * s])})
        getattr(acc, f"{prefix}_window_profiles_by_condition")["rest"].append({"q50": np.array([3 * s])})
        getattr(acc, f"{prefix}_subject_profiles")["sub-shared"].append({"q50": np.array([6 * s])})
        getattr(acc, f"{prefix}_channels_by_condition")["rest"] = [f"C{i}" for i in range(2)]
        getattr(acc, f"{prefix}_heatmap_variants_by_condition")["rest"] = {
            "Median": np.full((2, 3 if ch_type == "mag" else 2), s), "Mean": np.full((2, 2), 2 * s)}
        getattr(acc, f"{prefix}_epochs_by_condition")["rest"] = {"run-1": 3 if ch_type == "mag" else 2,
                                                                 f"run-{ch_type}": 1}
    acc.ptp_heatmap_variants_by_condition[f"maps_{ch_type}"] = {"Median": np.full((1, 1), 7 * s)}
    acc.std_epochs_by_condition[f"epochs_{ch_type}"] = {"run-9": 4}
    acc.psd_ratio_by_condition["rest"].extend([0.1 * s, np.nan])
    acc.psd_harmonics_ratio_by_condition["rest"].extend([0.2 * s])
    acc.psd_profiles.append({"freqs": np.array([1.0, 2.0]), "q50": np.array([s, s])})
    acc.psd_profiles_by_condition["rest"].append({"q50": np.array([s])})
    acc.ecg_corr_by_condition["rest"].extend([0.3 * s])
    acc.eog_corr_by_condition["rest"].extend([0.4 * s, np.nan])
    acc.muscle_scalar_by_condition["rest"].extend([0.5 * s])
    acc.muscle_mean_by_condition["rest"].extend([0.6 * s])
    acc.muscle_seconds.append((0, np.array([s, 2 * s, 3 * s])))
    acc.muscle_seconds_by_condition["rest"].append((1, np.array([4 * s, 5 * s])))
    acc.muscle_profile = {"x": np.array([0, 1, 2]), "q50": np.array([s, s, s])}
    acc.muscle_profile_by_condition["rest"] = {"x": np.array([1, 2]), "q50": np.array([s, s])}
    for name in ("std", "ptp", "psd", "ecg", "eog"):
        getattr(acc, f"{name}_topomap_by_condition")["rest"] = _payload(
            ["A", "B"], [s, 2 * s], z=ch_type == "mag", recordings=name != "eog")
    acc.std_topomap_count_by_condition["rest"] = np.array([1, 1])  # not combined
    acc.run_rows.extend([_row(f"{ch_type}-r1", "rest", ch_type), _row(f"{ch_type}-r2", "", ch_type)])
    return acc


def _empty_rows(acc):
    acc.run_rows.clear()
    return acc


#: Each case: the accumulators the function is given.
CASES = {
    "both_types_and_eeg": lambda: {"mag": _filled("mag", 1), "grad": _filled("grad", 10),
                                   "eeg": _filled("eeg", 100)},
    "grad_with_an_empty_mag": lambda: {"mag": ChTypeAccumulator(), "grad": _filled("grad", 10),
                                       "eeg": ChTypeAccumulator()},
    "no_run_rows": lambda: {"mag": _empty_rows(_filled("mag", 1)), "grad": ChTypeAccumulator()},
    "nothing": lambda: {"mag": ChTypeAccumulator(), "grad": ChTypeAccumulator(), "eeg": ChTypeAccumulator()},
}


#: The combined view of each case, as the code made it before its split (2026-11-30).
EXPECTED = {
    'both_types_and_eeg': {'subjects': ['sub-grad', 'sub-mag', 'sub-shared'],
     'run_count': 4,
     'amplitude_units': [],
     'runs_by_condition': ['Counter', [['rest', 2], ['', 2]]],
     'module_present': ['Counter', [['STD', 4], ['mag', 1], ['grad', 1]]],
     'module_missing': ['Counter', [['ECG', 2]]],
     'std_dist_by_condition': ['defaultdict',
                               [['rest', [1.0, 2.0, 10.0, 20.0]], ['only_mag', [3.0]], ['only_grad', [30.0]]]],
     'std_dist_mean_by_condition': ['defaultdict', [['rest', [4.0, 40.0]]]],
     'std_dist_upper_by_condition': ['defaultdict', [['rest', [5.0, 50.0]]]],
     'std_window_profiles': [['dict', [['q50', ['array', [2], [1.0, 2.0]]]]],
                             ['dict', [['q50', ['array', [2], [10.0, 20.0]]]]]],
     'std_window_profiles_by_condition': ['defaultdict',
                                          [['rest',
                                            [['dict', [['q50', ['array', [1], [3.0]]]]],
                                             ['dict', [['q50', ['array', [1], [30.0]]]]]]]]],
     'ptp_dist_by_condition': ['defaultdict',
                               [['rest', [1.0, 2.0, 10.0, 20.0]], ['only_mag', [3.0]], ['only_grad', [30.0]]]],
     'ptp_dist_mean_by_condition': ['defaultdict', [['rest', [4.0, 40.0]]]],
     'ptp_dist_upper_by_condition': ['defaultdict', [['rest', [5.0, 50.0]]]],
     'ptp_window_profiles': [['dict', [['q50', ['array', [2], [1.0, 2.0]]]]],
                             ['dict', [['q50', ['array', [2], [10.0, 20.0]]]]]],
     'ptp_window_profiles_by_condition': ['defaultdict',
                                          [['rest',
                                            [['dict', [['q50', ['array', [1], [3.0]]]]],
                                             ['dict', [['q50', ['array', [1], [30.0]]]]]]]]],
     'psd_ratio_by_condition': ['defaultdict', [['rest', [0.1, 'nan', 1.0, 'nan']]]],
     'psd_harmonics_ratio_by_condition': ['defaultdict', [['rest', [0.2, 2.0]]]],
     'psd_profiles': [['dict', [['freqs', ['array', [2], [1.0, 2.0]]], ['q50', ['array', [2], [1.0, 1.0]]]]],
                      ['dict', [['freqs', ['array', [2], [1.0, 2.0]]], ['q50', ['array', [2], [10.0, 10.0]]]]]],
     'psd_profiles_by_condition': ['defaultdict',
                                   [['rest',
                                     [['dict', [['q50', ['array', [1], [1.0]]]]],
                                      ['dict', [['q50', ['array', [1], [10.0]]]]]]]]],
     'ecg_corr_by_condition': ['defaultdict', [['rest', [0.3, 3.0]]]],
     'eog_corr_by_condition': ['defaultdict', [['rest', [0.4, 'nan', 4.0, 'nan']]]],
     'muscle_scalar_by_condition': ['defaultdict', [['rest', [0.5, 5.0]]]],
     'muscle_mean_by_condition': ['defaultdict', [['rest', [0.6, 6.0]]]],
     'muscle_seconds': [[0, ['array', [3], [1.0, 2.0, 3.0]]], [0, ['array', [3], [10.0, 20.0, 30.0]]]],
     'muscle_seconds_by_condition': ['defaultdict',
                                     [['rest',
                                       [[1, ['array', [2], [4.0, 5.0]]], [1, ['array', [2], [40.0, 50.0]]]]]]],
     'muscle_profile': ['dict',
                        [['x', ['array', [3], [0, 1, 2]]], ['q05', ['array', [3], [1.45, 2.9, 4.35]]],
                         ['q25', ['array', [3], [3.25, 6.5, 9.75]]], ['q50', ['array', [3], [5.5, 11.0, 16.5]]],
                         ['q75', ['array', [3], [7.75, 15.5, 23.25]]],
                         ['q95', ['array', [3], [9.549999999999999, 19.099999999999998, 28.65]]],
                         ['recordings', ['array', [3], [2, 2, 2]]]]],
     'muscle_profile_by_condition': ['dict',
                                     [['rest',
                                       ['dict',
                                        [['x', ['array', [2], [1, 2]]], ['q05', ['array', [2], [5.8, 7.25]]],
                                         ['q25', ['array', [2], [13.0, 16.25]]],
                                         ['q50', ['array', [2], [22.0, 27.5]]],
                                         ['q75', ['array', [2], [31.0, 38.75]]],
                                         ['q95', ['array', [2], [38.199999999999996, 47.75]]],
                                         ['recordings', ['array', [2], [2, 2]]]]]]]],
     'std_subject_profiles': ['defaultdict',
                              [['sub-shared',
                                [['dict', [['q50', ['array', [1], [6.0]]]]],
                                 ['dict', [['q50', ['array', [1], [60.0]]]]]]]]],
     'ptp_subject_profiles': ['defaultdict',
                              [['sub-shared',
                                [['dict', [['q50', ['array', [1], [6.0]]]]],
                                 ['dict', [['q50', ['array', [1], [60.0]]]]]]]]],
     'run_rows': [['row', 'mag-r1', 'mag'], ['row', 'mag-r2', 'mag'], ['row', 'grad-r1', 'grad'],
                  ['row', 'grad-r2', 'grad']],
     'std_heatmap_variants_by_condition': ['dict',
                                           [['rest',
                                             ['dict',
                                              [['Median',
                                                ['array', [4, 3],
                                                 [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 'nan', 10.0, 10.0,
                                                  'nan']]],
                                               ['Mean',
                                                ['array', [4, 2],
                                                 [2.0, 2.0, 2.0, 2.0, 20.0, 20.0, 20.0, 20.0]]]]]]]],
     'ptp_heatmap_variants_by_condition': ['dict',
                                           [['maps_grad', ['dict', [['Median', ['array', [1, 1], [70.0]]]]]],
                                            ['maps_mag', ['dict', [['Median', ['array', [1, 1], [7.0]]]]]],
                                            ['rest',
                                             ['dict',
                                              [['Median',
                                                ['array', [4, 3],
                                                 [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 'nan', 10.0, 10.0,
                                                  'nan']]],
                                               ['Mean',
                                                ['array', [4, 2],
                                                 [2.0, 2.0, 2.0, 2.0, 20.0, 20.0, 20.0, 20.0]]]]]]]],
     'std_epochs_by_condition': ['dict',
                                 [['epochs_grad', ['dict', [['run-9', 4]]]],
                                  ['epochs_mag', ['dict', [['run-9', 4]]]],
                                  ['rest', ['dict', [['run-1', 3], ['run-mag', 1], ['run-grad', 1]]]]]],
     'ptp_epochs_by_condition': ['dict', [['rest', ['dict', [['run-1', 3], ['run-mag', 1], ['run-grad', 1]]]]]],
     'std_channels_by_condition': ['dict', [['rest', ['mag_C0', 'mag_C1', 'grad_C0', 'grad_C1']]]],
     'ptp_channels_by_condition': ['dict', [['rest', ['mag_C0', 'mag_C1', 'grad_C0', 'grad_C1']]]],
     'std_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [4], [0.0, 1.0, 0.0, 1.0]],
                                                'y': ['array', [4], [10.0, 11.0, 10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B', 'grad_A', 'grad_B'],
                                                'z': ['array', [4], [20.0, 21.0, 'nan', 'nan']],
                                                'lobes': None},
                                     'values': ['array', [4], [1.0, 2.0, 10.0, 20.0]],
                                     'recordings': ['array', [4], [2.0, 2.0, 2.0, 2.0]]}]]],
     'ptp_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [4], [0.0, 1.0, 0.0, 1.0]],
                                                'y': ['array', [4], [10.0, 11.0, 10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B', 'grad_A', 'grad_B'],
                                                'z': ['array', [4], [20.0, 21.0, 'nan', 'nan']],
                                                'lobes': None},
                                     'values': ['array', [4], [1.0, 2.0, 10.0, 20.0]],
                                     'recordings': ['array', [4], [2.0, 2.0, 2.0, 2.0]]}]]],
     'psd_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [4], [0.0, 1.0, 0.0, 1.0]],
                                                'y': ['array', [4], [10.0, 11.0, 10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B', 'grad_A', 'grad_B'],
                                                'z': ['array', [4], [20.0, 21.0, 'nan', 'nan']],
                                                'lobes': None},
                                     'values': ['array', [4], [1.0, 2.0, 10.0, 20.0]],
                                     'recordings': ['array', [4], [2.0, 2.0, 2.0, 2.0]]}]]],
     'ecg_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [4], [0.0, 1.0, 0.0, 1.0]],
                                                'y': ['array', [4], [10.0, 11.0, 10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B', 'grad_A', 'grad_B'],
                                                'z': ['array', [4], [20.0, 21.0, 'nan', 'nan']],
                                                'lobes': None},
                                     'values': ['array', [4], [1.0, 2.0, 10.0, 20.0]],
                                     'recordings': ['array', [4], [2.0, 2.0, 2.0, 2.0]]}]]],
     'eog_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [4], [0.0, 1.0, 0.0, 1.0]],
                                                'y': ['array', [4], [10.0, 11.0, 10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B', 'grad_A', 'grad_B'],
                                                'z': ['array', [4], [20.0, 21.0, 'nan', 'nan']],
                                                'lobes': None},
                                     'values': ['array', [4], [1.0, 2.0, 10.0, 20.0]],
                                     'recordings': None}]]],
     'std_topomap_count_by_condition': ['dict', []],
     'ptp_topomap_count_by_condition': ['dict', []],
     'psd_topomap_count_by_condition': ['dict', []],
     'ecg_topomap_count_by_condition': ['dict', []],
     'eog_topomap_count_by_condition': ['dict', []],
     'sources': ['grad-summary.tsv', 'mag-summary.tsv', 'shared.tsv']},
    'grad_with_an_empty_mag': {'subjects': ['sub-grad', 'sub-shared'],
     'run_count': 2,
     'amplitude_units': [],
     'runs_by_condition': ['Counter', [['rest', 1], ['', 1]]],
     'module_present': ['Counter', [['STD', 2], ['grad', 1]]],
     'module_missing': ['Counter', [['ECG', 1]]],
     'std_dist_by_condition': ['defaultdict', [['rest', [10.0, 20.0]], ['only_grad', [30.0]]]],
     'std_dist_mean_by_condition': ['defaultdict', [['rest', [40.0]]]],
     'std_dist_upper_by_condition': ['defaultdict', [['rest', [50.0]]]],
     'std_window_profiles': [['dict', [['q50', ['array', [2], [10.0, 20.0]]]]]],
     'std_window_profiles_by_condition': ['defaultdict',
                                          [['rest', [['dict', [['q50', ['array', [1], [30.0]]]]]]]]],
     'ptp_dist_by_condition': ['defaultdict', [['rest', [10.0, 20.0]], ['only_grad', [30.0]]]],
     'ptp_dist_mean_by_condition': ['defaultdict', [['rest', [40.0]]]],
     'ptp_dist_upper_by_condition': ['defaultdict', [['rest', [50.0]]]],
     'ptp_window_profiles': [['dict', [['q50', ['array', [2], [10.0, 20.0]]]]]],
     'ptp_window_profiles_by_condition': ['defaultdict',
                                          [['rest', [['dict', [['q50', ['array', [1], [30.0]]]]]]]]],
     'psd_ratio_by_condition': ['defaultdict', [['rest', [1.0, 'nan']]]],
     'psd_harmonics_ratio_by_condition': ['defaultdict', [['rest', [2.0]]]],
     'psd_profiles': [['dict', [['freqs', ['array', [2], [1.0, 2.0]]], ['q50', ['array', [2], [10.0, 10.0]]]]]],
     'psd_profiles_by_condition': ['defaultdict', [['rest', [['dict', [['q50', ['array', [1], [10.0]]]]]]]]],
     'ecg_corr_by_condition': ['defaultdict', [['rest', [3.0]]]],
     'eog_corr_by_condition': ['defaultdict', [['rest', [4.0, 'nan']]]],
     'muscle_scalar_by_condition': ['defaultdict', [['rest', [5.0]]]],
     'muscle_mean_by_condition': ['defaultdict', [['rest', [6.0]]]],
     'muscle_seconds': [[0, ['array', [3], [10.0, 20.0, 30.0]]]],
     'muscle_seconds_by_condition': ['defaultdict', [['rest', [[1, ['array', [2], [40.0, 50.0]]]]]]],
     'muscle_profile': ['dict', [['x', ['array', [3], [0, 1, 2]]], ['q50', ['array', [3], [10.0, 10.0, 10.0]]]]],
     'muscle_profile_by_condition': ['dict',
                                     [['rest',
                                       ['dict',
                                        [['x', ['array', [2], [1, 2]]],
                                         ['q50', ['array', [2], [10.0, 10.0]]]]]]]],
     'std_subject_profiles': ['defaultdict', [['sub-shared', [['dict', [['q50', ['array', [1], [60.0]]]]]]]]],
     'ptp_subject_profiles': ['defaultdict', [['sub-shared', [['dict', [['q50', ['array', [1], [60.0]]]]]]]]],
     'run_rows': [['row', 'grad-r1', 'grad'], ['row', 'grad-r2', 'grad']],
     'std_heatmap_variants_by_condition': ['dict',
                                           [['rest',
                                             ['dict',
                                              [['Median', ['array', [2, 2], [10.0, 10.0, 10.0, 10.0]]],
                                               ['Mean', ['array', [2, 2], [20.0, 20.0, 20.0, 20.0]]]]]]]],
     'ptp_heatmap_variants_by_condition': ['dict',
                                           [['maps_grad', ['dict', [['Median', ['array', [1, 1], [70.0]]]]]],
                                            ['rest',
                                             ['dict',
                                              [['Median', ['array', [2, 2], [10.0, 10.0, 10.0, 10.0]]],
                                               ['Mean', ['array', [2, 2], [20.0, 20.0, 20.0, 20.0]]]]]]]],
     'std_epochs_by_condition': ['dict',
                                 [['epochs_grad', ['dict', [['run-9', 4]]]],
                                  ['rest', ['dict', [['run-1', 2], ['run-grad', 1]]]]]],
     'ptp_epochs_by_condition': ['dict', [['rest', ['dict', [['run-1', 2], ['run-grad', 1]]]]]],
     'std_channels_by_condition': ['dict', [['rest', ['grad_C0', 'grad_C1']]]],
     'ptp_channels_by_condition': ['dict', [['rest', ['grad_C0', 'grad_C1']]]],
     'std_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['grad_A', 'grad_B'],
                                                'z': None,
                                                'lobes': None},
                                     'values': ['array', [2], [10.0, 20.0]],
                                     'recordings': ['array', [2], [2.0, 2.0]]}]]],
     'ptp_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['grad_A', 'grad_B'],
                                                'z': None,
                                                'lobes': None},
                                     'values': ['array', [2], [10.0, 20.0]],
                                     'recordings': ['array', [2], [2.0, 2.0]]}]]],
     'psd_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['grad_A', 'grad_B'],
                                                'z': None,
                                                'lobes': None},
                                     'values': ['array', [2], [10.0, 20.0]],
                                     'recordings': ['array', [2], [2.0, 2.0]]}]]],
     'ecg_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['grad_A', 'grad_B'],
                                                'z': None,
                                                'lobes': None},
                                     'values': ['array', [2], [10.0, 20.0]],
                                     'recordings': ['array', [2], [2.0, 2.0]]}]]],
     'eog_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['grad_A', 'grad_B'],
                                                'z': None,
                                                'lobes': None},
                                     'values': ['array', [2], [10.0, 20.0]],
                                     'recordings': None}]]],
     'std_topomap_count_by_condition': ['dict', []],
     'ptp_topomap_count_by_condition': ['dict', []],
     'psd_topomap_count_by_condition': ['dict', []],
     'ecg_topomap_count_by_condition': ['dict', []],
     'eog_topomap_count_by_condition': ['dict', []],
     'sources': ['grad-summary.tsv', 'shared.tsv']},
    'no_run_rows': {'subjects': ['sub-mag', 'sub-shared'],
     'run_count': 0,
     'amplitude_units': [],
     'runs_by_condition': ['Counter', []],
     'module_present': ['Counter', [['STD', 2], ['mag', 1]]],
     'module_missing': ['Counter', [['ECG', 1]]],
     'std_dist_by_condition': ['defaultdict', [['rest', [1.0, 2.0]], ['only_mag', [3.0]]]],
     'std_dist_mean_by_condition': ['defaultdict', [['rest', [4.0]]]],
     'std_dist_upper_by_condition': ['defaultdict', [['rest', [5.0]]]],
     'std_window_profiles': [['dict', [['q50', ['array', [2], [1.0, 2.0]]]]]],
     'std_window_profiles_by_condition': ['defaultdict',
                                          [['rest', [['dict', [['q50', ['array', [1], [3.0]]]]]]]]],
     'ptp_dist_by_condition': ['defaultdict', [['rest', [1.0, 2.0]], ['only_mag', [3.0]]]],
     'ptp_dist_mean_by_condition': ['defaultdict', [['rest', [4.0]]]],
     'ptp_dist_upper_by_condition': ['defaultdict', [['rest', [5.0]]]],
     'ptp_window_profiles': [['dict', [['q50', ['array', [2], [1.0, 2.0]]]]]],
     'ptp_window_profiles_by_condition': ['defaultdict',
                                          [['rest', [['dict', [['q50', ['array', [1], [3.0]]]]]]]]],
     'psd_ratio_by_condition': ['defaultdict', [['rest', [0.1, 'nan']]]],
     'psd_harmonics_ratio_by_condition': ['defaultdict', [['rest', [0.2]]]],
     'psd_profiles': [['dict', [['freqs', ['array', [2], [1.0, 2.0]]], ['q50', ['array', [2], [1.0, 1.0]]]]]],
     'psd_profiles_by_condition': ['defaultdict', [['rest', [['dict', [['q50', ['array', [1], [1.0]]]]]]]]],
     'ecg_corr_by_condition': ['defaultdict', [['rest', [0.3]]]],
     'eog_corr_by_condition': ['defaultdict', [['rest', [0.4, 'nan']]]],
     'muscle_scalar_by_condition': ['defaultdict', [['rest', [0.5]]]],
     'muscle_mean_by_condition': ['defaultdict', [['rest', [0.6]]]],
     'muscle_seconds': [[0, ['array', [3], [1.0, 2.0, 3.0]]]],
     'muscle_seconds_by_condition': ['defaultdict', [['rest', [[1, ['array', [2], [4.0, 5.0]]]]]]],
     'muscle_profile': ['dict', [['x', ['array', [3], [0, 1, 2]]], ['q50', ['array', [3], [1.0, 1.0, 1.0]]]]],
     'muscle_profile_by_condition': ['dict',
                                     [['rest',
                                       ['dict',
                                        [['x', ['array', [2], [1, 2]]], ['q50', ['array', [2], [1.0, 1.0]]]]]]]],
     'std_subject_profiles': ['defaultdict', [['sub-shared', [['dict', [['q50', ['array', [1], [6.0]]]]]]]]],
     'ptp_subject_profiles': ['defaultdict', [['sub-shared', [['dict', [['q50', ['array', [1], [6.0]]]]]]]]],
     'run_rows': [],
     'std_heatmap_variants_by_condition': ['dict',
                                           [['rest',
                                             ['dict',
                                              [['Median', ['array', [2, 3], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]],
                                               ['Mean', ['array', [2, 2], [2.0, 2.0, 2.0, 2.0]]]]]]]],
     'ptp_heatmap_variants_by_condition': ['dict',
                                           [['maps_mag', ['dict', [['Median', ['array', [1, 1], [7.0]]]]]],
                                            ['rest',
                                             ['dict',
                                              [['Median', ['array', [2, 3], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]]],
                                               ['Mean', ['array', [2, 2], [2.0, 2.0, 2.0, 2.0]]]]]]]],
     'std_epochs_by_condition': ['dict',
                                 [['epochs_mag', ['dict', [['run-9', 4]]]],
                                  ['rest', ['dict', [['run-1', 3], ['run-mag', 1]]]]]],
     'ptp_epochs_by_condition': ['dict', [['rest', ['dict', [['run-1', 3], ['run-mag', 1]]]]]],
     'std_channels_by_condition': ['dict', [['rest', ['mag_C0', 'mag_C1']]]],
     'ptp_channels_by_condition': ['dict', [['rest', ['mag_C0', 'mag_C1']]]],
     'std_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B'],
                                                'z': ['array', [2], [20.0, 21.0]],
                                                'lobes': None},
                                     'values': ['array', [2], [1.0, 2.0]],
                                     'recordings': ['array', [2], [2.0, 2.0]]}]]],
     'ptp_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B'],
                                                'z': ['array', [2], [20.0, 21.0]],
                                                'lobes': None},
                                     'values': ['array', [2], [1.0, 2.0]],
                                     'recordings': ['array', [2], [2.0, 2.0]]}]]],
     'psd_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B'],
                                                'z': ['array', [2], [20.0, 21.0]],
                                                'lobes': None},
                                     'values': ['array', [2], [1.0, 2.0]],
                                     'recordings': ['array', [2], [2.0, 2.0]]}]]],
     'ecg_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B'],
                                                'z': ['array', [2], [20.0, 21.0]],
                                                'lobes': None},
                                     'values': ['array', [2], [1.0, 2.0]],
                                     'recordings': ['array', [2], [2.0, 2.0]]}]]],
     'eog_topomap_by_condition': ['dict',
                                  [['rest',
                                    {'layout': {'x': ['array', [2], [0.0, 1.0]],
                                                'y': ['array', [2], [10.0, 11.0]],
                                                'names': ['mag_A', 'mag_B'],
                                                'z': ['array', [2], [20.0, 21.0]],
                                                'lobes': None},
                                     'values': ['array', [2], [1.0, 2.0]],
                                     'recordings': None}]]],
     'std_topomap_count_by_condition': ['dict', []],
     'ptp_topomap_count_by_condition': ['dict', []],
     'psd_topomap_count_by_condition': ['dict', []],
     'ecg_topomap_count_by_condition': ['dict', []],
     'eog_topomap_count_by_condition': ['dict', []],
     'sources': ['mag-summary.tsv', 'shared.tsv']},
    'nothing': {'subjects': [],
     'run_count': 0,
     'amplitude_units': [],
     'runs_by_condition': ['Counter', []],
     'module_present': ['Counter', []],
     'module_missing': ['Counter', []],
     'std_dist_by_condition': ['defaultdict', []],
     'std_dist_mean_by_condition': ['defaultdict', []],
     'std_dist_upper_by_condition': ['defaultdict', []],
     'std_window_profiles': [],
     'std_window_profiles_by_condition': ['defaultdict', []],
     'ptp_dist_by_condition': ['defaultdict', []],
     'ptp_dist_mean_by_condition': ['defaultdict', []],
     'ptp_dist_upper_by_condition': ['defaultdict', []],
     'ptp_window_profiles': [],
     'ptp_window_profiles_by_condition': ['defaultdict', []],
     'psd_ratio_by_condition': ['defaultdict', []],
     'psd_harmonics_ratio_by_condition': ['defaultdict', []],
     'psd_profiles': [],
     'psd_profiles_by_condition': ['defaultdict', []],
     'ecg_corr_by_condition': ['defaultdict', []],
     'eog_corr_by_condition': ['defaultdict', []],
     'muscle_scalar_by_condition': ['defaultdict', []],
     'muscle_mean_by_condition': ['defaultdict', []],
     'muscle_seconds': [],
     'muscle_seconds_by_condition': ['defaultdict', []],
     'muscle_profile': None,
     'muscle_profile_by_condition': ['dict', []],
     'std_subject_profiles': ['defaultdict', []],
     'ptp_subject_profiles': ['defaultdict', []],
     'run_rows': [],
     'std_heatmap_variants_by_condition': ['dict', []],
     'ptp_heatmap_variants_by_condition': ['dict', []],
     'std_epochs_by_condition': ['dict', []],
     'ptp_epochs_by_condition': ['dict', []],
     'std_channels_by_condition': ['dict', []],
     'ptp_channels_by_condition': ['dict', []],
     'std_topomap_by_condition': ['dict', []],
     'ptp_topomap_by_condition': ['dict', []],
     'psd_topomap_by_condition': ['dict', []],
     'ecg_topomap_by_condition': ['dict', []],
     'eog_topomap_by_condition': ['dict', []],
     'std_topomap_count_by_condition': ['dict', []],
     'ptp_topomap_count_by_condition': ['dict', []],
     'psd_topomap_count_by_condition': ['dict', []],
     'ecg_topomap_count_by_condition': ['dict', []],
     'eog_topomap_count_by_condition': ['dict', []],
     'sources': []},
}


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_the_combined_view_holds_exactly_what_it_held(case):
    assert _canonical(_combine_accumulators(CASES[case]())) == EXPECTED[case]


def test_every_case_is_pinned():
    assert set(CASES) == set(EXPECTED)


def test_the_given_accumulators_are_left_as_they_were():
    given = CASES["both_types_and_eeg"]()
    before = _canonical(given)
    _combine_accumulators(given)
    assert _canonical(given) == before


def test_rows_and_profiles_are_the_types_own_objects():
    given = CASES["both_types_and_eeg"]()
    combined = _combine_accumulators(given)
    mag, grad = given["mag"], given["grad"]
    assert all(a is b for a, b in zip(combined.run_rows, mag.run_rows + grad.run_rows))
    assert combined.std_window_profiles[0] is mag.std_window_profiles[0]
    assert combined.ptp_subject_profiles["sub-shared"][1] is grad.ptp_subject_profiles["sub-shared"][0]
    assert combined.psd_profiles_by_condition["rest"][1] is grad.psd_profiles_by_condition["rest"][0]
    # One type with muscle scores: its stored profile, not a copy.
    one = CASES["grad_with_an_empty_mag"]()
    assert _combine_accumulators(one).muscle_profile is one["grad"].muscle_profile
    assert isinstance(_combine_accumulators(one).module_present, Counter)


def test_without_a_mag_accumulator_the_run_rows_are_not_found():
    given = CASES["both_types_and_eeg"]()
    del given["mag"]
    with pytest.raises(KeyError, match="mag"):
        _combine_accumulators(given)
