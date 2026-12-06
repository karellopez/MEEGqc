"""Does every stored summary hold what the reports computed, and do the
reports draw it? (roadmap 2.3a, 2.3b)

:func:`compare` reads an analysis folder's summaries and computes the same
quantities the way the reports computed them from the metric files until
2.3b, through that code, kept as the oracle ``report_reference.py``: the
dataset report's accumulation of one recording
(``_update_accumulator_for_loaded_run``) and of the whole dataset (its
heatmap variants and its recording rows), the subject report's mains map
value (``meg_qc.report.measures.mains_ratio``, the subject report's own
reading since M3.3) and the GQI's measures
(``create_summary_report``). What no report computes is checked against a
direct computation from the metric table it comes from (the flagged epochs
of a channel, the highest muscle z-score of each second, the duration).
:func:`compare_reports` then checks what the dataset reports draw now, read
from the summaries (``meg_qc_dataset_plots.accumulators_of``), against the
oracle's accumulators, field by field and tab by tab (Combined too): equal
except the muscle profiles, which are per second by design (checked against
the per-second maxima of the metric tables). Every number must be
bit-identical (NaN equal to NaN): the summaries are made by the same
operations in the same order, and read back exactly
(``meg_qc.summaries.numbers``).

Used by tests/test_summaries.py (synthetic outputs), tests/realdata (the
fixture bundle's outputs) and the verification runs of the plan (golden and
real-size outputs).
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from meg_qc import summaries as S
from meg_qc.outputs.columns import names as column_names
from meg_qc.calculation.metrics.summary_report_GQI import create_summary_report
from meg_qc.outputs import Analysis, read, scan, select
from meg_qc.plotting import meg_qc_dataset_plots as dsp
from meg_qc.report.measures import mains_ratio


def _oracle():
    """``report_reference.py`` beside this file: the reports' computation
    before 2.3b (also when this file runs as a script)."""
    import importlib.util
    import sys
    if "report_reference" not in sys.modules:
        spec = importlib.util.spec_from_file_location("report_reference",
                                                      Path(__file__).with_name("report_reference.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["report_reference"] = module
        spec.loader.exec_module(module)
    return sys.modules["report_reference"]


R = _oracle()


@dataclass
class Tally:
    """How many values were compared, by summary file, and what differed."""

    compared: Counter = field(default_factory=Counter)
    differences: List[str] = field(default_factory=list)

    def same(self, what: str, mine, theirs, where: str) -> None:
        a = np.asarray(mine, dtype=float).reshape(-1)
        b = np.asarray(theirs, dtype=float).reshape(-1)
        self.compared[what] += int(b.size)
        if a.shape != b.shape:
            self.differences.append(f"{where}: {what}: {a.size} values, the report has {b.size}")
        elif not np.array_equal(a, b, equal_nan=True):
            bad = int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))
            self.differences.append(f"{where}: {what}: {bad} of {a.size} values differ")

    def same_text(self, what: str, mine, theirs, where: str) -> None:
        self.compared[what] += 1
        if list(mine) != list(theirs):
            self.differences.append(f"{where}: {what}: {list(mine)[:4]} vs {list(theirs)[:4]}")


def _read(found, numeric=()):
    if found is None:
        return None
    if found.kind == "recording_summary" or found.kind == "dataset_summary_index":
        return read(found)
    table = read(found, verbatim=True)
    return S.numbers(table, [c for c in table.columns if c in numeric or c.startswith("epoch_")])


_CHANNEL_NUMBERS = [c for c in column_names("channel_summary") if c not in ("name", "type", "lobe", "units")]
_EPOCH_NUMBERS = [c for c in column_names("epoch_summary") if c not in ("type", "units")]
_ROW_NUMBERS = list(S.TYPE_SCALARS) + [c for c in S.RECORDING_SCALARS if c.startswith("head_")]
_ROW_TEXTS = [c for c in S.RECORDING_SCALARS if not c.startswith("head_")]


def _one(inventory, kind, recording):
    found = select(inventory, kind, recording=recording)
    return found[0] if found else None


def _payload_by_name(payload) -> Dict[str, tuple]:
    z = payload.layout.z
    return {str(n): (payload.layout.x[i], payload.layout.y[i], z[i] if z is not None else np.nan,
                     payload.values[i], payload.recordings[i] if payload.recordings is not None else np.nan)
            for i, n in enumerate(payload.layout.names)}


_TOPOMAPS = (("std_topomap_by_condition", "std_median"), ("ptp_topomap_by_condition", "ptp_q95"),
             ("psd_topomap_by_condition", "mains_ratio"), ("ecg_topomap_by_condition", "ecg_abs_r"),
             ("eog_topomap_by_condition", "eog_abs_r"))
_POOLED = (("std_dist_mean_by_condition", "std_mean"), ("std_dist_upper_by_condition", "std_q95"),
           ("std_dist_by_condition", "std_median"), ("ptp_dist_by_condition", "ptp_q95"),
           ("ptp_dist_mean_by_condition", "ptp_mean"), ("ptp_dist_upper_by_condition", "ptp_q99"),
           ("psd_ratio_by_condition", "mains_ratio"), ("psd_harmonics_ratio_by_condition", "mains_harmonics_ratio"),
           ("ecg_corr_by_condition", "ecg_abs_r"), ("eog_corr_by_condition", "eog_abs_r"))


def _recording(tally: Tally, inventory, record) -> None:
    """One recording's ChannelSummary, EpochSummary, MuscleProfile and Summary
    against the dataset report's accumulation of that recording alone, the
    subject report and the GQI."""
    rec = record.recording
    where = rec.stem
    channel = _read(_one(inventory, "channel_summary", rec), _CHANNEL_NUMBERS)
    epoch = _read(_one(inventory, "epoch_summary", rec), _EPOCH_NUMBERS)
    muscle = _read(_one(inventory, "muscle_profile", rec), ("second", "zscore_max"))
    psd = _read(_one(inventory, "psd_profile", rec), [c for c in column_names("psd_profile") if c != "type"])
    summary = _read(_one(inventory, "recording_summary", rec))
    if summary is None:
        tally.differences.append(f"{where}: no Summary")
        return
    acc_by_type = {t: R.ChTypeAccumulator() for t in S.CH_TYPES}
    loaded = S.read_recording_tables(record)
    R._update_accumulator_for_loaded_run(acc_by_type, record, loaded)
    condition = S.condition_of(record.meta)
    for ch_type, acc in acc_by_type.items():
        if acc.run_count == 0:
            if ch_type in summary["channel_types"]:
                tally.differences.append(f"{where}: {ch_type} in the Summary, not in the report")
            continue
        part = channel[channel["type"] == ch_type] if channel is not None else pd.DataFrame()
        names = part["name"].astype(str).tolist() if not part.empty else []
        by_name = {n: i for i, n in enumerate(names)}
        # Per channel, with every channel the report placed (NaN too).
        for attribute, column in _TOPOMAPS:
            payload = getattr(acc, attribute).get(condition)
            if payload is None:
                continue
            theirs = _payload_by_name(payload)
            tally.same_text("channel_summary.name", sorted(theirs), sorted(set(theirs) & set(names)), where)
            rows = [by_name[n] for n in theirs if n in by_name]
            got = part.iloc[rows]
            tally.same(f"channel_summary.{column}", got[column], [v[3] for v in theirs.values()], where)
            for i, axis in enumerate("xyz"):
                tally.same(f"channel_summary.{axis}", got[axis], [v[i] for v in theirs.values()], where)
        # The pooled lists: the channels' finite values, in the tables' order.
        for attribute, column in _POOLED:
            theirs = getattr(acc, attribute).get(condition, [])
            if column in part and (theirs or part[column].notna().any()):
                tally.same(f"channel_summary.{column}", S.finite_values(part[column]), theirs, where)
        # The epoch profiles.
        for prefix, profiles in (("std", acc.std_window_profiles), ("ptp", acc.ptp_window_profiles)):
            for profile in profiles:
                rows = epoch[epoch["type"] == ch_type].iloc[:len(profile["q50"])]
                for name in ("q05", "q25", "q50", "q75", "q95", "mean", "top5"):
                    tally.same(f"epoch_summary.{prefix}_{name}", rows[f"{prefix}_{name}"], profile[name], where)
        # The PSD profile over channels, per frequency.
        for profile in acc.psd_profiles:
            rows = psd[psd["type"] == ch_type] if psd is not None else pd.DataFrame(columns=column_names("psd_profile"))
            tally.same("psd_profile.frequency", rows["frequency"], profile["freqs"], where)
            for name in S.PROFILE_FIELDS:
                tally.same(f"psd_profile.{name}", rows[name], profile[name], where)
        # Which metrics have values of the type: what the report counted.
        tally.same_text("recording_summary.metrics", summary["channel_types"][ch_type]["metrics"],
                        [m for m, module in zip(S.METRICS, dsp.MODULES) if acc.module_present.get(module)],
                        where)
        # The recording's row: what distributions and rankings read.
        (row,) = acc.run_rows
        mine = summary["channel_types"][ch_type]
        values = summary["recording_values"]
        tally.same("recording_summary", [mine[c] if mine[c] is not None else np.nan for c in S.TYPE_SCALARS],
                   [getattr(row, c) for c in S.TYPE_SCALARS], where)
        tally.same("recording_summary", [values[c] if values[c] is not None else np.nan
                                         for c in S.RECORDING_SCALARS if c.startswith("head_")],
                   [getattr(row, c) for c in S.RECORDING_SCALARS if c.startswith("head_")], where)
        tally.same_text("recording_summary", [values[c] for c in _ROW_TEXTS], [getattr(row, c) for c in _ROW_TEXTS],
                        where)
        if acc.muscle_mean_by_condition.get(condition):
            tally.same("recording_summary.muscle", [mine["muscle_mean"], mine["muscle_p95"]],
                       [acc.muscle_mean_by_condition[condition][0], acc.muscle_scalar_by_condition[condition][0]],
                       where)
        # The subject report's mains map value.
        if "PSDs" in record.found and not part.empty and record.found["PSDs"].kind == "psd_per_channel":
            got = mains_ratio(read(record.found["PSDs"]), ch_type)
            if got is not None:
                names_psd, ratio = got
                tally.same("channel_summary.mains_peak_ratio",
                           part.set_index("name").loc[names_psd, "mains_peak_ratio"], ratio, where)
        # Flagged epochs: computed from the metric's tables directly.
        for prefix, metric in (("std", "STD"), ("ptp", "PtP")):
            for flag, word in (("noisy", "Noisy"), ("flat", "Flat")):
                found = record.found.get(f"{word}EpochsOn{metric}Base{ch_type.capitalize()}")
                if found is None:
                    continue
                table = pd.read_csv(found.path, sep="\t", index_col=0, dtype=str)
                epochs = [c for c in table.columns if c.isdigit()]
                body = table.loc[[n for n in table.index if n in by_name], epochs] == "True"
                tally.same(f"channel_summary.{prefix}_{flag}_epochs_percent",
                           part.set_index("name").loc[list(body.index), f"{prefix}_{flag}_epochs_percent"],
                           100.0 * body.sum(axis=1) / len(epochs), where)
                rows = epoch[epoch["type"] == ch_type]
                tally.same(f"epoch_summary.{prefix}_{flag}_channels_percent",
                           rows[f"{prefix}_{flag}_channels_percent"],
                           pd.to_numeric(table.loc[f"% {flag} channels", epochs]), where)
    # Each epoch's onset, from the event summary.
    events = record.files.get("EventSummary")
    if events is not None and epoch is not None:
        onsets = read(events).get("epoch_onset_times_s") or []
        for ch_type in epoch["type"].unique():
            rows = epoch[epoch["type"] == ch_type]
            expected = [onsets[int(e)] if e == e and int(e) < len(onsets) else np.nan for e in rows["epoch"]]
            tally.same("epoch_summary.onset", rows["onset"], expected, where)
    # The GQI's measures, from the GQI's own code.
    simple = record.files.get("SimpleMetrics")
    if simple is not None:
        theirs = create_summary_report(simple)["GQI_metrics"]
        tally.same("recording_summary.gqi_measures",
                   [np.nan if summary["gqi_measures"][k] is None else summary["gqi_measures"][k] for k in theirs],
                   [np.nan if v is None else v for v in theirs.values()], where)
    # The muscle profile: the highest z-score of each second, grouped by
    # pandas, of the scores as the reports read them (their parser, which is
    # off in the last place for some numbers: meg_qc.summaries.numbers).
    if "Muscle" in record.found:
        table = pd.read_csv(record.found["Muscle"].path, sep="\t", usecols=["data_times", "scores_muscle"],
                            dtype=str).apply(pd.to_numeric, errors="coerce")
        scored = table.dropna()
        if not scored.empty:
            maxima = scored.groupby(np.floor(scored["data_times"]).astype(int))["scores_muscle"].max()
            full = maxima.reindex(range(int(np.floor(table["data_times"].min())),
                                        int(np.floor(table["data_times"].max())) + 1))
            tally.same("muscle_profile.second", muscle["second"], full.index, where)
            tally.same("muscle_profile.zscore_max", muscle["zscore_max"], full.to_numpy(), where)
            times = table["data_times"].dropna().to_numpy()
            tally.same("recording_summary.duration_s", [summary["duration_s"]],
                       [round(times.size * float(np.median(np.diff(times))), 6)], where)
    # The references' events, from their tables' first rows.
    for metric in ("ECG", "EOG"):
        found = record.found.get(f"{metric}channel")
        if found is None:
            continue
        first = pd.read_csv(found.path, sep="\t", nrows=1, dtype=str, keep_default_na=False).iloc[0]
        block = summary[metric.lower()]
        tally.same(f"recording_summary.{metric.lower()}",
                   [np.nan if block[k] is None else block[k] for k in ("n_events", "events_rate_per_min")],
                   [float(first[k]) if first.get(k, "") else np.nan for k in ("n_events", "events_rate_per_min")],
                   where)


def _dataset(tally: Tally, inventory, records, modality) -> None:
    """A modality's dataset summaries against the dataset report's
    accumulation of every recording."""
    acc_by_type = R.accumulators_from_tables({S.record_key(r.recording): r for r in records})
    index = select(inventory, "dataset_summary_index", modality=modality)
    if not index:
        tally.differences.append(f"{modality}: no dataset summary index")
        return
    content = read(index[0])
    tally.same_text("dataset_summary_index.recordings", [r["recording"] for r in content["recordings"]],
                    [r.recording.stem for r in records], modality)
    recordings = _read(select(inventory, "dataset_recordings", modality=modality)[0],
                       _ROW_NUMBERS + ["n_channels", "std_n_epochs", "ptp_n_epochs", "duration_s"])
    channels_found = select(inventory, "dataset_channels", modality=modality)
    channels = _read(channels_found[0], [c for c in column_names("dataset_channels")
                                         if c not in ("task", "type", "name", "units")]) if channels_found else None
    for ch_type, acc in acc_by_type.items():
        if acc.run_count == 0:
            continue
        frame = dsp._run_rows_dataframe(acc.run_rows)
        mine = recordings[recordings["channel_type"] == ch_type]
        tally.same_text("dataset_recordings.run_key", mine["run_key"], frame["run_key"], modality)
        for column in _ROW_NUMBERS:
            tally.same(f"dataset_recordings.{column}", mine[column], frame[column], modality)
        for column in _ROW_TEXTS + ["subject", "session", "task", "run", "condition_label"]:
            # A table cell is n/a where the report holds an empty text.
            tally.same_text(f"dataset_recordings.{column}", mine[column].astype(str),
                            frame[column].astype(str).replace("", "n/a"), modality)
        # The dataset topographies (means over recordings, channel by name).
        for attribute, value in _TOPOMAPS:
            for condition, payload in getattr(acc, attribute).items():
                task = condition if condition != "all recordings" else "n/a"
                part = channels[(channels["type"] == ch_type) & (channels["task"] == task)]
                theirs = _payload_by_name(payload)
                # Exactly the channels the report's topography has, no more.
                tally.same_text(f"dataset_channels.{value} (channels)",
                                sorted(part[part[f"{value}_recordings"].notna()]["name"]), sorted(theirs), modality)
                got = part.set_index("name").loc[list(theirs)]
                tally.same(f"dataset_channels.{value}_mean", got[f"{value}_mean"], [v[3] for v in theirs.values()],
                           modality)
                tally.same(f"dataset_channels.{value}_recordings", got[f"{value}_recordings"],
                           [v[4] for v in theirs.values()], modality)
                if attribute == "std_topomap_by_condition":
                    for i, axis in enumerate("xyz"):
                        tally.same(f"dataset_channels.{axis}", got[axis], [v[i] for v in theirs.values()], modality)
        # The heatmaps: the report's variants of the recordings' matrices.
        for prefix, matrix in (("std", "STDs"), ("ptp", "PtPsManual")):
            variants = R._heatmap_variants_by_condition_from_acc(
                getattr(acc, f"{prefix}_heatmap_runs_by_condition"), getattr(acc, f"{prefix}_heatmap_by_condition"),
                getattr(acc, f"{prefix}_heatmap_sum_by_condition"), getattr(acc, f"{prefix}_heatmap_count_by_condition"),
                getattr(acc, f"{prefix}_heatmap_upper_by_condition"))
            for condition, by_variant in variants.items():
                task = "" if condition == "all recordings" else condition
                found = select(inventory, "dataset_matrix", modality=modality, task=task, matrix=matrix)
                if not found:
                    tally.differences.append(f"{modality}: no {matrix} matrix of {condition}")
                    continue
                table = _read(found[0])
                names = getattr(acc, f"{prefix}_channels_by_condition")[condition]
                for statistic, variant in (("median", "Median"), ("mean", "Mean"), ("q95", "Upper tail")):
                    rows = table[(table["type"] == ch_type) & (table["statistic"] == statistic)]
                    tally.same_text("dataset_matrix.name", rows["name"], names, modality)
                    expected = by_variant[variant]
                    got = rows[[f"epoch_{e}" for e in range(expected.shape[1])]].to_numpy(dtype=float)
                    tally.same(f"dataset_matrix.{statistic}", got, expected, modality)
    # The muscle profile over recordings: the report's quantiles of the
    # recordings' per-second profiles (aligned by second, not by sample).
    muscle_found = select(inventory, "dataset_muscle_profile", modality=modality)
    profiles = {}
    for record in records:
        found = _one(inventory, "muscle_profile", record.recording)
        if found is not None:
            table = _read(found, ("second", "zscore_max"))
            profiles[record.recording.stem] = (record, table)
    if profiles:
        table = _read(muscle_found[0], ["second", "recordings", "q05", "q25", "q50", "q75", "q95"])
        everything = [t["zscore_max"].to_numpy(dtype=float) for _r, t in profiles.values()]
        theirs = S.muscle_quantiles(everything)
        rows = table[table["scope"] == "dataset"]
        for label in ("q05", "q25", "q50", "q75", "q95"):
            tally.same(f"dataset_muscle_profile.{label}", rows[label], theirs[label], modality)


#: What a tab draws, as lists of numbers per task: compared list by list.
_POOLED_LISTS = ("std_dist_by_condition", "std_dist_mean_by_condition", "std_dist_upper_by_condition",
                 "ptp_dist_by_condition", "ptp_dist_mean_by_condition", "ptp_dist_upper_by_condition",
                 "psd_ratio_by_condition", "psd_harmonics_ratio_by_condition", "ecg_corr_by_condition",
                 "eog_corr_by_condition", "muscle_scalar_by_condition", "muscle_mean_by_condition")
_PROFILE_LISTS = ("std_window_profiles", "ptp_window_profiles", "psd_profiles")
_PROFILES_BY = ("std_window_profiles_by_condition", "ptp_window_profiles_by_condition",
                "psd_profiles_by_condition", "std_subject_profiles", "ptp_subject_profiles")
_TOPOMAP_FIELDS = ("std_topomap_by_condition", "ptp_topomap_by_condition", "psd_topomap_by_condition",
                   "ecg_topomap_by_condition", "eog_topomap_by_condition")


def _same_profiles(tally: Tally, what: str, mine, theirs, where: str) -> None:
    tally.same_text(f"{what} (count)", [len(mine)], [len(theirs)], where)
    for a, b in zip(mine, theirs):
        tally.same_text(f"{what} (keys)", list(a), list(b), where)
        for key in b:
            tally.same(f"{what}.{key}", a.get(key, []), b[key], where)


def _same_payload(tally: Tally, what: str, mine, theirs, where: str) -> None:
    tally.same_text(f"{what}.names", mine.layout.names, theirs.layout.names, where)
    for axis in ("x", "y"):
        tally.same(f"{what}.{axis}", getattr(mine.layout, axis), getattr(theirs.layout, axis), where)
    tally.same_text(f"{what}.z is None", [mine.layout.z is None], [theirs.layout.z is None], where)
    if theirs.layout.z is not None and mine.layout.z is not None:
        tally.same(f"{what}.z", mine.layout.z, theirs.layout.z, where)
    tally.same(f"{what}.values", mine.values, theirs.values, where)
    tally.same(f"{what}.recordings", mine.recordings, theirs.recordings, where)


def _same_tab(tally: Tally, mine, theirs, where: str) -> None:
    """One tab's accumulator read from the summaries against the oracle's."""
    tally.same_text("tab.subjects", sorted(mine.subjects), sorted(theirs.subjects), where)
    tally.same("tab.run_count", [mine.run_count], [theirs.run_count], where)
    for attribute in ("runs_by_condition", "module_present", "module_missing"):
        tally.same_text(f"tab.{attribute}", sorted(getattr(mine, attribute).items()),
                        sorted(getattr(theirs, attribute).items()), where)
    for attribute in _POOLED_LISTS:
        a, b = getattr(mine, attribute), getattr(theirs, attribute)
        tally.same_text(f"tab.{attribute} (tasks)", list(a), list(b), where)
        for condition in b:
            tally.same(f"tab.{attribute}", a.get(condition, []), b[condition], where)
    for attribute in _PROFILE_LISTS:
        _same_profiles(tally, f"tab.{attribute}", getattr(mine, attribute), getattr(theirs, attribute), where)
    for attribute in _PROFILES_BY:
        a, b = getattr(mine, attribute), getattr(theirs, attribute)
        tally.same_text(f"tab.{attribute} (keys)", list(a), list(b), where)
        for key in b:
            _same_profiles(tally, f"tab.{attribute}", a.get(key, []), b[key], where)
    for attribute in _TOPOMAP_FIELDS:
        a, b = getattr(mine, attribute), getattr(theirs, attribute)
        tally.same_text(f"tab.{attribute} (tasks)", list(a), list(b), where)
        for condition in b:
            if condition in a:
                _same_payload(tally, f"tab.{attribute}", a[condition], b[condition], where)
        counts = attribute.replace("_topomap_by_condition", "_topomap_count_by_condition")
        for condition, values in getattr(theirs, counts).items():
            tally.same(f"tab.{counts}", getattr(mine, counts).get(condition, []), values, where)
    for prefix in ("std", "ptp"):
        theirs_variants = R._heatmap_variants_by_condition_from_acc(
            getattr(theirs, f"{prefix}_heatmap_runs_by_condition"), getattr(theirs, f"{prefix}_heatmap_by_condition"),
            getattr(theirs, f"{prefix}_heatmap_sum_by_condition"),
            getattr(theirs, f"{prefix}_heatmap_count_by_condition"),
            getattr(theirs, f"{prefix}_heatmap_upper_by_condition"))
        mine_variants = getattr(mine, f"{prefix}_heatmap_variants_by_condition")
        tally.same_text(f"tab.{prefix}_heatmap (tasks)", sorted(mine_variants), sorted(theirs_variants), where)
        for condition, variants in theirs_variants.items():
            for label, matrix in variants.items():
                tally.same(f"tab.{prefix}_heatmap.{label}", mine_variants.get(condition, {}).get(label, []),
                           matrix, where)
                tally.same_text(f"tab.{prefix}_heatmap.{label} (shape)",
                                [np.shape(mine_variants.get(condition, {}).get(label, []))], [np.shape(matrix)],
                                where)
        a, b = getattr(mine, f"{prefix}_channels_by_condition"), getattr(theirs, f"{prefix}_channels_by_condition")
        for condition in b:
            tally.same_text(f"tab.{prefix}_channels", a.get(condition, []), b[condition], where)
        # The epoch counts the heatmaps' notes name.
        runs = getattr(theirs, f"{prefix}_heatmap_runs_by_condition")
        epochs = getattr(mine, f"{prefix}_epochs_by_condition")
        tally.same_text(f"tab.{prefix}_epochs (tasks)", sorted(epochs), sorted(runs), where)
        for condition, matrices in runs.items():
            tally.same_text(f"tab.{prefix}_epochs", sorted(epochs.get(condition, {}).values()),
                            sorted(int(np.asarray(m).shape[1]) for m in matrices), where)
    frame = dsp._run_rows_dataframe(mine.run_rows)
    theirs_frame = dsp._run_rows_dataframe(theirs.run_rows)
    tally.same_text("tab.run_rows (columns)", list(frame.columns), list(theirs_frame.columns), where)
    for column in theirs_frame.columns:
        if pd.api.types.is_float_dtype(theirs_frame[column]):
            tally.same(f"tab.run_rows.{column}", frame[column], theirs_frame[column], where)
        else:
            tally.same_text(f"tab.run_rows.{column}", frame[column].astype(str), theirs_frame[column].astype(str),
                            where)


def _muscle_by_second(tally: Tally, acc, members, where: str) -> None:
    """The muscle profiles drawn: each second's quantiles over the
    recordings of their highest z-score in that second, recomputed from the
    metric tables (``members``: (task, first second, maxima) of each)."""
    expected = S.muscle_profile_quantiles([(first, maxima) for _task, first, maxima in members])
    got = acc.muscle_profile
    tally.same_text("muscle.profile is None", [got is None], [expected is None], where)
    if expected is not None and got is not None:
        for key in ("x", "q05", "q25", "q50", "q75", "q95"):
            tally.same(f"muscle.profile.{key}", got[key], expected[key], where)
    for condition in {task for task, _first, _maxima in members}:
        expected = S.muscle_profile_quantiles([(f, m) for t, f, m in members if t == condition])
        got = acc.muscle_profile_by_condition.get(condition)
        tally.same_text("muscle.by_task is None", [got is None], [expected is None], where)
        if expected is not None and got is not None:
            for key in ("x", "q05", "q50", "q95"):
                tally.same(f"muscle.by_task.{key}", got[key], expected[key], where)
    got = [maxima for _first, maxima in acc.muscle_seconds]
    tally.same("muscle.seconds", np.concatenate(got) if got else [],
               np.concatenate([m for _t, _f, m in members]) if members else [], where)


def compare_reports(analysis: Analysis, tally: Tally = None) -> Tally:
    """What the dataset reports draw, read from ``analysis``'s summaries
    (``accumulators_of``, then ``_combine_accumulators``), against what they
    drew until 2.3b from the metric tables (the oracle), for every tab."""
    tally = Tally() if tally is None else tally
    inventory = scan(analysis)
    records = S.run_records(inventory)
    mine, _provenance = dsp.accumulators_of(analysis)
    with S._quiet():  # the oracle's NaN of an all-NaN slice, as the reports had it
        theirs = R.accumulators_from_tables(records)
    with S._quiet():
        if theirs["mag"].run_count or theirs["grad"].run_count:
            _same_tab(tally, dsp._combine_accumulators(mine), R._combine_accumulators(theirs), "tab Combined")
        for ch_type in S.CH_TYPES:
            if theirs[ch_type].run_count or mine[ch_type].run_count:
                _same_tab(tally, mine[ch_type], theirs[ch_type], f"tab {ch_type}")
    # The muscle profiles, per second (2.3b), from the Muscle tables directly.
    by_type = {t: [] for t in S.CH_TYPES}
    for key in sorted(records):
        record = records[key]
        if "Muscle" not in record.found:
            continue
        tables = S.read_recording_tables(record)
        seconds = tables.muscle_seconds
        allowed = S.TYPES_OF.get(record.recording.modality, S.CH_TYPES)
        if seconds is not None and seconds.ch_type in tables.muscle_data and seconds.ch_type in allowed:
            by_type[seconds.ch_type].append((S.condition_of(record.meta), seconds.first, seconds.maxima))
    for ch_type, members in by_type.items():
        if members or mine[ch_type].muscle_seconds:
            _muscle_by_second(tally, mine[ch_type], members, f"tab {ch_type}")
    return tally


def compare(analysis: Analysis) -> Tally:
    """Every recording's and modality's summaries of ``analysis`` against
    the reports' own computations; ``Tally.differences`` empty when equal."""
    tally = Tally()
    inventory = scan(analysis)
    records = S.run_records(inventory)
    with S._quiet():  # the oracle's NaN of an all-NaN slice, as the reports had it
        for key in sorted(records):
            _recording(tally, inventory, records[key])
        for modality in ("meg", "eeg"):
            mine = [records[k] for k in sorted(records) if records[k].recording.modality == modality]
            if mine:
                _dataset(tally, inventory, mine, modality)
    compare_reports(analysis, tally)
    return tally


def check_calculation(root, name: str, kinds=("channel_summary", "epoch_summary", "recording_summary")) -> Tally:
    """After a calculation into the MEEGqc folder ``root``: every recording
    has its summaries (``kinds``), each modality its dataset summaries, up to
    date, and every number in them is what the reports compute."""
    from meg_qc.outputs import analyses_in

    (analysis,) = analyses_in(root)
    inventory = scan(analysis)
    records = S.run_records(inventory)
    assert records, f"{name}: no recording's results"
    for record in records.values():
        have = {f.kind for f in select(inventory, recording=record.recording)}
        assert set(kinds) <= have, f"{name}: {record.recording.stem} lacks {set(kinds) - have}"
    for modality in {r.recording.modality for r in records.values()}:
        assert select(inventory, "dataset_summary_index", modality=modality), f"{name}: no {modality} index"
        assert S.dataset_stale(inventory, modality) is None, name
    # What computed each recording: this version, and the settings snapshot
    # the run wrote (the newest that lists the recording's raw file).
    import hashlib
    import meg_qc
    from meg_qc.outputs import newest_first, recording_from_raw
    listings = newest_first(select(inventory, "used_settings_recordings"))
    snapshots = {f.param("stamp"): f for f in select(inventory, "used_settings")}
    for found in select(inventory, "recording_summary"):
        summary = read(found)
        listing = next(f for f in listings if any(
            recording_from_raw(raw, found.recording.modality).stem == found.recording.stem
            for raws in read(f).values() for raw in raws))
        expected = hashlib.sha256(Path(snapshots[listing.param("stamp")].path).read_bytes()).hexdigest()
        assert summary["settings_sha256"] == expected, f"{name}: {found.relpath}"
        assert summary["meegqc_version"] == meg_qc.__version__ == summary["summarized_by"], name
    tally = compare(analysis)
    assert tally.differences == [], f"{name}: {tally.differences[:5]}"
    return tally


def main(argv=None) -> int:
    import argparse
    from meg_qc.outputs import analyses_in

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folders", nargs="+")
    args = parser.parse_args(argv)
    status = 0
    for folder in args.folders:
        for analysis in analyses_in(folder):
            tally = compare(analysis)
            print(json.dumps({"analysis": str(analysis.root), "compared": dict(sorted(tally.compared.items())),
                              "total": sum(tally.compared.values()), "differences": tally.differences}, indent=1))
            status |= bool(tally.differences)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
