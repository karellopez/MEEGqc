"""The dataset report's values read back from its page and compared with the files the calculation stored, read
here with pandas and json alone (never the report's own reading code): the tests' and the real-data runs' values
checker of the dataset report (M3.3c2).

    check(report, analysis_folder, modality) -> {"checks": {what: count}, "failures": [...]}
    python dataset_values.py REPORT.html ANALYSIS_FOLDER MODALITY   (prints that as JSON)

Checks, for every channel type and task the report shows:
* the distributions: the recordings' values are DatasetRecordings' columns (x100 for the mains share), the
  channels' are the recordings' ChannelSummary columns, the epochs' their EpochSummary columns, by task;
* what the thresholds flag: each recording's shares are its SimpleMetrics' (percent of noisy and flat channels;
  the noisy and flat epochs counted over its epochs; the noise share summed over the noise peaks; the channels above
  the correlation threshold) and, where a GQI table holds the recording, equal to the table's columns;
* the GQI figure: each attempt's table, recording by recording;
* the channel x epoch maps: Dataset{STDs,PtPsManual}'s median, mean and q95 rows of the task, channel by channel;
* the maps (boxes view): DatasetChannels' <value>_mean of the task (x100 for the mains share);
* the muscle envelope: DatasetMuscleProfile's quantiles of the task;
* the drift (3.3c2o: the summaries do not gather it): each recording's median drift and share of drifting channels
  from its SimpleMetrics DRIFT block, every channel's drift from its Drift table, the map's value of a channel the
  mean of its drift over the task's recordings, all in the display units (fT, fT/cm, µV).
"""
from __future__ import annotations

import base64
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

done, failures = Counter(), []
SCALE = {"mains_ratio": 100.0, "mains_harmonics_ratio": 100.0}


def dec(value):
    if isinstance(value, dict) and "bdata" in value:
        kind = {"f8": "<f8", "f4": "<f4", "i4": "<i4", "i2": "<i2", "u1": "u1", "u2": "<u2"}[value["dtype"]]
        return np.frombuffer(base64.b64decode(value["bdata"]), dtype=kind).astype(float)
    return np.asarray(value, dtype=float)


def fail(where, what):
    failures.append(f"{where}: {what}")


def same(where, what, a, b, rtol=1e-9):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    done[what] += 1
    if a.shape != b.shape:
        fail(where, f"{what}: shape {a.shape} vs {b.shape}")
    elif not np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True):
        fail(where, f"{what}: {int(np.sum(~np.isclose(a, b, rtol=rtol, atol=0, equal_nan=True)))} of {a.size} differ")


def page(path):
    t = Path(path).read_text()
    specs = {m.group(1): json.loads(m.group(2).replace("<\\/", "</"))
             for m in re.finditer(r'<script type="application/json" id="s-(\d+)">(.*?)</script>', t, re.S)}
    meta = json.loads(re.search(r'<script type="application/json" id="report-meta">(.*?)</script>', t, re.S)
                      .group(1).replace("<\\/", "</"))
    cards = {}
    for m in re.finditer(r'<article class="card" id="card-([^"]+)"(.*?)</article>', t, re.S):
        keys = []
        for k in re.finditer(r'<div class="key"([^>]*)>(.*?)(?=<div class="key"|<details|<div class="resize-grip")',
                             m.group(2), re.S):
            attrs = dict(re.findall(r'data-([a-z]+)="([^"]*)"', k.group(1)))
            views = {v: re.findall(r'data-spec="(\d+)"', cell)
                     for v, cell in re.findall(r'data-v="([^"]+)"[^>]*>(.*?)(?=<div class="vplot|$)', k.group(2), re.S)}
            keys.append((attrs, views, k.group(2)))
        cards[m.group(1)] = keys
    return specs, cards, meta


class Data:
    def __init__(self, folder, modality):
        calc = Path(folder) / "calculation"
        self.rec = pd.read_csv(calc / f"desc-DatasetRecordings_{modality}.tsv", sep="\t", dtype={"session": str,
                                                                                                   "run": str})
        self.chan = pd.read_csv(calc / f"desc-DatasetChannels_{modality}.tsv", sep="\t")
        mp = calc / f"desc-DatasetMuscleProfile_{modality}.tsv"
        self.muscle = pd.read_csv(mp, sep="\t") if mp.exists() else None
        self.folder, self.modality = Path(folder), modality
        self.files = {}
        for f in calc.rglob(f"*_{modality}.*"):
            m = re.match(r"(.*)_desc-(ChannelSummary|EpochSummary|SimpleMetrics|Summary|Drift)_" + modality, f.name)
            if m:
                self.files[(m.group(1), m.group(2))] = f
        self.gqi = {}
        for f in sorted(self.folder.glob(f"summary_reports/group_metrics/{modality}/desc-GlobalQualityIndexAttempt*_"
                                         f"{modality}.tsv")):
            n = re.search(r"Attempt(\d+)", f.name).group(1)
            self.gqi[n] = pd.read_csv(f, sep="\t", dtype={"task": str, "session": str, "subject": str})

    def task_of(self, key):
        row = self.rec[self.rec["run_key"] == key].iloc[0]
        return str(row["condition_label"])

    def keys(self, task, ch_type):
        part = self.rec[(self.rec["channel_type"] == ch_type)]
        if task != "all":
            part = part[part["condition_label"].astype(str) == task]
        return part["run_key"].tolist()

    def table(self, key, kind):
        f = self.files.get((key, kind))
        return None if f is None else pd.read_csv(f, sep="\t") if f.suffix == ".tsv" else json.load(open(f))


def check_dist(where, s, data, ch_type, column_of):
    """Every group of every set against its values from the files (order-free: sorted)."""
    for st in s["sets"]:
        col = column_of(st["label"])
        if col is None:
            continue
        for g in st["groups"]:
            got = np.sort(dec(g["values"]))
            want = np.sort(col(g["label"]))
            same(where + f" [{st['label']} / {g['label']}]", "distribution group", got, want)


def rec_values(data, ch_type, column):
    def get(task):
        part = data.rec[(data.rec["channel_type"] == ch_type) & (data.rec["condition_label"].astype(str) == task)]
        return pd.to_numeric(part[column], errors="coerce").to_numpy(float) * SCALE.get(column, 1.0)
    return get


def chan_values(data, ch_type, column):
    def get(task):
        out = []
        for key in data.keys(task, ch_type):
            t = data.table(key, "ChannelSummary")
            if t is not None and column in t:
                out.append(pd.to_numeric(t[t["type"] == ch_type][column], errors="coerce").to_numpy(float)
                           * SCALE.get(column, 1.0))
        return np.concatenate(out) if out else np.array([])
    return get


def epoch_values(data, ch_type, column):
    def get(task):
        out = []
        for key in data.keys(task, ch_type):
            t = data.table(key, "EpochSummary")
            if t is not None and column in t:
                out.append(pd.to_numeric(t[t["type"] == ch_type][column], errors="coerce").to_numpy(float))
        return np.concatenate(out) if out else np.array([])
    return get


def _number(value) -> float:
    """A stored value as a float (a value never stored, None, is NaN)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def simple_flag(data, ch_type, flag):
    """A recording's flag from its SimpleMetrics, read with json alone."""
    def one(key):
        sm = data.table(key, "SimpleMetrics") or {}
        su = data.table(key, "Summary") or {}
        blk, whole, ep = ("STD", "STD_all_time_series", "STD_epoch") if flag.startswith("std") else \
            ("PTP_MANUAL", "ptp_manual_all", "ptp_manual_epoch")
        if flag.endswith("_ch"):
            d = ((sm.get(blk) or {}).get(whole) or {}).get(ch_type) or {}
            return _number(d.get("percent_of_noisy_ch" if "noisy" in flag else "percent_of_flat_ch"))
        if flag.endswith("_ep"):
            d = ((sm.get(blk) or {}).get(ep) or {}).get(ch_type) or {}
            det = d.get("details") or []
            n = d.get("total_num_noisy_ep" if "noisy" in flag else "total_num_flat_ep")
            if n is None:  # the counts the GQI makes when the totals are not stored: the epochs marked
                n = sum(1 for e in det if e.get("epoch_too_noisy" if "noisy" in flag else "epoch_too_flat") is True)
            return 100.0 * _number(n) / len(det) if det else np.nan
        if flag == "psd_noise":
            det = ((((sm.get("PSD") or {}).get("PSD_global") or {}).get(ch_type)) or {}).get("details") or {}
            return float(sum(_number(v.get("percent_of_this_noise_ampl_relative_to_all_signal_global", 0))
                             for v in det.values())) if det else np.nan
        if flag in ("ecg_high", "eog_high"):
            key_ = "ECG" if flag == "ecg_high" else "EOG"
            ranked = ((sm.get(key_) or {}).get(f"all_channels_ranked_by_{key_}_contamination_level") or {}).get(ch_type)
            # a type whose every channel is flat at the events holds a sentence, no ranking (step C2)
            det = (ranked.get("details") or {}) if isinstance(ranked, dict) else {}
            thr = _number((su.get("gqi_measures") or {}).get("correlation_threshold", 0.8))
            return 100.0 * sum(1 for v in det.values() if abs(v[0]) > thr) / len(det) if det else np.nan
        mus = su.get("muscle") or {}
        if flag == "muscle_events":
            return _number(mus.get("n_events")) if mus.get("channel_type") == ch_type else np.nan
        if flag == "muscle_rate":
            return 60.0 * _number(mus.get("n_events")) / _number(mus.get("seconds")) \
                if mus.get("channel_type") == ch_type else np.nan
        return _number((su.get("recording_values") or {}).get("head_fd_percent"))

    def get(task):
        return np.array([one(k) for k in data.keys(task, ch_type)], dtype=float)
    return get


FLAG_OF = {"Noisy channels by STD": "std_noisy_ch", "Flat channels by STD": "std_flat_ch",
           "Noisy epochs by STD": "std_noisy_ep", "Flat epochs by STD": "std_flat_ep",
           "Noisy channels by PtP": "ptp_noisy_ch", "Flat channels by PtP": "ptp_flat_ch",
           "Noisy epochs by PtP": "ptp_noisy_ep", "Flat epochs by PtP": "ptp_flat_ep",
           "Spectrum in noise peaks": "psd_noise", "Channels following the heartbeats": "ecg_high",
           "Channels following the blinks": "eog_high", "Muscle events": "muscle_events",
           "Muscle events per minute": "muscle_rate",
           "Seconds above the framewise displacement threshold": "head_fd"}
GQI_COLUMN = {"std_noisy_ch": "STD_ts_noisy_channels_{t}_percentage", "std_flat_ch": "STD_ts_flat_channels_{t}_percentage",
              "ptp_noisy_ch": "PTP_ts_noisy_channels_{t}_percentage", "ptp_flat_ch": "PTP_ts_flat_channels_{t}_percentage",
              "psd_noise": "PSD_noise_{t}_percentage", "ecg_high": "ECG_{t}_high_corr_percentage",
              "eog_high": "EOG_{t}_high_corr_percentage", "muscle_events": "Muscle_events_num"}
REC_COLUMNS = {"Median of the channels": "{f}_median", "Mean of the channels": "{f}_mean",
               "Upper tail of the channels": "{f}_upper_tail", "Mains share, mean of the channels": "mains_ratio",
               "Harmonics share, mean of the channels": "mains_harmonics_ratio",
               "Mean |r| of the channels": "{f}_mean_abs_corr",
               "Upper tail (95th percentile) of the channels' |r|": "{f}_p95_abs_corr",
               "Median over the recording": "muscle_median", "Mean over the recording": "muscle_mean",
               "Upper tail (95th percentile)": "muscle_p95", "Largest displacement (mm)": "head_max_displacement",
               "Mean framewise displacement (mm)": "head_fd_mean", "Largest rotation (degrees)": "head_max_rotation",
               "Fit of the average power spectrum": "aperiodic_exponent",
               "The channels' median": "aperiodic_exponent_median"}
CHAN_COLUMNS = {"Each channel's median over the epochs": "{f}_median", "Each channel's mean over the epochs": "{f}_mean",
                "Each channel's 95th percentile over the epochs": "{f}_q95",
                "Each channel's 99th percentile over the epochs": "{f}_q99", "Each channel's mains share": "mains_ratio",
                "Each channel's harmonics share": "mains_harmonics_ratio", "Each channel's |r|": "{f}_abs_r",
                "Each channel's exponent": "aperiodic_exponent"}
EPOCH_COLUMNS = {"Median of the channels in each epoch": "{f}_q50", "Mean of the channels in each epoch": "{f}_mean",
                 "95th percentile of the channels in each epoch": "{f}_q95"}


def check_family_dists(specs, cards, data):
    for fam in ("std", "ptp", "psd", "ecg", "eog", "muscle", "head"):
        for attrs, views, _h in cards.get(f"{fam}-dist", []):
            t = attrs.get("type")
            for view, sids in views.items():
                for sid in sids:
                    s = specs[sid]
                    table = {"recordings": (REC_COLUMNS, rec_values), "channels": (CHAN_COLUMNS, chan_values),
                             "epochs": (EPOCH_COLUMNS, epoch_values)}[view]
                    check_dist(f"{fam}-dist {t} {view}", s, data, t,
                               lambda label, tb=table, t=t, fam=fam: (tb[1](data, t, tb[0][label].format(f=fam))
                                                                       if label in tb[0] else None))
        for attrs, views, _h in cards.get(f"{fam}-flags", []):
            t = attrs.get("type")
            for sid in [x for v in views.values() for x in v]:
                check_dist(f"{fam}-flags {t}", specs[sid], data, t,
                           lambda label, t=t: simple_flag(data, t, FLAG_OF[label]) if label in FLAG_OF else None)
                check_flags_against_gqi(specs[sid], data, t)


def check_flags_against_gqi(s, data, t):
    """Each recording's flag, as the dot's hover names it, equal to the GQI table's column (the GQI copies it)."""
    for st in s["sets"]:
        flag = FLAG_OF.get(st["label"])
        col = GQI_COLUMN.get(flag or "")
        if not col:
            continue
        for n, g in data.gqi.items():
            c = col.format(t=t)
            if c not in g:
                continue
            gvals = pd.to_numeric(g[c], errors="coerce").to_numpy(float)
            gvals = gvals[np.isfinite(gvals)]  # a recording without the reference has no value in the table
            for grp in st["groups"]:
                mine = dec(grp["values"])
                # the GQI table rounds the percent to 1 or 2 decimals: compare at that precision, as multisets
                if len(mine) and len(gvals):
                    ok = all(np.min(np.abs(gvals - v)) <= 0.051 for v in mine if np.isfinite(v))
                    done["flag equals the GQI table's"] += 1
                    if not ok:
                        fail(f"flags {t} {st['label']} {grp['label']}", f"not in attempt {n}'s {c}")


def check_gqi(specs, cards, data):
    for attrs, views, _h in cards.get("gqi-dist", []):
        g = data.gqi.get(attrs.get("attempt"))
        if g is None:
            continue
        for sid in [x for v in views.values() for x in v]:
            for st in specs[sid]["sets"]:
                col = "GQI" if st["label"].startswith("GQI") else None
                if col is None and st["label"].startswith("Points lost"):
                    words = {"channels (STD, PtP)": "ch", "heartbeats and blinks": "corr", "muscle": "mus",
                             "PSD noise": "psd"}
                    col = "GQI_penalty_" + words[st["label"].split(": ", 1)[1]]
                if col is None or col not in g:
                    continue
                got = np.sort(np.concatenate([dec(gr["values"]) for gr in st["groups"] if gr["label"] != "All tasks"]))
                same(f"gqi attempt {attrs.get('attempt')} {st['label']}", "GQI values", got,
                     np.sort(pd.to_numeric(g[col], errors="coerce").to_numpy(float)))


def check_cem(specs, cards, data):
    for fam, matrix in (("std", "STDs"), ("ptp", "PtPsManual")):
        for attrs, views, _h in cards.get(f"{fam}-cem", []):
            task, t = attrs.get("rec"), attrs.get("type")
            f = data.folder / "calculation" / f"task-{task}_desc-Dataset{matrix}_{data.modality}.tsv"
            if not f.exists():
                f = data.folder / "calculation" / f"desc-Dataset{matrix}_{data.modality}.tsv"
            m = pd.read_csv(f, sep="\t")
            m = m[m["type"] == t]
            for sid in [x for v in views.values() for x in v]:
                s = specs[sid]
                names = s["names"]
                n_ep = len(dec(s["epochs"]))
                held = []
                for v, stat in zip(s["variants"], ("median", "mean", "q95")):
                    z = held[v["z_of"]] if "z_of" in v else dec(v["z"]).reshape(len(names), n_ep)
                    held.append(z)
                    rows = m[m["statistic"] == stat].set_index("name").reindex(names)
                    want = rows[[f"epoch_{e}" for e in range(n_ep)]].to_numpy(float)
                    same(f"{fam}-cem {task} {t} {stat}", "channel x epoch map", z, want)


def check_maps(specs, cards, data):
    value_of = {"std-map": "std_median", "ptp-map": "ptp_q95", "psd-map": "mains_ratio", "ecg-map": "ecg_abs_r",
                "eog-map": "eog_abs_r", "psd-apmap": "aperiodic_exponent"}
    for cid, value in value_of.items():
        for attrs, views, _h in cards.get(cid, []):
            task, t = attrs.get("rec"), attrs.get("type")
            if task == "all" or t == "both":
                continue
            for sid in views.get("boxes", []):
                s = specs[sid]
                for layer in s["layers"]:
                    part = data.chan[(data.chan["type"] == t) & (data.chan["task"].astype(str) == task)]
                    want = part.set_index("name")[f"{value}_mean"].reindex(layer["names"]).to_numpy(float)
                    same(f"{cid} {task} {t}", "map values", dec(layer["values"]), want * SCALE.get(value, 1.0))


def check_muscle(specs, cards, data):
    for attrs, views, _h in cards.get("muscle-env", []):
        task, t = attrs.get("rec"), attrs.get("type")
        if task == "all" or data.muscle is None:
            continue
        rows = data.muscle[(data.muscle["scope"] == "task") & (data.muscle["type"] == t)
                           & (data.muscle["task"].astype(str) == task)]
        for sid in [x for v in views.values() for x in v]:
            med = [tr for tr in specs[sid]["data"] if str(tr.get("name", "")).startswith("Median")]
            same(f"muscle-env {task} {t}", "muscle envelope", dec(med[0]["y"]), rows["q50"].to_numpy(float))


#: The display units' factor from SI (fT, fT/cm for a TRIUX's planar gradiometers, µV): the drift is stored in SI.
DRIFT_FACTOR = {"mag": 1e15, "grad": 1e13, "eeg": 1e6}


def _drift_block(data, key, t):
    return (((data.table(key, "SimpleMetrics") or {}).get("DRIFT") or {}).get("DRIFT_all_time_series") or {}).get(t) or {}


def drift_values(data, t, what):
    """A recording's median drift ("rec"), its share of drifting channels ("flag"), or every channel's drift
    ("chan"), by task, read with pandas and json alone."""
    def get(task):
        if what == "chan":
            out = [pd.to_numeric(d[d["Type"] == t]["Drift"], errors="coerce").to_numpy(float) * DRIFT_FACTOR[t]
                   for d in (data.table(k, "Drift") for k in data.keys(task, t)) if d is not None]
            return np.concatenate(out) if out else np.array([])
        key = "median_drift" if what == "rec" else "percent_of_drifting_ch"
        scale = DRIFT_FACTOR[t] if what == "rec" else 1.0
        return np.array([_number(_drift_block(data, k, t).get(key)) * scale for k in data.keys(task, t)], dtype=float)
    return get


def check_drift(specs, cards, data):
    """The drift's distributions, flags and map against the stored files."""
    labels = {"Median drift of the channels": "rec", "Each channel's drift size": "chan", "Drifting channels": "flag"}
    for cid in ("drift-dist", "drift-flags"):
        for attrs, views, _h in cards.get(cid, []):
            t = attrs.get("type")
            for sid in [x for v in views.values() for x in v]:
                check_dist(f"{cid} {t}", specs[sid], data, t,
                           lambda label, t=t: drift_values(data, t, labels[label]) if label in labels else None)
    for attrs, views, _h in cards.get("drift-map", []):
        task, t = attrs.get("rec"), attrs.get("type")
        if t == "both":
            continue
        for sid in views.get("boxes", []):
            (layer,) = specs[sid]["layers"]
            tables = [d[d["Type"] == t] for d in (data.table(k, "Drift") for k in data.keys(task, t)) if d is not None]
            means = pd.concat(tables).groupby("Name")["Drift"].mean() * DRIFT_FACTOR[t]
            same(f"drift-map {task} {t}", "drift map values", dec(layer["values"]),
                 means.reindex(layer["names"]).to_numpy(float))


def check(report, folder, modality) -> dict:
    """Every check above of one report (its file) against the analysis folder it was built from."""
    done.clear()
    failures.clear()
    specs, cards, _meta = page(report)
    data = Data(folder, modality)
    for fn in (check_family_dists, check_gqi, check_cem, check_maps, check_muscle, check_drift):
        try:
            fn(specs, cards, data)
        except Exception as exc:  # a crash is a failure, said
            fail(fn.__name__, f"crashed: {type(exc).__name__}: {exc}")
    return {"report": str(report), "checks": dict(done), "n_checks": sum(done.values()), "failures": list(failures),
            "n_failures": len(failures)}


if __name__ == "__main__":
    print(json.dumps(check(*sys.argv[1:4]), indent=1))
