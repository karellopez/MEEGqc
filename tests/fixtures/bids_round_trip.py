"""The files a BIDS rule defines, read back and compared with the MEEGqc
tables they were made from (roadmap 2.4b), from what an analysis folder
holds: written by a whole run (tests/realdata/test_bids_layout.py, the
helper runs of the plan's records) or by the fast tests.

``problems(analysis)`` reads every recording's channels, events, physio and
motion files through meg_qc.outputs and its MEEGqc tables, and says where a
value differs: the channels' columns are the tables' text cell for cell and
the flags SimpleMetrics' noisy and flat channels; the heartbeats and blinks
the reference tables' event samples over their rate; the muscle bursts'
peaks and z-scores the muscle table's; a plugin's physio columns its
reference tables' signals; the motion file, read back as the head motion
table's columns, that table (the orientation through its quaternions, to
1e-9 degrees). ``counts(analysis)`` says how many files of each kind there
are. Times are from the analyzed signal's start (no crop in these runs).
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List

import numpy as np

#: The channels file's columns taken from a table: (desc, its key column,
#: {its column: the channels file's}).
TAKEN = (
    ("STDs", "Name", {"STD all": "std"}),
    ("PtPsManual", "Name", {"PtP all": "ptp"}),
    ("ChannelSummary", "name", {c: c for c in ("std_noisy_epochs_percent", "std_flat_epochs_percent",
                                               "ptp_noisy_epochs_percent", "ptp_flat_epochs_percent",
                                               "mains_ratio", "mains_harmonics_ratio")}),
    ("ECGs", "Name", {c: c for c in ("ecg_corr_coeff", "ecg_pval", "ecg_amplitude_ratio", "ecg_similarity_score")}),
    ("EOGs", "Name", {c: c for c in ("eog_corr_coeff", "eog_pval", "eog_amplitude_ratio", "eog_similarity_score")}),
)


def _text(value) -> str:
    return "n/a" if value in ("", None) else str(value)


def _channels(record, channels, out: List[str], where: str) -> None:
    from meg_qc.outputs import header, read

    sensors = read(record.files["Sensors"], verbatim=True)
    if list(channels["name"]) != list(sensors["Name"]):
        out.append(f"{where}: the channels are not the channel table's")
    for desc, key, columns in TAKEN:
        found = record.files.get(desc)
        have = header(found) if found is not None else []
        table = read(found, columns=[key] + [c for c in columns if c in have], verbatim=True) if found else None
        by_name = {} if table is None else {row[key]: row for row in table.to_dict("records")}
        for column, name in columns.items():
            expected = [_text(by_name.get(n, {}).get(column)) for n in channels["name"]]
            if list(channels[name]) != expected:
                out.append(f"{where}: {name} is not {desc}'s {column}")
    metrics = read(record.files["SimpleMetrics"]) if "SimpleMetrics" in record.files else {}
    types = dict(zip(sensors["Name"], sensors["Type"]))
    for column, metric, section in (("meegqc_std_flag", "STD", "STD_all_time_series"),
                                    ("meegqc_ptp_flag", "PTP_MANUAL", "ptp_manual_all")):
        block = (metrics.get(metric) or {}).get(section) if isinstance(metrics.get(metric), dict) else None
        for name, flag in zip(channels["name"], channels[column]):
            content = (block or {}).get(types[name])
            if not isinstance(content, dict):
                expected = "n/a"
            elif name in content["details"]["noisy_ch"]:
                expected = "noisy"
            elif name in content["details"]["flat_ch"]:
                expected = "flat"
            else:
                expected = "normal"
            if flag != expected:
                out.append(f"{where}: {column} of {name} is {flag}, SimpleMetrics says {expected}")
                break


def _events(record, found_events, out: List[str], where: str, start: float) -> None:
    from meg_qc.outputs import read

    events, text = read(found_events), read(found_events, verbatim=True)

    for metric, kinds in (("ECG", ("heartbeat",)), ("EOG", ("blink", "saccade"))):
        found = record.files.get(f"{metric}channel")
        rows = events[events["trial_type"].isin(kinds)]
        if found is None:
            if len(rows):
                out.append(f"{where}: {metric} events without its reference table")
            continue
        table = read(found)
        if metric == "EOG" and "carries_blinks" in table and str(table["carries_blinks"][0]) == "False":
            expected = np.array([])
        else:
            expected = start + table["event_indexes"].dropna().to_numpy().astype(int) / float(table["fs"][0])
        if not np.array_equal(rows["onset"].to_numpy(), expected):
            out.append(f"{where}: the {metric} events are not the reference table's ({len(rows)} vs {len(expected)})")
        if len(rows) and set(rows["reference_channel"]) != {table.columns[0]}:
            out.append(f"{where}: the {metric} events name another signal than {table.columns[0]}")
    muscle = record.files.get("Muscle")
    bursts = events[events["trial_type"] == "BAD_muscle"]
    if muscle is not None:
        table = read(muscle, verbatim=True)
        peaks = [float(t) for t in table["high_scores_muscle_times"] if t]
        zscores = [float(z) for z in table["high_scores_muscle"] if z]
        burst_text = text[text["trial_type"] == "BAD_muscle"]
        if [float(t) - start for t in burst_text["peak_time"]] != peaks or \
                [float(z) for z in burst_text["zscore"]] != zscores:
            out.append(f"{where}: the muscle bursts are not the muscle table's events")
        if ((bursts["onset"] > bursts["peak_time"]) | (bursts["onset"] + bursts["duration"] < bursts["peak_time"])).any():
            out.append(f"{where}: a muscle burst's span does not hold its peak")
    elif len(bursts):
        out.append(f"{where}: muscle bursts without a muscle table")


def problems(analysis, start: float = 0.0) -> List[str]:
    """Where a BIDS-defined file of ``analysis`` differs from its tables."""
    from meg_qc.bids_files import head_motion_of
    from meg_qc.outputs import read, scan, select
    from meg_qc.summary_records import run_records

    inventory = scan(analysis)
    out: List[str] = []
    for record in run_records(inventory).values():
        rec = record.recording
        where = rec.stem
        channels = select(inventory, "bids_channels", recording=rec)
        if channels:
            _channels(record, read(channels[0], verbatim=True), out, where)
        elif "Sensors" in record.files and rec.entity("task"):
            out.append(f"{where}: no channels file")
        events = select(inventory, "bids_events", recording=rec)
        if events:
            _events(record, events[0], out, where, start)
        for found in select(inventory, "bids_physio", recording=rec):
            physio = read(found, verbatim=True)
            for metric, column in (("ECG", "cardiac"), ("EOG", "eog")):
                table = record.files.get(f"{metric}channel{found.param('source')}")
                if table is not None and list(physio[column]) != list(read(table, verbatim=True).iloc[:, 0]):
                    out.append(f"{where}: physio {column} is not {table.relpath}'s signal")
        motion = select(inventory, "bids_motion", recording=rec)
        if motion:
            back, table = head_motion_of(motion[0], start), read(record.files["HeadMotion"])
            for column in ("t", "x", "y", "z", "origin_x", "origin_y", "origin_z"):
                if not np.array_equal(back[column].to_numpy(), table[column].to_numpy()):
                    out.append(f"{where}: motion {column} is not the head motion table's")
            for column in ("rot_x", "rot_y", "rot_z"):
                if not np.allclose(back[column], table[column], atol=1e-9, rtol=0):
                    out.append(f"{where}: motion {column} (from the quaternions) is not the table's")
        elif "HeadMotion" in record.files and rec.entity("task"):
            out.append(f"{where}: head motion without its motion files")
    return out


def counts(analysis) -> Dict[str, int]:
    """How many files of each BIDS-defined kind ``analysis`` holds."""
    from meg_qc.outputs import scan
    from meg_qc.outputs.kinds import BIDS_FILES

    return dict(sorted(Counter(f.kind for f in scan(analysis).found if f.kind in BIDS_FILES).items()))
