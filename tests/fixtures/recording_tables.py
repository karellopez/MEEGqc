"""One recording's MEEGqc tables in the shapes the calculation writes them,
small and synthetic, for the tests of the files a BIDS rule defines
(meg_qc.bids_files, roadmap 2.4b): the channel table, STD, PtP, the
recording's ChannelSummary, the ECG and EOG per channel and their reference
tables (event samples down a column, the sampling rate and the source in the
first row), a plugin's reference tables and components, the muscle z-scores
with their peaks, the head positions and the head motion, the SimpleMetrics
with the noisy and flat channels, and the recording's information.

``write_recording(analysis, recording, ...)`` writes them through
:func:`meg_qc.outputs.write` and returns their ``Found`` (what a worker's
:func:`meg_qc.outputs.found_for` gives), so ``meg_qc.bids_files.write_files``
reads them as it reads a calculation's.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from meg_qc.outputs import found_for, write

#: The recording's sampling rate (Hz), the muscle table's, and the head
#: motion's seconds.
SFREQ = 1000.0
MUSCLE_SFREQ = 250.0
SECONDS = 20
#: The muscle threshold and min_length_good the tables are made for.
THRESHOLD = 5.0
MIN_LENGTH_GOOD = 0.2


def _meg_channels():
    names = ["MEG0111", "MEG0112", "MEG0113", "MEG0121", "MEG0122", "MEG0123"]
    return names, ["mag", "grad", "grad"] * 2


def _channel_rows(names, types, system):
    return pd.DataFrame({
        "": [0] * len(names), "Name": names, "Type": types, "Lobe": ["Left Frontal"] * len(names),
        "Lobe Color": ["#1f77b4"] * len(names), "System": [system] * len(names),
        "Sensor_location_0": np.linspace(-0.1, 0.1, len(names)), "Sensor_location_1": 0.02,
        "Sensor_location_2": 0.05,
    })


def _reference(column, events, n, sfreq, source, extra=None):
    """A reference table: the signal down its first column, the event
    samples down ``event_indexes``, one-value columns in the first row."""
    rng = np.random.default_rng(len(column))
    df = pd.DataFrame({column: rng.normal(size=n)})
    df["event_indexes"] = list(np.asarray(events, dtype=float)) + [None] * (n - len(events))
    df["fs"] = [sfreq] + [None] * (n - 1)
    df["signal_source"] = [source] + [None] * (n - 1)
    for key, value in (extra or {}).items():
        df[key] = [value] + [None] * (n - 1)
    return df


def digitization_table(eeg=False):
    """A Digitization table (meg_qc.calculation.positions.COLUMNS): three
    landmarks, three head coils, four head-shape points, and two sensors
    and the device of a MEG recording or two electrodes of an EEG one."""
    from meg_qc.calculation.positions import COLUMNS

    rows = [("landmark", "NAS", 0.0, 0.1, 0.0), ("landmark", "LPA", -0.07, 0.0, 0.0),
            ("landmark", "RPA", 0.07, 0.0, 0.0)]
    if not eeg:
        rows += [("head_coil", f"HPI-{k}", 0.05 * k, 0.05, 0.06) for k in range(1, 4)]
        rows += [("head_shape", str(k), 0.01 * k, 0.02, 0.09) for k in range(1, 5)]
        rows += [("sensor", "MEG0111", 0.0, 0.0, 0.12), ("sensor", "MEG0112", 0.01, 0.0, 0.12),
                 ("device", "device_to_head", 0.0, 0.01, -0.04)]
    else:
        rows += [("electrode", "Fp1", -0.03, 0.08, 0.03), ("electrode", "Fp2", 0.03, 0.08, 0.03)]
    out = []
    for kind, name, x, y, z in rows:
        row = {c: None for c in COLUMNS}
        row.update(kind=kind, name=name, x=x, y=y, z=z, frame="head", source="recording",
                   source_detail="the recording's digitization")
        if kind in ("sensor", "device"):
            row.update(ex_x=1.0, ex_y=0.0, ex_z=0.0, ey_x=0.0, ey_y=1.0, ey_z=0.0, ez_x=0.0, ez_y=0.0, ez_z=1.0)
        if kind == "sensor":
            row.update(channel_type="mag" if name.endswith("1") else "grad", coil_type=3022 if name.endswith("1")
                       else 3012)
        out.append(row)
    return pd.DataFrame(out, columns=list(COLUMNS))


def tables(recording, *, system="TRIUX", megnet=True, head=True, blinks=True, eeg=False, coil_types=None,
           digitization=False):
    """``{kind, params: content}`` of one recording's tables (``digitization``:
    with its Digitization table)."""
    if eeg:
        names, types = ["Fp1", "Fp2", "Cz", "Pz"], ["eeg"] * 4
    else:
        names, types = _meg_channels()
    rng = np.random.default_rng(7)
    sensors = _channel_rows(names, types, "EEG" if eeg else system)
    std = sensors.assign(**{"STD all": rng.lognormal(-28, 0.3, len(names)), "STD epoch_0": 1e-12})
    ptp = sensors.assign(**{"PtP all": rng.lognormal(-27, 0.3, len(names)), "PtP epoch_0": 2e-12})
    summary = pd.DataFrame({"name": names, "type": types, "std_noisy_epochs_percent": 20.0,
                            "std_flat_epochs_percent": 0.0, "ptp_noisy_epochs_percent": 10.0,
                            "ptp_flat_epochs_percent": 0.0, "mains_ratio": rng.uniform(0, 0.1, len(names)),
                            "mains_harmonics_ratio": rng.uniform(0, 0.1, len(names))})
    by_type = {}
    for name, ch_type in zip(names, types):
        by_type.setdefault(ch_type, []).append(name)
    flagged = {t: {"number_of_noisy_ch": 1, "details": {"noisy_ch": {chs[0]: 1e-12},
                                                         "flat_ch": ({chs[-1]: 1e-15} if len(chs) > 1 else {})}}
               for t, chs in by_type.items()}
    metrics = {"STD": {"STD_all_time_series": {"mag": None, "grad": None, "eeg": None, **flagged}},
               "PTP_MANUAL": {"ptp_manual_all": {"mag": None, "grad": None, "eeg": None,
                                                 **{t: {"details": {"noisy_ch": {}, "flat_ch": {}}}
                                                    for t in by_type}}}}
    n = int(SFREQ * SECONDS)
    heartbeats = np.arange(300, n - 300, 850)
    out = {
        ("recording_info", ()): _info(names, types, coil_types),
        ("channel_table", ()): sensors,
        ("std_per_channel", ()): std,
        ("ptp_per_channel", ()): ptp,
        ("channel_summary", ()): summary,
        ("simple_metrics", ()): metrics,
        ("ecg_per_channel", (("source", ""),)): sensors.assign(ecg_corr_coeff=rng.uniform(-1, 1, len(names)),
                                                               ecg_pval=0.01, ecg_amplitude_ratio=1.0,
                                                               ecg_similarity_score=0.5),
        ("ecg_reference", (("source", ""),)): _reference("ECG062", heartbeats, n, SFREQ, "recorded"),
    }
    if blinks:
        out[("eog_per_channel", (("source", ""),))] = sensors.assign(eog_corr_coeff=0.3, eog_pval=0.2,
                                                                     eog_amplitude_ratio=0.9,
                                                                     eog_similarity_score=0.27)
        out[("eog_reference", (("source", ""),))] = _reference(
            "EOG061", np.arange(1500, n - 500, 3700), n, SFREQ, "recorded",
            {"blink_polarity": "up", "carries_blinks": True, "channel_label": "EOG061"})
    times = np.arange(int(MUSCLE_SFREQ * SECONDS)) / MUSCLE_SFREQ
    scores = np.full(times.size, 1.0)
    for at, width, height in ((3.0, 0.3, 9.0), (8.0, 0.05, 6.0), (12.0, 1.0, 20.0)):
        scores += height * np.exp(-0.5 * ((times - at) / width) ** 2)
    peaks = [3.0, 8.0, 12.0]
    muscle = pd.DataFrame({"data_times": times, "scores_muscle": scores})
    muscle["high_scores_muscle_times"] = peaks + [None] * (times.size - len(peaks))
    muscle["high_scores_muscle"] = list(scores[np.searchsorted(times, peaks)]) + [None] * (times.size - len(peaks))
    muscle["ch_type"] = ["mag"] + [None] * (times.size - 1)
    out[("muscle", ())] = muscle
    if digitization:
        out[("digitization", ())] = digitization_table(eeg)
    if head and not eeg:
        t = np.arange(SECONDS) + 0.5
        moves = np.column_stack([np.sin(t / 5), np.cos(t / 7) - 1, t / 100])
        rot = np.column_stack([t / 50, -t / 80, np.sin(t / 3) / 10])
        motion = pd.DataFrame({"t": t, "x": moves[:, 0], "y": moves[:, 1], "z": moves[:, 2],
                               "rot_x": rot[:, 0], "rot_y": rot[:, 1], "rot_z": rot[:, 2],
                               "displacement": np.linalg.norm(moves, axis=1), "rotation": np.linalg.norm(rot, axis=1),
                               "fd": 0.1, "origin_x": 1.5 + moves[:, 0], "origin_y": -10.0 + moves[:, 1],
                               "origin_z": 40.0 + moves[:, 2]})
        for key, value in (("displacement_threshold_mm", 5.0), ("fd_threshold_mm", 1.0), ("fd_radius_mm", 50.0),
                           ("source", "cHPI coils fitted by MNE")):
            motion[key] = [value] + [None] * (len(t) - 1)
        out[("head_motion", ())] = motion
        out[("head_positions", ())] = pd.DataFrame({"t": t, "q1": 0.0, "q2": 0.0, "q3": 0.0, "x": 0.0, "y": 0.0,
                                                    "z": 0.04, "gof": 0.99, "err": 0.001, "v": 0.0})
    if megnet and not eeg:
        component = {"source": "megnet"}
        out[("ecg_reference", (("source", "megnet"),))] = _reference(
            "MEGnet_ECG", heartbeats + 3, n, SFREQ, "megnet", {"signal_source_label": "MEGnet"})
        out[("eog_reference", (("source", "megnet"),))] = _reference(
            "MEGnet_EOG", np.arange(1510, n - 500, 3700), n, SFREQ, "megnet", {"signal_source_label": "MEGnet"})
        out[("reference_components", (("metric", "ECG"), ("source", "megnet")))] = pd.DataFrame({
            **component, "source_label": "MEGnet", "component": [0, 1, 2], "class": ["cardiac", "blink", "brain"],
            "p_brain": [0.0, 0.0, 1.0], "p_blink": [0.0, 1.0, 0.0], "p_cardiac": [1.0, 0.0, 0.0],
            "p_saccade": 0.0, "used_for": ["ECG", "EOG", None]})
    return out


def _info(names, types, coil_types=None):
    import mne

    info = mne.create_info(names, SFREQ, types)
    for ch in info["chs"]:
        if coil_types and ch["ch_name"] in coil_types:
            ch["coil_type"] = coil_types[ch["ch_name"]]
    return info


def write_recording(analysis, recording, **options):
    """Write the tables of :func:`tables` and return their ``Found``."""
    founds = []
    for (kind, params), content in tables(recording, **options).items():
        write(analysis, kind, content, recording=recording, **dict(params))
        founds.append(found_for(analysis, kind, recording, **dict(params)))
    return founds
