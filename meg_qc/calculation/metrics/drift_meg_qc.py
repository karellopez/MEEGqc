"""Drift: the slow part of each channel's signal, below ``[Drift] freq_max``.

A channel drifts when its level wanders slowly (electrode potentials settling,
sweat, a sensor's offset creeping): power below the high-pass of
``[Filtering] l_freq``, which the amplitude measures no longer see. Drift is
measured on the recording as it is before that high-pass (referenced and
cropped, the data already in memory, no copy):

1. each channel's mean over one-second blocks;
2. that series low-passed at ``[Drift] freq_max`` (MEEGqc's IIR filter:
   MNE's Butterworth of order 4, zero phase, its edges padded as MNE pads
   them), the channel's slow part;
3. per channel the slow part's standard deviation (the drift size), its
   highest minus its lowest value (the range) and the slope of a line
   through it (the trend, per minute).

A channel drifts when its drift size is above the mean of its channel type's
plus ``[Drift] drift_lvl`` times their standard deviation. A recording
shorter than three periods of ``freq_max`` (30 s at 0.1 Hz) has no drift.

With ``[Drift] freq_max`` equal to the high-pass (both 0.1 Hz by default) the
two nearly split the signal: the whole-recording STD squared plus the drift
size squared is close to the STD the recording had without the high-pass.
Near their shared edge each filter (both zero phase) passes only a quarter
of the power, so a channel whose power lies mostly between about 0.03 and
0.3 Hz comes out short of it, by up to about a tenth on the recordings
measured. The slow part is kept for the report at four points
per period of ``freq_max`` (every 2 s at 0.1 Hz): it holds nothing faster.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.calculation.objects import QC_derivative, not_measured
from meg_qc.plotting.universal_html_report import simple_metric_basic

#: ``[Drift]`` when a settings file has none (files of MEEGqc 1.2.0 and
#: earlier).
DEFAULTS = {"freq_max": 0.1, "drift_lvl": 1.0}
#: The blocks the channels' means are taken over (s).
BLOCK_SECONDS = 1.0
#: A recording needs this many periods of ``freq_max``.
MIN_PERIODS = 3
#: Points of the kept slow part per period of ``freq_max``.
POINTS_PER_PERIOD = 4
#: The table's columns before the slow part (one ``Drift_sec_<t>`` column per
#: kept point).
HEAD_COLUMNS = ("Name", "Type", "Lobe", "Lobe Color", "System", "Sensor_location_0", "Sensor_location_1",
                "Sensor_location_2", "Drift", "Drift range", "Drift trend")


def block_means(raw, names: List[str]) -> Tuple[np.ndarray, float]:
    """Each channel's mean over whole one-second blocks of the loaded
    ``raw`` (rows in the order of ``names``; the last part block left out),
    and the blocks' length in seconds (a whole number of samples)."""
    sfreq = float(raw.info["sfreq"])
    size = max(1, int(round(sfreq * BLOCK_SECONDS)))
    count = raw.n_times // size
    out = np.empty((len(names), count))
    data = raw._data
    for row, name in enumerate(names):
        # A view, not a copy: a row's whole blocks seen as a matrix.
        out[row] = data[raw.ch_names.index(name), :count * size].reshape(count, size).mean(axis=1)
    return out, size / sfreq


def slow_part(means: np.ndarray, block_seconds: float, freq_max: float) -> np.ndarray:
    """The block means low-passed at ``freq_max``, zero phase (MNE's IIR)."""
    import mne

    return mne.filter.filter_data(means, 1.0 / block_seconds, l_freq=None, h_freq=freq_max, method="iir",
                                  iir_params=None, copy=True, verbose=False)


def drift_measures(slow: np.ndarray, block_seconds: float) -> Dict[str, np.ndarray]:
    """Per channel: ``size`` (standard deviation), ``range`` (highest minus
    lowest) and ``trend`` (the slope of the least-squares line, per minute)."""
    minutes = (np.arange(slow.shape[1]) + 0.5) * block_seconds / 60.0
    centered = minutes - minutes.mean()
    trend = (slow - slow.mean(axis=1, keepdims=True)) @ centered / (centered @ centered)
    return {"size": slow.std(axis=1), "range": slow.max(axis=1) - slow.min(axis=1), "trend": trend}


def kept_points(n_blocks: int, block_seconds: float, freq_max: float) -> Tuple[np.ndarray, np.ndarray]:
    """The blocks the table keeps of the slow part, and their times (s,
    their centers from the start of the analyzed recording):
    :data:`POINTS_PER_PERIOD` per period of ``freq_max``, whole blocks."""
    step = max(1, int(np.floor(1.0 / (POINTS_PER_PERIOD * freq_max * block_seconds))))
    idx = np.arange(0, n_blocks, step)
    return idx, (idx + 0.5) * block_seconds


def _seconds(t: float) -> str:
    return np.format_float_positional(round(float(t), 3), trim="-")


def flagged(values: Dict[str, float], drift_lvl: float) -> Tuple[Dict[str, float], float]:
    """The channels whose drift size is above the mean plus ``drift_lvl``
    standard deviations of ``values`` (one channel type's), and that limit."""
    sizes = np.array(list(values.values()), dtype=float)
    limit = float(sizes.mean() + drift_lvl * sizes.std()) if len(sizes) else float("nan")
    return {name: float(v) for name, v in values.items() if v > limit}, limit


DESCRIPTION = ("Drift: the slow part of every channel's signal, below freq_max ([Drift]), measured on the "
               "recording before the high-pass of [Filtering] l_freq: each channel's mean over one-second blocks, "
               "low-passed at freq_max (IIR, zero phase). The drift size is the standard deviation of that slow "
               "part, the range its highest minus its lowest value, the trend the slope of a line through it (per "
               "minute), in the channel's units (T, T/m or V; V/m² after a Laplacian EEG reference). A channel "
               "drifts when its drift size is above the mean of its channel type's plus drift_lvl times their "
               "standard deviation ([Drift] drift_lvl). The details list the drifting channels with their drift "
               "sizes; every channel's values and its slow part are in the Drift table.")


def _rows(chs_by_lobe: dict, m_or_g_chosen: List[str], measures: Dict[str, Dict[str, float]],
          trace: Dict[str, np.ndarray], times: np.ndarray) -> pd.DataFrame:
    columns = list(HEAD_COLUMNS) + [f"Drift_sec_{_seconds(t)}" for t in times]
    rows = []
    for m_or_g in m_or_g_chosen:
        for lobe_channels in chs_by_lobe.get(m_or_g, {}).values():
            for ch in lobe_channels:
                if ch.name not in measures:
                    continue
                loc = list(ch.loc[:3]) if ch.loc is not None and len(ch.loc) >= 3 else [None, None, None]
                values = measures[ch.name]
                rows.append([ch.name, ch.type, ch.lobe, ch.lobe_color, ch.system, *loc,
                             values["size"], values["range"], values["trend"], *trace[ch.name]])
    return pd.DataFrame(rows, columns=columns)


def _type_content(names: List[str], measures: Dict[str, Dict[str, float]], drift_lvl: float) -> Optional[dict]:
    """The simple metrics of one channel type: the drifting channels, their
    share, the limit and the median drift size (None without channels)."""
    sizes = {name: measures[name]["size"] for name in names if name in measures}
    if not sizes:
        return None
    drifting, limit = flagged(sizes, drift_lvl)
    return {
        "number_of_drifting_ch": len(drifting),
        "percent_of_drifting_ch": round(len(drifting) / len(sizes) * 100, 1),
        "drift_lvl": drift_lvl,
        "threshold": limit,
        "median_drift": float(np.median(list(sizes.values()))),
        "details": {"drifting_ch": drifting},
    }


def _why_not_measured(names: List[str], duration: float, freq_max: float) -> str:
    """Why the drift is not measured, '' when it is: no channel of the types
    analyzed (``names`` empty: the recording has none of the types the
    settings name, C5.1; MNE refused to read no channel), or a recording of
    ``duration`` seconds shorter than three periods of ``freq_max``."""
    if not names:
        return not_measured("Drift")
    if duration < MIN_PERIODS / freq_max:
        return (f"Drift not measured: the recording is {duration:.1f} s long, shorter than three periods of "
                f"[Drift] freq_max = {freq_max:g} Hz ({MIN_PERIODS / freq_max:g} s).")
    return ""


def DRIFT_meg_qc(drift_params: dict, channels: dict, chs_by_lobe: dict, raw, m_or_g_chosen: List[str],
                 high_pass: Optional[float] = None):
    """Drift of every channel of ``m_or_g_chosen`` of the loaded recording
    ``raw`` (referenced, cropped, not filtered). ``high_pass``: the
    high-pass the other measures read (``[Filtering] l_freq``; None: none),
    kept beside ``freq_max`` so the report can say when the two differ.
    Returns ``(derivs, simple_metric, note)``: the Drift table, the simple
    metrics block (``DRIFT``) and the sentence for the report (empty when
    measured)."""
    freq_max = float(drift_params["freq_max"])
    drift_lvl = float(drift_params["drift_lvl"])
    names = [ch for m_or_g in m_or_g_chosen for ch in channels.get(m_or_g, [])]
    note = _why_not_measured(names, raw.n_times / float(raw.info["sfreq"]), freq_max)
    if note:
        print(f"___MEGqc___: {note}")
        return [], {"description": note}, note
    means, block_seconds = block_means(raw, names)
    slow = slow_part(means, block_seconds, freq_max)
    found = drift_measures(slow, block_seconds)
    idx, times = kept_points(slow.shape[1], block_seconds, freq_max)
    measures = {name: {key: float(found[key][row]) for key in found} for row, name in enumerate(names)}
    trace = {name: slow[row, idx] for row, name in enumerate(names)}
    table = _rows(chs_by_lobe, m_or_g_chosen, measures, trace, times)

    content = {m_or_g: _type_content(channels.get(m_or_g, []), measures, drift_lvl) for m_or_g in m_or_g_chosen}
    content = {"mag": None, "grad": None, "eeg": None, **content}
    simple = simple_metric_basic("DRIFT_all_time_series", DESCRIPTION, content["mag"], content["grad"],
                                 display_only_global=True, metric_global_content_eeg=content["eeg"])
    simple["settings"] = {"freq_max": freq_max, "drift_lvl": drift_lvl, "high_pass": high_pass,
                          "block_seconds": block_seconds,
                          "trace_step_seconds": float(times[1] - times[0]) if len(times) > 1 else block_seconds,
                          "trace_points": int(len(times))}
    print(f"___MEGqc___: Drift measured on {len(names)} channels ({slow.shape[1]} one-second blocks).")
    return [QC_derivative(content=table, name="Drift", content_type="df")], simple, ""
