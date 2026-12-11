"""GQI 2's Cardiac and Ocular families (9.5): how much of each channel's
signal the heartbeats, or the blinks, are.

The ECG and EOG metrics show WHICH channels look like the heartbeat (their
average's correlation with the reference's); GQI 2 asks HOW MUCH of the data
it is. A channel's average artifact (its band-passed signal averaged over a
window at every event of the reference the metric used), repeated at every
event, is what template subtraction would remove; its energy over the
channel's energy in the same band is the share of the channel's variance the
artifact explains (``N * sum(template**2) / sum(signal**2)``). An average of
``N`` windows of anything is not zero, so the same computation at ``N``
random times (:data:`RANDOM_DRAWS` draws) is subtracted: the share an
average of noise would have. Dimensionless: independent of the units, the
channel count, the duration and the sampling rate. Summarized as the median
over the channels of each type, and over every channel of the types the
recording has (a type it lacks adds nothing).

The reference is the one the metric used, whatever its source (recorded,
reconstructed by MNE, or a plugin's such as MEGnet's), read from its
reference table (``ECGchannel`` / ``EOGchannel``: its events and where they
came from); a plugin's reference analyzed only beside the recording's own
never enters GQI 2. Only the channels the Channels family found working are
measured (a broken channel is counted once, as broken). Ocular also gives the
percent of time in blinks: the blinks times the width at half height of the
reference's mean blink.

A share falls when the rest of the channel's signal in its band grows: more
heartbeat in 1 to 10 Hz makes the blinks a smaller share of it. That is what a
share says (how much of the data the artifact is), so the families are not
independent of each other in that way.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np
import pandas as pd

from meg_qc.calculation.gqi2.amplitude import picks_of
from meg_qc.calculation.gqi2.definitions import ARTIFACT_BANDS, ARTIFACT_WINDOWS, MIN_EVENTS, RANDOM_DRAWS
from meg_qc.reference_tables import no_blink_events

#: The references of the GQI's reading that were recorded (ECG_EOG_references
#: writes these words in the tables' ``signal_source``).
RECORDED = ("recorded", "correlation_recorded")
#: Channels band-passed at a time (bounds the extra memory to a few rows).
_ROWS = 16


def reference_of(derivs: Sequence, kind: str) -> Optional[dict]:
    """The events (samples from the analyzed data's start) and the source of
    the reference the ``kind`` metric used (``ECG`` / ``EOG``), from its
    reference table among ``derivs`` (the metric's derivatives); with the
    reference's mean wave and its times, and whether its events are no
    blinks (``no_blinks``: an EOG table written although no EOG channel
    carries blinks, whose peaks are shown for inspection; the rule the BIDS
    layout's events file follows, :func:`meg_qc.reference_tables.no_blink_events`).
    None when it has none."""
    table = next((d.content for d in derivs or () if getattr(d, "name", "") == f"{kind}channel"), None)
    if not isinstance(table, pd.DataFrame) or "event_indexes" not in table:
        return None
    events = pd.to_numeric(table["event_indexes"], errors="coerce").dropna().to_numpy(dtype=int)
    first = table.iloc[0]
    wave = pd.to_numeric(table.get("mean_rwave", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy()
    times = pd.to_numeric(table.get("mean_rwave_time", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy()
    return {"events": events, "sfreq": float(first.get("fs") or 0) or None,
            "source": str(first.get("signal_source") or "unknown"), "mean_wave": wave, "mean_wave_times": times,
            "no_blinks": no_blink_events(kind, table)}


def is_synthetic(source: str) -> bool:
    """A reference that was not recorded: reconstructed by MNE, or a plugin's."""
    return str(source).strip().lower() not in RECORDED + ("none", "unknown", "")


def _complete(events: np.ndarray, before: int, after: int, n_times: int) -> np.ndarray:
    return events[(events - before >= 0) & (events + after <= n_times)]


def _share(data: np.ndarray, events: np.ndarray, before: int, after: int) -> np.ndarray:
    """Each row's share of its energy its average window at ``events``
    explains, repeated at every event (rows of band-passed ``data``)."""
    offsets = np.arange(-before, after)
    windows = data[:, events[:, None] + offsets[None, :]]          # rows, events, samples
    template = windows.mean(axis=1)
    energy = np.square(data).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(energy > 0, len(events) * np.square(template).sum(axis=1) / energy, np.nan)


def random_times(n: int, before: int, after: int, n_times: int, seed: int) -> np.ndarray:
    """``n`` sorted event times at random where a whole window fits."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.integers(before, n_times - after + 1, size=n))


def explained_shares(data: np.ndarray, events: np.ndarray, sfreq: float, window: Tuple[float, float],
                     draws: int = RANDOM_DRAWS) -> np.ndarray:
    """Each row's share of its variance (0 to 1) its average artifact at
    ``events`` explains, debiased by the mean share at random times (rows of
    data band-passed already)."""
    before, after = int(round(-window[0] * sfreq)), int(round(window[1] * sfreq))
    events = _complete(np.asarray(events, dtype=int), before, after, data.shape[1])
    data = data - data.mean(axis=1, keepdims=True)
    found = _share(data, events, before, after)
    chance = np.mean([_share(data, random_times(len(events), before, after, data.shape[1], seed), before, after)
                      for seed in range(draws)], axis=0)
    return found - chance


def type_shares(raw, names: List[str], events: np.ndarray, kind: str) -> np.ndarray:
    """The debiased share (percent) of each channel of ``names`` in ``raw``
    (loaded) its ``kind`` (cardiac or ocular) artifact explains, band-passed
    in :data:`ARTIFACT_BANDS` a few channels at a time."""
    sfreq = raw.info["sfreq"]
    low, high = ARTIFACT_BANDS[kind]
    out = []
    picks = picks_of(raw, names)
    for first in range(0, len(picks), _ROWS):
        rows = raw.get_data(picks=picks[first:first + _ROWS])
        rows = mne.filter.filter_data(rows, sfreq, low, min(high, sfreq / 2.0 - 1.0), method="iir",
                                      verbose=False)
        out.append(explained_shares(rows, events, sfreq, ARTIFACT_WINDOWS[kind]))
    return 100.0 * np.concatenate(out) if out else np.zeros(0)


def usable_events(reference: Optional[dict], sfreq: float, n_times: int, kind: str) -> np.ndarray:
    """The reference's events in ``sfreq`` samples whose whole window lies in
    the data."""
    if reference is None:
        return np.zeros(0, dtype=int)
    events = reference["events"]
    if reference.get("sfreq") and abs(reference["sfreq"] - sfreq) > 1e-6:
        events = np.round(events * sfreq / reference["sfreq"]).astype(int)
    window = ARTIFACT_WINDOWS[kind]
    return _complete(events, int(round(-window[0] * sfreq)), int(round(window[1] * sfreq)), n_times)


def half_height_width(wave: np.ndarray, times: np.ndarray) -> Optional[float]:
    """The width (seconds) at half height of a mean blink: the time around
    its largest deviation from its median during which it stays above half
    of it. None for no wave."""
    if wave.size < 3 or times.size != wave.size:
        return None
    centered = np.abs(wave - np.median(wave))
    peak = int(np.argmax(centered))
    above = centered >= 0.5 * centered[peak]
    start, stop = peak, peak
    while start > 0 and above[start - 1]:
        start -= 1
    while stop < wave.size - 1 and above[stop + 1]:
        stop += 1
    step = float(np.median(np.diff(times)))
    return float(times[stop] - times[start]) + step


def _summary(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    return {"n_channels": int(values.size),
            "percent": round(float(np.median(finite)), 4) if finite.size else None,
            "percent_q90": round(float(np.percentile(finite, 90)), 4) if finite.size else None}


def family_of_types(shares: Dict[str, np.ndarray]) -> Tuple[Optional[float], Dict[str, dict]]:
    """Each type's median share (and its 90th percentile), and the family's
    value: the median over every channel of the types the recording has."""
    types = {kind: _summary(values) for kind, values in shares.items()}
    pooled = _summary(np.concatenate(list(shares.values()))) if shares else {"percent": None}
    return pooled["percent"], types


def blink_time_percent(reference: Optional[dict], n_events: int, duration_s: float) -> Optional[float]:
    """The percent of time in blinks: the blinks times the width at half
    height of the reference's mean blink."""
    if reference is None or duration_s <= 0:
        return None
    width = half_height_width(reference["mean_wave"], reference["mean_wave_times"])
    if width is None:
        return None
    return round(100.0 * min(n_events * width, duration_s) / duration_s, 4)


def enough(events: np.ndarray) -> bool:
    return len(events) >= MIN_EVENTS
