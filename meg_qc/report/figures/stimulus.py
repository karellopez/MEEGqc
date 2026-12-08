"""The stimulus channels of a recording (M3.3; counted as the calculation counts them since 3.3c2).

* :func:`stimulus_channel`: one stimulus channel: a channel holding 2 to 30 IDs
  as one row per ID (its count in its label, no legend), each event a line from
  its first sample to its last with one hover (the ID, the onset, the duration,
  the samples); any other channel as a step line through the samples where its
  value changes. Both hold every sample's value (a step channel is its changes).
  The events are counted as the calculation counts them (:func:`calculation_events`:
  ``mne.find_events`` with [Epoching] event_dur), so the figure, its note and the
  tables give one count; a pulse it does not count (shorter than event_dur, on at
  the first sample, a step down) is drawn dotted and said why.
* :func:`stimulus_split` sorts the channels into those with events (drawn) and
  those without (named, never drawn).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.report.figures.common import arr, axis, spec


def id_events(held: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The first and last sample of each run of consecutive samples holding an ID."""
    held = np.asarray(held, dtype=bool)
    before = np.concatenate(([False], held[:-1]))
    after = np.concatenate((held[1:], [False]))
    return np.flatnonzero(held & ~before), np.flatnonzero(held & ~after)


def change_points(values: np.ndarray) -> np.ndarray:
    """The first sample, every sample whose value differs from the one before (two NaN the same) and the last."""
    y = np.asarray(values)
    if not len(y):
        return np.arange(0)
    same = y[1:] == y[:-1]
    if y.dtype.kind == "f":
        same |= np.isnan(y[1:]) & np.isnan(y[:-1])
    rows = np.flatnonzero(np.concatenate(([True], ~same)))
    return rows if rows[-1] == len(y) - 1 else np.append(rows, len(y) - 1)


def stimulus_split(df: pd.DataFrame, noisy: Tuple[str, ...] = ()) -> Tuple[List[str], List[Tuple[str, str]]]:
    """(channels with events, [(channel, why it holds none)]): a channel holds events when some sample holds
    a value above 0 and its value changes; ``noisy``: the channels [Epoching] noisy_stim_channels names."""
    with_events, without = [], []
    for col in [c for c in df.columns if c != "time"]:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        if not len(v):
            continue
        if not (v > 0).any() or np.all(v == v[0]):
            without.append((col, f"always {v[0]:g}" if np.all(v == v[0]) else "no value above 0"))
        elif col in noisy:
            without.append((col, "named in [Epoching] noisy_stim_channels"))
        else:
            with_events.append(col)
    return with_events, without


def calculation_events(values: np.ndarray, name: str, sfreq: float, event_dur: float):
    """The events the calculation counts on one stimulus channel: ``mne.find_events`` on its stored samples with
    the calculation's arguments (``min_duration`` [Epoching] event_dur, ``uint_cast``; ``initial_event`` and
    ``consecutive`` as MNE gives them), as (onset sample, ID) arrays; None when MNE refuses the channel (the
    calculation then counts nothing on it)."""
    import mne

    data = np.nan_to_num(np.asarray(values, dtype=float))[np.newaxis, :]
    raw = mne.io.RawArray(data, mne.create_info([name], float(sfreq), ["stim"]), verbose=False)
    try:
        ev = mne.find_events(raw, stim_channel=name, min_duration=float(event_dur), uint_cast=True, verbose=False)
    except Exception:  # noqa: BLE001 - the calculation catches the same and counts nothing
        return None
    return ev[:, 0] - raw.first_samp, ev[:, 2].astype(int)


def _why_not_counted(a: int, b: int, values: np.ndarray, min_samples: float, event_dur: float) -> str:
    """Why a run of samples holding an ID is not one of the calculation's events, in words."""
    if b - a + 1 < min_samples:
        return f"it lasts {b - a + 1} sample{'s' if b > a else ''}, shorter than [Epoching] event_dur ({event_dur:g} s)"
    if a == 0:
        return "it is on at the recording's first sample (mne.find_events counts a pulse from its start)"
    before = values[a - 1]
    if np.isfinite(before) and before > values[a]:
        return f"it follows {before:g} without a return to 0 (mne.find_events counts a step up, not down)"
    return "mne.find_events merged it with the pulse beside it"


def stimulus_channel(time: np.ndarray, values: np.ndarray, name: str, *, sfreq: Optional[float] = None,
                     event_dur: float = 0.002, help: Optional[str] = None) -> dict:
    """One stimulus channel (see the module's text). The counts are the calculation's own (:func:`calculation_events`,
    the counts of the events tables); a pulse it does not count is drawn faint and dotted, its hover and the note
    saying why."""
    if sfreq is None:
        step = float(np.median(np.diff(time))) if len(time) > 1 else 1.0
        sfreq = round(1.0 / step, 6) if step > 0 else 1.0
    counted = calculation_events(values, name, sfreq, event_dur)
    ids = sorted(int(v) for v in np.unique(values[values > 0]) if np.isfinite(v))
    if 1 < len(ids) <= 30:
        return _id_rows(time, values, name, ids, counted, sfreq, event_dur, help)
    return _step_line(time, values, name, counted, event_dur, help)


def _id_rows(time, values, name, ids, counted, sfreq, event_dur, help) -> dict:
    """A channel holding 2 to 30 IDs: a row per ID, each event a line from its first sample to its last, each pulse
    the calculation does not count faint and dotted; the rows labeled with their counts, no legend."""
    onsets = set(int(x) for x in counted[0]) if counted is not None else set()
    min_samples = event_dur * sfreq
    data, labels, counts, missed = [], [], {}, []
    for k, sid in enumerate(ids):
        first, last = id_events(values == sid)
        if not len(first):
            continue
        is_event = _counted(first, onsets, counted is not None)
        n = int(np.sum(is_event))
        counts[sid] = n
        label = f"ID {sid}: {_events(n)}"
        labels.append(label)
        for keep in (True, False):
            pairs = [(a, b) for a, b, ok in zip(first, last, is_event) if ok == keep]
            trace, why = _runs_of(time, values, pairs, sid, label, f"@p:stim.{k % 16}", keep, (min_samples, event_dur))
            missed += [(sid, float(time[a]), w) for (a, _b), w in zip(pairs, why)]
            data += trace
    layout = {"xaxis": axis("Time (s)"), "yaxis": {"title": {"text": "Stimulus ID"}, "type": "category",
                                                   "categoryorder": "array", "categoryarray": labels[::-1],
                                                   "automargin": True},
              "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": False, "hovermode": "closest"}
    s = spec(data, layout, kind="Events", size=((420, 280), (980, max(300, 120 + 34 * len(labels)))), help=help)
    s["note"] = _id_note(name, counts, missed, counted is not None, event_dur)
    return s


def _counted(first, onsets: set, known: bool) -> list:
    """Which runs (by their first sample) the calculation counts as events (every one when its count is not
    ``known``)."""
    return [int(a) in onsets for a in first] if known else [True] * len(first)


def _events(n: int) -> str:
    """A number of events in words ("1 event", "3 events")."""
    return f"{n} event{'s' if n != 1 else ''}"


def _runs_of(time, values, pairs, sid, label, color, keep: bool, durations) -> tuple:
    """One ID's runs that are (``keep``) or are not events: their trace (none without a run) and why each one the
    calculation does not count is not an event (``durations``: the shortest event in samples and event_dur)."""
    if not pairs:
        return [], []
    why = [] if keep else [_why_not_counted(int(a), int(b), values, *durations) for a, b in pairs]
    return [_run_trace(time, pairs, sid, label, color, keep, why)], why


def _run_trace(time, pairs, sid, label, color, counted: bool, why) -> dict:
    """The runs of one ID: counted events as solid lines with markers, the others faint and dotted."""
    xs, ys, texts = [], [], []
    for (a, b), w in zip(pairs, why or [None] * len(pairs)):
        onset, end = float(time[a]), float(time[b])
        text = f"ID {sid}: onset {onset:.4f} s, duration {end - onset:.4f} s, {b - a + 1} samples"
        if w:
            text += f"<br>Not an event: {w}"
        xs += [onset, end, None]
        ys += [label, label, None]
        texts += [text, text, None]
    trace = {"type": "scatter", "x": xs, "y": ys, "mode": "lines+markers", "text": texts,
             "hovertemplate": "%{text}<extra></extra>", "showlegend": False}
    if counted:
        trace.update(name=label, line={"color": color, "width": 3}, marker={"color": color, "size": 6})
    else:
        trace.update(name=f"{label}: pulses not counted", opacity=0.55, line={"color": color, "width": 2, "dash": "dot"},
                     marker={"color": color, "size": 8, "symbol": "x-thin", "line": {"width": 2, "color": color}})
    return trace


def _id_note(name: str, counts: dict, missed, could_count: bool, event_dur: float) -> str:
    """The figure's note: the calculation's counts, and every pulse it does not count with why."""
    total = sum(counts.values())
    text = (f"{name}: {total} events, counted as the calculation counts them (mne.find_events with [Epoching] "
            f"event_dur {event_dur:g} s, the counts of the tables above); "
            + ", ".join(f"ID {k}: {n}" for k, n in counts.items()) + ".")
    if not could_count:
        return (f"{name}: mne.find_events refuses this channel, so the calculation counts no event on it; every run "
                "of samples holding an ID is drawn: " + ", ".join(f"ID {k}: {n}" for k, n in counts.items()) + ".")
    if missed:
        shown = "; ".join(f"ID {sid} at {t:.3f} s: {w}" for sid, t, w in missed[:6])
        more = f"; and {len(missed) - 6} more" if len(missed) > 6 else ""
        text += (f" {len(missed)} pulse{'s are' if len(missed) != 1 else ' is'} drawn dotted, not counted: "
                 f"{shown}{more}.")
    return text


def _step_line(time, values, name, counted, event_dur, help) -> dict:
    """Any other channel: a step line through the samples where its value changes (every sample's value)."""
    rows = change_points(values)
    data = [{"type": "scatter", "x": arr(time[rows]), "y": arr(values[rows]), "mode": "lines",
             "line": {"shape": "hv", "width": 1.4, "color": "@p:line.trace"}, "name": name,
             "hovertemplate": "%{x:.4f} s: %{y}<extra>" + name + "</extra>"}]
    s = spec(data, {"xaxis": axis("Time (s)"), "yaxis": axis("Value"), "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
                    "showlegend": False, "hovermode": "closest"}, kind="Events", size=((420, 260), (980, 300)), help=help)
    counts = ("mne.find_events refuses this channel, so the calculation counts no event on it" if counted is None else
              f"the calculation counts {len(counted[0])} events on it (mne.find_events with [Epoching] event_dur "
              f"{event_dur:g} s)")
    s["note"] = f"{name}: drawn through the {len(rows)} samples where its value changes; {counts}."
    return s


__all__ = ["calculation_events", "change_points", "id_events", "stimulus_channel", "stimulus_split"]
