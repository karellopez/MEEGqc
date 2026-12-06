"""The events of a recording: the epoching, the BIDS events, the stimulus channels (M3.3).

From the calculation's EventSummary and its stimulus table:

* the epoching summary, the BIDS events and the events per stimulus channel as
  tables (:func:`tables`: rows of text the page writes as HTML tables, which wrap
  and never cut a name);
* :func:`timeline`: every event of the events.tsv by trial type and a row per
  stimulus channel with events (today's timeline);
* :func:`per_id`: how many events of each ID were found and how many epochs
  were used (today's grouped bars);
* :func:`stimulus_channel`: one stimulus channel: a channel holding 2 to 30 IDs
  as one row per ID, each event a line from its first sample to its last with one
  hover (the ID, the onset, the duration, the samples); any other channel as a
  step line through the samples where its value changes. Both hold every sample's
  value (a step channel is its changes). :func:`stimulus_split` sorts the
  channels into those with events (drawn) and those without (named, never drawn).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.report.figures.common import arr, axis, spec

#: The event sources, in words.
SOURCES = {"bids_tsv": "the BIDS *_events.tsv file", "find_events": "the stimulus channel (mne.find_events)",
           "fixed_length": "fixed-length segments (no events)"}


def _get(d: dict, key):
    return d.get(key, d.get(str(key)))


def tables(summary: dict) -> Dict[str, dict]:
    """{"epochs": {...}, "per_channel": {...}, "bids": {...}}: each a table (header, rows, note); a table the
    summary has no data for is left out."""
    tables_ = {"epochs": _epoch_table(summary.get("event_summary") or {}),
               "per_channel": _channel_table(summary.get("stim_channel_event_counts") or {}),
               "bids": _bids_table(summary.get("bids_events_info") or {})}
    return {k: t for k, t in tables_.items() if t is not None}


def _epoch_table(es: dict) -> Optional[dict]:
    """The events found and the epochs used of each ID (or that the recording was cut into fixed-length epochs)."""
    source = es.get("source", "unknown")
    ids = es.get("all_ids") or []
    if source == "fixed_length":
        return {"header": [], "rows": [], "note": "The recording was cut into fixed-length epochs: it holds "
                                                  "no events to epoch by."}
    if not ids:
        return None
    dropped = es.get("dropped_count", 0)
    return {"header": ["Event ID", "Trial type", "Events found", "Epochs used"], "rows": _epoch_rows(es, ids),
            "note": f"Source: {SOURCES.get(source, source)}"
                    + (f"; {dropped} events dropped or merged because their onsets overlapped" if dropped else "") + "."}


def _epoch_rows(es: dict, ids) -> List[List[str]]:
    """Each ID's trial type, events found and epochs used, as stored, and their totals."""
    tt = es.get("id_to_trial_type") or {}
    before, after = es.get("count_before_merge") or {}, es.get("count_after_merge") or {}
    rows = [[str(e), str(_get(tt, e) or ""), str(_get(before, e) or 0), str(_get(after, e) or 0)] for e in ids]
    rows.append(["Total", "", str(es.get("total_before_merge", "n/a")), str(es.get("total_after_merge", "n/a"))])
    return rows


def _channel_table(stim: dict) -> Optional[dict]:
    """The events of each ID on each stimulus channel that holds any."""
    chans = {ch: counts for ch, counts in stim.items() if counts}
    if not chans:
        return None
    all_ids = sorted({e for counts in chans.values() for e in counts}, key=lambda x: (len(str(x)), str(x)))
    rows = [[ch] + [str(counts.get(e, "")) for e in all_ids] + [str(sum(counts.values()))] for ch, counts in chans.items()]
    return {"header": ["Channel"] + [f"ID {e}" for e in all_ids] + ["Total"], "rows": rows,
            "note": "Each row is a stimulus channel, each column a trigger ID."}


def _bids_table(bids: dict) -> Optional[dict]:
    """The events of the recording's *_events.tsv by ID."""
    counts = bids.get("id_counts") or {}
    if not counts:
        return None
    b_ids = sorted(counts, key=lambda x: int(x) if str(x).lstrip("-").isdigit() else 0)
    btt = bids.get("id_to_trial_type") or {}
    rows = [[str(e), str(_get(btt, e) or ""), str(counts[e])] for e in b_ids]
    rows.append(["Total", "", str(bids.get("total_events", sum(counts.values())))])
    return {"header": ["Event ID", "Trial type", "Count"], "rows": rows,
            "note": "The events of the recording's *_events.tsv file."}


def timeline(summary: dict, *, help: Optional[str] = None) -> Optional[dict]:
    bids = summary.get("bids_events_info") or {}
    stim = {ch: c for ch, c in (summary.get("stim_channel_event_counts") or {}).items() if c}
    has_bids = bool(bids.get("event_onsets_s"))
    if not has_bids and not stim:
        return None
    data = _tsv_events(bids) if has_bids else []
    data += _stim_rows(stim)
    rows = [d["y"][0] for d in data]
    height = max(280, 110 + len(rows) * 46)
    return spec(data, {"xaxis": axis("Time (s)"), "yaxis": {"type": "category", "categoryorder": "array",
                                                             "categoryarray": rows[::-1], "automargin": True},
                       "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": False,
                       "hovermode": "closest"}, kind="Events", size=((520, 280), (1100, height)), help=help)


def _tsv_events(bids: dict) -> List[dict]:
    """The events of the events.tsv, a row per trial type (or ID), each event a diamond at its onset."""
    btt = bids.get("id_to_trial_type") or {}
    onsets, eids = bids["event_onsets_s"], bids["event_ids"]
    data = []
    for k, uid in enumerate(sorted(set(eids))):
        label = _get(btt, uid) or f"ID-{uid}"
        x = [onsets[i] for i, e in enumerate(eids) if e == uid]
        row = f"tsv {label} (n={len(x)})"
        data.append({"type": "scatter", "x": arr(x), "y": [row] * len(x), "mode": "markers",
                     "name": f"{label} (n={len(x)})",
                     "marker": {"color": f"@p:stim.{k % 16}", "size": 8, "symbol": "diamond",
                                "line": {"width": 0.5, "color": "@u:plot"}},
                     "hovertemplate": f"{label} (ID {uid})<br>%{{x:.4f}} s<extra></extra>"})
    return data


def _stim_rows(stim: dict) -> List[dict]:
    """A row per stimulus channel with events, its count in its label, how many of each ID in its square's hover."""
    data = []
    for j, (ch, counts) in enumerate(stim.items()):
        total = sum(counts.values())
        ids = ", ".join(f"{e}: {n}" for e, n in sorted(counts.items(), key=lambda kv: str(kv[0])))
        data.append({"type": "scatter", "x": [0], "y": [f"{ch} (n={total})"], "mode": "markers",
                     "name": f"{ch} (n={total})", "marker": {"color": f"@p:series.{j % 8}", "size": 10, "symbol": "square"},
                     "hovertemplate": f"{ch}: {total} events<br>IDs {ids}<extra></extra>"})
    return data


def per_id(summary: dict, *, help: Optional[str] = None) -> Optional[dict]:
    es = summary.get("event_summary") or {}
    ids = es.get("all_ids") or []
    if not ids or es.get("source") == "fixed_length":
        return None
    tt = es.get("id_to_trial_type") or {}
    labels = [f"ID {e}" + (f"<br>{_get(tt, e)}" if _get(tt, e) else "") for e in ids]
    before, after = _id_counts(es, "count_before_merge", ids), _id_counts(es, "count_after_merge", ids)
    data = [{"type": "bar", "x": labels, "y": before, "name": "Events found", "marker": {"color": "@p:series.0"},
             "text": before, "textposition": "outside", "cliponaxis": False},
            {"type": "bar", "x": labels, "y": after, "name": "Epochs used (after merging)",
             "marker": {"color": "@p:series.1"}, "text": after, "textposition": "outside", "cliponaxis": False}]
    return spec(data, {"barmode": "group", "xaxis": axis("Event ID and trial type"), "yaxis": axis("Count"),
                       "margin": {"l": 10, "r": 10, "t": 24, "b": 10}, "showlegend": True,
                       "legend": {"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"}},
                kind="Bar", size=((360, 320), (620, 380)), help=help)


def _id_counts(es: dict, key: str, ids) -> List[int]:
    """How many of each ID a count of the event summary holds (0 for an ID it does not name)."""
    counts = es.get(key) or {}
    return [int(_get(counts, e) or 0) for e in ids]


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


def stimulus_channel(time: np.ndarray, values: np.ndarray, name: str, *, help: Optional[str] = None) -> dict:
    """One stimulus channel (see the module's text)."""
    ids = sorted(int(v) for v in np.unique(values[values > 0]) if np.isfinite(v))
    if 1 < len(ids) <= 30:
        data = []
        total = 0
        counts = {}
        for k, sid in enumerate(ids):
            first, last = id_events(values == sid)
            if not len(first):
                continue
            counts[sid] = len(first)
            total += len(first)
            xs, ys, texts = [], [], []
            for a, b in zip(first, last):
                onset, end = float(time[a]), float(time[b])
                text = f"ID {sid}: onset {onset:.4f} s, duration {end - onset:.4f} s, {b - a + 1} samples"
                xs += [onset, end, None]
                ys += [f"ID-{sid}", f"ID-{sid}", None]
                texts += [text, text, None]
            data.append({"type": "scatter", "x": xs, "y": ys, "mode": "lines+markers", "name": f"ID-{sid} (n={len(first)})",
                         "line": {"color": f"@p:stim.{k % 16}", "width": 3},
                         "marker": {"color": f"@p:stim.{k % 16}", "size": 6}, "text": texts,
                         "hovertemplate": "%{text}<extra></extra>"})
        labels = [f"ID-{sid}" for sid in ids if sid in counts]
        layout = {"xaxis": axis("Time (s)"), "yaxis": {"title": {"text": "Stimulus ID"}, "type": "category",
                                                       "categoryorder": "array", "categoryarray": labels[::-1],
                                                       "automargin": True},
                  "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True,
                  "legend": {"orientation": "h", "x": 0, "y": -0.2, "yanchor": "top", "bgcolor": "rgba(0,0,0,0)"},
                  "hovermode": "closest"}
        s = spec(data, layout, kind="Events", size=((420, 280), (980, max(300, 120 + 34 * len(labels)))), help=help)
        s["note"] = f"{name}: {total} events; " + ", ".join(f"ID {k}: {n}" for k, n in counts.items()) + "."
        return s
    rows = change_points(values)
    data = [{"type": "scatter", "x": arr(time[rows]), "y": arr(values[rows]), "mode": "lines",
             "line": {"shape": "hv", "width": 1.4, "color": "@p:line.trace"}, "name": name,
             "hovertemplate": "%{x:.4f} s: %{y}<extra>" + name + "</extra>"}]
    first, _last = id_events(values > 0)
    s = spec(data, {"xaxis": axis("Time (s)"), "yaxis": axis("Value"), "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
                    "showlegend": False, "hovermode": "closest"}, kind="Events", size=((420, 260), (980, 300)), help=help)
    s["note"] = f"{name}: drawn through the {len(rows)} samples where its value changes ({len(first)} runs above 0)."
    return s


__all__ = ["SOURCES", "change_points", "id_events", "per_id", "stimulus_channel", "stimulus_split", "tables",
           "timeline"]
