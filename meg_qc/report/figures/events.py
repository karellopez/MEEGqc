"""The events of a recording: the epoching, the BIDS events, the stimulus channels (M3.3).

From the calculation's EventSummary and its stimulus table:

* the epoching summary, the BIDS events and the events per stimulus channel as
  tables (:func:`tables`: rows of text the page writes as HTML tables, which wrap
  and never cut a name);
* :func:`timeline`: every event of the events.tsv by trial type and a row per
  stimulus channel with events (today's timeline);
* :func:`per_id`: how many events of each ID were found and how many epochs
  were used (today's grouped bars);
* the stimulus channels: :mod:`meg_qc.report.figures.stimulus`.
"""
from __future__ import annotations

from typing import Dict, List, Optional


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
    """The events of each ID on each stimulus channel that holds any: a row per channel and a column per ID, or,
    with more IDs than channels, turned (a row per ID, a column per channel), so the table stays narrow."""
    chans = {ch: counts for ch, counts in stim.items() if counts}
    if not chans:
        return None
    all_ids = sorted({e for counts in chans.values() for e in counts}, key=lambda x: (len(str(x)), str(x)))
    return _by_id(chans, all_ids) if len(all_ids) > len(chans) else _by_channel(chans, all_ids)


def _by_id(chans: dict, all_ids: list) -> dict:
    """The events per stimulus channel turned: a row per ID, a column per channel, each channel's total last."""
    rows = [[f"ID {e}"] + [str(counts.get(e, "")) for counts in chans.values()] for e in all_ids]
    rows.append(["Total"] + [str(sum(counts.values())) for counts in chans.values()])
    return {"header": ["Event ID"] + list(chans), "rows": rows,
            "note": "Each column is a stimulus channel, each row a trigger ID; the last row is each channel's "
                    "total."}


def _by_channel(chans: dict, all_ids: list) -> dict:
    """The events per stimulus channel: a row per channel, a column per ID, its total last."""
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
        label = _get(btt, uid) or f"ID {uid}"
        x = [onsets[i] for i, e in enumerate(eids) if e == uid]
        row = f"events.tsv {label}: {len(x)} event{'s' if len(x) != 1 else ''}"
        data.append({"type": "scatter", "x": arr(x), "y": [row] * len(x), "mode": "markers",
                     "name": row,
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
        row = f"{ch}: {total} event{'s' if total != 1 else ''}"
        data.append({"type": "scatter", "x": [0], "y": [row], "mode": "markers",
                     "name": row, "marker": {"color": f"@p:series.{j % 8}", "size": 10, "symbol": "square"},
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
    # each count inside its bar, or above it where the bar is too short to hold it (an ID seen once); never wider
    # than its bar ("constraintext"), so two counts side by side do not meet, and hidden where the bar is too narrow
    # for it at 9 px (the hover and the tables give it)
    counts = {"textposition": "auto", "textangle": 0, "insidetextanchor": "end", "constraintext": "both",
              "cliponaxis": False}
    data = [{"type": "bar", "x": labels, "y": before, "name": "Events found", "marker": {"color": "@p:series.0"},
             "text": before, **counts},
            {"type": "bar", "x": labels, "y": after, "name": "Epochs used (after merging)",
             "marker": {"color": "@p:series.1"}, "text": after, **counts}]
    return spec(data, {"barmode": "group", "xaxis": axis("Event ID and trial type"), "yaxis": axis("Count"),
                       "uniformtext": {"minsize": 9, "mode": "hide"},
                       "margin": {"l": 10, "r": 10, "t": 24, "b": 10}, "showlegend": True,
                       "legend": {"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"}},
                kind="Bar", size=((360, 320), (620, 380)), help=help)


def _id_counts(es: dict, key: str, ids) -> List[int]:
    """How many of each ID a count of the event summary holds (0 for an ID it does not name)."""
    counts = es.get(key) or {}
    return [int(_get(counts, e) or 0) for e in ids]


__all__ = ["SOURCES", "per_id", "tables", "timeline"]
