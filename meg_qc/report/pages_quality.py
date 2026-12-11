"""The subject report's Events and Quality index pages (M3.3), and the GQI's bar."""
from __future__ import annotations

from typing import List, Optional, Tuple


from meg_qc.report.figures import events as V
from meg_qc.report.figures import stimulus as ST
from meg_qc.report.figures.common import num
from meg_qc.report.markup import E, kv, table
from meg_qc.report.page import Key, Page, Section
from meg_qc.report.palette import gqi_band, gqi_text_color

PENALTY_WORDS = {"ch": "channels (STD, PtP)", "corr": "heartbeats and blinks", "mus": "muscle", "psd": "PSD noise"}
METRIC_WORDS = {"bad_pct": "Noisy and flat channels, mean share (%)", "std_pct": "Noisy and flat epochs by STD (%)",
                "ptp_pct": "Noisy and flat epochs by PtP (%)", "ecg_pct": "Channels correlated with the heartbeats (%)",
                "eog_pct": "Channels correlated with the blinks (%)",
                "muscle_pct": "Muscle events as the GQI scores them: 100 x events / scored samples (%)",
                "psd_noise_pct": "PSD noise share (%)"}


def gqi_bar(g: dict, *, help: Optional[str] = None) -> Optional[dict]:
    from meg_qc.report.figures.common import spec

    value = g.get("GQI")
    if value is None:
        return None
    v = float(value)
    word, color = gqi_band(v)
    pen = g.get("GQI_penalties") or {}
    tokens = {"ch": "@p:metric.STD", "corr": "@p:metric.ECG", "mus": "@p:metric.Muscle", "psd": "@p:metric.PSD"}
    data = [{"type": "bar", "orientation": "h", "y": ["GQI"], "x": [v], "name": f"GQI {num(v, 4)} ({word})",
             "marker": {"color": color, "line": {"width": 1, "color": "@u:surface"}},
             "hovertemplate": f"GQI %{{x:.2f}} ({word})<extra></extra>", "text": [f"{num(v, 4)} {word}"],
             "textposition": "inside", "insidetextanchor": "start",
             "textfont": {"color": gqi_text_color(color), "size": 13}}]
    for k, x in pen.items():
        data.append({"type": "bar", "orientation": "h", "y": ["GQI"], "x": [float(x)],
                     "name": f"{PENALTY_WORDS.get(k, k)}: {num(float(x), 3)} points",
                     "marker": {"color": tokens.get(k, "@p:metric.GQI"),
                                "pattern": {"shape": "/", "fillmode": "overlay", "fgcolor": "@u:surface", "fgopacity": 0.55}},
                     "hovertemplate": f"{PENALTY_WORDS.get(k, k)}: %{{x:.2f}} points lost<extra></extra>"})
    from meg_qc.report.figures.common import axis

    return spec(data, {"barmode": "stack", "xaxis": axis("points of 100", range=[0, 100], dtick=10),
                       "yaxis": {"visible": False}, "margin": {"l": 10, "r": 10, "t": 10, "b": 10},
                       "legend": {"orientation": "h", "x": 0, "y": 1.04, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)",
                                  "traceorder": "normal"},
                       "showlegend": True}, kind="Bar", size=((360, 280), (900, 300)), help=help)


def muscle_rate(n_events, seconds) -> str:
    """Muscle events in the one way every page says them: the count and the rate per minute ("35 events, 1.75 per
    minute"); the count alone without the seconds scored."""
    try:
        n = int(n_events or 0)
    except (TypeError, ValueError):
        return "n/a"
    try:
        minutes = float(seconds) / 60.0
    except (TypeError, ValueError):
        minutes = 0.0
    words = f"{n} event{'s' if n != 1 else ''}"
    return f"{words}, {num(n / minutes)} per minute" if minutes > 0 else words


class EventAndQualityPages:
    """The Events and Quality index pages of :class:`meg_qc.report.subject.Builder`."""

    # ------------------------------------------------------------------ Events
    def page_events(self, entry) -> Page:
        fam = "subject.events"
        noisy = tuple(s.strip() for s in str(self.setting("Epoching", "noisy_stim_channels", "") or "").split(",") if s.strip())
        try:
            event_dur = float(self.setting("Epoching", "event_dur", 0.002) or 0.002)
        except (TypeError, ValueError):
            event_dur = 0.002

        def tab_key(which):
            def inner(r):
                t = V.tables(r.events).get(which)
                if not t:
                    return None
                body = (table(t["header"], [[E(c) for c in row] for row in t["rows"]],
                              num_cols=tuple(range(2, len(t["header"]))) if which != "per_channel"
                              else tuple(range(1, len(t["header"])))) if t["rows"] else "")
                return Key(html=body + f"<p class='note'>{E(t['note'])}</p>")
            return inner

        def fig_key(fn, help_):
            def inner(r):
                sid = self.add(fn(r.events, help=help_)) if r.events else None
                return Key(views={"e": [sid]}) if sid else None
            return inner

        stim_views: List[Tuple[str, str]] = []

        def stim_key(r):
            df = r.stimulus
            if df is None or "time" not in df:
                return None
            time = df["time"].to_numpy(float)
            with_events, _without = ST.stimulus_split(df, noisy)
            views, notes = {}, {}
            sfreq = float(r.info["sfreq"]) if r.info is not None else None
            for ch in with_events:
                spec = ST.stimulus_channel(time, df[ch].to_numpy(float), ch, sfreq=sfreq, event_dur=event_dur,
                                          help="stimulus_channel")
                views[ch] = [self.add(spec)]
                notes[ch] = E(spec.get("note", ""))
                if (ch, ch) not in stim_views:
                    stim_views.append((ch, ch))
            return Key(views=views, notes=notes) if views else None

        def stim_list(r):
            df = r.stimulus
            if df is None or "time" not in df:
                return None
            with_events, without = ST.stimulus_split(df, noisy)
            n = len(with_events)
            text = (f"{n} stimulus channel{'s hold' if n != 1 else ' holds'} events and {'are' if n != 1 else 'is'} "
                    "drawn above"
                    + (f" ({', '.join(with_events)})" if with_events else "") + ".")
            if without:
                text += " Not drawn, because they hold no event: " + "; ".join(f"{c} ({why})" for c, why in without) + "."
            return Key(html=f"<p>{E(text)}</p>")

        stim_keys = self.keys_for(stim_key, types=False)
        return self.page(entry, [
            Section("Epoching", "ev-epoching", [
                self.note_card(f"{fam}.epochs", "ev-note", "STIMULUS", "What the calculation noted about the events"),
                self.card(f"{fam}.epochs", "ev-epochs", "Epoching summary", self.keys_for(tab_key("epochs"), types=False),
                          width="half", help="events_epoch_summary"),
                self.card(f"{fam}.bids_events", "ev-bids", "BIDS events", self.keys_for(tab_key("bids"), types=False),
                          width="half", help="events_bids_summary")]),
            Section("Over the recording", "ev-over", [
                self.card(f"{fam}.timeline", "ev-timeline", "Event timeline: the events.tsv and the stimulus channels",
                          self.keys_for(fig_key(V.timeline, "events_timeline"), types=False), help="events_timeline"),
                self.card(f"{fam}.per_id", "ev-bar", "Events per ID: found and used for epochs",
                          self.keys_for(fig_key(V.per_id, "events_per_id"), types=False), width="half",
                          help="events_per_id"),
                self.card(f"{fam}.per_channel", "ev-chan", "Events per stimulus channel",
                          self.keys_for(tab_key("per_channel"), types=False), width="half",
                          help="events_per_stim_channel")]),
            Section("Stimulus channels", "ev-stim", [
                self.card(f"{fam}.stimulus_channels", "ev-stim", "Stimulus channels with events", stim_keys,
                          views=stim_views, help="stimulus_channel",
                          empty="No stimulus channel of this recording holds an event."),
                self.card(f"{fam}.stimulus_channels", "ev-stim-list", "Stimulus channels without events",
                          self.keys_for(stim_list, types=False))])],
            uses=("rec",))

    # ------------------------------------------------------------------ Quality index
    def page_gqi(self, entry) -> Page:
        fam = "subject.gqi"
        if not self.data.attempts:
            return self.page(entry, [Section("No data", "gqi-none", [])], uses=(),
                             absent="No GQI attempt was found for this subject's recordings.")
        bar_keys, table_keys = [], []
        for r in self.data.recordings:
            for a, g in self.data.gqi_of(r):
                sid = self.add(gqi_bar(g, help="gqi_attempts"))
                if sid:
                    bar_keys.append(Key(rec=r.key, attempt=str(a), views={"g": [sid]}))
                table_keys.append(Key(rec=r.key, attempt=str(a),
                                      html=self.gqi_table(a, g, (r.summary.get("muscle") or {}).get("seconds"))))
        return self.page(entry, [
            Section("The GQI", "gqi-values", [
                self.card(f"{fam}.values", "gqi-bar", "The GQI and the points each part took away", bar_keys,
                          help="gqi_attempts", empty="No GQI attempt holds this recording.")]),
            Section("What it scored", "gqi-scored", [
                self.card(f"{fam}.scored", "gqi-table", "What the GQI scored and the attempt's settings", table_keys)])],
            uses=("rec", "attempt"))

    def gqi_table(self, attempt: int, g: dict, seconds=None) -> str:
        value = g.get("GQI")
        v = float(value) if value is not None else float("nan")
        word, color = gqi_band(v)
        rows = _scored_rows(g, seconds) + self._attempt_settings(attempt)
        return (f"<div class='gqi-item'><span class='gqi-badge' style='background:{color};color:{gqi_text_color(color)}'>"
                f"<span class='gqi-num'>{num(v, 4)}</span><span class='gqi-word'>{E(word)}</span></span>"
                f"<span class='gqi-meta'>of 100, attempt {attempt}</span></div>" + kv(rows))

    def _attempt_settings(self, attempt: int):
        """The [GlobalQualityIndex] settings of a GQI attempt, as rows ([] when its settings are not stored)."""
        settings = self.data.gqi_settings.get(attempt)
        if settings is None:
            return []
        from meg_qc.report.reading import ini_file_values

        vals = ini_file_values(settings.path).get("GlobalQualityIndex", {})
        return [[f"[GlobalQualityIndex] {k}", str(x)] for k, x in vals.items()]


def _scored_rows(g: dict, seconds=None):
    """What a GQI attempt scored: its metrics (the muscle events said as every page says them, then as the GQI
    scores them), the points each part took away, its parameters and references."""
    rows = []
    for k, x in _items(g, "GQI_metrics"):
        if k == "muscle_pct":
            rows.append(["Muscle events", muscle_rate(dict(_items(g, "Muscle_events")).get("# Muscle Events"), seconds)])
        rows.append([METRIC_WORDS.get(k, k), _metric_text(x)])
    rows += [[f"Penalty: {PENALTY_WORDS.get(k, k)}", num(float(x))] for k, x in _items(g, "GQI_penalties")]
    rows += [[f"Parameter {k}", str(x)] for k, x in _items(g, "parameters")]
    rows += [[f"Reference {k.replace('_', ' ')}", str(x)] for k, x in _items(g, "references")]
    return rows


def _items(g: dict, key: str):
    """The (name, value) pairs a GQI summary holds under ``key`` (none when it holds no such block)."""
    return (g.get(key) or {}).items()


def _metric_text(x) -> str:
    """A scored metric's value as text (a number written as the report writes numbers; "not measured" for none, which
    the GQI stores for a measure the recording has no value of)."""
    if x is None:
        return "not measured"
    return num(x) if isinstance(x, (int, float)) else str(x)


__all__ = ["EventAndQualityPages", "METRIC_WORDS", "PENALTY_WORDS", "gqi_bar", "muscle_rate"]
