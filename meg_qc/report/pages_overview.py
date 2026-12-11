"""The subject report's Overview and What to look at (M3.3): the recording in short, the quality index, the key
numbers, the notes, what the thresholds flag and the channels that stand out."""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

from meg_qc.report.figures.common import num, percent
from meg_qc.report.markup import E, as_float, table
from meg_qc.report.page import Key, Page, Section
from meg_qc.report.notes import note_box
from meg_qc.report.pages_quality import PENALTY_WORDS, muscle_rate
from meg_qc.report.palette import gqi_band, gqi_text_color
from meg_qc.report.reading import TYPE_LABEL, TYPE_WORDS, RecordingData


class OverviewPages:
    """The Overview and What to look at of :class:`meg_qc.report.subject.Builder`."""

    # ------------------------------------------------------------------ Overview
    def page_overview(self, entry) -> Page:
        cards = [
            self.card("subject.overview.summary", "ov-short", "In short", self.keys_for(self.in_short), width="half"),
            self.card("subject.overview.gqi", "ov-gqi", "Quality index (GQI)", self.keys_for(self.gqi_badges, types=False),
                      width="half", empty="No GQI attempt holds this recording."),
            self.card("subject.overview.numbers", "ov-kpi", "Key numbers", self.keys_for(self.kpis)),
            self.card("subject.overview.recordings", "ov-recs", "The subject's recordings", [Key(html=self.recordings())]),
            self.card("subject.overview.notes", "ov-notes", "What the calculation noted",
                      self.keys_for(self.notes_html, types=False)),
        ]
        return self.page(entry, [Section("At a glance", "ov-glance", cards[:3]),
                                 Section("Recordings and notes", "ov-more", cards[3:])],
                         uses=("rec", "type", "attempt"))

    def amp(self, r, measure, t):
        return r.amplitude(measure, t) if t in r.types else None

    def noise_of(self, r: RecordingData, t: str):
        """The noise peaks of a channel type's average spectrum (None without any)."""
        sp = r.spectra(t)
        return sp.noise if sp is not None and sp.noise is not None and len(sp.noise) else None

    def in_short(self, r: RecordingData, t: str) -> Optional[Key]:
        text = self._short_flags(r, t)
        out = f"<p class='insh'>{' '.join(self._short_facts(r, t))}"
        if text:
            out += f" <span data-qc-inline='1'>{text}</span>"
        return Key(html=out + "</p>")

    def _short_facts(self, r: RecordingData, t: str):
        """In short, what was recorded: its length and channels, the STD's spread, the aperiodic exponent."""
        dur = r.duration or 0.0
        n = (r.summary.get("channel_types") or {}).get(t, {}).get("n_channels")
        length = f"{dur / 60:.1f} minutes" if dur >= 120 else f"{dur:.0f} seconds"
        parts = [f"{length} of {n} {TYPE_WORDS[t]} ({E(r.label)})."]
        std = self.amp(r, "std", t)
        if std is not None and np.isfinite(std.values).any():
            parts.append(f"The STD of a channel over the recording has a median of <b>{num(float(np.nanmedian(std.values)))} "
                         f"{E(std.unit)}</b>, from {num(float(np.nanmin(std.values)))} to {num(float(np.nanmax(std.values)))}.")
        ap = r.aperiodic(t)
        if ap is not None and ap.summary.get("exponent") is not None:
            parts.append(f"The aperiodic exponent of the average spectrum is {num(ap.summary['exponent'])}.")
        return parts

    def _short_flags(self, r: RecordingData, t: str) -> str:
        """In short, what the quality checks flag (shown with QC on)."""
        std, ptp = self.amp(r, "std", t), self.amp(r, "ptp", t)
        qc = []
        if std is not None:
            qc.append(f"By STD <b>{len(std.noisy)}</b> {'channel is' if len(std.noisy) == 1 else 'channels are'} noisy and "
                      f"<b>{len(std.flat)}</b> flat")
        if ptp is not None:
            qc.append(f"by PtP {len(ptp.noisy)} noisy and {len(ptp.flat)} flat")
        text = ("; ".join(qc) + ".") if qc else ""
        noise = self.noise_of(r, t)
        if noise is not None:
            text += f" The noise peaks hold <b>{percent(100 * float(noise['share'].sum()))}</b> of the average spectrum."
        return text + self._following(r, t)

    def _following(self, r: RecordingData, t: str) -> str:
        text = ""
        for kind, word in (("ecg", "heartbeats"), ("eog", "blinks")):
            c = r.correlated(kind, t)
            if c is not None:
                hi = int(np.sum(np.abs(c.corr) > self.threshold))
                text += (f" {hi} {'channel follows' if hi == 1 else 'channels follow'} the {word} closely "
                         f"(|r| above {num(self.threshold)}).")
        return text

    def gqi_badges(self, r: RecordingData) -> Optional[Key]:
        items = []
        for a, g in self.data.gqi_of(r):
            value = g.get("GQI")
            v = float(value) if value is not None else float("nan")
            word, color = gqi_band(v)
            pen = g.get("GQI_penalties") or {}
            lost = ", ".join(f"{PENALTY_WORDS.get(k, k)} {num(float(x), 3)}" for k, x in pen.items())
            items.append(f"<div class='gqi-item'><span class='gqi-badge' style='background:{color};color:"
                         f"{gqi_text_color(color)}'><span class='gqi-num'>{num(v, 4)}</span><span class='gqi-word'>"
                         f"{E(word)}</span></span><span class='gqi-meta'>of 100, attempt {a}"
                         + (f"; points lost: {E(lost)}" if lost else "") + "</span></div>")
        if not items:
            return None
        return Key(html=f"<div class='gqi-list'>{''.join(items)}</div><p class='note'><a href='#gqi'>The quality index and "
                        "its parts</a></p>")

    def kpis(self, r: RecordingData, t: str) -> Optional[Key]:
        tiles = (self._amplitude_tiles(r, t) + _drift_tiles(r, t) + self._spectrum_tiles(r, t)
                 + self._artifact_tiles(r, t) + self._muscle_head_tiles(r, t))
        if not tiles:
            return None
        return Key(html=f"<div class='kpis'>{''.join(tiles)}</div>")

    def _amplitude_tiles(self, r: RecordingData, t: str):
        n = (r.summary.get("channel_types") or {}).get(t, {}).get("n_channels") or 0
        std, ptp = self.amp(r, "std", t), self.amp(r, "ptp", t)
        tiles = []
        if std is not None and np.isfinite(std.values).any():
            tiles.append(_tile("STD over the recording, median", num(float(np.nanmedian(std.values))), std.unit,
                               f"of {n} {TYPE_WORDS[t]}", "#std"))
            tiles.append(_tile("Noisy channels by STD", str(len(std.noisy)), f"of {n}",
                               f"{percent(100 * len(std.noisy) / n if n else 0)}; flat {len(std.flat)}", "#std", True,
                               bool(std.noisy)))
        if ptp is not None:
            tiles.append(_tile("Noisy channels by PtP", str(len(ptp.noisy)), f"of {n}",
                               f"{percent(100 * len(ptp.noisy) / n if n else 0)}; flat {len(ptp.flat)}", "#ptp", True,
                               bool(ptp.noisy)))
        return tiles

    def _spectrum_tiles(self, r: RecordingData, t: str):
        tiles = []
        ct = (r.summary.get("channel_types") or {}).get(t, {})
        if ct.get("mains_ratio") is not None:
            tiles.append(_tile("Mains share, mean of the channels", percent(100 * float(ct["mains_ratio"]), 2), "",
                               "of each channel's amplitude spectrum within 1 Hz of the mains frequency", "#psd"))
        noise = self.noise_of(r, t)
        if noise is not None:
            tiles.append(_tile("Noise peaks", percent(100 * float(noise["share"].sum())), "",
                               "of the average spectrum, at " + ", ".join(f"{float(f):g}" for f in noise["frequency"])
                               + " Hz", "#psd", True))
        ap = r.aperiodic(t)
        if ap is not None and ap.summary.get("exponent") is not None:
            tiles.append(_tile("Aperiodic exponent", num(ap.summary["exponent"]), "",
                               f"R² {num(ap.summary.get('r_squared'), 2)}; channels' median "
                               f"{num(ap.summary.get('exponent_median'))}", "#psd"))
        return tiles

    def _artifact_tiles(self, r: RecordingData, t: str):
        tiles = []
        for kind, word in (("ecg", "heartbeats"), ("eog", "blinks")):
            c = r.correlated(kind, t)
            if c is None:
                continue
            refs = r.references(kind)
            rate = refs[0].info.get("events_rate_per_min") if refs else ""
            hi = int(np.sum(np.abs(c.corr) > self.threshold))
            ranked, apart = _apart(c)
            share = percent(100 * hi / len(c.names)) + apart
            tiles.append(_tile(f"{kind.upper()}: channels above |r| {num(self.threshold)}", str(hi),
                               f"of {len(c.names)}{ranked}",
                               f"{share}; {word} {num(as_float(rate))} per minute" if rate else share,
                               f"#{kind}", True, hi / max(1, len(c.names)) > 0.3))
        return tiles

    def _muscle_head_tiles(self, r: RecordingData, t: str):
        tiles = []
        mus = r.summary.get("muscle") or {}
        if mus and mus.get("channel_type") == t:
            tiles.append(_tile("Muscle events", str(mus.get("n_events", 0)), "",
                               f"{muscle_rate(mus.get('n_events'), mus.get('seconds')).split(', ', 1)[-1]}; z above "
                               f"the threshold, on {TYPE_WORDS.get(t, t)}", "#muscle", True,
                               bool(mus.get("n_events"))))
        rv = r.summary.get("recording_values") or {}
        if rv.get("head_max_displacement") is not None:
            tiles.append(_tile("Head: largest displacement", num(rv["head_max_displacement"]), "mm",
                               f"framewise mean {num(rv.get('head_fd_mean'))} mm", "#head"))
        return tiles

    def recordings(self) -> str:
        rows = []
        for r in self.data.recordings:
            cts = r.summary.get("channel_types") or {}
            measures = sorted({m for t in r.types for m in (cts.get(t, {}).get("metrics") or [])})
            rows.append([E(r.key), E(r.label), f"{r.duration:.1f}&#160;s" if r.duration is not None else "n/a",
                         E(", ".join(f"{cts[t].get('n_channels')} {TYPE_LABEL[t]}" for t in r.types if t in cts)),
                         E(", ".join(measures))])
        return table(["Recording", "Task and run", "Duration", "Channels", "Quality metrics computed"], rows,
                     num_cols=(2,))

    def notes_html(self, r: RecordingData) -> Optional[Key]:
        boxes, said = [], set()
        for section, label in (("INITIAL_INFO", "Recording"), ("STD", "STD"), ("PTP_MANUAL", "PtP"), ("PSD", "PSD"),
                               ("ECG", "ECG"), ("EOG", "EOG"), ("MUSCLE", "Muscle"), ("HEAD", "Head motion"),
                               ("STIMULUS", "Events")):
            # each line once: the calculation repeats some (the same line in two measures, or twice in one)
            lines = [x for x in dict.fromkeys(r.notes(section)) if x not in said]
            said.update(lines)
            if lines:
                # one measure's note is one note, its lines together (as its measure's page shows it)
                warn = any(re.search(r"megnet stands|reconstruct|no usable|not found|could not|failed|did not pass|"
                                     r"no heartbeat", line, re.I) for line in lines)
                boxes.append(note_box(lines, label, bool(warn)))
        return Key(html=f"<div class='notes'>{''.join(boxes)}</div>" if boxes else
                   "<p class='note'>The calculation noted nothing for this recording.</p>")

    # ------------------------------------------------------------------ What to look at
    def page_findings(self, entry) -> Page:
        cards = [self.card("subject.findings.flags", "fd-ranked", "What the thresholds flag, largest share first",
                           self.keys_for(self.ranked), sub=RANK_RULE),
                 self.card("subject.findings.outliers", "fd-outliers", "Channels that stand out from their type",
                           self.keys_for(self.outliers))]
        # no card: no channel of the subject's recordings measured (none of the types [GENERAL] ch_types names)
        absent = "" if any(cards) else NOTHING_MEASURED
        return self.page(entry, [Section("What stands out", "fd-top", cards)], absent=absent)

    def ranked(self, r: RecordingData, t: str) -> Optional[Key]:
        items = (self._amplitude_items(r, t) + _drift_items(r, t) + self._following_items(r, t)
                 + self._spectrum_items(r, t) + _muscle_head_items(r, t))
        if not items:
            return None
        items.sort(key=lambda x: (x[0] is None, -(x[0] or 0.0), -(x[5] if len(x) > 5 else 0.0)))
        return Key(html=f"<div class='ranked'>{_ranked_rows(items)}</div>")

    def _amplitude_items(self, r: RecordingData, t: str):
        items = []
        n = (r.summary.get("channel_types") or {}).get(t, {}).get("n_channels") or 0
        for measure, fam in (("std", "STD"), ("ptp", "PtP")):
            a = self.amp(r, measure, t)
            if a is not None:
                items += _flag_items(a, measure, fam, n)
        return items

    def _following_items(self, r: RecordingData, t: str):
        items = []
        for kind, word in (("ecg", "heartbeats"), ("eog", "blinks")):
            c = r.correlated(kind, t)
            if c is not None:
                hi = [nm for nm, rr in zip(c.names, c.corr) if abs(rr) > self.threshold]
                ranked, apart = _apart(c)
                items.append((100 * len(hi) / len(c.names), f"{len(hi)} of {len(c.names)}{ranked} channels follow the "
                              f"{word} (|r| above {num(self.threshold)}{apart})", f"#{kind}", hi, kind.upper()))
        return items

    def _spectrum_items(self, r: RecordingData, t: str):
        noise = self.noise_of(r, t)
        if noise is None:
            return []
        share = 100 * float(noise["share"].sum())
        return [(share, f"{percent(share)} of the average spectrum in noise peaks at "
                 + ", ".join(f"{float(f):g}" for f in noise["frequency"]) + " Hz", "#psd", [], "PSD")]

    def outliers(self, r: RecordingData, t: str) -> Optional[Key]:
        rows = self._amplitude_outliers(r, t) + _aperiodic_outliers(r, t)
        if not rows:
            return Key(html="<p class='note'>No channel stands 3 or more interquartile ranges from its type's median by "
                            "STD, PtP or the aperiodic exponent.</p>")
        return Key(html="<p class='note'>Channels 3 or more interquartile ranges from their type's median (the robust "
                        "z score MEEGqc's summaries use), largest first.</p>"
                        + table(["Quality metric", "Channel", "Brain area", "Value", "Robust z"], rows, num_cols=(3, 4)))

    def _amplitude_outliers(self, r: RecordingData, t: str):
        from meg_qc.summaries import robust_normalize

        rows = []
        for measure, what in (("std", "STD"), ("ptp", "PtP")):
            a = self.amp(r, measure, t)
            if a is None:
                continue
            z = robust_normalize(np.asarray(a.values, float))
            for i in _far(z):
                rows.append([f"<a href='#{measure}'>{E(what)}</a>", E(a.names[i]), E(r.area_of().get(a.names[i], "")),
                             f"{num(a.values[i])} {E(a.unit)}", f"{num(z[i], 2)}"])
        return rows


def _tile(label, value, of="", sub="", href="", qc=False, flagged=False) -> str:
    """A key number's tile: its label, value (and what it is of), a line under it and a link to its page."""
    attrs = " data-qc='1'" if qc else ""
    return (f"<div class='kpi{' flagged' if flagged else ''}'{attrs}><span class='k-label'>{E(label)}</span>"
            f"<span class='k-value'>{value}<span class='k-of'>{E(of)}</span></span><span class='k-sub'>"
            f"{sub}</span>" + (f"<a href='{href}'>Open</a>" if href else "") + "</div>")


def _flag_items(a, measure: str, fam: str, n: int):
    """What a measure flags, as ranked items: its noisy and flat channels, and (with epochs) epochs."""
    items = []
    for key, word in (("noisy", "noisy"), ("flat", "flat")):
        names = getattr(a, key)
        items.append((100 * len(names) / n if n else 0, f"{len(names)} of {n} channels {word} by {fam}",
                      f"#{measure}", names, fam))
    if a.epochs:
        for key, word in (("noisy_epochs", "noisy"), ("flat_epochs", "flat")):
            eps = getattr(a, key)
            items.append((100 * len(eps) / len(a.epochs), f"{len(eps)} of {len(a.epochs)} epochs {word} by {fam}",
                          f"#{measure}", [str(e) for e in eps], fam))
    return items


#: How What to look at orders the flags (its card says it).
RANK_RULE = ("Ranked by the share each flag takes of its whole (the channels, the epochs, the average spectrum or the "
             "seconds), largest first; muscle events are counted, not a share of anything: they follow the shares, "
             "with their rate per minute.")


def _apart(c) -> tuple:
    """How a type's channels against a reference are counted when the calculation did not rank some (flat at the
    events): (" ranked", "; not ranked: MEG0311"); ("", "") when it ranked every one."""
    if not c.not_ranked:
        return "", ""
    return " ranked", f"; not ranked: {', '.join(c.not_ranked)}"


def _drift_tiles(r: RecordingData, t: str):
    """The drift's key numbers: the channels' median drift size and (QC) the drifting channels."""
    d = r.drift(t)
    if d is None or not np.isfinite(d.size).any():
        return []
    n = len(d.names)
    return [_tile("Drift, median of the channels", num(float(np.nanmedian(d.size))), d.unit,
                  f"slow part below {num(d.settings.get('freq_max'))} Hz", "#drift"),
            _tile("Drifting channels", str(len(d.drifting)), f"of {n}",
                  percent(100 * len(d.drifting) / n if n else 0), "#drift", True, bool(d.drifting))]


def _drift_items(r: RecordingData, t: str):
    """What the drift threshold flags, as a ranked item: the share of drifting channels."""
    d = r.drift(t)
    if d is None or not d.names:
        return []
    n = len(d.names)
    return [(100 * len(d.drifting) / n, f"{len(d.drifting)} of {n} channels drifting", "#drift", d.drifting, "Drift")]


def _muscle_head_items(r: RecordingData, t: str):
    items = []
    mus = r.summary.get("muscle") or {}
    if mus and mus.get("channel_type") == t and mus.get("seconds"):
        n = mus.get("n_events") or 0
        rate = 60.0 * n / float(mus["seconds"])
        items.append((None, f"{n} muscle events in {mus.get('seconds')} seconds scored", "#muscle", [], "Muscle",
                      rate, muscle_rate(n, mus.get("seconds")).split(", ", 1)[-1]))
    rv = r.summary.get("recording_values") or {}
    if rv.get("head_fd_percent") is not None:
        items.append((float(rv["head_fd_percent"]), f"{percent(rv['head_fd_percent'])} of the seconds move more than "
                      "the framewise displacement threshold", "#head", [], "Head"))
    return items


#: What to look at without a value to rank: the calculation measured no channel of the subject's recordings.
NOTHING_MEASURED = ("Nothing to rank: no channel of this subject's recordings has a measured value. What the "
                    "calculation noted of each recording is on the Overview.")


def _ranked_rows(items) -> str:
    """Each flag a row leading to its page: its family, its words and names, its share with a bar (a counted flag,
    muscle, its rate in words, without a bar)."""
    return "".join(
        f"<a class='rk' href='{it[2]}'><span class='fam'>{E(it[4])}</span><span>{E(it[1])}<span class='names'>"
        f"{E(', '.join(it[3][:16]))}{' and more' if len(it[3]) > 16 else ''}</span></span>{_share_cell(it)}</a>"
        for it in items)


def _share_cell(item) -> str:
    share = item[0]
    if share is None:
        return f"<span class='share rate'>{E(item[6])}</span>"
    return (f"<span class='share'>{percent(share)}<span class='bar'><i style='width:{min(100.0, share):.1f}%'></i>"
            "</span></span>")


def _far(z):
    """The (at most eight) channels 3 or more robust z from their type's median, farthest first."""
    return [i for i in np.argsort(-np.abs(np.nan_to_num(z))) if np.isfinite(z[i]) and abs(z[i]) >= 3][:8]


def _aperiodic_outliers(r: RecordingData, t: str):
    from meg_qc.summaries import robust_normalize

    ap = r.aperiodic(t)
    if ap is None:
        return []
    z = robust_normalize(np.asarray(ap.exponent, float))
    return [["<a href='#psd'>Aperiodic exponent</a>", E(ap.names[i]), E(r.area_of().get(ap.names[i], "")),
             num(ap.exponent[i]), f"{num(z[i], 2)}"] for i in _far(z)]


__all__ = ["OverviewPages"]
