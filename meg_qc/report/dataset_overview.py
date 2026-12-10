"""The dataset report's Overview (M3.3c2): the dataset in a few sentences, then the GQI of every recording beside the
key numbers (two cards of about one height: the sentences beside the GQI's figure left most of the row empty, D1),
every measure of every recording (the summary strip), and how to read the report.
"""
from __future__ import annotations

import numpy as np

from meg_qc.report.dataset_findings import RANKED, measure_unit
from meg_qc.report.dataset_measures import FAMILIES, Stat, unit_of
from meg_qc.report.dataset_reading import ALL_TASKS, FLAG_UNITS, FLAG_WORDS, FLAGS
from meg_qc.report.figures import groups as Gr
from meg_qc.report.figures.common import num, percent
from meg_qc.report.markup import E, as_float
from meg_qc.report.page import Key, Page, Section
from meg_qc.report.palette import gqi_band, gqi_text_color
from meg_qc.report.reading import TYPE_WORDS

#: The summary strip's value of each family (the one the dataset reports always drew), then the aperiodic
#: exponent and head motion.
STRIP = (("std", Stat("std_mean", "STD, mean of the channels")), ("ptp", Stat("ptp_mean", "PtP, mean of the channels")),
         ("drift", Stat("drift_median", "Drift, median of the channels")),
         ("psd", Stat("mains_ratio", "Mains share of the spectrum", 100.0)),
         ("psd", Stat("aperiodic_exponent", "Aperiodic exponent of the average spectrum")), ("ecg", Stat("ecg_mean_abs_corr", "ECG: mean |r| of the channels")),
         ("eog", Stat("eog_mean_abs_corr", "EOG: mean |r| of the channels")),
         ("muscle", Stat("muscle_mean", "Muscle score, mean over the recording")))
#: The flags the key numbers show, and a share above which a tile is marked.
KEY_FLAGS = ("std_noisy_ch", "drift_ch", "ecg_high", "eog_high", "muscle_rate")
MARKED_SHARE = 25


class OverviewPages:
    """The Overview of :class:`meg_qc.report.dataset.Builder`."""

    def page_overview(self, entry) -> Page:
        strip = [self.strip_card(fam, st) for fam, st in STRIP] + [self.head_strip_card()]
        return self.page(entry, [
            Section("At a glance", "ov-glance", [
                self.card("dataset.overview.facts", "ov-short", "In short", self.per_type(self.in_short)),
                self.card("dataset.overview.gqi", "ov-gqi", "Quality index (GQI) of every recording",
                          self.per_attempt(self.gqi_overview), width="half", help="dataset_gqi",
                          empty="No GQI attempt holds a recording of this dataset."),
                self.card("dataset.overview.facts", "ov-facts", "Key numbers", self.per_type(self.key_numbers),
                          width="half")]),
            Section("Each quality metric, one dot per recording", "ov-strip", strip,
                    text="Every recording's value of each quality metric, by task; a dot is a recording (hover for "
                         "which). Open a family in the menu for its channels, epochs and maps."),
            Section("How to read this report", "ov-guide", [
                self.card("dataset.overview.guide", "ov-guide", "How to read this report", [Key(html=GUIDE)])])],
            uses=("type", "attempt"))

    def in_short(self, t: str) -> Key | None:
        """The dataset of one channel type in a few sentences (what the thresholds flag tagged as QC)."""
        recs = self.recs(ALL_TASKS, t)
        if not recs:
            return None
        unit = unit_of(FAMILIES["std"], t, recs)
        std = np.array([r.value(t, "std_median") for r in recs])
        parts = [f"{len(recs)} recordings of {len({r.subject for r in recs})} subjects with {TYPE_WORDS[t]}"
                 f" ({', '.join(self.data.tasks)})."]
        if np.isfinite(std).any():
            parts.append(f"A recording's median channel STD is <b>{num(float(np.nanmedian(std)))} {E(unit)}</b> "
                         f"in the middle recording, from {num(float(np.nanmin(std)))} to {num(float(np.nanmax(std)))}.")
        ap = np.array([r.value(t, "aperiodic_exponent") for r in recs])
        if np.isfinite(ap).any():
            parts.append(f"The aperiodic exponent of the average spectrum is {num(float(np.nanmedian(ap)))} in the "
                         "middle recording.")
        flags = _flag_sentence(recs, t)
        out = f"<p class='insh'>{' '.join(parts)}"
        if flags:
            out += f" <span data-qc-inline='1'>{flags}</span>"
        return Key(html=out + "</p>")

    def key_numbers(self, t: str) -> Key | None:
        """One channel type's key numbers as tiles: subjects, recordings, the measures and (QC) the flags."""
        recs = self.recs(ALL_TASKS, t)
        if not recs:
            return None
        tiles = [_tile("Subjects", str(len({r.subject for r in recs})), "", f"with {TYPE_WORDS[t]}"),
                 _tile("Recordings", str(len(recs)), "", ", ".join(f"{len(self.recs(x, t))} {x}" for x in self.tasks))]
        return Key(html=f"<div class='kpis'>{''.join(tiles + _measure_tiles(recs, t) + _flag_tiles(recs, t))}</div>")

    def gqi_overview(self, a) -> Key | None:
        """The GQI of every recording in attempt ``a``: the middle recording's by its band, and the distribution."""
        values = np.array([as_float(row.get("GQI")) for row in a.rows.values()])
        if not np.isfinite(values).any():
            return None
        med = float(np.nanmedian(values))
        word, color = gqi_band(med)
        badge = (f"<div class='gqi-item'><span class='gqi-badge' style='background:{color};color:{gqi_text_color(color)}'>"
                 f"<span class='gqi-num'>{num(med, 4)}</span><span class='gqi-word'>{E(word)}</span></span>"
                 f"<span class='gqi-meta'>of 100 in the middle recording, {a.label.lower()}; lowest "
                 f"{num(float(np.nanmin(values)), 4)}, highest {num(float(np.nanmax(values)), 4)} of "
                 f"{int(np.isfinite(values).sum())} recordings</span></div>")
        sid = self.add(Gr.distribution(self.gqi_sets(a, [("GQI", "GQI (of 100)")]), self.tasks, set_title="Value",
                                       help="dataset_gqi", size=((320, 320), (520, 380))))
        return Key(views={"g": [sid]}, notes={"g": badge + "<p class='note'><a href='#gqi'>The quality index, its "
                                                          "penalties and what it scored</a></p>"}) if sid else None

    def strip_card(self, fam: str, st: Stat):
        """A family's card of the summary strip: one value per recording by task, as violins (as boxes when a task has
        too few recordings for a density: ``groups.MIN_DENSITY``)."""
        family = FAMILIES[fam]

        def key_of(t):
            recs = self.recs(ALL_TASKS, t)
            unit = "%" if st.scale != 1.0 else (unit_of(family, t, recs) if family.amplitude else family.unit
                                                if fam == "muscle" else "")
            sets = self.recording_sets(t, [st], unit)
            sid = self.add(Gr.distribution(sets, self.tasks, help="dataset_summary_strip", form="violin",
                                           size=((280, 320), (420, 360))))
            return Key(views={"s": [sid]}) if sid else None
        cid = f"ov-strip-{fam}" + ("-ap" if st.column.startswith("aperiodic") else "")
        return self.card("dataset.overview.summary_strip", cid, st.label, self.per_type(key_of), width="third",
                         help="dataset_summary_strip")

    def head_strip_card(self):
        """The summary strip's head motion card (recordings with head positions only)."""
        family = FAMILIES["head"]

        def key_of(t):
            recs = self.recs(ALL_TASKS, t)
            if not any(np.isfinite(r.own("head_max_displacement")) for r in recs):
                return None
            stats = family.stats + (Stat("head_fd_percent", "Seconds above the framewise displacement threshold (%)"),)
            sid = self.add(Gr.distribution(self.recording_sets(t, stats, ""), self.tasks, set_title="Value",
                                           help="dataset_summary_strip", form="violin", size=((280, 320), (420, 360))))
            return Key(views={"s": [sid]}) if sid else None
        return self.card("dataset.overview.summary_strip", "ov-strip-head", "Head motion", self.per_type(key_of),
                         width="third", help="dataset_summary_strip")


_FLAG_FAMILY = {key: fam for key, fam, _w, _u in FLAGS}

GUIDE = ("<ul class='guide'>"
         "<li><b>About this report</b> first: the dataset, the settings the recordings were computed with (and each "
         "GQI attempt's), the files read and how the report was built.</li>"
         "<li><b>Overview</b> (this page): the dataset in short, its Global Quality Index (GQI) and every quality "
         "metric of every recording, one dot each.</li>"
         "<li><b>What to look at</b>: the subjects ranked, every recording by every quality metric, the epochs of "
         "the recordings that stand out and each subject across the tasks.</li>"
         "<li><b>Quality metrics</b>: one page per family, in the same order: the values on the head, their "
         "distribution over recordings, channels and epochs, the channel x epoch maps, each recording's "
         "fingerprint, then what the thresholds flag and the QC results.</li>"
         "<li><b>Quality index</b>: the GQI of every recording by task, its penalties and what it scored, every "
         "attempt.</li></ul>"
         "<p class='note'>The top bar chooses the task, the channel type (MAG and GRAD: the two types side by side) "
         "and the GQI attempt; <b>QC</b> shows or hides everything the thresholds flag and the GQI. Every figure has "
         "its buttons under it, its Style menu, and \"How to read this\".</p>")


def _flag_sentence(recs, t: str) -> str:
    """What the thresholds flag across the recordings, in a sentence (QC)."""
    noisy = [r for r in recs if r.flags[t].get("std_noisy_ch", 0) > 0]
    share = np.array([r.flags[t].get("std_noisy_ch", np.nan) for r in recs])
    text = []
    if np.isfinite(share).any():
        text.append(f"The STD threshold flags noisy channels in <b>{len(noisy)}</b> of {len(recs)} recordings "
                    f"({percent(float(np.nanmedian(share)))} of the channels in the middle recording).")
    muscle = np.array([r.flags[t].get("muscle_rate", np.nan) for r in recs])
    if np.isfinite(muscle).any():
        text.append(f"Muscle events come at {num(float(np.nanmedian(muscle)))} per minute in the middle recording.")
    return " ".join(text)


def _measure_tiles(recs, t: str) -> list:
    """The key numbers of the first ranked measures: the middle recording's value and the range."""
    tiles = []
    for fam, column, label, scale in RANKED[:4]:
        v = np.array([r.value(t, column) for r in recs]) * scale
        if np.isfinite(v).any():
            tiles.append(_tile(label + ", middle recording", num(float(np.nanmedian(v))),
                               measure_unit(fam, scale, t, recs),
                               f"from {num(float(np.nanmin(v)))} to {num(float(np.nanmax(v)))}", f"#{fam}"))
    return tiles


def _flag_tiles(recs, t: str) -> list:
    """The key numbers of what the thresholds flag (QC): the middle recording's and the highest, marked above
    :data:`MARKED_SHARE` percent."""
    tiles = []
    for key in KEY_FLAGS:
        v = np.array([r.flags[t].get(key, np.nan) for r in recs])
        if np.isfinite(v).any():
            worst = recs[int(np.nanargmax(v))]
            unit = FLAG_UNITS[key]
            tiles.append(_tile(FLAG_WORDS[key] + ", middle recording", num(float(np.nanmedian(v))), unit,
                               f"highest {num(float(np.nanmax(v)))} ({worst.label})", f"#{_FLAG_FAMILY[key]}",
                               qc=True, flagged=float(np.nanmax(v)) > MARKED_SHARE and unit == "%"))
    return tiles


def _tile(label, value, of="", sub="", href="", qc=False, flagged=False) -> str:
    """One key number: its label, its value and unit, a line under it and a link to its page."""
    attrs = " data-qc='1'" if qc else ""
    return (f"<div class='kpi{' flagged' if flagged else ''}'{attrs}><span class='k-label'>{E(label)}</span>"
            f"<span class='k-value'>{value}<span class='k-of'>{E(of)}</span></span><span class='k-sub'>"
            f"{E(sub)}</span>" + (f"<a href='{href}'>Open</a>" if href else "") + "</div>")


__all__ = ["GUIDE", "OverviewPages", "STRIP"]
