"""The dataset report's Quality index and where the ECG and EOG references came from (M3.3c2).

* The Quality index page: the GQI of every recording by task, the points each part took away and the measures it
  scored, every attempt found (the top bar's attempt switch), and every recording's GQI as a table.
* :meth:`QualityPages.gqi_sets`: one attempt's values by task, for the Overview's GQI too.
* :meth:`QualityPages.provenance_card`: where each recording's reference came from (a recorded channel, MNE's
  reconstruction, a plugin's component), on the ECG and EOG pages.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from meg_qc.plotting.reference_sources import contribution_html, describe_source, remember_label, source_key
from meg_qc.report.dataset_measures import FAMILIES, _dots, _has_values, absent_words
from meg_qc.report.dataset_reading import plugin_agreements
from meg_qc.report.figures import groups as Gr
from meg_qc.report.figures.common import num
from meg_qc.report.markup import E, as_float, table
from meg_qc.report.measures import problem_lines, unranked_lines
from meg_qc.report.notes import grouped_note_boxes
from meg_qc.report.page import Key, Page, Section
from meg_qc.report.pages_quality import METRIC_WORDS, PENALTY_WORDS
from meg_qc.report.palette import gqi_band
from meg_qc.report.reading import TYPES


#: The section of the calculation's notes that tells of each quality metric family's measure.
NOTE_SECTIONS = {"std": "STD", "ptp": "PTP_MANUAL", "drift": "DRIFT", "psd": "PSD", "ecg": "ECG", "eog": "EOG",
                 "muscle": "MUSCLE", "head": "HEAD"}


def noted_without_values(items, family, with_reference_only: bool = False) -> str:
    """What the calculation noted of ``family``'s measure for each recording of ``items`` ((its words, the
    recording)) without a value of it, one box per distinct note ("" for none): said where its values would be, so a
    recording whose channels the calculation did not analyze (none of the types ``[GENERAL] ch_types`` names) says
    so. ``with_reference_only``: for ECG and EOG, only the recordings with a reference (the provenance says the
    others)."""
    key = family.key
    noted = [(label, lines) for label, r in items
             if not _has_values(r, family) and (not with_reference_only or r.summary.get(key))
             and (lines := list(dict.fromkeys(problem_lines(r.simple, key) + r.notes(NOTE_SECTIONS[key]))))]
    return grouped_note_boxes(noted, warn=True)


class QualityPages:
    """The Quality index and the references' provenance of :class:`meg_qc.report.dataset.Builder`."""

    def provenance_card(self, kind: str):
        """Where each recording's reference came from (a recorded channel, MNE's reconstruction, a plugin's
        component), how many recordings each plugin's reference was analyzed for, and how far its events agreed
        with the recorded ones."""
        recs = self.data.recordings
        counts = _source_counts(recs, kind)
        if not counts:
            return None
        without = [r for r in recs if not r.summary.get(kind)]
        total = len(recs)
        rows = [[E(_source_words(s)), str(n), f"{100 * n / total:.0f} %"]
                for s, n in sorted(counts.items(), key=lambda x: -x[1])]
        if without:
            rows.append(["No usable reference: not measured", str(len(without)), f"{100 * len(without) / total:.0f} %"])
        body = table(["Where the reference came from", "Recordings", "Share"], rows, num_cols=(1, 2))
        body += _unmeasured(without, kind) + _problems(recs, kind) + _unranked(recs, kind)
        base = pd.DataFrame([{"run_key": r.key, f"{kind}_signal_source": r.text(f"{kind}_signal_source"),
                              "plugin_references": r.text("plugin_references")} for r in recs])
        body += contribution_html(base, (f"{kind}_signal_source",))
        body += _agreement_html(plugin_agreements(recs), kind.upper())
        return self.card(f"dataset.{kind}.provenance", f"{kind}-prov", "Where the references came from",
                         [Key(html=body)], width="half")

    def absent_words(self, key: str) -> str:
        """Why a family's page has no data: no recording has its values, and what the calculation noted of each
        recording's measure (its channels not analyzed, an ECG channel without a heartbeat found, a reference that
        cannot be reconstructed)."""
        noted = noted_without_values([(r.label, r) for r in self.data.recordings], FAMILIES[key])
        return absent_words(key, FAMILIES[key].short) + (f" What the calculation noted:{noted}" if noted else "")

    def unmeasured_card(self, e: str, family):
        """Beside a family's distribution: the recordings without a value of its measure, with what the calculation
        noted of each; None when none lacks one or none noted why."""
        noted = noted_without_values([(r.label, r) for r in self.data.recordings], family,
                                     with_reference_only=family.key in ("ecg", "eog"))
        return self.card(f"{e}.distribution", f"{family.key}-unmeasured", f"Recordings without {family.short} values",
                         [Key(html=noted)], width="half") if noted else None

    def page_gqi(self, entry) -> Page:
        """The Quality index page (an absent note without any attempt)."""
        if not self.data.attempts:
            return self.page(entry, [Section("No data", "gqi-none", [])], uses=(),
                             absent="No GQI attempt was found for this dataset's recordings.")
        return self.page(entry, [
            Section("The GQI by task", "gqi-values", [
                self.card("dataset.gqi.values", "gqi-dist", "The GQI, its penalties and what it scored, one dot per "
                          "recording", self.per_attempt(self._gqi_key), help="dataset_gqi_values")]),
            Section("Every recording", "gqi-table", [
                self.card("dataset.gqi.values", "gqi-table", "Every recording's GQI and the points each part took away",
                          self.per_attempt(self._gqi_table))])], uses=("attempt",))

    def gqi_sets(self, a, columns: Sequence[tuple]) -> list:
        """Attempt ``a``'s values of ``columns`` ((column, label)) by task, a dot per recording."""
        out = []
        for column, label in columns:
            groups, dots = {}, {}
            for task in self.tasks:
                recs = [r for r in self.recs(task) if r.key in a.rows]
                values = np.array([as_float(a.rows[r.key].get(column)) for r in recs], dtype=float)
                groups[task], dots[task] = values, _dots(recs, values)
            out.append({"label": label, "axis": label, "groups": groups, "dots": dots})
        return out

    def _gqi_key(self, a) -> Key | None:
        """Attempt ``a``'s GQI, its penalties and the measures it scored, by task."""
        cols = [("GQI", "GQI (of 100)")] + [(f"GQI_penalty_{k}", f"Points lost: {w}") for k, w in PENALTY_WORDS.items()]
        cols += [(f"GQI_{k}", METRIC_WORDS[k]) for k in METRIC_WORDS]
        sid = self.add(Gr.distribution(self.gqi_sets(a, [c for c in cols if c[0] in a.table.columns]), self.tasks,
                                       set_title="Value", help="dataset_gqi_values"))
        return Key(views={"g": [sid]}) if sid else None

    def _gqi_table(self, a) -> Key | None:
        """Every recording's GQI in attempt ``a`` and the points each part took away."""
        rows = []
        for r in self.data.recordings:
            row = a.rows.get(r.key)
            if row is None:
                continue
            g = as_float(row.get("GQI"))
            word, color = gqi_band(g)
            rows.append([E(r.label), f"<span class='gqi-dot' style='background:{color}'></span>{num(g, 4)} {E(word)}"]
                        + [num(as_float(row.get(f"GQI_penalty_{k}")), 3) for k in PENALTY_WORDS])
        if not rows:
            return None
        settings = "<p class='note'>Settings of this attempt: About this report, Settings.</p>" if a.settings else ""
        return Key(html=table(["Recording", "GQI"] + [f"Points lost: {w}" for w in PENALTY_WORDS.values()], rows,
                              num_cols=(1, 2, 3, 4, 5)) + settings)


def _source_counts(recs, kind: str) -> dict:
    """How many recordings' references of ``kind`` came from each source (a plugin's label remembered for its
    words)."""
    counts: dict = {}
    for r in recs:
        if r.summary.get(kind):
            source = r.text(f"{kind}_signal_source") or "n/a"
            if r.text(f"{kind}_signal_source_label"):
                remember_label(source_key(source), r.text(f"{kind}_signal_source_label"))
            counts[source] = counts.get(source, 0) + 1
    return counts


def _unmeasured(recs, kind: str) -> str:
    """What the calculation noted of the recordings without a usable reference of ``kind`` (an ECG channel
    without a heartbeat found, a reference that cannot be reconstructed without MEG channels), grouped ("" for none)."""
    noted = [(r.label, lines) for r in recs
             if (lines := list(dict.fromkeys(problem_lines(r.simple, kind) + r.notes(kind.upper()))))]
    if not noted:
        return ""
    return f"<h4>Why {len(recs)} recording{'s' if len(recs) != 1 else ''} had none</h4>" + grouped_note_boxes(noted, True)


def _problems(recs, kind: str) -> str:
    """The recordings with a ``kind`` reference whose record holds a problem said from the record (no recorded EOG
    channel carries blinks: a plugin's reference stood in), grouped ("" for none)."""
    said = [(r.label, lines) for r in recs if r.summary.get(kind) and (lines := problem_lines(r.simple, kind))]
    if not said:
        return ""
    return (f"<h4>The recorded {kind.upper()} channels of {len(said)} recording{'s' if len(said) != 1 else ''}</h4>"
            + grouped_note_boxes(said, True))


def _unranked(recs, kind: str) -> str:
    """The recordings with channels the calculation did not rank against the ``kind`` reference (a type none of whose
    channels was ranked, with its sentence; channels flat at the events, each with its reason), grouped ("" for
    none)."""
    said = [(r.label, lines) for r in recs if (lines := unranked_lines(r.simple, kind, TYPES))]
    if not said:
        return ""
    return (f"<h4>Channels not ranked against the reference in {len(said)} recording{'s' if len(said) != 1 else ''}"
            "</h4>" + grouped_note_boxes(said, True))


def _source_words(source: str) -> str:
    """Where a reference came from, in words (a plugin by its name)."""
    words = describe_source(source)
    return {"recorded channel": "A recorded channel", "MNE reconstruction": "Reconstructed by MNE from the MEG "
            "channels", "n/a": "Not found"}.get(words, words[:1].upper() + words[1:])


def _agreement_html(rows, kind: str) -> str:
    """How far each plugin's events agreed with the recorded ones, where a recording had both ("" without)."""
    rows = [r for r in rows if r[1] == kind]
    if not rows:
        return ""
    within = {"ECG": "80 ms", "EOG": "250 ms"}.get(kind, "")
    body = [[E(describe_source(src)), str(n), f"{100 * prec:.0f} %", f"{100 * rec:.0f} %", f"{100 * low:.0f} %"]
            for src, _k, n, prec, rec, low in rows]
    return ("<h4>Agreement with the recorded references</h4>"
            + table(["Plugin", "Recordings compared", "Its events matching the recorded ones (median)",
                     "Recorded events it found (median)", "Lowest"], body, num_cols=(1, 2, 3, 4))
            + f"<p class='note'>Events count as matching within {within}. A plugin that finds most of the recorded "
              "events, and little else, can be trusted on the recordings that have no channel.</p>")


__all__ = ["NOTE_SECTIONS", "QualityPages", "noted_without_values"]
