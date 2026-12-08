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
from meg_qc.report.dataset_measures import _dots
from meg_qc.report.dataset_reading import plugin_agreements
from meg_qc.report.figures import groups as Gr
from meg_qc.report.figures.common import num
from meg_qc.report.markup import E, as_float, table
from meg_qc.report.page import Key, Page, Section
from meg_qc.report.pages_quality import METRIC_WORDS, PENALTY_WORDS
from meg_qc.report.palette import gqi_band


class QualityPages:
    """The Quality index and the references' provenance of :class:`meg_qc.report.dataset.Builder`."""

    def provenance_card(self, kind: str):
        """Where each recording's reference came from (a recorded channel, MNE's reconstruction, a plugin's
        component), how many recordings each plugin's reference was analyzed for, and how far its events agreed
        with the recorded ones."""
        recs = self.data.recordings
        counts = {}
        for r in recs:
            if r.summary.get(kind):
                source = r.text(f"{kind}_signal_source") or "n/a"
                if r.text(f"{kind}_signal_source_label"):
                    remember_label(source_key(source), r.text(f"{kind}_signal_source_label"))
                counts[source] = counts.get(source, 0) + 1
        if not counts:
            return None
        total = sum(counts.values())
        rows = [[E(_source_words(s)), str(n), f"{100 * n / total:.0f} %"]
                for s, n in sorted(counts.items(), key=lambda x: -x[1])]
        body = table(["Where the reference came from", "Recordings", "Share"], rows, num_cols=(1, 2))
        base = pd.DataFrame([{"run_key": r.key, f"{kind}_signal_source": r.text(f"{kind}_signal_source"),
                              "plugin_references": r.text("plugin_references")} for r in recs])
        body += contribution_html(base, (f"{kind}_signal_source",))
        body += _agreement_html(plugin_agreements(recs), kind.upper())
        return self.card(f"dataset.{kind}.provenance", f"{kind}-prov", "Where the references came from",
                         [Key(html=body)], width="half")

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


__all__ = ["QualityPages"]
