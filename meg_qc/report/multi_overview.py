"""The multi-dataset report's Overview and What to look at (M3.3c3, REDESIGN 2.5).

The Overview: the datasets side by side (recordings, subjects, tasks, channel types, systems, the GQI attempt shown
and the median of its recordings' GQI, a link to each one's report), the dataset means (one row per dataset, a dot at the
mean of its recordings' value of each quality metric and a bar over their middle half: :mod:`meg_qc.report.figures.
datasets`; with QC on the GQI and each share the thresholds flag the same way) and how to read the report. What to
look at: every recording of every dataset, each quality metric with the datasets as groups and all of them pooled,
a dot per recording in its dataset's color; with QC on, what the thresholds flag the same way.
"""
from __future__ import annotations

import os

import numpy as np

from meg_qc.report.dataset_measures import FAMILIES, Stat, recording_sets
from meg_qc.report.dataset_overview import KEY_FLAGS, STRIP
from meg_qc.report.dataset_reading import FLAG_UNITS, FLAG_WORDS, flag_axis
from meg_qc.report.figures.common import num
from meg_qc.report.figures.datasets import dataset_means
from meg_qc.report.markup import E, as_float, table, wrappable
from meg_qc.report.page import Key, Page, Section
from meg_qc.report.palette import gqi_band
from meg_qc.report.reading import TYPE_LABEL

#: Head motion's value in the dataset means and the pooled recordings (recordings with head positions only).
HEAD = Stat("head_max_displacement", "Head motion: largest displacement")
#: The GQI as the means and the pooled recordings show it.
GQI = Stat("GQI", "GQI (of 100)")

GUIDE = ("<ul class='guide'>"
         "<li><b>About this report</b> first: the datasets compared, each with a link to its own report, their "
         "settings and GQI attempts, the columns of their GQI tables and how this report was built.</li>"
         "<li><b>Overview</b> (this page): the datasets side by side, and each quality metric's mean in every dataset "
         "with the middle half of its recordings.</li>"
         "<li><b>What to look at</b>: every recording of every dataset, each quality metric with the datasets as "
         "groups and all of them pooled, so a dataset or a recording that stands out shows.</li>"
         "<li><b>Quality metrics</b>: one page per family: the distribution with the datasets (or the datasets and "
         "their tasks) as groups over recordings, channels and epochs, each recording's fingerprint by dataset, what "
         "the thresholds flag and the QC results.</li>"
         "<li><b>Quality index</b>: the GQI of every recording by dataset, its penalties and what it scored, each "
         "dataset in the attempt the report shows of it.</li></ul>"
         "<p class='note'>The top bar chooses the channel type (MAG and GRAD: the two types side by side, never "
         "pooled); <b>QC</b> shows or hides everything the thresholds flag and the GQI. Every figure has its buttons "
         "under it (Groups: by dataset, or by dataset and task), its Style menu, and \"How to read this\". A "
         "dataset's own figures are in its report: About this report links to each one.</p>")


#: What to look at across datasets without a value: the calculation measured no channel of their recordings.
NOTHING_MEASURED = ("Nothing to compare: no channel of these datasets' recordings has a measured value. Each quality "
                    "metric's page says what the calculation noted of them.")


class OverviewPages:
    """The Overview and What to look at of :class:`meg_qc.report.multi.Builder`."""

    def page_overview(self, entry) -> Page:
        sections = [
            Section("The datasets", "ov-datasets", [
                self.card("multi.overview.datasets", "ov-datasets", "The datasets compared",
                          [Key(html=self.datasets_table())], help="multi_datasets")]),
            Section("Dataset means", "ov-means", self.mean_cards(),
                    text="Each quality metric's mean over every dataset's recordings, a row per dataset with the middle "
                         "half of its recordings as a bar; with QC on, the GQI and what the thresholds flag."),
            Section("How to read this report", "ov-guide", [
                self.card("multi.overview.guide", "ov-guide", "How to read this report", [Key(html=GUIDE)])])]
        return self.page(entry, sections + self.per_dataset_sections("overview"), uses=self.uses_of("overview"))

    # ------------------------------------------------------------------ the datasets
    def datasets_table(self) -> str:
        """The datasets side by side, each linked to its own report (or with the command that builds it)."""
        rows = []
        for m in self.data.members:
            recs = self.data.of(m.name)
            rows.append([self.report_link(m), str(len(recs)), str(len({r.subject for r in recs})),
                         E(", ".join(dict.fromkeys(r.task for r in recs))), E(self.types_of(recs)), E(_systems(recs)),
                         _gqi_words(m)])
        return table(["Dataset", "Recordings", "Subjects", "Tasks", "Channel types", "Systems",
                      "GQI, median of the recordings"], rows, num_cols=(1, 2))

    def types_of(self, recs) -> str:
        """The channel types ``recs`` hold, in the report's order and words."""
        return ", ".join(TYPE_LABEL[t] for t in self.data.types if any(t in r.types for r in recs))

    def report_link(self, m) -> str:
        """A dataset's name linked to its own report; without one, the command that builds it."""
        link = self.links.get(m.name)
        if link:
            return f"<a href='{E(link)}'>{wrappable(m.name)}</a>{_state_note(m.report)}"
        return (f"{wrappable(m.name)} <span class='muted'>(no dataset report: <code>{E(m.report.command)}</code> builds "
                "it)</span>")

    # ------------------------------------------------------------------ the dataset means
    def mean_cards(self) -> list:
        cards = [self.mean_card(fam, st) for fam, st in STRIP] + [self.mean_card("head", HEAD)]
        cards.append(self.mean_card("gqi", GQI, qc=True))
        cards += [self.mean_card(key, Stat(key, FLAG_WORDS[key]), qc=True) for key in KEY_FLAGS]
        return cards

    def mean_card(self, fam: str, st: Stat, qc: bool = False):
        """One quality metric's (or flag's, or the GQI's) dataset means, per channel type (the GQI's for every type)."""
        def key_of(t):
            rows = [(m.name, self.values_of(m.name, t, fam, st, qc), self.color_of(m.name)) for m in self.data.members]
            sid = self.add(dataset_means(rows, st.label, self.unit_of(fam, st, t, qc),
                                         help="multi_dataset_means_qc" if qc else "multi_dataset_means"))
            return Key(views={"m": [sid]}) if sid else None
        keys = [k for k in [key_of(None)] if k] if fam == "gqi" else self.per_type(key_of)
        cid = f"ov-mean-{fam}" + ("-ap" if st.column.startswith("aperiodic") else "") + (f"-{st.column}" if qc else "")
        return self.card("multi.overview.dataset_means", cid, f"{st.label}: each dataset's mean", keys, width="third",
                         help="multi_dataset_means_qc" if qc else "multi_dataset_means", flags=qc)

    def values_of(self, name: str, t, fam: str, st: Stat, qc: bool) -> np.ndarray:
        """One dataset's recordings' values: a quality metric's (its DatasetRecordings column), a flag's, the GQI in
        the attempt shown of it."""
        recs = self.dataset_recs(name, t)
        if fam == "gqi":
            return self.gqi_values(recs)
        if qc:
            return np.array([r.flags[t].get(st.column, np.nan) for r in recs], dtype=float)
        if fam == "head":
            return np.array([r.own(st.column) for r in recs], dtype=float)
        if self.unit_left_out(name, t, fam, st):
            return np.array([])
        return np.array([r.value(t, st.column) for r in recs], dtype=float) * st.scale

    def gqi_values(self, recs) -> np.ndarray:
        """The GQI of ``recs`` in the attempt shown of their dataset."""
        rows = [self.gqi_row(r) for r in recs]
        return np.array([as_float(row.get("GQI")) for row in rows if row is not None], dtype=float)

    def unit_left_out(self, name: str, t, fam: str, st: Stat) -> bool:
        """True when a dataset's values of a quality metric are in another unit than the others' (an EEG after a
        surface Laplacian): it is left out of the figure, and the card says so."""
        family = FAMILIES.get(fam)
        return family is not None and st.column in {s.column for s in family.stats} and \
            name in self.other_units(t, family)

    def unit_of(self, fam: str, st: Stat, t, qc: bool) -> str:
        if fam == "gqi":
            return ""
        if qc:
            return FLAG_UNITS[st.column] if FLAG_UNITS[st.column] != "events" else ""
        if fam == "head":
            return "mm"
        family = FAMILIES[fam]
        if st.scale != 1.0:
            return "%"
        return self.unit(t, family) if family.amplitude else (family.unit if fam == "muscle" else "")

    # ------------------------------------------------------------------ What to look at
    def page_findings(self, entry) -> Page:
        if not self.data.types:   # no channel measured (none of the types [GENERAL] ch_types names): nothing to pool
            return self.page(entry, [], uses=(), absent=NOTHING_MEASURED)
        cards = [self.pooled_card(fam, st) for fam, st in STRIP] + [self.pooled_card("head", HEAD)]
        cards.append(self.pooled_flags_card())
        return self.page(entry, [Section("Every recording of every dataset", "fd-pooled", cards,
                                         text="Each quality metric of every recording, the datasets side by side and "
                                              "pooled; a dot is a recording in its dataset's color (hover for which).")],
                         uses=("type",))

    def pooled_card(self, fam: str, st: Stat):
        """One quality metric of every recording by dataset, and pooled."""
        def key_of(t):
            recs_of = self.groups(t)
            if fam == "head" and not any(np.isfinite(r.own(st.column)) for recs in recs_of.values() for r in recs):
                return None
            if fam in FAMILIES and FAMILIES[fam].amplitude:
                recs_of = self.grouped(t, FAMILIES[fam], "dataset")
            sets = recording_sets(recs_of, t, [st], self.unit_of(fam, st, t, False))
            sid = self.dist(sets, recs_of, "multi_pooled_sample", form="violin", size=((280, 320), (420, 380)))
            return Key(views={"s": [sid]}) if sid else None
        cid = f"fd-pooled-{fam}" + ("-ap" if st.column.startswith("aperiodic") else "")
        return self.card("multi.findings.pooled_sample", cid, st.label, self.per_type(key_of), width="third",
                         help="multi_pooled_sample")

    def pooled_flags_card(self):
        """What the thresholds flag in every recording by dataset, and pooled (QC): the GQI and the key flags."""
        def key_of(t):
            groups = self.groups(t)
            sets = recording_sets(groups, t, [Stat(k, FLAG_WORDS[k]) for k in KEY_FLAGS], "", flags=True)
            for st, k in zip(sets, KEY_FLAGS):
                st["axis"] = flag_axis(k)
            sets = self.gqi_sets(groups, [("GQI", "GQI (of 100)")]) + sets
            sid = self.dist(sets, groups, "multi_pooled_sample_qc", set_title="Value")
            return Key(views={"q": [sid]}) if sid else None
        return self.card("multi.findings.pooled_sample", "fd-pooled-qc", "What the thresholds flag and the GQI, "
                         "every recording", self.per_type(key_of), help="multi_pooled_sample_qc", flags=True)


def _state_note(report) -> str:
    """What a linked dataset report's state adds to its link: older than its calculation (with the command that
    builds it again), or built beside this report (its dataset's folder could not be written); nothing when current."""
    if report.state == "older":
        return (" <span class='muted'>(older than its calculation: build it again with "
                f"<code>{E(report.command)}</code>)</span>")
    if report.state == "built":
        return " <span class='muted'>(built beside this report)</span>"
    return ""


def _systems(recs) -> str:
    """The systems that recorded ``recs`` ("n/a" when none says)."""
    return ", ".join(s for s in dict.fromkeys(r.text("system") for r in recs) if s) or "n/a"


def _gqi_words(m) -> str:
    """A dataset's GQI as the table of the datasets gives it: the median of its recordings' GQI in the attempt shown,
    and that attempt."""
    if m.attempt is None:
        return "no GQI attempt"
    values = [as_float(row.get("GQI")) for row in m.attempt.rows.values()]
    if not np.isfinite(values).any():
        return E(m.attempt.label)
    g = float(np.nanmedian(values))
    word, color = gqi_band(g)
    return (f"<span class='gqi-dot' style='background:{color}'></span>{num(g, 4)} {E(word)} "
            f"<span class='muted'>({E(m.attempt.label.lower())})</span>")


def relative_link(target: os.PathLike, start: os.PathLike) -> str:
    """A link from a page in the folder ``start`` to ``target``, POSIX (a split report's index for a folder); both
    with their links resolved, so a folder reached through a link (macOS's /tmp is /private/tmp) never puts its real
    path into the link."""
    rel = os.path.relpath(os.path.realpath(os.fspath(target)), os.path.realpath(os.fspath(start)))
    return rel.replace(os.sep, "/")


__all__ = ["GUIDE", "GQI", "HEAD", "OverviewPages", "relative_link"]
