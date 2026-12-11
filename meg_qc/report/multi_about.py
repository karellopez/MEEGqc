"""The multi-dataset report's About this report, and where the ECG and EOG references came from (M3.3c3).

About this report: every dataset compared (its folder, recordings, subjects, tasks, channel types, systems, the
MEEGqc versions that computed it, its GQI attempts and the one shown, its own report: a link, or the command that
builds it), each dataset's settings (the settings viewer of the subject and dataset reports, one per dataset, chosen
by a pick with search when the datasets are many), the columns of the GQI tables and how this report was built.

:meth:`AboutPages.provenance_card`: for each dataset and all of them pooled, how many recordings used a recorded
channel, a reference MNE reconstructed or a plugin's (MEGnet's), and how far a plugin's events agreed with the
recorded ones (the dataset report's words and the summaries' sources: ``ecg_signal_source``,
``plugin_agreement``).
"""
from __future__ import annotations

import os
from collections import Counter

from meg_qc.plotting.reference_sources import remember_label, source_key
from meg_qc.report import info as INFO
from meg_qc.report import preparation as PREP
from meg_qc.report.dataset_about import settings_html
from meg_qc.report.dataset_quality import _agreement_html, _source_words, noted_without_values
from meg_qc.report.dataset_reading import plugin_agreements
from meg_qc.report.markup import E, table, wrappable
from meg_qc.report.measures import REFERENCE_PROBLEMS, reference_problems, unranked_lines
from meg_qc.report.page import Card, Key, Page, Section
from meg_qc.report.reading import TYPES


class AboutPages:
    """About this report and the references' provenance of :class:`meg_qc.report.multi.Builder`."""

    def page_about(self, entry) -> Page:
        sections = [Section("The datasets", "about-datasets", [
            self.card("multi.about.datasets", "about-datasets", "Every dataset compared",
                      [Key(html=self.datasets_facts())]),
            self.card("multi.about.datasets", "about-read", "How each dataset's recordings were read",
                      [Key(html=self.read_table())])])]
        if self.has("multi.about.settings"):
            sections.append(Section("Settings", "about-settings", [self.settings_card()]))
        sections.append(Section("Columns of the GQI tables", "about-columns", [
            self.card("multi.about.columns", "about-columns", "Which columns of each dataset's GQI table hold a value",
                      [Key(html=self.columns_html())])]))
        sections.append(Section("Report information", "about-information", [
            Card("about-info", "Report information", "multi.about.information", [Key(html=self.information())]),
            Card("about-options", "Report options", "multi.about.information", [Key(html=self.options_html())])]))
        return self.page(entry, sections, uses=())

    def alerts(self, name: str) -> list:
        """A page's alerts (:class:`meg_qc.report.page.Page`): on a page of amplitudes, for each channel type, the
        datasets holding recordings whose typical amplitude is outside what their sensors can record (shown with
        that type)."""
        if name not in PREP.AMPLITUDE_PAGES:
            return []
        out = []
        for t in self.data.types:
            bad = [found for found in (self.implausible_in(m.name, t) for m in self.data.members) if found]
            if bad:
                held = sum(1 for m in self.data.members if self.dataset_recs(m.name, t))
                out.append(Key(type=t, html=PREP.datasets_alert(bad, held, t)))
        return out

    def implausible_in(self, name: str, ch_type: str):
        """A dataset's recordings whose ``ch_type`` amplitude is implausible: (its name, their checks, its recordings
        of the type), None for none."""
        recs = self.dataset_recs(name, ch_type)
        checks = [c[ch_type] for c in (PREP.implausible(r.simple) for r in recs) if ch_type in c]
        return (name, checks, len(recs)) if checks else None

    def datasets_facts(self) -> str:
        """Every dataset: its own report, where it is, what it holds, what computed it and its GQI attempts."""
        return table(["Dataset and its MEEGqc folder", "Recordings", "Subjects", "Tasks", "Channel types",
                      "Computed by", "GQI attempts"], [self.facts_row(m) for m in self.data.members], num_cols=(1, 2))

    def facts_row(self, m) -> list:
        """One dataset's row of :meth:`datasets_facts`."""
        recs = self.data.of(m.name)
        # the folder under the name (a column of its own did not fit a narrow page), breaking after a "/" (or "_",
        # ".", "-") as the datasets' names do, never inside a folder's name
        return [f"{self.report_link(m)}<br><span class='mono muted'>{wrappable(m.folder)}</span>", str(len(recs)),
                str(len({r.subject for r in recs})), E(", ".join(dict.fromkeys(r.task for r in recs))),
                E(self.types_of(recs)), E(_versions(recs)), E(_attempts(m))]

    def read_table(self) -> str:
        """How the calculation read each dataset's recordings, counted: the channels it typed, the projectors, the head
        localization's signal and the typical amplitudes (its dataset report lists them by recording)."""
        rows = []
        for m in self.data.members:
            recs = self.data.of(m.name)
            simples = [r.simple for r in recs]
            typed = sum(1 for r in recs if PREP.type_notes(r.notes("INITIAL_INFO")))
            rows.append([wrappable(m.name), f"in {typed} of {len(recs)} recordings" if typed else "",
                         E(PREP.projector_summary(simples)), E(PREP.chpi_summary(simples)),
                         E(PREP.amplitude_summary(simples))])
        return table(["Dataset", "Channels typed by the calculation", "Projectors (SSP)", "Head localization (cHPI)",
                      "Typical amplitudes"], rows)

    def settings_card(self):
        """Each dataset's settings in the settings viewer, the dataset chosen above it (a pick with search when the
        datasets are many)."""
        htmls, views = {}, []
        for i, m in enumerate(self.data.members):
            body, raw = settings_html(m.data, f"settings-ini-{i + 1}")
            if raw:
                self.r.tail.append(raw)
            view = f"d{i + 1}"
            htmls[view] = f"<div class='set-host'>{body}</div>"
            views.append((view, m.name))
        return Card("about-settings", "The settings each dataset was computed with", "multi.about.settings",
                    [Key(htmls=htmls)], views=tuple(views), view_label="Dataset")

    def columns_html(self) -> str:
        """Each column of the GQI tables shown: in how many datasets it holds a value, and in how many recordings."""
        tables = [m.attempt.table for m in self.data.members if m.attempt is not None]
        if not tables:
            return "<p class='note'>No dataset has a GQI attempt.</p>"
        rows = [_column_row(c, tables) for c in dict.fromkeys(c for t in tables for c in t.columns)]
        return ("<p class='note'>The columns of each dataset's GQI table, in the attempt this report shows of it.</p>"
                + table(["Column", "Datasets with a value", "Rows with a value", "Rows"], rows, num_cols=(1, 2, 3)))

    def information(self) -> str:
        """When and how this report was built, and what computed what it shows."""
        summaries = [r.summary for r in self.data.recordings]
        attempts = [{"attempt": f"{a.key} of {m.name}", "text": f"settings in {a.settings.name}" if a.settings
                     else a.label} for m in self.data.members for a in [m.attempt] if a is not None]
        # each dataset's calculation started at its own time (its report says when): the versions alone here
        return INFO.report_information(built=INFO.now(), calc={}, summaries=summaries, attempts=attempts,
                                       report_command=self.command, options=self.options,
                                       parts_note=self.parts_note,
                                       datasets=[os.path.basename(m.name.split(" (")[0]) for m in self.data.members])

    def options_html(self) -> str:
        """How the report's parts, form and detail are chosen, and what this report was built with."""
        detail = ("full: every heatmap value in 64-bit floats" if self.detail.heatmaps == "f8"
                  else "compact: heatmaps in 32-bit floats")
        return ("<p>Which parts a report holds, one file or a folder of pages, and full or compact detail are chosen "
                "when it is built: on the command line (<code>--parts</code>, <code>--skip-parts</code>, "
                "<code>--add-parts</code> (the dataset reports' figures: <code>--add-parts per_dataset</code>), "
                "<code>--list-parts</code>, <code>--split-output</code>, <code>--float32-heatmaps</code>, "
                "<code>--compact</code>, <code>--attempt</code>, <code>--no-dataset-reports</code>), in the Python "
                "API and in the app.</p>"
                f"<dl class='facts'><dt>Detail</dt><dd>{E(detail)}</dd>"
                f"<dt>Parts</dt><dd>{E(self.parts_note or 'every part built by default')}</dd></dl>")

    # ------------------------------------------------------------------ recordings without values
    def dataset_notes(self, family, with_reference_only: bool = False) -> str:
        """What the calculation noted of ``family``'s measure for each dataset's recordings without a value of it, one
        box per distinct note labeled with the recordings, each named with its dataset
        (:func:`meg_qc.report.dataset_quality.noted_without_values`)."""
        return noted_without_values([(r.label, r) for r in self.data.recordings], family, with_reference_only)

    def unmeasured_card(self, e: str, family):
        """Beside a family's distribution: every dataset's recordings without a value of its measure, with what the
        calculation noted of each; None when none lacks one or none noted why."""
        noted = self.dataset_notes(family, family.key in ("ecg", "eog"))
        return self.card(f"{e}.distribution", f"{family.key}-unmeasured",
                         f"Recordings without {family.short} values, by dataset", [Key(html=noted)],
                         width="half") if noted else None

    # ------------------------------------------------------------------ where the references came from
    def provenance_card(self, kind: str):
        """Where each dataset's references of ``kind`` came from, and every dataset's pooled; how far each plugin's
        events agreed with the recorded ones."""
        rows, pooled = [], Counter()
        for m in self.data.members:
            counts = _sources(self.data.of(m.name), kind)
            pooled.update(counts)
            if counts:
                rows.append(_provenance_row(m.name, counts))
        if not any(s != UNMEASURED for s in pooled):
            return None   # no recording of any dataset had a reference: the page says why it has no data
        rows.append(_provenance_row("All datasets", pooled, strong=True))
        sources = sorted(pooled, key=lambda s: (s == UNMEASURED, -pooled[s]))
        body = table(["Dataset"] + [_source_words(s) if s != UNMEASURED else "No usable reference: not measured"
                                    for s in sources] + ["Recordings"],
                     [r(sources) for r in rows], num_cols=tuple(range(1, len(sources) + 2)))
        body += (_unranked_counts(self.data, kind) + _problem_counts(self.data, kind)
                 + _agreement_html(plugin_agreements(self.data.recordings), kind.upper()))
        return self.card(f"multi.{kind}.provenance", f"{kind}-prov", "Where the references came from, by dataset",
                         [Key(html=body)], width="half")


def _versions(recs) -> str:
    """The MEEGqc versions that computed ``recs``."""
    found = sorted({str(r.summary.get("meegqc_version")) for r in recs if r.summary.get("meegqc_version")})
    return "MEEGqc " + ", ".join(found or ["unknown"])


def _attempts(m) -> str:
    """A dataset's GQI attempts, the one shown marked ("none" without one)."""
    shown = m.attempt.key if m.attempt is not None else None
    return ", ".join(a.label + (" (shown)" if a.key == shown else "") for a in m.data.attempts) or "none"


def _column_row(column, tables) -> list:
    """A column of the GQI tables: in how many of ``tables`` it holds a value, in how many rows, of how many."""
    held = [t for t in tables if column in t.columns and t[column].notna().any()]
    return [f"<code>{E(str(column))}</code>", f"{len(held)} of {len(tables)}",
            str(sum(int(t[column].notna().sum()) for t in held)), str(sum(len(t) for t in tables))]


#: The provenance table's column of the recordings without a usable reference (their notes: their dataset report).
UNMEASURED = "unmeasured"


def _sources(recs, kind: str) -> Counter:
    """How many recordings' references of ``kind`` came from each source, and how many had none
    (:data:`UNMEASURED`: their dataset report says why)."""
    out = Counter()
    for r in recs:
        if r.summary.get(kind):
            source = r.text(f"{kind}_signal_source") or "n/a"
            if r.text(f"{kind}_signal_source_label"):
                remember_label(source_key(source), r.text(f"{kind}_signal_source_label"))
            out[source] += 1
        else:
            out[UNMEASURED] += 1
    return out


def _unranked_counts(data, kind: str) -> str:
    """How many recordings of each dataset have channels the calculation did not rank against the ``kind`` reference
    (flat at the events: a whole type, or some of its channels; each dataset report says which), "" for none."""
    counts = [(m.name, sum(1 for r in data.of(m.name) if unranked_lines(r.simple, kind, TYPES))) for m in data.members]
    named = "; ".join(f"{E(name)}: {n}" for name, n in counts if n)
    return (f"<p class='note'>Recordings with channels not ranked against the reference (flat at the events: a whole "
            f"type, or some of its channels; each dataset report says which): {named}.</p>") if named else ""


def _problem_counts(data, kind: str) -> str:
    """How many recordings of each dataset have a problem of their ``kind`` reference said from the record (no
    recorded EOG channel carries blinks), each problem a sentence ("" for none)."""
    counts = Counter()
    for m in data.members:
        for r in data.of(m.name):
            for code in reference_problems(r.simple, kind):
                counts[(REFERENCE_PROBLEMS[code][0], m.name)] += 1
    said = {}
    for (problem, name), n in counts.items():
        said.setdefault(problem, []).append(f"{E(name)}: {n}")
    return "".join(f"<p class='note'>Recordings where {E(problem[0].lower() + problem[1:])}, by dataset (each dataset "
                   f"report says which): {'; '.join(named)}.</p>" for problem, named in said.items())


def _provenance_row(name: str, counts: Counter, strong: bool = False):
    """A row of the provenance table, made once the sources (the columns) are known."""
    def row(sources):
        total = sum(counts.values())
        cells = [f"{counts[s]} ({100 * counts[s] / total:.0f} %)" if counts.get(s) else "0" for s in sources]
        head = f"<b>{wrappable(name)}</b>" if strong else wrappable(name)
        return [head] + cells + [f"<b>{total}</b>" if strong else str(total)]
    return row


__all__ = ["AboutPages"]
