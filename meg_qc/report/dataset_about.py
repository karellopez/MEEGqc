"""The dataset report's About this report (M3.3c2): the dataset (its subjects, recordings, tasks, channel types and
systems, the MEEGqc versions and settings that computed them, the filters by kind of measure, the drift and the EEG
reference: since 3.3c2o; how the calculation read each recording, counted and per recording: the channel types it
gave, the projectors, the head localization's signal and the typical amplitudes: since 3.3c4; every recording), the
settings (the calculation's and each GQI attempt's), the columns of the GQI tables, the files read and how the report
was built.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from meg_qc.report import info as INFO
from meg_qc.report import preparation as PREP
from meg_qc.report.dataset_measures import FAMILIES, unit_of
from meg_qc.report.markup import E, table
from meg_qc.report.measures import drift_reason
from meg_qc.report.pages_about import filter_rows
from meg_qc.report.page import Card, Key, Page, Section
from meg_qc.report.parts import BY_ID
from meg_qc.report.reading import TYPE_LABEL, TYPE_WORDS, eeg_reference
from meg_qc.summary_reading import provenance_note

#: The first subjects the dataset's facts name (the others counted).
SUBJECTS_NAMED = 60


def _reference_counts(refs) -> list:
    """The recordings' EEG references counted: the one applied (and set), where it was not possible and why, the one
    recorded, the unit when a reference changed it."""
    def recorded(x):
        value = str(x.get("recorded") or "n/a")
        return "not stated by the dataset" if value == "n/a" else value
    units = sorted({str(x.get("unit")) for x in refs if x.get("unit") not in (None, "V")})
    return [("EEG reference applied", _counted((f"{x.get('applied')} (set: {x.get('setting')})" for x in refs),
                                               f" of {len(refs)} recordings", "in ")),
            ("Not possible", _counted(str(x.get("not_possible")) for x in refs if x.get("not_possible"))),
            ("Recorded reference", _counted(recorded(x) for x in refs)),
            ("Unit of the EEG values", ", ".join(f"µ{u} (the reference's {u})" for u in units))]


def _counted(values, of: str = " recordings", lead: str = "") -> str:
    """Each distinct value with how many recordings say it ("" for none): "average (set: average) in 16 of 16
    recordings", "CMS (16 recordings)"."""
    counts = Counter(values)
    if lead:
        return "; ".join(f"{k} {lead}{v}{of}" for k, v in counts.items())
    return "; ".join(f"{k} ({v}{of})" for k, v in counts.items())


class AboutPages:
    """About this report of :class:`meg_qc.report.dataset.Builder`."""

    def page_about(self, entry) -> Page:
        read = self.read_table()
        sections = [Section("The dataset", "about-dataset", [
            self.card("dataset.about.dataset", "about-dataset", "The dataset", [Key(html=self.dataset_facts())]),
            self.card("dataset.about.dataset", "about-recordings", "Every recording", [Key(html=self.recordings_table())]),
            self.card("dataset.about.dataset", "about-read", "How each recording was read",
                      [Key(html=read)] if read else [])])]
        if self.has("dataset.about.settings"):
            sections.append(self.settings_section())
        sections.append(Section("Columns of the GQI tables", "about-columns", [
            self.card("dataset.about.columns", "about-columns", "Which columns of each GQI table hold a value",
                      self.per_attempt(self.columns_key))]))
        sections.append(Section("Sources", "about-sources", [
            self.card("dataset.about.sources", "about-sources", "The files this report read", [Key(html=self.sources())])]))
        sections.append(Section("Report information", "about-information", [
            Card("about-info", "Report information", "dataset.about.information", [Key(html=self.information())]),
            Card("about-options", "Report options", "dataset.about.information", [Key(html=self.options_html())])]))
        return self.page(entry, sections, uses=())

    def alerts(self, name: str) -> list:
        """A page's alerts (:class:`meg_qc.report.page.Page`): on a page of amplitudes, for each task and channel
        type, the recordings whose typical amplitude is outside what their sensors can record (shown with that task
        and type)."""
        if name not in PREP.AMPLITUDE_PAGES:
            return []
        bad_of = {r.key: PREP.implausible(r.simple) for r in self.data.recordings}
        out = []
        for task, t in ((task, t) for task in self.task_keys for t in self.data.types):
            recs = self.recs(task, t)
            bad = [(r.label, bad_of[r.key][t]) for r in recs if t in bad_of[r.key]]
            if bad:
                out.append(Key(rec=task, type=t, html=PREP.recordings_alert(bad, len(recs), t)))
        return out

    def dataset_facts(self) -> str:
        """The dataset's facts as a definition list."""
        d = self.data
        rows = [("Dataset", d.name), ("Modality", "MEG" if d.modality == "meg" else "EEG"),
                ("Systems", self.systems_words()), ("Subjects", self.subjects_words()),
                ("Recordings", f"{len(d.recordings)}: " + ", ".join(f"{len(d.of_task(t))} of task {t}" for t in d.tasks)),
                ("Channel types", self.channel_words()),
                ("Quality metrics computed", self.measures_words()),
                *self.prepared_words(),
                ("Computed by", self.versions_words())]
        rows += filter_rows(self.settings, any("DRIFT" in r.simple for r in d.recordings))
        rows.append(("Drift", self.drift_words()))
        rows += self.reference_words()
        if d.attempts:
            rows.append(("GQI attempts", ", ".join(f"{a.label} ({len(a.rows)} recordings)" for a in d.attempts)))
        return "<dl class='facts'>" + "".join(f"<dt>{E(k)}</dt><dd>{E(v)}</dd>" for k, v in rows) + "</dl>"

    def systems_words(self) -> str:
        """The recordings' systems, each once ("n/a" when none is named)."""
        return ", ".join(s for s in dict.fromkeys(r.text("system") for r in self.data.recordings) if s) or "n/a"

    def subjects_words(self) -> str:
        """How many subjects, and the first :data:`SUBJECTS_NAMED` of them by name."""
        subjects = self.data.subjects
        more = " and more" if len(subjects) > SUBJECTS_NAMED else ""
        return f"{len(subjects)}: " + ", ".join(f"sub-{s}" for s in subjects[:SUBJECTS_NAMED]) + more

    def channel_words(self) -> str:
        """Each channel type with its usual number of channels and its unit."""
        out = []
        for t in self.data.types:
            counts = [int(r.value(t, "n_channels")) for r in self.recs(ch_type=t) if np.isfinite(r.value(t, "n_channels"))]
            n = max(set(counts), key=counts.count) if counts else 0
            out.append(f"{TYPE_WORDS[t]} ({n} in most recordings, {unit_of(FAMILIES['std'], t, self.recs(ch_type=t))})")
        note = ("; MAG and GRAD shows the two types side by side, never pooled (fT and fT/cm)"
                if {"mag", "grad"} <= set(self.data.types) else "")
        return ", ".join(out) + note

    def prepared_words(self) -> list:
        """How the calculation prepared the recordings, counted: the channels it typed, the projectors, the head
        localization's signal and the typical amplitudes (each row only when the outputs hold it)."""
        recs = self.data.recordings
        simples = [r.simple for r in recs]
        typed = sum(1 for r in recs if PREP.type_notes(r.notes("INITIAL_INFO")))
        rows = [("Channels typed by the calculation", f"in {typed} of {len(recs)} recordings (from channels.tsv, or by "
                                                      "their names where it gives no type): How each recording was "
                                                      "read says which" if typed else ""),
                ("Projectors (SSP)", PREP.projector_summary(simples)),
                ("Head localization (cHPI)", PREP.chpi_summary(simples)),
                ("Typical amplitudes", PREP.amplitude_summary(simples))]
        return [(k, v) for k, v in rows if v]

    def read_table(self) -> str:
        """How the calculation read each recording: the channel types it gave, the projectors, the head localization's
        signal and its typical amplitudes ("" when the outputs hold none of them)."""
        rows = [[E(r.label), E("; ".join(PREP.type_notes(r.notes("INITIAL_INFO")))), E(PREP.projector_cell(r.simple)),
                 E(PREP.chpi_cell(r.simple)), E(PREP.amplitude_cell(r.simple))] for r in self.data.recordings]
        if not any(any(cell for cell in row[1:]) for row in rows):
            return ""
        return table(["Recording", "Channel types", "Projectors (SSP)", "Head localization (cHPI)",
                      "Typical amplitude (median STD)"], rows)

    def measures_words(self) -> str:
        """How many recordings have each measure, and how many lack it."""
        recs = self.data.recordings
        out = []
        for key in ("std", "ptp", "psd", "ecg", "eog", "muscle"):
            n = sum(1 for r in recs if key in r.text("metrics").split(","))
            out.append(f"{FAMILIES[key].short} {n}" + (f" ({len(recs) - n} without)" if n < len(recs) else ""))
        head = sum(1 for r in recs if np.isfinite(r.own("head_max_displacement")))
        out.append(f"head motion {head}")
        return ", ".join(out) + f" of {len(recs)} recordings"

    def drift_words(self) -> str:
        """How many recordings have drift, and why the others have none (their outputs, their settings, their
        length), each reason with its count."""
        recs = self.data.recordings
        n = sum(1 for r in recs if r.drift_found is not None)
        reasons = Counter(drift_reason(r.simple) for r in recs if r.drift_found is None)
        why = "; ".join(f"{text.rstrip('.')} ({k} recording{'s' if k != 1 else ''})" for text, k in reasons.items())
        return f"measured in {n} of {len(recs)} recordings" + (f". {why}." if why else "")

    def reference_words(self) -> list:
        """The EEG reference as the recordings say it (none for MEG): the one set and applied, in how many
        recordings, where it was not possible and why, the references the dataset recorded, the unit."""
        refs = [x for x in (eeg_reference(r.simple) for r in self.data.recordings) if x]
        return [(k, v) for k, v in _reference_counts(refs) if v] if refs else []

    def versions_words(self) -> str:
        """The MEEGqc versions that computed the recordings, and the note when they differ in version or settings."""
        versions = sorted({str(r.summary.get("meegqc_version")) for r in self.data.recordings
                           if r.summary.get("meegqc_version")})
        note = provenance_note(self.data.view.recordings, self.data.name)
        return f"MEEGqc {', '.join(versions) or 'unknown'}" + (f". {note}" if note else ", one settings file")

    def recordings_table(self) -> str:
        """Every recording: its name, subject, task and run, duration, channels, measures and MEEGqc version."""
        rows = []
        for r in self.data.recordings:
            dur = r.own("duration_s")
            chans = ", ".join(f"{int(r.value(t, 'n_channels'))} {TYPE_LABEL[t]}" for t in r.types
                              if np.isfinite(r.value(t, "n_channels")))
            rows.append([E(r.key), E(r.label), f"{dur:.1f}&#160;s" if np.isfinite(dur) else "n/a", E(chans),
                         E(r.text("metrics").replace(",", ", ")), E(str(r.summary.get("meegqc_version") or "n/a"))])
        return table(["Recording", "Subject, task and run", "Duration", "Channels", "Quality metrics computed",
                      "MEEGqc"],
                     rows, num_cols=(2,))

    def settings_section(self) -> Section:
        """The settings the calculation used, through the settings viewer, with each GQI attempt's."""
        body, raw = settings_html(self.data, "settings-ini")
        if raw:
            self.r.tail.append(raw)
        return Section("Settings", "about-settings", [Card("about-settings", "The settings the calculation used",
                                                           "dataset.about.settings", [Key(html=body)])])

    def columns_key(self, a) -> Key | None:
        """Which columns of an attempt's GQI table hold a value, and in how many rows."""
        t = a.table
        rows = [[f"<code>{E(str(c))}</code>", str(int(t[c].notna().sum())), str(len(t))] for c in t.columns]
        empty = [str(c) for c in t.columns if not t[c].notna().any()]
        note = (f"<p class='note'>{len(t.columns) - len(empty)} of {len(t.columns)} columns hold a value"
                + (f"; without any: {E(', '.join(empty))}" if empty else "") + ".</p>")
        return Key(html=note + table(["Column", "Rows with a value", "Rows"], rows, num_cols=(1, 2)))

    def sources(self) -> str:
        """The files of the calculation the built parts read (the summaries, the GQI tables and settings)."""
        rows = [[f"<code>{E(f.relpath)}</code>", E(f.kind), f"{_megabytes(f):.2f} MB"] for f in self.files_read()]
        return table(["File (relative to the folder it was read from)", "Kind", "Size"], rows, num_cols=(2,))

    def files_read(self) -> list:
        """The files of the kinds the built parts read, in the order the report reads them."""
        read = self.kinds_read()
        files = [f for f in self.data.view.files if f.kind in read or f.kind == "dataset_summary_index"]
        if "simple_metrics" in read:
            files += [r.simple_found for r in self.data.recordings if r.simple_found is not None]
        if "gqi_table" in read:
            files += [f for a in self.data.attempts for f in a.files]
        return files

    def kinds_read(self) -> set:
        """The kinds of file the built parts read (:mod:`meg_qc.report.parts`)."""
        return {kind for pid in self.selected for kind in BY_ID[pid].reads}

    def information(self) -> str:
        """The report information: when and how the report was built, and what computed what it shows."""
        calc = INFO.calculation_header(self.data.inventory)
        attempts = [{"attempt": a.key, "text": f"settings in {a.settings.name}" if a.settings else a.label}
                    for a in self.data.attempts]
        return INFO.report_information(built=INFO.now(), calc=calc, summaries=[r.summary for r in self.data.recordings],
                                       attempts=attempts, report_command=self.command, options=self.options,
                                       parts_note=self.parts_note, datasets=[self.data.name])

    def options_html(self) -> str:
        """How the report's parts, form and detail are chosen, and what this report was built with."""
        detail = ("full: every heatmap value in 64-bit floats" if self.detail.heatmaps == "f8"
                  else "compact: heatmaps in 32-bit floats")
        return ("<p>Which parts a report holds, one file or a folder of pages, and full or compact detail are chosen "
                "when it is built: on the command line (<code>--parts</code>, <code>--skip-parts</code>, "
                "<code>--add-parts</code>, <code>--list-parts</code>, <code>--split-output</code>, "
                "<code>--float32-heatmaps</code>, <code>--compact</code>, <code>--attempt</code>, "
                "<code>--input_tsv</code>), in the Python API and in the app.</p>"
                f"<dl class='facts'><dt>Detail</dt><dd>{E(detail)}</dd>"
                f"<dt>Parts</dt><dd>{E(self.parts_note or 'every part')}</dd></dl>")


def settings_html(data, element_id: str):
    """A dataset's settings viewer (:func:`meg_qc.report.info.settings_viewer`): the settings its calculation used
    and each GQI attempt's, every file read as UTF-8 (one that is not is said, :func:`meg_qc.report.info.read_text`);
    (its HTML, the element holding the .ini's text)."""
    used = data.used_settings
    text, problem = INFO.read_text(used.path) if used else (None, "")
    attempts, problems = [], [problem]
    for a in data.attempts:
        if a.settings is not None:
            gtext, gproblem = INFO.read_text(a.settings)
            attempts.append((a.key, a.settings.name, gtext))
            problems.append(gproblem)
    return INFO.settings_viewer(text, used.path.name if used else "settings.ini", element_id, attempts, problems)


def _megabytes(f) -> float:
    """A file's size in MB (NaN when it cannot be read)."""
    try:
        return f.path.stat().st_size / 1e6
    except OSError:
        return float("nan")


__all__ = ["AboutPages", "settings_html"]
