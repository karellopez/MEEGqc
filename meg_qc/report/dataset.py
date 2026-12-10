"""The dataset report: QA and QC in one (M3.3).

One report per dataset and modality (MEG, EEG), built from the calculation's
summaries, each recording's SimpleMetrics and every GQI attempt found
(:mod:`meg_qc.report.dataset_reading`), into the pages the approved structure
gives (:mod:`meg_qc.report.parts`, level ``dataset``): About this report,
Overview, What to look at, the Quality metrics (STD, PtP, PSD, ECG, EOG, Muscle, Head
motion) and the Quality index. It is the subject report's page (the same shell,
menu, top bar, cards, layout, Style menus, palettes and explanations,
:mod:`meg_qc.report.page`); its top bar switches the task (and "All tasks" with
two tasks or more), the channel type ("MAG and GRAD" with both MEG types: the
types side by side, never pooled) and the GQI attempt. What the thresholds flag
(QC) is in cards and views of its own, tagged, so the page's QC switch hides it
and leaves the QA; the GQI is QC too.

:func:`build` returns the report (:class:`meg_qc.report.page.Report`); the
driver (:func:`meg_qc.report.dataset_build.make_dataset_reports`) writes it. The
:class:`Builder` holds what every page uses; its pages are written by the
classes it is made of: :mod:`meg_qc.report.dataset_about` (About this report),
:mod:`meg_qc.report.dataset_overview` (Overview), :mod:`meg_qc.report.dataset_findings`
(What to look at), :mod:`meg_qc.report.dataset_measures` (the Quality metrics) and
:mod:`meg_qc.report.dataset_quality` (the Quality index); its maps are placed by :mod:`meg_qc.report.places`, at one
recording of each task.
"""
from __future__ import annotations

from meg_qc.plotting.explanations import EXPLANATIONS
from meg_qc.plotting.explanations import PARTS as HELP_PARTS
from meg_qc.report.dataset_measures import MeasurePages
from meg_qc.report.dataset_overview import OverviewPages
from meg_qc.report.dataset_quality import QualityPages
from meg_qc.report.dataset_about import AboutPages
from meg_qc.report.dataset_findings import FindingsPages
from meg_qc.report.dataset_reading import ALL_TASKS, DatasetData, Recording
from meg_qc.report.page import Card, Key, Page, Report, Section
from meg_qc.report.parts import entries
from meg_qc.report.places import MapPlaces
from meg_qc.report.reading import TYPE_LABEL
from meg_qc.report.subject import Detail, _default_type, _shown, _type_options


class Builder(AboutPages, OverviewPages, FindingsPages, MeasurePages, QualityPages, MapPlaces):
    """Builds one dataset report (see the module's text)."""

    def __init__(self, data: DatasetData, selected: frozenset[str], detail: Detail = Detail(), command: str = "",
                 options: tuple | list = (), parts_note: str = ""):
        self.data, self.selected, self.detail = data, selected, detail
        self.command, self.options, self.parts_note = command, list(options), parts_note
        modality = "MEG" if data.modality == "meg" else "EEG"
        systems = ", ".join(s for s in dict.fromkeys(r.text("system") for r in data.recordings) if s and s != modality)
        self.r = Report("dataset", "Dataset report",
                        f"{data.name} ({modality}{', ' + systems if systems else ''}): {len(data.recordings)} "
                        f"recording{'s' if len(data.recordings) != 1 else ''} of {len(data.subjects)} "
                        f"subject{'s' if len(data.subjects) != 1 else ''}")
        self.places = {}
        self.settings = data.settings_values()

    # ------------------------------------------------------------------ small helpers
    def has(self, pid: str) -> bool:
        return pid in self.selected

    def card(self, pid: str, cid: str, title: str, keys: list[Key], **kw) -> Card | None:
        if not self.has(pid) or not keys:
            return None
        return Card(cid, title, pid, keys, **kw)

    def add(self, spec) -> str | None:
        return self.r.add(spec)

    def setting(self, section: str, key: str, default=None):
        return (self.settings.get(section) or {}).get(key, default)

    @property
    def tasks(self) -> list[str]:
        return self.data.tasks

    @property
    def task_keys(self) -> list[str]:
        """The task switch's values: each task, and "All tasks" with two tasks or more."""
        return self.tasks + ([ALL_TASKS] if len(self.tasks) > 1 else [])

    def recs(self, task: str = ALL_TASKS, ch_type: str | None = None) -> list[Recording]:
        return [r for r in self.data.of_task(task) if ch_type is None or ch_type in r.types]

    def per_type(self, fn, *, both: bool = False) -> list[Key]:
        """``fn(ch_type)`` for every channel type (and "both" with MAG and GRAD when ``both``), as keys."""
        out = []
        types = list(self.data.types) + (["both"] if both and {"mag", "grad"} <= set(self.data.types) else [])
        for t in types:
            k = fn(t)
            if k is not None:
                k.type = t
                k.label = k.label or ("MAG and GRAD" if t == "both" else TYPE_LABEL[t])
                out.append(k)
        return out

    def per_task_type(self, fn, *, both: bool = False) -> list[Key]:
        """``fn(task, ch_type)`` for every task switch value and channel type, as keys."""
        out = []
        for task in self.task_keys:
            for k in self.per_type(lambda t: fn(task, t), both=both):
                k.rec = task
                out.append(k)
        return out

    def per_attempt(self, fn) -> list[Key]:
        out = []
        for a in self.data.attempts:
            k = fn(a)
            if k is not None:
                k.attempt = a.key
                out.append(k)
        return out

    # ------------------------------------------------------------------ pages
    def build(self) -> Report:
        self.meta()
        builders = self.page_builders()
        for entry in entries("dataset"):
            if any(pid.startswith(entry.id + ".") for pid in self.selected):
                page = builders[entry.name](entry)
                if _shown(page):
                    self.r.pages.append(page)
        self.r.help = {e: [[heading, getattr(EXPLANATIONS[e], f)] for f, heading in HELP_PARTS]
                       for e in self.used_help() if e in EXPLANATIONS}
        return self.r

    def page_builders(self) -> dict[str, object]:
        """Each page's writer, by the page's name in :mod:`meg_qc.report.parts`."""
        out = {"about": self.page_about, "overview": self.page_overview, "findings": self.page_findings,
               "gqi": self.page_gqi}
        for family in ("std", "ptp", "drift", "psd", "ecg", "eog", "muscle", "head"):
            out[family] = (lambda e, f=family: self.page_family(e, f))
        return out

    def used_help(self) -> list[str]:
        return [c.help for p in self.r.pages for s in p.sections for c in s.cards if c.help]

    def meta(self) -> None:
        """The page's switches (the task, the channel types, the GQI attempts) and each task's place among them."""
        types = self.data.types
        recs = [{"key": t, "ent": {"task": t}, "types": _types_of(self.recs(t)), "label": _task_words(t),
                 "attempts": [a.key for a in self.data.attempts]} for t in self.task_keys]
        switches = [{"id": "task", "label": "Task", "options": [[t, _task_words(t)] for t in self.task_keys]},
                    {"id": "type", "label": "Channels", "options": _type_options(types, [_Types(r["types"])
                                                                                       for r in recs])}]
        if self.data.attempts:
            switches.append({"id": "attempt", "label": "GQI attempt",
                             "options": [[a.key, a.label] for a in self.data.attempts]})
        self.r.meta = {"about": self.r.about, "switches": switches, "recordings": recs,
                       "default_type": _default_type([_Types(recs[0]["types"])], types) if recs else "",
                       "attempts": [a.key for a in self.data.attempts], "default_attempt": self.data.first_attempt,
                       "names": {"dataset": self.data.name}}

    def page(self, entry, sections: list[Section], uses=("rec", "type"), absent: str = "") -> Page:
        sections = [Section(s.title, s.anchor, [c for c in s.cards if c is not None], s.text) for s in sections]
        return Page(entry.name, entry.label, entry.description, sections, uses=uses, group=entry.group, absent=absent,
                    qc=entry.name == "gqi")


class _Types:
    """A switch value's channel types, as :func:`meg_qc.report.subject._type_options` reads a recording."""

    def __init__(self, types):
        self.types = list(types)


def _types_of(recs: list[Recording]) -> list[str]:
    present = {t for r in recs for t in r.types}
    return [t for t in ("mag", "grad", "eeg") if t in present]


def _task_words(task: str) -> str:
    return "All tasks" if task == ALL_TASKS else task


def build(data: DatasetData, selected: frozenset[str], detail: Detail = Detail(), command: str = "",
          options: tuple | list = (), parts_note: str = "") -> Report:
    """The dataset report of ``data`` holding the ``selected`` parts."""
    return Builder(data, selected, detail, command, options, parts_note).build()


__all__ = ["Builder", "build"]
