"""The multi-dataset report: two datasets or more compared, QA and QC in one (M3.3c3, decision 16, REDESIGN 2.5).

One report per modality (MEG, EEG) across the datasets given, built from what each dataset's own report reads
(:mod:`meg_qc.report.multi_reading`), into the pages of the approved structure (:mod:`meg_qc.report.parts`, level
``multi``): About this report (the datasets with a link to each one's report, their settings and GQI attempts, the
columns of their GQI tables, how this report was built), Overview (the dataset means, the datasets side by side,
how to read the report), What to look at (every recording of every dataset), the Quality metrics (each family's
distribution with the datasets as groups, its fingerprint by dataset, what the thresholds flag by dataset and task,
the QC results; the aperiodic exponent; where the ECG and EOG references came from) and the Quality index (the GQI by
dataset and task). It is the subject and dataset reports' page (:mod:`meg_qc.report.page`): the same shell, menu,
top bar, cards, layout, Style menus, palettes and explanations; its top bar switches the channel type ("MAG and
GRAD" with both MEG types: side by side, never pooled). What the thresholds flag and the GQI are QC, tagged, so the
QC switch hides them and leaves the QA.

The dataset reports' figures are drawn here only when asked (the ``per_dataset`` parts,
:mod:`meg_qc.report.multi_per_dataset`): under a dataset switch (and the dataset's task switch) in the top bar, a
pick with search when the datasets are many. Otherwise the report links to each dataset's own report.

:func:`build` returns the report (:class:`meg_qc.report.page.Report`); :mod:`meg_qc.report.multi_build` writes it.
"""
from __future__ import annotations

from meg_qc.plotting.explanations import EXPLANATIONS
from meg_qc.plotting.explanations import PARTS as HELP_PARTS
from meg_qc.report.figures.groups import task_color
from meg_qc.report.multi_about import AboutPages
from meg_qc.report.multi_measures import MeasurePages
from meg_qc.report.multi_overview import OverviewPages
from meg_qc.report.multi_per_dataset import PerDatasetPages
from meg_qc.report.multi_reading import MultiData
from meg_qc.report.page import Card, Key, Page, Report, Section
from meg_qc.report.parts import entries
from meg_qc.report.subject import Detail, _shown, _type_options, keys_per_type

#: How the groups of a figure are made: by dataset, or by dataset and task.
BY_DATASET, BY_TASK = "dataset", "task"


class Builder(AboutPages, OverviewPages, MeasurePages, PerDatasetPages):
    """Builds one multi-dataset report (see the module's text)."""

    def __init__(self, data: MultiData, selected: frozenset[str], detail: Detail = Detail(), command: str = "",
                 options: tuple | list = (), parts_note: str = "", links: dict[str, str] | None = None):
        self.data, self.selected, self.detail = data, selected, detail
        self.command, self.options, self.parts_note = command, list(options), parts_note
        #: Each dataset's report as a link from where this report is written (none: not linked).
        self.links = dict(links or {})
        modality = "MEG" if data.modality == "meg" else "EEG"
        n = len(data.recordings)
        self.r = Report("multi", "Multi-dataset report",
                        f"{len(data.members)} {modality} datasets: {n} recording{'s' if n != 1 else ''} of "
                        f"{len(_subjects(data.recordings))} subjects")
        self.dataset_keys: list[dict] = []

    # ------------------------------------------------------------------ small helpers
    def has(self, pid: str) -> bool:
        return pid in self.selected

    def card(self, pid: str, cid: str, title: str, keys: list[Key], **kw) -> Card | None:
        if not self.has(pid) or not keys:
            return None
        return Card(cid, title, pid, keys, **kw)

    def add(self, spec) -> str | None:
        """Hold one of this report's own figures: its numeric x axes keep their tick labels level at every width
        (page.js flatTicks); the dataset reports' figures it draws (per_dataset) stay as their reports draw them."""
        if spec is not None:
            spec["flat_ticks"] = True
        return self.r.add(spec)

    def color_of(self, name: str) -> str:
        """A dataset's color, the same in every figure."""
        return task_color(self.data.names.index(name))

    def groups(self, ch_type: str | None, by: str = BY_DATASET) -> dict[str, list]:
        """The recordings of ``ch_type`` (any with None) grouped by dataset, or by dataset and task (``BY_TASK``);
        a group without a recording of the type left out."""
        out: dict[str, list] = {}
        for r in self.data.recordings:
            if ch_type is None or ch_type in r.types:
                out.setdefault(r.dataset if by == BY_DATASET else f"{r.dataset}: {r.task}", []).append(r)
        return out

    def group_colors(self, groups: dict[str, list]) -> dict[str, str]:
        """Each group's color: its dataset's."""
        return {label: self.color_of(recs[0].dataset) for label, recs in groups.items() if recs}

    def dataset_recs(self, name: str, ch_type: str | None = None) -> list:
        """A dataset's recordings of ``ch_type`` (every one with None)."""
        return [r for r in self.data.of(name) if ch_type is None or ch_type in r.types]

    def recs(self, ch_type: str | None = None) -> list:
        return [r for r in self.data.recordings if ch_type is None or ch_type in r.types]

    def per_type(self, fn, *, both: bool = False) -> list[Key]:
        """``fn(ch_type)`` for every channel type (and "both" with MAG and GRAD when ``both``), as keys."""
        return keys_per_type(self.data.types, fn, both)

    # ------------------------------------------------------------------ pages
    def build(self) -> Report:
        builders = {"about": self.page_about, "overview": self.page_overview, "findings": self.page_findings,
                    "gqi": self.page_gqi}
        for entry in entries("multi"):
            if any(pid.startswith(entry.id + ".") for pid in self.selected):
                page = builders.get(entry.name, lambda e, f=entry.name: self.page_family(e, f))(entry)
                if _shown(page):
                    self.r.pages.append(page)
        self.meta()
        self.r.help = {e: [[heading, getattr(EXPLANATIONS[e], f)] for f, heading in HELP_PARTS]
                       for e in self.used_help() if e in EXPLANATIONS}
        return self.r

    def used_help(self) -> list[str]:
        return [c.help for p in self.r.pages for s in p.sections for c in s.cards if c.help]

    def meta(self) -> None:
        """The page's switches: the channel type, and with the dataset reports' figures drawn (``per_dataset``) the
        dataset and its task, each dataset's tasks one choice each (:attr:`dataset_keys`)."""
        types = self.data.types
        every = {"key": "all", "ent": {}, "types": types, "label": "Every dataset"}
        recs = self.dataset_keys or [every]
        # no channel switch without a channel type measured (none of the types [GENERAL] ch_types names)
        switches = [{"id": "type", "label": "Channels", "options": _type_options(types, self.data.recordings)}
                    ] if types else []
        if self.dataset_keys:
            names = list(dict.fromkeys(r["ent"]["dataset"] for r in self.dataset_keys))
            tasks = list(dict.fromkeys(r["ent"]["task"] for r in self.dataset_keys))
            switches = [{"id": "dataset", "label": "Dataset", "options": [[n, n] for n in names]},
                        {"id": "task", "label": "Task", "options": [[t, "All tasks" if t == "all" else t]
                                                                    for t in tasks]}] + switches
        self.r.meta = {"about": self.r.about, "switches": switches, "recordings": recs, "all_types": types,
                       "default_type": types[0] if types else "", "attempts": [], "default_attempt": "",
                       "names": {"dataset": f"multi-dataset_{self.data.modality}"}}

    def page(self, entry, sections: list[Section], uses=("type",), absent: str = "") -> Page:
        sections = [Section(s.title, s.anchor, [c for c in s.cards if c is not None], s.text) for s in sections]
        return Page(entry.name, entry.label, entry.description, sections, uses=uses, group=entry.group, absent=absent,
                    qc=entry.name == "gqi", alerts=[] if absent else self.alerts(entry.name))


def _subjects(recs: list) -> set:
    return {(r.dataset, r.subject) for r in recs}


def build(data: MultiData, selected: frozenset[str], detail: Detail = Detail(), command: str = "",
          options: tuple | list = (), parts_note: str = "", links: dict[str, str] | None = None) -> Report:
    """The multi-dataset report of ``data`` holding the ``selected`` parts, linking each dataset's report (``links``:
    its path relative to where this report is written)."""
    return Builder(data, selected, detail, command, options, parts_note, links).build()


__all__ = ["BY_DATASET", "BY_TASK", "Builder", "build"]
