"""The subject report: QA and QC in one (M3.3).

One report per subject and modality (MEG, EEG), built from the calculation's
outputs (:mod:`meg_qc.report.reading`) into the pages the approved structure
gives (:mod:`meg_qc.report.parts`): About this report, Overview, What to look at,
the Quality metrics (STD, PtP, Drift, PSD, ECG, EOG, Muscle, Head motion, Events) and the
Quality index. What the thresholds flag (QC) is drawn on the measures' own
figures and tagged, so the page's QC switch hides it and leaves the QA.
:func:`build` returns the report (:class:`meg_qc.report.page.Report`); the
driver (:mod:`meg_qc.report.build`) writes it. The :class:`Builder` holds what
every page uses (the cards, the switches, the maps' places); its pages are
written by the classes it is made of: :mod:`meg_qc.report.pages_about`,
:mod:`~meg_qc.report.pages_overview` (Overview, What to look at),
:mod:`~meg_qc.report.pages_measures` (STD, PtP, Drift, PSD),
:mod:`~meg_qc.report.pages_artifacts` (ECG, EOG, Muscle, Head motion) and
:mod:`~meg_qc.report.pages_quality` (Events, Quality index); where its maps put
the channels, by :mod:`meg_qc.report.places`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from meg_qc.plotting.explanations import PARTS as HELP_PARTS
from meg_qc.plotting.explanations import EXPLANATIONS
from meg_qc.report.page import Card, Key, Page, Report, Section
from meg_qc.report.pages_about import AboutPages
from meg_qc.report.pages_artifacts import ArtifactPages
from meg_qc.report.pages_measures import MeasurePages
from meg_qc.report.pages_overview import OverviewPages
from meg_qc.report.pages_quality import EventAndQualityPages
from meg_qc.report.parts import entries
from meg_qc.report.places import MapPlaces
from meg_qc.report.reading import SWITCH_ENTITIES, TYPE_LABEL, RecordingData, SubjectData

DEFAULT_THRESHOLD = 0.8


@dataclass(frozen=True)
class Detail:
    """How long traces and heatmaps are stored: "f8" (full, the default) or "f4" (32-bit floats), and whether
    long traces are stored as their envelope."""

    traces: str = "f8"
    heatmaps: str = "f8"
    envelope: bool = False


class Pages(AboutPages, OverviewPages, MeasurePages, ArtifactPages, EventAndQualityPages):
    """Every page of the subject report, each group written by its own class."""


class Builder(Pages, MapPlaces):
    """Builds one subject report (see the module's text)."""

    def __init__(self, data: SubjectData, selected: FrozenSet[str], detail: Detail = Detail(), command: str = "",
                 options: Sequence[Tuple[str, str]] = (), parts_note: str = ""):
        self.data, self.selected, self.detail = data, selected, detail
        self.command, self.options, self.parts_note = command, list(options), parts_note
        modality = "MEG" if data.modality == "meg" else "EEG"
        recs = data.recordings
        system = recs[0].system if recs else ""
        system = "" if system.upper() == modality else system  # an EEG recording's system says EEG again
        self.r = Report("subject", "Subject report",
                        f"sub-{data.subject} · {data.dataset_name} ({modality}{', ' + system if system else ''})")
        self.places = {}  # a recording's key -> where its channels are (MapPlaces.place)
        self.settings = data.settings_values()
        self.threshold = self._threshold()

    # ------------------------------------------------------------------ small helpers
    def trace_words(self) -> str:
        """What a long trace's card says it holds."""
        if self.detail.envelope:
            return ("Built with --trace-envelope: a trace of more than 4,000 samples keeps its envelope (the lowest and "
                    "the highest sample of each of 2,000 equal spans), so zooming in does not show every sample")
        return "Every stored sample, drawn at the screen's resolution and in full as you zoom in"

    def has(self, pid: str) -> bool:
        return pid in self.selected

    def card(self, pid: str, cid: str, title: str, keys: List[Key], **kw) -> Optional[Card]:
        if not self.has(pid) or not keys:
            return None
        return Card(cid, title, pid, keys, **kw)

    def setting(self, section: str, key: str, default=None):
        return (self.settings.get(section) or {}).get(key, default)

    def _threshold(self) -> float:
        for r in self.data.recordings:
            v = (r.summary.get("gqi_measures") or {}).get("correlation_threshold")
            if v is not None:
                return float(v)
        try:
            return float(self.setting("GlobalQualityIndex", "correlation_threshold", DEFAULT_THRESHOLD))
        except (TypeError, ValueError):
            return DEFAULT_THRESHOLD

    def keys_for(self, fn, *, types=True, both=False) -> List[Key]:
        """``fn(rec, ch_type)`` (or ``fn(rec)``) for every recording (and type), as keys."""
        out = []
        for rec in self.data.recordings:
            if not types:
                k = fn(rec)
                if k is not None:
                    k.rec = rec.key
                    out.append(k)
                continue
            for t in rec.types:
                k = fn(rec, t)
                if k is not None:
                    k.rec, k.type = rec.key, t
                    out.append(k)
            if both and "mag" in rec.types and "grad" in rec.types:
                k = fn(rec, "both")
                if k is not None:
                    k.rec, k.type = rec.key, "both"
                    out.append(k)
        return out

    def add(self, spec) -> Optional[str]:
        return self.r.add(spec)

    # ------------------------------------------------------------------ pages
    def build(self) -> Report:
        self.meta()
        builders = self.page_builders()
        for entry in entries("subject"):
            if any(pid.startswith(entry.id + ".") for pid in self.selected):
                page = builders[entry.name](entry)
                if _shown(page):
                    self.r.pages.append(page)
        self.r.help = {e: [[heading, getattr(EXPLANATIONS[e], f)] for f, heading in HELP_PARTS]
                       for e in self.used_help() if e in EXPLANATIONS}
        return self.r

    def page_builders(self):
        """Each page's writer, by the page's name in :mod:`meg_qc.report.parts`."""
        return {"about": self.page_about, "overview": self.page_overview, "findings": self.page_findings,
                "std": lambda e: self.page_amplitude(e, "std"), "ptp": lambda e: self.page_amplitude(e, "ptp"),
                "drift": self.page_drift, "psd": self.page_psd, "ecg": lambda e: self.page_artifact(e, "ecg"),
                "eog": lambda e: self.page_artifact(e, "eog"), "muscle": self.page_muscle,
                "head": self.page_head, "events": self.page_events, "gqi": self.page_gqi}

    def used_help(self) -> List[str]:
        return [c.help for p in self.r.pages for s in p.sections for c in s.cards if c.help]

    def meta(self) -> None:
        """The page's switches (the entities that tell recordings apart, the channel types, the GQI attempts) and
        each recording's place among them."""
        recs = self.data.recordings
        dims = _entity_switches(recs)
        types = self.data.types
        # no channel switch without a channel type measured (none of the types [GENERAL] ch_types names)
        switches = list(dims) + ([{"id": "type", "label": "Channels", "options": _type_options(types, recs)}]
                                 if types else [])
        attempts = [str(a) for a in self.data.attempts]
        if attempts:
            switches.append({"id": "attempt", "label": "GQI attempt", "options": [[a, f"Attempt {a}"] for a in attempts]})
        self.r.meta = {
            "about": self.r.about, "switches": switches, "names": {"dataset": self.data.dataset_name},
            "recordings": [{"key": r.key, "ent": {d["id"]: r.entity(d["id"]) for d in dims}, "types": r.types,
                            "attempts": [str(a) for a, _f in r.gqi], "label": r.label} for r in recs],
            "default_type": _default_type(recs, types),
            "attempts": attempts, "default_attempt": attempts[-1] if attempts else None,
        }

    def page(self, entry, sections: List[Section], uses=("rec", "type"), absent: str = "") -> Page:
        sections = [Section(s.title, s.anchor, [c for c in s.cards if c is not None], s.text) for s in sections]
        return Page(entry.name, entry.label, entry.description, sections, uses=uses, group=entry.group, absent=absent,
                    qc=entry.name == "gqi", alerts=[] if absent else self.alerts(entry.name))


def _shown(page) -> bool:
    """True when a page has a card to show, or says why it has none."""
    return page is not None and (any(s.cards for s in page.sections) or bool(page.absent))


def _entity_switches(recs: Sequence[RecordingData]) -> List[Dict]:
    """A switch per entity whose values tell the recordings apart (task and run always, when held)."""
    dims = []
    for key, label in SWITCH_ENTITIES:
        values = list(dict.fromkeys(v for v in (r.entity(key) for r in recs) if v))
        if values and (len(values) > 1 or key in ("task", "run")):
            dims.append({"id": key, "label": label, "options": [[v, v] for v in values]})
    return dims


def _type_options(types: Sequence[str], recs: Sequence[RecordingData]) -> List[List[str]]:
    """The channel-type switch's options: each type, and MAG and GRAD together after GRAD when a recording has both."""
    both = any("mag" in r.types and "grad" in r.types for r in recs)
    out = []
    for t in types:
        out.append([t, TYPE_LABEL[t]])
        if t == "grad" and both:
            out.append(["both", "MAG and GRAD"])
    return out


def keys_per_type(types: Sequence[str], fn, both: bool = False) -> List[Key]:
    """``fn(ch_type)`` for every channel type of ``types`` (and "both" with MAG and GRAD when ``both``), as keys:
    the dataset and multi-dataset reports' cards one key per type."""
    out = []
    for t in list(types) + (["both"] if both and {"mag", "grad"} <= set(types) else []):
        k = fn(t)
        if k is not None:
            k.type = t
            k.label = k.label or ("MAG and GRAD" if t == "both" else TYPE_LABEL[t])
            out.append(k)
    return out


def _default_type(recs: Sequence[RecordingData], types: Sequence[str]) -> str:
    """The type shown first: the first recording's first, else the subject's first ("" for none)."""
    if recs and recs[0].types:
        return recs[0].types[0]
    return types[0] if types else ""


def build(data: SubjectData, selected: FrozenSet[str], detail: Detail = Detail(), command: str = "",
          options: Sequence[Tuple[str, str]] = (), parts_note: str = "") -> Report:
    """The subject report of ``data`` holding the ``selected`` parts."""
    return Builder(data, selected, detail, command, options, parts_note).build()


__all__ = ["Builder", "Detail", "build"]
