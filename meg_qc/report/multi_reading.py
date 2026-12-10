"""What the multi-dataset report reads (M3.3c3): each dataset's recordings, pooled, and each dataset's own report.

The report compares two datasets or more of one modality. Each dataset is read as its own report reads it
(:func:`meg_qc.report.dataset_reading.dataset_data`: the calculation's summaries, each recording's SimpleMetrics for
what the thresholds flag, every GQI attempt), so every number the multi-dataset report draws is one the dataset
report draws, or computed from them by the same summaries. The recordings of every dataset are pooled
(:class:`PooledRecording`: a recording named with its dataset) and grouped by dataset, or by dataset and task.

Each dataset's GQI is the attempt ``--attempt`` names where the dataset has it, else its latest (decision 16, the
approved structure 2.2). Its own report (:class:`OwnReport`) is the dataset report today's MEEGqc writes
(``desc-datasetReport_<meg|eeg>.html``, one file or its folder): current, missing, or older than its calculation
(older than its summaries or its newest GQI attempt, or written by a released version), which
:mod:`meg_qc.report.multi_build` builds first unless asked not to.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from functools import cached_property
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from meg_qc.outputs import Analysis, Inventory, select
from meg_qc.outputs.kinds import CURRENT
from meg_qc.report.dataset_reading import Attempt, DatasetData, Recording
from meg_qc.report.reading import TYPES

#: The kind of a dataset's own report (decision 16: ``desc-datasetReport_<meg|eeg>.html``).
DATASET_REPORT = "dataset_qa_report"
#: The calculation's files whose time says when it was last computed (its summaries and GQI attempts).
CALCULATED = ("dataset_recordings", "dataset_summary_index", "gqi_table")


@dataclass
class OwnReport:
    """A dataset's own report as the multi-dataset report links to it: where it is (None when missing), its state
    ("current", "built" for this report, "missing" or "older" than its calculation), when it was written and the
    command that builds it."""

    path: Optional[Path]
    state: str
    command: str
    written: float = float("nan")


@dataclass(eq=False)
class PooledRecording(Recording):
    """A recording of the comparison: the dataset's recording, its key and words carrying its dataset's name."""

    dataset: str = ""

    @property
    def own_label(self) -> str:
        """The recording's words in its dataset (without the dataset's name)."""
        return Recording.label.fget(self)

    @property
    def label(self) -> str:
        return f"{self.dataset}: {self.own_label}"


@dataclass
class Member:
    """One dataset of the comparison: its name (unique in the report), where its MEEGqc folder is (from the folder
    that holds the dataset, never absolute), its analysis, what its own report reads, the attempt shown and its own
    report."""

    name: str
    folder: str
    analysis: Analysis
    data: DatasetData
    report: OwnReport
    attempt: Optional[Attempt] = None

    @property
    def recordings(self) -> List[Recording]:
        return self.data.recordings


@dataclass
class MultiData:
    """The datasets of one modality and their recordings pooled."""

    modality: str
    members: List[Member]
    recordings: List[PooledRecording] = field(default_factory=list)

    @cached_property
    def names(self) -> List[str]:
        return [m.name for m in self.members]

    @cached_property
    def types(self) -> List[str]:
        present = {t for r in self.recordings for t in r.types}
        return [t for t in TYPES if t in present]

    def of(self, name: str) -> List[PooledRecording]:
        """The pooled recordings of one dataset."""
        return [r for r in self.recordings if r.dataset == name]

    def member(self, name: str) -> Member:
        return next(m for m in self.members if m.name == name)


def unique_names(paths: Sequence[str]) -> List[str]:
    """Each dataset's name in the report: its folder's name, with its parent folder when two datasets share it (and
    a number when that does not tell them apart either)."""
    base = [os.path.basename(os.path.normpath(p)) for p in paths]
    out = []
    for p, name in zip(paths, base):
        if base.count(name) > 1:
            name = f"{os.path.basename(os.path.dirname(os.path.normpath(p)))}/{name}"
        out.append(name)
    twice = {name for name in out if out.count(name) > 1}
    seen: Dict[str, int] = {}
    for i, name in enumerate(out):
        if name in twice:
            seen[name] = seen.get(name, 0) + 1
            out[i] = f"{name} ({seen[name]})"
    return out


def shown_attempt(data: DatasetData, attempt: Optional[int]) -> Optional[Attempt]:
    """The GQI attempt the multi-dataset report shows of a dataset: ``attempt`` where the dataset has it, else its
    latest (None without any)."""
    if not data.attempts:
        return None
    if attempt is not None:
        asked = next((a for a in data.attempts if a.key == str(attempt)), None)
        if asked is not None:
            return asked
    numbered = [a for a in data.attempts if a.key.isdigit()]
    return (numbered or data.attempts)[-1]


def pooled(members: Sequence[Member]) -> List[PooledRecording]:
    """Every member's recordings, each keyed and named with its dataset."""
    out = []
    for m in members:
        for r in m.recordings:
            values = {f.name: getattr(r, f.name) for f in fields(Recording)}
            values["key"] = f"{m.name}/{r.key}"
            out.append(PooledRecording(**values, dataset=m.name))
    return out


def own_report(reports: Inventory, calculation: Inventory, modality: str, command: str) -> OwnReport:
    """A dataset's own report of ``modality`` and its state (see the module's text): ``reports`` the scan of the
    folder its reports are written to, ``calculation`` the scan of its calculation (the same folder unless the reports
    go elsewhere)."""
    found = [f for f in select(reports, DATASET_REPORT) if _modality(f, "meg") == modality]
    current = [f for f in found if f.variant == CURRENT]
    if not current:
        return OwnReport(None, "older" if found else "missing", command)
    written = _mtime(current[0].path)
    newest = _newest_calculation((reports, calculation), modality)
    return OwnReport(current[0].path, "older" if newest > written else "current", command, written)


def _modality(found, default: str) -> str:
    return found.param("modality") or default


def _newest_calculation(inventories, modality: str) -> float:
    """When the newest calculated output of ``modality`` was written (-inf when none says)."""
    times = [_mtime(f.path) for inventory in inventories for f in inventory.found
             if f.kind in CALCULATED and _modality(f, modality) == modality]
    return max((t for t in times if t == t), default=float("-inf"))


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return float("nan")


def dataset_command(path: str, options: str = "") -> str:
    """The command that builds one dataset's report, run from the folder that holds the dataset (``options``: the
    output folder, layout and profile it was read with): the dataset by its folder's name, never an absolute path
    (a report is shared)."""
    name = os.path.basename(os.path.normpath(path))
    return " ".join(x for x in ("run-meegqc-plotting --inputdata", _quoted(name), options, "--dataset-report") if x)


def _quoted(path: str) -> str:
    return f'"{path}"' if any(c.isspace() for c in str(path)) else str(path)


__all__ = ["CALCULATED", "DATASET_REPORT", "Member", "MultiData", "OwnReport", "PooledRecording",
           "dataset_command", "own_report", "pooled", "shown_attempt", "unique_names"]
