"""The dataset reports' figures drawn in the multi-dataset report (M3.3c3): its optional ``per_dataset`` parts.

Off by default (the report links to each dataset's own report instead): asked for (``--add-parts per_dataset``, or one
family's, ``--add-parts std.per_dataset``), each page of the report ends with the figures the dataset reports draw on
the same page (the Overview: each dataset's summary strip; a quality metric's page: its maps, distributions by task,
channel x epoch maps, fingerprints, flags and QC results), made by the dataset report's own builder
(:class:`meg_qc.report.dataset.Builder`) into this report, so they are the dataset reports' figures exactly. They are
switched by the dataset and its task in the top bar (a pick with search when the datasets are many), each dataset's
"All tasks" with two tasks or more; a card holds every dataset's figures, one shown at a time. A card of what the
thresholds flag stays QC.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

from meg_qc.report import dataset as D
from meg_qc.report.page import Card, Section
from meg_qc.report.parts import Selection, entries, selected


#: What a dataset report's card says under the dataset switch when the dataset (or its task) has no values for it.
EMPTY = "This dataset holds no values for this figure: choose another dataset (or task) in the top bar."


class PerDatasetPages:
    """The ``per_dataset`` sections of :class:`meg_qc.report.multi.Builder`."""

    def uses_of(self, name: str) -> tuple:
        """The switches a page uses: the channel type, and the dataset and its task when it draws the dataset reports'
        figures."""
        return ("rec", "type") if self.has(f"multi.{name}.per_dataset") else ("type",)

    def per_dataset_sections(self, name: str) -> List[Section]:
        """The section of the dataset reports' figures of a page (``name``: "overview" or a family), when asked."""
        pid = f"multi.{name}.per_dataset"
        if not self.has(pid):
            return []
        merged: Dict[str, Card] = {}
        for m in self.data.members:
            builder = self.dataset_builder(m)
            for card in _cards_of(builder, name):
                keys = [replace(k, rec=f"{m.name}|{rec}") for k in card.keys
                        for rec in ([k.rec] if k.rec else builder.task_keys)]
                if card.id in merged:
                    merged[card.id].keys.extend(keys)
                else:
                    merged[card.id] = replace(card, id=f"pd-{card.id}", part=pid, keys=keys, flags=card.qc, empty=EMPTY)
        if not merged:
            return []
        return [Section("Each dataset's figures", f"{name}-pd", list(merged.values()),
                        text="The figures each dataset's own report draws on this page: choose the dataset (and its "
                             "task) in the top bar.")]

    def dataset_builder(self, m) -> "D.Builder":
        """A dataset's report builder drawing into this report (one per dataset), its tasks registered as the top
        bar's dataset and task choices."""
        cache = self.__dict__.setdefault("_builders", {})
        if m.name not in cache:
            every = frozenset(p for e in entries("dataset") for p in selected("dataset", Selection(parts=(e.id,))))
            builder = D.Builder(m.data, every, self.detail)
            builder.r = self.r
            cache[m.name] = builder
            for task in builder.task_keys:
                types = [t for t in self.data.types if any(t in r.types for r in m.data.of_task(task))]
                self.dataset_keys.append({"key": f"{m.name}|{task}", "ent": {"dataset": m.name, "task": task},
                                          "types": types, "label": f"{m.name}, {'All tasks' if task == 'all' else task}"})
        return cache[m.name]


def _cards_of(builder, name: str) -> List[Card]:
    """The cards a dataset report draws on page ``name`` (the Overview's: its summary strip)."""
    entry = next(e for e in entries("dataset") if e.name == name)
    page = builder.page_builders()[name](entry)
    cards = [c for s in page.sections for c in s.cards if c is not None]
    if name == "overview":
        cards = [c for c in cards if c.part == "dataset.overview.summary_strip"]
    return cards


__all__ = ["PerDatasetPages"]
