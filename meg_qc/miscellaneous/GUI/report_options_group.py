"""The "Report options" group of the plotting tab, made from their definition (M3.1i; the parts tree since 3.3c3).

Every switch here comes from :mod:`meg_qc.plotting.report_options` and :mod:`meg_qc.report.parts`, read when the
group is built, and nothing is named by hand:

* one checkbox per on/off option of ``OPTIONS``, its ``label`` and its ``tooltip``; an option that loses something
  (``lossless`` False) carries :data:`LOSSY_MARK` after its label, every one the same way;
* one checkbox per preset of ``PRESETS``: it ticks and unticks the options it turns on (its ``fields``), shows ticked
  when all of them are, unticked when none is and partly ticked otherwise, and a click never makes it "partly"
  (:class:`PresetBox`);
* the parts the reports hold (REDESIGN 4.3): a checkbox tree made from the one definition of the reports' parts
  (``meg_qc.report.parts.PARTS``), one branch per report the plotting builds (:meth:`ReportOptionsGroup.set_levels`:
  the Reports switches), then its menu entries, then their parts; a branch checks or clears everything below it and
  shows partly checked when some of it is; the hover text is the part's description; every default part checked, the
  optional ones (the multi-dataset report's ``per_dataset`` figures) unchecked and marked; a part every report holds
  (its report information) checked and fixed. The tree gives the same selection the command line's ``--skip-parts``
  and ``--add-parts`` give (:meth:`ReportOptionsGroup.options`: a whole entry or report unchecked is skipped by its
  id, an optional part checked is added by its id), and a report with nothing ticked refuses the run with a sentence
  (:meth:`ReportOptionsGroup.refusal`), as the command line refuses an empty selection.

The choices are kept in the GUI's preferences (``settings_store``) under keys of their own,
``report_options/<option>`` and ``report_options/tree/skip`` and ``report_options/tree/add`` (the tree's selection as
part ids); a stored id the definition no longer has is never read. :meth:`ReportOptionsGroup.options` gives the
:class:`~meg_qc.plotting.report_options.ReportOptions` the switches say, which the window sends to the process that
builds the reports (:mod:`meg_qc.plotting.report_options_json`): the same the command line's flags give for the same
choices.
"""
from __future__ import annotations

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import QCheckBox, QLabel, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from meg_qc.plotting import report_options as definition
from meg_qc.plotting import report_options_json
from meg_qc.report.parts import BY_ID, LEVEL_LABELS, LEVELS, entries, parts_of

#: What follows the label of an option that loses something.
LOSSY_MARK = " (lossy)"
#: What follows the label of a part built only when asked for.
OPTIONAL_MARK = " (optional)"
#: The group's name (the label of its row in the plotting tab).
TITLE = "Report options"
#: The prefix of the preferences' keys.
KEY = "report_options"
#: The sentence under the switches saying what the mark means.
LOSSY_NOTE = f"Options marked{LOSSY_MARK} leave something out of the reports: hover over one to see what."
#: The role of a tree item that holds its id (a report's level, an entry's, a part's).
ID_ROLE = Qt.ItemDataRole.UserRole


def shown_label(option) -> str:
    """An option's label as the group shows it: marked when it loses something."""
    return option.label + ("" if option.lossless else LOSSY_MARK)


class PresetBox(QCheckBox):
    """A preset's checkbox: ticked when every option it turns on is, unticked when none is, partly ticked otherwise.
    A click ticks them all (from unticked or partly ticked) or unticks them all (from ticked): the user never sets
    "partly"."""

    def nextCheckState(self) -> None:
        checked = self.checkState() == Qt.CheckState.Checked
        self.setCheckState(Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked)


class ReportOptionsGroup(QWidget):
    """The plotting tab's report options (see the module's text): a column with the presets, the on/off options, the
    tree of the reports' parts and what the lossy mark means."""

    def __init__(self, store: QSettings, parent: QWidget | None = None):
        super().__init__(parent)
        self._store = store
        defaults = definition.ReportOptions()
        #: The on/off options' checkboxes, by field; the presets' checkboxes, by name.
        self.switches: dict[str, QCheckBox] = {}
        self.presets: dict[str, PresetBox] = {}
        #: The tree's items: each report's (by level) and each part's (by id).
        self.levels: dict[str, QTreeWidgetItem] = {}
        self.items: dict[str, QTreeWidgetItem] = {}
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        for preset in definition.PRESETS:
            box = PresetBox(preset.label, self)
            box.setTristate(True)
            box.setToolTip(preset.tooltip)
            box.clicked.connect(lambda _checked, p=preset: self._apply_preset(p))
            column.addWidget(box)
            self.presets[preset.name] = box
        for option in definition.OPTIONS:
            if isinstance(getattr(defaults, option.name), tuple):
                continue
            box = QCheckBox(shown_label(option), self)
            box.setToolTip(option.tooltip)
            box.setChecked(bool(self._store.value(f"{KEY}/{option.name}", bool(getattr(defaults, option.name)),
                                                  type=bool)))
            box.toggled.connect(lambda checked, name=option.name: self._switched(f"{KEY}/{name}", checked))
            column.addWidget(box)
            self.switches[option.name] = box
        column.addWidget(QLabel("Report parts (hover over one for what it holds):", self))
        self.tree = self._make_tree()
        column.addWidget(self.tree)
        note = QLabel(LOSSY_NOTE, self)
        note.setWordWrap(True)
        column.addWidget(note)
        self._show_presets()

    # -- the tree of parts ------------------------------------------------
    def _make_tree(self) -> QTreeWidget:
        tree = QTreeWidget(self)
        tree.setHeaderHidden(True)
        tree.setMinimumHeight(220)
        skipped, added = self._stored_ids("skip"), self._stored_ids("add")
        for level in LEVELS:
            top = _item(tree, level, LEVEL_LABELS[level].capitalize(), f"Every part of the {LEVEL_LABELS[level]}.")
            top.setFlags(top.flags() | Qt.ItemFlag.ItemIsAutoTristate)
            self.levels[level] = top
            for entry in entries(level):
                branch = _item(top, entry.id, entry.label, entry.description)
                branch.setFlags(branch.flags() | Qt.ItemFlag.ItemIsAutoTristate)
                for part in parts_of(entry.id):
                    self.items[part.id] = self._part_item(branch, part, skipped, added)
        tree.itemChanged.connect(lambda _changed, _column: self._tree_changed())
        return tree

    def _part_item(self, branch: QTreeWidgetItem, part, skipped: set, added: set) -> QTreeWidgetItem:
        """One part's item: checked by default, an optional one unchecked and marked, a required one fixed."""
        item = _item(branch, part.id, part.label + ("" if part.default else OPTIONAL_MARK), part.description)
        on = part.required or (part.id in added if not part.default else not _skipped(part.id, skipped))
        item.setCheckState(0, Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
        if part.required:
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable & ~Qt.ItemFlag.ItemIsEnabled)
            item.setToolTip(0, part.description + " Every report holds it.")
        return item

    def _stored_ids(self, which: str) -> set:
        """The part, entry or report ids stored under ``report_options/tree/<which>`` the definition still has."""
        text = str(self._store.value(f"{KEY}/tree/{which}", "") or "")
        known = set(BY_ID) | {e.id for lv in LEVELS for e in entries(lv)} | set(LEVELS)
        return {x for x in text.split(",") if x in known}

    def _tree_changed(self) -> None:
        skipped, added = self.selection()
        self._store.setValue(f"{KEY}/tree/skip", ",".join(skipped))
        self._store.setValue(f"{KEY}/tree/add", ",".join(added))

    def set_levels(self, levels: list[str]) -> None:
        """Show the branches of the reports the plotting builds (the Reports switches; every one with none); the
        others keep their choices."""
        chosen = set(levels)
        for level, item in self.levels.items():
            item.setHidden(bool(chosen) and level not in chosen)

    # -- reacting --------------------------------------------------------
    def _switched(self, key: str, checked: bool) -> None:
        self._store.setValue(key, bool(checked))
        self._show_presets()

    def _apply_preset(self, preset) -> None:
        """Tick (or, when every one is ticked, untick) the options ``preset`` turns on."""
        on = self.presets[preset.name].checkState() == Qt.CheckState.Checked
        for name in preset.fields:
            self.switches[name].setChecked(on)
        self._show_presets()

    def _show_presets(self) -> None:
        """Each preset ticked, unticked or partly ticked as its options are."""
        for preset in definition.PRESETS:
            ticked = [self.switches[name].isChecked() for name in preset.fields]
            state = (Qt.CheckState.Checked if all(ticked) else
                     Qt.CheckState.Unchecked if not any(ticked) else Qt.CheckState.PartiallyChecked)
            box = self.presets[preset.name]
            box.blockSignals(True)
            box.setCheckState(state)
            box.blockSignals(False)

    # -- what it says ----------------------------------------------------
    def selection(self) -> tuple:
        """(skipped, added): the ids of the default parts unchecked (a whole entry or report by its own id) and of
        the optional parts checked."""
        skipped: list[str] = []
        for level, top in self.levels.items():
            if _all_off(top):
                skipped.append(level)
                continue
            for k in range(top.childCount()):
                branch = top.child(k)
                skipped += [branch.data(0, ID_ROLE)] if _all_off(branch) else _unchecked_defaults(branch)
        added = [pid for pid, item in self.items.items()
                 if not BY_ID[pid].default and item.checkState(0) == Qt.CheckState.Checked]
        return tuple(skipped), tuple(added)

    def options(self) -> "definition.ReportOptions":
        """The report options the switches say: the on/off options and the tree's selection."""
        values = {name: box.isChecked() for name, box in self.switches.items()}
        skipped, added = self.selection()
        return definition.ReportOptions(**values, skip_parts=skipped, add_parts=added)

    def as_json(self) -> dict:
        """:meth:`options` as JSON, as the window sends them to the process that builds the reports
        (:func:`meg_qc.plotting.report_options_json.to_json`)."""
        return report_options_json.to_json(self.options())

    def refusal(self) -> str | None:
        """The sentence refusing a run whose tree leaves a report it builds nothing (no part ticked), or None."""
        empty = [LEVEL_LABELS[lv] for lv, top in self.levels.items() if not top.isHidden() and _nothing_on(top)]
        if not empty:
            return None
        return (f"No part of the {' or the '.join(empty)} is ticked under {TITLE}: tick at least one part, or the "
                "report's branch to build the whole report.")


def _item(parent, ident: str, label: str, tip: str) -> QTreeWidgetItem:
    item = QTreeWidgetItem(parent, [label])
    item.setData(0, ID_ROLE, ident)
    item.setToolTip(0, tip)
    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
    return item


def _parts_under(item: QTreeWidgetItem) -> list[QTreeWidgetItem]:
    """The part items under ``item``."""
    if item.childCount() == 0:
        return [item]
    return [p for k in range(item.childCount()) for p in _parts_under(item.child(k))]


def _unchecked_defaults(item: QTreeWidgetItem) -> list[str]:
    """The ids of the default parts under ``item`` that are unchecked (never a part every report holds)."""
    return [p.data(0, ID_ROLE) for p in _parts_under(item) if _is_default(p) and not _on(p)]


def _all_off(item: QTreeWidgetItem) -> bool:
    """True when every default part under ``item`` is unchecked (and it has some)."""
    defaults = [p for p in _parts_under(item) if _is_default(p)]
    return bool(defaults) and not any(_on(p) for p in defaults)


def _nothing_on(item: QTreeWidgetItem) -> bool:
    """True when no part under ``item`` is checked but those every report holds."""
    return not any(_on(p) for p in _parts_under(item) if not BY_ID[p.data(0, ID_ROLE)].required)


def _is_default(p: QTreeWidgetItem) -> bool:
    part = BY_ID[p.data(0, ID_ROLE)]
    return part.default and not part.required


def _on(p: QTreeWidgetItem) -> bool:
    return p.checkState(0) == Qt.CheckState.Checked


def _skipped(pid: str, skipped: set) -> bool:
    """True when a stored skip covers part ``pid`` (its id, its entry's or its report's)."""
    entry = ".".join(pid.split(".")[:2])
    return pid in skipped or entry in skipped or pid.split(".")[0] in skipped


__all__ = ["ID_ROLE", "KEY", "LOSSY_MARK", "LOSSY_NOTE", "OPTIONAL_MARK", "PresetBox", "ReportOptionsGroup", "TITLE",
           "shown_label"]
