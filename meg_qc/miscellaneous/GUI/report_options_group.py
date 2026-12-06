"""The "Report options" group of the plotting tab, made from their definition (M3.1i).

Every switch here comes from :mod:`meg_qc.plotting.report_options`, read when
the group is built, and nothing is named by hand:

* one checkbox per on/off option of ``OPTIONS``, its ``label`` and its
  ``tooltip``; an option that loses something (``lossless`` False) carries
  :data:`LOSSY_MARK` after its label, every one the same way;
* the parts the reports hold (``--parts``): one checkbox per metric family
  of the one definition of the reports' parts (``meg_qc.report.parts.FAMILIES``:
  its label and tooltip), all ticked by default, under the option's own label
  (marked the same way: it leaves parts out); every family ticked builds every
  part, some ticked give ``--parts`` those families; with none ticked the run
  is refused with a sentence (:meth:`refusal`), as the command line refuses an
  empty ``--parts``. The checkbox tree of every part comes with the dataset
  and multi-dataset reports (3.3c3); ``--skip-parts`` and ``--add-parts`` have
  no switch here;
* one checkbox per preset of ``PRESETS``: it ticks and unticks the options it
  turns on (its ``fields``), shows ticked when all of them are, unticked when
  none is and partly ticked otherwise, and a click never makes it "partly"
  (:class:`PresetBox`);
* an option that takes effect only with more than one plotting job
  (``parallel``: building the tabs side by side) keeps its state but is grayed
  while the plotting runs one job, its tooltip saying why
  (:meth:`ReportOptionsGroup.set_plot_jobs`).

The choices are kept in the GUI's preferences (``settings_store``) under keys
of their own, ``report_options/<option>`` and ``report_options/parts/<family>``;
a stored value for an option or family the definition no longer has is never
read. :meth:`ReportOptionsGroup.options` gives the
:class:`~meg_qc.plotting.report_options.ReportOptions` the switches say, which
the window sends to the process that builds the reports
(:mod:`meg_qc.plotting.report_options_json`): the same the command line's
flags give for the same choices.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtWidgets import QCheckBox, QGridLayout, QLabel, QVBoxLayout, QWidget

from meg_qc.plotting import report_options as definition
from meg_qc.plotting import report_options_json
from meg_qc.report.parts import FAMILIES

#: What follows the label of an option that loses something.
LOSSY_MARK = " (lossy)"
#: The group's name (the label of its row in the plotting tab).
TITLE = "Report options"
#: The prefix of the preferences' keys.
KEY = "report_options"
#: The sentence under the switches saying what the mark means.
LOSSY_NOTE = f"Options marked{LOSSY_MARK} leave something out of the reports: hover over one to see what."
#: Why an option that needs several jobs is grayed.
ONE_JOB = ("Takes effect only when the plotting runs more than one job: set Plotting n_jobs above 1, "
           "or tick All cores.")
#: How many families a row of the parts' grid holds.
FAMILIES_PER_ROW = 4


def shown_label(option) -> str:
    """An option's label as the group shows it: marked when it loses something."""
    return option.label + ("" if option.lossless else LOSSY_MARK)


def jobs_of(n_jobs: int) -> int:
    """How many jobs at a time the plotting's ``n_jobs`` runs on this machine
    (a negative one counted from the cores, as joblib does: -1 all of them;
    never more than the cores), as
    :func:`meg_qc.plotting.tab_processes.workers_for` bounds them."""
    cores = os.cpu_count() or 1
    return max(1, min(cores, n_jobs if n_jobs > 0 else cores + 1 + n_jobs))


class PresetBox(QCheckBox):
    """A preset's checkbox: ticked when every option it turns on is, unticked
    when none is, partly ticked otherwise. A click ticks them all (from
    unticked or partly ticked) or unticks them all (from ticked): the user
    never sets "partly"."""

    def nextCheckState(self) -> None:
        checked = self.checkState() == Qt.CheckState.Checked
        self.setCheckState(Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked)


class ReportOptionsGroup(QWidget):
    """The plotting tab's report options (:mod:`meg_qc.miscellaneous.GUI.report_options_group`):
    a column, as the tab's other rows hold their switches: the presets, the
    on/off options, the parts' families under their label, and what the mark means."""

    def __init__(self, store: QSettings, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._store = store
        self._jobs = 1
        defaults = definition.ReportOptions()
        #: The on/off options' checkboxes, by field.
        self.switches: Dict[str, QCheckBox] = {}
        #: The families' checkboxes, by key; and the option they are the value of (``parts``).
        self.families: Dict[str, QCheckBox] = {}
        self.parts_option = None
        #: The presets' checkboxes, by name.
        self.presets: Dict[str, PresetBox] = {}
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
                if option.name == "parts":
                    self.parts_option = option
                continue
            box = QCheckBox(shown_label(option), self)
            box.setToolTip(option.tooltip)
            box.setChecked(self._stored(option.name, bool(getattr(defaults, option.name))))
            box.toggled.connect(lambda checked, name=option.name: self._switched(f"{KEY}/{name}", checked))
            column.addWidget(box)
            self.switches[option.name] = box
        if self.parts_option is not None:
            self._add_families(column)
        note = QLabel(LOSSY_NOTE, self)
        note.setWordWrap(True)
        column.addWidget(note)
        self._show_presets()

    # -- building --------------------------------------------------------
    def _add_families(self, column: QVBoxLayout) -> None:
        label = QLabel(shown_label(self.parts_option) + ":", self)
        label.setToolTip(self.parts_option.tooltip)
        column.addWidget(label)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        for index, (key, family, tooltip) in enumerate(FAMILIES):
            box = QCheckBox(family, self)
            box.setToolTip(tooltip)
            box.setChecked(self._stored(f"parts/{key}", True))
            box.toggled.connect(lambda checked, k=key: self._switched(f"{KEY}/parts/{k}", checked))
            grid.addWidget(box, index // FAMILIES_PER_ROW, index % FAMILIES_PER_ROW)
            self.families[key] = box
        column.addLayout(grid)

    def _stored(self, name: str, default: bool) -> bool:
        """The stored choice of ``name`` (under :data:`KEY`), else ``default``."""
        return bool(self._store.value(f"{KEY}/{name}", default, type=bool))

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

    def set_plot_jobs(self, n_jobs: int) -> None:
        """Gray the options that take effect only with more than one job
        (``parallel``) while the plotting runs ``n_jobs`` (one: grayed, their
        state kept; their tooltip says why)."""
        self._jobs = jobs_of(int(n_jobs))
        for option in definition.OPTIONS:
            box = self.switches.get(option.name)
            if box is None or not option.parallel:
                continue
            box.setEnabled(self._jobs > 1)
            box.setToolTip(option.tooltip if self._jobs > 1 else f"{ONE_JOB}\n\n{option.tooltip}")

    # -- what it says ----------------------------------------------------
    def options(self) -> "definition.ReportOptions":
        """The report options the switches say (a grayed switch as it is set)."""
        values = {name: box.isChecked() for name, box in self.switches.items()}
        if self.parts_option is not None:
            ticked = tuple(key for key, box in self.families.items() if box.isChecked())
            # every family ticked: every part (the report's frame and context parts too)
            values[self.parts_option.name] = () if len(ticked) == len(self.families) else ticked
        return definition.ReportOptions(**values)

    def as_json(self) -> dict:
        """:meth:`options` as JSON, as the window sends them to the process
        that builds the reports (:func:`meg_qc.plotting.report_options_json.to_json`)."""
        return report_options_json.to_json(self.options())

    def refusal(self) -> Optional[str]:
        """The sentence refusing a run whose switches build no report (no
        family ticked), or None."""
        if self.parts_option is None or any(box.isChecked() for box in self.families.values()):
            return None
        labels = ", ".join(label for _key, label, _tooltip in FAMILIES)
        return (f"No part of the reports is ticked under {TITLE}: tick at least one of {labels}, "
                f"or every one to build the whole reports.")
