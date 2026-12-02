"""The GUI's n_jobs spin boxes: every number of jobs joblib takes, never 0.

joblib runs ``n_jobs`` processes for a number of 1 and more, counts a
negative one from the cores (-1 every core, -2 all but one) and refuses 0
("n_jobs == 0 in Parallel has no meaning"), at run time, after the run has
started. The "Calculation n_jobs", "Plotting n_jobs" and per-dataset "Calc
n_jobs" spin boxes offered -1 to the number of cores, 0 included, so one click
down from the default 1 gave a run that stopped at its first parallel step.
A :class:`JobsSpinBox` steps from 1 straight to -1 and back, takes no 0 typed
in, and still holds -1 for its "All cores" checkbox; the settings keys and
the checkboxes are as they were. A 0 stored by an earlier version is read as 1
(:func:`stored_jobs`, :meth:`JobsSpinBox.restore`).
"""
from __future__ import annotations

from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import QSpinBox, QWidget


def stored_jobs(value) -> int:
    """The jobs a spin box shows for a stored value: the value from 1 up, 1
    for anything else (a 0 or a -1 of an earlier version: -1 is restored by
    its "All cores" checkbox, which stores itself)."""
    try:
        jobs = int(value)
    except (TypeError, ValueError):
        return 1
    return jobs if jobs >= 1 else 1


class JobsSpinBox(QSpinBox):
    """A spin box of -1 (every core) and 1 to ``maximum`` jobs, without 0."""

    def __init__(self, maximum: int, parent: QWidget = None):
        super().__init__(parent)
        self.setRange(-1, max(1, int(maximum)))

    def restore(self, value) -> None:
        """Show the stored number of jobs ``value`` as :func:`stored_jobs`
        reads it (a 0 of an earlier version as 1)."""
        self.setValue(stored_jobs(value))

    def stepBy(self, steps: int) -> None:
        """A step (arrow key, wheel, page key, the arrows) over 0 lands on the
        number beyond it: from 1 down to -1, from -1 up to 1."""
        value = self.value() + steps
        if value == 0:
            value = 1 if steps > 0 else -1
        self.setValue(value)

    def validate(self, text: str, pos: int):
        """0 typed in is not a number of jobs: it stays unfinished, and the
        box goes back to its last number when left."""
        state, text, pos = super().validate(text, pos)
        if state == QValidator.State.Acceptable and self.valueFromText(text) == 0:
            return QValidator.State.Intermediate, text, pos
        return state, text, pos
