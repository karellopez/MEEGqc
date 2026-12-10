"""The parts a report holds, as the report options give them (the options ``parts``, ``skip_parts`` and
``add_parts``: selectors of the one definition of the reports' parts, :mod:`meg_qc.report.parts`).

Every report level reads its selection here (:func:`selection_of`) and resolves it with
:func:`meg_qc.report.parts.selected`.
"""
from __future__ import annotations

from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report.parts import Selection


def selection_of(options: ReportOptions) -> Selection:
    """The selection of parts ``options`` give."""
    return Selection(tuple(options.parts), tuple(options.skip_parts), tuple(options.add_parts))


__all__ = ["selection_of"]
