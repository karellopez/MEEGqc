"""The report options as JSON (M3.1i).

The GUI builds the reports in another Python process
(``meg_qc.miscellaneous.GUI.worker_entry``), which it gives its arguments as
JSON: the report options (:class:`meg_qc.plotting.report_options.ReportOptions`)
go there as :func:`to_json` writes them, each option by its field's name, and
the process reads them back with :func:`from_json`. Both are made from the
definition's fields, so an option added to it goes through as it is.
"""
from __future__ import annotations

from dataclasses import fields
from typing import Mapping

from meg_qc.plotting.report_options import SECTION_KEYS, ReportOptions


def to_json(options: ReportOptions) -> dict:
    """``options`` as JSON: each field by its name, the sections as a list in
    their order (:data:`meg_qc.plotting.report_options.SECTION_KEYS`)."""
    return {field.name: _json_value(getattr(options, field.name)) for field in fields(ReportOptions)}


def _json_value(value):
    return [key for key in SECTION_KEYS if key in value] if isinstance(value, frozenset) else value


def from_json(data: Mapping) -> ReportOptions:
    """The report options ``data`` holds (:func:`to_json`), a field it lacks
    at its default; a ValueError naming what is wrong for a name that is no
    option, an on/off option that is not true or false, or sections that
    name none or a key that is no section."""
    defaults = ReportOptions()
    unknown = sorted(set(data) - {field.name for field in fields(ReportOptions)})
    if unknown:
        raise ValueError(f"unknown report option {', '.join(unknown)}")
    return ReportOptions(**{name: _read(name, value, getattr(defaults, name)) for name, value in data.items()})


def _read(name: str, value, default):
    """An option's value read from JSON, of the kind its default is."""
    if isinstance(default, frozenset):
        keys = frozenset(value) if isinstance(value, list) else frozenset()
        if not keys or not keys <= frozenset(SECTION_KEYS):
            raise ValueError(f"report option {name} names no section or one that is none of "
                             f"{', '.join(SECTION_KEYS)}: {value!r}")
        return keys
    if not isinstance(value, bool):
        raise ValueError(f"report option {name} is true or false, not {value!r}")
    return value
