"""The options of the reports: how a report is built, defined once.

Each option is a field of :class:`ReportOptions`, whose default is the report
as it is built without the option, and one :class:`ReportOption` in
:data:`OPTIONS`: its command-line flag, its help text (what changes in the
report, and that nothing is lost), and what the GUI shows for it (a short
label and a tooltip; data only, the GUI makes its own widgets).

Both commands that build reports, ``run-meegqc-plotting`` and the
calculation's ``run-meegqc --run-all``, add every option to their parser with
:func:`add_report_options` and read them back with
:func:`report_options_from`; the plotting dispatch
(:func:`meg_qc.test.run_plotting_dispatch`) hands them to the report builders
that read them.
"""
from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass, fields
from typing import Tuple


@dataclass(frozen=True)
class ReportOptions:
    """How the reports are built. Every default is the report as it is
    built without the option: ``ReportOptions()`` builds today's reports."""

    #: The subject reports draw each event of a stimulus channel (a run of
    #: consecutive samples holding one ID) as one line from its first sample
    #: to its last, with one hover text, instead of one marker per sample.
    stimulus_events: bool = False
    #: Every report stores once the values that several traces of one
    #: figure hold (a violin, its box and its dots; the frequencies of every
    #: channel's spectrum), and the page puts them back into each trace
    #: before the figure is drawn.
    values_once: bool = False


@dataclass(frozen=True)
class ReportOption:
    """One option of :class:`ReportOptions`: the field it sets, its
    command-line flag and help text, and what the GUI shows for it."""

    #: The field of :class:`ReportOptions`.
    name: str
    #: Its command-line flag (it sets the field to True).
    flag: str
    #: Its command-line help: what changes in the report, and that nothing
    #: is lost.
    help: str
    #: What the GUI calls it.
    label: str
    #: What the GUI says of it on hover.
    tooltip: str


OPTIONS: Tuple[ReportOption, ...] = (
    ReportOption(
        name="stimulus_events",
        flag="--stimulus-as-events",
        help=("Draw each event of a stimulus channel in the subject reports as one line from its first sample "
              "to its last instead of one marker per sample, so the reports are smaller and nothing is lost."),
        label="Stimulus channels as events",
        tooltip=("Each event of a stimulus channel is one line from its first sample to its last, with one hover "
                 "text (ID, onset, duration, samples), instead of one marker per sample. The report is smaller "
                 "and nothing is lost."),
    ),
    ReportOption(
        name="values_once",
        flag="--store-values-once",
        help=("Store once in each page the values that several traces of a figure draw (a violin, its box and "
              "its dots; the frequencies of every channel's spectrum), which the browser puts back before "
              "drawing, so the reports are smaller and nothing is lost."),
        label="Shared values stored once",
        tooltip=("Values that several traces of one figure draw (a violin, its box and its dots; the "
                 "frequencies of every channel's spectrum) are stored once in the page and put back before "
                 "the figure is drawn. The report is smaller and nothing is lost: every figure is drawn the same."),
    ),
)


def add_report_options(parser: argparse.ArgumentParser, description: str = "") -> None:
    """Add every report option to ``parser`` as its flag (in a group of its
    own, ``description`` under its title), each off unless given."""
    group = parser.add_argument_group("report options", description or None)
    for option in OPTIONS:
        group.add_argument(option.flag, dest=option.name, action="store_true",
                           help=textwrap.fill(option.help, width=64))


def report_options_from(args: argparse.Namespace) -> ReportOptions:
    """The report options of parsed arguments (:func:`add_report_options`)."""
    return ReportOptions(**{field.name: bool(getattr(args, field.name, False)) for field in fields(ReportOptions)})
