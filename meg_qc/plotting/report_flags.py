"""The report options on the command line (M3.1e, M3.1f, M3.1g), made from
their definition (:mod:`meg_qc.plotting.report_options`).

Both commands that build reports, ``run-meegqc-plotting`` and the
calculation's ``run-meegqc --run-all`` (and the module helpers
``meg_qc/create_*.py``), add every option to their parser with
:func:`add_report_options`, in an argument group of its own, and read them
back with :func:`report_options_from`. An on/off option is its flag; a
valued one (``--parts SELECTOR[,SELECTOR...]``, ``--skip-parts``,
``--add-parts``) is read by its reader, which refuses a selector that names no
part with an error naming the closest ids (:mod:`meg_qc.report.parts`);
``--list-parts`` prints every part and stops; a preset (``--compact``) turns
its options on (:mod:`meg_qc.plotting.report_presets`).
:func:`given` lists the options that are not their default as the command
line gives them, for the line a page built with them shows
(:func:`meg_qc.plotting.page_sections.note_html`): a new option is listed
from its entry alone.
"""
from __future__ import annotations

import argparse
import textwrap
from dataclasses import fields
from typing import Tuple

from meg_qc.plotting.report_options import OPTIONS, ReportOptions
from meg_qc.plotting.report_presets import add_presets


def selectors_from(text: str) -> Tuple[str, ...]:
    """The part selectors named in ``text`` (separated by commas), each checked
    (:func:`meg_qc.report.parts.check`); an argparse error naming the closest
    ids for one that names no part, or for none given."""
    from meg_qc.report.parts import UnknownSelector, check

    try:
        selectors = check(str(text).split(","))
    except UnknownSelector as exc:
        raise argparse.ArgumentTypeError(str(exc))
    if not selectors:
        raise argparse.ArgumentTypeError("no report part given (--list-parts lists every part)")
    return selectors


#: How a valued option's text is read, by field (every other option is an on/off flag).
_READ = {"parts": selectors_from, "skip_parts": selectors_from, "add_parts": selectors_from}


class _ListParts(argparse.Action):
    """``--list-parts``: print every part of every report and stop."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        from meg_qc.report.parts import list_text

        print(list_text())
        parser.exit(0)


def add_report_options(parser: argparse.ArgumentParser, description: str = "") -> None:
    """Add every report option to ``parser`` as its flag (in a group of its
    own, ``description`` under its title), each at its default unless given,
    and every preset."""
    group = parser.add_argument_group("report options", description or None)
    defaults = ReportOptions()
    for option in OPTIONS:
        wrapped = textwrap.fill(option.help, width=64)
        if option.metavar:
            group.add_argument(option.flag, dest=option.name, type=_READ[option.name], metavar=option.metavar,
                               default=getattr(defaults, option.name), help=wrapped)
        else:
            group.add_argument(option.flag, dest=option.name, action="store_true", help=wrapped)
    group.add_argument("--list-parts", action=_ListParts,
                       help="Print every part of every report (its id, label, whether it is QC or optional, and what "
                            "it shows) and stop.")
    add_presets(group)


def report_options_from(args: argparse.Namespace) -> ReportOptions:
    """The report options of parsed arguments (:func:`add_report_options`)."""
    defaults = ReportOptions()
    return ReportOptions(**{field.name: getattr(args, field.name, getattr(defaults, field.name))
                            for field in fields(ReportOptions)})


def given(options: ReportOptions) -> str:
    """The options a page lists that are not their default, as the command
    line gives them (``--parts psd,std --split-output``); "" for none."""
    defaults = ReportOptions()
    return " ".join(_flag(option, getattr(options, option.name)) for option in OPTIONS
                    if option.on_page and getattr(options, option.name) != getattr(defaults, option.name))


def _flag(option, value) -> str:
    # An option given ``value``, as the command line gives it.
    return f"{option.flag} {shown(value)}" if option.metavar else option.flag


def shown(value) -> str:
    """A valued option's value as the command line writes it: its selectors joined by commas."""
    return ",".join(value)
