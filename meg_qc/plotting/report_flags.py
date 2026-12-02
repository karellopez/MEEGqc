"""The report options on the command line (M3.1e, M3.1f, M3.1g), made from
their definition (:mod:`meg_qc.plotting.report_options`).

Both commands that build reports, ``run-meegqc-plotting`` and the
calculation's ``run-meegqc --run-all`` (and the module helpers
``meg_qc/create_*.py``), add every option to their parser with
:func:`add_report_options`, in an argument group of its own, and read them
back with :func:`report_options_from`. An on/off option is its flag; a
valued one (``--sections KEY[,KEY...]``) is read by its reader, which refuses
a value that names no section with an error that lists them all; a preset
(``--compact``) turns its options on (:mod:`meg_qc.plotting.report_presets`).
:func:`given` lists the options that are not their default as the command
line gives them, for the line a page built with them shows
(:func:`meg_qc.plotting.page_sections.note_html`): a new option is listed
from its entry alone.
"""
from __future__ import annotations

import argparse
import textwrap
from dataclasses import fields
from typing import FrozenSet

from meg_qc.plotting.report_options import OPTIONS, SECTION_KEYS, ReportOptions
from meg_qc.plotting.report_presets import add_presets


def sections_from(text: str) -> FrozenSet[str]:
    """The sections named in ``text`` (keys separated by commas, any case);
    an argparse error naming every section for a key that is none, or for
    no key at all."""
    keys = frozenset(key.strip().lower() for key in str(text).split(",") if key.strip())
    unknown = sorted(keys - frozenset(SECTION_KEYS))
    if unknown or not keys:
        what = f"unknown report section {', '.join(unknown)}" if unknown else "no report section given"
        raise argparse.ArgumentTypeError(f"{what}; the sections are {', '.join(SECTION_KEYS)}")
    return keys


#: How a valued option's text is read, by field (every other option is an on/off flag).
_READ = {"sections": sections_from}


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
    add_presets(group)


def report_options_from(args: argparse.Namespace) -> ReportOptions:
    """The report options of parsed arguments (:func:`add_report_options`)."""
    defaults = ReportOptions()
    return ReportOptions(**{field.name: getattr(args, field.name, getattr(defaults, field.name))
                            for field in fields(ReportOptions)})


def given(options: ReportOptions) -> str:
    """The options a page lists that are not their default, as the command
    line gives them (``--sections psd,std --split-output``); "" for none."""
    defaults = ReportOptions()
    return " ".join(_flag(option, getattr(options, option.name)) for option in OPTIONS
                    if option.on_page and getattr(options, option.name) != getattr(defaults, option.name))


def _flag(option, value) -> str:
    # An option given ``value``, as the command line gives it.
    return f"{option.flag} {shown(value)}" if option.metavar else option.flag


def shown(value) -> str:
    """A valued option's value as the command line writes it: sections in
    their order, joined by commas."""
    return ",".join(key for key in SECTION_KEYS if key in value)
