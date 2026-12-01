"""The presets of the report options on the command line (M3.1g).

A preset (:data:`meg_qc.plotting.report_options.PRESETS`, ``--compact``) is a
flag that turns several on/off options on at once: :func:`add_presets` adds
each to a parser's group of report options, and giving it sets each of its
options as that option's own flag does. So a preset given with one of its
options is no error, each option stays a flag of its own, and what is read
back (:func:`meg_qc.plotting.report_flags.report_options_from`) and listed on
a page (:func:`meg_qc.plotting.report_flags.given`) are the options, not the
preset.
"""
from __future__ import annotations

import argparse
import textwrap

from meg_qc.plotting.report_options import PRESETS


class _TurnOn(argparse.Action):
    """A preset's flag: it sets each of its options' fields to True."""

    def __init__(self, option_strings, dest, fields=(), **kwargs):
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)
        self.fields = tuple(fields)

    def __call__(self, parser, namespace, values, option_string=None):
        for name in self.fields:
            setattr(namespace, name, True)


def add_presets(group) -> None:
    """Add every preset's flag to ``group`` (a parser or an argument group)."""
    for preset in PRESETS:
        group.add_argument(preset.flag, action=_TurnOn, fields=preset.fields, help=textwrap.fill(preset.help, width=64))
