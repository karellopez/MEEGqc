"""The options of the reports: how a report is built, defined once.

Each option is a field of :class:`ReportOptions`, whose default is the report
as it is built without the option, and one :class:`ReportOption` in
:data:`OPTIONS`: its command-line flag, its help text (what changes in the
report and, for an option that loses nothing, that nothing is lost), and
what the GUI shows for it (a short label and a tooltip; data only, the GUI
makes its own widgets).

The sections a report can leave out (the option ``sections``) are the metric
families the reports draw, defined once in :data:`SECTIONS`: each a key, the
GUI's label and its tooltip. Each report kind maps its own tabs and sections
to these keys in one place (``SECTION_OF`` in each page module), and its
page's frame (its header, overview, summary tables and settings) is always
built.

Both commands that build reports, ``run-meegqc-plotting`` and the
calculation's ``run-meegqc --run-all``, add every option to their parser and
read them back through :mod:`meg_qc.plotting.report_flags` (made from this
definition); the plotting dispatch (:func:`meg_qc.test.run_plotting_dispatch`)
hands them to the report builders that read them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Tuple

#: The metric families the reports draw, in the reports' order: (key, the
#: GUI's label, the GUI's tooltip). The key is what ``--sections`` takes.
SECTIONS: Tuple[Tuple[str, str, str], ...] = (
    ("std", "STD", "The standard deviation of each channel, over the recording and per epoch."),
    ("ptp", "PtP", "The peak-to-peak amplitude of each channel, over the recording and per epoch."),
    ("psd", "PSD", "The spectra: amplitude spectral density, mains and its harmonics, frequency bands."),
    ("ecg", "ECG", "Cardiac artifacts: the ECG reference, the heartbeats and the channels correlated with them."),
    ("eog", "EOG", "Ocular artifacts: the EOG reference, the blinks and the channels correlated with them."),
    ("muscle", "Muscle", "Muscle artifacts: the high-frequency z-score and its events."),
    ("head", "Head", "Head motion from continuous head localization (MEG)."),
    ("stimulus", "Stimulus", "The stimulus channels and the events they hold."),
)
#: Their keys, in that order.
SECTION_KEYS: Tuple[str, ...] = tuple(key for key, _label, _tooltip in SECTIONS)


@dataclass(frozen=True)
class ReportOptions:
    """How the reports are built. Every default is the report as it is
    built without the option: ``ReportOptions()`` builds today's reports."""

    #: The subject reports draw each event of a stimulus channel (a run of
    #: consecutive samples holding one ID) as one line from its first sample
    #: to its last, with one hover text, instead of one marker per sample;
    #: a channel drawn as a line, as a step line through its changes.
    stimulus_events: bool = False
    #: Every report stores once the values that several traces of one
    #: figure hold (a violin, its box and its dots; the frequencies of every
    #: channel's spectrum), and the page puts them back into each trace
    #: before the figure is drawn.
    values_once: bool = False
    #: The sections (:data:`SECTION_KEYS`) the reports build, a frozenset;
    #: the others are left out, and each page says so.
    sections: FrozenSet[str] = frozenset(SECTION_KEYS)
    #: Every report is a folder named like its file: ``index.html`` and one
    #: HTML file per other top tab, plotly.js once beside them.
    split_output: bool = False


@dataclass(frozen=True)
class ReportOption:
    """One option of :class:`ReportOptions`: the field it sets, its
    command-line flag and help text, and what the GUI shows for it."""

    #: The field of :class:`ReportOptions`.
    name: str
    #: Its command-line flag (it sets the field to True, or to its value).
    flag: str
    #: Its command-line help: what changes in the report and, for an option
    #: that loses nothing, that nothing is lost.
    help: str
    #: What the GUI calls it.
    label: str
    #: What the GUI says of it on hover.
    tooltip: str
    #: True when the report holds everything it holds without the option.
    lossless: bool = True
    #: The form of its value on the command line; "" for an on/off flag.
    metavar: str = ""


OPTIONS: Tuple[ReportOption, ...] = (
    ReportOption(
        name="stimulus_events",
        flag="--stimulus-as-events",
        help=("Draw each event of a stimulus channel in the subject reports as one line from its first sample "
              "to its last instead of one marker per sample, and a channel drawn as a line as a step line "
              "through the samples where its value changes, so the reports are smaller and nothing is lost."),
        label="Stimulus channels as events",
        tooltip=("Each event of a stimulus channel is one line from its first sample to its last, with one hover "
                 "text (ID, onset, duration, samples), instead of one marker per sample; a channel drawn as a "
                 "line is a step line through the samples where its value changes. The report is smaller and "
                 "nothing is lost."),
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
    ReportOption(
        name="sections",
        flag="--sections",
        help=("Build only these sections of each report, their keys separated by commas (std, ptp, psd, ecg, "
              "eog, muscle, head, stimulus; all of them by default), so the reports are smaller and built "
              "faster, and each page names the sections it leaves out."),
        label="Sections",
        tooltip=("The metric families each report builds. A report leaves the others out and says so near its "
                 "top; its header, overview, summary tables and settings are always there."),
        lossless=False,
        metavar="KEY[,KEY...]",
    ),
    ReportOption(
        name="split_output",
        flag="--split-output",
        help=("Write each report as a folder named like its file, holding index.html (the header, the first "
              "tab, the settings and links to the other files), one HTML file per other tab and plotly.js "
              "once, so each page opens faster and nothing is lost."),
        label="Split into one file per tab",
        tooltip=("Each report is a folder: index.html with the first tab and the settings, one page per other "
                 "tab, and plotly.js once for all of them. Each page opens faster and nothing is lost; keep "
                 "the folder whole."),
    ),
)
