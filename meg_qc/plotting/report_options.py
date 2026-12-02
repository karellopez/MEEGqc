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

An option that loses something (``lossless`` False: the sections a report
leaves out, the envelope of long traces, heatmaps in 32-bit floats) says so
in its help and tooltip, and a page built with one says what it changed
(``note``, a sentence of the page's; :mod:`meg_qc.plotting.page_sections`).
An option that changes how a report is built and not the report (``on_page``
False: its top tabs built side by side) is not listed by the page; one that
takes effect only when the plotting runs more than one job at a time
(``parallel``) is grayed in the GUI with one job.
A preset (:data:`PRESETS`) is a flag that turns several options on at once:
"compact" turns on every option that makes a report smaller without leaving
a section out; each of them stays a flag of its own.

Both commands that build reports, ``run-meegqc-plotting`` and the
calculation's ``run-meegqc --run-all``, add every option to their parser and
read them back through :mod:`meg_qc.plotting.report_flags` (made from this
definition); the plotting dispatch (:func:`meg_qc.test.run_plotting_dispatch`)
hands them to the report builders that read them. The GUI's switches are made
from it too (``meg_qc.miscellaneous.GUI.report_options_group``) and send the
options to the process that builds the reports as JSON
(:mod:`meg_qc.plotting.report_options_json`).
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

#: The option ``trace_envelope``: a line over time of more than twice this many
#: samples is drawn through the lowest and the highest sample of each of this
#: many equal spans of its samples (about 2 points per pixel of a figure 2,000
#: pixels wide), and its first and last sample. (The options' texts below say
#: 2,000 and 4,000: a test holds them to this number.)
ENVELOPE_BINS = 2000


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
    #: Every line over time of more than 2 x :data:`ENVELOPE_BINS` samples is
    #: drawn through the lowest and the highest sample of each of
    #: :data:`ENVELOPE_BINS` equal spans of its samples, in time order, and
    #: its first and last sample: each point drawn is a real sample at its
    #: real time, but zooming in shows the envelope, not every sample.
    trace_envelope: bool = False
    #: The values of every heatmap (and the values its controls give it) are
    #: stored as 32-bit floats in plotly's binary form: about 7 significant
    #: digits instead of 16.
    heatmap_float32: bool = False
    #: The top tabs of the dataset and multi-dataset QA and QC reports are
    #: built side by side, each in a process of its own (as many at a time as
    #: the plotting's number of jobs allows): the page is the same, built
    #: faster, with more memory while it is built
    #: (:mod:`meg_qc.plotting.tab_processes`).
    tabs_side_by_side: bool = False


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
    #: What a page built with the option says it changed, for an option that
    #: loses something (the sections say it their own way): one sentence,
    #: ``{count}`` the number of things it changed on the page; "" for none.
    note: str = ""
    #: True when a page built with the option lists it (its line of options:
    #: :func:`meg_qc.plotting.page_sections.note_html`); False for an option
    #: that changes how a report is built, not the report.
    on_page: bool = True
    #: True for an option that takes effect only when the plotting runs more
    #: than one job at a time (the GUI grays its switch with one job).
    parallel: bool = False


@dataclass(frozen=True)
class ReportPreset:
    """A flag that turns several on/off options on at once (each stays a
    flag of its own; a page lists the options, not the preset)."""

    #: Its name.
    name: str
    #: Its command-line flag.
    flag: str
    #: Its command-line help.
    help: str
    #: What the GUI calls it.
    label: str
    #: What the GUI says of it on hover.
    tooltip: str
    #: The fields of :class:`ReportOptions` it turns on.
    fields: Tuple[str, ...]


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
    ReportOption(
        name="trace_envelope",
        flag="--trace-envelope",
        help=("Draw each line over time of more than 4,000 samples in the reports (such as the ECG, EOG, muscle "
              "and stimulus channels) through the lowest and the highest sample of each of 2,000 equal spans of "
              "its samples and its first and last sample, so the reports are smaller and every peak and dip "
              "stays, but zooming in shows this envelope, not every sample."),
        label="Long traces as an envelope",
        tooltip=("Each line over time of more than 4,000 samples is drawn through the lowest and the highest "
                 "sample of each of 2,000 equal spans of its samples, and its first and last sample. Every point "
                 "drawn is a real sample at its real time and every peak and dip stays, but zooming in shows the "
                 "envelope, not every sample."),
        lossless=False,
        note=("<strong>Long traces as an envelope:</strong> because this report was built with --trace-envelope, "
              "each of its lines over time of more than 4,000 samples ({count} in this report) is drawn through "
              "the lowest and the highest sample of each of 2,000 equal spans of its samples and its first and "
              "last sample, so a value read from such a line is a sample of its envelope and zooming in does not "
              "show every sample."),
    ),
    ReportOption(
        name="heatmap_float32",
        flag="--float32-heatmaps",
        help=("Store the values of every heatmap in the reports (the channel x epoch maps, the cohort "
              "overviews) as 32-bit floats instead of 64-bit, so the reports are smaller, but a value read "
              "from a heatmap has about 7 significant digits instead of 16."),
        label="Heatmaps in 32-bit floats",
        tooltip=("The values of every heatmap are stored as 32-bit floats instead of 64-bit. The report is "
                 "smaller, but a value read from a heatmap has about 7 significant digits instead of 16."),
        lossless=False,
        note=("<strong>Heatmaps in 32-bit floats:</strong> because this report was built with --float32-heatmaps, "
              "the values of its heatmaps ({count} in this report) are stored as 32-bit floats, so a value read "
              "from a heatmap is a 32-bit float's (about 7 significant digits)."),
    ),
    ReportOption(
        name="tabs_side_by_side",
        flag="--build-tabs-side-by-side",
        help=("Build the top tabs (Combined, MAG, GRAD) of the dataset and multi-dataset QA and QC reports side "
              "by side, each in a process of its own, as many at a time as the plotting's number of jobs allows "
              "(--njobs, or --n_jobs with --run-all; -1: one per tab, never more than the machine's cores), so "
              "these reports are built faster but use more memory while they are built, and nothing is lost."),
        label="Build tabs side by side",
        tooltip=("The top tabs (Combined, MAG, GRAD) of the dataset and multi-dataset QA and QC reports are built "
                 "at the same time, each in a process of its own, as many at a time as the plotting's jobs allow: "
                 "these reports are built faster but use more memory while they are built. The reports are the "
                 "same and nothing is lost."),
        on_page=False,
        parallel=True,
    ),
)

#: The presets: flags that turn several options on at once.
PRESETS: Tuple[ReportPreset, ...] = (
    ReportPreset(
        name="compact",
        flag="--compact",
        help=("Turn on every option that makes the reports smaller without leaving a section out "
              "(--stimulus-as-events, --store-values-once, --trace-envelope and --float32-heatmaps), so the "
              "reports are smaller, but long traces are drawn as their envelope and heatmap values have about "
              "7 significant digits."),
        label="Compact",
        tooltip=("Every option that makes the reports smaller without leaving a section out: stimulus channels "
                 "as events, shared values stored once, long traces as an envelope and heatmaps in 32-bit "
                 "floats. Long traces then show their envelope when zoomed in and heatmap values have about 7 "
                 "significant digits."),
        fields=("stimulus_events", "values_once", "trace_envelope", "heatmap_float32"),
    ),
)
