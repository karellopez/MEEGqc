"""The parts of every report, defined once (M3.3).

A **part** is a piece of a report that can be built or left out: one figure, a
few figures of one meaning, or a block of numbers or text. Every part of the
three report levels (``subject``, ``dataset``, ``multi``) is one :class:`Part`
in :data:`PARTS`, in menu order. Its id is ``level.entry.part``: the level, the
menu entry it sits under, the part. The menu, the selection of parts (the
command line's ``--parts``, ``--skip-parts``, ``--add-parts`` and
``--list-parts``, the Python API and the GUI) and the help lines are all made
from this module, so a part is named, described and selected one way
everywhere. Data only: no plotly, no Qt, no page.

The subject level is built (:mod:`meg_qc.report.subject`); the dataset and
multi-dataset ids are declared here so a selector means the same at every
level, and their reports are built from them in later steps.

**Selectors.** A selector is a part's id or the start of one, matched on whole
segments: ``subject.std.map`` is one part, ``subject.std`` the STD page of the
subject report, ``subject`` the whole subject report. A selector that does not
start with a level is looked up at every level, as an entry or as a part:
``std`` is the STD entry everywhere, ``flags`` every part named ``flags``,
``std.map`` the STD map at every level, ``per_dataset`` every optional
per-dataset part. :func:`selected` resolves a level's parts from the three
lists of selectors (:class:`Selection`): the given ones (every default part
when none is given), then without the skipped ones, then with the added ones
(the only way to an optional part). A part marked ``required`` (the report's
information) is always built.
"""
from __future__ import annotations

import difflib
import textwrap
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

#: The report levels, in the order they are built and listed.
LEVELS: Tuple[str, ...] = ("subject", "dataset", "multi")
#: What each level is called in sentences.
LEVEL_LABELS: Dict[str, str] = {"subject": "subject report", "dataset": "dataset report",
                                "multi": "multi-dataset report"}


@dataclass(frozen=True)
class Part:
    """One part of a report (see the module's text)."""

    #: ``level.entry.part``.
    id: str
    #: What the menu, the GUI and the help call it.
    label: str
    #: One sentence: what it shows (the GUI's tooltip, ``--list-parts``, the docs).
    description: str
    #: ``measure`` (a QA value), ``flag`` (what the thresholds say: QC),
    #: ``gqi`` (the Global Quality Index: QC) or ``context`` (facts, settings, text).
    role: str = "measure"
    #: The metric family it belongs to ("std" ... "gqi"), None for context.
    family: Optional[str] = None
    #: True when its content depends on the GQI attempt shown.
    attempt: bool = False
    #: False for a part built only when asked for (``--add-parts``).
    default: bool = True
    #: True for a part every report holds whatever the selection.
    required: bool = False
    #: The views it draws (figure and block ids of the page).
    views: Tuple[str, ...] = ()
    #: The ids of the explanations its figures use (meg_qc.plotting.explanations).
    explanations: Tuple[str, ...] = ()
    #: What it reads: the kinds of the calculation's outputs (meg_qc.outputs.KINDS).
    reads: Tuple[str, ...] = ()

    @property
    def level(self) -> str:
        return self.id.split(".")[0]

    @property
    def entry(self) -> str:
        """``level.entry``: the menu entry it sits under."""
        return ".".join(self.id.split(".")[:2])

    @property
    def name(self) -> str:
        """Its last segment."""
        return self.id.split(".")[-1]

    @property
    def qc(self) -> bool:
        """True for what the QC switch hides (the flags and the GQI)."""
        return self.role in ("flag", "gqi")


@dataclass(frozen=True)
class Entry:
    """One line of a report's side menu: its id (``level.entry``), its label,
    the sentence its page opens with and the menu group it sits in (None at
    the top)."""

    id: str
    label: str
    description: str
    group: Optional[str] = None
    family: Optional[str] = None

    @property
    def level(self) -> str:
        return self.id.split(".")[0]

    @property
    def name(self) -> str:
        return self.id.split(".")[1]


#: The metric families, in the reports' order: (key, label, tooltip). The keys
#: are selectors at every level (``--parts std,psd``), the labels the GUI's.
FAMILIES: Tuple[Tuple[str, str, str], ...] = (
    ("std", "STD", "The standard deviation of each channel, over the recording and per epoch."),
    ("ptp", "PtP", "The peak-to-peak amplitude of each channel, over the recording and per epoch."),
    ("psd", "PSD", "The spectra: the amplitude spectral density, the noise frequencies, the frequency bands and "
                   "the aperiodic slope."),
    ("ecg", "ECG", "Heartbeats: the ECG reference, the mean heartbeat and the channels correlated with it."),
    ("eog", "EOG", "Blinks and eye movements: the EOG reference, the mean blink and the channels correlated "
                   "with it."),
    ("muscle", "Muscle", "Muscle activity: the high-frequency z score and its events."),
    ("head", "Head motion", "Head motion from continuous head localization (MEG)."),
    ("events", "Events", "The stimulus channels and the events they hold."),
)
#: Their keys, in that order.
FAMILY_KEYS: Tuple[str, ...] = tuple(key for key, _label, _tip in FAMILIES)

#: The page labels of the families, as the menu says them.
FAMILY_TITLES: Dict[str, str] = {
    "std": "STD (standard deviation)",
    "ptp": "PtP (peak-to-peak amplitude)",
    "psd": "PSD (power spectral density)",
    "ecg": "ECG (heartbeats)",
    "eog": "EOG (blinks and eye movements)",
    "muscle": "Muscle",
    "head": "Head motion",
    "events": "Events",
    "gqi": "Quality index (GQI)",
}


def _p(pid: str, label: str, description: str, *, role: str = "measure", family=None, attempt: bool = False,
       default: bool = True, required: bool = False, views=(), explanations=(), reads=()) -> Part:
    if family is None:
        entry = pid.split(".")[1]
        family = entry if entry in FAMILY_TITLES else None
    return Part(pid, label, description, role, family, attempt, default, required, tuple(views),
                tuple(explanations), tuple(reads))


_AMP = {"std": ("STD", "standard deviation", "std_per_channel", ("std_noisy_epochs", "std_flat_epochs")),
        "ptp": ("PtP", "peak-to-peak amplitude", "ptp_per_channel", ("ptp_noisy_epochs", "ptp_flat_epochs"))}


def _amplitude_parts(level_entry: str) -> List[Part]:
    key = level_entry.split(".")[1]
    short, words, table, flags = _AMP[key]
    return [
        _p(f"{level_entry}.map", f"{short} on the head",
           f"The {words} of each channel over the recording on the head: an interpolated map, boxes by brain area "
           f"and the sensors in 3-D, with the noisy and flat channels marked when QC is on.",
           views=(f"{key}-map",), explanations=(f"{key}_map",),
           reads=(table, "channel_table", "digitization", "simple_metrics")),
        _p(f"{level_entry}.distribution", f"{short} of each channel",
           f"The {words} of every channel over the recording, by brain area, with the thresholds and the flagged "
           "channels when QC is on.",
           views=(f"{key}-dist",), explanations=(f"{key}_distribution",), reads=(table, "simple_metrics")),
        _p(f"{level_entry}.channel_epoch_map", f"{short} channel x epoch map",
           f"The {words} of every channel in every epoch, with profiles along the top and the right and the "
           "flagged cells and epochs outlined when QC is on.",
           views=(f"{key}-cem",), explanations=(f"{key}_channel_epoch_map",), reads=(table,) + flags),
        _p(f"{level_entry}.numbers", "The numbers",
           f"The {words}'s summary values, the thresholds and the channels and epochs they flag.",
           role="flag", views=(f"{key}-numbers",), reads=("simple_metrics",)),
    ]


_ART = {"ecg": ("heartbeat", "ECG"), "eog": ("blink", "EOG")}


def _artifact_parts(level_entry: str) -> List[Part]:
    key = level_entry.split(".")[1]
    word, short = _ART[key]
    return [
        _p(f"{level_entry}.reference", f"The {short} reference",
           f"Which channel or component the {word}s were found on, its checks and the reference over the "
           f"recording with every {word} found.",
           views=(f"{key}-info", f"{key}-ref"), explanations=(f"{key}_reference_trace",),
           reads=(f"{key}_reference", "report_texts")),
        _p(f"{level_entry}.mean_wave", f"Mean {word}",
           f"The reference's mean {word}, the average of the stretches around every {word} found.",
           views=(f"{key}-mean",), explanations=(f"{key}_mean_wave",), reads=(f"{key}_reference",)),
        _p(f"{level_entry}.correlated", "Correlated channels",
           f"Each channel's mean {word} beside the reference's, for the channels most, moderately and least "
           f"correlated with it (three switches on one figure).",
           views=(f"{key}-aff",), explanations=(f"{key}_affected_channels",), reads=(f"{key}_per_channel",)),
        _p(f"{level_entry}.map", "Correlation on the head",
           f"How closely each channel follows the {word}s (|r|) on the head, the channels above the threshold "
           "marked when QC is on.",
           views=(f"{key}-map",), explanations=(f"{key}_map",),
           reads=(f"{key}_per_channel", "channel_table")),
        _p(f"{level_entry}.components", "MEGnet components",
           f"When MEGnet gave the {word} reference: the class probabilities of each ICA component.",
           views=(f"{key}-ica",), explanations=("reference_components",), reads=("reference_components",)),
        _p(f"{level_entry}.numbers", "The numbers",
           f"How many {word}s were found, the channels above the correlation threshold and their share.",
           role="flag", views=(f"{key}-numbers",), reads=("simple_metrics",)),
    ]


def _subject_parts() -> List[Part]:
    s = "subject"
    parts = [
        # About this report (first in the menu)
        _p(f"{s}.about.recording", "Recording",
           "The recording: its system, channels, sampling, filters and the facts of its header.",
           role="context", views=("about-facts",), reads=("recording_info", "recording_summary", "channel_table")),
        _p(f"{s}.about.digitization", "Digitization",
           "Where the sensors, the head-shape points, the landmarks and the head coils are, in 3-D, with the "
           "helmet and no head surface.",
           role="context", views=("about-digit",), explanations=("digitization_3d",), reads=("digitization",)),
        _p(f"{s}.about.settings", "Settings",
           "The settings the calculation used, by section, each with its default and description, and every GQI "
           "attempt's settings.",
           role="context", views=("about-settings",), reads=("used_settings", "gqi_settings")),
        _p(f"{s}.about.sources", "Sources",
           "The files of the calculation this report read.",
           role="context", views=("about-sources",)),
        _p(f"{s}.about.information", "Report information",
           "When and how this report was built: the MEEGqc versions of the calculation and of the report, the "
           "commands and the report options.",
           role="context", required=True, views=("about-info", "about-options"), reads=("run_log",)),
        # Overview
        _p(f"{s}.overview.summary", "In short",
           "Is the recording fine: a plain summary of its measures and what the thresholds flag.",
           role="context", views=("ov-short",), reads=("recording_summary", "simple_metrics")),
        _p(f"{s}.overview.gqi", "Quality index",
           "The Global Quality Index of every attempt, colored by its value.",
           role="gqi", family="gqi", attempt=True, views=("ov-gqi",), reads=("gqi_recording",)),
        _p(f"{s}.overview.numbers", "Key numbers",
           "The key numbers of each channel type, each leading to its page.",
           role="context", views=("ov-kpi",), reads=("recording_summary", "simple_metrics")),
        _p(f"{s}.overview.recordings", "Recordings",
           "Each recording of the subject: its task, run, duration, channels and the measures computed.",
           role="context", views=("ov-recs",), reads=("recording_summary",)),
        _p(f"{s}.overview.notes", "What the calculation noted",
           "The calculation's notes and warnings, gathered from every measure.",
           role="context", views=("ov-notes",), reads=("report_texts",)),
        # What to look at
        _p(f"{s}.findings.flags", "Flags, largest share first",
           "Every flag the thresholds gave this recording, largest share first, each leading to its measure.",
           role="flag", views=("fd-ranked",), reads=("simple_metrics",)),
        _p(f"{s}.findings.outliers", "Channels that stand out",
           "The channels whose values stand furthest from their type's median, by measure, each leading to its "
           "page.",
           views=("fd-outliers",), reads=("channel_summary",)),
    ]
    parts += _amplitude_parts(f"{s}.std")
    parts += _amplitude_parts(f"{s}.ptp")
    parts += [
        _p(f"{s}.psd.spectra", "Spectra",
           "The amplitude spectrum of every channel by brain area, with the noise frequencies marked when QC is "
           "on.",
           views=("psd-spectra",), explanations=("psd_spectra",), reads=("psd_per_channel", "psd_noise")),
        _p(f"{s}.psd.shares", "Where the amplitude is",
           "The share of the average spectrum in the noise peaks and in each frequency band, as pies or bars.",
           views=("psd-shares",), explanations=("psd_shares",),
           reads=("psd_noise", "psd_waves")),
        _p(f"{s}.psd.mains_map", "Mains on the head",
           "Each channel's share of its spectrum at the mains frequency, on the head.",
           views=("psd-mains",), explanations=("psd_mains_map",),
           reads=("psd_per_channel", "channel_table")),
        _p(f"{s}.psd.aperiodic_fit", "Aperiodic slope",
           "The power spectrum in log-log axes with each channel type's average and its straight-line fit, the "
           "fit range shaded, each channel a click away.",
           views=("psd-apfit", "psd-apglobal"), explanations=("aperiodic_fit",),
           reads=("psd_per_channel", "psd_aperiodic", "simple_metrics")),
        _p(f"{s}.psd.aperiodic_map", "Aperiodic exponent on the head",
           "The aperiodic exponent of each channel on the head, the poor fits marked.",
           views=("psd-apmap",), explanations=("aperiodic_map",),
           reads=("psd_aperiodic", "channel_table")),
        _p(f"{s}.psd.aperiodic_distribution", "Aperiodic exponent of each channel",
           "Every channel's aperiodic exponent by brain area, R squared in the hover, the poor fits marked.",
           views=("psd-apdist",), explanations=("aperiodic_distribution",), reads=("psd_aperiodic",)),
        _p(f"{s}.psd.numbers", "The numbers",
           "The noise frequencies and their shares, and the aperiodic values of each channel type.",
           role="flag", views=("psd-numbers",), reads=("psd_noise", "simple_metrics")),
    ]
    parts += _artifact_parts(f"{s}.ecg")
    parts += _artifact_parts(f"{s}.eog")
    parts += [
        _p(f"{s}.muscle.zscore", "Muscle z score",
           "Muscle activity over the recording as a z score, with the threshold and the events above it when QC "
           "is on.",
           views=("muscle-z",), explanations=("muscle_zscore",), reads=("muscle",)),
        _p(f"{s}.muscle.numbers", "The numbers",
           "The muscle events and their rate.", role="flag", views=("muscle-num",), reads=("simple_metrics",)),
        _p(f"{s}.head.displacement", "Displacement",
           "How far the head moved from its first position, and from one second to the next, with the threshold "
           "when QC is on.",
           views=("head-disp",), explanations=("head_displacement",), reads=("head_motion",)),
        _p(f"{s}.head.translation_rotation", "Translation and rotation",
           "The head's position and rotation along each axis over the recording.",
           views=("head-tr",), explanations=("head_translation_rotation",), reads=("head_motion",)),
        _p(f"{s}.head.fit_quality", "Localization quality",
           "How well the head coils were localized over the recording.",
           views=("head-fit",), explanations=("head_fit_quality",), reads=("head_positions",)),
        _p(f"{s}.head.numbers", "The numbers",
           "The largest displacement and rotation and the time above the threshold.",
           role="flag", views=("head-num",), reads=("head_motion",)),
        _p(f"{s}.events.epochs", "Epoching",
           "How the recording was cut into epochs: the events found and the epochs used.",
           views=("ev-epochs",), explanations=("events_epoch_summary",), reads=("event_summary",)),
        _p(f"{s}.events.bids_events", "BIDS events",
           "The events of the dataset's events.tsv, by type.",
           views=("ev-bids",), explanations=("events_bids_summary",), reads=("event_summary",)),
        _p(f"{s}.events.per_channel", "Events per stimulus channel",
           "The events each stimulus channel holds, by ID.",
           views=("ev-chan",), explanations=("events_per_stim_channel",), reads=("event_summary",)),
        _p(f"{s}.events.timeline", "Timeline",
           "When every event happened, from the events.tsv and from the stimulus channels.",
           views=("ev-timeline",), explanations=("events_timeline",), reads=("event_summary",)),
        _p(f"{s}.events.per_id", "Events per ID",
           "How many events of each ID were found and how many were used for epochs.",
           views=("ev-bar",), explanations=("events_per_id",), reads=("event_summary",)),
        _p(f"{s}.events.stimulus_channels", "Stimulus channels",
           "Each stimulus channel with events over the recording (one figure, a channel switch); the channels "
           "without events listed.",
           views=("ev-stim", "ev-stim-list"), explanations=("stimulus_channel",), reads=("stimulus",)),
        _p(f"{s}.gqi.values", "The GQI and its parts",
           "The GQI of every attempt and the points each part of it took away.",
           role="gqi", attempt=True, views=("gqi-bar",), explanations=("gqi_attempts",), reads=("gqi_recording",)),
        _p(f"{s}.gqi.scored", "What the GQI scored",
           "The measures each attempt scored and the attempt's settings.",
           role="gqi", attempt=True, views=("gqi-table",), reads=("gqi_recording", "gqi_settings")),
    ]
    return parts


def _family_level_parts(level: str) -> List[Part]:
    """The dataset and multi-dataset parts (declared; built in later steps)."""
    out: List[Part] = []
    for key, label, tip in FAMILIES:
        if key == "events" and level in ("multi", "dataset"):
            continue
        entry = f"{level}.{key}"
        for name in (_dataset_names(key) if level == "dataset" else _multi_names(key)):
            role = "flag" if name == "flags" else "measure"
            out.append(_p(f"{entry}.{name}", _NAME_LABELS[name], f"{label}: {_NAME_WORDS[name]}",
                          role=role, family=key, default=name != "per_dataset"))
    return out


def _dataset_names(key: str) -> List[str]:
    """The parts of a metric family's dataset entry."""
    if key == "muscle":
        return ["envelope", "distribution", "flags"]
    if key == "head":
        return ["distribution", "flags"]
    names = ["map", "distribution", "flags", "fingerprint"]
    if key in ("std", "ptp"):
        names.insert(2, "channel_epoch_map")
    if key == "psd":
        names += ["profile", "aperiodic_map", "aperiodic_distribution"]
    if key in ("ecg", "eog"):
        names += ["provenance"]
    return names


def _multi_names(key: str) -> List[str]:
    """The parts of a metric family's multi-dataset entry."""
    names = ["distribution", "flags", "fingerprint", "per_dataset"]
    if key == "psd":
        names.insert(3, "aperiodic_distribution")
    if key in ("ecg", "eog"):
        names.insert(3, "provenance")
    return names


_NAME_LABELS = {"map": "Map", "distribution": "Distribution", "flags": "Flagged shares", "fingerprint": "Fingerprint",
                "channel_epoch_map": "Channel x epoch map", "profile": "Spectrum profile",
                "aperiodic_map": "Aperiodic exponent map", "aperiodic_distribution": "Aperiodic exponent",
                "envelope": "Envelope", "provenance": "Where the references came from",
                "per_dataset": "Each dataset's figures"}
_NAME_WORDS = {"map": "the values on the head, by task.", "distribution": "one distribution figure with its forms.",
               "flags": "the shares the thresholds flag, one dot per recording.",
               "fingerprint": "each recording's central value against its upper tail.",
               "channel_epoch_map": "every channel in every epoch, by task.",
               "profile": "the spectrum profile of the recordings.",
               "aperiodic_map": "the aperiodic exponent on the head.",
               "aperiodic_distribution": "the aperiodic exponent of the recordings.",
               "envelope": "the muscle envelope per second.",
               "provenance": "how many recordings used a recorded, reconstructed or plugin reference.",
               "per_dataset": "each dataset report's figures drawn in this report."}


def _overview_and_about(level: str) -> List[Part]:
    if level == "dataset":
        return [
            _p("dataset.about.settings", "Settings", "The calculation's settings and each attempt's.", role="context"),
            _p("dataset.about.columns", "Columns", "The columns of the GQI tables.", role="context"),
            _p("dataset.about.sources", "Sources", "The files this report read.", role="context"),
            _p("dataset.about.information", "Report information", "When and how this report was built.",
               role="context", required=True),
            _p("dataset.overview.facts", "Facts", "Subjects, recordings, tasks and the GQI attempt shown.",
               role="context"),
            _p("dataset.overview.summary_strip", "Summary strip", "Each measure, one dot per recording."),
            _p("dataset.overview.gqi", "Quality index", "The GQI of every recording.", role="gqi", family="gqi",
               attempt=True),
            _p("dataset.findings.ranking", "Ranking", "The subjects ranked by the GQI or by any measure.",
               role="context"),
            _p("dataset.findings.recording_map", "Recordings by measure", "Every recording by every measure."),
            _p("dataset.findings.epoch_profiles", "Epoch profiles", "The epoch profiles of the subjects that stand "
               "out."),
            _p("dataset.findings.across_tasks", "Across tasks", "Each measure across tasks."),
        ]
    return [
        _p("multi.about.datasets", "Datasets", "Every dataset with a link to its report.", role="context"),
        _p("multi.about.settings", "Settings", "Each dataset's settings and GQI attempt.", role="context"),
        _p("multi.about.columns", "Columns", "The columns of the GQI tables.", role="context"),
        _p("multi.about.information", "Report information", "When and how this report was built.", role="context",
           required=True),
        _p("multi.overview.dataset_means", "Dataset means", "One dot per dataset per measure, at the mean of its "
           "recordings."),
        _p("multi.overview.datasets", "Datasets", "The table of the datasets.", role="context"),
        _p("multi.overview.per_dataset", "Each dataset's summary strip", "Each dataset report's summary strip.",
           default=False),
        _p("multi.findings.pooled_sample", "Pooled recordings", "Every recording of every dataset, colored by "
           "dataset."),
    ]


def _gqi_part(level: str) -> Part:
    return _p(f"{level}.gqi.values", "The GQI and its parts", "The GQI by task, its penalties and scored measures.",
              role="gqi", attempt=True)


#: Every part of every report, in menu order within each level.
PARTS: Tuple[Part, ...] = tuple(
    _subject_parts()
    + [p for p in _overview_and_about("dataset") if p.entry in ("dataset.about",)]
    + [p for p in _overview_and_about("dataset") if p.entry not in ("dataset.about",)]
    + _family_level_parts("dataset") + [_gqi_part("dataset")]
    + [p for p in _overview_and_about("multi") if p.entry == "multi.about"]
    + [p for p in _overview_and_about("multi") if p.entry != "multi.about"]
    + _family_level_parts("multi") + [_gqi_part("multi")]
)
#: Every part by its id.
BY_ID: Dict[str, Part] = {p.id: p for p in PARTS}

#: The menu entries' labels and opening sentences.
_ENTRY_TEXT: Dict[str, Tuple[str, str, Optional[str]]] = {
    "about": ("About this report", "What was recorded and digitized, with which settings it was computed, which "
              "files this report read and how it was built.", None),
    "overview": ("Overview", "Is it fine, in one screen: a plain summary, the quality index, the key numbers and "
                 "what the calculation noted.", None),
    "findings": ("What to look at", "What stands out, ranked, each line leading to its page.", None),
    "std": (FAMILY_TITLES["std"], "How much each channel varies over the recording and in each epoch, with what the "
            "thresholds flag drawn on the values when QC is on.", "Measures"),
    "ptp": (FAMILY_TITLES["ptp"], "The amplitude of each channel from its lowest to its highest peaks, over the "
            "recording and in each epoch, with what the thresholds flag when QC is on.", "Measures"),
    "psd": (FAMILY_TITLES["psd"], "The spectrum of every channel, the noise frequencies the calculation found, "
            "where the amplitude is, the mains on the head and the aperiodic (1/f) slope.", "Measures"),
    "ecg": (FAMILY_TITLES["ecg"], "The heartbeats MEEGqc found and how closely each channel follows them.",
            "Measures"),
    "eog": (FAMILY_TITLES["eog"], "The blinks and eye movements MEEGqc found and how closely each channel follows "
            "them.", "Measures"),
    "muscle": (FAMILY_TITLES["muscle"], "Muscle activity over the recording as a z score, with the threshold and the "
               "events above it when QC is on.", "Measures"),
    "head": (FAMILY_TITLES["head"], "How far the head moved in the helmet, with the framewise displacement "
             "threshold when QC is on.", "Measures"),
    "events": (FAMILY_TITLES["events"], "The stimulus events: what the calculation epoched by, the events per code, "
               "when they happened and the stimulus channels.", "Measures"),
    "gqi": (FAMILY_TITLES["gqi"], "The Global Quality Index (GQI) of every attempt found, the points each part of it "
            "took away and the measures it scored.", None),
}


def entries(level: str) -> List[Entry]:
    """The menu entries of ``level`` in menu order: About this report first,
    then Overview, What to look at, the Measures and the Quality index."""
    seen: List[str] = []
    for part in PARTS:
        if part.level == level and part.entry not in seen:
            seen.append(part.entry)
    order = ["about", "overview", "findings"] + list(FAMILY_KEYS) + ["gqi"]
    names = sorted((e.split(".")[1] for e in seen), key=order.index)
    out = []
    for name in names:
        label, text, group = _ENTRY_TEXT[name]
        out.append(Entry(f"{level}.{name}", label, text, group, name if name in FAMILY_TITLES else None))
    return out


def parts_of(entry_id: str) -> List[Part]:
    """The parts of a menu entry, in their order."""
    return [p for p in PARTS if p.entry == entry_id]


# ----------------------------------------------------------------------------------------- selection

class UnknownSelector(ValueError):
    """A selector that matches no part, with the closest ids."""


@dataclass(frozen=True)
class Selection:
    """What a report holds, as the three lists of selectors give it: the parts
    (none: every default part), the skipped ones and the added ones."""

    parts: Tuple[str, ...] = ()
    skip: Tuple[str, ...] = ()
    add: Tuple[str, ...] = ()

    @property
    def default(self) -> bool:
        return not (self.parts or self.skip or self.add)


def _segments(text: str) -> List[str]:
    return [s for s in str(text).strip().lower().split(".") if s]


def matches(selector: str, part: Part) -> bool:
    """True when ``selector`` names ``part`` (see the module's text)."""
    sel = _segments(selector)
    ids = part.id.split(".")
    if not sel:
        return False
    if sel[0] in LEVELS:
        return ids[:len(sel)] == sel
    rest = ids[1:]
    if rest[:len(sel)] == sel:
        return True
    return len(sel) == 1 and rest[-1] == sel[0]


def matching(selector: str, level: Optional[str] = None) -> List[Part]:
    """The parts ``selector`` names (at ``level``, or at every level)."""
    return [p for p in PARTS if (level is None or p.level == level) and matches(selector, p)]


def check(selectors: Iterable[str]) -> Tuple[str, ...]:
    """``selectors`` as given, each checked: an UnknownSelector naming the
    closest ids for one that matches no part at any level."""
    out = []
    for selector in selectors:
        text = str(selector).strip()
        if not text:
            continue
        if not matching(text):
            raise UnknownSelector(f"no report part is named {text!r}; the closest are {', '.join(closest(text))} "
                                  "(--list-parts lists every part)")
        out.append(text)
    return tuple(out)


def closest(selector: str, n: int = 4) -> List[str]:
    """The ids (or their last segments) closest to ``selector``."""
    words = sorted({p.id for p in PARTS} | {p.entry for p in PARTS} | {p.name for p in PARTS}
                   | {p.entry.split(".")[1] for p in PARTS})
    found = difflib.get_close_matches(str(selector).lower(), words, n=n, cutoff=0.0)
    return found or words[:n]


def selected(level: str, selection: Selection = Selection()) -> FrozenSet[str]:
    """The ids of the parts of ``level`` the selection builds: the given parts
    (every default part when none is given), without the skipped ones, with the
    added ones; always the required ones."""
    here = [p for p in PARTS if p.level == level]
    defaults = [p for p in here if p.default]
    chosen = _matching(defaults, selection.parts) if selection.parts else {p.id for p in defaults}
    chosen -= _matching(here, selection.skip)
    chosen |= _matching(here, selection.add)
    chosen |= {p.id for p in here if p.required}
    return frozenset(chosen)


def _matching(parts: Sequence[Part], selectors: Sequence[str]) -> Set[str]:
    """The ids of the parts some selector names."""
    return {p.id for p in parts if any(matches(s, p) for s in selectors)}


def holds_something(level: str, selection: Selection = Selection()) -> bool:
    """True when the selection builds more at ``level`` than its required parts."""
    return any(not BY_ID[pid].required for pid in selected(level, selection))


def families(level: str, selection: Selection = Selection()) -> FrozenSet[str]:
    """The metric families of ``level`` the selection builds a part of."""
    return frozenset(BY_ID[pid].family for pid in selected(level, selection) if BY_ID[pid].family in FAMILY_KEYS)


def selection_text(selection: Selection) -> str:
    """The selection as the command line gives it (``--parts std,psd --skip-parts flags``)."""
    out = []
    for flag, values in (("--parts", selection.parts), ("--skip-parts", selection.skip),
                         ("--add-parts", selection.add)):
        if values:
            out.append(f"{flag} {','.join(values)}")
    return " ".join(out)


def list_text(level: Optional[str] = None, width: int = 100) -> str:
    """Every part as ``--list-parts`` prints it: by level and menu entry, each
    with its id, label, whether it is QC and built by default, and its
    description."""
    lines: List[str] = []
    for lev in LEVELS if level is None else (level,):
        lines.append(f"{LEVEL_LABELS[lev].capitalize()} ({lev})")
        for entry in entries(lev):
            lines.append(f"  {entry.id}: {entry.label}")
            for part in parts_of(entry.id):
                marks = []
                if part.qc:
                    marks.append("QC")
                if not part.default:
                    marks.append("optional: --add-parts")
                if part.required:
                    marks.append("always built")
                mark = f" [{', '.join(marks)}]" if marks else ""
                lines.append(f"    {part.id}: {part.label}{mark}")
                lines += textwrap.wrap(part.description, width=width, initial_indent=" " * 8,
                                       subsequent_indent=" " * 8)
        lines.append("")
    lines.append("A selector is an id or its start (subject.std, subject), or without a level an entry or a part "
                 "at every level (std, flags, channel_epoch_map).")
    return "\n".join(lines)


def described() -> List[Dict[str, object]]:
    """Every part as plain data (the docs and the GUI read it)."""
    return [{"id": p.id, "label": p.label, "description": p.description, "role": p.role, "family": p.family,
             "attempt": p.attempt, "default": p.default, "required": p.required, "views": list(p.views),
             "explanations": list(p.explanations), "reads": list(p.reads)} for p in PARTS]


__all__ = ["BY_ID", "FAMILIES", "FAMILY_KEYS", "FAMILY_TITLES", "LEVELS", "LEVEL_LABELS", "PARTS", "Entry", "Part",
           "Selection", "UnknownSelector", "check", "closest", "described", "entries", "families",
           "holds_something", "list_text", "matches", "matching", "parts_of", "selected", "selection_text"]
