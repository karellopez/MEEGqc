"""The registry of MEEGqc's outputs: every kind of file a run writes, and the
name of every folder and file inside an analysis folder.

An analysis folder (``<M>`` in the plans) is where one analysis writes:
``derivatives/MEEGqc``, or ``derivatives/MEEGqc/profiles/<id>`` for a profile
(:mod:`meg_qc.outputs.location` says where it sits). Every output is a KIND
(STD per channel, the ECG reference, a GQI table, a subject report): a
:class:`Kind` says what it is and how today's version names it; the layouts
(:mod:`meg_qc.outputs.layout_meegqc`, :mod:`meg_qc.outputs.layout_bids`) say
where it goes. Calculation, GQI, reports, GUI and CLI ask for kinds and never
build or parse an output path themselves.

This module is the keystone of :mod:`meg_qc.outputs`: it imports nothing from
MEEGqc, so every other module can import it.

Names are TEMPLATES: ``{name}`` is a value (``NoisyEpochsOnSTDBase{ch}`` with
``ch`` ``Mag``), ``[...]`` is a part that is left out when its value is empty
(``ECGchannel[{source}]``: ``ECGchannel`` for the recording's own reference,
``ECGchannelmegnet`` for MEGnet's). :data:`PATTERNS` says what each value may
be.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Mapping, Optional, Tuple

# --------------------------------------------------------------------------- #
# Folders and files of an analysis folder (MEEGqc layout)
# --------------------------------------------------------------------------- #
#: Per-recording results: ``calculation/sub-X/[ses-Y/]<modality>/``.
CALCULATION = "calculation"
#: The Global Quality Index: attempts, group tables and their settings.
SUMMARY_REPORTS = "summary_reports"
#: The GQI tables, in ``summary_reports``.
GROUP_METRICS = "group_metrics"
#: One GQI attempt's per-recording summaries, in ``summary_reports``.
GQI_ATTEMPT_FOLDER = "global_quality_index_{attempt}"
#: The HTML reports and the metric logs.
REPORTS = "reports"
#: The reports across datasets, in ``reports`` (of the analysis they are
#: written from: the first dataset's).
MULTI_DATASET_REPORTS = "multi-dataset"
#: The settings snapshots (and, in ``summary_reports``, the GQI settings).
CONFIG = "config"
#: The run logs, the recordings' logs and the timings files.
LOGS = "logs"
#: Which recordings each subject has finished (resume reads it).
PROGRESS = ".progress"
#: Temporary files of a run, deleted at its end.
TEMPORARY = ".tmp"
#: The temporary folder of versions before 0.7.0, deleted when found.
OLD_TEMPORARY = "temp"
#: The temporary copies of recordings a plugin reads, in ``.tmp``.
PLUGIN_RECORDINGS = "plugins"
#: A plugin's working folder in ``.tmp``.
PLUGIN_CACHE = "{plugin}_cache"
#: Files an earlier version wrote that no command reads and that a layout
#: has no place for (the GQI figure of 0.6.4, its per-metric reports, a
#: report across datasets named without its clock): a conversion into that
#: layout keeps them here, unchanged, each at its relative path below it
#: (meg_qc.outputs.convert_plan). No kind and no layout names a file in it,
#: and the BIDS layout's ``.bidsignore`` leaves it out.
RETIRED = "retired"

DESCRIPTION_FILE = "dataset_description.json"
PROFILE_MANIFEST_FILE = "profile_manifest.json"
EXCLUDED_SUBJECTS_FILE = "excluded_subjects"
SUBJECT_ERRORS_FILE = "excluded_subjects_errors.json"
README_FILE = "README"
BIDSIGNORE_FILE = ".bidsignore"

#: The two modalities, as folder names and file suffixes.
MODALITIES = ("meg", "eeg")
#: The channel types of the per-type files, as their names spell them.
CHANNEL_TYPES = ("Mag", "Grad", "Eeg")

#: The layout generations, oldest first: the form an output folder has, named
#: by the first release that wrote it. A file's ``variant`` is the NEWEST
#: generation whose writer could have written it (its form did not change
#: after), so a folder written today is ``1.1.1`` throughout. Release commits
#: (pyproject version bumps; 0.6.1 is the tag):
#:
#: * ``0.6.1``: up to 0.6.4 (``a66c6c50`` 0.6.1, ``751ba29e`` 0.6.4). Forms
#:   only these wrote: the reports written per metric through ancpbids, the
#:   GQI figure.
#: * ``0.7.0``: 0.7.0 to 0.7.9 (``12a387f6``, ``9f217b50``). Calculation in
#:   ``calculation/sub-X/`` (no modality folder), ``_meg`` settings snapshots,
#:   reports without a modality folder.
#: * ``0.9.0``: 0.9.0 to 1.0.7 (``dd42ece4``, ``43de63d5``). The modality
#:   folder; desc names with underscores (renamed in ``305d1f88``).
#: * ``1.0.8``: 1.0.8 to 1.1.0 (``51a3bcce``, ``768c7d3c``). Today's names, no
#:   ``ses-Y`` folder (added in ``08089eda``).
#: * ``1.1.1``: 1.1.1 to 1.2.0 (``b16857e1``, ``e8d87520``): the modality
#:   before the subject (``calculation/<mod>/sub-X/[ses-Y/]``,
#:   ``reports/<mod>/sub-X/``), a split recording's names with its
#:   ``split-01``.
#: * ``M2.4``: today's form, not released yet (named by the roadmap step that
#:   made it, MEEGQC_NEXT_ROUND_PLAN 14e; the release that ships it renames
#:   it): the subject first (``calculation/sub-X/[ses-Y/]<mod>/``,
#:   ``reports/sub-X/<mod>/``), no ``split`` in any name.
GENERATIONS = ("0.6.1", "0.7.0", "0.9.0", "1.0.8", "1.1.1", "M2.4")
#: Today's generation.
CURRENT = GENERATIONS[-1]
#: The newest generation whose names carry a split recording's ``split``
#: (meg_qc.outputs.names.SPLIT): a name with it is at most that old.
SPLIT_NAMES_UNTIL = "1.1.1"


def generation_of(release: str) -> str:
    """The generation (:data:`GENERATIONS`) release ``release`` belongs to
    (a released one: a generation named by a roadmap step holds no release
    yet)."""
    def number(text):
        return tuple(int(p) for p in re.findall(r"\d+", text)[:3])
    found = GENERATIONS[0]
    for start in GENERATIONS:
        if start[0].isdigit() and number(release) >= number(start):
            found = start
    return found


# --------------------------------------------------------------------------- #
# Templates
# --------------------------------------------------------------------------- #
#: The clock in a settings snapshot's and a multi-dataset report's name
#: (``stamp``), for ``time.strftime``: ``Date20261125Time193347``.
STAMP_FORMAT = "Date%Y%m%dTime%H%M%S"
#: The clock in a run log's name (``started``): ``2026-11-25_193347``.
STARTED_FORMAT = "%Y-%m-%d_%H%M%S"
#: The name of a run (``2026-11-25_193347_calculation``, ``-2`` for a second
#: run of that second): the values of its log (kind ``run_log``), by which
#: its recordings' logs and its timings are named (their value ``run_log``).
#: The MEEGqc layout names the log itself so.
RUN_NAME = "{started}_{run}[-{n}]"

#: What each value in a template may be. ``source`` and ``plugin`` follow
#: meg_qc.plugins.api.NAME_PATTERN (a test keeps the two equal); ``stamp`` is
#: :data:`STAMP_FORMAT`, ``started`` :data:`STARTED_FORMAT`; ``step`` the
#: steps that made a temporary copy, in order (``SPECTRAL``, ``AMPLITUDE``, and
#: ``SPECTRAL_MUSCLE_FILTERED`` for the muscle metric's copy of that copy);
#: ``report`` the metric of a per-metric report of 0.6.4 (``STDs``,
#: ``PtPsManual``, ``stimulus``: the desc it was written under);
#: ``any`` is free text of released versions' names (a dataset name), matched
#: and not kept.
PATTERNS: Dict[str, str] = {
    "ch": r"Mag|Grad|Eeg",
    "ch_low": r"mag|grad|eeg",
    "source": r"[a-z][a-z0-9]*",
    "plugin": r"[a-z][a-z0-9]*",
    "metric": r"ECG|EOG",
    "attempt": r"[0-9]+",
    "stamp": r"Date[0-9]{8}Time[0-9]{6}",
    "started": r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}",
    "run": r"[a-z]+(?:-[a-z]+)*",
    "n": r"[0-9]+",
    "run_log": r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{6}_[a-z]+(?:-[a-z]+)*(?:-[0-9]+)?",
    "mod": r"meg|eeg",
    "modality": r"meg|eeg",
    "sub": r"[a-zA-Z0-9]+",
    "subject": r"[a-zA-Z0-9]+",
    "ses": r"[a-zA-Z0-9]+",
    "stem": r"[a-zA-Z]+-[a-zA-Z0-9]+(?:_[a-zA-Z]+-[a-zA-Z0-9]+)*",
    "step": r"[A-Z]+(?:_[A-Z]+)*",
    "hash": r"[0-9a-f]{12}",
    "task": r"[a-zA-Z0-9]+",
    "matrix": r"STDs|PtPsManual",
    "table": r"[a-zA-Z0-9]+",
    "report": r"[a-zA-Z0-9]+",
    "any": r".+?",
}

#: Values written in another spelling by released versions: the value is
#: kept under the parameter on the right, spelled as today's names spell it.
_SPELLED_AS = {"ch_low": ("ch", str.capitalize)}

_TOKEN = re.compile(r"\{(\w+)\}|\[|\]")


def placeholders(template: str) -> Tuple[str, ...]:
    """The values a template names, in order, each once."""
    seen = []
    for name in re.findall(r"\{(\w+)\}", template):
        if name not in seen:
            seen.append(name)
    return tuple(seen)


def fill(template: str, values: Mapping[str, object]) -> str:
    """``template`` with its values. A ``[...]`` part is left out when a value
    in it is empty or missing; a missing value elsewhere is an error."""
    out = []
    stack = [out]
    for piece in re.split(r"(\{\w+\}|\[|\])", template):
        if not piece:
            continue
        if piece == "[":
            stack.append([])
        elif piece == "]":
            part = stack.pop()
            if None not in part:
                stack[-1].extend(part)
        elif piece.startswith("{"):
            name = piece[1:-1]
            value = values.get(name)
            value = "" if value is None else str(value)
            if value:
                stack[-1].append(value)
            elif len(stack) > 1:
                stack[-1].append(None)
            else:
                raise KeyError(f"the name {template!r} needs a value for {name!r}")
        else:
            stack[-1].append(piece)
    return "".join(out)


@lru_cache(maxsize=None)
def compiled(template: str) -> "re.Pattern[str]":
    """A regular expression matching exactly the names ``template`` gives;
    each value is a named group (a value named twice must be the same)."""
    parts = []
    seen = set()
    pos = 0
    for token in _TOKEN.finditer(template):
        parts.append(re.escape(template[pos:token.start()]))
        pos = token.end()
        if token.group(0) == "[":
            parts.append("(?:")
        elif token.group(0) == "]":
            parts.append(")?")
        else:
            name = token.group(1)
            if name in seen:
                parts.append(f"(?P={name})")
            else:
                seen.add(name)
                parts.append(f"(?P<{name}>{PATTERNS[name]})")
    parts.append(re.escape(template[pos:]))
    return re.compile("".join(parts))


def values_of(match: "re.Match[str]") -> Dict[str, str]:
    """The values a :func:`compiled` template matched, an empty optional
    part as ``""``, spelled as today's names spell them; ``any`` dropped."""
    found = {}
    for name, value in match.groupdict().items():
        if name == "any":
            continue
        value = value or ""
        if name in _SPELLED_AS:
            name, spell = _SPELLED_AS[name]
            value = spell(value)
        found[name] = value
    return found


# --------------------------------------------------------------------------- #
# The registry
# --------------------------------------------------------------------------- #
#: Levels: one file per recording, subject, dataset, analysis, a report across
#: datasets, or a temporary file of a run.
LEVELS = ("recording", "subject", "dataset", "analysis", "across", "temporary")
#: How each kind is held in memory and serialized (:mod:`meg_qc.outputs.files`).
#: ``headerless``: a table without a header row, as BIDS writes a physio or a
#: motion recording; its columns are named by another file
#: (:data:`COLUMNS_NAMED_BY`).
FORMS = ("table", "headerless", "json", "jsonl", "info", "ini", "text", "html", "log", "image", "folder")


@dataclass(frozen=True)
class Kind:
    """One kind of output: what it is and how today's version names it."""

    #: The registry key ("std_noisy_epochs").
    name: str
    #: One of :data:`LEVELS`.
    level: str
    #: Its ``desc`` label as a template ("NoisyEpochsOnSTDBase{ch}"); None when
    #: its name has none.
    desc: Optional[str]
    #: The file's extension (".tsv"); "" for a file or folder without one.
    extension: str
    #: One of :data:`FORMS`.
    form: str
    #: The values its name needs besides the recording ("ch", "attempt").
    params: Tuple[str, ...] = ()
    #: Written for every recording (or analysis); False: absence is normal.
    always: bool = False
    #: The first release that wrote it under today's name.
    since: str = ""
    #: ``desc`` templates of released versions, read but never written.
    aliases: Tuple[str, ...] = ()
    #: The last release that wrote it; None while it is still written.
    until: Optional[str] = None


def _recording(name, desc, extension=".tsv", form="table", params=(), always=False,
               since="<=0.6.2", aliases=(), until=None):
    return Kind(name, "recording", desc, extension, form, tuple(params), always, since,
                tuple(aliases), until)


#: Every kind, in registry order. Per recording first (the order a report
#: lists them), then subject, dataset, analysis, across datasets, temporary,
#: and last the kinds released versions wrote and today's does not.
#:
#: Aliases are the desc names before ``305d1f88`` (1.0.8), from its diff:
#: ``std_or_ptp + '_per_epoch_vs_mean_ratio_' + ch_type``, ``'Noisy_epochs_on_'
#: + std_or_ptp + '_base_' + ch_type``, ``'Flat_epochs_on_' + ...``,
#: ``'abs_ampl_' + m_or_g``, ``'relative_ampl_' + m_or_g``, ``'ampl_by_Nfreq_'
#: + m_or_g``, with ``std_or_ptp`` "std" or "ptp" and the channel type in
#: lower case (STD_meg_qc.py:243-245, PSD_meg_qc.py:212-214 at ``305d1f88^``).
KINDS: Tuple[Kind, ...] = (
    # --- per recording, in its calculation folder -------------------------
    _recording("recording_info", "RawInfo", ".fif", "info", always=True),
    # Not written for a recording without a stimulus channel (up to 1.2.0 a
    # one-byte file was).
    _recording("stimulus", "stimulus"),
    _recording("event_summary", "EventSummary", ".json", "json", always=True, since="0.7.9"),
    _recording("report_texts", "ReportStrings", ".json", "json", always=True),
    _recording("simple_metrics", "SimpleMetrics", ".json", "json", always=True),
    _recording("channel_table", "Sensors", always=True),
    # Where everything is (landmarks, head coils, head shape, EEG electrodes,
    # MEG sensors, the device), in the head frame (meg_qc.calculation.positions).
    _recording("digitization", "Digitization", since="M3.4"),
    _recording("std_per_channel", "STDs"),
    _recording("std_epoch_ratio", "STDPerEpochVsMeanRatio{ch}", params=("ch",), since="1.0.8",
               aliases=("std_per_epoch_vs_mean_ratio_{ch_low}",)),
    _recording("std_noisy_epochs", "NoisyEpochsOnSTDBase{ch}", params=("ch",), since="1.0.8",
               aliases=("Noisy_epochs_on_std_base_{ch_low}",)),
    _recording("std_flat_epochs", "FlatEpochsOnSTDBase{ch}", params=("ch",), since="1.0.8",
               aliases=("Flat_epochs_on_std_base_{ch_low}",)),
    _recording("ptp_per_channel", "PtPsManual"),
    _recording("ptp_epoch_ratio", "PtPPerEpochVsMeanRatio{ch}", params=("ch",), since="1.0.8",
               aliases=("ptp_per_epoch_vs_mean_ratio_{ch_low}",)),
    _recording("ptp_noisy_epochs", "NoisyEpochsOnPtPBase{ch}", params=("ch",), since="1.0.8",
               aliases=("Noisy_epochs_on_ptp_base_{ch_low}",)),
    _recording("ptp_flat_epochs", "FlatEpochsOnPtPBase{ch}", params=("ch",), since="1.0.8",
               aliases=("Flat_epochs_on_ptp_base_{ch_low}",)),
    _recording("psd_per_channel", "PSDs"),
    _recording("psd_waves", "PSDwaves{ch}", params=("ch",)),
    _recording("psd_absolute_amplitude", "AbsAmpl{ch}", params=("ch",), since="1.0.8",
               aliases=("abs_ampl_{ch_low}",)),
    _recording("psd_relative_amplitude", "RelativeAmpl{ch}", params=("ch",), since="1.0.8",
               aliases=("relative_ampl_{ch_low}",)),
    _recording("psd_amplitude_by_nfreq", "AmplByNfreq{ch}", params=("ch",), since="1.0.8",
               aliases=("ampl_by_Nfreq_{ch_low}",)),
    _recording("psd_noise", "PSDnoise{ch}", params=("ch",)),
    # Each channel's aperiodic (1/f) slope (meg_qc.calculation.metrics.aperiodic).
    _recording("psd_aperiodic", "PSDAperiodic", since="M3.4"),
    _recording("ecg_reference", "ECGchannel[{source}]", params=("source",)),
    _recording("ecg_per_channel", "ECGs[{source}]", params=("source",)),
    _recording("eog_reference", "EOGchannel[{source}]", params=("source",)),
    _recording("eog_per_channel", "EOGs[{source}]", params=("source",)),
    _recording("reference_components", "{metric}components{source}", params=("metric", "source"),
               since="1.2.0"),
    _recording("muscle", "Muscle"),
    _recording("head_positions", "Head"),
    _recording("head_motion", "HeadMotion", since="1.2.0"),
    # Each channel's drift, the slow part below [Drift] freq_max, with that
    # slow part kept (meg_qc.calculation.metrics.drift_meg_qc).
    _recording("drift_per_channel", "Drift", since="M3.3c2n"),
    # GQI 2's family measures (meg_qc.calculation.gqi2.measures), with the
    # version and the settings that computed them: GQI 2 is scored from them.
    _recording("family_measures", "FamilyMeasures", ".json", "json", since="M4"),
    # The summaries of a recording's results (meg_qc.summaries), written
    # after its metrics (the last kinds of a recording's folder).
    _recording("channel_summary", "ChannelSummary", since="M2.3"),
    _recording("epoch_summary", "EpochSummary", since="M2.3"),
    _recording("muscle_profile", "MuscleProfile", since="M2.3"),
    _recording("psd_profile", "PSDProfile", since="M2.3"),
    _recording("recording_summary", "Summary", ".json", "json", always=True, since="M2.3"),
    # --- per recording, elsewhere ------------------------------------------
    _recording("gqi_recording", "GlobalSummaryReportAttempt{attempt}", ".json", "json",
               params=("attempt",), since="1.0.8",
               aliases=("GlobalSummaryReport_attempt{attempt}",)),
    # GQI 2's score of the recording in the same attempt (meg_qc.calculation.gqi2.attempt).
    _recording("gqi2_recording", "GlobalQualityIndex2Attempt{attempt}", ".json", "json", params=("attempt",),
               since="M4"),
    _recording("recording_log", None, ".log", "log", params=("run_log",), since="1.2.0"),
    # --- per recording, the files a BIDS rule defines ----------------------
    # Written by the BIDS layout only, beside the MEEGqc tables they are made
    # from (meg_qc.bids_files), so that other tools read MEEGqc's results:
    # the channels with their results, the detected events, a plugin's
    # synthetic ECG and EOG (``source`` is the plugin's name) and the head
    # motion in the motion datatype; each with its JSON sidecar.
    _recording("bids_channels", "meegqc", since="M2.4"),
    _recording("bids_channels_sidecar", "meegqc", ".json", "json", since="M2.4"),
    _recording("bids_events", "meegqc", since="M2.4"),
    _recording("bids_events_sidecar", "meegqc", ".json", "json", since="M2.4"),
    _recording("bids_physio", None, ".tsv.gz", "headerless", params=("source",), since="M2.4"),
    _recording("bids_physio_sidecar", None, ".json", "json", params=("source",), since="M2.4"),
    _recording("bids_motion", None, ".tsv", "headerless", since="M2.4"),
    _recording("bids_motion_sidecar", None, ".json", "json", since="M2.4"),
    _recording("bids_motion_channels", None, ".tsv", "table", since="M2.4"),
    _recording("bids_motion_channels_sidecar", None, ".json", "json", since="M2.4"),
    # The recording's landmarks, head coils and coordinate system, and its
    # digitized head shape (a MEG recording's), from its Digitization table.
    _recording("bids_coordsystem", "meegqc", ".json", "json", since="M3.4"),
    _recording("bids_headshape", "meegqc", ".pos", "text", since="M3.4"),
    # --- per subject -------------------------------------------------------
    # The reports of decision 16 (3.3c3): one per level, QA and QC in one, so no name says QA or QC; the names
    # released versions gave them are read where they put them (layout_meegqc.OLD_PATHS).
    Kind("subject_report", "subject", "subjectReport", ".html", "html", ("subject", "modality"),
         since="M3.3c3", aliases=("subject_qa_report",)),
    Kind("metric_log", "subject", "MetricLog", ".json", "json", ("subject", "modality"), since="0.9.0"),
    Kind("metric_log_text", "subject", "MetricLog", ".txt", "text", ("subject", "modality"), since="0.9.0"),
    Kind("progress", "subject", None, ".jsonl", "jsonl", ("subject",), since="1.2.0"),
    # --- per dataset -------------------------------------------------------
    Kind("gqi_table", "dataset", "GlobalQualityIndexAttempt{attempt}", ".tsv", "table",
         ("attempt", "modality"), since="1.0.8"),
    Kind("gqi_settings", "dataset", "GlobalQualityIndexAttempt{attempt}", ".ini", "ini",
         ("attempt",), since="1.0.8"),
    # GQI 2's table of an attempt, one per modality, beside GQI 1's.
    Kind("gqi2_table", "dataset", "GlobalQualityIndex2Attempt{attempt}", ".tsv", "table", ("attempt", "modality"),
         since="M4"),
    Kind("dataset_qa_report", "dataset", "datasetReport", ".html", "html", ("modality",),
         since="M3.3c3"),
    Kind("dataset_qc_report", "dataset", "datasetQcReport[Attempt{attempt}]", ".html", "html",
         ("attempt", "modality"), since="1.0.8"),
    # The dataset's summaries (meg_qc.summaries), built from its recordings'
    # summaries at the end of a calculation; one set per modality.
    Kind("dataset_recordings", "dataset", "DatasetRecordings", ".tsv", "table", ("modality",),
         since="M2.3"),
    Kind("dataset_channels", "dataset", "DatasetChannels", ".tsv", "table", ("modality",),
         since="M2.3"),
    Kind("dataset_muscle_profile", "dataset", "DatasetMuscleProfile", ".tsv", "table", ("modality",),
         since="M2.3"),
    Kind("dataset_matrix", "dataset", "Dataset{matrix}", ".tsv", "table", ("task", "matrix", "modality"),
         since="M2.3"),
    Kind("dataset_summary_index", "dataset", "DatasetSummaryIndex", ".json", "json", ("modality",),
         since="M2.3"),
    # What each column of a kind of table holds (meg_qc.outputs.columns), one
    # file per kind of table and modality; ``table`` is the table's desc
    # (``NoisyEpochsOnSTDBaseMag``, ``DatasetSTDs``). The BIDS layout writes
    # them (BIDS applies each to every table of that name).
    Kind("column_descriptions", "dataset", "{table}", ".json", "json", ("table", "modality"),
         since="M2.4"),
    # --- per analysis (run or profile) -------------------------------------
    Kind("description", "analysis", None, ".json", "json", always=True, since="<=0.6.2"),
    Kind("holder_description", "analysis", None, ".json", "json", since="1.2.0"),
    # The MEEGqc folder's README and .bidsignore beside its description, and
    # the analysis's own (in its results folder): the BIDS layout writes
    # them, the MEEGqc layout does not.
    Kind("holder_readme", "analysis", None, "", "text", since="M2.4"),
    Kind("holder_bidsignore", "analysis", None, "", "text", since="M2.4"),
    Kind("readme", "analysis", None, "", "text", since="M2.4"),
    Kind("bidsignore", "analysis", None, "", "text", since="M2.4"),
    Kind("used_settings", "analysis", "UsedSettings{stamp}", ".ini", "ini", ("stamp",),
         always=True, since="<=0.6.2"),
    Kind("used_settings_recordings", "analysis", "UsedSettings{stamp}", ".json", "json",
         ("stamp",), always=True, since="<=0.6.2"),
    Kind("profile_manifest", "analysis", None, ".json", "json", always=True, since="0.7.0"),
    Kind("run_log", "analysis", None, ".log", "log", ("started", "run", "n"), since="1.2.0"),
    # A run log's timings (meg_qc.timing): its levels (run, dataset,
    # subjects, recordings), and the stages of its dataset and recordings.
    # Up to step A of M2.4 one file held both, with other columns.
    Kind("timings", "analysis", None, ".tsv", "table", ("run_log",), since="M1"),
    Kind("stage_timings", "analysis", None, ".tsv", "table", ("run_log",), since="M2.4"),
    Kind("excluded_subjects", "analysis", None, "", "text", since="<=0.6.2"),
    Kind("subject_errors", "analysis", None, ".json", "json", since="0.7.3"),
    Kind("external_root_description", "analysis", None, ".json", "json", since="0.7.8"),
    # --- across datasets ---------------------------------------------------
    Kind("multi_qa_report", "across", "multiDatasetReport{stamp}", ".html", "html",
         ("stamp", "modality"), since="M3.3c3"),
    Kind("multi_qc_report", "across", "multiDatasetQcReport[Attempt{attempt}]{stamp}", ".html",
         "html", ("attempt", "stamp", "modality"), since="1.0.8"),
    # --- temporary files of a run ------------------------------------------
    Kind("temp_recording", "temporary", None, ".fif", "info", ("step",), since="0.7.0"),
    Kind("temp_plugin_recording", "temporary", None, ".fif", "info", ("hash",), since="1.2.0"),
    Kind("temp_plugin_cache", "temporary", None, "", "folder", ("plugin",), since="1.2.0"),
    # --- written by released versions only --------------------------------
    _recording("ptp_auto_annotations", "ptp_amplitude_annots_{ch_low}", params=("ch",),
               until="0.9.5"),
    Kind("gqi_figure", "dataset", None, ".png", "image", ("attempt",), since="0.6.4", until="0.6.4"),
    # One per metric of a recording: its metric is in the name (``report``).
    Kind("metric_report", "recording", None, ".html", "html", ("report",), since="<=0.6.2", until="0.6.4"),
    Kind("summary_qc_report", "recording", "summary_qc_report", ".html", "html", (),
         since="0.6.4", until="0.6.4"),
)

_BY_NAME = {k.name: k for k in KINDS}

#: The kinds written into a recording's calculation folder (``<R>``), in
#: registry order: what one recording's calculation produces, its metrics'
#: results and then their summaries.
IN_RECORDING_FOLDER: Tuple[str, ...] = tuple(
    k.name for k in KINDS[:KINDS.index(_BY_NAME["recording_summary"]) + 1])
#: The summaries of a recording's results (meg_qc.summaries writes them, the
#: metrics do not), the last kinds of :data:`IN_RECORDING_FOLDER`.
RECORDING_SUMMARIES: Tuple[str, ...] = ("channel_summary", "epoch_summary", "muscle_profile",
                                        "psd_profile", "recording_summary")
#: The summaries of a dataset's recordings, one set per modality, at the top
#: of the results folder.
DATASET_SUMMARIES: Tuple[str, ...] = ("dataset_recordings", "dataset_channels",
                                      "dataset_muscle_profile", "dataset_matrix",
                                      "dataset_summary_index")
#: The kinds of table a results folder holds: a recording's, then a
#: dataset's. The column descriptions (kind ``column_descriptions``) are
#: one per kind of table of these, by its desc.
RESULT_TABLES: Tuple[str, ...] = tuple(
    name for name in IN_RECORDING_FOLDER + DATASET_SUMMARIES if _BY_NAME[name].form == "table")
#: The files a BIDS rule defines, a recording's, in registry order: written
#: by a layout that lists them in its ``BIDS_DEFINED`` (the BIDS layout),
#: each with the content BIDS defines (``n/a`` for a missing value, no index
#: column, one header row or none) and described by its own sidecar, never
#: by a column description. Not in :data:`IN_RECORDING_FOLDER`: their names
#: are not ``desc-<desc>_<modality>`` names.
BIDS_FILES: Tuple[str, ...] = tuple(k.name for k in KINDS if k.name.startswith("bids_"))
#: The timings files of a run log, written from the bytes meg_qc.timing makes
#: of their rows (``timings_tsv``, ``stage_timings_tsv``).
TIMINGS: Tuple[str, ...] = ("timings", "stage_timings")
#: Where the columns of a table without a header row are named: the physio
#: recording's in its sidecar's ``Columns``, the motion recording's in the
#: ``name`` column of its ``_channels.tsv`` (as BIDS defines them).
COLUMNS_NAMED_BY: Dict[str, str] = {"bids_physio": "bids_physio_sidecar", "bids_motion": "bids_motion_channels"}


def kind(name) -> Kind:
    """The kind named ``name`` (a :class:`Kind` is returned as it is)."""
    if isinstance(name, Kind):
        return name
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(f"MEEGqc has no output kind named {name!r}") from None


@lru_cache(maxsize=None)
def _desc_of(desc: str, aliases: bool):
    for name in IN_RECORDING_FOLDER + ("ptp_auto_annotations",):
        k = _BY_NAME[name]
        templates = k.aliases if aliases else (k.desc,)
        for template in templates:
            found = compiled(template).fullmatch(desc)
            if found:
                return k, tuple(sorted(values_of(found).items()))
    return None


def kind_for_desc(desc: str) -> Optional[Tuple[Kind, Dict[str, str]]]:
    """The kind a recording's calculation writes under ``desc`` today, with
    the values of its name: ``"NoisyEpochsOnSTDBaseMag"`` gives
    ``(std_noisy_epochs, {"ch": "Mag"})``. None when no kind of today's has
    that name (a name of a released version: :func:`kind_for_old_desc`)."""
    found = _desc_of(desc, False)
    if found is None or found[0].until is not None:
        return None
    return found[0], dict(found[1])


def table_for_desc(desc: str) -> Optional[Tuple[Kind, Dict[str, str]]]:
    """The kind of table of :data:`RESULT_TABLES` whose desc is ``desc``, with
    the values of its name: ``"DatasetSTDs"`` gives ``(dataset_matrix,
    {"matrix": "STDs"})``; None when no table has that desc."""
    for name in RESULT_TABLES:
        found = compiled(_BY_NAME[name].desc).fullmatch(desc)
        if found:
            return _BY_NAME[name], values_of(found)
    return None


def kind_for_old_desc(desc: str) -> Optional[Tuple[Kind, Dict[str, str]]]:
    """:func:`kind_for_desc` for the desc names released versions wrote and
    today's does not (``Noisy_epochs_on_std_base_mag``, a retired kind)."""
    found = _desc_of(desc, True)
    if found is None:
        found = _desc_of(desc, False)
        if found is None or found[0].until is None:
            return None
    return found[0], dict(found[1])


class NotInLayout(LookupError):
    """A layout has no place for this kind (it writes no such file)."""
