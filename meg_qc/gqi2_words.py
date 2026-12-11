"""Every name and sentence GQI 2's reports show (MEEGqc plan section 9, step
M4b.0), written once, so that the subject, dataset and multi-dataset reports
say the same: the families and what each measures, the two groups, each
measure's name and unit, the statuses, the anchors, the custom score, the
provisional anchors, the headline score and its range, the usable data,
which GQI an attempt shows, every absence and every difference a comparison
of datasets finds.

Why a module of its own and not :mod:`meg_qc.plotting.explanations`: an
explanation there is the four parts under ONE figure (its id, its levels,
the code that computes what it draws); these are GQI 2's words wherever they
appear, in tables, cards, labels, hovers and notices at all three levels.
The figure explanations GQI 2's pages add (M4b.1, M4b.2) take their words
from here, so a family is described once. The names the outputs themselves
use (``FAMILY_NAMES``, ``GROUP_NAMES``, ``UNITS``) are GQI 2's definitions'
(:mod:`meg_qc.calculation.gqi2.definitions`) and are given from there.

Plain words, US spelling; a channel whose cause is not known is "unusually
variable", never "noisy" (plan 9.6b). Pure data and string functions: no
I/O, nothing drawn.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

from meg_qc.calculation.gqi2 import definitions as D
from meg_qc.calculation.gqi2.definitions import ARTIFACT_BANDS, GROUPS, LEFT_OUT, MEASURED, MISSING, NOT_APPLICABLE

#: The families' names, the groups' and each measure's unit, as GQI 2's
#: outputs name them (its definitions).
FAMILY_NAMES: Dict[str, str] = D.FAMILY_NAMES
GROUP_NAMES: Dict[str, str] = D.GROUP_NAMES
UNITS: Dict[str, str] = D.UNITS


def _band(family: str) -> str:
    low, high = ARTIFACT_BANDS[family]
    return f"{low:g} to {high:g} Hz"


#: What each family measures.
FAMILY_MEASURES: Dict[str, str] = {
    "channels": "The percent of channels that are flat (their robust amplitude as recorded below the floor of what "
                "they measure, or their samples repeating the previous one more than half of the time) or unusually "
                "variable (their robust amplitude far above that of the other channels of their type).",
    "segments": "The percent of the recording's time lost: its segments ([GlobalQualityIndex] segment_length "
                "seconds) with a jump, a stuck or saturated stretch, or many channels of a type unusually variable "
                "or flat at once.",
    "line_noise": "How far the line frequency, its harmonics and the environmental frequencies the settings list "
                  "stand above each channel's own background, in dB, per channel and piece of the recording: the "
                  "typical level (the median) and the extent (the percent of channel-pieces above "
                  "[GlobalQualityIndex] line_noise_threshold_db).",
    "cardiac": f"The percent of each channel's variance ({_band('cardiac')}) that the average heartbeat explains, "
               "repeated at every heartbeat of the ECG reference, less the same at random times: the median "
               "channel.",
    "ocular": f"The percent of each channel's variance ({_band('ocular')}) that the average blink explains, "
              "repeated at every blink of the EOG reference, less the same at random times: the median channel; "
              "and the percent of time in blinks.",
    "muscle": "The percent of time in muscle events: stretches where the high-frequency muscle z-score is above "
              "[Muscle] threshold_muscle.",
    "head_motion": "The percent of time the head was farther than [Head_movement] displacement_threshold_mm from "
                   "where it started, from the head localization coils (MEG only).",
}

#: What each group gathers, said without claiming a cause it cannot prove.
GROUP_DESCRIPTIONS: Dict[str, str] = {
    "signal_integrity": "Flat or unusually variable channels, segments with jumps, saturation or widespread high "
                        "variability, and power-line interference (the line frequency and its harmonics). It says "
                        "what the signal shows, not why: an unusually variable channel may be a broken sensor, a "
                        "device nearby or the participant.",
    "physiological_artifacts": "Heart and eye artifacts (time-locked to a recorded or reconstructed ECG or EOG), "
                               "muscle-like bursts of high-frequency activity and head motion (MEG, from the head "
                               "localization coils). Each can be attributed: its reference or its signature names "
                               "the source.",
}

#: The groups beside the whole score.
GROUPS_EXPLANATION = ("The two groups, Signal integrity and Physiological artifacts, are the same mean over their own "
                      "families. They are extra information: the whole score is the one compared.")

#: Each scored measure's name.
MEASURE_NAMES: Dict[str, str] = {
    "channels": "Channels flat or unusually variable",
    "segments": "Time lost",
    "line_noise": "Line noise level",
    "line_noise_extent": "Line noise extent",
    "cardiac": "Variance from heartbeats",
    "ocular": "Variance from blinks",
    "muscle": "Time in muscle events",
    "head_motion": "Time with the head moved",
}
#: Each scored measure's unit as a value is written (``2.1 dB``, ``0.5 %``).
UNIT_SYMBOLS: Dict[str, str] = {measure: ("dB" if unit.startswith("dB") else "%") for measure, unit in UNITS.items()}

#: A family's status, as a word.
STATUS_NAMES: Dict[str, str] = {MEASURED: "Measured", MISSING: "Missing", LEFT_OUT: "Left out",
                                NOT_APPLICABLE: "Not applicable"}
#: What a status means for the score.
STATUS_MEANINGS: Dict[str, str] = {
    MEASURED: "Measured: scored between its anchors.",
    MISSING: "Missing: the family applies to the recording but was not measured. It is never scored as perfect: it "
             "takes its typical score on the calibration recordings, and the GQI 2 gets a range.",
    LEFT_OUT: "Left out: measured from a reconstructed or plugin reference, which the settings leave out "
              "([GlobalQualityIndex] exclude_synthetic_references). It counts as missing.",
    NOT_APPLICABLE: "Not applicable: not part of GQI 2 for this modality (head motion on EEG). It is neither scored "
                    "nor missing.",
}

#: How a measure is scored between its anchors.
ANCHORS_MEANING = ("Each measure is scored from 1 to 100 between two anchors in its own unit, along a straight line: "
                   "100 at its good anchor or better, 1 at its bad anchor or worse. A family of two measures (Line "
                   "noise: its level and its extent) scores their geometric mean.")

#: The headline: the whole score and its range.
HEADLINE = ("GQI 2 is the weighted geometric mean of the family scores (equal weights by default): close to their "
            "average when the families score alike, while one collapsed family drags it down. A family that applies "
            "but was not measured takes its typical score on the calibration recordings, and the range is GQI 2 "
            "with each such family at the 5th and at the 95th percentile of those scores: two recordings differ "
            "only when their ranges do not overlap.")

#: The usable data.
USABLE_NAME = "Usable data"
USABLE_MEANING = ("The percent of time and of channels free of every problem found that costs data: segments lost, "
                  "muscle events, blinks, the head farther than its threshold; channels flat or unusually variable. "
                  "Line noise is not among them: a notch filter removes it without losing time or channels.")

#: What a lost segment was lost to (a Segments type record's ``percent_<reason>``).
SEGMENT_REASONS: Dict[str, str] = {
    "jump": "a jump", "stuck": "a stuck or saturated stretch", "variable": "many channels unusually variable at once",
    "flat": "many channels flat at once",
}
#: The Channels family's kinds of channel (its type records' lists).
CHANNEL_KINDS: Dict[str, str] = {"flat": "Flat", "stuck": "Stuck (samples repeating)",
                                 "unusually_variable": "Unusually variable"}
#: What the Line noise family reports and does not count.
NOT_COUNTED = ("The head localization (cHPI) frequencies and the spectrum's other peaks, such as brain rhythms, are "
               "reported, not counted.")

#: The two scores an attempt may hold.
STANDARD_NAME = "Standard GQI 2"
CUSTOM_NAME = "Custom GQI 2"

#: What a GQI 2 file names as what made it custom, in words (an anchor set
#: by the settings: :func:`custom_reason`).
_CUSTOM_REASONS: Dict[str, str] = {
    "weights other than equal": "family weights other than equal ([GlobalQualityIndex] weight_<family>)",
    "missing = ignore": "a missing family left out of the score instead of taking its typical score "
                        "([GlobalQualityIndex] missing = ignore)",
    "exclude_synthetic_references": "reconstructed and plugin ECG and EOG references left out "
                                    "([GlobalQualityIndex] exclude_synthetic_references)",
}


def amount(value: Optional[float], measure: str) -> str:
    """A measure's value as written in a report (``2.16 dB``, ``0.5 %``),
    rounded to two decimals; ``n/a`` for none."""
    if value is None:
        return "n/a"
    return f"{round(float(value), 2):g} {UNIT_SYMBOLS[measure]}"


def status_sentence(family: str, status: str, why: str = "") -> str:
    """A family's status in one sentence, with why it is missing
    (``Ocular: missing (no EOG channel carries blinks: ...).``)."""
    text = f"{FAMILY_NAMES[family]}: {STATUS_NAMES.get(status, status).lower()}"
    why = why.strip().rstrip(".")
    return f"{text} ({why})." if why else f"{text}."


def custom_reason(code: str) -> str:
    """One reason a GQI 2 is custom, in words (``good_<measure>`` and
    ``bad_<measure>`` name the anchor the settings set); a reason this
    version does not know is given as written."""
    if code in _CUSTOM_REASONS:
        return _CUSTOM_REASONS[code]
    end, _, measure = code.partition("_")
    if end in ("good", "bad") and measure in MEASURE_NAMES:
        return f"the {end} anchor of {MEASURE_NAMES[measure].lower()} set in the settings ([GlobalQualityIndex] {code})"
    return code


def custom_sentence(custom_because: Sequence[str]) -> str:
    """What made a GQI 2 custom, and that the standard one is beside it."""
    reasons = "; ".join(custom_reason(code) for code in custom_because)
    return (f"{CUSTOM_NAME}: scored with settings other than the standard ones: {reasons}. The standard GQI 2, "
            "the one every dataset is compared by, is shown beside it.")


def _number(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{round(float(value), 2):g}"


def anchor_sentence(anchor) -> str:
    """A measure's anchors and what each means (``anchor``: a
    :class:`meg_qc.gqi2_reading.Anchor`): set by the settings, or as the
    anchors file says (the good one from the calibration recordings, the
    bad one by an agreed meaning)."""
    unit = UNITS[anchor.measure]
    parts = []
    for end, value, meaning in (("Good", anchor.good, anchor.good_from), ("bad", anchor.bad, anchor.bad_means)):
        if end.lower() in anchor.set_by_settings:
            meaning = f"set in the settings ([GlobalQualityIndex] {end.lower()}_{anchor.measure})"
        parts.append(f"{end} {_number(value)} {unit}" + (f": {meaning}" if meaning else ""))
    return f"{MEASURE_NAMES[anchor.measure]}. " + "; ".join(parts) + "."


def provisional_sentence(origin) -> str:
    """The notice while the anchors are provisional (``origin``: a
    :class:`meg_qc.gqi2_reading.AnchorsOrigin`); '' for final anchors."""
    if origin is None or not origin.provisional:
        return ""
    counts = dict(origin.recordings)
    found = " and ".join(f"{counts[m]} {m.upper()}" for m in ("meg", "eeg") if counts.get(m))
    made = f" by MEEGqc {origin.meegqc_version} on {origin.date}" if origin.meegqc_version and origin.date else ""
    n = len(origin.datasets)
    source = (f" They were calibrated on {found} recordings of {n} dataset{'' if n == 1 else 's'}{made}."
              if found else "")
    return (f"Provisional anchors: they are not final.{source} The final anchors come from the full calibration, "
            "and the scores will move when they do.")


def shown_sentence(shown) -> str:
    """Which GQI an attempt shows as the GQI, and why (``shown``: a
    :class:`meg_qc.gqi2_reading.ShownGqi`)."""
    if not shown.known:
        return (f"Attempt {shown.attempt} shows GQI 1 as the GQI: its settings name version {shown.setting}, which "
                "this MEEGqc does not know.")
    other = "GQI 2 beside it" if shown.version == 1 else "GQI 1 beside it"
    if shown.setting is None:
        return (f"Attempt {shown.attempt} shows GQI 1 as the GQI, {other}: its settings name no version (as every "
                "attempt of MEEGqc 1.2.0 and earlier).")
    return (f"Attempt {shown.attempt} shows GQI {shown.version} as the GQI, {other} ([GlobalQualityIndex] version = "
            f"{shown.setting}).")


def group_names(families: Sequence[str]) -> str:
    """The families of a group listed in words (``Channels, Segments and Line noise``)."""
    names = [FAMILY_NAMES[f] for f in families]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


#: The families of each group, in words.
GROUP_FAMILIES: Dict[str, str] = {group: group_names(members) for group, members in GROUPS.items()}


def absence_sentence(absence, modality: str = "") -> str:
    """Why there is nothing to show (``absence``: a
    :class:`meg_qc.gqi2_reading.Absence`; ``modality`` the table's, for an
    attempt without one)."""
    code, detail = absence.code, absence.detail
    sentences = {
        "no_family_measures": "No GQI 2 family measures: the recording was computed before GQI 2 (by MEEGqc 1.2.0 "
                              "or earlier). Computing it again with this version stores them, and the next GQI "
                              "attempt scores them.",
        "unreadable": f"GQI 2's file could not be read ({detail}).",
        "no_attempt": "No GQI attempt yet: a calculation makes one, and the globalqualityindex command makes another "
                      "from the stored measures.",
        "attempt_not_found": f"GQI attempt {detail} is not there; the attempts found: "
                             f"{', '.join(map(str, absence.attempts)) or 'none'}.",
        "attempt_before_gqi2": f"Attempt {detail} has no GQI 2: it was made before GQI 2 (by MEEGqc 1.2.0 or "
                               "earlier). A new attempt (the globalqualityindex command) scores GQI 2 from the family "
                               "measures the recordings have.",
        "not_scored": f"Attempt {detail} has no GQI 2 of this recording: the recording had no family measures when "
                      "the attempt was made.",
        "no_table": f"Attempt {detail} has no GQI 2 table of {'the ' + modality.upper() if modality else 'these'} "
                    "recordings: none of them had family measures when the attempt was made.",
    }
    return sentences.get(code, f"No GQI 2 ({code}{': ' + detail if detail else ''}).")


def difference_sentence(difference) -> str:
    """One difference a comparison of datasets' GQI 2 found, and what the
    report does about it (``difference``: a :class:`meg_qc.gqi2_reading.Difference`)."""
    values = ", ".join(difference.values)
    sentences = {
        "gqi_version": f"The datasets' GQI 2 were scored by different GQI versions ({values}): their scores are of "
                       "different definitions and are not compared.",
        "measures_version": f"The datasets' family measures were made by different definitions (measures versions "
                            f"{values}): compare their scores with care.",
        "anchors": f"The datasets' GQI 2 were scored with different anchors ({values}): compare their scores with "
                   "care.",
        "custom_settings": f"The datasets' custom GQI 2 were made with {values} different settings: the "
                           "standard GQI 2 is compared.",
        "without_gqi2": f"{values} dataset(s) have no GQI 2 in the attempt shown: they are left out of the "
                        "comparison.",
    }
    return sentences.get(difference.code, f"The datasets differ in {difference.code} ({values}).")
