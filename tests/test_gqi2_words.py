"""GQI 2's words (meg_qc.gqi2_words), every name and sentence word for word:
the three report levels show these, so a change to one is a change the test
names. Plain words, US spelling, never "noisy" for a channel whose cause is
not known (plan 9.6b)."""
from __future__ import annotations

import re

import pytest

from meg_qc import gqi2_words as W
from meg_qc.calculation.gqi2 import definitions as D
from meg_qc.gqi2_reading import Absence, Anchor, AnchorsOrigin, Difference, ShownGqi


def test_the_names_are_gqi2_s_definitions():
    assert W.FAMILY_NAMES is D.FAMILY_NAMES and W.GROUP_NAMES is D.GROUP_NAMES and W.UNITS is D.UNITS
    assert W.FAMILY_NAMES == {"channels": "Channels", "segments": "Segments", "line_noise": "Line noise",
                              "cardiac": "Cardiac", "ocular": "Ocular", "muscle": "Muscle",
                              "head_motion": "Head motion"}
    assert W.GROUP_NAMES == {"signal_integrity": "Signal integrity",
                             "physiological_artifacts": "Physiological artifacts"}
    assert W.GROUP_FAMILIES == {"signal_integrity": "Channels, Segments and Line noise",
                                "physiological_artifacts": "Cardiac, Ocular, Muscle and Head motion"}
    assert W.group_names(["muscle"]) == "Muscle" and W.group_names(["muscle", "ocular"]) == "Muscle and Ocular"
    assert W.group_names(["channels", "segments", "line_noise"]) == "Channels, Segments and Line noise"


def test_what_each_family_measures():
    assert W.FAMILY_MEASURES == {
        "channels": "The percent of channels that are flat (their robust amplitude as recorded below the floor of "
                    "what they measure, or their samples repeating the previous one more than half of the time) or "
                    "unusually variable (their robust amplitude far above that of the other channels of their "
                    "type).",
        "segments": "The percent of the recording's time lost: its segments ([GlobalQualityIndex] segment_length "
                    "seconds) with a jump, a stuck or saturated stretch, or many channels of a type unusually "
                    "variable or flat at once.",
        "line_noise": "How far the line frequency, its harmonics and the environmental frequencies the settings list "
                      "stand above each channel's own background, in dB, per channel and piece of the recording: the "
                      "typical level (the median) and the extent (the percent of channel-pieces above "
                      "[GlobalQualityIndex] line_noise_threshold_db).",
        "cardiac": "The percent of each channel's variance (5 to 35 Hz) that the average heartbeat explains, repeated "
                   "at every heartbeat of the ECG reference, less the same at random times: the median channel.",
        "ocular": "The percent of each channel's variance (1 to 10 Hz) that the average blink explains, repeated at "
                  "every blink of the EOG reference, less the same at random times: the median channel; and the "
                  "percent of time in blinks.",
        "muscle": "The percent of time in muscle events: stretches where the high-frequency muscle z-score is above "
                  "[Muscle] threshold_muscle.",
        "head_motion": "The percent of time the head was farther than [Head_movement] displacement_threshold_mm from "
                       "where it started, from the head localization coils (MEG only).",
    }


def test_the_groups_the_measures_and_their_units():
    assert W.GROUP_DESCRIPTIONS == {
        "signal_integrity": "Flat or unusually variable channels, segments with jumps, saturation or widespread high "
                            "variability, and power-line interference (the line frequency and its harmonics). It "
                            "says what the signal shows, not why: an unusually variable channel may be a broken "
                            "sensor, a device nearby or the participant.",
        "physiological_artifacts": "Heart and eye artifacts (time-locked to a recorded or reconstructed ECG or EOG), "
                                   "muscle-like bursts of high-frequency activity and head motion (MEG, from the "
                                   "head localization coils). Each can be attributed: its reference or its signature "
                                   "names the source.",
    }
    assert W.GROUPS_EXPLANATION == ("The two groups, Signal integrity and Physiological artifacts, are the same mean "
                                    "over their own families. They are extra information: the whole score is the "
                                    "one compared.")
    assert W.MEASURE_NAMES == {"channels": "Channels flat or unusually variable", "segments": "Time lost",
                               "line_noise": "Line noise level", "line_noise_extent": "Line noise extent",
                               "cardiac": "Variance from heartbeats", "ocular": "Variance from blinks",
                               "muscle": "Time in muscle events", "head_motion": "Time with the head moved"}
    assert set(W.MEASURE_NAMES) == set(D.MEASURES)
    assert W.UNIT_SYMBOLS == {"channels": "%", "segments": "%", "line_noise": "dB", "line_noise_extent": "%",
                              "cardiac": "%", "ocular": "%", "muscle": "%", "head_motion": "%"}
    assert W.amount(2.15893, "line_noise") == "2.16 dB" and W.amount(20.0, "channels") == "20 %"
    assert W.amount(0.0, "muscle") == "0 %" and W.amount(None, "segments") == "n/a"


def test_the_statuses():
    assert W.STATUS_NAMES == {"measured": "Measured", "missing": "Missing", "left_out": "Left out",
                              "not_applicable": "Not applicable"}
    assert set(W.STATUS_NAMES) == set(D.STATUSES) == set(W.STATUS_MEANINGS)
    assert W.STATUS_MEANINGS == {
        "measured": "Measured: scored between its anchors.",
        "missing": "Missing: the family applies to the recording but was not measured. It is never scored as "
                   "perfect: it takes its typical score on the calibration recordings, and the GQI 2 gets a range.",
        "left_out": "Left out: measured from a reconstructed or plugin reference, which the settings leave out "
                    "([GlobalQualityIndex] exclude_synthetic_references). It counts as missing.",
        "not_applicable": "Not applicable: not part of GQI 2 for this modality (head motion on EEG). It is neither "
                          "scored nor missing.",
    }
    assert W.status_sentence("ocular", "measured") == "Ocular: measured."
    assert (W.status_sentence("ocular", "missing", "no EOG channel carries blinks: the peaks found on the EOG are "
                                                   "not blinks")
            == "Ocular: missing (no EOG channel carries blinks: the peaks found on the EOG are not blinks).")
    assert W.status_sentence("head_motion", "missing", " No coils. ") == "Head motion: missing (No coils)."
    assert W.status_sentence("cardiac", "left_out") == "Cardiac: left out."
    assert W.status_sentence("muscle", "odd") == "Muscle: odd."


def test_the_anchors_the_headline_and_the_usable_data():
    assert W.ANCHORS_MEANING == ("Each measure is scored from 1 to 100 between two anchors in its own unit, along a "
                                 "straight line: 100 at its good anchor or better, 1 at its bad anchor or worse. A "
                                 "family of two measures (Line noise: its level and its extent) scores their "
                                 "geometric mean.")
    assert W.HEADLINE == ("GQI 2 is the weighted geometric mean of the family scores (equal weights by default): "
                          "close to their average when the families score alike, while one collapsed family drags "
                          "it down. A family that applies but was not measured takes its typical score on the "
                          "calibration recordings, and the range is GQI 2 with each such family at the 5th and at "
                          "the 95th percentile of those scores: two recordings differ only when their ranges do not "
                          "overlap.")
    assert W.USABLE_NAME == "Usable data"
    assert W.USABLE_MEANING == ("The percent of time and of channels free of every problem found that costs data: "
                                "segments lost, muscle events, blinks, the head farther than its threshold; channels "
                                "flat or unusually variable. Line noise is not among them: a notch filter removes it "
                                "without losing time or channels.")
    assert W.SEGMENT_REASONS == {"jump": "a jump", "stuck": "a stuck or saturated stretch",
                                 "variable": "many channels unusually variable at once",
                                 "flat": "many channels flat at once"}
    assert W.CHANNEL_KINDS == {"flat": "Flat", "stuck": "Stuck (samples repeating)",
                               "unusually_variable": "Unusually variable"}
    assert W.NOT_COUNTED == ("The head localization (cHPI) frequencies and the spectrum's other peaks, such as brain "
                             "rhythms, are reported, not counted.")
    assert (W.STANDARD_NAME, W.CUSTOM_NAME) == ("Standard GQI 2", "Custom GQI 2")


def test_an_anchor_says_what_each_end_means_or_that_the_settings_set_it():
    anchor = Anchor("segments", 0.0, 20.0, "the corpus' best tenth (its 10th percentile)", "a fifth of the time lost")
    assert W.anchor_sentence(anchor) == ("Time lost. Good 0 percent of time: the corpus' best tenth (its 10th "
                                         "percentile); bad 20 percent of time: a fifth of the time lost.")
    custom = Anchor("line_noise", 2.15893, 12.5, "the corpus' best tenth", "30 dB", ("bad",))
    assert W.anchor_sentence(custom) == ("Line noise level. Good 2.16 dB above the background: the corpus' best "
                                         "tenth; bad 12.5 dB above the background: set in the settings "
                                         "([GlobalQualityIndex] bad_line_noise).")
    both = Anchor("cardiac", 1.0, None, "", "", ("good", "bad"))
    assert W.anchor_sentence(both) == ("Variance from heartbeats. Good 1 percent of variance: set in the settings "
                                       "([GlobalQualityIndex] good_cardiac); bad n/a percent of variance: set in the "
                                       "settings ([GlobalQualityIndex] bad_cardiac).")
    bare = Anchor("muscle", 0.0, 20.0)
    assert W.anchor_sentence(bare) == "Time in muscle events. Good 0 percent of time; bad 20 percent of time."


def test_a_custom_score_says_what_made_it_and_that_the_standard_is_beside_it():
    assert W.custom_reason("weights other than equal") == ("family weights other than equal ([GlobalQualityIndex] "
                                                           "weight_<family>)")
    assert W.custom_reason("missing = ignore") == ("a missing family left out of the score instead of taking its "
                                                   "typical score ([GlobalQualityIndex] missing = ignore)")
    assert W.custom_reason("exclude_synthetic_references") == ("reconstructed and plugin ECG and EOG references "
                                                               "left out ([GlobalQualityIndex] "
                                                               "exclude_synthetic_references)")
    assert W.custom_reason("good_line_noise_extent") == ("the good anchor of line noise extent set in the settings "
                                                         "([GlobalQualityIndex] good_line_noise_extent)")
    assert W.custom_reason("bad_cardiac") == ("the bad anchor of variance from heartbeats set in the settings "
                                              "([GlobalQualityIndex] bad_cardiac)")
    assert W.custom_reason("good_nothing") == "good_nothing" and W.custom_reason("other") == "other"
    assert W.custom_sentence(["missing = ignore", "bad_muscle"]) == (
        "Custom GQI 2: scored with settings other than the standard ones: a missing family left out of the score "
        "instead of taking its typical score ([GlobalQualityIndex] missing = ignore); the bad anchor of time in "
        "muscle events set in the settings ([GlobalQualityIndex] bad_muscle). The standard GQI 2, the one every "
        "dataset is compared by, is shown beside it.")


def test_the_provisional_notice():
    origin = AnchorsOrigin(True, "light", ("a", "b", "c"), (("eeg", 35), ("meg", 32)), "1.2.0", "2026-12-10")
    assert W.provisional_sentence(origin) == (
        "Provisional anchors: they are not final. They were calibrated on 32 MEG and 35 EEG recordings of 3 "
        "datasets by MEEGqc 1.2.0 on 2026-12-10. The final anchors come from the full calibration, and the scores "
        "will move when they do.")
    meg_only = AnchorsOrigin(True, recordings=(("meg", 5),), datasets=("a",))
    assert W.provisional_sentence(meg_only) == (
        "Provisional anchors: they are not final. They were calibrated on 5 MEG recordings of 1 dataset. The final "
        "anchors come from the full calibration, and the scores will move when they do.")
    undated = AnchorsOrigin(True, recordings=(("meg", 5),), datasets=("a", "b"), meegqc_version="1.2.0")
    assert W.provisional_sentence(undated) == (
        "Provisional anchors: they are not final. They were calibrated on 5 MEG recordings of 2 datasets. The final "
        "anchors come from the full calibration, and the scores will move when they do.")
    assert W.provisional_sentence(AnchorsOrigin(True)) == (
        "Provisional anchors: they are not final. The final anchors come from the full calibration, and the scores "
        "will move when they do.")
    assert W.provisional_sentence(AnchorsOrigin(False, recordings=(("meg", 5),))) == ""
    assert W.provisional_sentence(None) == ""


def test_which_gqi_an_attempt_shows():
    assert W.shown_sentence(ShownGqi(3)) == ("Attempt 3 shows GQI 1 as the GQI, GQI 2 beside it: its settings name "
                                             "no version (as every attempt of MEEGqc 1.2.0 and earlier).")
    assert W.shown_sentence(ShownGqi(2, 1, "1", "x.ini")) == ("Attempt 2 shows GQI 1 as the GQI, GQI 2 beside it "
                                                              "([GlobalQualityIndex] version = 1).")
    assert W.shown_sentence(ShownGqi(2, 2, "2", "x.ini")) == ("Attempt 2 shows GQI 2 as the GQI, GQI 1 beside it "
                                                              "([GlobalQualityIndex] version = 2).")
    assert W.shown_sentence(ShownGqi(4, 1, "7", "x.ini", False)) == ("Attempt 4 shows GQI 1 as the GQI: its settings "
                                                                     "name version 7, which this MEEGqc does not "
                                                                     "know.")


@pytest.mark.parametrize("absence, modality, said", [
    (Absence("no_family_measures"), "", "No GQI 2 family measures: the recording was computed before GQI 2 (by "
     "MEEGqc 1.2.0 or earlier). Computing it again with this version stores them, and the next GQI attempt scores "
     "them."),
    (Absence("unreadable", "x.json: ValueError: torn"), "", "GQI 2's file could not be read (x.json: ValueError: "
     "torn)."),
    (Absence("no_attempt"), "", "No GQI attempt yet: a calculation makes one, and the globalqualityindex command "
     "makes another from the stored measures."),
    (Absence("attempt_not_found", "5", (1, 2)), "", "GQI attempt 5 is not there; the attempts found: 1, 2."),
    (Absence("attempt_not_found", "5"), "", "GQI attempt 5 is not there; the attempts found: none."),
    (Absence("attempt_before_gqi2", "1"), "", "Attempt 1 has no GQI 2: it was made before GQI 2 (by MEEGqc 1.2.0 or "
     "earlier). A new attempt (the globalqualityindex command) scores GQI 2 from the family measures the "
     "recordings have."),
    (Absence("not_scored", "2"), "", "Attempt 2 has no GQI 2 of this recording: the recording had no family "
     "measures when the attempt was made."),
    (Absence("no_table", "2"), "eeg", "Attempt 2 has no GQI 2 table of the EEG recordings: none of them had family "
     "measures when the attempt was made."),
    (Absence("no_table", "2"), "", "Attempt 2 has no GQI 2 table of these recordings: none of them had family "
     "measures when the attempt was made."),
    (Absence("odd", "x"), "", "No GQI 2 (odd: x)."),
    (Absence("odd"), "", "No GQI 2 (odd)."),
])
def test_every_absence_is_said(absence, modality, said):
    assert W.absence_sentence(absence, modality) == said
    if not modality:
        assert W.absence_sentence(absence) == said


@pytest.mark.parametrize("difference, said", [
    (Difference("gqi_version", ("2", "3")), "The datasets' GQI 2 were scored by different GQI versions (2, 3): their "
     "scores are of different definitions and are not compared."),
    (Difference("measures_version", ("1", "2")), "The datasets' family measures were made by different definitions "
     "(measures versions 1, 2): compare their scores with care."),
    (Difference("anchors", ("final, MEEGqc 1.3.0, 2027-01-10", "provisional, MEEGqc 1.2.0, 2026-12-10")),
     "The datasets' GQI 2 were scored with different anchors (final, MEEGqc 1.3.0, 2027-01-10, provisional, MEEGqc "
     "1.2.0, 2026-12-10): compare their scores with care."),
    (Difference("custom_settings", ("2",)), "The datasets' custom GQI 2 were made with 2 different settings: the "
     "standard GQI 2 is compared."),
    (Difference("without_gqi2", ("1",)), "1 dataset(s) have no GQI 2 in the attempt shown: they are left out of the "
     "comparison."),
    (Difference("odd", ("a",)), "The datasets differ in odd (a)."),
])
def test_every_difference_of_a_comparison_is_said(difference, said):
    assert W.difference_sentence(difference) == said


def test_the_words_never_call_a_channel_noisy_and_spell_the_us_way():
    shown = {k: v for k, v in vars(W).items() if not k.startswith("_") or k == "_CUSTOM_REASONS"}
    texts = [v for v in shown.values() if isinstance(v, str)]
    texts += [t for v in shown.values() if isinstance(v, dict) for t in v.values() if isinstance(t, str)]
    texts += [W.absence_sentence(Absence(code, "1"), "meg") for code in (
        "no_family_measures", "unreadable", "no_attempt", "attempt_not_found", "attempt_before_gqi2", "not_scored",
        "no_table")]
    texts += [W.difference_sentence(Difference(code, ("1",))) for code in (
        "gqi_version", "measures_version", "anchors", "custom_settings", "without_gqi2")]
    joined = " ".join(texts)
    assert len(texts) > 70
    assert "noisy" not in joined.lower()
    # The British spellings, spelled out of parts (codespell reads this file too).
    british = ("arte" + "fact", "behav" + "iour", "colo" + "ur", "normali" + "s", "cent" + "re", "analy" + "se")
    assert not re.search("|".join(british), joined)
    assert "—" not in joined and "–" not in joined
