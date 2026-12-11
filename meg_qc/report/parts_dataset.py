"""The dataset report's parts (M3.3c2), as data: :func:`dataset_parts` makes them with the part maker of
:mod:`meg_qc.report.parts`, which holds them with the parts of every other level (one definition, ``PARTS``: ids,
labels, one-sentence descriptions, families, views, explanations and what each reads). Nothing here imports MEEGqc.
"""
from __future__ import annotations

from typing import Callable, Sequence


def dataset_parts(p: Callable, family_keys: Sequence[str]) -> list:
    """The dataset report's parts (:mod:`meg_qc.report.dataset`), in menu order: ``p`` makes a part (parts.py's
    ``_p``), ``family_keys`` the measure families in their order."""
    d = "dataset"
    recs = ("dataset_recordings", "recording_summary")
    parts = [
        p(f"{d}.about.dataset", "The dataset",
           "The subjects, recordings, tasks, channel types and systems, the MEEGqc versions and settings the "
           "recordings were computed with, every recording, and how the calculation read each one (the channel "
           "types it gave, the projectors, the head localization's signal, the typical amplitudes).",
           role="context", views=("about-dataset", "about-recordings", "about-read"),
           reads=recs + ("dataset_summary_index", "simple_metrics", "report_texts")),
        p(f"{d}.about.settings", "Settings",
           "The settings the calculation used, by section, each with its default and description, and every GQI "
           "attempt's settings.",
           role="context", views=("about-settings",), reads=("used_settings", "gqi_settings")),
        p(f"{d}.about.columns", "Columns of the GQI tables",
           "Which columns of each GQI attempt's table hold a value, and in how many recordings.",
           role="gqi", attempt=True, views=("about-columns",), reads=("gqi_table",)),
        p(f"{d}.about.sources", "Sources", "The files of the calculation this report read.",
           role="context", views=("about-sources",)),
        p(f"{d}.about.information", "Report information",
           "When and how this report was built: the MEEGqc versions of the calculation and of the report, the "
           "commands and the report options.",
           role="context", required=True, views=("about-info", "about-options"), reads=("run_log",)),
        p(f"{d}.overview.facts", "In short",
           "Is the dataset fine: its subjects, recordings and tasks, the quality metrics computed and what the "
           "thresholds flag, in a few sentences and key numbers.",
           role="context", views=("ov-short", "ov-facts"), reads=recs + ("simple_metrics",)),
        p(f"{d}.overview.summary_strip", "Each quality metric, one dot per recording",
           "Every quality metric's value of each recording, by task: STD, PtP, the mains share of the spectrum, "
           "the aperiodic exponent, the correlation with the heartbeats and the blinks, the muscle score and "
           "head motion.",
           views=("ov-strip",), explanations=("dataset_summary_strip",), reads=recs),
        p(f"{d}.overview.gqi", "Quality index",
           "The Global Quality Index of every recording by task, in every attempt found.",
           role="gqi", family="gqi", attempt=True, views=("ov-gqi",), explanations=("dataset_gqi",),
           reads=("gqi_table",)),
        p(f"{d}.overview.guide", "How to read this report",
           "What each page of the report holds and how to move through it.", role="context", views=("ov-guide",)),
        p(f"{d}.findings.ranking", "Ranking",
           "The subjects ranked by the GQI (with QC on), or by any quality metric or flag, each with its highest "
           "recording, its mean and median.",
           views=("fd-ranking",), reads=recs + ("gqi_table", "simple_metrics")),
        p(f"{d}.findings.recording_map", "Recordings by quality metric",
           "Every recording (or subject) by every quality metric, each as a robust z score; with QC on, by "
           "what the thresholds flag too.",
           views=("fd-map",), explanations=("dataset_recording_map",), reads=recs + ("simple_metrics",)),
        p(f"{d}.findings.epoch_profiles", "Epoch profiles that stand out",
           "The epochs of the recordings with the highest upper-tail STD or PtP: the median and the spread of "
           "their channels in every epoch.",
           views=("fd-epochs",), explanations=("dataset_epoch_profiles",), reads=("epoch_summary",)),
        p(f"{d}.findings.across_tasks", "Across tasks",
           "Each subject's value in each task, with the subjects' median, by quality metric (and by flag with QC on); "
           "with two tasks or more.",
           views=("fd-tasks",), explanations=("dataset_across_tasks",), reads=recs + ("simple_metrics",)),
    ]
    for key in family_keys:
        if key != "events":
            parts += _family_parts(p, key)
    parts.append(p(f"{d}.gqi.values", "The GQI, its penalties and what it scored",
                    "The GQI of every recording by task, the points each part took away and the quality metrics it "
                    "scored, in every attempt found, and every attempt's table.",
                    role="gqi", attempt=True, views=("gqi-dist", "gqi-table"), explanations=("dataset_gqi_values",),
                    reads=("gqi_table", "gqi_settings")))
    return parts


#: What a dataset family entry shows: (its maps' value, its distribution's words).
_WORDS = {
    "std": ("the median STD over the epochs of each channel", "STD"),
    "ptp": ("the upper tail (95th percentile) of each channel's PtP over the epochs", "PtP"),
    "drift": ("each channel's drift size", "the drift"),
    "psd": ("each channel's mains share of its amplitude spectrum", "the mains share of the spectrum"),
    "ecg": ("each channel's correlation with the heartbeats (|r|)", "the correlation with the heartbeats"),
    "eog": ("each channel's correlation with the blinks (|r|)", "the correlation with the blinks"),
    "muscle": ("", "the muscle score"),
    "head": ("", "head motion"),
}
#: What each family's flags are (the dataset and multi-dataset parts' words).
FLAG_TEXT = {
    "std": "the shares of noisy and flat channels and epochs by STD",
    "ptp": "the shares of noisy and flat channels and epochs by PtP",
    "drift": "the share of drifting channels",
    "psd": "the share of the average spectrum in the noise peaks the calculation found",
    "ecg": "the share of channels following the heartbeats closely",
    "eog": "the share of channels following the blinks closely",
    "muscle": "the muscle events and their rate per minute",
    "head": "the share of seconds above the framewise displacement threshold",
}


#: What a family's parts read where it is not what the dataset summaries hold (the drift: each recording's own
#: Drift table and simple metrics, which the summaries do not gather): (the map's, the distribution's, the numbers').
_READS = {"drift": (("drift_per_channel", "digitization", "channel_table"), ("simple_metrics", "drift_per_channel"),
                    ("simple_metrics",))}


def _family_parts(p: Callable, key: str) -> list:
    """A measure family's parts of the dataset report."""
    e = f"dataset.{key}"
    on_head, words = _WORDS[key]
    recs = ("dataset_recordings", "recording_summary")
    map_reads, dist_reads, number_reads = _READS.get(key, (("dataset_channels", "digitization", "channel_table"),
                                                           recs + ("channel_summary", "epoch_summary"), recs))
    out = []
    if key == "ecg" or key == "eog":
        out.append(p(f"{e}.provenance", "Where the references came from",
                      "How many recordings used a recorded channel, a reconstructed reference or a plugin's.",
                      role="context", family=key, views=(f"{key}-prov",), reads=recs))
    if on_head:
        out.append(p(f"{e}.map", "On the head",
                      f"The dataset's mean over its recordings of {on_head}, on the head, by task: 3-D, a 2-D map "
                      "and boxes by brain area.",
                      views=(f"{key}-map",), explanations=(f"dataset_{key}_map",), reads=map_reads))
    if key == "muscle":
        out.append(p(f"{e}.envelope", "Over the recording",
                      "Each second's highest muscle z score over the recordings of each task: the median and the "
                      "bands of the middle 50 and 90 %.",
                      views=("muscle-env",), explanations=("dataset_muscle_envelope",),
                      reads=("dataset_muscle_profile",)))
    if key == "psd":
        out.append(p(f"{e}.profile", "Spectrum profile",
                      "The recordings' amplitude spectra by task: the median and the bands of the middle 50 and 90 %.",
                      views=("psd-profile",), explanations=("dataset_psd_profile",), reads=("psd_profile",)))
    out.append(p(f"{e}.distribution", "Distribution",
                  f"{words[0].upper() + words[1:]} of every recording (and, where stored, every channel and epoch) by "
                  "task, as a box, violin, histogram, density or cumulative distribution, raw or normalized; beside "
                  "it, the recordings without a value, with what the calculation noted of each.",
                  views=(f"{key}-dist", f"{key}-unmeasured"), explanations=(f"dataset_{key}_distribution",),
                  reads=dist_reads + ("report_texts",)))
    if key in ("std", "ptp"):
        out.append(p(f"{e}.channel_epoch_map", "Channel x epoch map",
                      "Every channel in every epoch, the median, mean or upper tail over the task's recordings, with "
                      "the profiles along the top and the right.",
                      views=(f"{key}-cem",), explanations=("dataset_channel_epoch_map",), reads=("dataset_matrix",)))
    if key == "psd":
        out += [
            p(f"{e}.aperiodic_fit", "Aperiodic slope",
               "The recordings' power spectra in log-log axes by task, with the line of their median aperiodic fit.",
               views=("psd-loglog",), explanations=("dataset_aperiodic_fit",), reads=("psd_profile",)),
            p(f"{e}.aperiodic_map", "Aperiodic exponent on the head",
               "The dataset's mean aperiodic exponent of each channel, on the head, by task.",
               views=("psd-apmap",), explanations=("dataset_aperiodic_map",), reads=("dataset_channels",)),
            p(f"{e}.aperiodic_distribution", "Aperiodic exponent",
               "The aperiodic exponent of every recording and channel by task, in five forms.",
               views=("psd-apdist",), explanations=("dataset_aperiodic_distribution",),
               reads=recs + ("channel_summary",)),
        ]
    if key not in ("head", "drift"):
        out.append(p(f"{e}.fingerprint", "Fingerprint",
                      "Each recording's central value against its upper tail, colored by subject.",
                      views=(f"{key}-fp",), explanations=("dataset_fingerprint",), reads=recs))
    out.append(p(f"{e}.flags", "What the thresholds flag",
                  f"{FLAG_TEXT[key][0].upper() + FLAG_TEXT[key][1:]} of every recording, by task.",
                  role="flag", views=(f"{key}-flags",), explanations=("dataset_flags",),
                  reads=("simple_metrics", "recording_summary")))
    out.append(p(f"{e}.numbers", "QC results",
                  f"Each task's recordings: {words}'s median and spread and the recording furthest from it.",
                  role="flag", family=key, views=(f"{key}-numbers",), reads=number_reads))
    return out


__all__ = ["FLAG_TEXT", "dataset_parts"]
