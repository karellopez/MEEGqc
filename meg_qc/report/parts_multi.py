"""The multi-dataset report's parts (M3.3c3), as data: :func:`multi_parts` makes them with the part maker of
:mod:`meg_qc.report.parts`, which holds them with the parts of every other level (one definition, ``PARTS``: ids,
labels, one-sentence descriptions, families, views, explanations and what each reads). It takes the flags' words from :mod:`meg_qc.report.parts_dataset`; nothing else here imports MEEGqc.

The report compares two datasets or more (REDESIGN 2.5): its own views (the dataset means, the pooled recordings,
each quality metric's distribution with the datasets as groups, the fingerprint by dataset, what the thresholds flag
by dataset and task, where the ECG and EOG references came from, the aperiodic exponent, the GQI by dataset and task,
the datasets with their settings and attempts) and links to each dataset's own report. The ``per_dataset`` parts are
off by default (``--add-parts per_dataset``, or one family's, ``--add-parts std.per_dataset``): they draw the dataset
reports' figures in this report under a dataset switch, which makes it one self-contained file.
"""
from __future__ import annotations

from typing import Callable, Sequence

from meg_qc.report.parts_dataset import FLAG_TEXT

#: What the multi-dataset report reads of each dataset: its recordings and their summaries.
RECS = ("dataset_recordings", "recording_summary")
#: A family's values as a dataset's distribution words them.
_WORDS = {
    "std": "STD", "ptp": "PtP", "drift": "the drift", "psd": "the mains share of the spectrum",
    "ecg": "the correlation with the heartbeats", "eog": "the correlation with the blinks",
    "muscle": "the muscle score", "head": "head motion"}


#: The opening sentence of each page of the multi-dataset report (its menu labels are every report's).
ENTRY_TEXT = {
    "about": "The datasets compared, each with a link to its own report, the settings each was computed with, the "
             "columns of their GQI tables and how this report was built.",
    "overview": "The datasets side by side and each quality metric's mean in every dataset, with what the thresholds "
                "flag and the GQI when QC is on.",
    "findings": "Every recording of every dataset, each quality metric with the datasets as groups and pooled: the "
                "datasets and the recordings that stand out.",
    "std": "How much the channels vary, over the datasets: every recording, channel and epoch by dataset, with what "
           "the thresholds flag when QC is on.",
    "ptp": "The channels' amplitude from their lowest to their highest peaks, over the datasets, with what the "
           "thresholds flag when QC is on.",
    "drift": "How far the channels' level wanders slowly, over the datasets, with the drifting channels when QC is on.",
    "psd": "The mains share of the spectrum and the aperiodic (1/f) slope over the datasets, with the noise the "
           "calculation found when QC is on.",
    "ecg": "How closely the channels follow the heartbeats, over the datasets, and where each dataset's references "
           "came from.",
    "eog": "How closely the channels follow the blinks and eye movements, over the datasets, and where each dataset's "
           "references came from.",
    "muscle": "Muscle activity over the datasets, with the muscle events when QC is on.",
    "head": "How far the head moved in the helmet over the datasets, with the framewise displacement threshold when QC "
            "is on.",
    "gqi": "The Global Quality Index (GQI) of every recording by dataset, each dataset in the attempt the report shows "
           "of it, and the points each part took away.",
}


def multi_parts(p: Callable, family_keys: Sequence[str]) -> list:
    """The multi-dataset report's parts, in menu order: ``p`` makes a part (parts.py's ``_p``), ``family_keys`` the
    quality metric families in their order."""
    m = "multi"
    parts = [
        p(f"{m}.about.datasets", "The datasets",
          "Every dataset compared: its recordings, subjects, tasks, channel types and systems, the MEEGqc versions "
          "that computed it, the GQI attempt shown and a link to its own report (or the command that builds it), "
          "and how the calculation read its recordings, counted.",
          role="context", views=("about-datasets", "about-read"),
          reads=RECS + ("dataset_summary_index", "simple_metrics", "report_texts")),
        p(f"{m}.about.settings", "Settings",
          "Each dataset's settings as its calculation used them, with its GQI attempts' settings.",
          role="context", views=("about-settings",), reads=("used_settings", "gqi_settings")),
        p(f"{m}.about.columns", "Columns of the GQI tables",
          "Which columns of each dataset's GQI table hold a value, and in how many datasets and recordings.",
          role="gqi", attempt=True, views=("about-columns",), reads=("gqi_table",)),
        p(f"{m}.about.information", "Report information",
          "When and how this report was built: the MEEGqc versions of the calculations and of the report, the "
          "command and the report options.",
          role="context", required=True, views=("about-info", "about-options"), reads=("run_log",)),
        p(f"{m}.overview.datasets", "The datasets",
          "The datasets side by side: recordings, subjects, tasks, channel types, the median GQI of the attempt shown "
          "and a link to each dataset's report.",
          role="context", views=("ov-datasets",), explanations=("multi_datasets",), reads=RECS),
        p(f"{m}.overview.dataset_means", "Dataset means",
          "One dot per dataset for each quality metric, at the mean of its recordings, with the middle half of its "
          "recordings as a bar; with QC on, the GQI and each share the thresholds flag the same way.",
          views=("ov-means",), explanations=("multi_dataset_means", "multi_dataset_means_qc"),
          reads=RECS + ("simple_metrics", "gqi_table")),
        p(f"{m}.overview.guide", "How to read this report",
          "What each page of the report holds and how to move through it.", role="context", views=("ov-guide",)),
        p(f"{m}.overview.per_dataset", "Each dataset's summary strip",
          "Each dataset report's summary strip (every quality metric of every recording, by task), under a dataset "
          "switch.",
          default=False, views=("pd-strip",), explanations=("dataset_summary_strip",), reads=RECS),
        p(f"{m}.findings.pooled_sample", "Every recording of every dataset",
          "Each quality metric of every recording, the datasets side by side and pooled, a dot per recording in its "
          "dataset's color; with QC on, what the thresholds flag the same way.",
          views=("fd-pooled",), explanations=("multi_pooled_sample", "multi_pooled_sample_qc"),
          reads=RECS + ("simple_metrics",)),
    ]
    for key in family_keys:
        if key != "events":
            parts += _family_parts(p, key)
    parts.append(p(f"{m}.gqi.values", "The GQI by dataset and task",
                   "The GQI of every recording by dataset (or dataset and task), the points each part took away and the "
                   "quality metrics it scored, each dataset in the attempt shown, and each dataset's GQI in numbers.",
                   role="gqi", attempt=True, views=("gqi-dist", "gqi-table"),
                   explanations=("multi_gqi_values", "multi_gqi_table"),
                   reads=("gqi_table", "gqi_settings")))
    return parts


def _family_parts(p: Callable, key: str) -> list:
    """A quality metric family's parts of the multi-dataset report."""
    e = f"multi.{key}"
    words = _WORDS[key]
    out = []
    if key in ("ecg", "eog"):
        out.append(p(f"{e}.provenance", "Where the references came from",
                     "For each dataset and all of them pooled: how many recordings used a recorded channel, a "
                     "reconstructed reference or a plugin's (MEGnet's), and how far a plugin's events agreed with the "
                     "recorded ones.",
                     role="context", family=key, views=(f"{key}-prov",), reads=RECS))
    out.append(p(f"{e}.distribution", "Distribution by dataset",
                 f"{words[0].upper() + words[1:]} of every recording (and, where stored, every channel and epoch) with "
                 "the datasets as groups, or the datasets and their tasks, as a box, violin, histogram, density or "
                 "cumulative distribution, raw or normalized; beside it, the recordings without a value, with what "
                 "the calculation noted of each.",
                 views=(f"{key}-dist", f"{key}-unmeasured"), explanations=("multi_distribution",),
                 reads=RECS + ("report_texts",) + (("simple_metrics", "drift_per_channel") if key == "drift" else
                                                   ("channel_summary", "epoch_summary"))))
    if key == "psd":
        out.append(p(f"{e}.aperiodic_distribution", "Aperiodic exponent by dataset",
                     "The aperiodic exponent of every recording (the fit of its average spectrum, its channels' "
                     "median) and of every channel, with the datasets as groups.",
                     views=("psd-apdist",), explanations=("multi_aperiodic_distribution",),
                     reads=RECS + ("channel_summary",)))
    if key not in ("head", "drift"):
        out.append(p(f"{e}.fingerprint", "Fingerprint by dataset",
                     "Each recording's central value against its upper tail, colored by dataset.",
                     views=(f"{key}-fp",), explanations=("multi_fingerprint",), reads=RECS))
    out.append(p(f"{e}.flags", "What the thresholds flag, by dataset",
                 f"{FLAG_TEXT[key][0].upper() + FLAG_TEXT[key][1:]} of every recording, by dataset or by dataset and task.",
                 role="flag", views=(f"{key}-flags",), explanations=("multi_flags",),
                 reads=("simple_metrics", "recording_summary")))
    out.append(p(f"{e}.numbers", "QC results",
                 f"Each dataset's recordings: {words}'s median and spread and the recording furthest from the "
                 "median, and the median of what the thresholds flag in them.",
                 role="flag", family=key, views=(f"{key}-numbers",), explanations=("multi_numbers",),
                 reads=RECS + ("simple_metrics",)))
    out.append(p(f"{e}.per_dataset", "Each dataset's figures",
                 "The dataset reports' figures of this quality metric (its maps, distributions by task, channel x "
                 "epoch maps and flags), drawn in this report under a dataset switch.",
                 family=key, default=False, views=(f"{key}-pd",),
                 reads=RECS + ("dataset_channels", "dataset_matrix", "digitization", "channel_table")))
    return out


__all__ = ["ENTRY_TEXT", "RECS", "multi_parts"]
