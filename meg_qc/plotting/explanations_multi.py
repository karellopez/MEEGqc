"""The multi-dataset report's explanations (M3.3c3), as data: :func:`multi_explanations` makes them with the helper
and the texts :mod:`meg_qc.plotting.explanations` shares, which holds them with every other explanation (one
registry, ``EXPLANATIONS``; the documentation reads them there). Nothing here imports MEEGqc.
"""
from __future__ import annotations

from typing import Callable


def multi_explanations(make: Callable, shared: dict) -> tuple:
    """The multi-dataset level's explanations, in the order the documentation lists them. ``make(id, shows, read,
    problem, settings, *computed_by)`` makes one of the multi-dataset level; ``shared`` holds the texts every level
    uses: "fig" (the figure modules' path)."""
    fig = shared["fig"]
    m = "meg_qc.report."
    groups_read = ("Each dataset is a box or a violin in its own color, and All datasets pools every recording; with "
                   "many groups each lies in a row of its own, named on the left. The Groups buttons above the figure "
                   "split each dataset by task; under it the statistic, the form (box, violin, histogram, density, "
                   "cumulative) and raw or normalized values (each group's median subtracted and divided by its "
                   "interquartile range, so the shapes compare).")
    dist_of = (m + "multi_measures.MeasurePages", fig + "groups.distribution", m + "dataset_measures.recording_sets")
    settings_all = ("Each dataset's own settings ([Filtering] l_freq, [Filtering] h_freq and [Epoching] "
                    "epoch_tmax among them, About this report, Settings): datasets computed with different "
                    "settings compare less well.")
    gqi_weights = ("The GQI's weights ([GlobalQualityIndex] bad_ch_weight, correlation_weight, muscle_weight and "
                   "psd_noise_weight) and [GlobalQualityIndex] correlation_threshold, as each dataset's attempt used "
                   "them.")
    return (
        make(
            "multi_datasets",
            "One row per dataset compared: its recordings, subjects, tasks, channel types and systems, and the median "
            "of its recordings' Global Quality Index (GQI) in the attempt the report shows of it, with its band and "
            "that attempt's name.",
            "Each dataset's name links to its own report (or gives the command that builds it). The GQI column is a "
            "median (half of the dataset's recordings lie above it): a few very poor recordings move it less than "
            "they move the dataset's mean, which the dataset means below draw with QC on.",
            "A dataset with far fewer recordings, other channel types or another system than the others compares "
            "less directly; a low median GQI says most of its recordings lost points, and its own report says which.",
            gqi_weights, m + "multi_overview.OverviewPages"),
        make(
            "multi_dataset_means",
            "One row per dataset: a dot at the mean of its recordings' value of a quality metric (the mean standard "
            "deviation (STD) and peak-to-peak amplitude (PtP) of their channels, the mains share of the spectrum, the "
            "aperiodic exponent, the correlation with the heartbeats and the blinks, the muscle score, head motion) "
            "and a bar over the middle half of its recordings.",
            "The datasets keep the order they were given, the first at the top, each dot in its dataset's color; "
            "hover over a dot for the dataset, its mean, its middle half and how many recordings it holds. A long "
            "bar is a dataset whose recordings differ from one another.",
            "A dataset whose dot sits far from the others, or whose bar is much longer, recorded or computed "
            "differently: its own report says which recordings make it.",
            settings_all,
            m + "multi_overview.OverviewPages", fig + "datasets.dataset_means"),
        make(
            "multi_dataset_means_qc",
            "One row per dataset: a dot at the mean of its recordings' Global Quality Index (GQI), in the attempt the "
            "report shows of the dataset, or of a share the thresholds flag (noisy channels by standard deviation "
            "(STD), drifting channels, channels following the heartbeats or the blinks, muscle events per minute), "
            "and a bar over the middle half of its recordings.",
            "The datasets keep the order they were given, the first at the top; hover over a dot for the dataset, its "
            "mean, its middle half and its recordings. QC off hides these cards.",
            "A dataset with a much lower GQI or a much larger share flagged than the others has more recordings to "
            "look at, or was computed with other thresholds (About this report, Settings).",
            "[STD] std_lvl, [Drift] drift_lvl, [GlobalQualityIndex] correlation_threshold and the GQI's weights "
            "([GlobalQualityIndex] bad_ch_weight, correlation_weight, muscle_weight, psd_noise_weight), as each "
            "dataset's calculation and attempt used them.",
            m + "multi_overview.OverviewPages", fig + "datasets.dataset_means"),
        make(
            "multi_pooled_sample",
            "One value of every recording of every dataset for a quality metric: a group per dataset and every "
            "recording pooled, a dot per recording in its dataset's color.",
            groups_read,
            "A recording far from every other, or a dataset whose recordings all sit apart from the pooled ones, is "
            "the first to open in its dataset's report.",
            settings_all, m + "multi_overview.OverviewPages", *dist_of[1:]),
        make(
            "multi_pooled_sample_qc",
            "What the thresholds flag in every recording of every dataset, and its Global Quality Index (GQI) in the "
            "attempt shown of its dataset: a group per dataset and every recording pooled, a dot per recording.",
            groups_read,
            "A dataset where many recordings have a large share flagged, or a low GQI, holds the recordings to look at "
            "first; the same recordings flagged across several quality metrics point to the recording, not the "
            "threshold.",
            "[STD] std_lvl, [Drift] drift_lvl, [GlobalQualityIndex] correlation_threshold and [Muscle] "
            "threshold_muscle, as each dataset's calculation used them.",
            m + "multi_overview.OverviewPages", *dist_of[1:]),
        make(
            "multi_distribution",
            "A quality metric's values with the datasets as groups (or the datasets and their tasks): one value per "
            "recording, or where the summaries keep them every channel and every epoch of every recording.",
            groups_read + " The buttons above choose the values: per recording, per channel or per epoch.",
            "A dataset whose box sits apart from the others, or is much wider, differs as a whole; a few far dots "
            "inside an otherwise ordinary dataset are its recordings to open in its own report.",
            settings_all, *dist_of),
        make(
            "multi_aperiodic_distribution",
            "The aperiodic exponent, the slope of the straight line through log power against log frequency, with the "
            "datasets as groups: of each recording's average power spectrum, the median of its channels', and every "
            "channel's.",
            groups_read,
            "A dataset with a markedly steeper or flatter slope than the others was recorded or filtered differently "
            "(or holds a different population); a few channels far from their dataset's are the ones to check.",
            "[PSD] slope_freq_min and [PSD] slope_freq_max (the range fitted) and [Filtering] l_freq and [Filtering] "
            "h_freq, as each dataset's calculation used them.",
            m + "multi_measures.MeasurePages", fig + "groups.distribution"),
        make(
            "multi_fingerprint",
            "One point per recording of every dataset: its central value (the median of its channels) against its "
            "upper tail, in its dataset's color and symbol.",
            "Points along the diagonal have channels that agree; a point high above the others has a few channels "
            "far above its own middle. The legend names the datasets when they are few; the hover always does.",
            "A dataset's cloud apart from the others differs as a whole; a lone point high on the upper-tail axis is a "
            "recording with a few channels to open in its dataset's report.",
            settings_all, m + "multi_measures.MeasurePages", fig + "groups.fingerprint"),
        make(
            "multi_flags",
            "What the thresholds flag in every recording of every dataset, the datasets (or the datasets and their "
            "tasks) as groups: the shares of noisy and flat channels and epochs, of drifting channels, of channels "
            "following the heartbeats or the blinks, the noise in the spectrum, the muscle events and the seconds of "
            "head motion above the threshold.",
            groups_read + " The Flag buttons choose the share.",
            "A dataset where many recordings have a large share flagged has more recordings to look at, or was "
            "computed with stricter thresholds than the others.",
            "[STD] std_lvl, [PTP_manual] ptp_thresh_lvl, [Drift] drift_lvl, [GlobalQualityIndex] "
            "correlation_threshold and [Muscle] threshold_muscle, as each dataset's calculation used them.",
            m + "multi_measures.MeasurePages", fig + "groups.distribution",
            m + "dataset_reading.flags_of"),
        make(
            "multi_numbers",
            "For each dataset, the recordings of the quality metric the card names: how many, the median of their "
            "values, their middle half (from the 25th to the 75th percentile), the recording furthest from the "
            "median with its value, and the median of the share the thresholds flag in them.",
            "Every number is over the dataset's recordings, each counted once whatever its length: the median is "
            "its typical recording and the middle half how far its recordings spread, the box the distribution above "
            "draws for it.",
            "A dataset whose median or middle half sits apart from the others', or whose furthest recording lies far "
            "outside its middle half, holds the recordings to open in its own report.",
            "[STD] std_lvl, [PTP_manual] ptp_thresh_lvl, [Drift] drift_lvl, [GlobalQualityIndex] "
            "correlation_threshold and [Muscle] threshold_muscle (the shares flagged), as each dataset's calculation "
            "used them.",
            m + "multi_measures.MeasurePages", m + "multi_measures._numbers_row"),
        make(
            "multi_gqi_values",
            "The Global Quality Index (GQI) of every recording of every dataset, each dataset in the attempt the "
            "report shows of it, with the points each part took away and the quality metrics it scored.",
            groups_read + " The Value buttons choose the GQI, a part's points or a scored quality metric.",
            "A dataset whose GQI sits well below the others, or loses its points to one part, holds the recordings to "
            "open first; datasets scored by attempts with other settings compare less well.",
            gqi_weights, m + "multi_measures.MeasurePages", fig + "groups.distribution",
            "meg_qc.calculation.metrics.summary_report_GQI.create_summary_report"),
        make(
            "multi_gqi_table",
            "For each dataset, the Global Quality Index (GQI) attempt the report shows, how many of its recordings "
            "have a GQI, the median of their GQI with its band, and the median of the points each part of the GQI "
            "took away from them.",
            "The GQI and the points lost are medians over the dataset's recordings (half of them lie above each), "
            "so a few outlying recordings hardly move them. Medians do not add up: the medians of the points each "
            "part took away need not sum to 100 less the median GQI.",
            "A dataset with a low median GQI, or one part taking most of its points, holds recordings that part "
            "flags: its own report's Quality index shows which.",
            gqi_weights, m + "multi_measures.MeasurePages",
            "meg_qc.calculation.metrics.summary_report_GQI.create_summary_report"),
    )


__all__ = ["multi_explanations"]
