"""The dataset report's explanations (M3.3c2), as data: :func:`dataset_explanations` makes them with the helper
and the texts :mod:`meg_qc.plotting.explanations` shares, which holds them with every other explanation (one
registry, ``EXPLANATIONS``; the documentation reads them there). Nothing here imports MEEGqc.
"""
from __future__ import annotations

from typing import Callable


def dataset_explanations(make: Callable, shared: dict) -> tuple:
    """The dataset level's explanations, in the order the documentation lists them. ``make(id, shows, read, problem,
    settings, *computed_by)`` makes one of the dataset level; ``shared`` holds the texts and dotted paths every
    level uses: "fig" (the figure modules' path), "units" (the amplitude units), "std_data" (the data STD and PtP are
    computed on), "psd" (the PSD metric's path), "maps" (the map builders)."""
    fig, units, std_data, psd, maps = (shared[k] for k in ("fig", "units", "std_data", "psd", "maps"))

    ds = "meg_qc.report."
    map_read = ("The 3-D view (where a map opens) shows each MEG sensor at its place on MNE's helmet for the system "
                "with the average head inside it, the value painted over the helmet where the coils are, and for "
                "EEG the average head placed by anatomy with the electrodes (small dark spheres) on its scalp and "
                "the value painted over the scalp where the electrodes are (the Style menu's Color puts it on the "
                "sensors instead, or on both; Head or Helmet hides the surface; Names writes the sensors' names); "
                "the 2-D map interpolates between the sensors and "
                "the boxes put each sensor location in its brain area. The values are the mean over the task's "
                "recordings (over every recording with All tasks), the sensors drawn where one recording of the task "
                "had them. Colors run from blue (lowest) to red (highest) from the 2nd to the 98th percentile; hover "
                "for a channel's name, type, brain area and value.")
    maps_of = (ds + "dataset_measures.MeasurePages", ds + "dataset_measures.MeasurePages",
               "meg_qc.summary_dataset.dataset_channels") + maps
    dist_read = ("A box (or a violin) per task and one for all tasks together: the line is the median, the box the "
                 "middle half of the values, a dot each recording in its group's color (hover for which). The buttons "
                 "above choose the values: one per recording, every channel of every recording, or every epoch; "
                 "under the figure the statistic, the form (box, violin, histogram, density, cumulative) and raw "
                 "or normalized values (each group's median subtracted and divided by its interquartile range, so "
                 "the shapes compare).")
    dist_of = (ds + "dataset_measures.MeasurePages", fig + "groups.distribution",
               "meg_qc.summary_dataset.dataset_recordings")

    def ds_dist(key: str, what: str, problem: str, settings: str, *computed_by: str):
        return make(f"dataset_{key}_distribution", what, dist_read, problem, settings, *(computed_by + dist_of))

    def ds_map(key: str, what: str, problem: str, settings: str, *computed_by: str):
        return make(f"dataset_{key}_map", what, map_read, problem, settings, *(computed_by + maps_of))

    return (
        make(
            "dataset_summary_strip",
            "One value of each recording for a quality metric, by task: the mean standard deviation (STD) and "
            "peak-to-peak amplitude (PtP) of its channels, the share of its spectrum at the mains frequency, the "
            "aperiodic exponent of its average power spectrum, the mean correlation of its channels with the "
            "heartbeats of the electrocardiogram (ECG) and the blinks of the electrooculogram (EOG), its mean muscle "
            "score and, with head positions, its head motion.",
            "A violin and a box per task and one for all tasks (a box alone when a task has fewer than 10 "
            "recordings, too few for a violin's outline): a dot is a recording in its group's color (hover for which). "
            "The buttons change the form and show the values raw or normalized. The family's page has its "
            "channels, epochs and maps.",
            "A recording far above the others of its task, or a task whose recordings all sit apart from the others, "
            "is the one to open first.",
            "[Filtering] l_freq changes every value but those of the heartbeats and blinks, [Filtering] h_freq the "
            "standard deviation and peak-to-peak amplitude, [PSD] psd_step_size the spectra and [Muscle] "
            "muscle_freqs the muscle score.",
            ds + "dataset_overview.OverviewPages", fig + "groups.distribution",
            "meg_qc.summary_dataset.dataset_recordings"),
        make(
            "dataset_gqi",
            "The Global Quality Index (GQI) of every recording in the attempt the top bar shows, from 0 to 100, by "
            "task, and the value of the middle recording colored by its band, from red (poor) to green (very good).",
            "A box per task and one for all tasks, a dot per recording; the attempt switch in the top bar shows "
            "another attempt. The Quality index page shows the points each part took away.",
            "Recordings well below the others lost points to one part: the Quality index page says which.",
            "[GlobalQualityIndex] bad_ch_weight, correlation_weight, muscle_weight and psd_noise_weight, as the "
            "attempt used them (About this report, Settings).",
            "meg_qc.calculation.metrics.summary_report_GQI.create_summary_report",
            ds + "dataset_overview.OverviewPages"),
        make(
            "dataset_gqi_values",
            "Every recording's Global Quality Index (GQI) in one attempt by task, the points each of its four parts took away (the noisy and "
            "flat channels, the heartbeats and blinks, muscle, the noise peaks of the amplitude spectrum from the power "
            "spectral density (PSD)), and the "
            "seven quality metrics it scored, as the attempt's table holds them.",
            "The Value buttons choose what is drawn; a dot is a recording (hover for which). The attempt switch in "
            "the top bar shows another attempt; the table under the figure lists every recording.",
            "A part that takes many points from many recordings points to its quality metric's page; a GQI that changes between "
            "attempts reflects their settings, not the data.",
            "[GlobalQualityIndex] bad_ch_weight, correlation_weight, muscle_weight, psd_noise_weight, the ranges each "
            "part is scored on and correlation_threshold, as the attempt used them.",
            "meg_qc.calculation.metrics.summary_report_GQI.create_summary_report",
            ds + "dataset_quality.QualityPages"),
        make(
            "dataset_recording_map",
            "Every recording (or subject, the median of its recordings) by every quality metric: each column one quality metric, "
            "colored by its robust z score over the rows (the value minus the median, divided by the interquartile "
            "range), so quality metrics of different units compare. With QC on, the Flags view shows what the thresholds flag "
            "instead.",
            "Red cells stand above the dataset's middle, blue ones below; hover for the value and its unit. A row "
            "that is red in many columns is a recording to look at.",
            "A whole column of extreme cells means a few recordings differ a lot from the rest in that quality metric; check "
            "them on its page.",
            "No setting changes it: the z score is the quality metrics' own values, rescaled.",
            ds + "dataset_findings._recording_map", fig + "groups.recording_map", "meg_qc.summaries.robust_normalize"),
        make(
            "dataset_epoch_profiles",
            "The epochs of the recordings with the highest upper-tail standard deviation (STD) or peak-to-peak "
            "amplitude (PtP): in each epoch the median over the channels and the bands of the middle 50 and 90 % of "
            "them, one panel per recording.",
            "A panel's title names the recording and its upper tail. Spikes are epochs where many channels swing at "
            "once; a band that widens is an epoch where some channels do.",
            "Spikes in a few epochs point to artifacts at those times (movement, muscle, a jump); a profile high "
            "throughout points to a noisy recording.",
            "[Epoching] epoch_tmin and [Epoching] epoch_tmax set the epochs; [Filtering] l_freq and [Filtering] "
            "h_freq the signal.",
            ds + "dataset_findings.FindingsPages", fig + "groups.epoch_profiles",
            "meg_qc.summary_recording.epoch_summary"),
        make(
            "dataset_across_tasks",
            "Each subject's value in each task (the mean of its recordings of the task) as a thin line, and the median "
            "of the subjects bold, for the quality metric the buttons choose; with QC on, the Flags view does the same for what "
            "the thresholds flag.",
            "Lines that run together mean the task changes the quality metric for everyone; a line far from the others is a "
            "subject that differs in every task.",
            "One subject jumping in one task points to that recording; a shift of every line between tasks is the "
            "tasks' own difference, not a fault.",
            "No setting changes it: it shows the quality metrics as the calculation computed them.",
            ds + "dataset_findings.FindingsPages", fig + "groups.across_tasks"),
        ds_map("std", "The standard deviation (STD) of each channel: the dataset's mean over the task's recordings of "
                       "its median over the epochs, on the head, in " + units + ".",
                "A channel redder than its neighbors in the mean of the recordings is noisy in many of them; check the "
                "channel x epoch map.", std_data),
        make("dataset_drift_map",
             "Each channel's drift size (the standard deviation of its slow part below [Drift] freq_max, measured "
             "before the high-pass the other quality metrics read), the dataset's mean over the task's recordings "
             "(each recording's Drift table), on the head, in " + units + " (µV/m² after a Laplacian EEG reference).",
             map_read,
             "A channel redder than its neighbors drifts in many recordings: on EEG an electrode whose contact is poor "
             "or changing (gel, sweat, a moving cable), on MEG a sensor whose offset creeps; an area that drifts "
             "together points to sweat or a shared contact.",
             "[GENERAL] Drift, [Drift] freq_max and [Drift] drift_lvl; [EEG] reference_method on EEG.",
             ds + "dataset_measures.MeasurePages", "meg_qc.calculation.metrics.drift_meg_qc.DRIFT_meg_qc"),
        make("dataset_drift_distribution",
             "The drift of every recording (the median of its channels' drift sizes, as its simple metrics hold it) "
             "and of every channel of every recording (each recording's Drift table), by task, in " + units + ". The "
             "drift size is the standard deviation of a channel's slow part below [Drift] freq_max, measured before "
             "the high-pass the other quality metrics read.",
             dist_read,
             "A recording far above the others of its task drifts as a whole (a reference, the person sweating, slow "
             "changes of the field around the system); a long upper tail of the channels points to single electrodes "
             "or sensors drifting.",
             "[GENERAL] Drift, [Drift] freq_max and [Drift] drift_lvl; [EEG] reference_method on EEG.",
             *(dist_of + ("meg_qc.calculation.metrics.drift_meg_qc.DRIFT_meg_qc",))),
        ds_map("ptp", "The peak-to-peak amplitude (PtP) of each channel: the dataset's mean over the task's recordings "
                       "of its 95th percentile over the epochs, on the head, in " + units + ".",
                "A channel redder than its neighbors swings more than they do in many recordings.",
                "[PTP_manual] ptp_thresh_lvl and [PTP_manual] max_pair_dist_sec."),
        ds_map("psd", "Each channel's mains share: the share of its amplitude spectrum within 1 Hz of the mains "
                       "frequency (50 or 60 Hz), in percent, the dataset's mean over the task's recordings.",
                "Channels with a much higher share pick up more line noise in most recordings: a cable or a device "
                "near them.", "[PSD] freq_min, [PSD] freq_max and [PSD] psd_step_size."),
        ds_map("ecg", "Each channel's correlation with the heartbeats (|r|, from 0 to 1), the dataset's mean over the "
                       "task's recordings.",
                "High values over most of the head mean the heartbeat reaches many channels in many recordings.",
                "[ECG] gaussian_sigma sets the smoothing of the heartbeats' average."),
        ds_map("eog", "Each channel's correlation with the blinks (|r|, from 0 to 1), the dataset's mean over the "
                       "task's recordings.",
                "High values over the front of the head are expected; high values everywhere mean blinks reach the "
                "whole recording.", "[EOG] gaussian_sigma sets the smoothing of the blinks' average."),
        ds_map("aperiodic", "Each channel's aperiodic exponent (the slope of its power spectrum in log-log axes), the "
                             "dataset's mean over the task's recordings.",
                "A region with a much steeper or flatter slope than the rest, in the mean of the recordings, points to "
                "sensors with a different noise floor.",
                "[PSD] slope_freq_min, slope_freq_max and the method ([PSD] slope_method)."),
        ds_dist("std", "The standard deviation (STD) of every recording (the median, mean or upper tail of its "
                        "channels), of every channel (its median, mean or 95th percentile over the epochs) and of every "
                        "epoch (the median, mean or 95th percentile of its channels), by task.",
                 "A recording or a task far above the others is noisier; a long tail of channels or epochs is a few "
                 "that swing much more than the rest.", std_data, "meg_qc.summary_recording.channel_summary"),
        ds_dist("ptp", "The peak-to-peak amplitude (PtP) of every recording, of every channel and of every epoch, by "
                        "task, as for the standard deviation.",
                 "A recording or a task far above the others swings more; a long tail of channels or epochs is a few "
                 "large swings.", "[PTP_manual] ptp_thresh_lvl and [PTP_manual] max_pair_dist_sec.",
                 "meg_qc.summary_recording.channel_summary"),
        ds_dist("psd", "The mains share of every recording (the mean over its channels of the share of the amplitude "
                        "spectrum within 1 Hz of the mains frequency, and of its harmonics) and of every channel, by "
                        "task, in percent.",
                 "A recording with a much higher share than the others picked up more line noise.",
                 "[PSD] psd_step_size sets the spectrum's frequencies.", "meg_qc.summaries.mains_and_harmonics_ratio"),
        ds_dist("ecg", "The correlation with the heartbeats of every recording (the mean and the upper tail of its "
                        "channels' |r|) and of every channel, by task.",
                 "Recordings whose channels follow the heartbeats much more than the others' carry more cardiac "
                 "artifact.", "[ECG] gaussian_sigma sets the smoothing.", "meg_qc.summary_records.correlation_values"),
        ds_dist("eog", "The correlation with the blinks of every recording (the mean and the upper tail of its "
                        "channels' |r|) and of every channel, by task.",
                 "Recordings whose channels follow the blinks much more than the others' carry more eye artifact.",
                 "[EOG] gaussian_sigma sets the smoothing.", "meg_qc.summary_records.correlation_values"),
        ds_dist("muscle", "The muscle score of every recording (the median, mean and upper tail of its z score over "
                           "the recording), by task.",
                 "A recording far above the others has more muscle activity.",
                 "[Muscle] muscle_freqs and [Muscle] threshold_muscle.",
                 "meg_qc.summary_records.muscle_scores"),
        ds_dist("head", "The head motion of every recording with head positions: its largest displacement from where "
                         "it started, its mean framewise displacement and its largest rotation, by task.",
                 "A recording that moved much more than the others needs care before its runs are combined.",
                 "[Head_movement] chpi_step and [Head_movement] gof_limit.",
                 "meg_qc.summary_values.head_motion_summary"),
        make(
            "dataset_channel_epoch_map",
            "Every channel (rows) in every epoch (columns) of a task: the median, mean or upper tail over the task's "
            "recordings, in the Viridis colors, with the profiles along the top (over the channels of each epoch) "
            "and the right (over the epochs of each channel), in " + units + ".",
            "The Heat buttons choose the statistic over the recordings, the profile buttons what the profiles show, "
            "the order buttons sort the channels by their median or keep their natural order. A bright column is an "
            "epoch where many channels swing; a bright row a channel that does throughout.",
            "Bright columns at the same epoch in every recording of a task point to the task (a stimulus); a bright "
            "row to a channel that is noisy in many recordings.",
            std_data,
            ds + "dataset_measures._cem_spec", "meg_qc.summaries.dataset_matrices"),
        make(
            "dataset_fingerprint",
            "One point per recording: its central value of the quality metric (the median or the mean of its channels) "
            "against its upper tail, a color and a symbol per task.",
            "Points along a line are recordings that differ in level only; a point high above the line has a few "
            "channels far above its others.",
            "A point alone in a corner is a recording to open (its hover names it); a task whose points all sit apart "
            "from the others is a task to check.",
            "No setting changes it beyond those of its quality metric: [Filtering] l_freq changes every value but those of "
            "the heartbeats and blinks, [Filtering] h_freq the standard deviation and peak-to-peak amplitude.",
            ds + "dataset_measures.MeasurePages", fig + "groups.fingerprint"),
        make(
            "dataset_flags",
            "What the calculation's thresholds flag in every recording, by task, one dot per recording: the shares of "
            "noisy and flat channels and epochs by standard deviation (STD) and peak-to-peak amplitude (PtP), the share "
            "of the average amplitude spectrum from the power spectral density (PSD) in its noise peaks, the share of "
            "channels following the "
            "heartbeats or the blinks more closely than the correlation threshold, the muscle events and their rate "
            "per minute, the share of seconds above the head motion threshold. Read from each recording's own "
            "results: the same values the Global Quality Index (GQI) copies.",
            "The Flag buttons choose what is drawn; a dot is a recording in its group's color (hover for which).",
            "Recordings whose shares are far above their task's are those whose quality metrics to check first; a share high "
            "in every recording points to the thresholds rather than the data.",
            "[STD] std_lvl, [PTP_manual] std_lvl, [GlobalQualityIndex] correlation_threshold, [Muscle] "
            "threshold_muscle and [Head_movement] fd_threshold_mm.",
            "meg_qc.report.dataset_reading.flags_of", "meg_qc.summaries.high_correlations",
            "meg_qc.summaries.noise_power_percent"),
        make(
            "dataset_psd_profile",
            "The amplitude spectral density of the recordings of a task: in each frequency the median over the "
            "recordings of their channels' median, with the bands of the middle 50 and 90 %, in " + units + " per "
            "root hertz.",
            "Peaks are rhythms (alpha near 10 Hz) or noise (the mains at 50 or 60 Hz and its harmonics); a wide band "
            "is a frequency where the channels differ a lot.",
            "A peak at the mains frequency in the median means line noise in most recordings.",
            "[PSD] freq_min, [PSD] freq_max and [PSD] psd_step_size.",
            ds + "dataset_measures.MeasurePages", fig + "groups.band_profile", "meg_qc.summary_recording.psd_profile"),
        make(
            "dataset_aperiodic_fit",
            "The power spectral density of a task's recordings in log-log axes (the square of the amplitude profile: "
            "the median and the middle 50 and 90 %), and the line of the recordings' median aperiodic fit (their median "
            "exponent and offset), over the fit's range, which is shaded.",
            "The fit is a straight line in these axes; its slope is the exponent. Peaks above the line are rhythms. "
            "The frequency axis is labeled at 1, 2 and 5 times the powers of ten.",
            "A median far off the line over much of the range means the straight line describes the spectra poorly; "
            "see the recordings' R squared.",
            "[PSD] slope_freq_min and slope_freq_max (the range), slope_method.",
            ds + "dataset_measures.MeasurePages", fig + "groups.power_loglog",
            psd + "aperiodic_slopes"),
        make(
            "dataset_aperiodic_distribution",
            "The aperiodic exponent of every recording (of its average power spectrum, and the median of its "
            "channels') and of every channel, by task.",
            "As for every distribution of the report: a box per task and one for all tasks, a dot per recording; "
            "the buttons choose the values, the form and raw or normalized values.",
            "A recording with a much steeper or flatter slope than its task's is worth a look at its spectra.",
            "[PSD] slope_freq_min, slope_freq_max and slope_method.",
            ds + "dataset_measures.MeasurePages", fig + "groups.distribution"),
        make(
            "dataset_muscle_envelope",
            "For each second from the start of the analyzed signal, the highest muscle z score of the second over the "
            "task's recordings: the median and the bands of the middle 50 and 90 %.",
            "A peak where the median rises is a time when many recordings have muscle activity (a task's speech or "
            "movement); a wide band is a second where they differ.",
            "Muscle in every recording at the same times points to the task, not to a subject.",
            "[Muscle] muscle_freqs and threshold_muscle.",
            "meg_qc.summary_dataset.dataset_muscle_profile", fig + "groups.band_profile"),
    )
