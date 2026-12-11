"""What every figure of the reports shows and how to read it, written once (M3.2).

Under each figure of a report page a line "How to read this" unfolds into the
four parts of the figure's explanation, in this order: what it shows, how to
read it, what a problem looks like, and the settings that change it
(:mod:`meg_qc.plotting.figure_help` draws it). The explanations are here, as
data and nothing else: no Qt, no plotly, no page. A figure names its
explanation by its id (a figure builder sets it on the figure it makes); the
documentation reads the same texts (:func:`every_explanation`).

One id per meaning: two figures that show the same thing (the same builder for
magnetometers, gradiometers and EEG, or for the sorted and the natural channel
order) share one, and a text that depends on the channel type says it for each
type. Every explanation names the functions that compute what its figure draws
(``computed_by``, dotted paths a test imports), and its texts say what that
code does. A setting is named as ``[Section] key`` of ``settings.ini`` (or of
the internal settings, or of a plugin's settings, where it is read from).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

from meg_qc.plotting.explanations_dataset import dataset_explanations
from meg_qc.plotting.explanations_multi import multi_explanations

#: The four parts of an explanation, in their order: the field and its heading.
PARTS: Tuple[Tuple[str, str], ...] = (
    ("shows", "What it shows"),
    ("read", "How to read it"),
    ("problem", "What a problem looks like"),
    ("settings", "Settings that change it"),
)

#: The display units of an amplitude, said once for every figure that has them.
_UNITS = ("fT for magnetometers, fT/cm for planar gradiometers (fT for the axial gradiometers of CTF, 4D and KIT "
          "systems), µV for EEG")


@dataclass(frozen=True)
class Explanation:
    """One figure meaning: its id, the report levels whose figures show it,
    its four parts (:data:`PARTS`) and the functions computing what it draws."""

    id: str
    levels: Tuple[str, ...]
    shows: str
    read: str
    problem: str
    settings: str
    computed_by: Tuple[str, ...]


def _subject(id: str, shows: str, read: str, problem: str, settings: str, *computed_by: str) -> Explanation:
    return Explanation(id, ("subject",), shows, read, problem, settings, computed_by)


_FIG = "meg_qc.report.figures."
_STD = "meg_qc.calculation.metrics.STD_meg_qc."
_PTP = "meg_qc.calculation.metrics.Peaks_manual_meg_qc."
_PSD = "meg_qc.calculation.metrics.PSD_meg_qc."
_ART = "meg_qc.calculation.metrics.ECG_EOG_meg_qc."
_INIT = "meg_qc.calculation.initial_meg_qc."

_STD_DATA = ("[Filtering] apply_filtering, [Filtering] l_freq (the high-pass that removes the slow drift), "
             "[Filtering] h_freq (the low-pass) and [Filtering] downsample_to_hz set the data it is computed on, "
             "[GENERAL] data_crop_tmin and [GENERAL] data_crop_tmax the part of the recording, and [EEG] "
             "reference_method the reference applied to the EEG channels' data before every quality metric.")
_PTP_METHOD = ("Within each stretch, peaks are the points that stand out from the signal around them by at least "
               "(largest value minus smallest value) divided by [PTP_manual] ptp_thresh_lvl; each positive peak "
               "is paired with the nearest negative peak at most [PTP_manual] max_pair_dist_sec / 2 seconds away, "
               "and the amplitude is the mean difference of the pairs (without a pair, the highest positive minus "
               "the lowest negative peak; without peaks on both sides, 0).")
_EPOCHS = ("The epochs are cut from the same high-passed, low-passed and resampled recording as the whole-recording "
           "value: [Epoching] epoching_strategy, [Epoching] fixed_epoch_duration, [Epoching] epoch_tmin and "
           "[Epoching] epoch_tmax decide them.")
_MAP_READ = ("Rows are channels, sorted by their median over the epochs (highest at the top), and columns are "
             "epochs; the color scale runs from the 2nd to the 98th percentile of all cells, so a few extreme "
             "cells do not wash out the rest. The top strip gives each epoch's median over the channels with "
             "the bands holding the middle 50 % and 90 % of them, the right strip each channel's median over the "
             "epochs; the Top and Right buttons switch those lines to the mean or the 95th percentile, and the "
             "Channels buttons put the rows in their natural order. With QC on, a cell where the channel is noisy "
             "(flat) in the epoch lies under a white (dark) veil, and an epoch the thresholds flag is outlined.")
_ECG_REFERENCE = ("the electrocardiogram (ECG) reference: the recorded ECG channel, MNE's ECG reconstructed from "
                  "the magnetometers when no usable channel was recorded, or a plugin's heartbeat component "
                  "(MEGnet), as the tab and the run's notes say")
_EOG_REFERENCE = ("the electrooculogram (EOG) reference: the EOG channel carrying the most blinks, chosen by the "
                  "blinks' shape, or a plugin's blink component (MEGnet), as the tab and the run's notes say")


_ALL: Tuple[Explanation, ...] = (
    _subject(
        "std_distribution",
        "The standard deviation (STD) of every channel over the whole recording, one dot per channel colored by "
        "its brain area, over a box of all the channels of the type, in " + _UNITS + ".",
        "Read the dots along the horizontal axis only: their height is random, to keep them apart. The box spans "
        "the middle half of the channels, with their median as its line; hover over a dot for its channel and "
        "value, and click a brain area in the legend to hide or show its channels.",
        "Dots far to the right of the box are channels with an unusually large STD (noisy); dots far to its left, "
        "near zero, are channels with almost no signal (flat). With QC on, the two dashed lines are the "
        "calculation's limits (the channels' mean plus and minus [STD] std_lvl times their standard deviation), "
        "and the channels beyond them are ringed (noisy) or framed (flat).",
        _STD_DATA + " [STD] std_lvl sets the two limits.",
        _STD + "get_std_all_data", "meg_qc.report.figures.amplitude.distribution"),
    _subject(
        "std_channel_epoch_map",
        "The standard deviation (STD) of every channel in every epoch, in " + _UNITS + ", as a map of channels "
        "by epochs, with a profile of the epochs above it and one of the channels beside it.",
        _MAP_READ,
        "A row bright across all epochs is a channel noisy for the whole recording, and a dark row a flat one; a "
        "column bright for many channels is an epoch disturbed for all of them (a movement, a burst of "
        "interference), which the top strip shows as a peak.",
        _STD_DATA + " " + _EPOCHS,
        _STD + "get_std_epochs", _INIT + "Epoch_meg", "meg_qc.report.figures.amplitude.channel_epoch_map"),
    _subject(
        "ptp_distribution",
        "The peak-to-peak amplitude (PtP) of every channel over the whole recording, one dot per channel colored "
        "by its brain area, over a box of all the channels of the type, in " + _UNITS + ". " + _PTP_METHOD,
        "Read the dots along the horizontal axis only: their height is random, to keep them apart. The box spans "
        "the middle half of the channels, with their median as its line; hover over a dot for its channel and "
        "value, and click a brain area in the legend to hide or show its channels.",
        "Dots far to the right of the box are channels that swing much more than the others (noisy); dots near "
        "zero are flat channels. With QC on, the dashed lines are the calculation's limits (the channels' mean plus "
        "and minus [PTP_manual] std_lvl times their standard deviation) and the channels beyond them are ringed "
        "(noisy) or framed (flat).",
        "[PTP_manual] ptp_thresh_lvl and [PTP_manual] max_pair_dist_sec change the amplitudes. " + _STD_DATA
        + " [PTP_manual] std_lvl sets the two limits.",
        _PTP + "get_ptp_all_data", _PTP + "peak_to_peak_amplitudes", "meg_qc.report.figures.amplitude.distribution"),
    _subject(
        "ptp_channel_epoch_map",
        "The peak-to-peak amplitude (PtP) of every channel in every epoch, in " + _UNITS + ", as a map of "
        "channels by epochs, with a profile of the epochs above it and one of the channels beside it. "
        + _PTP_METHOD,
        _MAP_READ,
        "A row bright across all epochs is a channel noisy for the whole recording, and a dark row a flat one; a "
        "column bright for many channels is an epoch disturbed for all of them (a movement, a jump), which the "
        "top strip shows as a peak.",
        "[PTP_manual] ptp_thresh_lvl and [PTP_manual] max_pair_dist_sec change the amplitudes. " + _STD_DATA + " "
        + _EPOCHS,
        _PTP + "get_ptp_epochs", _PTP + "peak_to_peak_amplitudes", _INIT + "Epoch_meg",
        "meg_qc.report.figures.amplitude.channel_epoch_map"),
    _subject(
        "psd_spectra",
        "The power spectral density (PSD) of every channel, shown as its square root, the amplitude spectral "
        "density (fT/√Hz for magnetometers, fT/cm/√Hz for planar gradiometers, fT/√Hz for axial gradiometers, "
        "µV/√Hz for EEG), one line per channel colored by its brain area. It is computed (with Welch's method by "
        "default) on the recording high-passed at [Filtering] l_freq and not low-passed, in windows of 1 / [PSD] "
        "psd_step_size seconds.",
        "The horizontal axis is frequency, the vertical the amplitude at that frequency; hover for a channel's "
        "value and click a brain area in the legend to hide or show its channels. The buttons under the figure "
        "make either axis logarithmic, which shows the many decades of a spectrum at once. With QC on, a dotted "
        "line marks each noise frequency the calculation found, with its share of the average spectrum.",
        "Sharp peaks shared by many channels are interference at fixed frequencies: the power line (50 or 60 Hz) "
        "and its harmonics, or the head localization coils of a MEGIN system (fixed frequencies from about 80 "
        "Hz up). One line far above the others is a noisy channel; one far below is flat. A spectrum falling "
        "steeply at its ends shows the filter's edges.",
        "[PSD] freq_min, [PSD] freq_max and [PSD] psd_step_size set the frequencies, and [Filtering] "
        "apply_filtering and [Filtering] l_freq the data (high-passed only, not resampled: [Filtering] h_freq "
        "does not apply to the spectra); the method is [PSD] method of the internal settings.",
        _PSD + "PSD_meg_qc", _PSD + "get_nfft_nperseg", "meg_qc.report.figures.spectra.spectra"),
    _subject(
        "ecg_reference_trace",
        "The signal of " + _ECG_REFERENCE + ", over the whole recording, with a dot on each heartbeat found on "
        "it; the title gives the number of heartbeats and their rate per minute.",
        "Zoom into a few seconds to see the beats: each should carry one dot. A recorded ECG is in µV; one "
        "reconstructed from the magnetometers (or a CTF system's axial gradiometers) is MNE's average of them, in "
        "fT; a plugin's component is in arbitrary units. Every stored sample is kept: the line shows the lowest "
        "and highest sample of each span at the screen's resolution and every sample as you zoom in.",
        "Dots missing from clear beats, dots on noise, long stretches without beats or a rate far from 40 to 100 "
        "per minute mean the heartbeats were not found reliably, and the ECG figures and values of this tab "
        "are not to be trusted. A recorded channel is checked for this: when its beats vary too much in height, "
        "or too many intervals are longer than 1.6 s or shorter than 0.6 s, it counts as noisy.",
        "[ECG] fixed_channel_names and [ECG] eeg_typed_channels choose the channel, [ECG] height_multiplier how "
        "high a beat must be, [ECG] allowed_range_of_peaks_stds and [ECG] n_breaks_bursts_allowed_per_10min when "
        "the channel counts as noisy, and [ECG] drop_bad_ch whether a noisy channel is replaced by the "
        "reconstruction; [MEGNET] ecg decides when MEGnet's component is used.",
        _ART + "get_ECG_data_choose_method", _ART + "detect_noisy_ecg", _ART + "check_3_conditions",
        _ART + "reconstruct_ecg_and_check", "meg_qc.report.figures.artifacts.reference_trace"),
    _subject(
        "ecg_mean_wave",
        "The average heartbeat of " + _ECG_REFERENCE + ": the signal around every heartbeat found on it, "
        "averaged. When the average has the shape of a heartbeat, a second line gives it shifted to the time "
        "its peak has on the MEG channels, which is the version the channels are correlated with.",
        "Time 0 is the heartbeat as detected, the average drawn around zero (its mean over the window removed); "
        "the shift moves it so that it lines up with the heartbeat's signal on the MEG channels. A note above the "
        "figure says when the shape check failed.",
        "A flat, noisy or many-peaked average means the heartbeats were not found reliably: the note then says "
        "the shape check failed, and the channels are not ranked against it.",
        "[ECG] ecg_epoch_tmin and [ECG] ecg_epoch_tmax of the internal settings set the window around each beat, "
        "and [ECG] thresh_lvl_peakfinder and [ECG] max_n_peaks_allowed_for_avg (internal) the shape check.",
        _ART + "check_mean_wave", _ART + "find_mean_rwave_blink", _ART + "align_mean_rwave",
        "meg_qc.report.figures.artifacts.mean_wave"),
    _subject(
        "ecg_affected_channels",
        "Every channel's average over the heartbeats of " + _ECG_REFERENCE + ", smoothed, in " + _UNITS
        + "; a channel flat at the heartbeats has no correlation with it, so it is not ranked and is named under the "
        "figure. The channels of a type are split into three groups of nearly equal size, most, moderately and "
        "least affected, by their similarity score: the absolute correlation of the channel's average with the mean "
        "heartbeat times the channel's amplitude ratio (its peak-to-peak range over the mean range of all the "
        "channels of the type).",
        "Each line is a channel colored by its brain area, drawn around zero (its mean over the window removed, so a "
        "channel's offset does not hide its shape); the Channels buttons "
        "show the highest, middle or lowest third, under the figure the range of their similarity. Hover over a "
        "line for the channel's correlation, p-value, amplitude ratio and similarity score.",
        "Clear heartbeat shapes of large size in the most affected channels mean the heartbeat reaches the "
        "sensors strongly; if the least affected channels show them too, the whole recording carries it.",
        "[ECG] gaussian_sigma sets the smoothing and [ECG] ecg_epoch_tmin and [ECG] ecg_epoch_tmax of the internal "
        "settings the window; the reference is chosen as for the ECG trace.",
        _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation",
        _ART + "find_affected_by_amplitude_ratio", _ART + "find_affected_by_similarity_score",
        "meg_qc.report.figures.artifacts.correlated"),
    _subject(
        "reference_components",
        "A reference plugin's (MEGnet's) view of the recording: for each of its independent component analysis "
        "(ICA) components, the probability of each of its classes (such as heartbeat, blink and eye "
        "movement). A component belongs to its most probable class; the components used as the electrocardiogram (ECG) and "
        "electrooculogram (EOG) references are marked under the axis.",
        "Each column is a component, each row a class; darker blue is a higher probability, and each cell gives "
        "it.",
        "When no component has a high probability of the heartbeat (or blink) class, the reference made from "
        "the most probable one may not be a heartbeat (or a blink) at all: check its trace.",
        "[MEGNET] ecg and [MEGNET] eog decide when the plugin runs, and [MEGNET] combine_components, [MEGNET] "
        "max_components_per_class and [MEGNET] probability_threshold how many components make a reference.",
        "meg_qc.report.figures.artifacts.components", "meg_qc.plugins.megnet.run.pick_components"),
    _subject(
        "eog_reference_trace",
        "The signal of " + _EOG_REFERENCE + ", over the whole recording, with a dot on each blink found on it; "
        "the title gives the number of blinks and their rate per minute.",
        "Zoom into a few seconds to see the blinks: each should carry one dot. A recorded signal is in volts, a "
        "plugin's component in arbitrary units.",
        "Dots on noise or steps, blinks without a dot, or a rate outside the 1 to 60 per minute MEEGqc accepts "
        "as blinks mean the blinks were not found reliably, and the EOG figures of this tab are not to be "
        "trusted.",
        "[EOG] fixed_channel_names and [EOG] eeg_typed_channels choose the channels MEEGqc looks for blinks on; "
        "[MEGNET] eog decides when MEGnet's component is used.",
        _ART + "get_EOG_data", "meg_qc.calculation.metrics.blinks.rank_raw_channels",
        "meg_qc.report.figures.artifacts.reference_trace"),
    _subject(
        "eog_mean_wave",
        "The average blink of " + _EOG_REFERENCE + ": the signal around every blink found on it, averaged; the "
        "card beside it gives the number of blinks and their rate per minute.",
        "Time 0 is the blink as detected, the average drawn around zero (its mean over the window removed); a "
        "blink rises and falls back within about half a second.",
        "A flat, noisy or many-peaked average means the blinks were not found reliably, and the channels are not "
        "ranked against it.",
        "[EOG] eog_epoch_tmin and [EOG] eog_epoch_tmax of the internal settings set the window around each blink, "
        "and [EOG] thresh_lvl_peakfinder and [EOG] max_n_peaks_allowed_for_avg (internal) the shape check.",
        _ART + "check_mean_wave", _ART + "find_mean_rwave_blink", "meg_qc.report.figures.artifacts.mean_wave"),
    _subject(
        "eog_affected_channels",
        "Every channel's average over the blinks of " + _EOG_REFERENCE + ", smoothed, in " + _UNITS + "; a channel "
        "flat at the blinks has no correlation with it, so it is not ranked and is named under the figure. The "
        "channels of a type are split into three figures of nearly equal size, most, moderately and least "
        "affected, by their similarity score: the absolute correlation of the channel's average with the mean blink times the "
        "channel's amplitude ratio (its peak-to-peak range over the mean range of all the channels of the type).",
        "Each line is a channel colored by its brain area, drawn around zero (its mean over the window removed, so a "
        "channel's offset does not hide its shape); the Channels buttons "
        "show the highest, middle or lowest third, under the figure the range of their similarity. Hover over a "
        "line for the channel's correlation, p-value, amplitude ratio and similarity score.",
        "Large blink shapes in the most affected channels (usually the front ones) mean blinks reach the sensors "
        "strongly; if the least affected channels show them too, blinks reach the whole recording.",
        "[EOG] gaussian_sigma sets the smoothing and [EOG] eog_epoch_tmin and [EOG] eog_epoch_tmax of the internal "
        "settings the window; the reference is chosen as for the EOG trace.",
        _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation",
        _ART + "find_affected_by_amplitude_ratio", _ART + "find_affected_by_similarity_score",
        "meg_qc.report.figures.artifacts.correlated"),
    _subject(
        "muscle_zscore",
        "Muscle activity over the recording: the channels' signal in the muscle band (110 to 140 Hz for MEG, 20 "
        "to 100 Hz for EEG) as its envelope, each channel's envelope as a z-score over the recording, summed "
        "over the channels and divided by the square root of their number, then smoothed below 4 Hz (MEEGqc's "
        "copy of MNE's annotate_muscle_zscore, on magnetometers when the recording has them, else on "
        "gradiometers, else on EEG). Line noise found in the band is removed first.",
        "The line is the z-score over time, in standard deviations of the band's amplitude from its mean over "
        "the recording. The dots mark muscle events: the peaks of the line above [Muscle] threshold_muscle, of "
        "which only the highest within [Muscle] min_distance_between_different_muscle_events seconds is kept.",
        "Many events, or long stretches above the threshold, mean jaw clenching, swallowing or other muscle "
        "activity; activity in the band can also come from other sources (an empty-room recording shows some).",
        "[Muscle] muscle_freqs and [Muscle] muscle_freqs_eeg set the band, [Muscle] threshold_muscle and [Muscle] "
        "min_distance_between_different_muscle_events the events.",
        "meg_qc.calculation.metrics.muscle_meg_qc.MUSCLE_meg_qc",
        "meg_qc.calculation.metrics.muscle_meg_qc.calculate_muscle_NO_threshold",
        "meg_qc.miscellaneous.optimizations.artifact_detection_ancp.annotate_muscle_zscore",
        "meg_qc.report.figures.artifacts.muscle"),
    _subject(
        "head_displacement",
        "How the head moved, once per second, from continuous head localization (cHPI) or the positions the "
        "system recorded: above, how far the head's origin (between the ears) is from where it was at the start; "
        "below, the framewise displacement (FD), the summed changes of the three translations and the three "
        "rotations from one second to the next, rotations as arcs on a sphere of [Head_movement] fd_radius_mm "
        "(MRIQC's quality metric).",
        "Both are in mm. The dashed lines are the thresholds the QC summary counts against: the share of the "
        "recording above the displacement threshold, and the seconds whose FD is above its threshold.",
        "A displacement that grows steadily is a slow drift of the head; steps are sudden movements, which FD "
        "shows as spikes. A movement of several millimeters changes which sensors pick up a brain source.",
        "[Head_movement] displacement_threshold_mm, [Head_movement] fd_threshold_mm and [Head_movement] "
        "fd_radius_mm; [Head_movement] chpi_step, [Head_movement] gof_limit and [Head_movement] dist_limit_mm "
        "decide the positions of a MEGIN recording.",
        "meg_qc.calculation.metrics.Head_meg_qc.head_positions", "meg_qc.calculation.metrics.Head_meg_qc.motion_table",
        "meg_qc.report.figures.artifacts.head_displacement"),
    _subject(
        "head_translation_rotation",
        "Where the head's origin moved in the device (x to the right, y to the front, z up) and how the head "
        "turned about those axes, once per second, both relative to the start of the recording, from continuous "
        "head localization (cHPI) or the positions the system recorded.",
        "Translations are in mm, rotations in degrees; hover for the values at a second.",
        "A steady change on one axis is a slow drift (sinking into the helmet, slipping forward); steps are "
        "sudden movements.",
        "[Head_movement] chpi_step, [Head_movement] gof_limit and [Head_movement] dist_limit_mm decide the "
        "positions of a MEGIN recording; the other systems record them.",
        "meg_qc.calculation.metrics.Head_meg_qc.head_positions", "meg_qc.calculation.metrics.Head_meg_qc.motion_table",
        "meg_qc.report.figures.artifacts.head_translation_rotation"),
    _subject(
        "head_fit_quality",
        "How well the head positions were measured: for each position, the mean goodness of fit of the head "
        "localization coils used (1 is a perfect dipole fit) and their mean distance from where they were "
        "digitized. One set of coils is used for the whole recording.",
        "Goodness of fit runs from 0 to 1, the error is in mm; hover for the values at a time.",
        "A goodness of fit falling below [Head_movement] gof_limit, or errors of several millimeters, mean the "
        "positions of that stretch are unreliable, and so are the head motion figures there.",
        "[Head_movement] gof_limit and [Head_movement] dist_limit_mm decide which coils count, [Head_movement] "
        "chpi_step how often a position is fitted.",
        "meg_qc.calculation.metrics.Head_meg_qc.head_positions", "meg_qc.calculation.metrics.Head_meg_qc.choose_coils",
        "meg_qc.report.figures.artifacts.head_fit_quality"),
    _subject(
        "stimulus_channel",
        "One stimulus (trigger) channel over the recording. A channel holding 2 to 30 different event codes "
        "above 0 gets a row per code, labeled with its number of events; the events are counted as the "
        "calculation counts them (MNE's find_events with the shortest event [Epoching] event_dur), so the "
        "figure, its note and the tables give the same count. Any other channel is drawn as a step line through "
        "the samples where its value changes, which holds every sample's value.",
        "Each event is a line from its first sample to its last; hover for the code, the onset, the duration and "
        "the number of samples. A pulse the calculation does not count as an event (shorter than event_dur, on at "
        "the first sample, or a step down from a higher code) is drawn dotted; its hover and the note under the "
        "figure say why. The Channel buttons choose the channel; the channels without events are named under the "
        "figure, not drawn.",
        "Codes the experiment does not use, far fewer or more events than trials, or a channel that only drifts "
        "(a line) mean the triggers were not recorded as expected; such a channel can carry noise rather than "
        "events.",
        "[Epoching] event_dur sets the shortest pulse that counts as an event; [GENERAL] data_crop_tmin and "
        "[GENERAL] data_crop_tmax set the part of the recording; which channels are stimulus channels comes from "
        "the recording.",
        _INIT + "stim_data_to_df", "meg_qc.report.figures.stimulus.stimulus_channel",
        "meg_qc.report.figures.stimulus.calculation_events", "meg_qc.report.figures.stimulus.id_events"),
    _subject(
        "events_epoch_summary",
        "Where the epochs' events came from (the recording's BIDS events file or a stimulus channel) and, for "
        "each event code, the events found and the epochs made from them. Fixed-length windows have no table.",
        "Events found counts every event of the source; epochs used counts those MNE kept: it drops an event too "
        "close to the start or end of the recording for its epoch, and merges or drops events at the same "
        "sample as [Epoching] event_repeated says. The subtitle gives how many were dropped or merged.",
        "Far fewer epochs than events, or codes missing, mean that epochs were lost: check the epoch window and "
        "the events' times.",
        "[Epoching] stim_channel, [Epoching] preferred_stim_channels, [Epoching] noisy_stim_channels, [Epoching] "
        "event_dur, [Epoching] event_repeated, [Epoching] epoching_strategy, [Epoching] epoch_tmin and "
        "[Epoching] epoch_tmax.",
        _INIT + "Epoch_meg", "meg_qc.report.figures.events.tables"),
    _subject(
        "events_per_stim_channel",
        "For every stimulus channel with events, the number of events of each code MNE's find_events finds on it "
        "alone, and their total.",
        "Each row is a channel and each column a code; an empty cell is a code the channel does not carry. "
        "Compare the channels to see which one carries which triggers.",
        "Codes the experiment does not use, or counts that differ from its trials, point to a noisy or "
        "miswired trigger channel.",
        "[Epoching] event_dur sets the shortest pulse that counts as an event; [GENERAL] data_crop_tmin and "
        "[GENERAL] data_crop_tmax set the part of the recording.",
        _INIT + "stim_data_to_df", "meg_qc.report.figures.events.tables"),
    _subject(
        "events_bids_summary",
        "The events of the recording's BIDS events file (its _events.tsv), by code, with their trial types and "
        "their total.",
        "Each row is an event code with the trial type the file gives it.",
        "Counts that differ from those of the stimulus channel (the table beside it) mean the events file and the "
        "triggers disagree: one of them misses events or holds extra ones.",
        "No setting changes it: it is read from the recording's events file.",
        _INIT + "bids_events_info", "meg_qc.report.figures.events.tables"),
    _subject(
        "events_timeline",
        "The events over time: a row per event code of the recording's BIDS events file, with a diamond at each "
        "event's onset, and a row per stimulus channel with events, holding one square at time 0 (a summary, not "
        "their times). Each row's label ends with its number of events.",
        "Read the diamonds along the time axis; the squares stand for each channel's events. Hover for an event's "
        "trial type and time, or a channel's number of events of each code.",
        "Gaps in the diamonds where the experiment ran, events after the recording ended or a code that appears "
        "only part of the time mean the events file does not match the recording.",
        "[Epoching] event_dur sets which pulses count in the stimulus channels' summaries; [GENERAL] "
        "data_crop_tmin and [GENERAL] data_crop_tmax set the part of the recording.",
        _INIT + "bids_events_info", _INIT + "stim_data_to_df", "meg_qc.report.figures.events.timeline"),
    _subject(
        "events_per_id",
        "For each event code, the events found (before MNE made the epochs) beside the epochs used (after it "
        "dropped events too close to the recording's edges and merged or dropped events at the same sample).",
        "Each pair of bars is a code; the numbers above them are the counts.",
        "A red bar much lower than its blue one means many events of that code were lost to the edges or "
        "merged; a code with no epochs is not in the epoch-based figures at all.",
        "[Epoching] event_repeated, [Epoching] epoch_tmin and [Epoching] epoch_tmax, and the settings that choose "
        "the events ([Epoching] stim_channel, [Epoching] event_dur, [Epoching] epoching_strategy).",
        _INIT + "Epoch_meg", "meg_qc.report.figures.events.per_id"),
)

#: Every explanation, by id.

#: How every map of a value per channel is read: its three views.
_MAPS_READ = ("The 3-D view (where a map opens) shows each MEG sensor as a flat tile where it sits (a square for a "
              "MEGIN location, split by its two gradiometers; a disc for a CTF, KIT or 4D coil) on MNE's helmet of "
              "the system, the value also painted over the helmet where the coils are, with MNE's average head "
              "(fsaverage) inside it placed by the recording's fiducials; for EEG the same head placed by anatomy "
              "(the recording's fiducials, else its electrodes' 10-20 names, else its cap's own layout; a cap that "
              "nothing places is drawn alone, said under the figure), the electrodes small dark spheres on its "
              "scalp and the value painted over the scalp where the electrodes are, fading to the skin beyond them; "
              "the Style menu's Color puts the value on the surface, on the sensors or on both, Head (Helmet) hides "
              "the surface, Names writes the sensors' names, the corner button turns the view back, a drag turns "
              "it, and after a click in it the mouse wheel zooms it. The 2-D map shows the head from above, nose up, the value interpolated between the sensors "
              "(Clough-Tocher, as MNE's maps) with contour lines and a gradiometer pair as one value (the root mean "
              "square of the two), and Boxes by brain area show each location as a box and each channel as a cell "
              "in its area's zone (click an area in the legend to hide or show it). Colors run from blue (the "
              "lowest value) to red (the highest) on a scale from the 2nd to the 98th percentile (Reverse turns it "
              "around), MAG and GRAD together each with a color bar of its own; hover over a sensor for its name, "
              "type, brain area and value.")
_MAPS = (_FIG + "maps.coils_3d", _FIG + "maps.map_2d", _FIG + "maps.boxes", "meg_qc.report.geometry.layout_2d",
         "meg_qc.report.geometry.TopoGrid", "meg_qc.report.head_place.place_head", "meg_qc.report.head3d.sensor_meshes",
         "meg_qc.report.head3d.field_weights", _FIG + "scalp.electrodes")


def _map(id: str, shows: str, problem: str, settings: str, *computed_by: str) -> Explanation:
    return _subject(id, shows, _MAPS_READ, problem, settings, *(computed_by + _MAPS))


_DRIFT = "meg_qc.calculation.metrics.drift_meg_qc."
#: What drift is, how it is measured and what a drifting channel usually means: said once for every drift figure.
_DRIFT_WHAT = ("Drift is the slow part of a channel's signal, how far its level wanders over tens of seconds and "
               "minutes, below the high-pass the other quality metrics read ([Filtering] l_freq, 0.1 Hz by default). "
               "It is each channel's mean over one-second blocks low-passed at [Drift] freq_max (zero phase), measured "
               "before that high-pass: the drift size is its standard deviation, the range its highest minus its lowest "
               "value and the trend the slope of a straight line through it (per minute), in " + _UNITS + " (µV/m² "
               "after a Laplacian EEG reference).")
_DRIFT_MEANS = ("On EEG a drifting electrode usually has a poor or changing contact (gel drying or spreading, sweat "
                "under it, a cable that moves or pulls), and neighbors drifting together point to sweat or a shared "
                "contact. On MEG drift is mostly a sensor's own (its offset creeping, a jump) or a slow change of the "
                "field around the system (a door, a lift, a vehicle nearby); a high-pass removes most of it, but a "
                "large drift can still leak into the lowest frequencies of the spectrum.")
_DRIFT_SETTINGS = ("[GENERAL] Drift switches it on, [Drift] freq_max sets the slow part's cutoff, [Drift] drift_lvl "
                   "the threshold (the type's mean plus drift_lvl times the standard deviation of its channels' "
                   "drift sizes), [GENERAL] data_crop_tmin and data_crop_tmax the part of the recording (at least "
                   "three periods of freq_max: 30 s at 0.1 Hz), and [EEG] reference_method the reference applied "
                   "before it.")

_ALL_REPORT: Tuple[Explanation, ...] = (
    _map("drift_map",
         "Each channel's drift size on the head (the standard deviation of its slow part), the drifting channels "
         "ringed over a bright halo with QC on. " + _DRIFT_WHAT,
         "A channel much redder than its neighbors drifts more than they do. " + _DRIFT_MEANS,
         _DRIFT_SETTINGS, _DRIFT + "DRIFT_meg_qc", _DRIFT + "drift_measures"),
    _subject(
        "drift_distribution",
        "Every channel's drift size, one dot per channel colored by its brain area, over a box of all the channels "
        "of the type. " + _DRIFT_WHAT,
        "Read the dots along the horizontal axis only: their height is random, to keep them apart. The box spans the "
        "middle half of the channels, with their median as its line; hover over a dot for its channel and value, "
        "and click a brain area in the legend to hide or show its channels.",
        "Dots far to the right of the box drift more than the others; with QC on, the dashed line is the "
        "calculation's threshold and the channels beyond it are ringed. " + _DRIFT_MEANS,
        _DRIFT_SETTINGS, _DRIFT + "DRIFT_meg_qc", _DRIFT + "flagged", "meg_qc.report.figures.drift.distribution"),
    _subject(
        "drift_traces",
        "Each channel's slow part over the recording (its one-second means low-passed at [Drift] freq_max), as the "
        "calculation kept it (four points per period of freq_max, every 2 s at 0.1 Hz), each centered on its own "
        "mean: a channel's offset, thousands of microvolts on EEG, would hide its wander. One thin line per channel "
        "colored by its brain area, the channels' median bold; with QC on, the drifting channels drawn over them, "
        "wider, in the flag's color.",
        "Time runs from the start of the analyzed recording. A flat band around zero is a quiet channel; a line that "
        "climbs or falls steadily is a trend, one that wanders back and forth a slow oscillation, a step a sudden "
        "change of level. Click a brain area in the legend to hide or show its channels; hover over a line for its "
        "channel, its drift size and the value at that time.",
        "One channel or a few that wander far from the others drift on their own (a contact, a sensor), and all the "
        "channels moving together are a change of the whole recording (a reference, the field around the system, "
        "the person moving). " + _DRIFT_MEANS,
        _DRIFT_SETTINGS, _DRIFT + "slow_part", _DRIFT + "kept_points", "meg_qc.report.figures.drift.traces"),
    _map("std_map",
         "The standard deviation (STD) of every channel on the head, in " + _UNITS + ": first each channel's STD "
         "over the whole recording, the value the noisy and flat flags are decided on; its median over the epochs "
         "(what the dataset report's map draws) one click away (the Value buttons; the title, the color bar and the "
         "line under the map say which). The whole recording's STD holds every slow change the data keep after the "
         "high-pass, so it can read higher than the epochs' median"
         + ". With QC on, the channels the calculation flags are ringed (noisy) or framed (flat), each over a "
           "bright halo.",
         "A channel much redder than its neighbors is noisy, one much bluer may be flat or disconnected. A large "
         "red area at one side of the head often comes from a source of interference or from muscle activity near "
         "it.",
         _STD_DATA + " [STD] std_lvl sets which channels are flagged.",
         _STD + "get_std_all_data"),
    _map("ptp_map",
         "The peak-to-peak amplitude (PtP) of every channel on the head, in " + _UNITS + ": first each channel's "
         "PtP over the whole recording, the value the noisy and flat flags are decided on; its median and its 95th "
         "percentile over the epochs (the 95th percentile is what the dataset report's map draws) one click away "
         "(the Value buttons; the title, the color bar and the line under the map say which)"
         + ". " + _PTP_METHOD + " With QC on, the channels the calculation flags are ringed (noisy) or framed "
           "(flat).",
         "A channel much redder than its neighbors swings much more than they do (noise, jumps); one much bluer "
         "swings much less (flat).",
         "[PTP_manual] ptp_thresh_lvl and [PTP_manual] max_pair_dist_sec change the amplitudes, [PTP_manual] "
         "std_lvl which channels are flagged. " + _STD_DATA,
         _PTP + "get_ptp_all_data", _PTP + "peak_to_peak_amplitudes"),
    _map("psd_mains_map",
         "For every channel, the amplitude spectral density (from the power spectral density (PSD)) at the power "
         "line frequency divided by the channel's own median amplitude from 1 to 40 Hz, on the head. The line "
         "frequency is the 45 to 65 Hz bin where the channels' median spectrum is highest. A ratio of 1 means no "
         "more amplitude at the line frequency than in the low frequencies.",
         "Channels with a much higher ratio than the rest pick up more line noise: a sensor near a power cable or "
         "a piece of equipment, or a channel with a poor contact.",
         "[PSD] freq_min, [PSD] freq_max and [PSD] psd_step_size set the spectrum the ratio is read from; the "
         "bands used are fixed.",
         "meg_qc.summary_values.mains_peak_ratio"),
    _map("ecg_map",
         "For every channel, the absolute correlation (|r|, from 0 to 1) between its average over the heartbeats "
         "of " + _ECG_REFERENCE + " (smoothed) and the mean heartbeat aligned with the channels, on the head; a "
         "channel flat at the heartbeats is not ranked and is named under the map. With QC on, the channels above "
         "[GlobalQualityIndex] correlation_threshold are ringed.",
         "High values on a few channels close to the heart are expected; high values over most of the head mean "
         "the heartbeat reaches most of the recording strongly.",
         "[ECG] gaussian_sigma sets the smoothing; the reference is chosen as for the ECG trace; "
         "[GlobalQualityIndex] correlation_threshold which channels are ringed.",
         _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation"),
    _map("eog_map",
         "For every channel, the absolute correlation (|r|, from 0 to 1) between its average over the blinks of "
         + _EOG_REFERENCE + " (smoothed) and the mean blink, on the head; a channel flat at the blinks is not ranked "
           "and is named under the map. With QC on, the channels above "
           "[GlobalQualityIndex] correlation_threshold are ringed.",
         "High values over the front of the head are expected near the eyes; high values far from them mean the "
         "blinks reach much of the recording.",
         "[EOG] gaussian_sigma sets the smoothing; the reference is chosen as for the EOG trace; "
         "[GlobalQualityIndex] correlation_threshold which channels are ringed.",
         _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation"),
    _map("aperiodic_map",
         "The aperiodic exponent of every channel, on the head: minus the slope of a straight line through the "
         "logarithm of its power spectrum against the logarithm of frequency, over the fit's range. With QC on, "
         "the channels whose fit is poor (R squared below [PSD] slope_poor_r_squared) are framed.",
         "A steeper spectrum (a larger exponent) has relatively more power at low frequencies. A channel far "
         "from its neighbors, or a frame of poor fits, points to a channel whose spectrum is not a clean 1/f "
         "shape: noise peaks, a flat channel or a drift.",
         "[PSD] slope_freq_min, [PSD] slope_freq_max, [PSD] slope_method, [PSD] slope_step_size and [PSD] "
         "slope_poor_r_squared.",
         "meg_qc.calculation.metrics.aperiodic.fit", _PSD + "aperiodic_slopes"),
    _subject(
        "aperiodic_fit",
        "The power spectrum each channel's line was fitted to (the calculation's own spectrum in [PSD] "
        "slope_step_size bins, from [PSD] slope_freq_min to [PSD] slope_freq_max) in log-log axes, in Hz, every "
        "channel faint and colored by brain area; the type's average power (the mean of its channels' spectra) "
        "bold with the straight line the calculation fitted to it, or (Show) the channels' geometric mean with the "
        "mean of their fits, as BIDS Manager fits it. The bins the fit left out (near the mains and its harmonics, "
        "and those the high-pass changes) are open rings on the average; the fit range is named above the plot. "
        "Beside it, every channel's exponent and R squared; the whole spectrum is the spectra figure of this page.",
        "On log-log axes a 1/f spectrum is a straight line; its slope is minus the exponent. The dashed line is "
        "the fit; hover over a channel to see its own fit, or click its row in the table (a click on a header "
        "sorts the table), and click an area in the legend to hide or show its channels. The Channels buttons "
        "show the channels faint, or only the average and its fit.",
        "Peaks far above the line (alpha, beta, line noise) pull the fit; a straight line cannot follow a spectrum "
        "that bends, so a line that misses the average at both ends (R squared low) means its exponent describes "
        "the spectrum poorly.",
        "[PSD] slope_freq_min, [PSD] slope_freq_max, [PSD] slope_method and [PSD] slope_step_size; [Filtering] "
        "l_freq decides which low bins the high-pass changes and the fit leaves out.",
        "meg_qc.calculation.metrics.aperiodic.fit", _PSD + "aperiodic_slopes", _FIG + "aperiodic.aperiodic_fit"),
    _subject(
        "aperiodic_distribution",
        "The aperiodic exponent of every channel, one dot per channel colored by its brain area, over a box of "
        "all the channels of the type; R squared in the hover. With QC on, the poor fits (R squared below [PSD] "
        "slope_poor_r_squared) are framed.",
        "Read the dots along the horizontal axis only: their height is spread to keep them apart. The box spans "
        "the middle half of the channels, its line their median.",
        "Channels far from the others, or many poor fits, point to channels whose spectrum is not a clean 1/f "
        "shape.",
        "[PSD] slope_freq_min, [PSD] slope_freq_max, [PSD] slope_method and [PSD] slope_poor_r_squared.",
        "meg_qc.calculation.metrics.aperiodic.fit", _FIG + "aperiodic.aperiodic_distribution"),
    _subject(
        "psd_shares",
        "How the area under the channels' average amplitude spectrum (from the power spectral density (PSD)) "
        "divides: between the noise peaks the calculation found and the rest (Main signal), and between the delta "
        "(0.5 to 4 Hz), theta (4 to 8 Hz), alpha (8 to 12 Hz), beta (12 to 30 Hz) and gamma (30 to 100 Hz) bands, "
        "each as a share of the area from [PSD] freq_min to [PSD] freq_max. A noise peak stands out by at least "
        "its range divided by [PSD] prominence_lvl_pos_avg; its slice is the area within 1 Hz of it.",
        "The View buttons choose the noise peaks or the bands, as a pie or as bars of the same values; each label "
        "gives the area in the spectrum's unit times √Hz (fT·√Hz, fT/cm·√Hz, µV·√Hz). A noise slice includes "
        "the brain signal under the peak, so it is an upper bound of that noise.",
        "A large slice at the power line frequency or its harmonics means strong line noise; a gamma or delta "
        "slice far larger than usual for the recording's condition points to high-frequency noise, muscle "
        "activity, slow drifts or movement.",
        "[PSD] freq_min, [PSD] freq_max, [PSD] psd_step_size, and [PSD] prominence_lvl_pos_avg of the internal "
        "settings.",
        _PSD + "find_number_and_ampl_of_noise_freqs", _PSD + "get_ampl_of_brain_waves", _FIG + "spectra.shares"),
    _subject(
        "digitization_3d",
        "Where everything was measured, in MNE's head frame (x to the right ear, y to the nose, z up), from the "
        "calculation's Digitization table: the MEG sensors at their positions lying flat in their own planes and "
        "the EEG electrodes as small spheres, colored by brain area, MNE's helmet for the system placed by the "
        "recording's device-to-head transform, the digitized head-shape points, the landmarks (NAS, LPA, RPA) and "
        "the head-position coils. No head surface is drawn: the points are what was measured.",
        "Drag to turn it around its vertical axis, click in it and then scroll to zoom; click an entry of the legend "
        "to hide or show it. The facts under the figure say how many points of each kind there are and where they came from (the "
        "recording, the dataset's files, a standard montage).",
        "Head-shape points far from the sensors, landmarks on the wrong side, or sensors outside the helmet mean "
        "the digitization or the device-to-head transform is wrong, and so is every map placed by it.",
        "[EEG] montage decides the electrodes' positions when the recording holds none; the rest comes from the "
        "recording and the dataset.",
        "meg_qc.calculation.positions.digitization", _FIG + "digitization.figure"),
    _subject(
        "gqi_attempts",
        "The Global Quality Index (GQI) of the recording in one attempt, from 0 to 100, and the points each part "
        "took away: the noisy and flat channels (by standard deviation (STD) and peak-to-peak amplitude (PtP)), "
        "the heartbeats and blinks, muscle and the power spectral density (PSD) noise. The GQI is colored by its "
        "value, from red (poor) to green (very good), and always given with its number and a word.",
        "The bar's length is the GQI; the hatched segments after it are the points lost, which add up to 100 with "
        "it. The attempt switch in the top bar shows another attempt.",
        "Many points lost to one part point to its quality metric's page; a GQI that changes between attempts reflects "
        "their settings, not the data.",
        "The weights of the parts ([GlobalQualityIndex] bad_ch_weight, correlation_weight, muscle_weight and "
        "psd_noise_weight), the ranges each part is scored on and [GlobalQualityIndex] correlation_threshold, "
        "as the attempt used them (listed under it).",
        "meg_qc.calculation.metrics.summary_report_GQI.create_summary_report", "meg_qc.report.pages_quality.gqi_bar"),
)


# --------------------------------------------------------------------------- the dataset report


def _dataset(id: str, shows: str, read: str, problem: str, settings: str, *computed_by: str) -> Explanation:
    return Explanation(id, ("dataset",), shows, read, problem, settings, computed_by)


_ALL_DATASET: Tuple[Explanation, ...] = dataset_explanations(
    _dataset, {"fig": _FIG, "units": _UNITS, "std_data": _STD_DATA, "psd": _PSD, "maps": _MAPS})



# --------------------------------------------------------------------------- the multi-dataset report


def _multi(id: str, shows: str, read: str, problem: str, settings: str, *computed_by: str) -> Explanation:
    return Explanation(id, ("multi",), shows, read, problem, settings, computed_by)


_ALL_MULTI: Tuple[Explanation, ...] = multi_explanations(_multi, {"fig": _FIG})

EXPLANATIONS: Dict[str, Explanation] = {e.id: e for e in _ALL + _ALL_REPORT + _ALL_DATASET + _ALL_MULTI}


def explanation(explanation_id: str) -> Explanation:
    """The explanation of ``explanation_id`` (KeyError for an id that has none)."""
    return EXPLANATIONS[explanation_id]


def every_explanation() -> List[Dict[str, object]]:
    """Every explanation as plain data, in this module's order: its id, its
    levels, its four parts and the functions computing what it draws (what
    the documentation reads)."""
    return [asdict(e) for e in EXPLANATIONS.values()]
