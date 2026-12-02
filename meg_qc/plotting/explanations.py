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


_UP = "meg_qc.plotting.universal_plots."
_STD = "meg_qc.calculation.metrics.STD_meg_qc."
_PTP = "meg_qc.calculation.metrics.Peaks_manual_meg_qc."
_PSD = "meg_qc.calculation.metrics.PSD_meg_qc."
_ART = "meg_qc.calculation.metrics.ECG_EOG_meg_qc."
_INIT = "meg_qc.calculation.initial_meg_qc."

_STD_DATA = ("[Filtering] apply_filtering, [Filtering] l_freq, [Filtering] h_freq and [Filtering] "
             "downsample_to_hz set the data it is computed on, [GENERAL] data_crop_tmin and [GENERAL] "
             "data_crop_tmax the part of the recording, and [EEG] reference_method the reference of EEG channels.")
_PTP_METHOD = ("Within each stretch, peaks are the points that stand out from the signal around them by at least "
               "(largest value minus smallest value) divided by [PTP_manual] ptp_thresh_lvl; each positive peak "
               "is paired with the nearest negative peak at most [PTP_manual] max_pair_dist_sec / 2 seconds away, "
               "and the amplitude is the mean difference of the pairs (without a pair, the highest positive minus "
               "the lowest negative peak; without peaks on both sides, 0).")
_EPOCHS = ("The epochs are cut from the filtered recording, not resampled: [Epoching] epoching_strategy, "
           "[Epoching] fixed_epoch_duration, [Epoching] epoch_tmin and [Epoching] epoch_tmax decide them.")
_TOPO_3D_READ = ("Dots run from blue (the lowest value) to red (the highest), on a scale from the lowest to the "
                 "highest value of the figure; hover over a dot for each channel's own value. Drag to turn the "
                 "head and scroll to zoom; the buttons under the figure draw a solid cap behind the dots and "
                 "change the color map.")
_TOPO_2D_READ = ("The head is seen from above, nose up (oriented by the channels' brain areas); between the "
                 "sensors the colors are interpolated, so only the sensors' own values were measured. Blue is the "
                 "lowest value and red the highest; hover over a sensor for its value. The View buttons fit the "
                 "map to the head or show it flattened, with the interpolated field or with colored dots only, "
                 "and the Color map buttons change its colors.")
_MAP_READ = ("Rows are channels, sorted by their median over the epochs (highest at the top), and columns are "
             "epochs; the color scale runs from the 2nd to the 98th percentile of all cells, so a few extreme "
             "cells do not wash out the rest. The top strip gives each epoch's median over the channels with "
             "the bands holding the middle 50 % and 90 % of them, the right strip each channel's median over the "
             "epochs; the Top and Right buttons switch those lines to the mean or the 95th percentile, and the "
             "Channels buttons put the rows in their natural order.")
_TOPO_COMBINED = ("Channels at the same position, such as the two planar gradiometers of a MEGIN sensor, are "
                  "one dot holding their mean.")
_ECG_REFERENCE = ("the electrocardiogram (ECG) reference: the recorded ECG channel, MNE's ECG reconstructed from "
                  "the magnetometers when no usable channel was recorded, or a plugin's heartbeat component "
                  "(MEGnet), as the tab and the run's notes say")
_EOG_REFERENCE = ("the electrooculogram (EOG) reference: the EOG channel carrying the most blinks, chosen by the "
                  "blinks' shape, or a plugin's blink component (MEGnet), as the tab and the run's notes say")


_ALL: Tuple[Explanation, ...] = (
    _subject(
        "sensors_3d",
        "The position of every channel of the recording in three dimensions, as the calculation stored it in the "
        "channel table, colored by the brain area (lobe) MEEGqc assigns to it.",
        "Drag to turn the view and scroll to zoom; hover over a dot for its channel's name (channels at the same "
        "position are one dot naming each of them). Click a brain area in the legend to hide or show its "
        "channels. On MEGIN systems magnetometer names end in 1 (MEG0111) and gradiometer names in 2 or 3 "
        "(MEG0112, MEG0113).",
        "Dots in a line or a flat sheet, all at one point, or far from the others mean the channel positions are "
        "missing or wrong in the recording, so every topographic map of the report is wrong too. Missing dots "
        "are channels without a position.",
        "[GENERAL] ch_types decides the channel types drawn and [EEG] montage the positions of the EEG "
        "electrodes; the MEG sensors' positions come from the recording itself.",
        _UP + "plot_sensors_3d_csv", _INIT + "chs_dict_to_csv"),
    _subject(
        "sensors_2d",
        "The same channel positions on a flattened head seen from above, nose up, colored by the brain area "
        "(lobe) MEEGqc assigns to each channel.",
        "Each dot is a channel; hover for its name. The flattening keeps each channel's direction from the top "
        "of the head and its angle from it, then shrinks the layout to fit inside the head outline, so distances "
        "near the edge are compressed. Click a brain area in the legend to hide or show its channels.",
        "Brain areas mixed together or on the wrong side mean the channel names or positions are not those "
        "MEEGqc expects, so the brain areas of the other figures are wrong too.",
        "[GENERAL] ch_types decides the channel types drawn and [EEG] montage the positions of the EEG "
        "electrodes.",
        _UP + "plot_sensors_2d_csv", "meg_qc.plotting.topomap_2d.make_flat_sensor_figure"),
    _subject(
        "std_topomap_3d",
        "The standard deviation (STD) of every channel over the whole recording, at the channel's position, one "
        "channel type at a time, in " + _UNITS + ". " + _TOPO_COMBINED,
        _TOPO_3D_READ,
        "A channel much redder than its neighbors is noisy, and one much bluer may be flat or disconnected. A "
        "large red area at one side of the head often comes from a source of interference or from muscle "
        "activity near it.",
        _STD_DATA,
        _STD + "get_std_all_data", _UP + "plot_3d_topomap_std_ptp_csv"),
    _subject(
        "std_topomap_2d",
        "The standard deviation (STD) of every channel over the whole recording on a flattened head, one channel "
        "type at a time, in " + _UNITS + ". " + _TOPO_COMBINED,
        _TOPO_2D_READ,
        "A single sensor much redder than its neighbors is a noisy channel; one much bluer may be flat or "
        "disconnected. A red area at one side of the head often comes from interference or from muscle activity "
        "near it.",
        _STD_DATA,
        _STD + "get_std_all_data", _UP + "plot_2d_topomap_std_ptp_csv",
        "meg_qc.plotting.topomap_2d.make_flat_topomap_figure"),
    _subject(
        "std_distribution",
        "The standard deviation (STD) of every channel over the whole recording, one dot per channel colored by "
        "its brain area, over a box of all the channels of the type, in " + _UNITS + ".",
        "Read the dots along the horizontal axis only: their height is random, to keep them apart. The box spans "
        "the middle half of the channels, with their median as its line; hover over a dot for its channel and "
        "value, and click a brain area in the legend to hide or show its channels.",
        "Dots far to the right of the box are channels with an unusually large STD (noisy); dots far to its left, "
        "near zero, are channels with almost no signal (flat). The QC summary lists the channels beyond the "
        "limits [STD] std_lvl sets.",
        _STD_DATA + " [STD] std_lvl does not change the figure.",
        _STD + "get_std_all_data", _UP + "boxplot_all_time_csv"),
    _subject(
        "std_channel_epoch_map",
        "The standard deviation (STD) of every channel in every epoch, in " + _UNITS + ", as a map of channels "
        "by epochs, with a profile of the epochs above it and one of the channels beside it.",
        _MAP_READ,
        "A row bright across all epochs is a channel noisy for the whole recording, and a dark row a flat one; a "
        "column bright for many channels is an epoch disturbed for all of them (a movement, a burst of "
        "interference), which the top strip shows as a peak.",
        _STD_DATA + " " + _EPOCHS,
        _STD + "get_std_epochs", _INIT + "Epoch_meg", _UP + "boxplot_epoched_xaxis_channels_csv"),
    _subject(
        "ptp_topomap_3d",
        "The peak-to-peak amplitude (PtP) of every channel over the whole recording, at the channel's position, "
        "one channel type at a time, in " + _UNITS + ". " + _PTP_METHOD + " " + _TOPO_COMBINED,
        _TOPO_3D_READ,
        "A channel much redder than its neighbors swings much more than they do (noise, jumps); one much bluer "
        "swings much less (flat). A channel with one large slow excursion can read low, because its peaks are "
        "measured against its whole range.",
        "[PTP_manual] ptp_thresh_lvl and [PTP_manual] max_pair_dist_sec change the amplitudes. " + _STD_DATA,
        _PTP + "get_ptp_all_data", _PTP + "peak_to_peak_amplitudes", _UP + "plot_3d_topomap_std_ptp_csv"),
    _subject(
        "ptp_topomap_2d",
        "The peak-to-peak amplitude (PtP) of every channel over the whole recording on a flattened head, one "
        "channel type at a time, in " + _UNITS + ". " + _PTP_METHOD,
        _TOPO_2D_READ,
        "A sensor much redder than its neighbors swings much more than they do (noise, jumps); one much bluer "
        "swings much less (flat). A channel with one large slow excursion can read low, because its peaks are "
        "measured against its whole range.",
        "[PTP_manual] ptp_thresh_lvl and [PTP_manual] max_pair_dist_sec change the amplitudes. " + _STD_DATA,
        _PTP + "get_ptp_all_data", _PTP + "peak_to_peak_amplitudes", _UP + "plot_2d_topomap_std_ptp_csv"),
    _subject(
        "ptp_distribution",
        "The peak-to-peak amplitude (PtP) of every channel over the whole recording, one dot per channel colored "
        "by its brain area, over a box of all the channels of the type, in " + _UNITS + ". " + _PTP_METHOD,
        "Read the dots along the horizontal axis only: their height is random, to keep them apart. The box spans "
        "the middle half of the channels, with their median as its line; hover over a dot for its channel and "
        "value, and click a brain area in the legend to hide or show its channels.",
        "Dots far to the right of the box are channels that swing much more than the others (noisy); dots near "
        "zero are flat channels. The QC summary lists the channels beyond the limits [PTP_manual] std_lvl sets.",
        "[PTP_manual] ptp_thresh_lvl and [PTP_manual] max_pair_dist_sec change the amplitudes. " + _STD_DATA
        + " [PTP_manual] std_lvl does not change the figure.",
        _PTP + "get_ptp_all_data", _PTP + "peak_to_peak_amplitudes", _UP + "boxplot_all_time_csv"),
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
        _UP + "boxplot_epoched_xaxis_channels_csv"),
    _subject(
        "psd_spectra",
        "The power spectral density (PSD) of every channel, shown as its square root, the amplitude spectral "
        "density (fT/√Hz for magnetometers, fT/cm/√Hz for planar gradiometers, fT/√Hz for axial gradiometers, "
        "µV/√Hz for EEG), one line per channel colored by its brain area. It is computed (with Welch's method by "
        "default) on the filtered recording, in windows of 1 / [PSD] psd_step_size seconds.",
        "The horizontal axis is frequency, the vertical the amplitude at that frequency; hover for a channel's "
        "value and click a brain area in the legend to hide or show its channels. The buttons under the figure "
        "make either axis logarithmic, which shows the many decades of a spectrum at once.",
        "Sharp peaks shared by many channels are interference at fixed frequencies: the power line (50 or 60 Hz) "
        "and its harmonics, or the head localization coils of a MEGIN system (fixed frequencies from about 80 "
        "Hz up). One line far above the others is a noisy channel; one far below is flat. A spectrum falling "
        "steeply at its ends shows the filter's edges.",
        "[PSD] freq_min, [PSD] freq_max and [PSD] psd_step_size set the frequencies, and [Filtering] "
        "apply_filtering, [Filtering] l_freq and [Filtering] h_freq the data (filtered, not resampled); the "
        "method is [PSD] method of the internal settings.",
        _PSD + "PSD_meg_qc", _PSD + "get_nfft_nperseg", _UP + "Plot_psd_csv"),
    _subject(
        "psd_noise_pie",
        "How much of the area under the channels' average amplitude spectrum (from the power spectral density "
        "(PSD)) lies in its noise peaks. A noise peak is a peak of the average spectrum that stands out by at "
        "least its range divided by [PSD] prominence_lvl_pos_avg; its slice is the area within 1 Hz of it (two "
        "peaks closer than that split at the lowest point between them), as a share of the area from [PSD] "
        "freq_min to [PSD] freq_max. Main signal is the rest.",
        "Each slice is a share of the whole area; its label gives the peak's frequency and its area. The area of a "
        "noise slice includes the brain signal under the peak, so a slice is an upper bound of that noise.",
        "A large slice at the power line frequency (50 or 60 Hz) or its harmonics means strong line noise; many "
        "slices mean many interference frequencies. The QC summary lists every peak with its share.",
        "[PSD] freq_min, [PSD] freq_max and [PSD] psd_step_size set the spectrum, and [PSD] "
        "prominence_lvl_pos_avg of the internal settings how far a peak must stand out (a higher value finds "
        "more peaks).",
        _PSD + "find_number_and_ampl_of_noise_freqs", _PSD + "find_noisy_freq_bands_simple",
        _PSD + "split_blended_freqs_at_the_lowest_point", _UP + "plot_pie_chart_freq_csv"),
    _subject(
        "psd_bands_pie",
        "How the area under the channels' average amplitude spectrum (from the power spectral density (PSD)) "
        "divides into the delta (0.5 to 4 Hz), theta (4 to 8 Hz), alpha (8 to 12 Hz), beta (12 to 30 Hz) and "
        "gamma (30 to 100 Hz) bands, each as a share of the area from [PSD] freq_min to [PSD] freq_max; other "
        "frequencies is the rest, when the bands leave one.",
        "Each slice is a band's share; its label gives the band's area. A frequency on the edge of two bands "
        "counts in both. The bands are fixed; the shares depend on the recording's state (eyes open or closed, "
        "task, sleep) as much as on its quality.",
        "A gamma or other frequencies slice far larger than usual for the recording's condition points to "
        "high-frequency noise or muscle activity; a delta slice far larger than usual to slow drifts or movement.",
        "[PSD] freq_min and [PSD] freq_max set the whole the shares are taken of, and [PSD] psd_step_size the "
        "frequency resolution.",
        _PSD + "get_ampl_of_brain_waves", _PSD + "get_bands_amplitude_per_ch", _UP + "plot_pie_chart_freq_csv"),
    _subject(
        "psd_mains_topomap_3d",
        "For every channel, the amplitude spectral density (from the power spectral density (PSD)) at the power "
        "line frequency divided by the channel's own median amplitude from 1 to 40 Hz, at the channel's "
        "position. The line frequency is the 45 to 65 Hz bin where the channels' median spectrum is highest. "
        + _TOPO_COMBINED,
        _TOPO_3D_READ + " A ratio of 1 means no more amplitude at the line frequency than in the low frequencies.",
        "Channels with a much higher ratio than the rest pick up more line noise: a sensor near a power cable or a "
        "piece of equipment, or a channel with a poor contact.",
        "[PSD] freq_min, [PSD] freq_max and [PSD] psd_step_size set the spectrum the ratio is read from; the bands "
        "used are fixed.",
        "meg_qc.summaries.mains_peak_ratio", _UP + "plot_3d_topomap_psd_csv"),
    _subject(
        "psd_mains_topomap_2d",
        "For every channel, the amplitude spectral density (from the power spectral density (PSD)) at the power "
        "line frequency divided by the channel's own median amplitude from 1 to 40 Hz, on a flattened head. The "
        "line frequency is the 45 to 65 Hz bin where the channels' median spectrum is highest.",
        "The head is seen from above, nose up, the colors interpolated between the sensors; blue is the lowest "
        "ratio and red the highest, and hover over a sensor for its value (the View and Color map buttons change "
        "the map's shape and colors). A ratio of 1 means no more amplitude at the line frequency than in the low "
        "frequencies.",
        "Sensors with a much higher ratio than the rest pick up more line noise: a sensor near a power cable or a "
        "piece of equipment, or a channel with a poor contact.",
        "[PSD] freq_min, [PSD] freq_max and [PSD] psd_step_size set the spectrum the ratio is read from; the bands "
        "used are fixed.",
        "meg_qc.summaries.mains_peak_ratio", _UP + "plot_2d_topomap_psd_csv"),
    _subject(
        "ecg_reference_trace",
        "The signal of " + _ECG_REFERENCE + ", over the whole recording, with a dot on each heartbeat found on "
        "it; the title gives the number of heartbeats and their rate per minute.",
        "Zoom into a few seconds to see the beats: each should carry one dot. A recorded ECG is in volts; one "
        "reconstructed from the magnetometers is MNE's average of them, in tesla although the axis is labeled V; "
        "a plugin's component is in arbitrary units.",
        "Dots missing from clear beats, dots on noise, long stretches without beats or a rate far from 40 to 100 "
        "per minute mean the heartbeats were not found reliably, and the ECG figures and values of this tab "
        "are not to be trusted. A recorded channel is checked for this: when its beats vary too much in height, "
        "or too many intervals are longer than 1.6 s or shorter than 0.6 s, it counts as noisy.",
        "[ECG] fixed_channel_names and [ECG] eeg_typed_channels choose the channel, [ECG] height_multiplier how "
        "high a beat must be, [ECG] allowed_range_of_peaks_stds and [ECG] n_breaks_bursts_allowed_per_10min when "
        "the channel counts as noisy, and [ECG] drop_bad_ch whether a noisy channel is replaced by the "
        "reconstruction; [MEGNET] ecg decides when MEGnet's component is used.",
        _ART + "get_ECG_data_choose_method", _ART + "detect_noisy_ecg", _ART + "check_3_conditions",
        _ART + "reconstruct_ecg_and_check", _UP + "plot_ECG_EOG_channel_csv"),
    _subject(
        "ecg_mean_wave",
        "The average heartbeat of " + _ECG_REFERENCE + ": the signal around every heartbeat found on it, "
        "averaged. When the average has the shape of a heartbeat, a second line gives it shifted to the time "
        "its peak has on the MEG channels, which is the version the channels are correlated with.",
        "Time 0 is the heartbeat as detected; the shift moves the average so that it lines up with the "
        "heartbeat's signal on the MEG channels. The title says whether the shape check failed.",
        "A flat, noisy or many-peaked average means the heartbeats were not found reliably: the title then says "
        "the shape check failed, and the channels are not ranked against it.",
        "[ECG] ecg_epoch_tmin and [ECG] ecg_epoch_tmax of the internal settings set the window around each beat, "
        "and [ECG] thresh_lvl_peakfinder and [ECG] max_n_peaks_allowed_for_avg (internal) the shape check.",
        _ART + "check_mean_wave", _ART + "find_mean_rwave_blink", _ART + "align_mean_rwave",
        _UP + "plot_mean_rwave_csv"),
    _subject(
        "ecg_affected_channels",
        "Every channel's average over the heartbeats of " + _ECG_REFERENCE + ", smoothed, in " + _UNITS
        + ". The channels of a type are split into three figures of nearly equal size, most, moderately and "
        "least affected, by their similarity score: the absolute correlation of the channel's average with the mean "
        "heartbeat times the channel's amplitude ratio (its peak-to-peak range over the mean range of all the "
        "channels of the type).",
        "Each line is a channel colored by its brain area; the three figures share one vertical scale, so their "
        "sizes can be compared. Hover over a line for the channel's correlation, p-value, amplitude ratio and "
        "similarity score.",
        "Clear heartbeat shapes of large size in the most affected channels mean the heartbeat reaches the "
        "sensors strongly; if the least affected channels show them too, the whole recording carries it.",
        "[ECG] gaussian_sigma sets the smoothing and [ECG] ecg_epoch_tmin and [ECG] ecg_epoch_tmax of the internal "
        "settings the window; the reference is chosen as for the ECG trace.",
        _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation",
        _ART + "find_affected_by_amplitude_ratio", _ART + "find_affected_by_similarity_score",
        _UP + "split_affected_into_3_groups_csv", _UP + "plot_artif_per_ch_3_groups"),
    _subject(
        "ecg_topomap_3d",
        "For every channel, the absolute correlation between its average over the heartbeats of "
        + _ECG_REFERENCE + " (smoothed) and the mean heartbeat aligned with the channels, from 0 to 1, at the "
        "channel's position. " + _TOPO_COMBINED,
        _TOPO_3D_READ,
        "High values on a few channels close to the heart are expected; high values over most of the head mean "
        "the heartbeat reaches most of the recording strongly.",
        "[ECG] gaussian_sigma sets the smoothing and [ECG] ecg_epoch_tmin and [ECG] ecg_epoch_tmax of the internal "
        "settings the window; the reference is chosen as for the ECG trace.",
        _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation",
        _UP + "plot_3d_topomap_ecg_eog_csv"),
    _subject(
        "ecg_topomap_2d",
        "For every channel, the absolute correlation between its average over the heartbeats of "
        + _ECG_REFERENCE + " (smoothed) and the mean heartbeat aligned with the channels, from 0 to 1, on a "
        "flattened head.",
        _TOPO_2D_READ,
        "High values on a few channels close to the heart are expected; high values over most of the head mean "
        "the heartbeat reaches most of the recording strongly.",
        "[ECG] gaussian_sigma sets the smoothing and [ECG] ecg_epoch_tmin and [ECG] ecg_epoch_tmax of the internal "
        "settings the window; the reference is chosen as for the ECG trace.",
        _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation",
        _UP + "plot_2d_topomap_ecg_eog_csv"),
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
        _UP + "plot_reference_components_csv", "meg_qc.plugins.megnet.run.pick_components"),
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
        _UP + "plot_ECG_EOG_channel_csv"),
    _subject(
        "eog_mean_wave",
        "The average blink of " + _EOG_REFERENCE + ": the signal around every blink found on it, averaged; the "
        "title gives the number of blinks and their rate per minute.",
        "Time 0 is the blink as detected; a blink rises and falls back within about half a second.",
        "A flat, noisy or many-peaked average means the blinks were not found reliably, and the channels are not "
        "ranked against it.",
        "[EOG] eog_epoch_tmin and [EOG] eog_epoch_tmax of the internal settings set the window around each blink, "
        "and [EOG] thresh_lvl_peakfinder and [EOG] max_n_peaks_allowed_for_avg (internal) the shape check.",
        _ART + "check_mean_wave", _ART + "find_mean_rwave_blink", _UP + "plot_mean_rwave_csv"),
    _subject(
        "eog_affected_channels",
        "Every channel's average over the blinks of " + _EOG_REFERENCE + ", smoothed, in " + _UNITS + ". The "
        "channels of a type are split into three figures of nearly equal size, most, moderately and least "
        "affected, by their similarity score: the absolute correlation of the channel's average with the mean blink times the "
        "channel's amplitude ratio (its peak-to-peak range over the mean range of all the channels of the type).",
        "Each line is a channel colored by its brain area; the three figures share one vertical scale, so their "
        "sizes can be compared. Hover over a line for the channel's correlation, p-value, amplitude ratio and "
        "similarity score.",
        "Large blink shapes in the most affected channels (usually the front ones) mean blinks reach the sensors "
        "strongly; if the least affected channels show them too, blinks reach the whole recording.",
        "[EOG] gaussian_sigma sets the smoothing and [EOG] eog_epoch_tmin and [EOG] eog_epoch_tmax of the internal "
        "settings the window; the reference is chosen as for the EOG trace.",
        _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation",
        _ART + "find_affected_by_amplitude_ratio", _ART + "find_affected_by_similarity_score",
        _UP + "split_affected_into_3_groups_csv", _UP + "plot_artif_per_ch_3_groups"),
    _subject(
        "eog_topomap_3d",
        "For every channel, the absolute correlation between its average over the blinks of " + _EOG_REFERENCE
        + " (smoothed) and the mean blink, from 0 to 1, at the channel's position. " + _TOPO_COMBINED,
        _TOPO_3D_READ,
        "High values over the front of the head, near the eyes, are expected; high values far from the eyes "
        "mean blinks reach much of the recording.",
        "[EOG] gaussian_sigma sets the smoothing and [EOG] eog_epoch_tmin and [EOG] eog_epoch_tmax of the internal "
        "settings the window; the reference is chosen as for the EOG trace.",
        _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation",
        _UP + "plot_3d_topomap_ecg_eog_csv"),
    _subject(
        "eog_topomap_2d",
        "For every channel, the absolute correlation between its average over the blinks of " + _EOG_REFERENCE
        + " (smoothed) and the mean blink, from 0 to 1, on a flattened head.",
        _TOPO_2D_READ,
        "High values over the front of the head, near the eyes, are expected; high values far from the eyes "
        "mean blinks reach much of the recording.",
        "[EOG] gaussian_sigma sets the smoothing and [EOG] eog_epoch_tmin and [EOG] eog_epoch_tmax of the internal "
        "settings the window; the reference is chosen as for the EOG trace.",
        _ART + "calculate_artifacts_on_channels", _ART + "find_affected_by_correlation",
        _UP + "plot_2d_topomap_ecg_eog_csv"),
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
        _UP + "plot_muscle_csv"),
    _subject(
        "head_displacement",
        "How the head moved, once per second, from continuous head localization (cHPI) or the positions the "
        "system recorded: above, how far the head's origin (between the ears) is from where it was at the start; "
        "below, the framewise displacement (FD), the summed changes of the three translations and the three "
        "rotations from one second to the next, rotations as arcs on a sphere of [Head_movement] fd_radius_mm "
        "(MRIQC's measure).",
        "Both are in mm. The dashed lines are the thresholds the QC summary counts against: the share of the "
        "recording above the displacement threshold, and the seconds whose FD is above its threshold.",
        "A displacement that grows steadily is a slow drift of the head; steps are sudden movements, which FD "
        "shows as spikes. A movement of several millimeters changes which sensors pick up a brain source.",
        "[Head_movement] displacement_threshold_mm, [Head_movement] fd_threshold_mm and [Head_movement] "
        "fd_radius_mm; [Head_movement] chpi_step, [Head_movement] gof_limit and [Head_movement] dist_limit_mm "
        "decide the positions of a MEGIN recording.",
        "meg_qc.calculation.metrics.Head_meg_qc.head_positions", "meg_qc.calculation.metrics.Head_meg_qc.motion_table",
        _UP + "plot_head_motion_csv"),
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
        _UP + "plot_head_motion_csv"),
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
        _UP + "plot_head_fit_csv"),
    _subject(
        "stimulus_channel",
        "One stimulus (trigger) channel over the recording. A channel holding 2 to 30 different event codes "
        "above 0 gets a row per code, marking the samples that hold it; the title and legend count its events, "
        "each a run of consecutive samples holding one code. Any other channel is drawn as a line of its values.",
        "Each marker is a sample holding the row's code (with the report option --stimulus-as-events, a line "
        "from an event's first sample to its last); hover for the code, the time and the count.",
        "Codes the experiment does not use, far fewer or more events than trials, or a channel that only drifts "
        "(a line) mean the triggers were not recorded as expected; such a channel can carry noise rather than "
        "events.",
        "[GENERAL] data_crop_tmin and [GENERAL] data_crop_tmax set the part of the recording; which channels are "
        "stimulus channels comes from the recording.",
        _INIT + "stim_data_to_df", _UP + "plot_stim_csv", _UP + "id_events"),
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
        _INIT + "Epoch_meg", _UP + "plot_stim_events_comparison_table"),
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
        _INIT + "stim_data_to_df", _UP + "plot_stim_events_comparison_table"),
    _subject(
        "events_bids_summary",
        "The events of the recording's BIDS events file (its _events.tsv), by code, with their trial types and "
        "their total.",
        "Each row is an event code with the trial type the file gives it.",
        "Counts that differ from those of the stimulus channel (the table beside it) mean the events file and the "
        "triggers disagree: one of them misses events or holds extra ones.",
        "No setting changes it: it is read from the recording's events file.",
        _INIT + "bids_events_info", _UP + "plot_stim_events_comparison_table"),
    _subject(
        "events_timeline",
        "The events over time: a row per event code of the recording's BIDS events file, with a diamond at each "
        "event's onset, and a row per stimulus channel with events, holding one square at time 0 that gives its "
        "number of events by code (a summary, not their times).",
        "Read the diamonds along the time axis; the squares only name each channel's counts. Hover for an event's "
        "trial type and time, or a channel's counts; click a legend entry to hide or show it.",
        "Gaps in the diamonds where the experiment ran, events after the recording ended or a code that appears "
        "only part of the time mean the events file does not match the recording.",
        "[Epoching] event_dur sets which pulses count in the stimulus channels' summaries; [GENERAL] "
        "data_crop_tmin and [GENERAL] data_crop_tmax set the part of the recording.",
        _INIT + "bids_events_info", _INIT + "stim_data_to_df", _UP + "plot_event_timeline"),
    _subject(
        "events_per_id",
        "For each event code, the events found (before MNE made the epochs) beside the epochs used (after it "
        "dropped events too close to the recording's edges and merged or dropped events at the same sample).",
        "Each pair of bars is a code; the numbers above them are the counts.",
        "A red bar much lower than its blue one means many events of that code were lost to the edges or "
        "merged; a code with no epochs is not in the epoch-based figures at all.",
        "[Epoching] event_repeated, [Epoching] epoch_tmin and [Epoching] epoch_tmax, and the settings that choose "
        "the events ([Epoching] stim_channel, [Epoching] event_dur, [Epoching] epoching_strategy).",
        _INIT + "Epoch_meg", _UP + "plot_event_count_bar"),
)

#: Every explanation, by id.
EXPLANATIONS: Dict[str, Explanation] = {e.id: e for e in _ALL}


def explanation(explanation_id: str) -> Explanation:
    """The explanation of ``explanation_id`` (KeyError for an id that has none)."""
    return EXPLANATIONS[explanation_id]


def every_explanation() -> List[Dict[str, object]]:
    """Every explanation as plain data, in this module's order: its id, its
    levels, its four parts and the functions computing what it draws (what
    the documentation reads)."""
    return [asdict(e) for e in _ALL]
