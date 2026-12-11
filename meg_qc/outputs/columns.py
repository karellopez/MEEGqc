"""What every column of every MEEGqc table holds: the ONE place that
describes them (roadmap 2.4, MEEGQC_NEXT_ROUND_PLAN section 14 level B).

:data:`COLUMNS` maps each kind of table (:data:`meg_qc.outputs.kinds.KINDS`,
form ``table``) to its columns, in the order a table has them, each with a
sentence saying what it holds. A key is a column's name, or a TEMPLATE of
names whose ``{value}`` parts are filled in from the name
(:data:`VALUES` says what each may be): ``STD epoch_{n}`` describes
``STD epoch_0``, ``STD epoch_1``, ... and its text says "epoch {n}", filled
with the column's number. The first key that names a column describes it, so
a catch-all such as ``{channel}`` (a column named after a channel) comes last.

The BIDS layout writes these sentences into one JSON per kind of table at
the top of its derivative dataset, which BIDS applies to every recording's
table of that name (:func:`sidecar`). The summaries' fixed tables take their
columns, in order, from here (:func:`names`). Units are said in the text:
amplitudes are in the units MNE reads (T for magnetometers, T/m for
gradiometers, V for EEG) unless the text says otherwise.

Pure data and string functions: no I/O, nothing imported from MEEGqc.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Mapping, Optional, Sequence

#: What a ``{value}`` in a column template may be.
VALUES: Dict[str, str] = {
    "n": r"[0-9]+",
    "frequency": r"[0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?",
    "seconds": r"-?[0-9]+(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?",
    "low": r"[0-9]+(?:\.[0-9]+)?",
    "high": r"[0-9]+(?:\.[0-9]+)?",
    "band": r"[a-z]+",
    "type": r"mag|grad|eeg",
    "metric": r"STD|PTP",
    "flag": r"noisy|flat",
    "reference": r"ECG|EOG",
    "part": r"ch|corr|mus|psd",
    "setting": r"std_lvl|ptp_lvl|std_epoch_lvl|ptp_epoch_lvl",
    "channel": r".+",
}

_UNITS = "T (magnetometers), T/m (gradiometers) or V (EEG)"
_ASD_UNITS = "T/sqrt(Hz), T/m/sqrt(Hz) or V/sqrt(Hz)"

# --------------------------------------------------------------------------- #
# The per-channel tables (one row per channel, built from MEEGqc's channel
# record): every metric writes every column, filling only its own.
# --------------------------------------------------------------------------- #
_CHANNEL_HEAD: Dict[str, str] = {
    "": "Unnamed index: 0 in every row (each channel's row was a table of its own before the "
        "channels were joined).",
    "Name": "Channel name.",
    "Type": "Channel type: mag (magnetometer), grad (gradiometer) or eeg.",
    "Lobe": "Brain area the channel is over, as MEEGqc groups the sensors (for example Left "
            "Frontal); All channels on a MEG system MEEGqc has no grouping for.",
    "Lobe Color": "Color the reports draw the channel's area in (hexadecimal RGB).",
    "System": "The system the recording was made with, as the recording states it: Vectorview, TRIUX or "
              "MEGIN 306 (a MEGIN system whose model the recording does not name), Neuromag 122, CTF 275 (or "
              "151, 64), 4D Magnes 3600 (or 2500), KIT, another MEG system MNE knows, MEG (one it does not), "
              "or EEG. Outputs of MEEGqc 1.2.0 and earlier hold TRIUX (any MEGIN system with 102 magnetometers "
              "and 204 gradiometers), CTF, EEG or OTHER.",
    "Sensor_location_0": "Sensor position, x (m), from the recording's channel information (device "
                         "coordinates for MEG, head coordinates for EEG).",
    "Sensor_location_1": "Sensor position, y (m).",
    "Sensor_location_2": "Sensor position, z (m).",
    "Time series": "Empty: not filled by this version (a field of MEEGqc's channel record that no metric "
                   "fills); the channel's signal is in the recording itself.",
    "STD all": f"Standard deviation of the channel's whole analyzed signal, in {_UNITS} (filled in "
               "the STDs table, empty in the others).",
    "STD epoch": "Empty: the STDs table gives the per-epoch values in STD epoch_<n> columns "
                 "(and keeps this column empty when the recording was not epoched).",
    "STD epoch_{n}": "Standard deviation of the channel's signal in epoch {n}, in the units of STD all.",
    "PtP all": "Peak-to-peak amplitude of the channel's whole analyzed signal: the mean amplitude "
               "of the pairs of neighboring positive and negative peaks MEEGqc finds, in "
               f"{_UNITS} (filled in the PtPsManual table, empty in the others).",
    "PtP epoch": "Empty: the PtPsManual table gives the per-epoch values in PtP epoch_<n> columns "
                 "(and keeps this column empty when the recording was not epoched).",
    "PtP epoch_{n}": "Peak-to-peak amplitude of the channel in epoch {n}, in the units of PtP all.",
    "PSD": "Empty: the PSDs table gives the spectrum in PSD_Hz_<frequency> columns.",
    "PSD_Hz_{frequency}": "Amplitude spectral density of the channel at {frequency} Hz: the square root "
                          f"of its power spectral density (Welch), in {_ASD_UNITS}.",
    "Freq": "Empty: the PSDs table gives the frequencies in Freq_<n> columns.",
    "Freq_{n}": "Frequency (Hz) of the spectrum's value number {n} (the n-th PSD_Hz column).",
}

_ARTIFACT: Dict[str, str] = {}
for _kind, _what in (("ecg", "heartbeat"), ("eog", "blink")):
    _ARTIFACT.update({
        f"mean_{_kind}": f"Empty: the {_kind.upper()}s tables give the channel's average {_what} in "
                         f"mean_{_kind}_sec_<seconds> columns.",
        f"mean_{_kind}_sec_{{seconds}}": f"The channel's signal averaged over every detected {_what}, "
                                         f"{{seconds}} s from the {_what}, in {_UNITS}.",
        f"smoothed_mean_{_kind}": f"Empty: the {_kind.upper()}s tables give it in "
                                  f"smoothed_mean_{_kind}_sec_<seconds> columns.",
        f"smoothed_mean_{_kind}_sec_{{seconds}}": f"The channel's average {_what} at {{seconds}} s, "
                                                  "smoothed (Gaussian), as the correlation uses it.",
        f"{_kind}_corr_coeff": f"Pearson correlation of the channel's smoothed average {_what} with the "
                               f"{_kind.upper()} reference's average {_what} (filled in the "
                               f"{_kind.upper()}s tables).",
        f"{_kind}_pval": "p-value of that correlation.",
        f"{_kind}_amplitude_ratio": f"Peak-to-peak amplitude of the channel's smoothed average {_what} "
                                    "over the mean of all channels' (1: an average channel).",
        f"{_kind}_similarity_score": "The correlation times the amplitude ratio: how strongly and how "
                                     f"alike the {_what} shows on the channel.",
    })

_CHANNEL_TAIL: Dict[str, str] = {
    "Muscle": "Empty: not filled by this version (a field of MEEGqc's channel record that no metric fills); "
              "the muscle metric scores the recording, not each channel: its z-scores are in the Muscle "
              "table (desc-Muscle), one row per sample.",
    "Head": "Empty: not filled by this version (a field of MEEGqc's channel record that no metric fills); "
            "head movement is the recording's, not a channel's: it is in the Head and HeadMotion tables "
            "(desc-Head, desc-HeadMotion; in the BIDS layout the head motion is also the motion file).",
}

#: The columns of every per-channel table, in their order.
_CHANNEL = {**_CHANNEL_HEAD, **_ARTIFACT, **_CHANNEL_TAIL}


def _epoch_matrix(what: str) -> Dict[str, str]:
    return {
        "": "Channel name; below the channels, in the tables of flagged epochs, three summary rows "
            "(number of channels flagged, percent of channels flagged, and whether more than the "
            "allowed percent were, which makes the epoch flagged).",
        "{n}": what,
        "mean": "",  # filled per kind below
    }


def _flagged(metric: str, adjective: str, comparison: str) -> Dict[str, str]:
    table = _epoch_matrix(
        f"Epoch {{n}}: True when the channel's {metric} in the epoch was {comparison} times its mean "
        f"{metric} over the epochs (the channel is {adjective} there), else False; in the summary rows "
        "the count, the percent, and True when more than the allowed percent of channels were.")
    table[""] = (f"Channel name; below the channels, three summary rows: number {adjective} channels (how many "
                 f"channels are {adjective} in the epoch), % {adjective} channels (their percent of the "
                 f"channels), and {adjective} < <N> perc, where N is the allowed percent "
                 f"(allow_percent_noisy_flat_epochs): True when MORE than N percent of the channels are "
                 f"{adjective} in the epoch, which makes the epoch {adjective} (epoch_too_{adjective} in the "
                 "simple metrics), whatever the less-than sign in the row's name suggests.")
    table["mean"] = (f"Share of the epochs (0 to 1) in which the channel is {adjective}: the mean of its epoch "
                     "columns; empty in the summary rows.")
    return table


def _ratio(metric: str) -> Dict[str, str]:
    table = _epoch_matrix(f"Epoch {{n}}: the channel's {metric} in the epoch over its mean {metric} "
                          "over the epochs.")
    table["mean"] = f"The channel's mean {metric} over the epochs, in {_UNITS}."
    return table


def _bands(what: str) -> Dict[str, str]:
    return {
        "": "Channel name.",
        "{band} ({low}-{high} Hz)": what,
    }


_REFERENCE: Dict[str, str] = {
    "event_indexes": "Sample numbers of the detected events (R peaks of the heartbeats, or blinks), "
                     "counted from the start of the analyzed signal, one per row from the top; empty "
                     "below.",
    "fs": "Sampling rate of the signal (Hz), in the first row.",
    "mean_rwave": "The average event: the signal averaged around every detected event, one value per "
                  "row from the top.",
    "mean_rwave_time": "Time of each mean_rwave value from the event (s).",
    "recorded_or_reconstructed": "Where the reference came from, as signal_source (first row; the "
                                 "column earlier versions read).",
    "signal_source": "Where the reference came from: recorded (a recorded channel), mne_reconstructed "
                     "(reconstructed by MNE from the MEG channels) or a plugin's name (megnet); first row.",
    "signal_source_label": "The plugin's display name when a plugin gave the reference (MEGnet); first row.",
    "synthetic_component_ids": "For a plugin's reference: the ICA components it was made of, comma "
                               "separated; first row.",
    "synthetic_component_probs": "The plugin's probability for each of those components, comma "
                                 "separated; first row.",
    "n_events": "Number of detected events; first row.",
    "events_rate_per_min": "Detected events per minute of signal; first row.",
}

_AGREEMENT: Dict[str, str] = {
    "agreement_precision": "Share (0 to 1) of the plugin's events that have an event of the recording's "
                           "own reference within the tolerance; first row.",
    "agreement_recall": "Share (0 to 1) of the recording's own reference's events found by the plugin "
                        "within the tolerance; first row.",
    "agreement_tolerance_ms": "The tolerance (ms); first row.",
    "agreement_reference": "Which reference of the recording the plugin's events were compared with; "
                           "first row.",
}

_SIGNAL = ("The reference signal, sample by sample, from the start of the analyzed signal; the column is "
           "named after its channel: a recorded channel, Reconstructed_{reference}_ch when MNE "
           "reconstructed it, or the plugin's signal (MEGnet_{reference}).")


def _reference(kind: str, extra: Mapping[str, str]) -> Dict[str, str]:
    return {**_REFERENCE, **extra,
            "channel_label": "How the reports name the reference's channel (EEG059 (ECG) for one recorded "
                             "on an EEG-typed channel); first row.",
            "mean_rwave_shifted": "ECG: the average heartbeat shifted in time to line up with the "
                                  "channels' own (the alignment the channels were ranked with); empty "
                                  "without one.",
            **_AGREEMENT,
            "{channel}": _SIGNAL.replace("{reference}", kind)}


_EOG_EXTRA = {
    "blink_polarity": "Whether the blinks point up or down on the channel; first row.",
    "blink_amplitude_uV": "Median amplitude of the detected blinks (microvolts); first row.",
    "blink_times_noise": "That amplitude over the channel's noise level; first row.",
    "carries_blinks": "True when the channel's peaks have the shape, size and rate of blinks; first row.",
    "channel_choice": "Why this channel was chosen: one line per EOG channel considered; first row.",
}

# --------------------------------------------------------------------------- #
# Every table
# --------------------------------------------------------------------------- #
#: Every column of every MEEGqc table, by kind, with what it holds.
COLUMNS: Dict[str, Dict[str, str]] = {
    "stimulus": {
        "time": "Time of the sample (s from the first sample MNE read).",
        "{channel}": "The stimulus channel's value at each sample (the column is named after the channel).",
    },
    "channel_table": dict(_CHANNEL),
    # Where everything is (meg_qc.calculation.positions.digitization).
    "digitization": {
        "kind": "What the row is: landmark (NAS, LPA, RPA), head_coil (a head localization coil), head_shape (a "
                "digitized point of the head's surface), electrode (an EEG channel), sensor (a MEG channel's "
                "coil) or device (the device-to-head transform).",
        "name": "The landmark, the coil's label, the head-shape point's number, the channel's name, or "
                "device_to_head.",
        "channel_type": "The channel's type as MEEGqc analyzes it (mag, grad or eeg); n/a for the other rows "
                        "and for a channel MEEGqc does not analyze.",
        "coil_type": "The sensor's coil type as the recording's file states it (MNE's FIFF coil numbers: 3012 a "
                     "MEGIN planar gradiometer, 3022 and 3024 MEGIN magnetometers, 5001 a CTF axial "
                     "gradiometer, ...); n/a for the other rows.",
        "x": "Position, x (m), in the frame the frame column names: MNE's head frame (+x through the right "
             "preauricular point, +y through the nasion, +z up, the origin between the preauricular points). "
             "For the device row: where the device's origin is.",
        "y": "Position, y (m).",
        "z": "Position, z (m).",
        "ex_x": "A sensor's first coil axis (for a planar gradiometer the direction of its gradient), x; for the "
                "device row the device's x axis. A unit vector in the row's frame; n/a for the other rows.",
        "ex_y": "The first axis, y.",
        "ex_z": "The first axis, z.",
        "ey_x": "A sensor's second coil axis, x; for the device row the device's y axis.",
        "ey_y": "The second axis, y.",
        "ey_z": "The second axis, z.",
        "ez_x": "A sensor's coil normal (the direction it measures the field along), x; for the device row the "
                "device's z axis.",
        "ez_y": "The normal, y.",
        "ez_z": "The normal, z.",
        "frame": "head (MNE's head frame), or device for the sensors of a MEG recording without a "
                 "device-to-head transform.",
        "source": "Where the position came from: recording (the recording's own file: its digitization, its "
                  "channel information), dataset (the files of its BIDS dataset beside it: *_electrodes.tsv "
                  "with its *_coordsystem.json, *_headshape.pos, *_coordsystem.json landmarks) or template (a "
                  "standard montage placed by the channels' names).",
        "source_detail": "The source in words: the file and the coordinate system it was turned from, or the "
                         "montage.",
    },
    "std_per_channel": dict(_CHANNEL),
    "std_epoch_ratio": _ratio("STD"),
    "std_noisy_epochs": _flagged("STD", "noisy", "above the noisy multiplier"),
    "std_flat_epochs": _flagged("STD", "flat", "below the flat multiplier"),
    "ptp_per_channel": dict(_CHANNEL),
    "ptp_epoch_ratio": _ratio("peak-to-peak amplitude"),
    "ptp_noisy_epochs": _flagged("peak-to-peak amplitude", "noisy", "above the noisy multiplier"),
    "ptp_flat_epochs": _flagged("peak-to-peak amplitude", "flat", "below the flat multiplier"),
    "psd_per_channel": dict(_CHANNEL),
    "psd_waves": {
        "": "absolute_<type>: the band's area under the average amplitude spectrum of the channel type; "
            "relative_<type>: that area over the area of the whole spectrum.",
        "{band} ({low}-{high} Hz)": "The {band} band, {low} to {high} Hz: area under the average amplitude "
                                    "spectrum (Simpson's rule; the PSDs table's units times Hz) in the "
                                    "absolute row, share of the whole spectrum (0 to 1) in the relative row.",
        "total_amplitude": "Area under the whole average amplitude spectrum in the absolute row; 1 in the "
                           "relative row.",
    },
    "psd_absolute_amplitude": _bands("The {band} band, {low} to {high} Hz: area under the channel's amplitude "
                                     "spectrum (Simpson's rule; the PSDs table's units times Hz)."),
    "psd_relative_amplitude": _bands("The {band} band, {low} to {high} Hz: its area under the channel's "
                                     "amplitude spectrum over the area of the whole spectrum (0 to 1)."),
    "psd_amplitude_by_nfreq": _bands("The {band} band, {low} to {high} Hz: its area under the channel's "
                                     "amplitude spectrum divided by the number of frequencies in the band."),
    "psd_noise": {
        "noisy_freqs_{type}": "Frequencies (Hz) of the noise peaks found on the average amplitude spectrum "
                              "of the {type} channels, one per row (0 when none was found).",
        "noise_ampl_{type}": "Area of each noise peak (1 Hz either side of it) under the average amplitude "
                             "spectrum.",
        "noise_ampl_relative_to_signal_{type}": "That area over the area of the whole spectrum (0 to 1).",
        "total_amplitude_{type}": "Area under the whole average amplitude spectrum, in the first row.",
    },
    # The aperiodic slope (meg_qc.calculation.metrics.aperiodic): one row per channel.
    "psd_aperiodic": {
        "name": "Channel name.",
        "type": "Channel type: mag, grad or eeg.",
        "exponent": "The aperiodic exponent of the channel's power spectrum: power ~ 10^offset / f^exponent "
                    "between fit_low_hz and fit_high_hz (minus the slope of log10 power against log10 "
                    "frequency); larger is steeper, more power at low frequencies against high. n/a: not "
                    "fitted.",
        "offset": "log10 of the fitted aperiodic power at 1 Hz, in the channel's SI units squared per Hz "
                  "(T, T/m or V).",
        "r_squared": "How well the fit follows the spectrum's logarithm (1: exactly); rhythmic peaks such as "
                     "alpha lower it for a straight line.",
        "method": "The fit that ran: linear (a straight line in log-log), specparam or fooof (their model's "
                  "aperiodic part; [PSD] slope_method).",
        "fit_low_hz": "The lowest frequency fitted (Hz): [PSD] slope_freq_min, or above it when a filter of "
                      "[Filtering] changed the power of the bins below.",
        "fit_high_hz": "The highest frequency fitted (Hz): [PSD] slope_freq_max, or below it when a filter "
                       "changed the power of the bins above.",
        "bins": "Frequency bins fitted, [PSD] slope_step_size apart (those within 2 Hz of the line frequency "
                "and its harmonics left out).",
        "Power_Hz_{frequency}": "The channel's power spectral density at {frequency} Hz, in its SI units squared "
                                "per Hz: the spectrum the fit was made on (Welch's, bins [PSD] slope_step_size "
                                "apart from slope_freq_min to slope_freq_max, the bins the fit left out included: "
                                "the SimpleMetrics' bins_left_out_hz); the type's average spectrum, whose fit is "
                                "the recording's slope, is the mean of its channels' rows.",
    },
    # Each channel's drift (meg_qc.calculation.metrics.drift_meg_qc): one row per channel.
    "drift_per_channel": {
        "Name": "Channel name.",
        "Type": "Channel type: mag (magnetometer), grad (gradiometer) or eeg.",
        "Lobe": _CHANNEL_HEAD["Lobe"],
        "Lobe Color": _CHANNEL_HEAD["Lobe Color"],
        "System": _CHANNEL_HEAD["System"],
        "Sensor_location_0": _CHANNEL_HEAD["Sensor_location_0"],
        "Sensor_location_1": _CHANNEL_HEAD["Sensor_location_1"],
        "Sensor_location_2": _CHANNEL_HEAD["Sensor_location_2"],
        "Drift": "Drift size: the standard deviation of the channel's slow part, its mean over one-second blocks "
                 "low-passed at [Drift] freq_max (zero phase), measured before the high-pass of [Filtering] l_freq; "
                 f"in {_UNITS} (V/m² after a Laplacian EEG reference).",
        "Drift range": "The slow part's highest value minus its lowest, in the units of Drift.",
        "Drift trend": "The slope of the least-squares line through the slow part, in the units of Drift per minute.",
        "Drift_sec_{seconds}": "The channel's slow part at {seconds} s from the start of the analyzed recording "
                               "(the middle of its one-second block), in the units of Drift; four values per "
                               "period of [Drift] freq_max.",
    },
    "ecg_reference": _reference("ECG", {}),
    "ecg_per_channel": dict(_CHANNEL),
    "eog_reference": _reference("EOG", _EOG_EXTRA),
    "eog_per_channel": dict(_CHANNEL),
    "reference_components": {
        "source": "The plugin's name (megnet).",
        "source_label": "The plugin's display name (MEGnet).",
        "component": "Number of the ICA component, from 0.",
        "class": "The class the plugin gives the component: the most likely of brain or other, blink, "
                 "cardiac, saccade.",
        "p_brain": "Probability that the component is brain activity or other.",
        "p_blink": "Probability that the component is blinks.",
        "p_cardiac": "Probability that the component is the heartbeat.",
        "p_saccade": "Probability that the component is saccades.",
        "used_for": "Which reference the plugin made from the component (ECG, EOG), or empty.",
    },
    "muscle": {
        "": "Sample number, from 0.",
        "data_times": "Time of the sample from the start of the analyzed signal (s).",
        "scores_muscle": "Muscle z-score at the sample (MNE's annotate_muscle_zscore over the muscle band of "
                         "the settings, 110 to 140 Hz for MEG by default, line noise filtered out first).",
        "high_scores_muscle_times": "Times of the detected muscle events (s), one per row from the top; empty "
                                    "below.",
        "high_scores_muscle": "Muscle z-score at each detected event, one per row from the top.",
        "ch_type": "The channel type the z-scores were computed on; first row.",
    },
    "head_positions": {
        "t": "Time of the head position fit (s from the recording's first sample).",
        "q1": "Head rotation, device to head, as a unit quaternion: q1 (MNE's head position format).",
        "q2": "Rotation quaternion, q2.",
        "q3": "Rotation quaternion, q3.",
        "x": "Head translation, device to head, x (m).",
        "y": "Head translation, y (m).",
        "z": "Head translation, z (m).",
        "gof": "Goodness of fit of the head position indicator coils (0 to 1).",
        "err": "Fit error (m).",
        "v": "Head velocity (m/s).",
    },
    "head_motion": {
        "t": "Time (s from the recording's first sample), once per second.",
        "x": "Position of the head's origin in the device relative to the start, x (mm).",
        "y": "Position of the head's origin relative to the start, y (mm).",
        "z": "Position of the head's origin relative to the start, z (mm).",
        "rot_x": "Head orientation relative to the start, as a rotation vector, x (degrees).",
        "rot_y": "Head orientation relative to the start, rotation vector, y (degrees).",
        "rot_z": "Head orientation relative to the start, rotation vector, z (degrees).",
        "displacement": "Distance of the head's origin from where it was at the start (mm).",
        "rotation": "Angle the head has turned from its orientation at the start (degrees).",
        "fd": "Framewise displacement since the previous second (mm), as MRIQC computes it: the moves along "
              "x, y and z plus the rotations on a sphere of fd_radius_mm.",
        "origin_x": "The head's origin (between the ears) in device coordinates, x (mm).",
        "origin_y": "The head's origin in device coordinates, y (mm).",
        "origin_z": "The head's origin in device coordinates, z (mm).",
        "displacement_threshold_mm": "The displacement threshold of the settings (mm); first row.",
        "fd_threshold_mm": "The framewise displacement threshold of the settings (mm); first row.",
        "fd_radius_mm": "Radius of the sphere the rotations count on (mm); first row.",
        "source": "Where the head positions came from (cHPI coils fitted by MNE, CTF continuous head "
                  "localization, the positions Maxwell filtering wrote, KIT marker coils); first row.",
    },
    # The summaries (meg_qc.summaries). "Display units": the table's units
    # column (fT, fT/cm or µV, systems.amplitude_scale_unit).
    "channel_summary": {
        "name": "Channel name.",
        "type": "Channel type: mag, grad or eeg.",
        "lobe": "Brain area the channel is over, as the metric tables name it.",
        "x": "Sensor position, x (m), from the metric tables: device coordinates for MEG, head coordinates "
             "(MNE's head frame) for EEG.",
        "y": "Sensor position, y (m).",
        "z": "Sensor position, z (m).",
        "units": "Units of the STD and PtP columns.",
        "std_median": "Median over epochs of the channel's STD (what the dataset STD topography averages).",
        "std_mean": "Mean over epochs of the channel's STD.",
        "std_q95": "95th percentile over epochs of the channel's STD.",
        "ptp_q95": "95th percentile over epochs of the channel's peak-to-peak amplitude "
                   "(what the dataset PtP topography averages).",
        "ptp_mean": "Mean over epochs of the channel's peak-to-peak amplitude.",
        "ptp_q99": "99th percentile over epochs of the channel's peak-to-peak amplitude.",
        "std_noisy_epochs_percent": "Percent of epochs in which the channel's STD was unusually high "
                                    "(NoisyEpochsOnSTDBase table).",
        "std_flat_epochs_percent": "Percent of epochs in which the channel's STD was unusually low "
                                   "(FlatEpochsOnSTDBase table).",
        "ptp_noisy_epochs_percent": "Percent of epochs in which the channel's PtP was unusually high.",
        "ptp_flat_epochs_percent": "Percent of epochs in which the channel's PtP was unusually low.",
        "mains_ratio": "Share of the channel's amplitude spectrum (the sum of its amplitude spectral density) "
                       "within 1 Hz of the mains frequency (50 or 60 Hz, from the median spectrum), 0 to 1 "
                       "(what the dataset PSD topography averages).",
        "mains_harmonics_ratio": "Share of the channel's amplitude spectrum within 1 Hz of the mains "
                                 "harmonics, 0 to 1.",
        "mains_peak_ratio": "Amplitude spectral density at the mains peak (45 to 65 Hz) over the channel's "
                            "median from 1 to 40 Hz (what the recording's PSD topography shows).",
        "ecg_abs_r": "Absolute correlation of the channel with the ECG reference (or its similarity score).",
        "eog_abs_r": "Absolute correlation of the channel with the EOG reference (or its similarity score).",
        "aperiodic_exponent": "The aperiodic exponent of the channel's power spectrum (the PSDAperiodic table; "
                              "what the dataset's exponent topography averages).",
        "aperiodic_r_squared": "R squared of the channel's aperiodic fit.",
    },
    "epoch_summary": {
        "epoch": "Epoch number, as in the metric tables (n/a: the recording was not epoched and the "
                 "row is the whole recording).",
        "type": "Channel type: mag, grad or eeg.",
        "onset": "Epoch onset (s from the start of the analyzed signal), from the event summary; n/a "
                 "when not recorded.",
        "units": "Units of the STD and PtP columns.",
        "std_q05": "5th percentile over channels of the epoch's STD.",
        "std_q25": "25th percentile over channels of the epoch's STD.",
        "std_q50": "Median over channels of the epoch's STD.",
        "std_q75": "75th percentile over channels of the epoch's STD.",
        "std_q95": "95th percentile over channels of the epoch's STD.",
        "std_mean": "Mean over channels of the epoch's STD.",
        "std_top5": "Mean of the five largest channel STDs of the epoch.",
        "ptp_q05": "5th percentile over channels of the epoch's peak-to-peak amplitude.",
        "ptp_q25": "25th percentile over channels of the epoch's peak-to-peak amplitude.",
        "ptp_q50": "Median over channels of the epoch's peak-to-peak amplitude.",
        "ptp_q75": "75th percentile over channels of the epoch's peak-to-peak amplitude.",
        "ptp_q95": "95th percentile over channels of the epoch's peak-to-peak amplitude.",
        "ptp_mean": "Mean over channels of the epoch's peak-to-peak amplitude.",
        "ptp_top5": "Mean of the five largest channel peak-to-peak amplitudes of the epoch.",
        "std_noisy_channels_percent": "Percent of channels whose STD was unusually high in the epoch, "
                                      "as the STD metric computed it (NoisyEpochsOnSTDBase table).",
        "std_flat_channels_percent": "Percent of channels whose STD was unusually low in the epoch.",
        "ptp_noisy_channels_percent": "Percent of channels whose PtP was unusually high in the epoch.",
        "ptp_flat_channels_percent": "Percent of channels whose PtP was unusually low in the epoch.",
    },
    "muscle_profile": {
        "second": "Second of the analyzed signal (s from its start): the row covers [second, second + 1).",
        "type": "Channel type the muscle z-scores were computed on.",
        "zscore_max": "Highest muscle z-score in that second; n/a when none was computed.",
    },
    "psd_profile": {
        "type": "Channel type: mag, grad or eeg.",
        "frequency": "Frequency (Hz) of the PSDs table's column.",
        "q05": "5th percentile over channels of the PSD at that frequency (in the PSDs table's units).",
        "q25": "25th percentile over channels of the PSD.",
        "q50": "Median over channels of the PSD.",
        "q75": "75th percentile over channels of the PSD.",
        "q95": "95th percentile over channels of the PSD.",
        "mean": "Mean over channels of the PSD.",
        "top5": "Mean of the five largest channel PSDs at that frequency.",
    },
    "gqi_table": {
        "task": "Task label of the recording (empty: none).",
        "session": "Session label (empty: none).",
        "subject": "Subject, as sub-<label>.",
        "GQI": "The recording's Global Quality Index (0 to 100); missing when the settings compute none.",
        "{metric}_ts_{flag}_channels_{type}_num": "Number of {type} channels the {metric} metric found {flag} "
                                                 "over the whole recording.",
        "{metric}_ts_{flag}_channels_{type}_percentage": "Percent of the {type} channels the {metric} metric "
                                                        "found {flag} over the whole recording.",
        "{metric}_ep_{type}_{flag}_num": "Number of epochs the {metric} metric found {flag} for the {type} "
                                         "channels (more than the allowed percent of channels {flag}).",
        "{metric}_ep_{type}_{flag}_percentage": "Percent of epochs the {metric} metric found {flag} for the "
                                                "{type} channels.",
        "{reference}_{type}_high_corr_num": "Number of {type} channels whose absolute correlation with the "
                                            "{reference} reference is above [GlobalQualityIndex] "
                                            "correlation_threshold (0.8 by default).",
        "{reference}_{type}_high_corr_percentage": "Percent of the {type} channels whose absolute correlation "
                                                   "with the {reference} reference is above "
                                                   "[GlobalQualityIndex] correlation_threshold.",
        "{reference}_{type}_total_channels": "Number of {type} channels correlated with the {reference} "
                                             "reference.",
        "PSD_noise_{type}_percentage": "Percent of the {type} channels' average spectrum in the noise peaks "
                                       "the PSD metric found.",
        "Muscle_events_num": "Number of muscle events.",
        "Muscle_events_total": "Number of samples the muscle z-score was computed at (the rows of the "
                               "recording's Muscle table), not a number of events, though the muscle metric "
                               "stores it as total_number_of_events; the GQI's muscle measure "
                               "(GQI_muscle_pct) is Muscle_events_num over it, in percent.",
        "GQI_penalty_{part}": "Points the {part} component took off the GQI (ch: noisy and flat channels, "
                              "corr: ECG and EOG correlation, mus: muscle, psd: line noise).",
        "GQI_bad_pct": "GQI measure: mean of the STD and PtP percent of noisy and flat channels, before any "
                       "threshold.",
        "GQI_std_pct": "GQI measure: mean percent of noisy and flat channels by STD.",
        "GQI_ptp_pct": "GQI measure: mean percent of noisy and flat channels by PtP.",
        "GQI_ecg_pct": "GQI measure: percent of channels whose |r| with the ECG is above [GlobalQualityIndex] "
                       "correlation_threshold (0.8 by default), mean over types.",
        "GQI_eog_pct": "GQI measure: percent of channels whose |r| with the EOG is above [GlobalQualityIndex] "
                       "correlation_threshold (0.8 by default), mean over types.",
        "GQI_muscle_pct": "GQI measure: muscle events per scored sample, in percent.",
        "GQI_psd_noise_pct": "GQI measure: percent of the amplitude spectrum in noise frequencies, mean over "
                             "types.",
        "ecg_signal_source": "Where the ECG reference came from: recorded, mne_reconstructed, a plugin's "
                             "name, or none.",
        "eog_signal_source": "Where the EOG reference came from.",
        "ecg_left_out_of_gqi": "True when the settings left a synthetic ECG reference out of the GQI.",
        "eog_left_out_of_gqi": "True when the settings left a synthetic EOG reference out of the GQI.",
        "param_{setting}": "The {setting} setting the recording was computed with (NA when not known).",
        "modality": "meg or eeg.",
    },
    "dataset_recordings": {
        "run_key": "The recording's name: its entities, as its outputs are named.",
        "subject": "Subject label.",
        "session": "Session label (n/a: none).",
        "task": "Task label (n/a: none).",
        "run": "Run label (n/a: none).",
        "condition": "The acq, proc or recording label (n/a: none).",
        "acquisition": "acq label (n/a: none).",
        "recording": "recording label (n/a: none).",
        "processing": "proc label (n/a: none).",
        "channel_type": "Channel type of the row's values: mag, grad or eeg.",
        "condition_label": "What the dataset report groups the recording by: its task, or "
                           "\"all recordings\" without one.",
        "system": "The system the recording was made with, as the recording states it (Vectorview, TRIUX, CTF "
                  "275, EEG, ...; the System column of its tables).",
        "units": "Units of the STD and PtP columns (fT, fT/cm for planar gradiometers, fT for axial ones, µV).",
        "n_channels": "Channels of this type.",
        "std_n_epochs": "Epochs of the STD table (columns of its channels x epochs matrix).",
        "ptp_n_epochs": "Epochs of the PtP table.",
        "metrics": "The metrics with values of this channel type (std, ptp, psd, ecg, eog, muscle), "
                   "comma separated (n/a: none).",
        "std_mean": "Mean over channels of each channel's mean STD over epochs.",
        "std_median": "Median over channels of each channel's median STD over epochs.",
        "std_upper_tail": "95th percentile over channels of each channel's 95th percentile STD over epochs.",
        "std_median_norm": "Median of the channels' median STD, robustly normalized within the recording.",
        "std_upper_tail_norm": "95th percentile of the channels' median STD, robustly normalized.",
        "ptp_mean": "Mean over channels of each channel's mean PtP over epochs.",
        "ptp_median": "Median over channels of each channel's 95th percentile PtP over epochs.",
        "ptp_upper_tail": "95th percentile over channels of each channel's 99th percentile PtP over epochs.",
        "ptp_median_norm": "Median of the channels' 95th percentile PtP, robustly normalized.",
        "ptp_upper_tail_norm": "95th percentile of the channels' 95th percentile PtP, robustly normalized.",
        "mains_ratio": "Mean over channels of the share of the amplitude spectrum at the mains frequency.",
        "mains_harmonics_ratio": "Mean over channels of the share of the amplitude spectrum at the mains "
                                 "harmonics.",
        "ecg_mean_abs_corr": "Mean over channels of |r| with the ECG reference.",
        "ecg_p95_abs_corr": "95th percentile over channels of |r| with the ECG reference.",
        "eog_mean_abs_corr": "Mean over channels of |r| with the EOG reference.",
        "eog_p95_abs_corr": "95th percentile over channels of |r| with the EOG reference.",
        "muscle_mean": "Mean muscle z-score over the recording's samples.",
        "muscle_median": "Median muscle z-score over the recording's samples.",
        "muscle_p95": "95th percentile muscle z-score over the recording's samples.",
        "aperiodic_exponent": "The recording's aperiodic exponent for this channel type: the fit of its average "
                              "power spectrum (the mean of its channels' power) between aperiodic_fit_low_hz and "
                              "aperiodic_fit_high_hz ([PSD] slope_*); n/a: not fitted.",
        "aperiodic_offset": "log10 of that fit's aperiodic power at 1 Hz (the channels' SI units squared per Hz).",
        "aperiodic_r_squared": "R squared of that fit.",
        "aperiodic_exponent_median": "Median over the type's channels of each channel's own exponent.",
        "aperiodic_exponent_q25": "25th percentile over the channels of their exponent.",
        "aperiodic_exponent_q75": "75th percentile over the channels of their exponent.",
        "aperiodic_poor_fits": "Channels whose own fit has an R squared below [PSD] slope_poor_r_squared.",
        "aperiodic_channels_fitted": "Channels with an exponent.",
        "aperiodic_method": "The fit that ran: linear, specparam or fooof.",
        "aperiodic_fit_low_hz": "The lowest frequency fitted (Hz).",
        "aperiodic_fit_high_hz": "The highest frequency fitted (Hz).",
        "ecg_signal_source": "Where the ECG reference came from: recorded, mne_reconstructed or a "
                             "plugin's name (n/a: not recorded).",
        "eog_signal_source": "Where the EOG reference came from.",
        "ecg_signal_source_label": "The plugin's display name, when a plugin gave the ECG reference.",
        "eog_signal_source_label": "The plugin's display name, when a plugin gave the EOG reference.",
        "plugin_references": "Plugins whose own reference was analyzed: source:label, comma separated.",
        "head_max_displacement": "Largest head displacement from the start (mm).",
        "head_fd_mean": "Mean framewise displacement (mm per second).",
        "head_fd_percent": "Percent of seconds with a framewise displacement above its threshold.",
        "head_max_rotation": "Largest head rotation from the start (degrees).",
        "head_origin_x": "Mean head origin in the device, x (m).",
        "head_origin_y": "Mean head origin in the device, y (m).",
        "head_origin_z": "Mean head origin in the device, z (m).",
        "plugin_agreement": "Each plugin reference's agreement with the recording's own: "
                            "source:metric:precision:recall, semicolon separated.",
        "duration_s": "Seconds of signal the muscle z-scores cover (n/a: no muscle metric).",
        "ecg_n_events": "Heartbeats found on the ECG reference.",
        "ecg_events_rate_per_min": "Heartbeats per minute.",
        "eog_n_events": "Eye events found on the EOG reference.",
        "eog_events_rate_per_min": "Eye events per minute.",
        "muscle_n_events": "Muscle events (z-score peaks above the threshold).",
        "gqi_bad_pct": "GQI measure: mean of the STD and PtP percent of noisy and flat channels.",
        "gqi_std_pct": "GQI measure: mean percent of noisy and flat channels by STD.",
        "gqi_ptp_pct": "GQI measure: mean percent of noisy and flat channels by PtP.",
        "gqi_ecg_pct": "GQI measure: percent of channels whose |r| with the ECG is above gqi_correlation_threshold, "
                       "mean over types.",
        "gqi_eog_pct": "GQI measure: percent of channels whose |r| with the EOG is above gqi_correlation_threshold, "
                       "mean over types.",
        "gqi_muscle_pct": "GQI measure: muscle events per scored sample, in percent.",
        "gqi_psd_noise_pct": "GQI measure: percent of the amplitude spectrum in noise frequencies, mean over "
                             "types.",
        "gqi_correlation_threshold": "The absolute correlation above which gqi_ecg_pct and gqi_eog_pct count a "
                                     "channel ([GlobalQualityIndex] correlation_threshold of the settings the "
                                     "recording was computed with; n/a in summaries made before it was a "
                                     "setting, when it was 0.8).",
        "meegqc_version": "MEEGqc version that computed the recording's metrics.",
        "settings_sha256": "SHA-256 of the settings snapshot the recording was computed with.",
    },
    "dataset_channels": {
        "task": "Task label (n/a: recordings without one).",
        "type": "Channel type: mag, grad or eeg.",
        "name": "Channel name.",
        "x": "Sensor position, x (m), of the first recording (in name order) that has the channel.",
        "y": "Sensor position, y (m).",
        "z": "Sensor position, z (m).",
        "units": "Units of the STD and PtP columns.",
        **{f"{value}_{stat}": text.format(value=value)
           for value in ("std_median", "ptp_q95", "mains_ratio", "ecg_abs_r", "eog_abs_r", "aperiodic_exponent")
           for stat, text in (
               ("mean", "Mean over the task's recordings of the channel's {value} (the dataset "
                        "topography's value)."),
               ("recordings", "Recordings with a value of {value} for the channel."),
               ("q05", "5th percentile over recordings of {value}."),
               ("q25", "25th percentile over recordings of {value}."),
               ("q50", "Median over recordings of {value}."),
               ("q75", "75th percentile over recordings of {value}."),
               ("q95", "95th percentile over recordings of {value}."))},
    },
    "dataset_muscle_profile": {
        "scope": "task: the recordings of one task; dataset: every recording of the modality.",
        "task": "Task label (n/a: every recording, or recordings without a task).",
        "type": "Channel type the muscle z-scores were computed on.",
        "second": "Second of the analyzed signal (s from its start).",
        "recordings": "Recordings with a value in that second.",
        "q05": "5th percentile over recordings of the second's highest muscle z-score.",
        "q25": "25th percentile over recordings.",
        "q50": "Median over recordings.",
        "q75": "75th percentile over recordings.",
        "q95": "95th percentile over recordings.",
    },
    "dataset_matrix": {
        "type": "Channel type: mag, grad or eeg.",
        "name": "Channel name.",
        "statistic": "Over the task's recordings, per channel and epoch: median, mean or q95 (95th "
                     "percentile) of the recordings' values.",
        "units": "Units of the epoch columns.",
        "epoch_{n}": "Epoch {n} of each recording (recordings with fewer epochs are left out of the "
                     "later columns).",
    },
    # A run log's timings (meg_qc.timing): every column filled on every row.
    "timings": {
        "level": "What the row is: run (a command over several datasets or report steps, in its last log "
                 "only), dataset (everything the log did for its dataset), datasets (a report across "
                 "datasets), subject (its recordings, or its report), or recording.",
        "name": "Which one: the run's work (Calculation, Reports, Global Quality Index), the dataset's folder "
                "name, the datasets' folder names, the subject as sub-<label>, or the recording's name.",
        "parts": "What it is made of, counted: the datasets or report steps of a run, the recordings (or the "
                 "subjects' reports) of a dataset, the recordings of a subject, the stages of a recording "
                 "(listed in the stages file beside this one). A log that timed nothing inside it is made of "
                 "what it made: 1 report (a dataset or multi-dataset report) or 1 GQI attempt.",
        "started": "When it started: its first part's start (local time, ISO 8601, to the millisecond).",
        "ended": "When it ended: its last part's end (local time, ISO 8601, to the millisecond).",
        "elapsed_seconds": "Its elapsed time in seconds: on the clock, from started to ended, never the sum of "
                           "parts that ran at the same time.",
        "elapsed": "elapsed_seconds as a duration, in the format chosen in MEEGqc's preferences (compact, "
                   "the default: 2.6 s, 6 min 13 s; or fixed: 0 d 00 h 06 min 13 s).",
        "summed_seconds": "Its summed time in seconds: the times of its parts added up, plus, for a run or a "
                          "dataset, the time it spent outside its parts; what the work would take one part "
                          "after another, so summed_seconds - elapsed_seconds is what running parts at the "
                          "same time saved. Equal to elapsed_seconds when nothing inside it was timed.",
        "summed": "summed_seconds as a duration, in the format of elapsed.",
    },
    # The stages of a run log's dataset and recordings (meg_qc.timing).
    "stage_timings": {
        "level": "Whose stage it is: the dataset's (a step the run did itself, outside its recordings) or a "
                 "recording's.",
        "name": "The dataset's folder name, or the recording's name.",
        "stage": "The stage, in words: for the dataset, Settings and the list of recordings, Computing the "
                 "recordings, Recording and dataset summaries, Settings snapshot, description and error "
                 "files, Global Quality Index tables, Description and temporary files; for a conversion "
                 "between the file layouts, Writing the files in the other layout, Summaries, files the "
                 "layout defines and descriptions, Every file read in both layouts and compared; for a "
                 "recording, "
                 "Initial processing, a metric (STD, PSD, Peak-to-peak, ECG, EOG, Head motion, Muscle), "
                 "Plugin references, GQI 2 family measures, Writing results, Summaries, BIDS-defined files, or "
                 "Other (setup, cleanup), the time in no stage.",
        "stage_id": "The stage as MEEGqc names it: setup, computing, dataset_summaries, run_files, gqi_tables, "
                    "finish; conversion_files, conversion_completed, conversion_check; initial_processing, STD, "
                    "PSD, PTP_manual, ECG, EOG, Head, Muscle, references, family_measures, write, summaries, "
                    "bids_files, other.",
        "started": "When the stage started (local time, ISO 8601, to the millisecond).",
        "ended": "When the stage ended (local time, ISO 8601, to the millisecond).",
        "elapsed_seconds": "How long the stage took, in seconds (ended - started).",
        "elapsed": "elapsed_seconds as a duration, in the format chosen in MEEGqc's preferences (compact, "
                   "the default: 2.6 s, 6 min 13 s; or fixed: 0 d 00 h 06 min 13 s).",
        "process": "Id of the process that did it: the worker that computed the recording, or the run's own "
                   "for the dataset's stages.",
    },
}


# --------------------------------------------------------------------------- #
# The files a BIDS rule defines (the BIDS layout's, meg_qc.bids_files): their
# sidecars hold these sentences, the motion file's in its _channels.tsv.
# --------------------------------------------------------------------------- #
_SUMMARY = COLUMNS["channel_summary"]
_FLAG = ("noisy, flat or normal: how MEEGqc's {metric} metric judged the channel over the whole recording "
         "(noisy when its {what} is above the mean over the channels of its type by more than {setting} times "
         "their standard deviation, flat when below it by as much); n/a when the metric did not run for its type.")
COLUMNS["bids_channels"] = {
    "name": "Channel name.",
    "type": "Channel type, as BIDS names it: MEGMAG (magnetometer), MEGGRADPLANAR (planar gradiometer), "
            "MEGGRADAXIAL (axial gradiometer) or EEG.",
    "units": "Unit of the channel's signal, and of its std and ptp: T, T/m or V.",
    "status": "n/a: MEEGqc marks no channel bad (MNE-BIDS would leave a bad channel out of the data it reads); "
              "its flags are in meegqc_std_flag and meegqc_ptp_flag.",
    "status_description": "n/a: no channel is marked bad.",
    "std": "Standard deviation of the channel's whole analyzed signal, in its units (the STDs table's STD all); "
           "n/a when the STD metric did not run.",
    "ptp": "Peak-to-peak amplitude of the channel's whole analyzed signal: the mean amplitude of the pairs of "
           "neighboring positive and negative peaks MEEGqc finds, in its units (the PtPsManual table's PtP all); "
           "n/a when the metric did not run.",
    "meegqc_std_flag": _FLAG.format(metric="STD", what="standard deviation", setting="std_lvl"),
    "meegqc_ptp_flag": _FLAG.format(metric="peak-to-peak", what="peak-to-peak amplitude", setting="ptp_lvl"),
    **{c: _SUMMARY[c].replace(" (NoisyEpochsOnSTDBase table)", "").replace(" (FlatEpochsOnSTDBase table)", "")
       for c in ("std_noisy_epochs_percent", "std_flat_epochs_percent", "ptp_noisy_epochs_percent",
                 "ptp_flat_epochs_percent")},
    "mains_ratio": "Share of the channel's amplitude spectrum (the sum of its amplitude spectral density) within "
                   "1 Hz of the mains frequency (50 or 60 Hz), 0 to 1.",
    "mains_harmonics_ratio": _SUMMARY["mains_harmonics_ratio"],
    **{f"{kind}_{part}": text.format(what=what, kind=kind.upper())
       for kind, what in (("ecg", "heartbeat"), ("eog", "blink"))
       for part, text in (
           ("corr_coeff", "Pearson correlation of the channel's smoothed average {what} with the {kind} "
                          "reference's average {what}; n/a without that reference."),
           ("pval", "p-value of that correlation."),
           ("amplitude_ratio", "Peak-to-peak amplitude of the channel's smoothed average {what} over the mean of "
                               "all channels' (1: an average channel)."),
           ("similarity_score", "The correlation times the amplitude ratio: how strongly and how alike the "
                                "{what} shows on the channel."))},
}
COLUMNS["bids_events"] = {
    "onset": "When the event starts, in seconds from the recording's first sample.",
    "duration": "How long it lasts (s): 0 for a heartbeat or a blink (an instant), the burst's span for a "
                "muscle burst.",
    "trial_type": "What was detected: heartbeat, blink, saccade or BAD_muscle.",
    "signal_source": "Where the ECG or EOG reference the event was found on came from: recorded (a recorded "
                     "channel), mne_reconstructed (reconstructed by MNE from the MEG channels) or a plugin's name "
                     "(megnet); n/a for a muscle burst.",
    "reference_channel": "The signal the event was found on, as MEEGqc's reference table names it: a recorded "
                         "channel, Reconstructed_ECG_ch or the plugin's signal (MEGnet_ECG); n/a for a muscle "
                         "burst.",
    "peak_time": "A muscle burst's highest muscle z-score: when it is, in seconds from the recording's first "
                 "sample (MEEGqc's muscle event); n/a for other events.",
    "zscore": "The muscle z-score at that peak; n/a for other events.",
}
#: GQI 2's families (meg_qc.calculation.gqi2.definitions), as its table names them.
_GQI2_FAMILIES = {"channels": "Channels", "segments": "Segments", "line_noise": "Line noise",
                  "cardiac": "Cardiac", "ocular": "Ocular", "muscle": "Muscle", "head_motion": "Head motion"}
_GQI2_SCORES = {
    "GQI2": "The recording's standard GQI 2 (1 to 100): the weighted geometric mean of its families' scores, "
            "a missing family at its typical score.",
    "signal_integrity": "The standard GQI 2's group Signal integrity (Channels, Segments, Line noise), 1 to 100.",
    "physiological_artifacts": "The standard GQI 2's group Physiological artifacts (Cardiac, Ocular, Muscle, and "
                               "Head motion for MEG), 1 to 100.",
}
COLUMNS["gqi2_table"] = {
    "task": "Task label of the recording (empty: none).",
    "run": "Run label of the recording (empty: none).",
    "session": "Session label (empty: none).",
    "subject": "Subject, as sub-<label>.",
    "modality": "meg or eeg.",
    **{name: text for column, text in _GQI2_SCORES.items() for name, text in (
        (column, text),
        (f"{column}_low", f"{column} with every missing family at the calibration corpus' 5th percentile score "
                          "(equal to it when none is missing)."),
        (f"{column}_high", f"{column} with every missing family at the corpus' 95th percentile score."))},
    "missing_families": "The families that apply to the recording but were not measured (or were left out), comma "
                        "separated: each at its typical score.",
    **{f"custom_{name}": text for column, text in _GQI2_SCORES.items() for name, text in (
        (column, f"{column} as the settings make it (custom weights, anchors, missing rule or synthetic references "
                 "left out); empty when they make the standard one."),
        (f"{column}_low", f"custom_{column} with every missing family at its 5th percentile score."),
        (f"{column}_high", f"custom_{column} with every missing family at its 95th percentile score."))},
    "custom_because": "What in the settings made the custom GQI 2 (empty: the standard one only).",
    **{f"{family}_status": f"{name}: measured, missing (applies, not measured), left_out (a synthetic reference the "
                           "settings leave out) or not_applicable (head motion on EEG)."
       for family, name in _GQI2_FAMILIES.items()},
    **{f"{family}_score": f"{name}'s score in the standard GQI 2, 1 to 100 between its anchors (empty when missing)."
       for family, name in _GQI2_FAMILIES.items()},
    "channels_percent": "Channels: percent of the channels (every channel type the recording has) flat or "
                        "unusually variable.",
    "segments_percent": "Segments: percent of the recording's segments lost (on any channel type).",
    "line_noise_level_db": "Line noise: the typical level, the median over channels and pieces of the strongest "
                           "line frequency's dB above the channel's background: 10 log10 of the ratio of Welch's "
                           "spectral densities, the same number as 20 log10 of the amplitudes' ratio.",
    "line_noise_extent_percent": "Line noise: percent of channel-pieces above [GlobalQualityIndex] "
                                 "line_noise_threshold_db.",
    "cardiac_percent": "Cardiac: percent of the median working channel's variance (5 to 35 Hz) its average "
                       "heartbeat explains, less the same at random times.",
    "ocular_percent": "Ocular: percent of the median working channel's variance (1 to 10 Hz) its average blink "
                      "explains, less the same at random times.",
    "muscle_percent": "Muscle: percent of time in muscle events.",
    "head_motion_percent": "Head motion: percent of time the head was farther than [Head_movement] "
                           "displacement_threshold_mm from where it started.",
    "channels_{type}_percent": "Channels: percent of the {type} channels flat or unusually variable.",
    "channels_{type}_flat_percent": "Channels: percent of the {type} channels flat (their robust amplitude as "
                                    "recorded below the floor of what they measure, or their samples repeating "
                                    "the previous one more than half of the time).",
    "channels_{type}_unusually_variable_percent": "Channels: percent of the {type} channels unusually variable "
                                                  "(their robust amplitude as analyzed a robust outlier of their "
                                                  "type's channels not flat).",
    "segments_{type}_percent": "Segments: percent of the segments lost on the {type} channels.",
    "line_noise_{type}_level_db": "Line noise: the {type} channels' typical level, in dB above their "
                                  "background.",
    "line_noise_{type}_extent_percent": "Line noise: percent of the {type} channel-pieces above the threshold.",
    "cardiac_{type}_percent": "Cardiac: the median {type} channel's percent of variance explained by heartbeats.",
    "ocular_{type}_percent": "Ocular: the median {type} channel's percent of variance explained by blinks.",
    "line_frequency_hz": "The line frequency measured (with its harmonics), in hertz.",
    "cardiac_reference_source": "Where the ECG reference came from: recorded, mne_reconstructed or a plugin's name.",
    "ocular_reference_source": "Where the EOG reference came from.",
    "ocular_blink_time_percent": "Percent of time in blinks: the blinks times the width at half height of the mean "
                                 "blink.",
    "muscle_seconds": "Seconds in muscle events.",
    "head_motion_max_displacement_mm": "The head's largest displacement from where it started, in mm.",
    "head_motion_fd_mean_mm": "The mean framewise displacement, in mm per second.",
    "usable_time_percent": "Usable data: percent of time free of every problem found that costs data (segments "
                           "lost, muscle events, blinks, the head farther than the threshold).",
    "usable_channels_percent": "Usable data: percent of channels neither flat nor unusually variable.",
    "anchors_provisional": "True while GQI 2's standard anchors are provisional (calibrated on a light corpus).",
    "measures_version": "The version of the family measures' definitions the recording's measures were made by.",
}
#: GQI 2's columns of DatasetRecordings (meg_qc.summary_gqi2): a recording's family measures, named as its GQI 2
#: tables name them (gqi2_ before), on each of its rows, then the values of the row's channel type. GQI 2's scores
#: are not among them: they belong to a GQI attempt, and its GQI 2 table holds them.
_GQI2_TABLE = COLUMNS["gqi2_table"]
_GQI2_OF_TYPE = "of the row's channel type"
_GQI2_RECORDINGS = {
    "gqi2_measures_version": "GQI 2: the version of the family measures' definitions the recording's measures were "
                             "made by; n/a when it has none (computed before GQI 2: MEEGqc 1.2.0 or earlier).",
    **{f"gqi2_{family}_status": f"GQI 2, {name}: measured, missing (applies, not measured: the recording's Summary "
                                "says why) or not_applicable (head motion on EEG)."
       for family, name in _GQI2_FAMILIES.items()},
    **{f"gqi2_{column}": _GQI2_TABLE[column] for column in (
        "channels_percent", "segments_percent", "line_noise_level_db", "line_noise_extent_percent",
        "cardiac_percent", "ocular_percent", "muscle_percent", "head_motion_percent", "line_frequency_hz",
        "cardiac_reference_source", "ocular_reference_source", "ocular_blink_time_percent", "muscle_seconds",
        "head_motion_max_displacement_mm", "head_motion_fd_mean_mm", "usable_time_percent",
        "usable_channels_percent")},
    "gqi2_channels_type_percent": f"Channels: percent of the channels {_GQI2_OF_TYPE} flat or unusually variable.",
    "gqi2_channels_type_flat_percent": f"Channels: percent of the channels {_GQI2_OF_TYPE} flat.",
    "gqi2_channels_type_unusually_variable_percent": f"Channels: percent of the channels {_GQI2_OF_TYPE} unusually "
                                                     "variable.",
    "gqi2_segments_type_percent": f"Segments: percent of the segments lost on the channels {_GQI2_OF_TYPE}.",
    "gqi2_line_noise_type_level_db": f"Line noise: the typical level of the channels {_GQI2_OF_TYPE}, in dB above "
                                     "their background.",
    "gqi2_line_noise_type_extent_percent": f"Line noise: percent of the channel-pieces {_GQI2_OF_TYPE} above the "
                                           "threshold.",
    "gqi2_cardiac_type_percent": f"Cardiac: the median channel {_GQI2_OF_TYPE}'s percent of variance explained by "
                                 "heartbeats.",
    "gqi2_ocular_type_percent": f"Ocular: the median channel {_GQI2_OF_TYPE}'s percent of variance explained by "
                                "blinks.",
}
_GQI2_AFTER = list(COLUMNS["dataset_recordings"]).index("gqi_correlation_threshold") + 1
COLUMNS["dataset_recordings"] = dict(list(COLUMNS["dataset_recordings"].items())[:_GQI2_AFTER]
                                     + list(_GQI2_RECORDINGS.items())
                                     + list(COLUMNS["dataset_recordings"].items())[_GQI2_AFTER:])
COLUMNS["bids_physio"] = {
    "cardiac": "The plugin's synthetic ECG: its cardiac component, in arbitrary units, as its ECG reference "
               "table holds it.",
    "eog": "The plugin's synthetic EOG: its blink (or eye-movement) component, in arbitrary units, as its EOG "
           "reference table holds it.",
}
COLUMNS["bids_motion"] = {
    "latency": "Time of the row, in seconds from the recording's first sample.",
    "head_x": "Position of the head's origin (between the ears) relative to the start, x (mm).",
    "head_y": "Position of the head's origin relative to the start, y (mm).",
    "head_z": "Position of the head's origin relative to the start, z (mm).",
    "head_quat_x": "Head orientation relative to the start, as a unit quaternion: its x part.",
    "head_quat_y": "Head orientation relative to the start, quaternion: its y part.",
    "head_quat_z": "Head orientation relative to the start, quaternion: its z part.",
    "head_quat_w": "Head orientation relative to the start, quaternion: its scalar part.",
    "origin_x": "The head's origin in the MEG device's coordinates, x (mm).",
    "origin_y": "The head's origin in the device's coordinates, y (mm).",
    "origin_z": "The head's origin in the device's coordinates, z (mm).",
}
COLUMNS["bids_motion_channels"] = {
    "name": "Name of the motion file's column, in its order.",
    "component": "Which part of a position or orientation the column holds: x, y, z, or quat_x, quat_y, quat_z, "
                 "quat_w for a quaternion; n/a for the time.",
    "type": "LATENCY (the time of the row), POS (a position) or ORNT (an orientation).",
    "tracked_point": "What the column tracks: the head; n/a for the time.",
    "units": "Unit of the column: s, mm, or n/a for a quaternion.",
    "reference_frame": "What the position or orientation is relative to: start (the head at the recording's "
                       "start) or device (the MEG device's coordinates); n/a for the time.",
    "description": "What the column holds.",
}


@lru_cache(maxsize=None)
def _pattern(template: str) -> "re.Pattern[str]":
    parts, pos = [], 0
    for found in re.finditer(r"\{(\w+)\}", template):
        parts.append(re.escape(template[pos:found.start()]))
        parts.append(f"(?P<{found.group(1)}>{VALUES[found.group(1)]})")
        pos = found.end()
    parts.append(re.escape(template[pos:]))
    return re.compile("".join(parts))


def _fill(text: str, values: Mapping[str, str]) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: values.get(m.group(1), m.group(0)), text)


def description(kind: str, column: str) -> Optional[str]:
    """What the column ``column`` of a table of ``kind`` holds; None when
    :data:`COLUMNS` does not describe it."""
    for key, text in COLUMNS.get(kind, {}).items():
        if "{" not in key:
            if key == column:
                return text
            continue
        found = _pattern(key).fullmatch(column)
        if found:
            return _fill(text, found.groupdict())
    return None


def undescribed(kind: str, columns: Sequence[str]) -> List[str]:
    """The columns of ``columns`` :data:`COLUMNS` does not describe."""
    return [c for c in columns if description(kind, c) is None]


def sidecar(kind: str, columns: Sequence[str]) -> Dict[str, Dict[str, str]]:
    """The column descriptions of a table of ``kind`` with ``columns``, as a
    BIDS sidecar holds them (``{"<column>": {"Description": "..."}}``), in
    the columns' order; a column not described is left out."""
    out: Dict[str, Dict[str, str]] = {}
    for column in columns:
        text = description(kind, column)
        if text is not None and column not in out:
            out[column] = {"Description": text}
    return out


def names(kind: str) -> List[str]:
    """The columns of a table with fixed columns (the summaries'), in order."""
    return [key for key in COLUMNS[kind] if "{" not in key]
