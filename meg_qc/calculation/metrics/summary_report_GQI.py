# -*- coding: utf-8 -*-
"""Utilities for generating Global Quality Index reports."""

import configparser
from typing import Optional, Dict

import pandas as pd

from meg_qc.outputs import (
    Analysis, Found, Recording, beside, found_for, listed_as, listed_name, next_attempt, path_for, read, scan,
    select, write,
)
from meg_qc.calculation.settings_reading import _read_settings
from meg_qc.calculation.gqi2.attempt import write_attempt as write_gqi2_attempt
from meg_qc.outputs.kinds import MODALITIES
from meg_qc.summaries import (
    CORRELATION_THRESHOLD, bad_channel_percent, channel_types_of, high_correlations, mean_or_none, muscle_percent,
    noise_power_percent,
)


def high_correlation_column(threshold: float) -> str:
    """The name of the column of a GQI summary's ECG and EOG tables that
    counts the channels above ``threshold`` (``# |High Correlations| > 0.8``
    at the default, the name it has always had)."""
    return f"{HIGH_CORRELATIONS_PREFIX}{threshold:g}"


#: How that column's name starts, whatever the threshold.
HIGH_CORRELATIONS_PREFIX = "# |High Correlations| > "


def correlation_threshold_of(gqi_settings: Optional[dict]) -> float:
    """``[GlobalQualityIndex] correlation_threshold`` of the GQI's settings as
    MEEGqc reads them (the default when none are given)."""
    return float((gqi_settings or {}).get("correlation_threshold", CORRELATION_THRESHOLD))


def high_correlations_cell(item: dict) -> str:
    """The count of highly correlated channels of a GQI summary's ECG or EOG
    row: its column is named after the threshold it was counted with
    (``# |High Correlations| > 0.8`` at the default)."""
    for key, value in item.items():
        if str(key).startswith(HIGH_CORRELATIONS_PREFIX):
            return value
    return ""


def _safe_dict(val):
    """Return ``val`` if it is a dictionary, otherwise an empty ``dict``.

    This helper prevents ``AttributeError`` when optional sections of the
    metrics JSON are missing or set to ``null``. It normalizes any non mapping
    values to an empty dictionary so subsequent ``.get()`` calls succeed.
    """

    return val if isinstance(val, dict) else {}


def _safe_dataframe(obj):
    """Return a ``DataFrame`` from ``obj`` while tolerating malformed inputs.

    ``obj`` is expected to be a mapping. When it is not, an empty
    ``DataFrame`` is returned.  Some metrics can store scalar dictionaries
    (e.g. results for a single epoch). In that case ``pandas`` raises a
    ``ValueError`` if we try to build a ``DataFrame`` directly.  This helper
    converts such scalar dictionaries into a single-row ``DataFrame`` so the
    rest of the code can operate uniformly.
    """
    if not isinstance(obj, dict):
        return pd.DataFrame()

    try:
        return pd.DataFrame(obj)
    except ValueError:
        # Fall back to single-row construction for scalar dictionaries
        return pd.DataFrame([{k: v for k, v in obj.items()}])


def _format_count_percent(count: Optional[float], percent: Optional[float]) -> str:
    """Return a human readable string for channel counts and percentages.

    When either ``count`` or ``percent`` is missing the function returns
    ``"NA"`` so that tables keep their column layout even for systems that do
    not provide both sensor types (e.g. CTF which only has gradiometers).
    """

    if count is None and percent is None:
        return "NA"
    if count is None:
        return f"NA ({percent:.1f}%)" if percent is not None else "NA"
    if percent is None:
        return str(count)
    return f"{count} ({percent:.1f}%)"


def _task_label(recording: Recording) -> str:
    """The recording's BIDS task label, with its run when it has one
    (``deduction (run-1)``): the group table's ``task`` column. ``""``
    without a task."""
    task = recording.entity("task")
    if not task:
        return ""
    run = recording.entity("run")
    return f"{task} (run-{run})" if run else task


def _get_sensor_param(section: dict, subsection: str, param: str, preferred: str = "mag", fallback: str = "grad"):
    """Return a sensor-specific parameter preferring magnetometers when present.

    Elekta datasets expose both magnetometer and gradiometer entries. CTF data
    only provides gradiometers, so we fall back to ``fallback`` when the
    ``preferred`` sensor entry is missing. EEG-only datasets are also checked.
    Returning ``"NA"`` ensures that the summary table retains the same column
    layout for concatenation across systems.
    """

    container = _safe_dict(_safe_dict(section).get(subsection))
    preferred_section = _safe_dict(container.get(preferred))
    if preferred_section and preferred_section.get(param) is not None:
        return preferred_section.get(param)

    fallback_section = _safe_dict(container.get(fallback))
    if fallback_section and fallback_section.get(param) is not None:
        return fallback_section.get(param)

    # Try EEG as additional fallback for EEG-only datasets
    eeg_section = _safe_dict(container.get("eeg"))
    if eeg_section and eeg_section.get(param) is not None:
        return eeg_section.get(param)

    return "NA"


# ---------------------------------------------------------------------------
# High level helper functions
# ---------------------------------------------------------------------------


def reference_source(simple_metrics: Found, kind: str, data: dict) -> str:
    """Where a recording's ``kind`` reference came from: what the metric
    recorded (``reference_source``), else the ``signal_source`` of its
    reference table beside the metrics (outputs written before the metrics
    recorded it), else ``unknown``."""
    recorded = _safe_dict(data.get(kind)).get("reference_source")
    if recorded:
        return str(recorded)
    table = beside(simple_metrics, f"{kind.lower()}_reference", source="")
    if table is not None and table.path.is_file():
        try:
            value = read(table, columns=["signal_source"], rows=1)["signal_source"].iloc[0]
            if pd.notna(value):
                return str(value)
        except (ValueError, KeyError, IndexError, OSError):
            pass
    return "unknown"


def is_synthetic(source: str) -> bool:
    """A reference that was not recorded: reconstructed by MNE, or a plugin's."""
    return str(source).strip().lower() not in ("recorded", "correlation_recorded", "none", "unknown", "")


#: The words the GQI summary's tables name each channel type by.
_SENSOR_NAMES = {"mag": "MAGNETOMETERS", "grad": "GRADIOMETERS", "eeg": "EEG CHANNELS"}

#: The GQI's default thresholds and weights, overridden by the settings.
_DEFAULT_THRESHOLDS = {
    "ch": {"start": 5.0, "end": 30.0, "weight": 0.32},
    "corr": {"start": 5.0, "end": 25.0, "weight": 0.24},
    "mus": {"start": 1.0, "end": 10.0, "weight": 0.24},
    "psd": {"start": 1.0, "end": 5.0, "weight": 0.2},
}


def _channel_table(source) -> pd.DataFrame:
    """A table of the noisy and flat channels of each type."""
    rows = []
    for sensor_type in ["mag", "grad", "eeg"]:
        data_for_sensor = _safe_dict(_safe_dict(source).get(sensor_type))
        n_noisy = data_for_sensor.get("number_of_noisy_ch")
        p_noisy = data_for_sensor.get("percent_of_noisy_ch")
        n_flat = data_for_sensor.get("number_of_flat_ch")
        p_flat = data_for_sensor.get("percent_of_flat_ch")
        rows.append({"Metric": "Noisy Channels", sensor_type: _format_count_percent(n_noisy, p_noisy)})
        rows.append({"Metric": "Flat Channels", sensor_type: _format_count_percent(n_flat, p_flat)})
    df = pd.DataFrame(rows)
    df = df.groupby("Metric").first().reset_index()
    return df.rename(columns=_SENSOR_NAMES)


def _stored_or(stored, counted):
    """A total as the metrics stored it, else as counted."""
    return counted if stored is None else stored


def _epoch_totals(data_for_sensor: dict) -> tuple:
    """A channel type's noisy and flat epochs, their counts and shares: as
    stored, else counted from the per-epoch details."""
    total_noisy = data_for_sensor.get("total_num_noisy_ep")
    total_noisy_pct = data_for_sensor.get("total_perc_noisy_ep")
    total_flat = data_for_sensor.get("total_num_flat_ep")
    total_flat_pct = data_for_sensor.get("total_perc_flat_ep")

    details = data_for_sensor.get("details")
    if isinstance(details, list) and details:
        total_epochs = len(details)
        noisy_count = sum(1 for item in details if item.get("epoch_too_noisy") is True)
        flat_count = sum(1 for item in details if item.get("epoch_too_flat") is True)
        total_noisy = _stored_or(total_noisy, noisy_count)
        total_flat = _stored_or(total_flat, flat_count)
        total_noisy_pct = _stored_or(total_noisy_pct, round(noisy_count / total_epochs * 100, 1))
        total_flat_pct = _stored_or(total_flat_pct, round(flat_count / total_epochs * 100, 1))

    return total_noisy, total_noisy_pct, total_flat, total_flat_pct


def _epoch_table(source) -> pd.DataFrame:
    """A table of the noisy and flat epochs of each type."""
    rows = []
    for sensor_type in ["mag", "grad", "eeg"]:
        data_for_sensor = _safe_dict(_safe_dict(source).get(sensor_type))
        total_noisy, total_noisy_pct, total_flat, total_flat_pct = _epoch_totals(data_for_sensor)
        rows.append(
            {
                "Sensor Type": _SENSOR_NAMES.get(sensor_type, sensor_type.upper()),
                "Noisy Epochs": _format_count_percent(total_noisy, total_noisy_pct),
                "Flat Epochs": _format_count_percent(total_flat, total_flat_pct),
            }
        )
    return pd.DataFrame(rows)


def _amplitude_part(data: dict, key: str, whole: str, epochs: str, level: str):
    """STD's or PtP's part of the summary (``key``: ``STD`` or
    ``PTP_MANUAL``): its channel table, its epoch table, its level and its
    epochs' multiplier (``NA`` when the measure is absent; a CTF recording's
    from its gradiometers)."""
    if not bool(data.get(key)):
        return pd.DataFrame(), pd.DataFrame(), "NA", "NA"
    # ``<epochs>`` can be ``null`` in the metrics JSON: ``_safe_dict`` gives a
    # dictionary before the multiplier is requested.
    return (_channel_table(data[key][whole]), _epoch_table(_safe_dict(data[key].get(epochs, {}))),
            _get_sensor_param(data.get(key, {}), whole, level),
            _get_sensor_param(data.get(key, {}), epochs, "noisy_channel_multiplier"))


def _psd_table(noise_mag, noise_grad, noise_eeg=None) -> pd.DataFrame:
    """A table with global PSD noise percentages."""
    df = pd.DataFrame([
        {"Metric": "Noise Power", "mag": noise_mag, "grad": noise_grad, "eeg": noise_eeg}
    ])

    def _fmt_noise(val):
        return f"{val:.2f}%" if val is not None else "NA"

    df["mag"] = df["mag"].map(_fmt_noise)
    df["grad"] = df["grad"].map(_fmt_noise)
    df["eeg"] = df["eeg"].map(_fmt_noise)
    return df.rename(columns=_SENSOR_NAMES)


def _thresholds_of(gqi_settings: Optional[dict]) -> dict:
    """The GQI's thresholds and weights: the defaults, each part overridden
    by the settings' when given."""
    thresholds = {key: dict(value) for key, value in _DEFAULT_THRESHOLDS.items()}
    if gqi_settings is not None:
        # Override defaults with user supplied thresholds when available
        for key, val in gqi_settings.items():
            if isinstance(val, dict):
                thresholds[key] = {**thresholds.get(key, {}), **val}
    return thresholds


def _quality(M, start, end) -> float:
    """Linear quality value between ``start`` and ``end`` thresholds."""
    if M <= start:
        return 1.0
    if M >= end:
        return 0.0
    f = (M - start) / (end - start)
    return 1.0 - f


def _quality_or_one(M, part: dict) -> float:
    """The quality of a measure (:func:`_quality` within its part's range),
    1 when it was not measured."""
    return _quality(M, part["start"], part["end"]) if M is not None else 1.0


def _correlation_table(data: dict, section: str, contamination_key: str, threshold: float):
    """A table with the channels whose |correlation| with the ECG or EOG
    lies above ``threshold`` (its column named after it): no count ("NA")
    for a channel type the recording lacks, of which it has 0 channels. The
    percentages the GQI averages are every type's, as GQI 1 has always
    averaged them (0 for a type the recording lacks). ``(table,
    percentages)``; an empty table when the measure is absent."""
    if not bool(data.get(section)):
        return pd.DataFrame(), []
    results = []
    percentages = []
    has = channel_types_of(data)
    for sensor_type, high_corr, total, percent in high_correlations(data, section, contamination_key, threshold):
        percentages.append(percent)
        results.append(
            {
                "Sensor Type": _SENSOR_NAMES.get(sensor_type, sensor_type.upper()),
                high_correlation_column(threshold): (f"{high_corr} ({percent:.1f}%)"
                                                     if has is None or sensor_type in has else "NA"),
                "Total Channels": total,
            }
        )
    return pd.DataFrame(results), percentages


def _is_noisy(desc: str) -> bool:
    """Whether the description of an ECG or EOG record written before its
    ``reference_problems`` existed (C4.4: MEEGqc 1.2.0's outputs among them)
    says its reference is noisy: by the words it was written with."""
    # An ECG channel in which no heartbeat was found (ECG_EOG_meg_qc.NO_HEARTBEAT) was called too noisy up to
    # C3.3, and is judged as it was then.
    noisy_markers = ["too noisy", "does not have expected", "can not be detected", "no heartbeat was found"]
    return any(m in desc for m in noisy_markers)


#: The problems of an ECG or EOG record's ``reference_problems`` (ECG_EOG_meg_qc.REFERENCE_PROBLEMS, C4.4) that
#: make GQI 1 judge its reference noisy: those whose words :func:`_is_noisy` finds in a description (a recorded
#: lead too noisy or without a heartbeat, a mean wave of an unexpected shape, no EOG channel). The others (a noisy
#: lead used all the same, MNE's reconstruction failing its checks or made from flat channels, a plugin failing
#: its checks) were never in those words, and GQI 1 keeps its values.
NOISY_REFERENCE_PROBLEMS = frozenset({"lead_too_noisy", "lead_without_heartbeat", "mean_wave_unexpected_shape",
                                      "no_eog_channel"})
#: Where a reference comes from when it is the recording's own (its record's ``reference_source``).
_OWN_SOURCES = ("recorded", "mne_reconstructed")


def noisy_reference(block: dict, kind: str) -> bool:
    """Whether GQI 1 judges the ``kind`` (``ECG`` or ``EOG``) reference of a
    recording's record (``block``, its SimpleMetrics block) noisy: by the
    record's ``reference_problems`` (C4.4), and a record written before them
    by the words of its description (:func:`_is_noisy`). As GQI 1 always
    judged: a problem met before the channels were ranked against the
    recording's own recorded or reconstructed reference (a noisy ECG lead
    dropped, MNE's reconstruction ranked) does not count, such a record
    having no description to hold its words; one met before a plugin's
    reference stood in (its description led by them) does."""
    problems = block.get("reference_problems")
    if problems is None:
        return _is_noisy(str(block.get("description", "")).lower())
    if f"all_channels_ranked_by_{kind}_contamination_level" in block and block.get("reference_source") in _OWN_SOURCES:
        return False
    return not NOISY_REFERENCE_PROBLEMS.isdisjoint(problems)


def _correlation_quality(noisy: bool, pct, weight: float, part: dict) -> float:
    """The quality of the ECG's or EOG's correlations: 0.5 for a noisy
    reference, else :func:`_quality` of the share of channels highly
    correlated; 1 when it does not count (no weight)."""
    return (
        0.5 if noisy else _quality(pct, part["start"], part["end"])
        if weight
        else 1.0
    )


def _gqi(thresholds: dict, weights: dict, qualities: dict, compute_gqi: bool) -> tuple:
    """The GQI from each part's quality and weight (scaled to 0 to 100), and
    each part's penalty; ``(None, {})`` when it is not computed."""
    # Sum of weights used for normalizing the GQI calculation
    weights_sum = (
        thresholds["ch"]["weight"] + weights["ecg"] + weights["eog"] + thresholds["mus"]["weight"]
        + thresholds["psd"]["weight"]
    )
    if weights_sum == 0:
        weights_sum = 1.0
    if not compute_gqi:
        return None, {}
    q_ch, q_corr_ecg, q_corr_eog, q_mus, q_psd = (qualities[k] for k in ("ch", "ecg", "eog", "mus", "psd"))
    # Weighted combination of quality scores scaled to 0-100
    GQI = round(
        100.0
        * (
            thresholds["ch"]["weight"] * q_ch
            + weights["ecg"] * q_corr_ecg
            + weights["eog"] * q_corr_eog
            + thresholds["mus"]["weight"] * q_mus
            + thresholds["psd"]["weight"] * q_psd
        )
        / weights_sum,
        2,
    )
    # Penalties reflect the individual contribution of each metric
    penalties = {
        "ch": 100 * thresholds["ch"]["weight"] * (1 - q_ch) / weights_sum,
        "corr": 100 * (weights["ecg"] * (1 - q_corr_ecg) + weights["eog"] * (1 - q_corr_eog)) / weights_sum,
        "mus": 100 * thresholds["mus"]["weight"] * (1 - q_mus) / weights_sum,
        "psd": 100 * thresholds["psd"]["weight"] * (1 - q_psd) / weights_sum,
    }
    return GQI, penalties


def _switches(data: dict, gqi_settings: Optional[dict]) -> tuple:
    """Whether the GQI is computed (STD, PSD and PtP are needed) and
    whether the ECG and EOG correlations count in it (both must be there)."""
    compute_gqi = True
    include_corr = True
    if gqi_settings is not None:
        # Override default behavior when configuration is provided
        compute_gqi = gqi_settings.get("compute_gqi", True)
        include_corr = gqi_settings.get("include_ecg_eog", True)

    # If correlation metrics are missing treat it as disabled
    if not (bool(data.get("ECG")) and bool(data.get("EOG"))):
        include_corr = False

    # Only compute GQI when mandatory metrics are available
    compute_gqi = (
        compute_gqi
        and bool(data.get("STD"))
        and bool(data.get("PSD"))
        and bool(data.get("PTP_MANUAL"))
    )
    return compute_gqi, include_corr


def _references_of(json_file: Found, data: dict, gqi_settings: Optional[dict]) -> dict:
    """Where each reference came from (recorded, mne_reconstructed or a
    plugin's name), and whether the settings leave it out of the GQI."""
    exclude_synthetic = bool((gqi_settings or {}).get("exclude_synthetic_references", False))
    ecg_source = reference_source(json_file, "ECG", data) if bool(data.get("ECG")) else "none"
    eog_source = reference_source(json_file, "EOG", data) if bool(data.get("EOG")) else "none"
    return {
        "ecg_signal_source": ecg_source,
        "eog_signal_source": eog_source,
        "ecg_left_out_of_gqi": exclude_synthetic and is_synthetic(ecg_source),
        "eog_left_out_of_gqi": exclude_synthetic and is_synthetic(eog_source),
    }


def _correlation_weights(thresholds: dict, include_corr: bool, data: dict, references: dict) -> dict:
    """The correlation weight split equally between ECG and EOG: each its
    half when it counts (included, present, not left out), else 0."""
    weight_corr_each = thresholds["corr"]["weight"] / 2
    return {kind: weight_corr_each if include_corr and bool(data.get(kind.upper()))
            and not references[f"{kind}_left_out_of_gqi"] else 0.0 for kind in ("ecg", "eog")}


def create_summary_report(
    json_file: Found,
    file_name: str = "first_sight_report.json",
    gqi_settings: Optional[Dict[str, Dict[str, float]]] = None,
) -> dict:
    """One recording's Global Quality summary, from its metrics JSON file.

    Writes nothing: :func:`generate_gqi_summary` writes the summary as the
    output kind ``gqi_recording`` (through :func:`meg_qc.outputs.write`).

    Parameters
    ----------
    json_file : Found
        The ``SimpleMetrics`` JSON file generated by the calculation pipeline
        (what :mod:`meg_qc.outputs` found; read through
        :func:`meg_qc.outputs.read`).
    file_name : str
        The name the summary is written under; the summary records it.
    gqi_settings : dict | None
        Dictionary with Global Quality Index configuration. When ``None`` the
        default thresholds defined in this function are used.
    """

    # Read the metrics produced by the calculation pipeline
    data = read(json_file)

    # Retrieve nested structures safely in case metrics were not computed
    muscle = _safe_dict(data.get("MUSCLE"))
    psd_global = _safe_dict(_safe_dict(data.get("PSD")).get("PSD_global"))

    # Percentage of power attributed to noise for each sensor type (the
    # measures are computed in meg_qc.summaries, which stores them too)
    noise = {kind: noise_power_percent(psd_global, kind) for kind in ("mag", "grad", "eeg")}
    # Average noise level across available sensor types. For CTF data only the
    # gradiometer branch is available, but Elekta data (mag+grad) keeps the
    # original averaging behavior unchanged. EEG data adds another branch.
    M_psd = mean_or_none([v for v in noise.values() if v is not None])

    compute_gqi, include_corr = _switches(data, gqi_settings)
    # The absolute correlation above which a channel counts as highly
    # correlated ([GlobalQualityIndex] correlation_threshold).
    threshold = correlation_threshold_of(gqi_settings)

    general_df, std_epoch_df, std_lvl, std_epoch_lvl = _amplitude_part(
        data, "STD", "STD_all_time_series", "STD_epoch", "std_lvl")
    ptp_df, ptp_epoch_df, ptp_lvl, ptp_epoch_lvl = _amplitude_part(
        data, "PTP_MANUAL", "ptp_manual_all", "ptp_manual_epoch", "ptp_lvl")
    psd_df = _psd_table(noise["mag"], noise["grad"], noise["eeg"])
    thresholds = _thresholds_of(gqi_settings)

    # Summaries of ECG and EOG channel correlations
    ecg_df, ecg_percents = _correlation_table(data, "ECG", "all_channels_ranked_by_ECG_contamination_level",
                                              threshold)
    eog_df, eog_percents = _correlation_table(data, "EOG", "all_channels_ranked_by_EOG_contamination_level",
                                              threshold)

    # Average percentage of bad (noisy or flat) channels for STD and PTP
    std_pct = bad_channel_percent(data["STD"].get("STD_all_time_series")) if bool(data.get("STD")) else None
    ptp_pct = bad_channel_percent(data["PTP_MANUAL"].get("ptp_manual_all")) if bool(data.get("PTP_MANUAL")) else None
    bad_pct = mean_or_none([v for v in (std_pct, ptp_pct) if v is not None])
    ecg_pct = mean_or_none(ecg_percents)
    eog_pct = mean_or_none(eog_percents)

    references = _references_of(json_file, data, gqi_settings)
    weights = _correlation_weights(thresholds, include_corr, data, references)
    muscle_pct = muscle_percent(muscle)
    qualities = {
        "ch": _quality_or_one(bad_pct, thresholds["ch"]),
        "ecg": _correlation_quality(noisy_reference(_safe_dict(data.get("ECG")), "ECG"),
                                    ecg_pct, weights["ecg"], thresholds["corr"]),
        "eog": _correlation_quality(noisy_reference(_safe_dict(data.get("EOG")), "EOG"),
                                    eog_pct, weights["eog"], thresholds["corr"]),
        "mus": _quality_or_one(muscle_pct, thresholds["mus"]),
        "psd": _quality_or_one(M_psd, thresholds["psd"]),
    }
    GQI, penalties = _gqi(thresholds, weights, qualities, compute_gqi)

    # Collate all results into a JSON-friendly structure
    return {
        "file_name": file_name,
        "GQI": GQI,
        "STD_time_series": general_df.to_dict(orient="records"),
        "PTP_time_series": ptp_df.to_dict(orient="records"),
        "STD_epoch_summary": std_epoch_df.to_dict(orient="records"),
        "PTP_epoch_summary": ptp_epoch_df.to_dict(orient="records"),
        "ECG_correlation_summary": ecg_df.to_dict(orient="records"),
        "EOG_correlation_summary": eog_df.to_dict(orient="records"),
        "PSD_noise_summary": psd_df.to_dict(orient="records"),
        "Muscle_events": {"# Muscle Events": _safe_dict(muscle.get("zscore_thresholds")).get("number_muscle_events"),
                          "total_number_of_events": muscle.get("total_number_of_events")},
        "GQI_penalties": penalties,
        "references": references,
        "GQI_metrics": {
            "bad_pct": bad_pct,
            "std_pct": std_pct,
            "ptp_pct": ptp_pct,
            "ecg_pct": ecg_pct,
            "eog_pct": eog_pct,
            "muscle_pct": muscle_pct,
            "psd_noise_pct": M_psd,
        },
        "parameters": {
            "std_lvl": std_lvl,
            "ptp_lvl": ptp_lvl,
            "std_epoch_lvl": std_epoch_lvl,
            "ptp_epoch_lvl": ptp_epoch_lvl,
        },
    }

def _group_table(rows) -> pd.DataFrame:
    """A GQI group table from its rows (one per recording), ``task`` first."""
    df = pd.DataFrame(rows)
    cols = df.columns.tolist()
    if "task" in cols:
        cols.insert(0, cols.pop(cols.index("task")))
        df = df[cols]
    return df


def generate_gqi_summary(analysis: Analysis, config_file: str) -> None:
    """Generate Global Quality Index summaries from existing metrics.

    One new attempt (:func:`meg_qc.outputs.next_attempt`): a summary of
    every recording's ``SimpleMetrics`` file the analysis holds (today's
    layout and every form released versions wrote, found by
    :func:`meg_qc.outputs.scan`), one group table per modality from them,
    and the ``[GlobalQualityIndex]`` settings used. Every file is written
    through :func:`meg_qc.outputs.write`.

    Parameters
    ----------
    analysis
        The analysis (:func:`meg_qc.outputs.analysis_for`): the metrics are
        read where its calculation is (``analysis.source``), the attempt is
        written into ``analysis.root``.
    config_file
        Settings INI path used to read ``[GlobalQualityIndex]`` parameters.
        One that cannot be read raises the calculation's ``ValueError``
        ("The settings file ... could not be read: ...") before anything is
        written.
    """
    # Load user configuration to retrieve GQI settings: a file that cannot
    # be read stops here, with a sentence, before anything is written.
    qc_params = _read_settings(config_file)
    gqi_params = qc_params.get("GlobalQualityIndex")

    inventory = scan(analysis)
    attempt = next_attempt(analysis, inventory)
    # Recordings in sorted order (by file name: subject, session, task, run),
    # so the group tables' rows do not follow the order the file system
    # happens to list them in; by the names MEEGqc lists them under, so every
    # layout gives the same order.
    metrics = sorted(select(inventory, "simple_metrics"), key=lambda f: (listed_name(f), listed_as(f)))
    rows: Dict[str, list] = {}
    for found in metrics:
        recording = found.recording
        # BIDS entity labels must be alphanumeric, so the attempt is folded
        # into the desc as CamelCase (GlobalSummaryReportAttempt<N>); the
        # summary sits in sub-X/ of the attempt, without the session folder.
        name = path_for(analysis, "gqi_recording", recording, attempt=attempt).name
        summary = create_summary_report(found, name, gqi_params)
        written = write(analysis, "gqi_recording", summary, recording=recording, attempt=attempt)
        print(f"JSON summary successfully generated: {written}")
        # The group table is made of the summaries as written (read back, so
        # its values are the file's).
        js = read(found_for(analysis, "gqi_recording", recording, attempt=attempt))
        row = {"task": _task_label(recording), "session": recording.session or "",
               "subject": f"sub-{recording.subject}"}
        row.update(flatten_summary_metrics(js))
        # The recording's modality, from its name: never a folder's.
        row["modality"] = recording.modality
        rows.setdefault(recording.modality, []).append(row)

    # One table per modality (BIDS-valid names: the desc label
    # GlobalQualityIndexAttempt<N>, the modality as suffix), MEG first.
    for modality in MODALITIES:
        if rows.get(modality):
            write(analysis, "gqi_table", _group_table(rows[modality]), attempt=attempt, modality=modality)

    # GQI 2 beside it, scored from the recordings' stored family measures (meg_qc.calculation.gqi2).
    write_gqi2_attempt(analysis, inventory, attempt, qc_params.get("GQI2"))

    # The settings used for this attempt, for reproducibility.
    cfg = configparser.ConfigParser()
    src = configparser.ConfigParser()
    src.read(config_file)
    if src.has_section("GlobalQualityIndex"):
        cfg["GlobalQualityIndex"] = src["GlobalQualityIndex"]
    write(analysis, "gqi_settings", cfg, attempt=attempt)

    from meg_qc.derivative_description import write_description
    write_description(analysis, "Global Quality Index")
    print(f"Attempt {attempt} completed: {len(metrics)} recording(s) summarized in {analysis.root}")


def _parse_count_percent(val: str):
    """Return ``(count, percent)`` from strings like ``"10 (5.0%)"``."""
    if not isinstance(val, str):
        return val, None
    try:
        if "(" in val and "%" in val:
            count_str, rest = val.split("(", 1)
            count = float(count_str.strip())
            percent = float(rest.strip().strip(")% "))
            return count, percent
        if val.endswith("%"):
            return None, float(val.strip("%"))
        return float(val), None
    except Exception:
        return None, None


def _parse_percent(val: str):
    """Parse a percentage string like ``"10.5%"``."""
    if isinstance(val, str):
        try:
            return float(val.strip().strip("%"))
        except Exception:
            return None
    return float(val)


#: The columns of a GQI summary's tables by channel type, and the short
#: name each type has in the flattened row.
_TYPE_COLUMNS = [("MAGNETOMETERS", "mag"), ("GRADIOMETERS", "grad"), ("EEG CHANNELS", "eeg")]


def _sensor_key(sensor_type_str):
    """Map human-readable sensor names to short keys."""
    if sensor_type_str == "MAGNETOMETERS":
        return "mag"
    elif sensor_type_str == "GRADIOMETERS":
        return "grad"
    elif sensor_type_str == "EEG CHANNELS":
        return "eeg"
    return sensor_type_str.lower().replace(" ", "_")


def _time_series_columns(row: dict, items, prefix: str) -> None:
    """The noisy and flat channels of the whole recording (``<prefix>_ts_``)."""
    for item in items:
        metric = item.get("Metric", "").replace(" ", "_").lower()
        for col_name, short in _TYPE_COLUMNS:
            num, pct = _parse_count_percent(item.get(col_name, ""))
            row[f"{prefix}_ts_{metric}_{short}_num"] = num
            row[f"{prefix}_ts_{metric}_{short}_percentage"] = pct


def _epoch_columns(row: dict, items, prefix: str) -> None:
    """The noisy and flat epochs of each channel type (``<prefix>_ep_``)."""
    for item in items:
        sensor = _sensor_key(item.get("Sensor Type", ""))
        num_noisy, pct_noisy = _parse_count_percent(item.get("Noisy Epochs", ""))
        num_flat, pct_flat = _parse_count_percent(item.get("Flat Epochs", ""))
        row[f"{prefix}_ep_{sensor}_noisy_num"] = num_noisy
        row[f"{prefix}_ep_{sensor}_noisy_percentage"] = pct_noisy
        row[f"{prefix}_ep_{sensor}_flat_num"] = num_flat
        row[f"{prefix}_ep_{sensor}_flat_percentage"] = pct_flat


def _correlation_columns(row: dict, items, prefix: str) -> None:
    """The channels highly correlated with the ECG or EOG, by channel type."""
    for item in items:
        sensor = _sensor_key(item.get("Sensor Type", ""))
        num, pct = _parse_count_percent(high_correlations_cell(item))
        total = item.get("Total Channels")
        row[f"{prefix}_{sensor}_high_corr_num"] = num
        row[f"{prefix}_{sensor}_high_corr_percentage"] = pct
        row[f"{prefix}_{sensor}_total_channels"] = total


def flatten_summary_metrics(js: dict) -> dict:
    """Flatten one GlobalSummaryReport JSON into numeric columns."""
    row = {}
    if js.get("GQI") is not None:
        row["GQI"] = js.get("GQI")

    _time_series_columns(row, js.get("STD_time_series", []), "STD")
    _time_series_columns(row, js.get("PTP_time_series", []), "PTP")
    _epoch_columns(row, js.get("STD_epoch_summary", []), "STD")
    _epoch_columns(row, js.get("PTP_epoch_summary", []), "PTP")
    _correlation_columns(row, js.get("ECG_correlation_summary", []), "ECG")
    _correlation_columns(row, js.get("EOG_correlation_summary", []), "EOG")

    for item in js.get("PSD_noise_summary", []):
        row["PSD_noise_mag_percentage"] = _parse_percent(item.get("MAGNETOMETERS", "0"))
        row["PSD_noise_grad_percentage"] = _parse_percent(item.get("GRADIOMETERS", "0"))

    muscle = js.get("Muscle_events", {})
    row["Muscle_events_num"] = muscle.get("# Muscle Events")
    row["Muscle_events_total"] = muscle.get("total_number_of_events")

    for prefix, key in (("GQI_penalty_", "GQI_penalties"), ("GQI_", "GQI_metrics"), ("param_", "parameters")):
        for name, val in js.get(key, {}).items():
            row[f"{prefix}{name}"] = val

    # Where the ECG and EOG references came from, and whether the GQI left them out.
    row.update(js.get("references", {}))

    return row
