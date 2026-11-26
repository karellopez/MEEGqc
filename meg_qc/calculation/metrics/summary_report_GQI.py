# -*- coding: utf-8 -*-
"""Utilities for generating Global Quality Index reports."""

import configparser
from statistics import mean
from typing import Optional, Dict

import pandas as pd

from meg_qc.outputs import (
    Analysis, Found, Recording, beside, found_for, listed_as, listed_name, next_attempt, path_for, read, scan,
    select, write,
)
from meg_qc.outputs.kinds import MODALITIES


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
    psd = _safe_dict(data.get("PSD"))
    psd_global = _safe_dict(psd.get("PSD_global"))

    # Number of events used when computing the muscle metric
    total_events = muscle.get("total_number_of_events")

    # Extract PSD noise information for magnetometers, gradiometers, and EEG
    psd_details_mag = _safe_dict(_safe_dict(psd_global.get("mag")).get("details"))
    psd_details_grad = _safe_dict(_safe_dict(psd_global.get("grad")).get("details"))
    psd_details_eeg = _safe_dict(_safe_dict(psd_global.get("eeg")).get("details"))

    has_mag_psd = bool(psd_details_mag)
    has_grad_psd = bool(psd_details_grad)
    has_eeg_psd = bool(psd_details_eeg)

    # Percentage of power attributed to noise for each sensor type
    noisy_power_mag = (
        sum(
            d.get("percent_of_this_noise_ampl_relative_to_all_signal_global", 0)
            for d in psd_details_mag.values()
        )
        if has_mag_psd
        else None
    )
    noisy_power_grad = (
        sum(
            d.get("percent_of_this_noise_ampl_relative_to_all_signal_global", 0)
            for d in psd_details_grad.values()
        )
        if has_grad_psd
        else None
    )
    noisy_power_eeg = (
        sum(
            d.get("percent_of_this_noise_ampl_relative_to_all_signal_global", 0)
            for d in psd_details_eeg.values()
        )
        if has_eeg_psd
        else None
    )

    # Average noise level across available sensor types. For CTF data only the
    # gradiometer branch is available, but Elekta data (mag+grad) keeps the
    # original averaging behavior unchanged. EEG data adds another branch.
    noise_values = [v for v in [noisy_power_mag, noisy_power_grad, noisy_power_eeg] if v is not None]
    if noise_values:
        M_psd = mean(noise_values)
    else:
        M_psd = None

    # Determine which metrics are available
    std_present = bool(data.get("STD"))
    psd_present = bool(data.get("PSD"))
    ptp_present = bool(data.get("PTP_MANUAL"))
    ecg_present = bool(data.get("ECG"))
    eog_present = bool(data.get("EOG"))

    compute_gqi = True
    include_corr = True
    if gqi_settings is not None:
        # Override default behavior when configuration is provided
        compute_gqi = gqi_settings.get("compute_gqi", True)
        include_corr = gqi_settings.get("include_ecg_eog", True)

    # If correlation metrics are missing treat it as disabled
    if not (ecg_present and eog_present):
        include_corr = False

    # Only compute GQI when mandatory metrics are available
    compute_gqi = (
        compute_gqi
        and std_present
        and psd_present
        and ptp_present
    )

    def build_summary_table(source):
        """Return a table summarizing noisy and flat channels."""
        rows = []
        sensor_map = {"mag": "MAGNETOMETERS", "grad": "GRADIOMETERS", "eeg": "EEG CHANNELS"}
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
        df.rename(columns=sensor_map, inplace=True)
        return df

    def build_epoch_summary(source):
        """Return a table summarizing noisy and flat epochs."""
        def _resolve_epoch_totals(data_for_sensor):
            total_noisy = data_for_sensor.get("total_num_noisy_ep")
            total_noisy_pct = data_for_sensor.get("total_perc_noisy_ep")
            total_flat = data_for_sensor.get("total_num_flat_ep")
            total_flat_pct = data_for_sensor.get("total_perc_flat_ep")

            details = data_for_sensor.get("details")
            if isinstance(details, list) and details:
                total_epochs = len(details)
                noisy_count = sum(1 for item in details if item.get("epoch_too_noisy") is True)
                flat_count = sum(1 for item in details if item.get("epoch_too_flat") is True)
                if total_noisy is None:
                    total_noisy = noisy_count
                if total_flat is None:
                    total_flat = flat_count
                if total_noisy_pct is None:
                    total_noisy_pct = round(noisy_count / total_epochs * 100, 1)
                if total_flat_pct is None:
                    total_flat_pct = round(flat_count / total_epochs * 100, 1)

            return total_noisy, total_noisy_pct, total_flat, total_flat_pct

        rows = []
        sensor_map = {"mag": "MAGNETOMETERS", "grad": "GRADIOMETERS", "eeg": "EEG CHANNELS"}
        for sensor_type in ["mag", "grad", "eeg"]:
            data_for_sensor = _safe_dict(_safe_dict(source).get(sensor_type))
            total_noisy, total_noisy_pct, total_flat, total_flat_pct = _resolve_epoch_totals(data_for_sensor)
            rows.append(
                {
                    "Sensor Type": sensor_map.get(sensor_type, sensor_type.upper()),
                    "Noisy Epochs": _format_count_percent(
                        total_noisy,
                        total_noisy_pct,
                    ),
                    "Flat Epochs": _format_count_percent(
                        total_flat,
                        total_flat_pct,
                    ),
                }
            )
        return pd.DataFrame(rows)

    if std_present:
        general_df = build_summary_table(data["STD"]["STD_all_time_series"])
        std_epoch_df = build_epoch_summary(_safe_dict(data["STD"].get("STD_epoch", {})))
        std_lvl = _get_sensor_param(data.get("STD", {}), "STD_all_time_series", "std_lvl")
        # ``STD_epoch`` can be ``null`` in the metrics JSON. Applying ``_safe_dict``
        # twice ensures we always operate on a dictionary before requesting the
        # sensor multiplier. For CTF data the value is taken from gradiometers.
        std_epoch_lvl = _get_sensor_param(
            data.get("STD", {}), "STD_epoch", "noisy_channel_multiplier"
        )
    else:
        general_df = pd.DataFrame()
        std_epoch_df = pd.DataFrame()
        std_lvl = "NA"
        std_epoch_lvl = "NA"

    if ptp_present:
        ptp_df = build_summary_table(data["PTP_MANUAL"]["ptp_manual_all"])
        ptp_epoch_df = build_epoch_summary(_safe_dict(data["PTP_MANUAL"].get("ptp_manual_epoch", {})))
        ptp_lvl = _get_sensor_param(data.get("PTP_MANUAL", {}), "ptp_manual_all", "ptp_lvl")
        # ``ptp_manual_epoch`` can also be ``null``. By wrapping the nested
        # ``get`` calls with ``_safe_dict`` we ensure a default dictionary and
        # avoid ``AttributeError`` when extracting the multiplier. For CTF data
        # the gradiometer entry is used instead of failing on the missing mag.
        ptp_epoch_lvl = _get_sensor_param(
            data.get("PTP_MANUAL", {}), "ptp_manual_epoch", "noisy_channel_multiplier"
        )
    else:
        ptp_df = pd.DataFrame()
        ptp_epoch_df = pd.DataFrame()
        ptp_lvl = "NA"
        ptp_epoch_lvl = "NA"

    def build_psd_summary(noise_mag, noise_grad, noise_eeg=None):
        """Return a table with global PSD noise percentages."""
        df = pd.DataFrame([
            {"Metric": "Noise Power", "mag": noise_mag, "grad": noise_grad, "eeg": noise_eeg}
        ])

        def _fmt_noise(val):
            return f"{val:.2f}%" if val is not None else "NA"

        df["mag"] = df["mag"].map(_fmt_noise)
        df["grad"] = df["grad"].map(_fmt_noise)
        df["eeg"] = df["eeg"].map(_fmt_noise)
        df.rename(columns={"mag": "MAGNETOMETERS", "grad": "GRADIOMETERS", "eeg": "EEG CHANNELS"}, inplace=True)
        return df

    psd_df = build_psd_summary(noisy_power_mag, noisy_power_grad, noisy_power_eeg)

    # Default thresholds and weights for the GQI formula
    thresholds = {
        "ch": {"start": 5.0, "end": 30.0, "weight": 0.32},
        "corr": {"start": 5.0, "end": 25.0, "weight": 0.24},
        "mus": {"start": 1.0, "end": 10.0, "weight": 0.24},
        "psd": {"start": 1.0, "end": 5.0, "weight": 0.2},
    }
    if gqi_settings is not None:
        # Override defaults with user supplied thresholds when available
        for key, val in gqi_settings.items():
            if isinstance(val, dict):
                thresholds[key] = {**thresholds.get(key, {}), **val}

    def quality_q(M, start, end):
        """Linear quality value between ``start`` and ``end`` thresholds."""
        if M <= start:
            return 1.0
        if M >= end:
            return 0.0
        f = (M - start) / (end - start)
        return 1.0 - f

    def count_high_correlations_from_details(section, contamination_key):
        """Return a table with channels having |corr| > 0.8 for ECG/EOG."""
        results = []
        percentages = []
        sensor_map = {"mag": "MAGNETOMETERS", "grad": "GRADIOMETERS", "eeg": "EEG CHANNELS"}
        for sensor_type in ["mag", "grad", "eeg"]:
            entries = data.get(section)
            entries = _safe_dict(entries)
            entries = _safe_dict(entries.get(contamination_key))
            entries = _safe_dict(entries.get(sensor_type))
            entries = _safe_dict(entries.get("details"))
            total = len(entries)
            high_corr = sum(
                1
                for _, pair in entries.items()
                if isinstance(pair, (list, tuple)) and pair and abs(pair[0]) > 0.8
            )
            percent = 100 * high_corr / total if total > 0 else 0
            percentages.append(percent)
            results.append(
                {
                    "Sensor Type": sensor_map.get(sensor_type, sensor_type.upper()),
                    "# |High Correlations| > 0.8": f"{high_corr} ({percent:.1f}%)",
                    "Total Channels": total,
                }
            )
        return pd.DataFrame(results), percentages

    # Summaries of ECG and EOG channel correlations
    if ecg_present:
        ecg_df, ecg_percents = count_high_correlations_from_details(
            "ECG", "all_channels_ranked_by_ECG_contamination_level"
        )
    else:
        ecg_df, ecg_percents = pd.DataFrame(), []

    if eog_present:
        eog_df, eog_percents = count_high_correlations_from_details(
            "EOG", "all_channels_ranked_by_EOG_contamination_level"
        )
    else:
        eog_df, eog_percents = pd.DataFrame(), []

    def is_noisy(desc: str) -> bool:
        """Return ``True`` if the description indicates a noisy channel."""
        noisy_markers = ["too noisy", "does not have expected", "can not be detected"]
        return any(m in desc for m in noisy_markers)

    ecg_desc = str(_safe_dict(data.get("ECG")).get("description", "")).lower()
    eog_desc = str(_safe_dict(data.get("EOG")).get("description", "")).lower()
    ecg_noisy = is_noisy(ecg_desc)
    eog_noisy = is_noisy(eog_desc)

    # Average percentage of bad (noisy or flat) channels for STD and PTP
    if std_present:
        std_global = _safe_dict(data["STD"].get("STD_all_time_series"))
        vals = []
        for st in ["mag", "grad", "eeg"]:
            st_data = _safe_dict(std_global.get(st))
            if st_data:
                vals.append(st_data.get("percent_of_noisy_ch"))
                vals.append(st_data.get("percent_of_flat_ch"))
        vals = [v for v in vals if v is not None]
        std_pct = mean(vals) if vals else None
    else:
        std_pct = None

    if ptp_present:
        ptp_global = _safe_dict(data["PTP_MANUAL"].get("ptp_manual_all"))
        vals = []
        for st in ["mag", "grad", "eeg"]:
            st_data = _safe_dict(ptp_global.get(st))
            if st_data:
                vals.append(st_data.get("percent_of_noisy_ch"))
                vals.append(st_data.get("percent_of_flat_ch"))
        vals = [v for v in vals if v is not None]
        ptp_pct = mean(vals) if vals else None
    else:
        ptp_pct = None

    vals = [v for v in (std_pct, ptp_pct) if v is not None]
    bad_pct = mean(vals) if vals else None

    def mean_or_end(percs):
        """Return mean of list or ``None`` when empty."""
        vals = [p for p in percs if p is not None]
        return mean(vals) if vals else None

    ecg_pct = mean_or_end(ecg_percents)
    eog_pct = mean_or_end(eog_percents)

    # Where each reference came from (recorded, mne_reconstructed or a
    # plugin's name), and whether the settings leave it out of the GQI.
    exclude_synthetic = bool((gqi_settings or {}).get("exclude_synthetic_references", False))
    ecg_source = reference_source(json_file, "ECG", data) if ecg_present else "none"
    eog_source = reference_source(json_file, "EOG", data) if eog_present else "none"
    ecg_left_out = exclude_synthetic and is_synthetic(ecg_source)
    eog_left_out = exclude_synthetic and is_synthetic(eog_source)

    # Correlation weight is split equally between ECG and EOG
    weight_corr_each = thresholds["corr"]["weight"] / 2
    weight_ecg = weight_corr_each if include_corr and ecg_present and not ecg_left_out else 0.0
    weight_eog = weight_corr_each if include_corr and eog_present and not eog_left_out else 0.0

    # Quality score for ECG and EOG correlations
    q_corr_ecg = (
        0.5 if ecg_noisy else quality_q(ecg_pct, thresholds["corr"]["start"], thresholds["corr"]["end"])
        if weight_ecg
        else 1.0
    )
    q_corr_eog = (
        0.5 if eog_noisy else quality_q(eog_pct, thresholds["corr"]["start"], thresholds["corr"]["end"])
        if weight_eog
        else 1.0
    )

    muscle_events = _safe_dict(muscle.get("zscore_thresholds")).get("number_muscle_events")
    muscle_pct = None
    if muscle_events is not None and total_events is not None:
        muscle_pct = 100.0 * muscle_events / total_events if total_events else float(muscle_events)

    if bad_pct is not None:
        q_ch = quality_q(bad_pct, thresholds["ch"]["start"], thresholds["ch"]["end"])
    else:
        q_ch = 1.0

    if muscle_pct is not None:
        q_mus = quality_q(muscle_pct, thresholds["mus"]["start"], thresholds["mus"]["end"])
    else:
        q_mus = 1.0

    if M_psd is not None:
        q_psd = quality_q(M_psd, thresholds["psd"]["start"], thresholds["psd"]["end"])
    else:
        q_psd = 1.0

    # Sum of weights used for normalizing the GQI calculation
    weights_sum = (
        thresholds["ch"]["weight"] + weight_ecg + weight_eog + thresholds["mus"]["weight"] + thresholds["psd"]["weight"]
    )
    if weights_sum == 0:
        weights_sum = 1.0

    if compute_gqi:
        # Weighted combination of quality scores scaled to 0-100
        GQI = round(
            100.0
            * (
                thresholds["ch"]["weight"] * q_ch
                + weight_ecg * q_corr_ecg
                + weight_eog * q_corr_eog
                + thresholds["mus"]["weight"] * q_mus
                + thresholds["psd"]["weight"] * q_psd
            )
            / weights_sum,
            2,
        )
        # Penalties reflect the individual contribution of each metric
        penalties = {
            "ch": 100 * thresholds["ch"]["weight"] * (1 - q_ch) / weights_sum,
            "corr": 100 * (weight_ecg * (1 - q_corr_ecg) + weight_eog * (1 - q_corr_eog)) / weights_sum,
            "mus": 100 * thresholds["mus"]["weight"] * (1 - q_mus) / weights_sum,
            "psd": 100 * thresholds["psd"]["weight"] * (1 - q_psd) / weights_sum,
        }
    else:
        GQI = None
        penalties = {}

    # Collate all results into a JSON-friendly structure
    summary_data = {
        "file_name": file_name,
        "GQI": GQI,
        "STD_time_series": general_df.to_dict(orient="records"),
        "PTP_time_series": ptp_df.to_dict(orient="records"),
        "STD_epoch_summary": std_epoch_df.to_dict(orient="records"),
        "PTP_epoch_summary": ptp_epoch_df.to_dict(orient="records"),
        "ECG_correlation_summary": ecg_df.to_dict(orient="records"),
        "EOG_correlation_summary": eog_df.to_dict(orient="records"),
        "PSD_noise_summary": psd_df.to_dict(orient="records"),
        "Muscle_events": {"# Muscle Events": muscle_events, "total_number_of_events": total_events},
        "GQI_penalties": penalties,
        "references": {
            "ecg_signal_source": ecg_source,
            "eog_signal_source": eog_source,
            "ecg_left_out_of_gqi": ecg_left_out,
            "eog_left_out_of_gqi": eog_left_out,
        },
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

    return summary_data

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
    from meg_qc.calculation.meg_qc_pipeline import _read_settings, flatten_summary_metrics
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
