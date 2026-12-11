"""Outputs of a recording with none of the channel types ``[GENERAL] ch_types`` names, as the calculation writes them
since step C5 (/tmp/meegqc_work/c5/lane_b_outputs.md, item 1; checked against a real C5 run of ds007338 with
``ch_types = mag, grad`` and of ds_meg_example_1 with ``ch_types = eeg``): its channels in the tables without a value,
STD's, PtP's and PSD's SimpleMetrics blocks with a null content per type, MUSCLE and DRIFT a description, the ECG
and EOG rankings null per type, no epoch, aperiodic, muscle or drift table, and the notes saying so.

``analysis(dataset, none_of=...)`` writes tests/fixtures/subject_analysis.py's analysis with the recordings named in
``none_of`` (raw names) in that form, then the summaries and ``gqi_attempts`` GQI attempts; ``blinkless`` names
recordings whose EOG record holds the code ``eog_without_blinks`` (item 4), and their notes do not say it in words.
"""
from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np

NONE_OF_THE_TYPES = "none of the channel types [GENERAL] ch_types names"
#: The notes of each measure (ReportStrings): objects.not_measured of the calculation since C5.
NOT_MEASURED = {"STD": "STD", "PSD": "PSD", "PTP_MANUAL": "Peak-to-peak amplitude", "MUSCLE": "Muscle artifacts",
                "DRIFT": "Drift"}
#: The columns of a per-channel table that describe a channel, not measure it (kept with their values).
DESCRIBING = ("Name", "Type", "Lobe", "Lobe Color", "System", "Sensor_location_0", "Sensor_location_1",
              "Sensor_location_2")
#: The value columns of the per-channel tables of such a recording (the calculation's chs_dict_to_csv, every one
#: empty: the real run's header).
EMPTY = ("Time series", "STD all", "STD epoch", "PtP all", "PtP epoch", "PSD", "Freq", "mean_ecg", "smoothed_mean_ecg",
         "mean_eog", "smoothed_mean_eog", "ecg_corr_coeff", "ecg_pval", "ecg_amplitude_ratio", "ecg_similarity_score",
         "eog_corr_coeff", "eog_pval", "eog_amplitude_ratio", "eog_similarity_score", "Muscle", "Head")
#: The tables of a recording without a channel analyzed: none of these (and none of the epoch tables, nor the PSD's
#: noise and band tables of a type).
LEFT_OUT = ("PSDAperiodic", "Muscle", "Drift")
LEFT_OUT_STARTS = ("NoisyEpochsOn", "FlatEpochsOn", "PSDnoise", "PSDwaves")


def _subject_analysis():
    if "subject_analysis" not in sys.modules:
        spec = importlib.util.spec_from_file_location("subject_analysis", Path(__file__).with_name("subject_analysis.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["subject_analysis"] = module
        spec.loader.exec_module(module)
    return sys.modules["subject_analysis"]


def not_measured(measure: str) -> str:
    return f"{NOT_MEASURED[measure]} not measured: the recording has {NONE_OF_THE_TYPES}."


def not_ranked(kind: str) -> str:
    return f"No channel is ranked against the {kind}: the recording has {NONE_OF_THE_TYPES}."


def _nulled(block: dict) -> dict:
    """A SimpleMetrics block (STD, PTP_MANUAL, PSD) with every type's content null, its descriptions and units kept."""
    out = {}
    for key, value in block.items():
        if isinstance(value, dict):
            value = {k: (None if k in ("mag", "grad", "eeg") else v) for k, v in value.items()}
        out[key] = value
    return out


def none_of_the_types(files: dict) -> dict:
    """A recording's files (subject_analysis.contents) as the calculation writes them for a recording with none of
    the channel types [GENERAL] ch_types names."""
    out = {d: c for d, c in files.items()
           if d not in LEFT_OUT and not d.startswith(LEFT_OUT_STARTS)}
    for desc, df in list(out.items()):
        if hasattr(df, "columns") and "Name" in df.columns and "Type" in df.columns:
            out[desc] = df[[c for c in DESCRIBING if c in df.columns]].assign(**{c: np.nan for c in EMPTY})
    simple = copy.deepcopy(out["SimpleMetrics"])
    for measure in ("STD", "PTP_MANUAL", "PSD"):
        simple[measure] = _nulled(simple[measure])
    for measure in ("MUSCLE", "DRIFT"):
        simple[measure] = {"description": not_measured(measure)}
    for kind in ("ECG", "EOG"):
        ranking = simple[kind][f"all_channels_ranked_by_{kind}_contamination_level"]
        simple[kind][f"all_channels_ranked_by_{kind}_contamination_level"] = {
            k: (None if k in ("mag", "grad", "eeg") else v) for k, v in ranking.items()}
    out["SimpleMetrics"] = simple
    strings = dict(out["ReportStrings"])
    for measure in NOT_MEASURED:
        strings[measure] = not_measured(measure)
    for kind in ("ECG", "EOG"):
        strings[kind] = f"{strings.get(kind, '')}<br><br>{not_ranked(kind)}"
    strings["INITIAL_INFO"] = (f"The recording has {NONE_OF_THE_TYPES} (magnetometers, gradiometers): none of its "
                               f"channels is analyzed.{strings.get('INITIAL_INFO', '')}")
    out["ReportStrings"] = strings
    return out


def blinkless(files: dict) -> dict:
    """A recording's files whose EOG record holds ``eog_without_blinks`` (no recorded EOG channel carries blinks;
    the recorded channel shown for inspection), its notes not saying so."""
    out = dict(files)
    simple = copy.deepcopy(out["SimpleMetrics"])
    simple["EOG"] = {**simple["EOG"], "reference_problems": ["eog_without_blinks"], "n_events": 0,
                     "events_rate_per_min": 0.0, "mean_waveform_ok": False}
    out["SimpleMetrics"] = simple
    return out


def analysis(dataset: Path, *, none_of=(), blinkless_ones=(), gqi_attempts: int = 0):
    """subject_analysis's analysis of ``dataset``, the recordings named in ``none_of`` with none of the channel types
    [GENERAL] ch_types names, those in ``blinkless_ones`` without blinks on their EOG channels."""
    import json

    from meg_qc.outputs import analysis_for

    SA = _subject_analysis()
    (dataset / "sub-01").mkdir(parents=True, exist_ok=True)
    (dataset / "dataset_description.json").write_text(json.dumps({"Name": "ds", "BIDSVersion": "1.8.0"}))
    analysis_ = analysis_for(str(dataset), create=True)
    for seed, raw in enumerate(SA.MEG + SA.EEG):
        files = SA.contents(raw, seed)
        files = none_of_the_types(files) if raw in none_of else files
        files = blinkless(files) if raw in blinkless_ones else files
        SA._write_one(analysis_, raw, files)
    from meg_qc.calculation.meg_qc_pipeline import _write_settings_snapshot
    from meg_qc.calculation.settings_reading import settings_snapshot

    _write_settings_snapshot(analysis_, settings_snapshot(SA.SETTINGS, analysis_.layout), list(SA.MEG + SA.EEG))
    from meg_qc import summaries as S

    S.summarize(analysis_)
    from meg_qc.calculation.metrics import summary_report_GQI as gqi

    for _ in range(gqi_attempts):
        gqi.generate_gqi_summary(analysis_, str(SA.SETTINGS))
    return analysis_
