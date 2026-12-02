"""M3.2a: the descriptions of the simple metrics (desc-SimpleMetrics, shown in
the subject report's QC summary) say what MEEGqc computes.

PtP's described a standard deviation threshold ("if the std of some channel is
lower than -threshold") and neither the peak-to-peak method nor its noisy and
flat rule (PROGRESS "PtP", finding 2); STD's called its epochs
"stimulus-based" (fixed-length windows when no events are used) and pointed to
csv files; PSD's called each channel's own noise frequencies "present only on
individual channels"; the ECG and EOG ranking said it goes "from the highest
to lowest correlation coefficient" (it is by the absolute value); the muscle
note compared the band's power "to the rest of the signal" (its envelope is a
z-score over the recording). Only the texts changed: every key as before.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from meg_qc.calculation.metrics import ECG_EOG_meg_qc as art
from meg_qc.calculation.metrics import PSD_meg_qc as psd
from meg_qc.calculation.metrics import Peaks_manual_meg_qc as ptp
from meg_qc.calculation.metrics import STD_meg_qc as std

PARAMS = {"std_lvl": 1, "allow_percent_noisy_flat_epochs": 70, "noisy_channel_multiplier": 1.2,
          "flat_multiplier": 0.5}


def _epoch_flags(kind: str):
    values = pd.DataFrame(np.random.default_rng(0).uniform(1, 2, (4, 3)), index=list("ABCD"))
    return {"mag": std.get_noisy_flat_std_ptp_epochs(values, "mag", kind, 1.2, 0.5, 70)}


def _descriptions(metric: dict) -> dict:
    return {name: block["description"] for name, block in metric.items() if isinstance(block, dict)}


def test_the_ptp_descriptions_give_the_method_and_the_noisy_and_flat_rules():
    metric = ptp.make_simple_metric_ptp_manual(PARAMS, {"mag": {}}, {"mag": {}}, {"mag": list("ABCD")},
                                               _epoch_flags("ptp"), True, ["mag"], onset_times=[0, 1, 2])
    texts = _descriptions(metric)
    assert set(texts) == {"ptp_manual_all", "ptp_manual_epoch"}, "the keys as before"
    whole, epochs = texts["ptp_manual_all"], texts["ptp_manual_epoch"]
    for words in ("ptp_thresh_lvl", "max_pair_dist_sec / 2", "mean difference of the pairs",
                  "highest positive minus the lowest negative peak", "std_lvl times their standard deviation",
                  "noisy", "flat", "PtPsManual table"):
        assert words in whole, words
    for words in ("noisy_channel_multiplier times its mean amplitude", "flat_multiplier times that mean",
                  "more than allow_percent_noisy_flat_epochs percent", "fixed-length windows"):
        assert words in epochs, words
    assert "std of some channel" not in whole and "csv" not in whole + epochs


def test_the_std_descriptions_say_what_is_computed():
    metric = std.make_simple_metric_std(PARAMS, {"mag": {}}, {"mag": {}}, {"mag": list("ABCD")},
                                        _epoch_flags("std"), True, ["mag"], onset_times=[0, 1, 2])
    texts = _descriptions(metric)
    assert set(texts) == {"STD_all_time_series", "STD_epoch"}
    assert "std_lvl times their standard deviation" in texts["STD_all_time_series"]
    assert "fixed-length windows" in texts["STD_epoch"] and "stimulus-based" not in texts["STD_epoch"]
    assert "csv" not in " ".join(texts.values())


def test_the_psd_descriptions_say_what_is_computed():
    metric = psd.make_simple_metric_psd({"mag": {}}, {"mag": [1.0]}, {"mag": [0.1]}, {"mag": [50.0]},
                                        {"mag": {"A": [1.0]}}, {"mag": {"A": [0.1]}}, {"mag": {"A": [50.0]}},
                                        ["mag"], {"mag": np.arange(1.0, 10.0)}, {"mag": ["A"]})
    texts = _descriptions(metric)
    assert set(texts) == {"PSD_global", "PSD_local"}
    assert "prominence_lvl_pos_avg" in texts["PSD_global"] and "within 1 Hz" in texts["PSD_global"]
    assert "each channel's own amplitude spectrum" in texts["PSD_local"]
    assert "prominence_lvl_pos_channels" in texts["PSD_local"]
    assert "present only on individual channels" not in texts["PSD_local"] and "csv" not in texts["PSD_local"]


def test_the_ecg_and_eog_ranking_is_described_as_computed():
    channels = [SimpleNamespace(name="A", corr_coef=-0.9, p_value=0.01), SimpleNamespace(name="B", corr_coef=0.5,
                                                                                          p_value=0.02)]
    for kind in ("ECG", "EOG"):
        metric = art.make_simple_metric_ECG_EOG({"mag": channels}, ["mag"], kind, {"mag": ""}, "correlation_recorded")
        text = _descriptions(metric)[f"all_channels_ranked_by_{kind}_contamination_level"]
        assert "Pearson correlation" in text and "largest absolute correlation" in text, text
        assert f"[{kind}] gaussian_sigma" in text and "(recorded)" in text
        ranked = metric[f"all_channels_ranked_by_{kind}_contamination_level"]["mag"]["details"]
        assert list(ranked) == ["A", "B"], "by the absolute value, as the text says"


def test_the_muscle_note_says_the_band_is_a_z_score_over_the_recording():
    source = Path(art.__file__).with_name("muscle_meg_qc.py").read_text(encoding="utf-8")
    note = next(line for line in source.splitlines() if line.strip().startswith("muscle_note = "))
    assert "z-score over the recording" in note and "compared to the rest of the signal" not in note
