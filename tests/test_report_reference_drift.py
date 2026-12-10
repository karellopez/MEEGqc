"""The reports' words and facts of 3.3c2o: why a recording has no drift (every case), the filters by kind of measure
(outputs from before the filters were split too), the EEG reference recorded and applied with every detail the
calculation stores (the robust average's left-out channels, the bipolar pairs, the head model, a Laplacian's unit),
the display unit after a Laplacian, a bipolar reference's pairs placed at the midpoints of their electrodes with their
names shown, the electrodes without a position said under a map, the values a subject STD or PtP map offers, and the
drift figures and rows of a recording missing a part (no finite size, no stored threshold, no slow part)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from meg_qc.report import pages_about as A
from meg_qc.report import places as PL
from meg_qc.report.figures import drift as DF
from meg_qc.report.figures import maps as P
from meg_qc.report.measures import Drift, drift_reason
from meg_qc.report.pages_measures import flags_said, map_values
from meg_qc.report.reading import eeg_reference
from meg_qc.systems import eeg_unit

FILTERING = {"Filtering": {"apply_filtering": "True", "l_freq": "0.1", "h_freq": "140", "method": "iir",
                           "downsample_to_hz": "1000"}}


@pytest.mark.parametrize("simple, note, says", [
    ({}, "", "did not measure drift"),
    ({"DRIFT": {"description": "Drift not measured: the recording is 10.0 s long."}}, "", "10.0 s long"),
    ({"DRIFT": []}, "", "[GENERAL] Drift is False"),
    ({"DRIFT": []}, "⚠ Drift metric failed: ValueError: x", "Drift metric failed"),
])
def test_why_a_recording_has_no_drift_is_said_for_every_case(simple, note, says):
    """1.2.0's outputs (no DRIFT block), a recording too short (the block's description), Drift off (an empty block,
    no note), a failure (the calculation's ReportStrings note)."""
    assert says in drift_reason(simple, note)


def test_the_filters_are_said_by_kind_of_measure_and_as_older_outputs_were_filtered():
    split = dict(A.filter_rows(FILTERING, True))
    assert split["Amplitude band (STD, PtP and their epochs)"] == (
        "high-passed at 0.1 Hz, low-passed at 140 Hz (iir), resampled to 1000 Hz at most")
    assert split["Spectral high-pass (PSD, aperiodic slope, muscle)"].startswith("high-passed at 0.1 Hz, no low-pass")
    assert split["ECG, EOG and head motion"] == "read as recorded, unfiltered"
    (older,) = A.filter_rows(FILTERING, False)
    assert older == ("Filtering for the quality metrics", "0.1 to 140 Hz (iir), resampled to 1000 Hz at most, for "
                                                          "every metric but ECG, EOG and head motion ([Filtering] in "
                                                          "the settings)")
    off = {"Filtering": dict(FILTERING["Filtering"], apply_filtering="False")}
    assert A.filter_rows(off, True)[0][1].startswith("none ([Filtering] apply_filtering is False)")
    assert A.filter_rows({}, True) == []
    no_high = {"Filtering": dict(FILTERING["Filtering"], l_freq="0", downsample_to_hz="")}
    assert dict(A.filter_rows(no_high, True))["Amplitude band (STD, PtP and their epochs)"].startswith(
        "no high-pass (the drift kept), low-passed at 140 Hz")
    assert A.filter_rows(no_high, False)[0][1].startswith("up to 140 Hz (no high-pass) (iir), not resampled")
    # the edge a recording was filtered at: the calculation lowers one above its Nyquist frequency less 1 Hz
    slow = dict(A.filter_rows(FILTERING, True, 256.0))["Amplitude band (STD, PtP and their epochs)"]
    assert slow.startswith("high-passed at 0.1 Hz, low-passed at 127 Hz ([Filtering] h_freq 140 Hz is above this "
                           "recording's Nyquist frequency)")
    assert dict(A.filter_rows(FILTERING, True, 1000.0))["Amplitude band (STD, PtP and their epochs)"].startswith(
        "high-passed at 0.1 Hz, low-passed at 140 Hz (iir)")
    assert A.filter_rows({"Filtering": dict(FILTERING["Filtering"], h_freq="", l_freq="0.5")}, False)[0][1].startswith(
        "from 0.5 Hz (no low-pass)")
    assert A.filter_rows({"Filtering": dict(FILTERING["Filtering"], h_freq="", l_freq="0")}, False)[0][1].startswith(
        "no filter")


def test_the_drift_row_says_how_it_was_measured_or_why_not():
    measured = SimpleNamespace(drift_absent=lambda: "", simple={"DRIFT": {"settings": {"freq_max": 0.1,
                                                                                         "drift_lvl": 1.5}}})
    assert A.drift_words({}, measured) == ("the slow part below 0.1 Hz ([Drift] freq_max), a channel drifting above "
                                           "its type's mean plus 1.5 standard deviations ([Drift] drift_lvl)")
    absent = SimpleNamespace(drift_absent=lambda: "Drift not measured: x.", simple={})
    assert A.drift_words({}, absent) == "Drift not measured: x."


def test_the_eeg_reference_is_said_recorded_and_applied_with_its_details():
    ref = {"setting": "bipolar", "applied": "bipolar", "recorded": "n/a", "recorded_from": "x_eeg.json",
           "description": "EEG reference: 2 bipolar pairs (nearest), applied to the data before every measure.",
           "excluded": {}, "pairs": ["Fp1-F3", "Fp2-F4"], "left_out": ["Cz"], "unplaced": [], "unit": "V",
           "details": {"pairs_from": "nearest", "pairs_lacking": ["T7"]}}
    rows = dict(A.reference_rows(ref, {"EEG": {"positions": {"description": "EEG positions from the recording."}}}))
    assert rows["Recorded reference"] == "not stated by the dataset (x_eeg.json has no EEGReference)"
    assert rows["Reference applied"] == ref["description"]
    assert rows["Bipolar pairs (2)"] == "Fp1-F3, Fp2-F4"
    assert rows["Electrodes left out of every quality metric"] == "Cz"
    assert rows["Pairs"] == "nearest ([EEG] bipolar_pairs)" and rows["Pairs lacking"] == "T7"
    assert rows["Electrode positions"] == "EEG positions from the recording."
    lap = dict(ref, applied="laplacian", pairs=[], left_out=[], unit="V/m²", recorded="CMS",
               details={"sphere": "fitted to the electrodes", "sphere_center_m": [0.0, 0.0037, 0.0343],
                        "sphere_radius_m": 0.09519})
    rows = dict(A.reference_rows(lap, {}))
    assert rows["Recorded reference"] == "CMS (x_eeg.json, EEGReference)"
    assert rows["Head model"] == "a sphere fitted to the electrodes, radius 95.2 mm, center (0, 3.7, 34.3) mm"
    assert rows["Unit of the EEG values"] == "µV/m² (the reference's V/m², scaled as volts are)"
    assert A.reference_rows({}, {}) == [], "MEG: no reference"


def test_a_laplacian_s_values_are_shown_in_its_own_unit():
    lap = {"EEG": {"reference": {"unit": "V/m²"}}}
    assert eeg_unit(lap) == "µV/m²" and eeg_unit({"EEG": {"reference": {"unit": "V"}}}) == "" and eeg_unit({}) == ""
    assert eeg_reference({"EEG": "broken"}) == {} and eeg_reference([]) == {}


def _rec(applied: str, names, xyz):
    ch = pd.DataFrame({"name": names, "type": ["eeg"] * len(names), "x": [p[0] for p in xyz],
                       "y": [p[1] for p in xyz], "z": [p[2] for p in xyz]})
    return SimpleNamespace(eeg_reference={"applied": applied}, channels=ch)


def test_a_bipolar_reference_s_pairs_are_placed_at_their_midpoints_and_named_on_every_map():
    """R10: the Digitization table holds the electrodes, the channel table the pairs at their midpoints (where the
    calculation put them): the pairs are the maps' sensors, their names shown when the map opens."""
    rec = _rec("bipolar", ["Fp1-F3", "Fp2-F4", "Cz", "Pz-Oz"], [(0.01, 0.08, 0.05), (-0.01, 0.08, 0.05),
                                                                (0, 0, 0.1), (np.nan, 0, 0)])
    pairs = PL._pairs_of(rec)
    assert [p["name"] for p in pairs] == ["Fp1-F3", "Fp2-F4"], "a pair without a position is not placed; Cz no pair"
    assert np.allclose(pairs[0]["pos"], (0.01, 0.08, 0.05)) and pairs[0]["kind"] == "eeg"
    assert PL._pairs_of(_rec("average", ["Fp1-F3"], [(0, 0, 0)])) == []
    assert P._names_control(True)["active"] == 1 and P._names_control(False)["active"] == 0


def test_the_electrodes_without_a_position_are_said_under_a_map():
    def rec(unplaced, total=58):
        return SimpleNamespace(simple={"EEG": {"positions": {"electrodes": total, "unplaced": unplaced}}})
    assert PL.unplaced_words(rec([])) == ""
    assert PL.unplaced_words(rec(["O1"], 8)) == "1 of 8 electrodes has no position, so it is not on the map: O1."
    many = [f"E{k}" for k in range(14)]
    assert PL.unplaced_words(rec(many)) == ("14 of 58 electrodes have no position, so they are not on the map: "
                                            + ", ".join(many[:12]) + " and 2 more.")
    assert PL.unplaced_words(SimpleNamespace(simple={})) == ""


def test_a_subject_amplitude_map_offers_the_flags_value_first():
    """R1: the whole recording first, the epochs' median (and PtP's 95th percentile) a click away; the sentence under
    each says which value the flags use."""
    assert [v[0] for v in map_values("std", "STD")] == ["", "med"]
    assert [v[1] for v in map_values("ptp", "PtP")] == ["PtP of the whole recording", "Median PtP of the epochs",
                                                        "95th percentile PtP of the epochs"]
    assert flags_said("std", "STD", "") == ("The noisy and flat channels are flagged on this value, each channel's STD "
                                            "of the whole recording ([STD] std_lvl).")
    assert flags_said("ptp", "PtP", "med").endswith("([PTP_manual] std_lvl), not on this value.")


def _drift(size, threshold=np.nan, drifting=(), traces=None, names=None):
    names = names or [f"E{k}" for k in range(len(size))]
    n = len(names)
    return Drift("eeg", "µV", names, np.asarray(size, float), np.full(n, 2.0), np.full(n, 0.5), np.arange(3.0),
                 np.zeros((0, 0)) if traces is None else np.asarray(traces, float), list(drifting), threshold, 1.0,
                 float("nan"), {"freq_max": 0.1, "block_seconds": 1.0, "high_pass": 0.0, "trace_step_seconds": 2.0})


def test_the_drift_figures_and_rows_of_a_recording_missing_a_part():
    """No finite drift size: no distribution; no stored threshold: no line and no threshold row, the channels still
    ringed; no slow part: no traces; a drifting channel the table lacks is not drawn again; no channel: a share of 0."""
    assert DF.distribution(_drift([np.nan, np.nan]), {}, "EEG") is None
    s = DF.distribution(_drift([1.0, 3.0], drifting=["E1"]), {}, "EEG")
    assert not s["layout"].get("shapes") and {s["data"][i]["name"] for i in s["qc"]["traces"]} == {"drifting (1)"}
    assert DF.traces(_drift([1.0, 3.0]), {}, "EEG") is None
    assert DF.traces(_drift([1.0], traces=[[np.nan, np.nan, np.nan]]), {}, "EEG") is None
    t = DF.traces(_drift([1.0, 3.0], drifting=["E1", "Cz"], traces=[[1, 2, 3], [3, 5, 4]]), {}, "EEG")
    again = [t["data"][i]["hovertemplate"].split(":")[0] for i in t["qc"]["traces"]]
    assert again == ["E1"], "Cz has no row: not drawn again"
    rows = dict(DF.numbers_rows(_drift([np.nan])))
    assert "Drift size: median of the channels" not in rows and "Drifting above" not in " ".join(rows)
    assert dict(DF.numbers_rows(_drift([], names=[])))["Drifting channels"] == "0 (0.0 %)"
    assert dict(DF.settings_rows(_drift([1.0])))["High-pass the other quality metrics read"].startswith("none")


def test_a_drift_table_that_cannot_be_read_is_said_absent(monkeypatch):
    """A broken Drift table leaves the dataset report without that recording's drift sizes, never failing it."""
    from meg_qc.report import dataset_reading as R

    def broken(*args, **kwargs):
        raise ValueError("not a table")

    monkeypatch.setattr(R, "read", broken)
    assert R.Recording("k", "01", "rest", {}, {}, {}, drift_found=object()).drift_sizes is None


def test_the_sensor_centers_skip_a_layer_without_tiles():
    """A layer of coil tiles with no vertices adds no center; a tile's center is the mean of its vertices."""
    from meg_qc.report import geometry as G
    from meg_qc.report.figures.scene3d import sensor_centers

    empty = G.Tiles([], [], [], [], [])
    tile = G.Tiles([np.array([0.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0]), np.array([0.0, 3.0, 0.0])], [0], [1], [2],
                   [0, 0, 0])
    centers = sensor_centers([empty, tile], [{"name": "MEG0111"}])
    assert list(centers) == ["MEG0111"]
    np.testing.assert_allclose(centers["MEG0111"], [1.0, 1.0, 0.0])
