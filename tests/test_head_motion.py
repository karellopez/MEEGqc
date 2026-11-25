"""Head motion (meg_qc/calculation/metrics/Head_meg_qc.py).

Synthetic movements check the measures against values known in advance. MNE's
testing recordings (``~/mne_data/MNE-testing-data``) check the cHPI path: a
raw recording with cHPI, the same after MaxFilter's movement compensation
(which must stop at the quick test fit, with the reason) and MaxFilter's own
positions for comparison; those tests are skipped when the data is absent.
"""
from __future__ import annotations

import time
from pathlib import Path

import mne
import numpy as np
import pytest
from mne.transforms import rot_to_quat
from scipy.spatial.transform import Rotation

from meg_qc.calculation.metrics import Head_meg_qc as head

SETTINGS = dict(head.DEFAULTS)


def _positions(translations_mm, rotations_deg, step=1.0):
    """MNE-style head positions (rows t, q1..q3, x, y, z, gof, err, v) for a
    head whose origin sits at ``translations_mm`` (device coordinates) and is
    turned by ``rotations_deg`` (rotation vectors), one row per ``step``."""
    rows = []
    for i, (tr, rv) in enumerate(zip(translations_mm, rotations_deg)):
        head_in_dev = Rotation.from_rotvec(np.radians(rv))
        dev_to_head = head_in_dev.inv().as_matrix()
        origin = np.asarray(tr, dtype=float) / 1000.0
        trans = -dev_to_head @ origin        # p_head = R p_dev + t, origin -> 0
        rows.append(np.concatenate([[i * step], rot_to_quat(dev_to_head), trans, [0.99], [0.001], [0.0]]))
    return np.array(rows)


# ── the measures ──────────────────────────────────────────────────────────

def test_a_still_head_does_not_move():
    hp = _positions([[0, 0, 40]] * 10, [[0, 0, 0]] * 10)
    table = head.motion_table(hp, fd_radius_mm=50)
    assert np.allclose(table[["displacement", "rotation", "fd"]].to_numpy(), 0, atol=1e-6)
    assert np.allclose(table[["origin_x", "origin_y", "origin_z"]].iloc[0], [0, 0, 40], atol=1e-6)


def test_a_translation_is_measured_in_millimetres():
    tr = [[0, 0, 40]] * 5 + [[3, 4, 40]] * 5          # 5 mm to the right and front
    table = head.motion_table(_positions(tr, [[0, 0, 0]] * 10), fd_radius_mm=50)
    assert table["displacement"].iloc[-1] == pytest.approx(5.0, abs=1e-6)
    # FD sums the absolute changes of the three translations: 3 + 4.
    assert table["fd"].max() == pytest.approx(7.0, abs=1e-6)
    assert int((table["fd"] > 1).sum()) == 1


def test_a_rotation_is_measured_in_degrees_and_in_fd_on_a_50_mm_sphere():
    rv = [[0, 0, 0]] * 5 + [[0, 0, 2.0]] * 5           # 2 degrees about z
    table = head.motion_table(_positions([[0, 0, 40]] * 10, rv), fd_radius_mm=50)
    assert table["rotation"].iloc[-1] == pytest.approx(2.0, abs=1e-6)
    assert table["rot_z"].iloc[-1] == pytest.approx(2.0, abs=1e-6)
    assert table["fd"].max() == pytest.approx(50 * np.radians(2.0), abs=1e-6)


def test_positions_are_held_between_estimates_on_the_one_second_grid():
    hp = _positions([[0, 0, 40], [0, 0, 41], [0, 0, 42]], [[0, 0, 0]] * 3, step=2.5)
    table = head.motion_table(hp, fd_radius_mm=50)
    assert table["t"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert table["z"].tolist() == pytest.approx([0, 0, 0, 1, 1, 2])


def test_the_metrics_summarize_the_table():
    tr = [[0, 0, 40]] * 30 + [[0, 0, 47]] * 30
    hp = _positions(tr, [[0, 0, 0]] * 60)
    table = head.motion_table(hp, fd_radius_mm=50)
    m = head.motion_metrics(table, hp, settings=SETTINGS, source="test", duration_s=60)
    assert m["max_displacement_mm"] == pytest.approx(7.0, abs=1e-3)
    assert m["percent_time_above_displacement"] == pytest.approx(50.0)
    assert m["fd_num"] == 1 and m["fd_threshold_mm"] == 1.0
    assert m["mean_head_position_mm"][2] == pytest.approx(43.5, abs=1e-2)
    assert m["coverage_percent"] == pytest.approx(98.3, abs=0.1)


# ── which coils ───────────────────────────────────────────────────────────

def _coil_fits(n_times=60, misplaced=(4,), offset_mm=4.5, seed=0):
    """Coil fits of a still head whose coil(s) ``misplaced`` were digitized
    ``offset_mm`` away from where they are."""
    rng = np.random.default_rng(seed)
    head_rrs = np.array([[0.07, 0, 0], [-0.07, 0, 0], [0, 0.09, 0], [0.03, 0.06, 0.06],
                         [-0.03, 0.06, 0.06]])
    true_dev = head_rrs + np.array([0, 0, -0.045])
    digitized = head_rrs.copy()
    for k in misplaced:
        digitized[k] += np.array([offset_mm, 0, 0]) / 1000.0
    rrs = np.repeat(true_dev[None], n_times, axis=0) + rng.normal(scale=2e-4, size=(n_times, 5, 3))
    locs = {"times": np.arange(n_times, dtype=float), "rrs": rrs,
            "gofs": np.full((n_times, 5), 0.999), "moments": np.zeros((n_times, 5, 3))}
    return locs, digitized


def test_a_misplaced_coil_is_left_out_for_the_whole_recording():
    locs, digitized = _coil_fits(offset_mm=9.0)
    assert head.choose_coils(locs, digitized, gof_limit=0.98, dist_limit=0.005) == (0, 1, 2, 3)


def test_a_coil_a_few_millimetres_off_stays_when_all_fit_within_the_limit():
    """Spread over five coils, 4.5 mm leaves every coil within 5 mm: all are used."""
    locs, digitized = _coil_fits(offset_mm=4.5)
    assert head.choose_coils(locs, digitized, gof_limit=0.98, dist_limit=0.005) == (0, 1, 2, 3, 4)


def test_all_coils_are_used_when_they_all_fit():
    locs, digitized = _coil_fits(misplaced=())
    assert head.choose_coils(locs, digitized, gof_limit=0.98, dist_limit=0.005) == (0, 1, 2, 3, 4)


def test_badly_fitted_coils_are_not_chosen():
    locs, digitized = _coil_fits(misplaced=())
    locs["gofs"][:, 1] = 0.5
    assert 1 not in head.choose_coils(locs, digitized, gof_limit=0.98, dist_limit=0.005)


# ── what the recording went through ──────────────────────────────────────

def test_maxfilter_history_is_read_from_the_header():
    info = mne.create_info(["MEG0111"], 1000.0, "mag")
    assert head.maxfilter_history(info) == ""
    with info._unlock():
        info["proc_history"] = [{"creator": "maxfilter 2.2.10",
                                 "max_info": {"sss_info": {"job": 5}, "max_st": {"job": 10}}}]
    assert head.maxfilter_history(info) == "maxfilter 2.2.10 (movement compensation, tSSS)"


def test_a_recording_without_head_localisation_says_so(tmp_path):
    info = mne.create_info([f"MEG{i:04d}" for i in range(4)], 500.0, "mag")
    raw = mne.io.RawArray(np.zeros((4, 5000)), info, verbose=False)
    path = tmp_path / "sub-01_task-rest_meg.fif"
    raw.save(path, verbose=False)
    derivs, metric, text, df, hp = head.HEAD_movement_meg_qc(str(path))
    assert derivs == [] and hp is None and metric["skipped"] is True
    assert "no continuous head localization" in text


# ── MNE's testing recordings ─────────────────────────────────────────────

SSS = Path.home() / "mne_data" / "MNE-testing-data" / "SSS"
needs_testing_data = pytest.mark.skipif(not (SSS / "test_move_anon_raw.fif").exists(),
                                        reason="MNE testing data (SSS/test_move_anon_*) not here")


@needs_testing_data
def test_a_maxfiltered_recording_stops_at_the_test_fit_with_the_reason():
    """MaxFilter's movement compensation removes the coil signals: MNE would
    fit every window for nothing. The quick test fit stops it in seconds."""
    t0 = time.time()
    derivs, metric, text, _, hp = head.HEAD_movement_meg_qc(
        str(SSS / "test_move_anon_movecomp_raw_sss.fif"))
    assert time.time() - t0 < 30
    assert derivs == [] and hp is None
    assert "could not be fitted" in text and "maxfilter" in text and "movement compensation" in text


@needs_testing_data
def test_a_raw_recording_gives_positions_close_to_maxfilters_own():
    derivs, metric, text, _, hp = head.HEAD_movement_meg_qc(str(SSS / "test_move_anon_raw.fif"))
    assert hp is not None and len(hp) > 10
    assert {d.name for d in derivs} == {"Head", "HeadMotion"}
    ref = mne.chpi.read_head_pos(str(SSS / "test_move_anon_raw.pos"))
    first = mne.io.read_raw_fif(str(SSS / "test_move_anon_raw.fif"), allow_maxshield=True,
                                verbose=False).first_time
    t = hp[:, 0] + first                          # back on MaxFilter's clock
    ok = (ref[:, 0] >= t[0]) & (ref[:, 0] <= t[-1])
    diff = np.sqrt(sum((np.interp(ref[ok, 0], t, hp[:, c]) - ref[ok, c]) ** 2 for c in (4, 5, 6)))
    assert np.median(diff) * 1000 < 1.0, np.median(diff) * 1000
    assert metric["max_displacement_mm"] > 3      # the subject moved on purpose
    raw = mne.io.read_raw_fif(str(SSS / "test_move_anon_raw.fif"), allow_maxshield=True, verbose=False)
    assert raw.first_time > 0                     # times count from the recording's start
    assert 0 <= hp[0, 0] < 2 and hp[-1, 0] <= raw.times[-1]
    table = derivs[1].content
    assert table["fd_threshold_mm"].iloc[0] == SETTINGS["fd_threshold_mm"]
    assert table["source"].iloc[0] == "cHPI coils fitted by MNE"
