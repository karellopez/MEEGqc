"""A synthetic analysis folder holding a file of every kind the subject report
(meg_qc.report, M3.3) draws, in the form the calculation writes it, small
enough for the fast tests.

``analysis(dataset)`` writes, through :func:`meg_qc.outputs.write` (so the
files are where the layout puts them), for subject 01:

* three MEG recordings of a MEGIN TRIUX system: task rest runs 1 and 2 and
  task smt (8 magnetometers and 16 gradiometers, two at each magnetometer's
  place), each with its channel table, STD and PtP per channel and epoch,
  the noisy and flat epoch tables, the spectra with mains at 50 Hz, the PSD
  noise and band tables, the aperiodic fits, the ECG and EOG per channel
  (mean waves, smoothed, correlations) and references, MEGnet's reference
  and components, the muscle z score, head motion and head positions, the
  stimulus channels and the event summary, the calculation's notes, its
  SimpleMetrics, the recording's information and its digitization (sensors,
  landmarks, head coils, head-shape points and the device), and its drift (the
  Drift table and the DRIFT block; ``NO_DRIFT`` says why a recording has none), and how the calculation
  prepared it (the SimpleMetrics PROJECTORS, CHPI and AMPLITUDE_CHECK blocks: ``PREPARED``; the aperiodic fit's
  spectra, Power_Hz_<f>, with the bins ``LEFT_OUT`` names left out);
* one EEG recording (task oddball, 8 electrodes of the 10-20 system) with its
  reference (a robust average, one channel left out of it, one electrode
  without a position: ``EEG_REFERENCE``), a channel typed by its name and an
  implausible typical amplitude (``IMPLAUSIBLE``: volts where microvolts
  were meant, as ds_007262's); and task rest run 2 a type the calculation
  ranked none of against the EOG (``UNRANKED``) and a magnetometer it did not rank against the ECG
  (``NOT_RANKED``);

then the summaries (:func:`meg_qc.summaries.summarize`), two GQI attempts
and the settings the calculation used. ``LACKING`` names what the task smt
recording lacks (no gradiometer ECG table: a type a recording lacks).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from meg_qc.outputs import Analysis, kind_for_desc, recording_from_raw, write

SFREQ = 250.0
N_EPOCHS = 6
SECONDS = 24
REPO = Path(__file__).resolve().parents[2]
SETTINGS = REPO / "meg_qc" / "settings" / "settings.ini"
#: The MEG recordings and the EEG one (raw names).
MEG = ("sub-01_task-rest_run-1_meg.fif", "sub-01_task-rest_run-2_meg.fif", "sub-01_task-smt_meg.fif")
EEG = ("sub-01_task-oddball_eeg.set",)
#: Its EEG electrodes (names of the 10-20 system, so a montage places them).
EEG_NAMES = ("Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2")
AREAS = ("Left Frontal", "Right Frontal", "Left Occipital", "Right Occipital")
AREA_COLORS = dict(zip(AREAS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")))
#: What a recording lacks, by raw name: its gradiometers' ECG tables.
LACKING = {"sub-01_task-smt_meg.fif": ("ECGs",)}
#: The noisy channel the SimpleMetrics name, by type.
NOISY = {"mag": "MEG0111", "grad": "MEG0212", "eeg": "Fp1"}
#: The recording without drift and its DRIFT block (the calculation's note: too short).
NO_DRIFT = ("sub-01_task-smt_meg.fif", {"description": "Drift not measured: the recording is 24.0 s long, shorter "
                                                       "than three periods of [Drift] freq_max = 0.1 Hz (30 s)."})
#: The drift's settings as the calculation stores them.
DRIFT_SETTINGS = {"freq_max": 0.1, "drift_lvl": 1.0, "high_pass": 0.1, "block_seconds": 1.0,
                  "trace_step_seconds": 2.0, "trace_points": 12}
#: The EEG recording's reference block (SimpleMetrics EEG).
EEG_REFERENCE = {"setting": "robust_average", "method": "robust_average", "applied": "robust_average",
                 "not_possible": "", "recorded": "FCz", "recorded_from": "sub-01_task-oddball_eeg.json",
                 "manufacturer": "n/a", "channels": list(EEG_NAMES), "excluded": {"O2": ["correlates with no other "
                                                                                         "channel"]},
                 "pairs": [], "left_out": [], "unplaced": ["O1"], "unit": "V", "details": {"iterations": 2},
                 "description": "EEG reference: the robust average (PREP) of 7 of the 8 EEG channels, applied to the "
                                "data before every measure (recorded against FCz); left out of it: O2."}
#: How the calculation prepared each MEG recording (SimpleMetrics PROJECTORS and CHPI), by raw name: projectors in the
#: file and not applied; applied; none. cHPI removed; kept (Maxwell filtered); no coils.
PREPARED = {
    MEG[0]: ({"setting": False, "in_file": ["mag_ssp : PCA-v1", "mag_ssp : PCA-v2", "grad_ssp : PCA-v1"],
              "applied": []},
             {"setting": True, "frequencies": [293.0, 307.0, 314.0, 321.0], "removed": True, "why_not": "",
              "t_step_s": 0.05}),
    MEG[1]: ({"setting": True, "in_file": [], "applied": ["mag_ssp : PCA-v1", "mag_ssp : PCA-v2"]},
             {"setting": True, "frequencies": [293.0, 307.0, 314.0, 321.0], "removed": False,
              "why_not": "none removed: the recording was Maxwell filtered (MaxFilter 2.2)", "t_step_s": 0.05}),
    MEG[2]: ({"setting": False, "in_file": [], "applied": []},
             {"setting": True, "frequencies": [], "removed": False, "why_not": "none: the recording holds no cHPI coils",
              "t_step_s": 0.05}),
}
#: The bins each recording's aperiodic fit left out (SimpleMetrics bins_left_out_hz), by raw name.
LEFT_OUT = {MEG[1]: [2.0, 2.25, 2.5, 30.0]}
#: The sensors' ranges of the amplitude check (meg_qc.calculation.preparation), by type: unit, low, high.
RANGES = {"mag": ("T", 1e-15, 1e-6), "grad": ("T/m", 1e-14, 1e-4), "eeg": ("V", 1e-8, 1.0)}
#: The EEG recording's typical amplitude: volts where microvolts were meant.
IMPLAUSIBLE = 62.0
#: A recording whose every gradiometer is flat at the blinks: the calculation ranks none of them and holds its sentence in
#: place of the type's ranking (step C2): (raw name, metric, type, sentence).
UNRANKED = (MEG[1], "EOG", "grad", "No gradiometer is ranked against the mean EOG wave: every one is flat at the blinks "
                                   "(its average over them does not vary).")
#: A channel the calculation did not rank against the ECG, flat at the heartbeats (step C3): it leaves its type's
#: ``details`` for ``not_ranked`` (with the reason) and its correlation, p value and similarity are n/a in the ECG
#: table: (raw name, metric, type, channel, reason).
NOT_RANKED = (MEG[1], "ECG", "mag", "MEG0311",
              "flat: its average over the events does not vary, so it has no correlation with the wave")
#: The channel the EEG recording's calculation typed by its name (its note).
TYPED_NOTE = "Typed by their names, channels.tsv giving no type (n/a), 1 channel(s): EKG→ecg"
EEG_POSITIONS = {"electrodes": 8, "placed": 7, "unplaced": ["O1"], "sources": {"recording": 7},
                 "description": "EEG positions from the recording itself (7/8 channels)."}


def _cap(n: int, radius: float, z0: float, phase: float = 0.0):
    """``n`` points on a cap: a ring of directions at three tilts (meters, head frame)."""
    out = []
    for i in range(n):
        theta = 2 * np.pi * i / n + phase
        tilt = 0.4 + 0.5 * ((i % 3) / 2)
        out.append((radius * np.cos(theta) * np.sin(tilt), radius * np.sin(theta) * np.sin(tilt),
                    z0 + radius * np.cos(tilt)))
    return out


def channels(modality: str):
    """(name, type, area, position) of a recording's channels."""
    rows = []
    if modality == "meg":
        for i, pos in enumerate(_cap(8, 0.11, 0.0)):
            area = AREAS[i % 4]
            rows.append((f"MEG0{i + 1}11", "mag", area, pos))
            rows.append((f"MEG0{i + 1}12", "grad", area, pos))
            rows.append((f"MEG0{i + 1}13", "grad", area, pos))
    else:
        for i, (name, pos) in enumerate(zip(EEG_NAMES, _cap(8, 0.09, 0.0, phase=0.2))):
            rows.append((name, "eeg", AREAS[i % 4], pos))
    return rows


SCALE = {"mag": 1e-13, "grad": 1e-11, "eeg": 1e-5}
#: The frequencies of the spectra the aperiodic lines are fitted to (2 to 40 Hz in 0.25 Hz steps, 153 bins).
FIT_FREQS = np.round(np.arange(2.0, 40.0 + 1e-9, 0.25), 2)


def _base(modality: str) -> pd.DataFrame:
    return pd.DataFrame([{"Name": n, "Type": t, "Lobe": a, "Lobe Color": AREA_COLORS[a],
                          "System": "TRIUX" if modality == "meg" else "EEG",
                          "Sensor_location_0": p[0], "Sensor_location_1": p[1], "Sensor_location_2": p[2]}
                         for n, t, a, p in channels(modality)])


def _flags(names, values, multiplier, flat):
    """A NoisyEpochsOn.../FlatEpochsOn... table: True/False per channel and epoch, then the metric's rows."""
    ratio = values / values.mean(axis=1, keepdims=True)
    flagged = ratio < multiplier if flat else ratio > multiplier
    word = "flat" if flat else "noisy"
    table = pd.DataFrame(flagged, index=names, columns=[str(e) for e in range(values.shape[1])]).astype(object)
    table["mean"] = 1.0
    n = len(names)
    table.loc[f"number {word} channels"] = list(flagged.sum(axis=0)) + [np.nan]
    table.loc[f"% {word} channels"] = [round(c / n * 100, 1) for c in flagged.sum(axis=0)] + [np.nan]
    table.loc[f"{word} < 70.0 perc"] = list(flagged.sum(axis=0) > n * 0.7) + [np.nan]
    return table


def _reference(name: str, source: str = "recorded", label: str = "", every: float = 0.9) -> pd.DataFrame:
    from meg_qc.calculation.metrics.ECG_EOG_references import _build_reference_df

    n = int(SECONDS * SFREQ)
    beats = np.arange(100, n - 100, int(every * SFREQ))
    t = np.arange(n) / SFREQ
    signal = 1e-4 * np.sin(2 * np.pi * 1.3 * t)
    signal[beats] += 1e-3
    wt = np.linspace(-0.08, 0.08, 41)
    wave = 1e-3 * np.exp(-(wt / 0.02) ** 2)
    return _build_reference_df(channel_name=name, signal=signal, event_indexes=beats, sfreq=SFREQ, mean_wave=wave,
                               mean_wave_time=wt, source_label=source, mean_wave_shifted=np.roll(wave, 2),
                               source_name=label)


def _psd_tables(ch: str) -> dict:
    noise = pd.DataFrame({f"noisy_freqs_{ch}": [50.0, 100.0], f"noise_ampl_{ch}": [2 * SCALE[ch], SCALE[ch]],
                          f"noise_ampl_relative_to_signal_{ch}": [0.1, 0.05],
                          f"total_amplitude_{ch}": [20 * SCALE[ch], np.nan]})
    bands = ["delta (0.5-4 Hz)", "theta (4-8 Hz)", "alpha (8-12 Hz)", "beta (12-30 Hz)", "gamma (30-100 Hz)"]
    waves = pd.DataFrame([[SCALE[ch]] * 5 + [10 * SCALE[ch]], [0.1, 0.1, 0.2, 0.2, 0.3, 1.0]],
                         columns=bands + ["total_amplitude"], index=[f"absolute_{ch}", f"relative_{ch}"])
    return {f"PSDnoise{ch.capitalize()}": noise, f"PSDwaves{ch.capitalize()}": waves}


def _digitization(modality: str, rng) -> pd.DataFrame:
    from meg_qc.calculation.positions import COLUMNS

    rows = [("landmark", "NAS", 0.0, 0.095, 0.0), ("landmark", "LPA", -0.075, 0.0, 0.0),
            ("landmark", "RPA", 0.075, 0.0, 0.0)]
    out = []
    if modality == "meg":
        rows += [("head_coil", f"HPI-{k}", 0.04 * (k - 2), 0.06, 0.07) for k in range(1, 5)]
        rows += [("head_shape", str(k), 0.07 * np.cos(a), 0.08 * np.sin(a), 0.03 + 0.01 * (k % 3))
                 for k, a in enumerate(np.linspace(0, np.pi, 12))]
    for kind, name, x, y, z in rows:
        row = {c: None for c in COLUMNS}
        row.update(kind=kind, name=name, x=x, y=y, z=z, frame="head", source="recording",
                   source_detail="the recording's digitization")
        out.append(row)
    for name, ch_type, _area, (x, y, z) in channels(modality):
        row = {c: None for c in COLUMNS}
        row.update(kind="sensor" if modality == "meg" else "electrode", name=name, x=x, y=y, z=z + 0.02, frame="head",
                   source="recording", source_detail="the recording's channel positions")
        if modality == "meg":
            normal = np.array([x, y, z + 0.02]) / np.linalg.norm([x, y, z + 0.02])
            ex = np.cross([0.0, 0.0, 1.0], normal)
            ex = ex / np.linalg.norm(ex) if np.linalg.norm(ex) > 1e-9 else np.array([1.0, 0.0, 0.0])
            ey = np.cross(normal, ex)
            row.update(ex_x=ex[0], ex_y=ex[1], ex_z=ex[2], ey_x=ey[0], ey_y=ey[1], ey_z=ey[2],
                       ez_x=normal[0], ez_y=normal[1], ez_z=normal[2], channel_type=ch_type,
                       coil_type=3022 if ch_type == "mag" else 3012)
        out.append(row)
    if modality == "meg":
        row = {c: None for c in COLUMNS}
        row.update(kind="device", name="device_to_head", x=0.0, y=0.01, z=-0.04, frame="head", source="recording",
                   source_detail="the recording's device-to-head transform", ex_x=1.0, ex_y=0.0, ex_z=0.0,
                   ey_x=0.0, ey_y=1.0, ey_z=0.0, ez_x=0.0, ez_y=0.0, ez_z=1.0)
        out.append(row)
    return pd.DataFrame(out, columns=list(COLUMNS))


def _info(modality: str):
    import mne

    rows = channels(modality)
    info = mne.create_info([r[0] for r in rows], SFREQ, [r[1] for r in rows])
    for ch, (_n, _t, _a, pos) in zip(info["chs"], rows):
        ch["loc"][:3] = pos
    return info


def contents(raw_name: str, seed: int) -> dict:
    """``{desc: content}`` of one recording's results."""
    modality = "eeg" if raw_name.endswith("_eeg.set") else "meg"
    rng = np.random.default_rng(seed)
    base = _base(modality)
    types = base["Type"].tolist()
    present = list(dict.fromkeys(types))
    out = {"Sensors": base}
    std_rows, ptp_rows, psd_rows, ecg_rows, eog_rows = [], [], [], [], []
    freqs = np.arange(1.0, 101.0)
    simple = {"STD": {"STD_all_time_series": {}, "STD_epoch": {}}, "PTP_MANUAL": {"ptp_manual_all": {},
                                                                                  "ptp_manual_epoch": {}},
              "PSD": {"PSD_global": {}, "PSD_aperiodic": {
                  "settings": {"slope_freq_min": 2.0, "slope_freq_max": 40.0, "slope_method": "linear",
                               "slope_step_size": 0.25, "slope_poor_r_squared": 0.5},
                  "method": "linear", "note": "", "fit_low_hz": 2.0, "fit_high_hz": 40.0, "bins": 153,
                  "line_frequency": 50.0, "line_frequency_from": "the recording", "line_frequencies_left_out": []}},
              "ECG": {"all_channels_ranked_by_ECG_contamination_level": {}},
              "EOG": {"all_channels_ranked_by_EOG_contamination_level": {}}}
    wt = np.round(np.arange(-0.08, 0.08 + 1e-9, 1 / SFREQ), 3)
    aperiodic = []
    for ch_type in present:
        rows = base[base["Type"] == ch_type]
        k = len(rows)
        stds = rng.lognormal(0.0, 0.3, (k, N_EPOCHS)) * SCALE[ch_type]
        stds[0, 2] *= 4.0  # a noisy cell
        stds[-1, 4] *= 0.2  # a flat one
        ptps = stds * rng.uniform(3.0, 6.0, stds.shape)
        for (_i, row), s, p in zip(rows.iterrows(), stds, ptps):
            meta = row.to_dict()
            std_rows.append({**meta, "STD all": float(np.mean(s)), **{f"STD epoch_{e}": v for e, v in enumerate(s)}})
            ptp_rows.append({**meta, "PtP all": float(np.mean(p)), **{f"PtP epoch_{e}": v for e, v in enumerate(p)}})
        psd = (SCALE[ch_type] / np.sqrt(freqs))[None, :] * rng.lognormal(0.0, 0.1, (k, freqs.size))
        psd[:, 49] *= rng.uniform(5, 20, k)
        for (_i, row), values in zip(rows.iterrows(), psd):
            psd_rows.append({**row.to_dict(), **{f"PSD_Hz_{f:g}": v for f, v in zip(freqs, values)}})
            exponent = float(rng.uniform(0.8, 1.6))
            offset = float(np.log10(SCALE[ch_type] ** 2))
            fitted_on = 10 ** (offset - exponent * np.log10(FIT_FREQS)) * rng.lognormal(0.0, 0.05, FIT_FREQS.size)
            aperiodic.append({"name": row["Name"], "type": ch_type, "exponent": exponent,
                              "offset": offset, "r_squared": float(rng.uniform(0.85, 0.99)),
                              "method": "linear", "fit_low_hz": 2.0, "fit_high_hz": 40.0, "bins": 153,
                              **{f"Power_Hz_{f:g}": v for f, v in zip(FIT_FREQS, fitted_on)}})
        for kind, rows_out in (("ecg", ecg_rows), ("eog", eog_rows)):
            for _i, row in rows.iterrows():
                amp = float(rng.uniform(0.2, 1))
                wave = SCALE[ch_type] * np.exp(-(wt / 0.02) ** 2) * amp
                r = float(rng.uniform(-1, 1))
                rows_out.append({**row.to_dict(), **{f"mean_{kind}_sec_{t:g}": v for t, v in zip(wt, wave)},
                                 **{f"smoothed_mean_{kind}_sec_{t:g}": v for t, v in zip(wt, wave)},
                                 f"{kind}_corr_coeff": r, f"{kind}_pval": 0.01, f"{kind}_amplitude_ratio": amp,
                                 f"{kind}_similarity_score": abs(r) * amp})
        label = ch_type.capitalize()
        for metric, values in (("STD", stds), ("PtP", ptps)):
            out[f"NoisyEpochsOn{metric}Base{label}"] = _flags(rows["Name"].tolist(), values, 1.8, flat=False)
            out[f"FlatEpochsOn{metric}Base{label}"] = _flags(rows["Name"].tolist(), values, 0.4, flat=True)
        noisy = {NOISY[ch_type]: float(SCALE[ch_type])}
        simple["STD"]["STD_all_time_series"][ch_type] = {
            "number_of_noisy_ch": 1, "percent_of_noisy_ch": 100.0 / k, "number_of_flat_ch": 0,
            "percent_of_flat_ch": 0.0, "std_lvl": 1.0, "details": {"noisy_ch": noisy, "flat_ch": {}}}
        simple["STD"]["STD_epoch"][ch_type] = {
            "allow_percent_noisy_flat_epochs": 70.0, "noisy_channel_multiplier": 1.8, "flat_multiplier": 0.4,
            "details": [{"epoch": e, "epoch_too_noisy": e == 2, "epoch_too_flat": False} for e in range(N_EPOCHS)]}
        simple["PTP_MANUAL"]["ptp_manual_all"][ch_type] = {
            "number_of_noisy_ch": 0, "percent_of_noisy_ch": 0.0, "number_of_flat_ch": 0, "percent_of_flat_ch": 0.0,
            "ptp_lvl": 1.0, "details": {"noisy_ch": {}, "flat_ch": {}}}
        simple["PSD"]["PSD_global"][ch_type] = {"details": {"50.0": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": float(rng.uniform(1, 30))}}}
        fitted = [r for r in aperiodic if r["type"] == ch_type]
        exps = np.array([r["exponent"] for r in fitted])
        simple["PSD"]["PSD_aperiodic"][ch_type] = {
            "exponent": float(np.mean(exps)), "offset": float(np.log10(SCALE[ch_type] ** 2)), "r_squared": 0.93,
            "exponent_median": float(np.median(exps)), "exponent_q25": float(np.quantile(exps, 0.25)),
            "exponent_q75": float(np.quantile(exps, 0.75)), "poor_fits": 0, "channels_fitted": len(fitted),
            "channels": len(fitted)}
        for metric in ("ECG", "EOG"):
            simple[metric][f"all_channels_ranked_by_{metric}_contamination_level"][ch_type] = {
                "details": {n: [float(rng.uniform(-1, 1)), 0.0] for n in rows["Name"]}}
        out.update(_psd_tables(ch_type))
    _drift(out, simple, base, present, raw_name, rng)
    _prepared(simple, raw_name, present, std_rows)
    if raw_name == UNRANKED[0]:
        simple[UNRANKED[1]][f"all_channels_ranked_by_{UNRANKED[1]}_contamination_level"][UNRANKED[2]] = UNRANKED[3]
    if raw_name == NOT_RANKED[0]:
        _not_ranked(simple, ecg_rows)
    if modality == "eeg":
        simple["EEG"] = {"reference": EEG_REFERENCE, "positions": EEG_POSITIONS}
    out["STDs"] = pd.DataFrame(std_rows)
    out["PtPsManual"] = pd.DataFrame(ptp_rows)
    out["PSDs"] = pd.DataFrame(psd_rows)
    out["PSDAperiodic"] = pd.DataFrame(aperiodic)
    out["ECGs"] = pd.DataFrame(ecg_rows)
    out["EOGs"] = pd.DataFrame(eog_rows)
    out["ECGchannel"] = _reference("ECG063")
    out["EOGchannel"] = _reference("EOG061", every=3.7)
    n = int(SECONDS * SFREQ)
    times = np.arange(n) / SFREQ
    scores = np.sin(times) * 2 + rng.standard_normal(n) * 0.3
    scores[(times >= 5.0) & (times < 5.3)] = 9.0
    peaks = [5.1]
    muscle = pd.DataFrame({"data_times": times, "scores_muscle": scores,
                           "high_scores_muscle_times": peaks + [np.nan] * (n - 1),
                           "high_scores_muscle": [9.0] + [np.nan] * (n - 1),
                           "ch_type": [present[0]] + [np.nan] * (n - 1)})
    out["Muscle"] = muscle
    simple["MUSCLE"] = {"total_number_of_events": n, "zscore_thresholds": {"number_muscle_events": 1}}
    out["SimpleMetrics"] = simple
    ids = np.zeros(n, dtype=int)
    ids[np.arange(200, n - 200, 400)] = 1
    ids[np.arange(400, n - 200, 400)] = 2
    out["stimulus"] = pd.DataFrame({"time": times, "STI101": ids, "STI301": np.sin(times * 5.0)})
    out["EventSummary"] = {
        "epoch_onset_times_s": [2.0 * e for e in range(N_EPOCHS)], "sfreq": SFREQ,
        "event_summary": {"source": "find_events", "id_to_trial_type": {"1": "face", "2": "house"},
                          "count_before_merge": {"1": 10, "2": 8}, "count_after_merge": {"1": 9, "2": 8},
                          "total_before_merge": 18, "total_after_merge": 17, "dropped_count": 1, "all_ids": [1, 2]},
        "stim_channel_event_counts": {"STI101": {"1": 10, "2": 8}, "STI301": {}},
        "bids_events_info": {"event_onsets_s": [1.0, 2.0, 3.5], "event_ids": [1, 2, 1],
                             "id_to_trial_type": {"1": "face", "2": "house"}, "id_counts": {"1": 2, "2": 1},
                             "total_events": 3}}
    out["ReportStrings"] = {"STD": "", "PSD": "", "ECG": "The ECG channel was used.", "EOG": "", "MUSCLE": "",
                            "HEAD": "", "STIMULUS": "",
                            "INITIAL_INFO": f"<p>{TYPED_NOTE}</p><p>{EEG_REFERENCE['description']}</p>"
                            if modality == "eeg" else ""}
    out["RawInfo"] = _info(modality)
    out["Digitization"] = _digitization(modality, rng)
    if modality == "meg":
        out["ECGchannelmegnet"] = _reference("MEGnet_ECG", "megnet", "MEGnet")
        out["ECGsmegnet"] = pd.DataFrame(ecg_rows)
        out["EOGchannelmegnet"] = _reference("MEGnet_EOG", "megnet", "MEGnet", every=3.7)
        out["EOGsmegnet"] = pd.DataFrame(eog_rows)
        out["EOGcomponentsmegnet"] = pd.DataFrame({
            "source": "megnet", "source_label": "MEGnet", "component": [0, 1, 2],
            "class": ["cardiac", "brain or other", "blink"], "p_brain_or_other": [0.05, 0.9, 0.1],
            "p_blink": [0.0, 0.05, 0.85], "p_saccade": [0.0, 0.05, 0.05], "p_cardiac": [0.95, 0.0, 0.0],
            "used_for": ["ECG", "", "EOG"]})
        out["ECGcomponentsmegnet"] = pd.DataFrame({
            "source": "megnet", "source_label": "MEGnet", "component": [0, 1, 2],
            "class": ["cardiac", "brain or other", "blink"], "p_brain_or_other": [0.05, 0.9, 0.1],
            "p_blink": [0.0, 0.05, 0.85], "p_saccade": [0.0, 0.05, 0.05], "p_cardiac": [0.95, 0.0, 0.0],
            "used_for": ["ECG", "", "EOG"]})
        t = np.arange(SECONDS, dtype=float) + 0.5
        motion = pd.DataFrame({"t": t, "x": np.linspace(0, 2, t.size), "y": 0.0, "z": 0.0, "rot_x": 0.0,
                               "rot_y": 0.0, "rot_z": np.linspace(0, 1, t.size),
                               "displacement": np.linspace(0, 6, t.size), "rotation": np.linspace(0, 1, t.size),
                               "fd": np.r_[np.full(t.size - 1, 0.1), 1.5], "origin_x": 0.0, "origin_y": 0.0,
                               "origin_z": 40.0})
        for key, value in (("displacement_threshold_mm", 5.0), ("fd_threshold_mm", 1.0), ("fd_radius_mm", 50.0),
                           ("source", "MEGIN continuous head localization")):
            motion[key] = [value] + [None] * (t.size - 1)
        out["HeadMotion"] = motion
        out["Head"] = pd.DataFrame({"t": t, "q1": 0.0, "q2": 0.0, "q3": 0.0, "x": 0.0, "y": 0.0, "z": 0.04,
                                    "gof": 0.99, "err": 0.001, "v": 0.0})
    for desc in LACKING.get(raw_name, ()):
        out.pop(desc, None)
    if raw_name in LACKING and "ECGs" in LACKING[raw_name]:
        # Only the gradiometers' ECG tables are lacking (MEEGqc's and MEGnet's): the magnetometers keep theirs.
        out["ECGs"] = pd.DataFrame([r for r in ecg_rows if r["Type"] == "mag"])
        out["ECGsmegnet"] = out["ECGs"]
    return out


def _not_ranked(simple: dict, ecg_rows: list) -> None:
    """``NOT_RANKED`` as the calculation stores it (step C3): the channel out of its type's ``details``, in
    ``not_ranked`` with the reason; its mean wave flat and its correlation, p value and similarity n/a."""
    _raw, metric, ch_type, name, reason = NOT_RANKED
    ranking = simple[metric][f"all_channels_ranked_by_{metric}_contamination_level"][ch_type]
    ranking["details"].pop(name)
    ranking["not_ranked"] = {name: reason}
    kind = metric.lower()
    for row in ecg_rows:
        if row["Name"] == name and row["Type"] == ch_type:
            row.update({k: 0.0 for k in row if str(k).startswith((f"mean_{kind}_sec_", f"smoothed_mean_{kind}_sec_"))})
            row.update({f"{kind}_corr_coeff": np.nan, f"{kind}_pval": np.nan, f"{kind}_similarity_score": np.nan})


def _prepared(simple: dict, raw_name: str, present, std_rows) -> None:
    """How the calculation prepared the recording (``PREPARED``, ``LEFT_OUT``, ``IMPLAUSIBLE``), as it stores it."""
    projectors, chpi = PREPARED.get(raw_name, ({"setting": False, "in_file": [], "applied": []}, None))
    simple["PROJECTORS"] = dict(projectors, description="The projectors (SSP) of the file.")
    simple["CHPI"] = dict(chpi, description="The head localization coils' sines.") if chpi else None
    check = {"description": "Each channel type's typical amplitude."}
    for t in ("mag", "grad", "eeg"):
        if t not in present:
            check[t] = None
            continue
        unit, low, high = RANGES[t]
        typical = IMPLAUSIBLE if t == "eeg" else float(np.median([r["STD all"] for r in std_rows if r["Type"] == t]))
        plausible = low <= typical <= high
        check[t] = {"typical": typical, "unit": unit, "low": low, "high": high, "plausible": plausible,
                    "warning": "" if plausible else f"The {t} channels' typical amplitude is outside.",
                    "why": "what such a sensor can record"}
    simple["AMPLITUDE_CHECK"] = check
    simple["PSD"]["PSD_aperiodic"]["bins_left_out_hz"] = LEFT_OUT.get(raw_name, [])


def _drift(out: dict, simple: dict, base: pd.DataFrame, present, raw_name: str, rng) -> None:
    """A recording's drift as the calculation writes it (meg_qc.calculation.metrics.drift_meg_qc): the Drift table
    (each channel's size, range, trend and slow part every 2 s) and the DRIFT block (the drifting channels above the
    type's mean plus one standard deviation); :data:`NO_DRIFT`'s recording only its note."""
    if raw_name == NO_DRIFT[0]:
        simple["DRIFT"] = dict(NO_DRIFT[1])
        return
    times = np.arange(0.5, SECONDS, 2.0)
    rows, block = [], {"description": "Drift: the slow part of every channel's signal."}
    for ch_type in present:
        part = base[base["Type"] == ch_type]
        sizes = rng.lognormal(0.0, 0.2, len(part)) * SCALE[ch_type] * 0.5
        sizes[1] *= 6.0  # one channel drifting
        for (_i, row), size in zip(part.iterrows(), sizes):
            slow = size * np.sqrt(2) * np.sin(2 * np.pi * times / SECONDS) + 3.0 * SCALE[ch_type]
            rows.append({**row.to_dict(), "Drift": float(size), "Drift range": float(np.ptp(slow)),
                         "Drift trend": float(size * 0.1), **{f"Drift_sec_{x:g}": v for x, v in zip(times, slow)}})
        limit = float(sizes.mean() + sizes.std())
        drifting = {n: float(s) for n, s in zip(part["Name"], sizes) if s > limit}
        block[ch_type] = {"number_of_drifting_ch": len(drifting), "percent_of_drifting_ch":
                          round(100 * len(drifting) / len(sizes), 1), "drift_lvl": 1.0, "threshold": limit,
                          "median_drift": float(np.median(sizes)), "details": {"drifting_ch": drifting}}
    out["Drift"] = pd.DataFrame(rows)
    simple["DRIFT"] = {"measurement_unit_mag": "Tesla", "measurement_unit_grad": "Tesla/m",
                       "measurement_unit_eeg": "Volts", "DRIFT_all_time_series": block,
                       "settings": dict(DRIFT_SETTINGS, trace_points=len(times))}


def _write_one(analysis: Analysis, raw_name: str, files: dict) -> None:
    rec = recording_from_raw(raw_name)
    for desc, content in files.items():
        kind, params = kind_for_desc(desc)
        write(analysis, kind, content, recording=rec, **params)


def analysis(dataset: Path, *, gqi_attempts: int = 2, summaries: bool = True) -> Analysis:
    """The synthetic analysis of ``dataset`` (see the module's text)."""
    from meg_qc.outputs import analysis_for

    (dataset / "sub-01").mkdir(parents=True, exist_ok=True)
    (dataset / "dataset_description.json").write_text(json.dumps({"Name": "ds", "BIDSVersion": "1.8.0"}))
    analysis_ = analysis_for(str(dataset), create=True)
    for seed, raw in enumerate(MEG + EEG):
        _write_one(analysis_, raw, contents(raw, seed))
    from meg_qc.calculation.settings_reading import settings_snapshot
    from meg_qc.calculation.meg_qc_pipeline import _write_settings_snapshot

    _write_settings_snapshot(analysis_, settings_snapshot(SETTINGS, analysis_.layout), list(MEG + EEG))
    if summaries:
        from meg_qc import summaries as S

        S.summarize(analysis_)
    from meg_qc.calculation.metrics import summary_report_GQI as gqi

    for _ in range(gqi_attempts):
        gqi.generate_gqi_summary(analysis_, str(SETTINGS))
    return analysis_
