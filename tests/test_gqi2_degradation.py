"""GQI 2 validated by degradation and invariance (plan 9.7, roadmap M4.4), on
synthetic recordings made of the fixture's signals (tests/fixtures/synthetic_meeg.py:
heartbeats, blinks, muscle bursts, stimulus pulses), each computed whole by
the calculation (every metric, then the family measures) and scored:

* dose-response, family by family: a recording made worse step by step (line
  noise, unusually variable channels, flat channels, jumps, muscle bursts,
  larger heartbeats, larger blinks; head jumps through the head motion
  metric's record) has its family's measure rise and its score, and GQI 2's,
  fall at every step, while every other family's score stays within
  :data:`OTHERS`;
* invariance (the test of comparability): the same recording cropped to its
  first half, with half its channels, resampled, or with its values in
  another unit keeps GQI 2 within :data:`INVARIANCE`.

The scores use round anchors (every measure from 0 to its bad anchor of the
plan's meanings), so that each step moves a score and the test does not
depend on the calibration of the day."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
from pathlib import Path

import mne
import numpy as np
import pytest

from meg_qc.calculation import meg_qc_pipeline as pipe
from meg_qc.calculation.gqi2 import definitions as D
from meg_qc.calculation.gqi2 import scoring as S
from meg_qc.calculation.gqi2.timeline import head_family
from meg_qc.calculation.metrics import muscle_meg_qc
from meg_qc.outputs import Analysis, recording_from_raw

_spec = importlib.util.spec_from_file_location("synthetic_meeg", Path(__file__).parent / "fixtures" / "synthetic_meeg.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

#: How far another family's score may move while one family is degraded.
OTHERS = 3.0
#: ... a median over the working channels when k of them break: it moves by up
#: to k / 2 ranks (8 of the synthetic's 72 channels: 4 ranks; their blink
#: shares spread from 0 to 40 percent, about 0.55 percent a rank, 2.75 points
#: of score at the test's anchors: 11 points), and back, with no trend.
MEDIAN_SAMPLING = 12.0
#: How far GQI 2 may move between a recording and the same recording cropped,
#: with half its channels, resampled or in another unit.
INVARIANCE = 5.0
SFREQ, SECONDS, N_MAG = 500.0, 60.0, 24

ANCHORS = {
    "gqi_version": 2, "measures_version": 1, "provisional": True, "origin": {"how": "a test"},
    "modalities": {
        modality: {
            "anchors": {m: {"good": 0.0, "bad": {"line_noise_extent": 100.0, "head_motion": 50.0}.get(m, 20.0)}
                        for f in families for m in D.SCORED[f]},
            "families": {f: {"typical": 80.0, "p5": 50.0, "p95": 95.0} for f in families},
        } for modality, families in D.DEFINITION.items()
    },
}


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(muscle_meg_qc.time, "sleep", lambda seconds: None)


def _spread(count: int, offset: float) -> list:
    """``count`` channels spread evenly over the sensor positions (front to
    back, magnetometers and gradiometers in turn): a fair sample of the
    array, so that the median of what the other channels measure stays
    where it was when they break."""
    positions = [int((k + offset) * N_MAG / count) for k in range(count)]
    return [p if k % 2 == 0 else N_MAG + 2 * p for k, p in enumerate(positions)]


def make(folder: Path, *, line=0.0, noisy=0, flat=0, jumps=0, bursts=0, heart=1.0, blink=1.0, seed=0,
         seconds=SECONDS, sfreq=SFREQ) -> str:
    """A MEGIN-like recording of :data:`N_MAG` magnetometers and twice as many
    gradiometers: noise, a heartbeat on every sensor (stronger on some), blinks
    strongest in front and fading over seven tenths of the sensors, ECG, EOG
    and stimulus channels, and the degradations asked for."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sfreq * seconds)) / sfreq
    hb, _ = synth.heartbeat(t)
    bl, _ = synth.blinks(t)
    burst = synth.muscle(t, sfreq, at=tuple(np.linspace(5.0, seconds - 5.0, bursts)) if bursts else (), seconds=0.5)
    mains = np.sin(2 * np.pi * 50.0 * t)
    mags, grads = synth.meg_names(N_MAG)
    rows = []
    for k, name in enumerate(mags + grads):
        unit = 1e-13 if k < N_MAG else 1e-11
        position = k % N_MAG
        blink_field = max(0.0, 1.0 - position / (0.7 * N_MAG))
        # Sensors differ in their noise, as real ones do (a spread for the robust statistics).
        row = unit * ((0.8 + 0.6 * rng.random()) * rng.normal(size=t.size) + heart * 0.8 * (1 + position // 2 % 4) * hb
                      + blink * 2.0 * blink_field * bl + 1.5 * burst + line * mains)
        rows.append(row)
    for k in _spread(noisy, 0.25):                        # unusually variable: ten times the noise
        rows[k] += 10 * (1e-13 if k < N_MAG else 1e-11) * rng.normal(size=t.size)
    for k in _spread(flat, 0.75):                         # flat: far below its floor
        rows[k] = 1e-16 * rng.normal(size=t.size)
    for k, when in enumerate(np.linspace(3.0, seconds - 3.0, jumps)):   # a SQUID-like jump and back 1 s later,
        rows[N_MAG - 2 - 2 * k][(t >= when) & (t < when + 1.0)] += 400e-13   # each on a channel of its own
    rows += [1e-3 * (hb + 0.02 * rng.normal(size=t.size)), 3e-4 * bl + 5e-6 * rng.normal(size=t.size),
             synth.stim(t)]
    names = mags + grads + ["ECG063", "EOG061", "STI101"]
    kinds = ["mag"] * N_MAG + ["grad"] * (2 * N_MAG) + ["ecg", "eog", "stim"]
    raw = mne.io.RawArray(np.array(rows), mne.create_info(names, sfreq, kinds), verbose=False)
    path = folder / "ds" / "sub-01" / "meg" / f"sub-01_task-x{seed}_meg.fif"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.save(path, overwrite=True, verbose=False)
    return str(path)


def measured(path: str) -> dict:
    """The recording computed whole; its family measures record."""
    root = Path(path).parents[3]
    (root / "ds" / "dataset_description.json").write_text('{"Name": "x", "BIDSVersion": "1.9.0"}')
    settings, internal = synth.settings()
    for switch in ("run_STD", "run_PSD", "run_PTP_manual", "run_ECG", "run_EOG", "run_Muscle"):
        settings["default"][switch] = True
    settings["default"]["run_Head"] = False
    analysis = Analysis(root=root / "ds" / "derivatives" / "MEEGqc", source=root / "ds" / "derivatives" / "MEEGqc",
                        dataset=root / "ds")
    with contextlib.redirect_stdout(io.StringIO()):
        out = pipe._compute_one_recording(path, recording=recording_from_raw(path), analysis=analysis,
                                          all_qc_params=copy.deepcopy(settings), internal_qc_params=internal)
    return out["QC_derivs"]["GQI 2 family measures"][0].content


def scored(record: dict) -> dict:
    return S.score(record, S.definition_of(record["modality"], anchors_file=ANCHORS))


def _series(tmp_path, family: str, doses: list) -> list:
    out = []
    for k, dose in enumerate(doses):
        record = measured(make(tmp_path / f"d{k}", **{_ARGUMENT[family]: dose}))
        out.append((record, scored(record)))
    return out


#: The ``make`` argument that degrades each family.
_ARGUMENT = {"line_noise": "line", "channels_noisy": "noisy", "channels_flat": "flat", "segments": "jumps",
             "muscle": "bursts", "cardiac": "heart", "ocular": "blink"}
_DOSES = {"line_noise": [0.0, 0.03, 0.1, 0.3], "channels_noisy": [0, 2, 4, 8], "channels_flat": [0, 2, 4, 8],
          "segments": [0, 1, 2, 4], "muscle": [0, 2, 4, 8], "cardiac": [0.1, 0.2, 0.4, 0.8],
          "ocular": [0.25, 0.5, 1.0, 2.0]}


#: (degraded family, family whose share it dilutes).
_DILUTED = {("cardiac", "ocular")}


@pytest.mark.parametrize("degraded", list(_DOSES))
def test_gqi2_falls_step_by_step_and_only_in_the_degraded_family(tmp_path, degraded):
    family = degraded.split("_")[0] if degraded.startswith("channels") else degraded
    series = _series(tmp_path, degraded, _DOSES[degraded])
    measure = D.SCORED[family][0]
    values = [r["families"][family]["measures"][measure] for r, _ in series]
    scores = [s["families"][family]["score"] for _, s in series]
    whole = [s["GQI"] for _, s in series]
    assert all(b > a for a, b in zip(values, values[1:])), (degraded, values)
    assert all(b < a for a, b in zip(scores, scores[1:])), (degraded, scores)
    assert all(b < a for a, b in zip(whole, whole[1:])), (degraded, whole)
    for other in D.DEFINITION["meg"]:
        if other in (family, "head_motion"):
            continue
        moved = [s["families"][other]["score"] for _, s in series]
        if (family, other) in _DILUTED:
            # A share of variance rises when another artifact grows in its
            # band (heartbeats in the blinks' 1 to 10 Hz): the blinks are
            # then a smaller share of the data, as physiology.py says. It
            # never falls.
            assert min(moved) >= moved[0] - OTHERS, (degraded, other, moved)
        elif family == "channels" and other in ("cardiac", "ocular"):
            # Broken channels leave the median over the working channels: it
            # moves by a rank or two and back, with no trend.
            assert abs(moved[-1] - moved[0]) <= OTHERS, (degraded, other, moved)
            assert max(moved) - min(moved) <= MEDIAN_SAMPLING, (degraded, other, moved)
        else:
            assert max(moved) - min(moved) <= OTHERS, (degraded, other, moved)


def test_head_jumps_raise_the_head_motion_family_and_lower_gqi2():
    """The head motion family reads the head motion metric's record: head
    jumps of 8 mm for longer and longer, the rest as measured."""
    base = {"status": D.MEASURED, "measures": {}}
    out = []
    for seconds_away in (0, 6, 15, 24):
        displacement = np.r_[np.zeros(60 - seconds_away), 8.0 * np.ones(seconds_away)]
        head = {"percent_time_above_displacement": 100.0 * float(np.mean(displacement > 5.0)),
                "max_displacement_mm": float(displacement.max()), "fd_mean_mm": 0.1,
                "displacement_threshold_mm": 5.0}
        family = head_family(head, [])
        record = {"modality": "meg", "families": {f: {**base, "measures": {m: 1.0 for m in D.SCORED[f]}}
                                                    for f in D.FAMILIES}}
        record["families"]["head_motion"] = {"status": D.MEASURED, "measures": {"head_motion": family["value"]}}
        out.append(scored(record))
    head_scores = [s["families"]["head_motion"]["score"] for s in out]
    assert head_scores[0] == 100.0 and all(b < a for a, b in zip(head_scores, head_scores[1:]))
    assert all(b["GQI"] < a["GQI"] for a, b in zip(out, out[1:]))
    assert all(s["groups"]["signal_integrity"] == out[0]["groups"]["signal_integrity"] for s in out)


def _variant(path: str, change) -> str:
    raw = mne.io.read_raw_fif(path, preload=True, verbose=False)
    raw = change(raw)
    out = Path(path).with_name(Path(path).name.replace("_meg", "v_meg"))
    raw.save(out, overwrite=True, verbose=False)
    return str(out)


def _half_channels(raw):
    mags, grads = synth.meg_names(N_MAG)
    keep = mags[::2] + grads[::2] + ["ECG063", "EOG061", "STI101"]
    return raw.pick(keep)


def _scaled(raw):
    picks = mne.pick_types(raw.info, meg=True)
    raw._data[picks] *= 10.0
    return raw


@pytest.mark.parametrize("name, change", [
    ("cropped to half", lambda raw: raw.crop(0, SECONDS / 2, include_tmax=False)),
    ("half the channels", _half_channels),
    ("resampled", lambda raw: raw.resample(400.0, verbose=False)),
    ("units scaled", _scaled),
])
def test_gqi2_keeps_its_value_cropped_with_half_the_channels_resampled_or_scaled(tmp_path, name, change):
    # Every artifact spread evenly over the recording: each half holds half of them.
    path = make(tmp_path / "a", line=0.03, bursts=4, jumps=2, heart=0.3)
    base = scored(measured(path))
    other = scored(measured(_variant(path, change)))
    said = (name, {f: (base["families"][f]["score"], other["families"][f]["score"]) for f in base["families"]})
    assert abs(other["GQI"] - base["GQI"]) <= INVARIANCE, (base["GQI"], other["GQI"], said)
    for group in D.GROUPS:
        assert abs(other["groups"][group]["score"] - base["groups"][group]["score"]) <= INVARIANCE, (group, said)
