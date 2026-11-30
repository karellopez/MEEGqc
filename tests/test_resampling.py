"""Filtering and resampling (M3.0d): a recording is never resampled to a rate
at or above its own (most EEG is sampled at 500, 256 or 250 Hz, and the
default ``downsample_to_hz`` of 1000 used to upsample it), and a blank
``[Filtering] h_freq`` is no low-pass filter (it used to make every
recording fail)."""
import glob
import os
import re
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.outputs import Analysis, recording_from_raw

mne = pytest.importorskip("mne")

SETTINGS = files("meg_qc") / "settings" / "settings.ini"

#: The sentences the log and the report say a resampling with.
RESAMPLED_1000 = 'Data resampled to 1000 Hz. '
NOT_RESAMPLED = 'Data not resampled. '


def _raw(sfreq: float, seconds: float = 8.0, kind: str = "mag"):
    """A recording of four channels of noise at ``sfreq`` Hz."""
    rng = np.random.default_rng(0)
    names = [f"MEG{i:03d}1" for i in range(1, 5)] if kind == "mag" else [f"EEG{i:03d}" for i in range(1, 5)]
    info = mne.create_info(names, sfreq, kind)
    scale = 1e-12 if kind == "mag" else 1e-5
    return mne.io.RawArray(scale * rng.standard_normal((4, int(seconds * sfreq))), info, verbose=False)


def _settings(**changes) -> dict:
    """The shipped ``[Filtering]`` settings (apply_filtering True, l_freq 0,
    h_freq 140, downsample_to_hz 1000, iir), with ``changes``."""
    filtering = dict(imq.get_all_config_params(str(SETTINGS))["Filtering"])
    filtering.update(changes)
    return filtering


class Saved:
    """The stand-in for writing a temporary copy: what was saved, at what
    rate, and the same data object or not."""

    def __init__(self):
        self.copies = []

    def __call__(self, data, step):
        self.copies.append((step, data.info["sfreq"]))
        return f"/tmp/{step}.fif"


def _run(raw, filtering, capsys, meg_system="Triux"):
    saved = Saved()
    paths = imq.filter_and_resample(raw, filtering, meg_system, saved)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("___MEGqc___")]
    return paths, saved.copies, lines


# --------------------------------------------------------------------------- #
# The rate chosen
# --------------------------------------------------------------------------- #
FIVE_TIMES = ('Chosen "downsample_to_hz" value set was too low, it must be at least 5 time higher than the highest '
              'filer frequency. Data resampled to 700.0 Hz. ')
KEEP_IN_MIND = ('Data resampled to 250 Hz. Keep in mind: resampling to less than 500Hz is not recommended, since it '
                'might result in high frequency data loss (for example of the CHPI coils signal. ')


@pytest.mark.parametrize("sfreq, downsample, h_freq, filtered, target, sentence", [
    # Above the rate asked for: as before, byte for byte.
    (2400.0, 1000, 140.0, True, 1000, RESAMPLED_1000),
    (1004.0, 1000, 140.0, True, 1000, RESAMPLED_1000),
    (2400.0, 500, 140.0, True, 700.0, FIVE_TIMES),
    (2400.0, 1000, 140.0, False, 1000, RESAMPLED_1000),
    (2400.0, 250, 140.0, False, 250, KEEP_IN_MIND),
    (2400.0, False, 140.0, True, None, NOT_RESAMPLED),
    (2400.0, False, None, False, None, NOT_RESAMPLED),
    # At or below it: not resampled, and why.
    (1000.0, 1000, 140.0, True, None, 'Data not resampled: its sampling rate is already the 1000 Hz asked for. '),
    (500.0, 1000, 140.0, True, None,
     'Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. '),
    (256.0, 1000, 127.0, True, None,
     'Data not resampled: its sampling rate, 256 Hz, is below the 1000 Hz asked for. '),
    (500.0, 1000, 140.0, False, None,
     'Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. '),
    (200.0, 250, None, False, None, 'Data not resampled: its sampling rate, 200 Hz, is below the 250 Hz asked for. '),
    # Five times h_freq asked for: an h_freq lowered to the Nyquist frequency
    # less 1 Hz asks for about 2.5 times the recording's rate.
    (250.0, 500, 124.0, True, None, 'Data not resampled: its sampling rate, 250 Hz, is below 620 Hz, five times '
                                    'h_freq. '),
    (600.0, 500, 140.0, True, None, 'Data not resampled: its sampling rate, 600 Hz, is below 700 Hz, five times '
                                    'h_freq. '),
    (700.0, 500, 140.0, True, None, 'Data not resampled: its sampling rate is already 700 Hz, five times h_freq. '),
    # No low-pass filter (h_freq blank): downsample_to_hz, no floor of five times h_freq.
    (2400.0, 500, None, True, 500, 'Data resampled to 500 Hz. '),
    (1004.0, 1000, None, True, 1000, RESAMPLED_1000),
    (500.0, 1000, None, True, None, 'Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. '),
    (1000.0, 1000, None, True, None, 'Data not resampled: its sampling rate is already the 1000 Hz asked for. '),
])
def test_the_rate_chosen_and_its_sentence(sfreq, downsample, h_freq, filtered, target, sentence):
    assert imq.resampling_target(sfreq, downsample, h_freq, filtered) == (target, sentence)


def test_a_rate_that_is_not_whole_is_said_as_it_is():
    assert imq.resampling_target(512.5, 1000, 140.0, True)[1] == (
        'Data not resampled: its sampling rate, 512.5 Hz, is below the 1000 Hz asked for. ')


# --------------------------------------------------------------------------- #
# Filtered and resampled recordings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sfreq, h_freq, copies, sentence", [
    (250.0, 124.0, [("FILTERED", 250.0)],
     'Data not resampled: its sampling rate, 250 Hz, is below the 1000 Hz asked for. '),
    (500.0, 140.0, [("FILTERED", 500.0)],
     'Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. '),
    (1000.0, 140.0, [("FILTERED", 1000.0)],
     'Data not resampled: its sampling rate is already the 1000 Hz asked for. '),
    (1004.0, 140.0, [("FILTERED", 1004.0), ("FILTERED_RESAMPLED", 1000.0)], RESAMPLED_1000),
    (2400.0, 140.0, [("FILTERED", 2400.0), ("FILTERED_RESAMPLED", 1000.0)], RESAMPLED_1000),
])
def test_a_recording_is_resampled_only_to_a_lower_rate(capsys, sfreq, h_freq, copies, sentence):
    raw = _raw(sfreq)
    (filtered, resampled, said), saved, lines = _run(raw, _settings(), capsys)
    assert saved == copies
    assert said == sentence
    assert lines[-1] == f"___MEGqc___:  {sentence}"
    assert raw.info["lowpass"] == pytest.approx(h_freq)
    assert filtered == "/tmp/FILTERED.fif"
    if len(copies) == 1:
        # Not resampled: the path the metrics read is the filtered copy's, as
        # with downsample_to_hz = False.
        assert resampled == filtered and raw.info["sfreq"] == sfreq
    else:
        assert resampled == "/tmp/FILTERED_RESAMPLED.fif" and raw.info["sfreq"] == 1000.0


def test_a_recording_below_the_rate_keeps_its_samples(capsys):
    """The data the metrics read are the filtered recording's own samples,
    the same as with downsample_to_hz = False."""
    raw, same = _raw(500.0), _raw(500.0)
    _run(raw, _settings(), capsys)
    _run(same, _settings(downsample_to_hz=False), capsys)
    assert raw.n_times == same.n_times == 4000
    assert np.array_equal(raw.get_data(), same.get_data())


@pytest.mark.parametrize("sfreq, copies, sentence", [
    (500.0, [("CROPPED", 500.0)], 'Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. '),
    (2400.0, [("CROPPED", 2400.0), ("FILTERED_RESAMPLED", 1000.0)], RESAMPLED_1000),
])
def test_without_filtering_too(capsys, sfreq, copies, sentence):
    raw = _raw(sfreq)
    (filtered, resampled, said), saved, lines = _run(raw, _settings(apply_filtering=False), capsys)
    assert saved == copies and said == sentence
    assert lines == ["___MEGqc___:  Data not filtered.", f"___MEGqc___:  {sentence}"]
    assert filtered == "/tmp/CROPPED.fif"
    assert resampled == (filtered if len(copies) == 1 else "/tmp/FILTERED_RESAMPLED.fif")


def test_the_log_says_the_filter_then_the_resampling(capsys):
    _, _, lines = _run(_raw(250.0), _settings(), capsys)
    assert lines == [
        "___MEGqc___:  High frequency for filtering is higher than Nyquist frequency. High frequency was set to "
        "Nyquist frequency: 124.0",
        "___MEGqc___:  Data filtered from 0.0 to 124.0 Hz.",
        "___MEGqc___:  Data not resampled: its sampling rate, 250 Hz, is below the 1000 Hz asked for. ",
    ]


# --------------------------------------------------------------------------- #
# A blank h_freq: no low-pass filter
# --------------------------------------------------------------------------- #
def test_a_blank_h_freq_high_passes_only(capsys):
    raw = _raw(500.0, kind="eeg")
    (filtered, resampled, said), saved, lines = _run(raw, _settings(l_freq=1.0, h_freq=None), capsys, "EEG")
    assert (raw.info["highpass"], raw.info["lowpass"]) == (1.0, 250.0)
    assert lines == ["___MEGqc___:  Data filtered from 1.0 Hz up: no low-pass filter.",
                     "___MEGqc___:  Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. "]
    assert saved == [("FILTERED", 500.0)] and resampled == filtered


def test_a_blank_h_freq_is_resampled_to_downsample_to_hz_with_no_floor(capsys):
    raw = _raw(2400.0)
    (filtered, resampled, said), saved, lines = _run(raw, _settings(l_freq=1.0, h_freq=None, downsample_to_hz=200),
                                                     capsys)
    assert saved == [("FILTERED", 2400.0), ("FILTERED_RESAMPLED", 200.0)]
    assert said == ('Data resampled to 200 Hz. ')
    assert raw.info["lowpass"] == 100.0


@pytest.mark.parametrize("l_freq", [None, 0.0], ids=["l_freq blank", "l_freq 0"])
@pytest.mark.parametrize("method", ["iir", "fir"])
def test_no_edge_at_all_leaves_the_data_as_they_are(capsys, l_freq, method):
    """MNE reads l_freq 0 as no high-pass filter; with no edge its IIR filter
    fails (KeyError 'padlen') and its FIR filter changes nothing: the data
    are not filtered, and the log says so."""
    raw = _raw(500.0)
    before = raw.get_data().copy()
    (filtered, resampled, said), saved, lines = _run(raw, _settings(l_freq=l_freq, h_freq=None, method=method),
                                                     capsys)
    assert np.array_equal(raw.get_data(), before)
    assert (raw.info["highpass"], raw.info["lowpass"]) == (0.0, 250.0)
    assert lines == ["___MEGqc___:  Data not filtered: l_freq and h_freq in [Filtering] ask for neither a high-pass "
                     "nor a low-pass filter.",
                     "___MEGqc___:  Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. "]
    assert saved == [("FILTERED", 500.0)] and resampled == filtered


def test_the_shipped_settings_say_what_a_blank_h_freq_and_downsample_to_hz_do():
    text = Path(str(SETTINGS)).read_text()
    comments = dict(re.findall(r"(?m)^# (h_freq|downsample_to_hz) \((.*)$", text))
    assert "Leave it empty for no low-pass filter" in comments["h_freq"]
    assert "A recording sampled at this rate or below it is not resampled" in comments["downsample_to_hz"]
    assert re.search(r"(?m)^h_freq = 140$", text) and re.search(r"(?m)^downsample_to_hz = 1000$", text)


# --------------------------------------------------------------------------- #
# Through the calculation's first step
# --------------------------------------------------------------------------- #
def _fif(folder: Path, sfreq: float, seconds: float = 20.0) -> str:
    rng = np.random.default_rng(0)
    names = [f"MEG{i:03d}1" for i in range(1, 9)] + ["STI101"]
    info = mne.create_info(names, sfreq, ["mag"] * 8 + ["stim"])
    data = np.vstack([1e-12 * rng.standard_normal((8, int(seconds * sfreq))), np.zeros((1, int(seconds * sfreq)))])
    data[-1, ::int(sfreq)] = 1
    path = folder / "sub-01" / "meg" / "sub-01_task-rest_meg.fif"
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.io.RawArray(data, info, verbose=False).save(path, overwrite=True, verbose=False)
    return str(path)


def _process(tmp_path, sfreq, **filtering):
    params = imq.get_all_config_params(str(SETTINGS))
    params["default"]["m_or_g_chosen"] = ["mag"]
    params["Filtering"].update(filtering)
    path = _fif(tmp_path / "ds", sfreq)
    out = tmp_path / "derivatives"
    result = imq.initial_processing(
        default_settings=params["default"], filtering_settings=dict(params["Filtering"]),
        epoching_params=params["Epoching"], file_path=path, analysis=Analysis(root=out, source=out, dataset=out.parent),
        recording=recording_from_raw(path), eeg_settings=params.get("EEG_settings"))
    written = sorted(os.path.basename(p) for p in glob.glob(str(out / ".tmp" / "*" / "*.fif")))
    return result, written


@pytest.mark.parametrize("sfreq, resampled, sentence", [
    (500.0, False, 'Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. '),
    (1200.0, True, RESAMPLED_1000),
])
def test_the_report_string_and_the_recording_the_metrics_read(tmp_path, sfreq, resampled, sentence):
    result, written = _process(tmp_path, sfreq)
    filtered_path, resampled_path, resample_str = result[4], result[5], result[-1]
    assert resample_str == f"<p>{sentence}</p>"
    assert (resampled_path != filtered_path) is resampled
    assert ("sub-01_task-rest_meg_FILTERED_RESAMPLED.fif" in written) is resampled
    data, _, _, _ = imq.load_data(resampled_path)
    assert data.info["sfreq"] == (1000.0 if resampled else sfreq)
    # The epochs and the event summary are of the filtered recording, at its own rate.
    assert result[10][0].content["sfreq"] == sfreq


def test_a_blank_h_freq_no_longer_fails_the_recording(tmp_path):
    result, written = _process(tmp_path, 500.0, h_freq=None)
    assert result[-1] == '<p>Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. </p>'
    assert written == ["sub-01_task-rest_meg_FILTERED.fif"]
