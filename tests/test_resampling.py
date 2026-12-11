"""Filtering and resampling (M3.0d): a recording is never resampled to a rate
at or above its own (most EEG is sampled at 500, 256 or 250 Hz, and the
default ``downsample_to_hz`` of 1000 used to upsample it), and a blank
``[Filtering] h_freq`` is no low-pass filter (it used to make every
recording fail). M3.0e: an h_freq lowered to a recording's Nyquist
frequency is that recording's only, and ``downsample_to_hz = 0`` skips
resampling. 3.3c2n (decision 18): the filters by kind of measure, two copies
as before: the SPECTRAL copy (PSD, the slope, muscle) high-passed only, the
AMPLITUDE copy (STD, PtP, the epochs) high-passed, low-passed and
resampled."""
import glob
import os
import re
import warnings
from unittest import mock
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.outputs import Analysis, recording_from_raw
from meg_qc.calculation import filtering as calc_filtering
from meg_qc.calculation import loading
from meg_qc.calculation import settings_reading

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
    """The shipped ``[Filtering]`` settings (apply_filtering True, l_freq 0.1,
    h_freq 140, downsample_to_hz 1000, iir), with ``changes``."""
    filtering = dict(settings_reading.get_all_config_params(str(SETTINGS))["Filtering"])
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
    paths = calc_filtering.filter_and_resample(raw, filtering, meg_system, saved)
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
    assert calc_filtering.resampling_target(sfreq, downsample, h_freq, filtered) == (target, sentence)


def test_a_rate_that_is_not_whole_is_said_as_it_is():
    assert calc_filtering.resampling_target(512.5, 1000, 140.0, True)[1] == (
        'Data not resampled: its sampling rate, 512.5 Hz, is below the 1000 Hz asked for. ')


# --------------------------------------------------------------------------- #
# Filtered and resampled recordings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sfreq, h_freq, copies, sentence", [
    (250.0, 124.0, [("SPECTRAL", 250.0), ("AMPLITUDE", 250.0)],
     'Data not resampled: its sampling rate, 250 Hz, is below the 1000 Hz asked for. '),
    (500.0, 140.0, [("SPECTRAL", 500.0), ("AMPLITUDE", 500.0)],
     'Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. '),
    (1000.0, 140.0, [("SPECTRAL", 1000.0), ("AMPLITUDE", 1000.0)],
     'Data not resampled: its sampling rate is already the 1000 Hz asked for. '),
    (1004.0, 140.0, [("SPECTRAL", 1004.0), ("AMPLITUDE_RESAMPLED", 1000.0)], RESAMPLED_1000),
    (2400.0, 140.0, [("SPECTRAL", 2400.0), ("AMPLITUDE_RESAMPLED", 1000.0)], RESAMPLED_1000),
])
def test_a_recording_is_resampled_only_to_a_lower_rate(capsys, sfreq, h_freq, copies, sentence):
    """Two copies at most, as before: the spectral one and the amplitude one
    (low-passed, and resampled when the rate is above the one asked for)."""
    raw = _raw(sfreq)
    (spectral, amplitude, said), saved, lines = _run(raw, _settings(), capsys)
    assert saved == copies
    assert said == sentence
    assert lines[-1] == f"___MEGqc___:  {sentence}"
    assert raw.info["lowpass"] == pytest.approx(h_freq) and raw.info["highpass"] == pytest.approx(0.1)
    assert spectral == "/tmp/SPECTRAL.fif"
    assert amplitude == f"/tmp/{copies[1][0]}.fif" and raw.info["sfreq"] == copies[1][1]


def test_the_spectral_copy_is_high_passed_only_and_the_amplitude_copy_low_passed_too(tmp_path):
    """Decision 18: PSD, the slope and muscle read the recording high-passed
    at l_freq and not low-passed (the 140 Hz low-pass bent the top of the
    spectrum); STD and PtP read it low-passed too."""
    raw = _raw(1000.0, seconds=20.0)
    original = raw.get_data().copy()
    saved = {}

    def save(data, step):
        saved[step] = (data.get_data().copy(), dict(data.info))
        return step

    calc_filtering.filter_and_resample(raw, _settings(), "Triux", save)
    spectral, spectral_info = saved["SPECTRAL"]
    amplitude, amplitude_info = saved["AMPLITUDE"]
    assert (spectral_info["highpass"], spectral_info["lowpass"]) == (0.1, 500.0)
    assert (amplitude_info["highpass"], amplitude_info["lowpass"]) == (0.1, 140.0)
    # Both filters with each channel mirrored at its ends (3.3c2n).
    expected = calc_filtering.mirrored_filter(original, 1000.0, 0.1, None, "iir", calc_filtering._mirror_samples(0.1, 1000.0))
    assert np.allclose(spectral, expected, rtol=0, atol=1e-20)
    low = calc_filtering.mirrored_filter(expected, 1000.0, None, 140.0, "iir", calc_filtering._mirror_samples(140.0, 1000.0))
    assert np.allclose(amplitude, low, rtol=0, atol=1e-20)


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
    (2400.0, [("CROPPED", 2400.0), ("AMPLITUDE_RESAMPLED", 1000.0)], RESAMPLED_1000),
])
def test_without_filtering_too(capsys, sfreq, copies, sentence):
    raw = _raw(sfreq)
    (filtered, resampled, said), saved, lines = _run(raw, _settings(apply_filtering=False), capsys)
    assert saved == copies and said == sentence
    assert lines == ["___MEGqc___:  Data not filtered.", f"___MEGqc___:  {sentence}"]
    assert filtered == "/tmp/CROPPED.fif"
    assert resampled == (filtered if len(copies) == 1 else "/tmp/AMPLITUDE_RESAMPLED.fif")


def test_the_log_says_the_filters_then_the_resampling(capsys):
    _, _, lines = _run(_raw(250.0), _settings(), capsys)
    assert lines == [
        "___MEGqc___:  Data high-passed at 0.1 Hz.",
        "___MEGqc___:  High frequency for filtering is higher than Nyquist frequency. High frequency was set to "
        "Nyquist frequency: 124.0",
        "___MEGqc___:  Data low-passed at 124.0 Hz.",
        "___MEGqc___:  Data not resampled: its sampling rate, 250 Hz, is below the 1000 Hz asked for. ",
    ]


# --------------------------------------------------------------------------- #
# A blank h_freq: no low-pass filter
# --------------------------------------------------------------------------- #
def test_a_blank_h_freq_high_passes_only(capsys):
    raw = _raw(500.0, kind="eeg")
    (filtered, resampled, said), saved, lines = _run(raw, _settings(l_freq=1.0, h_freq=None), capsys, "EEG")
    assert (raw.info["highpass"], raw.info["lowpass"]) == (1.0, 250.0)
    assert lines == ["___MEGqc___:  Data high-passed at 1.0 Hz.",
                     "___MEGqc___:  No low-pass filter: [Filtering] h_freq is empty.",
                     "___MEGqc___:  Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. "]
    # Neither low-passed nor resampled: one copy serves both kinds of measure.
    assert saved == [("SPECTRAL", 500.0)] and resampled == filtered


def test_a_blank_h_freq_is_resampled_to_downsample_to_hz_with_no_floor(capsys):
    raw = _raw(2400.0)
    (filtered, resampled, said), saved, lines = _run(raw, _settings(l_freq=1.0, h_freq=None, downsample_to_hz=200),
                                                     capsys)
    assert saved == [("SPECTRAL", 2400.0), ("AMPLITUDE_RESAMPLED", 200.0)]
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
    assert lines == ["___MEGqc___:  No high-pass filter: [Filtering] l_freq is 0, so the slow drift stays in the data.",
                     "___MEGqc___:  No low-pass filter: [Filtering] h_freq is empty.",
                     "___MEGqc___:  Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. "]
    assert saved == [("SPECTRAL", 500.0)] and resampled == filtered


def test_the_shipped_settings_say_what_a_blank_h_freq_and_downsample_to_hz_do():
    text = Path(str(SETTINGS)).read_text()
    comments = dict(re.findall(r"(?m)^# (h_freq|downsample_to_hz) \((.*)$", text))
    assert "Leave it empty for no low-pass filter" in comments["h_freq"]
    assert "A recording sampled at this rate or below it is not resampled" in comments["downsample_to_hz"]
    # M3.0e: 0 skips resampling, as False does.
    assert "set to False or 0 to avoid downsampling" in comments["downsample_to_hz"]
    # M3.1c item 4: the reader refuses a decimal value ("int or float" said it took one).
    assert comments["downsample_to_hz"].startswith("a whole number of hertz, or False to skip resampling) - ")
    assert "float" not in comments["downsample_to_hz"]
    assert re.search(r"(?m)^h_freq = 140$", text) and re.search(r"(?m)^downsample_to_hz = 1000$", text)


# --------------------------------------------------------------------------- #
# Through the calculation's first step
# --------------------------------------------------------------------------- #
def _fif(folder: Path, sfreq: float, seconds: float = 20.0, sub: str = "01") -> str:
    rng = np.random.default_rng(0)
    names = [f"MEG{i:03d}1" for i in range(1, 9)] + ["STI101"]
    info = mne.create_info(names, sfreq, ["mag"] * 8 + ["stim"])
    data = np.vstack([1e-12 * rng.standard_normal((8, int(seconds * sfreq))), np.zeros((1, int(seconds * sfreq)))])
    data[-1, ::int(sfreq)] = 1
    path = folder / f"sub-{sub}" / "meg" / f"sub-{sub}_task-rest_meg.fif"
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.io.RawArray(data, info, verbose=False).save(path, overwrite=True, verbose=False)
    return str(path)


def _process(tmp_path, sfreq, **filtering):
    params = settings_reading.get_all_config_params(str(SETTINGS))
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
    filtered_path, resampled_path, resample_str = result[4], result[5], result[17]
    assert resample_str == f"<p>{sentence}</p>"
    assert resampled_path != filtered_path
    assert written == sorted(["sub-01_task-rest_meg_SPECTRAL.fif",
                              f"sub-01_task-rest_meg_AMPLITUDE{'_RESAMPLED' if resampled else ''}.fif"])
    data, _, _, _ = loading.load_data(resampled_path)
    assert data.info["sfreq"] == (1000.0 if resampled else sfreq)
    # The epochs and the event summary are of the amplitude copy (3.3c2n:
    # the epochs are cut from it), at its rate.
    assert result[10][0].content["sfreq"] == (1000.0 if resampled else sfreq)


def test_a_blank_h_freq_no_longer_fails_the_recording(tmp_path):
    result, written = _process(tmp_path, 500.0, h_freq=None)
    assert result[17] == '<p>Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for. </p>'
    assert written == ["sub-01_task-rest_meg_SPECTRAL.fif"]


# --------------------------------------------------------------------------- #
# M3.0e: a lowered edge is the recording's own
# --------------------------------------------------------------------------- #
def test_the_edge_lowered_to_the_nyquist_frequency_leaves_the_settings_as_they_are(capsys):
    """The 250 Hz recording is filtered at 124 Hz, said and not resampled,
    as before; the settings still ask for 140 Hz (the lowered edge was
    written into them)."""
    filtering = _settings()
    before = dict(filtering)
    raw = _raw(250.0)
    (filtered, resampled, said), saved, lines = _run(raw, filtering, capsys)
    assert filtering == before and filtering["h_freq"] == 140.0
    assert raw.info["lowpass"] == 124.0 and saved == [("SPECTRAL", 250.0), ("AMPLITUDE", 250.0)]
    assert lines == [
        "___MEGqc___:  Data high-passed at 0.1 Hz.",
        "___MEGqc___:  High frequency for filtering is higher than Nyquist frequency. High frequency was set to "
        "Nyquist frequency: 124.0",
        "___MEGqc___:  Data low-passed at 124.0 Hz.",
        "___MEGqc___:  Data not resampled: its sampling rate, 250 Hz, is below the 1000 Hz asked for. ",
    ]
    # The next recording, with the same settings, gets the settings' edge.
    raw = _raw(1000.0)
    _, _, lines = _run(raw, filtering, capsys)
    assert raw.info["lowpass"] == 140.0 and lines[1] == "___MEGqc___:  Data low-passed at 140.0 Hz."


def _two_rates(folder: Path) -> Path:
    """A BIDS dataset of sub-01 sampled at 250 Hz and sub-02 at 1000 Hz."""
    folder.mkdir()
    (folder / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    for sub, sfreq in (("01", 250.0), ("02", 1000.0)):
        _fif(folder, sfreq, seconds=10.0, sub=sub)
    return folder


def _std_only(tmp_path) -> Path:
    text = Path(str(SETTINGS)).read_text()
    for key in ("PSD", "PTP_manual", "ECG", "EOG", "Head", "Muscle"):
        text = re.sub(rf"(?m)^{key}\s*=.*$", f"{key} = False", text)
    path = tmp_path / "settings.ini"
    path.write_text(text)
    return path


def test_with_one_job_a_recording_after_a_low_rate_one_is_filtered_at_the_settings_h_freq(tmp_path):
    """One job computes every recording in one process with one settings
    dict (also when the memory guard lowers the jobs to one): after a 250 Hz
    recording, every later one was filtered at 124 Hz."""
    from meg_qc.calculation import meg_qc_pipeline as pipe
    ds = _two_rates(tmp_path / "ds")
    internal = files("meg_qc") / "settings" / "settings_internal.ini"
    pipe.make_derivative_meg_qc(str(_std_only(tmp_path)), str(internal), str(ds), n_jobs=1, memory_guard=False)
    (run_log,) = (ds / "derivatives" / "MEEGqc" / "logs").glob("*_calculation.log")
    logs = {sub: (run_log.with_suffix("") / f"sub-{sub}_task-rest_meg.log").read_text() for sub in ("01", "02")}
    # One process, sub-01 first.
    assert len({re.search(r"process (\d+)", text).group(1) for text in logs.values()}) == 1
    order = run_log.read_text()
    assert order.index("sub-01_task-rest_meg  Processing file") < order.index("sub-02_task-rest_meg  Processing file")
    said = {sub: [line.split("_task-rest_meg  ", 1)[1].strip() for line in text.splitlines()
                  if "Nyquist" in line or "-passed at" in line or "resampled" in line]
            for sub, text in logs.items()}
    assert said == {
        "01": ["Data high-passed at 0.1 Hz.",
               "High frequency for filtering is higher than Nyquist frequency. High frequency was set to Nyquist "
               "frequency: 124.0", "Data low-passed at 124.0 Hz.",
               "Data not resampled: its sampling rate, 250 Hz, is below the 1000 Hz asked for."],
        "02": ["Data high-passed at 0.1 Hz.", "Data low-passed at 140.0 Hz.",
               "Data not resampled: its sampling rate is already the 1000 Hz asked for."],
    }


# --------------------------------------------------------------------------- #
# M3.0e: downsample_to_hz = 0 is False
# --------------------------------------------------------------------------- #
def _read(tmp_path, value) -> dict:
    """``[Filtering]`` of the shipped settings with ``downsample_to_hz = value``, as the reader reads it."""
    text = re.sub(r"(?m)^downsample_to_hz = .*$", f"downsample_to_hz = {value}", Path(str(SETTINGS)).read_text())
    path = tmp_path / "settings.ini"
    path.write_text(text)
    return settings_reading.get_all_config_params(str(path))["Filtering"]


@pytest.mark.parametrize("value, read, target, copies, sentence", [
    ("0", False, None, [("SPECTRAL", 2400.0), ("AMPLITUDE", 2400.0)], NOT_RESAMPLED),
    ("False", False, None, [("SPECTRAL", 2400.0), ("AMPLITUDE", 2400.0)], NOT_RESAMPLED),
    ("500", 500, 700.0, [("SPECTRAL", 2400.0), ("AMPLITUDE_RESAMPLED", 700.0)], FIVE_TIMES),
    ("1000", 1000, 1000, [("SPECTRAL", 2400.0), ("AMPLITUDE_RESAMPLED", 1000.0)], RESAMPLED_1000),
])
def test_downsample_to_hz_through_the_reader_and_the_resampling(tmp_path, capsys, value, read, target, copies,
                                                                 sentence):
    """0 skips resampling, as False does (it resampled to five times h_freq,
    and without filtering or a low-pass edge asked MNE for 0 Hz)."""
    filtering = _read(tmp_path, value)
    assert filtering["downsample_to_hz"] == read and type(filtering["downsample_to_hz"]) is type(read)
    assert calc_filtering.resampling_target(2400.0, filtering["downsample_to_hz"], 140.0, True) == (target, sentence)
    raw = _raw(2400.0)
    (filtered, resampled, said), saved, lines = _run(raw, filtering, capsys)
    assert saved == copies and said == sentence and lines[-1] == f"___MEGqc___:  {sentence}"
    assert raw.info["sfreq"] == (target or 2400.0)


@pytest.mark.parametrize("filtering", [dict(apply_filtering=False), dict(h_freq=None, l_freq=1.0)],
                         ids=["not filtered", "no low-pass edge"])
def test_downsample_to_hz_0_never_asks_for_0_hz(tmp_path, capsys, filtering):
    settings = _read(tmp_path, "0")
    settings.update(filtering)
    raw = _raw(2400.0)
    (_, resampled, said), saved, _ = _run(raw, settings, capsys)
    assert said == NOT_RESAMPLED and raw.info["sfreq"] == 2400.0 and len(saved) == 1


def test_a_negative_downsample_to_hz_stops_with_a_sentence(tmp_path):
    with pytest.raises(settings_reading.SettingError) as caught:
        _read(tmp_path, "-1000")
    assert str(caught.value) == ("[Filtering] downsample_to_hz = -1000: it must be a whole number of hertz (1000, "
                                 "for example), or False to skip resampling")


def test_a_settings_file_without_downsample_to_hz_stops_before_any_recording(tmp_path):
    """M3.1c item 3: without the key the reader read None, and every
    recording then failed with a TypeError at the resampling. It is a
    SettingError naming the key, as for the section's other keys, raised
    where the settings are read: the calculation stops before any recording
    and writes nothing."""
    from meg_qc.calculation.meg_qc_pipeline import make_derivative_meg_qc
    text = Path(str(SETTINGS)).read_text()
    path = tmp_path / "settings.ini"
    path.write_text(re.sub(r"(?m)^downsample_to_hz = .*\n", "", text))
    assert "downsample_to_hz =" in text and "downsample_to_hz =" not in path.read_text()
    with pytest.raises(settings_reading.SettingError) as caught:
        settings_reading.get_all_config_params(str(path))
    assert str(caught.value) == "[Filtering] downsample_to_hz is missing"
    dataset = tmp_path / "ds"
    (dataset / "sub-01" / "meg").mkdir(parents=True)
    (dataset / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.9.0"}')
    _raw(1000.0).save(dataset / "sub-01" / "meg" / "sub-01_task-rest_meg.fif", verbose=False)
    with pytest.raises(ValueError) as stopped:
        make_derivative_meg_qc(str(path), str(files("meg_qc") / "settings" / "settings_internal.ini"), str(dataset))
    assert str(stopped.value) == (f"The settings file {path} could not be read: [Filtering] downsample_to_hz is "
                                  "missing.")
    assert not (dataset / "derivatives").exists(), "stopped before any recording, nothing written"


def test_the_spectral_measures_are_told_their_copy_has_no_low_pass():
    """3.3c2n: the aperiodic slope leaves out the bins a filter of the copy
    it reads changes: the spectral copy's filter is the high-pass alone, and
    the pipeline hands the PSD that, not [Filtering] itself."""
    import inspect
    from meg_qc.calculation import meg_qc_pipeline as pipe
    from meg_qc.calculation.metrics import aperiodic
    spectral = calc_filtering.spectral_filtering(_settings())
    assert spectral["h_freq"] is None and spectral["l_freq"] == 0.1 and _settings()["h_freq"] == 140.0
    assert "filtering=spectral_filtering(run.all_qc_params['Filtering'])" in inspect.getsource(pipe._psd_of)
    freqs = np.arange(0.25, 140.25, 0.25)
    keep, said = aperiodic.filter_response(freqs, 1000.0, spectral)
    assert keep[freqs >= 0.5].all() and "low-pass" not in said
    keep, said = aperiodic.filter_response(freqs, 1000.0, _settings())
    assert not keep[freqs > 100].all()           # the 140 Hz low-pass would have left bins out


def _pulses(tmp_path, width: int, sfreq: float = 2400.0, seconds: float = 20.0) -> str:
    """A MEG recording at ``sfreq`` whose stimulus channel holds a pulse of
    ``width`` samples every second."""
    rng = np.random.default_rng(0)
    n = int(seconds * sfreq)
    data = np.vstack([1e-12 * rng.standard_normal((8, n)), np.zeros((1, n))])
    for k in range(1, int(seconds) - 1):
        data[-1, int(k * sfreq):int(k * sfreq) + width] = 5
    info = mne.create_info([f"MEG{i:03d}1" for i in range(1, 9)] + ["STI101"], sfreq, ["mag"] * 8 + ["stim"])
    path = tmp_path / "ds" / "sub-01" / "meg" / "sub-01_task-rest_meg.fif"
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.io.RawArray(data, info, verbose=False).save(path, overwrite=True, verbose=False)
    return str(path)


def _epoched(tmp_path, path):
    params = settings_reading.get_all_config_params(str(SETTINGS))
    params["default"]["m_or_g_chosen"] = ["mag"]
    out = tmp_path / "derivatives"
    result = imq.initial_processing(
        default_settings=params["default"], filtering_settings=dict(params["Filtering"]),
        epoching_params=params["Epoching"], file_path=path, analysis=Analysis(root=out, source=out, dataset=out.parent),
        recording=recording_from_raw(path), eeg_settings=params.get("EEG_settings"))
    return result[10][0].content


def test_events_are_found_at_the_recording_s_own_rate_not_on_a_resampled_stimulus_channel(tmp_path):
    """3.3c2n: the epochs are cut from the resampled amplitude copy, but its
    events are found on the stimulus channel as recorded. Pulses of 1.25 ms
    are shorter than event_dur (2 ms) at 2400 Hz and are no events; the
    resampling to 1000 Hz widens them to 2 ms, and found there they would
    make 18 events (ds000246's UPPT001: 0 events as recorded, 217 resampled)."""
    summary = _epoched(tmp_path, _pulses(tmp_path, width=3))
    assert summary["sfreq"] == 1000.0
    assert summary["event_summary"]["source"] == "fixed_length"


def test_events_found_as_recorded_keep_their_times_on_the_resampled_copy(tmp_path):
    summary = _epoched(tmp_path, _pulses(tmp_path, width=48))
    assert summary["event_summary"]["source"] == "find_events"
    assert np.allclose(summary["epoch_onset_times_s"], np.arange(1, 19), atol=1e-3)


def _with_pulses(sfreq: float = 2400.0, seconds: float = 8.0):
    """Four magnetometers and a stimulus channel of events a resampling to
    1,000 Hz changes (four samples of 1, then one of 2, every 1,000 samples:
    38 events, 32 at 1,000 Hz: six of the 2s lost)."""
    raw = _raw(sfreq, seconds)
    stim = np.zeros((1, raw.n_times))
    for start in range(200, raw.n_times - 200, 1000):
        stim[0, start:start + 4], stim[0, start + 4] = 1.0, 2.0
    raw.add_channels([mne.io.RawArray(stim, mne.create_info(["STI101"], sfreq, "stim"), verbose=False)],
                     force_update_info=True)
    return raw


def test_the_amplitude_copy_is_resampled_without_mne_s_note_on_its_stimulus_channels(capsys):
    """C3.7: MNE warns when the events it finds on the stimulus channels
    change with a resampling; MEEGqc finds no event on the resampled
    amplitude copy (the epochs' events are found at the recording's own
    rate), so that one note is left out at that call, and no other."""
    with mne.utils.use_log_level("WARNING"), pytest.warns(RuntimeWarning, match=calc_filtering.STIM_RESAMPLED):
        _with_pulses().resample(1000.0)
    raw = _with_pulses()
    # Recorded, not raised: MNE issues this note inside a try that ignores every exception.
    with mne.utils.use_log_level("WARNING"), warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        _run(raw, _settings(apply_filtering=False), capsys)
    assert raw.info["sfreq"] == 1000.0 and [str(w.message) for w in said] == []
    with pytest.warns(RuntimeWarning, match="another note"), mock.patch.object(
            raw, "resample", lambda sfreq: mne.utils.warn("another note")):
        calc_filtering._resampled(raw, 500.0)
    with pytest.warns(UserWarning, match="Resampling of the stim"), mock.patch.object(     # MNE's category only
            raw, "resample", lambda sfreq: warnings.warn(calc_filtering.STIM_RESAMPLED, UserWarning)):
        calc_filtering._resampled(raw, 500.0)


def test_the_epochs_events_are_those_found_at_the_recording_s_own_rate():
    """The events the epochs are cut at are found on the recording at its own
    rate (38 here) and carried to the resampled copy's samples by their
    times, whatever the copy's stimulus channel holds (32 events)."""
    own, resampled = _with_pulses(), _with_pulses()
    with mne.utils.use_log_level("ERROR"):
        calc_filtering._resampled(resampled, 1000.0)
        found = imq._found_events(resampled, own, ["STI101"], 0.0)
        expected = mne.find_events(own, stim_channel=["STI101"], min_duration=0.0, uint_cast=True)
        assert len(mne.find_events(resampled, stim_channel=["STI101"], shortest_event=1)) == 32
    assert len(found) == len(expected) == 38
    np.testing.assert_array_equal(found[:, 0], np.round((expected[:, 0] - own.first_samp) / 2.4).astype(int))
    np.testing.assert_array_equal(found[:, 2], expected[:, 2])
