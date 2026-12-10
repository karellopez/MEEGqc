"""Peak-to-peak amplitude (PtP manual): one implementation of the documented
rule. Peaks are the samples that stand out from the signal around them by the
threshold, whatever the signal's offset from zero; each positive peak is
paired with the nearest negative one. Up to 1.2.0 the default (numba,
``numba_version = True``) measured the threshold from zero, so a channel away
from zero got 0.0 and other channels other values.
"""
import contextlib
import io
import re
from pathlib import Path

import mne
import numpy as np
import pytest
from scipy.signal import find_peaks

import meg_qc
from meg_qc.calculation.metrics import Peaks_manual_meg_qc as ptp
from meg_qc.calculation import loading
from meg_qc.calculation import settings_reading as calc_settings_reading

SFREQ = 1000.0
REPO = Path(__file__).resolve().parents[1]


def reference(x, sfreq=SFREQ, lvl=10.0, dist=20.0):
    """The rule for one stretch, one peak at a time (the module's original
    loop: find_peaks on the signal and on its inverse, argmin pairing)."""
    thresh = (np.nanmax(x) - np.nanmin(x)) / lvl
    pos = find_peaks(x, prominence=thresh)[0]
    neg = find_peaks(-x, prominence=thresh)[0]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    pairs = []
    for p in pos:
        k = np.abs(neg - p).argmin()
        if abs(neg[k] - p) <= dist * sfreq / 2:
            pairs.append(x[p] - x[neg[k]])
    if not pairs:
        return x[pos].max() - x[neg].min()
    return np.mean(np.array(pairs))


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        result = function(*args, **kwargs)
    return result, out.getvalue()


def raw_of(rows, ch_type="eeg"):
    info = mne.create_info([f"C{i:03d}" for i in range(len(rows))], SFREQ, ch_type)
    return mne.io.RawArray(np.asarray(rows, dtype=float), info, verbose="ERROR")


def epochs_of(data, ch_type="eeg"):
    info = mne.create_info([f"C{i:03d}" for i in range(data.shape[1])], SFREQ, ch_type)
    return mne.EpochsArray(np.asarray(data, dtype=float), info, verbose="ERROR")


def sine(amplitude, offset, seconds=10.0, freq=10.0):
    """A sine whose samples hit its crests and troughs exactly (10 Hz at 1 kHz)."""
    t = np.arange(int(seconds * SFREQ)) / SFREQ
    return offset + amplitude * np.sin(2 * np.pi * freq * t)


@pytest.mark.parametrize("offset", [0.0, 1000.0, -1000.0], ids=["zero", "positive only", "negative only"])
@pytest.mark.parametrize("ch_type, amplitude", [("eeg", 20e-6), ("mag", 1e-12), ("grad", 5e-11)])
def test_a_sine_away_from_zero_gets_its_peak_to_peak(offset, ch_type, amplitude):
    """The case the numba version got 0.0: a signal entirely above (or below)
    zero has no samples below minus the threshold."""
    x = sine(amplitude, offset * amplitude)
    raw = raw_of([x, x * 0.5], ch_type)
    values, _ = quiet(ptp.get_ptp_all_data, raw, raw.ch_names, SFREQ, 10.0, 20.0)
    assert values["C000"] == pytest.approx(2 * amplitude, rel=1e-9)
    assert values["C001"] == pytest.approx(amplitude, rel=1e-9)
    epochs = epochs_of(x.reshape(5, 1, -1), ch_type)
    table, _ = quiet(ptp.get_ptp_epochs, epochs.ch_names, epochs, SFREQ, 10.0, 20.0)
    assert table.shape == (1, 5)
    assert np.allclose(table.values, 2 * amplitude, rtol=1e-9, atol=0)


def test_a_flat_channel_gets_zero():
    raw = raw_of([np.full(5000, 3e-5), sine(1e-5, 0.0, seconds=5.0)])
    values, _ = quiet(ptp.get_ptp_all_data, raw, raw.ch_names, SFREQ, 10.0, 20.0)
    assert values["C000"] == 0.0 and isinstance(values["C000"], float)
    assert values["C001"] == pytest.approx(2e-5, rel=1e-9)


def test_a_single_spike_has_no_negative_peak_and_gets_zero():
    x = np.full(5000, 7e-6)
    x[2500] += 1e-4
    amplitudes, _ = ptp.peak_to_peak_amplitudes(x[None], SFREQ, 10.0, 20.0)
    assert amplitudes[0] == 0.0


def test_a_spike_and_a_dip_are_a_pair():
    x = np.full(5000, 7e-6)
    x[2500] += 3e-5
    x[2550] -= 2e-5
    amplitudes, _ = ptp.peak_to_peak_amplitudes(x[None], SFREQ, 10.0, 20.0)
    assert amplitudes[0] == pytest.approx(5e-5, rel=1e-12)


def test_the_earlier_negative_peak_is_taken_when_two_are_equally_near():
    x = np.zeros(1000)
    x[500] = 10.0
    x[400], x[600] = -2.0, -6.0  # 100 samples either side
    amplitudes, _ = ptp.peak_to_peak_amplitudes(x[None], SFREQ, 10.0, 20.0)
    assert amplitudes[0] == 12.0
    assert amplitudes[0] == reference(x)


def test_a_peak_whose_low_is_thousands_of_local_maxima_away():
    """The peak at 5 stands out by 15: its low on the left (-10) lies behind
    3000 small waves, and the search for it must reach that far."""
    waves = 0.1 * np.sin(2 * np.pi * np.arange(3000 * 20) / 20)
    x = np.concatenate(([0.0, -10.0], waves, [5.0, -12.0, 0.0]))
    amplitudes, _ = ptp.peak_to_peak_amplitudes(x[None], SFREQ, 2.0, 20.0)
    assert amplitudes[0] == 17.0 == reference(x, lvl=2.0)


def test_without_a_pair_within_the_distance_the_highest_minus_the_lowest_peak():
    x = np.zeros(10000)
    x[1000], x[9000] = 5.0, -4.0  # 8 s apart
    rows = np.stack([x, 0.5 * x, np.zeros(10000)])
    amplitudes, unpaired = ptp.peak_to_peak_amplitudes(rows, SFREQ, 10.0, 1.0)
    assert list(amplitudes) == [9.0, 4.5, 0.0] and unpaired == 2
    assert [reference(row, dist=1.0) for row in rows] == [9.0, 4.5, 0.0]
    # Within 10 s they are a pair.
    amplitudes, unpaired = ptp.peak_to_peak_amplitudes(rows, SFREQ, 10.0, 20.0)
    assert list(amplitudes) == [9.0, 4.5, 0.0] and unpaired == 0
    raw = raw_of(rows)
    _, out = quiet(ptp.get_ptp_all_data, raw, raw.ch_names, SFREQ, 10.0, 1.0)
    assert out.count("Peak-to-peak") == 1
    assert "in 2 of 3 channels no negative peak is within 0.5 s of a positive one" in out
    _, out = quiet(ptp.get_ptp_all_data, raw, raw.ch_names, SFREQ, 10.0, 20.0)
    assert "Peak-to-peak" not in out


def test_samples_that_are_not_a_number_are_left_out():
    """NaN is left out of the threshold and ends a peak's surroundings, as in
    find_peaks; also in the first sample, which Python's max() read as NaN."""
    rng = np.random.default_rng(3)
    rows = np.cumsum(rng.standard_normal((4, 3000)), axis=1)
    rows[0, 1200:1210] = np.nan
    rows[1, 0] = np.nan
    rows[2, :] = np.nan
    amplitudes, _ = ptp.peak_to_peak_amplitudes(rows, SFREQ, 10.0, 20.0)
    assert amplitudes[0] == reference(rows[0]) and amplitudes[0] > 0
    assert amplitudes[1] == reference(rows[1]) and amplitudes[1] > 0
    assert amplitudes[2] == 0.0
    assert amplitudes[3] == reference(rows[3])


KINDS = ["noise", "drift", "steps", "sines"]


def _signals(rng, kind, n_rows, n_times):
    if kind == "noise":
        return rng.standard_normal((n_rows, n_times)) * 1e-12
    if kind == "drift":
        return np.cumsum(rng.standard_normal((n_rows, n_times)), axis=1) * 1e-6 + 4e-3
    if kind == "steps":  # equal values: ties and plateaus
        return np.round(np.cumsum(rng.standard_normal((n_rows, n_times)), axis=1) / 3)
    t = np.arange(n_times) / SFREQ
    return (np.sin(2 * np.pi * rng.uniform(1, 30, (n_rows, 1)) * t) + 0.2 * rng.standard_normal((n_rows, n_times))
            + rng.uniform(-50, 50, (n_rows, 1)))


@pytest.mark.parametrize("block", [64, 5000, ptp.BLOCK_SAMPLES])
@pytest.mark.parametrize("kind", KINDS)
def test_every_value_equals_one_stretch_at_a_time(monkeypatch, block, kind):
    """To the last digit, however the stretches are put end to end."""
    monkeypatch.setattr(ptp, "BLOCK_SAMPLES", block)
    rng = np.random.default_rng([block, KINDS.index(kind)])
    for n_times, dist in ((7, 20.0), (1201, 20.0), (1201, 0.004), (20000, 20.0), (20000, 0.05)):
        rows = _signals(rng, kind, 9, n_times)
        (amplitudes, _), _ = quiet(ptp.peak_to_peak_amplitudes, rows, SFREQ, 10.0, dist)
        expected = np.array([reference(row, dist=dist) for row in rows])
        assert np.array_equal(amplitudes, expected), (n_times, dist)


def test_the_epochs_table_equals_each_epoch_and_channel_alone(monkeypatch):
    monkeypatch.setattr(ptp, "BLOCK_SAMPLES", 3000)  # several parts of the epochs
    rng = np.random.default_rng(5)
    data = np.cumsum(rng.standard_normal((13, 6, 600)), axis=2) * 1e-6 + rng.uniform(-1e-3, 1e-3, (1, 6, 1))
    epochs = epochs_of(data)
    table, _ = quiet(ptp.get_ptp_epochs, epochs.ch_names, epochs, SFREQ, 10.0, 20.0)
    assert list(table.index) == epochs.ch_names and list(table.columns) == list(range(13))
    expected = np.array([[reference(data[e, c]) for e in range(13)] for c in range(6)])
    assert np.array_equal(table.values, expected)


def test_the_settings_have_no_numba_version_and_an_old_file_is_told(tmp_path, capsys):
    from meg_qc.calculation.settings_reading import get_all_config_params
    text = (Path(meg_qc.__file__).parent / "settings" / "settings.ini").read_text()
    assert "numba" not in text.lower()
    old = tmp_path / "settings.ini"
    old.write_text(text.replace("[PTP_manual]\n", "[PTP_manual]\nnumba_version = True\n"))
    params = get_all_config_params(str(old))
    out = capsys.readouterr().out
    assert "These settings are not used by this MEEGqc and are ignored: [PTP_manual] numba_version." in out
    assert out.count("numba_version") == 1
    assert "numba_version" not in params["PTP_manual"]


def test_every_setting_s_comment_names_its_key_and_the_ptp_ones_state_the_method():
    """A ``# <key> (type) - ...`` comment stands above that key (the PtP
    threshold's named ``thresh_lvl``), and the two PtP comments say what the
    module computes (its docstring: the threshold, the pair distance)."""
    lines = (Path(meg_qc.__file__).parent / "settings" / "settings.ini").read_text(encoding="utf-8").splitlines()
    named = {}
    for i, line in enumerate(lines):
        found = re.match(r"#\s*(\w+)\s*\(", line)
        if not found:
            continue
        below = next(other for other in lines[i + 1:] if other.strip() and not other.startswith("#"))
        assert below.split("=")[0].strip() == found.group(1), (i + 1, line)
        named[found.group(1)] = line
    method = " ".join((ptp.__doc__ or "").split()).replace("``", "")
    assert "(largest value - smallest value) / ptp_thresh_lvl" in method
    assert "(largest value - smallest value) / ptp_thresh_lvl" in named["ptp_thresh_lvl"]
    assert "max_pair_dist_sec / 2" in method and "max_pair_dist_sec / 2" in named["max_pair_dist_sec"]
    assert "hard code" not in named["max_pair_dist_sec"] and " eaks " not in named["ptp_thresh_lvl"]


def test_meegqc_needs_no_numba():
    pyproject = (REPO / "pyproject.toml").read_text()
    assert not re.search(r'^\s*"numba', pyproject, re.M)
    imports = [path for path in (REPO / "meg_qc").rglob("*.py")
               if re.search(r"^\s*(import|from)\s+numba\b", path.read_text(encoding="utf-8"), re.M)]
    assert imports == []
    # Nor caps the testbench numba's threads (an inert NUMBA_NUM_THREADS).
    assert "numba" not in (REPO / "tests" / "testbench" / "testbench.py").read_text(encoding="utf-8").lower()


def test_epochs_pair_peaks_at_their_own_rate(tmp_path):
    """M3.0e: each of the epochs and the whole recording pairs its peaks
    within ``max_pair_dist_sec / 2`` at its own rate. 3.3c2n (decision 18):
    the epochs are cut from the amplitude copy the whole-recording values
    read, low-passed and resampled (1000 Hz here; the recording 2400 Hz),
    no longer from the filtered recording at its own rate. Without effect at
    the default 20 s, longer than any epoch."""
    from meg_qc.calculation import initial_meg_qc as imq
    from meg_qc.outputs import Analysis, recording_from_raw
    rate, seconds = 2400.0, 20.0
    rng = np.random.default_rng(0)
    info = mne.create_info([f"MEG{i:03d}1" for i in range(1, 9)] + ["STI101"], rate, ["mag"] * 8 + ["stim"])
    data = np.vstack([1e-12 * rng.standard_normal((8, int(seconds * rate))), np.zeros((1, int(seconds * rate)))])
    data[-1, ::int(rate)] = 1
    path = tmp_path / "ds" / "sub-01" / "meg" / "sub-01_task-rest_meg.fif"
    path.parent.mkdir(parents=True)
    mne.io.RawArray(data, info, verbose=False).save(path, verbose=False)
    params = calc_settings_reading.get_all_config_params(str(REPO / "meg_qc" / "settings" / "settings.ini"))
    params["default"]["m_or_g_chosen"] = ["mag"]
    out = tmp_path / "derivatives"
    (_, epochs, chs_by_lobe, channels, _, resampled_path, *_), _ = quiet(
        imq.initial_processing, default_settings=params["default"], filtering_settings=params["Filtering"],
        epoching_params=params["Epoching"], file_path=str(path), analysis=Analysis(root=out, source=out,
                                                                                   dataset=out.parent),
        recording=recording_from_raw(str(path)), eeg_settings=params.get("EEG_settings"))
    whole_recording = loading.load_data(resampled_path)[0]
    assert (epochs["mag"].info["sfreq"], whole_recording.info["sfreq"]) == (1000.0, 1000.0)
    settings = dict(params["PTP_manual"], max_pair_dist_sec=0.01)
    lvl, names = settings["ptp_thresh_lvl"], channels["mag"]
    (derivs, _, _), _ = quiet(ptp.PP_manual_meg_qc, settings, channels, chs_by_lobe, epochs, resampled_path, ["mag"])
    (table,) = [d.content.set_index("Name") for d in derivs if d.name.startswith("PtPsManual")]
    per_epoch = table.loc[names, [f"PtP epoch_{e}" for e in range(len(epochs["mag"]))]].to_numpy(dtype=float)
    own_rate, _ = quiet(ptp.get_ptp_epochs, names, epochs["mag"], 1000.0, lvl, 0.01)
    recorded_rate, _ = quiet(ptp.get_ptp_epochs, names, epochs["mag"], 2400.0, lvl, 0.01)
    assert np.array_equal(per_epoch, own_rate.values)
    assert not np.array_equal(own_rate.values, recorded_rate.values)  # the test can tell them apart
    whole, _ = quiet(ptp.get_ptp_all_data, whole_recording, names, 1000.0, lvl, 0.01)
    assert np.array_equal(table.loc[names, "PtP all"].to_numpy(dtype=float), [whole[name] for name in names])


def test_the_metric_s_docstring_names_the_parameters_it_takes():
    """M3.1c item 5: the docstring described a ``data : mne.io.Raw``
    parameter the function takes as ``data_path``."""
    import inspect
    doc = inspect.getdoc(ptp.PP_manual_meg_qc)
    parameters = doc.split("Parameters:", 1)[1].split("Returns:", 1)[0]
    named = re.findall(r"(?m)^(\w+) : ", parameters)
    assert named == list(inspect.signature(ptp.PP_manual_meg_qc).parameters)
