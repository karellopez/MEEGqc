"""Drift, a measure of its own (step 3.3c2n, decision 18): the slow part of
every channel below ``[Drift] freq_max``, its size, range and trend, the
channels that drift, and the identity that makes it the part the high-pass
takes away: the new STD squared plus the drift squared is the STD without
the high-pass, squared."""
import numpy as np
import pytest

from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.calculation.metrics import drift_meg_qc as D
from meg_qc.calculation.objects import QC_channel
from meg_qc.outputs import columns
from meg_qc.calculation import settings_reading

mne = pytest.importorskip("mne")

SFREQ = 250.0


def _raw(seconds=300.0, seed=0, slow=None):
    rng = np.random.default_rng(seed)
    n = int(seconds * SFREQ)
    t = np.arange(n) / SFREQ
    data = rng.normal(0, 5e-6, (4, n))
    data[0] += 40e-6 * np.sin(2 * np.pi * 0.01 * t)          # a slow wave, 100 s period
    data[1] += 20e-6 * t / 60.0                               # a ramp: 20 uV per minute
    data[3] += 1e-3                                           # an offset: no drift
    if slow is not None:
        data += slow
    return mne.io.RawArray(data, mne.create_info(["A", "B", "C", "D"], SFREQ, "eeg"), verbose=False)


def _lobes(names):
    channels = [QC_channel(name=n, type="eeg", lobe="Central", lobe_color="#8c564b", system="EEG",
                           loc=[0.0, 0.0, 0.1]) for n in names]
    return {"eeg": {"Central": channels}}


def _drift(raw, **params):
    names = raw.ch_names
    return D.DRIFT_meg_qc({**D.DEFAULTS, **params}, {"eeg": names}, _lobes(names), raw, ["eeg"], high_pass=0.1)


def test_the_block_means_are_whole_seconds_and_need_no_copy():
    raw = _raw(seconds=10.5)
    means, seconds = D.block_means(raw, ["A", "C"])
    assert means.shape == (2, 10) and seconds == 1.0
    data = raw.get_data()
    assert np.allclose(means[1], data[2, :2500].reshape(10, 250).mean(axis=1))


def test_size_range_and_trend_against_an_independent_computation():
    raw = _raw()
    derivs, simple, note = _drift(raw)
    table = derivs[0].content.set_index("Name")
    # Independent: scipy's Butterworth, zero phase, on the one-second means.
    from scipy.signal import butter, sosfiltfilt
    data = raw.get_data()
    means = data[:, :300 * 250].reshape(4, 300, 250).mean(axis=2)
    slow = sosfiltfilt(butter(4, 0.1, fs=1.0, output="sos"), means, axis=1, padtype="odd",
                       padlen=min(means.shape[1] - 1, 3 * 13))
    assert np.allclose(table["Drift"].to_numpy()[[0, 1, 3]], slow[[0, 1, 3]].std(axis=1), rtol=0.02)
    # The slow wave of 40 uV: a standard deviation of 40 / sqrt(2) uV.
    assert table.loc["A", "Drift"] == pytest.approx(40e-6 / np.sqrt(2), rel=0.03)
    # The ramp: 20 uV per minute, 100 uV over the five minutes.
    assert table.loc["B", "Drift trend"] == pytest.approx(20e-6, rel=0.02)
    assert table.loc["B", "Drift range"] == pytest.approx(100e-6, rel=0.05)
    assert table.loc["D", "Drift"] < 1e-6                     # an offset is not a drift
    assert note == ""


def test_the_table_follows_the_channel_tables_and_its_columns_are_described():
    derivs, simple, _note = _drift(_raw())
    table = derivs[0].content
    assert list(table.columns[:11]) == list(D.HEAD_COLUMNS)
    assert columns.undescribed("drift_per_channel", list(table.columns)) == []
    # The slow part every 2 s at 0.1 Hz: four points per period.
    assert table.columns[11:14].tolist() == ["Drift_sec_0.5", "Drift_sec_2.5", "Drift_sec_4.5"]
    assert simple["settings"]["trace_step_seconds"] == 2.0 and simple["settings"]["trace_points"] == 150
    assert derivs[0].name == "Drift"


def test_drifting_channels_are_flagged_by_drift_lvl():
    derivs, simple, _note = _drift(_raw())
    block = simple["DRIFT_all_time_series"]["eeg"]
    sizes = derivs[0].content.set_index("Name")["Drift"]
    limit = sizes.mean() + sizes.std(ddof=0)
    assert block["threshold"] == pytest.approx(limit)
    assert set(block["details"]["drifting_ch"]) == set(sizes[sizes > limit].index) == {"B"}    # the ramp
    _d, lower, _n = _drift(_raw(), drift_lvl=0)
    assert lower["DRIFT_all_time_series"]["eeg"]["number_of_drifting_ch"] == 2


def test_a_recording_shorter_than_three_periods_has_no_drift():
    derivs, simple, note = _drift(_raw(seconds=25.0))
    assert derivs == [] and "shorter than three periods" in note and simple == {"description": note}


def test_the_new_std_and_the_drift_make_the_std_without_the_high_pass():
    """With freq_max at the high-pass, STD_hp^2 + drift^2 = STD_nohp^2 per
    channel, within a few tenths of a percent (the two filters are not exact
    power complements near 0.1 Hz)."""
    rng = np.random.default_rng(3)
    n = int(600 * SFREQ)
    t = np.arange(n) / SFREQ
    slow = (30e-6 * np.sin(2 * np.pi * 0.004 * t + rng.uniform(0, 6, (4, 1)))
            + 10e-6 * np.cumsum(rng.normal(0, 1, (4, n)), axis=1) / np.sqrt(n))
    raw = _raw(seconds=600, slow=slow)
    derivs, _simple, _note = _drift(raw)
    drift = derivs[0].content.set_index("Name")["Drift"]
    without = raw.get_data().std(axis=1)
    high = raw.copy().filter(0.1, None, method="iir", verbose=False).get_data().std(axis=1)
    error = np.abs(np.sqrt(high ** 2 + drift.to_numpy() ** 2) / without - 1)
    assert np.median(error) < 0.005 and error.max() < 0.02


def test_the_settings_and_their_defaults(tmp_path):
    import os
    text = open(os.path.join(os.path.dirname(imq.__file__), "..", "settings", "settings.ini")).read()
    path = tmp_path / "s.ini"
    path.write_text(text)
    params = settings_reading.get_all_config_params(str(path))
    assert params["Drift"] == {"freq_max": 0.1, "drift_lvl": 1.0} and params["default"]["run_Drift"] is True
    assert params["Filtering"]["l_freq"] == 0.1
    # A settings file of 1.2.0: no Drift switch, no [Drift] section (the file's last).
    old = "\n".join(line for line in text.split("\n[Drift]\n")[0].splitlines() if not line.startswith("Drift ="))
    path.write_text(old)
    params = settings_reading.get_all_config_params(str(path))
    assert params["Drift"] == D.DEFAULTS and params["default"]["run_Drift"] is True
    path.write_text(text.replace("freq_max = 0.1", "freq_max = 0"))
    with pytest.raises(settings_reading.SettingError, match="freq_max"):
        settings_reading.get_all_config_params(str(path))
