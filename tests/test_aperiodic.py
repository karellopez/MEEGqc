"""The aperiodic (1/f) slope of the PSD (step M3.4, item F): the fit (a
straight line in log-log, BIDS Manager's arithmetic), the line frequency's
bins and a filter's edges left out, specparam or fooof when installed and
said when not, the global value of each channel type, the settings, and the
PSD metric computing it from a spectrum of its own while its own outputs
stay as they were. No test data: synthetic spectra and recordings."""
from __future__ import annotations

import builtins
import configparser
from pathlib import Path

import numpy as np
import pytest

from meg_qc.calculation.metrics import aperiodic as A

REPO = Path(__file__).resolve().parents[1]
SETTINGS = REPO / "meg_qc" / "settings" / "settings.ini"


def _power(freqs, exponents, offsets):
    """Exact power laws: 10^offset / f^exponent, one row each."""
    f = np.asarray(freqs, dtype=float)
    return np.vstack([10.0 ** o / f ** e for e, o in zip(exponents, offsets)])


def test_a_power_law_gives_its_exponent_offset_and_a_perfect_fit():
    freqs = np.arange(0.0, 60.25, 0.25)
    power = _power(freqs[1:], [1.0, 1.7, 2.3], [-26.0, -24.5, -11.0])
    out = A.fit(freqs[1:], power, ["a", "b", "c"], low=0.5, high=40.0)
    assert out.method == "linear" and out.note == ""
    assert np.allclose(out.exponent, [1.0, 1.7, 2.3], atol=1e-10)
    assert np.allclose(out.offset, [-26.0, -24.5, -11.0], atol=1e-9)
    assert np.allclose(out.r_squared, 1.0)
    assert out.freqs[0] == 0.5 and out.freqs[-1] == 40.0 and out.bins == 159


def test_the_fit_is_bids_manager_s_arithmetic():
    """The straight line BIDS Manager fits (bidsmgr/viz/compute/aperiodic.py),
    written out here: least squares of log10 power on log10 frequency."""
    rng = np.random.default_rng(3)
    freqs = np.arange(0.25, 50.0, 0.25)
    power = _power(freqs, [1.3, 0.9], [-25, -23]) * rng.lognormal(0, 0.3, (2, freqs.size))
    out = A.fit(freqs, power, ["x", "y"], low=0.5, high=40.0, line_freq=50.0)
    used = (freqs >= 0.5) & (freqs <= 40.0)
    for k in range(2):
        slope, intercept = np.polyfit(np.log10(freqs[used]), np.log10(power[k, used]), 1)
        assert out.exponent[k] == pytest.approx(-slope, abs=1e-12)
        assert out.offset[k] == pytest.approx(intercept, abs=1e-12)
        y = np.log10(power[k, used])
        fitted = intercept + slope * np.log10(freqs[used])
        assert out.r_squared[k] == pytest.approx(1 - ((y - fitted) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def test_the_line_frequency_and_its_harmonics_are_left_out():
    freqs = np.arange(0.25, 130.0, 0.25)
    power = _power(freqs, [1.5], [-25])
    peaked = power.copy()
    peaked[0, np.abs(freqs - 50) <= 2] *= 1e3       # mains, on the bins the fit leaves out
    peaked[0, np.abs(freqs - 100) <= 2] *= 1e3
    out = A.fit(freqs, peaked, ["ch"], low=0.5, high=120.0, line_freq=50.0)
    assert out.left_out == (50.0, 100.0)
    assert not np.any(np.abs(out.freqs - 50) <= 2) and not np.any(np.abs(out.freqs - 100) <= 2)
    assert out.exponent[0] == pytest.approx(1.5, abs=1e-10)
    band, used, lines = A.fit_range(freqs, 0.5, 40.0, 50.0)
    assert lines == () and used.sum() == band.sum() == 159       # at 0.5 to 40 Hz none falls in


def test_a_channel_without_signal_has_no_slope():
    """A flat channel's power is 0: no line through the logarithm's floor
    (BIDS Manager's arithmetic gives it the slope 0), no value."""
    freqs = np.arange(0.25, 45.0, 0.25)
    power = _power(freqs, [1.2, 1.2], [-25, -25])
    power[1] = 0.0
    out = A.fit(freqs, power, ["ok", "flat"], low=0.5, high=40.0)
    assert out.exponent[0] == pytest.approx(1.2) and np.isnan(out.exponent[1])
    assert np.isnan(out.offset[1]) and np.isnan(out.r_squared[1])
    slope = A.type_slope(freqs, power, ["ok", "flat"], low=0.5, high=40.0, line_freq=None, method="linear",
                         keep=None, poor_r_squared=0.5)
    assert slope.summary["channels_fitted"] == 1 and slope.summary["channels"] == 2
    assert slope.summary["exponent_median"] == pytest.approx(1.2)


def test_too_few_bins_fit_nothing_and_say_so():
    freqs = np.arange(0.25, 2.0, 0.25)
    out = A.fit(freqs, _power(freqs, [1], [0]), ["ch"], low=0.5, high=1.0)
    assert np.isnan(out.exponent[0]) and "not fitted" in out.note


def test_specparam_asked_for_without_it_installed_fits_the_line_and_says_so(monkeypatch):
    real = builtins.__import__

    def no_models(name, *args, **kwargs):
        if name in ("specparam", "fooof"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_models)
    freqs = np.arange(0.25, 45.0, 0.25)
    out = A.fit(freqs, _power(freqs, [1.2], [-25]), ["ch"], low=0.5, high=40.0, method="specparam")
    assert out.method == "linear" and "neither specparam nor fooof is installed" in out.note
    assert out.exponent[0] == pytest.approx(1.2)


def test_a_model_found_is_used_and_named(monkeypatch):
    """With a model library installed, its exponent is the result and the
    method says which library ran (a stand-in model, MEEGqc installs none)."""
    class Model:
        def fit(self, freqs, power, frange):
            self.freqs, self.power, self.frange = freqs, power, frange

    def read(model):
        x = np.log10(model.freqs)
        slope, offset = np.polyfit(x, np.log10(model.power), 1)
        return -slope, offset, 0.99

    monkeypatch.setattr(A, "spectral_model", lambda: (Model, read, "fooof"))
    freqs = np.arange(0.25, 45.0, 0.25)
    out = A.fit(freqs, _power(freqs, [1.4, 2.0], [-25, -24]), ["a", "b"], low=0.5, high=40.0, method="specparam")
    assert out.method == "fooof" and out.note == ""
    assert np.allclose(out.exponent, [1.4, 2.0]) and np.allclose(out.r_squared, 0.99)


def test_a_filter_s_edges_are_left_out_and_said():
    freqs = np.arange(0.5, 40.25, 0.25)
    keep, note = A.filter_response(freqs, 1000.0, {"apply_filtering": True, "l_freq": 0, "h_freq": 140.0,
                                                    "method": "iir"})
    assert keep.all() and note == ""                       # the default: nothing in 0.5 to 40 Hz changes
    keep, note = A.filter_response(freqs, 1000.0, {"apply_filtering": True, "l_freq": 1.0, "h_freq": 140.0,
                                                   "method": "iir"})
    assert not keep[freqs < 1.5].any() and keep[freqs >= 2.0].all()
    assert "high-pass filter at 1 Hz" in note and "low-pass" not in note
    keep, note = A.filter_response(freqs, 1000.0, {"apply_filtering": True, "l_freq": 0, "h_freq": 30.0,
                                                   "method": "iir"})
    assert keep[freqs < 10].all() and not keep[freqs > 20].any() and "low-pass filter at 30 Hz" in note
    assert A.filter_response(freqs, 1000.0, {"apply_filtering": False, "l_freq": 1.0})[0] is None
    # A high-pass edge's bins are not fitted, and the fit says which were.
    power = _power(freqs, [1.0], [-25])
    keep, _ = A.filter_response(freqs, 1000.0, {"apply_filtering": True, "l_freq": 1.0, "h_freq": 140.0,
                                                "method": "fir"})
    out = A.fit(freqs, power, ["ch"], low=0.5, high=40.0, keep=keep)
    assert out.freqs[0] >= 1.0 and 0.5 not in out.freqs and out.exponent[0] == pytest.approx(1.0)


def test_a_type_s_global_value_is_the_fit_of_its_average_spectrum():
    freqs = np.arange(0.25, 45.0, 0.25)
    exponents = [0.8, 1.0, 1.2, 1.4, 0.0]
    power = _power(freqs, exponents, [-25] * 5)
    power[4] *= np.random.default_rng(0).lognormal(0, 2, freqs.size)   # noise a line does not fit
    slope = A.type_slope(freqs, power, list("abcde"), low=0.5, high=40.0, line_freq=None, method="linear",
                         keep=None, poor_r_squared=0.5)
    average = A.fit(freqs, power.mean(axis=0, keepdims=True), ["average"], low=0.5, high=40.0)
    s = slope.summary
    assert s["exponent"] == pytest.approx(float(average.exponent[0]))
    assert s["r_squared"] == pytest.approx(float(average.r_squared[0]))
    e = slope.channels.exponent
    assert s["exponent_median"] == pytest.approx(float(np.median(e)))
    assert s["exponent_q25"] == pytest.approx(float(np.percentile(e, 25)))
    assert s["exponent_q75"] == pytest.approx(float(np.percentile(e, 75)))
    assert s["poor_fits"] == int(np.sum(slope.channels.r_squared < 0.5)) == 1
    assert s["channels"] == s["channels_fitted"] == 5


def _settings(text_by_key=None):
    from meg_qc.calculation.settings_reading import _SettingsFile
    config = _SettingsFile()
    config.read(SETTINGS)
    for key, value in (text_by_key or {}).items():
        if value is None:
            config.remove_option("PSD", key)
        else:
            config["PSD"][key] = value
    return config


def test_the_settings_are_read_with_their_defaults():
    from meg_qc.calculation.settings_reading import SettingError, slope_settings
    assert slope_settings(_settings()["PSD"]) == A.DEFAULTS
    # A settings file of MEEGqc 1.2.0 has none of them: the defaults.
    old = _settings({key: None for key in A.DEFAULTS})
    assert slope_settings(old["PSD"]) == A.DEFAULTS
    assert slope_settings(_settings({"slope_method": "SpecParam", "slope_freq_max": "30"})["PSD"])[
        "slope_method"] == "specparam"
    for bad in ({"slope_method": "fancy"}, {"slope_freq_max": "0.2"}, {"slope_step_size": "-1"},
                {"slope_poor_r_squared": "2"}, {"slope_freq_min": "low"}):
        with pytest.raises(SettingError, match=r"\[PSD\] slope_"):
            slope_settings(_settings(bad)["PSD"])


def test_the_settings_file_documents_every_key_and_the_gui_offers_the_methods():
    config = configparser.ConfigParser()
    config.read(SETTINGS)
    for key, default in A.DEFAULTS.items():
        assert str(config["PSD"][key]).strip() in (str(default), f"{default:g}" if not isinstance(default, str) else "")
    text = SETTINGS.read_text(encoding="utf-8")
    for key in A.DEFAULTS:
        assert f"# {key} (" in text
    source = (REPO / "meg_qc" / "miscellaneous" / "GUI" / "megqcGUI.py").read_text(encoding="utf-8")
    assert '("PSD", "slope_method"): ["linear", "specparam"]' in source


# --------------------------------------------------------------------------- #
# In the PSD metric
# --------------------------------------------------------------------------- #
def _recording(tmp_path, seconds=30.0, sfreq=250.0):
    """A synthetic MEG recording with 1/f signals of known exponents."""
    import mne
    rng = np.random.default_rng(1)
    n = int(seconds * sfreq)
    names = ["MEG0111", "MEG0121", "MEG0112", "MEG0113"]
    exps = [1.0, 1.0, 2.0, 2.0]
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    data = []
    for e in exps:
        spec = np.zeros(freqs.size, complex)
        spec[1:] = freqs[1:] ** (-e / 2) * np.exp(2j * np.pi * rng.random(freqs.size - 1))
        data.append(np.fft.irfft(spec, n))
    data = np.asarray(data)
    data /= data.std(axis=1, keepdims=True)
    data *= 1e-12
    info = mne.create_info(names, sfreq, ["mag", "mag", "grad", "grad"])
    raw = mne.io.RawArray(data, info, verbose=False)
    path = tmp_path / "rec_meg.fif"
    raw.save(path, verbose=False)
    return str(path), {"mag": names[:2], "grad": names[2:]}


def _psd(path, channels, psd_params, filtering=None):
    from meg_qc.calculation.metrics.PSD_meg_qc import PSD_meg_qc
    from meg_qc.calculation.objects import QC_channel
    chs_by_lobe = {t: {"All": [QC_channel(name=n, type=t) for n in names]} for t, names in channels.items()}
    internal = {"method": "welch", "prominence_lvl_pos_avg": 50, "prominence_lvl_pos_channels": 15}
    return PSD_meg_qc(psd_params, internal, channels, chs_by_lobe, path, list(channels), False, filtering=filtering)


PSD_PARAMS = {"freq_min": 0.5, "freq_max": 100.0, "psd_step_size": 1.0, **A.DEFAULTS}


def test_the_psd_metric_fits_the_slope_from_its_own_spectrum(tmp_path):
    path, channels = _recording(tmp_path)
    derivs, simple, _text, _noise = _psd(path, channels, PSD_PARAMS)
    table = next(d.content for d in derivs if d.name == "PSDAperiodic")
    assert list(table.columns[:9]) == ["name", "type", "exponent", "offset", "r_squared", "method", "fit_low_hz",
                                       "fit_high_hz", "bins"]
    # Then the spectrum the fit was made on (step C, item 4): 0.5 to 40 Hz, 0.25 Hz apart.
    assert list(table.columns[9:]) == [f"Power_Hz_{f}" for f in np.arange(0.5, 40.01, 0.25)]
    assert list(table["name"]) == channels["mag"] + channels["grad"]
    by_type = table.groupby("type")["exponent"].median()
    assert by_type["mag"] == pytest.approx(1.0, abs=0.15) and by_type["grad"] == pytest.approx(2.0, abs=0.15)
    assert set(table["fit_low_hz"]) == {0.5} and set(table["fit_high_hz"]) == {40.0} and set(table["bins"]) == {159}
    block = simple["PSD_aperiodic"]
    assert block["method"] == "linear" and block["bins"] == 159 and block["settings"] == A.DEFAULTS
    assert block["mag"]["exponent"] == pytest.approx(1.0, abs=0.15)
    assert block["grad"]["channels"] == 2 and block["eeg"] is None
    assert "Never pooled across channel types" in block["description"]


def test_the_psd_metric_s_own_outputs_are_as_they_were(tmp_path, monkeypatch):
    """The slope adds a table and a block: every other output of the PSD
    metric is what it is without the slope."""
    from meg_qc.calculation.metrics import PSD_meg_qc as P
    path, channels = _recording(tmp_path)
    with_slope = _psd(path, channels, PSD_PARAMS)
    monkeypatch.setattr(P, "aperiodic_slopes", lambda *a, **k: (None, {}))
    without = _psd(path, channels, PSD_PARAMS)
    kept = [d for d in with_slope[0] if d.name != "PSDAperiodic"]
    assert [d.name for d in kept] == [d.name for d in without[0]]
    for a, b in zip(kept, without[0]):
        if hasattr(a.content, "equals"):
            assert a.content.equals(b.content)
    one = {k: v for k, v in with_slope[1].items() if k != "PSD_aperiodic"}
    two = {k: v for k, v in without[1].items() if k != "PSD_aperiodic"}
    assert one == two
    assert {t: list(v) for t, v in with_slope[3].items()} == {t: list(v) for t, v in without[3].items()}


def test_a_recording_shorter_than_a_window_is_not_fitted_and_says_so(tmp_path):
    path, channels = _recording(tmp_path, seconds=3.0)
    derivs, simple, _t, _n = _psd(path, channels, PSD_PARAMS)
    assert not any(d.name == "PSDAperiodic" for d in derivs)
    assert "shorter than one window" in simple["PSD_aperiodic"]["note"]


def test_a_failing_slope_leaves_the_psd_s_results(tmp_path, monkeypatch):
    from meg_qc.calculation.metrics import PSD_meg_qc as P
    path, channels = _recording(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("no spectrum")

    monkeypatch.setattr(P, "aperiodic_slopes", broken)
    derivs, simple, _t, _n = _psd(path, channels, PSD_PARAMS)
    assert any(d.name == "PSDs" for d in derivs) and "PSD_global" in simple
    assert simple["PSD_aperiodic"]["note"] == "not fitted: RuntimeError: no spectrum"


def test_a_high_pass_filter_raises_the_fit_s_start(tmp_path):
    path, channels = _recording(tmp_path)
    filtering = {"apply_filtering": True, "l_freq": 1.0, "h_freq": 100.0, "method": "iir"}
    derivs, simple, _t, _n = _psd(path, channels, PSD_PARAMS, filtering)
    block = simple["PSD_aperiodic"]
    assert block["fit_low_hz"] >= 1.5 and "high-pass filter at 1 Hz" in block["note"]
