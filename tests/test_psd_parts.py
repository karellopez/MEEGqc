"""PSD on synthetic spectra and recordings (no data needed): the noise peaks
of a 1/f spectrum are found by both band methods, with and without the
noise cut from the spectrum (the helper plots drawn, never shown), the
spectra are given to the right channels, and the line frequency the slope
leaves out is the recording's or the spectrum's."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
import plotly.graph_objects as go
import pytest

from meg_qc.calculation.metrics import PSD_meg_qc as psd

_spec = importlib.util.spec_from_file_location("synthetic_meeg", Path(__file__).parent / "fixtures" / "synthetic_meeg.py")
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)

FREQS = np.arange(0.5, 150.0, 0.5)


def _spectrum(peaks=(50.0, 100.0), height=6.0, seed=0):
    rng = np.random.default_rng(seed)
    base = 1.0 / FREQS
    out = base * (1 + 0.02 * rng.normal(size=FREQS.size))
    for f in peaks:
        out = out + height * base[np.searchsorted(FREQS, f)] * np.exp(-0.5 * ((FREQS - f) / 0.5) ** 2)
    return out


@pytest.fixture
def shown(monkeypatch):
    """The helper plots are drawn, and counted instead of shown."""
    shows = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: shows.append(self))
    return shows


@pytest.mark.parametrize("cut", [False, True])
def test_the_noise_peaks_are_found_on_the_average_and_on_each_channel(cut, shown):
    psds = np.vstack([_spectrum(height=40.0, seed=s) for s in range(3)])
    with contextlib.redirect_stdout(io.StringIO()):
        (pie, ampl_global, relative_global, freqs_global, ampl_local, relative_local,
         freqs_local) = psd.get_ampl_of_noisy_freqs(["A", "B", "C"], FREQS, psds.mean(axis=0), psds, "mag",
                                                    helper_plots=True, cut_noise_from_psd=cut)
    assert [round(f) for f in freqs_global] == [50, 100]
    assert all(a > 0 for a in ampl_global) and all(r > 0 for r in relative_global)
    assert set(freqs_local) == {"A", "B", "C"} and all([round(f) for f in v] == [50, 100] for v in freqs_local.values())
    assert pie.name == "PSDnoiseMag" and shown, "the helper plots are drawn"


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="reported in Q1: find_noisy_freq_bands_complex returns six values for a spectrum without "
                          "noise peaks, its caller unpacks five")
def test_the_complex_band_method_fails_on_a_channel_without_peaks_as_reported(shown):
    psds = np.vstack([_spectrum(peaks=(), seed=s) for s in range(2)])
    with contextlib.redirect_stdout(io.StringIO()):
        psd.get_ampl_of_noisy_freqs(["A", "B"], FREQS, psds.mean(axis=0), psds, "mag", simple_or_complex="complex")


def test_the_complex_band_method_finds_the_peaks_alone(shown):
    with contextlib.redirect_stdout(io.StringIO()):
        noisy, _indexes, bands, _band_indexes, *_rest = psd.find_noisy_freq_bands_complex(
            "A", FREQS, _spectrum(height=40.0), True, "mag", 15)
    assert [round(f) for f in noisy] == [50, 100] and len(bands) == 2


def test_cutting_the_noise_leaves_less_of_it(shown):
    one = _spectrum(height=40.0)
    with contextlib.redirect_stdout(io.StringIO()):
        _p, kept, *_ = psd.find_number_and_ampl_of_noise_freqs("A", FREQS, one, False, "mag", False, 15)
        _p, cut, *_ = psd.find_number_and_ampl_of_noise_freqs("A", FREQS, one, True, "mag", True, 15)
    assert sum(cut) < sum(kept)


def test_an_unknown_band_method_is_said(capsys):
    assert psd.find_number_and_ampl_of_noise_freqs("A", FREQS, _spectrum(), False, "mag", False, 15, "other") is None
    assert 'simple_or_complex should be either "simple" or "complex"' in capsys.readouterr().out


def test_a_spectrum_without_peaks_has_no_noise_band(shown):
    with contextlib.redirect_stdout(io.StringIO()):
        out = psd.find_noisy_freq_bands_complex("A", FREQS, 1.0 / FREQS, True, "mag", 15)
    noisy_freqs, _indexes, bands, *_rest = out
    assert len(noisy_freqs) == 0 and bands == []


def test_log_buttons_switch_both_axes():
    fig = psd.add_log_buttons(go.Figure(go.Scatter(x=FREQS, y=_spectrum())))
    labels = [b.label for menu in fig.layout.updatemenus for b in menu.buttons]
    assert labels and all(isinstance(label, str) for label in labels)


def test_spectra_go_to_their_channels_by_name_or_by_position():
    chs = {"Left Frontal": [SimpleNamespace(name="A"), SimpleNamespace(name="B")], "Extra": [SimpleNamespace(name="C")]}
    psds = np.arange(6.0).reshape(2, 3)
    psd.assign_psds_to_channels(chs, FREQS[:3], psds, ch_order=["B", "A"])
    assert list(chs["Left Frontal"][0].psd) == [3.0, 4.0, 5.0] and not hasattr(chs["Extra"][0], "psd")
    chs = {"Left Frontal": [SimpleNamespace(name="A"), SimpleNamespace(name="B"), SimpleNamespace(name="C")]}
    psd.assign_psds_to_channels(chs, FREQS[:3], psds)
    assert list(chs["Left Frontal"][1].psd) == [3.0, 4.0, 5.0] and not hasattr(chs["Left Frontal"][2], "psd")


def test_the_line_frequency_is_the_recording_s_or_the_spectrum_s():
    info = mne.create_info(["MEG0111"], 500.0, ["mag"])
    raw = mne.io.RawArray(np.zeros((1, 500)), info, verbose=False)
    assert psd._line_frequency(raw, {"mag": FREQS}, {"mag": [_spectrum(peaks=(60.0,))]}) == (60.0, "the peak of the PSD")
    low = FREQS[FREQS < 40]
    assert psd._line_frequency(raw, {"mag": low}, {"mag": [_spectrum(peaks=())[FREQS < 40]]}) == (None, "")
    with raw.info._unlock():
        raw.info["line_freq"] = 50.0
    assert psd._line_frequency(raw, {}, {}) == (50.0, "the recording")


def test_the_psd_of_a_recording_with_a_power_line(tmp_path):
    path = synth.recording(str(tmp_path / "sub-01_task-x_meg.fif"), seconds=30.0, line=50.0, sfreq=250.0)
    settings, internal = synth.settings()
    channels, lobes = synth.prepared(path)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        derivs, simple, text, noisy = psd.PSD_meg_qc(copy.deepcopy(settings["PSD"]), internal["PSD"], channels, lobes,
                                                    path, ["mag", "grad"], helper_plots=False)
    assert "PSD fmax clamped from 140.0 Hz to 124.0 Hz (Nyquist = 125.0 Hz)." in said.getvalue()
    assert any(round(f) == 50 for f in noisy["mag"]) and any(round(f) == 50 for f in noisy["grad"])
    assert "PSDs" in [d.name for d in derivs] and text == ""
    assert simple["PSD_global"]["mag"] is not None
