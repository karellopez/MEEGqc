"""More parts of the calculation (no data needed): the size a recording takes
on disk and in memory read from headers that are odd or cut, the aperiodic
slope fitted by a spectral model when one is installed (one stood in), and
what a lead's heartbeats are said to be."""
from __future__ import annotations

import struct
import sys
import types

import numpy as np
import pytest

from meg_qc.calculation import recording_size as rs
from meg_qc.calculation.metrics import aperiodic
from meg_qc.calculation.metrics import physio_leads as pl


def test_a_brainvision_header_names_its_files_when_they_are_there(tmp_path):
    vhdr = tmp_path / "x.vhdr"
    vhdr.write_text("DataFile=x.eeg\nMarkerFile = missing.vmrk\nBinaryFormat=IEEE_FLOAT_32\n")
    (tmp_path / "x.eeg").write_bytes(b"\0" * 8)
    assert rs._named_in_header(vhdr, "DataFile") == tmp_path / "x.eeg"
    assert rs._named_in_header(vhdr, "MarkerFile") is None and rs._named_in_header(vhdr, "Other") is None
    assert rs._named_in_header(tmp_path / "none.vhdr", "DataFile") is None
    assert rs._brainvision_sample_bytes(vhdr) == 4 and rs._brainvision_sample_bytes(tmp_path / "none.vhdr") == 2
    vhdr.write_text("DataFile=x.eeg\n")
    assert rs._brainvision_sample_bytes(vhdr) == 2 and rs._samples_bytes(vhdr) == 2
    assert rs._samples_bytes(tmp_path / "x.ds") == 4 and rs._samples_bytes(tmp_path / "x.edf") == 2


def _tag(kind, kind_type, size, following):
    return struct.pack(">iiii", kind, kind_type, size, following)


def test_the_sample_size_of_a_fif_comes_from_its_first_data_buffer(tmp_path):
    fif = tmp_path / "x.fif"
    fif.write_bytes(_tag(100, 1, 4, 0) + b"\0" * 4 + _tag(300, 4, 0, 0))
    assert rs._fif_sample_bytes(fif) == 4 and rs._samples_bytes(fif) == 4
    for content in (_tag(100, 1, -5, 0), _tag(100, 1, 0, -1), _tag(100, 1, 0, 0)[:10], b""):
        fif.write_bytes(content)
        assert rs._fif_sample_bytes(fif) is None
    assert rs._fif_sample_bytes(tmp_path / "none.fif") is None and rs._samples_bytes(tmp_path / "none.fif") == 2


def _edf(path, labels, samples, records):
    n = len(labels)
    head = bytearray(b" " * 256)
    head[236:244] = f"{records:<8}".encode()
    head[252:256] = f"{n:<4}".encode()
    signals = bytearray(b" " * (256 * n))
    for k, label in enumerate(labels):
        signals[16 * k:16 * k + 16] = f"{label:<16}".encode()
        signals[216 * n + 8 * k:216 * n + 8 * k + 8] = f"{samples[k]:<8}".encode()
    path.write_bytes(bytes(head) + bytes(signals) + b"\0" * (2 * sum(samples) * 3))


def test_an_edf_in_memory_from_its_header_or_its_size(tmp_path):
    edf = tmp_path / "x.edf"
    _edf(edf, ["Fz", "EDF Annotations"], [256, 60], 10)
    assert rs._edf_in_memory(edf) == 1 * 256 * 10 * 8
    _edf(edf, ["Fz", "Cz"], [256, 1024], -1)         # records unknown: from the file's size, 3 here
    assert rs._edf_in_memory(edf) == 2 * 1024 * 3 * 8
    _edf(edf, ["EDF Annotations"], [60], 1)
    assert rs._edf_in_memory(edf) is None
    edf.write_bytes(b"\0" * 10)
    assert rs._edf_in_memory(edf) is None


def test_a_recording_that_cannot_be_listed_has_no_size(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "recording_files", lambda path: (_ for _ in ()).throw(OSError("gone")))
    assert rs.recording_size_bytes(tmp_path / "x.fif") == 0


def _spectrum():
    f = np.arange(1.0, 45.0, 0.5)
    return f, np.vstack([10.0 / f ** 1.5, 20.0 / f ** 1.2])


@pytest.fixture
def model(monkeypatch):
    """specparam stood in: a model that fits a straight line in log-log."""
    class SpectralModel:
        def __init__(self, **kw):
            self.kw = kw

        def fit(self, f, p, band):
            if p[0] > 5.0:                     # the second spectrum, at 2 Hz
                raise RuntimeError("cannot fit")
            slope, offset = np.polyfit(np.log10(f), np.log10(p), 1)
            self.params = {"exponent": -slope, "offset": offset}

        def get_params(self, kind, name):
            return self.params[name]

        def get_metrics(self, name):
            return 0.99

    monkeypatch.setitem(sys.modules, "specparam", types.SimpleNamespace(SpectralModel=SpectralModel))


def test_the_slope_is_the_spectral_model_s_when_it_is_installed(model):
    make, read, library = aperiodic.spectral_model()
    assert library == "specparam"
    f, p = _spectrum()
    fitted = aperiodic.fit(f, p, ["A", "B"], low=2.0, high=40.0, method="specparam")
    assert fitted.method == "specparam" and fitted.exponent[0] == pytest.approx(1.5, abs=1e-6)
    assert np.isnan(fitted.exponent[1])        # the row the model could not fit stays empty


def test_fooof_stands_in_for_specparam_and_neither_means_the_straight_line(monkeypatch):
    class FOOOF:
        def __init__(self, **kw):
            pass

        def fit(self, f, p, band):
            raise RuntimeError("cannot fit")

    monkeypatch.setitem(sys.modules, "specparam", None)
    monkeypatch.setitem(sys.modules, "fooof", types.SimpleNamespace(FOOOF=FOOOF))
    assert aperiodic.spectral_model()[2] == "fooof"
    f, p = _spectrum()
    fitted = aperiodic.fit(f, p, ["A", "B"], low=2.0, high=40.0, method="specparam")
    assert fitted.method == "linear" and fitted.note == ("fooof could not fit these spectra, so the straight line "
                                                         "was fitted")
    monkeypatch.setitem(sys.modules, "fooof", None)
    assert aperiodic.spectral_model() is None
    fitted = aperiodic.fit(f, p, ["A", "B"], low=2.0, high=40.0, method="specparam")
    assert fitted.note.startswith("neither specparam nor fooof is installed")


def test_what_a_lead_s_heartbeats_are_said_to_be():
    none = pl.Heartbeats(name="EEG062")
    assert none.details() == "no heartbeats." and none.describe() == "EEG062: no heartbeats."
    found = pl.Heartbeats(name="EEG062", events=np.arange(10), rate_per_min=70, regular_share=0.95, times_noise=12,
                          problem="", display_name="EEG062 (ECG)")
    assert found.details() == ("10 heartbeats (70 per minute), 95% of the intervals regular, R waves 12 times its "
                               "noise.")
    assert pl._why_not_heartbeats(pl.Heartbeats(name="x")) == "no heartbeats"
    for kw, why in ((dict(rate_per_min=200), "per minute is not a heart rate"),
                    (dict(rate_per_min=70, regular_share=0.1), "of the intervals are regular"),
                    (dict(rate_per_min=70, regular_share=0.95, times_noise=1.0), "times the noise")):
        assert why in pl._why_not_heartbeats(pl.Heartbeats(name="x", events=np.arange(5), **kw))
    assert pl.heartbeats("flat", np.zeros(5000), 250.0).problem == "the channel is flat or too short"
