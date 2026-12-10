"""The robust average reference (PREP's, broken channels left out instead of
interpolated; step 3.3c2n): its pieces against PREP's definitions, planted
broken channels found, and PyPREP as the oracle when it is installed (a test
dependency only: MEEGqc never imports it)."""
import math

import numpy as np
import pytest

from meg_qc.calculation import robust_reference as RR

mne = pytest.importorskip("mne")

SFREQ = 250.0


def _matlab_quantile(arr, q):
    """PREP's (MATLAB's) sample quantile, written out: PyPREP's
    ``_mat_quantile`` for one dimension."""
    arr = np.sort(np.asarray(arr, dtype=float))
    n = len(arr)
    q_adj = ((q - 0.5) * n / (n - 1)) + 0.5
    exact = (n - 1) * np.clip(q_adj, 0, 1)
    pre, post = int(np.floor(exact)), int(np.ceil(exact))
    return arr[pre] + (arr[post] - arr[pre]) * (exact - pre)


def test_the_quantiles_are_matlab_s():
    rng = np.random.default_rng(0)
    for n in (2, 3, 7, 50, 129):
        values = rng.normal(size=n)
        for q in (0.25, 0.75, 0.98):
            assert RR.matlab_quantile(values, q) == pytest.approx(_matlab_quantile(values, q), abs=1e-12)


def test_the_hf_kernel_is_prep_s_fir2_design():
    """MATLAB fir2 by frequency sampling, Hamming window (PyPREP's
    ``_filter_design``), written out for the default order."""
    from scipy.interpolate import PchipInterpolator
    n_order, nfft = 100, 512
    freq = np.array([0, 90 / SFREQ, 100 / SFREQ, 1])
    response = PchipInterpolator(np.round(nfft * freq), [1, 1, 0, 0])(np.arange(nfft + 1))
    response = response * np.exp(-0.5 * n_order * 1j * math.pi * np.arange(nfft + 1) / nfft)
    kernel = np.real(np.fft.ifft(np.concatenate([response, np.conj(response[-2:0:-1])])))[:n_order + 1]
    kernel *= 0.54 - 0.46 * np.cos(2 * math.pi * np.arange(n_order + 1) / n_order)
    assert np.allclose(RR._prep_kernel(SFREQ), kernel, atol=1e-15)


def _cap(seconds=60.0, seed=0):
    """19 channels sharing six smooth sources, as EEG channels do."""
    rng = np.random.default_rng(seed)
    places = mne.channels.make_standard_montage("colin27_1020").get_positions()["ch_pos"]
    names = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4",
             "P8", "O1", "O2"]
    pos = np.array([places[n] for n in names])
    n = int(seconds * SFREQ)
    weights = np.exp(-np.linalg.norm(pos[:, None] - pos[None, ::3][:, :6], axis=2) / 0.05)
    return names, weights @ rng.normal(0, 20e-6, (6, n)) + rng.normal(0, 2e-6, (len(names), n))


def test_planted_broken_channels_are_found_and_left_out():
    names, data = _cap()
    rng = np.random.default_rng(5)
    data[names.index("Fp1")] = 0.0                                     # flat
    data[names.index("T7")] *= 20                                      # far from the others' amplitude
    data[names.index("O2")] = rng.normal(0, 30e-6, data.shape[1])      # correlates with nothing
    data[names.index("P3", )] += rng.normal(0, 40e-6, data.shape[1]) * (np.arange(data.shape[1]) % 2 * 2 - 1)
    found = RR.robust_channels(data, names, SFREQ)
    assert "flat" in found.excluded["Fp1"] and "deviation" in found.excluded["T7"]
    assert "correlation" in found.excluded["O2"]
    assert {"Fp1", "T7", "O2"} <= set(found.excluded) and not set(found.good) & set(found.excluded)
    assert found.iterations >= 2


def test_channels_marked_bad_are_never_in_it_and_the_data_are_not_changed():
    names, data = _cap()
    before = data.copy()
    found = RR.robust_channels(data, names, SFREQ, manual=["Cz"])
    assert "Cz" not in found.good and found.excluded["Cz"][0] == "manual"
    assert np.array_equal(data, before)


def _pyprep_oracle(data, names):
    """PyPREP's robust reference (RANSAC off), its PSD criterion (an
    addition of PyPREP's, not PREP's) off and its interpolation replaced by
    leaving the channel out (the channel's row NaN: PyPREP averages with
    nanmean): PREP's loop with MEEGqc's definition."""
    pyprep = pytest.importorskip("pyprep")
    from pyprep.find_noisy_channels import NoisyChannels

    raw = mne.io.RawArray(data, mne.create_info(names, SFREQ, "eeg"), verbose=False)
    raw.set_montage("colin27_1020", verbose=False)

    def left_out(self, *_a, **_k):
        for ch in self.info["bads"]:
            self._data[self.ch_names.index(ch)] = np.nan
        return self

    patches = pytest.MonkeyPatch()
    patches.setattr(NoisyChannels, "find_bad_by_PSD", lambda self, *a, **k: None)
    patches.setattr(mne.io.BaseRaw, "interpolate_bads", left_out)
    try:
        ref = pyprep.Reference(raw, {"ref_chs": names, "reref_chs": names}, ransac=False, random_state=0)
        noisy, _signal = ref.robust_reference(max_iterations=4)
    finally:
        patches.undo()
    out = set(noisy["bad_all"]) | set(ref.unusable_channels)
    return [ch for ch in names if ch not in out]


def test_pyprep_finds_the_same_channels_and_the_same_reference():
    names, data = _cap(seed=2)
    rng = np.random.default_rng(7)
    data[names.index("C4")] *= 15
    data[names.index("P8")] = rng.normal(0, 30e-6, data.shape[1])
    good = _pyprep_oracle(data.copy(), names)
    ours = RR.robust_channels(data, names, SFREQ)
    assert ours.good == good
    rows = [names.index(ch) for ch in good]
    assert np.allclose(data[[names.index(ch) for ch in ours.good]].mean(axis=0), data[rows].mean(axis=0))
