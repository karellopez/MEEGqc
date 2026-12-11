"""The robust average reference: PREP's (Bigdely-Shamlo et al. 2015), without
interpolation.

PREP finds the EEG channels that are clearly broken and leaves them out of the
average it references the recording to, again and again until the set of
broken channels no longer changes. A channel is broken when it is NaN or flat,
when its amplitude deviates from the other channels' (a robust z-score above
``deviation``), when it carries far more high-frequency noise than the others
(``hf_noise``), when in more than ``bad_window_fraction`` of the one-second
windows it correlates with no other channel (``correlation``) or is flat
(dropout), and when it is both noisy and uncorrelated (low signal to noise).
The math is PyPREP's (``pyprep.NoisyChannels`` and ``Reference.robust_reference``,
MIT, the non-MATLAB variant: its detrend and quantiles), so that PyPREP is
this module's oracle in the tests. Two differences, both on purpose:

- a broken channel is LEFT OUT of the average, never interpolated: quality
  control must not change a channel's data, and the reference is the average
  of the channels that work;
- PyPREP's own additions to PREP that are not in the paper (its spectral
  criterion, ``find_bad_by_PSD``) are not used; PREP's RANSAC criterion, which
  predicts every channel from random subsets of the others and costs minutes
  per recording, is not offered.

Memory: the recording is detrended once (a 1 Hz high-pass, PREP's, for the
detection only) and low-passed once (PREP's 50 Hz FIR for the high-frequency
and correlation criteria); every pass after that works on channel chunks and
window batches, using that both filters are linear: the filtered signal of the
recording minus a reference is the filtered recording minus the filtered
reference. The applied reference itself is the average of the good channels
of the recording as it is (not detrended), MNE's ``set_eeg_reference``.

Qt-free; NumPy, SciPy and MNE only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

#: PREP's defaults (Bigdely-Shamlo et al. 2015; PyPREP 0.10), the settings'
#: defaults too (``[EEG] robust_*``).
DEFAULTS = {
    "robust_deviation_threshold": 5.0,
    "robust_hf_noise_threshold": 5.0,
    "robust_correlation_threshold": 0.4,
    "robust_correlation_window": 1.0,
    "robust_bad_window_fraction": 0.01,
    "robust_flat_threshold": 1e-15,
    "robust_detrend_hz": 1.0,
    "robust_max_iterations": 4,
}

#: Scales an interquartile range, and a median absolute deviation, to a
#: standard deviation for normal data (PREP's constants).
IQR_TO_SD = 0.7413
MAD_TO_SD = 1.4826
#: The 98th percentile of a channel's absolute correlations stands for its
#: highest correlation with another channel (PREP).
CORRELATION_QUANTILE = 0.98
#: Channels per chunk and windows per batch (memory bound).
_CHUNK = 16
_WINDOWS = 64
#: The kinds of broken channels, in the order a note names them.
KINDS = ("nan", "flat", "deviation", "hf_noise", "correlation", "dropout", "snr")
WORDS = {"nan": "holds NaN", "flat": "flat", "deviation": "amplitude far from the others'",
         "hf_noise": "high-frequency noise", "correlation": "correlates with no other channel",
         "dropout": "drops out", "snr": "noisy and uncorrelated", "manual": "marked bad"}


@dataclass
class RobustResult:
    """The robust reference's outcome: the channels it averages over, those
    it left out with why (kind names of :data:`KINDS`, ``manual`` for a
    channel marked bad before), and the iterations it took."""

    good: List[str]
    excluded: Dict[str, List[str]] = field(default_factory=dict)
    iterations: int = 0


def matlab_quantile(arr: np.ndarray, q: float, axis=None) -> np.ndarray:
    """The ``q`` quantile as MATLAB (and PREP) computes it: the sample
    quantile with plotting positions (i - 0.5) / n, which is NumPy's
    ``hazen`` method (PyPREP's ``_mat_quantile``)."""
    return np.quantile(arr, q, axis=axis, method="hazen")


def _iqr(arr: np.ndarray, axis=None) -> np.ndarray:
    return matlab_quantile(arr, 0.75, axis) - matlab_quantile(arr, 0.25, axis)


def _mad(x: np.ndarray, axis=None) -> np.ndarray:
    median = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - median), axis=axis)


def _prep_kernel(sfreq: float, n_order: int = 100) -> np.ndarray:
    """PREP's FIR kernel for the high-frequency criterion: MATLAB ``fir2``'s
    frequency sampling with a Hamming window, as PyPREP's ``_filter_design``
    builds it for ``amp = [1, 1, 0, 0]`` at ``[0, 90, 100, fs] / fs``."""
    from scipy.interpolate import PchipInterpolator

    nfft = int(max(512, 2 ** math.ceil(math.log(100) / math.log(2))))
    freq = np.array([0, 90 / sfreq, 100 / sfreq, 1.0])
    amp = np.array([1.0, 1.0, 0.0, 0.0])
    response = PchipInterpolator(np.round(nfft * freq), amp)(np.arange(nfft + 1))
    response = response * np.exp(-0.5 * n_order * 1j * math.pi * np.arange(nfft + 1) / nfft)
    full = np.concatenate([response, np.conj(response[len(response) - 2:0:-1])])
    kernel = np.real(np.fft.ifft(full))[:n_order + 1]
    window = 0.54 - 0.46 * np.cos(2 * math.pi * np.arange(n_order + 1) / n_order)
    return kernel * window


def _lowpassed(data: np.ndarray, sfreq: float) -> np.ndarray:
    """PREP's 50 Hz low-pass of ``data`` (rows), zero phase; the data as they
    are when the rate is 100 Hz or below (nothing to cut)."""
    if sfreq <= 100:
        return data.copy()
    from scipy.signal import filtfilt

    kernel = _prep_kernel(sfreq)
    out = np.empty_like(data)
    for start in range(0, data.shape[0], _CHUNK):
        out[start:start + _CHUNK] = filtfilt(kernel, 1, data[start:start + _CHUNK], axis=-1)
    return out


def _lowpassed_row(row: np.ndarray, sfreq: float) -> np.ndarray:
    return _lowpassed(row[np.newaxis, :], sfreq)[0]


def _detrended(data: np.ndarray, sfreq: float, cutoff: float) -> np.ndarray:
    """PREP's detrend: MNE's FIR high-pass at ``cutoff`` Hz (in place on the
    copy handed in)."""
    import mne

    return mne.filter.filter_data(data, sfreq, l_freq=cutoff, h_freq=None, copy=False, verbose=False)


@dataclass
class _Stage:
    """The data one detection pass reads, without a full copy: the detrended
    recording ``x``, its low-passed copy ``fx``, the reference ``ref`` taken
    from the rows ``rows`` (and its low-passed ``fref``)."""

    x: np.ndarray
    fx: np.ndarray
    ref: Optional[np.ndarray] = None
    fref: Optional[np.ndarray] = None
    rows: Optional[np.ndarray] = None

    def chunk(self, idx: np.ndarray, start: int = 0, stop: Optional[int] = None):
        """``(signal, low-passed signal)`` of the rows ``idx`` from sample
        ``start`` to ``stop``."""
        sig = self.x[idx, start:stop]
        low = self.fx[idx, start:stop]
        if self.ref is not None:
            minus = np.isin(idx, self.rows)
            if minus.any():
                sig = sig.copy()
                low = low.copy()
                sig[minus] -= self.ref[start:stop]
                low[minus] -= self.fref[start:stop]
        return sig, low


def _per_channel(stage: _Stage, idx: np.ndarray, fn) -> np.ndarray:
    out = []
    for start in range(0, len(idx), _CHUNK):
        sig, low = stage.chunk(idx[start:start + _CHUNK])
        out.append(fn(sig, low))
    return np.concatenate(out) if out else np.zeros(0)


def _z_scores(values: np.ndarray, center: float, spread: float) -> np.ndarray:
    """``(values - center) / spread``. Without a spread (one usable channel,
    or channels all alike: 0) no channel can be judged against the others:
    every one gets NaN, which the criteria count as broken, as PyPREP's
    division by 0 does (its 0 / 0 is NaN, its x / 0 infinite), without the
    division (C3.9: numpy warned)."""
    if spread > 0:
        return (values - center) / spread
    return np.full(np.shape(values), np.nan)


def noisy_channels(stage: _Stage, names: Sequence[str], manual: Sequence[str], sfreq: float,
                   settings: Dict[str, float]) -> Dict[str, List[str]]:
    """PREP's broken channels of one pass (PyPREP's ``NoisyChannels`` with
    ``find_all_bads(ransac=False)``, its spectral criterion left out): per
    kind of :data:`KINDS`, the names. ``manual`` channels (marked bad before)
    take part in none of the criteria but NaN and flat."""
    names = np.asarray(names)
    n = len(names)
    every = np.arange(n)
    flat_limit = settings["robust_flat_threshold"]
    # Channels marked bad take part in nothing, NaN and flat included
    # (PyPREP leaves them out of its copy of the recording).
    considered = every[~np.isin(names, list(manual))]
    nan = np.zeros(n, dtype=bool)
    flat = np.zeros(n, dtype=bool)
    nan[considered] = _per_channel(stage, considered, lambda s, _f: np.isnan(s.sum(axis=1)))
    flat[considered] = _per_channel(stage, considered,
                                    lambda s, _f: (_mad(s, axis=1) < flat_limit) | (s.std(axis=1) < flat_limit))
    out = {"nan": names[nan].tolist(), "flat": names[flat].tolist()}
    usable = ~np.isin(names, list(manual)) & ~nan & ~flat
    idx = every[usable]

    # Deviation: each channel's robust amplitude against the others'.
    amplitudes = _per_channel(stage, idx, lambda s, _f: _iqr(s, axis=1) * IQR_TO_SD)
    z = np.zeros(n)
    if len(idx):
        z[usable] = _z_scores(amplitudes, np.nanmedian(amplitudes), _iqr(amplitudes) * IQR_TO_SD)
    out["deviation"] = names[np.isnan(z) | (np.abs(z) > settings["robust_deviation_threshold"])].tolist()

    # High-frequency noise: the part above 50 Hz over the part below.
    z = np.zeros(n)
    if sfreq > 100 and len(idx):
        noisiness = _per_channel(stage, idx, lambda s, f: _mad(s - f, axis=1) / _mad(f, axis=1))
        median = np.nanmedian(noisiness)
        z[usable] = _z_scores(noisiness, median, np.median(np.abs(noisiness - median)) * MAD_TO_SD)
    out["hf_noise"] = names[np.isnan(z) | (z > settings["robust_hf_noise_threshold"])].tolist()

    corr, dropout = _correlation(stage, idx, n, sfreq, settings)
    out["correlation"] = names[corr].tolist()
    out["dropout"] = names[dropout].tolist()
    out["snr"] = sorted(set(out["hf_noise"]) & set(out["correlation"]), key=out["hf_noise"].index)
    return out


def _correlation(stage: _Stage, idx: np.ndarray, n: int, sfreq: float, settings):
    """PREP's correlation and dropout criteria over one-second windows
    (``robust_correlation_window``), in batches of windows."""
    size = int(settings["robust_correlation_window"] * sfreq)
    total = stage.x.shape[1]
    count = len(np.arange(1, total - size, size))
    if not count:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    max_corr = np.ones((count, n))
    dropout = np.zeros((count, n), dtype=bool)
    flat_limit = settings["robust_flat_threshold"]
    for first in range(0, count, _WINDOWS):
        last = min(count, first + _WINDOWS)
        _, low = stage.chunk(idx, first * size, last * size)
        low = low.reshape(len(idx), last - first, size)
        for w in range(last - first):
            window = low[:, w, :]
            amplitude = _mad(window, axis=1)
            is_dropout = amplitude < flat_limit
            dropout[first + w, idx] = is_dropout
            keep = (amplitude > 0) & ~is_dropout
            if keep.sum() > 1:
                corr = np.abs(np.corrcoef(window[keep]))
                np.fill_diagonal(corr, 0.0)
                max_corr[first + w, idx[keep]] = matlab_quantile(corr, CORRELATION_QUANTILE, axis=0)
            max_corr[first + w, dropout[first + w]] = 0.0
    fraction = settings["robust_bad_window_fraction"]
    return ((max_corr < settings["robust_correlation_threshold"]).mean(axis=0) > fraction,
            dropout.mean(axis=0) > fraction)


def _mean_rows(x: np.ndarray, rows: np.ndarray, median: bool = False) -> np.ndarray:
    """The mean (or median) over ``rows`` of ``x``, sample by sample, in blocks."""
    out = np.empty(x.shape[1])
    step = 1 << 16
    for start in range(0, x.shape[1], step):
        block = x[rows, start:start + step]
        out[start:start + step] = np.nanmedian(block, axis=0) if median else np.nanmean(block, axis=0)
    return out


def _rows(names: List[str], chosen: Sequence[str]) -> np.ndarray:
    return np.array([names.index(ch) for ch in chosen], dtype=int)


def _accumulate(noisy: Dict[str, List[str]], found: Dict[str, List[str]]) -> set:
    """The channels of a pass added to those found before, kind by kind;
    the broken ones so far (by every kind but SNR, as PREP counts them)."""
    for kind in KINDS:
        noisy[kind] = noisy[kind] + [ch for ch in found[kind] if ch not in noisy[kind]]
    return {ch for kind in KINDS if kind != "snr" for ch in noisy[kind]}


def _stable(bad: set, previous: set, iterations: int, most: int) -> bool:
    """PREP's end of the loop: after two passes, nothing broken or the same
    channels again; or the passes allowed are done."""
    return (iterations > 1 and (not bad or bad == previous)) or iterations > most


def _iterate(x: np.ndarray, fx: np.ndarray, names: List[str], manual: Sequence[str], reference: List[str],
             first: Dict[str, List[str]], sfreq: float, settings: Dict[str, float]):
    """PREP's loop: find the broken channels against the reference, take
    the reference again without them, until the set no longer changes (or
    ``robust_max_iterations``). Returns ``(noisy, bad, iterations)``: the
    channels found by kind, every one so far, and the passes it took."""
    rows = _rows(names, reference)
    noisy = {kind: [] for kind in KINDS}
    noisy["nan"], noisy["flat"] = list(first["nan"]), list(first["flat"])
    ref = _mean_rows(x, rows, median=True)
    marked, previous, iterations = list(manual), set(), 0
    while True:
        found = noisy_channels(_Stage(x, fx, ref, _lowpassed_row(ref, sfreq), rows), names, marked, sfreq, settings)
        bad = _accumulate(noisy, found) | set(manual)
        if _stable(bad, previous, iterations, settings["robust_max_iterations"]):
            return noisy, bad, iterations
        previous = set(bad)
        if len(names) - len(bad) < 2:
            raise ValueError("the robust average found fewer than two good EEG channels")
        marked = sorted(bad, key=names.index)
        ref = _mean_rows(x, _rows(names, [ch for ch in reference if ch not in bad]))
        iterations += 1


def _reasons(names: List[str], manual: Sequence[str], noisy: Dict[str, List[str]], first: Dict[str, List[str]],
             good: List[str]) -> Dict[str, List[str]]:
    """Why each channel is not in the reference: ``manual`` for a channel
    marked bad, else the kinds of :data:`KINDS` it was found broken by (the
    first pass's NaN, flat and SNR channels among them)."""
    excluded: Dict[str, List[str]] = {ch: ["manual"] for ch in manual}
    for kind in KINDS:
        for ch in set(noisy[kind]) | (set(first[kind]) if kind in ("nan", "flat", "snr") else set()):
            if kind not in excluded.setdefault(ch, []):
                excluded[ch].append(kind)
    return {ch: excluded[ch] for ch in names if ch in excluded and ch not in good}


def robust_channels(data: np.ndarray, names: Sequence[str], sfreq: float, manual: Sequence[str] = (),
                    settings: Optional[Dict[str, float]] = None, copy: bool = True) -> RobustResult:
    """The robust reference's channels of ``data`` (EEG rows ``names``, in
    volts): PREP's loop (PyPREP's ``Reference.robust_reference``), broken
    channels left out of the mean instead of interpolated. ``manual``:
    channels marked bad before (the dataset's channels.tsv), never in the
    reference. ``copy=False`` detrends ``data`` in place (a copy the caller
    made for this)."""
    settings = {**DEFAULTS, **(settings or {})}
    names = list(names)
    x = np.array(data, dtype=float, copy=True) if copy else np.asarray(data, dtype=float)
    x = _detrended(x, sfreq, settings["robust_detrend_hz"])
    fx = _lowpassed(x, sfreq)
    first = noisy_channels(_Stage(x, fx), names, manual, sfreq, settings)
    unusable = set(first["nan"]) | set(first["flat"]) | set(first["snr"]) | set(manual)
    reference = [ch for ch in names if ch not in unusable]
    if len(reference) < 2:
        raise ValueError("the robust average needs at least two usable EEG channels")
    noisy, bad, iterations = _iterate(x, fx, names, manual, reference, first, sfreq, settings)
    good = [ch for ch in reference if ch not in bad]
    return RobustResult(good=good, excluded=_reasons(names, manual, noisy, first, good), iterations=iterations)
