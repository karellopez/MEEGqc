"""The aperiodic (1/f) slope of the power spectrum: per channel, and per
recording and channel type as the fit of that type's average spectrum.

The PSD measure's own spectrum is not used: it starts at its first 1 Hz bin
(``[PSD] psd_step_size``), and the slope is usually fitted from 0.5 Hz. The
slope has a spectrum of its own, Welch's on the same data, with bins
``[PSD] slope_step_size`` apart (0.25 Hz: four-second windows), between
``slope_freq_min`` and ``slope_freq_max`` (0.5 to 40 Hz), so the PSD
measure's outputs stay as they are.

Two methods (``[PSD] slope_method``):

* ``linear`` (the default): a least-squares straight line through log10
  power against log10 frequency inside the fit range, the bins within 2 Hz
  of the line frequency and its harmonics left out, as BIDS Manager fits it
  (``bidsmgr/viz/compute/aperiodic.py``, ported). Power ~ 10^offset /
  f^exponent: the exponent is minus the slope, the offset the line's log10
  power at 1 Hz, and R squared says how well a line fits (rhythmic peaks,
  alpha or beta, pull a straight line and lower it).
* ``specparam``: the aperiodic exponent of specparam's model (Donoghue et al.
  2020), which fits the rhythmic peaks apart from the aperiodic part; fooof
  (its predecessor, the same model) when specparam is not installed.
  Neither is a dependency of MEEGqc: without them the straight line is fitted
  and the result says so.

A filter set in ``[Filtering]`` bends the spectrum near its edges: the bins
whose power the filter changes by more than 1 percent are left out of the fit
(:func:`filter_response`), and the result says which frequencies were
fitted; a fit range the filter leaves fewer than four bins of is not fitted,
said.

Numbers only (numpy); the spectra are computed by the PSD metric
(:mod:`meg_qc.calculation.metrics.PSD_meg_qc`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: Bins this close to the line frequency or a harmonic are left out (Hz).
LINE_HALF_WIDTH = 2.0
#: Fewer bins than this left in the fit range: no fit.
MIN_BINS = 4
#: A bin whose power a filter changes by more than this share is left out.
FILTER_TOLERANCE = 0.01
#: The methods ``[PSD] slope_method`` may name.
METHODS = ("linear", "specparam")
#: The settings of ``[PSD]`` the slope reads, with their defaults (settings
#: files of MEEGqc 1.2.0 and earlier have none of them).
DEFAULTS = {"slope_freq_min": 0.5, "slope_freq_max": 40.0, "slope_method": "linear",
            "slope_step_size": 0.25, "slope_poor_r_squared": 0.5}


@dataclass(frozen=True, eq=False)
class AperiodicFit:
    """Per row of a power spectrum (a channel, or a type's average), the
    aperiodic fit."""

    names: Tuple[str, ...]
    #: The fit range asked for (Hz).
    low: float
    high: float
    #: The method that ran: ``linear``, ``specparam`` or ``fooof``.
    method: str
    exponent: np.ndarray
    #: log10 power at 1 Hz of the fitted aperiodic part.
    offset: np.ndarray
    r_squared: np.ndarray
    #: The frequencies the fit used (Hz).
    freqs: np.ndarray
    #: Why the method asked for was not used, or why nothing was fitted ("": it was).
    note: str = ""
    #: The line frequencies whose bins were left out (Hz).
    left_out: Tuple[float, ...] = ()

    @property
    def bins(self) -> int:
        return int(self.freqs.size)


def fit_range(freqs, low: float, high: float, line_freq: Optional[float]) -> tuple:
    """The bins inside ``[low, high]`` and, of those, the ones the fit uses
    (the line frequency and its harmonics left out), with the line
    frequencies left out: BIDS Manager's ``fit_range``."""
    f = np.asarray(freqs, dtype=float)
    band = (f >= low) & (f <= high) & (f > 0)
    used = band.copy()
    lines: List[float] = []
    if line_freq:
        k = 1
        while k * float(line_freq) <= high + LINE_HALF_WIDTH:
            center = k * float(line_freq)
            if center >= low - LINE_HALF_WIDTH:
                lines.append(center)
            used &= np.abs(f - center) > LINE_HALF_WIDTH
            k += 1
    return band, used, tuple(lines)


def _linear(f: np.ndarray, p: np.ndarray, used: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The straight line through log10 power against log10 frequency on the
    ``used`` bins of each row: ``(exponent, offset, R squared)``, BIDS
    Manager's arithmetic."""
    x = np.log10(f[used])
    y = np.log10(np.maximum(p[:, used], 1e-300))
    xc = x - x.mean()
    slope = (y - y.mean(axis=1, keepdims=True)) @ xc / (xc @ xc)
    intercept = y.mean(axis=1) - slope * x.mean()
    fitted = intercept[:, None] + slope[:, None] * x[None, :]
    residual = ((y - fitted) ** 2).sum(axis=1)
    total = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = 1.0 - residual / total
    return -slope, intercept, r2


def spectral_model() -> Optional[Tuple[Callable, Callable, str]]:
    """specparam's model, else fooof's (its predecessor, the same model),
    each as ``(make, read, library)``: ``make()`` a model with a fixed
    aperiodic part and at most six peaks, ``read(model)`` its exponent, offset
    and R squared; None when neither is installed."""
    try:
        from specparam import SpectralModel

        def read(model):
            return (float(model.get_params("aperiodic", "exponent")),
                    float(model.get_params("aperiodic", "offset")),
                    float(model.get_metrics("gof_rsquared")))

        return (lambda: SpectralModel(aperiodic_mode="fixed", max_n_peaks=6, verbose=False)), read, "specparam"
    except ImportError:
        pass
    try:
        from fooof import FOOOF

        def read(model):
            return (float(model.get_params("aperiodic_params", "exponent")),
                    float(model.get_params("aperiodic_params", "offset")),
                    float(model.r_squared_))

        return (lambda: FOOOF(aperiodic_mode="fixed", max_n_peaks=6, verbose=False)), read, "fooof"
    except ImportError:
        return None


def _model_fit(f: np.ndarray, p: np.ndarray, band: np.ndarray, used: np.ndarray,
               found: Tuple[Callable, Callable, str], low: float, high: float):
    """Each row fitted by specparam's (or fooof's) model on the fit range,
    the bins left out bridged in log power (a mains peak is not the brain's):
    ``(exponent, offset, R squared)``, or None when no row could be fitted."""
    make, read, _library = found
    fb = f[band]
    logs = np.log10(np.maximum(p[:, band], 1e-300))
    keep = used[band]
    if (~keep).any():
        for row in logs:
            row[~keep] = np.interp(fb[~keep], fb[keep], row[keep])
    n = p.shape[0]
    exponent, offset, r2 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    fitted_any = False
    for k, row in enumerate(logs):
        model = make()
        try:
            model.fit(fb, 10.0 ** row, [low, high])
            exponent[k], offset[k], r2[k] = read(model)
        except Exception:  # noqa: BLE001 - a row the model cannot fit stays empty
            continue
        fitted_any = fitted_any or bool(np.isfinite(exponent[k]))
    return (exponent, offset, r2) if fitted_any else None


def fit(freqs, power, names: Sequence[str], *, low: float, high: float, line_freq: Optional[float] = None,
        method: str = "linear", keep: Optional[np.ndarray] = None) -> AperiodicFit:
    """The aperiodic fit of each row of ``power`` (rows by ``freqs``, power
    spectral density); ``keep``: the bins a filter leaves as they were
    (:func:`filter_response`), the others left out."""
    f = np.asarray(freqs, dtype=float)
    p = np.atleast_2d(np.asarray(power, dtype=float))
    band, used, lines = fit_range(f, low, high, line_freq)
    if keep is not None:
        used &= np.asarray(keep, dtype=bool)
    n = p.shape[0]
    nan = np.full(n, np.nan)
    if used.sum() < MIN_BINS:
        return AperiodicFit(tuple(names), low, high, "linear", nan, nan.copy(), nan.copy(), f[used],
                            note=f"fewer than {MIN_BINS} frequencies left in the fit range: not fitted",
                            left_out=lines)
    note = ""
    if method == "specparam":
        found = spectral_model()
        if found is None:
            note = ("neither specparam nor fooof is installed, so the straight line was fitted "
                    "(pip install specparam)")
        else:
            out = _model_fit(f, p, band, used, found, float(f[used][0]), float(f[used][-1]))
            if out is not None:
                _without_signal(p, used, *out)
                return AperiodicFit(tuple(names), low, high, found[2], *out, f[used], left_out=lines)
            note = f"{found[2]} could not fit these spectra, so the straight line was fitted"
    exponent, offset, r2 = _linear(f, p, used)
    _without_signal(p, used, exponent, offset, r2)
    return AperiodicFit(tuple(names), low, high, "linear", exponent, offset, r2, f[used], note=note,
                        left_out=lines)


def _without_signal(p: np.ndarray, used: np.ndarray, *values: np.ndarray) -> None:
    """A row with no power (or no number) in a bin the fit uses has no
    slope: its values are NaN (a flat channel's zeros would otherwise read as
    a line of slope 0 through the logarithm's floor)."""
    empty = ~np.all(np.isfinite(p[:, used]) & (p[:, used] > 0), axis=1)
    for v in values:
        v[empty] = np.nan


def _filter_edges(filtering: dict, sfreq: float) -> Tuple[Optional[float], Optional[float]]:
    """The high-pass and low-pass edges a recording sampled at ``sfreq`` is
    filtered at (None: none), as initial processing filters it: ``l_freq`` 0
    is no high-pass filter, ``h_freq`` is lowered to the Nyquist frequency
    less 1 Hz (``_low_pass_edge``)."""
    l_freq = filtering.get("l_freq") or None
    h_freq = filtering.get("h_freq")
    if h_freq is not None:
        h_freq = min(h_freq, sfreq / 2 - 1)
    return l_freq, h_freq


def _power_gain(freqs: np.ndarray, sfreq: float, l_freq, h_freq, method: str) -> np.ndarray:
    """The factor MNE's filter (``mne.filter.create_filter``, as ``raw.filter``
    makes it) multiplies the power at ``freqs`` by: an IIR filter is run
    forward and backward (zero phase), so its magnitude counts twice."""
    import mne
    from scipy import signal

    made = mne.filter.create_filter(None, sfreq, l_freq, h_freq, method=method, iir_params=None, verbose=False)
    if isinstance(made, dict):
        return np.abs(signal.sosfreqz(made["sos"], worN=freqs, fs=sfreq)[1]) ** 4
    return np.abs(signal.freqz(made, worN=freqs, fs=sfreq)[1]) ** 2


def _left_out_sentence(f: np.ndarray, keep: np.ndarray, l_freq, h_freq) -> str:
    """Which edge bent which bins (below the middle of the bins kept, the
    high-pass filter's; above it, the low-pass filter's), in a sentence."""
    middle = float(np.median(f[keep])) if keep.any() else float(np.median(f))
    edges = [f"the high-pass filter at {l_freq:g} Hz"] if l_freq is not None and (~keep & (f < middle)).any() else []
    if h_freq is not None and (~keep & (f >= middle)).any():
        edges.append(f"the low-pass filter at {h_freq:g} Hz")
    return (f"bins whose power {' and '.join(edges)} ([Filtering]) changes by more than "
            f"{FILTER_TOLERANCE * 100:g} percent are left out of the fit")


def filter_response(freqs, sfreq: float, filtering: Optional[dict]) -> Tuple[Optional[np.ndarray], str]:
    """Which bins of ``freqs`` keep their power within :data:`FILTER_TOLERANCE`
    of what it was under the filter ``filtering`` (``[Filtering]`` as MEEGqc
    reads it, and as :func:`meg_qc.calculation.initial_meg_qc._filter`
    applies it: MNE's filter, its default zero phase, an IIR filter forward
    and backward), and a sentence saying which bins it leaves out (""
    when none). ``(None, "")`` without filtering."""
    if not filtering or filtering.get("apply_filtering") is not True:
        return None, ""
    l_freq, h_freq = _filter_edges(filtering, sfreq)
    if l_freq is None and h_freq is None:
        return None, ""
    f = np.asarray(freqs, dtype=float)
    keep = np.abs(_power_gain(f, sfreq, l_freq, h_freq, filtering.get("method", "iir")) - 1.0) <= FILTER_TOLERANCE
    return keep, ("" if keep.all() else _left_out_sentence(f, keep, l_freq, h_freq))


@dataclass
class TypeSlope:
    """One channel type's slope in a recording: each channel's fit and the
    fit of the type's average power spectrum (the recording's global
    value), with the channels' median and interquartile range."""

    channels: AperiodicFit
    average: AperiodicFit
    poor_r_squared: float
    summary: Dict[str, Optional[float]] = field(default_factory=dict)


def _number(value) -> Optional[float]:
    value = float(value)
    return value if np.isfinite(value) else None


def type_slope(freqs, power, names: Sequence[str], *, low: float, high: float, line_freq: Optional[float],
               method: str, keep: Optional[np.ndarray], poor_r_squared: float) -> TypeSlope:
    """:class:`TypeSlope` of one channel type: ``power`` its channels by
    ``freqs`` (power spectral density); the average is the mean of the
    channels' power, fitted as one spectrum (never pooled across types)."""
    p = np.atleast_2d(np.asarray(power, dtype=float))
    channels = fit(freqs, p, names, low=low, high=high, line_freq=line_freq, method=method, keep=keep)
    average = fit(freqs, p.mean(axis=0, keepdims=True), ("average",), low=low, high=high,
                  line_freq=line_freq, method=method, keep=keep)
    e = channels.exponent[np.isfinite(channels.exponent)]
    r2 = channels.r_squared
    summary: Dict[str, Optional[float]] = {
        "exponent": _number(average.exponent[0]),
        "offset": _number(average.offset[0]),
        "r_squared": _number(average.r_squared[0]),
        "exponent_median": float(np.median(e)) if e.size else None,
        "exponent_q25": float(np.percentile(e, 25)) if e.size else None,
        "exponent_q75": float(np.percentile(e, 75)) if e.size else None,
        "poor_fits": int(np.sum(np.isfinite(r2) & (r2 < poor_r_squared))),
        "channels_fitted": int(e.size),
        "channels": int(len(names)),
    }
    return TypeSlope(channels, average, poor_r_squared, summary)


__all__ = ["AperiodicFit", "DEFAULTS", "FILTER_TOLERANCE", "LINE_HALF_WIDTH", "METHODS", "MIN_BINS",
           "TypeSlope", "filter_response", "fit", "fit_range", "spectral_model", "type_slope"]
