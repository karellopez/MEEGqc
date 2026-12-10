"""GQI 2's Line noise family (9.4): the line frequency, its harmonics and the
environmental frequencies of the settings, each in dB above the channel's
own background, per channel and per piece of the recording (ten seconds by
default), so that noise near a few channels or switching on for a while is
seen as well as noise everywhere.

A peak is the strongest bin within :data:`PEAK_HALF_WIDTH` of its frequency;
the background is a straight line in log-log fitted to the bins 2 to 5 Hz
on either side (a local aperiodic fit: the spectrum's 1/f shape is a straight
line over so few hertz, where a fit over the whole band would bend away from
it at 50 or 100 Hz), and the peak's dB is ``10 log10(peak / background)`` of
the power, the same number as ``20 log10`` of the amplitude. Spectra are
Welch's with windows of a fixed length (:data:`LINE_RESOLUTION`), so a line's
dB means the same at every sampling rate. Summarized per channel type, and over
every channel of the types the recording has, as the typical level (the
median over the channel-pieces of each one's strongest line) and the extent
(the percent of channel-pieces above the threshold).

The cHPI coils' frequencies (read from the recording) and the peaks the PSD
measure found elsewhere (brain rhythms among them) are reported and never
measured as line noise.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.signal import welch

from meg_qc.calculation.gqi2.amplitude import picks_of
from meg_qc.calculation.gqi2.definitions import FLANK, FLANK_GUARD, LINE_RESOLUTION, PEAK_HALF_WIDTH

#: The frequencies considered as a line frequency when the recording and the
#: PSD measure name none, and how far (dB) one must stand above the median
#: spectrum's background to be taken as it (a quarter of the threshold's
#: default would be noise's own wobble).
LINE_CANDIDATES = (50.0, 60.0)
LINE_DETECTION_DB = 6.0


def targets(line: Optional[float], environmental: Sequence[float], highest: float,
            guards: Sequence[float] = ()) -> List[float]:
    """The frequencies measured: the line frequency and its harmonics, and
    ``environmental``, those whose background fits below ``highest`` (Hz),
    none within :data:`FLANK_GUARD` of a cHPI frequency (``guards``)."""
    found = []
    if line:
        found += [k * float(line) for k in range(1, int(highest // float(line)) + 1)]
    found += [float(f) for f in environmental]
    keep = [f for f in sorted(set(found)) if FLANK[1] < f <= highest - FLANK[1]]
    return [f for f in keep if all(abs(f - g) > FLANK_GUARD for g in guards)]


def piece_spectra(raw, names, seconds: float, highest: float):
    """``(frequencies, spectra)`` of every whole piece of ``seconds`` of
    ``raw`` (read lazily) for the channels ``names``: each piece's Welch
    power spectrum (channels by frequencies, up to ``highest`` Hz). A
    recording shorter than one piece gives its whole length as one, when it
    holds two of Welch's windows."""
    picks = picks_of(raw, names)
    sfreq = raw.info["sfreq"]
    n = max(int(round(sfreq / LINE_RESOLUTION)), 8)
    size = max(int(round(seconds * sfreq)), n)
    count = raw.n_times // size or (1 if raw.n_times >= 2 * n else 0)
    for k in range(count):
        stop = raw.n_times if count == 1 and raw.n_times < size else (k + 1) * size
        data = raw.get_data(picks=picks, start=k * size, stop=stop)
        freqs, power = welch(data, fs=sfreq, window="hann", nperseg=n, noverlap=n // 2, axis=-1)
        keep = freqs <= highest
        yield freqs[keep], power[:, keep]


def _background(freqs: np.ndarray, power: np.ndarray, f: float, guards: Sequence[float]) -> Optional[np.ndarray]:
    """Each channel's background power at ``f``: a line in log-log fitted to
    the bins :data:`FLANK` away on either side, none within
    :data:`FLANK_GUARD` of another frequency of ``guards``. None when fewer
    than three bins remain."""
    distance = np.abs(freqs - f)
    used = (distance >= FLANK[0]) & (distance <= FLANK[1]) & (freqs > 0)
    for g in guards:
        if g != f:
            used &= np.abs(freqs - g) > FLANK_GUARD
    if used.sum() < 3:
        return None
    x = np.column_stack([np.ones(used.sum()), np.log10(freqs[used])])
    logs = np.log10(np.maximum(power[:, used], np.finfo(float).tiny)).T
    coef = np.linalg.lstsq(x, logs, rcond=None)[0]
    return 10.0 ** (coef[0] + coef[1] * np.log10(f))


def db_above_background(freqs: np.ndarray, power: np.ndarray, measured: Sequence[float],
                        guards: Sequence[float]) -> np.ndarray:
    """Each channel's peak at each frequency of ``measured`` in dB above its
    background (channels by frequencies; NaN where no background fits)."""
    out = np.full((power.shape[0], len(measured)), np.nan)
    every = list(measured) + list(guards)
    for j, f in enumerate(measured):
        near = np.abs(freqs - f) <= PEAK_HALF_WIDTH
        background = _background(freqs, power, f, every)
        if background is None or not near.any():
            continue
        peak = power[:, near].max(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[:, j] = 10.0 * np.log10(peak / background)
    return out


def _median(values: np.ndarray) -> Optional[float]:
    finite = values[np.isfinite(values)]
    return round(float(np.median(finite)), 4) if finite.size else None


class TypeLines:
    """One channel type's dB above the background, piece by piece: the
    strongest measured frequency of each channel-piece, each frequency's own,
    and the cHPI frequencies' (reported only)."""

    def __init__(self, names: List[str]):
        self.names = names
        self.strongest: List[np.ndarray] = []
        self.each: List[np.ndarray] = []
        self.chpi: List[np.ndarray] = []

    def add(self, freqs, power, measured, chpi) -> None:
        each = db_above_background(freqs, power, measured, chpi)
        self.each.append(each)
        with np.errstate(all="ignore"):
            self.strongest.append(np.nanmax(each, axis=1) if each.shape[1] else np.full(len(self.names), np.nan))
        self.chpi.append(db_above_background(freqs, power, chpi, measured))

    def values(self) -> np.ndarray:
        """The strongest measured frequency's dB, channels by pieces."""
        return np.column_stack(self.strongest) if self.strongest else np.zeros((len(self.names), 0))

    def record(self, measured, chpi, threshold: float, share: float) -> dict:
        """The type's record: its typical level and extent, each frequency's
        typical dB, the channels and pieces above ``threshold``."""
        if not self.strongest:
            return {"level_db": None, "extent_percent": None}
        values = self.values()
        finite = np.isfinite(values)
        above = finite & (values > threshold)
        level, extent = level_and_extent(values, threshold)
        each = np.stack(self.each, axis=2) if self.each else np.zeros((len(self.names), 0, 0))
        chpi_db = np.stack(self.chpi, axis=2) if self.chpi else np.zeros((len(self.names), 0, 0))
        return {
            "level_db": level,
            "extent_percent": extent,
            "n_pieces": int(values.shape[1]),
            "frequencies_db": {f"{f:g}": _median(each[:, j, :]) for j, f in enumerate(measured)},
            "chpi_db": {f"{f:g}": _median(chpi_db[:, j, :]) for j, f in enumerate(chpi)},
            "channels_above": [n for n, row in zip(self.names, above) if row.mean() > 0.5],
            "pieces_above": [int(k) for k in np.flatnonzero(100.0 * above.mean(axis=0) >= share)],
        }


def level_and_extent(values: np.ndarray, threshold: float) -> tuple:
    """The typical level (median dB) of channel-pieces and their extent
    (percent above ``threshold``): ``(None, None)`` without a finite value."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None, None
    return round(float(np.median(finite)), 4), round(100.0 * float(np.mean(finite > threshold)), 4)


def line_frequency(given: Optional[float], info_line: Optional[float], spectra: Dict[str, tuple]):
    """The line frequency and where it came from: the PSD measure's
    (``given``: the recording's, or the peak of its spectrum), else the
    recording's information, else whichever of 50 and 60 Hz stands higher in
    the median spectrum of the first pieces (``spectra``: type -> (freqs,
    power)); ``(None, "")`` when none can be said."""
    if given:
        return float(given), "the PSD measure"
    if info_line:
        return float(info_line), "the recording"
    best, best_db = None, LINE_DETECTION_DB
    for freqs, power in spectra.values():
        median = np.median(power, axis=0, keepdims=True)
        db = db_above_background(freqs, median, LINE_CANDIDATES, ())[0]
        for f, value in zip(LINE_CANDIDATES, db):
            if np.isfinite(value) and value > best_db:
                best, best_db = f, value
    return (best, "the peak of the median spectrum") if best else (None, "")


def _frequencies_of(details) -> List[float]:
    """The frequencies a PSD block's details are keyed by."""
    found = []
    for key in details if isinstance(details, dict) else ():
        try:
            found.append(float(key))
        except ValueError:
            continue
    return found


def other_peaks(psd_simple: Optional[dict], measured: Sequence[float]) -> Dict[str, List[float]]:
    """The peaks the PSD measure found in each type's average spectrum that
    are not measured here (brain rhythms among them): reported, never
    penalized."""
    out = {}
    for kind, block in ((psd_simple or {}).get("PSD_global") or {}).items():
        if isinstance(block, dict) and isinstance(block.get("details"), dict):
            out[kind] = sorted(f for f in _frequencies_of(block["details"])
                               if all(abs(f - m) > FLANK_GUARD for m in measured))
    return out
