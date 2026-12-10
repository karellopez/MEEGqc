"""Blinks in an electro-oculogram: which channel carries them, and where they are.

A blink shows in an EOG channel as a peak that rises steeply, falls back to
where it started within about half a second and stands far above the
channel's noise. A saccade is a step that does not come back; a heartbeat
picked up by an electrode is a peak at a steady rhythm; a flat or unconnected
channel has peaks no larger than its noise. So the channel that carries the
blinks is the one with the most blink-shaped peaks at a plausible rate,
large enough to be blinks (the approach of BLINKER: Kleifges, Bigdely-Shamlo,
Kerick and Robbins 2017, Front. Neurosci. 11:12).

Chosen by measurement (MEEGqc 1.3, plan step M1.2). On 15 recordings whose
blink channel is known (CamCAN, ds000246, ds000247, ds005356, ds006035) this
rule chose right 15 times; MNE's rule (the strongest 2-45 Hz signal) 13, the
highest kurtosis 9 and the first channel (what MEEGqc used before) 5. MNE's
rule fails where an artifact is stronger than the blinks, and nothing but
this rule can say that no channel carries blinks.

Everything here works on plain arrays in volts; :func:`rank_channels` reads
them from a recording.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np
from scipy.signal import find_peaks

#: Rate the shape is judged at (Hz): fast enough for a blink's edges.
SHAPE_RATE = 250.0
#: Blinks per minute a person can make; outside it the peaks are something else.
RATE_RANGE = (1.0, 60.0)
#: Intervals more regular than this (standard deviation over mean), at a heart's
#: rate, are heartbeats picked up by the electrode, not blinks.
MIN_INTERVAL_VARIATION = 0.25
#: The slowest heart rate the rhythm rule applies at (per minute). Slower steady
#: peaks can be blinks paced by a task (a blink after every trial).
HEART_RATE_FROM = 40.0
#: A blink in an EOG is tens to hundreds of microvolts.
MIN_AMPLITUDE_V = 20e-6
#: A blink's amplitude over the channel's robust noise (bumps below it are noise).
MIN_TIMES_NOISE = 6.0
#: Candidate peaks stand out this many robust standard deviations.
CANDIDATE_PROMINENCE = 5.0


@dataclass
class ChannelBlinks:
    """The blinks found on one channel, and whether they are blinks at all."""

    name: str
    events: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # samples from the data's start
    polarity: int = 1            # 1: blinks point up; -1: down
    rate_per_min: float = 0.0
    amplitude: float = 0.0       # median blink amplitude, volts
    noise: float = 0.0           # robust noise level of the 1-10 Hz signal, volts
    problem: str = ""            # why this channel does not carry blinks ("" when it does)
    display_name: str = ""       # how texts name it when not by its name (``EEG058 (EOG)``)

    @property
    def usable(self) -> bool:
        return not self.problem

    @property
    def shown(self) -> str:
        return self.display_name or self.name

    @property
    def times_noise(self) -> float:
        return self.amplitude / self.noise if self.noise > 0 else float("inf")

    def details(self) -> str:
        """What was found on the channel, without its name."""
        n = len(self.events)
        if n == 0:
            return "no blink-shaped peaks."
        found = (f"{n} blink-shaped peak{'s' if n != 1 else ''} "
                 f"({self.rate_per_min:.1f} per minute), median {microvolts(self.amplitude)}, "
                 f"{self.times_noise:.0f} times its noise, pointing {'up' if self.polarity > 0 else 'down'}")
        return found + (f"; not blinks: {self.problem}." if self.problem else ".")

    def describe(self) -> str:
        """One line: the channel and what was found on it."""
        return f"{self.shown}: {self.details()}"


def microvolts(volts: float) -> str:
    """``volts`` in microvolts: whole numbers from 10 µV, one decimal below."""
    uv = volts * 1e6
    return f"{uv:.0f} µV" if abs(uv) >= 10 else f"{uv:.1f} µV"


def _filter(x: np.ndarray, sfreq: float, l_freq, h_freq) -> np.ndarray:
    import mne
    with warnings.catch_warnings():
        # A short recording is shorter than a 0.1 Hz filter: MNE pads it and says so.
        warnings.simplefilter("ignore")
        return mne.filter.filter_data(np.asarray(x, dtype=float), sfreq, l_freq, h_freq,
                                      phase="zero-double", fir_window="hann", fir_design="firwin2",
                                      verbose=False)


def _prepare(signal: np.ndarray, sfreq: float):
    """``(shape, candidates, rate, step)``: the signal below 20 Hz at about
    :data:`SHAPE_RATE` with drifts below 0.1 Hz removed (blinks keep their
    form, steps stay steps), and its 1-10 Hz band where peaks are looked for."""
    step = max(1, int(sfreq // SHAPE_RATE))
    low = _filter(signal, sfreq, None, min(20.0, sfreq / 2.0 - 1.0))[::step]
    rate = sfreq / step
    return _filter(low, rate, 0.1, None), _filter(low, rate, 1.0, 10.0), rate, step


def _r_squared(t: np.ndarray, v: np.ndarray) -> float:
    if len(v) < 3:
        return 0.0
    r = np.corrcoef(t, v)[0, 1]
    return float(r * r) if np.isfinite(r) else 0.0


def blink_amplitude(y: np.ndarray, p: int, rate: float) -> float:
    """The amplitude of the blink at sample ``p`` of the oriented signal
    ``y`` (blinks pointing up), or 0 when the peak is not blink-shaped.

    Blink-shaped: it rises from the level before it and comes back to within
    a fifth of its height within 0.6 s, lasts 0.08 to 0.8 s at its base and
    0.03 to 0.4 s at half its height, and both edges (from 20 to 80 % of its
    height) are straight lines (r squared at least 0.81)."""
    pre0, pre1 = int(p - 0.5 * rate), int(p - 0.15 * rate)
    if pre0 < 0 or p + int(0.6 * rate) >= len(y):
        return 0.0
    base = float(np.median(y[pre0:pre1]))
    a = float(y[p] - base)
    if a <= 0:
        return 0.0
    lim = max(0, p - int(0.4 * rate))
    left = np.flatnonzero(y[lim:p] <= base + 0.1 * a)
    right = np.flatnonzero(y[p:p + int(0.6 * rate)] <= base + 0.2 * a)
    if left.size == 0 or right.size == 0:
        return 0.0                      # never came back: a step, not a blink
    start, end = lim + left[-1], p + right[0]
    if not 0.08 <= (end - start) / rate <= 0.8:
        return 0.0
    high = np.flatnonzero(y[start:end + 1] >= base + 0.5 * a)
    if not 0.03 <= (high[-1] - high[0] + 1) / rate <= 0.4:
        return 0.0
    for lo, hi in ((start, p), (p, end)):
        t = np.arange(lo, hi + 1)
        v = y[lo:hi + 1]
        edge = (v >= base + 0.2 * a) & (v <= base + 0.8 * a)
        if _r_squared(t[edge], v[edge]) < 0.81:
            return 0.0
    return a


def _blinks_of_polarity(y: np.ndarray, c: np.ndarray, rate: float, noise: float) -> list:
    """The blinks of a signal turned so they point up (``y`` its shape,
    ``c`` its candidates' band): ``[(sample, amplitude)]``."""
    peaks, _ = find_peaks(c, prominence=CANDIDATE_PROMINENCE * noise if noise > 0 else None,
                          distance=max(1, int(0.25 * rate)))
    found = [(p, blink_amplitude(y, int(p), rate)) for p in peaks]
    # A blink stands far above the noise; a smaller blink-shaped bump is noise.
    return [(p, a) for p, a in found if a > 0 and a >= MIN_TIMES_NOISE * noise]


def _blinks_either_way(shape: np.ndarray, cand: np.ndarray, rate: float, noise: float) -> tuple:
    """The polarity that finds more blinks (up first, on a tie), and its
    blinks: ``(polarity, [(sample, amplitude)])``."""
    best = None
    for polarity in (1, -1):
        found = _blinks_of_polarity(shape * polarity, cand * polarity, rate, noise)
        if best is None or len(found) > len(best[1]):
            best = (polarity, found)
    return best


def channel_blinks(name: str, signal: np.ndarray, sfreq: float) -> ChannelBlinks:
    """The blinks of one channel (``signal`` in volts), with the polarity
    that finds more of them, and why they are not blinks when they are not."""
    signal = np.asarray(signal, dtype=float).reshape(-1)
    minutes = signal.size / float(sfreq) / 60.0
    if signal.size < int(2 * sfreq) or not np.any(np.isfinite(signal)) or np.ptp(signal) == 0:
        return ChannelBlinks(name=name, problem="the channel is flat or too short")
    shape, cand, rate, step = _prepare(signal, sfreq)
    noise = 1.4826 * float(np.median(np.abs(cand - np.median(cand))))
    polarity, found = _blinks_either_way(shape, cand, rate, noise)
    events = np.asarray([p for p, _ in found], dtype=int) * step
    amplitude = float(np.median([a for _, a in found])) if found else 0.0
    result = ChannelBlinks(name=name, events=events, polarity=polarity,
                           rate_per_min=round(len(events) / minutes, 1) if minutes > 0 else 0.0,
                           amplitude=amplitude, noise=noise)
    result.problem = _why_not_blinks(result, sfreq)
    return result


def _why_not_blinks(ch: ChannelBlinks, sfreq: float) -> str:
    if len(ch.events) == 0:
        return "no blink-shaped peaks"
    lo, hi = RATE_RANGE
    if ch.rate_per_min < lo:
        return f"{ch.rate_per_min:.1f} per minute is too few for blinks (at least {lo:g})"
    if ch.rate_per_min > hi:
        return f"{ch.rate_per_min:.1f} per minute is too many for blinks (at most {hi:g})"
    if len(ch.events) >= 5 and ch.rate_per_min >= HEART_RATE_FROM:
        intervals = np.diff(np.sort(ch.events)) / float(sfreq)
        if np.std(intervals) / np.mean(intervals) < MIN_INTERVAL_VARIATION:
            return "the peaks come at a steady rhythm at a heart's rate, like heartbeats"
    if ch.amplitude < MIN_AMPLITUDE_V:
        return (f"the peaks are {microvolts(ch.amplitude)}, too small for blinks "
                f"(at least {microvolts(MIN_AMPLITUDE_V)})")
    return ""


def rank_channels(signals: Sequence[np.ndarray], names: Sequence[str], sfreq: float) -> List[ChannelBlinks]:
    """Every channel's blinks, the channels carrying blinks first (most
    blinks first), then the others."""
    found = [channel_blinks(n, s, sfreq) for n, s in zip(names, signals)]
    return sorted(found, key=lambda ch: (not ch.usable, -len(ch.events)))


def rank_raw_channels(raw, names: Sequence[str]) -> List[ChannelBlinks]:
    """:func:`rank_channels` on channels of an MNE recording."""
    names = [n for n in names if n in raw.ch_names]
    if not names:
        return []
    return rank_channels(raw.get_data(picks=list(names)), names, raw.info["sfreq"])


def summary_lines(ranked: Sequence[ChannelBlinks]) -> List[str]:
    """Which channel carries the blinks and what was found on each, one line
    per channel, for logs and reports."""
    if not ranked:
        return ["No EOG channel to look for blinks on."]
    if ranked[0].usable:
        head = f"Blinks were found on {ranked[0].shown}, the channel with the most blink-shaped peaks."
    else:
        head = "No EOG channel carries blinks."
    return [head] + [ch.describe() for ch in ranked]
