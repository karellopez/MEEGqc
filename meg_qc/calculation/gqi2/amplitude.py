"""GQI 2's Channels and Segments families, from one pass over the amplitude
copy (the data the STD measure reads: high-passed, low-passed, resampled)
and one over the recording as recorded (stuck or saturated stretches).

Channels (9.3): the percent of a type's channels that are flat (their level
as recorded below an absolute floor of what they measure, or repeating
their previous sample more than half of the time: stuck or saturated) or
unusually variable (a
robust outlier: their level this many robust standard deviations above their
type's median), kept apart and as their union. A channel's level is its
robust amplitude, PREP's (Bigdely-Shamlo et al. 2015): its interquartile
range scaled to a standard deviation, here in every segment and its median
over them. Not the peak-to-peak amplitude: MEEGqc's documented PtP reads a
channel with one large slow excursion as 0.0 (no peak stands out on the other
side), so a noisy channel would read as flat (PROGRESS 2.4, the PtP rewrite's
finding (1)). Not the whole-recording STD either: blinks, heartbeats, muscle
bursts and jumps, which their own families score, raise it on the channels
near them, so the frontal channels of a recording with many blinks would be
"unusually variable"; the median segment's interquartile range barely moves
with them, and a broken channel is broken in every segment.

Segments (9.4): the whole recording cut into segments of equal length,
whatever its events (an experiment's events cover some of the time, overlap
and leave the rest out: no percent of time can be read from them), each lost
when one of its channels jumps or is stuck, or when many of a type's channels
are unusually variable, or flat, at once; judged on the channels the Channels
family found working, so that a broken channel is counted once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from meg_qc.calculation.gqi2.definitions import MIN_CHANNELS_AT_ONCE, STUCK_MIN_SAMPLES, STUCK_MIN_SECONDS
from meg_qc.calculation.loading import read_span

#: FIFF units: what each channel measures (tesla, tesla per meter, volt), and
#: the floor setting it is flat below.
FIELD_UNIT = 112
_FLOOR_OF_UNIT = {FIELD_UNIT: "flat_floor_field", 201: "flat_floor_gradient", 107: "flat_floor_eeg"}
#: Segments read at a time, at most (a piece of about ten seconds).
_PIECE_SECONDS = 10.0
#: The robust standard deviation of a normal distribution per median absolute deviation.
MAD_SCALE = 1.4826
#: ... and per interquartile range (PREP's robust channel amplitude).
IQR_SCALE = 0.7413


@dataclass
class Windows:
    """One channel type's segments: each channel's STD, robust standard
    deviation (:data:`IQR_SCALE` times its interquartile range) and largest
    sample-to-sample step in every segment (channels by segments), its STD
    over the whole analyzed recording, and what each channel measures (FIFF
    unit)."""

    names: List[str]
    std: np.ndarray
    step: np.ndarray
    whole_std: np.ndarray
    units: List[int]
    seconds: float
    robust: Optional[np.ndarray] = None
    stuck: Optional[np.ndarray] = None
    good: Optional[np.ndarray] = None

    #: Each channel's robust amplitude as recorded (:func:`recorded_windows`).
    recorded: Optional[np.ndarray] = None
    #: The share of each channel's samples, as recorded, that repeat the one before.
    repeats: Optional[np.ndarray] = None

    def level(self) -> np.ndarray:
        """Each channel's level, its robust amplitude: the median over the
        segments of its robust standard deviation (its STD over the whole
        recording when it has no whole segment)."""
        if self.robust is None or self.robust.shape[1] == 0:
            return self.whole_std
        return np.median(self.robust, axis=1)

    @property
    def n_windows(self) -> int:
        return int(self.std.shape[1]) if self.std.ndim == 2 else 0


def picks_of(raw, names) -> np.ndarray:
    """The indexes of ``names`` in ``raw``, in their order (absent ones left out)."""
    index = {name: k for k, name in enumerate(raw.ch_names)}
    return np.array([index[n] for n in names if n in index], dtype=int)


def _window_samples(seconds: float, sfreq: float) -> int:
    return max(int(round(seconds * sfreq)), 2)


def _piece_stats(data: np.ndarray, n: int, w: int):
    """The STD, the robust standard deviation and the largest step of each
    channel in each of ``n`` segments of ``w`` samples at the start of ``data``."""
    full = data[:, :n * w].reshape(data.shape[0], n, w)
    q25, q75 = np.percentile(full, [25, 75], axis=2)
    return full.std(axis=2), IQR_SCALE * (q75 - q25), np.abs(np.diff(full, axis=2)).max(axis=2)


class _Spread:
    """Each channel's mean and sum of squared deviations over the pieces it
    is read in, combined as they come (Chan, Golub and LeVeque's update):
    its STD over all its samples, without the loss of precision a sum of
    squares has when an offset is large."""

    def __init__(self, n_channels: int):
        self.count = 0
        self.mean = np.zeros(n_channels)
        self.m2 = np.zeros(n_channels)

    def add(self, data: np.ndarray) -> None:
        n = data.shape[1]
        if n == 0:
            return
        mean = data.mean(axis=1)
        m2 = np.square(data - mean[:, None]).sum(axis=1)
        total = self.count + n
        delta = mean - self.mean
        self.m2 = self.m2 + m2 + np.square(delta) * self.count * n / total
        self.mean = self.mean + delta * n / total
        self.count = total

    def std(self) -> np.ndarray:
        return np.sqrt(self.m2 / self.count) if self.count else np.full(self.mean.shape, np.nan)


def _pieces(raw, picks, w: int, n_windows: int):
    """``(first segment, its data)`` of ``raw`` about ten seconds at a time
    (a whole number of segments of ``w`` samples; the last piece runs to the
    recording's end), read lazily (an EDF of mixed rates from whole records:
    :func:`meg_qc.calculation.loading.read_span`)."""
    per_piece = max(1, int(round(_PIECE_SECONDS * raw.info["sfreq"])) // w)
    for first in range(0, max(n_windows, 1), per_piece):
        stop = raw.n_times if first + per_piece >= n_windows else (first + per_piece) * w
        yield first, per_piece, read_span(raw, picks, first * w, stop)


def amplitude_windows(raw, names, seconds: float) -> Windows:
    """One pass over ``raw`` (read lazily, about ten seconds at a time): for
    the channels ``names``, every whole segment of ``seconds``, and each
    channel's STD over all its samples (the population STD, as the STD
    measure's)."""
    picks = picks_of(raw, names)
    w = _window_samples(seconds, raw.info["sfreq"])
    n_windows = raw.n_times // w
    found = ([], [], [])
    spread = _Spread(len(picks))
    for first, per_piece, data in _pieces(raw, picks, w, n_windows):
        spread.add(data)
        n = min(per_piece, n_windows - first)
        if n > 0:
            for into, values in zip(found, _piece_stats(data, n, w)):
                into.append(values)
    std, robust, step = (np.hstack(parts) if parts else np.zeros((len(picks), 0)) for parts in found)
    units = [int(raw.info["chs"][p]["unit"]) for p in picks]
    return Windows([raw.ch_names[p] for p in picks], std, step, spread.std(), units, seconds, robust=robust)


def _longest_equal_run(data: np.ndarray, run: int) -> np.ndarray:
    """Whether each channel (row) of ``data`` holds one value for ``run``
    consecutive samples or more."""
    if data.shape[1] < run:
        return np.zeros(data.shape[0], dtype=bool)
    same = (np.diff(data, axis=1) == 0).astype(np.int32)
    counts = np.cumsum(np.pad(same, ((0, 0), (1, 0))), axis=1)
    width = run - 1
    return (counts[:, width:] - counts[:, :-width] >= width).any(axis=1)


def _robust_sd(data: np.ndarray) -> np.ndarray:
    q25, q75 = np.percentile(data, [25, 75], axis=-1)
    return IQR_SCALE * (q75 - q25)


def recorded_windows(raw, names, seconds: float, n_windows: int) -> tuple:
    """The recording as recorded (cropped as analyzed: no reference, no
    filter, so a dead electrode is still dead under an average reference)
    in the first ``n_windows`` segments of ``seconds``: whether each channel
    of ``names`` is stuck or saturated in each (a run of identical
    consecutive samples of at least :data:`STUCK_MIN_SECONDS` and
    :data:`STUCK_MIN_SAMPLES`), each channel's robust amplitude (the median
    over the segments of its robust standard deviation) and the share of its
    samples that repeat the one before. Channels ``raw`` lacks (a bipolar
    pair's) are never stuck and have no amplitude and no share (NaN).
    ``(stuck, amplitude, repeats)``."""
    sfreq = raw.info["sfreq"]
    w = _window_samples(seconds, sfreq)
    run = max(STUCK_MIN_SAMPLES, int(np.ceil(STUCK_MIN_SECONDS * sfreq)))
    have = set(raw.ch_names)
    rows = np.array([k for k, name in enumerate(names) if name in have], dtype=int)
    stuck = np.zeros((len(names), n_windows), dtype=bool)
    robust = np.full((len(names), n_windows), np.nan)
    repeats = np.full(len(names), np.nan)
    usable = min(n_windows, raw.n_times // w)
    if rows.size == 0 or usable == 0:
        return stuck, np.full(len(names), np.nan), repeats
    picks = picks_of(raw, [names[k] for k in rows])
    same = np.zeros(rows.size)
    for first, per_piece, data in _pieces(raw, picks, w, usable):
        for k in range(first, min(first + per_piece, usable)):
            segment = data[:, (k - first) * w:(k - first + 1) * w]
            stuck[rows, k] = _longest_equal_run(segment, run)
            robust[rows, k] = _robust_sd(segment)
            same += (np.diff(segment, axis=1) == 0).sum(axis=1)
    repeats[rows] = same / (usable * (w - 1))
    return stuck, np.median(robust[:, :usable], axis=1), repeats


def floors_of(units, settings: dict) -> np.ndarray:
    """Each channel's flat floor by what it measures (NaN where MEEGqc
    has none: a Laplacian's V/m2)."""
    return np.array([settings[_FLOOR_OF_UNIT[u]] if u in _FLOOR_OF_UNIT else np.nan for u in units], dtype=float)


def robust_outliers(values: np.ndarray, k: float, among: np.ndarray) -> np.ndarray:
    """Which ``values`` lie more than ``k`` robust standard deviations
    (:data:`MAD_SCALE` times the median absolute deviation of the values
    ``among`` selects) above their median. None when they do not vary."""
    pool = values[among]
    if pool.size == 0:
        return np.zeros(values.shape, dtype=bool)
    median = np.median(pool)
    spread = MAD_SCALE * np.median(np.abs(pool - median))
    if spread <= 0:
        return np.zeros(values.shape, dtype=bool)
    return among & (values > median + k * spread)


def _percent(count, total) -> Optional[float]:
    return round(100.0 * float(count) / total, 4) if total else None


def _mostly_stuck(win: Windows) -> np.ndarray:
    """The channels whose samples, as recorded, repeat the one before more
    than half of the time: stuck or saturated, they do not record (flat),
    whatever their amplitude. (A recording's occasional stretches of repeated
    samples lose segments instead: Segments.)"""
    if win.repeats is None:
        return np.zeros(len(win.names), dtype=bool)
    return np.nan_to_num(win.repeats) > 0.5


def _flat_level(win: Windows, level: np.ndarray) -> np.ndarray:
    """The level a channel is judged flat by: its robust amplitude as
    recorded where known (an average reference gives a dead electrode the
    others' mean), else as analyzed."""
    if win.recorded is None:
        return level
    return np.where(np.isnan(win.recorded), level, win.recorded)


def channel_family_of_type(win: Windows, settings: dict) -> dict:
    """One type's Channels record; ``win.good`` set to the working channels."""
    floors = floors_of(win.units, settings)
    level = win.level()
    stuck = _mostly_stuck(win)
    flat = np.where(np.isnan(floors), False, _flat_level(win, level) < np.nan_to_num(floors)) | stuck
    variable = robust_outliers(level, settings["channel_outlier_k"], ~flat)
    win.good = ~(flat | variable)
    n = len(win.names)
    return {
        "n_channels": n,
        "flat": [name for name, f in zip(win.names, flat) if f],
        "stuck": [name for name, s in zip(win.names, stuck) if s],
        "unusually_variable": [name for name, v in zip(win.names, variable) if v],
        "percent_flat": _percent(flat.sum(), n),
        "percent_unusually_variable": _percent(variable.sum(), n),
        "percent": _percent((flat | variable).sum(), n),
        "flat_floor": None if np.isnan(floors).all() else float(np.nanmax(floors)),
        "median_level": float(np.median(level)) if n else None,
        "median_std": float(np.median(win.whole_std)) if n else None,
    }


def _per_channel_median(values: np.ndarray) -> np.ndarray:
    med = np.median(values, axis=1, keepdims=True)
    return np.where(med > 0, med, np.nan)


def lost_segments(win: Windows, settings: dict) -> Optional[Dict[str, np.ndarray]]:
    """Why each segment of one type is lost, judged on its working
    channels (``win.good``): ``jump``, ``stuck``, ``variable``, ``flat`` (each
    a boolean per segment; the last two only with at least
    :data:`MIN_CHANNELS_AT_ONCE` working channels) and ``lost`` (any). None
    without a working channel or a whole segment."""
    good = win.good if win.good is not None else np.ones(len(win.names), dtype=bool)
    if not good.any() or win.n_windows == 0:
        return None
    ratio, share = settings["segment_variable_ratio"], settings["segment_channel_share"]
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = win.std[good] / _per_channel_median(win.std[good])
        jumps = win.step[good] > settings["jump_ratio"] * _per_channel_median(win.step[good])
    many = good.sum() >= MIN_CHANNELS_AT_ONCE
    why = {
        "jump": jumps.any(axis=0),
        "stuck": (win.stuck[good].any(axis=0) if win.stuck is not None
                  else np.zeros(win.n_windows, dtype=bool)),
        "variable": many & (100.0 * (rel > ratio).mean(axis=0) >= share),
        "flat": many & (100.0 * (rel < 1.0 / ratio).mean(axis=0) >= share),
    }
    why["lost"] = why["jump"] | why["stuck"] | why["variable"] | why["flat"]
    return why


def segment_record_of_type(why: Optional[Dict[str, np.ndarray]], n_windows: int) -> dict:
    """One type's Segments record from :func:`lost_segments`."""
    if why is None:
        return {"n_segments": n_windows, "percent": None}
    record = {"n_segments": n_windows, "percent": _percent(why["lost"].sum(), n_windows)}
    for reason in ("jump", "stuck", "variable", "flat"):
        record[f"percent_{reason}"] = _percent(why[reason].sum(), n_windows)
    record["lost"] = [int(k) for k in np.flatnonzero(why["lost"])]
    return record
