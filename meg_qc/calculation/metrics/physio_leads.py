"""ECG and EOG recorded on channels typed EEG.

Some MEG recordings type their ECG and EOG leads as EEG: MOUS records the
ECG on EEG059 and the EOG on EEG057 (horizontal) and EEG058 (vertical), all
typed EEG in the data and in channels.tsv. MEEGqc then saw no ECG and no
EOG. This module finds them by what they carry:

- an ECG: heartbeats (MNE's QRS detector) at 40 to 180 per minute, at
  regular intervals, standing out from the channel's noise;
- an EOG: blinks (:mod:`meg_qc.calculation.metrics.blinks`). A horizontal
  EOG carries saccades, not blinks, and is not needed for the EOG metric.

The ECG is decided first: an ECG lead's waves can look like blinks.

Only MEG recordings with a few EEG-typed channels are searched (at most
:data:`MAX_EEG_CHANNELS`): those are leads. A real EEG cap carries blinks on
its frontal channels and heartbeats near the neck, and is never searched.

Found channels are named with what they carry, ``EEG059 (ECG)``. MEEGqc never
changes the recording's channel types or its channels.tsv: relabelling the
source is a job for BIDS Manager or a curator. The settings
``[ECG] eeg_typed_channels`` and ``[EOG] eeg_typed_channels`` decide what
happens with what is found: ``suggest`` (the default) names it in the log
and the report, ``use`` also uses it, ``off`` does not look.

Measured (MEEGqc 1.3, plan step M1.3) on MOUS sub-A2004 (2 recordings),
CamCAN and one recording of each of 9 EEG datasets (503 channels): the ECG
leads (MOUS EEG059, CamCAN ECG063) had 0.99 to 1.00 of their intervals
regular and R waves 10 to 15 times their noise; every EEG and EOG channel
0.38 or less. The rule named one EEG-dataset channel ECG: ds007347's
EKG2, which is an ECG lead typed EEG.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

from meg_qc.calculation.metrics import blinks

#: The most EEG-typed channels a MEG recording may have for them to be leads.
MAX_EEG_CHANNELS = 16
#: Heart rates a person can have (per minute).
HEART_RATE = (40.0, 180.0)
#: Share of the intervals within 20 % of their median: a heart beats regularly.
MIN_REGULAR_SHARE = 0.8
#: R waves (5-35 Hz) over the channel's robust noise.
MIN_TIMES_NOISE = 5.0
#: What the settings ``eeg_typed_channels`` may say.
MODES = ("off", "suggest", "use")


@dataclass
class Heartbeats:
    """The heartbeats found on one channel, and whether they are heartbeats."""

    name: str
    events: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # samples from the data's start
    rate_per_min: float = 0.0
    regular_share: float = 0.0
    times_noise: float = 0.0
    problem: str = ""
    display_name: str = ""

    @property
    def usable(self) -> bool:
        return not self.problem

    @property
    def shown(self) -> str:
        return self.display_name or self.name

    def details(self) -> str:
        """What was found on the channel, without its name."""
        if len(self.events) == 0:
            return "no heartbeats."
        text = (f"{len(self.events)} heartbeats ({self.rate_per_min:.0f} per minute), "
                f"{self.regular_share:.0%} of the intervals regular, R waves {self.times_noise:.0f} "
                f"times its noise")
        return text + (f"; not an ECG: {self.problem}." if self.problem else ".")

    def describe(self) -> str:
        """One line: the channel and what was found on it."""
        return f"{self.shown}: {self.details()}"


def ecg_filter_length(n_samples: int, sfreq: float) -> int:
    """The length of the filter MNE's ECG detection (find_ecg_events) filters
    ``n_samples`` with: MNE's own, ``"10s"``, which MNE makes the next power of
    two of 10 s of samples (its filter runs forward and back: 16,384 at 1,000
    Hz, 8,192 at 600 Hz), cut to the data's length so it is never longer than
    the data. MNE's for data at least that long; on a 10 s recording MNE's was
    longer than the data and warned "distortion is likely" (C3.5)."""
    return int(min(2 ** int(np.ceil(np.log2(np.ceil(10.0 * sfreq)))), n_samples))


def find_heartbeats(raw, **kwargs):
    """``mne.preprocessing.find_ecg_events(raw, **kwargs)`` with its filter fitted
    to the data (:func:`ecg_filter_length`)."""
    import mne

    length = ecg_filter_length(raw.n_times, raw.info["sfreq"])
    return mne.preprocessing.find_ecg_events(raw, filter_length=length, **kwargs)


def heartbeats(name: str, signal: np.ndarray, sfreq: float) -> Heartbeats:
    """The heartbeats of one channel (``signal`` in volts), found by MNE's
    QRS detector, and why they are not heartbeats when they are not."""
    import mne

    signal = np.asarray(signal, dtype=float).reshape(-1)
    if signal.size < int(10 * sfreq) or np.ptp(signal) == 0:
        return Heartbeats(name=name, problem="the channel is flat or too short")
    raw = mne.io.RawArray(signal[np.newaxis], mne.create_info(["lead"], sfreq, ["ecg"]), verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found, _, _ = find_heartbeats(raw, ch_name="lead", verbose=False)
        band = mne.filter.filter_data(signal, sfreq, 5.0, 35.0, verbose=False)
    events = np.asarray(found[:, 0] - raw.first_samp, dtype=int)
    minutes = signal.size / float(sfreq) / 60.0
    out = Heartbeats(name=name, events=events, rate_per_min=len(events) / minutes)
    if len(events) > 3:
        intervals = np.diff(events) / float(sfreq)
        median = np.median(intervals)
        out.regular_share = float(np.mean(np.abs(intervals - median) <= 0.2 * median))
    noise = 1.4826 * float(np.median(np.abs(band - np.median(band))))
    out.times_noise = float(np.median(np.abs(band[events]))) / noise if noise > 0 and len(events) else 0.0
    out.problem = _why_not_heartbeats(out)
    return out


def _why_not_heartbeats(h: Heartbeats) -> str:
    lo, hi = HEART_RATE
    if len(h.events) == 0:
        return "no heartbeats"
    if not lo <= h.rate_per_min <= hi:
        return f"{h.rate_per_min:.0f} per minute is not a heart rate ({lo:g} to {hi:g})"
    if h.regular_share < MIN_REGULAR_SHARE:
        return f"only {h.regular_share:.0%} of the intervals are regular (at least {MIN_REGULAR_SHARE:.0%})"
    if h.times_noise < MIN_TIMES_NOISE:
        return f"the R waves are only {h.times_noise:.1f} times the noise (at least {MIN_TIMES_NOISE:g})"
    return ""


def candidate_channels(raw) -> List[str]:
    """The EEG-typed channels of a MEG recording that has a few of them
    (at most :data:`MAX_EEG_CHANNELS`); none for EEG recordings and caps."""
    import mne

    if len(mne.pick_types(raw.info, meg=True, eeg=False, exclude=[])) == 0:
        return []
    eeg = [raw.ch_names[i] for i in mne.pick_types(raw.info, meg=False, eeg=True, exclude=[])]
    return eeg if 0 < len(eeg) <= MAX_EEG_CHANNELS else []


def ecg_leads(raw, names: Sequence[str] = None) -> List[Heartbeats]:
    """The heartbeats of every candidate channel (default:
    :func:`candidate_channels`), the ECG leads first, named ``EEG059 (ECG)``."""
    names = list(candidate_channels(raw) if names is None else names)
    if not names:
        return []
    sfreq = raw.info["sfreq"]
    found = [heartbeats(n, x, sfreq) for n, x in zip(names, raw.get_data(picks=names))]
    for h in found:
        if h.usable:
            h.display_name = label(h.name, "ECG")
    return sorted(found, key=lambda h: (not h.usable, -h.times_noise))


def eog_leads(raw, names: Sequence[str] = None) -> List[blinks.ChannelBlinks]:
    """The blinks of every candidate channel that is not an ECG lead, the
    ones carrying blinks first, named ``EEG058 (EOG)``."""
    names = list(candidate_channels(raw) if names is None else names)
    if not names:
        return []
    is_ecg = {h.name for h in ecg_leads(raw, names) if h.usable}
    rest = [n for n in names if n not in is_ecg]
    if not rest:
        return []
    ranked = blinks.rank_raw_channels(raw, rest)
    for ch in ranked:
        if ch.usable:
            ch.display_name = label(ch.name, "EOG")
    return ranked


@dataclass
class Leads:
    """What the EEG-typed channels of a recording carry."""

    ecg: List[Heartbeats] = field(default_factory=list)
    eog: List[blinks.ChannelBlinks] = field(default_factory=list)


def find_leads(raw, names: Sequence[str] = None) -> Leads:
    """ECG and EOG among ``names`` (default: :func:`candidate_channels`)."""
    return Leads(ecg=ecg_leads(raw, names), eog=eog_leads(raw, names))


def label(name: str, kind: str) -> str:
    """How a lead found by its content is named everywhere: ``EEG059 (ECG)``."""
    return f"{name} ({kind})"


def mode_of(params: dict) -> str:
    """The ``eeg_typed_channels`` setting of a metric's parameters."""
    mode = str(params.get("eeg_typed_channels", "suggest") or "suggest").strip().lower()
    if mode not in MODES:
        raise ValueError(f"eeg_typed_channels = {mode!r}: it must be one of {', '.join(MODES)}.")
    return mode
