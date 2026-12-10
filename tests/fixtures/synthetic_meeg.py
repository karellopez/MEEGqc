"""Synthetic MEG and EEG recordings for the calculation's tests without data:
heartbeats, blinks, muscle bursts and stimulus events of known times and
sizes mixed into channels of known types, saved as FIF files.

Loaded by path (``importlib``), as the other modules of tests/fixtures."""
from __future__ import annotations

import os
from typing import Optional

import mne
import numpy as np

#: The heart rate of every synthetic recording, beats per minute.
HEART_RATE = 72.0
#: A blink every this many seconds.
BLINK_EVERY = 4.0


def heartbeat(t: np.ndarray, rate: float = HEART_RATE, width: float = 0.012):
    """A heartbeat-shaped signal (an R wave and a small S wave) at ``rate``
    beats per minute, and the beats' times."""
    beats = np.arange(0.4, t[-1] - 0.2, 60.0 / rate)
    sig = np.zeros_like(t)
    for b in beats:
        sig += np.exp(-0.5 * ((t - b) / width) ** 2) - 0.25 * np.exp(-0.5 * ((t - b - 0.05) / (2 * width)) ** 2)
    return sig, beats


def blinks(t: np.ndarray, every: float = BLINK_EVERY):
    """Blink-shaped bumps (0.08 s wide) every ``every`` seconds, and their times."""
    times = np.arange(1.5, t[-1] - 1.0, every)
    sig = np.zeros_like(t)
    for b in times:
        sig += np.exp(-0.5 * ((t - b) / 0.08) ** 2)
    return sig, times


def muscle(t: np.ndarray, sfreq: float, at=(10.0, 30.0), seconds: float = 0.5, seed: int = 3):
    """Bursts of 110 to 140 Hz activity (muscle) of ``seconds`` at ``at``."""
    rng = np.random.default_rng(seed)
    sig = np.zeros_like(t)
    for start in at:
        idx = (t >= start) & (t < start + seconds)
        sig[idx] = np.sin(2 * np.pi * 125.0 * t[idx]) * (1 + 0.2 * rng.normal(size=idx.sum()))
    return sig


def stim(t: np.ndarray, every: float = 2.0, first: float = 1.0, ids=(1, 2)):
    """A stimulus channel with a 20 ms pulse every ``every`` seconds, its
    value cycling through ``ids``."""
    sig = np.zeros_like(t)
    sfreq = 1.0 / (t[1] - t[0])
    for k, start in enumerate(np.arange(first, t[-1] - 1.0, every)):
        i = int(round(start * sfreq))
        sig[i:i + int(0.02 * sfreq)] = ids[k % len(ids)]
    return sig


def meg_names(n_mag: int = 6):
    """MEGIN-like names: per sensor position a magnetometer (…1) and two
    gradiometers (…2, …3)."""
    mags, grads = [], []
    for k in range(n_mag):
        base = f'MEG{(k + 1) * 10:04d}'[:-1]
        mags.append(base + '1')
        grads += [base + '2', base + '3']
    return mags, grads


def recording(path: str, *, sfreq: float = 500.0, seconds: float = 60.0, meg: bool = True, ecg: bool = True,
              eog: bool = True, ecg_noise: float = 0.02, eeg_ecg_name: Optional[str] = None,
              eeg_eog_name: Optional[str] = None, with_stim: bool = False, with_muscle: bool = False,
              line: Optional[float] = None, seed: int = 0, n_mag: int = 6) -> str:
    """A synthetic recording saved at ``path`` (FIF): MEG (magnetometers
    and gradiometers, a third of them without the heartbeat) or EEG
    channels, an ECG channel (``ecg_noise``: its noise relative to the
    heartbeat), an EOG channel, optionally an EEG channel named
    ``eeg_ecg_name`` / ``eeg_eog_name`` carrying the heartbeat / the blinks,
    a stimulus channel, muscle bursts and a power line (``line`` Hz)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sfreq * seconds)) / sfreq
    hb, _beats = heartbeat(t)
    bl, _blinks = blinks(t)
    burst = muscle(t, sfreq) if with_muscle else 0.0
    mains = np.sin(2 * np.pi * line * t) if line else 0.0
    names, types, rows = [], [], []

    def add(name, kind, row):
        names.append(name)
        types.append(kind)
        rows.append(row)

    if meg:
        mags, grads = meg_names(n_mag)
        for k, name in enumerate(mags):
            add(name, 'mag', 1e-13 * rng.normal(size=t.size) + (k % 3) * 2e-13 * hb + (k % 2) * 3e-13 * bl
                + 4e-13 * burst + 2e-13 * mains)
        for k, name in enumerate(grads):
            add(name, 'grad', 1e-11 * rng.normal(size=t.size) + (k % 4) * 2e-11 * hb + (k % 3) * 1e-11 * bl
                + 4e-11 * burst + 2e-11 * mains)
    else:
        for k, name in enumerate(['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2']):
            add(name, 'eeg', 5e-6 * rng.normal(size=t.size) + (k % 3) * 2e-6 * hb + (3 - k % 3) * 3e-5 * bl * (k < 4)
                + 2e-5 * burst + 5e-6 * mains)
    if ecg:
        add('ECG063', 'ecg', 1e-3 * (hb + ecg_noise * rng.normal(size=t.size)))
    if eeg_ecg_name:
        add(eeg_ecg_name, 'eeg', 1e-3 * (hb + ecg_noise * rng.normal(size=t.size)))
    if eog:
        add('EOG061', 'eog', 3e-4 * bl + 5e-6 * rng.normal(size=t.size))
    if eeg_eog_name:
        add(eeg_eog_name, 'eeg', 3e-4 * bl + 5e-6 * rng.normal(size=t.size))
    if with_stim:
        add('STI101', 'stim', stim(t))
    info = mne.create_info(names, sfreq, types)
    raw = mne.io.RawArray(np.array(rows), info, verbose=False)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    raw.save(path, overwrite=True, verbose=False)
    return path


def prepared(path: str, system: str = 'OTHER'):
    """The channels of a saved recording by type, and their objects by type
    and brain area, as initial processing makes them."""
    from meg_qc.calculation.lobes import add_3d_ch_locations, assign_channels_properties, sort_channels_by_lobe
    from meg_qc.calculation.loading import choose_channels, load_data
    from meg_qc.calculation.objects import QC_channel

    raw = load_data(path)[0]
    channels = choose_channels(raw)
    objs = {k: [QC_channel(name=n, type=k) for n in v] for k, v in channels.items()}
    objs = add_3d_ch_locations(raw, objs)
    objs, _ = assign_channels_properties(objs, system, 'synthetic')
    return channels, sort_channels_by_lobe(objs)


def settings():
    """The package's default settings and internal settings, as the calculation reads them."""
    from meg_qc.calculation import settings_reading
    folder = os.path.join(os.path.dirname(settings_reading.__file__), '..', 'settings')
    return (settings_reading.get_all_config_params(os.path.join(folder, 'settings.ini')),
            settings_reading.get_internal_config_params(os.path.join(folder, 'settings_internal.ini')))
