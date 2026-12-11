"""The filters and the resampling of initial processing: the spectral copy
high-passed only, the amplitude copy high-passed, low-passed and resampled,
each channel mirrored at its ends before a filter (:func:`mirrored_filter`)."""
import warnings
from typing import Optional

import mne
import numpy as np


def _hz(rate) -> str:
    """A rate in hertz as a sentence shows it: 500, 1004, 512.5."""
    return f"{float(rate):g}"


def _low_pass_edge(h_freq: Optional[float], sfreq: float) -> Optional[float]:
    """The low-pass edge of a recording sampled at ``sfreq`` Hz for
    ``[Filtering] h_freq`` (None, blank: no low-pass filter): one above the
    Nyquist frequency less 1 Hz is lowered to that, and said.

    The edge is this recording's only: the settings keep the h_freq they
    hold. It used to be written into them, and the recordings a process
    computed after this one were filtered at it."""
    if h_freq is not None and h_freq > sfreq / 2 - 1:
        h_freq = sfreq / 2 - 1
        print('___MEGqc___: ',
              'High frequency for filtering is higher than Nyquist frequency. High frequency was set to Nyquist frequency:',
              h_freq)
    return h_freq


#: The MNE channel types the filters run on: every channel type MEEGqc
#: analyzes. An EEG recording filters its EEG channels (csd after a
#: Laplacian reference); a MEG recording its MEG channels and its EEG
#: channels too, like an EEG recording's (they were left as recorded, so
#: their STD kept the drift the drift table also reports).
FILTERED_TYPES = {'EEG': ['eeg', 'csd'], 'MEG': ['meg', 'eeg']}


def _filtered_picks(raw, meg_system: str):
    """The channel types :data:`FILTERED_TYPES` names for the family
    ``meg_system`` ('EEG', any other a MEG family) that ``raw`` has."""
    wanted = FILTERED_TYPES['EEG' if meg_system == 'EEG' else 'MEG']
    present = [kind for kind in wanted if kind in raw]
    return present or wanted[0]


def spectral_filtering(filtering_settings: dict) -> dict:
    """``[Filtering]`` as the copy the spectral measures read is filtered:
    its high-pass only. PSD, the aperiodic slope and muscle choose their
    frequency range with their own settings; a low-pass would bend the top
    of it (the 140 Hz IIR low-pass kept 90 % of the power at 100 Hz, 64 % at
    120, 25 % at 140)."""
    return {**filtering_settings, 'h_freq': None}


#: How far each channel is mirrored at both of its ends before a filter, in
#: periods of the filter's edge (30 s for a 0.1 Hz high-pass), but at least
#: :data:`FILTER_MIRROR_SECONDS`. MNE pads a channel by odd reflection, which
#: puts the padding around twice the edge sample: a recording that ends on a
#: large signal (continuous head localization, nanotesla at 293 Hz) meets a
#: step there. A 0.1 Hz high-pass rang with it for tens of seconds into the
#: data, and the 140 Hz low-pass passed it into the last milliseconds. A
#: mirror (even reflection) has no step; three periods let the high-pass's
#: slow tail die out before the data begin.
FILTER_MIRROR_PERIODS = 3


#: The shortest mirror, in seconds: a low-pass's three periods are
#: milliseconds, and MNE's IIR filter pads by its own estimate of the
#: ringing, which a mirror must cover.
FILTER_MIRROR_SECONDS = 1.0


#: The most a chunk of channels takes once mirrored, in bytes (a longer
#: channel goes alone); MNE then filters it one channel at a time.
FILTER_CHUNK_BYTES = 32 * 2 ** 20


def _mirror_samples(edge: float, sfreq: float) -> int:
    """The samples each channel is mirrored by at both ends for a filter
    whose edge is ``edge`` Hz (:data:`FILTER_MIRROR_PERIODS`, at least
    :data:`FILTER_MIRROR_SECONDS`)."""
    return int(np.ceil(max(FILTER_MIRROR_PERIODS / edge, FILTER_MIRROR_SECONDS) * sfreq))


def _row_chunks(rows, samples: int):
    """``rows`` in chunks of at most :data:`FILTER_CHUNK_BYTES` for
    ``samples`` float64 samples a row (at least one row a chunk)."""
    size = max(1, FILTER_CHUNK_BYTES // (8 * samples))
    for first in range(0, len(rows), size):
        yield rows[first:first + size]


def mirrored_filter(block: np.ndarray, sfreq: float, l_freq: Optional[float], h_freq: Optional[float],
                    method: str, mirror: int, verbose=False) -> np.ndarray:
    """``block`` (channels x samples) filtered by MNE's design for
    ``method`` (``l_freq`` a high-pass edge, ``h_freq`` a low-pass edge, Hz),
    each channel mirrored by ``mirror`` samples at both ends first (a
    recording shorter than that, mirrored again and again) and the mirror
    cut off after; MNE's own short padding then falls on the mirror."""
    padded = mne.filter.filter_data(np.pad(block, ((0, 0), (mirror, mirror)), mode='reflect'), sfreq, l_freq,
                                    h_freq, method=method, iir_params=None, copy=False, verbose=verbose)
    return padded[:, mirror:mirror + block.shape[1]]


def _filter_mirrored(raw, l_freq: Optional[float], h_freq: Optional[float], method: str, meg_system: str) -> None:
    """Filter the loaded ``raw`` in place as ``raw.filter`` does it (the
    same channels, MNE's design for ``method``, each stretch between
    ``edge`` and ``bad_acq_skip`` annotations on its own,
    ``info['highpass']``/``info['lowpass']`` set when every data channel is
    filtered), but each channel mirrored at its ends first
    (:func:`mirrored_filter`, :data:`FILTER_MIRROR_PERIODS`), in chunks of
    channels (:data:`FILTER_CHUNK_BYTES`). One edge a call: ``l_freq`` or
    ``h_freq``.

    MNE's own steps for it are private (``_filt_check_picks``,
    ``_filt_update_info``, ``_annotations_starts_stops``): MNE is pinned to
    one version, and a test calls each as this does."""
    from mne.annotations import _annotations_starts_stops
    from mne.filter import _filt_check_picks, _filt_update_info

    update_info, rows = _filt_check_picks(raw.info, _filtered_picks(raw, meg_system), l_freq, h_freq)
    sfreq = raw.info['sfreq']
    mirror = _mirror_samples(l_freq if l_freq is not None else h_freq, sfreq)
    starts, stops = _annotations_starts_stops(raw, ('edge', 'bad_acq_skip'), invert=True)
    verbose = None
    for start, stop in zip(starts, stops):
        for chunk in _row_chunks(rows, stop - start + 2 * mirror):
            raw._data[chunk, start:stop] = mirrored_filter(raw._data[chunk, start:stop], sfreq, l_freq, h_freq,
                                                           method, mirror, verbose)
            verbose = False
    _filt_update_info(raw.info, update_info, l_freq, h_freq)


def _highpass(raw, filtering_settings: dict, meg_system: str) -> Optional[float]:
    """High-pass the loaded ``raw`` in place at ``[Filtering] l_freq``
    (:func:`_filter_mirrored`) and say so; return the edge (None: 0 or
    blank, no high-pass: the drift kept)."""
    l_freq = filtering_settings['l_freq'] or None
    if l_freq is None:
        print('___MEGqc___: ', 'No high-pass filter: [Filtering] l_freq is 0, so the slow drift stays in the data.')
        return None
    _filter_mirrored(raw, l_freq, None, filtering_settings['method'], meg_system)
    print('___MEGqc___: ', 'Data high-passed at', l_freq, 'Hz.')
    return l_freq


def _lowpass(raw, filtering_settings: dict, meg_system: str) -> Optional[float]:
    """Low-pass the loaded ``raw`` in place at ``[Filtering] h_freq`` (below
    the Nyquist frequency; :func:`_filter_mirrored`) and say so; return the
    edge (None: none)."""
    h_freq = _low_pass_edge(filtering_settings['h_freq'], raw.info['sfreq'])
    if h_freq is None:
        print('___MEGqc___: ', 'No low-pass filter: [Filtering] h_freq is empty.')
        return None
    _filter_mirrored(raw, None, h_freq, filtering_settings['method'], meg_system)
    print('___MEGqc___: ', 'Data low-passed at', h_freq, 'Hz.')
    return h_freq


def resampling_target(sfreq: float, downsample_to_hz, h_freq: Optional[float], filtered: bool):
    """The rate a recording sampled at ``sfreq`` Hz is resampled to, and the
    sentence the log and the report say it with: ``(rate, sentence)``, the
    rate None when it is not resampled.

    The rate asked for is ``downsample_to_hz`` (False: none); filtered data
    are resampled to at least five times their low-pass edge ``h_freq``
    (None, no low-pass filter: no such floor). A recording is never
    resampled to a rate at or above its own: that would add samples
    interpolated between those recorded, not information."""
    if downsample_to_hz is False:
        return None, 'Data not resampled. '
    target, asked = downsample_to_hz, f'the {_hz(downsample_to_hz)} Hz asked for'
    if filtered and h_freq is not None and downsample_to_hz < h_freq * 5:
        target, asked = h_freq * 5, f'{_hz(h_freq * 5)} Hz, five times h_freq'
        # frequency to resample is 5 times higher than the maximum chosen frequency of the function
        sentence = ('Chosen "downsample_to_hz" value set was too low, it must be at least 5 time higher than '
                    'the highest filer frequency. Data resampled to ' + str(target) + ' Hz. ')
    elif not filtered and downsample_to_hz < 500:
        sentence = ('Data resampled to ' + str(downsample_to_hz) + ' Hz. Keep in mind: resampling to less than '
                    '500Hz is not recommended, since it might result in high frequency data loss (for example of '
                    'the CHPI coils signal. ')
    else:
        sentence = 'Data resampled to ' + str(downsample_to_hz) + ' Hz. '
    if target > sfreq:
        return None, f'Data not resampled: its sampling rate, {_hz(sfreq)} Hz, is below {asked}. '
    if target == sfreq:
        return None, f'Data not resampled: its sampling rate is already {asked}. '
    return target, sentence


#: MNE's note when the events it finds on a recording's stimulus channels differ after resampling.
STIM_RESAMPLED = 'Resampling of the stim channels caused event information to become unreliable'


def _resampled(raw, target: float) -> None:
    """``raw`` (the amplitude copy) resampled to ``target`` Hz, in place.

    MNE compares the events it finds on the stimulus channels before and
    after, and warns when they differ (ds_MNI's UDIO001: 1,151 events at
    2,400 Hz, 820 at 1,000 Hz). MEEGqc finds no event on this copy: the
    epochs' events are found on the recording at its own rate
    (initial_meg_qc._found_events) or read from the events table, and each
    stimulus channel's events are counted before (stim_data_to_df). That one
    note is not wanted here (C3.7)."""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=STIM_RESAMPLED, category=RuntimeWarning)
        raw.resample(sfreq=target)


def filter_and_resample(raw, filtering_settings: dict, meg_system: str, save) -> tuple:
    """Filter the cropped, referenced recording ``raw`` (loaded; changed in
    place) by kind of measure, and resample it, as ``[Filtering]`` asks.
    ``save(raw, step)`` writes a temporary copy and returns its path.
    Returns ``(spectral path, amplitude path, the resampling sentence)``:

    - the SPECTRAL copy (PSD, the aperiodic slope, muscle): high-passed at
      ``l_freq`` only (:func:`spectral_filtering`);
    - the AMPLITUDE copy (the whole-recording and per-epoch STD and PtP, the
      epochs cut from it): high-passed, then low-passed at ``h_freq``, then
      resampled (:func:`resampling_target`); the spectral copy itself when
      neither changes it.

    Without filtering (``apply_filtering`` False) nothing is filtered, as
    before: the copy of the cropped recording serves the spectral measures,
    and, resampled, the amplitude ones."""
    filtered = filtering_settings['apply_filtering'] is True
    if filtered:
        _highpass(raw, filtering_settings, meg_system)
        spectral_path = save(raw, "SPECTRAL")
        h_freq = _lowpass(raw, filtering_settings, meg_system)
    else:
        print('___MEGqc___: ', 'Data not filtered.')
        h_freq = None
        # No filtering: the copy of the cropped recording serves every measure.
        spectral_path = save(raw, "CROPPED")
    target, resample_str = resampling_target(raw.info['sfreq'], filtering_settings['downsample_to_hz'],
                                             h_freq, filtered)
    if target is not None:
        _resampled(raw, target)
        amplitude_path = save(raw, "AMPLITUDE_RESAMPLED")
    elif h_freq is not None:
        amplitude_path = save(raw, "AMPLITUDE")
    else:
        amplitude_path = spectral_path
    print('___MEGqc___: ', resample_str)
    return spectral_path, amplitude_path, resample_str
