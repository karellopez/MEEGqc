"""Peak-to-peak amplitude ("PtP manual") of every channel, over the whole
recording and in every epoch.

The amplitude of one stretch of signal (a channel over the recording, or a
channel in one epoch):

1. The threshold is (largest value - smallest value) / ``ptp_thresh_lvl``
   (samples that are not a number are left out of both).
2. Positive peaks are the samples that stand out from their surroundings by
   at least the threshold: their prominence (``scipy.signal.find_peaks``)
   is at least the threshold. The prominence of a peak is how far the signal
   falls from it, on both sides, before it rises above the peak again (the
   smaller of the two falls), so the signal's offset from zero plays no part.
   Negative peaks: the same on the inverted signal.
3. Each positive peak is paired with the nearest negative peak (the earlier
   one when two are equally near) if that one is at most
   ``max_pair_dist_sec / 2`` seconds away. The amplitude is the mean of
   positive minus negative peak over the pairs.
4. With no pair that near: the highest positive peak minus the lowest
   negative peak. With no positive or no negative peak (a flat channel): 0.

How it is computed. SciPy's ``find_peaks(x, prominence=threshold)`` finds
every local maximum's prominence by walking along the signal until it meets
a higher sample: slow on a long recording, the more so where the signal
drifts. The same peaks are found here with NumPy:

- The stretches (channels, or channels of the epochs) are put end to end,
  each followed by +inf, in blocks of about 8 MB: +inf is higher than any
  sample, so every search ends inside its own stretch.
- SciPy finds the local maxima of a block (``find_peaks`` with no
  condition). A local maximum's prominence needs the nearest higher local
  maximum on each side and the lowest sample in between; both are looked up
  in sparse tables (the highest, and the lowest, value of every run of 2**k
  neighbors). Before that, the local maxima whose higher neighbor already
  shows them to fall short of the threshold are left out.
- The prominence is computed as SciPy computes it, so the peaks are exactly
  those of one ``find_peaks`` per stretch (a stretch holding a sample that is
  not a number goes through ``find_peaks`` itself).
- The nearest negative peak of each positive one is found with
  ``np.searchsorted``, and the means are taken over the same values in the
  same order as one ``np.mean`` per stretch: every amplitude equals that of
  one stretch at a time to the last digit.
"""
import copy
import warnings
from typing import List

import mne
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from meg_qc.plotting.universal_plots import assign_epoched_std_ptp_to_channels
from meg_qc.plotting.universal_html_report import simple_metric_basic
from meg_qc.calculation.metrics.STD_meg_qc import make_dict_global_std_ptp, make_dict_local_std_ptp, \
    get_big_small_std_ptp_all_data, get_noisy_flat_std_ptp_epochs
from meg_qc.calculation.objects import chs_dict_to_csv, measure_note
from meg_qc.calculation.loading import load_data

#: Samples put end to end at once (8 MB of float64): bounds the memory the
#: computation needs beside the data.
BLOCK_SAMPLES = 1 << 20


def _table(values: np.ndarray, levels: int, op) -> list:
    """Sparse table: ``table[k][i]`` is ``op`` (np.maximum or np.minimum)
    over ``values[i:i + 2**k]``."""
    table = [values]
    for level in range(1, levels):
        span = 1 << (level - 1)
        previous = table[-1]
        if previous.size <= span:
            break
        table.append(op(previous[:-span], previous[span:]))
    return table


def _lowest(table: list, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """The lowest value of ``values[first:last + 1]`` for every pair, from
    the minimum table of ``values``: two runs of 2**k that cover the range."""
    level = np.frexp((last - first + 1).astype(np.float64))[1] - 1
    lowest = np.empty(first.size)
    for k in np.unique(level):
        rows = np.flatnonzero(level == k)
        lowest[rows] = np.minimum(table[k][first[rows]], table[k][last[rows] - (1 << int(k)) + 1])
    return lowest


def _prominent_peaks(flat: np.ndarray, stride: int, thresholds: np.ndarray) -> np.ndarray:
    """Indices in ``flat`` of the peaks whose prominence is at least the
    threshold of their stretch: for every stretch, what
    ``find_peaks(stretch, prominence=threshold)`` finds.

    ``flat`` holds finite stretches of ``stride - 1`` samples, each followed
    by +inf; ``thresholds`` has one value per stretch.

    SciPy's prominence of a peak p: the lowest sample on each side between p
    and the nearest sample higher than p (or the end), and p minus the higher
    of those two lows. The nearest higher sample on a side is reached by
    climbing to the nearest local maximum higher than p, so the low of that
    side is the lowest sample between p and that local maximum.
    """
    local = find_peaks(flat)[0]  # local maxima, plateaus by their middle sample
    count = local.size
    if count == 0:
        return local
    height = flat[local]
    # low[0]: lowest sample before the first local maximum; low[j + 1]:
    # lowest from local maximum j to local maximum j + 1 (or the end).
    low = np.empty(count + 1)
    low[0] = flat[:local[0]].min()
    low[1:] = np.minimum.reduceat(flat, local)
    # The +inf after a stretch is a local maximum too (between two stretches):
    # it ends every search and is never a peak.
    stretch = local // stride
    end_mark = local - stretch * stride == stride - 1
    need = np.where(end_mark, -np.inf, thresholds[stretch])

    # Leave out the local maxima a higher neighbor shows to be too small: the
    # low on that side is at least the lowest sample between the two, so the
    # prominence is at most the peak minus that. Twice: the neighbors left
    # are higher ones.
    candidates = np.arange(count)
    for _ in range(2):
        if candidates.size < 2:
            break
        top = height[candidates]
        between = np.minimum.reduceat(low, candidates + 1)[:-1]
        too_small = np.zeros(candidates.size, dtype=bool)
        too_small[1:] |= (top[1:] < top[:-1]) & (top[1:] - between < need[candidates[1:]])
        too_small[:-1] |= (top[:-1] < top[1:]) & (top[:-1] - between < need[candidates[:-1]])
        if not too_small.any():
            break
        candidates = candidates[~too_small]
    candidates = candidates[~end_mark[candidates]]
    if candidates.size == 0:
        return local[candidates]

    # The nearest higher local maximum is never past the +inf at the end of
    # the stretch: tables as deep as the most local maxima in one stretch.
    widest = int(np.diff(np.concatenate(([-1], np.flatnonzero(end_mark), [count]))).max()) + 1
    highest = _table(height, widest.bit_length(), np.maximum)
    top = height[candidates]
    # Binary lifting: extend [start, p) left, and (p, stop) right, by runs of
    # 2**k local maxima none of which is higher than p.
    start = candidates.copy()
    for k in range(len(highest) - 1, -1, -1):
        step = start - (1 << k)
        fits = step >= 0
        fits &= highest[k][np.where(fits, step, 0)] <= top
        start[fits] = step[fits]
    stop = candidates + 1
    for k in range(len(highest) - 1, -1, -1):
        fits = stop < highest[k].size
        fits &= highest[k][np.where(fits, stop, 0)] <= top
        stop[fits] += 1 << k
    lowest = _table(low, widest.bit_length(), np.minimum)
    left = _lowest(lowest, start, candidates)  # low[start:p + 1]: from the higher one before (or the start)
    right = _lowest(lowest, candidates + 1, stop)  # low[p + 1:stop + 1]: to the higher one after (or the end)
    prominences = top - np.maximum(left, right)
    return local[candidates[need[candidates] <= prominences]]


def _peaks(block: np.ndarray, thresholds: np.ndarray, finite: np.ndarray, sign: int):
    """Keys (stretch * stride + sample) and values of the positive
    (``sign`` 1) or negative (``sign`` -1) peaks of every row of ``block``,
    sorted by key."""
    n_rows, n_times = block.shape
    stride = n_times + 1
    buffer = np.empty((n_rows, stride))
    buffer[:, n_times] = np.inf
    if sign == 1:
        buffer[:, :n_times] = block
    else:
        np.negative(block, out=buffer[:, :n_times])
    others = np.flatnonzero(~finite)
    # A row holding NaN or an infinite value would let a search leave its
    # row: it is searched alone (a constant row has no peak).
    buffer[others, :n_times] = 0.0
    flat = buffer.ravel()
    keys = _prominent_peaks(flat, stride, thresholds)
    values = flat[keys] if sign == 1 else -flat[keys]
    if others.size:
        keys, values = [keys], [values]
        for row in others:
            signal = block[row] if sign == 1 else -block[row]
            found = find_peaks(signal, prominence=thresholds[row])[0]
            keys.append(row * stride + found)
            values.append(block[row][found])
        keys, values = np.concatenate(keys), np.concatenate(values)
        order = np.argsort(keys, kind='stable')
        keys, values = keys[order], values[order]
    return keys, values


def _block_amplitudes(block: np.ndarray, ptp_thresh_lvl: float, half_window: float):
    """PtP amplitude of every row of ``block``, and how many rows had a
    positive and a negative peak but no pair within ``half_window`` samples."""
    n_rows, n_times = block.shape
    stride = n_times + 1
    finite = np.isfinite(block).all(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # a row with no number in it
        thresholds = (np.nanmax(block, axis=1) - np.nanmin(block, axis=1)) / ptp_thresh_lvl
    pos_keys, pos_values = _peaks(block, thresholds, finite, 1)
    neg_keys, neg_values = _peaks(block, thresholds, finite, -1)
    amplitudes = np.zeros(n_rows)
    if pos_keys.size == 0 or neg_keys.size == 0:
        return amplitudes, 0
    pos_rows, neg_rows = pos_keys // stride, neg_keys // stride
    # The nearest negative peak of each positive one, in its own row: the
    # one before it or the one after it (a sample is never both).
    after = np.searchsorted(neg_keys, pos_keys)
    before = np.maximum(after - 1, 0)
    next_one = np.minimum(after, neg_keys.size - 1)
    dist_before = np.where((after > 0) & (neg_rows[before] == pos_rows),
                           pos_keys - neg_keys[before], np.inf)
    dist_after = np.where((after < neg_keys.size) & (neg_rows[next_one] == pos_rows),
                          neg_keys[next_one] - pos_keys, np.inf)
    earlier = dist_before <= dist_after
    nearest = np.where(earlier, before, next_one)
    paired = np.where(earlier, dist_before, dist_after) <= half_window
    pair_amplitudes = pos_values[paired] - neg_values[nearest[paired]]
    counts = np.bincount(pos_rows[paired], minlength=n_rows)
    starts = np.cumsum(counts) - counts
    # One np.mean per number of pairs, over the rows with that many: the
    # same sums as one np.mean per row.
    for count in np.unique(counts[counts > 0]):
        rows = np.flatnonzero(counts == count)
        amplitudes[rows] = np.mean(pair_amplitudes[starts[rows, None] + np.arange(count)], axis=1)
    with_both = np.zeros(n_rows, dtype=bool)
    with_both[np.intersect1d(pos_rows, neg_rows)] = True
    unpaired = np.flatnonzero(with_both & (counts == 0))
    if unpaired.size:
        top = np.full(n_rows, np.nan)
        rows, first = np.unique(pos_rows, return_index=True)
        top[rows] = np.maximum.reduceat(pos_values, first)
        bottom = np.full(n_rows, np.nan)
        rows, first = np.unique(neg_rows, return_index=True)
        bottom[rows] = np.minimum.reduceat(neg_values, first)
        amplitudes[unpaired] = top[unpaired] - bottom[unpaired]
    return amplitudes, unpaired.size


def peak_to_peak_amplitudes(rows: np.ndarray, sfreq: float, ptp_thresh_lvl: float, max_pair_dist_sec: float):
    """PtP amplitude of every row of ``rows`` (one stretch of signal per
    row; see the module's description).

    Parameters
    ----------
    rows : np.ndarray
        2-D: stretches x samples.
    sfreq : float
        Sampling frequency of the data, in Hz.
    ptp_thresh_lvl : float
        The threshold is (max - min) / ptp_thresh_lvl: a higher value finds
        more peaks.
    max_pair_dist_sec : float
        A positive and a negative peak at most half this many seconds apart
        are a pair.

    Returns
    -------
    amplitudes : np.ndarray
        One value per row.
    unpaired : int
        How many rows had peaks but no pair, and got the highest positive
        minus the lowest negative peak.
    """
    rows = np.asarray(rows, dtype=np.float64)
    n_rows, n_times = rows.shape
    half_window = max_pair_dist_sec * sfreq / 2
    per_block = max(1, BLOCK_SAMPLES // (n_times + 1))
    amplitudes = np.empty(n_rows)
    unpaired = 0
    for start in range(0, n_rows, per_block):
        stop = min(start + per_block, n_rows)
        amplitudes[start:stop], count = _block_amplitudes(rows[start:stop], ptp_thresh_lvl, half_window)
        unpaired += count
    return amplitudes, unpaired


def _say_unpaired(unpaired: int, total: int, what: str, max_pair_dist_sec: float) -> None:
    if unpaired:
        print('___MEGqc___: ', f'Peak-to-peak: in {unpaired} of {total} {what} no negative peak is within '
              f'{max_pair_dist_sec / 2:g} s of a positive one; there the amplitude is the highest positive '
              'minus the lowest negative peak. A larger max_pair_dist_sec in the settings pairs them.')


def get_ptp_all_data(data: mne.io.Raw, channels: List, sfreq: int, ptp_thresh_lvl: float, max_pair_dist_sec: float):
    """
    Calculate peak-to-peak amplitude for all channels over whole data (not epoched).

    Parameters:
    -----------
    data : mne.io.Raw
        Raw data
    channels : List
        List of channel names to be used for peak-to-peak amplitude calculation
    sfreq : int
        Sampling frequency of data. Attention to which data is used! original or resampled.
    ptp_thresh_lvl : float
        The level definig how the PtP threshold will be scaled. Higher number will result in more peaks detected.
        The threshold is calculated as (max - min) / ptp_thresh_lvl
    max_pair_dist_sec : float
        Maximum distance in seconds which is allowed for negative+positive peaks to be detected as a pair

    Returns:
    --------
    peak_ampl_channels : dict
        Peak-to-peak amplitude values for each channel.

    """
    amplitudes, unpaired = peak_to_peak_amplitudes(data.get_data(picks=channels), sfreq,
                                                   ptp_thresh_lvl, max_pair_dist_sec)
    _say_unpaired(unpaired, len(channels), 'channels', max_pair_dist_sec)
    return dict(zip(channels, amplitudes))


def get_ptp_epochs(channels: List, epochs_mg: mne.Epochs, sfreq: int, ptp_thresh_lvl: float, max_pair_dist_sec: float):
    """
    Calculate peak-to-peak amplitude for every epoch and every channel (mag or grad).

    Parameters:
    -----------
    channels : List
        List of channel names to be used for peak-to-peak amplitude calculation
    epochs_mg : mne.Epochs
        Epochs data
    sfreq : int
        Sampling frequency of data. Attention to which data is used! original or resampled.
    ptp_thresh_lvl : float  
        The level definig how the PtP threshold will be scaled. Higher number will result in more peaks detected.
        The threshold is calculated as (max - min) / ptp_thresh_lvl
    max_pair_dist_sec : float
        Maximum distance in seconds which is allowed for negative+positive peaks to be detected as a pair

    Returns:
    --------
    pd.DataFrame
        Dataframe containing the mean peak-to-peak amplitude for each epoch for each channel

    """
    n_epochs, n_times = len(epochs_mg), len(epochs_mg.times)
    amplitudes = np.empty((len(channels), n_epochs))
    # A few epochs at a time: never a copy of all the epochs' data.
    per_part = max(1, BLOCK_SAMPLES // (max(len(channels), 1) * (n_times + 1)))
    unpaired = 0
    for start in range(0, n_epochs, per_part):
        part = epochs_mg.get_data(picks=channels, item=slice(start, start + per_part))
        values, count = peak_to_peak_amplitudes(part.reshape(-1, n_times), sfreq,
                                                ptp_thresh_lvl, max_pair_dist_sec)
        amplitudes[:, start:start + len(part)] = values.reshape(len(part), len(channels)).T
        unpaired += count
    _say_unpaired(unpaired, len(channels) * n_epochs, 'channel epochs', max_pair_dist_sec)
    return pd.DataFrame(amplitudes, index=channels)


def make_simple_metric_ptp_manual(ptp_manual_params: dict, big_ptp_with_value_all_data: dict,
                                  small_ptp_with_value_all_data: dict, channels: dict, deriv_epoch_ptp: dict,
                                  metric_local: bool, m_or_g_chosen: List, onset_times: list=None):
    """
    Create a simple metric for peak-to-peak amplitude. 
    Global: The metric is calculated for all data (not epoched) and 
    Local: for each epoch.

    Parameters:
    -----------
    ptp_manual_params : dict
        Dictionary containing the parameters for the metric
    big_ptp_with_value_all_data : dict
        Dict (mag, grad) with channels with peak-to-peak amplitude higher than the threshold + the value of the peak-to-peak amplitude
    small_ptp_with_value_all_data : dict
        Dict (mag, grad) with channels with peak-to-peak amplitude lower than the threshold + the value of the peak-to-peak amplitude
    channels : dict
        Dict (mag, grad) with all channel names
    deriv_epoch_ptp : dict
        Dict (mag, grad) with peak-to-peak amplitude for each epoch for each channel
    metric_local : bool
        If True, the local metric was calculated and will be added to the simple metric
    m_or_g_chosen : List
        'mag' or 'grad' or both, chosen by user in config file

    Returns:
    --------
    simple_metric : dict
        Dict (mag, grad) with the simple metric for peak-to-peak manual amplitude

    """

    metric_global_name = 'ptp_manual_all'
    metric_global_description = 'Peak-to-peak amplitude (PtP) of every channel over the whole recording (its copy high-passed at [Filtering] l_freq, low-passed at h_freq and resampled; the EEG reference applied before). Peaks are the points that stand out from the signal around them by at least (largest value minus smallest value) / ptp_thresh_lvl; each positive peak is paired with the nearest negative peak at most max_pair_dist_sec / 2 seconds away, and the amplitude is the mean difference of the pairs (without a pair, the highest positive minus the lowest negative peak; without peaks on both sides, 0). A channel is noisy when its amplitude is above the mean of its channel type\'s amplitudes plus std_lvl times their standard deviation, and flat when it is below the mean minus std_lvl times the standard deviation ([PTP_manual] ptp_thresh_lvl, max_pair_dist_sec and std_lvl). The details list only the noisy and flat channels with their amplitudes; every channel\'s amplitude is in the PtPsManual table.'
    metric_local_name = 'ptp_manual_epoch'
    if metric_local:
        metric_local_description = 'Peak-to-peak amplitude (PtP) of every channel in every epoch, found as over the whole recording, on the epochs cut from that same copy (from events, or fixed-length windows as [Epoching] epoching_strategy decides). In an epoch a channel is noisy when its amplitude is more than noisy_channel_multiplier times its mean amplitude over all the epochs, and flat when it is less than flat_multiplier times that mean; an epoch is noisy (or flat) when more than allow_percent_noisy_flat_epochs percent of the channels of its type are noisy (or flat) in it ([PTP_manual] noisy_channel_multiplier, flat_multiplier and allow_percent_noisy_flat_epochs). The details give every epoch with its number and percentage of noisy and flat channels.'
    else:
        metric_local_description = 'Not calculated. No epochs found'

    metric_global_content = {'mag': None, 'grad': None, 'eeg': None}
    metric_local_content = {'mag': None, 'grad': None, 'eeg': None}
    for m_or_g in m_or_g_chosen:
        metric_global_content[m_or_g] = make_dict_global_std_ptp(ptp_manual_params, big_ptp_with_value_all_data[m_or_g],
                                                                 small_ptp_with_value_all_data[m_or_g],
                                                                 channels[m_or_g], 'ptp')

        if metric_local is True:
            metric_local_content[m_or_g] = make_dict_local_std_ptp(ptp_manual_params,
                                                                   deriv_epoch_ptp[m_or_g][1].content,
                                                                   deriv_epoch_ptp[m_or_g][2].content,
                                                                   percent_noisy_flat_allowed=ptp_manual_params[
                                                                       'allow_percent_noisy_flat_epochs'],
                                                                   onset_times=onset_times)
            # deriv_epoch_std[m_or_g][1].content is df with big std(noisy), df_epoch_std[m_or_g][2].content is df with small std(flat)
        else:
            metric_local_content[m_or_g] = None

    simple_metric = simple_metric_basic(metric_global_name, metric_global_description, metric_global_content['mag'],
                                        metric_global_content['grad'], metric_local_name, metric_local_description,
                                        metric_local_content['mag'], metric_local_content['grad'],
                                        metric_global_content_eeg=metric_global_content.get('eeg'),
                                        metric_local_content_eeg=metric_local_content.get('eeg'))

    return simple_metric


def PP_manual_meg_qc(
    ptp_manual_params: dict,
    channels: dict,
    chs_by_lobe: dict,
    dict_epochs_mg: dict,
    data_path: str,
    m_or_g_chosen: List
):
    """
    Main Peak to peak amplitude function. Calculates:

    - Peak to peak amplitudes (PtP) of data for each channel over all time series.
    - Channels with big PtP (noisy) and small PtP (flat) over all time series.
    - PtP of data for each channel  in each epoch.
    - Epochs with big PtP (noisy) and small PtP (flat).

    PtP is calculated as the average amplitude between the positive and negative peaks,
    which are located at a certain distance from each other. The distance is set by the user in config file.

    Parameters:
    -----------
    ptp_manual_params : dict
        Dictionary containing the parameters for the metric
    channels : dict
        Dict (mag, grad) with all channel names
    chs_by_lobe : dict
        dictionary with channels grouped first by ch type and then by lobe: chs_by_lobe['mag']['Left Occipital'] or chs_by_lobe['grad']['Left Occipital']
    dict_epochs_mg : dict
        Dict (mag, grad) with epochs for each channel. Should be the same for both channels. Used only to check if epochs are present.
    data_path : str
        Path of the filtered (and resampled) copy of the recording, read with load_data: the PtP over all
        time series is computed on it
    m_or_g_chosen : List
        'mag' or 'grad' or both, chosen by user in config file.

    Returns:
    --------
    derivs_ptp : List
        List with QC_deriv objects for peak-to-peak amplitude (figures and csv files)
    simple_metric_ptp_manual : dict
        Simple metric for peak-to-peak amplitude
    pp+manual_str : str
        String with notes about PtP manual for report

    """
    data, shielding_str, meg_system, _modality = load_data(data_path)

    sfreq = data.info['sfreq']

    big_ptp_with_value_all_data = {}
    small_ptp_with_value_all_data = {}
    derivs_ptp = []
    derivs_list = []
    peak_ampl = {}
    noisy_flat_epochs_derivs = {}

    chs_by_lobe_ptp = copy.deepcopy(chs_by_lobe)
    # copy here, because want to keep original dict unchanged. 
    # In principal it s good to collect all data about channel metrics there BUT if the metrics are run in parallel this might produce conflicts 
    # (without copying  dict can be changed both inside+outside this function even when it is not returned.)

    for m_or_g in m_or_g_chosen:

        peak_ampl[m_or_g] = get_ptp_all_data(data, channels[m_or_g], sfreq,
                                             ptp_thresh_lvl=ptp_manual_params['ptp_thresh_lvl'],
                                             max_pair_dist_sec=ptp_manual_params['max_pair_dist_sec'])

        # Add ptp data into channel object inside the chs_by_lobe dictionary:
        for lobe in chs_by_lobe_ptp[m_or_g]:
            for ch in chs_by_lobe_ptp[m_or_g][lobe]:
                ch.ptp_overall = peak_ampl[m_or_g][ch.name]

        big_ptp_with_value_all_data[m_or_g], small_ptp_with_value_all_data[m_or_g] = get_big_small_std_ptp_all_data(
            peak_ampl[m_or_g], channels[m_or_g], ptp_manual_params['std_lvl'])

    if dict_epochs_mg['mag'] is not None or dict_epochs_mg['grad'] is not None or dict_epochs_mg.get('eeg') is not None:  # if epochs are present
        for m_or_g in m_or_g_chosen:
            # The epochs are cut from the copy read above (high-passed,
            # low-passed, resampled); their pairing window is in their own
            # samples, whatever their rate.
            epochs = dict_epochs_mg[m_or_g]
            df_ptp = get_ptp_epochs(channels[m_or_g], epochs, epochs.info['sfreq'],
                                    ptp_manual_params['ptp_thresh_lvl'], ptp_manual_params['max_pair_dist_sec'])

            chs_by_lobe_ptp[m_or_g] = assign_epoched_std_ptp_to_channels(what_data='peaks',
                                                                         chs_by_lobe=chs_by_lobe_ptp[m_or_g],
                                                                         df_std_ptp=df_ptp)  # for easier plotting

            noisy_flat_epochs_derivs[m_or_g] = get_noisy_flat_std_ptp_epochs(df_ptp, m_or_g, 'ptp', ptp_manual_params[
                'noisy_channel_multiplier'], ptp_manual_params['flat_multiplier'], ptp_manual_params[
                                                                                 'allow_percent_noisy_flat_epochs'])
            derivs_list += noisy_flat_epochs_derivs[m_or_g]

        # Set once the epochs are there, whatever the types (C5.1: set inside
        # the loop, it was never set when no type was analyzed).
        metric_local = True
        pp_manual_str = ''

    else:
        metric_local = False
        pp_manual_str = 'Peak-to-Peak amplitude per epoch can not be calculated because no events are present. Check stimulus channel.'
        print('___MEGqc___: ', pp_manual_str)
    pp_manual_str = measure_note('Peak-to-peak amplitude', m_or_g_chosen, pp_manual_str)

    simple_metric_ptp_manual = make_simple_metric_ptp_manual(ptp_manual_params, big_ptp_with_value_all_data,
                                                             small_ptp_with_value_all_data, channels,
                                                             noisy_flat_epochs_derivs, metric_local, m_or_g_chosen,
                                                             onset_times=dict_epochs_mg.get('epoch_onset_times_s'))

    # Extract chs_by_lobe into a data frame
    df_deriv = chs_dict_to_csv(chs_by_lobe_ptp, file_name_prefix='PtPsManual')

    derivs_ptp += derivs_list + df_deriv

    # each deriv saved into a separate list and only at the end put together because this way they keep the right order:
    # first everything about mags, then everything about grads. - in this order they ll be added to report.
    # TODO: Can use fig_order parameter of QC_derivative to adjust figure order in the report, if got nothing better to do XD.

    return derivs_ptp, simple_metric_ptp_manual, pp_manual_str