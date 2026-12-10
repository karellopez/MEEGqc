import mne
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
#import matplotlib #this is in case we will need to suppress mne matplotlib plots
import copy
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr
from typing import List, Union, Sequence
from meg_qc.plotting.universal_html_report import simple_metric_basic
from meg_qc.plotting.universal_plots import QC_derivative, get_tit_and_unit
from meg_qc.calculation.initial_meg_qc import (chs_dict_to_csv,load_data)
from meg_qc.calculation.metrics import blinks, physio_leads

def _build_reference_df(
    channel_name: str,
    signal: np.ndarray,
    event_indexes: np.ndarray,
    sfreq: float,
    mean_wave: np.ndarray,
    mean_wave_time: np.ndarray,
    source_label: str,
    mean_wave_shifted: Union[np.ndarray, None] = None,
    component_ids: Union[List[int], None] = None,
    component_probs: Union[List[float], None] = None,
    source_name: str = '',
    extra: Union[dict, None] = None,
) -> pd.DataFrame:
    """Build a channel-level ECG/EOG dataframe with provenance columns.

    ``source_label`` is the reference's source ("recorded", "mne_reconstructed"
    or a plugin's name such as "megnet"); ``source_name`` is how a plugin calls
    itself ("MEGnet"), so a report can name it without the plugin installed.
    ``extra`` adds one-value columns (how far a plugin's events agree with a
    recorded channel's).
    """
    sig = np.asarray(signal).reshape(-1)
    idx_arr = np.asarray(event_indexes).reshape(-1)
    mean_wave = np.asarray(mean_wave).reshape(-1) if mean_wave is not None else np.array([])
    mean_wave_time = np.asarray(mean_wave_time).reshape(-1) if mean_wave_time is not None else np.array([])

    n_events = int(len(idx_arr))
    minutes = (len(sig) / sfreq / 60.0) if len(sig) > 0 else 0.001
    events_rate = round(n_events / minutes, 1)

    df = pd.DataFrame({
        channel_name: sig,
        'event_indexes': idx_arr.tolist() + [None] * max(0, len(sig) - len(idx_arr)),
        'fs': [sfreq] + [None] * max(0, len(sig) - 1),
        'mean_rwave': mean_wave.tolist() + [None] * max(0, len(sig) - len(mean_wave)),
        'mean_rwave_time': mean_wave_time.tolist() + [None] * max(0, len(sig) - len(mean_wave_time)),
        'recorded_or_reconstructed': [source_label] + [None] * max(0, len(sig) - 1),
        'signal_source': [source_label] + [None] * max(0, len(sig) - 1),
        'signal_source_label': [source_name] + [None] * max(0, len(sig) - 1),
        'synthetic_component_ids': [','.join(map(str, component_ids or []))] + [None] * max(0, len(sig) - 1),
        'synthetic_component_probs': [','.join([f'{float(p):.6f}' for p in (component_probs or [])])] + [None] * max(0, len(sig) - 1),
        'n_events': [n_events] + [None] * max(0, len(sig) - 1),
        'events_rate_per_min': [events_rate] + [None] * max(0, len(sig) - 1),
    })

    for key, value in (extra or {}).items():
        # One value for the whole reference, in the first row like the others.
        df[key] = [value] + [None] * max(0, len(sig) - 1)

    if mean_wave_shifted is None:
        df['mean_rwave_shifted'] = [None] * len(sig)
    else:
        shifted = np.asarray(mean_wave_shifted).reshape(-1)
        df['mean_rwave_shifted'] = shifted.tolist() + [None] * max(0, len(sig) - len(shifted))

    return df


def _source_from_method(use_method: str) -> str:
    """The reference's source for a method name: correlation_recorded ->
    "recorded", correlation_reconstructed (and reconstructed-bad) ->
    "mne_reconstructed", correlation_<plugin> -> the plugin's name."""
    val = str(use_method).lower()
    if val.startswith('correlation_'):
        src = val[len('correlation_'):]
        return {'recorded': 'recorded', 'reconstructed': 'mne_reconstructed'}.get(src, src)
    if 'reconstructed' in val:
        return 'mne_reconstructed'
    return 'recorded'


def _lowpass_reference(signal: np.ndarray, sfreq: float, h_freq: float) -> np.ndarray:
    """Low-pass a plugin's reference signal (``h_freq`` <= 0: unchanged)."""
    sig = np.asarray(signal, dtype=float).reshape(-1)
    nyquist = float(sfreq) / 2.0
    if sig.size == 0 or h_freq <= 0 or nyquist <= 0:
        return sig
    if h_freq >= nyquist:
        h_freq = max(nyquist - 0.5, nyquist * 0.95)
    if h_freq <= 0:
        return sig
    filtered = mne.filter.filter_data(
        sig[np.newaxis, :],
        sfreq=float(sfreq),
        l_freq=None,
        h_freq=float(h_freq),
        verbose=False,
    )
    return np.asarray(filtered[0], dtype=float)


def _reference_events(signal: np.ndarray, ref_kind: str, sfreq: float) -> tuple:
    """Heartbeats or blinks in a plugin's reference, and the sign that makes
    them upward.

    An ICA component has no meaningful sign, and it can carry jumps that a
    recorded ECG/EOG channel would not (a CTF recording's zero-padded end
    becomes one huge step in every component). So the events are not found
    with the recorded channels' ``mean + k * std`` peaks:

    * heartbeats with MNE's QRS detector (``mne.preprocessing.find_ecg_events``:
      a 5-35 Hz band, absolute value, a threshold set from one-second maxima);
    * blinks in the 1-10 Hz band, turned so that the deflections found in
      many one-second windows point up, above a threshold set from the
      windows' maxima: the value that best splits them into quiet windows
      and blink windows (Otsu's method, the top 1 % clipped so that a jump
      cannot stretch the scale), and never below twice the maximum of a
      quiet window (their 30th percentile), at least 0.3 s apart. The share
      of windows with a blink does not move it: a subject blinking 19 times
      a minute has blinks in most windows.

    Checked against recorded channels (2026-11): MOUS sub-A2004 rest, CTF, the
    MEGnet cardiac component with a zero-padded end: 384 heartbeats, 99 % of
    them within 80 ms of the recorded ECG's and 99 % of those found (the
    ``mean + k * std`` peaks found 2). Blink components against MNE's blink
    detection on the recorded EOG: CamCAN sub-CC321025 (8 per minute) 72 of
    72 (310 before, 23 % right); ds_meg_example_1 sub-009 (19 per minute)
    precision and recall 0.89.
    """
    sig = np.asarray(signal, dtype=float).reshape(-1)
    if sig.size < int(2 * sfreq) or not np.any(np.isfinite(sig)) or np.ptp(sig) == 0:
        return np.array([], dtype=int), 1.0
    if ref_kind.upper() == 'ECG':
        info = mne.create_info(['ECG'], float(sfreq), ['ecg'])
        ref_raw = mne.io.RawArray(sig[np.newaxis, :], info, verbose=False)
        try:
            events, _, _ = mne.preprocessing.find_ecg_events(ref_raw, ch_name='ECG', verbose=False)
        except Exception as exc:
            print(f'___MEGqc___: heartbeat detection on the reference failed: {exc}')
            return np.array([], dtype=int), 1.0
        peaks = np.asarray(events[:, 0], dtype=int) - ref_raw.first_samp
        filt = mne.filter.filter_data(sig, float(sfreq), 5.0, 35.0, verbose=False)
        median = np.median(filt)
        sign = 1.0 if peaks.size == 0 or np.median(filt[peaks]) >= median else -1.0
        return peaks, sign

    filt = mne.filter.filter_data(sig, float(sfreq), 1.0, 10.0, verbose=False)
    filt = filt - np.median(filt)
    width = max(1, int(round(sfreq)))
    n_win = filt.size // width
    windows = filt[:n_win * width].reshape(n_win, width)
    # Blinks are the deflections found in many one-second windows; a jump
    # fills only a few. So the sign follows the 95th percentile of the
    # windows' maxima against that of their minima, not the extreme samples.
    upward = np.percentile(windows.max(axis=1), 95)
    downward = np.percentile(-windows.min(axis=1), 95)
    sign = 1.0 if upward >= downward else -1.0
    filt = sign * filt
    maxima = (sign * windows).max(axis=1)
    threshold = max(_two_groups_threshold(np.minimum(maxima, np.percentile(maxima, 99))),
                    2.0 * np.percentile(maxima, 30))
    peaks, _ = find_peaks(filt, height=threshold, distance=max(1, int(round(0.3 * sfreq))))
    return np.asarray(peaks, dtype=int), sign


def _two_groups_threshold(values: np.ndarray, bins: int = 128) -> float:
    """The value that best splits ``values`` into two groups (Otsu's method:
    the largest variance between the groups)."""
    counts, edges = np.histogram(values, bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    best, threshold = -1.0, float(np.median(values))
    for i in range(1, bins):
        low, high = counts[:i].sum(), counts[i:].sum()
        if low == 0 or high == 0:
            continue
        mean_low = (counts[:i] * centers[:i]).sum() / low
        mean_high = (counts[i:] * centers[i:]).sum() / high
        between = low * high * (mean_low - mean_high) ** 2
        if between > best:
            best, threshold = between, float(edges[i])
    return threshold


def _preprocess_synthetic_reference(signal: np.ndarray, ref_kind: str, sfreq: float,
                                    ref_params: dict, h_freq: float) -> tuple:
    """A plugin's reference ready for the metrics: turned so its heartbeats or
    blinks point up, low-passed (``h_freq``, the plugin's
    ``<kind>_lowpass_h_freq``; it shapes the mean waveform and the plotted
    trace, not the detection), and its events (see :func:`_reference_events`).
    Returns ``(signal, events, {})``."""
    sig = np.asarray(signal, dtype=float).reshape(-1)
    if sig.size == 0:
        return sig, np.array([], dtype=int), {}
    events, sign = _reference_events(sig, ref_kind, sfreq)
    sig = _lowpass_reference(sign * sig, sfreq, h_freq)
    return sig, events, {}


def check_3_conditions(ch_data: Union[List, np.ndarray], fs: int, ecg_or_eog: str, n_breaks_bursts_allowed_per_10min: int, allowed_range_of_peaks_stds: float, height_multiplier: float):

    """
    Check if the ECG/EOG channel is not corrupted using 3 conditions:
    - peaks have similar amplitude
    - no breaks longer than normal max distance between peaks of hear beats
    - no bursts: too short intervals between peaks

    Parameters
    ----------
    ch_data : List or np.ndarray
        Data of the channel to check
    fs : int
        Sampling frequency of the data
    ecg_or_eog : str
        'ECG' or 'EOG'
    n_breaks_bursts_allowed_per_10min : int, optional
        Number of breaks allowed per 10 minutes of recording, by default 3. Can also set to 0, but then it can falsely detect a break/burst if the peak detection was not perfect.
    allowed_range_of_peaks_stds : float, optional
        Allowed range of standard deviations of peak amplitudes, by default 0.05. Works for ECG channel, but not good for EOG channel.
    height_multiplier: float
        Will define how high the peaks on the ECG channel should be to be counted as peaks. Higher value - higher the peak need to be, hence less peaks will be found.
    
    Returns
    -------
    ecg_eval : dict
        Dictionary with 3 booleans, indicating if the channel is good or bad according to 3 conditions:
        - similar_ampl: True if peaks have similar amplitudes, False otherwise
        - no_breaks: True if there are no breaks longer than normal max distance between peaks of hear beats, False otherwise
        - no_bursts: True if there are no bursts: too short intervals between peaks, False otherwise
    peaks : List
        List of peaks locations

    """

    # 1. Check if R peaks (or EOG peaks)  have similar amplitude. If not - data is too noisy:
    # Find R peaks (or peaks of EOG wave) using find_peaks
    height = np.mean(ch_data) + height_multiplier * np.std(ch_data)
    peaks, _ = find_peaks(ch_data, height=height, distance=round(0.5 * fs)) #assume there are no peaks within 0.5 seconds from each other.


    # scale ecg data between 0 and 1: here we dont care about the absolute values. important is the pattern: 
    # are the peak magnitudes the same on average or not? Since absolute values and hence mean and std 
    # can be different for different data sets, we can just scale everything between 0 and 1 and then
    # compare the peak magnitudes
    ch_data_scaled = (ch_data - np.min(ch_data))/(np.max(ch_data) - np.min(ch_data))
    peak_amplitudes = ch_data_scaled[peaks]

    amplitude_std = np.std(peak_amplitudes)

    if amplitude_std <= allowed_range_of_peaks_stds: 
        similar_ampl = True
        print("___MEGqc___: Peaks have similar amplitudes, amplitude std: ", amplitude_std)
    else:
        similar_ampl = False
        print("___MEGqc___: Peaks do not have similar amplitudes, amplitude std: ", amplitude_std)


    # 2. Calculate RR intervals (time differences between consecutive R peaks)
    rr_intervals = np.diff(peaks) / fs

    if ecg_or_eog.upper() == 'ECG':
        rr_dist_allowed = [0.6, 1.6] #take possible pulse rate of 100-40 bpm (hence distance between peaks is 0.6-1.6 seconds)
    elif ecg_or_eog.upper() == 'EOG':
        rr_dist_allowed = [1, 10] #take possible blink rate of 60-5 per minute (hence distance between peaks is 1-10 seconds). Yes, 60 is a very high rate, but I see this in some data sets often.


    #Count how many segment there are in rr_intervals with breaks or bursts:
    n_breaks = 0
    n_bursts = 0
    for i in range(len(rr_intervals)):
        if rr_intervals[i] > rr_dist_allowed[1]:
            n_breaks += 1
        if rr_intervals[i] < rr_dist_allowed[0]:
            n_bursts += 1

    no_breaks, no_bursts = True, True
    #Check if there are too many breaks:
    if n_breaks > len(rr_intervals)/60*10/n_breaks_bursts_allowed_per_10min:
        print("___MEGqc___: There are more than 2 breaks in the data, number: ", n_breaks)
        no_breaks = False
    if n_bursts > len(rr_intervals)/60*10/n_breaks_bursts_allowed_per_10min:
        print("___MEGqc___: There are more than 2 bursts in the data, number: ", n_bursts)
        no_bursts = False

    ecg_eval = {'similar_ampl': similar_ampl, 'no_breaks': no_breaks, 'no_bursts': no_bursts}
    
    return ecg_eval, peaks


def detect_noisy_ecg(raw: mne.io.Raw, ecg_ch: str,  ecg_or_eog: str, n_breaks_bursts_allowed_per_10min: int, allowed_range_of_peaks_stds: float, height_multiplier: float):
    
    """
    Detects noisy ECG or EOG channels.

    The channel is noisy when:

    1. The distance between the peaks of ECG/EOG signal is too large (events are not frequent enoigh for a human) or too small (events are too frequent for a human).
    2. There are too many breaks in the data (indicating lack of heartbeats or blinks for a too long period) - corrupted channel or dustructed recording
    3. Peaks are of significantly different amplitudes (indicating that the channel is noisy).

    
    Parameters
    ----------
    raw : mne.io.Raw
        Raw data.
    ecg_ch : str
        ECG channel names to be checked.
    ecg_or_eog : str
        'ECG' or 'EOG'
    n_breaks_bursts_allowed_per_10min : int
        Number of breaks allowed per 10 minutes of recording. The default is 3.
    allowed_range_of_peaks_stds : float
        Allowed range of peaks standard deviations. The default is 0.05.

        - The channel data will be scaled from 0 to 1, so the setting is universal for all data sets.
        - The peaks will be detected on the scaled data
        - The average std of all peaks has to be within this allowed range, If it is higher - the channel has too high deviation in peaks height and is counted as noisy
    
    height_multiplier: float
        Defines how high the peaks on the ECG channel should be to be counted as peaks. Higher value - higher the peak need to be, hence less peaks will be found.

        
    Returns
    -------
    bad_ecg_eog : dict
        Dictionary with channel names as keys and 'good' or 'bad' as values.
    ch_data : List
        Data of the ECG channel recorded.
    peaks : List
        List of peaks locations.
    ecg_eval_str : str
        String indicating if the channel is good or bad according to 3 conditions:
        - similar_ampl: True if peaks have similar amplitudes, False otherwise
        - no_breaks: True if there are no breaks longer than normal max distance between peaks of hear beats, False otherwise
        - no_bursts: True if there are no bursts: too short intervals between peaks, False otherwise

    """

    sfreq=raw.info['sfreq']

    bad_ecg_eog = {}
    peaks = []

    ch_data = raw.get_data(picks=ecg_ch)[0] #here ch_data will be the RAW DATA
    # get_data creates list inside of a list because expects to create a list for each channel. this is why [0]

    ecg_eval, peaks = check_3_conditions(ch_data, sfreq, ecg_or_eog, n_breaks_bursts_allowed_per_10min, allowed_range_of_peaks_stds, height_multiplier)
    print(f'___MEGqc___: {ecg_ch} satisfied conditions for a good channel: ', ecg_eval)

    #If all values in dict are true:
    if all(ecg_eval.values()):
        bad_ecg_eog[ecg_ch] = 'good'
    else:
        bad_ecg_eog[ecg_ch] = 'bad'

    ecg_eval_str = 'Overall ' + bad_ecg_eog[ecg_ch] + ' ' + ecg_or_eog + ' channel: ' + ecg_ch + ': \n - Peaks have similar amplitude: ' + str(ecg_eval["similar_ampl"]) + ' \n - No breaks (too long distances between peaks): ' + str(ecg_eval["no_breaks"]) + ' \n - No bursts (too short distances between peaks): ' + str(ecg_eval["no_bursts"]) + '\n'
    print('___MEGqc___: ', ecg_eval_str)

    return bad_ecg_eog, ch_data, peaks, ecg_eval_str


def find_epoch_peaks(ch_data: np.ndarray, thresh_lvl_peakfinder: float):
    
    """
    Find the peaks in the epoch data using the peakfinder algorithm.

    Parameters
    ----------
    ch_data : np.ndarray
        The data of the channel.
    thresh_lvl_peakfinder : float
        The threshold for the peakfinder algorithm.

    Returns
    -------
    peak_locs_pos : np.ndarray
        The locations of the positive peaks.
    peak_locs_neg : np.ndarray
        The locations of the negative peaks.
    peak_magnitudes_pos : np.ndarray
        The magnitudes of the positive peaks.
    peak_magnitudes_neg : np.ndarray
        The magnitudes of the negative peaks.

        
    """


    thresh_mean=(max(ch_data) - min(ch_data)) / thresh_lvl_peakfinder
    peak_locs_pos, _ = find_peaks(ch_data, prominence=thresh_mean)
    peak_locs_neg, _ = find_peaks(-ch_data, prominence=thresh_mean)

    try:
        peak_magnitudes_pos=ch_data[peak_locs_pos]
    except Exception:
        peak_magnitudes_pos=np.empty(0)

    try:
        peak_magnitudes_neg=ch_data[peak_locs_neg]
    except Exception:
        peak_magnitudes_neg=np.empty(0)

    return peak_locs_pos, peak_locs_neg, peak_magnitudes_pos, peak_magnitudes_neg


class Avg_artif:
    
    """ 
    Instance of this class:

    - contains average ECG/EOG epoch for a particular channel,
    - calculates its main peak (location and magnitude), possible on both smoothed and non smoothed data.
    - evaluates if this epoch is considered as artifact or not based on the main peak amplitude.
    

    Attributes
    ----------
    name : str
        name of the channel
    artif_data : List
        list of floats, average ecg epoch for a particular channel
    peak_loc : int
        locations of peaks inside the artifact epoch
    peak_magnitude : float
        magnitudes of peaks inside the artifact epoch
    wave_shape : bool
        True if the average epoch has typical wave shape, False otherwise. R wave shape  - for ECG or just a wave shape for EOG.
    artif_over_threshold : bool
        True if the main peak is considered as artifact, False otherwise. True if artifact sas magnitude over the threshold
    main_peak_loc : int
        location of the main peak inside the artifact epoch
    main_peak_magnitude : float
        magnitude of the main peak inside the artifact epoch
    artif_data_smoothed : List
        list of floats, average ecg epoch for a particular channel, smoothed using Gaussian filter
    peak_loc_smoothed : int
        locations of peaks inside the artifact epoch calculated on smoothed data
    peak_magnitude_smoothed : float
        magnitudes of peaks inside the artifact epoch calculated on smoothed data
    wave_shape_smoothed : bool
        True if the average epoch has typical wave shape, False otherwise. R wave shape  - for ECG or just a wave shape for EOG. Calculated on smoothed data
    artif_over_threshold_smoothed : bool
        True if the main peak is considered as artifact, False otherwise. True if artifact sas magnitude over the threshold. Calculated on smoothed data
    main_peak_loc_smoothed : int
        location of the main peak inside the artifact epoch. Calculated on smoothed data
    main_peak_magnitude_smoothed : float
        magnitude of the main peak inside the artifact epoch. Calculated on smoothed data
    corr_coef : float
        correlation coefficient between the ECG/EOG channels data and average data of this mag/grad channel
    p_value : float
        p-value of the correlation coefficient between the ECG/EOG channels data and average data of this mag/grad channel
    amplitude_ratio: float
        relation of the amplitude of a particular channel to all other channels
    similarity_score: float
        similarity score of the mean ecg/eog data of this channel to reference ecg/eog data comprised of both correlation and amplitude like: similarity_score = corr_coef * amplitude_ratio
    lobe: str
        which lobe his channel belongs to
    color: str
        color code for this channel according to the lobe it belongs to
    

    Methods
    -------
    __init__(self, name: str, artif_data:list, peak_loc=None, peak_magnitude=None, wave_shape:bool=None, artif_over_threshold:bool=None, main_peak_loc: int=None, main_peak_magnitude: float=None)
        Constructor
    __repr__(self)
        Returns a string representation of the object

    """

    def __init__(self, name: str, artif_data: List, peak_loc=None, peak_magnitude=None, wave_shape:bool=None, artif_over_threshold:bool=None, main_peak_loc: int=None, main_peak_magnitude: float=None, artif_data_smoothed: Union[List, None] = None, peak_loc_smoothed=None, peak_magnitude_smoothed=None, wave_shape_smoothed:bool=None, artif_over_threshold_smoothed:bool=None, main_peak_loc_smoothed: int=None, main_peak_magnitude_smoothed: float=None, corr_coef: float = None, p_value: float = None, amplitude_ratio: float = None, similarity_score: float = None, lobe: str = None, color: str = None):
        """Constructor"""
        
        self.name =  name
        self.artif_data = artif_data
        self.peak_loc = peak_loc
        self.peak_magnitude = peak_magnitude
        self.wave_shape =  wave_shape
        self.artif_over_threshold = artif_over_threshold
        self.main_peak_loc = main_peak_loc
        self.main_peak_magnitude = main_peak_magnitude
        self.artif_data_smoothed = artif_data_smoothed
        self.peak_loc_smoothed = peak_loc_smoothed
        self.peak_magnitude_smoothed = peak_magnitude_smoothed
        self.wave_shape_smoothed =  wave_shape_smoothed
        self.artif_over_threshold_smoothed = artif_over_threshold_smoothed
        self.main_peak_loc_smoothed = main_peak_loc_smoothed
        self.main_peak_magnitude_smoothed = main_peak_magnitude_smoothed
        self.corr_coef = corr_coef
        self.p_value = p_value
        self.amplitude_ratio = amplitude_ratio
        self.similarity_score = similarity_score
        self.lobe = lobe
        self.color = color


    def __repr__(self):
        """
        Returns a string representation of the object
        
        """

        return 'Mean artifact for: ' + str(self.name) + '\n - peak location inside artifact epoch: ' + str(self.peak_loc) + '\n - peak magnitude: ' + str(self.peak_magnitude) +'\n - main_peak_loc: '+ str(self.main_peak_loc) +'\n - main_peak_magnitude: '+str(self.main_peak_magnitude)+'\n - wave_shape: '+ str(self.wave_shape) + '\n - artifact magnitude over threshold: ' + str(self.artif_over_threshold)+ '\n - corr_coef: ' + str(self.corr_coef) + '\n - p_value: ' + str(self.p_value) + '\n - amplitude_ratio: ' + str(self.amplitude_ratio) + '\n - similarity_score: ' + str(self.similarity_score) + '\n - lobe: ' + str(self.lobe) + '\n - color: ' + str(self.color) + '\n - peak_loc_smoothed: ' + str(self.peak_loc_smoothed) + '\n - peak_magnitude_smoothed: ' + str(self.peak_magnitude_smoothed) + '\n - wave_shape_smoothed: ' + str(self.wave_shape_smoothed) + '\n - artif_over_threshold_smoothed: ' + str(self.artif_over_threshold_smoothed) + '\n - main_peak_loc_smoothed: ' + str(self.main_peak_loc_smoothed) + '\n - main_peak_magnitude_smoothed: ' + str(self.main_peak_magnitude_smoothed) + '\n'
    


    def get_peaks_wave(self, max_n_peaks_allowed: int, thresh_lvl_peakfinder: float):

        """
        Find peaks in the average artifact epoch and decide if the epoch has wave shape: 
        few peaks (different number allowed for ECG and EOG) - wave shape, many or no peaks - not.
        Function for non smoothed data.
        
        Parameters
        ----------
        max_n_peaks_allowed : int
            maximum number of peaks allowed in the average artifact epoch
        thresh_lvl_peakfinder : float
            threshold for peakfinder function.
        
            
        """

        peak_locs_pos_orig, peak_locs_neg_orig, peak_magnitudes_pos_orig, peak_magnitudes_neg_orig = find_epoch_peaks(ch_data=self.artif_data, thresh_lvl_peakfinder=thresh_lvl_peakfinder)
        
        self.peak_loc=np.concatenate((peak_locs_pos_orig, peak_locs_neg_orig), axis=None)
        self.peak_magnitude=np.concatenate((peak_magnitudes_pos_orig, peak_magnitudes_neg_orig), axis=None)

        if np.size(self.peak_loc)==0: #no peaks found
            self.wave_shape=False
        elif 1<=len(self.peak_loc)<=max_n_peaks_allowed:
            self.wave_shape=True
        elif len(self.peak_loc)>max_n_peaks_allowed:
            self.wave_shape=False
        else:
            print('Something went wrong with peak detection')


    def get_peaks_wave_smoothed(self, gaussian_sigma: int, max_n_peaks_allowed: int, thresh_lvl_peakfinder: float):

        """
        Find peaks in the average artifact epoch and decide if the epoch has wave shape: 
        few peaks (different number allowed for ECG and EOG) - wave shape, many or no peaks - not.
        Function for smoothed data. If it was not smoothed yet - it will be smoothed inside this function using gaussian filter.
        
        Parameters
        ----------
        gaussian_sigma : int
            sigma for gaussian smoothing
        max_n_peaks_allowed : int
            maximum number of peaks allowed in the average artifact epoch
        thresh_lvl_peakfinder : float
            threshold for peakfinder function.

        """

        if self.artif_data_smoothed is None: #if no smoothed data available yet
            self.smooth_artif(gaussian_sigma) 

        peak_locs_pos_smoothed, peak_locs_neg_smoothed, peak_magnitudes_pos_smoothed, peak_magnitudes_neg_smoothed = find_epoch_peaks(ch_data=self.artif_data_smoothed, thresh_lvl_peakfinder=thresh_lvl_peakfinder)
        
        self.peak_loc_smoothed=np.concatenate((peak_locs_pos_smoothed, peak_locs_neg_smoothed), axis=None)
        self.peak_magnitude_smoothed=np.concatenate((peak_magnitudes_pos_smoothed, peak_magnitudes_neg_smoothed), axis=None)

        if np.size(self.peak_loc_smoothed)==0:
            self.wave_shape_smoothed=False
        elif 1<=len(self.peak_loc_smoothed)<=max_n_peaks_allowed:
            self.wave_shape_smoothed=True
        elif len(self.peak_loc_smoothed)>max_n_peaks_allowed:
            self.wave_shape_smoothed=False
        else:
            print('Something went wrong with peak detection')


    def get_highest_peak(self, t: np.ndarray, before_t0: float, after_t0: float):

        """
        Find the highest peak of the artifact epoch inside the given time window. 
        Time window is centered around the t0 of the ecg/eog event and limited by before_t0 and after_t0.
        

        Parameters
        ----------
        t : List
            time vector
        before_t0 : float
            before time limit for the peak
        after_t0 : float
            after time limit for the peak
            
        Returns
        -------
        self.main_peak_loc : int
            location of the main peak
        self.main_peak_magnitude : float
            magnitude of the main peak
        
        """

        if self.peak_loc is None: #if no peaks were found on original data:
            self.main_peak_magnitude=None
            self.main_peak_loc=None
        elif self.peak_loc is not None: #if peaks were found on original data:
            self.main_peak_magnitude = -1000
            for peak_loc in self.peak_loc:
                if before_t0<t[peak_loc]<after_t0: #if peak is inside the before_t0 and after_t0 was found:
                    if self.artif_data[peak_loc] > self.main_peak_magnitude: #if this peak is higher than the previous one:
                        self.main_peak_magnitude=self.artif_data[peak_loc]
                        self.main_peak_loc=peak_loc 
    
            if self.main_peak_magnitude == -1000: #if no peak was found inside the before_t0 and after_t0:
                self.main_peak_magnitude=None
                self.main_peak_loc=None
        else:
            self.main_peak_loc, self.main_peak_magnitude = None, None


        return self.main_peak_loc, self.main_peak_magnitude
    

    def get_highest_peak_smoothed(self, t: np.ndarray, before_t0: float, after_max: float):

        """
        Find the highest peak of the artifact epoch inside the give time window on SMOOTHED data.
        Time window is centered around the t0 of the ecg/eog event and limited by before_t0 and after_t0.
        
        
        Parameters
        ----------
        t : List
            time vector
        before_t0 : float
            before time limit for the peak
        after_t0 : float
            after time limit for the peak
            maximum time limit for the peak
            
        Returns
        -------
        self.main_peak_magnitude_smoothed : float
            magnitude of the main peak on smoothed data
        self.main_peak_loc_smoothed : int
            location of the main peak on smoothed data
        
        
        """

        if self.peak_loc_smoothed is None:
            self.main_peak_magnitude_smoothed=None
            self.main_peak_loc_smoothed=None
        elif self.peak_loc_smoothed is not None:
            self.main_peak_magnitude_smoothed = -1000
            for peak_loc in self.peak_loc_smoothed:
                if before_t0<t[peak_loc]<after_max:
                    if self.artif_data_smoothed[peak_loc] > self.main_peak_magnitude_smoothed:
                        self.main_peak_magnitude_smoothed=self.artif_data_smoothed[peak_loc]
                        self.main_peak_loc_smoothed=peak_loc 
    
            if self.main_peak_magnitude_smoothed == -1000:
                self.main_peak_magnitude_smoothed=None
                self.main_peak_loc_smoothed=None

        else:    
            self.main_peak_loc_smoothed, self.main_peak_magnitude_smoothed = None, None


        return self.main_peak_loc_smoothed, self.main_peak_magnitude_smoothed
    
    
    def smooth_artif(self, gauss_sigma: int):

        """ 
        Smooth the artifact epoch using gaussian filter.
        This is done do detect the wave shape in presence of noise. 
        Usually EOG are more noisy than ECG, so need different sigma for these 2 kinds.
        
        Parameters
        ----------
        gauss_sigma : int
            sigma of the gaussian filter
            
        Returns
        -------
        self
            Avg_artif object with smoothed artifact epoch in self.artif_data_smoothed
        
        """

        data_copy=copy.deepcopy(self.artif_data)
        self.artif_data_smoothed = gaussian_filter(data_copy, gauss_sigma)

        return self
    

    def flip_artif(self):
            
        """
        Flip the artifact epoch upside down on original (non smoothed) data.
        This is only done if the need to flip was detected in flip_channels() function.
        
        Returns
        -------
        self
            Avg_artif object with flipped artifact epoch in self.artif_data and self.peak_magnitude
        
        """

        if self.artif_data is not None:
            self.artif_data = -self.artif_data
        if self.peak_magnitude is not None:
            self.peak_magnitude = -self.peak_magnitude

        return self
    

    def flip_artif_smoothed(self):
            
        """
        Flip the SMOOTHED artifact epoch upside down.
        This is only done if the need to flip was detected in flip_channels() function.
        
        Returns
        -------
        self
            Avg_artif object with flipped smoothed artifact epoch in self.artif_data_smoothed and self.peak_magnitude_smoothed
        
        """

        if self.artif_data_smoothed is not None:
            self.artif_data_smoothed = -self.artif_data_smoothed
        
        if self.peak_magnitude_smoothed is not None:
            self.peak_magnitude_smoothed = -self.peak_magnitude_smoothed

        return self

    def detect_artif_above_threshold(self, artif_threshold_lvl: float, t: np.ndarray, before_t0: float, after_t0: float):

        """
        Detect if the highest peak of the artifact epoch is above a given threshold.
        Time window is centered around the t0 of the ecg/eog event and limited by before_t0 and after_t0.

        Parameters
        ----------
        artif_threshold_lvl : float
            threshold level
        t : List
            time vector
        before_t0 : float
            minimum time limit for the peak
        after_t0 : float
            maximum time limit for the peak

        Returns
        -------
        self.artif_over_threshold : bool
            True if the highest peak is above the threshold, False otherwise

        """

        if self.artif_data is not None:
            #find the highest peak inside the time frame:
            _, main_peak_magnitude_orig = self.get_highest_peak(t=t, before_t0=before_t0, after_t0=after_t0)
            if main_peak_magnitude_orig is not None:
                if main_peak_magnitude_orig>abs(artif_threshold_lvl) and self.wave_shape is True:
                    self.artif_over_threshold=True
                else:
                    self.artif_over_threshold=False
            else:
                self.artif_over_threshold=False
        
        return self.artif_over_threshold


    def detect_artif_above_threshold_smoothed(self, artif_threshold_lvl: float, t: np.ndarray, before_t0: float, after_t0: float):

        """
        Detect if the highest peak of the artifact epoch is above a given threshold for SMOOTHED data.
        Time window is centered around the t0 of the ecg/eog event and limited by before_t0 and after_t0.

        Parameters
        ----------
        artif_threshold_lvl : float
            threshold level
        t : List
            time vector
        before_t0 : float
            minimum time limit for the peak
        after_t0 : float
            maximum time limit for the peak

        Returns
        -------
        self.artif_over_threshold : bool
            True if the highest peak is above the threshold, False otherwise

        """

        if self.artif_data_smoothed is not None:
            #find the highest peak inside the before_t0 and after_t0:
            _, main_peak_magnitude_smoothed = self.get_highest_peak(t=t, before_t0=before_t0, after_t0=after_t0)
            if main_peak_magnitude_smoothed is not None:
                if main_peak_magnitude_smoothed>abs(artif_threshold_lvl) and self.wave_shape_smoothed is True:
                    self.artif_over_threshold_smoothed=True
                else:
                    self.artif_over_threshold_smoothed=False
            else:
                self.artif_over_threshold_smoothed=False

        return self.artif_over_threshold_smoothed


def detect_channels_above_norm(norm_lvl: float, list_mean_artif_epochs: List, mean_magnitude_peak: float, t: np.ndarray, t0_actual: float, window_size_for_mean_threshold_method: float, mean_magnitude_peak_smoothed: float = None, t0_actual_smoothed: float = None):

    """
    Find the channels which got average artifact amplitude higher than the average over all channels*norm_lvl.
    
    Parameters
    ----------
    norm_lvl : float
        The norm level is the scaling factor for the threshold. The mean artifact amplitude over all channels is multiplied by the norm_lvl to get the threshold.
    list_mean_artif_epochs : List
        List of MeanArtifactEpoch objects, each hold the information about mean artifact for one channel.
    mean_magnitude_peak : float
        The magnitude the mean artifact amplitude over all channels.
    t : np.ndarray
        Time vector.
    t0_actual : float
        The time of the ecg/eog event.
    window_size_for_mean_threshold_method: float
        this value will be taken before and after the t0_actual. It defines the time window in which the peak of artifact on the channel has to present 
        to be counted as artifact peak and compared t the threshold. Unit: seconds
    mean_magnitude_peak_smoothed : float, optional
        The magnitude the mean artifact amplitude over all channels for SMOOTHED data. The default is None.
    t0_actual_smoothed : float, optional
        The time of the ecg/eog event for SMOOTHED data. The default is None.

    Returns
    -------
    affected_orig : List
        List of channels which got average artifact amplitude higher than the average over all channels*norm_lvl.
    not_affected_orig : List
        List of channels which got average artifact amplitude lower than the average over all channels*norm_lvl.
    artif_threshold_lvl : float
        The threshold level for the artifact amplitude.
    affected_smoothed : List
        List of channels which got average artifact amplitude higher than the average over all channels*norm_lvl for SMOOTHED data.
    not_affected_smoothed : List 
        List of channels which got average artifact amplitude lower than the average over all channels*norm_lvl for SMOOTHED data.
    artif_threshold_lvl_smoothed : float
        The threshold level for the artifact amplitude for SMOOTHED data.
    
    """

    before_t0=-window_size_for_mean_threshold_method+t0_actual
    after_t0=window_size_for_mean_threshold_method+t0_actual


    #Find the channels which got peaks over this mean:
    affected_orig=[]
    not_affected_orig=[]
    affected_smoothed=[]
    not_affected_smoothed=[]

    artif_threshold_lvl=mean_magnitude_peak/norm_lvl #data over this level will be counted as artifact contaminated

    if mean_magnitude_peak_smoothed is None or t0_actual_smoothed is None:
        print('___MEGqc___: ', 'mean_magnitude_peak_smoothed and t0_actual_smoothed should be provided')
    else:
        artifact_lvl_smoothed=mean_magnitude_peak_smoothed/norm_lvl  #SO WHEN USING SMOOTHED CHANNELS - USE SMOOTHED AVERAGE TOO!
        before_t0_smoothed=-window_size_for_mean_threshold_method+t0_actual_smoothed
        after_t0_smoothed=window_size_for_mean_threshold_method+t0_actual_smoothed

    # Detect which channels are affected by the artifact based on the threshold:
    for potentially_affected in list_mean_artif_epochs:

        result = potentially_affected.detect_artif_above_threshold(artif_threshold_lvl, t, before_t0, after_t0)
        if result is True:
            affected_orig.append(potentially_affected)
        else:
            not_affected_orig.append(potentially_affected)
        
        result_smoothed = potentially_affected.detect_artif_above_threshold_smoothed(artifact_lvl_smoothed, t, before_t0_smoothed, after_t0_smoothed)
        if result_smoothed is True:
            affected_smoothed.append(potentially_affected)
        else:
            not_affected_smoothed.append(potentially_affected)

    return affected_orig, not_affected_orig, artif_threshold_lvl, affected_smoothed, not_affected_smoothed, artifact_lvl_smoothed


def flip_channels(artif_per_ch_nonflipped: List, tmin: float, tmax: float, sfreq: int, params_internal: dict):

    """
    Flip the channels if the peak of the artifact is negative and located close to the estimated t0.

    Flip approach: 

    - define  a window around the ecg/eog event deteceted by mne. This is not the real t0, but  an approximation. 
        The size of the window defines by how large on average the error of mne is when mne algorithm estimates even time. 
        So for example if mne is off by 0.05s on average, then the window should be -0.05 to 0.05s. 
    - take 5 channels with the largest peak in this window - assume these peaks are the actual artifact.
    - find the average of these 5 peaks - this is the new estimated_t0 (but still not the real t0)
    - create a new window around this new t0 - in this time window all the artifact wave shapes should be located on all channels.
    - flip the channels, if they have a peak inside of this new window, but the peak is negative and it is the closest peak to estimated t0. 
        if the peak is positive - do not flip.
    - collect all final flipped+unflipped eppochs of these channels 

    
    Parameters
    ----------
    avg_artif_nonflipped : List
        List of Avg_artif objects with not flipped data.
    tmin : float
        time in sec before the peak of the artifact (negative number).
    tmax : float
        time in sec after the peak of the artifact (positive number).
    sfreq : int
        Sampling frequency.
    params_internal : dict
        Dictionary with internal parameters.


    Returns
    -------
    artifacts_flipped : List
        The list of the ecg epochs.
    artif_time_vector : np.ndarray
        The time vector for the ecg epoch (for plotting further).


    """

    artif_time_vector = np.round(np.arange(tmin, tmax+1/sfreq, 1/sfreq), 3) #yes, you need to round

    _, t0_estimated_ind, t0_estimated_ind_start, t0_estimated_ind_end = estimate_t0(artif_per_ch_nonflipped, artif_time_vector, params_internal)

    artifacts_flipped=[]

    for ch_artif in artif_per_ch_nonflipped: #for each channel:

        if ch_artif.peak_loc.size>0: #if there are any peaks - find peak_locs which is located the closest to t0_estimated_ind:
            peak_loc_closest_to_t0=ch_artif.peak_loc[np.argmin(np.abs(ch_artif.peak_loc-t0_estimated_ind))]

            #if peak_loc_closest_t0 is negative and is located in the estimated time window of the wave - flip the data:
            if (ch_artif.artif_data[peak_loc_closest_to_t0]<0) & (peak_loc_closest_to_t0>t0_estimated_ind_start) & (peak_loc_closest_to_t0<t0_estimated_ind_end):
                ch_artif.flip_artif()
                if ch_artif.artif_data_smoothed is not None: #if there is also smoothed data present - flip it as well:
                    ch_artif.flip_artif_smoothed()
            else:
                pass
        else:
            pass

        artifacts_flipped.append(ch_artif)

    return artifacts_flipped, artif_time_vector


def estimate_t0(artif_per_ch_nonflipped: List, t: np.ndarray, params_internal: dict):
    
    """ 
    Estimate t0 for the artifact. MNE has it s own estimation of t0, but it is often not accurate.
    t0 will be the point of the maximal amplitude of the artifact.
    Steps:

    1. find maxima on all channels (absolute values) in time frame, for example: -0.02<t[peak_loc]<0.012 
        (here R wave is typically detected by mne - for ecg), 
        for eog it is usually: -0.1<t[peak_loc]<0.2)
        But these are set in settings_internal.ini file.
    2. take 5 channels with most prominent peak 
    3. find estimated average t0 for all 5 channels, set it as new t0.
    

    Parameters
    ----------
    ecg_or_eog : str
        The type of the artifact: 'ECG' or 'EOG'.
    avg_ecg_epoch_data_nonflipped : np.ndarray
        The data of the channels.
    t : np.ndarray
        The time vector.
    params_internal : dict
        Dictionary with internal parameters.
        
    Returns
    -------
    t0_estimated_ind : int
        The index of the estimated t0.
    t0_estimated : float
        The estimated t0.
    t0_estimated_ind_start : int
        The start index of the time window for the estimated t0.
    t0_estimated_ind_end : int
        The end index of the time window for the estimated t0.
    
        
    """

    window_size_for_mean_threshold_method=params_internal['window_size_for_mean_threshold_method']
    before_t0 = params_internal['before_t0']
    after_t0 = params_internal['after_t0']

    #collect artif data for each channel into a numpy array:
    avg_ecg_epoch_data_nonflipped = np.array([ch.artif_data for ch in artif_per_ch_nonflipped]) 

    #find indexes of t where t is between before_t0 and after_t0 (limits where R wave typically is detected by mne):
    t_event_ind=np.argwhere((t>before_t0) & (t<after_t0))

    # cut the data of each channel to the time interval where wave is expected to be:
    avg_ecg_epoch_data_nonflipped_limited_to_event=avg_ecg_epoch_data_nonflipped[:,t_event_ind[0][0]:t_event_ind[-1][0]]

    #find 5 channels with max values in the time interval where wave is expected to be:
    max_values=np.max(np.abs(avg_ecg_epoch_data_nonflipped_limited_to_event), axis=1)
    max_values_ind=np.argsort(max_values)[::-1]
    max_values_ind=max_values_ind[:5]

    # find the index of max value for each of these 5 channels:
    max_values_ind_in_avg_ecg_epoch_data_nonflipped=np.argmax(np.abs(avg_ecg_epoch_data_nonflipped_limited_to_event[max_values_ind]), axis=1)
    
    #find average index of max value for these 5 channels, then derive t0_estimated:
    t0_estimated_average=int(np.round(np.mean(max_values_ind_in_avg_ecg_epoch_data_nonflipped)))
    #limited to event means that the index is limited to the time interval where R wave is expected to be.
    #Now need to get back to actual time interval of the whole epoch:

    #find t0_estimated to use as the point where peak of each ch data should be:
    t0_estimated_ind=t_event_ind[0][0]+t0_estimated_average #sum because time window was cut from the beginning of the epoch previously
    t0_estimated=t[t0_estimated_ind]

    # window around t0_estimated where the peak on different channels should be detected:
    t0_estimated_ind_start=np.argwhere(t==round(t0_estimated-window_size_for_mean_threshold_method, 3))[0][0] 
    t0_estimated_ind_end=np.argwhere(t==round(t0_estimated+window_size_for_mean_threshold_method, 3))[0][0]
    #yes you have to round it here because the numbers stored in in memory like 0.010000003 even when it looks like 0.01, hence np.where can't find the target float in t vector
    
    return t0_estimated, t0_estimated_ind, t0_estimated_ind_start, t0_estimated_ind_end



def calculate_artifacts_on_channels(artif_epochs: mne.Epochs, channels: List, chs_by_lobe: dict, thresh_lvl_peakfinder: float, tmin: float, tmax: float, params_internal: dict, gaussian_sigma: int):

    """
    Find channels that are affected by ECG or EOG events.
    The function calculates average ECG epoch for each channel and then finds the peak of the wave on each channel.
   

    Parameters
    ----------
    artif_epochs : mne.Epochs
        ECG epochs.
    channels : List
        List of channels to use.
    chs_by_lobe : dict
        dictionary with channel objects sorted by lobe
    thresh_lvl_peakfinder : float
        Threshold level for peakfinder.
    tmin : float
        Start time.
    tmax : float
        End time.
    params_internal : dict
        Dictionary with internal parameters.
    gaussian_sigma : int, optional
        Sigma for gaussian filter. The default is 6. Usually for EOG need higher (6-7), t s more noisy, for ECG - lower (4-5).

        
    Returns 
    -------
    all_artifs_nonflipped : List
        List of channels with Avg_artif objects, data in these is not flipped yet.
        
    """

    max_n_peaks_allowed_for_ch = params_internal['max_n_peaks_allowed_for_ch']

    max_n_peaks_allowed=round(((abs(tmin)+abs(tmax))/0.1)*max_n_peaks_allowed_for_ch)
    print('___MEGqc___: ', 'max_n_peaks_allowed_for_ch: '+str(max_n_peaks_allowed))

    #1.:
    #averaging the ECG epochs together:
    avg_epochs = artif_epochs.average(picks=channels)#.apply_baseline((-0.5, -0.2))
    #avg_ecg_epochs is evoked:Evoked objects typically store EEG or MEG signals that have been averaged over multiple epochs.
    #The data in an Evoked object are stored in an array of shape (n_channels, n_times)

    # 1. find maxima on all channels (absolute values) in time frame around -0.02<t[peak_loc]<0.012 (here R wave is typically detected by mne - for ecg, for eog it is -0.1<t[peak_loc]<0.2)
    # 2. take 5 channels with most prominent peak 
    # 3. find estimated average t0 for all 5 channels, because t0 of event which mne estimated is often not accurate

    avg_artif_data_nonflipped=avg_epochs.data #shape (n_channels, n_times)

    # 4. detect peaks on channels 
    all_artifs_nonflipped = []
    for i, ch_data in enumerate(avg_artif_data_nonflipped):  # find peaks and estimate detect wave shape on all channels
        artif_nonflipped = Avg_artif(name=channels[i], artif_data=ch_data)
        artif_nonflipped.get_peaks_wave(max_n_peaks_allowed=max_n_peaks_allowed, thresh_lvl_peakfinder=thresh_lvl_peakfinder)
        artif_nonflipped.get_peaks_wave_smoothed(gaussian_sigma = gaussian_sigma, max_n_peaks_allowed=max_n_peaks_allowed, thresh_lvl_peakfinder=thresh_lvl_peakfinder)
        all_artifs_nonflipped.append(artif_nonflipped)

    # assign lobe to each channel right away (for plotting)
    all_artifs_nonflipped = assign_lobe_to_artifacts(all_artifs_nonflipped, chs_by_lobe)

    return all_artifs_nonflipped


def find_mean_rwave_blink(ch_data: Union[List, np.ndarray], event_indexes: np.ndarray, tmin: float, tmax: float, sfreq: int):

    """
    Calculate mean R wave on the data of either original ECG channel or reconstructed ECG channel.
    In some cases (for reconstructed) there are no events, so mean Rwave can't be estimated.
    This usually does not happen for real ECG channel. Because real ECG channel passes the check even earlier in the code. (see check_3_conditions())

    Parameters
    ----------
    ch_data : np.ndarray
        Data of the channel (real or reconstructed).
    event_indexes : array
        Array of event indexes (R wave peaks).
    tmin : float
        Start time of ECG epoch (negative value).
    tmax : float
        End time of ECG epoch (positive value).
    sfreq : int
        Sampling frequency.

    Returns
    -------
    mean_rwave : np.ndarray
        Mean R wave (1 dimensional): the mean of the windows of
        ``int((tmax - tmin) * sfreq) + 1`` samples from each event's
        ``tmin``, over the events whose whole window lies in the data (an
        event nearer an edge used to add a window of zeros to the mean, which
        pulled it toward 0); zeros when none does.
    """
    expected_len = int((tmax-tmin)*sfreq)+1
    starts = np.round(np.asarray(event_indexes, dtype=float).reshape(-1) + tmin*sfreq).astype(int)
    whole = starts[(starts >= 0) & (starts + expected_len <= len(ch_data))]
    if whole.size < starts.size:
        print(f'___MEGqc___: Mean wave: {starts.size - whole.size} of {starts.size} events too close to an edge of '
              f'the data for their whole window ({tmin:g} to {tmax:g} s), left out.')
    if not whole.size:
        return np.zeros(expected_len)
    return np.mean([np.asarray(ch_data)[start:start + expected_len] for start in whole], axis=0)


def assign_lobe_to_artifacts(artif_per_ch: List, chs_by_lobe: dict):

    """ Loop over all channels in artif_per_ch and assign lobe and lobe color to each channel for plotting purposes.

    Parameters
    ----------
    artif_per_ch : List
        List of channels with Avg_artif objects.
    chs_by_lobe : dict
        Dictionary of channels grouped by lobe with color codes.

    Returns
    -------
    artif_per_ch : List
        List of channels with Avg_artif objects, now with assigned lobe and color for plotting. 

    """
    
    for lobe,  ch_list in chs_by_lobe.items(): #loop over dict of channels for plotting
        for ch_for_plot in ch_list: #same, level deeper
            for ch_artif in artif_per_ch: #loop over list of instances of Avg_artif class
                if ch_artif.name == ch_for_plot.name:
                    ch_artif.lobe = ch_for_plot.lobe
                    ch_artif.color = ch_for_plot.lobe_color
                    break

    #Check that all channels have been assigned a lobe:
    for ch_artif in artif_per_ch:
        if ch_artif.lobe is None or ch_artif.color is None:
            print('___MEGqc___: ', 'Channel ', ch_artif.name, ' has not been assigned a lobe or color for plotting. Check assign_lobe_to_artifacts().')

    return artif_per_ch

def align_artif_data(ch_wave, mean_rwave):

    """
    Align the channel data with the mean R wave by finding the time shift that maximizes the correlation between the two signals.
    
    Parameters
    ----------
    ch_wave : np.ndarray
        Channel data.
    mean_rwave : np.ndarray
        Mean R wave.

    Returns
    -------
    best_aligned_ch_wave : np.ndarray
        Channel data aligned with the mean R wave.
    best_time_shift : int
        Time shift that maximizes the correlation.
    best_correlation : float
        Correlation between the mean R wave and the aligned channel data in the best alignment.
        
    """

    # Find peaks in mean_rwave
    peaks1, _ = find_peaks(mean_rwave)

    # Initialize variables for best alignment
    best_time_shift = 0
    best_correlation = -np.inf
    best_aligned_ch_wave = None

    # Try aligning ch_wave in both orientations
    for flip in [False, True]:
        # Flip ch_wave if needed
        #aligned_ch_wave = np.flip(ch_wave) if flip else ch_wave
        aligned_ch_wave = -ch_wave if flip else ch_wave

        # Find peaks in aligned_ch_wave
        peaks2, _ = find_peaks(aligned_ch_wave)

        # Calculate the time shift based on the peak positions
        time_shift = peaks1[0] - peaks2[0]

        # Shift aligned_ch_wave to align with mean_rwave
        aligned_ch_wave = np.roll(aligned_ch_wave, time_shift)

        # Calculate the correlation between mean_rwave and aligned_ch_wave
        correlation = np.corrcoef(mean_rwave, aligned_ch_wave)[0, 1]

        # Update the best alignment if the correlation is higher
        if correlation > best_correlation:
            best_correlation = correlation
            best_time_shift = time_shift
            best_aligned_ch_wave = aligned_ch_wave
        
    return best_aligned_ch_wave, best_time_shift, best_correlation


def find_affected_by_correlation(mean_rwave: np.ndarray, artif_per_ch: List):

    """
    Calculate correlation coefficient and p-value between mean R wave and each channel in artif_per_ch.
    Higher correlation coefficient means that the channel is more likely to be affected by ECG artifact.

    Here we assume that both vectors have same length! these are defined by tmin and tmax which are set in config and propagated in this script. 
    Keep in mind if changing anything with tmin and tmax
    
    Parameters
    ----------
    mean_rwave : np.ndarray
        Mean R wave (1 dimensional).
    artif_per_ch : List
        List of channels with Avg_artif objects.

    Returns
    -------
    artif_per_ch : List
        List of channels with Avg_artif objects, now with assigned correlation coefficient and p-value.
    
    """

    
    if len(mean_rwave) != len(artif_per_ch[0].artif_data):
        print('___MEGqc___: ', 'mean_rwave and artif_per_ch.artif_data have different length! Both are defined by tmin and tmax in config.py and are use to cut the data. Keep in mind if changing anything with tmin and tmax')
        print('len(mean_rwave): ', len(mean_rwave), 'len(artif_per_ch[0].artif_data): ', len(artif_per_ch[0].artif_data))

        # Try to align by trimming or padding to the shorter length
        min_len = min(len(mean_rwave), len(artif_per_ch[0].artif_data))
        mean_rwave_trimmed = mean_rwave[:min_len]
        for ch in artif_per_ch:
            smoothed = ch.artif_data_smoothed[:min_len] if ch.artif_data_smoothed is not None else np.zeros(min_len)
            ch.corr_coef, ch.p_value = pearsonr(smoothed, mean_rwave_trimmed)
        return artif_per_ch

    for ch in artif_per_ch:
        ch.corr_coef, ch.p_value = pearsonr(ch.artif_data_smoothed, mean_rwave)
    
    return artif_per_ch


def rms_amplitude(wave):

    """
    Function to calculate the Root Mean Square (RMS) amplitude

    Parameters
    ----------
    wave : np.ndarray
        Waveform data.
    
    Returns
    -------
    rms : float
        RMS amplitude of the waveform.
    """

    return np.sqrt(np.mean(np.square(wave)))


def minmax_amplitude(wave):

    """
    Calculate the amplitude between the maximum and minimum values of the waveform to see the full amplitude of the wave.
    
    Parameters
    ----------
    wave : np.ndarray
        Waveform data.
        
    Returns
    -------
    amplitude : float
        Amplitude between the maximum and minimum values of the waveform.
        
    """

    return np.max(wave) - np.min(wave)


def find_affected_by_amplitude_ratio(artif_per_ch: List):

    """
    Calculate the amplitude ratio for each channel.

    1. Calculate the mean peak-to-peak amplitude across all channels:

    First computes the peak-to-peak amplitude (simply difference between the maximum and minimum values) for each channel's smoothed artifact data.
    The mean of these peak-to-peak amplitudes is then calculated (ptp_all_comp_waves).
    
    2. Calculate the amplitude ratio for each channel:

    For each channel, calculate the ratio between the channel's peak-to-peak amplitude (minmax_amplitude(ch.artif_data_smoothed)) and 
    the mean peak-to-peak amplitude across all channels (ptp_all_comp_waves).
    
    This ratio is stored as an attribute (amplitude_ratio) in the Avg_artif object for each channel.
    

    Parameters
    ----------
    artif_per_ch : List
        List of channels with Avg_artif objects.
        
    Returns
    -------
    artif_per_ch : List
        List of channels with Avg_artif objects, now with assigned amplitude ratio.
        
    """

    #Find MEAN peak to peak amlitude over all waves we have:
    ptp_all_comp_waves = np.mean([minmax_amplitude(ch.artif_data_smoothed) for ch in artif_per_ch])    

    # Find amplitude ratio for each channel: 
    # dibvide the peak to peak amplitude of the channel by the MEAN peak to peak amplitude of all channels
    # So we see which of the channels have higher amplutude than the average over all channels
    for ch in artif_per_ch:
        #ch.amplitude_ratio = rms_amplitude(ch.artif_data_smoothed) / rms_all_comp_waves
        ch.amplitude_ratio = minmax_amplitude(ch.artif_data_smoothed) / ptp_all_comp_waves


    #TODO: tried to normalize here, but maybe we dont need that? cos without it will give raw results
    #That can be used for in-betweeen-data sets camprarison

    #scale all amplitude ratios from 0 to 1, where 1 is the highest over all channels 
    # max_amplitude_ratio = max([ch.amplitude_ratio for ch in artif_per_ch])
    # for ch in artif_per_ch:
    #     ch.amplitude_ratio = ch.amplitude_ratio / max_amplitude_ratio

    return artif_per_ch


def find_affected_by_similarity_score(artif_per_ch: List):

    """
    Combine the two metrics like: similarity_score = correlation * amplitude_ratio

    Parameters
    ----------
    artif_per_ch : List
        List of channels with Avg_artif objects.

    Returns
    -------
    artif_per_ch : List
        List of channels with Avg_artif objects, now with assigned similarity score.

    """

    for ch in artif_per_ch:
        ch.similarity_score = abs(ch.corr_coef) * abs(ch.amplitude_ratio)

    return artif_per_ch


def split_correlated_artifacts_into_3_groups(artif_per_ch):

    """
    Collect artif_per_ch into 3 lists - for plotting:
    - a third of all channels that are the most correlated with mean_rwave
    - a third of all channels that are the least correlated with mean_rwave
    - a third of all channels that are in the middle of the correlation with mean_rwave

    Parameters
    ----------
    artif_per_ch : List
        List of objects of class Avg_artif

    Returns
    -------
    artif_per_ch : List
        List of objects of class Avg_artif, ranked by correlation coefficient
    most_correlated : List
        List of objects of class Avg_artif that are the most correlated with mean_rwave
    least_correlated : List
        List of objects of class Avg_artif that are the least correlated with mean_rwave
    middle_correlated : List
        List of objects of class Avg_artif that are in the middle of the correlation with mean_rwave
    corr_val_of_last_least_correlated : float
        Correlation value of the last channel in the list of the least correlated channels
    corr_val_of_last_middle_correlated : float
        Correlation value of the last channel in the list of the middle correlated channels
    corr_val_of_last_most_correlated : float
        Correlation value of the last channel in the list of the most correlated channels


    """

    #sort by correlation coef. Take abs of the corr coeff, because the channels might be just flipped due to their location against magnetic field::
    artif_per_ch.sort(key=lambda x: abs(x.corr_coef), reverse=True)

    most_correlated = artif_per_ch[:int(len(artif_per_ch)/3)]
    least_correlated = artif_per_ch[-int(len(artif_per_ch)/3):]
    middle_correlated = artif_per_ch[int(len(artif_per_ch)/3):-int(len(artif_per_ch)/3)]

    #get correlation values of all most correlated channels:
    all_most_correlated = [abs(ch.corr_coef) for ch in most_correlated]
    all_middle_correlated = [abs(ch.corr_coef) for ch in middle_correlated]
    all_least_correlated = [abs(ch.corr_coef) for ch in least_correlated]

    #find the correlation value of the last channel in the list of the most correlated channels:
    # this is needed for plotting correlation values, to know where to put separation rectangles.
    corr_val_of_last_most_correlated = max(all_most_correlated)
    corr_val_of_last_middle_correlated = max(all_middle_correlated)
    corr_val_of_last_least_correlated = max(all_least_correlated)

    return most_correlated, middle_correlated, least_correlated, corr_val_of_last_most_correlated, corr_val_of_last_middle_correlated, corr_val_of_last_least_correlated


def find_affected_over_mean(artif_per_ch: List, ecg_or_eog: str, params_internal: dict, thresh_lvl_peakfinder: float, m_or_g: str, norm_lvl: float, flip_data: bool, gaussian_sigma: float, artif_time_vector: np.ndarray):
    
    """
    1. Calculate average ECG epoch on the epochs from all channels. Check if average has a wave shape. 
    If no wave shape - no need to check for affected channels further.
    If it has - check further

    2. Set a threshold which defines a high amplitude of ECG event. (All above this threshold counted as potential ECG peak.)
    Threshold is the magnitude of the peak of the average ECG/EOG epoch multiplued by norm_lvl. 
    norl_lvl is chosen by user in config file
    
    3. Find all peaks above this threshold.
    Finding approach:

    - again, set t0 actual as the time point of the peak of an average artifact (over all channels)
    - again, set a window around t0_actual. this new window is defined by how long the wave of the artifact normally is. 
        The window is centered around t0 and for ECG it will be -0.-02 to 0.02s, for EOG it will be -0.1 to 0.1s.
    - find one main peak of the epoch for each channel which would be inside this window and closest to t0.
    - if this peaks magnitude is over the threshold - this channels is considered to be affected by ECG or EOG. Otherwise - not affected.
        (The epoch has to have a wave shape).

    4. Affected and non affected channels will be plotted and outputted as lists for adding to the json on the next step.

    Parameters
    ----------
    artif_per_ch : List 
        list of Avg_artif objects
    ecg_or_eog : str
        'ECG' or 'EOG'
    params_internal : dict
        dictionary with parameters from setings_internal file
    thresh_lvl_peakfinder : float
        threshold for peakfinder. Defines the magnitude of the peak of the average ECG/EOG epoch multiplued by norm_lvl.
    m_or_g : str
        'mag' or 'grad'
    chs_by_lobe : dict
        dictionary with channels grouped by lobes
    norm_lvl : float
        defines the threshold for peakfinder. Threshold = mean overall artifact poch magnitude * norm_lvl
    flip_data : bool
        ifo for plotting. If data was flipped - only upper threshold will be shown on the plot, if not - both upper and lower
    gaussian_sigma : float
        sigma for gaussian smoothing
    artif_time_vector : np.ndarray
        time vector for the artifact epoch

    Returns
    -------
    affected_channels: List
        list of affected channels
    affected_derivs: List
        list of QC_derivative objects with figures for affected and not affected channels (smoothed and not soothed versions)
    bad_avg_str : str
        string about the average artifact: if it was not considered to be a wave shape
    avg_overall_obj : Avg_artif
        Avg_artif object with the average artifact

    """

    max_n_peaks_allowed_for_avg = params_internal['max_n_peaks_allowed_for_avg']
    window_size_for_mean_threshold_method = params_internal['window_size_for_mean_threshold_method']

    artif_per_ch_only_data = [ch.artif_data for ch in artif_per_ch] # USE NON SMOOTHED data. If needed, can be changed to smoothed data
    avg_overall=np.mean(artif_per_ch_only_data, axis=0) 
    # will show if there is ecg artifact present  on average. should have wave shape if yes. 
    # otherwise - it was not picked up/reconstructed correctly

    avg_overall_obj=Avg_artif(name='Mean_'+ecg_or_eog+'_overall',artif_data=avg_overall)

    #detect peaks and wave for the average overall artifact:
    avg_overall_obj.get_peaks_wave(max_n_peaks_allowed=max_n_peaks_allowed_for_avg, thresh_lvl_peakfinder=thresh_lvl_peakfinder)
    avg_overall_obj.get_peaks_wave_smoothed(gaussian_sigma = gaussian_sigma, max_n_peaks_allowed=max_n_peaks_allowed_for_avg, thresh_lvl_peakfinder=thresh_lvl_peakfinder)

    affected_derivs=[]
    affected_channels = []

    if avg_overall_obj.wave_shape is True or avg_overall_obj.wave_shape_smoothed is True: #if the average ecg artifact is good - do steps 2 and 3:

        mean_magnitude_peak=np.max(avg_overall_obj.peak_magnitude)
        mean_ecg_loc_peak = avg_overall_obj.peak_loc[np.argmax(avg_overall_obj.peak_magnitude)]
        t0_actual=artif_time_vector[mean_ecg_loc_peak]
        #set t0_actual as the time of the peak of the average ecg artifact
        
        if avg_overall_obj.wave_shape_smoothed is not None: #if smoothed average and its peaks were also calculated:
            mean_magnitude_peak_smoothed=np.max(avg_overall_obj.peak_magnitude_smoothed)
            mean_ecg_loc_peak_smoothed = avg_overall_obj.peak_loc_smoothed[np.argmax(avg_overall_obj.peak_magnitude_smoothed)]
            t0_actual_smoothed=artif_time_vector[mean_ecg_loc_peak_smoothed]
        else:
            mean_magnitude_peak_smoothed=None
            t0_actual_smoothed=None
            
        
        tit, _ = get_tit_and_unit(m_or_g)
        
        if avg_overall_obj.wave_shape is True:
            avg_artif_description1 = tit+": (original) GOOD " +ecg_or_eog+ " average. Detected " + str(len(avg_overall_obj.peak_magnitude)) + " peak(s). Expected 1-" + str(max_n_peaks_allowed_for_avg) + " peaks (pos+neg)."
        else:
            avg_artif_description1 = tit+": (original) BAD " +ecg_or_eog+ " average. Detected " + str(len(avg_overall_obj.peak_magnitude)) + " peak(s). Expected 1-" + str(max_n_peaks_allowed_for_avg) + " peaks (pos+neg). Affected channels can not be estimated."

        if avg_overall_obj.wave_shape_smoothed is True:
            avg_artif_description2 =  tit+": (smoothed) GOOD " +ecg_or_eog+ " average. Detected " + str(len(avg_overall_obj.peak_magnitude_smoothed)) + " peak(s). Expected 1-" + str(max_n_peaks_allowed_for_avg) + " peaks (pos+neg)."
        else:
            avg_artif_description2 = tit+": (smoothed) BAD " +ecg_or_eog+ " average. Detected " + str(len(avg_overall_obj.peak_magnitude_smoothed)) + " peak(s). Expected 1-" + str(max_n_peaks_allowed_for_avg) + " peaks (pos+neg). Affected channels can not be estimated."

        avg_artif_description = avg_artif_description1 + "<p></p>" + avg_artif_description2

        print('___MEGqc___: ', avg_artif_description1)
        print('___MEGqc___: ', avg_artif_description2)

        bad_avg_str = avg_artif_description + ''

        # detect channels which are over the threshold defined by mean_magnitude_peak (average overall artifact) and norm_lvl (set in config):
        affected_channels, not_affected_channels, artifact_lvl, affected_channels_smoothed, not_affected_channels_smoothed, artifact_lvl_smoothed = detect_channels_above_norm(norm_lvl=norm_lvl, list_mean_artif_epochs=artif_per_ch, mean_magnitude_peak=mean_magnitude_peak, t=artif_time_vector, t0_actual=t0_actual, window_size_for_mean_threshold_method=window_size_for_mean_threshold_method, mean_magnitude_peak_smoothed=mean_magnitude_peak_smoothed, t0_actual_smoothed=t0_actual_smoothed)

    else: #if the average artifact is bad - end processing
        tit, _ = get_tit_and_unit(m_or_g)
        avg_artif_description = tit+": BAD " +ecg_or_eog+ " average. Detected " + str(len(avg_overall_obj.peak_magnitude)) + " peak(s). Expected 1-" + str(max_n_peaks_allowed_for_avg) + " peaks (pos+neg). Affected channels can not be estimated."
        bad_avg_str = avg_artif_description + tit+": "+ ecg_or_eog+ " signal detection/reconstruction did not produce reliable results. Affected channels can not be estimated."
        print('___MEGqc___: ', bad_avg_str)

    return affected_channels, affected_derivs, bad_avg_str, avg_overall_obj


#%%
def _is_correlation_method(use_method: str) -> bool:
    """True for every ``correlation_<source>`` method: correlation_recorded,
    correlation_reconstructed and a synthetic reference's (correlation_megnet).
    The channels are ranked the same way whatever the reference's source."""
    return str(use_method).startswith("correlation_")


def make_dict_global_ECG_EOG(channels_ranked: List, use_method: str):
    """
    Make a dictionary for the global part of simple metrics for ECG/EOG artifacts.
    For ECG/EOG no local metrics are calculated, so global is the only one.
    
    Parameters
    ----------
    channels_ranked : List
        List of all affected channels
    use_method : str
        Method used for detection of ECG/EOG artifacts: correlation_recorded, correlation_reconstructed or mean_threshold.
        Depending in this the dictionary will have difefrent structure and descriptions.
        
    Returns
    -------
    metric_global_content : dict
        Dictionary with simple metrics for ECG/EOG artifacts.
   
    """

    # sort all_affected_channels by main_peak_magnitude:
    if use_method == 'mean_threshold':
        if channels_ranked:
            all_affected_channels_sorted = sorted(channels_ranked, key=lambda ch: ch.main_peak_magnitude, reverse=True)
            affected_chs = {ch.name: ch.main_peak_magnitude for ch in all_affected_channels_sorted}
            metric_global_content = {'details':  affected_chs}
        else:
            metric_global_content = {'details':  None}
    elif _is_correlation_method(use_method):
        all_affected_channels_sorted = sorted(channels_ranked, key=lambda ch: abs(ch.corr_coef), reverse=True)
        affected_chs = {ch.name: [ch.corr_coef, ch.p_value] for ch in all_affected_channels_sorted}
        metric_global_content = {'details':  affected_chs}
    else:
        raise ValueError(f'Unknown method_used: {use_method!r}')

    return metric_global_content


def make_simple_metric_ECG_EOG(channels_ranked: dict, m_or_g_chosen: List, ecg_or_eog: str, avg_artif_str: dict, use_method: str):
    
    """
    Make simple metric for ECG/EOG artifacts as a dictionary, which will further be converted into json file.
    
    Parameters
    ----------
    channels_ranked : dict
        Dictionary with lists of channels.
    m_or_g_chosen : List
        List of channel types chosen for the analysis. 
    ecg_or_eog : str
        String 'ecg' or 'eog' depending on the artifact type.
    avg_artif_str : dict
        Dict with strings with info about the ECG/EOG channel and average artifact.
    use_method : str
        Method used for detection of ECG/EOG artifacts: correlation_recorded, correlation_reconstructed or mean_threshold.
        Depending in this the dictionary will have difefrent structure and descriptions.
        
    Returns
    -------
    simple_metric : dict
        Dictionary with simple metrics for ECG/EOG artifacts.
        
    """

    metric_global_name = 'all_channels_ranked_by_'+ecg_or_eog+'_contamination_level'
    metric_global_content = {'mag': None, 'grad': None, 'eeg': None}

    if use_method == 'mean_threshold':
        metric_global_description = 'Here presented the channels with average (over '+ecg_or_eog+' epochs of this channel) ' +ecg_or_eog+ ' artifact above the threshold. Channels are listed here in order from the highest to lowest artifact amplitude. Non affected channels are not listed. Threshld is defined as average '+ecg_or_eog+' artifact peak magnitude over al channels * norm_lvl. norm_lvl is defined in the config file. Channels are presented in the form: ch.name: ch.main_peak_magnitude.'
    elif _is_correlation_method(use_method):
        metric_global_description = 'Channels ranked by the Pearson correlation between each channel\'s average over the '+ecg_or_eog+' events (smoothed with ['+ecg_or_eog+'] gaussian_sigma) and the mean '+ecg_or_eog+' wave of the reference (' + use_method[len('correlation_'):] + '), from the largest absolute correlation to the smallest, each as ch.name: [ch.corr_coef, ch.p_value]. The sign of the correlation follows the channel\'s orientation to the field; its absolute value says how closely the channel follows the reference.'

    for m_or_g in m_or_g_chosen:
        if channels_ranked[m_or_g]: #if there are affected channels for this channel type
            metric_global_content[m_or_g]= make_dict_global_ECG_EOG(channels_ranked[m_or_g], use_method)
        else:
            metric_global_content[m_or_g]= avg_artif_str[m_or_g]

    if use_method == 'mean_threshold':
        measurement_units = True
    else:
        measurement_units = False

    simple_metric = simple_metric_basic(metric_global_name, metric_global_description, metric_global_content['mag'], metric_global_content['grad'], display_only_global=True, measurement_units = measurement_units, metric_global_content_eeg=metric_global_content.get('eeg'))

    return simple_metric



def shown_name(raw, name: str, kind: str) -> str:
    """A channel as texts name it: ``EEG059 (ECG)`` when an ECG or EOG is
    recorded on a channel typed EEG, else its name."""
    if name in raw.ch_names and raw.get_channel_types(picks=[name])[0] == 'eeg':
        return physio_leads.label(name, kind)
    return name


def _ecg_from_eeg_typed(raw, ecg_params: dict):
    """A MEG recording without an ECG channel: its EEG-typed leads that carry
    heartbeats (:mod:`meg_qc.calculation.metrics.physio_leads`). Returns
    ``(channels to use, note for the report)``; the channels are used only
    when ``[ECG] eeg_typed_channels = use``."""
    mode = physio_leads.mode_of(ecg_params)
    if mode == 'off':
        return [], ''
    found = [h for h in physio_leads.ecg_leads(raw) if h.usable]
    if not found:
        return [], ''
    best = found[0]
    # The note is printed with the rest of the ECG text.
    if mode == 'use':
        return [best.name], (f'{best.shown} carries heartbeats and is used as the ECG '
                             f'([ECG] eeg_typed_channels = use): {best.details()}\n')
    return [], (f'{best.shown} looks like an ECG: {best.details()} It is not used: set [ECG] '
                f'eeg_typed_channels = use, or fixed_channel_names = {best.name}, to use it.\n')


def _reconstructed_ecg(raw: mne.io.Raw, ecg_params: dict):
    """MNE's ECG reconstructed from the magnetometers, checked. Returns
    ``(use_method, text, channel name, data, events)`` as
    :func:`get_ECG_data_choose_method`; ``no_ecg``, said, for a recording
    without MEG channels (MNE reconstructs from them only: an EEG recording
    whose ECG channel is too noisy)."""
    if not len(mne.pick_types(raw.info, meg=True, ref_meg=False, exclude=[])):
        text = 'The ECG cannot be reconstructed: MNE makes it from MEG channels, which this recording has none of. \n'
        print('___MEGqc___: ', text)
        return 'no_ecg', text.replace('\n', '<br>'), '', np.array([]), np.array([])
    name, bad, data, events, eval_str = reconstruct_ecg_and_check(
        raw, ecg_params['n_breaks_bursts_allowed_per_10min'], ecg_params['allowed_range_of_peaks_stds'],
        ecg_params['height_multiplier'])
    use_method = 'reconstructed-bad' if bad[name] == 'bad' else 'correlation_reconstructed'
    text = 'The ECG is reconstructed from the magnetometers. \n' + eval_str
    print('___MEGqc___: ', 'The ECG is reconstructed from the magnetometers.')
    return use_method, text.replace('\n', '<br>'), name, data, events


def get_ECG_data_choose_method(raw: mne.io.Raw, ecg_params: dict, *, reconstruct: bool = True):

    """
    Choose the method of finding affected channels based on the presence and quality of ECG channel.

    Options:
    - Channel present and good: correlation with ECG channel
    - Channel present and bad or missing:correlation with reconstructed channel
    - Use mean ECG artifact as threshold (currently not used)
    
    Parameters
    ----------
    raw : mne.io.Raw
        Raw data.
    ecg_params : dict
        Dictionary with ECG parameters originating from config file. If
        ``fixed_channel_names`` is provided, those names are used instead
        of MNE channel-type detection.
    reconstruct : bool
        ``False`` stops where MNE's reconstruction would start, with
        ``use_method = 'needs_reconstruction'``: a plugin's reference comes
        before the reconstruction (recorded, then MEGnet, then
        reconstructed), and :func:`_reconstructed_ecg` is called only when no
        plugin stands in.

    Returns
    -------
    use_method : str
        String with the method chosen for the analysis.
    ecg_str : str
        String with info about the ECG channel presence.
    noisy_ch_derivs : List
        List of QC_derivative objects with plot of the ECG channel
    ecg_data:
        ECG channel data.
    event_indexes:
        Indexes of the ECG events.

    """

    fixed_ecg_names = ecg_params.get('fixed_channel_names', [])
    lead_note = ''
    if fixed_ecg_names:
        ecg_ch_name = [name for name in fixed_ecg_names if name in raw.ch_names]
        missing = [name for name in fixed_ecg_names if name not in raw.ch_names]
        if missing:
            print('___MEGqc___: ECG fixed channels not found in data:', missing)
    else:
        picks_ECG = mne.pick_types(raw.info, ecg=True)
        ecg_ch_name = [raw.info['chs'][name]['ch_name'] for name in picks_ECG]
        if not ecg_ch_name:
            ecg_ch_name, lead_note = _ecg_from_eeg_typed(raw, ecg_params)

    print ('___MEGqc___: ECG channel names:', ecg_ch_name)

    if len(ecg_ch_name)>=1: #ecg channel present

        if len(ecg_ch_name)>1: #more than 1 ecg channel present
            ecg_str = 'More than 1 ECG channel found. The first one is used to identify heartbeats. '

        ecg_ch_name = ecg_ch_name[0]

        bad_ecg_eog, ecg_data, event_indexes, ecg_eval_str = detect_noisy_ecg(raw, ecg_ch_name,  ecg_or_eog = 'ECG', n_breaks_bursts_allowed_per_10min = ecg_params['n_breaks_bursts_allowed_per_10min'], allowed_range_of_peaks_stds = ecg_params['allowed_range_of_peaks_stds'], height_multiplier = ecg_params['height_multiplier'])

        if bad_ecg_eog[ecg_ch_name] == 'bad': #ecg channel present but noisy:
            if ecg_params.get('drop_bad_ch', True):
                ecg_str = 'ECG channel data is too noisy and was dropped from the analysis. Consider checking the quality of the ECG channel on your recording device. \n'
                print('___MEGqc___: ', ecg_str)
                raw.drop_channels(ecg_ch_name)
                use_method = 'correlation_reconstructed'
            else:
                ecg_str = 'ECG channel data is noisy, but drop_bad_ch=False so recorded ECG is still used for heartbeat detection. \n'
                print('___MEGqc___: ', ecg_str)
                use_method = 'correlation_recorded'
            # TODO: here in case the recorded ECG was bad - we try to reconstruct. Think of this logic.
            # It might be better to not even try, because reconstructed is rarely better than recorded.
            # However we might have a broken ecg ch - then there is a chance that reconstruction works somewhat better.


        elif bad_ecg_eog[ecg_ch_name] == 'good': #ecg channel present and good - use it
            ecg_str = shown_name(raw, ecg_ch_name, 'ECG') + ' is used to identify heartbeats. \n'
            use_method = 'correlation_recorded'

    else: #no ecg channel present

        # Check if magnetometer channels exist for ECG reconstruction
        has_meg = len(mne.pick_types(raw.info, meg=True, eeg=False, exclude=[])) > 0
        if has_meg:
            ecg_str = 'No ECG channel found. \n'
            use_method = 'correlation_reconstructed'
        else:
            # EEG-only data: try common ECG channel names before giving up
            _common_ecg_names = ['ECG', 'EKG', 'ecg', 'ekg', 'ECG1', 'ECG2',
                                 'EKG1', 'EKG2', 'ECGL', 'ECGR']
            found_ecg_by_name = [ch for ch in _common_ecg_names if ch in raw.ch_names]
            if found_ecg_by_name:
                ecg_ch_name = found_ecg_by_name[0]
                # Re-type it so MNE recognizes it as ECG.
                # If the channel is part of an SSP projector (e.g. 'Average
                # EEG reference'), we need to remove those projectors first,
                # otherwise set_channel_types will raise RuntimeError.
                try:
                    raw.set_channel_types({ecg_ch_name: 'ecg'})
                except RuntimeError:
                    # Remove projectors that contain this channel and retry
                    projs_to_keep = []
                    for proj in raw.info['projs']:
                        col_names = proj['data'].get('col_names', [])
                        if ecg_ch_name not in col_names:
                            projs_to_keep.append(proj)
                        else:
                            print(f'___MEGqc___: Removing projector "{proj["desc"]}" '
                                  f'that contains ECG channel {ecg_ch_name}.')
                    raw.info['projs'] = projs_to_keep
                    try:
                        raw.set_channel_types({ecg_ch_name: 'ecg'})
                    except Exception as exc2:
                        print(f'___MEGqc___: Still cannot retype {ecg_ch_name}: {exc2}')
                        ecg_str = (f'ECG channel {ecg_ch_name} found but cannot be '
                                   f'retyped due to projector conflict: {exc2}. '
                                   'ECG metric skipped.\n')
                        use_method = 'no_ecg'
                print(f'___MEGqc___: Found ECG channel by name: {ecg_ch_name}')
                if mne.channel_type(raw.info, raw.ch_names.index(ecg_ch_name)) == 'ecg':  # retyped
                    bad_ecg_eog, ecg_data, event_indexes, ecg_eval_str = detect_noisy_ecg(
                        raw, ecg_ch_name, ecg_or_eog='ECG',
                        n_breaks_bursts_allowed_per_10min=ecg_params['n_breaks_bursts_allowed_per_10min'],
                        allowed_range_of_peaks_stds=ecg_params['allowed_range_of_peaks_stds'],
                        height_multiplier=ecg_params['height_multiplier'])
                    if bad_ecg_eog[ecg_ch_name] == 'good':
                        ecg_str = ecg_ch_name + ' is used to identify heartbeats (detected by common name). \n'
                        use_method = 'correlation_recorded'
                    else:
                        ecg_str = (f'ECG channel {ecg_ch_name} was found by name but is too noisy. '
                                   'ECG metric cannot be computed for EEG-only data without a good ECG channel. \n')
                        use_method = 'no_ecg'
            else:
                # No ECG channel at all in EEG-only data — skip gracefully
                ecg_str = ('No ECG channel found and no MEG channels available for '
                           'ECG reconstruction. ECG metric is skipped for '
                           'EEG-only data without a dedicated ECG channel. \n')
                print('___MEGqc___: ', ecg_str)
                use_method = 'no_ecg'

        # _, _, _, ecg_data = mne.preprocessing.find_ecg_events(raw, return_ecg=True)
        # # here the RECONSTRUCTED ecg data will be outputted (based on magnetometers), and only if u set return_ecg=True and no real ec channel present).
        # ecg_data = ecg_data[0]

    ecg_str = lead_note + ecg_str
    if use_method == 'no_ecg':
        ecg_str_total = ecg_str.replace('\n', '<br>')
        return use_method, ecg_str_total, '', np.array([]), np.array([])

    if use_method == 'correlation_reconstructed':
        if not reconstruct:
            print('___MEGqc___: ', ecg_str)
            return 'needs_reconstruction', ecg_str.replace('\n', '<br>'), '', np.array([]), np.array([])
        use_method, text, ecg_ch_name, ecg_data, event_indexes = _reconstructed_ecg(raw, ecg_params)
        ecg_str += text
        ecg_eval_str = ''

    print('___MEGqc___: ', ecg_str)

    ecg_str_total = ecg_str + ecg_eval_str
    #Replace all \n with <br> for the html report:
    ecg_str_total = ecg_str_total.replace('\n', '<br>')

    return use_method, ecg_str_total, ecg_ch_name, ecg_data, event_indexes


def get_EOG_data(raw: mne.io.Raw, eog_params: dict):
    """The EOG channels, each with the blinks found on it.

    The channels are the ones named in ``fixed_channel_names`` (those present
    in the data), else the channels typed EOG. Each is searched for
    blink-shaped peaks (:mod:`meg_qc.calculation.metrics.blinks`); the channel
    with the most of them, at a plausible rate and size, carries the blinks.

    Returns
    -------
    eog_str : str
        What was found, for the report (HTML).
    ranked : list of blinks.ChannelBlinks
        Every channel, the ones carrying blinks first; empty when the
        recording has no EOG channel.
    """
    fixed_eog_names = eog_params.get('fixed_channel_names', [])
    if fixed_eog_names:
        names = [name for name in fixed_eog_names if name in raw.ch_names]
        missing = [name for name in fixed_eog_names if name not in raw.ch_names]
        if missing:
            print('___MEGqc___: EOG fixed channels not found in data:', missing)
    else:
        names = [raw.ch_names[i] for i in mne.pick_types(raw.info, meg=False, eeg=False, stim=False, eog=True)]
    print('___MEGqc___: EOG channel names:', names)
    note = ''
    if not names and not fixed_eog_names:
        names, note = _eog_from_eeg_typed(raw, eog_params)
    if not names:
        eog_str = note + 'No EOG channels found in this data set - EOG artifacts can not be detected.'
        print('___MEGqc___: No EOG channels found in this data set - EOG artifacts can not be detected.')
        return eog_str, []

    ranked = blinks.rank_raw_channels(raw, names)
    for ch in ranked:
        if ch.name in raw.ch_names and raw.get_channel_types(picks=[ch.name])[0] == 'eeg':
            ch.display_name = physio_leads.label(ch.name, 'EOG')
    lines = blinks.summary_lines(ranked)
    for line in lines:
        print(f'___MEGqc___: {line}')
    return note + '<br>'.join(lines) + '<br>', ranked


def _eog_from_eeg_typed(raw, eog_params: dict):
    """A MEG recording without an EOG channel: its EEG-typed leads that carry
    blinks (not an ECG lead). Returns ``(channels to use, note for the
    report)``; the channels are used only when ``[EOG] eeg_typed_channels =
    use``."""
    mode = physio_leads.mode_of(eog_params)
    if mode == 'off':
        return [], ''
    found = [ch for ch in physio_leads.eog_leads(raw) if ch.usable]
    if not found:
        return [], ''
    shown = ', '.join(ch.shown for ch in found)
    if mode == 'use':
        note = f'{shown} carries blinks and is used as the EOG ([EOG] eeg_typed_channels = use).'
        print(f'___MEGqc___: {note}')
        return [ch.name for ch in found], note + '<br>'
    names = ', '.join(ch.name for ch in found)
    note = (' '.join(f'{ch.shown} looks like an EOG: {ch.details()}' for ch in found)
            + f' It is not used: set [EOG] eeg_typed_channels = use, or fixed_channel_names = '
              f'{names}, to use it.')
    print(f'___MEGqc___: {note}')
    return [], note + '<br>'


def reconstruct_ecg_and_check(raw: mne.io.Raw, n_breaks_bursts_allowed_per_10min: int, allowed_range_of_peaks_stds: float, height_multiplier: float):

    """
    Reconstruct ECG channel based on magnetometers data and check if it is good.
    
    Parameters
    ----------
    raw : mne.io.Raw
        Raw data.
    n_breaks_bursts_allowed_per_10min : int
        Number of breaks and bursts allowed per 10 minutes.
    allowed_range_of_peaks_stds : float
        Allowed range of peaks in standard deviations.
    height_multiplier : float
        Multiplier for the height of the peaks.
    
    
    Returns
    -------
    bad_ecg_eog: dict
        Dictionary with info about the ECG channel quality.
    ecg_data:
        ECG channel data.
    peaks: np.ndarray
        Peaks of the ECG channel.
    ecg_eval_str: str
        String with info about the ECG channel quality.
    ecg_ch: str
        Name of the ECG channel: 'Reconstructed_ECG_ch'.
        
    """

    ecg_ch = 'Reconstructed_ECG_ch'
    sfreq = raw.info['sfreq']

    _, _, _, ecg_data = mne.preprocessing.find_ecg_events(raw, return_ecg=True)
    # here the RECONSTRUCTED ecg data will be outputted (based on magnetometers), 
    # and only if u set return_ecg=True and no real ecg channel present).
    ecg_data = ecg_data[0]
    
    ecg_eval, peaks = check_3_conditions(ecg_data, sfreq, 'ECG', n_breaks_bursts_allowed_per_10min, allowed_range_of_peaks_stds, height_multiplier)
    print(f'___MEGqc___: {ecg_ch} satisfied conditions for a good channel: ', ecg_eval)

    bad_ecg_eog = {}
    #If all values in disct are true:
    if all(ecg_eval.values()):
        bad_ecg_eog[ecg_ch] = 'good'
    else:
        bad_ecg_eog[ecg_ch] = 'bad'

    ecg_eval_str = 'Overall ' + bad_ecg_eog[ecg_ch] + ' '  + ecg_ch + ' : \n - Peaks have similar amplitude: ' + str(ecg_eval["similar_ampl"]) + ' \n - No breaks (too long distances between peaks): ' + str(ecg_eval["no_breaks"]) + ' \n - No bursts (too short distances between peaks): ' + str(ecg_eval["no_bursts"]) + '\n'
    print('___MEGqc___: ', ecg_eval_str)

    return ecg_ch, bad_ecg_eog, ecg_data, peaks, ecg_eval_str



def check_mean_wave(ecg_data: np.ndarray, ecg_or_eog: str, event_indexes: np.ndarray, tmin: float, tmax: float, sfreq: int, params_internal: dict, thresh_lvl_peakfinder: float):

    """
    Calculate mean R wave based on either real ECG channel data or on reconstructed data (depends on the method used) 
    and check if it has an R wave shape.
    Plot Rwave with peaks.
    
    Parameters
    ----------
    use_method : str
        String with the method chosen for the analysis.
    ecg_data: np.ndarray
        ECG channel data. If it s empty, it will be reconstructed here
    event_indexes:
        Indexes of the ECG events.
    tmin : float
        Epoch start time before event (negative value)
    tmax : float
        Epoch end time after event (positive value)
    sfreq : float
        Sampling frequency
    params_internal : dict
        Dictionary with internal parameters originating from settings_internal.
    thresh_lvl_peakfinder : float
        Threshold level for peakfinder function.
    
    Returns
    -------
    mean_rwave_obj.wave_shape: bool
        True if the mean R wave shape is good, False if not.
    ecg_str_checked: str
        String with info about the ECG channel quality (after checking)
    mean_rwave: np.array
        Mean R wave (1 dimensional).
    mean_rwave_time: np.array
        Time vector for the mean R wave.
    
    """

    max_n_peaks_allowed_for_avg=params_internal['max_n_peaks_allowed_for_avg']

    #Calculate average over the whole reconstrcted channels and check if it has an R wave shape:

    if len(event_indexes) <1:
        ecg_str_checked = 'No expected wave shape was detected in the averaged event of '+ecg_or_eog+' channel.'
        print('___MEGqc___: ', ecg_str_checked)

        return False, ecg_str_checked, np.empty((0, 0)), np.empty((0, 0))

    mean_rwave = find_mean_rwave_blink(ecg_data, event_indexes, tmin, tmax, sfreq)  

    mean_rwave_obj=Avg_artif(name='Mean_rwave', artif_data=mean_rwave)

    #detect peaks and wave for the average overall artifact:
    mean_rwave_obj.get_peaks_wave(max_n_peaks_allowed=max_n_peaks_allowed_for_avg, thresh_lvl_peakfinder=thresh_lvl_peakfinder)

    if mean_rwave_obj.wave_shape is True:
        ecg_str_checked = 'Mean event of '+ecg_or_eog+' channel has expected shape.'
        print('___MEGqc___: ', ecg_str_checked)
    else:
        ecg_str_checked = 'Mean events of '+ecg_or_eog+' channel does not have expected shape. Artifact detection was not performed.'
        print('___MEGqc___: ', ecg_str_checked)

    if mean_rwave.size > 0:
        mean_rwave_time = np.linspace(tmin, tmax, len(mean_rwave))
    else:
        #empty array
        mean_rwave_time = np.empty((0, 0))

    return mean_rwave_obj.wave_shape, ecg_str_checked, mean_rwave, mean_rwave_time


# ___________ Functions for alignment of ECG with meg channels:

def find_t0_mean(ch_data: Union[List, np.ndarray]):

    """
    Find all t0 options for the mean ECG wave.

    Parameters
    ----------
    ch_data : np.ndarray or list
        averaged ECG channel data.
    
    Returns
    -------
    potential_t0: List
        List with all potential t0 options for the mean ECG wave.
        Will be used to get all possible option for shifting the ECG wave to align it with the MEG channels.
    """

    
    prominence=(max(ch_data) - min(ch_data)) / 8
    #run peak detection:
    peaks_pos_loc, _ = find_peaks(ch_data, prominence=prominence)
    peaks_neg_loc, _ = find_peaks(-ch_data, prominence=prominence)
    
    #put all these together and sort by which comes first:
    if len(peaks_pos_loc) == 0:
        peaks_pos_loc = [None]
    if len(peaks_neg_loc) == 0:
        peaks_neg_loc = [None]

    potential_t0 = list(peaks_pos_loc) + list(peaks_neg_loc)
    potential_t0 = [item for item in potential_t0 if item is not None]
    potential_t0 = sorted(potential_t0)

    if len(potential_t0) == 0: #if no peaks were found - just take the max of ch_data:
        potential_t0 = [np.argmax(ch_data)]

    return potential_t0

def find_t0_highest(ch_data: np.ndarray):

    """
    Find the t0 as the largest in absolute amplitude peak of the ECG artifact on ONE channel.
    This function is looped over all channels to find the t0 for all channels.

    Parameters
    ----------
    ch_data : np.ndarray or list
        the data for average ECG artifact on meg channel.

    Returns
    -------
    t0: int
        t0 for the channel (index, not the seconds!).
    """
    
    prominence=(max(ch_data) - min(ch_data)) / 8
    #run peak detection:
    peaks_pos_loc, _ = find_peaks(ch_data, prominence=prominence)
    if len(peaks_pos_loc) == 0:
        peaks_pos_loc = None
    else:
        peaks_pos_magn = ch_data[peaks_pos_loc]
        # find peak with highest magnitude:
        max_peak_pos_loc = peaks_pos_loc[np.argmax(peaks_pos_magn)]


    peaks_neg_loc, _ = find_peaks(-ch_data, prominence=prominence)
    if len(peaks_neg_loc) == 0:
        peaks_neg_loc = None
    else:
        peaks_neg_magn = ch_data[peaks_neg_loc]
        min_peak_neg_loc = peaks_neg_loc[np.argmin(peaks_neg_magn)]

    if peaks_pos_loc is None and peaks_neg_loc is None:
        t0 = None
    elif peaks_pos_loc is None:
        t0 = min_peak_neg_loc
    elif peaks_neg_loc is None:
        t0 = max_peak_pos_loc
    else:
        #choose the one with highest absolute magnitude:
        if abs(ch_data[max_peak_pos_loc]) > abs(ch_data[min_peak_neg_loc]):
            t0 = max_peak_pos_loc
        else:
            t0 = min_peak_neg_loc

    return t0


def find_t0_channels(artif_per_ch: List, tmin: float, tmax: float):

    """ 
    Run peak detection on all channels and find the 10 channels with the highest peaks.
    Then find the t0 for each of these channels and take the mean of these t0s as the final t0.
    It is also possible that t0 of these 10 channels dont concentrate around the same point, but around 1 points.
    For this reason there is a check on how far the time points are from each other. If over 0.01, then they probabably 
    concentrate around 2 points and then just the 1 highest magnitude (not the mean) as taken as the final t0.

    Parameters
    ----------
    artif_per_ch : List
        List of Avg_artif objects, one for each channel.
    tmin : float
        Start time of epoch.
    tmax : float
        End time of epoch.  

    Returns
    -------
    t0_channels : int
        The final t0 (index, not the seconds!) that will be used for all channels as a reference point. 
        To this point the Average ECG will be aligned.

    """
    
    chosen_t0 = []
    chosen_t0_magnitudes = []

    for ch in artif_per_ch:
        data = ch.artif_data_smoothed
        
        #potential_t0 = find_t0_1ch(data)
        ch_t0 = find_t0_highest(data)
        
        if ch_t0 is not None:
            chosen_t0.append(ch_t0)
            chosen_t0_magnitudes.append(abs(data[ch_t0]))
            #take absolute value of magnitudes because we don't care if it's positive or negative

    #CHECK IF ABS IS ACTUALLY BETTER THAN NOT ABS

    #find the 10 channels with the highest magnitudes:
    chosen_t0_magnitudes = np.array(chosen_t0_magnitudes)
    chosen_t0 = np.array(chosen_t0)
    chosen_t0_sorted = chosen_t0[np.argsort(chosen_t0_magnitudes)]
    chosen_t0_sorted = chosen_t0_sorted[-10:]


    #find the distance between 10 chosen peaks:
    t = np.linspace(tmin, tmax, len(artif_per_ch[0].artif_data_smoothed))
    time_max = t[np.max(chosen_t0_sorted)]
    time_min = t[np.min(chosen_t0_sorted)]

    #if the values of 10 highest peaks are close together, take the mean of them:
    if abs(time_max - time_min) < 0.01:
        #find the average location of the highest peak over the 10 channels:
        t0_channels = int(np.mean(chosen_t0_sorted))
    else: 
        #if not close - this is the rare case when half of channels have first of phase of r wave stronger 
        #and second half has second part of r wave stronger. And these 2 are almost the same amplitude.
        #so if we would take mean - they will cancel out and we will get the middle lowest point of rwave instead of a peak.
        # so we take the highest peak instead:
        t0_channels = int(np.max(chosen_t0_sorted))

    return t0_channels


def shift_mean_wave(mean_rwave: np.ndarray, ind_t0_channels: int, ind_t0_mean: int):

    """
    Shifts the mean ECG wave to align with the ECG artifacts found on meg channels.
    np.roll is used to shift. meaning: for example when shift to the right: 
    the end of array will be attached in the beginning to the left.
    Usually ok, but it may cause issues if the array was originally very short or very strongly shifted, 
    then it may split the wave shape in half and the shifted wave will look completely unusable.
    Therefore, dont limit tmin and tmax too tight in config file (default is good). 
    Or come up with other way instead of np.roll.

    Parameters
    ----------
    mean_rwave : np.ndarray
        The mean ECG wave, not shifted yet.
    t0_channels : int
        The location of the peak of ECG artifact on the MEG channels. (This is not seconds! This is index).
    t0_mean : int
        The location of the peak of the mean ECG wave on the ECG channel. (This is not seconds! This is index).
    
    Returns
    -------
    mean_rwave_shifted : np.ndarray
        The mean ECG wave shifted to align with the ECG artifacts found on meg channels.
    
    """

    t0_shift = ind_t0_channels - ind_t0_mean
    mean_rwave_shifted = np.roll(mean_rwave, t0_shift)

    return mean_rwave_shifted


def align_mean_rwave(mean_rwave: np.ndarray, artif_per_ch: List, tmin: float, tmax: float):

    """ Aligns the mean ECG wave with the ECG artifacts found on meg channels.
    1) The average highest point of 10 most prominent meg channels is used as reference.
    The ECG artifact is shifted multiple times, 
    2) each time the correlation of ECG channel with
    meg channel artifacts is calculated, then the alignment version which shows highest correlation 
    is chosen as final.
    Part 1) is done inside this function, part 2) is done inside the main ECG_meg_qc function, 
    but they are both the part of one algorithm.

    Parameters
    ----------
    mean_rwave : np.array
        The mean ECG wave (resulting from recorded or recosntructed ECG signal).
    artif_per_ch : List
        List of Avg_artif objects, each of which contains the ECG artifact from one MEG channel.
    tmin : float
        The start time of the ECG artifact, set in config
    tmax : float
        The end time of the ECG artifact, set in config
    
    Returns
    -------
    mean_rwave_shifted_variations : List
        List of arrays. Every array is a variation of he mean ECG wave shifted 
        to align with the ECG artifacts found on meg channels.
    
    """

    t0_channels = find_t0_channels(artif_per_ch, tmin, tmax)

    
    t0_mean = find_t0_mean(mean_rwave)
    

    mean_rwave_shifted_variations = []
    for t0_m in t0_mean:
        mean_rwave_shifted_variations.append(shift_mean_wave(mean_rwave, t0_channels, t0_m))
    

    #plot every variation, useful for debugging

    # t0_time_channels = t[t0_channels] #for plotting
    # t0_time_mean = t[t0_mean] #for plottting

    # for i, mean_rwave_shifted in enumerate(mean_rwave_shifted_variations):
    #     fig = go.Figure()
    #     fig.add_trace(go.Scatter (x=t, y=mean_rwave_shifted, mode='lines', name='mean_rwave_shifted'))
    #     fig.add_trace(go.Scatter (x=t, y=mean_rwave, mode='lines', name='mean_rwave'))
    #     fig.add_vline(x=t0_time_channels, line_dash="dash", line_color="red", name='t0_channels')
    #     fig.add_vline(x=t0_time_mean, line_dash="dash", line_color="blue", name='t0_mean')
    #     fig.update_layout(title='Mean R wave shifted to align with the ECG artifacts found on meg channels')
    #     fig.show()

    return mean_rwave_shifted_variations


#%%
def _epochs_at(raw, events, picks, tmin: float, tmax: float):
    """MEG epochs around a reference's events (sample numbers from the start
    of the data; MNE counts from ``raw.first_samp``), the data as they are:
    a projector the file holds unapplied is not applied (``[GENERAL]
    apply_projectors`` applies them to the data before every measure; MNE's
    ECG epochs never apply them either)."""
    events = np.asarray(events, dtype=int).reshape(-1)
    ev = np.column_stack([events + raw.first_samp, np.zeros(events.size, dtype=int),
                          np.ones(events.size, dtype=int)])
    return mne.Epochs(raw, ev, event_id=1, tmin=tmin, tmax=tmax, picks=picks, preload=True,
                      baseline=None, reject_by_annotation=False, proj=False, verbose=False)


def _rank_against(raw, kind: str, events, mean_wave, *, channels, chs_by_lobe, m_or_g_chosen,
                  tmin, tmax, params_internal, thresh_lvl_peakfinder, gaussian_sigma):
    """Every channel's average artifact at the reference's events, ranked by
    its likeness to the reference's mean waveform (correlation, amplitude
    ratio, similarity). For ECG the mean waveform is also shifted to the
    alignment that correlates best, as for a recorded channel.

    Returns ``({m_or_g: ranked channels}, mean waveform as aligned)``."""
    ranked, shifted_best = {}, np.asarray(mean_wave)
    for m_or_g in m_or_g_chosen:
        epochs = _epochs_at(raw, events, channels[m_or_g], tmin, tmax)
        if len(epochs) == 0:
            ranked[m_or_g] = []
            continue
        artif = calculate_artifacts_on_channels(
            epochs, channels[m_or_g], chs_by_lobe=chs_by_lobe[m_or_g],
            thresh_lvl_peakfinder=thresh_lvl_peakfinder, tmin=tmin, tmax=tmax,
            params_internal=params_internal, gaussian_sigma=gaussian_sigma)
        best = None
        if kind == 'ECG':
            best_corr = -1.0
            for shifted in align_mean_rwave(np.asarray(mean_wave), artif, tmin, tmax):
                corr = find_affected_by_correlation(shifted, copy.deepcopy(artif))
                if corr is None:
                    continue
                score = np.nanmean(sorted((abs(c.corr_coef) for c in corr), reverse=True)[:10])
                if score > best_corr:
                    best_corr, best, shifted_best = score, corr, shifted
        else:
            best = find_affected_by_correlation(np.asarray(mean_wave), artif)
        if best is None:
            ranked[m_or_g] = artif
            continue
        ranked[m_or_g] = find_affected_by_similarity_score(find_affected_by_amplitude_ratio(best))
    return ranked, shifted_best


def _event_agreement(events, other_events, sfreq: float, tolerance_s: float) -> dict:
    """How well two sets of events agree: the share of ``events`` with one of
    ``other_events`` within ``tolerance_s`` (precision, taking the other as
    truth) and the share of ``other_events`` found that way (recall)."""
    a = np.sort(np.asarray(events, dtype=float).reshape(-1))
    b = np.sort(np.asarray(other_events, dtype=float).reshape(-1))
    if a.size == 0 or b.size == 0:
        return {}
    tol = tolerance_s * float(sfreq)

    def share(x, y):
        pos = np.clip(np.searchsorted(y, x), 1, y.size - 1) if y.size > 1 else np.zeros(x.size, int)
        near = np.minimum(np.abs(x - y[pos]), np.abs(x - y[np.maximum(pos - 1, 0)]))
        return float(np.mean(near <= tol))

    return {'agreement_precision': round(share(a, b), 3),
            'agreement_recall': round(share(b, a), 3),
            'agreement_tolerance_ms': round(1000 * tolerance_s)}


def _rate(n_events: int, n_samples: int, sfreq: float) -> float:
    minutes = n_samples / float(sfreq) / 60.0 if n_samples else 0.0
    return round(n_events / minutes, 1) if minutes > 0 else 0.0


def _analyze_plugin_reference(raw, kind: str, ref, *, params, params_internal, channels,
                              chs_by_lobe, m_or_g_chosen, as_main: bool,
                              compare_with=None) -> tuple:
    """A plugin's reference analyzed like a recorded ECG/EOG channel: its
    events, its mean waveform and the shape check, then every channel ranked
    against it at its events.

    ``as_main``: it stands in for the recorded or reconstructed reference, so
    its files carry the main names (``desc-ECGchannel``, ``desc-ECGs``) and its
    simple metric is the metric's. Otherwise they are named after the plugin
    (``desc-ECGchannelmegnet``, ``desc-ECGsmegnet``). ``compare_with`` is
    ``(events, label)`` of a recorded or reconstructed reference of the same
    recording, to say how far the two agree.

    Returns ``(derivatives, simple_metric, text, ok)``."""
    sfreq = raw.info['sfreq']
    tmin = params_internal[f'{kind.lower()}_epoch_tmin']
    tmax = params_internal[f'{kind.lower()}_epoch_tmax']
    thresh = params['thresh_lvl_peakfinder']
    signal, events, _ = _preprocess_synthetic_reference(
        np.asarray(ref.signal(kind).signal), kind, sfreq, params, ref.lowpass_h_freq[kind])
    n_events = int(len(events))
    rate = _rate(n_events, len(signal), sfreq)
    what = 'heartbeats' if kind == 'ECG' else ('blinks' if 'saccade' not in str(ref.signal(kind).description) else 'eye movements')
    source = ref.signal(kind).description or ref.label
    text = (f'{ref.label} {kind} reference: {source}. {n_events} {what} detected '
            f'({rate} per minute).')
    agreement = {}
    # ``compare_with``: one (events, label) or several (each recorded EOG
    # channel): the closest match is reported, with the channel's name.
    candidates = [compare_with] if isinstance(compare_with, tuple) else list(compare_with or [])
    best_score = -1.0
    for other_events, other_label in candidates:
        if len(other_events) == 0:
            continue
        found = _event_agreement(events, other_events, sfreq, 0.08 if kind == 'ECG' else 0.25)
        if found:
            score = found['agreement_precision'] + found['agreement_recall']
            if score > best_score:
                best_score, agreement = score, dict(found, agreement_reference=other_label)
    if agreement:
        text += (f' Against the {agreement["agreement_reference"]}: '
                 f'{round(100 * agreement["agreement_precision"])} % of its {what} match one there '
                 f'within {agreement["agreement_tolerance_ms"]} ms, and '
                 f'{round(100 * agreement["agreement_recall"])} % of those are found.')

    mean_good, checked, mean_wave, mean_time = check_mean_wave(
        signal, kind, events, tmin, tmax, sfreq, params_internal, thresh)
    text += ' ' + checked
    channel_name = ref.channel_name(kind)
    suffix = '' if as_main else ref.source
    method = ref.method
    simple = {'description': text, 'n_events': n_events, 'events_rate_per_min': rate,
              'mean_waveform_ok': bool(mean_good)}
    if not mean_good or n_events == 0:
        df = _build_reference_df(channel_name=channel_name, signal=signal, event_indexes=events,
                                 sfreq=sfreq, mean_wave=mean_wave, mean_wave_time=mean_time,
                                 source_label=ref.source, source_name=ref.label,
                                 component_ids=ref.signal(kind).component_ids,
                                 component_probs=ref.signal(kind).component_probs, extra=agreement)
        return [QC_derivative(content=df, name=f'{kind}channel{suffix}', content_type='df')], simple, text, False

    lobes = copy.deepcopy(chs_by_lobe)
    ranked, shifted = _rank_against(
        raw, kind, events, mean_wave, channels=channels, chs_by_lobe=lobes,
        m_or_g_chosen=m_or_g_chosen, tmin=tmin, tmax=tmax, params_internal=params_internal,
        thresh_lvl_peakfinder=thresh, gaussian_sigma=params['gaussian_sigma'])
    time_vector = np.round(np.arange(tmin, tmax + 1 / sfreq, 1 / sfreq), 3)
    for m_or_g in m_or_g_chosen:
        for lobe_channels in lobes[m_or_g].values():
            for lobe_ch in lobe_channels:
                (lobe_ch.add_ecg_info if kind == 'ECG' else lobe_ch.add_eog_info)(ranked[m_or_g], time_vector)
    df = _build_reference_df(channel_name=channel_name, signal=signal, event_indexes=events,
                             sfreq=sfreq, mean_wave=mean_wave, mean_wave_time=mean_time,
                             source_label=ref.source, source_name=ref.label,
                             mean_wave_shifted=shifted if kind == 'ECG' else None,
                             component_ids=ref.signal(kind).component_ids,
                             component_probs=ref.signal(kind).component_probs, extra=agreement)
    derivs = [QC_derivative(content=df, name=f'{kind}channel{suffix}', content_type='df')]
    derivs += chs_dict_to_csv(lobes, file_name_prefix=f'{kind}s{suffix}')
    if as_main:
        simple = make_simple_metric_ECG_EOG(ranked, m_or_g_chosen, kind, {m: '' for m in ('mag', 'grad', 'eeg')}, method)
        simple['description'] = text
        simple['n_events'], simple['events_rate_per_min'] = n_events, rate
    return derivs, simple, text, True


def stand_in_reference(references, kind: str):
    """The first plugin reference that may stand in for the recording's own
    (``fallback`` or ``always``) and found one, computed now if it was not:
    with ``fallback`` this is the only moment a plugin runs."""
    for ref in references:
        if ref.stands_in(kind) and ref.ensure().signal(kind) is not None:
            return ref
    return None


def main_reference_source(derivs, kind: str) -> str:
    """Where the main ``kind`` reference came from, as its table records it:
    ``recorded``, ``mne_reconstructed`` or a plugin's name (``megnet``);
    ``none`` when there was no reference."""
    for deriv in derivs:
        if getattr(deriv, 'name', '') == f'{kind}channel' and isinstance(getattr(deriv, 'content', None), pd.DataFrame):
            column = deriv.content.get('signal_source')
            if column is not None and len(column) and pd.notna(column.iloc[0]):
                return str(column.iloc[0])
    return 'none'


def _plugin_notes(kind: str, references) -> List[str]:
    """What became of each requested plugin: not needed, or why it gave no
    reference of this kind."""
    notes = []
    for ref in references:
        if not ref.requested(kind):
            continue
        if not ref.computed:
            notes.append(f'{ref.label} did not run: the recording\'s own {kind} passed its checks '
                         f'({kind.lower()} = {ref.use[kind]}).')
        elif ref.signal(kind) is None:
            reason = ref.reason or ('it returned no signal' if ref.status == 'ok' else ref.status)
            notes.append(f'{ref.label} gave no {kind} reference: {reason}.')
    return notes


def _beside_analyses(raw, kind: str, references, primary_ref, compare_with, **kwargs) -> tuple:
    """Every plugin reference asked for as ``always``, analyzed on its own
    whatever the main reference did, plus the one that stood in for it (its
    files under the plugin's name too)."""
    derivs, texts, summary = [], [], {}
    for ref in references:
        if ref.signal(kind) is None or not (ref.beside(kind) or ref is primary_ref):
            continue
        d, simple, text, _ok = _analyze_plugin_reference(
            raw, kind, ref, as_main=False,
            compare_with=None if ref is primary_ref else compare_with, **kwargs)
        derivs += d
        texts.append(text)
        summary[ref.source] = {k: simple[k] for k in ('n_events', 'events_rate_per_min', 'mean_waveform_ok')}
    return derivs, texts, summary


def ECG_meg_qc(
    ecg_params: dict,
    ecg_params_internal: dict,
    data_path: str,
    channels: List,
    chs_by_lobe_orig: dict,
    m_or_g_chosen: List,
    references: Sequence = (),
):
    """
    Main ECG function. Calculates average ECG artifact and finds affected channels.

    The reference is the recorded ECG channel. When it is missing or fails
    its checks, a plugin's reference (MEGnet) stands in if its settings say
    ``fallback`` or ``always``, and MNE's reconstruction from the
    magnetometers comes after it. With ``always`` the plugin's reference is
    also analyzed beside the recording's own for every recording.

    Parameters
    ----------
    ecg_params : dict
        Dictionary with ECG parameters originating from config file.
    ecg_params_internal : dict
        Dictionary with ECG parameters originating from config file preset, not to be changed by user.
    data_path : str
        Path to the data file.
    channels : dict
        Dictionary with listds of channels for each channel type (mag and grad).
    chs_by_lobe : dict
        Dictionary with lists of channels by lobe.
    m_or_g_chosen : List
        List of channel types chosen for the analysis.
    references : sequence of SyntheticReference
        Reference signals from plugins (meg_qc.calculation.references).

    Returns
    -------
    ecg_derivs : List
        List of all derivatives (plotly figures) as QC_derivative instances
    simple_metric_ECG : dict
        Dictionary with simple metrics for ECG artifacts to be exported into json file.
    ecg_str : str
        String with information about ECG channel used in the final report.
    avg_objects_ecg : List
        List of Avg_artif objects, each of which contains the ECG artifact from one MEG channel.
    """
    raw, shielding_str, meg_system, _modality = load_data(data_path)
    chs_by_lobe = copy.deepcopy(chs_by_lobe_orig)
    references = [r for r in references if r.requested('ECG')]
    for ref in references:
        if ref.beside('ECG'):
            ref.ensure()          # "always": every recording
    main_derivs, simple, ecg_str, avg_objects, primary_ref, main_events = _ecg_main(
        raw, ecg_params, ecg_params_internal, channels, chs_by_lobe, m_or_g_chosen, references)
    compare_with = main_events if primary_ref is None and len(main_events[0]) > 0 else None
    extra, texts, summary = _beside_analyses(
        raw, 'ECG', references, primary_ref, compare_with, params=ecg_params,
        params_internal=ecg_params_internal, channels=channels, chs_by_lobe=chs_by_lobe_orig,
        m_or_g_chosen=m_or_g_chosen)
    notes = _plugin_notes('ECG', references)
    for line in texts + notes:
        print(f'___MEGqc___: {line}')
    if texts or notes:
        ecg_str += '<br><br>' + '<br><br>'.join(texts + notes)
    simple = dict(simple)
    if summary:
        simple['plugin_references'] = summary
    # The GQI says where each recording's reference came from.
    simple['reference_source'] = main_reference_source(main_derivs, 'ECG')
    return main_derivs + extra, simple, ecg_str, avg_objects


def _ecg_main(raw, ecg_params, ecg_params_internal, channels, chs_by_lobe, m_or_g_chosen, references):
    """The main ECG analysis. Returns ``(derivatives, simple metric, text,
    average artifacts, plugin reference used in its place or None, events of
    the recorded/reconstructed reference)``."""
    sfreq = raw.info['sfreq']
    tmin = ecg_params_internal['ecg_epoch_tmin']
    tmax = ecg_params_internal['ecg_epoch_tmax']
    norm_lvl = ecg_params['norm_lvl']
    gaussian_sigma = ecg_params['gaussian_sigma']
    thresh_lvl_peakfinder = ecg_params['thresh_lvl_peakfinder']
    ecg_derivs = []
    no_events = (np.array([], dtype=int), 'recorded ECG')

    def _stand_in(ref, reason: str):
        """A plugin's reference replaces the missing or failed one. Returns
        the main analysis' result and whether the plugin's passed its checks."""
        derivs, simple, text, ok = _analyze_plugin_reference(
            raw, 'ECG', ref, params=ecg_params, params_internal=ecg_params_internal,
            channels=channels, chs_by_lobe=chs_by_lobe, m_or_g_chosen=m_or_g_chosen, as_main=True)
        lead = ecg_str + f'<br><br>{reason} {ref.label} stands in for it ({ref.use["ECG"]}).<br>'
        simple = dict(simple)
        simple['description'] = lead + simple['description']
        return (derivs, simple, lead + text, [], ref, no_events), ok

    # Priority: the recording's own ECG; when it is missing or too noisy, a
    # plugin's reference (MEGnet, computed only now); then MNE's
    # reconstruction from the magnetometers.
    use_method, ecg_str, ecg_ch_name, ecg_data, event_indexes = get_ECG_data_choose_method(
        raw, ecg_params, reconstruct=False)
    plugins_tried = False
    if use_method == 'needs_reconstruction':
        plugins_tried = True
        ref = stand_in_reference(references, 'ECG')
        if ref is not None:
            result, ok = _stand_in(ref, 'No usable recorded ECG.')
            if ok:
                return result
            ecg_str += f'<br>{ref.label}\'s heartbeats failed their checks too.<br>'
        use_method, text, ecg_ch_name, ecg_data, event_indexes = _reconstructed_ecg(raw, ecg_params)
        ecg_str += text
    own_events = (np.asarray(event_indexes, dtype=int) if use_method != 'no_ecg' else np.array([], dtype=int),
                  'recorded ECG' if use_method == 'correlation_recorded' else 'ECG reconstructed by MNE')

    if use_method == 'no_ecg':
        ref = None if plugins_tried else stand_in_reference(references, 'ECG')
        if ref is not None:
            return _stand_in(ref, 'No recorded or reconstructed ECG.')[0]
        print('___MEGqc___: ECG metric skipped - no ECG channel available.')
        return ecg_derivs, {'description': ecg_str}, ecg_str, [], None, own_events

    n_events = len(event_indexes)
    events_rate_per_min = _rate(n_events, len(ecg_data), sfreq)
    print('___MEGqc___: ', 'ECG events detected: ', n_events)
    print('___MEGqc___: ', 'Heart beats per minute: ', events_rate_per_min)
    n_events_str = ('<br><br>ECG events detected: ' + str(n_events)
                    + '<br>Heart beats per minute: ' + str(events_rate_per_min))

    if use_method == 'reconstructed-bad':
        # A plugin, if any, was tried before the reconstruction.
        simple_metric_ECG = {'description': ecg_str}
        ecg_str += n_events_str
        ecg_ch_df = _build_reference_df(
            channel_name=ecg_ch_name, signal=np.asarray(ecg_data),
            event_indexes=np.asarray(event_indexes), sfreq=sfreq, mean_wave=np.array([]),
            mean_wave_time=np.array([]), source_label=_source_from_method(use_method),
            extra={'channel_label': shown_name(raw, ecg_ch_name, 'ECG')})
        ecg_derivs += [QC_derivative(content=ecg_ch_df, name='ECGchannel', content_type='df')]
        return ecg_derivs, simple_metric_ECG, ecg_str, [], None, own_events

    mean_good, ecg_str_checked, mean_rwave, mean_rwave_time = check_mean_wave(
        ecg_data, 'ECG', event_indexes, tmin, tmax, sfreq, ecg_params_internal, thresh_lvl_peakfinder)
    ecg_str += ecg_str_checked + n_events_str

    if mean_good is False and not plugins_tried:
        ref = stand_in_reference(references, 'ECG')
        if ref is not None:
            return _stand_in(ref, 'The recorded ECG failed its checks.')[0]

    if mean_good is False:
        if n_events > 0:
            ecg_str += (
                '<br><br><b>Note:</b> ' + str(n_events) + ' ECG events were detected, but the averaged '
                'R-wave did not pass the expected shape check. This may indicate '
                'noisy ECG data, atypical heartbeat morphology, or an incorrect '
                'ECG channel. The raw ECG signal and detected peak locations are '
                'displayed for inspection.'
            )
        else:
            ecg_str += (
                '<br><br><b>Note:</b> No heartbeat events were detected on the ECG channel. '
                'This may indicate that the signal does not contain clear R-wave peaks, '
                'the detection threshold is too strict, or the ECG channel is unreliable. '
                'The raw ECG signal is displayed for inspection.'
            )
        simple_metric_ECG = {
            'description': ecg_str,
            'n_events': n_events,
            'events_rate_per_min': events_rate_per_min,
            'mean_waveform_ok': False,
        }
        ecg_ch_df = _build_reference_df(
            channel_name=ecg_ch_name, signal=np.asarray(ecg_data),
            event_indexes=np.asarray(event_indexes), sfreq=sfreq,
            mean_wave=np.asarray(mean_rwave), mean_wave_time=np.asarray(mean_rwave_time),
            source_label=_source_from_method(use_method),
            extra={'channel_label': shown_name(raw, ecg_ch_name, 'ECG')})
        ecg_derivs += [QC_derivative(content=ecg_ch_df, name='ECGchannel', content_type='df')]
        return ecg_derivs, simple_metric_ECG, ecg_str, [], None, own_events

    affected_channels = {}
    best_affected_channels = {}
    bad_avg_str = {}
    avg_objects_ecg = []
    best_mean_rwave_shifted = np.asarray(mean_rwave)

    # MEG epochs at the heartbeats of the channel that was checked: MNE
    # would otherwise take an ECG-typed channel or reconstruct one, whatever
    # channel was chosen (a lead typed EEG, fixed_channel_names).
    recorded_channel = ecg_ch_name if use_method == 'correlation_recorded' else None
    for m_or_g in m_or_g_chosen:
        ecg_epochs = mne.preprocessing.create_ecg_epochs(
            raw, ch_name=recorded_channel, picks=channels[m_or_g], tmin=tmin, tmax=tmax)
        artif_per_ch = calculate_artifacts_on_channels(
            ecg_epochs, channels[m_or_g], chs_by_lobe=chs_by_lobe[m_or_g],
            thresh_lvl_peakfinder=thresh_lvl_peakfinder, tmin=tmin, tmax=tmax,
            params_internal=ecg_params_internal, gaussian_sigma=gaussian_sigma)

        if use_method == 'mean_threshold':
            artif_per_ch, artif_time_vector = flip_channels(artif_per_ch, tmin, tmax, sfreq, ecg_params_internal)
            affected_channels[m_or_g], affected_derivs, bad_avg_str[m_or_g], avg_overall_obj = find_affected_over_mean(
                artif_per_ch, 'ECG', ecg_params_internal, thresh_lvl_peakfinder, m_or_g=m_or_g,
                norm_lvl=norm_lvl, flip_data=True, gaussian_sigma=gaussian_sigma,
                artif_time_vector=artif_time_vector)
            best_affected_channels[m_or_g] = copy.deepcopy(affected_channels[m_or_g])

        elif _is_correlation_method(use_method):
            # Align the mean ECG wave with the artifacts on the MEG channels:
            # of all the shifts tried, keep the one whose ten best channels
            # correlate most with it.
            mean_rwave_shifted_variations = align_mean_rwave(mean_rwave, artif_per_ch, tmin, tmax)
            best_mean_corr = 0
            for mean_shifted in mean_rwave_shifted_variations:
                affected_channels[m_or_g] = find_affected_by_correlation(mean_shifted, artif_per_ch)
                if affected_channels[m_or_g] is None:
                    print(f'___MEGqc___: ECG correlation alignment failed for {m_or_g} - skipping this variation.')
                    continue
                all_corr_values = sorted((abs(ch.corr_coef) for ch in affected_channels[m_or_g]), reverse=True)
                # nanmean: pearson gives nan for a flat channel
                mean_corr = np.nanmean(all_corr_values[0:10])
                if mean_corr > best_mean_corr:
                    best_mean_corr = mean_corr
                    best_mean_rwave_shifted = mean_shifted
                    best_affected_channels[m_or_g] = copy.deepcopy(affected_channels[m_or_g])

            if m_or_g in best_affected_channels and best_affected_channels[m_or_g] is not None:
                best_affected_channels[m_or_g] = find_affected_by_amplitude_ratio(best_affected_channels[m_or_g])
                best_affected_channels[m_or_g] = find_affected_by_similarity_score(best_affected_channels[m_or_g])
            else:
                print(f'___MEGqc___: ECG correlation analysis produced no results for {m_or_g} - using raw artifact data.')
                best_affected_channels[m_or_g] = artif_per_ch
            bad_avg_str[m_or_g] = ''
            avg_overall_obj = None
        else:
            raise ValueError(f'use_method should be mean_threshold or correlation_<source> (recorded, reconstructed or a plugin name), not {use_method!r}')

        avg_objects_ecg.append(avg_overall_obj)

    ecg_ch_df = _build_reference_df(
        channel_name=ecg_ch_name, signal=np.asarray(ecg_data),
        event_indexes=np.asarray(event_indexes), sfreq=sfreq, mean_wave=np.asarray(mean_rwave),
        mean_wave_time=np.asarray(mean_rwave_time), source_label=_source_from_method(use_method),
        mean_wave_shifted=np.asarray(best_mean_rwave_shifted),
        extra={'channel_label': shown_name(raw, ecg_ch_name, 'ECG')})
    ecg_derivs += [QC_derivative(content=ecg_ch_df, name='ECGchannel', content_type='df')]

    simple_metric_ECG = make_simple_metric_ECG_EOG(best_affected_channels, m_or_g_chosen, 'ECG', bad_avg_str, use_method)

    artif_time_vector = np.round(np.arange(tmin, tmax + 1 / sfreq, 1 / sfreq), 3)
    for m_or_g in m_or_g_chosen:
        for lobe, lobe_channels in chs_by_lobe[m_or_g].items():
            for lobe_ch in lobe_channels:
                lobe_ch.add_ecg_info(best_affected_channels[m_or_g], artif_time_vector)
    ecg_derivs += chs_dict_to_csv(chs_by_lobe, file_name_prefix='ECGs')
    return ecg_derivs, simple_metric_ECG, ecg_str, avg_objects_ecg, None, own_events


#%%
def EOG_meg_qc(
    eog_params: dict,
    eog_params_internal: dict,
    data_path: str,
    channels: dict,
    chs_by_lobe_orig: dict,
    m_or_g_chosen: List,
    references: Sequence = (),
):
    """
    Main EOG function. Calculates average EOG artifact and finds affected channels.

    The reference is the EOG channel carrying the blinks. When there is none,
    or its mean blink fails the shape check, a plugin's reference (MEGnet's
    blink component) stands in if its settings say ``fallback`` or
    ``always``; with ``always`` it is also analyzed beside the recording's
    own for every recording.

    Parameters
    ----------
    eog_params : dict
        Dictionary with EOG parameters originating from the config file.
    eog_params_internal : dict
        Dictionary with EOG parameters originating from the config file - preset for internal use, not to be changed by the user.
    data_path : str
        Path to the data file.
    channels : dict
        Dictionary with listds of channels for each channel type (mag and grad).
    chs_by_lobe : dict
        Dictionary with lists of channels separated by lobe.
    m_or_g_chosen : List
        List of channel types chosen for the analysis.
    references : sequence of SyntheticReference
        Reference signals from plugins (meg_qc.calculation.references).

    Returns
    -------
    eog_derivs : List
        List of all derivatives (plotly figures) as QC_derivative instances
    simple_metric_EOG : dict
        Dictionary with simple metrics for ECG artifacts to be exported into json file.
    eog_str : str
        String with information about EOG channel used in the final report.
    avg_objects_eog : List
        List of Avg_artif objects, each of which contains the EOG artifact from one MEG channel.
    """
    raw, shielding_str, meg_system, _modality = load_data(data_path)
    chs_by_lobe = copy.deepcopy(chs_by_lobe_orig)
    references = [r for r in references if r.requested('EOG')]
    for ref in references:
        if ref.beside('EOG'):
            ref.ensure()          # "always": every recording
    main_derivs, simple, eog_str, avg_objects, primary_ref, main_events = _eog_main(
        raw, eog_params, eog_params_internal, channels, chs_by_lobe, m_or_g_chosen, references)
    compare_with = main_events if primary_ref is None else None
    extra, texts, summary = _beside_analyses(
        raw, 'EOG', references, primary_ref, compare_with, params=eog_params,
        params_internal=eog_params_internal, channels=channels, chs_by_lobe=chs_by_lobe_orig,
        m_or_g_chosen=m_or_g_chosen)
    notes = _plugin_notes('EOG', references)
    for line in texts + notes:
        print(f'___MEGqc___: {line}')
    if texts or notes:
        eog_str += '<br><br>' + '<br><br>'.join(texts + notes)
    simple = dict(simple)
    if summary:
        simple['plugin_references'] = summary
    # The GQI says where each recording's reference came from.
    simple['reference_source'] = main_reference_source(main_derivs, 'EOG')
    return main_derivs + extra, simple, eog_str, avg_objects


def _eog_main(raw, eog_params, eog_params_internal, channels, chs_by_lobe, m_or_g_chosen, references):
    """The main EOG analysis; returns as :func:`_ecg_main`.

    One channel and one set of blinks serve everything: the mean blink, the
    blink rate and the MEG epochs. The channel is the one carrying the most
    blinks (:mod:`meg_qc.calculation.metrics.blinks`); when its mean blink
    fails the shape check the next channel carrying blinks is tried."""
    sfreq = raw.info['sfreq']
    tmin = eog_params_internal['eog_epoch_tmin']
    tmax = eog_params_internal['eog_epoch_tmax']
    norm_lvl = eog_params['norm_lvl']
    gaussian_sigma = eog_params['gaussian_sigma']
    thresh_lvl_peakfinder = eog_params['thresh_lvl_peakfinder']
    eog_str, ranked = get_EOG_data(raw, eog_params)
    eog_derivs = []
    # The blinks of every channel carrying them, which a plugin's blinks are
    # compared with.
    own_events = [(ch.events, f'recorded EOG ({ch.name})') for ch in ranked if ch.usable]

    def _stand_in(ref, reason: str, own):
        derivs, simple, text, _ok = _analyze_plugin_reference(
            raw, 'EOG', ref, params=eog_params, params_internal=eog_params_internal,
            channels=channels, chs_by_lobe=chs_by_lobe, m_or_g_chosen=m_or_g_chosen, as_main=True)
        lead = eog_str + f'<br>{reason} {ref.label} stands in for it ({ref.use["EOG"]}).<br>'
        simple = dict(simple)
        simple['description'] = lead + simple['description']
        return derivs, simple, lead + text, [], ref, own

    if not ranked:
        ref = stand_in_reference(references, 'EOG')
        if ref is not None:
            return _stand_in(ref, 'No recorded EOG.', [])
        return eog_derivs, {'description': eog_str}, eog_str, [], None, []

    # The mean blink of the channels carrying blinks, best first, until one
    # has the shape of a blink.
    def _mean_blink(ch):
        data = raw.get_data(picks=[ch.name])[0]
        return (ch, data) + tuple(check_mean_wave(
            data, 'EOG', ch.events, tmin, tmax, sfreq, eog_params_internal, thresh_lvl_peakfinder))

    chosen, checked = None, None
    for ch in [c for c in ranked if c.usable]:
        attempt = _mean_blink(ch)
        checked = checked or attempt
        if attempt[2]:
            chosen, checked = ch, attempt
            break
        print(f'___MEGqc___: The mean blink on {ch.name} does not have the shape of a blink.')
    # When none passes, the best channel is shown for inspection.
    ch, eog_data, mean_good, eog_str_checked, mean_blink, mean_rwave_time = checked or _mean_blink(ranked[0])

    n_events = len(ch.events)
    print(f'___MEGqc___: Blinks: {n_events} on {ch.shown}, {ch.rate_per_min} per minute.')
    eog_str += (eog_str_checked + '<br><br>EOG events detected: ' + str(n_events)
                + '<br>Blink rate per minute: ' + str(ch.rate_per_min))

    ref = None if mean_good else stand_in_reference(references, 'EOG')
    if ref is not None:
        reason = ('The recorded EOG failed its checks.' if ch.usable
                  else 'No recorded EOG channel carries blinks.')
        return _stand_in(ref, reason, own_events)

    use_method = 'correlation_recorded'
    eog_ch_df = _build_reference_df(
        channel_name=ch.name, signal=np.asarray(eog_data),
        event_indexes=np.asarray(ch.events), sfreq=sfreq, mean_wave=np.asarray(mean_blink),
        mean_wave_time=np.asarray(mean_rwave_time), source_label=_source_from_method(use_method),
        extra={'blink_polarity': 'up' if ch.polarity > 0 else 'down',
               'blink_amplitude_uV': round(ch.amplitude * 1e6, 1),
               'blink_times_noise': round(ch.times_noise, 1),
               'carries_blinks': bool(ch.usable),
               'channel_label': ch.shown,
               'channel_choice': ' '.join(blinks.summary_lines(ranked))})
    eog_derivs += [QC_derivative(content=eog_ch_df, name='EOGchannel', content_type='df')]

    if not mean_good:
        if not ch.usable:
            eog_str += ('<br><br><b>Note:</b> no EOG channel carries blinks (' + ch.problem + ' on '
                        + ch.name + '). The raw EOG signal and the peaks found on it are displayed '
                        'for inspection.')
        else:
            eog_str += (
                '<br><br><b>Note:</b> ' + str(n_events) + ' blinks were found on ' + ch.name + ', '
                'but the averaged blink did not pass the expected shape check. This may indicate '
                'noisy EOG data or atypical blink morphology. The raw EOG signal and detected peak '
                'locations are displayed for inspection.')
        simple_metric_EOG = {
            'description': eog_str,
            'n_events': n_events,
            'events_rate_per_min': ch.rate_per_min,
            'mean_waveform_ok': False,
        }
        return eog_derivs, simple_metric_EOG, eog_str, [], None, own_events

    affected_channels = {}
    bad_avg_str = {}
    avg_objects_eog = []
    best_affected_channels = {}

    for m_or_g in m_or_g_chosen:
        eog_epochs = _epochs_at(raw, chosen.events, channels[m_or_g], tmin, tmax)
        artif_per_ch = calculate_artifacts_on_channels(
            eog_epochs, channels[m_or_g], chs_by_lobe=chs_by_lobe[m_or_g],
            thresh_lvl_peakfinder=thresh_lvl_peakfinder, tmin=tmin, tmax=tmax,
            params_internal=eog_params_internal, gaussian_sigma=gaussian_sigma)

        if use_method == 'mean_threshold':
            artif_per_ch, artif_time_vector = flip_channels(artif_per_ch, tmin, tmax, sfreq, eog_params_internal)
            affected_channels[m_or_g], affected_derivs, bad_avg_str[m_or_g], avg_overall_obj = find_affected_over_mean(
                artif_per_ch, 'EOG', eog_params_internal, thresh_lvl_peakfinder, m_or_g=m_or_g,
                norm_lvl=norm_lvl, flip_data=True, gaussian_sigma=gaussian_sigma,
                artif_time_vector=artif_time_vector)
            best_affected_channels[m_or_g] = copy.deepcopy(affected_channels[m_or_g])
        else:
            affected_channels[m_or_g] = find_affected_by_correlation(mean_blink, artif_per_ch)
            bad_avg_str[m_or_g] = ''
            avg_overall_obj = None
            if affected_channels[m_or_g] is None:
                print(f'___MEGqc___: EOG correlation analysis failed for {m_or_g} - skipping amplitude/similarity.')
                best_affected_channels[m_or_g] = artif_per_ch
            else:
                best_affected_channels[m_or_g] = copy.deepcopy(affected_channels[m_or_g])
                best_affected_channels[m_or_g] = find_affected_by_amplitude_ratio(best_affected_channels[m_or_g])
                best_affected_channels[m_or_g] = find_affected_by_similarity_score(best_affected_channels[m_or_g])
        avg_objects_eog.append(avg_overall_obj)

    simple_metric_EOG = make_simple_metric_ECG_EOG(best_affected_channels, m_or_g_chosen, 'EOG', bad_avg_str, use_method)

    artif_time_vector = np.round(np.arange(tmin, tmax + 1 / sfreq, 1 / sfreq), 3)
    for m_or_g in m_or_g_chosen:
        for lobe, lobe_channels in chs_by_lobe[m_or_g].items():
            for lobe_ch in lobe_channels:
                lobe_ch.add_eog_info(best_affected_channels[m_or_g], artif_time_vector)
    eog_derivs += chs_dict_to_csv(chs_by_lobe, file_name_prefix='EOGs')
    return eog_derivs, simple_metric_EOG, eog_str, avg_objects_eog, None, own_events
