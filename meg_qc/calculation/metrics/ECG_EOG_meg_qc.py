import mne
import numpy as np
from scipy.signal import find_peaks
#import matplotlib #this is in case we will need to suppress mne matplotlib plots
import copy
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr
from typing import List, Optional, Union
from meg_qc.plotting.universal_html_report import simple_metric_basic
from meg_qc.plotting.universal_plots import get_tit_and_unit
from meg_qc.calculation.channel_types import retype
from meg_qc.calculation.metrics import blinks, physio_leads
from meg_qc.calculation.metrics.physio_leads import find_heartbeats


def _widths_at_half(ch_data: np.ndarray, peaks: np.ndarray, baseline: float, reach: int) -> np.ndarray:
    """Each peak's width in samples at half its height above ``baseline``:
    the run of samples above that level around it, looked for within
    ``reach`` samples on each side (cut by the ends of the data)."""
    widths = []
    for peak in peaks:
        lo = max(0, peak - reach)
        above = ch_data[lo:peak + reach + 1] > baseline + (ch_data[peak] - baseline) / 2
        at = peak - lo
        left, right = np.flatnonzero(~above[:at]), np.flatnonzero(~above[at:])
        start = left[-1] + 1 if left.size else 0
        stop = at + right[0] if right.size else above.size
        widths.append(stop - start)
    return np.asarray(widths)


def without_edge_waves(ch_data: np.ndarray, peaks: np.ndarray, distance: int) -> np.ndarray:
    """The peaks ``find_peaks`` found (``distance``: its least distance in
    samples), without those within ``distance`` of either end of the data
    that are another wave than a heartbeat's R: less than half as high above
    the signal's median as the peaks are (their median) and, at half their
    height, more than twice as wide; said.

    ``find_peaks`` keeps a peak only when no taller one lies within
    ``distance``. Near an end part of that span lies outside the data, so a
    wave of a heartbeat whose R peak lies outside it passes for a heartbeat:
    the T wave right after the first sample when the recording starts just
    after an R peak (ds_camcan CC320904: a peak of 276 uV at 0.044 s, 51 ms
    wide at half height; its heartbeats about 1,100 uV, 18 ms). A heartbeat
    near an end is kept: as high as the others, or as narrow (an R wave a
    filter's edge made smaller)."""
    peaks = np.asarray(peaks, dtype=int)
    near_end = (peaks < distance) | (peaks >= len(ch_data) - distance)
    if not near_end.any():
        return peaks
    ch_data = np.asarray(ch_data, dtype=float)
    baseline = np.median(ch_data)
    above = ch_data[peaks] - baseline
    widths = _widths_at_half(ch_data, peaks, baseline, distance)
    wave = near_end & (above < 0.5 * np.median(above)) & (widths > 2 * np.median(widths))
    if wave.any():
        print(f'___MEGqc___: {int(wave.sum())} peak(s) within {distance} samples of an end of the data left out (at '
              f'samples {peaks[wave].tolist()}): less than half as high as the heartbeats and more than twice as '
              f'wide, a wave of a heartbeat whose R peak lies outside the data.')
    return peaks[~wave]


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
    peaks = without_edge_waves(ch_data, peaks, round(0.5 * fs))
    if not len(peaks):
        # No heartbeat (or blink) found in the channel: the conditions are about its peaks, so none is judged
        # (C3.3; before, the amplitude spread of no peaks was NaN and the channel was called noisy).
        print(f'___MEGqc___: No peak rises above the mean + {height_multiplier} standard deviations of the channel.')
        return {'similar_ampl': None, 'no_breaks': None, 'no_bursts': None}, peaks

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

    ecg_eval_str = ('Overall ' + bad_ecg_eog[ecg_ch] + ' ' + ecg_or_eog + ' channel: ' + ecg_ch + ':'
                    + conditions_words(ecg_eval, ecg_or_eog, len(peaks), height_multiplier))
    print('___MEGqc___: ', ecg_eval_str)

    return bad_ecg_eog, ch_data, peaks, ecg_eval_str


def conditions_words(ecg_eval: dict, ecg_or_eog: str, n_peaks: int, height_multiplier: float) -> str:
    """The conditions of :func:`check_3_conditions` in the report's words;
    for a channel without a peak (``n_peaks`` 0), that no heartbeat (or
    blink) was found in it and its conditions are not judged."""
    if not n_peaks:
        what = 'heartbeat' if ecg_or_eog.upper() == 'ECG' else 'blink'
        return (f' \n - No {what} found: no peak rises above the mean + {height_multiplier} standard deviations '
                f'of the channel, so the amplitudes of its peaks, breaks and bursts are not judged.\n')
    return (' \n - Peaks have similar amplitude: ' + str(ecg_eval["similar_ampl"]) + ' \n - No breaks (too long '
            'distances between peaks): ' + str(ecg_eval["no_breaks"]) + ' \n - No bursts (too short distances '
            'between peaks): ' + str(ecg_eval["no_bursts"]) + '\n')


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

    peak_magnitudes_pos=ch_data[peak_locs_pos]
    peak_magnitudes_neg=ch_data[peak_locs_neg]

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
        else:  # more peaks than allowed
            self.wave_shape=False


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
        else:  # more peaks than allowed
            self.wave_shape_smoothed=False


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
        else: #if peaks were found on original data:
            self.main_peak_magnitude = -1000
            for peak_loc in self.peak_loc:
                if before_t0<t[peak_loc]<after_t0: #if peak is inside the before_t0 and after_t0 was found:
                    if self.artif_data[peak_loc] > self.main_peak_magnitude: #if this peak is higher than the previous one:
                        self.main_peak_magnitude=self.artif_data[peak_loc]
                        self.main_peak_loc=peak_loc 
    
            if self.main_peak_magnitude == -1000: #if no peak was found inside the before_t0 and after_t0:
                self.main_peak_magnitude=None
                self.main_peak_loc=None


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
        else:
            self.main_peak_magnitude_smoothed = -1000
            for peak_loc in self.peak_loc_smoothed:
                if before_t0<t[peak_loc]<after_max:
                    if self.artif_data_smoothed[peak_loc] > self.main_peak_magnitude_smoothed:
                        self.main_peak_magnitude_smoothed=self.artif_data_smoothed[peak_loc]
                        self.main_peak_loc_smoothed=peak_loc 
    
            if self.main_peak_magnitude_smoothed == -1000:
                self.main_peak_magnitude_smoothed=None
                self.main_peak_loc_smoothed=None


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
            ch.corr_coef, ch.p_value = _correlation(smoothed, mean_rwave_trimmed)
        return artif_per_ch

    for ch in artif_per_ch:
        ch.corr_coef, ch.p_value = _correlation(ch.artif_data_smoothed, mean_rwave)
    
    return artif_per_ch


def is_flat(values) -> bool:
    """Whether an average over the events does not vary (every value equal,
    or not a number): a flat channel's, which has no correlation with a wave
    (Pearson's r divides by its spread) and no peak."""
    return not np.ptp(np.asarray(values, dtype=float)) > 0


def _correlation(average, wave) -> tuple:
    """Pearson's r of a channel's average with the mean wave, and its
    p-value; ``(None, None)`` for a flat average (:func:`is_flat`), whose r
    is not defined: the channel is not ranked (C3.2; scipy gave NaN, which
    reached the SimpleMetrics JSON)."""
    if is_flat(average):
        return None, None
    return pearsonr(average, wave)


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
        # A flat channel has no correlation (:func:`_correlation`), so no similarity either.
        ch.similarity_score = None if ch.corr_coef is None else abs(ch.corr_coef) * abs(ch.amplitude_ratio)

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


#: A channel type as a sentence names one of its channels.
_TYPE_WORDS = {'mag': 'magnetometer', 'grad': 'gradiometer', 'eeg': 'EEG channel'}


def unranked_type_note(m_or_g: str, kind: str, artif_per_ch: List) -> str:
    """The sentence for a channel type none of whose channels can be ranked
    against the mean ECG or EOG wave: every channel's average over the
    events is flat (it does not vary, so it has no correlation with the wave
    and no peak to align the wave with). ``''`` when a channel varies. Said
    in the log too; the type's ranking holds it instead of channels."""
    if not all(is_flat(ch.artif_data) for ch in artif_per_ch):
        return ''
    events = 'heartbeats' if kind == 'ECG' else 'blinks'
    note = (f'No {_TYPE_WORDS.get(m_or_g, m_or_g)} is ranked against the mean {kind} wave: every one is flat '
            f'at the {events} (its average over them does not vary).')
    print('___MEGqc___: ' + note)
    return note


def flat_channels_note(kind: str, artif_per_ch: List) -> str:
    """The sentence for the channels of a type that is ranked whose own
    average over the events is flat (:func:`is_flat`): they are not ranked,
    having no correlation with the wave, and their place in the ranking
    says so (:func:`make_dict_global_ECG_EOG`); the other channels are
    ranked as they are. ``''`` without such a channel. Said in the log too."""
    flat = [ch.name for ch in artif_per_ch if is_flat(ch.artif_data)]
    if not flat:
        return ''
    events = 'heartbeats' if kind == 'ECG' else 'blinks'
    who = f'{flat[0]} is' if len(flat) == 1 else f'{", ".join(flat[:-1])} and {flat[-1]} are'
    note = (f'{who} not ranked against the mean {kind} wave: flat at the {events} (the average over them '
            f'does not vary, so it has no correlation with the wave).')
    print('___MEGqc___: ' + note)
    return note


def with_type_notes(text: str, notes: dict) -> str:
    """The metric's text with the sentence of each channel type not ranked
    (:func:`unranked_type_note`)."""
    return text + ''.join(f'<br><br>{note}' for note in notes.values() if note)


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
        metric_global_content = _correlation_ranking(channels_ranked)
    else:
        raise ValueError(f'Unknown method_used: {use_method!r}')

    return metric_global_content


#: Why a channel is not ranked (:func:`flat_channels_note`), as its ranking block says it.
NOT_RANKED_FLAT = 'flat: its average over the events does not vary, so it has no correlation with the wave'


def _correlation_ranking(channels: List) -> dict:
    """A type's ranking block: ``details``, every channel with a correlation
    as ``name: [r, p]`` from the largest |r| to the smallest; and, when the
    type has flat channels (no correlation: :func:`_correlation`),
    ``not_ranked``, each with why (C3.2: their NaN reached the JSON file)."""
    ranked = sorted((ch for ch in channels if ch.corr_coef is not None), key=lambda ch: abs(ch.corr_coef),
                    reverse=True)
    block = {'details': {ch.name: [ch.corr_coef, ch.p_value] for ch in ranked}}
    flat = [ch.name for ch in channels if ch.corr_coef is None]
    if flat:
        block['not_ranked'] = {name: NOT_RANKED_FLAT for name in flat}
    return block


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
    """MNE's ECG reconstructed from the magnetometers (else the
    gradiometers: :func:`reconstruction_source`), checked. Returns
    ``(use_method, text, channel name, data, events, problems)`` as
    :func:`get_ECG_data_choose_method`; ``no_ecg``, said, for a recording
    without MEG channels (MNE reconstructs from them only: an EEG recording
    whose ECG channel is too noisy)."""
    if not len(mne.pick_types(raw.info, meg=True, ref_meg=False, exclude=[])):
        text = 'The ECG cannot be reconstructed: MNE makes it from MEG channels, which this recording has none of. \n'
        print('___MEGqc___: ', text)
        return 'no_ecg', text.replace('\n', '<br>'), '', np.array([]), np.array([]), []
    name, bad, data, events, eval_str, problems = reconstruct_ecg_and_check(
        raw, ecg_params['n_breaks_bursts_allowed_per_10min'], ecg_params['allowed_range_of_peaks_stds'],
        ecg_params['height_multiplier'])
    use_method = 'reconstructed-bad' if bad[name] == 'bad' else 'correlation_reconstructed'
    head = f'The ECG is reconstructed from the {_TYPE_WORDS[reconstruction_source(raw)[0]]}s.'
    print('___MEGqc___: ', head)
    return use_method, (head + ' \n' + eval_str).replace('\n', '<br>'), name, data, events, problems


def _ecg_channel_names(raw: mne.io.Raw, ecg_params: dict):
    """The ECG channels: those of ``fixed_channel_names`` the data hold
    (the others said), else the channels typed ECG, else EEG-typed leads
    carrying heartbeats (:func:`_ecg_from_eeg_typed`). ``(names, a note for
    the report)``."""
    fixed_ecg_names = ecg_params.get('fixed_channel_names', [])
    if fixed_ecg_names:
        ecg_ch_name = [name for name in fixed_ecg_names if name in raw.ch_names]
        missing = [name for name in fixed_ecg_names if name not in raw.ch_names]
        if missing:
            print('___MEGqc___: ECG fixed channels not found in data:', missing)
        return ecg_ch_name, ''
    picks_ECG = mne.pick_types(raw.info, ecg=True)
    ecg_ch_name = [raw.info['chs'][name]['ch_name'] for name in picks_ECG]
    if not ecg_ch_name:
        return _ecg_from_eeg_typed(raw, ecg_params)
    return ecg_ch_name, ''


def _noisy_ecg_checked(raw: mne.io.Raw, ecg_ch_name: str, ecg_params: dict):
    """:func:`detect_noisy_ecg` of the ECG channel ``ecg_ch_name`` with the
    ``[ECG]`` settings."""
    return detect_noisy_ecg(raw, ecg_ch_name, ecg_or_eog='ECG',
                            n_breaks_bursts_allowed_per_10min=ecg_params['n_breaks_bursts_allowed_per_10min'],
                            allowed_range_of_peaks_stds=ecg_params['allowed_range_of_peaks_stds'],
                            height_multiplier=ecg_params['height_multiplier'])


#: What the ECG text says of a recorded ECG channel without a heartbeat (no peak above the mean +
#: height_multiplier std, C3.3).
NO_HEARTBEAT = 'No heartbeat was found in the ECG channel'

#: The key of an ECG or EOG SimpleMetrics block (C4.4) that lists what went wrong in finding its reference, each
#: problem one of the codes below in the order it was met ([] when none was). GQI 1 reads it
#: (``summary_report_GQI``); up to C4 it read the words of the block's description, which any rewording changed.
REFERENCE_PROBLEMS = 'reference_problems'
#: The recorded ECG lead failed the three conditions (peaks of unequal height, breaks, bursts) and is not used:
#: dropped ([ECG] drop_bad_ch), or, found by its name in an EEG recording, left unused.
LEAD_TOO_NOISY = 'lead_too_noisy'
#: The recorded ECG lead failed the three conditions and is used all the same ([ECG] drop_bad_ch = False).
LEAD_NOISY_USED = 'lead_noisy_used'
#: No peak of the recorded ECG lead rises above its mean + [ECG] height_multiplier standard deviations: it holds no
#: heartbeat (dropped, used, or, found by its name, left unused).
LEAD_WITHOUT_HEARTBEAT = 'lead_without_heartbeat'
#: The ECG MNE reconstructs from the magnetometers (else the gradiometers) failed the three conditions.
RECONSTRUCTION_FAILED = 'reconstruction_failed_checks'
#: The ECG was reconstructed from channels whose average does not vary: it holds no heartbeat (C4.3).
RECONSTRUCTION_FLAT = 'reconstruction_from_flat_channels'
#: A plugin's reference (MEGnet's) stood in and failed its own checks.
PLUGIN_FAILED = 'plugin_failed_checks'
#: The average of the reference at its events (heartbeats, blinks) does not have the expected shape.
MEAN_WAVE_SHAPE = 'mean_wave_unexpected_shape'
#: The recording has no EOG channel.
NO_EOG_CHANNEL = 'no_eog_channel'
#: No EOG channel carries blinks: the peaks found on each are not blinks (none of a blink's shape, too few or too
#: many, at a heart's steady rhythm, or too small; :mod:`blinks`), so none is the reference and no channel is
#: ranked, whatever the shape of their mean (C5.2).
EOG_WITHOUT_BLINKS = 'eog_without_blinks'


def mean_wave_problems(mean_good, n_events: int) -> List[str]:
    """The problem of a reference's mean wave checked by :func:`check_mean_wave` (its verdict ``mean_good``) at
    ``n_events`` events: its shape, when it had events to average."""
    return [MEAN_WAVE_SHAPE] if n_events and mean_good is not True else []


def _lead_problems(event_indexes, problem: str) -> List[str]:
    """The problem of a recorded ECG lead that failed its check: no heartbeat when no peak was found, else
    ``problem`` (too noisy, or noisy and used)."""
    return [LEAD_WITHOUT_HEARTBEAT if not len(event_indexes) else problem]


def _recorded_ecg(raw: mne.io.Raw, ecg_params: dict, ecg_ch_names: List[str]) -> tuple:
    """The first of the recorded ECG channels, checked: used when good; when
    noisy, dropped (the ECG then reconstructed) unless ``drop_bad_ch`` is
    False. ``(use_method, text, channel, data, events, the check's words,
    problems)``: the problems a :data:`REFERENCE_PROBLEMS` record lists."""
    ecg_str = ''
    if len(ecg_ch_names) > 1:  # more than 1 ecg channel present
        ecg_str = 'More than 1 ECG channel found. The first one is used to identify heartbeats. '

    ecg_ch_name = ecg_ch_names[0]
    problems = []

    bad_ecg_eog, ecg_data, event_indexes, ecg_eval_str = _noisy_ecg_checked(raw, ecg_ch_name, ecg_params)

    if bad_ecg_eog[ecg_ch_name] == 'bad':  # ecg channel present but noisy, or without a heartbeat:
        # A channel without a peak above the mean + height_multiplier std carries no heartbeat: said so (C3.3),
        # and it is dropped (the ECG then reconstructed) or kept as a noisy one is.
        if ecg_params.get('drop_bad_ch', True):
            ecg_str = ((NO_HEARTBEAT + ': it was' if not len(event_indexes) else 'ECG channel data is too noisy and was')
                       + ' dropped from the analysis. Consider checking the quality of the ECG channel on your '
                       'recording device. \n')
            print('___MEGqc___: ', ecg_str)
            raw.drop_channels(ecg_ch_name)
            use_method = 'correlation_reconstructed'
            problems = _lead_problems(event_indexes, LEAD_TOO_NOISY)
        else:
            ecg_str = ((NO_HEARTBEAT + ',' if not len(event_indexes) else 'ECG channel data is noisy,')
                       + ' but drop_bad_ch=False so recorded ECG is still used for heartbeat detection. \n')
            print('___MEGqc___: ', ecg_str)
            use_method = 'correlation_recorded'
            problems = _lead_problems(event_indexes, LEAD_NOISY_USED)
        # TODO: here in case the recorded ECG was bad - we try to reconstruct. Think of this logic.
        # It might be better to not even try, because reconstructed is rarely better than recorded.
        # However we might have a broken ecg ch - then there is a chance that reconstruction works somewhat better.
    elif bad_ecg_eog[ecg_ch_name] == 'good':  # ecg channel present and good - use it
        ecg_str = shown_name(raw, ecg_ch_name, 'ECG') + ' is used to identify heartbeats. \n'
        use_method = 'correlation_recorded'
    return use_method, ecg_str, ecg_ch_name, ecg_data, event_indexes, ecg_eval_str, problems


#: The names an EEG-only recording's ECG channel is looked for by.
_COMMON_ECG_NAMES = ['ECG', 'EKG', 'ecg', 'ekg', 'ECG1', 'ECG2', 'EKG1', 'EKG2', 'ECGL', 'ECGR']


def _retyped_as_ecg(raw: mne.io.Raw, ecg_ch_name: str) -> Optional[str]:
    """The channel ``ecg_ch_name`` retyped ECG so MNE recognizes it, its unit
    the unit of its values (:func:`meg_qc.calculation.channel_types.retype`);
    when a projector holding it stops that (an 'Average EEG reference'), those
    projectors removed first. None, or the report's words when it cannot be
    retyped."""
    # If the channel is part of an SSP projector (e.g. 'Average
    # EEG reference'), we need to remove those projectors first,
    # otherwise set_channel_types will raise RuntimeError.
    try:
        retype(raw, {ecg_ch_name: 'ecg'})
    except RuntimeError:
        # Remove the projectors not applied yet that contain this channel
        # (MNE refuses an assignment of info['projs']: del_proj), and retry; an
        # applied one cannot be removed, and the retyping fails, said.
        holding = [index for index, proj in enumerate(raw.info['projs'])
                   if ecg_ch_name in proj['data'].get('col_names', []) and not proj['active']]
        for index in holding:
            print(f'___MEGqc___: Removing projector "{raw.info["projs"][index]["desc"]}" '
                  f'that contains ECG channel {ecg_ch_name}.')
        for index in reversed(holding):
            raw.del_proj(index)
        try:
            retype(raw, {ecg_ch_name: 'ecg'})
        except Exception as exc2:
            print(f'___MEGqc___: Still cannot retype {ecg_ch_name}: {exc2}')
            return (f'ECG channel {ecg_ch_name} found but cannot be '
                    f'retyped due to projector conflict: {exc2}. '
                    'ECG metric skipped.\n')
    return None


def _ecg_by_common_name(raw: mne.io.Raw, ecg_params: dict) -> tuple:
    """An EEG-only recording (no ECG channel, no MEG channel to reconstruct
    one from): an ECG channel found by a common name (:data:`_COMMON_ECG_NAMES`),
    retyped and checked; else the metric skipped. ``(use_method, text,
    channel, data, events, the check's words, problems)``."""
    # EEG-only data: try common ECG channel names before giving up
    found_ecg_by_name = [ch for ch in _COMMON_ECG_NAMES if ch in raw.ch_names]
    if not found_ecg_by_name:
        # No ECG channel at all in EEG-only data — skip gracefully
        ecg_str = ('No ECG channel found and no MEG channels available for '
                   'ECG reconstruction. ECG metric is skipped for '
                   'EEG-only data without a dedicated ECG channel. \n')
        print('___MEGqc___: ', ecg_str)
        return 'no_ecg', ecg_str, [], None, None, None, []
    ecg_ch_name = found_ecg_by_name[0]
    # Re-type it so MNE recognizes it as ECG.
    failure = _retyped_as_ecg(raw, ecg_ch_name)
    print(f'___MEGqc___: Found ECG channel by name: {ecg_ch_name}')
    if mne.channel_type(raw.info, raw.ch_names.index(ecg_ch_name)) != 'ecg':  # not retyped
        return 'no_ecg', failure, ecg_ch_name, None, None, None, []
    bad_ecg_eog, ecg_data, event_indexes, ecg_eval_str = _noisy_ecg_checked(raw, ecg_ch_name, ecg_params)
    if bad_ecg_eog[ecg_ch_name] == 'good':
        ecg_str = ecg_ch_name + ' is used to identify heartbeats (detected by common name). \n'
        return 'correlation_recorded', ecg_str, ecg_ch_name, ecg_data, event_indexes, ecg_eval_str, []
    problem = 'no heartbeat was found in it' if not len(event_indexes) else 'is too noisy'
    ecg_str = (f'ECG channel {ecg_ch_name} was found by name but {problem}. '
               'ECG metric cannot be computed for EEG-only data without a good ECG channel. \n')
    return ('no_ecg', ecg_str, ecg_ch_name, ecg_data, event_indexes, ecg_eval_str,
            _lead_problems(event_indexes, LEAD_TOO_NOISY))


def _without_ecg_channel(raw: mne.io.Raw, ecg_params: dict) -> tuple:
    """No ECG channel: reconstructed from the magnetometers when the
    recording has MEG channels, else found by name (EEG-only)."""
    # Check if magnetometer channels exist for ECG reconstruction
    has_meg = len(mne.pick_types(raw.info, meg=True, eeg=False, exclude=[])) > 0
    if has_meg:
        return 'correlation_reconstructed', 'No ECG channel found. \n', [], None, None, None, []
    return _ecg_by_common_name(raw, ecg_params)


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
    problems:
        What went wrong in finding the reference, as a :data:`REFERENCE_PROBLEMS`
        record lists it (the recorded lead's check, the reconstruction's).

    """
    ecg_ch_names, lead_note = _ecg_channel_names(raw, ecg_params)
    print ('___MEGqc___: ECG channel names:', ecg_ch_names)

    found = _recorded_ecg(raw, ecg_params, ecg_ch_names) if len(ecg_ch_names) >= 1 else _without_ecg_channel(raw, ecg_params)
    use_method, ecg_str, ecg_ch_name, ecg_data, event_indexes, ecg_eval_str, problems = found

    ecg_str = lead_note + ecg_str
    if use_method == 'no_ecg':
        ecg_str_total = ecg_str.replace('\n', '<br>')
        return use_method, ecg_str_total, '', np.array([]), np.array([]), problems

    if use_method == 'correlation_reconstructed':
        if not reconstruct:
            print('___MEGqc___: ', ecg_str)
            return 'needs_reconstruction', ecg_str.replace('\n', '<br>'), '', np.array([]), np.array([]), problems
        use_method, text, ecg_ch_name, ecg_data, event_indexes, more = _reconstructed_ecg(raw, ecg_params)
        ecg_str += text
        ecg_eval_str = ''
        problems = problems + more

    print('___MEGqc___: ', ecg_str)

    ecg_str_total = ecg_str + ecg_eval_str
    #Replace all \n with <br> for the html report:
    ecg_str_total = ecg_str_total.replace('\n', '<br>')

    return use_method, ecg_str_total, ecg_ch_name, ecg_data, event_indexes, problems


def _eog_channel_names(raw: mne.io.Raw, fixed_eog_names: List[str]) -> List[str]:
    """The EOG channels: those of ``fixed_channel_names`` the data hold
    (the others said), else the channels typed EOG."""
    if fixed_eog_names:
        names = [name for name in fixed_eog_names if name in raw.ch_names]
        missing = [name for name in fixed_eog_names if name not in raw.ch_names]
        if missing:
            print('___MEGqc___: EOG fixed channels not found in data:', missing)
        return names
    return [raw.ch_names[i] for i in mne.pick_types(raw.info, meg=False, eeg=False, stim=False, eog=True)]


def _labelled_eog(raw: mne.io.Raw, ranked: list) -> list:
    """The EOG channels ranked, an EOG recorded on a channel typed EEG
    named so (``EEG062 (EOG)``)."""
    for ch in ranked:
        if ch.name in raw.ch_names and raw.get_channel_types(picks=[ch.name])[0] == 'eeg':
            ch.display_name = physio_leads.label(ch.name, 'EOG')
    return ranked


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
    names = _eog_channel_names(raw, fixed_eog_names)
    print('___MEGqc___: EOG channel names:', names)
    note = ''
    if not names and not fixed_eog_names:
        names, note = _eog_from_eeg_typed(raw, eog_params)
    if not names:
        eog_str = note + 'No EOG channels found in this data set - EOG artifacts can not be detected.'
        print('___MEGqc___: No EOG channels found in this data set - EOG artifacts can not be detected.')
        return eog_str, []

    ranked = _labelled_eog(raw, blinks.rank_raw_channels(raw, names))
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


def reconstruction_source(raw) -> tuple:
    """The channels MNE reconstructs an ECG from (its ``_make_ecg``): the
    magnetometers when the recording has any, else the gradiometers,
    reference sensors and bad channels left out. ``(their MNE type, their
    indexes)``."""
    kind = 'mag' if 'mag' in raw else 'grad'
    return kind, mne.pick_types(raw.info, meg=kind, eeg=False, ref_meg=False)


def flat_average(raw, picks) -> bool:
    """Whether the average of the channels ``picks`` over the data MNE reads
    for its ECG (marked bad spans left out) does not vary (:func:`is_flat`):
    MNE's ECG reconstructed from them then holds no heartbeat (C4.3)."""
    return is_flat(raw.get_data(picks=picks, reject_by_annotation='omit').mean(axis=0))


def flat_source_words(kind: str) -> str:
    """The check's words for an ECG reconstructed from channels of MNE's type
    ``kind`` whose average does not vary (C4.3): it holds no heartbeat, only
    the rounding of MNE's filter, whose "peaks" the three conditions judged
    up to C4 (the verdict bad, the words those of peaks)."""
    return (f' \n - No heartbeat: the {_TYPE_WORDS[kind]}s it is reconstructed from are flat (their average does '
            'not vary), so it holds only the rounding of the filter; its peaks, breaks and bursts are not judged.\n')


def reconstruct_ecg_and_check(raw: mne.io.Raw, n_breaks_bursts_allowed_per_10min: int, allowed_range_of_peaks_stds: float, height_multiplier: float):

    """
    Reconstruct ECG channel based on magnetometers data and check if it is good.
    Reconstructed from flat channels (:func:`flat_average`), it holds no
    heartbeat: no peak is judged (C4.3).
    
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
    problems: list
        What went wrong, as a :data:`REFERENCE_PROBLEMS` record lists it.
        
    """

    ecg_ch = 'Reconstructed_ECG_ch'
    sfreq = raw.info['sfreq']

    _, _, _, ecg_data = find_heartbeats(raw, return_ecg=True)
    # here the RECONSTRUCTED ecg data will be outputted (based on magnetometers), 
    # and only if u set return_ecg=True and no real ecg channel present).
    ecg_data = ecg_data[0]
    kind, picks = reconstruction_source(raw)
    flat = flat_average(raw, picks)
    if flat:
        ecg_eval, peaks = {'similar_ampl': None, 'no_breaks': None, 'no_bursts': None}, np.array([], dtype=int)
        words = flat_source_words(kind)
    else:
        ecg_eval, peaks = check_3_conditions(ecg_data, sfreq, 'ECG', n_breaks_bursts_allowed_per_10min, allowed_range_of_peaks_stds, height_multiplier)
        words = conditions_words(ecg_eval, 'ECG', len(peaks), height_multiplier)
    print(f'___MEGqc___: {ecg_ch} satisfied conditions for a good channel: ', ecg_eval)

    bad_ecg_eog = {}
    #If all values in disct are true:
    if all(ecg_eval.values()):
        bad_ecg_eog[ecg_ch] = 'good'
    else:
        bad_ecg_eog[ecg_ch] = 'bad'

    ecg_eval_str = 'Overall ' + bad_ecg_eog[ecg_ch] + ' '  + ecg_ch + ' :' + words
    print('___MEGqc___: ', ecg_eval_str)
    problems = [] if bad_ecg_eog[ecg_ch] == 'good' else [RECONSTRUCTION_FLAT if flat else RECONSTRUCTION_FAILED]

    return ecg_ch, bad_ecg_eog, ecg_data, peaks, ecg_eval_str, problems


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
    Run peak detection on all channels and find the 10 channels with the highest peaks: the points
    of the channels the mean ECG wave may be aligned to (:func:`align_mean_rwave` tries each, and the
    correlation chooses). They are the peak of each of these 10 channels and, when the 10 lie within
    0.01 s of each other, their mean.

    One point used to be chosen here: the mean when close; else "the highest peak", taken as the
    largest of their sample numbers (the latest peak), which in a type with fewer than ten channels
    carrying the heartbeat is the peak of a channel without it, anywhere in the window (C2.2). The
    strongest channel's peak alone is no better: one channel unlike the others can hold it. Every
    point is now a candidate, those two included, so the chosen alignment correlates at least as well.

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
    t0_channels : List[int]
        The candidate points (indexes, not seconds), sorted; empty when no channel's average shows
        a peak (every channel flat, or each average rising or falling throughout).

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

    if not chosen_t0:
        # No channel shows a peak to align with.
        return []

    #find the 10 channels with the highest magnitudes:
    chosen_t0_magnitudes = np.array(chosen_t0_magnitudes)
    chosen_t0 = np.array(chosen_t0)
    chosen_t0_sorted = chosen_t0[np.argsort(chosen_t0_magnitudes)]
    chosen_t0_sorted = chosen_t0_sorted[-10:]
    t0_channels = {int(t0) for t0 in chosen_t0_sorted}

    #find the distance between 10 chosen peaks:
    t = np.linspace(tmin, tmax, len(artif_per_ch[0].artif_data_smoothed))
    time_max = t[np.max(chosen_t0_sorted)]
    time_min = t[np.min(chosen_t0_sorted)]

    #if the values of 10 highest peaks are close together, their mean too:
    if abs(time_max - time_min) < 0.01:
        #find the average location of the highest peak over the 10 channels:
        t0_channels.add(int(np.mean(chosen_t0_sorted)))
    # Not close: half of the channels may have the first phase of the R wave stronger and half the second, of almost
    # the same amplitude, and their mean would lie between the two; the peaks alone are the candidates.

    return sorted(t0_channels)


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


def alignment_score(affected: List) -> float:
    """How well a shift of the mean ECG wave fits a channel type: the median
    |r| of its channels with the wave (a flat channel's NaN left out; NaN
    without a correlation). The median, not the ten best channels' mean the
    choice used before (C2.2): ten channels can fit a shift the rest of the
    type does not (ds_camcan CC320904's gradiometers: ten at 0.935 and the
    median at 0.34 for a shift of -2 ms, against 0.931 and 0.62 at -23 ms)."""
    values = np.abs(np.asarray([ch.corr_coef for ch in affected], dtype=float))
    return float(np.nanmedian(values)) if np.isfinite(values).any() else float('nan')


def align_mean_rwave(mean_rwave: np.ndarray, artif_per_ch: List, tmin: float, tmax: float):

    """ Aligns the mean ECG wave with the ECG artifacts found on meg channels.
    1) The peaks of the 10 most prominent meg channels (and their mean when they lie together) are the
    points the wave may be aligned to (:func:`find_t0_channels`); each peak of the wave is put on each.
    The ECG artifact is shifted multiple times,
    2) each time the correlation of ECG channel with
    meg channel artifacts is calculated, then the alignment version which shows highest correlation
    (the median |r| of the type's channels, :func:`alignment_score`) is chosen as final.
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
        to align with the ECG artifacts found on meg channels; the wave as it is alone when no
        channel's average shows a peak to align it with.

    """

    t0_channels = find_t0_channels(artif_per_ch, tmin, tmax)
    if not t0_channels:
        return [np.asarray(mean_rwave)]

    t0_mean = find_t0_mean(mean_rwave)

    # Every peak of the mean wave put on every candidate point of the channels, each shift once.
    pairs = {}
    for t0_c in t0_channels:
        for t0_m in t0_mean:
            pairs.setdefault(int(t0_c) - int(t0_m), (t0_c, t0_m))
    mean_rwave_shifted_variations = [shift_mean_wave(mean_rwave, t0_c, t0_m) for t0_c, t0_m in pairs.values()]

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


