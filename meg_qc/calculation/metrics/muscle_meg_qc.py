
# # Annotate muscle artifacts
# 
# Explanation from MNE:
# Muscle contractions produce high frequency activity that can mask brain signal
# of interest. Muscle artifacts can be produced when clenching the jaw,
# swallowing, or twitching a cranial muscle. Muscle artifacts are most
# noticeable in the range of 110-140 Hz.
# 
# This code uses :func:`~mne.preprocessing.annotate_muscle_zscore` to annotate
# segments where muscle activity is likely present. This is done by band-pass
# filtering the data in the 110-140 Hz range. Then, the envelope is taken using
# the hilbert analytical signal to only consider the absolute amplitude and not
# the phase of the high frequency signal. The envelope is z-scored and summed
# across channels and divided by the square root of the number of channels.
# Because muscle artifacts last several hundred milliseconds, a low-pass filter
# is applied on the averaged z-scores at 4 Hz, to remove transient peaks.
# Segments above a set threshold are annotated as ``BAD_muscle``. In addition,
# the ``min_length_good`` parameter determines the cutoff for whether short
# spans of "good data" in between muscle artifacts are included in the
# surrounding "BAD" annotation.

import time
import gc
import mne
import pandas as pd
from scipy.signal import find_peaks
import numpy as np
# from mne.preprocessing import annotate_muscle_zscore
from meg_qc.miscellaneous.optimizations.artifact_detection_ancp import annotate_muscle_zscore
from typing import List
from meg_qc.calculation.objects import QC_derivative, not_measured
from meg_qc.calculation.initial_meg_qc import remove_fif_and_splits, save_meg_with_suffix
from meg_qc.calculation.loading import load_data

def find_powerline_noise_short(raw, psd_params, psd_params_internal, m_or_g_chosen, channels):

    """
    Find powerline noise in the data.

    Parameters
    ----------
    raw : mne.io.Raw
        The raw data.
    psd_params : dict
        The parameters for PSD calculation originally defined in the config file.
    psd_params_internal : dict
        The parameters for PSD calculation originally defined in the internal config file. 
    m_or_g_chosen : List
        The channel types chosen for the analysis: 'mag' or 'grad'.
    
    Returns
    -------
    noisy_freqs : dict
        The noisy frequencies found in the data separated by channel type.
    
    """

    method = psd_params_internal['method']
    prominence_lvl_pos_avg = psd_params_internal['prominence_lvl_pos_avg']
    psd_step_size = psd_params['psd_step_size']
    sfreq=raw.info['sfreq']
    nfft=int(sfreq/psd_step_size)
    nperseg=int(sfreq/psd_step_size)


    noisy_freqs = {}
    for m_or_g in m_or_g_chosen:

        # Clamp fmax to Nyquist to prevent ValueError with low-sampling-rate data
        fmax_safe = min(psd_params['freq_max'], sfreq / 2.0 - 1.0)
        psds, freqs = raw.compute_psd(method=method, fmin=psd_params['freq_min'], fmax=fmax_safe, picks=channels[m_or_g], n_jobs=1, n_fft=nfft, n_per_seg=nperseg).get_data(return_freqs=True)
        avg_psd=np.mean(psds,axis=0) # average psd over all channels
        prominence_pos=(max(avg_psd) - min(avg_psd)) / prominence_lvl_pos_avg

        noisy_freqs_indexes, _ = find_peaks(avg_psd, prominence=prominence_pos)
        noisy_freqs [m_or_g] = freqs[noisy_freqs_indexes]

    return noisy_freqs


def make_simple_metric_muscle(m_or_g_decided: str, z_scores_dict: dict, muscle_str_joined: str):

    """
    Make a simple metric dict for muscle events.
    
    Parameters
    ----------
    m_or_g_decided : str
        The channel type used for muscle detection: 'mag' or 'grad'.
    z_scores_dict : dict
        The z-score thresholds used for muscle detection.
    muscle_str_joined : str
        Notes about muscle detection to use as description.
        
    Returns
    -------
    simple_metric : dict
        A simple metric dict for muscle events.
        
    """

    #if the string contains <p> or </p> - remove it:
    muscle_str_joined = muscle_str_joined.replace("<p>", "").replace("</p>", "")


    simple_metric = {
    'description': muscle_str_joined+'Data below shows detected high frequency (muscle) events.',
    'muscle_calculated_using': m_or_g_decided,
    'unit_muscle_evet_times': 'seconds',
    'unit_muscle_event_zscore': 'z-score',
    'zscore_thresholds': z_scores_dict}

    return simple_metric


def _powerline_in_muscle_range(noisy_freqs_global: dict, muscle_freqs: List) -> list:
    """The power line frequencies (50, 60 Hz) the PSD found noisy, and
    their harmonics in the muscle range (``muscle_freqs``)."""
    # - collect all values in moisy_freqs_global into one list:
    noisy_freqs=[]
    for key in noisy_freqs_global.keys():
        noisy_freqs.extend(np.round(noisy_freqs_global[key], 1))

    # - detect power line freqs and their harmonics
    powerline=[50, 60]

    #Were the power line freqs found in this data?
    powerline_found = [x for x in powerline if x in noisy_freqs]

    # add harmonics of powerline freqs to the list of noisy freqs IF they are in range of muscle artifacts [110-140Hz]:
    for freq in powerline_found:
        for i in range(1, 3):
            if freq*i not in powerline_found and muscle_freqs[0]<freq*i<muscle_freqs[1]:
                powerline_found.append(freq*i)
    return powerline_found


def filter_noise_before_muscle_detection(raw: mne.io.Raw, noisy_freqs_global: dict, muscle_freqs: List = [110, 140]):

    """
    Filter out power line noise and other noisy freqs in range of muscle artifacts before muscle artifact detection.
    MNE advice to filter power line noise. We also filter here noisy frequencies in range of muscle artifacts.
    List of noisy frequencies for filtering come from PSD artifact detection function. If any noise peaks were found there for mags or grads 
    they will all be passed here and checked if they are in range of muscle artifacts.
    
    Parameters
    ----------
    raw : mne.io.Raw
        The raw data.
    noisy_freqs_global : dict
        The noisy frequencies found in PSD artifact detection function.
    muscle_freqs : List
        The frequencies of muscle artifacts, usually 110 and 140 Hz.
        
    Returns
    -------
    raw : mne.io.Raw
        The raw data with filtered noise or not filtered if no noise was found.
        
    """

    #Find out if the data contains powerline noise freqs or other noisy in range of muscle artifacts - notch filter them before muscle artifact detection:

    noisy_freqs_all = _powerline_in_muscle_range(noisy_freqs_global, muscle_freqs)

    #(issue almost never happens, but might):
    # find Nyquist frequency for this data to check if the noisy freqs are not higher than it (otherwise filter will fail):
    noisy_freqs_all = [x for x in noisy_freqs_all if x<raw.info['sfreq']/2 - 1]


    # - notch filter the data (it has to be preloaded before. done in the parent function):
    if noisy_freqs_all==[]:
        print('___MEGqc___: ', 'No powerline noise found in data or PSD artifacts detection was not performed. Notch filtering skipped.')
    else:
        print('___MEGqc___: ', 'Powerline noise was found in data. Notch filtering at: ', noisy_freqs_all, ' Hz')
        raw.notch_filter(noisy_freqs_all)

    return raw


def attach_dummy_data(raw: mne.io.Raw, attach_seconds: int = 5):

    """
    Attach a dummy start and end to the data to avoid filtering artifacts at the beginning/end of the recording.
    Dummy data is mirrored data: take beginning of real data, mirror it and attach to the start of the recording.
    Same for the end of the recording.
    It will be cut off after filtering.
    
    Parameters
    ----------
    raw : mne.io.Raw
        The raw data.
    attach_seconds : int
        The number of seconds to attach to the start and end of the recording.
        
    Returns
    -------
    raw : mne.io.Raw
        The raw data with dummy start attached: ``int(attach_seconds * sfreq)``
        samples at each end (the number :func:`calculate_muscle_NO_threshold`
        cuts off again), loaded, one signal without marks at the joins
        (:func:`_drop_join_marks`).

    """

    print('Duration original: ', raw.n_times / raw.info['sfreq'])
    n_attach = int(attach_seconds * raw.info['sfreq'])
    # Each end read alone into its own copy and turned around. (Its data used to be set on a copy of a recording
    # read lazily, where MNE never reads it: the ends attached were the recording's first and last seconds as
    # they are, not their mirror images.)
    raw_dummy_start = _mirrored(raw.copy().crop(tmin=0, tmax=raw.times[n_attach - 1]))
    raw_dummy_end = _mirrored(raw.copy().crop(tmin=raw.times[-n_attach], tmax=raw.times[-1]))

    # Concatenate the inverted data with the original data
    joins = np.array([n_attach, n_attach + raw.n_times])
    raw = mne.concatenate_raws([raw_dummy_start, raw, raw_dummy_end], preload=True)
    _drop_join_marks(raw, joins)

    return raw


def _mirrored(piece: mne.io.Raw) -> mne.io.Raw:
    """``piece`` loaded, its samples in the reverse order, and its marks with
    them (:func:`_mirror_marks`)."""
    piece.load_data()
    piece._data = np.ascontiguousarray(np.flip(piece._data, axis=1))
    _mirror_marks(piece)
    return piece


def _mirror_marks(piece: mne.io.Raw) -> None:
    """The marks of ``piece`` (the recording's within it: a crop keeps them)
    turned around with its samples: a mark from ``t`` to ``t + d`` seconds
    from its start is put from ``T - t - d`` to ``T - t`` (``T`` its length),
    so in an attached end a mark lies on the mirror image of the samples it
    marks in the recording (C3.10). Before, the marks stayed where they were:
    a bad mark took a stretch of the end out of the z-score (MNE's
    ``reject_by_annotation``) and left in the mirror of the stretch the
    recording has out of it."""
    marks = piece.annotations
    if not len(marks):
        return
    length = piece.n_times / piece.info['sfreq']
    from_start = np.asarray(marks.onset) - piece.first_time
    # MNE reads onsets from the measurement's start when the recording has a date, else from its first sample.
    start = piece.first_time if marks.orig_time is not None else 0.0
    onsets = start + length - from_start - np.asarray(marks.duration)
    piece.set_annotations(mne.Annotations(onsets, marks.duration, marks.description, orig_time=marks.orig_time,
                                          ch_names=marks.ch_names, extras=marks.extras))


def _drop_join_marks(raw: mne.io.Raw, joins: np.ndarray) -> None:
    """The ``BAD boundary`` and ``EDGE boundary`` marks MNE's concatenation
    puts at ``joins`` (samples from the start of the data) removed, the
    recording's own marks kept. At an edge mark MNE's filters stop and start
    again (``skip_by_annotation``): each attached piece was filtered apart
    from the recording, the notch (6.6 s long) on 3 s, more taps than
    samples, and the recording's ends with no mirror beside them. The pieces
    are mirror images of the recording's ends, there to be filtered with it."""
    sfreq = raw.info['sfreq']
    onsets = (np.asarray(raw.annotations.onset) - raw.first_time) * sfreq
    at_join = [i for i, (onset, kind) in enumerate(zip(onsets, raw.annotations.description))
               if kind in ('BAD boundary', 'EDGE boundary') and np.min(np.abs(onset - joins)) < 0.5]
    raw.annotations.delete(at_join)



def calculate_muscle_NO_threshold(
    raw_muscle_path,
    m_or_g_decided,
    muscle_params,
    threshold_muscle,
    muscle_freqs,
    cut_dummy,
    attach_sec,
    min_distance_between_different_muscle_events,
    muscle_str_joined,
    analysis,
    recording,
):

    """
    Calculate muscle artifacts without thresholding by user.

    We still have to use threshold_muscle here, even if we do not want to use it:
    annotate_muscle_zscore() requires threshold_muscle so define a minimal one here: 5 z-score.

    Parameters
    ----------
    raw : mne.io.Raw
        The raw data.
    m_or_g_decided : List
        The channel types chosen for the analysis: 'mag' or 'grad'.
    muscle_params : dict
        The parameters for muscle artifact detection originally defined in the config file.
    threshold_muscle : float
        The z-score threshold for muscle detection.
    muscle_freqs : List
        The frequencies of muscle artifacts, usually 110 and 140 Hz.
    cut_dummy : bool
        Whether to cut the dummy data after filtering. Dummy data is attached to the start and end of the recording to avoid filtering artifacts. Default is True.
    attach_sec : int
        The number of seconds to attach to the start and end of the recording.
    min_distance_between_different_muscle_events : int
        The minimum distance between different muscle events in seconds.
    muscle_str_joined : str
        Notes about muscle detection to use as description.
    analysis : meg_qc.outputs.Analysis
        The analysis, whose folder holds the temporary copies.
    recording : meg_qc.outputs.Recording
        The recording, as its temporary copies are named.
    
    Returns
    -------
    simple_metric : dict
        A simple metric dict for muscle events.
    scores_muscle : np.ndarray
        The muscle scores.
    df_deriv : List
        A list of QC_derivative objects for muscle events containing figures.
    
    """

    for m_or_g in m_or_g_decided: #generally no need for loop, we will use just 1 type here. Left in case we change the principle.

        z_scores_dict={}

        z_score_details={}

        annot_muscle, scores_muscle = annotate_muscle_zscore(
            raw_muscle_path,
            analysis,
            recording,
            ch_type=m_or_g,
            threshold=threshold_muscle,
            min_length_good=muscle_params['min_length_good'],
            filter_freq=muscle_freqs,
        )
        gc.collect()

        # Load raw muscle stage signal
        raw, shielding_str, meg_system, _modality = load_data(raw_muscle_path)
        # raw.load_data()

        #cut attached beginning and end from annot_muscle, scores_muscle:
        if cut_dummy is True:
            # annot_muscle = annot_muscle[annot_muscle['onset']>attach_sec]
            # annot_muscle['onset'] = annot_muscle['onset']-attach_sec
            # annot_muscle['duration'] = annot_muscle['duration']-attach_sec
            # The samples attach_dummy_data attached at each end, cut off the scores and the times alike: the
            # recording's own samples. (The times used to keep one more, the first sample of the attached end.)
            n_attach = int(attach_sec*raw.info['sfreq'])
            scores_muscle = scores_muscle[n_attach: -n_attach]
            raw = raw.crop(tmin=raw.times[n_attach], tmax=raw.times[-n_attach - 1])

        # Plot muscle z-scores across recording
        peak_locs_pos, _ = find_peaks(scores_muscle, height=threshold_muscle, distance=raw.info['sfreq']*min_distance_between_different_muscle_events)

        muscle_times = raw.times[peak_locs_pos]
        high_scores_muscle=scores_muscle[peak_locs_pos]

        df_deriv = save_muscle_to_csv('Muscle', raw, scores_muscle, muscle_times, high_scores_muscle, m_or_g_decided[0])

        # Clean raw
        del raw
        gc.collect()

        # collect all details for simple metric:
        z_score_details['muscle_event_times'] = muscle_times.tolist()
        z_score_details['muscle_event_zscore'] = high_scores_muscle.tolist()
        z_scores_dict = {
            'number_muscle_events': len(muscle_times), 
            'Details': z_score_details}
            
        simple_metric = make_simple_metric_muscle(m_or_g_decided[0], z_scores_dict, muscle_str_joined)

    return simple_metric, scores_muscle, df_deriv


def save_muscle_to_csv(file_name_prefix: str, raw: mne.io.Raw, scores_muscle: np.ndarray, high_scores_muscle_times: np.ndarray, high_scores_muscle: np.ndarray, m_or_g: str):

    """
    Save muscle artifacts to a CSV file.

    Parameters
    ----------
    file_name_prefix : str
        The prefix for the file name. Example: 'Muscle'.
    raw : mne.io.Raw
        The raw data.
    scores_muscle : np.ndarray
        The muscle scores.
    high_scores_muscle_times : np.ndarray
        The times of the high muscle scores.
    high_scores_muscle : np.ndarray
        The high muscle scores.
    m_or_g : str
        The channel type chosen for the analysis: 'mag' or 'grad'.
    
    Returns
    -------
    df_deriv : List
        A list of QC_derivative objects for muscle events containing figures.
    
    """

    data_times = raw.times
    data = [data_times, scores_muscle, high_scores_muscle_times, high_scores_muscle, [m_or_g]]

    ind = ['data_times', 'scores_muscle', 'high_scores_muscle_times', 'high_scores_muscle', 'ch_type']

    # One row per sample; the shorter columns (the events, the type) padded with NaN here, as pandas padded
    # them (it warns that sequences of unequal lengths will raise in pandas 4).
    table = np.full((len(data), len(data_times)), np.nan, dtype=object)
    for row, values in enumerate(data):
        table[row, :len(values)] = list(values)
    df = pd.DataFrame(data=table, index=ind, columns=[c for c in range(len(data_times))])
    df=df.transpose()

    df_deriv = [QC_derivative(content = df, name = file_name_prefix, content_type = 'df')]

    return df_deriv


def MUSCLE_meg_qc(
    muscle_params: dict,
    psd_params: dict,
    psd_params_internal: dict,
    channels: dict,
    data_path: str,
    noisy_freqs_global: dict,
    m_or_g_chosen: list,
    analysis,
    recording,
    attach_dummy: bool = True,
    cut_dummy: bool = True,
):

    """
    Detect muscle artifacts in MEG data. 
    Gives the number of muscle artifacts based on the set z score threshold: artifact time + artifact z score.
    Threshold  is set by the user in the config file. Several thresholds can be used on the loop.

    Notes
    -----
    The data has to first be notch filtered at powerline frequencies as suggested by mne.


    Parameters
    ----------
    
    muscle_params : dict
        The parameters for muscle artifact detection originally defined in the config file.
    psd_params : dict
        The parameters for PSD calculation originally defined in the config file. This in only needed to calculate powerline noise in case PSD was not calculated before.
    psd_params_internal : dict
        The parameters for PSD calculation originally defined in the internal config file. 
    channels : dict
        Dictionary with channels names separated by mag/grad
    data_path : str
        The raw data file path.
    noisy_freqs_global : List
        The powerline frequencies found in the data by previously running PSD_meg_qc.
    m_or_g_chosen : List
        The channel types chosen for the analysis: 'mag' or 'grad'.
    analysis : meg_qc.outputs.Analysis
        The analysis, whose folder holds the temporary copies.
    recording : meg_qc.outputs.Recording
        The recording, as its temporary copies are named.
    attach_dummy : bool
        Whether to attach dummy data to the start and end of the recording to avoid filtering artifacts. Default is True.
    cut_dummy : bool
        Whether to cut the dummy data after filtering. Default is True.

    Returns
    -------
    muscle_derivs : List
        A list of QC_derivative objects for muscle events containing figures.
    simple_metric : dict
        A simple metric dict for muscle events.
    muscle_str_joined : str
        String with notes about muscle artifacts for report
    scores_muscle : np.ndarray
        The muscle scores.
    raw : mne.io.Raw
        The raw data with filtered noise or not filtered if no noise was found.

    """

    # Load data
    raw_orig, shielding_str, meg_system, _modality = load_data(data_path)


    if noisy_freqs_global is None: # if PSD was not calculated before, calculate noise frequencies now:
        noisy_freqs_global = find_powerline_noise_short(raw_orig, psd_params, psd_params_internal, m_or_g_chosen, channels)
        print('___MEGqc___: ', 'Noisy frequencies found in data at (HZ): ', noisy_freqs_global)
    else: # if PSD was calculated before, use the frequencies from the PSD step:
        pass


    muscle_freqs = muscle_params['muscle_freqs']

    # Clamp muscle frequency range to Nyquist
    nyquist = raw_orig.info['sfreq'] / 2.0
    if muscle_freqs[1] >= nyquist:
        print(f'___MEGqc___: Muscle fmax clamped from {muscle_freqs[1]} Hz to '
              f'{nyquist - 1.0} Hz (Nyquist = {nyquist} Hz).')
        muscle_freqs = [muscle_freqs[0], nyquist - 1.0]
   
    raw = raw_orig # make a copy of the raw data, to make sure the original data is not changed while filtering for this metric.

    if 'mag' in m_or_g_chosen:
        m_or_g_decided=['mag']
        muscle_str = 'For this data file artifact detection was performed on magnetometers, they are more sensitive to muscle activity than gradiometers. '
        print('___MEGqc___: ', muscle_str)
    elif 'grad' in m_or_g_chosen and 'mag' not in m_or_g_chosen:
        m_or_g_decided=['grad']
        muscle_str = 'For this data file artifact detection was performed on gradiometers, they are less sensitive to muscle activity than magnetometers. '
        print('___MEGqc___: ', muscle_str)
    elif 'eeg' in m_or_g_chosen and 'mag' not in m_or_g_chosen and 'grad' not in m_or_g_chosen:
        m_or_g_decided=['eeg']
        muscle_freqs = muscle_params.get('muscle_freqs_eeg', [20, 100])
        muscle_str = 'For this data file artifact detection was performed on EEG channels. EEG muscle artifacts are detected in the 20-100 Hz band. '
        print('___MEGqc___: ', muscle_str)
    else:
        # No type analyzed (C5.1): the recording may well have channels of
        # another type, which the settings do not name.
        muscle_str = not_measured('Muscle artifacts')
        print('___MEGqc___: ', muscle_str)
        return [], {'description': muscle_str}, muscle_str, None

    muscle_note = "This metric shows high frequency activity in the {}-{} Hz band: the band's amplitude envelope as a z-score over the recording, summed over the channels. Amplitude in this band rising far above its usual level is strongly correlated with muscle artifacts, as MNE suggests. However, high frequency oscillations may also occur in this range for reasons other than muscle activity (for example, in an empty room recording). ".format(int(muscle_freqs[0]), int(muscle_freqs[1]))
    muscle_str_joined=muscle_note+"<p>"+muscle_str+"</p>"

    attach_sec = 3 # seconds

    if attach_dummy is True:
        raw = attach_dummy_data(raw, attach_sec) #attach dummy data to avoid filtering artifacts at the beginning and end of the recording.  

    raw.load_data() #need to preload data for filtering both in notch filter and in annotate_muscle_zscore

    # Filter out power line noise and other noisy freqs in range of muscle artifacts before muscle artifact detection.
    raw = filter_noise_before_muscle_detection(raw, noisy_freqs_global, muscle_freqs)

    # Save filtered
    raw_muscle_path = save_meg_with_suffix(
        data_path,
        analysis,
        recording,
        raw,
        final_suffix="MUSCLE_FILTERED",
    )
    # Clean filtered
    del raw
    del raw_orig
    gc.collect()

    # Loop through different thresholds for muscle artifact detection:
    threshold_muscle_list = muscle_params['threshold_muscle']  # z-score
    min_distance_between_different_muscle_events = muscle_params['min_distance_between_different_muscle_events']  # seconds

    time.sleep(3)
    simple_metric, scores_muscle, df_deriv = calculate_muscle_NO_threshold(
        raw_muscle_path,
        m_or_g_decided,
        muscle_params,
        threshold_muscle_list[0],
        muscle_freqs,
        cut_dummy,
        attach_sec,
        min_distance_between_different_muscle_events,
        muscle_str_joined,
        analysis,
        recording,
    )

    remove_fif_and_splits(raw_muscle_path)
    return df_deriv, simple_metric, muscle_str_joined, scores_muscle
