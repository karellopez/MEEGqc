import os
import re
import glob
import shutil
import gc
import mne
import numpy as np
import pandas as pd
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional
from meg_qc.calculation.objects import QC_derivative, QC_channel, chs_dict_to_csv
from meg_qc.outputs import Analysis, Recording, path_for
from meg_qc.outputs.kinds import OLD_TEMPORARY, TEMPORARY
from meg_qc.outputs.location import stored_path
from meg_qc.systems import recording_system
from meg_qc.calculation.positions import digitization, has_position
from meg_qc.calculation.eeg_reference import apply_reference
from meg_qc.calculation.filtering import filter_and_resample
from meg_qc.calculation.lobes import (
    _eeg_lobes_by_position, add_3d_ch_locations, assign_channels_properties, sort_channels_by_lobe,
)
from meg_qc.calculation.loading import (
    EEG_TYPES, PreparedRecording, choose_channels, crop_of_file, first_split_part, load_data, prepare_header_placed,
    references_eeg,
)
from meg_qc.calculation.preparation import amplitude_check, projectors, remove_chpi
from meg_qc.calculation.settings_reading import SUPPORTED_CH_TYPES


def stim_data_to_df(raw: mne.io.Raw, epoching_params: dict = None):
    """
    Extract stimulus data from MEG data and put it into a pandas DataFrame.
    Also compute per-channel event counts using ``mne.find_events`` for later
    comparison with BIDS ``*_events.tsv``.

    Parameters
    ----------
    raw : mne.io.Raw
        MEG data.
    epoching_params : dict, optional
        Epoching parameters dict (used for ``event_dur``).  When *None*,
        a default minimum duration of 0.002 s is used.

    Returns
    -------
    stim_deriv : list
        List with QC_derivative object with stimulus time-series data; empty
        when the recording has no stimulus channel (no file is written for it;
        up to 1.2.0 an empty table was, one byte).
    stim_channel_event_counts : dict
        ``{channel_name: {event_id: count, ...}, ...}`` for every stim channel.
    """

    event_dur = 0.002
    if epoching_params is not None:
        event_dur = epoching_params.get('event_dur', event_dur)

    stim_channels = mne.pick_types(raw.info, stim=True)
    stim_channel_event_counts = {}

    if len(stim_channels) == 0:
        print('___MEGqc___: ', 'No stimulus channels found.')
        return [], stim_channel_event_counts
    else:
        stim_channel_names = [raw.info['ch_names'][ch] for ch in stim_channels]
        # Extract data for stimulus channels
        stim_data, times = raw[stim_channels, :]
        # Create a DataFrame with the stimulus data
        stim_df = pd.DataFrame(stim_data.T, columns=stim_channel_names)
        stim_df['time'] = times

        # Compute per-channel event counts (safe per channel)
        for ch_name in stim_channel_names:
            try:
                ev = mne.find_events(
                    raw, stim_channel=ch_name,
                    min_duration=event_dur, uint_cast=True, verbose=False,
                )
                ids, counts = np.unique(ev[:, 2], return_counts=True)
                stim_channel_event_counts[ch_name] = {
                    int(eid): int(cnt) for eid, cnt in zip(ids, counts)
                }
            except Exception:
                stim_channel_event_counts[ch_name] = {}

    # save df as QC_derivative object
    stim_deriv = [QC_derivative(stim_df, 'stimulus', 'df')]

    return stim_deriv, stim_channel_event_counts


def _event_ids(df: pd.DataFrame):
    """Each event's id, from a BIDS events table: its numeric ``value``,
    else its ``trial_type`` coded 1, 2, ... in order of appearance, else 1;
    and the trial type of each id (``{}`` when there are none)."""
    id_to_trial_type = {}
    # Event IDs: prefer numeric 'value', else encode 'trial_type' strings
    if 'value' in df.columns:
        event_vals = pd.to_numeric(df['value'], errors='coerce').fillna(0).astype(int).values
        # Build id → trial_type from TSV if both columns present
        if 'trial_type' in df.columns:
            for val, tt in zip(event_vals, df['trial_type'].fillna('').values):
                if val not in id_to_trial_type and tt:
                    id_to_trial_type[int(val)] = str(tt)
    elif 'trial_type' in df.columns:
        unique_types = {t: i + 1 for i, t in enumerate(df['trial_type'].dropna().unique())}
        event_vals = df['trial_type'].map(unique_types).fillna(0).astype(int).values
        id_to_trial_type = {v: k for k, v in unique_types.items()}
        print('___MEGqc___: BIDS events TSV trial_type → id mapping:', unique_types)
    else:
        event_vals = np.ones(len(df), dtype=int)
    return event_vals, id_to_trial_type


def _events_within(df: pd.DataFrame, event_vals, data: mne.io.Raw) -> Optional[np.ndarray]:
    """The events of a BIDS events table as an MNE events array (absolute
    samples of ``data``), those within the data only; None when none is."""
    sfreq = data.info['sfreq']
    first_samp = data.first_samp
    onset_samples = (np.round(df['onset'].values * sfreq) + first_samp).astype(int)

    valid = (onset_samples >= first_samp) & (onset_samples <= data.last_samp)
    onset_samples = onset_samples[valid]
    event_vals = event_vals[valid]

    if len(onset_samples) == 0:
        return None

    return np.column_stack([
        onset_samples,
        np.zeros(len(onset_samples), dtype=int),
        event_vals,
    ]).astype(int)


def _read_bids_events_tsv(file_path: str, data: mne.io.Raw):
    """
    Look for a BIDS *_events.tsv file alongside the MEG file and convert it to
    an MNE events array (shape N×3: [abs_sample, 0, event_id]).

    Returns
    -------
    events : np.ndarray or None
    tsv_path : str or None
    id_to_trial_type : dict  {int event_id → str trial_type label} or {}
    """
    tsv_path = re.sub(
        r'(_(meg|eeg))?\.(fif|fif\.gz|raw|raw\.gz|set|edf|bdf\.gz|bdf|mff|nxe|ds|sqd|con|vhdr|cnt)$',
        '_events.tsv',
        file_path,
        flags=re.IGNORECASE,
    )
    if tsv_path == file_path or not os.path.exists(tsv_path):
        return None, None, {}

    try:
        df = pd.read_csv(tsv_path, sep='\t')
        if 'onset' not in df.columns:
            return None, None, {}

        event_vals, id_to_trial_type = _event_ids(df)
        events = _events_within(df, event_vals, data)
        if events is None:
            return None, None, {}

        print(f'___MEGqc___: BIDS events TSV: {tsv_path} → {len(events)} events, '
              f'IDs={np.unique(events[:, 2]).tolist()}')
        return events, tsv_path, id_to_trial_type

    except Exception as exc:
        print(f'___MEGqc___: Could not read BIDS events TSV ({tsv_path}): {exc}')
        return None, None, {}


def _build_epoch_summary_html(event_summary: dict) -> str:
    """
    Build an HTML summary of the epoching result from the event_summary dict
    returned by Epoch_meg.

    Parameters
    ----------
    event_summary : dict
        As returned by Epoch_meg, with the keys source, id_to_trial_type,
        count_before_merge, count_after_merge, total_before_merge,
        total_after_merge, dropped_count, all_ids.

    Returns
    -------
    str
        HTML string ready to embed in the subject report.
    """
    if not event_summary:
        return ''

    source = event_summary.get('source', 'unknown')
    source_labels = {
        'bids_tsv':     'BIDS <code>*_events.tsv</code> file',
        'find_events':  'stimulus channel (mne.find_events)',
        'fixed_length': 'fixed-length segmentation (no event channel)',
    }
    source_label = source_labels.get(source, source)

    id_to_trial_type = event_summary.get('id_to_trial_type', {})
    count_before = event_summary.get('count_before_merge', {})
    count_after  = event_summary.get('count_after_merge',  {})
    all_ids      = event_summary.get('all_ids', [])
    total_before = event_summary.get('total_before_merge', 0)
    total_after  = event_summary.get('total_after_merge',  0)
    dropped      = event_summary.get('dropped_count', 0)

    html = f'<p><b>Event source:</b> {source_label}</p>'
    html += (
        f'<p><b>Events detected:</b> {total_before} &nbsp;&#8594;&nbsp; '
        f'<b>Epochs used:</b> {total_after}'
    )
    if dropped:
        html += (
            f' &nbsp; (<b>{dropped}</b> event(s) dropped or merged because of '
            f'overlapping onset times; see the <code>event_repeated</code> setting)'
        )
    html += '</p>'

    # Per-ID table (skip for fixed-length where IDs are synthetic)
    if all_ids and source != 'fixed_length':
        table_style = (
            'border-collapse:collapse;font-size:0.9em;'
            'margin-top:4px;margin-bottom:8px;'
        )
        th_style = (
            'background:#f0f0f0;padding:4px 10px;'
            'border:1px solid #bbb;text-align:center;'
        )
        td_style = 'padding:3px 10px;border:1px solid #bbb;text-align:center;'

        html += f'<table style="{table_style}">'
        html += (
            f'<thead><tr>'
            f'<th style="{th_style}">Event ID</th>'
            f'<th style="{th_style}">Trial type / label</th>'
            f'<th style="{th_style}">Events detected</th>'
            f'<th style="{th_style}">Epochs used (after merge)</th>'
            f'</tr></thead><tbody>'
        )
        for eid in all_ids:
            # id_to_trial_type keys may be int or str depending on the source
            label = (id_to_trial_type.get(eid)
                     or id_to_trial_type.get(str(eid), ''))
            n_before = (count_before.get(eid)
                        or count_before.get(str(eid), 0))
            n_after  = (count_after.get(eid)
                        or count_after.get(str(eid), 0))
            html += (
                f'<tr>'
                f'<td style="{td_style}">{eid}</td>'
                f'<td style="{td_style}">{label}</td>'
                f'<td style="{td_style}">{n_before}</td>'
                f'<td style="{td_style}">{n_after}</td>'
                f'</tr>'
            )
        # Totals row
        html += (
            f'<tr style="font-weight:bold;background:#f7f7f7;">'
            f'<td style="{td_style}" colspan="2">Total</td>'
            f'<td style="{td_style}">{total_before}</td>'
            f'<td style="{td_style}">{total_after}</td>'
            f'</tr>'
        )
        html += '</tbody></table>'

    return html


def _eeg_picks(data) -> Optional[List[str]]:
    """The EEG channels of ``data`` (csd channels after a Laplacian
    reference: :data:`EEG_TYPES`), None without any."""
    kinds = [kind for kind in EEG_TYPES if kind in data]
    return data.copy().pick(kinds).ch_names if kinds else None


def _events_at(events: np.ndarray, source, data) -> np.ndarray:
    """``events`` found in ``source`` as samples of ``data``: the same
    times (from each one's first sample), at ``data``'s rate."""
    if source is data or source.info['sfreq'] == data.info['sfreq']:
        return events
    seconds = (events[:, 0] - source.first_samp) / source.info['sfreq']
    out = events.copy()
    out[:, 0] = np.round(seconds * data.info['sfreq']).astype(int) + data.first_samp
    return out


def _found_events(data, events_data, stim_channel, event_dur: float) -> np.ndarray:
    """``mne.find_events`` on the stimulus channels of ``events_data`` (the
    recording at its own rate; ``data`` when None), as samples of ``data``.
    A stimulus channel resampled is no longer the one recorded: its short
    pulses merge or split, and its noise becomes events (ds000246's UPPT001:
    0 events at 2400 Hz, 217 at 1000 Hz), so events are found before the
    resampling, as MNE advises, and only their times carried over."""
    source = data if events_data is None else events_data
    events = mne.find_events(source, stim_channel=stim_channel, min_duration=event_dur, uint_cast=True,
                             verbose=False)
    return _events_at(events, source, data)


@dataclass
class _Epoching:
    """What :func:`Epoch_meg` has made so far: the epochs of each channel
    type, the mode (``stim`` or ``fixed_length``) and the events the stimulus
    epochs were cut at (before MNE drops or merges any)."""

    mag: object = None
    grad: object = None
    eeg: object = None
    mode: str = 'stim'
    raw_events: Optional[np.ndarray] = None

    def reference(self):
        """The epochs the event summary counts: the magnetometers', else
        the gradiometers', else the EEG channels'."""
        return self.mag if self.mag is not None else (self.grad if self.grad is not None else self.eeg)


#: The channel types epoched, each with the word the log names it by.
_EPOCHED_TYPES = (('mag', 'magnetometers'), ('grad', 'gradiometers'), ('eeg', 'EEG'))


def _fixed_length_epochs(data, epoching_params: dict, picks, channel_type: str):
    """Fixed-length epochs of ``data``'s channels ``picks`` (``[Epoching]
    fixed_epoch_duration`` and ``fixed_epoch_overlap``); None, said, for a
    duration or an overlap that cannot be used."""
    fixed_epoch_duration = epoching_params['fixed_epoch_duration']
    fixed_epoch_overlap = epoching_params['fixed_epoch_overlap']
    if fixed_epoch_duration <= 0:
        print('___MEGqc___: Fixed-length epoch duration must be positive.')
        return None
    if fixed_epoch_overlap < 0:
        print('___MEGqc___: Fixed-length epoch overlap must be >= 0.')
        return None
    if fixed_epoch_overlap >= fixed_epoch_duration:
        print('___MEGqc___: Fixed-length epoch overlap must be smaller than duration.')
        return None
    epochs = mne.make_fixed_length_epochs(
        data, duration=fixed_epoch_duration, overlap=fixed_epoch_overlap, preload=True, proj=False)
    if picks:
        epochs.pick(picks)
    print(f'___MEGqc___: Fixed-length epochs created for {channel_type}: {len(epochs)} epochs.')
    return epochs


def _fall_back_to_fixed_length(state: _Epoching, data, epoching_params: dict, picks: dict, reason: str) -> None:
    """Fixed-length epochs of every channel type in place of event epochs,
    said with ``reason``; with ``epoching_strategy = events`` none (the
    epoched metrics are skipped), said."""
    if epoching_params.get('epoching_strategy', 'auto') == 'events':
        print('___MEGqc___: ', reason,
              '(epoching_strategy="events": no fixed-length fallback; epoched metrics skipped)')
        return
    print(f'___MEGqc___: {reason} Falling back to fixed-length epoching.')
    state.mode = 'fixed_length'
    for kind, label in _EPOCHED_TYPES:
        if picks[kind]:
            setattr(state, kind, _fixed_length_epochs(data, epoching_params, picks[kind], label))


def _stim_epochs(state: _Epoching, data, events: np.ndarray, epoching_params: dict, picks: dict) -> None:
    """Epochs of every channel type at ``events`` (``[Epoching] epoch_tmin``,
    ``epoch_tmax``, ``event_repeated``), the data as they are (no projector
    applied), said."""
    for kind, _label in _EPOCHED_TYPES:
        if picks[kind]:
            setattr(state, kind, mne.Epochs(data, events, picks=picks[kind], tmin=epoching_params['epoch_tmin'],
                                            tmax=epoching_params['epoch_tmax'], preload=True, baseline=None,
                                            proj=False, event_repeated=epoching_params['event_repeated']))
    parts = [f'{kind}: {len(getattr(state, kind))}' for kind, _label in _EPOCHED_TYPES
             if getattr(state, kind) is not None]
    print(f'___MEGqc___: Epochs created: {", ".join(parts)}')


def _stim_channels_chosen(stim_channel: List[str], epoching_params: dict) -> List[str]:
    """Of the stimulus channels found, those to find events on: the
    preferred ones (``[Epoching] preferred_stim_channels``, combined channels
    such as STI101), else all but the noisy ones (``noisy_stim_channels``),
    else all of them, said."""
    # Build case-insensitive sets from config lists (fall back to empty sets if keys are absent)
    _preferred = {ch.upper() for ch in epoching_params.get('preferred_stim_channels', [])}
    _noisy = {ch.upper() for ch in epoching_params.get('noisy_stim_channels', [])}
    clean = [ch for ch in stim_channel if ch.upper() not in _noisy]
    preferred = [ch for ch in clean if ch.upper() in _preferred]
    if preferred:
        print(f'___MEGqc___: Using preferred stim channel(s): {preferred}')
        return preferred
    if clean:
        print(f'___MEGqc___: Using stim channel(s) (noise channels excluded): {clean}')
        return clean
    print(f'___MEGqc___: Warning: only noisy stim channels found; trying anyway: {stim_channel}')
    return stim_channel


def _epochs_at_found_events(state: _Epoching, data, epoching_params: dict, picks: dict, stim_channel,
                            user_specified_stim: bool, events_data, min_event_count: int) -> None:
    """Epochs at the events ``mne.find_events`` finds on the stimulus
    channels; fixed-length epochs (:func:`_fall_back_to_fixed_length`) when
    there are none, too few events, or the finding or the epoching fails."""
    if not stim_channel:
        _fall_back_to_fixed_length(state, data, epoching_params, picks, 'No stimulus channels detected.')
        return
    if not user_specified_stim:
        stim_channel = _stim_channels_chosen(stim_channel, epoching_params)
    try:
        events = _found_events(data, events_data, stim_channel, epoching_params['event_dur'])
        print(f'___MEGqc___: find_events → {len(events)} events, '
              f'IDs={np.unique(events[:, 2]).tolist() if len(events) else []}')
        if len(events) < min_event_count:
            _fall_back_to_fixed_length(state, data, epoching_params, picks,
                                       f'Only {len(events)} event(s) found (minimum required: {min_event_count}).')
        else:
            state.raw_events = events
            _stim_epochs(state, data, events, epoching_params, picks)
    except Exception as exc:
        _fall_back_to_fixed_length(state, data, epoching_params, picks, f'mne.find_events failed ({exc}).')


def _ids_counted(events: np.ndarray) -> dict:
    """How many events of each id ``events`` (an MNE events array) holds."""
    return dict(Counter(int(x) for x in events[:, 2]))


def _epochs_counted(state: _Epoching) -> dict:
    """The events the epochs hold by id (after MNE dropped or merged any);
    fixed-length epochs without events as one synthetic id."""
    ep_ref = state.reference()
    if ep_ref is not None and hasattr(ep_ref, 'events') and len(ep_ref.events):
        return _ids_counted(ep_ref.events)
    if state.mode == 'fixed_length' and ep_ref is not None:
        # Fixed-length epochs have one synthetic event ID (0 or 1); represent as total
        return {0: len(ep_ref)}
    return {}


def _event_counts(state: _Epoching):
    """The events of each id before MNE drops or merges any (``count before
    merge``) and those its epochs hold (``count after merge``). Fixed-length
    epochs are cut, not found at events: none was dropped or merged (up to
    1.2.0 their synthetic events were counted after and none before, so the
    notes said "-180 event(s) dropped or merged")."""
    count_after = _epochs_counted(state)
    if state.mode == 'fixed_length':
        return dict(count_after), count_after
    if state.raw_events is not None and len(state.raw_events):
        return _ids_counted(state.raw_events), count_after
    return {}, count_after


def _event_summary(state: _Epoching, source: str, id_to_trial_type: dict) -> dict:
    """The EventSummary's ``event_summary``: where the events came from,
    their counts by id before and after MNE dropped or merged any, said."""
    count_before, count_after = _event_counts(state)
    all_ids = sorted(set(list(count_before.keys()) + list(count_after.keys())))
    total_before = sum(count_before.values())
    total_after = sum(count_after.values())

    event_summary = {
        'source': source,
        'id_to_trial_type': id_to_trial_type,
        'count_before_merge': count_before,
        'count_after_merge': count_after,
        'total_before_merge': total_before,
        'total_after_merge': total_after,
        'dropped_count': total_before - total_after,
        'all_ids': all_ids,
    }
    if total_before != total_after:
        print(f'___MEGqc___: Events before merge/drop: {total_before}, '
              f'used in epochs: {total_after} '
              f'(dropped/merged: {total_before - total_after})')
    else:
        print(f'___MEGqc___: Events: {total_before}, all used in epochs.')
    return event_summary


def _epoch_onsets(state: _Epoching, data) -> Optional[List[float]]:
    """The epochs' onsets in seconds from the start of ``data``: those of
    the first channel type with epochs (None without any)."""
    first_samp = getattr(data, 'first_samp', 0)
    for ep_obj in [state.mag, state.grad, state.eeg]:
        if ep_obj is not None and len(ep_obj.events):
            return ((ep_obj.events[:, 0] - first_samp) / data.info['sfreq']).tolist()
    return None


def _stim_channels_available(data, stim_channel):
    """The stimulus channels events are found on: those the settings name
    (``[Epoching] stim_channel``), else every channel typed stim, said."""
    if stim_channel is None:
        picks_stim = mne.pick_types(data.info, stim=True)
        stim_channel = [data.info['chs'][ch]['ch_name'] for ch in picks_stim]
    print('___MEGqc___: ', 'Stimulus channels available:', stim_channel)
    return stim_channel


def _epoch_picks(data) -> dict:
    """The channels of each type epoched (None for a type ``data`` lacks)."""
    return {'mag': data.copy().pick('mag').ch_names if 'mag' in data else None,
            'grad': data.copy().pick('grad').ch_names if 'grad' in data else None,
            'eeg': _eeg_picks(data)}


def _tsv_events(file_path, data, user_specified_stim: bool):
    """The events of the recording's BIDS ``*_events.tsv`` and its trial
    types by id (``(None, {})`` without one, or when the settings name the
    stimulus channels)."""
    if file_path is not None and not user_specified_stim:
        bids_events, _bids_tsv, id_to_trial_type = _read_bids_events_tsv(file_path, data)
        return bids_events, id_to_trial_type
    return None, {}


def Epoch_meg(epoching_params, data: mne.io.Raw, file_path: str = None, events_data: mne.io.Raw = None):
    """
    Epoch MEG data based on the parameters provided in the config file.

    Segmentation is driven by epoching_strategy ('auto' | 'events' | 'fixed').
    In 'auto' and 'events' the event-detection priority is:
    1. BIDS *_events.tsv alongside the MEG file (most reliable).
    2. mne.find_events on the best available stim channel
       (prefers combined channels like STI101; excludes known-noisy channels).
    3. Fixed-length epochs (fallback in 'auto' when too few events; forced in
       'fixed'; never used in 'events').

    Parameters
    ----------
    epoching_params : dict
        Dictionary with parameters for epoching.
    data : mne.io.Raw
        MEG data to be epoched.
    file_path : str, optional
        Path to the original MEG file, used to locate the BIDS events TSV.
    events_data : mne.io.Raw, optional
        The same recording at its own rate when ``data`` was resampled: its
        stimulus channels are the ones events are found on
        (:func:`_found_events`).

    Returns
    -------
    dict_epochs_mg : dict
        Keys: 'mag', 'grad', 'epoching_mode', 'epoch_onset_times_s', 'event_summary'
    """
    stim_channel = epoching_params['stim_channel']
    # epoching_strategy: 'auto' (events + fixed-length fallback), 'events' (events
    # only, no fallback), 'fixed' (force fixed-length regardless of events).
    epoching_strategy = epoching_params.get('epoching_strategy', 'auto')
    # In 'auto' at least 2 events are needed before falling back; otherwise 1.
    min_event_count = 2 if epoching_strategy == 'auto' else 1

    user_specified_stim = stim_channel is not None
    stim_channel = _stim_channels_available(data, stim_channel)
    picks = _epoch_picks(data)
    # Tracks the raw events array (before Epochs applies event_repeated /
    # boundary drop) so "n events before merge" is reported apart from "n
    # epochs used".
    state = _Epoching()

    # ── 1. Try BIDS events TSV (most reliable) ────────────────────────────────
    bids_events, _id_to_trial_type = _tsv_events(file_path, data, user_specified_stim)
    from_tsv = bids_events is not None and len(bids_events) >= min_event_count

    if epoching_strategy == 'fixed':
        # Force fixed-length segmentation regardless of any events in the data.
        _fall_back_to_fixed_length(state, data, epoching_params, picks,
                                   'epoching_strategy="fixed": forcing fixed-length epochs.')
    elif from_tsv:
        print(f'___MEGqc___: Using BIDS events TSV ({len(bids_events)} events).')
        state.raw_events = bids_events
        _stim_epochs(state, data, bids_events, epoching_params, picks)
    else:
        # ── 2. mne.find_events fallback ───────────────────────────────────────
        _epochs_at_found_events(state, data, epoching_params, picks, stim_channel, user_specified_stim,
                                events_data, min_event_count)

    # ── Build per-ID event summary ─────────────────────────────────────────────
    source = 'bids_tsv' if from_tsv else ('find_events' if state.raw_events is not None else 'fixed_length')
    event_summary = _event_summary(state, source, _id_to_trial_type)

    return {
        'mag': state.mag,
        'grad': state.grad,
        'eeg': state.eeg,
        'epoching_mode': state.mode,
        'epoch_onset_times_s': _epoch_onsets(state, data),
        'event_summary': event_summary,
    }


#: The words a sentence names each channel type by.
_TYPE_LABELS = {'mag': 'magnetometers', 'grad': 'gradiometers', 'eeg': 'EEG channels'}


def _absent_types_sentence(absent: List, analyzed: List) -> str:
    """What the notes say of the channel types ``[GENERAL] ch_types`` names
    that the recording lacks (``absent``; ``analyzed``: those it has).

    Nothing (``""``) while a type named is analyzed, whatever the type and
    the modality (C4.2): the settings name every type by default (``mag,
    grad, eeg``: one settings file serves MEG and EEG datasets), so a type
    missing is ordinary, not a mistake to check (every EEG recording lacks
    the MEG types, most MEG recordings EEG, CTF and KIT systems planar
    gradiometers), and the reports show the types analyzed. Up to C4 a MEG
    recording without EEG was told to check a parameter of a "config file"
    (MEEGqc reads a settings file) as if the missing EEG were a mistake; Q1
    had silenced only an EEG recording's MEG types. When the recording has
    none of the types named, one sentence names the setting and every type
    it names: none of its channels is analyzed."""
    if analyzed or not absent:
        return ''
    named = ', '.join(_TYPE_LABELS.get(t, t) for t in absent)
    return (f"The recording has none of the channel types [GENERAL] ch_types names ({named}): "
            "none of its channels is analyzed.")


def _types_found(m_or_g_chosen: List, channels_objs: dict) -> tuple:
    """The types named in ``m_or_g_chosen`` against the recording's channels
    (``channels_objs``): ``(those it has no channel of, the others, those of
    them it has channels of)``, each a new list (the caller's is never
    changed)."""
    absent = [ch for ch in m_or_g_chosen if ch in channels_objs and len(channels_objs[ch]) == 0]
    kept = [ch for ch in m_or_g_chosen if ch not in absent]
    return absent, kept, [ch for ch in kept if channels_objs.get(ch)]


def check_chosen_ch_types(m_or_g_chosen: List, channels_objs: dict):
    """
    Check which of the channel types the settings' ``[GENERAL] ch_types`` names the recording has.

    IMPORTANT: This function works on a **copy** of ``m_or_g_chosen`` so
    that the caller's original list (e.g. the config dict) is never mutated.
    This is critical when the pipeline processes both MEG and EEG files in the
    same subject loop: mutating the shared config list would permanently
    remove channel types discovered absent in one file but present in another.

    Parameters
    ----------
    m_or_g_chosen : list
        List with channel types to analyze: mag, grad, eeg. These are the ones the user chose.
    channels_objs : dict
        Dictionary with channel names for each channel type: mag, grad, eeg. These are the ones present in the data set.

    Returns
    -------
    m_or_g_chosen : list
        **New** list with only those channel types that are both requested
        and present in the data.
    m_or_g_skipped_str : str
        What the notes say of the types named that the recording lacks
        (:func:`_absent_types_sentence`; "" while a type named is analyzed).

    """

    if not any(ch in m_or_g_chosen for ch in SUPPORTED_CH_TYPES):
        raise ValueError("No channel type to analyze: [GENERAL] ch_types names none of the types MEEGqc analyzes ("
                         + ", ".join(sorted(SUPPORTED_CH_TYPES)) + ").")

    absent, m_or_g_chosen, analyzed = _types_found(m_or_g_chosen, channels_objs)
    skipped_str = _absent_types_sentence(absent, analyzed)
    if skipped_str:
        print(f'___MEGqc___: {skipped_str}')

    if not any(channels_objs.get(ch) for ch in SUPPORTED_CH_TYPES):
        skipped_str = "There are no magnetometers, gradiometers, nor EEG channels in this data set. Analysis will not be done."
        raise ValueError(skipped_str)

    # Now m_or_g_chosen contain only those channel types which are present in the data set and were chosen by the user.

    return m_or_g_chosen, skipped_str


# ──── EEG-specific helpers ─────────────────────────────────────────────────


def save_meg_with_suffix(
    file_path: str,
    analysis: Analysis,
    recording: Recording,
    raw,
    final_suffix: str = "FILTERED",
) -> str:
    """
    Save an MNE raw object as a temporary copy of ``recording`` in the run's
    temporary folder (the kind ``temp_recording`` of :mod:`meg_qc.outputs`:
    ``.tmp/sub-<subject>/<recording>_<steps>.fif``), removed at the end of the
    run. The subject is the recording's (its name), not a folder of the path.

    ``file_path`` is what ``raw`` was made from: the recording itself, or a
    temporary copy of it (the muscle metric filters the spectral copy again),
    whose steps are kept in front of ``final_suffix``
    (``..._SPECTRAL_MUSCLE_FILTERED.fif``). The BIDS ``split`` entity is left
    out, as in every output name: MNE reads a split recording's parts as one.
    """
    name = re.sub(r"_split-\d+", "", os.path.splitext(os.path.basename(os.fspath(file_path)))[0])
    made = f"{recording.stem}_{recording.modality}_"
    steps = f"{name[len(made):]}_{final_suffix}" if name.startswith(made) else final_suffix
    new_file_path = os.path.abspath(path_for(analysis, "temp_recording", recording, step=steps))
    output_dir = os.path.dirname(new_file_path)
    print("Output directory:", output_dir)

    # Create the target folder if it does not exist already
    os.makedirs(output_dir, exist_ok=True)
    print("Directory created (or already exists):", output_dir)
    print("New file path:", new_file_path)

    raw.save(new_file_path, overwrite=True, verbose='ERROR')

    resolved_save_path = first_split_part(new_file_path)
    if resolved_save_path != new_file_path:
        print(f"___MEGqc___: Split FIF saved, first part: {resolved_save_path}")

    return resolved_save_path


def remove_fif_and_splits(path: str) -> None:
    """Remove a FIF file and any split parts created by MNE.

    MNE may split large FIF saves into multiple pieces using either
    ``split-XX`` or ``-1.fif`` style numbering. This function removes the
    specified file path as well as any adjacent split parts that share the
    same base name.
    """

    if isinstance(path, PreparedRecording):
        return  # the recording itself: never deleted
    # Only MEEGqc's own intermediates, which live in a ".tmp" (or legacy
    # "temp") folder. Handed the recording's own path, the patterns below
    # would delete the recording and its split parts.
    parts = os.path.normpath(os.path.abspath(path)).split(os.sep)
    if not any(part in (TEMPORARY, OLD_TEMPORARY) for part in parts[:-1]):
        print(f'___MEGqc___: Warning: not deleting {path}: it is not a MEEGqc intermediate.')
        return

    base_dir = os.path.dirname(path) or "."
    root, ext = os.path.splitext(os.path.basename(path))

    if ext.lower() != ".fif":
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
        return

    # Normalize the root to the original requested name (without split tags)
    normalized_root = re.sub(r"(?:_split-\d+|-\d+)$", "", root)
    patterns = [f"{normalized_root}*.fif"]

    for pattern in patterns:
        for candidate in glob.glob(os.path.join(base_dir, pattern)):
            try:
                os.remove(candidate)
            except FileNotFoundError:
                continue


def delete_temp_folder(analysis: Analysis) -> None:
    """
    Remove the run's temporary folder (``.tmp``) from the analysis folder,
    and the ``temp`` folder versions before 0.7.0 used.
    """
    for folder_name in (TEMPORARY, OLD_TEMPORARY):
        temp_dir = os.path.abspath(os.path.join(analysis.root, folder_name))
        if os.path.isdir(temp_dir):
            shutil.rmtree(temp_dir)
            print("Removing directory:", temp_dir)


def bids_events_info(file_path: str, raw, dataset_path: str = None) -> dict:
    """What the EventSummary stores about the recording's BIDS ``events.tsv``
    (empty when there is none or it cannot be read): its path, the events'
    count per id, trial types, and the onsets and ids of the first 2000.

    ``tsv_path`` is relative to the raw dataset ``dataset_path`` and POSIX
    (``sub-01/meg/sub-01_task-x_events.tsv``), its file name when the dataset
    is not given: never a native absolute path (CROSS_PLATFORM_RULES 1.1,
    1.6). EventSummaries written by 1.2.0 and earlier hold the absolute path.
    """
    try:
        bids_events, bids_tsv_path, bids_id_to_tt = _read_bids_events_tsv(file_path, raw)
        if bids_events is None or bids_tsv_path is None:
            return {}
        from collections import Counter
        bids_id_counts = dict(Counter(int(x) for x in bids_events[:, 2]))
        return {
            'tsv_path': stored_path(bids_tsv_path, dataset_path),
            'total_events': int(len(bids_events)),
            'id_counts': {int(k): int(v) for k, v in bids_id_counts.items()},
            'id_to_trial_type': {int(k): str(v) for k, v in bids_id_to_tt.items()},
            # Store per-event onsets (seconds) and trial_type for timeline plot
            # Limit to 2000 events to keep JSON manageable
            'event_onsets_s': [
                float((s - raw.first_samp) / raw.info['sfreq'])
                for s in bids_events[:2000, 0]
            ],
            'event_ids': [int(x) for x in bids_events[:2000, 2]],
        }
    except Exception as exc:
        print(f'___MEGqc___: Could not build BIDS events comparison: {exc}')
        return {}


def _digitization_derivs(info_file, info, file_path, placement, channels: dict) -> list:
    """The recording's Digitization table as a derivative
    (:func:`meg_qc.calculation.positions.digitization`); none, said, when it
    cannot be made (the metrics stand without it)."""
    channel_types = {name: ch_type for ch_type, names in channels.items() for name in names}
    try:
        table = digitization(info_file, info, file_path, placement, channel_types)
    except Exception as exc:  # the digitization is an addition: the metrics stand without it
        print(f'___MEGqc___: The digitization table could not be made ({type(exc).__name__}: {exc}).')
        return []
    return [QC_derivative(content=table, name='Digitization', content_type='df')]


def positions_record(raw, placement) -> dict:
    """What the simple metrics keep of where an EEG recording's electrodes
    are: how many of its EEG channels have a position, which have none, and
    the sentence that says where they came from."""
    eeg = [i for i in range(len(raw.ch_names)) if mne.channel_type(raw.info, i) == 'eeg']
    unplaced = [raw.ch_names[i] for i in eeg if not has_position(raw.info['chs'][i]['loc'])]
    sources = {}
    for source in (placement.sources.values() if placement else ()):
        sources[source] = sources.get(source, 0) + 1
    return {'electrodes': len(eeg), 'placed': len(eeg) - len(unplaced), 'unplaced': unplaced,
            'sources': sources, 'description': placement.sentence if placement else ''}


@dataclass
class DriftResult:
    """The drift measure of a recording, computed in initial processing
    (:mod:`meg_qc.calculation.metrics.drift_meg_qc`): its tables, its simple
    metrics block, the report's sentence and, when it failed, the error the
    pipeline records as it records a metric's."""

    derivs: list = field(default_factory=list)
    simple: object = field(default_factory=list)
    note: str = ''
    error: Optional[dict] = None

    def errors(self, file: str) -> list:
        """The metric errors of the recording ``file`` so far: drift's, when it failed."""
        return [dict(self.error, file=file)] if self.error else []


def _drift(default_settings: dict, drift_settings: Optional[dict], filtering_settings: dict, channels: dict,
           chs_by_lobe: dict, raw, m_or_g_chosen) -> DriftResult:
    """Drift of the loaded, referenced, not yet filtered recording, when
    ``[GENERAL] Drift`` asks for it; a failure is recorded, never fatal (the
    other measures stand without it)."""
    if not default_settings.get('run_Drift') or not drift_settings:
        return DriftResult()
    from meg_qc.calculation.metrics.drift_meg_qc import DRIFT_meg_qc
    import traceback
    import datetime as dt
    try:
        high_pass = (filtering_settings['l_freq'] or None) if filtering_settings['apply_filtering'] is True else None
        derivs, simple, note = DRIFT_meg_qc(drift_settings, channels, chs_by_lobe, raw, m_or_g_chosen,
                                            high_pass=high_pass)
        return DriftResult(derivs, simple, note)
    except Exception as exc:  # one measure failing leaves the others
        print(f'___MEGqc___: Drift failed: {type(exc).__name__}: {exc}')
        return DriftResult(note=f'⚠ Drift metric failed: {type(exc).__qualname__}: {exc}', error={
            'metric': 'Drift', 'error_type': type(exc).__qualname__, 'error_message': str(exc),
            'traceback': traceback.format_exc(), 'timestamp': dt.datetime.now().isoformat(timespec='seconds')})


def _at_own_rate(spectral_path, amplitude_path):
    """The recording at its own rate, for finding its events, when the
    amplitude copy the epochs are cut from was resampled: the spectral copy,
    read lazily (only its stimulus channels are read); None when the two are
    one file."""
    return None if amplitude_path == spectral_path else load_data(spectral_path)[0]


def _crop_of(raw, default_settings: dict):
    """The part of the recording analyzed (``[GENERAL] data_crop_tmin`` and
    ``data_crop_tmax``, the end at most the recording's): ``(tmin, tmax,
    whole)``, ``whole`` when that is the whole recording."""
    tmax_possible = raw.times[-1]
    tmin = default_settings['crop_tmin'] or 0
    tmax = default_settings['crop_tmax']
    if tmax is None or tmax > tmax_possible:
        tmax = tmax_possible
    return tmin, tmax, tmin <= 0 and tmax >= tmax_possible


def _referenced(raw_cropped, file_path: str, eeg_settings: Optional[dict], eeg_notes: list, eeg_record: dict):
    """The EEG reference applied to the loaded recording, its sentence put
    among the notes and its record into ``eeg_record``: ``(raw, reference,
    the notes as the report shows them)``."""
    raw_cropped, reference = apply_reference(raw_cropped, eeg_settings, file_path)
    eeg_notes.insert(1, reference.sentence)
    eeg_record['reference'] = reference.as_json()
    # EEG has no active shielding: the report shows the montage and reference.
    return raw_cropped, reference, ''.join(f'<p>{note}</p>' for note in eeg_notes)


def _channels_analyzed(raw_cropped, meg_system: str, system: str, reference):
    """The channels as analyzed (a bipolar reference makes its pairs the
    channels, a Laplacian leaves out the electrodes it has no value for),
    with their locations and brain areas (a cap numbered by banks, and
    bipolar pairs, have their areas by where they are): ``(channels by type,
    channel objects by type, the sentence on the areas' colors)``."""
    channels = choose_channels(raw_cropped)
    channels_objs = {key: [QC_channel(name=ch_name, type=key) for ch_name in value] for key, value in channels.items()}
    channels_objs = add_3d_ch_locations(raw_cropped, channels_objs)
    channels_objs, lobes_color_coding_str = assign_channels_properties(channels_objs, meg_system, system)
    if reference is not None and reference.applied == 'bipolar':
        channels_objs, lobes_color_coding_str = _eeg_lobes_by_position(channels_objs)
    return channels, channels_objs, lobes_color_coding_str


def _epoching_sentence(dict_epochs_mg: dict, epoching_params: dict, event_summary: dict) -> str:
    """What the report says of the epochs: fixed-length (their duration and
    overlap), none, or the events by id."""
    if dict_epochs_mg.get('epoching_mode') == 'fixed_length':
        epoching_str = (
            '<p>No stimulus channels were detected or too few events found. '
            f'The data was epoched into fixed-length segments with duration '
            f'{epoching_params["fixed_epoch_duration"]} s and overlap '
            f'{epoching_params["fixed_epoch_overlap"]} s.</p>'
        )
        epoching_str += _build_epoch_summary_html(event_summary)
        return epoching_str + '<br></br>'
    if dict_epochs_mg['mag'] is None and dict_epochs_mg['grad'] is None and dict_epochs_mg.get('eeg') is None:
        return (
            '<p>No epoching could be done in this data set: no events found. '
            'Quality measurements were only performed on the entire time series. '
            'If this was not expected, try: 1) checking the presence of a stimulus '
            'channel in the data set, 2) setting the stimulus channel explicitly in '
            'the config file, 3) setting a different event duration in the config '
            'file.</p><br></br>'
        )
    # Successful event-based epoching — show full per-ID summary
    return _build_epoch_summary_html(event_summary) + '<br></br>'


def _event_summary_derivs(dict_epochs_mg: dict, raw_filtered, stim_channel_event_counts: dict,
                          events_info: dict) -> list:
    """The EventSummary derivative: the epochs' events, their onsets, the
    data's rate, the events on each stimulus channel and the BIDS events
    table's (the plots compare them)."""
    event_summary_payload = {
        'event_summary': dict_epochs_mg.get('event_summary', {}),
        'epoch_onset_times_s': dict_epochs_mg.get('epoch_onset_times_s'),
        'sfreq': float(raw_filtered.info['sfreq']),
        'stim_channel_event_counts': stim_channel_event_counts,
        'bids_events_info': events_info,
    }
    return [QC_derivative(event_summary_payload, 'EventSummary', 'json')]


def _epochs_of_copies(epoching_params: dict, file_path: str, analysis: Analysis, spectral_path, amplitude_path):
    """The epochs, cut from the amplitude copy (low-passed and resampled),
    the copy the whole-recording STD and PtP read, their events found at the
    recording's own rate (:func:`_at_own_rate`); and what the EventSummary
    keeps of the recording's BIDS events table: ``(the copy read, the
    epochs, the events table's information)``.

    The copy is a FIF file whatever the recording was, so what load_data
    says of it describes the copy, not the recording: the recording's own
    family and notes (read from its file: active shielding, the EEG
    positions and reference) are kept by the caller."""
    raw_cropped_filtered, _copy_notes, _copy_system, _modality = load_data(amplitude_path)
    events_data = _at_own_rate(spectral_path, amplitude_path)

    dict_epochs_mg = Epoch_meg(epoching_params, data=raw_cropped_filtered, file_path=file_path,
                               events_data=events_data)
    del events_data

    # ── Build BIDS events.tsv comparison data ──────────────────────────────
    # Always attempt to read the BIDS events.tsv (even if Epoch_meg already
    # used it) so we can store per-trial-type info for the plotting module.
    events_info = bids_events_info(file_path, raw_cropped_filtered, analysis.dataset)
    return raw_cropped_filtered, dict_epochs_mg, events_info


def initial_processing(default_settings: dict, filtering_settings: dict, epoching_params: dict, file_path: str,
                       analysis: Analysis, recording: Recording, eeg_settings: dict = None,
                       drift_settings: dict = None):
    """
    Here all the initial actions needed to analyze MEG or EEG data are done:

    - read data file,
    - separate channel types (mag / grad / eeg),
    - apply EEG montage and reference if applicable,
    - crop the data if needed,
    - filter and downsample the data,
    - epoch the data.

    Parameters
    ----------
    default_settings : dict
        Dictionary with default settings for MEG QC.
    filtering_settings : dict
        Dictionary with parameters for filtering.
    epoching_params : dict
        Dictionary with parameters for epoching.
    file_path : str
        Path to the data file.
    analysis : meg_qc.outputs.Analysis
        The analysis: its folder holds the temporary copies, and the
        EventSummary names the recording's events table relative to its raw
        dataset (POSIX).
    recording : meg_qc.outputs.Recording
        The recording, as its outputs and temporary copies are named.
    eeg_settings : dict, optional
        EEG-specific settings (montage, the reference and its options). Only used when modality is EEG.
    drift_settings : dict, optional
        ``[Drift]`` (:func:`drift_settings`); drift is measured when it is
        given and ``default_settings['run_Drift']`` is True.

    Returns
    -------
    tuple
        (meg_system, dict_epochs_mg, chs_by_lobe, channels,
         spectral copy path, amplitude copy path (the "filtered" and the
         "filtered, resampled" paths of earlier versions),
         raw_cropped_path, raw_path, info_derivs, stim_deriv,
         event_summary_deriv,
         shielding_str, epoching_str, sensors_derivs, m_or_g_chosen,
         m_or_g_skipped_str, lobes_color_coding_str, resample_str,
         drift (:class:`DriftResult`), eeg_record (what the simple metrics'
         ``EEG`` block holds: the electrodes' positions and the reference;
         None for a MEG recording), steps (the simple metrics' blocks of
         :mod:`meg_qc.calculation.preparation` by key: PROJECTORS, CHPI (a
         recording with MEG channels), AMPLITUDE_CHECK))
    """

    print('___MEGqc___: ', 'Reading data from file:', file_path)

    # Only the header is read here: the data are read once, after the crop.
    raw, shielding_str, meg_system, modality = load_data(file_path)
    # The system, named as the recording itself states it: decided here,
    # from the recording's own file, before any copy is made of it.
    system = recording_system(raw.info, modality)
    # The recording's information as its file reads: its digitization, its
    # sensors and their coil types before any is retyped (CTF).
    info_file = raw.info.copy()

    # Channel types (channels.tsv, CTF) and the EEG electrodes' positions.
    raw, channels_placed, eeg_notes, placement = prepare_header_placed(raw, file_path, meg_system, eeg_settings)
    # Where everything is: landmarks, head coils, head shape, electrodes,
    # sensors and the device, each with where it came from: the electrodes
    # as placed, before a bipolar or Laplacian reference changes the channels.
    digitization_derivs = _digitization_derivs(info_file, raw.info, file_path, placement, channels_placed)
    eeg_record = ({'positions': positions_record(raw, placement)}
                  if references_eeg(meg_system, eeg_settings) else None)
    del info_file

    # Crop the data to calculate faster. The recording is read lazily, so
    # the copy is of the header only; with no crop there is no copy at all.
    tmin, tmax, whole_recording = _crop_of(raw, default_settings)
    # (An EDF of mixed rates is read now, from whole records: loading.crop_of_file.)
    raw_cropped = raw if whole_recording else crop_of_file(raw, tmin, tmax)

    stim_deriv, stim_channel_event_counts = stim_data_to_df(raw_cropped, epoching_params)

    # The data are read once, after the crop, and the EEG reference is
    # applied to them before anything reads them or a copy is made: every
    # measure reads the same referenced signal.
    raw_cropped.load_data()
    # The projectors the file holds unapplied: applied first, before every
    # measure, when [GENERAL] apply_projectors asks (none otherwise).
    steps = {'PROJECTORS': projectors(raw_cropped, default_settings.get('apply_projectors', False))}
    reference = None
    if references_eeg(meg_system, eeg_settings):
        raw_cropped, reference, shielding_str = _referenced(raw_cropped, file_path, eeg_settings, eeg_notes,
                                                            eeg_record)

    channels, channels_objs, lobes_color_coding_str = _channels_analyzed(raw_cropped, meg_system, system, reference)

    # The channel types [GENERAL] ch_types names that the recording has:
    m_or_g_chosen, m_or_g_skipped_str = check_chosen_ch_types(m_or_g_chosen=default_settings['m_or_g_chosen'],
                                                              channels_objs=channels_objs)

    # Sort channels by lobe - this will be used often for plotting
    chs_by_lobe = sort_channels_by_lobe(channels_objs)
    print('___MEGqc___: ', 'Channels sorted by lobe.')

    # A copy: when the whole recording is analyzed, filtering and resampling
    # change this recording's own info, and RawInfo describes the recording
    # as analyzed (referenced, not filtered).
    info = raw_cropped.info.copy()
    info_derivs = [QC_derivative(content=info, name='RawInfo', content_type='info', fig_order=-1)]

    # Drift: on the referenced recording before the high-pass, from the data
    # in memory (no copy).
    drift = _drift(default_settings, drift_settings, filtering_settings, channels, chs_by_lobe, raw_cropped,
                   m_or_g_chosen)

    def save(data, step):
        return save_meg_with_suffix(file_path, analysis, recording, data, final_suffix=step)

    # The unfiltered recording for ECG, EOG and head motion: a copy when
    # cropped, the recording itself (read again with the same header steps
    # and reference) when it is analyzed whole.
    if filtering_settings['apply_filtering'] is True:
        raw_cropped_path = (PreparedRecording(path=file_path, eeg_settings=eeg_settings, reference=reference,
                                              projectors=steps['PROJECTORS']['setting'])
                            if whole_recording else save(raw_cropped, "CROPPED"))

    # The cHPI coils' sines removed before the filters ([Filtering]
    # remove_chpi; head motion read the copy above, which keeps them). Then
    # filtered by kind of measure and resampled, in place; without filtering,
    # the copy of the cropped recording is the unfiltered recording too.
    steps.update(remove_chpi(raw_cropped, filtering_settings))
    raw_cropped_filtered_path, raw_cropped_filtered_resampled_path, resample_str = filter_and_resample(
        raw_cropped, filtering_settings, meg_system, save=save)
    # Each type's typical amplitude, as the STD measure reads it, against what its sensors can record.
    steps['AMPLITUDE_CHECK'] = amplitude_check(raw_cropped, channels)
    if filtering_settings['apply_filtering'] is not True:
        raw_cropped_path = raw_cropped_filtered_path

    del raw_cropped, raw
    gc.collect()

    raw_cropped_filtered, dict_epochs_mg, events_info = _epochs_of_copies(
        epoching_params, file_path, analysis, raw_cropped_filtered_path, raw_cropped_filtered_resampled_path)

    # ── Assemble EventSummary JSON derivative ──────────────────────────────
    event_summary_deriv = _event_summary_derivs(dict_epochs_mg, raw_cropped_filtered, stim_channel_event_counts,
                                                events_info)
    epoching_str = _epoching_sentence(dict_epochs_mg, epoching_params, dict_epochs_mg.get('event_summary', {}))

    resample_str = '<p>' + resample_str + '</p>'

    # Extract chs_by_lobe into a data frame
    sensors_derivs = chs_dict_to_csv(chs_by_lobe, file_name_prefix='Sensors') + digitization_derivs

    raw_path = file_path

    return (meg_system, dict_epochs_mg, chs_by_lobe, channels,
            raw_cropped_filtered_path, raw_cropped_filtered_resampled_path,
            raw_cropped_path, raw_path, info_derivs, stim_deriv,
            event_summary_deriv,
            shielding_str, epoching_str, sensors_derivs, m_or_g_chosen,
            m_or_g_skipped_str, lobes_color_coding_str, resample_str, drift, eeg_record, steps)


