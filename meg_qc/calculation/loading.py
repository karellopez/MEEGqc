"""Reading a recording: its file by format (FIF and its split parts, CTF,
the EEG formats), the header steps every reading gets in the same order
(channel types from channels.tsv, the CTF channel types, the EEG
electrodes' positions and montage), and a recording analyzed whole read
again with those steps (:class:`PreparedRecording`)."""
import glob
import os
import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

import mne
import numpy as np
import pandas as pd

from meg_qc.calculation.channel_types import apply_channel_types
from meg_qc.calculation.eeg_reference import AppliedReference, apply_reference, parse_method as parse_reference
from meg_qc.calculation.positions import place_eeg
from meg_qc.systems import family, recording_system


#: MNE's channel types MEEGqc analyzes as its EEG channels: csd is an EEG
#: channel after a Laplacian reference ([EEG] reference_method).
EEG_TYPES = {'eeg': 'eeg', 'csd': 'eeg'}


def choose_channels(raw: mne.io.Raw):
    """
    Separate channels by 'mag', 'grad', and 'eeg'.
    Done this way, because pick() or pick_types() sometimes gets wrong results, especially for CTF data.

    Parameters
    ----------
    raw : mne.io.Raw
        MEG or EEG data

    Returns
    -------
    channels : dict
        dict with ch names separated by mag, grad, and eeg

    """

    channels = {'mag': [], 'grad': [], 'eeg': []}

    # Loop over all channel indexes. EEG channels after a Laplacian reference
    # are csd channels (V/m²): MEEGqc analyzes them as its EEG channels.
    for ch_idx, ch_name in enumerate(raw.info['ch_names']):
        ch_type = EEG_TYPES.get(mne.channel_type(raw.info, ch_idx), mne.channel_type(raw.info, ch_idx))
        if ch_type in channels:
            channels[ch_type].append(ch_name)

    return channels


def change_ch_type_CTF(raw, channels):
    """
    For CTF data channels types and units need to be changed from mag to grad.

    Parameters
    ----------
    channels : dict
        dict with ch names separated by mag and grad

    Returns
    -------
    channels : dict
        dict with ch names separated by mag and grad UPDATED

    """

    # Create a copy of the channels['mag'] list to iterate over
    mag_channels_copy = channels['mag'][:]

    for ch_name in mag_channels_copy:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw.set_channel_types({ch_name: 'grad'})
        channels['grad'].append(ch_name)
        # Remove from mag list
        channels['mag'].remove(ch_name)

    print('___MEGqc___: Types of channels changed from mag to grad for CTF data.')

    return channels, raw


@dataclass(frozen=True)
class PreparedRecording:
    """A recording analyzed whole, read from its own file instead of a copy.

    Initial processing writes a cropped copy of the recording, after its
    header steps (:func:`prepare_header`) and its EEG reference, for the
    metrics that read it unfiltered (ECG, EOG, head motion). When the whole
    recording is analyzed that copy would be the recording again, so none is
    written: the metrics read the recording itself through
    :func:`load_data`, which applies the same header steps and the same
    reference (``reference``: the one worked out the first time, so the
    robust average's channels are not found again) and the file's projectors
    when ``projectors`` ([GENERAL] apply_projectors). Never a file to delete."""

    path: str
    eeg_settings: Optional[dict] = None
    reference: Optional[AppliedReference] = field(default=None, compare=False)
    projectors: bool = False


def prepare_header(raw, file_path: str, meg_system: str, eeg_settings: Optional[dict] = None):
    """The header steps every reading of a recording gets, in this order:
    channel types from channels.tsv, the CTF channel types and the EEG
    electrodes' positions (:func:`meg_qc.calculation.positions.place_eeg`:
    the recording's own, else its dataset's, else a standard montage by the
    channels' names). The EEG reference rewrites the data, so it is applied
    once they are read (:func:`meg_qc.calculation.eeg_reference.apply_reference`).

    Returns ``(raw, channels, notes)``: the recording, its channels by type
    and the texts the report shows for an EEG recording."""
    raw, channels, notes, _placement = prepare_header_placed(raw, file_path, meg_system, eeg_settings)
    return raw, channels, notes


def prepare_header_placed(raw, file_path: str, meg_system: str, eeg_settings: Optional[dict] = None):
    """:func:`prepare_header` and where an EEG recording's electrodes came
    from: ``(raw, channels, notes, placement)``, the placement a
    :class:`meg_qc.calculation.positions.Placement` (None for a MEG
    recording, whose sensors are placed by its own file)."""
    # This must happen before choose_channels() so that non-EEG channels
    # (EOG, EMG, ECG, MISC) are not misclassified as EEG by MNE.
    raw, bids_correction_str = _apply_bids_channel_types(raw, file_path)
    channels = choose_channels(raw)
    if meg_system == 'CTF':  # ONLY FOR CTF: axial gradiometers typed as such.
        channels, raw = change_ch_type_CTF(raw, channels)
    notes = []
    placement = None
    if meg_system == 'EEG' and eeg_settings:
        raw, placement = place_eeg(raw, file_path, eeg_settings, apply_eeg_montage)
        notes.append(placement.sentence)
        if bids_correction_str:
            notes.append(bids_correction_str)
        # Again: the montage may have renamed channels.
        channels = choose_channels(raw)
    return raw, channels, notes, placement


def references_eeg(meg_system: str, eeg_settings: Optional[dict]) -> bool:
    """True when an EEG reference step runs on the recording (an EEG
    recording with EEG settings; ``none`` too: it says what was kept)."""
    return meg_system == 'EEG' and bool(eeg_settings)


def _load_prepared(source: PreparedRecording, preload: bool):
    raw, shielding_str, meg_system, modality = load_data(source.path, preload=preload)
    raw, _channels, _notes = prepare_header(raw, source.path, meg_system, source.eeg_settings)
    if source.projectors:
        raw.apply_proj(verbose=False)
    if references_eeg(meg_system, source.eeg_settings):
        method, _named = parse_reference(source.eeg_settings.get('reference_method'))
        if method != 'none':
            raw.load_data()
        raw, _ref = apply_reference(raw, source.eeg_settings, source.path, known=source.reference)
    return raw, shielding_str, meg_system, modality


def first_split_part(path: str) -> str:
    """Return the first available FIF split created by MNE (reading a
    recording, or finding the first part MNE saved of a copy).

    Large FIF files may be written in numbered chunks ("-1.fif", "-2.fif",
    etc.) or with BIDS-style split labels ("split-01"). When the requested
    path points to the unsuffixed name (or to a missing chunk), try to find
    the lowest-index split part so reading succeeds without manual cleanup.
    """

    if os.path.isfile(path):
        return path

    base_dir = os.path.dirname(path) or '.'
    filename = os.path.basename(path)
    name, ext = os.path.splitext(filename)

    if ext.lower() != '.fif':
        return path

    candidates = glob.glob(os.path.join(base_dir, f"{name}*{ext}"))

    split_candidates = []
    for candidate in candidates:
        cand_base = os.path.basename(candidate)
        split_match = re.search(r'split-(\d+)', cand_base)
        numbered_match = re.search(r'-(\d+)\.fif$', cand_base)

        if split_match:
            split_candidates.append((int(split_match.group(1)), candidate))
        elif numbered_match:
            split_candidates.append((int(numbered_match.group(1)), candidate))

    if split_candidates:
        split_candidates.sort(key=lambda x: x[0])
        return split_candidates[0][1]

    return path


#: What the report says of a FIF recording made with MEGIN's internal active
#: shielding (MNE reads it only with ``allow_maxshield``).
MAXSHIELD_NOTE = ('<p>This FIF file contains Internal Active Shielding data. Quality measurements calculated on this '
                  'data should not be compared to the measurements calculated on the data without active shielding, '
                  'since in the current case environmental noise reduction was already partially performed by '
                  'shielding, which normally should not be done before assessing the quality.</p>')


def _ctf_unreadable(file_path: str, exc: Exception) -> str:
    """Why the CTF recording ``file_path`` cannot be read: its header file
    (``.res4``) ends before what it declares."""
    name = os.path.basename(file_path.rstrip('/\\'))
    res4 = os.path.join(file_path, name[:-3] + '.res4')
    size = f' ({os.path.getsize(res4):,} bytes)' if os.path.isfile(res4) else ''
    return (f'The CTF recording {name} cannot be read: its header file {os.path.basename(res4)}{size} ends before '
            f'what it declares (MNE: {type(exc).__name__}: {exc}). The file is very likely incomplete (cut short '
            'when it was copied); the recording is left out.')


def _read_ctf(file_path: str, preload: bool):
    """MNE's reading of the CTF recording (``.ds`` folder) ``file_path``.

    MNE walks the CTF system-clock channel to decide how many samples are
    valid and gives up on the whole recording if that channel is zero from
    the first sample, even when the .meg4 exactly matches the geometry
    declared in the .res4: read again ignoring the clock, as the FIF branch
    reads again for MaxShield. A header MNE reads past the end of (ds_MNI
    MPN0000002: two res4 files of 786,432 and 1,277,952 bytes, where a
    complete one of that system is about 3.2 MB) is an OSError that says so
    (:func:`_ctf_unreadable`), and the recording is left out as any file
    that cannot be read."""
    try:
        try:
            return mne.io.read_raw_ctf(file_path, preload=preload, verbose='ERROR')
        except (OSError, RuntimeError) as ctf_exc:
            print(f"___MEGqc___: CTF read failed ({ctf_exc}); retrying with system_clock='ignore'...")
            return mne.io.read_raw_ctf(file_path, preload=preload, system_clock='ignore', verbose='ERROR')
    except IndexError as exc:
        raise OSError(_ctf_unreadable(file_path, exc)) from exc


def _has_meg_channels(raw) -> bool:
    """Whether ``raw`` has a magnetometer or a gradiometer."""
    return any(mne.channel_type(raw.info, idx) in ('mag', 'grad') for idx in range(len(raw.info['ch_names'])))


def _modality_checked(raw, file_path: str, kind: str) -> str:
    """The modality of a CTF or FIF recording (``kind``: what the log calls
    the file): the BIDS suffix is the primary modality classifier, so a file
    named ``*_eeg.fif`` or ``*_eeg.ds`` is an independent EEG recording and a
    ``*_meg`` one is MEG (even when it carries a few EEG electrodes), unless
    it has literally no magnetometer or gradiometer (a safeguard for an
    extremely rare edge case)."""
    suffix_is_eeg = '_eeg.' in os.path.basename(file_path).lower()
    modality = 'eeg' if suffix_is_eeg else 'meg'
    if modality == 'meg' and not _has_meg_channels(raw):
        modality = 'eeg'
        print(f'___MEGqc___: {kind} has suffix _meg but contains no MEG channels: '
              'reclassifying as independent EEG recording (safeguard).')
    if suffix_is_eeg:
        print(f'___MEGqc___: {kind} classified as independent EEG recording (BIDS suffix _eeg).')
    return modality


def _load_ctf(file_path: str, preload: bool):
    """A CTF data directory: ``(raw, shielding note, modality)``."""
    print("___MEGqc___: ", "Loading CTF data...")
    raw = _read_ctf(file_path, preload)
    print(f"___MEGqc___: Recording duration: {raw.times[-1] / 60:.2f} min")
    return raw, '', _modality_checked(raw, file_path, 'CTF .ds file')


def _read_fif_parts(file_path: str, **kwargs):
    """MNE's reading of the FIF recording ``file_path`` (its first split part
    when the path names none), saying its parts and its duration."""
    resolved_path = first_split_part(file_path)
    if resolved_path != file_path:
        print(f"___MEGqc___: Using split FIF part: {resolved_path}")
    raw = mne.io.read_raw_fif(resolved_path, on_split_missing='ignore', verbose='ERROR', **kwargs)
    splits_detected = len(raw._raw_extras)
    if splits_detected > 1:
        print(f"___MEGqc___: Split FIF detected with {splits_detected} parts; MNE has merged the splits.")
    print(f"___MEGqc___: Recording duration: {raw.times[-1] / 60:.2f} min")
    return raw


def _load_fif(file_path: str):
    """A FIF file (read lazily): ``(raw, shielding note, modality)``. A file
    MNE reads only with ``allow_maxshield`` (internal active shielding) is
    read so, and the note says it (:data:`MAXSHIELD_NOTE`)."""
    print("___MEGqc___: ", "Loading FIF data...")
    try:
        raw, shielding_str = _read_fif_parts(file_path), ''
    except Exception:
        raw, shielding_str = _read_fif_parts(file_path, allow_maxshield=True), MAXSHIELD_NOTE
    return raw, shielding_str, _modality_checked(raw, file_path, 'FIF file')


#: The EEG formats by extension: what the log calls each, MNE's reader, and
#: whether the recording is a folder (EGI's MFF).
_EEG_FORMATS = (('.edf', 'EDF', 'read_raw_edf', False), ('.bdf', 'BDF', 'read_raw_bdf', False),
                ('.vhdr', 'BrainVision', 'read_raw_brainvision', False), ('.set', 'EEGLAB', 'read_raw_eeglab', False),
                ('.mff', 'EGI/MFF', 'read_raw_egi', True), ('.cnt', 'Neuroscan CNT', 'read_raw_cnt', False))


def _load_eeg(file_path: str, preload: bool):
    """An EEG format's file (:data:`_EEG_FORMATS`), its raw; None for a file
    of none of them."""
    fp_lower = file_path.lower()
    for extension, name, reader, folder in _EEG_FORMATS:
        if fp_lower.endswith(extension) and (not folder or os.path.isdir(file_path)):
            print(f"___MEGqc___: Loading {name} data...")
            return getattr(mne.io, reader)(file_path, preload=preload, verbose='ERROR')
    return None


def _load_by_format(file_path: str, preload: bool):
    """The recording ``file_path`` read by its format: ``(raw, shielding
    note, modality)``; a ValueError for a format MEEGqc does not read."""
    if os.path.isdir(file_path) and file_path.endswith('.ds'):
        return _load_ctf(file_path, preload)
    if file_path.endswith('.fif'):
        return _load_fif(file_path)
    raw = _load_eeg(file_path, preload)
    if raw is None:
        raise ValueError(
            f"Unsupported file format or file does not exist: {file_path}. "
            "Supported formats: .fif, .ds (CTF), .edf, .bdf, .vhdr, .set, .mff, .cnt")
    return raw, '', 'eeg'


def load_data(file_path, preload: bool = False):
    """
    Load MEG or EEG data from a file.

    Parameters
    ----------
    file_path : str or PreparedRecording
        Path to the data file (FIF, CTF .ds, EDF, BDF, BrainVision, EEGLAB, EGI,
        Neuroscan), or a :class:`PreparedRecording`: the recording itself with
        the header steps of initial processing applied again.
    preload : bool
        Read the data into memory now. By default only the header is read and
        the data are read when used, whatever the format (they used to be
        read at once for every format but FIF, which made the copies in
        initial processing copy the data: 2.6 times a CTF recording's size).

    Returns
    -------
    raw : mne.io.Raw
        Loaded data.
    shielding_str : str
        String with information about active shielding (empty for EEG).
    meg_system : str
        The system's family (:func:`meg_qc.systems.family`): 'Triux' (MEGIN),
        'CTF', 'EEG' or 'OTHER', decided from the recording's coils, never
        from its file's format (a CTF recording stored as FIF is 'CTF').
    modality : str
        'meg' or 'eeg', from the BIDS suffix (a ``_meg`` file without MEG
        channels is EEG).

    """
    if isinstance(file_path, PreparedRecording):
        return _load_prepared(file_path, preload)

    raw, shielding_str, modality = _load_by_format(file_path, preload)
    if modality == 'eeg':
        print(f"___MEGqc___: Recording duration: {raw.times[-1] / 60:.2f} min")

    # The family from the recording's coils, whatever its format.
    return raw, shielding_str, family(recording_system(raw.info, modality)), modality


def _apply_bids_channel_types(raw, file_path):
    """Read the companion BIDS ``*_channels.tsv`` and correct channel types.

    Many EEG recordings contain non-EEG channels (EOG, EMG, ECG, MISC) that
    MNE may auto-detect as EEG.  The BIDS ``channels.tsv`` sidecar explicitly
    labels each channel, so we use it to set the correct types in the raw
    object *before* any downstream channel separation.

    Parameters
    ----------
    raw : mne.io.Raw
        Loaded raw data (modified in-place).
    file_path : str
        Path to the data file.  The function derives the ``*_channels.tsv``
        path by replacing the file extension and suffix.

    Returns
    -------
    raw : mne.io.Raw
        Data with corrected channel types.
    correction_str : str
        Description of corrections applied (empty if none).
    """
    import re as _re

    correction_str = ''

    # Derive channels.tsv path from data file path
    # BIDS pattern: sub-XX_task-YY_..._eeg.edf  →  sub-XX_task-YY_..._channels.tsv
    base_dir = os.path.dirname(file_path)
    base_name = os.path.basename(file_path)

    # Remove extension
    name_no_ext = os.path.splitext(base_name)[0]
    # Remove suffix (_eeg, _meg, etc.) — last _word segment
    name_no_suffix = _re.sub(r'_[a-zA-Z]+$', '', name_no_ext)
    channels_tsv_path = os.path.join(base_dir, name_no_suffix + '_channels.tsv')

    if not os.path.isfile(channels_tsv_path):
        print(f'___MEGqc___: No channels.tsv found at {channels_tsv_path}; skipping channel type correction.')
        return raw, correction_str

    try:
        channels_df = pd.read_csv(channels_tsv_path, sep='\t')
    except Exception as exc:
        print(f'___MEGqc___: Could not read channels.tsv: {exc}')
        return raw, correction_str

    if 'name' not in channels_df.columns or 'type' not in channels_df.columns:
        print('___MEGqc___: channels.tsv missing required columns (name, type); skipping.')
        return raw, correction_str

    # The types channels.tsv gives (a channel it types n/a by its name, when
    # the file types it EEG: meg_qc.calculation.channel_types).
    return raw, apply_channel_types(raw, channels_df)


def _strip_eeg_reference_suffix(name):
    """Strip common EEG reference suffixes from a channel name.

    Referential montage recordings often name channels as ``Fp1-M2``,
    ``F3-A1``, ``C3-Ref`` etc.  Standard montages only contain the
    electrode name (``Fp1``, ``F3``, ``C3``).  This helper removes the
    reference part so that montage matching succeeds.

    Returns the stripped name, or the original if no known suffix is found.
    """
    import re
    return re.sub(r'[-_](?:M[12]|A[12]|Ref|LE|RE|AVG|REF|ref|le|re|avg)$', '', name, flags=re.IGNORECASE)


#: The montages ``montage = auto`` tries, in order.
_AUTO_MONTAGES = ('colin27_1005', 'colin27_1020')


def _standard_montage(name: str):
    """MNE's standard montage ``name`` and what MNE said of the name, as a
    sentence to add (empty when it said nothing): a name MNE renamed
    (standard_1020 is colin27_1020 since MNE 1.13) is read as MNE reads it,
    and its warning is said, not lost."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        montage = mne.channels.make_standard_montage(name)
    said = ' '.join(str(w.message) for w in caught if issubclass(w.category, (FutureWarning, DeprecationWarning)))
    return montage, (f' (MNE: "{said}")' if said else '')


def _matched(names, montage) -> set:
    """The channel names ``montage`` places, matched ignoring case as MNE's
    ``set_montage(match_case=False)`` matches them (no montage MNE ships has
    two names equal but for case)."""
    known = {name.lower() for name in montage.ch_names}
    return {name for name in names if name.lower() in known}


def _unmatched(names, matched) -> str:
    """The channels a montage left without a position, as the montage
    sentence names them ("" when none)."""
    left = [name for name in names if name not in matched]
    if not left:
        return ''
    shown = ', '.join(left[:10]) + (f' and {len(left) - 10} more' if len(left) > 10 else '')
    return f'; without a position: {shown}'


def _set_montage(raw, montage) -> None:
    """``montage`` set on ``raw``, channel names matched ignoring case, MNE's
    warnings about channels it does not place left unsaid."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw.set_montage(montage, on_missing='warn', match_case=False)


def _stripped_names(eeg_ch_names) -> dict:
    """The EEG channels whose names carry a reference suffix (``Fp1-M2``),
    each with its name without it (:func:`_strip_eeg_reference_suffix`)."""
    stripped_map = {}  # old_name → new_name  (only if actually changed)
    for ch in eeg_ch_names:
        stripped = _strip_eeg_reference_suffix(ch)
        if stripped != ch:
            stripped_map[ch] = stripped
    return stripped_map


def _auto_montage_as_named(raw, eeg_ch_names):
    """Pass 1 of ``montage = auto``: the first of :data:`_AUTO_MONTAGES`
    that places at least half the channels by their names, set; its
    sentence, None when none does."""
    for candidate in _AUTO_MONTAGES:
        try:
            montage = mne.channels.make_standard_montage(candidate)
            overlap = _matched(eeg_ch_names, montage)
            if len(overlap) >= len(eeg_ch_names) * 0.5:  # 50% match threshold
                _set_montage(raw, montage)
                montage_str = (f'Auto-detected montage: {candidate} '
                               f'({len(overlap)}/{len(eeg_ch_names)} channels matched'
                               f'{_unmatched(eeg_ch_names, overlap)})')
                print(f'___MEGqc___: {montage_str}')
                return montage_str
        except Exception:
            continue
    return None


def _auto_montage_stripped(raw, eeg_ch_names):
    """Pass 2 of ``montage = auto``: the channels renamed without their
    reference suffixes (``Fp1-M2`` to ``Fp1``) when a montage then places at
    least half of them, and that montage set; its sentence, None when none
    does (the channels then keep their names)."""
    stripped_map = _stripped_names(eeg_ch_names)
    if not stripped_map:
        return None
    print(f'___MEGqc___: Attempting montage match after stripping '
          f'reference suffixes from {len(stripped_map)} channel(s): '
          f'{list(stripped_map.items())[:5]}...')
    stripped_names = [stripped_map.get(ch, ch) for ch in eeg_ch_names]

    for candidate in _AUTO_MONTAGES:
        try:
            montage = mne.channels.make_standard_montage(candidate)
            overlap = _matched(stripped_names, montage)
            if len(overlap) >= len(eeg_ch_names) * 0.5:
                # Rename channels in the raw object
                raw.rename_channels(stripped_map)
                _set_montage(raw, montage)
                montage_str = (
                    f'Auto-detected montage: {candidate} '
                    f'({len(overlap)}/{len(eeg_ch_names)} channels matched '
                    f'after stripping reference suffixes from '
                    f'{len(stripped_map)} channel(s){_unmatched(stripped_names, overlap)})')
                print(f'___MEGqc___: {montage_str}')
                return montage_str
        except Exception:
            continue
    return None


def _auto_montage(raw, eeg_ch_names) -> str:
    """``montage = auto``: the montage the channels' names match (as they
    are, else without their reference suffixes), set; its sentence."""
    montage_str = _auto_montage_as_named(raw, eeg_ch_names)
    if montage_str is None:
        montage_str = _auto_montage_stripped(raw, eeg_ch_names)
    if montage_str is None:
        montage_str = ('Could not auto-detect EEG montage from channel names. '
                       'Topomaps may not be available.')
        print(f'___MEGqc___: WARNING: {montage_str}')
    return montage_str


def _named_montage(raw, eeg_ch_names, montage_name: str) -> str:
    """The montage the settings name, set; when that fails, set again on the
    channels renamed without their reference suffixes. Its sentence."""
    try:
        montage, mne_said = _standard_montage(montage_name)
        _set_montage(raw, montage)
        montage_str = f'Applied montage: {montage_name}' + mne_said
        print(f'___MEGqc___: {montage_str}')
    except Exception as e:
        # If explicit montage fails, try stripping reference suffixes
        eeg_ch_stripped = _stripped_names(eeg_ch_names)
        if eeg_ch_stripped:
            try:
                raw.rename_channels(eeg_ch_stripped)
                _set_montage(raw, montage)
                montage_str = (f'Applied montage: {montage_name} '
                               f'(after stripping reference suffixes from '
                               f'{len(eeg_ch_stripped)} channel(s))')
                print(f'___MEGqc___: {montage_str}')
                return montage_str
            except Exception as e2:
                montage_str = f'Failed to apply montage {montage_name}: {e2}'
                print(f'___MEGqc___: WARNING: {montage_str}')
        else:
            montage_str = f'Failed to apply montage {montage_name}: {e}'
            print(f'___MEGqc___: WARNING: {montage_str}')
    return montage_str


def apply_eeg_montage(raw, eeg_settings):
    """
    Detect and apply a standard EEG montage for topomap plotting.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw EEG data.
    eeg_settings : dict
        Settings from config: {'montage': 'auto'|'standard_1020'|..., ...}

    Returns
    -------
    raw : mne.io.Raw
        Data with montage applied (in-place).
    montage_str : str
        Description of montage applied.
    """
    montage_name = eeg_settings.get('montage', 'auto')

    # Collect EEG channel names
    eeg_ch_names = [ch for idx, ch in enumerate(raw.ch_names)
                    if mne.channel_type(raw.info, idx) == 'eeg']

    if not eeg_ch_names:
        return raw, 'No EEG channels found: montage not applied.'

    if montage_name == 'auto':
        # MNE 1.13 names the 10-05 and 10-20 montages colin27_1005 and
        # colin27_1020: the positions of standard_1005 and standard_1020,
        # names it deprecates. standard_1010, tried before as well, was never
        # one of MNE's montages.
        return raw, _auto_montage(raw, eeg_ch_names)
    return raw, _named_montage(raw, eeg_ch_names, montage_name)


# --- spans of a recording whose channels have different rates (C3.8) ------------------------------------------

#: Seconds read beyond each end of a span of such a recording (in whole data records), cut off again: MNE
#: upsamples the slower channels of each read with an FFT, whose first and last samples ring (ds_007181:
#: 0.18 of a channel's STD at a read's ends, 0.0002 with two records more).
MIXED_RATE_MARGIN_SECONDS = 5.0
#: MNE's note on every read of part of such a recording ("Loading an EDF with mixed sampling frequencies and
#: preload=False will result in edge artifacts"): the reads below fall on whole records with a margin.
MIXED_RATE_NOTE = 'Loading an EDF with mixed sampling frequencies and preload=False'


def record_samples(raw) -> Optional[int]:
    """The samples (at the recording's rate) of one data record of an EDF,
    BDF or GDF recording read lazily some of whose channels have a lower rate
    than the recording's; None for any other recording.

    MNE upsamples those channels in each read, and a read that does not start
    and end at a record places their samples wrongly: ds_007181's 120 s crop
    (122,881 samples, part of a 121st record) held 121 s of its 256 Hz EEG
    squeezed into 120 s, 0.98 s late at its end (its PSD stretched by 0.8 %)."""
    extras = (getattr(raw, '_raw_extras', None) or [{}])[0]
    if raw.preload or not {'n_samps', 'max_samp', 'sel'} <= set(extras):
        return None
    per_record = int(extras['max_samp'])
    slower = np.asarray(extras['n_samps'])[np.asarray(extras['sel'])] != per_record
    return per_record if slower.any() else None


def _whole_records(raw, start: int, stop: int, per_record: int) -> tuple:
    """``(first, stop)``, samples of ``raw`` (from its first sample): the
    records holding ``start`` to ``stop`` (excluded), with
    :data:`MIXED_RATE_MARGIN_SECONDS` of records more on each side, within
    the data (the file's records count from its first sample)."""
    margin = int(np.ceil(MIXED_RATE_MARGIN_SECONDS * raw.info['sfreq'] / per_record)) * per_record
    absolute = raw.first_samp
    first = max(absolute, (absolute + start) // per_record * per_record - margin)
    last = min(absolute + raw.n_times, -(-(absolute + stop) // per_record) * per_record + margin)
    return first - absolute, last - absolute


@contextmanager
def _reading_whole_records():
    """A read of whole records with a margin (:func:`_whole_records`): MNE's
    note of edge artifacts is about the ends of a read, which lie in the
    margin cut off, so that note is not wanted."""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=MIXED_RATE_NOTE, category=RuntimeWarning)
        yield


def read_span(raw, picks, start: int, stop: int):
    """``raw.get_data(picks=picks, start=start, stop=stop)``; for a recording
    whose slower channels MNE upsamples per read (:func:`record_samples`),
    read from whole records with a margin (:func:`_whole_records`) and cut,
    so those channels are as MNE gives them read whole."""
    per_record = record_samples(raw)
    if per_record is None:
        return raw.get_data(picks=picks, start=start, stop=stop)
    first, last = _whole_records(raw, start, stop, per_record)
    with _reading_whole_records():
        return raw.get_data(picks=picks, start=first, stop=last)[:, start - first:stop - first]


def crop_of_file(raw, tmin: float, tmax: float):
    """``raw.copy().crop(tmin=tmin, tmax=tmax)``, read lazily as ``raw`` is;
    for a recording whose slower channels MNE upsamples per read
    (:func:`record_samples`), loaded from whole records with a margin
    (:func:`_whole_records`) and cut to the same samples in memory."""
    out = raw.copy().crop(tmin=tmin, tmax=tmax)
    per_record = record_samples(raw)
    if per_record is None:
        return out
    start = out.first_samp - raw.first_samp
    first, last = _whole_records(raw, start, start + out.n_times, per_record)
    wide = raw.copy().crop(tmin=raw.times[first], tmax=raw.times[last - 1])
    with _reading_whole_records():
        wide.load_data()
    return wide.crop(tmin=wide.times[start - first], tmax=wide.times[start - first + out.n_times - 1])
