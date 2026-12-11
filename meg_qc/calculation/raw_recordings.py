"""The recordings of a raw dataset MEEGqc computes: every subject's MEG and
EEG files by their BIDS suffix (one query and one walk of the dataset for
all subjects, :func:`list_raw_recordings`), one subject's
(:func:`get_files_list`), and the subjects a run asks for
(:func:`check_sub_list`)."""
import fnmatch
import glob
import os
import re
import dataclasses
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union


@dataclasses.dataclass(frozen=True)
class RawRecordings:
    """The recording files of a raw dataset, listed ONCE for all its subjects
    (:func:`list_raw_recordings`); :func:`get_files_list` picks one subject's.
    Paths are absolute, as ancpbids gives them, each list sorted."""

    #: The dataset's folder (the EEG fallback below searches it).
    dataset_path: str
    #: Whether the dataset holds FIF files, CTF ``.ds`` folders (anywhere,
    #: outside ``derivatives`` and hidden folders).
    has_fif: bool
    has_ctf: bool
    #: Per subject label: every file whose BIDS suffix is ``meg`` / ``eeg``.
    meg: Dict[str, Tuple[str, ...]]
    eeg: Dict[str, Tuple[str, ...]]
    #: Per subject label: its ``.fif`` files with suffix ``meg``, and the
    #: ``.ds`` folders holding its files with suffix ``meg``.
    fif: Dict[str, Tuple[str, ...]]
    ctf: Dict[str, Tuple[str, ...]]


def _formats_in(dataset_path: str) -> Tuple[bool, bool]:
    """Whether the dataset holds FIF files and CTF ``.ds`` folders: one walk."""
    has_fif = False
    has_ctf = False
    for root, dirs, files in os.walk(dataset_path):
        # Exclude the 'derivatives' folder — our own FIF derivatives could
        # otherwise confuse CTF datasets.  Hidden folders are excluded too:
        # a datalad/git-annex clone keeps the raw objects under
        # .git/annex/objects/ with their original extension, so a pure CTF
        # dataset would otherwise look like it also contained FIF files.
        dirs[:] = [d for d in dirs
                   if d != 'derivatives' and not d.startswith('.')]
        if any(file.endswith('.fif') for file in files):
            has_fif = True
        if any(d.endswith('.ds') for d in dirs):
            has_ctf = True
    return has_fif, has_ctf


def _subject_of(artifact) -> Optional[str]:
    """The label of an ancpbids artifact's ``sub`` entity, or None. ancpbids
    0.4 holds an artifact's entities as a dict, 0.3 as a list of entity
    objects (the first ``sub`` one counts)."""
    entities = artifact.entities or {}
    if isinstance(entities, dict):
        value = entities.get('sub')
    else:
        value = next((e.value for e in entities if e.key == 'sub'), None)
    return None if value is None else str(value)


def list_raw_recordings(dataset_path: str, dataset) -> RawRecordings:
    """Every subject's recording files in the raw ``dataset`` (ancpbids),
    found by their BIDS suffix: one query and one walk of the dataset for
    all subjects. (Up to 2.2 step 5 each subject took four queries and a
    walk of the whole dataset: on 720 recordings 43.5 s before the first
    one was computed.)"""
    has_fif, has_ctf = _formats_in(dataset_path)
    meg, eeg, fif, ctf = (defaultdict(list) for _ in range(4))
    for artifact in dataset.query(suffix=['meg', 'eeg'], return_type='object', scope='raw') or []:
        # A file belongs to the subject its sub entity names (what a query
        # with subj= matched); a file with none belongs to no subject.
        subject = _subject_of(artifact)
        if subject is None:
            continue
        path = artifact.get_absolute_path()
        if fnmatch.fnmatch(str(artifact.suffix), 'meg'):
            meg[subject].append(path)
            if fnmatch.fnmatch(str(artifact.extension), '.fif'):
                fif[subject].append(path)
            folder = artifact.get_parent().get_absolute_path()
            if folder.endswith('.ds'):
                ctf[subject].append(folder)
        if fnmatch.fnmatch(str(artifact.suffix), 'eeg'):
            eeg[subject].append(path)

    def frozen(lists, unique=False):
        return {s: tuple(sorted(set(v) if unique else v)) for s, v in lists.items()}

    return RawRecordings(dataset_path=dataset_path, has_fif=has_fif, has_ctf=has_ctf, meg=frozen(meg),
                         eeg=frozen(eeg), fif=frozen(fif), ctf=frozen(ctf, unique=True))


#: The EEG formats the glob fallback of :func:`get_files_list` looks for, in
#: this order: BIDS's own order of its EEG formats (European data format,
#: BrainVision, EEGLAB, Biosemi), then Neuroscan. A stated order, never a
#: set's: with two formats, which file a subject gets followed the hash seed.
EEG_FALLBACK_ORDER = ('.edf', '.vhdr', '.set', '.bdf', '.cnt')


def eeg_files_by_glob(dataset_path: str, sid: str) -> List[str]:
    """The EEG data files of subject ``sid`` found by name when ancpbids
    found none: those of the first format of :data:`EEG_FALLBACK_ORDER` the
    subject has (its ``eeg`` folder, then its sessions'), sorted."""
    for ext in EEG_FALLBACK_ORDER:
        for folder in ('eeg', os.path.join('ses-*', 'eeg')):
            found = sorted(glob.glob(os.path.join(dataset_path, f'sub-{sid}', folder, f'*_eeg{ext}')))
            if found:
                return found
    return []


def _modalities_resolved(has_meg: bool, has_eeg: bool, m_or_g_chosen) -> Tuple[bool, bool]:
    """Which modalities of a subject holding both MEG and EEG files are
    computed: those the channel types chosen ask for (``m_or_g_chosen``),
    MEG when they name neither (said)."""
    _user_wants_eeg = False
    _user_wants_meg = False
    if m_or_g_chosen:
        _user_wants_eeg = 'eeg' in m_or_g_chosen
        _user_wants_meg = any(t in m_or_g_chosen for t in ('mag', 'grad'))
    if not (has_meg and has_eeg):
        return has_meg, has_eeg
    if _user_wants_eeg and _user_wants_meg:
        print('___MEGqc___: Multimodal dataset detected (MEG + EEG). '
              '[GENERAL] ch_types names both MEG and EEG channels: processing all files.')
        return has_meg, has_eeg
    if _user_wants_eeg:
        print('___MEGqc___: Multimodal dataset detected (MEG + EEG). '
              '[GENERAL] ch_types names EEG channels: processing EEG files only.')
        return False, has_eeg
    if _user_wants_meg:
        print('___MEGqc___: Multimodal dataset detected (MEG + EEG). '
              '[GENERAL] ch_types names MEG channels: processing MEG files only.')
        return has_meg, False
    # Unspecified — default to MEG (legacy behavior)
    print('___MEGqc___: Multimodal dataset detected (MEG + EEG). '
          'Defaulting to MEG files. Set [GENERAL] ch_types = eeg in the settings file '
          'to process EEG instead.')
    return has_meg, False


def _meg_files(sid: str, recordings: RawRecordings) -> List[str]:
    """The subject's MEG recordings: its CTF ``.ds`` folders and its FIF
    files (both, when the dataset mixes them: each is read by its own
    reader)."""
    files = []
    if recordings.has_ctf:
        # CTF: the data files are directories ending in .ds.
        files += recordings.ctf.get(sid, ())
    if recordings.has_fif or not recordings.has_ctf:
        # FIF (or any other non-CTF MEG format). Also runs alongside the
        # CTF branch above when a dataset mixes both, so neither set of
        # recordings is dropped.
        files += recordings.fif.get(sid, ())
    return files


#: The EEG data files among a subject's files with the suffix ``eeg`` (the
#: rest are sidecars: .json, .tsv, .fdt).
_EEG_DATA_EXTENSIONS = {'.edf', '.bdf', '.vhdr', '.set', '.cnt', '.mff', '.fif'}


def _eeg_files(sid: str, recordings: RawRecordings) -> List[str]:
    """The subject's EEG data files: every file with the BIDS suffix ``eeg``,
    whatever its extension, but sidecars; found by name when ancpbids found
    none (:func:`eeg_files_by_glob`)."""
    eeg_files = recordings.eeg.get(sid, ())
    eeg_data_files = [f for f in eeg_files
                      if os.path.splitext(f)[1].lower() in _EEG_DATA_EXTENSIONS]
    if eeg_data_files:
        detected_ext = os.path.splitext(eeg_data_files[0])[1].lower()
        print(f'___MEGqc___: EEG modality detected via BIDS suffix '
              f'(extension: {detected_ext}, {len(eeg_data_files)} file(s))')
        return eeg_data_files
    print('___MEGqc___: ancpbids returned no EEG data files; using glob fallback...')
    return eeg_files_by_glob(recordings.dataset_path, sid)


def _first_split_only(list_of_files: List[str]) -> List[str]:
    """Each recording once: of its BIDS split parts (``_split-01``,
    ``_split-02``) the first path met, which MNE reads with the others."""
    # Some recordings are stored as BIDS splits (e.g., ``_split-01`` and
    # ``_split-02``). MNE stitches them automatically when reading the first
    # part, so we must ignore the later chunks to avoid treating them as
    # separate recordings. We keep only the first path encountered for each
    # base recording; its outputs are named without ``split``, as one
    # recording (MEEGQC_NEXT_ROUND_PLAN 14e; up to 1.2.0 they kept the
    # ``split-01`` of its name).
    filtered_files = []
    seen_recordings = set()

    for file_path in list_of_files:
        base_name = os.path.basename(file_path)
        base_root, _ = os.path.splitext(base_name)
        normalized_root = re.sub(r"_split-\d+", "", base_root)

        if normalized_root in seen_recordings:
            continue

        seen_recordings.add(normalized_root)
        filtered_files.append(file_path)
    return filtered_files


def _without_crosstalk(list_of_files: List[str]) -> List[str]:
    """The files but the crosstalk files (a MEGIN calibration, not a
    recording), said when there are any."""
    # Find if we have crosstalk in list of files, give notification that they will be skipped:
    # read about crosstalk files here: https://bids-specification.readthedocs.io/en/stable/appendices/meg-file-formats.html
    crosstalk_files = [f for f in list_of_files if 'crosstalk' in f]
    if crosstalk_files:
        print('___MEGqc___: ', 'Crosstalk files found in the list of files. They will be skipped.')

    return [f for f in list_of_files if 'crosstalk' not in f]


def get_files_list(sid: str, recordings: RawRecordings, m_or_g_chosen: list = None) -> List[str]:
    """
    Use BIDS-compliant modality classification (via ancpbids) to discover
    MEG and EEG files for a given subject.

    The **primary modality signal** is the BIDS suffix that the dataset
    itself provides (``suffix='meg'`` for MEG recordings, ``suffix='eeg'``
    for independent EEG recordings).  This is the canonical way BIDS
    separates modalities and works regardless of the underlying file format
    (.fif, .ds, .edf, .set, …).

    Whether the dataset holds FIF or CTF (.ds) MEG, which need different
    loading, comes from one walk of the dataset (:func:`list_raw_recordings`).

    Parameters
    ----------
    sid : str
        Subject ID to get the files for.
    recordings : RawRecordings
        The dataset's recordings, listed once (:func:`list_raw_recordings`).
    m_or_g_chosen : list, optional
        Channel types chosen by the user (e.g. ['mag', 'grad'] or ['eeg']).
        Used to resolve ambiguity in multimodal datasets that contain both
        MEG and EEG files.

    Returns
    -------
    list_of_files : list
        List of paths to the data files of the subject.
    """

    # ── 1. The subject's MEG and EEG files, by BIDS suffix ───────────────
    # This is the primary modality classifier: BIDS suffix in the dataset
    # structure (e.g., sub-XX/ses-meg/meg/*_meg.fif  or
    #                     sub-XX/ses-eeg/eeg/*_eeg.set),
    # regardless of format.
    has_meg = len(recordings.meg.get(sid, ())) > 0
    has_eeg = len(recordings.eeg.get(sid, ())) > 0

    # ── 2. FIF vs CTF in the dataset ─────────────────────────────────────
    # A dataset may legitimately contain both formats (e.g. one subject
    # recorded on a Neuromag system and another on a CTF one). load_data()
    # dispatches per file by extension, so both sets are collected below
    # instead of refusing the dataset outright.
    if recordings.has_fif and recordings.has_ctf:
        print('___MEGqc___: Dataset contains both FIF and CTF recordings; '
              'collecting both (each file is read by its own reader).')

    # ── 3. Resolve multimodal ambiguity using user preference ────────────
    has_meg, has_eeg = _modalities_resolved(has_meg, has_eeg, m_or_g_chosen)

    # ── 4. Collect files from each modality ──────────────────────────────
    list_of_files = (_meg_files(sid, recordings) if has_meg else []) + (_eeg_files(sid, recordings) if has_eeg else [])

    if not list_of_files:
        raise ValueError(
            'No MEG (fif/ctf) or EEG (edf/bdf/vhdr/set/cnt) files found in the dataset.')

    # Deduplicate split FIF files so we only process the first chunk
    list_of_files = _first_split_only(list_of_files)

    return _without_crosstalk(list_of_files)


def _are_indexes(sub_list: Union[List, str]) -> bool:
    """True when ``sub_list`` is whole numbers only (indexes into the data
    set's subjects, sorted by label); 'all', a label, labels: False."""
    return not isinstance(sub_list, str) and all(isinstance(sub, int) for sub in sub_list)


def _labels_of(sub_list: Union[List, str], available: List[str]) -> List:
    """``sub_list`` as subject labels: every one of ``available`` for
    ``'all'``, a lone label in a list, indexes into ``available`` as the
    labels they pick (counted from the end when negative, as Python's
    indexes always were). An index beyond ``available`` stays as it is: a
    subject the data set lacks (it stopped the run with an IndexError)."""
    if sub_list == 'all':
        return list(available)
    if isinstance(sub_list, str):
        return [sub_list]
    if _are_indexes(sub_list):
        return [available[i] if -len(available) <= i < len(available) else i for i in sub_list]
    return list(sub_list)


def requested_subjects(sub_list: Union[List, str], available: List[str]) -> Tuple[List, List]:
    """The subjects of ``sub_list`` (``'all'``, a label, labels or indexes)
    that ``available`` (a dataset's subject labels) holds, in the order
    asked, and those it lacks (labels, or the indexes beyond its subjects)."""
    labels = _labels_of(sub_list, available)
    return [sub for sub in labels if sub in available], [sub for sub in labels if sub not in available]


#: What a run says of the requested subjects a data set lacks, asked for by
#: label (False) or by index (True; the number of its subjects in the braces).
_NOT_FOUND = {False: 'Could NOT find these subs in your data set. Check the subject IDs:',
              True: 'Could NOT find these subject indexes in your data set, which has {} subject(s):'}


def check_sub_list(sub_list: Union[List[str], str], dataset):
    """
    Check if the given subjects are in the data set.

    Parameters
    ----------
    sub_list : list or str
        List of subjects to run the QC on.
    dataset : ancpbids.Dataset
        Dataset object to work with.

    Returns
    -------
    sub_list : list or None
        Updated list of subjects to run the QC on; None, said, when the data
        set has none of them (or no subject at all).

    """

    try:
        entities = dataset.query_entities(scope='raw') or {}
    except TypeError:  # ancpbids gives None for an empty query on some platforms
        entities = {}
    available_subs = sorted(entities.get('subject', []))
    if not available_subs:
        # A dataset with no sub-* recordings used to stop the whole run with
        # KeyError: 'subject'; the caller skips the dataset and moves on.
        print('___MEGqc___: ', 'No subjects with recordings found in this data set.')
        return None
    not_found = _NOT_FOUND[_are_indexes(sub_list)].format(len(available_subs))
    sub_list, sub_list_missing = requested_subjects(sub_list, available_subs)
    if sub_list_missing:
        print('___MEGqc___: ', not_found, sub_list_missing)
    if not sub_list:
        # Not "already processed": there was nothing of them to process.
        print('___MEGqc___: ', 'None of the requested subjects is in this data set: nothing was computed for it.')
        return None
    if sub_list_missing:
        print('___MEGqc___: ', 'Requested subjects found in your data set:', sub_list,
              'Only these subjects will be processed.')

    print('___MEGqc___: ', 'Requested sub_list to process: ', sub_list)

    return sub_list
