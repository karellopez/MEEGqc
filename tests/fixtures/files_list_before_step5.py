"""The calculation's recording list as MEEGqc listed it up to roadmap 2.2
step 5 (HEAD ``4e16b2ba``, ``meg_qc_pipeline.get_files_list`` and
``ctf_workaround``, copied verbatim): four ancpbids queries and a walk of the
whole dataset per subject. The tests compare today's listing, made once for
all subjects (``list_raw_recordings`` and ``get_files_list``), with it.

Not a test module: tests/test_raw_dataset.py and
tests/realdata/test_raw_dataset_lists.py load it from its file.
"""
import glob
import os
import re


def ctf_workaround(dataset, sid):
    artifacts = dataset.query(suffix="meg", return_type="object", subj=sid, scope='raw')
    # convert to folders of found files
    folders = map(lambda a: a.get_parent().get_absolute_path(), artifacts)
    # remove duplicates
    folders = set(folders)
    # convert to liust before filtering
    folders = list(folders)

    # filter for folders which end with ".ds" (including os specific path separator)
    # folders = list(filter(lambda f: f.endswith(f"{os.sep}.ds"), folders))

    # Filter for folders which end with ".ds"
    filtered_folders = [f for f in folders if f.endswith('.ds')]

    return sorted(filtered_folders)


def get_files_list(sid: str, dataset_path: str, dataset, m_or_g_chosen: list = None):
    """
    Use BIDS-compliant modality classification (via ancpbids) to discover
    MEG and EEG files for a given subject.

    The **primary modality signal** is the BIDS suffix that the dataset
    itself provides (``suffix='meg'`` for MEG recordings, ``suffix='eeg'``
    for independent EEG recordings).  This is the canonical way BIDS
    separates modalities and works regardless of the underlying file format
    (.fif, .ds, .edf, .set, …).

    A secondary filesystem walk is still performed to distinguish FIF-based
    MEG from CTF (.ds) MEG, since they require different loading strategies.

    Parameters
    ----------
    sid : str
        Subject ID to get the files for.
    dataset_path : str
        Path to the BIDS-conform data set to run the QC on.
    dataset : ancpbids.Dataset
        Dataset object to work with.
    m_or_g_chosen : list, optional
        Channel types chosen by the user (e.g. ['mag', 'grad'] or ['eeg']).
        Used to resolve ambiguity in multimodal datasets that contain both
        MEG and EEG files.

    Returns
    -------
    list_of_files : list
        List of paths to the data files for each subject.
    entities_per_file : list
        List of entities for each file in list_of_files.
    """

    # ── 1. Determine user preference from config ─────────────────────────
    _user_wants_eeg = False
    _user_wants_meg = False
    if m_or_g_chosen:
        _user_wants_eeg = 'eeg' in m_or_g_chosen
        _user_wants_meg = any(t in m_or_g_chosen for t in ('mag', 'grad'))

    # ── 2. Query ancpbids for MEG and EEG files using BIDS suffix ────────
    # This is the primary modality classifier: BIDS suffix in the dataset
    # structure (e.g., sub-XX/ses-meg/meg/*_meg.fif  or
    #                     sub-XX/ses-eeg/eeg/*_eeg.set).
    # ancpbids returns files whose BIDS suffix matches, regardless of format.

    # MEG files (suffix='meg')
    meg_files_raw = sorted(
        list(dataset.query(suffix='meg', return_type='filename', subj=sid, scope='raw')))
    # EEG files (suffix='eeg')
    eeg_files_raw = sorted(
        list(dataset.query(suffix='eeg', return_type='filename', subj=sid, scope='raw')))

    has_meg = len(meg_files_raw) > 0
    has_eeg = len(eeg_files_raw) > 0

    # ── 3. Distinguish FIF vs CTF inside the MEG pool ────────────────────
    # We still need to know whether the MEG files are FIF or CTF because
    # CTF requires a special loading path (ctf_workaround).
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
    # A dataset may legitimately contain both formats (e.g. one subject
    # recorded on a Neuromag system and another on a CTF one). load_data()
    # dispatches per file by extension, so both sets are collected below
    # instead of refusing the dataset outright.
    if has_fif and has_ctf:
        print('___MEGqc___: Dataset contains both FIF and CTF recordings; '
              'collecting both (each file is read by its own reader).')

    # ── 4. Resolve multimodal ambiguity using user preference ────────────
    if has_meg and has_eeg:
        if _user_wants_eeg and _user_wants_meg:
            print('___MEGqc___: Multimodal dataset detected (MEG + EEG). '
                  'Config requests both MEG and EEG channels — processing all files.')
        elif _user_wants_eeg and not _user_wants_meg:
            print('___MEGqc___: Multimodal dataset detected (MEG + EEG). '
                  'Config requests EEG channels — processing EEG files only.')
            has_meg = False
        elif _user_wants_meg and not _user_wants_eeg:
            print('___MEGqc___: Multimodal dataset detected (MEG + EEG). '
                  'Config requests MEG channels — processing MEG files only.')
            has_eeg = False
        else:
            # Unspecified — default to MEG (legacy behavior)
            print('___MEGqc___: Multimodal dataset detected (MEG + EEG). '
                  'Defaulting to MEG files. Set ch_types = eeg in config '
                  'to process EEG instead.')
            has_eeg = False

    # ── 5. Collect files from each modality ──────────────────────────────
    list_of_files = []
    entities_per_file = []

    if has_meg:
        if has_ctf:
            # CTF: the data files are directories ending in .ds — use the
            # existing workaround that resolves to the .ds folder paths.
            ctf_files = ctf_workaround(dataset, sid)
            ctf_entities = dataset.query(subj=sid, suffix='meg', extension='.res4', scope='raw')
            ctf_entities = sorted(ctf_entities, key=lambda k: k['name'])
            list_of_files += ctf_files
            entities_per_file += ctf_entities
        if has_fif or not has_ctf:
            # FIF (or any other non-CTF MEG format). Also runs alongside the
            # CTF branch above when a dataset mixes both, so neither set of
            # recordings is dropped.
            meg_files = sorted(
                list(dataset.query(suffix='meg', extension='.fif',
                                   return_type='filename', subj=sid, scope='raw')))
            meg_entities = dataset.query(subj=sid, suffix='meg', extension='.fif', scope='raw')
            meg_entities = sorted(meg_entities, key=lambda k: k['name'])
            list_of_files += meg_files
            entities_per_file += meg_entities

    if has_eeg:
        # Query all files with BIDS suffix='eeg', regardless of extension.
        # ancpbids already filters by the BIDS modality folder (eeg/).
        eeg_files = sorted(
            list(dataset.query(suffix='eeg', return_type='filename', subj=sid, scope='raw')))
        eeg_entities = dataset.query(subj=sid, suffix='eeg', scope='raw')
        eeg_entities = sorted(eeg_entities, key=lambda k: k['name']) if eeg_entities else []

        # Keep only actual data files (skip sidecars like .json, .tsv, .fdt)
        _EEG_DATA_EXTENSIONS = {'.edf', '.bdf', '.vhdr', '.set', '.cnt', '.mff', '.fif'}

        # Filter files and entities independently by extension, then match
        # by filename to avoid positional misalignment when one query
        # includes companion files (.fdt, .json, etc.) that the other does not.
        eeg_data_files = [f for f in eeg_files
                          if os.path.splitext(f)[1].lower() in _EEG_DATA_EXTENSIONS]
        # Build a name→entity lookup from the entity list
        _entity_by_name = {}
        for e in eeg_entities:
            ename = e['name'] if isinstance(e, dict) else e.name
            _entity_by_name[ename] = e

        eeg_data_entities = []
        eeg_data_files_matched = []
        for f in eeg_data_files:
            fname = os.path.basename(f)
            if fname in _entity_by_name:
                eeg_data_files_matched.append(f)
                eeg_data_entities.append(_entity_by_name[fname])
            else:
                # Entity not found by exact name — create a minimal dict
                print(f'___MEGqc___: No entity match for {fname}; creating synthetic entity.')
                eeg_data_files_matched.append(f)
                eeg_data_entities.append({'name': fname})
        eeg_data_files = eeg_data_files_matched

        if eeg_data_files:
            detected_ext = os.path.splitext(eeg_data_files[0])[1].lower()
            print(f'___MEGqc___: EEG modality detected via BIDS suffix '
                  f'(extension: {detected_ext}, {len(eeg_data_files)} file(s))')
            list_of_files += eeg_data_files
            entities_per_file += eeg_data_entities
        else:
            # Fallback: ancpbids returned no data files — try glob
            _EEG_EXTENSIONS = {'.edf', '.bdf', '.vhdr', '.set', '.cnt'}
            print('___MEGqc___: ancpbids returned no EEG data files; using glob fallback...')
            eeg_glob_files = []
            for ext in _EEG_EXTENSIONS:
                for gp in [
                    os.path.join(dataset_path, f'sub-{sid}', 'eeg', f'*_eeg{ext}'),
                    os.path.join(dataset_path, f'sub-{sid}', 'ses-*', 'eeg', f'*_eeg{ext}'),
                ]:
                    eeg_glob_files = sorted(glob.glob(gp))
                    if eeg_glob_files:
                        break
                if eeg_glob_files:
                    break
            if eeg_glob_files:
                eeg_glob_entities = [{'name': os.path.basename(f)} for f in eeg_glob_files]
                list_of_files += eeg_glob_files
                entities_per_file += eeg_glob_entities

    if not list_of_files:
        raise ValueError(
            'No MEG (fif/ctf) or EEG (edf/bdf/vhdr/set/cnt) files found in the dataset.')

    # Deduplicate split FIF files so we only process the first chunk
    # -----------------------------------------------------------------
    # Some recordings are stored as BIDS splits (e.g., ``_split-01`` and
    # ``_split-02``). MNE stitches them automatically when reading the first
    # part, so we must ignore the later chunks to avoid treating them as
    # separate recordings. We keep only the first path encountered for each
    # base recording; its outputs keep the ``split-01`` of its name (the
    # MEEGqc layout's names since 1.1.1, MEEGQC_NEXT_ROUND_PLAN finding F11).
    filtered_files = []
    filtered_entities = []
    seen_recordings = set()

    for file_path, entity in zip(list_of_files, entities_per_file):
        base_name = os.path.basename(file_path)
        base_root, _ = os.path.splitext(base_name)
        normalized_root = re.sub(r"_split-\d+", "", base_root)

        if normalized_root in seen_recordings:
            continue

        seen_recordings.add(normalized_root)
        filtered_files.append(file_path)
        filtered_entities.append(entity)

    list_of_files = filtered_files
    entities_per_file = filtered_entities

    # Find if we have crosstalk in list of files and entities_per_file, give notification that they will be skipped:
    # read about crosstalk files here: https://bids-specification.readthedocs.io/en/stable/appendices/meg-file-formats.html
    crosstalk_files = [f for f in list_of_files if 'crosstalk' in f]
    if crosstalk_files:
        print('___MEGqc___: ', 'Crosstalk files found in the list of files. They will be skipped.')

    list_of_files = [f for f in list_of_files if 'crosstalk' not in f]
    entities_per_file = [e for e in entities_per_file if 'crosstalk' not in e['name']]

    # Check if the names in list_of_files and entities_per_file are the same:
    # Support both _meg. and _eeg. suffixes in the name comparison.
    if len(list_of_files) != len(entities_per_file):
        print(f'___MEGqc___: WARNING: list_of_files ({len(list_of_files)}) and '
              f'entities_per_file ({len(entities_per_file)}) have different lengths. '
              'Attempting to reconcile...')
        # Trim to the shorter list to avoid index errors
        min_len = min(len(list_of_files), len(entities_per_file))
        list_of_files = list_of_files[:min_len]
        entities_per_file = entities_per_file[:min_len]

    for i in range(len(list_of_files)):
        base_path = os.path.basename(list_of_files[i])
        ent = entities_per_file[i]
        entity_name = ent['name'] if isinstance(ent, dict) else ent.name
        # Strip modality suffix (_meg|eeg.) and extension for comparison
        file_name_in_path = re.split(r'_(?:meg|eeg)\.', base_path)[0]
        file_name_in_obj = re.split(r'_(?:meg|eeg)\.', entity_name)[0]

        if file_name_in_obj not in file_name_in_path:
            print(f'___MEGqc___: WARNING: Name mismatch at index {i}: '
                  f'file={base_path}, entity={entity_name}. '
                  'Continuing with best-effort matching.')
            # Do NOT raise — allow processing to continue

    # we can also check that final file of path in list of files is same as name in jsons

    return list_of_files, entities_per_file
