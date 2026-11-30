import os
import gc
import re
import time
import contextlib
import dataclasses
import sys
import fnmatch
import glob
import hashlib
from collections import defaultdict
from typing import Dict, List, Tuple, Union
from joblib import Parallel, delayed

import datetime as dt

from meg_qc.calculation.initial_meg_qc import (
    SUPPORTED_CH_TYPES,
    delete_temp_folder,
    get_all_config_params,
    get_internal_config_params,
    initial_processing,
    output_format_of_run,
    remove_fif_and_splits,
    settings_snapshot,
)
from meg_qc.plotting.universal_plots import QC_derivative

from meg_qc.calculation.metrics.STD_meg_qc import STD_meg_qc
from meg_qc.calculation.metrics.PSD_meg_qc import PSD_meg_qc
from meg_qc.calculation.metrics.Peaks_manual_meg_qc import PP_manual_meg_qc
# PTP auto (MNE's annotate_amplitude) has been removed from the pipeline —
# the manual PTP implementation is more reliable and better integrated.
from meg_qc.calculation.metrics.ECG_EOG_meg_qc import (ECG_meg_qc, EOG_meg_qc,)
from meg_qc.calculation.references import component_tables, prepare_references, recording_as_recorded
from meg_qc import logs as meegqc_logs
from meg_qc.derivative_description import write_column_descriptions, write_description
from meg_qc.timing import (
    Laps,
    Run,
    StageTimer,
    current_duration_format,
    end_log_with_timings,
    format_duration,
    units_from_results,
    use_duration_format,
)
from meg_qc.calculation.metrics.Head_meg_qc import HEAD_movement_meg_qc
from meg_qc.calculation.metrics.muscle_meg_qc import MUSCLE_meg_qc

from typing import Optional

from meg_qc.calculation.metrics.summary_report_GQI import generate_gqi_summary
from meg_qc.outputs import (
    Analysis,
    Recording,
    UnknownEntity,
    analysis_for,
    find,
    found_for,
    kind,
    kind_for_desc,
    newest_first,
    path_for,
    recording_from_raw,
    scan,
    select,
    write,
)
from meg_qc.outputs.kinds import IN_RECORDING_FOLDER, RECORDING_SUMMARIES, STAMP_FORMAT, TEMPORARY, fill
from meg_qc.outputs.location import (
    NON_PROFILE,
    dataset_derivatives_output,
    normalize_output_layout,
    stored_path,
    validate_literal_dataset_names,
)
from meg_qc.raw_dataset import load_raw_dataset
from meg_qc import bids_files, summaries
import meg_qc
from meg_qc.calculation.resource_budget import (
    effective_jobs, DEFAULT_EXPANSION, DEFAULT_MEM_FRACTION,
)
from meg_qc.calculation.recording_progress import RecordingProgress, recording_id


# Prompt-based policies were removed to guarantee non-blocking execution in
# CLI batch runs and GUI worker subprocesses. "stop" raises an error.
_CONFIG_POLICIES = {"provided", "latest_saved", "stop"}
_PROCESSED_SUBJECT_POLICIES = {"skip", "rerun", "stop"}


def _utc_timestamp() -> str:
    """Now in UTC as ``YYYY-MM-DDTHH:MM:SSZ`` (the format the progress and
    error records have always used; utcnow() is deprecated from Python 3.12)."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _list_used_settings_files(analysis: Analysis) -> List[str]:
    """The settings snapshots this analysis holds, newest first: by the stamp
    in their names (decision D10), not by modification time, which a copy of
    the folder changes."""
    return [str(f.path) for f in newest_first(find(analysis, "used_settings"))]


def _resolve_config_by_policy(
    default_config_file_path: str,
    analysis: Analysis,
    existing_config_policy: str = "provided",
    interactive_prompts: bool = False,
) -> Optional[str]:
    """Resolve the config file for one run according to explicit policy:
    ``provided`` the file given, ``latest_saved`` the analysis's newest
    settings snapshot (the file given when there is none), ``stop`` stops
    when the analysis holds a snapshot."""
    policy = str(existing_config_policy or "provided").strip().lower()
    if policy not in _CONFIG_POLICIES:
        raise ValueError(
            f"Invalid existing_config_policy '{existing_config_policy}'. Supported: "
            f"{', '.join(sorted(_CONFIG_POLICIES))}."
        )

    existing = _list_used_settings_files(analysis)
    if policy == "provided":
        return default_config_file_path
    if policy == "latest_saved":
        return existing[0] if existing else default_config_file_path
    # policy == "stop"
    if existing:
        raise RuntimeError(
            "Existing config snapshots were found for this dataset/profile. "
            "Choose existing_config_policy='provided' or 'latest_saved'."
        )
    return default_config_file_path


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

    # ── 1. Determine user preference from config ─────────────────────────
    _user_wants_eeg = False
    _user_wants_meg = False
    if m_or_g_chosen:
        _user_wants_eeg = 'eeg' in m_or_g_chosen
        _user_wants_meg = any(t in m_or_g_chosen for t in ('mag', 'grad'))

    # ── 2. The subject's MEG and EEG files, by BIDS suffix ───────────────
    # This is the primary modality classifier: BIDS suffix in the dataset
    # structure (e.g., sub-XX/ses-meg/meg/*_meg.fif  or
    #                     sub-XX/ses-eeg/eeg/*_eeg.set),
    # regardless of format.
    has_meg = len(recordings.meg.get(sid, ())) > 0
    has_eeg = len(recordings.eeg.get(sid, ())) > 0

    # ── 3. FIF vs CTF in the dataset ─────────────────────────────────────
    has_fif = recordings.has_fif
    has_ctf = recordings.has_ctf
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

    if has_meg:
        if has_ctf:
            # CTF: the data files are directories ending in .ds.
            list_of_files += recordings.ctf.get(sid, ())
        if has_fif or not has_ctf:
            # FIF (or any other non-CTF MEG format). Also runs alongside the
            # CTF branch above when a dataset mixes both, so neither set of
            # recordings is dropped.
            list_of_files += recordings.fif.get(sid, ())

    if has_eeg:
        # Every file with BIDS suffix='eeg', regardless of extension.
        eeg_files = recordings.eeg.get(sid, ())

        # Keep only actual data files (skip sidecars like .json, .tsv, .fdt)
        _EEG_DATA_EXTENSIONS = {'.edf', '.bdf', '.vhdr', '.set', '.cnt', '.mff', '.fif'}
        eeg_data_files = [f for f in eeg_files
                          if os.path.splitext(f)[1].lower() in _EEG_DATA_EXTENSIONS]

        if eeg_data_files:
            detected_ext = os.path.splitext(eeg_data_files[0])[1].lower()
            print(f'___MEGqc___: EEG modality detected via BIDS suffix '
                  f'(extension: {detected_ext}, {len(eeg_data_files)} file(s))')
            list_of_files += eeg_data_files
        else:
            # Fallback: ancpbids returned no data files — try glob
            _EEG_EXTENSIONS = {'.edf', '.bdf', '.vhdr', '.set', '.cnt'}
            print('___MEGqc___: ancpbids returned no EEG data files; using glob fallback...')
            eeg_glob_files = []
            for ext in _EEG_EXTENSIONS:
                for gp in [
                    os.path.join(recordings.dataset_path, f'sub-{sid}', 'eeg', f'*_eeg{ext}'),
                    os.path.join(recordings.dataset_path, f'sub-{sid}', 'ses-*', 'eeg', f'*_eeg{ext}'),
                ]:
                    eeg_glob_files = sorted(glob.glob(gp))
                    if eeg_glob_files:
                        break
                if eeg_glob_files:
                    break
            list_of_files += eeg_glob_files

    if not list_of_files:
        raise ValueError(
            'No MEG (fif/ctf) or EEG (edf/bdf/vhdr/set/cnt) files found in the dataset.')

    # Deduplicate split FIF files so we only process the first chunk
    # -----------------------------------------------------------------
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

    list_of_files = filtered_files

    # Find if we have crosstalk in list of files, give notification that they will be skipped:
    # read about crosstalk files here: https://bids-specification.readthedocs.io/en/stable/appendices/meg-file-formats.html
    crosstalk_files = [f for f in list_of_files if 'crosstalk' in f]
    if crosstalk_files:
        print('___MEGqc___: ', 'Crosstalk files found in the list of files. They will be skipped.')

    return [f for f in list_of_files if 'crosstalk' not in f]


def _write_settings_snapshot(analysis: Analysis, snapshot: bytes, raw_files: List[str]) -> str:
    """Save the settings this run used into the analysis, with one stamp: the
    settings file, completed with the installed plugins' sections and saying
    the run's file layout (``snapshot``,
    :func:`meg_qc.calculation.initial_meg_qc.settings_snapshot`), as
    ``used_settings``, and the base names of
    the recordings it computed as ``used_settings_recordings``, a JSON object
    with the snapshot's desc label (``UsedSettings<stamp>``) as its one key.
    Returns the stamp (``Date<date>Time<time>``)."""
    stamp = time.strftime(STAMP_FORMAT)
    write(analysis, "used_settings", snapshot, stamp=stamp)
    label = fill(kind("used_settings").desc, {"stamp": stamp})
    write(analysis, "used_settings_recordings", {label: raw_files}, stamp=stamp)
    return stamp


def _already_processed_subjects(analysis: Analysis) -> set:
    """Subject labels that already have calculation outputs in this analysis.

    Detected from what the analysis folder holds (one scan): the progress
    records and the calculation's files, so it is robust to config-snapshot
    naming and works identically in non-profile and profile modes. This is
    what ``processed_subjects_policy`` checks against; the previous approach
    compared against the user-provided config file, which has no companion
    record of processed subjects, so ``skip`` never actually skipped.
    """
    inventory = scan(analysis)
    done = set()

    # Preferred source: the per-recording progress record, which knows the
    # difference between "this subject has some output" and "this subject is
    # finished". Since derivatives are written per recording, a run killed
    # part-way leaves output for a subject that is not done, and a "folder
    # holds >= 1 file" test would skip the rest of its recordings.
    have_progress = set()
    for found in select(inventory, "progress"):
        label = found.param("subject")
        have_progress.add(label)
        if RecordingProgress(analysis, label).subject_complete():
            done.add(label)

    # Fallback for results produced before the progress record existed: those
    # subjects have no record, so a subject with any calculation output counts
    # as done and previously completed work is not recomputed.
    for found in inventory.found:
        if found.kind in IN_RECORDING_FOLDER and found.recording is not None:
            label = found.recording.subject
            if label not in have_progress:
                done.add(label)
    return done


def _apply_processed_subjects_policy(
    requested_subs: List[str],
    overlap_subs: List[str],
    processed_subjects_policy: str = "skip",
    interactive_prompts: bool = False,
) -> List[str]:
    """Apply explicit policy for already-processed subjects.

    Parameters
    ----------
    requested_subs
        Subjects requested for current run.
    overlap_subs
        Subjects already represented in the selected config snapshot.
    processed_subjects_policy
        One of: ``skip``, ``rerun``, ``stop``.
    interactive_prompts
        Deprecated (kept for API compatibility). Prompt policies were removed.
    """
    policy = str(processed_subjects_policy or "skip").strip().lower()
    if policy not in _PROCESSED_SUBJECT_POLICIES:
        raise ValueError(
            f"Invalid processed_subjects_policy '{processed_subjects_policy}'. Supported: "
            f"{', '.join(sorted(_PROCESSED_SUBJECT_POLICIES))}."
        )
    if not overlap_subs:
        return requested_subs

    print('___MEGqc___: ', 'These requested subjects were already processed before:', overlap_subs)

    if policy == "skip":
        updated = [sub for sub in requested_subs if sub not in set(overlap_subs)]
        print('___MEGqc___: ', 'Subjects to process after skip policy:', updated)
        return updated
    if policy == "rerun":
        print('___MEGqc___: ', 'Rerun policy selected; all requested subjects will be processed.')
        return requested_subs
    # policy == "stop"
    raise RuntimeError(
        "Already-processed subjects detected and processed_subjects_policy='stop'. "
        "Use 'skip' or 'rerun' to continue."
    )


def _write_profile_manifest(
    analysis: Analysis,
    *,
    analysis_mode: str,
    config_file_path: str,
    existing_config_policy: str,
    processed_subjects_policy: str,
    settings_stamp: Optional[str] = None,
) -> None:
    """Persist lightweight metadata for one profile run.

    This manifest supports future GUI profile introspection and reproducibility
    without scanning every artifact.

    ``config_file_path`` in the manifest is the settings snapshot this run
    wrote (``settings_stamp``, the stamp in its name), relative to the
    analysis folder and POSIX: ``config/desc-UsedSettings..._settings.ini``.
    That copy holds exactly the settings the run used and travels with the
    output, which the user's own file, anywhere on their machine, does not.
    ``config_file_name`` is the base name of the file the run was given (the
    user's settings, or the package default ``settings.ini``), so the user
    can tell which of their files it was. Without a snapshot on disk the
    given file is stored by ``stored_path`` (relative when it lies in the
    output, as a reused snapshot does; else its base name). ``config_sha1``
    stays the hash of the given file. ``output_format`` is the file layout the
    analysis is in (manifests written before it have none). Manifests written
    by 1.2.0 and earlier hold the given file's native absolute path in
    ``config_file_path``.
    """
    cfg_hash = None
    try:
        with open(config_file_path, "rb") as f:
            cfg_hash = hashlib.sha1(f.read()).hexdigest()
    except Exception:
        cfg_hash = None
    stored_config = config_file_path
    if settings_stamp:
        snapshot = path_for(analysis, "used_settings", stamp=settings_stamp)
        if snapshot.is_file():
            stored_config = snapshot
    manifest = {
        "analysis_mode": analysis_mode,
        "analysis_id": analysis.profile,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "config_file_path": stored_path(stored_config, analysis.root),
        "config_file_name": os.path.basename(config_file_path),
        "config_sha1": cfg_hash,
        "existing_config_policy": existing_config_policy,
        "processed_subjects_policy": processed_subjects_policy,
        "output_format": analysis.layout,
    }
    # The version the GUI, the reports and the descriptions show.
    from meg_qc import __version__
    manifest["meg_qc_version"] = __version__
    write(analysis, "profile_manifest", manifest)


def check_ds_paths(ds_paths: Union[List[str], str]):
    """
    Check if the given paths to the data sets exist.

    Parameters
    ----------
    ds_paths : list or str
        List of paths to the BIDS-conform data sets to run the QC on.

    Returns
    -------
    ds_paths : list
        List of paths to the BIDS-conform data sets to run the QC on.
    """

    # has to be a list, even if there is just one path:
    if isinstance(ds_paths, str):
        ds_paths = [ds_paths]

    # make sure all directories in the list exist:
    for ds_path in ds_paths:
        if not os.path.isdir(ds_path):
            raise ValueError(f'Given path to the dataset does not exist. Path: {ds_path}')

    return ds_paths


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
    sub_list : list
        Updated list of subjects to run the QC on.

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
    if sub_list == 'all':
        sub_list = available_subs
    elif isinstance(sub_list, str) and sub_list != 'all':
        sub_list = [sub_list]
        # check if this sub is available:
        if sub_list[0] not in available_subs:
            print('___MEGqc___: ',
                  'The subject you want to run the QC on is not in your data set. Check the subject ID.')
            return
    elif isinstance(sub_list, list):
        # if they are given as str - IDs:
        if all(isinstance(sub, str) for sub in sub_list):
            sub_list_missing = [sub for sub in sub_list if sub not in available_subs]
            sub_list = [sub for sub in sub_list if sub in available_subs]
            if sub_list_missing:
                print('___MEGqc___: ', 'Could NOT find these subs in your data set. Check the subject IDs:',
                      sub_list_missing)
                print('___MEGqc___: ', 'Requested subjects found in your data set:', sub_list,
                      'Only these subjects will be processed.')

        # if they are given as int - indexes:
        elif all(isinstance(sub, int) for sub in sub_list):
            sub_list = [available_subs[i] for i in sub_list]

    print('___MEGqc___: ', 'Requested sub_list to process: ', sub_list)

    return sub_list


def _time_references(timer, stage, references, timed: set) -> None:
    """Plugin references computed inside a metric's stage (the metric needed
    them) are reported as their own stage, ``Plugin references``."""
    for ref in references:
        if ref.computed and id(ref) not in timed:
            timed.add(id(ref))
            timer.carve_out(stage, 'references', ref.seconds, ref.started)
            print(f'___MEGqc___: {ref.label} took {format_duration(ref.seconds)}.')


def _print_finished(label: str, stage) -> None:
    """``Finished <label> in 3 s.`` for a timed stage (in the run's
    duration format)."""
    print(f'___MEGqc___: Finished {label} in {format_duration(stage.seconds)}.')


def _run_metric_safe(metric_name: str, func, *args, n_outputs: int, empty_outputs: list, **kwargs):
    """Call *func* with *args*/*kwargs* and catch any exception.

    Parameters
    ----------
    metric_name : str
        Human-readable label used in log messages and error records.
    func : callable
        The metric function to call.
    *args :
        Positional arguments forwarded to *func*.
    n_outputs : int
        Expected number of return values from *func* (used for safety).
    empty_outputs : list
        Fallback values to return when *func* raises, one per return value.
        Must have length == *n_outputs*.
    **kwargs :
        Keyword arguments forwarded to *func*.

    Returns
    -------
    tuple
        ``(*outputs, error_info)`` where *outputs* are the metric results
        (or the empty fallbacks on failure) and *error_info* is ``None``
        on success or a dict with keys ``error_type``, ``error_message``,
        ``traceback``, and ``timestamp`` on failure.
    """
    import traceback as _traceback
    try:
        result = func(*args, **kwargs)
        # Normalize single-value returns to a tuple so the caller can always unpack
        if not isinstance(result, tuple):
            result = (result,)
        return (*result, None)
    except Exception as exc:
        tb_str = _traceback.format_exc()
        error_info = {
            "metric": metric_name,
            "error_type": type(exc).__qualname__,
            "error_message": str(exc),
            "traceback": tb_str,
            "timestamp": _utc_timestamp(),
        }
        print(
            f"___MEGqc___: Metric '{metric_name}' FAILED — subject will continue "
            f"without this metric.\n  {type(exc).__name__}: {exc}\n{tb_str}"
        )
        return (*empty_outputs, error_info)


# ---------------------------------------------------------------------------
# Recording-level parallelism
#
# The unit of work is one recording, not one subject. Subjects carry wildly
# different numbers of runs, so subject-level workers finish at very different
# times and the tail of a run leaves most of the machine idle. An earlier design
# patched that with an opt-in flag that lent a subject the idle slots of its
# finished siblings. Making the recording the unit removes the problem instead
# of managing it: a worker simply takes the next recording until there are none
# left, so no slot is ever idle while work remains.
#
# That deletes the slot registry, the idle-slot accounting and the cross-process
# claim lock, along with the class of bug they produced (a whole-machine budget
# handed independently to every subject). --n_jobs now means exactly what it
# says: that many recordings at once.
#
# Workers are processes (joblib's loky backend), not threads. Threads would put
# every concurrent recording's preloaded data in one heap; processes keep each
# recording's memory separate and hand it back when the worker is recycled.
#
# A task carries its recording's file, its subject, the settings and the
# Analysis (a few folder paths): a worker loads no dataset. It used to load
# the ancpbids dataset once per process (with every output already in
# derivatives/), because writing went through ancpbids objects; the outputs
# are written through meg_qc.outputs now (roadmap M2.2, decision D1).
# ---------------------------------------------------------------------------

def _compute_one_recording(data_file, *, recording: Recording, analysis: Analysis,
                           all_qc_params, internal_qc_params, timer=None):
    """Compute every metric for one recording. No shared state, no I/O to the
    derivative tree -- the caller writes the result.

    Module level rather than a closure so it can be shipped to a worker process
    by reference: parallelism is per recording now, and cloudpickle sends a
    function defined in an importable module without dragging its enclosing
    scope along.

    Returns a dict. ok=False means the recording could not be loaded at
    all, and skip carries why; the caller records it so a later run retries
    it. avg_ecg/avg_eog used to accumulate across a subject via nonlocal,
    but nothing has read them since the aggregation was commented out, so they
    are plain locals here.

    ``timer`` (a :class:`meg_qc.timing.StageTimer`) records how long each
    stage took; the caller owns it, so the stages finished before a failure
    are kept too. ``recording`` names the temporary copies, which go into
    the folder of ``analysis``; paths to files of its raw dataset are written
    relative to that dataset.
    """
    timer = timer if timer is not None else StageTimer()
    avg_ecg, avg_eog = [], []

    print('___MEGqc___: ', 'Processing file: ', data_file)

    # Preassign strings with notes for the user (just as in your code)
    shielding_str, m_or_g_skipped_str, epoching_str = '', '', ''
    ecg_str, eog_str, head_str, muscle_str = '', '', '', ''
    pp_manual_str, std_str, psd_str = '', '', ''

    print('___MEGqc___: ', 'Starting initial processing...')

    # INITIAL PROCESSING
    # One unreadable recording must not discard the whole subject: a
    # subject can mix modalities (e.g. readable MEG .fif plus a broken
    # EEG .set) and everything already computed for the earlier files
    # would otherwise be thrown away. Record the file and move on.
    with timer.stage('initial_processing') as stage:
        try:
            (meg_system,
             dict_epochs_mg,
             chs_by_lobe,
             channels,
             raw_cropped_filtered,
             raw_cropped_filtered_resampled,
             raw_cropped,
             raw,
             info_derivs,
             stim_deriv,
             event_summary_deriv,
             shielding_str,
             epoching_str,
             sensors_derivs,
             m_or_g_chosen,
             m_or_g_skipped_str,
             lobes_color_coding_str,
             resample_str) = initial_processing(
                default_settings=all_qc_params['default'],
                filtering_settings=all_qc_params['Filtering'],
                epoching_params=all_qc_params['Epoching'],
                file_path=data_file,
                analysis=analysis,
                recording=recording,
                eeg_settings=all_qc_params.get('EEG_settings'),
            )
        except Exception as load_exc:
            import traceback as _tb
            print(f'___MEGqc___: SKIPPING file (could not be loaded): '
                  f'{os.path.basename(data_file)} -- '
                  f'{type(load_exc).__name__}: {load_exc}')
            return {
                'ok': False,
                'skip': {
                    'metric': 'initial_processing',
                    'file': os.path.basename(data_file),
                    'error_type': type(load_exc).__name__,
                    'error_message': str(load_exc),
                    'traceback': _tb.format_exc(),
                    'timestamp': dt.datetime.now().isoformat(timespec="seconds"),
                },
            }

    _print_finished('initial processing', stage)

    # PREDEFINE VARIABLES FOR QC
    noisy_freqs_global = None
    std_derivs, psd_derivs = [], []
    pp_manual_derivs = []
    ecg_derivs, eog_derivs = [], []
    head_derivs, muscle_derivs = [], []
    simple_metrics_psd, simple_metrics_std = [], []
    simple_metrics_pp_manual = []
    simple_metrics_ecg, simple_metrics_eog = [], []
    simple_metrics_head, simple_metrics_muscle = [], []

    # Collects per-metric error dicts for this file; injected into the
    # report so users can see exactly which metric failed and why.
    metric_errors = []

    # 1) STD
    if all_qc_params['default']['run_STD'] is True:
        print('___MEGqc___: ', 'Starting STD...')
        with timer.stage('STD') as stage:
            std_derivs, simple_metrics_std, std_str, _err = _run_metric_safe(
                'STD',
                STD_meg_qc,
                all_qc_params['STD'],
                channels,
                chs_by_lobe,
                dict_epochs_mg,
                raw_cropped_filtered_resampled,
                m_or_g_chosen,
                n_outputs=3,
                empty_outputs=[[], [], '⚠ STD metric failed — see excluded_subjects_errors.json for details.'],
            )
        if _err:
            metric_errors.append(_err)
            std_str = f"⚠ STD metric failed: {_err['error_type']}: {_err['error_message']}"
        _print_finished('STD', stage)

    # 2) PSD
    if all_qc_params['default']['run_PSD'] is True:
        print('___MEGqc___: ', 'Starting PSD...')
        with timer.stage('PSD') as stage:
            psd_derivs, simple_metrics_psd, psd_str, noisy_freqs_global, _err = _run_metric_safe(
                'PSD',
                PSD_meg_qc,
                all_qc_params['PSD'],
                internal_qc_params['PSD'],
                channels,
                chs_by_lobe,
                raw_cropped_filtered,
                m_or_g_chosen,
                n_outputs=4,
                empty_outputs=[[], [], '⚠ PSD metric failed — see excluded_subjects_errors.json for details.', None],
                helper_plots=False,
            )
        if _err:
            metric_errors.append(_err)
            psd_str = f"⚠ PSD metric failed: {_err['error_type']}: {_err['error_message']}"
        _print_finished('PSD', stage)

    # 3) Peak-to-Peak manual
    if all_qc_params['default']['run_PTP_manual'] is True:
        print('___MEGqc___: ', 'Starting Peak-to-Peak manual...')
        with timer.stage('PTP_manual') as stage:
            pp_manual_derivs, simple_metrics_pp_manual, pp_manual_str, _err = _run_metric_safe(
                'PTP_manual',
                PP_manual_meg_qc,
                all_qc_params['PTP_manual'],
                channels,
                chs_by_lobe,
                dict_epochs_mg,
                raw_cropped_filtered_resampled,
                m_or_g_chosen,
                n_outputs=3,
                empty_outputs=[[], [], '⚠ PTP manual metric failed — see excluded_subjects_errors.json for details.'],
            )
        if _err:
            metric_errors.append(_err)
            pp_manual_str = f"⚠ PTP manual metric failed: {_err['error_type']}: {_err['error_message']}"

        _print_finished('Peak-to-Peak manual', stage)

    # 4) ECG
    # Reference signals from plugins (e.g. MEGnet), as their settings ask:
    # computed once for both metrics, when a metric first needs them (with
    # "fallback" only when the recording's own reference is missing or fails).
    # Each plugin decides whether it applies to this recording (MEGnet: MEG
    # systems it was trained on, long enough recordings) and says why not.
    references = []
    if all_qc_params['default']['run_ECG'] is True or all_qc_params['default']['run_EOG'] is True:
        references = prepare_references(
            all_qc_params.get('PLUGINS', {}),
            run_ecg=all_qc_params['default']['run_ECG'] is True,
            run_eog=all_qc_params['default']['run_EOG'] is True,
            analysis=analysis,
            load_recording=lambda: recording_as_recorded(
                data_file, all_qc_params['default'], analysis),
        )
    timed_references = set()

    if all_qc_params['default']['run_ECG'] is True:
        print('___MEGqc___: ', 'Starting ECG...')
        with timer.stage('ECG') as stage:
            ecg_derivs, simple_metrics_ecg, ecg_str, avg_objects_ecg, _err = _run_metric_safe(
                'ECG',
                ECG_meg_qc,
                all_qc_params['ECG'],
                internal_qc_params['ECG'],
                raw_cropped,
                channels,
                chs_by_lobe,
                m_or_g_chosen,
                references=references,
                n_outputs=4,
                empty_outputs=[[], [], '⚠ ECG metric failed — see excluded_subjects_errors.json for details.', []],
            )
        if _err:
            metric_errors.append(_err)
            ecg_str = f"⚠ ECG metric failed: {_err['error_type']}: {_err['error_message']}"
        else:
            avg_ecg += avg_objects_ecg
        _time_references(timer, stage, references, timed_references)
        _print_finished('ECG', stage)


    # 5) EOG
    if all_qc_params['default']['run_EOG'] is True:
        print('___MEGqc___: ', 'Starting EOG...')
        with timer.stage('EOG') as stage:
            eog_derivs, simple_metrics_eog, eog_str, avg_objects_eog, _err = _run_metric_safe(
                'EOG',
                EOG_meg_qc,
                all_qc_params['EOG'],
                internal_qc_params['EOG'],
                raw_cropped,
                channels,
                chs_by_lobe,
                m_or_g_chosen,
                references=references,
                n_outputs=4,
                empty_outputs=[[], [], '⚠ EOG metric failed — see excluded_subjects_errors.json for details.', []],
            )
        if _err:
            metric_errors.append(_err)
            eog_str = f"⚠ EOG metric failed: {_err['error_type']}: {_err['error_message']}"
        else:
            avg_eog += avg_objects_eog
        _time_references(timer, stage, references, timed_references)
        _print_finished('EOG', stage)

    # What each plugin found, component by component (MEGnet's class
    # probabilities), for the report: written with the ECG results, or the
    # EOG results when only EOG runs.
    _components_kind = 'ECG' if all_qc_params['default']['run_ECG'] is True else 'EOG'
    reference_tables = [QC_derivative(content=df, name=f'{_components_kind}components{src}',
                                      content_type='df')
                        for src, df in component_tables(references)]


    # 6) Head movement artifacts
    if all_qc_params['default']['run_Head'] is True and meg_system != 'EEG':
        print('___MEGqc___: ', 'Starting Head movement calculation...')
        with timer.stage('Head') as stage:
            head_derivs, simple_metrics_head, head_str, df_head_pos, head_pos, _err = _run_metric_safe(
                'Head',
                HEAD_movement_meg_qc,
                raw_cropped,
                all_qc_params.get('Head'),
                n_outputs=5,
                empty_outputs=[[], [], '⚠ Head metric failed — see excluded_subjects_errors.json for details.', None, None],
            )
        if _err:
            metric_errors.append(_err)
            head_str = f"⚠ Head metric failed: {_err['error_type']}: {_err['error_message']}"
        _print_finished('Head movement calculation', stage)
    elif all_qc_params['default']['run_Head'] is True and meg_system == 'EEG':
        head_str = 'Head motion metric is not available for EEG data (requires MEG cHPI coils).'
        print(f'___MEGqc___: {head_str}')

    # 7) Muscle artifacts
    if all_qc_params['default']['run_Muscle'] is True:
        print('___MEGqc___: ', 'Starting Muscle artifacts calculation...')
        with timer.stage('Muscle') as stage:
            muscle_derivs, simple_metrics_muscle, muscle_str, scores_muscle_all3, _err = _run_metric_safe(
                'Muscle',
                MUSCLE_meg_qc,
                all_qc_params['Muscle'],
                all_qc_params['PSD'],
                internal_qc_params['PSD'],
                channels,
                raw_cropped_filtered,
                noisy_freqs_global,
                m_or_g_chosen,
                analysis,
                recording,
                n_outputs=4,
                empty_outputs=[[], [], '⚠ Muscle metric failed — see excluded_subjects_errors.json for details.', None],
                attach_dummy=True,
                cut_dummy=True,
            )
        if _err:
            metric_errors.append(_err)
            muscle_str = f"⚠ Muscle metric failed: {_err['error_type']}: {_err['error_message']}"
        else:
            # Store the total number of events analyzed so we can later express
            # the number of detected artifacts as a percentage.  The first
            # derivative contains a TSV table where each row corresponds to one
            # event that was evaluated during muscle detection.
            if muscle_derivs:
                total_events_for_muscle = muscle_derivs[0].content.shape[0]
                simple_metrics_muscle["total_number_of_events"] = int(
                    total_events_for_muscle
                )
        _print_finished('Muscle artifacts calculation', stage)

    # REPORT STRINGS
    report_strings = {
        'INITIAL_INFO': (m_or_g_skipped_str + resample_str + epoching_str +
                         shielding_str + lobes_color_coding_str),
        'STD': std_str,
        'PSD': psd_str,
        'PTP_MANUAL': pp_manual_str,
        'ECG': ecg_str,
        'EOG': eog_str,
        'HEAD': head_str,
        'MUSCLE': muscle_str,
        'STIMULUS': epoching_str + ('<p>If the data was cropped for this calculation, '
                    'the stimulus data is also cropped.</p>'
                    if all_qc_params['default'].get('crop_tmax') else '')
    }

    # Embed per-metric error summaries into the report strings so that
    # the HTML report clearly communicates which metrics failed and why,
    # even when the subject overall succeeded (partial failure scenario).
    if metric_errors:
        failed_names = ', '.join(e['metric'] for e in metric_errors)
        report_strings['METRIC_ERRORS'] = (
            f"⚠ {len(metric_errors)} metric(s) failed for this recording "
            f"({failed_names}). The subject report is partial. "
            f"Full tracebacks are in excluded_subjects_errors.json."
        )

    report_str_derivs = [QC_derivative(report_strings, 'ReportStrings', 'json')]

    # ORGANIZE QC DERIVATIVES
    if reference_tables:
        if all_qc_params['default']['run_ECG'] is True:
            ecg_derivs = list(ecg_derivs) + reference_tables
        else:
            eog_derivs = list(eog_derivs) + reference_tables

    QC_derivs = {
        'Raw info': info_derivs,
        'Stimulus channels': stim_deriv,
        'Event summary': event_summary_deriv,
        'Report_strings': report_str_derivs,
        'Sensors locations': sensors_derivs,
        'Standard deviation of the data': std_derivs,
        'Frequency spectrum': psd_derivs,
        'Peak-to-Peak manual': pp_manual_derivs,
        'ECG': ecg_derivs,
        'EOG': eog_derivs,
        'Head movement artifacts': head_derivs,
        'High frequency (Muscle) artifacts': muscle_derivs
    }

    QC_simple = {
        'STD': simple_metrics_std,
        'PSD': simple_metrics_psd,
        'PTP_MANUAL': simple_metrics_pp_manual,
        'ECG': simple_metrics_ecg,
        'EOG': simple_metrics_eog,
        'HEAD': simple_metrics_head,
        'MUSCLE': simple_metrics_muscle
    }

    QC_derivs['Simple_metrics'] = [QC_derivative(QC_simple, 'SimpleMetrics', 'json')]
    # CLEAN UP TEMP FILES for this recording. These are the cropped/filtered/
    # resampled copies written to disk by initial processing; they are dead
    # once this recording's metrics are computed.
    try:
        remove_fif_and_splits(raw_cropped)
        remove_fif_and_splits(raw_cropped_filtered)
        remove_fif_and_splits(raw_cropped_filtered_resampled)
        gc.collect()
        print('REMOVING TRASH: SUCCEEDED')
    except Exception:
        print('REMOVING TRASH: FAILED')

    return {
        'ok': True,
        'metric_errors': metric_errors,
        'QC_derivs': QC_derivs,
        'raw': raw,
        'meg_system': meg_system,
    }


#: What each content type of a ``QC_derivative`` is held as: the ``form`` of
#: its kind in meg_qc.outputs (figures and reports are not written).
_FORM_OF_CONTENT = {'df': 'table', 'json': 'json', 'info': 'info'}
_NOT_WRITTEN = ('matplotlib', 'plotly', 'report')


def _write_recording(result, analysis: Analysis, recording: Recording) -> list:
    """Write one recording's results into ``analysis``, each file named by its
    kind and written atomically (:func:`meg_qc.outputs.write`). Returns the
    files written (:class:`meg_qc.outputs.Found`).

    Every result is matched to its kind before anything is written: a name
    the registry does not know, or a content its kind does not hold, stops
    the write with nothing written (the registry is complete for what the
    calculation computes, tests/test_outputs_registry.py). The outputs'
    modality is the data's: ``eeg`` for an EEG recording, else ``meg``.

    Module level so it runs in a worker process: each recording is its own
    task.
    """
    rec = dataclasses.replace(recording, modality='eeg' if result['meg_system'] == 'EEG' else 'meg')
    planned = []
    for section in (sec for sec in result['QC_derivs'].values() if sec):
        for deriv in (d for d in section if d.content_type not in _NOT_WRITTEN):
            found = kind_for_desc(deriv.name)
            if found is None or found[0].form != _FORM_OF_CONTENT.get(deriv.content_type):
                raise ValueError(
                    f"the calculation produced {deriv.name!r} ({deriv.content_type}), which is "
                    "no output kind of meg_qc.outputs: add it to the registry (outputs/kinds.py)")
            planned.append((found[0], found[1], deriv.content))
    for out_kind, params, content in planned:
        write(analysis, out_kind, content, recording=rec, **params)
    return [found_for(analysis, out_kind, rec, **params) for out_kind, params, _content in planned]


def _write_summaries(written: list, settings_sha256: Optional[str]) -> None:
    """Write the summaries of the recording whose results ``written`` are
    (:mod:`meg_qc.summaries`), computed from those files. A failure is said
    and leaves the recording's results as they are; the run's end makes the
    summaries a recording lacks."""
    try:
        record = summaries.record_of(written)
        summaries.write_recording_summaries(
            record, summaries.Provenance(meg_qc.__version__, settings_sha256))
    except Exception as exc:
        print(f'___MEGqc___: The summaries of this recording could not be written '
              f'({type(exc).__name__}: {exc}); the end of the run tries again.')


def _write_bids_files(written: list, analysis: Analysis, all_qc_params: dict) -> None:
    """Write the files a BIDS rule defines for the recording whose results
    ``written`` are (:mod:`meg_qc.bids_files`), from them and their
    summaries, where the analysis's layout has them (the BIDS layout; the
    MEEGqc layout has none). A failure is said and leaves the recording's
    results as they are."""
    if not written:
        return
    try:
        recording = written[0].recording
        made = [found_for(analysis, name, recording) for name in RECORDING_SUMMARIES]
        bids_files.write_files(analysis, list(written) + [f for f in made if f.path.is_file()],
                               bids_files.Computed.from_settings(all_qc_params))
    except Exception as exc:
        print(f'___MEGqc___: The BIDS-defined files of this recording could not be written '
              f'({type(exc).__name__}: {exc}).')


def process_one_recording(
        sub: str,
        data_file: str,
        analysis: Analysis,
        all_qc_params: dict,
        internal_qc_params: dict,
        timer: Optional[StageTimer] = None,
        settings_sha256: Optional[str] = None,
):
    """Compute one recording and write its derivatives, then their summaries
    (:mod:`meg_qc.summaries`). One unit of work.

    Everything here is scoped to a single recording: its own files, its own
    line in the progress record. Nothing is shared with other recordings, so
    this is safe to run in as many workers as memory allows and a killed run
    loses at most the recordings in flight. ``timer`` times its stages (see
    :mod:`meg_qc.timing`). A raw file whose name no output can be named after
    (an entity no BIDS schema knows) fails here, before it is computed.
    ``settings_sha256``: the SHA-256 of the run's settings snapshot, which the
    recording's summary records.
    """
    timer = timer if timer is not None else StageTimer()
    recording = recording_from_raw(data_file)
    progress = RecordingProgress(analysis, sub)

    res = _compute_one_recording(
        data_file,
        recording=recording,
        analysis=analysis,
        all_qc_params=all_qc_params,
        internal_qc_params=internal_qc_params,
        timer=timer)

    if not res.get('ok'):
        skip = res.get('skip') or {}
        progress.record(data_file, 'skipped', [skip] if skip else [])
        return {'sub': sub, 'recording': recording_id(data_file),
                'file': os.path.basename(str(data_file)),
                'status': 'skipped', 'errors': [skip] if skip else []}

    errors = list(res.get('metric_errors') or [])
    try:
        with timer.stage('write'):
            written = _write_recording(res, analysis, recording)
    except Exception as exc:
        import traceback as _tb
        errors.append({
            'metric': 'write_derivative',
            'error_type': type(exc).__qualname__,
            'error_message': str(exc),
            'traceback': _tb.format_exc(),
            'timestamp': _utc_timestamp(),
        })
        # Recorded as failed, never as written: a later run must retry it.
        progress.record(data_file, 'failed', errors)
        print(f'___MEGqc___: Failed to write derivatives for '
              f'{os.path.basename(str(data_file))}: {type(exc).__name__}: {exc}')
        return {'sub': sub, 'recording': recording_id(data_file),
                'file': os.path.basename(str(data_file)),
                'status': 'failed', 'errors': errors}

    with timer.stage('summaries'):
        _write_summaries(written, settings_sha256)
    if bids_files.defined(analysis):
        with timer.stage('bids_files'):
            _write_bids_files(written, analysis, all_qc_params)

    # Recorded only once the artifacts are on disk, so resume never counts a
    # recording that was not actually written.
    progress.record(data_file, 'partial' if errors else 'ok', errors)
    print('___MEGqc___: wrote %d artifact(s) for %s'
          % (len(written), os.path.basename(str(data_file))))
    return {'sub': sub, 'recording': recording_id(data_file),
            'file': os.path.basename(str(data_file)),
            'status': 'partial' if errors else 'ok', 'errors': errors}


def _recording_log(analysis: Optional[Analysis], run_log: Optional[str], data_file):
    """A recording's own log, as the file it will be (the kind
    ``recording_log``: ``logs/<run log>/<recording>.log``), None without a
    run log, or when the raw name names no output (the recording then fails,
    which the run's log says)."""
    if not run_log or analysis is None:
        return None
    try:
        recording = recording_from_raw(data_file)
    except (UnknownEntity, ValueError):
        return None
    return found_for(analysis, "recording_log", recording, run_log=run_log)


def process_one_recording_safe(run_log: Optional[str] = None, duration_format: Optional[str] = None, **kwargs):
    """:func:`process_one_recording` with a catch-all, so one bad recording
    cannot take down the pool, and with its own log written by the process
    that computes it (``run_log``: the run's name, ``kinds.RUN_NAME``). The
    result holds the log (``log``, its :class:`meg_qc.outputs.Found`) and
    the process that wrote it, so the run's log can take in the logs other
    processes wrote. ``duration_format``: the run's (a worker process writes
    its durations as the run that started it does)."""
    if duration_format:
        use_duration_format(duration_format)
    data_file = kwargs.get('data_file')
    log = _recording_log(kwargs.get('analysis'), run_log, data_file)
    if log is None:
        return _process_one_recording_caught(**kwargs)
    with meegqc_logs.recording_log(log.path, meegqc_logs.recording_label(data_file or '')):
        result = _process_one_recording_caught(**kwargs)
    result = dict(result or {})
    result['log'] = log
    result['log_pid'] = os.getpid()
    return result


def _process_one_recording_caught(**kwargs):
    """:func:`process_one_recording`, whatever happens, with how long each of
    its stages took (``timings``), when it started and ended (``span``,
    wall-clock times, comparable with every other process's) and the process
    that did the work."""
    timer = StageTimer()
    result = _process_one_recording_guarded(timer, **kwargs)
    result = dict(result or {})
    result['timings'] = timer.records()
    result['span'] = timer.span()
    result['process'] = os.getpid()
    print(f"___MEGqc___: {meegqc_logs.recording_label(kwargs.get('data_file') or '')} "
          f"took {format_duration(timer.elapsed())}.")
    return result


def _process_one_recording_guarded(timer, **kwargs):
    import traceback as _tb
    sub = kwargs.get('sub')
    data_file = kwargs.get('data_file')
    try:
        return process_one_recording(timer=timer, **kwargs)
    except Exception as exc:
        info = {
            'metric': 'process_recording',
            'error_type': type(exc).__qualname__,
            'error_message': str(exc),
            'traceback': _tb.format_exc(),
            'timestamp': _utc_timestamp(),
        }
        try:
            msg = (f'___MEGqc___: Error processing {os.path.basename(str(data_file))} '
                   f'(sub-{sub}):\n  {type(exc).__name__}: {exc}\n{info["traceback"]}')
            # Guard against narrow terminal encodings (e.g. cp1252 on Windows).
            enc = getattr(sys.stdout, 'encoding', 'utf-8') or 'utf-8'
            print(msg.encode(enc, errors='replace').decode(enc))
        except Exception:
            print(f'___MEGqc___: Error processing a recording of sub-{sub}: '
                  f'{type(exc).__name__}')
        try:
            RecordingProgress(kwargs.get('analysis'), sub).record(
                data_file, 'failed', [info])
        except Exception:
            pass
        return {'sub': sub, 'recording': recording_id(data_file or ''),
                'file': os.path.basename(str(data_file or '')),
                'status': 'failed', 'errors': [info]}


def _parse_count_percent(val: str):
    """Return ``(count, percent)`` from strings like ``"10 (5.0%)"``."""
    if not isinstance(val, str):
        return val, None
    try:
        if "(" in val and "%" in val:
            count_str, rest = val.split("(", 1)
            count = float(count_str.strip())
            percent = float(rest.strip().strip(")% "))
            return count, percent
        if val.endswith("%"):
            return None, float(val.strip("%"))
        return float(val), None
    except Exception:
        return None, None


def _parse_percent(val: str):
    """Parse a percentage string like ``"10.5%"``."""
    if isinstance(val, str):
        try:
            return float(val.strip().strip("%"))
        except Exception:
            return None
    return float(val)


def flatten_summary_metrics(js: dict) -> dict:
    """Flatten one GlobalSummaryReport JSON into numeric columns."""
    row = {}
    if js.get("GQI") is not None:
        row["GQI"] = js.get("GQI")

    def _sensor_key(sensor_type_str):
        """Map human-readable sensor names to short keys."""
        if sensor_type_str == "MAGNETOMETERS":
            return "mag"
        elif sensor_type_str == "GRADIOMETERS":
            return "grad"
        elif sensor_type_str == "EEG CHANNELS":
            return "eeg"
        return sensor_type_str.lower().replace(" ", "_")

    for item in js.get("STD_time_series", []):
        metric = item.get("Metric", "").replace(" ", "_").lower()
        for col_name, short in [("MAGNETOMETERS", "mag"), ("GRADIOMETERS", "grad"), ("EEG CHANNELS", "eeg")]:
            num, pct = _parse_count_percent(item.get(col_name, ""))
            row[f"STD_ts_{metric}_{short}_num"] = num
            row[f"STD_ts_{metric}_{short}_percentage"] = pct

    for item in js.get("PTP_time_series", []):
        metric = item.get("Metric", "").replace(" ", "_").lower()
        for col_name, short in [("MAGNETOMETERS", "mag"), ("GRADIOMETERS", "grad"), ("EEG CHANNELS", "eeg")]:
            num, pct = _parse_count_percent(item.get(col_name, ""))
            row[f"PTP_ts_{metric}_{short}_num"] = num
            row[f"PTP_ts_{metric}_{short}_percentage"] = pct

    for item in js.get("STD_epoch_summary", []):
        sensor = _sensor_key(item.get("Sensor Type", ""))
        num_noisy, pct_noisy = _parse_count_percent(item.get("Noisy Epochs", ""))
        num_flat, pct_flat = _parse_count_percent(item.get("Flat Epochs", ""))
        row[f"STD_ep_{sensor}_noisy_num"] = num_noisy
        row[f"STD_ep_{sensor}_noisy_percentage"] = pct_noisy
        row[f"STD_ep_{sensor}_flat_num"] = num_flat
        row[f"STD_ep_{sensor}_flat_percentage"] = pct_flat

    for item in js.get("PTP_epoch_summary", []):
        sensor = _sensor_key(item.get("Sensor Type", ""))
        num_noisy, pct_noisy = _parse_count_percent(item.get("Noisy Epochs", ""))
        num_flat, pct_flat = _parse_count_percent(item.get("Flat Epochs", ""))
        row[f"PTP_ep_{sensor}_noisy_num"] = num_noisy
        row[f"PTP_ep_{sensor}_noisy_percentage"] = pct_noisy
        row[f"PTP_ep_{sensor}_flat_num"] = num_flat
        row[f"PTP_ep_{sensor}_flat_percentage"] = pct_flat

    for item in js.get("ECG_correlation_summary", []):
        sensor = _sensor_key(item.get("Sensor Type", ""))
        num, pct = _parse_count_percent(item.get("# |High Correlations| > 0.8", ""))
        total = item.get("Total Channels")
        row[f"ECG_{sensor}_high_corr_num"] = num
        row[f"ECG_{sensor}_high_corr_percentage"] = pct
        row[f"ECG_{sensor}_total_channels"] = total

    for item in js.get("EOG_correlation_summary", []):
        sensor = _sensor_key(item.get("Sensor Type", ""))
        num, pct = _parse_count_percent(item.get("# |High Correlations| > 0.8", ""))
        total = item.get("Total Channels")
        row[f"EOG_{sensor}_high_corr_num"] = num
        row[f"EOG_{sensor}_high_corr_percentage"] = pct
        row[f"EOG_{sensor}_total_channels"] = total

    for item in js.get("PSD_noise_summary", []):
        row["PSD_noise_mag_percentage"] = _parse_percent(item.get("MAGNETOMETERS", "0"))
        row["PSD_noise_grad_percentage"] = _parse_percent(item.get("GRADIOMETERS", "0"))

    muscle = js.get("Muscle_events", {})
    row["Muscle_events_num"] = muscle.get("# Muscle Events")
    row["Muscle_events_total"] = muscle.get("total_number_of_events")

    for key, val in js.get("GQI_penalties", {}).items():
        row[f"GQI_penalty_{key}"] = val

    for key, val in js.get("GQI_metrics", {}).items():
        row[f"GQI_{key}"] = val

    for key, val in js.get("parameters", {}).items():
        row[f"param_{key}"] = val

    # Where the ECG and EOG references came from, and whether the GQI left them out.
    row.update(js.get("references", {}))

    return row


def _read_settings(config_file_path: str) -> dict:
    """The settings in ``config_file_path``, or a ValueError that names the
    file and says why it cannot be read (a run cannot do what it was asked
    without them)."""
    reason = None
    if not os.path.isfile(config_file_path):
        reason = "there is no such file"
    else:
        try:
            params = get_all_config_params(config_file_path)
        except KeyError as exc:
            reason = f"it lacks the section or setting {exc}"
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        else:
            if params is not None:
                return params
            reason = ("its ch_types names none of the channel types MEEGqc analyzes ("
                      + ", ".join(sorted(SUPPORTED_CH_TYPES)) + ")")
    raise ValueError(f"The settings file {config_file_path} could not be read: {reason}.")


def make_derivative_meg_qc(
        default_config_file_path: str,
        internal_config_file_path: str,
        ds_paths: Union[List[str], str],
        sub_list: Union[List[str], str] = 'all',
        n_jobs: int = 5,  # Number of parallel jobs
        derivatives_base: Optional[str] = None,
        analysis_mode: str = NON_PROFILE,
        analysis_id: Optional[str] = None,
        existing_config_policy: str = "provided",
        processed_subjects_policy: str = "skip",
        interactive_prompts: bool = False,
        keep_temp_on_error: bool = False,
        memory_guard: bool = True,
        mem_fraction: float = DEFAULT_MEM_FRACTION,
        mem_reserve_gb: Optional[float] = None,
        assume_expansion: float = DEFAULT_EXPANSION,
        output_layout: str = "bids",
        run: Optional[Run] = None,
        output_format: Optional[str] = None,
):
    """Run MEGqc calculation for one or more datasets.

    Parameters
    ----------
    analysis_mode
        ``non-profile`` writes to ``derivatives/MEEGqc``.
        ``new-profile``/``reuse-profile``/``latest-profile`` write under
        ``derivatives/MEEGqc/profiles/<analysis_id>``.
    analysis_id
        Profile identifier used with ``new-profile`` or ``reuse-profile``.
    existing_config_policy
        Policy for choosing config when snapshots already exist in profile.
    processed_subjects_policy
        Policy when requested subjects already appear in selected snapshot.
    interactive_prompts
        Deprecated (kept for API compatibility). Prompt policies are disabled.
    keep_temp_on_error
        If ``True``, temporary preprocessed FIF files are kept when an exception
        occurs while processing a dataset to aid debugging.
    output_layout
        ``"bids"`` keeps the existing external layout
        ``<output>/<dataset>/derivatives/MEEGqc``. ``"literal"`` writes to
        ``<output>/MEEGqc`` and requires ``derivatives_base``.
    memory_guard
        ``False`` runs ``n_jobs`` recordings at once whatever the memory. When
        ``True`` (default) the memory guard may lower ``n_jobs`` to what fits
        in RAM (see ``meg_qc.calculation.resource_budget``).
    mem_fraction, mem_reserve_gb, assume_expansion
        How permissive the guard is: the share of available RAM a run may use,
        the RAM always left free (``None``: the default level's reserve on this
        machine) and the RAM per recording as a multiple of its file size.
    output_format
        The file layout to write (``meegqc`` or ``bids``) over the settings
        file's ``output_format`` (``run-meegqc --output_format``, the GUI's
        "File layout"); None: the settings'. A folder that holds the other
        layout is refused before anything is written there
        (:class:`meg_qc.outputs.MixedLayouts`).
    run
        The run this call is part of (:class:`meg_qc.timing.Run`), when a
        command calculates several datasets one call at a time (the
        dispatcher): each dataset's log adds its span to it and the last one
        records the whole run. None: this call is the run.

    Durations are written in the user's format (``duration_format``,
    :mod:`meg_qc.preferences`); a value that is not a format stops the run
    with a ValueError that names the accepted ones.

    A settings file that cannot be read stops the run with a ValueError that
    names it and says why: the file given before any dataset starts (it is
    the same for every dataset), a settings snapshot chosen by
    ``existing_config_policy="latest_saved"`` when its dataset comes.

    Returns the analyses it wrote into, one per dataset: where the results
    are (``Analysis.root``).
    """
    meegqc_logs.utf8_console()
    use_duration_format()
    run_clock = Laps()

    ds_paths = check_ds_paths(ds_paths)
    output_layout = normalize_output_layout(output_layout)
    validate_literal_dataset_names(ds_paths, output_layout)
    # The datasets of this call are one run, unless a caller's run holds them.
    run = run if run is not None else Run(len(ds_paths))
    internal_qc_params = get_internal_config_params(internal_config_file_path)
    given_qc_params = _read_settings(default_config_file_path)

    requested_sub_list = sub_list
    multiple_datasets = len(ds_paths) > 1
    analyses: List[Analysis] = []

    for dataset_path in ds_paths:
        # The dataset's span starts here: everything until its log ends is
        # its time, the listing and the summaries included (meg_qc.timing).
        laps = Laps()
        dataset_derivatives_base = dataset_derivatives_output(
            derivatives_base,
            dataset_path,
            output_layout,
            multiple_datasets=multiple_datasets,
        )
        print('___MEGqc___: ', 'DS path:', dataset_path)
        dataset = load_raw_dataset(dataset_path)
        # Where this run writes (and reads what it wrote before), in the file
        # layout the run or its settings choose: one value, handed to every
        # worker with its recording. A folder of the other layout is refused.
        where = (dataset_path, dataset_derivatives_base, output_layout, analysis_mode, analysis_id)
        layout = output_format_of_run(output_format, given_qc_params, existing_config_policy, where)
        analysis = analysis_for(*where, output_format=layout, create=True, calculation=True)
        analyses.append(analysis)
        write_description(analysis, 'calculation', calculation=True)

        # The run's log, beside its results (logs/<time>_calculation.log).
        # Entered here and closed in the ``finally`` below, with the exception
        # that ended the run if there was one.
        log_stack = contextlib.ExitStack()
        run_file = log_stack.enter_context(meegqc_logs.run_log(analysis, 'calculation', {
            'Dataset': dataset_path,
            'Output': analysis.root,
            'File layout': analysis.layout,
            'Settings': default_config_file_path,
            'Subjects': requested_sub_list,
            'Jobs': n_jobs,
            'Analysis mode': analysis_mode + (f' ({analysis_id})' if analysis_id else ''),
            'Memory guard': 'on' if memory_guard else 'off',
        }))

        # The dataset's phases and every recording's stages are timed; the
        # log ends with the table (see meg_qc.timing).
        results, workers = [], None

        # Ensure temporary intermediates are cleaned deterministically. On
        # failures, keep_temp_on_error allows retaining them for debugging.
        dataset_succeeded = False
        try:
            config_file_path = _resolve_config_by_policy(
                default_config_file_path=default_config_file_path,
                analysis=analysis,
                existing_config_policy=existing_config_policy,
                interactive_prompts=interactive_prompts,
            )
            print('___MEGqc___: ', 'Using config file: ', config_file_path)

            all_qc_params = (given_qc_params if config_file_path == default_config_file_path
                             else _read_settings(config_file_path))
            # What each recording's summary records as the settings it was
            # computed with: the snapshot this run writes at its end.
            snapshot = settings_snapshot(config_file_path, analysis.layout)
            settings_digest = summaries.settings_sha256(snapshot)

            # Determine which subjects to run
            dataset_sub_list = check_sub_list(requested_sub_list, dataset)
            if dataset_sub_list is None:
                print('___MEGqc___: ', 'No valid subjects to process for this dataset.')
                laps.lap('setup')
                continue
            processed = _already_processed_subjects(analysis)
            overlap = [s for s in dataset_sub_list if s in processed]
            dataset_sub_list = _apply_processed_subjects_policy(
                requested_subs=dataset_sub_list,
                overlap_subs=overlap,
                processed_subjects_policy=processed_subjects_policy,
                interactive_prompts=interactive_prompts,
            )
            if not dataset_sub_list:
                print('___MEGqc___: ',
                      'All requested subjects are already processed for this approach; '
                      'nothing to do. Use processed_subjects_policy="rerun" to recompute '
                      'them, or analysis_mode="new-profile" for a fresh profile.')
                laps.lap('setup')
                continue

            # ---------------------------------------------------------------
            # Build the flat work list: one item per recording, across every
            # subject. This is the whole point of recording-level parallelism --
            # the pool draws from a single queue, so a worker that finishes a
            # short recording immediately picks up the next one instead of
            # sitting idle until its subject's slowest sibling is done.
            # ---------------------------------------------------------------
            _m_or_g = all_qc_params.get('default', {}).get('m_or_g_chosen')
            _work = []
            _subject_files = {}
            # The dataset's recordings, listed once for every subject.
            _recordings = list_raw_recordings(dataset_path, dataset)
            for _s in dataset_sub_list:
                try:
                    _files = get_files_list(_s, _recordings, m_or_g_chosen=_m_or_g)
                except Exception as _exc:
                    print(f'___MEGqc___: could not list files for sub-{_s}: '
                          f'{type(_exc).__name__}: {_exc}')
                    continue
                if not _files:
                    continue
                _subject_files[_s] = _files
                _prog = RecordingProgress(analysis, _s)
                if str(processed_subjects_policy or 'skip').strip().lower() == 'rerun':
                    # An explicit recompute must not inherit the previous run's
                    # record, or every recording would be skipped as done.
                    _prog.reset()
                _done = _prog.completed()
                for _f in _files:
                    if recording_id(_f) not in _done:
                        _work.append((_s, _f))

            _total_recordings = sum(len(v) for v in _subject_files.values())
            if _total_recordings and len(_work) != _total_recordings:
                print('___MEGqc___: %d of %d recording(s) already written; '
                      'processing the remaining %d'
                      % (_total_recordings - len(_work), _total_recordings,
                         len(_work)))

            laps.lap('setup')
            if not _work:
                print('___MEGqc___: ', 'Nothing left to process for this dataset.')
                results = []
            else:
                # Memory guard. With one flat pool there is a single question --
                # how many recordings fit in RAM at once -- asked once and
                # answered once, against the recordings actually queued rather
                # than a per-subject stand-in. Only ever reduces, and says so.
                _eff_jobs, _guard_note = effective_jobs(
                    n_jobs, [_f for _, _f in _work],
                    enabled=memory_guard,
                    mem_fraction=mem_fraction, mem_reserve_gb=mem_reserve_gb,
                    expansion=assume_expansion)
                if _guard_note:
                    print(f'___MEGqc___: {_guard_note}')
                # joblib reads -1 as "every core"; say how many that is.
                workers = (os.cpu_count() or 1) if _eff_jobs < 0 else _eff_jobs
                print('___MEGqc___: %d recording(s) over %d worker(s)'
                      % (len(_work), workers))

                # Processes, not threads: each concurrent recording keeps its
                # memory in its own worker and gives it back on recycle.
                results = Parallel(n_jobs=_eff_jobs)(
                    delayed(process_one_recording_safe)(
                        run_log=run_file.run,
                        duration_format=current_duration_format(),
                        sub=_s,
                        data_file=_f,
                        analysis=analysis,
                        all_qc_params=all_qc_params,
                        internal_qc_params=internal_qc_params,
                        settings_sha256=settings_digest,
                    )
                    for _s, _f in _work
                )

            # Recordings computed by other processes wrote their own logs;
            # the run's log takes them in, in the order they were queued
            # (the ones computed here are in it already).
            meegqc_logs.append_recording_logs(run_file, [
                _r['log'] for _r in results
                if _r and _r.get('log') and _r.get('log_pid') != os.getpid()])
            laps.lap('computing')

            # The summaries a recording lacks (one computed by an earlier run
            # or version, one whose summaries failed), then the dataset's,
            # built again whenever they are out of date (also after a resumed
            # run). Before this run's settings snapshot and manifest are
            # written: an earlier run's recordings are attributed to what
            # computed them.
            computed_here = {}
            for _r in results:
                if _r and _r.get('status') in ('ok', 'partial'):
                    try:
                        computed_here[recording_from_raw(_r['file']).stem] = summaries.Provenance(
                            meg_qc.__version__, settings_digest)
                    except (UnknownEntity, ValueError):
                        pass
            try:
                _summarized = summaries.summarize(analysis, known=computed_here)
                for _modality, _reason in _summarized.datasets:
                    print(f'___MEGqc___: Dataset summaries ({_modality}) written: {_reason}.')
                # A recording of this run whose summaries were written only
                # now: its BIDS-defined files again, from them.
                bids_files.write_for(analysis, [_stem for _stem in _summarized.recordings if _stem in computed_here],
                                     bids_files.Computed.from_settings(all_qc_params))
            except Exception as exc:
                print(f'___MEGqc___: The dataset summaries could not be written: '
                      f'{type(exc).__name__}: {exc}')
            # What each column of the tables holds, at the top of the
            # results folder (in both layouts).
            try:
                write_column_descriptions(analysis)
            except Exception as exc:
                print(f'___MEGqc___: The column descriptions could not be written: '
                      f'{type(exc).__name__}: {exc}')
            laps.lap('dataset_summaries')

            # ---------------------------------------------------------------
            # Aggregate per recording results back into the per-subject shape
            # the reporting below expects.
            # ---------------------------------------------------------------
            _by_subject = {}
            for _r in results:
                if not _r:
                    continue
                _by_subject.setdefault(_r['sub'], []).append(_r)

            excluded_subjects = []
            failed_subjects_errors = {}
            partial_subjects_errors = {}
            all_subs_raw_files = []

            for _s, _files in _subject_files.items():
                _prog = RecordingProgress(analysis, _s)
                _written = _prog.completed()
                _errors = list(_prog.errors())

                if _written:
                    all_subs_raw_files.extend(
                        os.path.basename(_f) for _f in _files
                        if recording_id(_f) in _written)

                # A subject counts as done only when every one of its recordings
                # was written. Recordings that failed to load or to write stay
                # out of the record so a later run retries them.
                if _prog.is_complete(_files):
                    _prog.mark_complete()

                if not _written:
                    # Nothing at all was written for this subject.
                    excluded_subjects.append(_s)
                    if _errors:
                        failed_subjects_errors[_s] = {
                            'error_type': _errors[-1].get('error_type', 'Error'),
                            'error_message': _errors[-1].get('error_message', ''),
                            'traceback': _errors[-1].get('traceback', ''),
                            'timestamp': _errors[-1].get('timestamp', ''),
                        }
                elif _errors:
                    # Some recordings landed, some did not: report which.
                    partial_subjects_errors[_s] = {'metric_errors': _errors}

            for _s, _rs in sorted(_by_subject.items()):
                _n_ok = sum(1 for _r in _rs if _r['status'] in ('ok', 'partial'))
                _n_bad = len(_rs) - _n_ok
                print('___MEGqc___: sub-%s: %d recording(s) written, %d failed/skipped'
                      % (_s, _n_ok, _n_bad))

            # Always persist a timestamped settings snapshot to make sensitivity
            # analyses and profile provenance explicit and auditable.
            # all_subs_raw_files was built above from the progress record, which
            # knows which recordings actually reached disk.
            settings_stamp = _write_settings_snapshot(analysis, snapshot, all_subs_raw_files)

            _write_profile_manifest(
                analysis,
                analysis_mode=analysis_mode,
                config_file_path=config_file_path,
                existing_config_policy=existing_config_policy,
                processed_subjects_policy=processed_subjects_policy,
                settings_stamp=settings_stamp,
            )

            # Save list of excluded subjects
            if excluded_subjects:
                # Plain text list – kept for backward compatibility
                write(analysis, "excluded_subjects", "".join(f"{sub}\n" for sub in excluded_subjects))

            # Write structured JSON error log for ALL failure types:
            #   • Total failures  → subject completely excluded
            #   • Partial failures → subject processed but ≥1 metric skipped
            has_any_errors = excluded_subjects or partial_subjects_errors
            if has_any_errors:
                error_log = []

                # --- Total failures ---
                for sub in excluded_subjects:
                    entry = {"subject": sub, "failure_type": "total"}
                    err = failed_subjects_errors.get(sub)
                    if err:
                        entry.update(err)
                    else:
                        entry["error_type"] = "NoDataError"
                        entry["error_message"] = (
                            "Subject returned no results. Possible causes: "
                            "no raw files found, or all files were skipped."
                        )
                        entry["traceback"] = None
                        entry["timestamp"] = _utc_timestamp()
                    error_log.append(entry)

                # --- Partial failures (metric-level) ---
                for sub, err in partial_subjects_errors.items():
                    entry = {
                        "subject": sub,
                        "failure_type": "partial",
                        "metric_errors": err.get("metric_errors", []),
                    }
                    error_log.append(entry)

                excl_json_path = write(analysis, "subject_errors", error_log)

                summary_parts = []
                if excluded_subjects:
                    summary_parts.append(f"{len(excluded_subjects)} total failure(s): {excluded_subjects}")
                if partial_subjects_errors:
                    summary_parts.append(
                        f"{len(partial_subjects_errors)} partial failure(s): {list(partial_subjects_errors.keys())}"
                    )
                print(
                    "___MEGqc___: Subject errors detected — "
                    + " | ".join(summary_parts)
                    + f"\n  Detailed errors → {excl_json_path}"
                )

            laps.lap('run_files')

            # Generate Global Quality Index reports and group table
            try:
                generate_gqi_summary(analysis, config_file_path)
            except Exception as e:
                print("___MEGqc___: Failed to create global quality reports", e)
            laps.lap('gqi_tables')
            write_description(analysis, 'calculation', calculation=True)

            dataset_succeeded = True
        finally:
            if dataset_succeeded or not keep_temp_on_error:
                delete_temp_folder(analysis)
            else:
                print(
                    "___MEGqc___: keep_temp_on_error=True, preserving temporary "
                    f"files under {os.path.join(analysis.root, TEMPORARY)}"
                )
            laps.lap('finish')
            dataset_name = os.path.basename(os.path.normpath(dataset_path))
            print(f'___MEGqc___: Calculation of {dataset_name} took {format_duration(laps.elapsed())}.')
            try:
                end_log_with_timings(
                    analysis, run_file, units_from_results(results), span=laps.span(), name=dataset_name,
                    workers=workers, phases=laps.phases, run=run)
            except Exception as exc:
                print(f'___MEGqc___: Warning: the timings could not be written: {exc}')
            log_stack.__exit__(*sys.exc_info())

    print("---------------------------------------------------------------")
    print(f"CALCULATION MODULE FINISHED in {format_duration(run_clock.elapsed())}.")
    if len(ds_paths) > 1:
        print(f"___MEGqc___: The {len(ds_paths)} datasets: {run.sentence()}.")

    return analyses
