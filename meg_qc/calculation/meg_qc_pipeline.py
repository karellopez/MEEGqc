import os
import gc
import time
import contextlib
import dataclasses
import sys
import types
import hashlib
from typing import Dict, List, Union
from joblib import Parallel, delayed

import datetime as dt

from meg_qc.calculation.filtering import spectral_filtering
from meg_qc.calculation.initial_meg_qc import delete_temp_folder, initial_processing, remove_fif_and_splits
from meg_qc.calculation.settings_reading import (
    _read_settings,
    get_internal_config_params,
    output_format_of_run,
    settings_snapshot,
)
from meg_qc.calculation.eeg_reference import add_eeg_record
from meg_qc.plotting.universal_plots import QC_derivative

from meg_qc.calculation.metrics.STD_meg_qc import STD_meg_qc
from meg_qc.calculation.metrics.PSD_meg_qc import PSD_meg_qc
from meg_qc.calculation.metrics.Peaks_manual_meg_qc import PP_manual_meg_qc
# PTP auto (MNE's annotate_amplitude) has been removed from the pipeline —
# the manual PTP implementation is more reliable and better integrated.
from meg_qc.calculation.metrics.ECG_EOG_references import ECG_meg_qc, EOG_meg_qc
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
from meg_qc.calculation.gqi2.measures import family_measures_derivs

from typing import Optional

from meg_qc.calculation.metrics.summary_report_GQI import correlation_threshold_of, generate_gqi_summary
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
from meg_qc.calculation.raw_recordings import RawRecordings, check_sub_list, get_files_list, list_raw_recordings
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


def _write_settings_snapshot(analysis: Analysis, snapshot: bytes, raw_files: List[str]) -> str:
    """Save the settings this run used into the analysis, with one stamp: the
    settings file, completed with the installed plugins' sections and saying
    the run's file layout (``snapshot``,
    :func:`meg_qc.calculation.settings_reading.settings_snapshot`), as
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
            f"___MEGqc___: Metric '{metric_name}' FAILED; the subject will continue "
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

#: What initial processing returns, by name (:func:`meg_qc.calculation.initial_meg_qc.initial_processing`).
_INITIAL = ('meg_system', 'dict_epochs_mg', 'chs_by_lobe', 'channels', 'raw_cropped_filtered',
            'raw_cropped_filtered_resampled', 'raw_cropped', 'raw', 'info_derivs', 'stim_deriv',
            'event_summary_deriv', 'shielding_str', 'epoching_str', 'sensors_derivs', 'm_or_g_chosen',
            'm_or_g_skipped_str', 'lobes_color_coding_str', 'resample_str', 'drift', 'eeg_record', 'steps')


@dataclasses.dataclass
class _RecordingRun:
    """One recording's computation: its settings, what initial processing
    made of it (``initial``, named as :data:`_INITIAL`), its timer and the
    errors of the metrics that failed so far."""

    data_file: str
    recording: Recording
    analysis: Analysis
    all_qc_params: dict
    internal_qc_params: dict
    timer: object
    initial: object = None
    metric_errors: list = dataclasses.field(default_factory=list)
    references: list = dataclasses.field(default_factory=list)

    def runs(self, switch: str) -> bool:
        """Whether ``[GENERAL]`` asks for the measure ``switch`` (``run_STD``...)."""
        return self.all_qc_params['default'][switch] is True

    def measured(self, stage_name: str, start: str, metric: str, failed: str, func, *args, **kwargs):
        """One metric, timed as the stage ``stage_name``, said as it starts;
        a failure recorded (:func:`_run_metric_safe`) and its text put in
        place of the metric's (``failed``: how the text names the metric).
        ``(its outputs, its error or None, the stage)``."""
        print('___MEGqc___: ', f'Starting {start}...')
        with self.timer.stage(stage_name) as stage:
            *outputs, err = _run_metric_safe(metric, func, *args, **kwargs)
        if err:
            self.metric_errors.append(err)
            outputs[2] = f"⚠ {failed} metric failed: {err['error_type']}: {err['error_message']}"
        return outputs, err, stage


def _initial_processing_of(run: _RecordingRun):
    """Initial processing of the recording, timed; a recording that cannot
    be loaded is said and its skip returned (``(None, skip)``)."""
    # INITIAL PROCESSING
    # One unreadable recording must not discard the whole subject: a
    # subject can mix modalities (e.g. readable MEG .fif plus a broken
    # EEG .set) and everything already computed for the earlier files
    # would otherwise be thrown away. Record the file and move on.
    with run.timer.stage('initial_processing') as stage:
        try:
            initial = initial_processing(
                default_settings=run.all_qc_params['default'],
                filtering_settings=run.all_qc_params['Filtering'],
                epoching_params=run.all_qc_params['Epoching'],
                file_path=run.data_file,
                analysis=run.analysis,
                recording=run.recording,
                eeg_settings=run.all_qc_params.get('EEG_settings'),
                drift_settings=run.all_qc_params.get('Drift'),
            )
        except Exception as load_exc:
            import traceback as _tb
            print(f'___MEGqc___: SKIPPING file (could not be loaded): '
                  f'{os.path.basename(run.data_file)} -- '
                  f'{type(load_exc).__name__}: {load_exc}')
            return None, {
                'ok': False,
                'skip': {
                    'metric': 'initial_processing',
                    'file': os.path.basename(run.data_file),
                    'error_type': type(load_exc).__name__,
                    'error_message': str(load_exc),
                    'traceback': _tb.format_exc(),
                    'timestamp': dt.datetime.now().isoformat(timespec="seconds"),
                },
            }
    _print_finished('initial processing', stage)
    return types.SimpleNamespace(**dict(zip(_INITIAL, initial))), None


def _std_of(run: _RecordingRun):
    """1) STD: ``(derivatives, simple metric, text)``."""
    if not run.runs('run_STD'):
        return [], [], ''
    ini = run.initial
    (derivs, simple, text), _err, stage = run.measured(
        'STD', 'STD', 'STD', 'STD', STD_meg_qc, run.all_qc_params['STD'], ini.channels, ini.chs_by_lobe,
        ini.dict_epochs_mg, ini.raw_cropped_filtered_resampled, ini.m_or_g_chosen, n_outputs=3,
        empty_outputs=[[], [], '⚠ STD metric failed (see excluded_subjects_errors.json for details).'])
    _print_finished('STD', stage)
    return derivs, simple, text


def _psd_of(run: _RecordingRun):
    """2) PSD: ``(derivatives, simple metric, text, the noisy frequencies)``."""
    if not run.runs('run_PSD'):
        return [], [], '', None
    ini = run.initial
    (derivs, simple, text, noisy_freqs_global), _err, stage = run.measured(
        'PSD', 'PSD', 'PSD', 'PSD', PSD_meg_qc, run.all_qc_params['PSD'], run.internal_qc_params['PSD'],
        ini.channels, ini.chs_by_lobe, ini.raw_cropped_filtered, ini.m_or_g_chosen, n_outputs=4,
        empty_outputs=[[], [], '⚠ PSD metric failed (see excluded_subjects_errors.json for details).', None],
        helper_plots=False, filtering=spectral_filtering(run.all_qc_params['Filtering']))
    _print_finished('PSD', stage)
    return derivs, simple, text, noisy_freqs_global


def _ptp_of(run: _RecordingRun):
    """3) Peak-to-Peak manual: ``(derivatives, simple metric, text)``."""
    if not run.runs('run_PTP_manual'):
        return [], [], ''
    ini = run.initial
    (derivs, simple, text), _err, stage = run.measured(
        'PTP_manual', 'Peak-to-Peak manual', 'PTP_manual', 'PTP manual', PP_manual_meg_qc,
        run.all_qc_params['PTP_manual'], ini.channels, ini.chs_by_lobe, ini.dict_epochs_mg,
        ini.raw_cropped_filtered_resampled, ini.m_or_g_chosen, n_outputs=3,
        empty_outputs=[[], [], '⚠ PTP manual metric failed (see excluded_subjects_errors.json for details).'])
    _print_finished('Peak-to-Peak manual', stage)
    return derivs, simple, text


def _references_of(run: _RecordingRun) -> list:
    """Reference signals from plugins (e.g. MEGnet), as their settings ask:
    computed once for both metrics, when a metric first needs them (with
    "fallback" only when the recording's own reference is missing or
    fails). Each plugin decides whether it applies to this recording
    (MEGnet: MEG systems it was trained on, long enough recordings) and
    says why not."""
    if not (run.runs('run_ECG') or run.runs('run_EOG')):
        return []
    return prepare_references(
        run.all_qc_params.get('PLUGINS', {}),
        run_ecg=run.runs('run_ECG'),
        run_eog=run.runs('run_EOG'),
        analysis=run.analysis,
        load_recording=lambda: recording_as_recorded(
            run.data_file, run.all_qc_params['default'], run.analysis),
    )


def _artifact_of(run: _RecordingRun, kind: str, func, timed_references: set):
    """4) ECG or 5) EOG (``kind``): ``(derivatives, simple metric, text)``;
    the plugin references it computed timed as their own stage."""
    if not run.runs(f'run_{kind}'):
        return [], [], ''
    ini = run.initial
    (derivs, simple, text, _avg_objects), _err, stage = run.measured(
        kind, kind, kind, kind, func, run.all_qc_params[kind], run.internal_qc_params[kind], ini.raw_cropped,
        ini.channels, ini.chs_by_lobe, ini.m_or_g_chosen, references=run.references, n_outputs=4,
        empty_outputs=[[], [], f'⚠ {kind} metric failed (see excluded_subjects_errors.json for details).', []])
    _time_references(run.timer, stage, run.references, timed_references)
    _print_finished(kind, stage)
    return derivs, simple, text


def _head_of(run: _RecordingRun):
    """6) Head movement artifacts (MEG only: an EEG recording has no head
    coils, said): ``(derivatives, simple metric, text)``."""
    if not run.runs('run_Head'):
        return [], [], ''
    if run.initial.meg_system == 'EEG':
        head_str = 'Head motion metric is not available for EEG data (requires MEG cHPI coils).'
        print(f'___MEGqc___: {head_str}')
        return [], [], head_str
    (derivs, simple, text, _df_head_pos, _head_pos), _err, stage = run.measured(
        'Head', 'Head movement calculation', 'Head', 'Head', HEAD_movement_meg_qc, run.initial.raw_cropped,
        run.all_qc_params.get('Head'), n_outputs=5,
        empty_outputs=[[], [], '⚠ Head metric failed (see excluded_subjects_errors.json for details).', None, None])
    _print_finished('Head movement calculation', stage)
    return derivs, simple, text


def _muscle_of(run: _RecordingRun, noisy_freqs_global):
    """7) Muscle artifacts: ``(derivatives, simple metric, text)``; the
    simple metric holds how many events were analyzed, so the detected
    artifacts can be said as a share of them."""
    if not run.runs('run_Muscle'):
        return [], [], ''
    ini = run.initial
    (derivs, simple, text, _scores), err, stage = run.measured(
        'Muscle', 'Muscle artifacts calculation', 'Muscle', 'Muscle', MUSCLE_meg_qc, run.all_qc_params['Muscle'],
        run.all_qc_params['PSD'], run.internal_qc_params['PSD'], ini.channels, ini.raw_cropped_filtered,
        noisy_freqs_global, ini.m_or_g_chosen, run.analysis, run.recording, n_outputs=4,
        empty_outputs=[[], [], '⚠ Muscle metric failed (see excluded_subjects_errors.json for details).', None],
        attach_dummy=True, cut_dummy=True)
    if not err and derivs:
        # Store the total number of events analyzed so we can later express
        # the number of detected artifacts as a percentage.  The first
        # derivative contains a TSV table where each row corresponds to one
        # event that was evaluated during muscle detection.
        total_events_for_muscle = derivs[0].content.shape[0]
        simple["total_number_of_events"] = int(total_events_for_muscle)
    _print_finished('Muscle artifacts calculation', stage)
    return derivs, simple, text


def _report_strings(run: _RecordingRun, texts: dict) -> dict:
    """The ReportStrings: each metric's text (``texts``), the notes of
    initial processing, and which metrics failed."""
    ini = run.initial
    report_strings = {
        'INITIAL_INFO': (ini.m_or_g_skipped_str + ini.resample_str + ini.epoching_str +
                         ini.shielding_str + ini.lobes_color_coding_str),
        **texts,
        'DRIFT': ini.drift.note,
        'STIMULUS': ini.epoching_str + ('<p>If the data was cropped for this calculation, '
                    'the stimulus data is also cropped.</p>'
                    if run.all_qc_params['default'].get('crop_tmax') else '')
    }

    # Embed per-metric error summaries into the report strings so that
    # the HTML report clearly communicates which metrics failed and why,
    # even when the subject overall succeeded (partial failure scenario).
    if run.metric_errors:
        failed_names = ', '.join(e['metric'] for e in run.metric_errors)
        report_strings['METRIC_ERRORS'] = (
            f"⚠ {len(run.metric_errors)} metric(s) failed for this recording "
            f"({failed_names}). The subject report is partial. "
            f"Full tracebacks are in excluded_subjects_errors.json."
        )
    return report_strings


def _removed_copies(ini) -> None:
    """The cropped, filtered and resampled copies initial processing wrote
    removed: they are dead once this recording's metrics are computed."""
    try:
        remove_fif_and_splits(ini.raw_cropped)
        remove_fif_and_splits(ini.raw_cropped_filtered)
        remove_fif_and_splits(ini.raw_cropped_filtered_resampled)
        gc.collect()
        print('REMOVING TRASH: SUCCEEDED')
    except Exception:
        print('REMOVING TRASH: FAILED')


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

    print('___MEGqc___: ', 'Processing file: ', data_file)

    print('___MEGqc___: ', 'Starting initial processing...')
    run = _RecordingRun(data_file, recording, analysis, all_qc_params, internal_qc_params, timer)
    run.initial, skipped = _initial_processing_of(run)
    if skipped is not None:
        return skipped
    ini = run.initial

    # Collects per-metric error dicts for this file; injected into the
    # report so users can see exactly which metric failed and why (drift's
    # already, measured in initial processing before the high-pass).
    run.metric_errors = ini.drift.errors(os.path.basename(data_file))

    std_derivs, simple_metrics_std, std_str = _std_of(run)
    psd_derivs, simple_metrics_psd, psd_str, noisy_freqs_global = _psd_of(run)
    pp_manual_derivs, simple_metrics_pp_manual, pp_manual_str = _ptp_of(run)
    run.references = _references_of(run)
    timed_references = set()
    ecg_derivs, simple_metrics_ecg, ecg_str = _artifact_of(run, 'ECG', ECG_meg_qc, timed_references)
    eog_derivs, simple_metrics_eog, eog_str = _artifact_of(run, 'EOG', EOG_meg_qc, timed_references)

    # What each plugin found, component by component (MEGnet's class
    # probabilities), for the report: written with the ECG results, or the
    # EOG results when only EOG runs.
    _components_kind = 'ECG' if run.runs('run_ECG') else 'EOG'
    reference_tables = [QC_derivative(content=df, name=f'{_components_kind}components{src}',
                                      content_type='df')
                        for src, df in component_tables(run.references)]

    head_derivs, simple_metrics_head, head_str = _head_of(run)
    muscle_derivs, simple_metrics_muscle, muscle_str = _muscle_of(run, noisy_freqs_global)

    # REPORT STRINGS
    report_strings = _report_strings(run, {'STD': std_str, 'PSD': psd_str, 'PTP_MANUAL': pp_manual_str,
                                           'ECG': ecg_str, 'EOG': eog_str, 'HEAD': head_str,
                                           'MUSCLE': muscle_str})
    report_str_derivs = [QC_derivative(report_strings, 'ReportStrings', 'json')]

    # ORGANIZE QC DERIVATIVES
    if reference_tables:
        if run.runs('run_ECG'):
            ecg_derivs = list(ecg_derivs) + reference_tables
        else:
            eog_derivs = list(eog_derivs) + reference_tables

    QC_derivs = {
        'Raw info': ini.info_derivs,
        'Stimulus channels': ini.stim_deriv,
        'Event summary': ini.event_summary_deriv,
        'Report_strings': report_str_derivs,
        'Sensors locations': ini.sensors_derivs,
        'Standard deviation of the data': std_derivs,
        'Frequency spectrum': psd_derivs,
        'Peak-to-Peak manual': pp_manual_derivs,
        'ECG': ecg_derivs,
        'EOG': eog_derivs,
        'Head movement artifacts': head_derivs,
        'High frequency (Muscle) artifacts': muscle_derivs,
        'Drift': ini.drift.derivs,
    }

    QC_simple = {
        'STD': simple_metrics_std,
        'PSD': simple_metrics_psd,
        'PTP_MANUAL': simple_metrics_pp_manual,
        'ECG': simple_metrics_ecg,
        'EOG': simple_metrics_eog,
        'HEAD': simple_metrics_head,
        'MUSCLE': simple_metrics_muscle,
        'DRIFT': ini.drift.simple,
    }
    add_eeg_record(QC_simple, ini.eeg_record)
    # What was done to the data before the measures, and checked of them (meg_qc.calculation.preparation).
    QC_simple.update(ini.steps)
    # GQI 2's family measures, from the results above and the copies, before they are removed.
    QC_derivs['GQI 2 family measures'] = family_measures_derivs(run, QC_derivs, QC_simple)

    QC_derivs['Simple_metrics'] = [QC_derivative(QC_simple, 'SimpleMetrics', 'json')]
    # CLEAN UP TEMP FILES for this recording.
    _removed_copies(ini)

    return {
        'ok': True,
        'metric_errors': run.metric_errors,
        'QC_derivs': QC_derivs,
        'raw': ini.raw,
        'meg_system': ini.meg_system,
    }


#: What each content type of a ``QC_derivative`` is held as: the ``form`` of
#: its kind in meg_qc.outputs (figures and reports are not written).
_FORM_OF_CONTENT = {'df': 'table', 'json': 'json', 'info': 'info'}
_NOT_WRITTEN = ('matplotlib', 'plotly', 'report')


def _kind_of(deriv) -> tuple:
    """The output kind a derivative is written as, and its parameters
    (:func:`meg_qc.outputs.kind_for_desc`); a ValueError for one the
    registry does not know, or whose content its kind does not hold."""
    found = kind_for_desc(deriv.name)
    if found is None or found[0].form != _FORM_OF_CONTENT.get(deriv.content_type):
        raise ValueError(
            f"the calculation produced {deriv.name!r} ({deriv.content_type}), which is "
            "no output kind of meg_qc.outputs: add it to the registry (outputs/kinds.py)")
    return found


def _planned_writes(result) -> list:
    """Every derivative of a recording's results that is written, as
    ``(kind, parameters, content)``, matched to its kind before anything is
    written."""
    planned = []
    for section in (sec for sec in result['QC_derivs'].values() if sec):
        for deriv in (d for d in section if d.content_type not in _NOT_WRITTEN):
            found = _kind_of(deriv)
            planned.append((found[0], found[1], deriv.content))
    return planned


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
    planned = _planned_writes(result)
    for out_kind, params, content in planned:
        write(analysis, out_kind, content, recording=rec, **params)
    return [found_for(analysis, out_kind, rec, **params) for out_kind, params, _content in planned]


def _write_summaries(written: list, settings_sha256: Optional[str],
                     correlation_threshold: float = summaries.CORRELATION_THRESHOLD) -> None:
    """Write the summaries of the recording whose results ``written`` are
    (:mod:`meg_qc.summaries`), computed from those files. A failure is said
    and leaves the recording's results as they are; the run's end makes the
    summaries a recording lacks."""
    try:
        record = summaries.record_of(written)
        summaries.write_recording_summaries(
            record, summaries.Provenance(meg_qc.__version__, settings_sha256, correlation_threshold))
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


def _outcome(sub: str, data_file, status: str, errors: list) -> dict:
    """What a worker returns of one recording: its subject, its id, its
    file's name, its status and its errors."""
    return {'sub': sub, 'recording': recording_id(data_file),
            'file': os.path.basename(str(data_file)),
            'status': status, 'errors': errors}


def _skipped(res: dict, progress, sub: str, data_file) -> dict:
    """A recording that could not be loaded: recorded as skipped."""
    skip = res.get('skip') or {}
    progress.record(data_file, 'skipped', [skip] if skip else [])
    return _outcome(sub, data_file, 'skipped', [skip] if skip else [])


def _written(res: dict, analysis: Analysis, recording: Recording, timer, errors: list, data_file):
    """The recording's results written, timed (:func:`_write_recording`):
    the files written; None when writing failed, its error appended to
    ``errors`` and said."""
    try:
        with timer.stage('write'):
            return _write_recording(res, analysis, recording)
    except Exception as exc:
        import traceback as _tb
        errors.append({
            'metric': 'write_derivative',
            'error_type': type(exc).__qualname__,
            'error_message': str(exc),
            'traceback': _tb.format_exc(),
            'timestamp': _utc_timestamp(),
        })
        print(f'___MEGqc___: Failed to write derivatives for '
              f'{os.path.basename(str(data_file))}: {type(exc).__name__}: {exc}')
        return None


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
        return _skipped(res, progress, sub, data_file)

    errors = list(res.get('metric_errors') or [])
    written = _written(res, analysis, recording, timer, errors, data_file)
    if written is None:
        # Recorded as failed, never as written: a later run must retry it.
        progress.record(data_file, 'failed', errors)
        return _outcome(sub, data_file, 'failed', errors)

    with timer.stage('summaries'):
        _write_summaries(written, settings_sha256, correlation_threshold_of(all_qc_params.get('GlobalQualityIndex')))
    if bids_files.defined(analysis):
        with timer.stage('bids_files'):
            _write_bids_files(written, analysis, all_qc_params)

    # Recorded only once the artifacts are on disk, so resume never counts a
    # recording that was not actually written.
    status = 'partial' if errors else 'ok'
    progress.record(data_file, status, errors)
    print('___MEGqc___: wrote %d artifact(s) for %s'
          % (len(written), os.path.basename(str(data_file))))
    return _outcome(sub, data_file, status, errors)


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


@dataclasses.dataclass(frozen=True)
class _Call:
    """What one call of :func:`make_derivative_meg_qc` asks, the same for
    every dataset: the settings given (read once), where and how to write,
    which subjects, the two policies, the workers and their memory, and the
    run the datasets are part of."""

    #: The settings file given, the internal settings and what the file
    #: holds (both read once, before any dataset).
    config_file: str
    internal_qc_params: dict
    given_qc_params: dict
    #: The subjects asked for: ``all``, one label or a list.
    sub_list: Union[List[str], str]
    #: Where each dataset's analysis is (:func:`meg_qc.outputs.analysis_for`),
    #: and the file layout chosen for it (None: the settings').
    derivatives_base: Optional[str]
    output_layout: str
    multiple_datasets: bool
    analysis_mode: str
    analysis_id: Optional[str]
    output_format: Optional[str]
    #: Which settings a run uses, and what it does with subjects computed
    #: before (``interactive_prompts`` is deprecated and does nothing).
    existing_config_policy: str
    processed_subjects_policy: str
    interactive_prompts: bool
    keep_temp_on_error: bool
    #: How many recordings at once, and how the memory guard may lower that.
    n_jobs: int
    memory_guard: bool
    mem_fraction: float
    mem_reserve_gb: Optional[float]
    assume_expansion: float
    #: The run the datasets are part of (:class:`meg_qc.timing.Run`).
    run: Run


@dataclasses.dataclass
class _DatasetRun:
    """One dataset's calculation as it goes: the dataset's folder, the
    analysis it writes into, its run log and its phases, and what its
    recordings returned and on how many workers (its timings read them, also
    after a failure)."""

    path: str
    analysis: Analysis
    log: meegqc_logs.LogFile
    laps: Laps
    results: list = dataclasses.field(default_factory=list)
    workers: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class _Settings:
    """The settings a dataset's run uses: the file, what it holds, and the
    snapshot the run writes at its end with its SHA-256, which each
    recording's summary records as the settings it was computed with."""

    path: str
    params: dict
    snapshot: bytes
    digest: str


@dataclasses.dataclass
class _Outcomes:
    """What became of the subjects' recordings, from their progress records:
    the subjects with nothing written (``excluded``; ``failed``: the last
    error of those that recorded one), those with some recordings written and
    errors (``partial``), and the base names of the recordings written."""

    excluded: List[str] = dataclasses.field(default_factory=list)
    failed: Dict[str, dict] = dataclasses.field(default_factory=dict)
    partial: Dict[str, dict] = dataclasses.field(default_factory=dict)
    raw_files: List[str] = dataclasses.field(default_factory=list)


def _open_analysis(call: _Call, dataset_path: str):
    """The dataset (read) and the analysis the run writes into, in the file
    layout the run or its settings choose, with its description written:
    ``(dataset, analysis)``. A folder of the other layout is refused."""
    dataset_derivatives_base = dataset_derivatives_output(
        call.derivatives_base,
        dataset_path,
        call.output_layout,
        multiple_datasets=call.multiple_datasets,
    )
    print('___MEGqc___: ', 'DS path:', dataset_path)
    dataset = load_raw_dataset(dataset_path)
    # Where this run writes (and reads what it wrote before), in the file
    # layout the run or its settings choose: one value, handed to every
    # worker with its recording.
    where = (dataset_path, dataset_derivatives_base, call.output_layout, call.analysis_mode, call.analysis_id)
    layout = output_format_of_run(call.output_format, call.given_qc_params, call.existing_config_policy, where)
    analysis = analysis_for(*where, output_format=layout, create=True, calculation=True)
    write_description(analysis, 'calculation', calculation=True)
    return dataset, analysis


def _run_log(call: _Call, analysis: Analysis, dataset_path: str):
    """The dataset's run log, beside its results
    (``logs/<time>_calculation.log``), headed by what the run was asked."""
    return meegqc_logs.run_log(analysis, 'calculation', {
        'Dataset': dataset_path,
        'Output': analysis.root,
        'File layout': analysis.layout,
        'Settings': call.config_file,
        'Subjects': call.sub_list,
        'Jobs': call.n_jobs,
        'Analysis mode': call.analysis_mode + (f' ({call.analysis_id})' if call.analysis_id else ''),
        'Memory guard': 'on' if call.memory_guard else 'off',
    })


def _settings_of(call: _Call, analysis: Analysis) -> _Settings:
    """The settings the policy chooses for this analysis (the file given, or
    its latest snapshot), read once, and the snapshot of them the run
    writes."""
    config_file_path = _resolve_config_by_policy(
        default_config_file_path=call.config_file,
        analysis=analysis,
        existing_config_policy=call.existing_config_policy,
        interactive_prompts=call.interactive_prompts,
    )
    print('___MEGqc___: ', 'Using the settings file: ', config_file_path)
    all_qc_params = (call.given_qc_params if config_file_path == call.config_file
                     else _read_settings(config_file_path))
    snapshot = settings_snapshot(config_file_path, analysis.layout)
    return _Settings(config_file_path, all_qc_params, snapshot, summaries.settings_sha256(snapshot))


def _subjects_to_compute(call: _Call, analysis: Analysis, dataset) -> List[str]:
    """The requested subjects the dataset has, less those already processed
    when the policy skips them; none, said, when nothing is left."""
    subjects = check_sub_list(call.sub_list, dataset)
    if subjects is None:
        print('___MEGqc___: ', 'No valid subjects to process for this dataset.')
        return []
    processed = _already_processed_subjects(analysis)
    subjects = _apply_processed_subjects_policy(
        requested_subs=subjects,
        overlap_subs=[s for s in subjects if s in processed],
        processed_subjects_policy=call.processed_subjects_policy,
        interactive_prompts=call.interactive_prompts,
    )
    if not subjects:
        print('___MEGqc___: ',
              'All requested subjects are already processed for this approach; '
              'nothing to do. Use processed_subjects_policy="rerun" to recompute '
              'them, or analysis_mode="new-profile" for a fresh profile.')
    return subjects


def _files_of(subject: str, recordings: RawRecordings, m_or_g_chosen) -> List[str]:
    """The subject's recordings of the chosen channel types; none, said, when
    they cannot be listed."""
    try:
        return get_files_list(subject, recordings, m_or_g_chosen=m_or_g_chosen)
    except Exception as exc:
        print(f'___MEGqc___: could not list files for sub-{subject}: '
              f'{type(exc).__name__}: {exc}')
        return []


def _not_written(call: _Call, analysis: Analysis, subject: str, files: List[str]) -> List[str]:
    """The subject's ``files`` its progress record does not list as written:
    all of them when the policy is ``rerun`` (an explicit recompute must not
    inherit the previous run's record, or every recording would be skipped
    as done)."""
    progress = RecordingProgress(analysis, subject)
    if str(call.processed_subjects_policy or 'skip').strip().lower() == 'rerun':
        progress.reset()
    done = progress.completed()
    return [f for f in files if recording_id(f) not in done]


def _work_list(call: _Call, state: _DatasetRun, dataset, subjects: List[str], m_or_g_chosen):
    """The flat work list, one ``(subject, file)`` per recording of
    ``subjects`` still to compute, and each subject's recordings. One queue
    is the whole point of recording-level parallelism: a worker that
    finishes a short recording picks up the next one instead of sitting idle
    until its subject's slowest sibling is done."""
    work, subject_files = [], {}
    # The dataset's recordings, listed once for every subject.
    recordings = list_raw_recordings(state.path, dataset)
    for subject in subjects:
        files = _files_of(subject, recordings, m_or_g_chosen)
        if not files:
            continue
        subject_files[subject] = files
        work.extend((subject, f) for f in _not_written(call, state.analysis, subject, files))
    total = sum(len(v) for v in subject_files.values())
    if total and len(work) != total:
        print('___MEGqc___: %d of %d recording(s) already written; '
              'processing the remaining %d'
              % (total - len(work), total, len(work)))
    return work, subject_files


def _compute(call: _Call, state: _DatasetRun, work, settings: _Settings) -> None:
    """Compute the recordings of ``work`` in worker processes, as many at once
    as the memory guard allows (it only ever lowers ``n_jobs``, and says
    so), into ``state.results``; say how many on how many workers."""
    if not work:
        print('___MEGqc___: ', 'Nothing left to process for this dataset.')
        state.results = []
        return
    # Memory guard. With one flat pool there is a single question (how many
    # recordings fit in RAM at once), asked once and answered once, against
    # the recordings actually queued rather than a per-subject stand-in.
    eff_jobs, guard_note = effective_jobs(
        call.n_jobs, [f for _, f in work],
        enabled=call.memory_guard,
        mem_fraction=call.mem_fraction, mem_reserve_gb=call.mem_reserve_gb,
        expansion=call.assume_expansion)
    if guard_note:
        print(f'___MEGqc___: {guard_note}')
    # joblib reads -1 as "every core"; say how many that is.
    state.workers = (os.cpu_count() or 1) if eff_jobs < 0 else eff_jobs
    print('___MEGqc___: %d recording(s) over %d worker(s)'
          % (len(work), state.workers))
    # Processes, not threads: each concurrent recording keeps its memory in
    # its own worker and gives it back on recycle.
    state.results = Parallel(n_jobs=eff_jobs)(
        delayed(process_one_recording_safe)(
            run_log=state.log.run,
            duration_format=current_duration_format(),
            sub=s,
            data_file=f,
            analysis=state.analysis,
            all_qc_params=settings.params,
            internal_qc_params=call.internal_qc_params,
            settings_sha256=settings.digest,
        )
        for s, f in work
    )


def _take_in_recording_logs(state: _DatasetRun) -> None:
    """Recordings computed by other processes wrote their own logs; the
    run's log takes them in, in the order they were queued (the ones
    computed here are in it already)."""
    meegqc_logs.append_recording_logs(state.log, [
        r['log'] for r in state.results
        if r and r.get('log') and r.get('log_pid') != os.getpid()])


def _computed_here(results, settings_digest: str,
                   correlation_threshold: float = summaries.CORRELATION_THRESHOLD) -> Dict[str, summaries.Provenance]:
    """What computed each recording this run wrote (this version, these
    settings), by the recording's name."""
    computed_here = {}
    for r in results:
        if r and r.get('status') in ('ok', 'partial'):
            try:
                computed_here[recording_from_raw(r['file']).stem] = summaries.Provenance(
                    meg_qc.__version__, settings_digest, correlation_threshold)
            except (UnknownEntity, ValueError):
                pass
    return computed_here


def _write_dataset_summaries(analysis: Analysis, results, settings: _Settings) -> None:
    """The summaries a recording lacks (one computed by an earlier run or
    version, one whose summaries failed), then the dataset's, built again
    whenever they are out of date (also after a resumed run), and the
    column descriptions; a failure is said, not raised. Before the run's
    settings snapshot and manifest are written: an earlier run's recordings
    are attributed to what computed them."""
    computed_here = _computed_here(results, settings.digest, correlation_threshold_of(settings.params.get('GlobalQualityIndex')))
    try:
        summarized = summaries.summarize(analysis, known=computed_here)
        for modality, reason in summarized.datasets:
            print(f'___MEGqc___: Dataset summaries ({modality}) written: {reason}.')
        # A recording of this run whose summaries were written only now:
        # its BIDS-defined files again, from them.
        bids_files.write_for(analysis, [stem for stem in summarized.recordings if stem in computed_here],
                             bids_files.Computed.from_settings(settings.params))
    except Exception as exc:
        print(f'___MEGqc___: The dataset summaries could not be written: '
              f'{type(exc).__name__}: {exc}')
    # What each column of the tables holds, at the top of the results
    # folder (in both layouts).
    try:
        write_column_descriptions(analysis)
    except Exception as exc:
        print(f'___MEGqc___: The column descriptions could not be written: '
              f'{type(exc).__name__}: {exc}')


def _subject_outcomes(analysis: Analysis, subject_files: Dict[str, List[str]]) -> _Outcomes:
    """What became of each subject's recordings, from its progress record,
    which knows which recordings actually reached disk. A subject counts as
    done (marked complete) only when every one of its recordings was
    written: recordings that failed to load or to write stay out of the
    record, so a later run retries them."""
    outcomes = _Outcomes()
    for subject, files in subject_files.items():
        progress = RecordingProgress(analysis, subject)
        written = progress.completed()
        errors = list(progress.errors())
        if written:
            outcomes.raw_files.extend(os.path.basename(f) for f in files if recording_id(f) in written)
        if progress.is_complete(files):
            progress.mark_complete()
        if not written:
            # Nothing at all was written for this subject.
            outcomes.excluded.append(subject)
            if errors:
                outcomes.failed[subject] = {
                    'error_type': errors[-1].get('error_type', 'Error'),
                    'error_message': errors[-1].get('error_message', ''),
                    'traceback': errors[-1].get('traceback', ''),
                    'timestamp': errors[-1].get('timestamp', ''),
                }
        elif errors:
            # Some recordings landed, some did not: report which.
            outcomes.partial[subject] = {'metric_errors': errors}
    return outcomes


def _print_recordings_written(results) -> None:
    """Per subject, how many of its recordings were written and how many
    failed or were skipped."""
    by_subject = {}
    for r in results:
        if r:
            by_subject.setdefault(r['sub'], []).append(r)
    for subject, rs in sorted(by_subject.items()):
        n_ok = sum(1 for r in rs if r['status'] in ('ok', 'partial'))
        print('___MEGqc___: sub-%s: %d recording(s) written, %d failed/skipped'
              % (subject, n_ok, len(rs) - n_ok))


def _subject_error_log(outcomes: _Outcomes) -> List[dict]:
    """The entries of the subject errors file: each subject with nothing
    written (its last error, or a NoDataError when it recorded none), then
    each subject with some recordings written and errors."""
    error_log = []
    # Total failures: the subject is excluded.
    for sub in outcomes.excluded:
        entry = {"subject": sub, "failure_type": "total"}
        err = outcomes.failed.get(sub)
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
    # Partial failures: the subject was processed but at least one of its
    # recordings or metrics failed.
    for sub, err in outcomes.partial.items():
        error_log.append({
            "subject": sub,
            "failure_type": "partial",
            "metric_errors": err.get("metric_errors", []),
        })
    return error_log


def _write_subject_errors(analysis: Analysis, outcomes: _Outcomes) -> None:
    """The list of the subjects with nothing written (plain text, kept for
    backward compatibility) and the JSON log of every subject's failure,
    total or partial, said in one line."""
    if outcomes.excluded:
        # Plain text list: kept for backward compatibility.
        write(analysis, "excluded_subjects", "".join(f"{sub}\n" for sub in outcomes.excluded))
    if not (outcomes.excluded or outcomes.partial):
        return
    excl_json_path = write(analysis, "subject_errors", _subject_error_log(outcomes))
    summary_parts = []
    if outcomes.excluded:
        summary_parts.append(f"{len(outcomes.excluded)} total failure(s): {outcomes.excluded}")
    if outcomes.partial:
        summary_parts.append(
            f"{len(outcomes.partial)} partial failure(s): {list(outcomes.partial.keys())}"
        )
    print(
        "___MEGqc___: Subject errors detected: "
        + " | ".join(summary_parts)
        + f"\n  Detailed errors → {excl_json_path}"
    )


def _write_run_files(call: _Call, analysis: Analysis, settings: _Settings, outcomes: _Outcomes) -> None:
    """The run's files: the timestamped settings snapshot with the recordings
    it computed (sensitivity analyses and profile provenance made explicit
    and auditable), the profile manifest, and the subjects' error files."""
    settings_stamp = _write_settings_snapshot(analysis, settings.snapshot, outcomes.raw_files)
    _write_profile_manifest(
        analysis,
        analysis_mode=call.analysis_mode,
        config_file_path=settings.path,
        existing_config_policy=call.existing_config_policy,
        processed_subjects_policy=call.processed_subjects_policy,
        settings_stamp=settings_stamp,
    )
    _write_subject_errors(analysis, outcomes)


def _calculate(call: _Call, state: _DatasetRun, dataset) -> bool:
    """The dataset's calculation, each step timed as a phase of it: the
    settings and the work list, the recordings, the summaries, the run's
    files, the GQI tables. False when there was no subject to compute."""
    settings = _settings_of(call, state.analysis)
    # Which subjects to run.
    subjects = _subjects_to_compute(call, state.analysis, dataset)
    if not subjects:
        state.laps.lap('setup')
        return False
    m_or_g = settings.params.get('default', {}).get('m_or_g_chosen')
    work, subject_files = _work_list(call, state, dataset, subjects, m_or_g)
    state.laps.lap('setup')
    # The dataset's phases and every recording's stages are timed; the log
    # ends with the table (see meg_qc.timing).
    _compute(call, state, work, settings)
    _take_in_recording_logs(state)
    state.laps.lap('computing')
    _write_dataset_summaries(state.analysis, state.results, settings)
    state.laps.lap('dataset_summaries')
    # Aggregate the per recording results back into the per-subject shape
    # the reporting below expects.
    outcomes = _subject_outcomes(state.analysis, subject_files)
    _print_recordings_written(state.results)
    _write_run_files(call, state.analysis, settings, outcomes)
    state.laps.lap('run_files')
    # The Global Quality Index reports and group table.
    try:
        generate_gqi_summary(state.analysis, settings.path)
    except Exception as e:
        print("___MEGqc___: Failed to create global quality reports", e)
    state.laps.lap('gqi_tables')
    write_description(state.analysis, 'calculation', calculation=True)
    return True


def _end_dataset(call: _Call, state: _DatasetRun, finished: bool) -> None:
    """Remove the temporary files (kept after a calculation that did not
    finish, when ``keep_temp_on_error`` asks, to aid debugging), say how
    long the dataset took, and end its log with the timings."""
    if finished or not call.keep_temp_on_error:
        delete_temp_folder(state.analysis)
    else:
        print(
            "___MEGqc___: keep_temp_on_error=True, preserving temporary "
            f"files under {os.path.join(state.analysis.root, TEMPORARY)}"
        )
    state.laps.lap('finish')
    dataset_name = os.path.basename(os.path.normpath(state.path))
    print(f'___MEGqc___: Calculation of {dataset_name} took {format_duration(state.laps.elapsed())}.')
    try:
        end_log_with_timings(
            state.analysis, state.log, units_from_results(state.results), span=state.laps.span(),
            name=dataset_name, workers=state.workers, phases=state.laps.phases, run=call.run)
    except Exception as exc:
        print(f'___MEGqc___: Warning: the timings could not be written: {exc}')


def _calculate_dataset(call: _Call, dataset_path: str) -> Analysis:
    """Calculate one dataset of the call and return the analysis it wrote
    into. Its span starts here: everything until its log ends is its time,
    the listing and the summaries included (:mod:`meg_qc.timing`). The run's
    log is entered here and closed after the timings, with the exception
    that ended the run if there was one."""
    laps = Laps()
    dataset, analysis = _open_analysis(call, dataset_path)
    log_stack = contextlib.ExitStack()
    state = _DatasetRun(dataset_path, analysis, log_stack.enter_context(_run_log(call, analysis, dataset_path)),
                        laps)
    # Ensure temporary intermediates are cleaned deterministically. On
    # failures, keep_temp_on_error allows retaining them for debugging.
    finished = False
    try:
        finished = _calculate(call, state, dataset)
    finally:
        _end_dataset(call, state, finished)
        log_stack.__exit__(*sys.exc_info())
    return analysis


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
        machine) and the RAM per recording as a multiple of its data in memory
        (above what every worker holds; ``resource_budget.need_bytes``).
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
    call = _Call(
        config_file=default_config_file_path,
        internal_qc_params=get_internal_config_params(internal_config_file_path),
        given_qc_params=_read_settings(default_config_file_path),
        sub_list=sub_list,
        derivatives_base=derivatives_base,
        output_layout=output_layout,
        multiple_datasets=len(ds_paths) > 1,
        analysis_mode=analysis_mode,
        analysis_id=analysis_id,
        output_format=output_format,
        existing_config_policy=existing_config_policy,
        processed_subjects_policy=processed_subjects_policy,
        interactive_prompts=interactive_prompts,
        keep_temp_on_error=keep_temp_on_error,
        n_jobs=n_jobs,
        memory_guard=memory_guard,
        mem_fraction=mem_fraction,
        mem_reserve_gb=mem_reserve_gb,
        assume_expansion=assume_expansion,
        run=run,
    )
    analyses = [_calculate_dataset(call, dataset_path) for dataset_path in ds_paths]

    print("---------------------------------------------------------------")
    print(f"CALCULATION MODULE FINISHED in {format_duration(run_clock.elapsed())}.")
    if len(ds_paths) > 1:
        print(f"___MEGqc___: The {len(ds_paths)} datasets: {run.sentence()}.")

    return analyses
