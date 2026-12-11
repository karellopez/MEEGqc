"""What a calculation run (:func:`meg_qc.calculation.meg_qc_pipeline.make_derivative_meg_qc`)
prints, logs, writes, asks of the steps it calls, returns and raises, in
every branch it has: the recordings are not computed (a stand-in for the
workers records each recording it is given and writes its progress as the
case says), everything else is real or recorded.

The golden runs compare run logs for presence only, so these transcripts
are what holds the run's messages and their order. The expected transcripts
are what the function did before it was split into small functions
(2026-11-30); times, durations, process ids and the temporary folder are
masked."""
import json
import os
import re
from pathlib import Path

import pytest

from meg_qc.calculation import meg_qc_pipeline as pipe
from meg_qc.calculation.recording_progress import RecordingProgress
from meg_qc.timing import Run
from meg_qc.calculation import raw_recordings
from meg_qc.calculation import settings_reading

REPO = Path(__file__).resolve().parents[1]
SETTINGS = REPO / "meg_qc" / "settings" / "settings.ini"
INTERNAL = REPO / "meg_qc" / "settings" / "settings_internal.ini"

RECORDINGS = ("task-noise", "task-rest")


def _dataset(path: Path, subjects=("01", "02")) -> Path:
    """A BIDS dataset whose recordings are empty files (never read)."""
    path.mkdir(parents=True)
    (path / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    for sub in subjects:
        folder = path / f"sub-{sub}" / "meg"
        folder.mkdir(parents=True)
        for task in RECORDINGS:
            (folder / f"sub-{sub}_{task}_meg.fif").write_bytes(b"")
    return path


def _error(name):
    return {"metric": name, "error_type": "ValueError", "error_message": f"{name} failed",
            "traceback": f"Traceback of {name}", "timestamp": "2026-11-30T10:00:00Z"}


class Recorder:
    """The steps a run calls, recorded, and the stand-in for its workers."""

    def __init__(self, tmp_path, outcomes):
        self.tmp = str(tmp_path)
        #: The outcome of each recording (``<sub>/<task>``): ok, partial,
        #: failed, skipped (no record), none (the worker returned nothing),
        #: other_log (ok, with a log another process wrote) or own_log.
        self.outcomes = outcomes
        self.calls = []

    def rel(self, value):
        """``value`` as text, the test's folder and the repository named,
        with forward slashes (the same transcript on Windows)."""
        return str(value).replace(self.tmp, "<tmp>").replace(str(REPO), "<repo>").replace("\\", "/")

    def workers(self):
        recorder = self

        class Workers:
            def __init__(self, n_jobs=None, **kwargs):
                recorder.calls.append(["Parallel", n_jobs, sorted(kwargs)])

            def __call__(self, tasks):
                return [recorder.recording(func, args, kwargs) for func, args, kwargs in tasks]

        return Workers

    def recording(self, func, args, kwargs):
        name = os.path.basename(kwargs["data_file"])
        sub = kwargs["sub"]
        analysis = kwargs["analysis"]
        self.calls.append(["recording", func is pipe.process_one_recording_safe, list(args),
                           sorted(kwargs), sub, name, kwargs["duration_format"],
                           self.rel(analysis.root), len(kwargs["settings_sha256"]),
                           kwargs["all_qc_params"]["default"]["m_or_g_chosen"],
                           kwargs["internal_qc_params"] == settings_reading.get_internal_config_params(str(INTERNAL))])
        (Path(analysis.root) / ".tmp").mkdir(exist_ok=True)
        outcome = self.outcomes.get(f"{sub}/{name.split('_')[1]}", "ok")
        if outcome == "none":
            return None
        progress = RecordingProgress(analysis, sub)
        status = {"ok": "ok", "other_log": "ok", "own_log": "ok", "partial": "partial", "failed": "failed"}.get(outcome)
        errors = {"partial": [_error("ECG")], "failed": [_error("process_recording")]}.get(outcome, [])
        if status:
            progress.record(kwargs["data_file"], status, errors)
        result = {"sub": sub, "recording": name, "file": name, "status": status or "skipped", "errors": errors,
                  "timings": [{"stage": "STD", "started": 1000.0, "seconds": 1.0}],
                  "span": {"started": 1000.0, "ended": 1001.0}, "process": 4321}
        if outcome in ("other_log", "own_log"):
            log = pipe._recording_log(analysis, kwargs["run_log"], kwargs["data_file"])
            log.path.parent.mkdir(parents=True, exist_ok=True)
            log.path.write_text(f"10:00:00.000 1 WARNING {name} written by another process\n")
            result.update(log=log, log_pid=os.getpid() + (1 if outcome == "other_log" else 0))
        return result


def _install(monkeypatch, recorder, *, guard=None, fail=()):
    """Put the recorder in place of the workers and the steps after them;
    ``fail``: the steps that raise (summaries, descriptions, gqi, timings,
    listing)."""
    monkeypatch.setattr(pipe, "Parallel", recorder.workers())

    def summarize(analysis, known=None, **kwargs):
        recorder.calls.append(["summarize", recorder.rel(analysis.root), sorted(known or {}),
                               sorted({p.settings_sha256 is not None for p in (known or {}).values()})])
        if "summaries" in fail:
            raise OSError("disk full")
        return pipe.summaries.Summarized(analysis, recordings=tuple(sorted(known or {})) + ("sub-09_task-old_meg",),
                                         datasets=(("meg", "a recording was computed again"),))

    def write_for(analysis, stems, computed, log=print):
        recorder.calls.append(["write_for", recorder.rel(analysis.root), list(stems), type(computed).__name__])
        return []

    def descriptions(analysis):
        recorder.calls.append(["column descriptions", recorder.rel(analysis.root)])
        if "descriptions" in fail:
            raise PermissionError("read-only")

    def gqi(analysis, config_file_path):
        recorder.calls.append(["gqi", recorder.rel(analysis.root), recorder.rel(config_file_path)])
        if "gqi" in fail:
            raise RuntimeError("no simple metrics")

    end_log = pipe.end_log_with_timings

    def timings(analysis, run_file, units, **kwargs):
        recorder.calls.append(["timings", recorder.rel(analysis.root), len(units), kwargs["name"], kwargs["workers"],
                               [p.name for p in kwargs["phases"]], type(kwargs["run"]).__name__,
                               kwargs["run"].expected, len(kwargs["run"].parts), sorted(kwargs)])
        if "timings" in fail:
            raise OSError("no room for the timings")
        return end_log(analysis, run_file, units, **kwargs)

    listing = raw_recordings.get_files_list

    def files_list(sid, recordings, m_or_g_chosen=None):
        if "listing" in fail and sid == "02":
            raise LookupError("no such recordings")
        if "listing" in fail and sid == "03":
            return []
        return listing(sid, recordings, m_or_g_chosen=m_or_g_chosen)

    def jobs(n_jobs, files, **kwargs):
        recorder.calls.append(["memory guard", n_jobs, [os.path.basename(f) for f in files], sorted(kwargs.items())])
        return guard if guard is not None else (n_jobs, "")

    monkeypatch.setattr(pipe.summaries, "summarize", summarize)
    monkeypatch.setattr(pipe.bids_files, "write_for", write_for)
    monkeypatch.setattr(pipe, "write_column_descriptions", descriptions)
    monkeypatch.setattr(pipe, "generate_gqi_summary", gqi)
    monkeypatch.setattr(pipe, "end_log_with_timings", timings)
    monkeypatch.setattr(pipe, "get_files_list", files_list)
    monkeypatch.setattr(pipe, "effective_jobs", jobs)


_DURATION = re.compile(r"(?:\d+ d )?(?:\d+ h )?(?:\d+ min )?\d+(?:\.\d+)? s\b")
_MASKS = (
    (re.compile(r"Date\d{8}Time\d{6}"), "Date<D>Time<T>"),
    (re.compile(r"\d{4}-\d{2}-\d{2}_\d{6}"), "<started>"),
    (re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?"), "<time>"),
    (re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}"), "<now>"),
    (re.compile(r"\(from \d{2}:\d{2}:\d{2} to \d{2}:\d{2}:\d{2}\)"), "(from <clock> to <clock>)"),
    (_DURATION, "<duration>"),
)


def _mask(recorder, text):
    text = recorder.rel(text)
    for pattern, replacement in _MASKS:
        text = pattern.sub(replacement, text)
    return text.replace(f"process {os.getpid()}", "process <pid>")


def _log_lines(recorder, path):
    """The run log from its details on, without the timings table (its
    words are held by test_timing_table_text) nor the traceback of a run
    that stopped (its line numbers are the code's)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("  Dataset: "))
    end = next(i for i, line in enumerate(lines)
               if line.startswith(("Timings", "Finished ")) or "The run stopped" in line)
    tail = [line for line in lines[end:] if line.startswith("Finished ") or "The run stopped" in line]
    if any("The run stopped" in line for line in tail):
        # The traceback's lines are counted as error lines, and how many
        # there are depends on how deep the code that raised is.
        tail = [re.sub(r"\d+ error line", "<n> error line", line) for line in tail]
    return [_mask(recorder, line) for line in lines[start:end] + tail]


def _transcript(tmp_path, capsys, recorder, call):
    """Everything the run did: what it printed, its logs, the files it left,
    the error files' contents, what it asked of each step, and what it
    returned or raised."""
    try:
        returned = [recorder.rel(a.root) for a in call()]
        raised = None
    except Exception as exc:  # the run's own exception, recorded
        returned, raised = None, f"{type(exc).__name__}: {_mask(recorder, str(exc))}"
    out = capsys.readouterr().out
    files = sorted(_mask(recorder, p.relative_to(tmp_path).as_posix()) for p in tmp_path.rglob("*") if p.is_file())
    logs = sorted(p for p in tmp_path.rglob("*_calculation*.log"))
    contents = {}
    for path in tmp_path.rglob("*"):
        if path.is_file() and ("SubjectErrors" in path.name or "excluded" in path.name.lower()
                               or path.name == "profile_manifest.json"):
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".json":
                data = json.loads(text)
                if isinstance(data, dict):
                    data.pop("meg_qc_version", None)
                    data.pop("config_sha1", None)
                text = json.dumps(data, sort_keys=True)
            contents[_mask(recorder, path.relative_to(tmp_path).as_posix())] = _mask(recorder, text)
    return {
        "stdout": [_mask(recorder, line) for line in out.splitlines()],
        "logs": [_log_lines(recorder, path) for path in logs],
        "files": files,
        "contents": dict(sorted(contents.items())),
        "calls": json.loads(_mask(recorder, json.dumps(recorder.calls))),
        "returned": returned,
        "raised": raised,
    }


def _settings_with(tmp_path, **values):
    text = SETTINGS.read_text()
    for key, value in values.items():
        text = re.sub(rf"(?m)^{key} = .*$", f"{key} = {value}", text, count=1)
    path = tmp_path / "given settings.ini"
    path.write_text(text)
    return path


# --------------------------------------------------------------------------- #
# The cases
# --------------------------------------------------------------------------- #

def _two_datasets(tmp_path, monkeypatch):
    """Two datasets in one call, the memory guard lowering the jobs: every
    kind of recording outcome, a recording log of another process, the
    temporary folder removed."""
    outcomes = {"01/task-noise": "other_log", "01/task-rest": "own_log", "02/task-noise": "failed",
                "02/task-rest": "partial"}
    recorder = Recorder(tmp_path, outcomes)
    _install(monkeypatch, recorder, guard=(1, "The memory guard runs 1 recording at a time."))
    a, b = _dataset(tmp_path / "ds_a"), _dataset(tmp_path / "ds_b", subjects=("01",))
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), [str(a), str(b)], n_jobs=3)


def _every_recording_failed(tmp_path, monkeypatch):
    """Nothing written: a subject whose recordings failed, one whose worker
    returned nothing (no record at all), one whose recordings cannot be
    listed, one with no recording; every later step fails and says so."""
    outcomes = {"01/task-noise": "failed", "01/task-rest": "failed", "04/task-noise": "none",
                "04/task-rest": "skipped"}
    recorder = Recorder(tmp_path, outcomes)
    _install(monkeypatch, recorder, fail=("summaries", "descriptions", "gqi", "timings", "listing"))
    ds = _dataset(tmp_path / "ds", subjects=("01", "02", "03", "04"))
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), n_jobs=1,
                                                         derivatives_base=str(tmp_path / "out"),
                                                         output_layout="literal", analysis_mode="new-profile",
                                                         analysis_id="p1", memory_guard=False)


def _progress(analysis_root, sub, tasks, complete=False):
    from meg_qc.outputs import Analysis
    analysis = Analysis(root=analysis_root, source=analysis_root, dataset=analysis_root.parent.parent)
    progress = RecordingProgress(analysis, sub)
    for task in tasks:
        progress.record(f"sub-{sub}_{task}_meg.fif", "ok")
    if complete:
        progress.mark_complete()


def _nothing_left(tmp_path, monkeypatch):
    """Every recording written by an earlier run that ended before it marked
    the subject complete: nothing is queued."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds", subjects=("01",))
    _progress(ds / "derivatives" / "MEEGqc", "01", RECORDINGS)
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), n_jobs=2,
                                                         memory_guard=False)


def _rerun(tmp_path, monkeypatch):
    """A complete subject computed again: its record is forgotten and both
    recordings are queued; one recording of the other subject was written."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds")
    _progress(ds / "derivatives" / "MEEGqc", "01", RECORDINGS, complete=True)
    _progress(ds / "derivatives" / "MEEGqc", "02", RECORDINGS[:1])
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), n_jobs=2,
                                                         processed_subjects_policy="rerun")


def _all_processed(tmp_path, monkeypatch):
    """Every subject complete, the skip policy, temporary files kept on an
    error: nothing to do, and the temporary folder is kept."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds", subjects=("01",))
    _progress(ds / "derivatives" / "MEEGqc", "01", RECORDINGS, complete=True)
    (ds / "derivatives" / "MEEGqc" / ".tmp").mkdir()
    run = Run(2)
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), sub_list=["01"],
                                                         keep_temp_on_error=True, run=run)


def _no_subjects(tmp_path, monkeypatch):
    """A dataset with no subject: nothing to compute."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = tmp_path / "empty"
    ds.mkdir()
    (ds / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds))


def _stopped(tmp_path, monkeypatch):
    """A processed subject and the stop policy: the run stops, its log says
    why, the temporary files are kept."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds", subjects=("01",))
    _progress(ds / "derivatives" / "MEEGqc", "01", RECORDINGS, complete=True)
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds),
                                                         processed_subjects_policy="stop", keep_temp_on_error=True)


def _latest_saved(tmp_path, monkeypatch):
    """The latest saved settings: an earlier run's snapshot (another
    channel choice) is read and used."""
    from meg_qc.outputs import Analysis, write
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds", subjects=("01",))
    root = ds / "derivatives" / "MEEGqc"
    earlier = _settings_with(tmp_path, ch_types="mag").read_bytes()
    write(Analysis(root=root, source=root, dataset=ds), "used_settings", earlier, stamp="Date20260101Time000000")
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), memory_guard=False,
                                                         existing_config_policy="latest_saved")


def _unreadable_settings(tmp_path, monkeypatch):
    """Settings that cannot be read: the run stops before any dataset."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds", subjects=("01",))
    given = _settings_with(tmp_path, std_lvl="high")
    return recorder, lambda: pipe.make_derivative_meg_qc(str(given), str(INTERNAL), str(ds))


def _unknown_policy(tmp_path, monkeypatch):
    """A settings policy MEEGqc does not know: the dataset's run stops."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds", subjects=("01",))
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds),
                                                         existing_config_policy="newest")


def _every_core(tmp_path, monkeypatch):
    """Every core asked for (``n_jobs=-1``): the run says how many that is."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    monkeypatch.setattr(pipe.os, "cpu_count", lambda: 12)
    ds = _dataset(tmp_path / "ds", subjects=("01",))
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), n_jobs=-1,
                                                         memory_guard=False, sub_list="01")


def _subjects_missing(tmp_path, monkeypatch):
    """M3.0d: every requested subject is missing from the dataset: they are
    named, and the run says nothing was computed (it said they were all
    processed already)."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds")
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), sub_list=["98", "99"],
                                                         memory_guard=False)


def _subject_missing(tmp_path, monkeypatch):
    """M3.0d: one requested subject, given as a label, missing: named."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds", subjects=("01",))
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), sub_list="sub-01",
                                                         memory_guard=False)


def _some_subjects_missing(tmp_path, monkeypatch):
    """M3.0d: one requested subject missing (named), the other computed."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds")
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), sub_list=["99", "02"],
                                                         n_jobs=1, memory_guard=False)


def _missing_and_processed(tmp_path, monkeypatch):
    """M3.0d: one requested subject missing (named), the other there and
    already processed: today's message for it."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds", subjects=("01",))
    _progress(ds / "derivatives" / "MEEGqc", "01", RECORDINGS, complete=True)
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), sub_list=["01", "99"],
                                                         memory_guard=False)


def _indexes_missing(tmp_path, monkeypatch):
    """M3.0e: every requested index is beyond the dataset's subjects: named
    as indexes with how many subjects it has, and the run says nothing was
    computed (it stopped with IndexError)."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds")
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), sub_list=[2, -3],
                                                         memory_guard=False)


def _some_indexes_missing(tmp_path, monkeypatch):
    """M3.0e: one requested index beyond the subjects (named), the other,
    counted from the end, computed."""
    recorder = Recorder(tmp_path, {})
    _install(monkeypatch, recorder)
    ds = _dataset(tmp_path / "ds")
    return recorder, lambda: pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), str(ds), sub_list=[5, -1],
                                                         n_jobs=1, memory_guard=False)


CASES = {
    "two_datasets": _two_datasets,
    "every_core": _every_core,
    "every_recording_failed": _every_recording_failed,
    "nothing_left": _nothing_left,
    "rerun": _rerun,
    "all_processed": _all_processed,
    "no_subjects": _no_subjects,
    "stopped": _stopped,
    "latest_saved": _latest_saved,
    "unreadable_settings": _unreadable_settings,
    "unknown_policy": _unknown_policy,
    "subjects_missing": _subjects_missing,
    "subject_missing": _subject_missing,
    "some_subjects_missing": _some_subjects_missing,
    "missing_and_processed": _missing_and_processed,
    "indexes_missing": _indexes_missing,
    "some_indexes_missing": _some_indexes_missing,
}


def run_case(case, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    recorder, call = CASES[case](tmp_path, monkeypatch)
    capsys.readouterr()
    return _transcript(tmp_path, capsys, recorder, call)


#: What each case did, as the code did it before its split (2026-11-30).
EXPECTED = {
    'two_datasets': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds_a',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Requested sub_list to process:  ['01', '02']",
                '___MEGqc___: The memory guard runs 1 recording at a time.',
                '___MEGqc___: 4 recording(s) over 1 worker(s)',
                '___MEGqc___: Dataset summaries (meg) written: a recording was computed again.',
                '___MEGqc___: sub-01: 2 recording(s) written, 0 failed/skipped',
                '___MEGqc___: sub-02: 1 recording(s) written, 1 failed/skipped',
                "___MEGqc___: Subject errors detected: 1 partial failure(s): ['02']",
                '  Detailed errors → <tmp>/ds_a/derivatives/MEEGqc/excluded_subjects_errors.json',
                'Removing directory: <tmp>/ds_a/derivatives/MEEGqc/.tmp',
                '___MEGqc___: Calculation of ds_a took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds_a/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds_a/derivatives/MEEGqc/logs/<started>_calculation.log',
                '___MEGqc___:  DS path: <tmp>/ds_b',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Requested sub_list to process:  ['01']",
                '___MEGqc___: The memory guard runs 1 recording at a time.',
                '___MEGqc___: 2 recording(s) over 1 worker(s)',
                '___MEGqc___: Dataset summaries (meg) written: a recording was computed again.',
                '___MEGqc___: sub-01: 2 recording(s) written, 0 failed/skipped',
                'Removing directory: <tmp>/ds_b/derivatives/MEEGqc/.tmp',
                '___MEGqc___: Calculation of ds_b took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds_b/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds_b/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.',
                '___MEGqc___: The 2 datasets: elapsed <duration> (from <clock> to <clock>), <duration> of work '
                'added up.'],
     'logs': [['  Dataset: <tmp>/ds_a',
               '  Output: <tmp>/ds_a/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: all',
               '  Jobs: 3',
               '  Analysis mode: non-profile',
               '  Memory guard: on',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> INFO     Requested sub_list to process:  ['01', '02']",
               '<now> INFO     The memory guard runs 1 recording at a time.',
               '<now> INFO     4 recording(s) over 1 worker(s)',
               '',
               '----- sub-01_task-noise_meg.log -----',
               '10:00:00.000 1 WARNING sub-01_task-noise_meg.fif written by another process',
               '<now> INFO     Dataset summaries (meg) written: a recording was computed again.',
               '<now> INFO     sub-01: 2 recording(s) written, 0 failed/skipped',
               '<now> ERROR    sub-02: 1 recording(s) written, 1 failed/skipped',
               "<now> INFO     Subject errors detected: 1 partial failure(s): ['02']",
               '<now> INFO       Detailed errors → <tmp>/ds_a/derivatives/MEEGqc/excluded_subjects_errors.json',
               '<now> INFO     Removing directory: <tmp>/ds_a/derivatives/MEEGqc/.tmp',
               '<now> INFO     Calculation of ds_a took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds_a/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. 1 error line(s), 1 warning line(s).'],
              ['  Dataset: <tmp>/ds_b',
               '  Output: <tmp>/ds_b/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: all',
               '  Jobs: 3',
               '  Analysis mode: non-profile',
               '  Memory guard: on',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> INFO     Requested sub_list to process:  ['01']",
               '<now> INFO     The memory guard runs 1 recording at a time.',
               '<now> INFO     2 recording(s) over 1 worker(s)',
               '',
               '----- sub-01_task-noise_meg.log -----',
               '10:00:00.000 1 WARNING sub-01_task-noise_meg.fif written by another process',
               '<now> INFO     Dataset summaries (meg) written: a recording was computed again.',
               '<now> INFO     sub-01: 2 recording(s) written, 0 failed/skipped',
               '<now> INFO     Removing directory: <tmp>/ds_b/derivatives/MEEGqc/.tmp',
               '<now> INFO     Calculation of ds_b took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds_b/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. 0 error line(s), 1 warning line(s).']],
     'files': ['ds_a/dataset_description.json',
               'ds_a/derivatives/MEEGqc/.progress/sub-01.jsonl',
               'ds_a/derivatives/MEEGqc/.progress/sub-02.jsonl',
               'ds_a/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'ds_a/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.json',
               'ds_a/derivatives/MEEGqc/dataset_description.json',
               'ds_a/derivatives/MEEGqc/excluded_subjects_errors.json',
               'ds_a/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds_a/derivatives/MEEGqc/logs/<started>_calculation/sub-01_task-noise_meg.log',
               'ds_a/derivatives/MEEGqc/logs/<started>_calculation/sub-01_task-rest_meg.log',
               'ds_a/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds_a/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds_a/derivatives/MEEGqc/profile_manifest.json',
               'ds_a/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds_a/sub-01/meg/sub-01_task-rest_meg.fif',
               'ds_a/sub-02/meg/sub-02_task-noise_meg.fif',
               'ds_a/sub-02/meg/sub-02_task-rest_meg.fif',
               'ds_b/dataset_description.json',
               'ds_b/derivatives/MEEGqc/.progress/sub-01.jsonl',
               'ds_b/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'ds_b/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.json',
               'ds_b/derivatives/MEEGqc/dataset_description.json',
               'ds_b/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds_b/derivatives/MEEGqc/logs/<started>_calculation/sub-01_task-noise_meg.log',
               'ds_b/derivatives/MEEGqc/logs/<started>_calculation/sub-01_task-rest_meg.log',
               'ds_b/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds_b/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds_b/derivatives/MEEGqc/profile_manifest.json',
               'ds_b/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds_b/sub-01/meg/sub-01_task-rest_meg.fif'],
     'contents': {'ds_a/derivatives/MEEGqc/excluded_subjects_errors.json': '[{"failure_type": "partial", '
                                                                           '"metric_errors": [{"error_message": '
                                                                           '"process_recording failed", '
                                                                           '"error_type": "ValueError", "metric": '
                                                                           '"process_recording", "timestamp": '
                                                                           '"<time>", "traceback": "Traceback of '
                                                                           'process_recording"}, {"error_message": '
                                                                           '"ECG failed", "error_type": '
                                                                           '"ValueError", "metric": "ECG", '
                                                                           '"timestamp": "<time>", "traceback": '
                                                                           '"Traceback of ECG"}], "subject": '
                                                                           '"02"}]',
                  'ds_a/derivatives/MEEGqc/profile_manifest.json': '{"analysis_id": null, "analysis_mode": '
                                                                   '"non-profile", "config_file_name": '
                                                                   '"settings.ini", "config_file_path": '
                                                                   '"config/desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                   '"existing_config_policy": "provided", '
                                                                   '"output_format": "meegqc", '
                                                                   '"processed_subjects_policy": "skip", '
                                                                   '"timestamp": "<time>"}',
                  'ds_b/derivatives/MEEGqc/profile_manifest.json': '{"analysis_id": null, "analysis_mode": '
                                                                   '"non-profile", "config_file_name": '
                                                                   '"settings.ini", "config_file_path": '
                                                                   '"config/desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                   '"existing_config_policy": "provided", '
                                                                   '"output_format": "meegqc", '
                                                                   '"processed_subjects_policy": "skip", '
                                                                   '"timestamp": "<time>"}'},
     'calls': [['memory guard',
                3,
                ['sub-01_task-noise_meg.fif',
                 'sub-01_task-rest_meg.fif',
                 'sub-02_task-noise_meg.fif',
                 'sub-02_task-rest_meg.fif'],
                [['enabled', True], ['expansion', 11.0], ['mem_fraction', 0.5], ['mem_reserve_gb', None]]],
               ['Parallel', 1, []],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-noise_meg.fif',
                'compact',
                '<tmp>/ds_a/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-rest_meg.fif',
                'compact',
                '<tmp>/ds_a/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '02',
                'sub-02_task-noise_meg.fif',
                'compact',
                '<tmp>/ds_a/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '02',
                'sub-02_task-rest_meg.fif',
                'compact',
                '<tmp>/ds_a/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['summarize',
                '<tmp>/ds_a/derivatives/MEEGqc',
                ['sub-01_task-noise', 'sub-01_task-rest', 'sub-02_task-rest'],
                [True]],
               ['write_for',
                '<tmp>/ds_a/derivatives/MEEGqc',
                ['sub-01_task-noise', 'sub-01_task-rest', 'sub-02_task-rest'],
                'Computed'],
               ['column descriptions', '<tmp>/ds_a/derivatives/MEEGqc'],
               ['gqi', '<tmp>/ds_a/derivatives/MEEGqc', '<repo>/meg_qc/settings/settings.ini'],
               ['timings',
                '<tmp>/ds_a/derivatives/MEEGqc',
                4,
                'ds_a',
                1,
                ['setup', 'computing', 'dataset_summaries', 'run_files', 'gqi_tables', 'finish'],
                'Run',
                2,
                0,
                ['name', 'phases', 'run', 'span', 'workers']],
               ['memory guard',
                3,
                ['sub-01_task-noise_meg.fif', 'sub-01_task-rest_meg.fif'],
                [['enabled', True], ['expansion', 11.0], ['mem_fraction', 0.5], ['mem_reserve_gb', None]]],
               ['Parallel', 1, []],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-noise_meg.fif',
                'compact',
                '<tmp>/ds_b/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-rest_meg.fif',
                'compact',
                '<tmp>/ds_b/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['summarize', '<tmp>/ds_b/derivatives/MEEGqc', ['sub-01_task-noise', 'sub-01_task-rest'], [True]],
               ['write_for',
                '<tmp>/ds_b/derivatives/MEEGqc',
                ['sub-01_task-noise', 'sub-01_task-rest'],
                'Computed'],
               ['column descriptions', '<tmp>/ds_b/derivatives/MEEGqc'],
               ['gqi', '<tmp>/ds_b/derivatives/MEEGqc', '<repo>/meg_qc/settings/settings.ini'],
               ['timings',
                '<tmp>/ds_b/derivatives/MEEGqc',
                2,
                'ds_b',
                1,
                ['setup', 'computing', 'dataset_summaries', 'run_files', 'gqi_tables', 'finish'],
                'Run',
                2,
                1,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds_a/derivatives/MEEGqc', '<tmp>/ds_b/derivatives/MEEGqc'],
     'raised': None},
    'every_core': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Requested sub_list to process:  ['01']",
                '___MEGqc___: 2 recording(s) over 12 worker(s)',
                '___MEGqc___: Dataset summaries (meg) written: a recording was computed again.',
                '___MEGqc___: sub-01: 2 recording(s) written, 0 failed/skipped',
                'Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: 01',
               '  Jobs: -1',
               '  Analysis mode: non-profile',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> INFO     Requested sub_list to process:  ['01']",
               '<now> INFO     2 recording(s) over 12 worker(s)',
               '<now> INFO     Dataset summaries (meg) written: a recording was computed again.',
               '<now> INFO     sub-01: 2 recording(s) written, 0 failed/skipped',
               '<now> INFO     Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. No warnings or errors.']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/.progress/sub-01.jsonl',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/derivatives/MEEGqc/profile_manifest.json',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif'],
     'contents': {'ds/derivatives/MEEGqc/profile_manifest.json': '{"analysis_id": null, "analysis_mode": '
                                                                 '"non-profile", "config_file_name": '
                                                                 '"settings.ini", "config_file_path": '
                                                                 '"config/desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                 '"existing_config_policy": "provided", '
                                                                 '"output_format": "meegqc", '
                                                                 '"processed_subjects_policy": "skip", '
                                                                 '"timestamp": "<time>"}'},
     'calls': [['memory guard',
                -1,
                ['sub-01_task-noise_meg.fif', 'sub-01_task-rest_meg.fif'],
                [['enabled', False], ['expansion', 11.0], ['mem_fraction', 0.5], ['mem_reserve_gb', None]]],
               ['Parallel', -1, []],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-noise_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-rest_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['summarize', '<tmp>/ds/derivatives/MEEGqc', ['sub-01_task-noise', 'sub-01_task-rest'], [True]],
               ['write_for', '<tmp>/ds/derivatives/MEEGqc', ['sub-01_task-noise', 'sub-01_task-rest'], 'Computed'],
               ['column descriptions', '<tmp>/ds/derivatives/MEEGqc'],
               ['gqi', '<tmp>/ds/derivatives/MEEGqc', '<repo>/meg_qc/settings/settings.ini'],
               ['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                2,
                'ds',
                12,
                ['setup', 'computing', 'dataset_summaries', 'run_files', 'gqi_tables', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    'every_recording_failed': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Requested sub_list to process:  ['01', '02', '03', '04']",
                '___MEGqc___: could not list files for sub-02: LookupError: no such recordings',
                '___MEGqc___: 4 recording(s) over 1 worker(s)',
                '___MEGqc___: The dataset summaries could not be written: OSError: disk full',
                '___MEGqc___: The column descriptions could not be written: PermissionError: read-only',
                '___MEGqc___: sub-01: 0 recording(s) written, 2 failed/skipped',
                '___MEGqc___: sub-04: 0 recording(s) written, 1 failed/skipped',
                "___MEGqc___: Subject errors detected: 2 total failure(s): ['01', '04']",
                '  Detailed errors → <tmp>/out/MEEGqc/profiles/p1/excluded_subjects_errors.json',
                '___MEGqc___: Failed to create global quality reports no simple metrics',
                'Removing directory: <tmp>/out/MEEGqc/profiles/p1/.tmp',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Warning: the timings could not be written: no room for the timings',
                '___MEGqc___: Log written to <tmp>/out/MEEGqc/profiles/p1/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/out/MEEGqc/profiles/p1',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: all',
               '  Jobs: 1',
               '  Analysis mode: new-profile (p1)',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> INFO     Requested sub_list to process:  ['01', '02', '03', '04']",
               '<now> WARNING  could not list files for sub-02: LookupError: no such recordings',
               '<now> INFO     4 recording(s) over 1 worker(s)',
               '<now> WARNING  The dataset summaries could not be written: OSError: disk full',
               '<now> WARNING  The column descriptions could not be written: PermissionError: read-only',
               '<now> ERROR    sub-01: 0 recording(s) written, 2 failed/skipped',
               '<now> ERROR    sub-04: 0 recording(s) written, 1 failed/skipped',
               "<now> INFO     Subject errors detected: 2 total failure(s): ['01', '04']",
               '<now> INFO       Detailed errors → <tmp>/out/MEEGqc/profiles/p1/excluded_subjects_errors.json',
               '<now> INFO     Failed to create global quality reports no simple metrics',
               '<now> INFO     Removing directory: <tmp>/out/MEEGqc/profiles/p1/.tmp',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> WARNING  Warning: the timings could not be written: no room for the timings',
               '',
               'Finished <time>. 2 error line(s), 4 warning line(s).']],
     'files': ['ds/dataset_description.json',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif',
               'ds/sub-02/meg/sub-02_task-noise_meg.fif',
               'ds/sub-02/meg/sub-02_task-rest_meg.fif',
               'ds/sub-03/meg/sub-03_task-noise_meg.fif',
               'ds/sub-03/meg/sub-03_task-rest_meg.fif',
               'ds/sub-04/meg/sub-04_task-noise_meg.fif',
               'ds/sub-04/meg/sub-04_task-rest_meg.fif',
               'out/MEEGqc/dataset_description.json',
               'out/MEEGqc/profiles/p1/.progress/sub-01.jsonl',
               'out/MEEGqc/profiles/p1/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'out/MEEGqc/profiles/p1/config/desc-UsedSettingsDate<D>Time<T>_settings.json',
               'out/MEEGqc/profiles/p1/dataset_description.json',
               'out/MEEGqc/profiles/p1/excluded_subjects',
               'out/MEEGqc/profiles/p1/excluded_subjects_errors.json',
               'out/MEEGqc/profiles/p1/logs/<started>_calculation.log',
               'out/MEEGqc/profiles/p1/profile_manifest.json'],
     'contents': {'out/MEEGqc/profiles/p1/excluded_subjects': '01\n04\n',
                  'out/MEEGqc/profiles/p1/excluded_subjects_errors.json': '[{"error_message": "process_recording '
                                                                          'failed", "error_type": "ValueError", '
                                                                          '"failure_type": "total", "subject": '
                                                                          '"01", "timestamp": "<time>", '
                                                                          '"traceback": "Traceback of '
                                                                          'process_recording"}, {"error_message": '
                                                                          '"Subject returned no results. Possible '
                                                                          'causes: no raw files found, or all '
                                                                          'files were skipped.", "error_type": '
                                                                          '"NoDataError", "failure_type": "total", '
                                                                          '"subject": "04", "timestamp": "<time>", '
                                                                          '"traceback": null}]',
                  'out/MEEGqc/profiles/p1/profile_manifest.json': '{"analysis_id": "p1", "analysis_mode": '
                                                                  '"new-profile", "config_file_name": '
                                                                  '"settings.ini", "config_file_path": '
                                                                  '"config/desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                  '"existing_config_policy": "provided", '
                                                                  '"output_format": "meegqc", '
                                                                  '"processed_subjects_policy": "skip", '
                                                                  '"timestamp": "<time>"}'},
     'calls': [['memory guard',
                1,
                ['sub-01_task-noise_meg.fif',
                 'sub-01_task-rest_meg.fif',
                 'sub-04_task-noise_meg.fif',
                 'sub-04_task-rest_meg.fif'],
                [['enabled', False], ['expansion', 11.0], ['mem_fraction', 0.5], ['mem_reserve_gb', None]]],
               ['Parallel', 1, []],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-noise_meg.fif',
                'compact',
                '<tmp>/out/MEEGqc/profiles/p1',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-rest_meg.fif',
                'compact',
                '<tmp>/out/MEEGqc/profiles/p1',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '04',
                'sub-04_task-noise_meg.fif',
                'compact',
                '<tmp>/out/MEEGqc/profiles/p1',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '04',
                'sub-04_task-rest_meg.fif',
                'compact',
                '<tmp>/out/MEEGqc/profiles/p1',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['summarize', '<tmp>/out/MEEGqc/profiles/p1', [], []],
               ['column descriptions', '<tmp>/out/MEEGqc/profiles/p1'],
               ['gqi', '<tmp>/out/MEEGqc/profiles/p1', '<repo>/meg_qc/settings/settings.ini'],
               ['timings',
                '<tmp>/out/MEEGqc/profiles/p1',
                3,
                'ds',
                1,
                ['setup', 'computing', 'dataset_summaries', 'run_files', 'gqi_tables', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/out/MEEGqc/profiles/p1'],
     'raised': None},
    'nothing_left': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Requested sub_list to process:  ['01']",
                '___MEGqc___: 2 of 2 recording(s) already written; processing the remaining 0',
                '___MEGqc___:  Nothing left to process for this dataset.',
                '___MEGqc___: Dataset summaries (meg) written: a recording was computed again.',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: all',
               '  Jobs: 2',
               '  Analysis mode: non-profile',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> INFO     Requested sub_list to process:  ['01']",
               '<now> INFO     2 of 2 recording(s) already written; processing the remaining 0',
               '<now> INFO     Nothing left to process for this dataset.',
               '<now> INFO     Dataset summaries (meg) written: a recording was computed again.',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. No warnings or errors.']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/.progress/sub-01.jsonl',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/derivatives/MEEGqc/profile_manifest.json',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif'],
     'contents': {'ds/derivatives/MEEGqc/profile_manifest.json': '{"analysis_id": null, "analysis_mode": '
                                                                 '"non-profile", "config_file_name": '
                                                                 '"settings.ini", "config_file_path": '
                                                                 '"config/desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                 '"existing_config_policy": "provided", '
                                                                 '"output_format": "meegqc", '
                                                                 '"processed_subjects_policy": "skip", '
                                                                 '"timestamp": "<time>"}'},
     'calls': [['summarize', '<tmp>/ds/derivatives/MEEGqc', [], []],
               ['write_for', '<tmp>/ds/derivatives/MEEGqc', [], 'Computed'],
               ['column descriptions', '<tmp>/ds/derivatives/MEEGqc'],
               ['gqi', '<tmp>/ds/derivatives/MEEGqc', '<repo>/meg_qc/settings/settings.ini'],
               ['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                0,
                'ds',
                None,
                ['setup', 'computing', 'dataset_summaries', 'run_files', 'gqi_tables', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    'rerun': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Requested sub_list to process:  ['01', '02']",
                "___MEGqc___:  These requested subjects were already processed before: ['01']",
                '___MEGqc___:  Rerun policy selected; all requested subjects will be processed.',
                '___MEGqc___: 4 recording(s) over 2 worker(s)',
                '___MEGqc___: Dataset summaries (meg) written: a recording was computed again.',
                '___MEGqc___: sub-01: 2 recording(s) written, 0 failed/skipped',
                '___MEGqc___: sub-02: 2 recording(s) written, 0 failed/skipped',
                'Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: all',
               '  Jobs: 2',
               '  Analysis mode: non-profile',
               '  Memory guard: on',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> INFO     Requested sub_list to process:  ['01', '02']",
               "<now> INFO     These requested subjects were already processed before: ['01']",
               '<now> INFO     Rerun policy selected; all requested subjects will be processed.',
               '<now> INFO     4 recording(s) over 2 worker(s)',
               '<now> INFO     Dataset summaries (meg) written: a recording was computed again.',
               '<now> INFO     sub-01: 2 recording(s) written, 0 failed/skipped',
               '<now> INFO     sub-02: 2 recording(s) written, 0 failed/skipped',
               '<now> INFO     Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. No warnings or errors.']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/.progress/sub-01.jsonl',
               'ds/derivatives/MEEGqc/.progress/sub-02.jsonl',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/derivatives/MEEGqc/profile_manifest.json',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif',
               'ds/sub-02/meg/sub-02_task-noise_meg.fif',
               'ds/sub-02/meg/sub-02_task-rest_meg.fif'],
     'contents': {'ds/derivatives/MEEGqc/profile_manifest.json': '{"analysis_id": null, "analysis_mode": '
                                                                 '"non-profile", "config_file_name": '
                                                                 '"settings.ini", "config_file_path": '
                                                                 '"config/desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                 '"existing_config_policy": "provided", '
                                                                 '"output_format": "meegqc", '
                                                                 '"processed_subjects_policy": "rerun", '
                                                                 '"timestamp": "<time>"}'},
     'calls': [['memory guard',
                2,
                ['sub-01_task-noise_meg.fif',
                 'sub-01_task-rest_meg.fif',
                 'sub-02_task-noise_meg.fif',
                 'sub-02_task-rest_meg.fif'],
                [['enabled', True], ['expansion', 11.0], ['mem_fraction', 0.5], ['mem_reserve_gb', None]]],
               ['Parallel', 2, []],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-noise_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-rest_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '02',
                'sub-02_task-noise_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '02',
                'sub-02_task-rest_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['summarize',
                '<tmp>/ds/derivatives/MEEGqc',
                ['sub-01_task-noise', 'sub-01_task-rest', 'sub-02_task-noise', 'sub-02_task-rest'],
                [True]],
               ['write_for',
                '<tmp>/ds/derivatives/MEEGqc',
                ['sub-01_task-noise', 'sub-01_task-rest', 'sub-02_task-noise', 'sub-02_task-rest'],
                'Computed'],
               ['column descriptions', '<tmp>/ds/derivatives/MEEGqc'],
               ['gqi', '<tmp>/ds/derivatives/MEEGqc', '<repo>/meg_qc/settings/settings.ini'],
               ['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                4,
                'ds',
                2,
                ['setup', 'computing', 'dataset_summaries', 'run_files', 'gqi_tables', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    'all_processed': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Requested sub_list to process:  ['01']",
                "___MEGqc___:  These requested subjects were already processed before: ['01']",
                '___MEGqc___:  Subjects to process after skip policy: []',
                '___MEGqc___:  All requested subjects are already processed for this approach; nothing to do. Use '
                'processed_subjects_policy="rerun" to recompute them, or analysis_mode="new-profile" for a fresh '
                'profile.',
                '___MEGqc___: keep_temp_on_error=True, preserving temporary files under '
                '<tmp>/ds/derivatives/MEEGqc/.tmp',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               "  Subjects: ['01']",
               '  Jobs: 5',
               '  Analysis mode: non-profile',
               '  Memory guard: on',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> INFO     Requested sub_list to process:  ['01']",
               "<now> INFO     These requested subjects were already processed before: ['01']",
               '<now> INFO     Subjects to process after skip policy: []',
               '<now> INFO     All requested subjects are already processed for this approach; nothing to do. Use '
               'processed_subjects_policy="rerun" to recompute them, or analysis_mode="new-profile" for a fresh '
               'profile.',
               '<now> INFO     keep_temp_on_error=True, preserving temporary files under '
               '<tmp>/ds/derivatives/MEEGqc/.tmp',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. No warnings or errors.']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/.progress/sub-01.jsonl',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif'],
     'contents': {},
     'calls': [['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                0,
                'ds',
                None,
                ['setup', 'finish'],
                'Run',
                2,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    'no_subjects': {'stdout': ['___MEGqc___:  DS path: <tmp>/empty',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                '___MEGqc___:  No subjects with recordings found in this data set.',
                '___MEGqc___:  No valid subjects to process for this dataset.',
                '___MEGqc___: Calculation of empty took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/empty/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/empty/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/empty',
               '  Output: <tmp>/empty/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: all',
               '  Jobs: 5',
               '  Analysis mode: non-profile',
               '  Memory guard: on',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               '<now> INFO     No subjects with recordings found in this data set.',
               '<now> INFO     No valid subjects to process for this dataset.',
               '<now> INFO     Calculation of empty took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/empty/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. No warnings or errors.']],
     'files': ['empty/dataset_description.json',
               'empty/derivatives/MEEGqc/dataset_description.json',
               'empty/derivatives/MEEGqc/logs/<started>_calculation.log',
               'empty/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'empty/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv'],
     'contents': {},
     'calls': [['timings',
                '<tmp>/empty/derivatives/MEEGqc',
                0,
                'empty',
                None,
                ['setup', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/empty/derivatives/MEEGqc'],
     'raised': None},
    'stopped': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Requested sub_list to process:  ['01']",
                "___MEGqc___:  These requested subjects were already processed before: ['01']",
                '___MEGqc___: keep_temp_on_error=True, preserving temporary files under '
                '<tmp>/ds/derivatives/MEEGqc/.tmp',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: all',
               '  Jobs: 5',
               '  Analysis mode: non-profile',
               '  Memory guard: on',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> INFO     Requested sub_list to process:  ['01']",
               "<now> INFO     These requested subjects were already processed before: ['01']",
               '<now> INFO     keep_temp_on_error=True, preserving temporary files under '
               '<tmp>/ds/derivatives/MEEGqc/.tmp',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               '<now> ERROR    The run stopped: RuntimeError: Already-processed subjects detected and '
               "processed_subjects_policy='stop'. Use 'skip' or 'rerun' to continue.",
               'Finished <time>. <n> error line(s), 0 warning line(s).']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/.progress/sub-01.jsonl',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif'],
     'contents': {},
     'calls': [['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                0,
                'ds',
                None,
                ['finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': None,
     'raised': "RuntimeError: Already-processed subjects detected and processed_subjects_policy='stop'. Use 'skip' "
               "or 'rerun' to continue."},
    'latest_saved': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  '
                '<tmp>/ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
                "___MEGqc___:  Requested sub_list to process:  ['01']",
                '___MEGqc___: 2 recording(s) over 5 worker(s)',
                '___MEGqc___: Dataset summaries (meg) written: a recording was computed again.',
                '___MEGqc___: sub-01: 2 recording(s) written, 0 failed/skipped',
                'Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: all',
               '  Jobs: 5',
               '  Analysis mode: non-profile',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  '
               '<tmp>/ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               "<now> INFO     Requested sub_list to process:  ['01']",
               '<now> INFO     2 recording(s) over 5 worker(s)',
               '<now> INFO     Dataset summaries (meg) written: a recording was computed again.',
               '<now> INFO     sub-01: 2 recording(s) written, 0 failed/skipped',
               '<now> INFO     Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. No warnings or errors.']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/.progress/sub-01.jsonl',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/derivatives/MEEGqc/profile_manifest.json',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif',
               'given settings.ini'],
     'contents': {'ds/derivatives/MEEGqc/profile_manifest.json': '{"analysis_id": null, "analysis_mode": '
                                                                 '"non-profile", "config_file_name": '
                                                                 '"desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                 '"config_file_path": '
                                                                 '"config/desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                 '"existing_config_policy": "latest_saved", '
                                                                 '"output_format": "meegqc", '
                                                                 '"processed_subjects_policy": "skip", '
                                                                 '"timestamp": "<time>"}'},
     'calls': [['memory guard',
                5,
                ['sub-01_task-noise_meg.fif', 'sub-01_task-rest_meg.fif'],
                [['enabled', False], ['expansion', 11.0], ['mem_fraction', 0.5], ['mem_reserve_gb', None]]],
               ['Parallel', 5, []],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-noise_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '01',
                'sub-01_task-rest_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag'],
                True],
               ['summarize', '<tmp>/ds/derivatives/MEEGqc', ['sub-01_task-noise', 'sub-01_task-rest'], [True]],
               ['write_for', '<tmp>/ds/derivatives/MEEGqc', ['sub-01_task-noise', 'sub-01_task-rest'], 'Computed'],
               ['column descriptions', '<tmp>/ds/derivatives/MEEGqc'],
               ['gqi',
                '<tmp>/ds/derivatives/MEEGqc',
                '<tmp>/ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini'],
               ['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                2,
                'ds',
                5,
                ['setup', 'computing', 'dataset_summaries', 'run_files', 'gqi_tables', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    'unreadable_settings': {'stdout': [],
     'logs': [],
     'files': ['ds/dataset_description.json',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif',
               'given settings.ini'],
     'contents': {},
     'calls': [],
     'returned': None,
     'raised': 'ValueError: The settings file <tmp>/given settings.ini could not be read: [STD] std_lvl = high: it '
               'must be a whole number.'},
    'unknown_policy': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: all',
               '  Jobs: 5',
               '  Analysis mode: non-profile',
               '  Memory guard: on',
               '',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               "<now> ERROR    The run stopped: ValueError: Invalid existing_config_policy 'newest'. Supported: "
               'latest_saved, provided, stop.',
               'Finished <time>. <n> error line(s), 0 warning line(s).']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif'],
     'contents': {},
     'calls': [['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                0,
                'ds',
                None,
                ['finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': None,
     'raised': "ValueError: Invalid existing_config_policy 'newest'. Supported: latest_saved, provided, stop."},
    # M3.0d (2026-11-30): requested subjects the dataset lacks are named, and a run with none of them
    # there says nothing was computed (it said they were all processed already).
    'subjects_missing': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Could NOT find these subs in your data set. Check the subject IDs: ['98', '99']",
                '___MEGqc___:  None of the requested subjects is in this data set: nothing was computed for it.',
                '___MEGqc___:  No valid subjects to process for this dataset.',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               "  Subjects: ['98', '99']",
               '  Jobs: 5',
               '  Analysis mode: non-profile',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> WARNING  Could NOT find these subs in your data set. Check the subject IDs: ['98', '99']",
               '<now> INFO     None of the requested subjects is in this data set: nothing was computed for it.',
               '<now> INFO     No valid subjects to process for this dataset.',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. 0 error line(s), 1 warning line(s).']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif',
               'ds/sub-02/meg/sub-02_task-noise_meg.fif',
               'ds/sub-02/meg/sub-02_task-rest_meg.fif'],
     'contents': {},
     'calls': [['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                0,
                'ds',
                None,
                ['setup', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    'subject_missing': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Could NOT find these subs in your data set. Check the subject IDs: ['sub-01']",
                '___MEGqc___:  None of the requested subjects is in this data set: nothing was computed for it.',
                '___MEGqc___:  No valid subjects to process for this dataset.',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: sub-01',
               '  Jobs: 5',
               '  Analysis mode: non-profile',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> WARNING  Could NOT find these subs in your data set. Check the subject IDs: ['sub-01']",
               '<now> INFO     None of the requested subjects is in this data set: nothing was computed for it.',
               '<now> INFO     No valid subjects to process for this dataset.',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. 0 error line(s), 1 warning line(s).']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif'],
     'contents': {},
     'calls': [['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                0,
                'ds',
                None,
                ['setup', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    'some_subjects_missing': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Could NOT find these subs in your data set. Check the subject IDs: ['99']",
                "___MEGqc___:  Requested subjects found in your data set: ['02'] Only these subjects will be "
                'processed.',
                "___MEGqc___:  Requested sub_list to process:  ['02']",
                '___MEGqc___: 2 recording(s) over 1 worker(s)',
                '___MEGqc___: Dataset summaries (meg) written: a recording was computed again.',
                '___MEGqc___: sub-02: 2 recording(s) written, 0 failed/skipped',
                'Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               "  Subjects: ['99', '02']",
               '  Jobs: 1',
               '  Analysis mode: non-profile',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> WARNING  Could NOT find these subs in your data set. Check the subject IDs: ['99']",
               "<now> INFO     Requested subjects found in your data set: ['02'] Only these subjects will be "
               'processed.',
               "<now> INFO     Requested sub_list to process:  ['02']",
               '<now> INFO     2 recording(s) over 1 worker(s)',
               '<now> INFO     Dataset summaries (meg) written: a recording was computed again.',
               '<now> INFO     sub-02: 2 recording(s) written, 0 failed/skipped',
               '<now> INFO     Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. 0 error line(s), 1 warning line(s).']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/.progress/sub-02.jsonl',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/derivatives/MEEGqc/profile_manifest.json',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif',
               'ds/sub-02/meg/sub-02_task-noise_meg.fif',
               'ds/sub-02/meg/sub-02_task-rest_meg.fif'],
     'contents': {'ds/derivatives/MEEGqc/profile_manifest.json': '{"analysis_id": null, "analysis_mode": '
                                                                 '"non-profile", "config_file_name": '
                                                                 '"settings.ini", "config_file_path": '
                                                                 '"config/desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                 '"existing_config_policy": "provided", '
                                                                 '"output_format": "meegqc", '
                                                                 '"processed_subjects_policy": "skip", '
                                                                 '"timestamp": "<time>"}'},
     'calls': [['memory guard',
                1,
                ['sub-02_task-noise_meg.fif', 'sub-02_task-rest_meg.fif'],
                [['enabled', False], ['expansion', 11.0], ['mem_fraction', 0.5], ['mem_reserve_gb', None]]],
               ['Parallel', 1, []],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '02',
                'sub-02_task-noise_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '02',
                'sub-02_task-rest_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['summarize', '<tmp>/ds/derivatives/MEEGqc', ['sub-02_task-noise', 'sub-02_task-rest'], [True]],
               ['write_for', '<tmp>/ds/derivatives/MEEGqc', ['sub-02_task-noise', 'sub-02_task-rest'], 'Computed'],
               ['column descriptions', '<tmp>/ds/derivatives/MEEGqc'],
               ['gqi', '<tmp>/ds/derivatives/MEEGqc', '<repo>/meg_qc/settings/settings.ini'],
               ['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                2,
                'ds',
                1,
                ['setup', 'computing', 'dataset_summaries', 'run_files', 'gqi_tables', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    'missing_and_processed': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                "___MEGqc___:  Could NOT find these subs in your data set. Check the subject IDs: ['99']",
                "___MEGqc___:  Requested subjects found in your data set: ['01'] Only these subjects will be "
                'processed.',
                "___MEGqc___:  Requested sub_list to process:  ['01']",
                "___MEGqc___:  These requested subjects were already processed before: ['01']",
                '___MEGqc___:  Subjects to process after skip policy: []',
                '___MEGqc___:  All requested subjects are already processed for this approach; nothing to do. Use '
                'processed_subjects_policy="rerun" to recompute them, or analysis_mode="new-profile" for a fresh '
                'profile.',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               "  Subjects: ['01', '99']",
               '  Jobs: 5',
               '  Analysis mode: non-profile',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               "<now> WARNING  Could NOT find these subs in your data set. Check the subject IDs: ['99']",
               "<now> INFO     Requested subjects found in your data set: ['01'] Only these subjects will be "
               'processed.',
               "<now> INFO     Requested sub_list to process:  ['01']",
               "<now> INFO     These requested subjects were already processed before: ['01']",
               '<now> INFO     Subjects to process after skip policy: []',
               '<now> INFO     All requested subjects are already processed for this approach; nothing to do. Use '
               'processed_subjects_policy="rerun" to recompute them, or analysis_mode="new-profile" for a fresh '
               'profile.',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. 0 error line(s), 1 warning line(s).']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/.progress/sub-01.jsonl',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif'],
     'contents': {},
     'calls': [['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                0,
                'ds',
                None,
                ['setup', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    # M3.0e (2026-11-30): requested indexes beyond the dataset's subjects are named as indexes, with how
    # many subjects it has (they stopped the run with IndexError); a negative one counts from the end.
    'indexes_missing': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                '___MEGqc___:  Could NOT find these subject indexes in your data set, which has 2 subject(s): [2, '
                '-3]',
                '___MEGqc___:  None of the requested subjects is in this data set: nothing was computed for it.',
                '___MEGqc___:  No valid subjects to process for this dataset.',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: [2, -3]',
               '  Jobs: 5',
               '  Analysis mode: non-profile',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               '<now> WARNING  Could NOT find these subject indexes in your data set, which has 2 subject(s): [2, '
               '-3]',
               '<now> INFO     None of the requested subjects is in this data set: nothing was computed for it.',
               '<now> INFO     No valid subjects to process for this dataset.',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. 0 error line(s), 1 warning line(s).']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif',
               'ds/sub-02/meg/sub-02_task-noise_meg.fif',
               'ds/sub-02/meg/sub-02_task-rest_meg.fif'],
     'contents': {},
     'calls': [['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                0,
                'ds',
                None,
                ['setup', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
    'some_indexes_missing': {'stdout': ['___MEGqc___:  DS path: <tmp>/ds',
                '___MEGqc___:  Using the settings file:  <repo>/meg_qc/settings/settings.ini',
                '___MEGqc___:  Could NOT find these subject indexes in your data set, which has 2 subject(s): [5]',
                "___MEGqc___:  Requested subjects found in your data set: ['02'] Only these subjects will be "
                'processed.',
                "___MEGqc___:  Requested sub_list to process:  ['02']",
                '___MEGqc___: 2 recording(s) over 1 worker(s)',
                '___MEGqc___: Dataset summaries (meg) written: a recording was computed again.',
                '___MEGqc___: sub-02: 2 recording(s) written, 0 failed/skipped',
                'Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
                '___MEGqc___: Calculation of ds took <duration>.',
                '___MEGqc___: Timings written to '
                '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
                '<started>_calculation_stages.tsv',
                '___MEGqc___: Log written to <tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation.log',
                '---------------------------------------------------------------',
                'CALCULATION MODULE FINISHED in <duration>.'],
     'logs': [['  Dataset: <tmp>/ds',
               '  Output: <tmp>/ds/derivatives/MEEGqc',
               '  File layout: meegqc',
               '  Settings: <repo>/meg_qc/settings/settings.ini',
               '  Subjects: [5, -1]',
               '  Jobs: 1',
               '  Analysis mode: non-profile',
               '  Memory guard: off',
               '',
               '<now> INFO     Using the settings file:  <repo>/meg_qc/settings/settings.ini',
               '<now> WARNING  Could NOT find these subject indexes in your data set, which has 2 subject(s): [5]',
               "<now> INFO     Requested subjects found in your data set: ['02'] Only these subjects will be "
               'processed.',
               "<now> INFO     Requested sub_list to process:  ['02']",
               '<now> INFO     2 recording(s) over 1 worker(s)',
               '<now> INFO     Dataset summaries (meg) written: a recording was computed again.',
               '<now> INFO     sub-02: 2 recording(s) written, 0 failed/skipped',
               '<now> INFO     Removing directory: <tmp>/ds/derivatives/MEEGqc/.tmp',
               '<now> INFO     Calculation of ds took <duration>.',
               '<now> INFO     Timings written to '
               '<tmp>/ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv and '
               '<started>_calculation_stages.tsv',
               '',
               'Finished <time>. 0 error line(s), 1 warning line(s).']],
     'files': ['ds/dataset_description.json',
               'ds/derivatives/MEEGqc/.progress/sub-02.jsonl',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.ini',
               'ds/derivatives/MEEGqc/config/desc-UsedSettingsDate<D>Time<T>_settings.json',
               'ds/derivatives/MEEGqc/dataset_description.json',
               'ds/derivatives/MEEGqc/logs/<started>_calculation.log',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_stages.tsv',
               'ds/derivatives/MEEGqc/logs/<started>_calculation_timings.tsv',
               'ds/derivatives/MEEGqc/profile_manifest.json',
               'ds/sub-01/meg/sub-01_task-noise_meg.fif',
               'ds/sub-01/meg/sub-01_task-rest_meg.fif',
               'ds/sub-02/meg/sub-02_task-noise_meg.fif',
               'ds/sub-02/meg/sub-02_task-rest_meg.fif'],
     'contents': {'ds/derivatives/MEEGqc/profile_manifest.json': '{"analysis_id": null, "analysis_mode": '
                                                                 '"non-profile", "config_file_name": '
                                                                 '"settings.ini", "config_file_path": '
                                                                 '"config/desc-UsedSettingsDate<D>Time<T>_settings.ini", '
                                                                 '"existing_config_policy": "provided", '
                                                                 '"output_format": "meegqc", '
                                                                 '"processed_subjects_policy": "skip", '
                                                                 '"timestamp": "<time>"}'},
     'calls': [['memory guard',
                1,
                ['sub-02_task-noise_meg.fif', 'sub-02_task-rest_meg.fif'],
                [['enabled', False], ['expansion', 11.0], ['mem_fraction', 0.5], ['mem_reserve_gb', None]]],
               ['Parallel', 1, []],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '02',
                'sub-02_task-noise_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['recording',
                True,
                [],
                ['all_qc_params',
                 'analysis',
                 'data_file',
                 'duration_format',
                 'internal_qc_params',
                 'run_log',
                 'settings_sha256',
                 'sub'],
                '02',
                'sub-02_task-rest_meg.fif',
                'compact',
                '<tmp>/ds/derivatives/MEEGqc',
                64,
                ['mag', 'grad', 'eeg'],
                True],
               ['summarize', '<tmp>/ds/derivatives/MEEGqc', ['sub-02_task-noise', 'sub-02_task-rest'], [True]],
               ['write_for', '<tmp>/ds/derivatives/MEEGqc', ['sub-02_task-noise', 'sub-02_task-rest'], 'Computed'],
               ['column descriptions', '<tmp>/ds/derivatives/MEEGqc'],
               ['gqi', '<tmp>/ds/derivatives/MEEGqc', '<repo>/meg_qc/settings/settings.ini'],
               ['timings',
                '<tmp>/ds/derivatives/MEEGqc',
                2,
                'ds',
                1,
                ['setup', 'computing', 'dataset_summaries', 'run_files', 'gqi_tables', 'finish'],
                'Run',
                1,
                0,
                ['name', 'phases', 'run', 'span', 'workers']]],
     'returned': ['<tmp>/ds/derivatives/MEEGqc'],
     'raised': None},
}


@pytest.mark.parametrize("case", list(EXPECTED))
def test_the_run_prints_logs_writes_and_calls_exactly_what_it_did(case, tmp_path, monkeypatch, capsys):
    got = run_case(case, tmp_path, monkeypatch, capsys)
    for part in EXPECTED[case]:
        assert got[part] == EXPECTED[case][part], part
    assert set(got) == set(EXPECTED[case])


def test_every_case_is_pinned():
    assert set(CASES) == set(EXPECTED)


@pytest.mark.parametrize("chosen, computed, said", [
    (["mag", "eeg"], (True, True), "[GENERAL] ch_types names both MEG and EEG channels: processing all files."),
    (["eeg"], (False, True), "[GENERAL] ch_types names EEG channels: processing EEG files only."),
    (["grad"], (True, False), "[GENERAL] ch_types names MEG channels: processing MEG files only."),
    ([], (True, False), "Defaulting to MEG files. Set [GENERAL] ch_types = eeg in the settings file to process EEG "
                        "instead."),
])
def test_a_subject_with_meg_and_eeg_files_names_the_setting_that_chooses(chosen, computed, said, capsys):
    # The log names the setting as the settings file names it, never "config" (C5's defect 3).
    assert raw_recordings._modalities_resolved(True, True, chosen) == computed
    assert capsys.readouterr().out == f"___MEGqc___: Multimodal dataset detected (MEG + EEG). {said}\n"
