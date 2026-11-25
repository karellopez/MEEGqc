"""Work is parallelized per recording, not per subject.

Subject-level parallelism left workers idle whenever subjects had uneven
numbers of runs -- which is what the old --hungry-job flag patched over by
lending a subject its finished siblings' slots. Making the recording the unit
removes the problem rather than managing it, and these tests pin the properties
that depend on it.
"""
from __future__ import annotations



from pathlib import Path

from meg_qc.calculation import meg_qc_pipeline as pipe
from meg_qc.calculation.recording_progress import RecordingProgress, recording_id
from meg_qc.outputs import Analysis


def _analysis(root):
    root = Path(root)
    return Analysis(root=root, source=root, dataset=root.parent)


# ── the flag is gone as a behavior ──────────────────────────────────────

def test_slot_machinery_is_gone():
    """The slot registry existed only to ration idle subject slots."""
    import meg_qc.calculation.resource_budget as rb
    for name in ("SlotRegistry", "inner_budget", "idle_slots", "_file_lock"):
        assert not hasattr(rb, name), f"{name} should have been removed"


def test_memory_guard_survives():
    """The guard is still there -- it just asks one question now."""
    import meg_qc.calculation.resource_budget as rb
    for name in ("effective_jobs", "memory_budget", "recording_size_bytes",
                 "memory_available_bytes"):
        assert hasattr(rb, name), f"{name} must stay"


def test_hungry_job_flag_is_gone():
    """It described subject-level scheduling that no longer exists."""
    import inspect
    assert "hungry_job" not in inspect.signature(pipe.make_derivative_meg_qc).parameters
    from meg_qc.test import run_calculation_dispatch
    assert "hungry_job" not in inspect.signature(run_calculation_dispatch).parameters


# ── what a worker gets ───────────────────────────────────────────────────

def test_worker_functions_are_module_level():
    """cloudpickle ships module-level functions by reference, so a task does
    not carry the function's code and enclosing scope with it."""
    for fn in (pipe.process_one_recording, pipe.process_one_recording_safe,
               pipe._compute_one_recording, pipe._write_recording):
        assert fn.__qualname__ == fn.__name__, (
            f"{fn.__name__} is nested ({fn.__qualname__}); it must be module level")


def test_a_worker_loads_no_dataset(monkeypatch, tmp_path):
    """A task carries its recording's file and the Analysis; writing goes
    through meg_qc.outputs, so a worker needs no ancpbids dataset (it loaded
    one per process, with every output in derivatives/, before 2.2 step 3)."""
    import ancpbids

    def no_load(*a, **k):
        raise AssertionError("a worker loaded a dataset")

    monkeypatch.setattr(ancpbids, "load_dataset", no_load)
    seen = {}

    def fake_compute(data_file, **kw):
        seen.update(kw, file=data_file)
        return {"ok": False, "skip": {"metric": "initial_processing", "file": data_file}}

    monkeypatch.setattr(pipe, "_compute_one_recording", fake_compute)
    out = pipe.process_one_recording(
        sub="01", data_file="/d/sub-01_task-rest_meg.fif", analysis=_analysis(tmp_path),
        all_qc_params={}, internal_qc_params={})
    assert out["status"] == "skipped" and seen["file"] == "/d/sub-01_task-rest_meg.fif"
    assert seen["recording"].stem == "sub-01_task-rest" and seen["analysis"] == _analysis(tmp_path)


# ── the work list ────────────────────────────────────────────────────────

def _build_work(subject_files, progress_root, policy="skip"):
    """Mirror of the dispatch loop's work-list construction."""
    work = []
    for sub, files in subject_files.items():
        prog = RecordingProgress(_analysis(progress_root), sub)
        if policy == "rerun":
            prog.reset()
        done = prog.completed()
        for f in files:
            if recording_id(f) not in done:
                work.append((sub, f))
    return work


def test_work_list_is_flat_across_subjects(tmp_path):
    """One queue for the whole dataset: a worker finishing a short recording
    takes the next one rather than waiting on its subject's slowest sibling."""
    subject_files = {
        "01": [f"/d/sub-01_run-{i:02d}_meg.fif" for i in range(50)],
        "02": [f"/d/sub-02_run-{i:02d}_meg.fif" for i in range(2)],
    }
    work = _build_work(subject_files, str(tmp_path))
    assert len(work) == 52
    assert {w[0] for w in work} == {"01", "02"}


def test_work_list_skips_already_written_recordings(tmp_path):
    files = [f"/d/sub-01_run-{i:02d}_meg.fif" for i in range(5)]
    p = RecordingProgress(_analysis(tmp_path), "01")
    p.record(files[0], "ok")
    p.record(files[3], "partial", [{"metric": "PSD"}])

    work = _build_work({"01": files}, str(tmp_path))
    assert [w[1] for w in work] == [files[1], files[2], files[4]]


def test_failed_recordings_are_retried(tmp_path):
    files = [f"/d/sub-01_run-{i:02d}_meg.fif" for i in range(3)]
    p = RecordingProgress(_analysis(tmp_path), "01")
    p.record(files[0], "ok")
    p.record(files[1], "failed", [{"metric": "write_derivative"}])
    p.record(files[2], "skipped")

    work = _build_work({"01": files}, str(tmp_path))
    assert [w[1] for w in work] == [files[1], files[2]]


def test_rerun_policy_reprocesses_everything(tmp_path):
    files = [f"/d/sub-01_run-{i:02d}_meg.fif" for i in range(4)]
    p = RecordingProgress(_analysis(tmp_path), "01")
    for f in files:
        p.record(f, "ok")

    work = _build_work({"01": files}, str(tmp_path), policy="rerun")
    assert len(work) == 4


def test_a_recording_no_output_can_be_named_after_fails_before_it_is_computed(monkeypatch, tmp_path):
    """ancpbids raised at the write, after every metric was computed; the
    name is checked first now, and the recording is recorded as failed (a
    later run retries it), with the reason."""
    computed = []
    monkeypatch.setattr(pipe, "_compute_one_recording", lambda *a, **k: computed.append(1))
    out = pipe.process_one_recording_safe(
        run_log="2026-11-25_193347_calculation", sub="01",
        data_file="/d/sub-01_foo-1_task-rest_meg.fif", analysis=_analysis(tmp_path),
        all_qc_params={}, internal_qc_params={})
    assert out["status"] == "failed" and not computed
    assert "'foo' is not a BIDS entity" in out["errors"][0]["error_message"]
    assert "log_path" not in out, "no recording log can be named for it either"
    assert RecordingProgress(_analysis(tmp_path), "01").completed() == set()
    assert len(RecordingProgress(_analysis(tmp_path), "01").errors()) == 1


def test_a_recording_s_log_is_named_by_its_kind(monkeypatch, tmp_path):
    monkeypatch.setattr(pipe, "process_one_recording",
                        lambda **kw: {"sub": "01", "status": "ok", "errors": []})
    out = pipe.process_one_recording_safe(
        run_log="2026-11-25_193347_calculation", sub="01",
        data_file="/d/sub-01_ses-2_task-rest_run-01_meg.fif", analysis=_analysis(tmp_path),
        all_qc_params={}, internal_qc_params={})
    assert out["log_path"] == str(tmp_path / "logs" / "2026-11-25_193347_calculation"
                                  / "sub-01_ses-2_task-rest_run-01_meg.log")


def test_safe_wrapper_contains_a_crash(monkeypatch, tmp_path):
    """One bad recording must not take down the pool."""
    def boom(**kw):
        raise RuntimeError("worker exploded")

    monkeypatch.setattr(pipe, "process_one_recording", boom)
    out = pipe.process_one_recording_safe(
        sub="01", data_file="/d/sub-01_task-a_meg.fif", analysis=_analysis(tmp_path),
        all_qc_params={}, internal_qc_params={})
    assert out["status"] == "failed"
    assert "worker exploded" in out["errors"][0]["error_message"]
    # ...and it is recorded, so a rerun retries that recording.
    assert RecordingProgress(_analysis(tmp_path), "01").completed() == set()
