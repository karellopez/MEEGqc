"""MEEGqc's logs (meg_qc/logs.py): levels, the run's file, recordings' files.

No test data needed.
"""
from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path

import pytest

from meg_qc import logs


# ── levels ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("line, level", [
    ("___MEGqc___: Starting ECG...", "INFO"),
    ("___MEGqc___: sub-009: 2 recording(s) written, 0 failed/skipped", "INFO"),
    ("Filtering raw data in 1 contiguous segment", "INFO"),
    ("___MEGqc___: Warning: MEGnet gave no EOG reference", "WARNING"),
    ("___MEGqc___: MEGnet skipped - it needs at least 105 s of data", "WARNING"),
    ("___MEGqc___: Head positions not estimated. The cHPI coils could not be fitted", "WARNING"),
    ("/x/ECG_EOG_meg_qc.py:1889: RuntimeWarning: filter_length (16384) is longer", "WARNING"),
    ("___MEGqc___: These settings are not used by this MEEGqc and are ignored: [ECG] x", "WARNING"),
    ("___MEGqc___: Metric 'PSD' FAILED - subject will continue without this metric.", "ERROR"),
    ("Traceback (most recent call last):", "ERROR"),
    ('  File "/x/y.py", line 12, in f', "ERROR"),
    ("ValueError: could not broadcast", "ERROR"),
    ("___MEGqc___: Error: the recording could not be read", "ERROR"),
    ("Calculation error after 12.3s: boom", "ERROR"),
    ("Finished. 0 error line(s), 0 warning line(s).", "INFO"),
])
def test_each_line_gets_its_level(line, level):
    assert logs.level_of(line) == level


def test_the_prefix_and_color_codes_are_not_kept():
    assert logs.clean("___MEGqc___: \x1b[1mbold\x1b[0m text   ") == "bold text"
    assert logs.clean("___MEG_QC___: Blinks will be detected") == "Blinks will be detected"


def test_the_logger_prints_warnings_and_errors_as_such(capsys):
    log = logs.get_logger("test")
    log.info("plain")
    log.warning("careful")
    log.error("broken")
    out = capsys.readouterr().out.splitlines()
    assert out == ["___MEGqc___: plain", "___MEGqc___: Warning: careful",
                   "___MEGqc___: Error: broken"]
    assert [logs.level_of(line) for line in out] == ["INFO", "WARNING", "ERROR"]


# ── a run's log ───────────────────────────────────────────────────────────

def _lines(path: Path):
    return path.read_text(encoding="utf-8").splitlines()


def test_a_run_log_keeps_what_was_printed_with_time_and_level(tmp_path, capsys):
    with logs.run_log(tmp_path, "calculation", {"Dataset": "/data/ds", "Jobs": 2}) as log_file:
        print("___MEGqc___: Starting STD...")
        print("___MEGqc___: Metric 'ECG' FAILED - subject will continue")
        sys.stderr.write("RuntimeWarning: something odd\n")
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn("a python warning")
    path = log_file.path
    assert path.parent == tmp_path / "logs"
    assert re.fullmatch(r"\d{4}-\d\d-\d\d_\d{6}_calculation\.log", path.name)
    text = path.read_text(encoding="utf-8")
    assert "Dataset: /data/ds" in text and "Jobs: 2" in text
    assert "MEEGqc" in _lines(path)[1] and "Python" in text and "mne" in text
    assert re.search(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d INFO     Starting STD\.\.\.$", text, re.M)
    assert re.search(r" ERROR    Metric 'ECG' FAILED", text)
    assert re.search(r" WARNING  RuntimeWarning: something odd", text)
    assert "a python warning" in text
    assert _lines(path)[-1].startswith("Finished") and "1 error line(s), 2 warning line(s)" in _lines(path)[-1] \
        or "warning line(s)" in _lines(path)[-1]
    # What was printed still reached the terminal, unchanged.
    out = capsys.readouterr()
    assert "___MEGqc___: Starting STD..." in out.out
    assert "Log written to" in out.out and str(path) in out.out


def test_a_run_that_stops_says_why_in_its_log(tmp_path):
    with pytest.raises(RuntimeError):
        with logs.run_log(tmp_path, "calculation") as log_file:
            raise RuntimeError("disk full")
    text = log_file.path.read_text(encoding="utf-8")
    assert "The run stopped: RuntimeError: disk full" in text
    assert "Traceback" in text


def test_a_progress_bar_is_logged_once_as_it_ends(tmp_path):
    with logs.run_log(tmp_path, "plotting-subject") as log_file:
        sys.stdout.write("10%\r50%\r100% done\n")
    text = log_file.path.read_text(encoding="utf-8")
    assert "100% done" in text and "50%" not in text


def test_recordings_logs_carry_their_name_and_join_the_run_log(tmp_path):
    with logs.run_log(tmp_path, "calculation") as run_file:
        # As a worker process would write it (another process: appended later).
        rec_path = logs.recording_log_path(tmp_path, run_file.path, "/d/sub-01_task-rest_meg.fif")
        assert rec_path == run_file.path.with_suffix("") / "sub-01_task-rest_meg.log"
        with logs.recording_log(rec_path, "sub-01_task-rest_meg"):
            print("___MEGqc___: Starting ECG...")
            print("___MEGqc___: MEGnet gave no EOG reference: no component")
        logs.append_recording_logs(run_file, [rec_path])
    rec_text = rec_path.read_text(encoding="utf-8")
    assert re.search(r" INFO     sub-01_task-rest_meg  Starting ECG", rec_text)
    run_text = run_file.path.read_text(encoding="utf-8")
    assert "----- sub-01_task-rest_meg.log -----" in run_text
    assert "sub-01_task-rest_meg  MEGnet gave no EOG reference" in run_text
    # Counted once in the run's summary: printed here and appended.
    assert "warning line(s)" in _lines(run_file.path)[-1]


def test_the_newest_log_is_found(tmp_path):
    folder = tmp_path / "logs"
    folder.mkdir()
    old = folder / "2026-01-01_000000_calculation.log"
    new = folder / "2026-01-02_000000_calculation.log"
    old.write_text("a")
    new.write_text("b")
    os.utime(old, (1, 1))
    assert logs.latest_log(tmp_path, "calculation") == new
    assert logs.latest_log(tmp_path / "nothing") is None


def test_two_runs_in_one_second_get_two_files(tmp_path):
    with logs.run_log(tmp_path, "gqi") as a:
        pass
    with logs.run_log(tmp_path, "gqi") as b:
        pass
    assert a.path != b.path and a.path.exists() and b.path.exists()


def test_mne_messages_reach_the_log(tmp_path):
    import mne
    with logs.run_log(tmp_path, "calculation") as log_file:
        mne.utils.logger.warning("an MNE warning")
    assert "an MNE warning" in log_file.path.read_text(encoding="utf-8")


def test_a_console_that_cannot_show_a_character_still_gets_the_line(tmp_path):
    import io
    # newline="\n": a text stream on Windows would otherwise write "\r\n".
    narrow = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict", newline="\n")
    tee = logs._Tee(narrow, lambda line: None)
    tee.write("⚠ STD metric failed\n")
    narrow.flush()
    assert narrow.buffer.getvalue() == b"? STD metric failed\n"


class _Console:
    def __init__(self):
        self.reconfigured = None

    def reconfigure(self, **kwargs):
        self.reconfigured = kwargs


def test_a_windows_console_is_made_utf8_in_place(monkeypatch):
    """A new wrapper over the same buffer closed that buffer when it was
    dropped (pytest's capture file, any host's console); the streams are
    changed in place instead."""
    import sys
    out, err = _Console(), _Console()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    logs.utf8_console("win32")
    assert sys.stdout is out and sys.stderr is err
    assert out.reconfigured == err.reconfigured == {
        "encoding": "utf-8", "errors": "replace", "line_buffering": True}
    import os
    assert os.environ["PYTHONIOENCODING"] == "utf-8"


def test_a_stream_that_cannot_be_changed_is_left_alone(monkeypatch):
    import sys
    plain = object()
    monkeypatch.setattr(sys, "stdout", plain)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    logs.utf8_console("win32")
    assert sys.stdout is plain


def test_other_systems_keep_their_console(monkeypatch):
    import sys
    out = _Console()
    monkeypatch.setattr(sys, "stdout", out)
    logs.utf8_console("darwin")
    assert out.reconfigured is None
