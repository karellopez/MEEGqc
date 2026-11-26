"""MEEGqc's logging: what a run says, kept in a file beside its results.

Every calculation, plotting and Global Quality Index run writes a log to
``<MEEGqc>/logs/<date>_<time>_<kind>.log`` (local time; ``kind``:
calculation, plotting-subject, plotting-dataset, plotting-qc, plotting-multi,
gqi). Each line carries the time, a level and, inside a recording's
processing, the recording it belongs to::

    2026-11-19 14:02:11 INFO     sub-009_task-rest_meg  Starting ECG...
    2026-11-19 14:02:13 WARNING  sub-009_task-rest_meg  MEGnet gave no EOG reference: ...

The file starts with what produced it (MEEGqc, Python, MNE, the system, the
command, the settings) and ends with how many warnings and errors there were.
Recordings processed in parallel write their own logs
(``logs/<run>/<recording>.log``), which are added to the run's log when the
run ends, so one file holds everything. Where each file goes is said by
:mod:`meg_qc.outputs` (kinds ``run_log``, ``recording_log``, ``timings``);
this module writes their lines.

What a run prints is logged as it is printed: MEEGqc's messages, MNE's,
Python warnings and tracebacks, without changing what the terminal (or the
GUI) shows. :func:`level_of` says which level a printed line is, and the GUI
uses the same function to color and filter it. New code logs through
:func:`get_logger`; its warnings and errors print as ``Warning:`` and
``Error:`` lines, so they read the same in the terminal, the GUI and the file.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import logging
import os
import platform
import re
import sys
import threading
from pathlib import Path
from typing import Callable, Iterator, List, Optional

from meg_qc.outputs import Found, found_for, read
from meg_qc.outputs.kinds import RUN_NAME, STARTED_FORMAT, fill

#: Levels, in the order the GUI offers them.
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

_PREFIX = re.compile(r"^\s*_{2,3}MEG_?[Qq][Cc]_{2,3}:\s*")
_ERROR = re.compile(
    r"(^Traceback \(most recent call last\)|^\s*\w*(Error|Exception)\b[:(]|\b[Ee]rror:|\b[Ee]rror after\b|"
    r"\bFAILED\b|\bfailed\b|^\s*File \".*\", line \d+|SKIPPING file|could not be loaded)")
_WARNING = re.compile(
    r"(\bWarning:|\bwarning\b|Warning\b|⚠|\bskipped\b|\bnot estimated\b|"
    r"\bnot used by this MEEGqc\b|\bgave no\b|\bunavailable\b|\bnot found\b|"
    r"\bcould not\b|\bstops?\b at|\bignored\b|\bDeprecat)", re.IGNORECASE)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
#: "0 failed/skipped", "0 error line(s)": a count of nothing is not a problem.
_NONE_OF = re.compile(
    r"\b0\s+(?:[A-Za-z]+/)?(?:failed|skipped|errors?|warnings?)(?:\s+line\(s\)|/\w+)?",
    re.IGNORECASE)


def level_of(line: str) -> str:
    """The level of a printed line: ``ERROR``, ``WARNING`` or ``INFO``.

    Lines MEEGqc's logger printed carry their level (``Warning:``,
    ``Error:``); older ``print`` messages, MNE's messages and tracebacks are
    judged by their words. Errors: tracebacks and lines that say something
    failed. Warnings: what was skipped, ignored, not found or not estimated.
    """
    text = _NONE_OF.sub("", _ANSI.sub("", line or ""))
    if _ERROR.search(text):
        return "ERROR"
    if _WARNING.search(text):
        return "WARNING"
    return "INFO"


def clean(line: str) -> str:
    """A printed line as the log file keeps it: no ``___MEGqc___:`` prefix,
    no terminal color codes, no trailing spaces."""
    return _PREFIX.sub("", _ANSI.sub("", line)).rstrip()


# ── the logger new code uses ─────────────────────────────────────────────

class _ConsoleFormatter(logging.Formatter):
    def format(self, record):
        message = record.getMessage()
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        if record.levelno >= logging.ERROR:
            return f"___MEGqc___: Error: {message}"
        if record.levelno >= logging.WARNING:
            return f"___MEGqc___: Warning: {message}"
        return f"___MEGqc___: {message}"


class _CurrentStdout(logging.StreamHandler):
    """Writes to whatever ``sys.stdout`` is when a record is logged, so a
    record passes through the run's log like a printed line."""

    def __init__(self):
        super().__init__(stream=sys.stdout)

    def emit(self, record):
        self.stream = sys.stdout
        super().emit(record)


def get_logger(name: str = "") -> logging.Logger:
    """The ``meg_qc`` logger (or a child of it, ``meg_qc.<name>``)."""
    root = logging.getLogger("meg_qc")
    if not getattr(root, "_meegqc_configured", False):
        handler = _CurrentStdout()
        handler.setFormatter(_ConsoleFormatter())
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
        root._meegqc_configured = True
    return root.getChild(name) if name else root


# ── capturing what a run prints ──────────────────────────────────────────

_CONTEXT = threading.local()


def _context() -> str:
    return getattr(_CONTEXT, "recording", "") or ""


@contextlib.contextmanager
def recording_context(label: str) -> Iterator[None]:
    """Lines written inside this block are marked as the recording's."""
    previous = _context()
    _CONTEXT.recording = label
    try:
        yield
    finally:
        _CONTEXT.recording = previous


class LogFile:
    """One log file: timestamped, levelled lines, with counts by level.
    ``run``: for a run's log, the run's name (``kinds.RUN_NAME``), by which
    its recordings' logs and its timings are named."""

    def __init__(self, path: Path, run: Optional[str] = None):
        self.path = Path(path)
        self.run = run
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8", errors="replace")
        self._lock = threading.Lock()
        self.counts = {level: 0 for level in LEVELS}

    def write_line(self, text: str, level: Optional[str] = None, context: Optional[str] = None) -> None:
        text = clean(text)
        if not text.strip():
            return
        level = level or level_of(text)
        context = _context() if context is None else context
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            self.counts[level] = self.counts.get(level, 0) + 1
            self._fh.write(f"{stamp} {level:<8} {context + '  ' if context else ''}{text}\n")
            self._fh.flush()

    def write_raw(self, text: str) -> None:
        with self._lock:
            self._fh.write(text if text.endswith("\n") else text + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()


class _Tee(io.TextIOBase):
    """A stream that passes everything to ``stream`` and every complete line
    to ``on_line``. Progress bars that redraw a line with ``\\r`` are logged
    once, as they end."""

    def __init__(self, stream, on_line: Callable[[str], None]):
        super().__init__()
        self._stream = stream
        self._on_line = on_line
        self._buffer = ""
        self._lock = threading.Lock()

    def writable(self) -> bool:
        return True

    @property
    def encoding(self):
        return getattr(self._stream, "encoding", "utf-8")

    def isatty(self) -> bool:
        # Libraries that wrapped the stream while it was captured (colorama)
        # still ask at exit, when the stream underneath may be closed.
        try:
            return bool(getattr(self._stream, "isatty", lambda: False)())
        except Exception:
            return False

    def fileno(self) -> int:
        return self._stream.fileno()

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            text = str(text)
        try:
            self._stream.write(text)
        except UnicodeEncodeError:
            # A console with a narrow encoding (cp1252 on Windows): the line
            # with what it cannot show replaced, rather than lost.
            encoding = getattr(self._stream, "encoding", None) or "ascii"
            try:
                self._stream.write(text.encode(encoding, "replace").decode(encoding))
            except Exception:
                pass
        except Exception:
            pass
        with self._lock:
            self._buffer += text
            *lines, self._buffer = self._buffer.split("\n")
        for line in lines:
            # A carriage return redraws the line: keep what it ended as.
            line = line.rsplit("\r", 1)[-1] if "\r" in line.rstrip("\r") else line.rstrip("\r")
            try:
                self._on_line(line)
            except Exception:
                pass
        return len(text)

    def flush(self) -> None:
        try:
            self._stream.flush()
        except Exception:
            pass

    def close_buffer(self) -> None:
        with self._lock:
            rest, self._buffer = self._buffer, ""
        if rest.strip():
            self._on_line(rest.rsplit("\r", 1)[-1])


class _ToLogFile(logging.Handler):
    """Records of other libraries' loggers (MNE's, Python warnings) written
    to the log file when they do not already print to the captured stream."""

    def __init__(self, log_file: LogFile):
        super().__init__()
        self._log_file = log_file

    def emit(self, record):
        try:
            message = record.getMessage()
            level = "ERROR" if record.levelno >= logging.ERROR else (
                "WARNING" if record.levelno >= logging.WARNING else "INFO")
            self._log_file.write_line(message, level=level)
        except Exception:
            pass


def utf8_console(platform_name: Optional[str] = None) -> None:
    """Let a Windows console print every character MEEGqc writes.

    A Windows console defaults to a narrow encoding (cp1252) that cannot hold
    characters MEEGqc prints (the warning sign, arrows). ``PYTHONIOENCODING``
    passes UTF-8 on to every process started from here, joblib workers
    included, and this process's own streams are changed IN PLACE. A new
    wrapper over the same buffer, which is what this did before, closes that
    buffer when it is dropped: pytest's capture file, or the console of any
    program that puts its own stream back."""
    if (platform_name or sys.platform) != "win32":
        return
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError, OSError):
            pass  # a stream that cannot be changed keeps its encoding


@contextlib.contextmanager
def capture(log_file: LogFile) -> Iterator[LogFile]:
    """Write what is printed inside this block to ``log_file`` as well.

    ``sys.stdout`` and ``sys.stderr`` are teed; Python warnings, which print
    to ``stderr``, are captured with them. Nested captures stack: a
    recording's log inside a run's log writes to both."""
    import warnings

    out = _Tee(sys.stdout, log_file.write_line)
    err = _Tee(sys.stderr, log_file.write_line)
    old_out, old_err = sys.stdout, sys.stderr
    old_showwarning = warnings.showwarning

    def showwarning(message, category, filename, lineno, file=None, line=None):
        # Written here once, and shown where Python would show it (without
        # passing through the captured stream a second time).
        text = warnings.formatwarning(message, category, filename, lineno, line)
        for part in text.rstrip("\n").splitlines():
            log_file.write_line(part, level="WARNING")
        try:
            (file or old_err).write(text)
        except Exception:
            pass

    sys.stdout, sys.stderr = out, err
    warnings.showwarning = showwarning
    try:
        yield log_file
    finally:
        out.close_buffer()
        err.close_buffer()
        sys.stdout, sys.stderr = old_out, old_err
        if warnings.showwarning is showwarning:
            warnings.showwarning = old_showwarning


def _versions() -> List[str]:
    lines = []
    try:
        from meg_qc import __version__
        lines.append(f"MEEGqc {__version__}")
    except Exception:
        pass
    lines.append(f"Python {platform.python_version()} ({sys.executable})")
    for name in ("mne", "numpy", "scipy", "ancpbids"):
        try:
            from importlib.metadata import version
            lines.append(f"{name} {version(name)}")
        except Exception:
            pass
    lines.append(f"{platform.system()} {platform.release()} ({platform.machine()}), "
                 f"{os.cpu_count() or '?'} CPU threads")
    return lines


def new_log(analysis, kind: str) -> Found:
    """A new run log of ``kind`` for ``analysis`` (an
    :class:`meg_qc.outputs.Analysis`), as the file it will be: named by the
    time it starts, with ``-2``, ``-3``... when a log of that second exists
    already."""
    started = dt.datetime.now().strftime(STARTED_FORMAT)
    found = found_for(analysis, "run_log", started=started, run=kind)
    n = 1
    while found.path.exists():
        n += 1
        found = found_for(analysis, "run_log", started=started, run=kind, n=n)
    return found


def _summary(log_file: LogFile) -> str:
    warnings, errors = log_file.counts.get("WARNING", 0), log_file.counts.get("ERROR", 0)
    return (f"{errors} error line(s), {warnings} warning line(s)."
            if warnings or errors else "No warnings or errors.")


@contextlib.contextmanager
def run_log(analysis, kind: str, details: Optional[dict] = None) -> Iterator[LogFile]:
    """The log of one run (``kind``: calculation, plotting, gqi) of
    ``analysis`` (an :class:`meg_qc.outputs.Analysis`), in its logs folder.
    Everything printed inside the block is in it; the run's details
    (datasets, settings, jobs) head it."""
    found = new_log(analysis, kind)
    path = found.path
    log_file = LogFile(path, run=fill(RUN_NAME, dict(found.params)))
    log_file.write_raw(f"MEEGqc {kind} log, started {dt.datetime.now().isoformat(timespec='seconds')}")
    for line in _versions():
        log_file.write_raw(f"  {line}")
    log_file.write_raw(f"  Command: {' '.join(sys.argv) or '(none)'}")
    for key, value in (details or {}).items():
        log_file.write_raw(f"  {key}: {value}")
    log_file.write_raw("")
    mne_logger = logging.getLogger("mne")
    handler = None
    if not any(getattr(h, "stream", None) in (sys.stdout, sys.stderr) for h in mne_logger.handlers):
        handler = _ToLogFile(log_file)
        mne_logger.addHandler(handler)
    try:
        with capture(log_file):
            yield log_file
    except BaseException as exc:
        import traceback
        log_file.write_line(f"The run stopped: {type(exc).__name__}: {exc}", level="ERROR", context="")
        for line in traceback.format_exc().splitlines():
            log_file.write_line(line, level="ERROR", context="")
        raise
    finally:
        if handler is not None:
            mne_logger.removeHandler(handler)
        log_file.write_raw("")
        log_file.write_raw(f"Finished {dt.datetime.now().isoformat(timespec='seconds')}. "
                           + _summary(log_file))
        log_file.close()
        print(f"___MEGqc___: Log written to {path}")


@contextlib.contextmanager
def recording_log(path, label: str) -> Iterator[LogFile]:
    """A recording's own log (``label`` marks every line), written by the
    process that computes it."""
    log_file = LogFile(Path(path))
    log_file.write_raw(f"Recording {label}, process {os.getpid()}, "
                       f"started {dt.datetime.now().isoformat(timespec='seconds')}")
    try:
        with recording_context(label), capture(log_file):
            yield log_file
    finally:
        log_file.write_raw(f"Finished {dt.datetime.now().isoformat(timespec='seconds')}. "
                           + _summary(log_file))
        log_file.close()


def append_recording_logs(run_file: LogFile, logs) -> None:
    """Copy recordings' logs (``logs``: their :class:`meg_qc.outputs.Found`,
    written by other processes) into the run's log, one after the other, and
    count their warnings and errors there. A log a killed process left torn
    is read as far as it goes (``appended``)."""
    for found in logs:
        if not found.path.is_file():
            continue
        run_file.write_raw("")
        run_file.write_raw(f"----- {found.path.name} -----")
        for line in read(found, appended=True).splitlines():
            parts = line.split(None, 3)
            if len(parts) >= 3 and parts[2] in LEVELS:
                run_file.counts[parts[2]] = run_file.counts.get(parts[2], 0) + 1
            run_file.write_raw(line)


#: Recording file extensions, longest first, so ``.fif.gz`` is not read as ``.gz``.
RECORDING_EXTENSIONS = (".fif.gz", ".fif", ".ds", ".edf", ".bdf", ".vhdr", ".set", ".con", ".sqd")


def recording_label(recording_file) -> str:
    """A recording's file name without its extension (``sub-01_task-rest_meg``):
    how logs, timings and messages name it."""
    name = os.path.basename(str(recording_file).rstrip("/\\"))
    for ext in RECORDING_EXTENSIONS:
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


