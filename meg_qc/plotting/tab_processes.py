"""A report page's top tabs built side by side, each in a process of its own
(the report option ``tabs_side_by_side``, M3.1h).

The dataset-level pages (dataset and multi-dataset QA and QC) have one top
tab per channel-type view (Combined, MAG, GRAD; EEG, a page of its own), built
one after another from data the page already holds and from nothing another
tab builds: :func:`tab_contents`
builds them side by side, at most ``workers`` at a time
(:func:`workers_for`), and gives back each tab's content as the page built
in this process would hold it. With the option off, one tab, or one worker,
nothing is started and each tab is built here, as always.

Each tab is built in a process started with ``spawn`` on every system (the
same on macOS, Linux and Windows; never ``fork``), given only the function
that builds a tab, that tab's arguments (picklable: the tab's accumulator)
and what the page being built sets (:func:`meg_qc.plotting.lazy_figures.
page_arguments`, the plugin sources' display names noted so far). In it,
the page store (:mod:`meg_qc.plotting.lazy_figures`) starts as this page's
did, but names the tab's figures, plot templates and raw/normalized
switches with a token of its own. What it built comes back: the tab's HTML,
its payloads, templates and what the Plot settings panel lists of them, how
many switches it named, what the lossy options changed
(:func:`meg_qc.plotting.lossy_arrays.changed`), the display names it noted,
the explanations its figures' help lines use, and what it printed and
warned. Here, tab after tab in the page's order,
each is put into the page as if built here (:func:`_put_into_page`): its
figures numbered after the page's figures before it, its templates held once
(those the page holds already named by their ids, new ones numbered next),
its switches numbered on, its lossy counts added, its names and
explanations noted, its output printed. So the page is the one built without the option, byte for
byte; only the time it was built differs.

A tab whose build raises makes the page fail with that error (its traceback
in the message's cause); a process that ends without an answer (killed,
crashed) makes it fail with a sentence naming the tab and its exit code; the
other processes are stopped and nothing of the page is written. A process
ends with the process that started it (it waits on its parent's sentinel),
and every process still running when the build stops, for any reason, is
terminated: none is left behind. No process holds anything of Qt.
"""
from __future__ import annotations

import io
import multiprocessing
import os
import re
import secrets
import sys
import threading
import traceback
import warnings
from collections import deque
from itertools import count
from multiprocessing.connection import wait
from typing import Callable, Dict, List, Sequence, Tuple

from meg_qc.plotting import figure_help, lazy_figures, lossy_arrays, reference_sources
from meg_qc.plotting.report_options import ReportOptions

#: How a tab's process is started, on every system.
START_METHOD = "spawn"


class TabBuildError(RuntimeError):
    """A tab's process ended without giving back the tab (killed, crashed)."""


class _ChildTraceback(Exception):
    """The traceback of an error raised in a tab's process, as its text."""

    def __str__(self) -> str:
        return self.args[0]


def workers_for(options: ReportOptions, n_jobs: int, n_tabs: int) -> int:
    """How many processes build a page's ``n_tabs`` top tabs side by side:
    1 (none: built here) unless ``options.tabs_side_by_side``; else at most
    one per tab (so 1 for one tab), never more than the machine's cores, and
    at most the plotting's number of jobs ``n_jobs`` (a negative one counted
    from the cores, as joblib does: -1 all of them)."""
    if not options.tabs_side_by_side:
        return 1
    cores = os.cpu_count() or 1
    allowed = n_jobs if n_jobs > 0 else cores + 1 + n_jobs
    return max(1, min(n_tabs, cores, allowed))


def tab_contents(build: Callable[..., str], arguments: Sequence[tuple], workers: int) -> List[str]:
    """Each tab's content, ``build(*args)`` for each ``args`` of
    ``arguments``, in their order: built here one after another when
    ``workers`` is below 2 or there is one tab, else side by side in at most
    ``workers`` processes (:mod:`meg_qc.plotting.tab_processes`). ``build``
    is a function of a module (a process imports it by its name)."""
    if workers < 2 or len(arguments) < 2:
        return [build(*args) for args in arguments]
    page = dict(arguments=lazy_figures.page_arguments(), labels=reference_sources.known_labels(),
                warnings=_sendable_filters())
    results = _built_apart(build, arguments, page, workers)
    return [_put_into_page(*result) for result in results]


# ---------------------------------------------------------------------------
# The processes
# ---------------------------------------------------------------------------

def _built_apart(build, arguments: Sequence[tuple], page: dict, workers: int) -> List[tuple]:
    """What each tab's process gives back (:func:`_build_tab`), with its
    token, in the tabs' order; at most ``workers`` processes at a time."""
    context = multiprocessing.get_context(START_METHOD)
    waiting = deque(enumerate(arguments))
    running: Dict[object, Tuple[int, object, str]] = {}
    results: List[tuple] = [()] * len(arguments)
    try:
        while waiting or running:
            while waiting and len(running) < workers:
                index, args = waiting.popleft()
                token = f"tab{index}x{secrets.token_hex(8)}"
                running.update(_started(context, build, args, page, token, index))
            for reader in wait(list(running)):
                index, process, token = running.pop(reader)
                results[index] = _answer(reader, process, index) + (token,)
    finally:
        for reader, (_index, process, _token) in running.items():
            process.terminate()
        for reader, (_index, process, _token) in running.items():
            process.join()
            reader.close()
    return results


def _started(context, build, args: tuple, page: dict, token: str, index: int) -> dict:
    """Start a tab's process and give it the tab's arguments; returns
    {the pipe its answer comes on: (index, process, token)}. The arguments
    (the tab's accumulator: megabytes) go through a pipe of their own once
    the process runs, never with its start: a process that ends while it
    starts (its parent's main module run again without its ``if __name__ ==
    "__main__"`` guard) leaves a large start unread and its parent writing
    for ever; a pipe whose reader ended refuses what is sent instead."""
    job_reader, job_writer = context.Pipe(duplex=False)
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_build_tab, args=(build, job_reader, page, token, writer),
                              name=f"MEEGqc tab {index + 1}", daemon=True)
    process.start()
    job_reader.close()
    writer.close()
    try:
        job_writer.send(args)
    except OSError:  # the process ended: its answer pipe says so (EOF)
        pass
    finally:
        job_writer.close()
    return {reader: (index, process, token)}


def _answer(reader, process, index: int) -> tuple:
    """What a tab's process gave back: (content, part, output); its error
    raised here."""
    try:
        message = reader.recv()
    except EOFError:
        message = None
    finally:
        reader.close()
    process.join()
    if message is None:
        raise TabBuildError(f"The process building top tab {index + 1} of the report ended without it "
                            f"(exit code {process.exitcode}).")
    if message[0] == "failed":
        _kind, error, text = message
        raise error from _ChildTraceback(text)
    return message[1:]


def _build_tab(build, job, page: dict, token: str, writer) -> None:
    """In a tab's process: read the tab's arguments from ``job``, build the
    tab on a page started as the parent's was (``page``: its arguments, the
    display names noted, the warnings' filters), its ids named with
    ``token``, and send back what it built (or the error it raised)."""
    _end_with_parent()
    output: List[tuple] = []
    try:
        args = job.recv()
        job.close()
        warnings.filters[:] = page["warnings"]
        lazy_figures.start_page(**dict(page["arguments"], id_prefix=token))
        switches = _Counted(f"fig-toggle-{token}s{n}" for n in count(1))
        lazy_figures.name_toggles(switches)
        for source, label in page["labels"].items():
            reference_sources.remember_label(source, label)
        with _captured(output):
            content = build(*args)
        part = dict(payloads=list(lazy_figures.LAZY_PLOT_PAYLOADS.items()),
                    templates=list(lazy_figures.LAZY_PLOT_TEMPLATES.items()),
                    settings=list(lazy_figures.LAZY_PLOT_SETTINGS.items()), switches=switches.taken,
                    help=figure_help.used(),
                    lossy=lossy_arrays.changed(), labels=reference_sources.known_labels())
        writer.send(("done", content, part, output))
    except BaseException as exc:  # noqa: BLE001 - every error of the tab goes back to the page
        writer.send(("failed", _sendable(exc), traceback.format_exc()))
    finally:
        writer.close()


def _end_with_parent() -> None:
    """End this process when the process that started it ends (it never
    outlives a stopped run)."""
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    def watch():
        wait([parent.sentinel])
        os._exit(1)

    threading.Thread(target=watch, name="MEEGqc parent watch", daemon=True).start()


def _sendable_filters() -> list:
    """The warnings' filters of this process that can be sent to a tab's
    process (all of them, in practice), in their order."""
    import pickle
    kept = []
    for entry in warnings.filters:
        try:
            pickle.dumps(entry)
        except Exception:  # noqa: BLE001 - a filter that does not pickle stays here
            continue
        kept.append(entry)
    return kept


def _sendable(exc: BaseException) -> BaseException:
    """``exc`` when it can be sent to the parent, else a RuntimeError naming it."""
    import pickle
    try:
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:  # noqa: BLE001 - any error that does not pickle is named instead
        return RuntimeError(f"{type(exc).__name__}: {exc}")


class _Counted:
    """An iterator of names that counts how many it gave."""

    def __init__(self, names):
        self.names, self.taken = names, 0

    def __iter__(self):
        return self

    def __next__(self) -> str:
        self.taken += 1
        return next(self.names)


class _Output(io.TextIOBase):
    """A stream keeping what is written to it, in order, as (stream, text)."""

    def __init__(self, output: list, stream: str):
        self.output, self.stream = output, stream

    def write(self, text: str) -> int:
        self.output.append((self.stream, text))
        return len(text)


class _captured:
    """What the tab prints (stdout, stderr) and warns, kept in order to be
    printed by the parent where the page is built."""

    def __init__(self, output: list):
        self.output = output

    def __enter__(self):
        self.saved = sys.stdout, sys.stderr, warnings.showwarning
        sys.stdout, sys.stderr = _Output(self.output, "stdout"), _Output(self.output, "stderr")
        warnings.showwarning = self._warned
        return self

    def _warned(self, message, category, filename, lineno, file=None, line=None):
        self.output.append(("warning", (str(message), _sendable_category(category), filename, lineno, line)))

    def __exit__(self, *exc):
        sys.stdout, sys.stderr, warnings.showwarning = self.saved
        return False


def _sendable_category(category):
    """A warning's category when it can be sent to the parent, else UserWarning."""
    import pickle
    try:
        return pickle.loads(pickle.dumps(category))
    except Exception:  # noqa: BLE001
        return UserWarning


# ---------------------------------------------------------------------------
# A tab built apart, put into the page
# ---------------------------------------------------------------------------

def _put_into_page(content: str, part: dict, output: list, token: str) -> str:
    """Put a tab built in its own process into the page being built here,
    as if built here (:mod:`meg_qc.plotting.tab_processes`): its output
    printed, its templates, payloads and Plot settings entries stored under
    the page's ids, its switches numbered on, its lossy counts added, its
    names and the explanations its help lines use noted. Returns its content
    with the page's ids."""
    _print(output)
    templates = {f'"{child}"': f'"{lazy_figures.template_id(text)}"' for child, text in part["templates"]}
    prefix = lazy_figures.page_arguments()["id_prefix"]
    numbers = {}
    for child, text in part["payloads"]:
        numbers[child.rsplit("-", 1)[1]] = number = lazy_figures.figure_number()
        lazy_figures.LAZY_PLOT_PAYLOADS[f"{prefix}-payload-{number}"] = _named(text, token, templates)
    for child, entry in part["settings"]:
        lazy_figures.LAZY_PLOT_SETTINGS[f"{prefix}-payload-{numbers[child.rsplit('-', 1)[1]]}"] = entry
    switches = {str(n): lazy_figures.toggle_id() for n in range(1, part["switches"] + 1)}
    lossy_arrays.add_changed(part["lossy"])
    figure_help.note(part["help"])
    for source, label in part["labels"].items():
        reference_sources.remember_label(source, label)
    try:
        content = re.sub(re.escape(token) + r"-(plot|payload)-(\d+)",
                         lambda m: f"{prefix}-{m.group(1)}-{numbers[m.group(2)]}", content)
        content = re.sub("fig-toggle-" + re.escape(token) + r"s(\d+)", lambda m: switches[m.group(1)], content)
    except KeyError as missing:
        raise TabBuildError(f"A top tab built in its own process names a figure or switch it did not make "
                            f"({missing}): the tab is not put into the page.") from None
    if token in content:
        raise TabBuildError("A top tab built in its own process names something the page cannot number: "
                            "the tab is not put into the page.")
    return content


def _named(text: str, token: str, templates: Dict[str, str]) -> str:
    """A payload's text naming its template by the page's id."""
    start = text.find(f'"{token}-template-')
    if start < 0:
        return text
    end = text.index('"', start + 1) + 1
    return text[:start] + templates[text[start:end]] + text[end:]


def _print(output: list) -> None:
    """Print here what a tab printed and warned in its process, in order."""
    for stream, text in output:
        if stream == "stdout":
            sys.stdout.write(text)
        elif stream == "stderr":
            sys.stderr.write(text)
        else:
            message, category, filename, lineno, line = text
            warnings.showwarning(message, category, filename, lineno, line=line)
