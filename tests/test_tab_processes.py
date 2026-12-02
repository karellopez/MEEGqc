"""M3.1h: a report page's top tabs built side by side, each in a process of
its own (the report option ``tabs_side_by_side``, --build-tabs-side-by-side;
meg_qc.plotting.tab_processes).

The page built with the option is the page built without it, byte for byte
but its time stamp (every kind: dataset QA and QC, multi-dataset QA and QC,
also with the options that change what a page holds); the processes are
started with spawn; a tab that fails makes the page fail with its error, a
process that ends without its tab with a sentence, and no process is left
behind (also when the build is stopped, and when the process that started
them is killed); one tab, the option off or one job start nothing; the
processes are at most one per tab, the machine's cores and the jobs."""
from __future__ import annotations

import importlib.util
import json
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from pathlib import Path

import pytest

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import meg_qc_dataset_plots as dsp
from meg_qc.plotting import meg_qc_dataset_qc_plots as qcp
from meg_qc.plotting import meg_qc_multi_dataset_plots as multi
from meg_qc.plotting import tab_processes as tp
from meg_qc.plotting.report_options import ReportOptions

REPO = Path(__file__).resolve().parents[1]
ON = ReportOptions(tabs_side_by_side=True)
STAMP = re.compile(r"<p><strong>Generated:</strong> [^<]*</p>")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


reports = _load("dataset_reports_for_tab_processes", REPO / "tests" / "test_dataset_reports_outputs.py")


# --------------------------------------------------------------------------- #
# Builds a tab's process runs (functions of a module: a process imports them)
# --------------------------------------------------------------------------- #
def tab_of(label: str) -> str:
    """A tab of two figures and a raw/normalized switch, as a tab builds them."""
    import plotly.graph_objects as go
    figure = go.Figure(go.Scatter(x=[0, 1], y=[1, len(label)]), layout={"title": {"text": label}})
    return (f"<h2>{label}</h2>" + lf.figure_to_div(figure) + f"<div data-fig-toggle='{lf.toggle_id()}'></div>"
            + lf.figure_to_div(go.Figure(go.Bar(x=[label], y=[1]))))


def explained_tab(label: str) -> str:
    """A tab whose figure has a help line (M3.2a), through the dataset QA page's figure block."""
    import plotly.graph_objects as go
    from meg_qc.plotting.meg_qc_dataset_plots import _figure_block
    ident = {"A": "std_topomap_3d", "B": "psd_spectra"}[label]
    return _figure_block(go.Figure(go.Scatter(x=[0, 1], y=[1, 2])), "Read it.", explanation=ident)


def broken(label: str) -> str:
    if label == "B":
        raise ValueError(f"tab {label} broke")
    return label


def ended(label: str) -> str:
    os._exit(3)


def talkative(label: str) -> str:
    print(f"building {label}")
    print(f"and on stderr {label}", file=sys.stderr)
    warnings.warn(f"a warning of {label}", RuntimeWarning)
    return label


def slow(label: str, seconds: float = 30.0, mark: str = "") -> str:
    if mark:
        with open(mark, "a", encoding="utf-8") as fh:
            fh.write(f"{label} {os.getpid()} {time.time()}\n")
    time.sleep(seconds)
    if mark:
        with open(mark, "a", encoding="utf-8") as fh:
            fh.write(f"{label} end {time.time()}\n")
    return label


@pytest.fixture(autouse=True)
def _no_process_left():
    yield
    left = [p for p in multiprocessing.active_children() if p.name.startswith("MEEGqc tab")]
    assert left == [], "no process of a tab left behind"


# --------------------------------------------------------------------------- #
# How many processes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("options, n_jobs, tabs, cores, expected", [
    (ReportOptions(), -1, 3, 10, 1),        # the option off
    (ON, -1, 1, 10, 1),                     # one tab
    (ON, 1, 3, 10, 1),                      # one job
    (ON, -1, 3, 10, 3),                     # one per tab
    (ON, -1, 4, 2, 2),                      # never more than the cores
    (ON, 8, 4, 2, 2),                       # not even with more jobs
    (ON, 2, 3, 10, 2),                      # the jobs
    (ON, 8, 3, 10, 3),
    (ON, -2, 3, 3, 2),                      # a negative number counted from the cores, as joblib does
    (ON, -9, 3, 4, 1),
])
def test_the_number_of_processes_is_bounded(monkeypatch, options, n_jobs, tabs, cores, expected):
    monkeypatch.setattr(tp.os, "cpu_count", lambda: cores)
    assert tp.workers_for(options, n_jobs, tabs) == expected


def test_one_worker_or_one_tab_starts_nothing(monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("a process was started")
    monkeypatch.setattr(tp.multiprocessing, "get_context", refused)
    lf.start_page()
    here = tp.tab_contents(tab_of, [("A",), ("B",)], 1)
    assert [h.count("lazy-payload-") for h in here] == [2, 2] and "lazy-payload-3" in here[1]
    assert tp.tab_contents(tab_of, [("A",)], 4)[0].startswith("<h2>A</h2>")


def test_the_explanations_of_tabs_built_apart_are_the_page_s(monkeypatch):
    """M3.2a: the help lines of tabs built in their own processes name
    explanations the page holds once, as when the tabs are built here."""
    from meg_qc.plotting import figure_help
    pages = []
    for workers in (1, 2):
        lf.start_page()
        contents = tp.tab_contents(explained_tab, [("A",), ("B",)], workers)
        pages.append((contents, figure_help.used(), lf.payload_script_tags_html()))
    assert pages[0] == pages[1]
    assert pages[1][1] == ["std_topomap_3d", "psd_spectra"] and "figure-help-texts" in pages[1][2]


def test_the_processes_are_started_with_spawn(monkeypatch):
    methods = []
    real = multiprocessing.get_context

    def recorded(method=None):
        methods.append(method)
        return real(method)
    monkeypatch.setattr(tp.multiprocessing, "get_context", recorded)
    lf.start_page()
    tp.tab_contents(tab_of, [("A",), ("B",)], 2)
    assert methods == ["spawn"] and tp.START_METHOD == "spawn"


def test_the_tabs_put_into_the_page_are_the_tabs_built_here():
    """The ids, templates, switches and what the Plot settings panel lists of
    tabs built in their own processes are those of the tabs built here, in
    order, after what the page held before them."""
    import plotly.graph_objects as go
    pages = []
    for workers in (1, 3):
        lf.start_page(options=ReportOptions(values_once=True, heatmap_float32=True))
        first = lf.figure_to_div(go.Figure(go.Scatter(x=[1], y=[2]), layout={"template": "plotly_dark"}))
        contents = tp.tab_contents(tab_of, [("Combined",), ("MAG",), ("GRAD",)], workers)
        pages.append((first, contents, lf.payload_script_tags_html(), lf.toggle_id()))
    assert pages[0] == pages[1]
    assert "lazy-template-2" in pages[0][2] and "fig-toggle-4" == pages[0][3]


@pytest.mark.parametrize("build, error, words", [
    (broken, ValueError, "tab B broke"),
    (ended, tp.TabBuildError, "exit code 3"),
])
def test_a_tab_that_fails_makes_the_page_fail_with_its_error(build, error, words):
    lf.start_page()
    with pytest.raises(error) as raised:
        tp.tab_contents(build, [("A",), ("B",), ("C",)], 2)
    assert words in str(raised.value)
    if error is ValueError:
        assert "Traceback" in str(raised.value.__cause__) and "in broken" in str(raised.value.__cause__)


def test_what_a_tab_prints_and_warns_is_printed_here_in_order(capsys, monkeypatch):
    shown = []
    monkeypatch.setattr(warnings, "showwarning", lambda message, category, filename, lineno, file=None, line=None:
                        shown.append((message, category)))
    lf.start_page()
    assert tp.tab_contents(talkative, [("A",), ("B",)], 2) == ["A", "B"]
    out, err = capsys.readouterr()
    assert out == "building A\nbuilding B\n" and err == "and on stderr A\nand on stderr B\n"
    assert shown == [("a warning of A", RuntimeWarning), ("a warning of B", RuntimeWarning)]


def test_at_most_the_workers_run_at_once(tmp_path):
    mark = tmp_path / "times.txt"
    lf.start_page()
    tp.tab_contents(slow, [(label, 0.8, str(mark)) for label in "ABCD"], 2)
    lines = mark.read_text().split("\n")
    starts = {line.split()[0]: float(line.split()[2]) for line in lines if line and "end" not in line}
    ends = {line.split()[0]: float(line.split()[2]) for line in lines if "end" in line}
    assert set(starts) == set(ends) == set("ABCD")
    at_once = max(sum(starts[o] <= starts[t] < ends[o] for o in starts) for t in starts)
    assert at_once == 2


@pytest.mark.skipif(os.name == "nt", reason="sends SIGINT to the main thread, which only POSIX can; Windows "
                    "ends a stopped run's process tree (the GUI's TerminateProcess)")
def test_a_stopped_build_stops_its_processes():
    """Ctrl+C (SIGINT) while the tabs are built: the build stops at once and
    stops every tab's process (the fixture: none left)."""
    lf.start_page()
    # Ctrl+C as Python answers it (an earlier test or a library may have set another handler).
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(2.0, signal.pthread_kill, (threading.main_thread().ident, signal.SIGINT))
    timer.start()
    started = time.time()
    try:
        with pytest.raises(KeyboardInterrupt):
            tp.tab_contents(slow, [("A",), ("B",)], 2)
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, handler)
    assert time.time() - started < 15, "stopped, not waited for"


def test_the_processes_end_with_the_process_that_started_them(tmp_path):
    """The process building the page is killed (a stopped run whose processes
    were not stopped with it): each tab's process ends by itself."""
    psutil = pytest.importorskip("psutil")
    script = tmp_path / "killed.py"
    script.write_text(textwrap.dedent(f"""\
        import os, signal, sys, threading, time
        sys.path.insert(0, {str(REPO / 'tests')!r})
        from meg_qc.plotting import lazy_figures, tab_processes
        import test_tab_processes as t

        def kill_soon():
            time.sleep(4)
            os.kill(os.getpid(), signal.SIGKILL)

        if __name__ == "__main__":
            lazy_figures.start_page()
            threading.Thread(target=kill_soon, daemon=True).start()
            tab_processes.tab_contents(t.slow, [("A", 60.0, {str(tmp_path / 'marks.txt')!r}),
                                                 ("B", 60.0, {str(tmp_path / 'marks.txt')!r})], 2)
    """))
    if os.name == "nt":
        pytest.skip("SIGKILL is POSIX's; Windows ends a process tree with TerminateProcess, tested by hand")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120,
                          env={**os.environ, "MEEGQC_SETTINGS_DIR": str(tmp_path / "settings")})
    assert done.returncode != 0
    pids = [int(line.split()[1]) for line in (tmp_path / "marks.txt").read_text().split("\n") if line]
    assert len(pids) == 2
    deadline = time.time() + 20
    while time.time() < deadline and any(psutil.pid_exists(pid) and psutil.Process(pid).status() != "zombie"
                                         for pid in pids):
        time.sleep(0.2)
    assert not any(psutil.pid_exists(pid) and psutil.Process(pid).status() != "zombie" for pid in pids)


# --------------------------------------------------------------------------- #
# Every kind of page, with and without the option
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    root = tmp_path_factory.mktemp("tabs")
    return reports._calculated_dataset(root / "ds1", 0), reports._calculated_dataset(root / "ds2", 7)


def _built(datasets, options, n_jobs):
    first, second = datasets
    made = {}
    for name, build in (
            ("dataset QA", lambda: dsp.make_dataset_plots_meg_qc(str(first), report_options=options,
                                                                 n_jobs=n_jobs)["report"]),
            ("dataset QC", lambda: qcp.make_dataset_qc_plots_meg_qc(str(first), report_options=options,
                                                                    n_jobs=n_jobs)),
            ("multi-dataset QC", lambda: qcp.make_dataset_qc_plots_multi_meg_qc(
                [str(first), str(second)], report_options=options, n_jobs=n_jobs)),
            ("multi-dataset QA", lambda: multi.make_multi_dataset_plots_meg_qc(
                [str(first), str(second)], report_options=options, n_jobs=n_jobs)["meg_report"])):
        made[name] = STAMP.sub("", Path(build()).read_text(encoding="utf-8"))
    return made


@pytest.mark.parametrize("others", [ReportOptions(), ReportOptions(values_once=True, heatmap_float32=True,
                                                                    trace_envelope=True, stimulus_events=True)],
                         ids=["defaults", "with the options that change what a page holds"])
def test_every_dataset_level_page_built_side_by_side_is_the_page(datasets, others):
    plain = _built(datasets, others, -1)
    import dataclasses
    side_by_side = _built(datasets, dataclasses.replace(others, tabs_side_by_side=True), -1)
    assert set(plain) == {"dataset QA", "dataset QC", "multi-dataset QC", "multi-dataset QA"}
    for name in plain:
        assert side_by_side[name] == plain[name], name
        assert plain[name].count("class='tab-btn") >= 3, name


def test_a_page_is_the_same_built_alone_or_after_another(datasets):
    """M3.1i: a page's switches are numbered from 1 on the page, so a page
    built after other pages in one process is byte for byte the page built
    first but its time stamp (before, its switches went on numbering)."""
    first, second = datasets
    build = lambda: STAMP.sub("", Path(dsp.make_dataset_plots_meg_qc(str(first))["report"]).read_text(  # noqa: E731
        encoding="utf-8"))
    alone = build()
    multi.make_multi_dataset_plots_meg_qc([str(first), str(second)])
    qcp.make_dataset_qc_plots_meg_qc(str(second))
    assert build() == alone
    assert "fig-toggle-1'" in alone and alone.count("data-fig-toggle=") > 1


def test_a_page_whose_tab_fails_in_its_process_is_not_written(datasets, monkeypatch):
    """The tab's own error ends the report, which writes nothing."""
    first, _second = datasets
    reports_folder = Path(first) / "derivatives" / "MEEGqc" / "reports"
    before = sorted(p.name for p in reports_folder.glob("*")) if reports_folder.exists() else []
    real = dsp.tab_accumulators_of

    def broken_tabs(acc_by_type):
        tabs = real(acc_by_type)
        return {name: Broken() if name == "MAG" else acc for name, acc in tabs.items()}
    monkeypatch.setattr(dsp, "tab_accumulators_of", broken_tabs)
    with pytest.raises(AttributeError, match="this accumulator is broken"):
        dsp.make_dataset_plots_meg_qc(str(first), report_options=ON, n_jobs=-1)
    after = sorted(p.name for p in reports_folder.glob("*")) if reports_folder.exists() else []
    assert after == before


class Broken:
    """An accumulator a tab cannot be built from (its run count is there, the rest is not)."""
    run_count = 3

    def __getattr__(self, name):
        raise AttributeError(f"this accumulator is broken: {name}")


def test_the_option_changes_nothing_with_one_job(datasets, monkeypatch):
    monkeypatch.setattr(tp.multiprocessing, "get_context", lambda *a: (_ for _ in ()).throw(AssertionError))
    first, _second = datasets
    page = dsp.make_dataset_plots_meg_qc(str(first), report_options=ON, n_jobs=1)["report"]
    assert "lazy-payload-1" in Path(page).read_text(encoding="utf-8")


def test_what_a_tab_process_is_given_is_small_and_has_no_qt(datasets):
    """What a tab's process gets: its tab's arguments (its accumulator) and
    what the page sets (tens of kilobytes at most), nothing of Qt."""
    import pickle
    first, _second = datasets
    from meg_qc.outputs import analysis_for
    acc_by_type, _provenance = dsp.accumulators_of(analysis_for(str(first)))
    tabs = dsp.tab_accumulators_of(acc_by_type)
    lf.start_page(options=ON)
    page = dict(arguments=lf.page_arguments(), labels={}, warnings=tp._sendable_filters())
    assert len(pickle.dumps(page)) < 20_000
    for name, acc in tabs.items():
        sent = pickle.dumps((name, acc, name == "Combined (mag+grad)"))
        assert b"PyQt" not in sent and b"QtCore" not in sent, name
    assert json.dumps(str(page["arguments"]["options"])).count("tabs_side_by_side=True") == 1


def label_seen(source: str) -> str:
    """The display name of ``source`` the tab sees, after noting another one."""
    from meg_qc.plotting import reference_sources
    reference_sources.remember_label("noted-in-a-tab", "Noted in a tab")
    return reference_sources.label_for(source)


def test_a_tab_sees_the_names_noted_before_and_the_page_keeps_those_it_notes(monkeypatch):
    from meg_qc.plotting import reference_sources
    monkeypatch.setattr(reference_sources, "_KNOWN_LABELS", {"myplugin": "My Plugin"})
    lf.start_page()
    assert tp.tab_contents(label_seen, [("myplugin",), ("myplugin",)], 2) == ["My Plugin", "My Plugin"]
    assert reference_sources.label_for("noted-in-a-tab") == "Noted in a tab"


def test_a_tab_warns_as_the_page_s_filters_say(monkeypatch):
    shown = []
    monkeypatch.setattr(warnings, "showwarning", lambda message, category, filename, lineno, file=None, line=None:
                        shown.append(message))
    lf.start_page()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tp.tab_contents(talkative, [("A",), ("B",)], 2)
    assert shown == [], "the page's filters ignore them, so the tabs do"


def test_every_kind_of_dataset_level_page_builds_its_tabs_apart_with_the_option(datasets, monkeypatch):
    """With the option and more than one job, the dataset QA, QC and multi-dataset QA and QC pages build their top
    tabs in processes (the multi-dataset QA page gives each tab's process that tab's accumulators only)."""
    built, real = [], tp._built_apart

    def recorded(build, arguments, page, workers):
        built.append((build.__module__.rsplit(".", 1)[1], len(arguments), workers))
        if build.__module__.endswith("meg_qc_multi_dataset_plots"):
            for bundles, tab in arguments:
                assert all(set(b.tab_accumulators) <= {tab} and b.settings_snapshot == {} for b in bundles)
        return real(build, arguments, page, workers)
    monkeypatch.setattr(tp, "_built_apart", recorded)
    _built(datasets, ON, 2)
    assert sorted(m for m, _n, _w in built) == ["meg_qc_dataset_plots", "meg_qc_dataset_qc_plots",
                                                "meg_qc_dataset_qc_plots", "meg_qc_multi_dataset_plots"]
    assert all(n >= 2 and w == 2 for _m, n, w in built), built


def test_the_multi_dataset_tab_bundles_hold_their_tab_only(datasets):
    bundle = multi._collect_sample_bundle(str(datasets[0]))
    (kept,) = multi._tab_bundles([bundle], "MAG")
    assert list(kept.tab_accumulators) == ["MAG"] and kept.tab_accumulators["MAG"] is bundle.tab_accumulators["MAG"]
    assert kept.sample_id == bundle.sample_id and kept.settings_snapshot == {} and kept.provenance == {}
