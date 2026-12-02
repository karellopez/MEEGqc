"""scripts/report_timing.py: what a report page's sections weigh, how the
timers attribute time, the table and the comparison (the measurement itself
needs computed outputs: it is run by hand, see the script's docstring)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


rt = _script("report_timing")


def _payload(pid: str, size: int) -> str:
    """A figure payload script whose element is exactly ``size`` bytes."""
    head, tail = f"<script id='{pid}' type='application/json'>", "</script>"
    return head + "x" * (size - len(head) - len(tail)) + tail


def _page() -> str:
    tab0 = (
        "<div id='tab-0' class='tab-content active'>"
        "<section><h2>Summary &amp; more</h2><div class='lazy-plot-wrap'>"
        "<div id='lazy-plot-1' class='js-lazy-plot' data-payload-id='lazy-payload-1'></div></div>"
        "<section><h2>Inner</h2><div data-payload-id='lazy-payload-2'></div></section></section>"
        "<p>between</p>"
        "<section><h2>Details</h2><script>var s = '<div><div>';</script>"
        "<div data-payload-id='lazy-payload-1'></div><div data-payload-id='lazy-payload-3'></div></section>"
        "</div>"
    )
    tab1 = "<div id=\"tab-1\" class=\"tab-content\"><div>no sections</div></div>"
    return (
        "<!DOCTYPE html><html><head><style>body {}</style></head><body>"
        "<button class='tab-btn active' data-target='tab-0'>Combined (mag+grad)</button>"
        "<button class=\"tab-btn\" data-target=\"tab-1\">MAG</button>"
        "<button class='subtab-btn' data-target='x'>Not a top tab</button>"
        + tab0 + tab1
        + _payload("lazy-payload-1", 100) + _payload("lazy-payload-2", 70) + _payload("lazy-payload-3", 90)
        + _payload("lazy-payload-9", 60) + "</body></html>"
    )


def test_section_sizes_split_the_page_into_its_tabs_sections_and_frame():
    page = _page().encode()
    parts = rt.section_sizes(page)
    assert parts["bytes"] == len(page)
    assert [t["tab"] for t in parts["tabs"]] == ["Combined (mag+grad)", "MAG"]
    combined, mag = parts["tabs"]
    names = [s["section"] for s in combined["sections"]]
    assert names == ["Summary & more", "Details", rt.TAB_REST]
    summary, details, rest = combined["sections"]
    # A section: its markup plus the payloads it refers to, a nested section's
    # included; a payload referred to twice counts once (where it is first).
    summary_markup = page.index(b"<p>between") - page.index(b"<section><h2>Summary")
    assert summary["bytes"] == summary_markup + 100 + 70
    details_start = page.index(b"<section><h2>Details")
    details_markup = page.index(b"</section></div>", details_start) + len(b"</section>") - details_start
    assert details["bytes"] == details_markup + 90
    assert rest["bytes"] == len(b"<div id='tab-0' class='tab-content active'>") + len(b"<p>between</p>") + len(b"</div>")
    assert combined["bytes"] == sum(s["bytes"] for s in combined["sections"])
    # A tab without sections has none listed; the unreferred payload is frame.
    assert mag["sections"] == []
    assert mag["bytes"] == len(b'<div id="tab-1" class="tab-content"><div>no sections</div></div>')
    assert parts["frame"] == len(page) - combined["bytes"] - mag["bytes"]
    assert parts["frame"] >= 60


def test_section_sizes_of_a_page_without_tabs_is_all_frame():
    page = b"<html><section><h2>Alone</h2></section></html>"
    assert rt.section_sizes(page) == {"bytes": len(page), "tabs": [], "frame": len(page)}


def test_timed_sections_add_up_calls_and_give_each_tab_its_total():
    entries = [{"tab": "STD", "section": "", "seconds": 1.0}, {"tab": "STD", "section": "", "seconds": 0.5},
               {"tab": "MAG", "section": "Summary", "seconds": 2.0},
               {"tab": "MAG", "section": rt.TAB_REST, "seconds": 0.25}]
    timed = rt.timed_sections(entries)
    assert timed == {("STD", ""): 1.5, ("MAG", "Summary"): 2.0, ("MAG", rt.TAB_REST): 0.25, ("MAG", ""): 2.25}


def test_report_sections_join_bytes_and_seconds_in_page_order():
    pages = [{"bytes": 100, "frame": 10, "tabs": [
        {"tab": "MAG", "bytes": 80, "sections": [{"section": "Summary", "bytes": 70},
                                                 {"section": rt.TAB_REST, "bytes": 10}]},
        {"tab": "Settings", "bytes": 10, "sections": []}]}]
    entries = [{"tab": "MAG", "section": "Summary", "seconds": 2.0},
               {"tab": "MAG", "section": rt.TAB_REST, "seconds": 0.5},
               {"tab": "EEG", "section": "Summary", "seconds": 4.0}]
    rows = rt.report_sections(pages, entries)
    assert rows == [
        {"tab": rt.PAGE_FRAME, "section": "", "bytes": 10, "seconds": None},
        {"tab": "MAG", "section": "", "bytes": 80, "seconds": 2.5},
        {"tab": "MAG", "section": "Summary", "bytes": 70, "seconds": 2.0},
        {"tab": "MAG", "section": rt.TAB_REST, "bytes": 10, "seconds": 0.5},
        {"tab": "Settings", "section": "", "bytes": 10, "seconds": None},
        # Built but not on the page (a tab without data): seconds, no bytes.
        {"tab": "EEG", "section": "Summary", "bytes": None, "seconds": 4.0},
        {"tab": "EEG", "section": "", "bytes": None, "seconds": 4.0},
    ]


def _result(label, seconds, size, section_seconds, peak=2 * rt.GB, tree_peak=None):
    return {"label": label, "tree": "t", "commit": "c", "datasets": ["ds"], "scopes": [{
        "scope": "qa_dataset", "reports": [{
            "report": "ds dataset QA", "seconds": seconds, "html_bytes": size, "peak_bytes": peak,
            "tree_peak_bytes": tree_peak,
            "categories": {"building figures": seconds / 2, "page text and the rest": seconds / 2},
            "pages": [5.0, 2.5],
            "sections": [{"tab": "MAG", "section": "", "bytes": size, "seconds": section_seconds},
                         {"tab": "MAG", "section": "Summary", "bytes": size, "seconds": section_seconds}]}]}]}


def test_table_lists_each_report_s_totals_then_its_sections():
    text = rt.table(_result("head", 12.0, 3_500_000, 4.0))
    lines = text.splitlines()
    assert "| Report | Section | Seconds | MB | Peak GB | Peak GB with its processes |" in lines
    assert "| **ds dataset QA** | total | 12.0 | 3.50 | 2.00 |  |" in lines
    assert "|  | MAG | 4.0 | 3.50 |  |  |" in lines
    assert "|  | MAG > Summary | 4.0 | 3.50 |  |  |" in lines
    # 3.1h: the peak of the report's process and the processes it started, summed at one moment.
    with_processes = rt.table(_result("tabs", 6.0, 3_500_000, 4.0, tree_peak=5 * rt.GB)).splitlines()
    assert "| **ds dataset QA** | total | 6.0 | 3.50 | 2.00 | 5.00 |" in with_processes
    # Where the time went: the categories in their order, blank when none.
    assert "| ds dataset QA |  | 6.0 |  |  | 6.0 | 5.0 + 2.5 |" in lines


def test_compare_shows_both_sides_and_the_change():
    before = _result("head", 10.0, 2_000_000, 4.0)
    after = _result("tree", 5.0, 2_000_000, 4.0)
    after["scopes"][0]["reports"][0]["sections"].append(
        {"tab": "MAG", "section": "New", "bytes": 1_000_000, "seconds": 1.0})
    lines = rt.compare(before, after).splitlines()
    assert "| **ds dataset QA** | total | 10.0 | 5.0 | -50.0 % | 2.00 | 2.00 | +0.0 % | 2.00 | 2.00 |  |  |" in lines
    assert "|  | MAG > New |  | 1.0 |  |  | 1.00 |  |  |  |  |  |" in lines


@pytest.mark.parametrize("name, category", [
    ("write", "writing the file"),
    ("_write_dataset_report", "writing the file"),
    ("figure_to_div", "figures into the page"),
    ("_figure_to_div", "figures into the page"),
    ("_register_lazy_plotly_figure", "figures into the page"),
    ("accumulators_of", "reading and computing"),
    ("_aggregate_psd_profiles", "reading and computing"),
    ("plot_violin_with_subject_jitter", "building figures"),
    ("_plot_summary_distribution_recordings", "building figures"),
    ("boxplot_all_time_csv", "building figures"),
    ("_make_ecdf_figure", "building figures"),
    ("make_flat_topomap_figure", "building figures"),
    ("make_dataset_plots_meg_qc", None),
    ("_build_tab_content", None),
])
def test_each_function_counts_in_its_category(name, category):
    assert rt.category_of(name) == category


def test_files_of_unit_by_subject_folder_or_by_the_time_written(tmp_path):
    a = tmp_path / "reports" / "sub-01" / "meg" / "a.html"
    b = tmp_path / "reports" / "sub-02" / "meg" / "b.html"
    c = tmp_path / "reports" / "c.html"
    for path, mtime in ((a, 100.0), (b, 200.0), (c, 300.0)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        os.utime(path, (mtime, mtime))
    files = [a, b, c]
    assert rt.files_of_unit("qa_subject", {"name": "sub-01"}, files) == [a]
    assert rt.files_of_unit("qa_dataset", {"name": "u", "wall_start": 150.0, "wall_end": 250.0}, files) == [b]
    assert rt.files_of_unit("qc_dataset", {"name": "u", "wall_start": 290.0, "wall_end": 299.8}, files) == [c]


def _named(name, body):
    body.__name__ = body.__qualname__ = name
    return body


def test_the_timers_attribute_time_to_report_tab_section_and_category():
    recorder = rt.Recorder()

    def wrap(func):
        return rt._wrap(func, recorder, "qa_dataset")

    plot = wrap(_named("plot_thing", lambda: time.sleep(0.03)))
    to_div = wrap(_named("_figure_to_div", lambda: time.sleep(0.02)))

    def section_body():
        plot()
        to_div()
        return "<section><h2>Summary distributions</h2></section>"

    section = wrap(_named("_build_summary_distributions_section", section_body))

    def tab_body(tab_name):
        time.sleep(0.01)
        return section()

    tab = wrap(_named("_build_tab_content", tab_body))
    page = wrap(_named("_build_report_html", lambda: (tab(tab_name="MAG"), tab("GRAD"))))
    unit = wrap(_named("make_dataset_plots_meg_qc", lambda: (page(), time.sleep(0.01))))
    unit()
    assert len(recorder.units) == 1
    measured = recorder.units[0]
    assert measured.name == "make_dataset_plots_meg_qc"
    sections = {(s["tab"], s["section"]): s["seconds"] for s in measured.sections}
    assert set(sections) == {("MAG", "Summary distributions"), ("MAG", rt.TAB_REST),
                             ("GRAD", "Summary distributions"), ("GRAD", rt.TAB_REST)}
    assert 0.045 <= sections[("MAG", "Summary distributions")] < 0.5
    assert 0.008 <= sections[("MAG", rt.TAB_REST)] < 0.3
    (page_seconds,) = measured.pages  # the page built, timed apart
    assert 0.05 <= page_seconds <= measured.end - measured.start - 0.009
    spent = measured.categories
    assert 0.055 <= spent["building figures"] < 0.6
    assert 0.035 <= spent["figures into the page"] < 0.4
    assert sum(spent.values()) == pytest.approx(measured.end - measured.start, abs=1e-6)


def test_a_subject_report_s_tabs_follow_the_metric(monkeypatch):
    recorder = rt.Recorder()
    wrap = lambda func: rt._wrap(func, recorder, "qa_subject")  # noqa: E731
    panel = wrap(_named("_metric_panel", lambda sub, run_label, metric: time.sleep(0.01)))
    unit = wrap(_named("process_subject", lambda sub: (panel(sub, "run-1", "STDs"),
                                                      panel(sub, "run-1", "EventSummary"))))
    unit(sub="009")
    measured = recorder.units[0]
    assert measured.name == "sub-009"
    assert [(s["tab"], s["section"]) for s in measured.sections] == [("STD", ""), ("Stimulus", "")]


def test_the_table_and_compare_commands_write_their_files(tmp_path, capsys):
    before, after = tmp_path / "a.json", tmp_path / "b.json"
    before.write_text(json.dumps(_result("a", 2.0, 1_000_000, 1.0)))
    after.write_text(json.dumps(_result("b", 1.0, 1_000_000, 1.0)))
    assert rt.main(["table", str(before), "--out", str(tmp_path / "a.md")]) == 0
    assert "| **ds dataset QA** | total | 2.0 | 1.00 | 2.00 |" in (tmp_path / "a.md").read_text()
    assert rt.main(["compare", str(before), str(after)]) == 0
    assert "-50.0 %" in capsys.readouterr().out


def test_the_peak_with_its_processes_adds_the_processes_a_process_started():
    """M3.1h: the memory of the processes a report's process started is summed with its own at one moment."""
    psutil = pytest.importorskip("psutil")
    import subprocess
    child = subprocess.Popen([sys.executable, "-c", "import time; x = bytearray(50_000_000); time.sleep(30)"])
    try:
        for _ in range(100):
            if rt._descendants_rss(psutil.Process()) > 40_000_000:
                break
            time.sleep(0.1)
        assert rt._descendants_rss(psutil.Process()) > 40_000_000
    finally:
        child.kill()
        child.wait()
    # The sampling adds them to its own, in the report being built and in the scope.
    child = subprocess.Popen([sys.executable, "-c", "import time; x = bytearray(50_000_000); time.sleep(30)"])
    recorder, stop = rt.Recorder(), threading.Event()
    recorder.unit = rt._Unit(name="report", start=0.0, wall_start=0.0)
    try:
        for _ in range(100):
            if rt._descendants_rss(psutil.Process()) > 40_000_000:
                break
            time.sleep(0.1)
        sampling = threading.Thread(target=rt._sample_memory, args=(recorder, stop))
        sampling.start()
        time.sleep(0.5)
        stop.set()
        sampling.join()
    finally:
        child.kill()
        child.wait()
    assert recorder.unit.peak > 0
    assert recorder.unit.tree_peak > recorder.unit.peak + 40_000_000
    assert recorder.tree_peak == recorder.unit.tree_peak
