"""M3.1e: the report option ``values_once`` (meg_qc.plotting.shared_values):
a figure's payload holds once each array several of its traces hold, its
traces name it, and the page's script puts a copy back into each before the
figure is drawn (report_page.SHARED_ARRAYS_JS). With the option, every
payload read as its page draws it is the payload of the page without it;
without it, nothing changes."""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from meg_qc.plotting.report_options import ReportOptions
import plotly.graph_objects as go
import pytest

from meg_qc.plotting import (lazy_figures as lf, meg_qc_dataset_plots, meg_qc_dataset_qc_plots,
                             meg_qc_multi_dataset_plots, meg_qc_plots)
from meg_qc.plotting.distribution_figures import add_pooled_violin_and_box
from meg_qc.plotting.payload_json import payload_text
from meg_qc.plotting.report_page import (SCRIPT_START_JS, SCRIPT_START_VALUES_ONCE_JS, SHARED_ARRAYS_JS,
                                         script_start_js)
from meg_qc.plotting.shared_values import PAYLOAD_KEY, REFERENCE, store_once


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
drawn = _load("payload_as_drawn", HERE / "payload_as_drawn.py")
compare = _load("compare_outputs", HERE.parent / "scripts" / "compare_outputs.py")


def _distribution(seed=0) -> go.Figure:
    """A violin, its box and its dots (with hover texts and colors), as the
    dataset reports draw one group."""
    rng = np.random.default_rng(seed)
    vals = rng.normal(size=60)
    fig = go.Figure()
    add_pooled_violin_and_box(fig, np.zeros(60), vals, "#4C78A8", "all")
    fig.add_trace(go.Scatter(x=rng.uniform(-0.2, 0.2, 60), y=vals, mode="markers",
                             text=np.array([f"sub-{i:02d}" for i in range(60)], dtype=object),
                             marker={"color": vals, "colorscale": "Viridis"}, customdata=vals))
    return fig


def _spectra(n=5) -> go.Figure:
    """Every channel's spectrum over the same frequencies."""
    freqs = np.linspace(0.5, 140, 400)
    return go.Figure([go.Scatter(x=freqs, y=np.exp(-freqs / (10 + c)), mode="lines", name=f"MEG{c}")
                      for c in range(n)])


def _both_pages(fig: go.Figure, register=lambda f: lf.figure_to_div(f)):
    """The figure's payload text on a page without and with the option."""
    texts = []
    for values_once in (False, True):
        lf.start_page(options=ReportOptions(values_once=values_once))
        register(fig)
        texts.append((lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"], dict(lf.LAZY_PLOT_TEMPLATES)))
    return texts


@pytest.mark.parametrize("make", [_distribution, _spectra], ids=["violin, box and dots", "spectra"])
def test_with_the_option_a_payload_drawn_is_the_payload_without_it(make):
    fig = make()
    before = fig.to_plotly_json()
    (plain, templates), (once, templates_once) = _both_pages(fig)
    assert PAYLOAD_KEY not in json.loads(plain)
    held = json.loads(once)
    assert held[PAYLOAD_KEY], "arrays stored once"
    assert len(once) < len(plain)
    assert drawn.drawn_text(once, templates_once) == drawn.drawn_text(plain, templates)
    # compare_outputs reads the two pages' payloads as the same values.
    page = "".join(f"<script id='{k}' class='plot-template' type='application/json'>{v}</script>"
                   for k, v in templates.items())
    for_a = compare.payloads_as_drawn(page + f"<script id='p' type='application/json'>{plain}</script>")
    for_b = compare.payloads_as_drawn(page + f"<script id='p' type='application/json'>{once}</script>")
    out = []
    compare.compare_json_values(compare._decode(for_a), compare._decode(for_b), "", compare.Tally(), out)
    assert out == [] and json.dumps(for_a) == json.dumps(for_b)
    assert payload_text(fig.to_plotly_json()) == payload_text(before), "the figure given is left as it was"


def test_each_array_is_stored_once_and_named_where_it_was():
    figure = {"data": [{"type": "violin", "y": [1.5, 2.5, 3.5] * 20, "x": [0] * 60},
                       {"type": "box", "y": [1.5, 2.5, 3.5] * 20, "x": [0] * 60, "name": "box"},
                       {"type": "scatter", "y": [1.5, 2.5, 3.5] * 20, "marker": {"color": [1.5, 2.5, 3.5] * 20},
                        "text": ["a"], "customdata": np.array(["s"] * 30, dtype=object)},
                       {"type": "scatter", "text": np.array(["s"] * 30, dtype=object), "y": [9.0, 8.0]}],
              "layout": {"xaxis": {"range": [0, 1]}}}
    shared = store_once(figure)
    y, x, words = [1.5, 2.5, 3.5] * 20, [0] * 60, np.array(["s"] * 30, dtype=object)
    assert [payload_text(a) for a in shared] == [payload_text(v) for v in (y, x, words)]
    data = figure["data"]
    assert data[0]["y"] == data[1]["y"] == data[2]["y"] == data[2]["marker"]["color"] == {REFERENCE: 0}
    assert data[0]["x"] == data[1]["x"] == {REFERENCE: 1}
    assert data[2]["customdata"] == data[3]["text"] == {REFERENCE: 2}
    assert data[2]["text"] == ["a"] and data[3]["y"] == [9.0, 8.0] and data[1]["name"] == "box"
    assert figure["layout"] == {"xaxis": {"range": [0, 1]}}, "the layout is never changed"


def test_an_array_is_stored_once_only_where_the_payload_is_shorter():
    # Text of 7 characters: twice 14 against two names and the array.
    short = {"data": [{"type": "scatter", "x": [1, 2, 3]}, {"type": "scatter", "x": [1, 2, 3]}]}
    assert store_once(short) == [] and short["data"][0]["x"] == [1, 2, 3]
    longer = {"data": [{"type": "scatter", "x": list(range(30))}] * 1 + [{"type": "scatter", "x": list(range(30))}]}
    assert len(store_once(longer)) == 1
    # Equal values in another form are not the same text: never one.
    forms = {"data": [{"type": "scatter", "x": [1.0] * 40}, {"type": "scatter", "x": [1] * 40},
                      {"type": "scatter", "x": {"dtype": "f8", "bdata": "AAAAAAAA8D8=" * 4}}]}
    assert store_once(forms) == []
    assert store_once({"data": []}) == [] and store_once({}) == []


def test_typed_arrays_are_told_apart_by_their_text():
    a = {"dtype": "f8", "bdata": "AAAAAAAA8D8AAAAAAAAAQA==" * 8}
    b = {"dtype": "f4", "bdata": "AAAAAAAA8D8AAAAAAAAAQA==" * 8}
    c = {"dtype": "f8", "bdata": "AAAAAAAA8D8AAAAAAAAAQA==" * 8, "shape": "2, 32"}
    figure = {"data": [{"type": "heatmap", "z": dict(c)}, {"type": "scatter", "x": dict(a), "y": dict(b)},
                       {"type": "scatter", "x": dict(a), "y": dict(b)}, {"type": "heatmap", "z": dict(c)}]}
    shared = store_once(figure)
    assert shared == [c, a, b]
    assert [t.get("x", t.get("z")) for t in figure["data"]] == [{REFERENCE: 0}, {REFERENCE: 1}, {REFERENCE: 1},
                                                                 {REFERENCE: 0}]


def test_a_page_without_the_option_writes_its_payloads_as_before():
    fig = _distribution()
    lf.start_page()
    lf.figure_to_div(fig)
    plain = lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"]
    lf.start_page(options=ReportOptions(values_once=False))
    lf.figure_to_div(fig)
    assert lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"] == plain and PAYLOAD_KEY not in plain
    assert script_start_js() == script_start_js(False) == SCRIPT_START_JS


def test_the_subject_report_s_figures_store_their_arrays_once_too():
    (plain, templates), (once, templates_once) = _both_pages(
        _spectra(), register=meg_qc_plots._register_lazy_plotly_figure)
    assert PAYLOAD_KEY in json.loads(once) and PAYLOAD_KEY not in json.loads(plain)
    assert drawn.drawn_text(once, templates_once) == drawn.drawn_text(plain, templates)


def _pages(values_once: bool) -> dict:
    return {
        "subject": meg_qc_plots._build_subject_report_html(subject="sub-01", dataset_name="ds", metrics_payload={},
                                                           overview_payload=[], summary_payload=[],
                                                           report_options=ReportOptions(values_once=values_once)),
        "dataset QA": meg_qc_dataset_plots._build_report_html(
            "ds", {}, {}, report_options=ReportOptions(values_once=values_once)),
        "dataset QC": meg_qc_dataset_qc_plots._build_report_html(
            "ds", pd.DataFrame(), [], "", {}, {}, allowed_tabs=[],
            report_options=ReportOptions(values_once=values_once)),
        "multi-dataset QA": meg_qc_multi_dataset_plots._build_multi_dataset_report_html(
            [], [], report_options=ReportOptions(values_once=values_once)),
    }


def test_every_page_with_the_option_reads_its_payloads_through_the_script_that_puts_arrays_back():
    for name, page in _pages(True).items():
        assert page.count(SCRIPT_START_VALUES_ONCE_JS) == 1, name
        assert page.count("function withSharedArrays(payload) {") == 1, name
        assert "const payload = withPlotTemplate(JSON.parse(payloadEl.textContent));" in page, name
    for name, page in _pages(False).items():
        assert page.count(SCRIPT_START_JS) == 1 and "withSharedArrays" not in page, name
    # The option's page is the default page with the script's start changed and the line
    # that says the page was built with the option (3.1f), and only that.
    said = "<p><strong>Report options:</strong> --store-values-once</p>"
    for (name, plain), once in zip(_pages(False).items(), _pages(True).values()):
        stamp = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
        assert once.count(said) == 1, name
        assert stamp.sub("", once.replace(SCRIPT_START_VALUES_ONCE_JS, SCRIPT_START_JS).replace(said, "")) == \
            stamp.sub("", plain), name


_NODE = shutil.which("node")


@pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")
def test_the_page_script_puts_a_copy_of_each_array_back():
    """The script itself, run in Node: every property that names an array
    (also nested) gets a copy of its own, the payload loses its key, the
    template is put back as before, and a payload without arrays stored once
    is drawn as it is."""
    payloads = [
        {"figure": {"data": [{"type": "violin", "y": {"sharedArray": 0}, "x": {"sharedArray": 1}},
                             {"type": "box", "y": {"sharedArray": 0}, "name": "b",
                              "marker": {"color": {"sharedArray": 1}, "size": 3}},
                             {"type": "scatter", "y": [1, 2], "error_y": {"array": {"sharedArray": 1}}}],
                    "layout": {"template": "lazy-template-1"}},
         "sharedArrays": [{"dtype": "f8", "bdata": "AAAAAAAA8D8="}, [1, 2, 3]], "kind": "Distribution"},
        {"figure": {"data": [{"type": "scatter", "x": [1, 2]}], "layout": {}}},
        None,
    ]
    script = ("const elements = {'lazy-template-1': {textContent: '{\"layout\": {\"font\": {\"size\": 9}}}'}};\n"
              "const document = {getElementById: (id) => elements[id] || null};\n"
              f"{SCRIPT_START_VALUES_ONCE_JS.split(chr(10), 2)[2]}\n"
              f"const out = {json.dumps(payloads)}.map(withPlotTemplate);\n"
              "const d = out[0].figure.data;\n"
              "out.push(d[0].y !== d[1].y && d[0].x !== d[1].marker.color && d[1].marker.color !== d[2].error_y.array);\n"
              "console.log(JSON.stringify(out));\n")
    done = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    spec, numbers = {"dtype": "f8", "bdata": "AAAAAAAA8D8="}, [1, 2, 3]
    assert out[0] == {"figure": {"data": [{"type": "violin", "y": spec, "x": numbers},
                                          {"type": "box", "y": spec, "name": "b",
                                           "marker": {"color": numbers, "size": 3}},
                                          {"type": "scatter", "y": [1, 2], "error_y": {"array": numbers}}],
                                 "layout": {"template": {"layout": {"font": {"size": 9}}}}},
                      "kind": "Distribution"}
    assert out[1:3] == payloads[1:3]
    assert out[3] is True, "each property its own copy"
    assert SHARED_ARRAYS_JS in SCRIPT_START_VALUES_ONCE_JS
