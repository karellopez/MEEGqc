"""M3.1h item 2: a channel x epoch map's channel names stored once in its
payload (meg_qc.plotting.row_labels).

The map's hover reads each cell's channel from its ``customdata`` (plotly.js
reads a heatmap's hover data cell by cell), so the map held its channel's
name in every cell, and its "Heat summary variant" and "Channel order"
buttons held every variant again with the names of its right profile. Now
each list of names is held once (``rowLabels``) and every ``customdata``
that held it names it; the page's script puts them back before plotly.js is
given the figure or a control (report_page.ROW_LABELS_JS). Read as the page
draws it, every payload is the one written before, its traces and its
controls value by value and key by key, so every hover text and every
control's result is the one before."""
from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from meg_qc.outputs import Found
from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import meg_qc_dataset_plots as dsp
from meg_qc.plotting import row_labels
from meg_qc.plotting import universal_plots as up
from meg_qc.plotting.control_arrays import data_updates
from meg_qc.plotting.payload_json import payload_text
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.plotting.report_page import ROW_LABELS_JS, SCRIPT_START_JS, SCRIPT_START_VALUES_ONCE_JS


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
drawn = _load("payload_as_drawn", HERE / "payload_as_drawn.py")
compare = _load("compare_outputs_for_row_labels", HERE.parent / "scripts" / "compare_outputs.py")
NAMES = [f"MEG{n:04d}" for n in range(1, 13)]


def _dataset_map() -> go.Figure:
    """The dataset QA report's channel x epoch map of three variants."""
    rng = np.random.default_rng(5)
    variants = {label: rng.normal(size=(12, 30)) for label in ("Median", "Mean", "Upper tail")}
    return dsp.plot_heatmap_sorted_channels_windows(variants, "STD map", "STD (fT)", channel_names=NAMES)


def _subject_map(tmp_path) -> go.Figure:
    """The subject report's channel x epoch map (STD of magnetometers)."""
    rng = np.random.default_rng(6)
    frame = pd.DataFrame({"Name": NAMES, "Type": "mag", **{f"STD epoch_{e}": rng.normal(size=12) * 1e-13
                                                          for e in range(25)}})
    path = tmp_path / "sub-01_task-rest_desc-STDs_meg.tsv"
    frame.to_csv(path, sep="\t", index=False)
    (derivative,) = up.boxplot_epoched_xaxis_channels_csv(Found("std_per_channel", path, path.name, None, (), "meegqc",
                                                      "unreleased"), "mag", "stds")
    return derivative.content


def _payloads(fig: go.Figure, monkeypatch) -> tuple:
    """The figure's payload as the page writes it now, and as it was written
    before 3.1h (no names stored once), with the page's templates."""
    out = []
    for stored in (True, False):
        with monkeypatch.context() as patch:
            if not stored:
                patch.setattr(row_labels, "store_once", lambda figure, controls: [])
            lf.start_page()
            lf.figure_to_div(fig)
            (text,) = lf.LAZY_PLOT_PAYLOADS.values()
            out.append((text, dict(lf.LAZY_PLOT_TEMPLATES)))
    return tuple(out)


def _maps(tmp_path):
    return {"dataset QA": _dataset_map(), "subject": _subject_map(tmp_path)}


@pytest.mark.parametrize("which", ["dataset QA", "subject"])
def test_a_channel_by_epoch_map_holds_its_channel_names_once(which, tmp_path, monkeypatch):
    (now, templates), (before, _templates) = _payloads(_maps(tmp_path)[which], monkeypatch)
    payload = json.loads(now)
    assert len(now) < len(before) * 3 / 4 and before.count('"MEG0001"') > 50, "each name in every cell, before"
    lists = payload[row_labels.PAYLOAD_KEY]
    assert sorted(lists[0]) == sorted(NAMES) and lists[0] != NAMES, "the rows' names sorted by the map's order"
    assert lists[1:] == [NAMES], "and in their own order (the Channel order button's)"
    data = payload["figure"]["data"]
    heatmap = next(t for t in data if t["type"] == "heatmap")
    assert heatmap["customdata"] == {"rowLabels": 0, "columns": 30 if which == "dataset QA" else 25}
    assert [t["customdata"] for t in data if t["type"] == "scatter" and "customdata" in t] == [{"rowLabels": 0}] * 3
    named = [value for control in payload["controls"] for button in control["buttons"]
             for update, _traces in data_updates(button)
             for value in (update.get("customdata") or []) if isinstance(value, dict)]
    assert named and all(set(v) <= {"rowLabels", "columns"} for v in named)
    assert {v["rowLabels"] for v in named} == {0, 1}
    assert "MEG0001" not in json.dumps(payload["controls"]) and now.count('"MEG0001"') == 2


@pytest.mark.parametrize("which", ["dataset QA", "subject"])
def test_read_as_the_page_draws_it_the_payload_is_the_one_before(which, tmp_path, monkeypatch):
    """Every trace and every control (so every hover text, in every state the
    controls give) value by value and key by key as written before."""
    (now, templates), (before, _) = _payloads(_maps(tmp_path)[which], monkeypatch)
    assert drawn.drawn_text(now, templates) == drawn.drawn_text(before, templates)
    as_compared = compare.with_row_labels(json.loads(now))
    assert json.dumps(as_compared) == json.dumps(json.loads(before)), "compare_outputs reads it so too"


def test_every_customdata_put_back_is_its_own_copy_and_nothing_else_changes():
    figure = {"data": [{"type": "heatmap", "customdata": [["a", "a"], ["b", "b"]], "z": [[1, 2], [3, 4]]},
                       {"type": "scatter", "customdata": ["a", "b"], "x": [1, 2]}]}
    controls = [{"title": "Channel order", "buttons": [
        {"label": "x", "method": "update", "args": [{"customdata": [None, [["b", "b"], ["a", "a"]], ["b", "a"]]},
                                                    {"yaxis3.title.text": "t"}, [0, 1, 2]]},
        {"label": "y", "method": "relayout", "args": [{"customdata": [[["a", "a"], ["b", "b"]], ["a", "b"]]}]}]}]
    original = copy.deepcopy((figure, controls))
    lists = row_labels.store_once(figure, controls)
    assert lists == [["a", "b"], ["b", "a"]]
    assert figure["data"][0]["customdata"] == {"rowLabels": 0, "columns": 2}
    assert figure["data"][1]["customdata"] == {"rowLabels": 0}
    assert controls[0]["buttons"][0]["args"][0]["customdata"] == [None, {"rowLabels": 1, "columns": 2},
                                                                   {"rowLabels": 1}]
    assert controls[0]["buttons"][1] == original[1][0]["buttons"][1], "a relayout's arguments are not a trace's"
    payload = {"figure": figure, "controls": controls, row_labels.PAYLOAD_KEY: lists}
    assert compare.with_row_labels(payload) == {"figure": original[0], "controls": original[1]}


@pytest.mark.parametrize("figure, controls", [
    ({"data": [{"type": "heatmap", "customdata": [[1.0, 1.0], [2.0, 2.0]]}]}, []),          # numbers
    ({"data": [{"type": "heatmap", "customdata": [["a", "b"], ["c", "c"]]}]}, []),          # a row of two names
    ({"data": [{"type": "scatter", "customdata": [["a"], ["b"]]}]}, []),                    # one column
    ({"data": [{"type": "scatter", "customdata": ["a", "b"]}]}, []),                        # a list alone
    ({"data": [{"type": "heatmap", "customdata": [["a", "a"], ["b"]]}]}, []),               # ragged
    ({"data": [{"type": "heatmap", "z": [[1]]}]}, []),                                      # no customdata
    ({"data": [{"type": "heatmap", "customdata": [["a", "a"]]}]},
     [{"title": "t", "buttons": [{"label": "l", "method": "restyle", "args": [{"customdata": "a"}]}]}]),
])
def test_only_names_repeated_over_columns_are_stored(figure, controls):
    before = copy.deepcopy((figure, controls))
    lists = row_labels.store_once(figure, controls)
    if figure["data"][0].get("customdata") == {"rowLabels": 0, "columns": 2}:
        assert lists == [["a"]] and controls == before[1], "a control's value that is no list stays"
        return
    assert lists == [] and (figure, controls) == before


def test_numpy_arrays_of_names_are_read_as_their_lists():
    names = np.array(["a", "b", "c"], dtype=object)
    figure = {"data": [{"type": "heatmap", "customdata": np.tile(names[:, None], (1, 4))},
                       {"type": "scatter", "customdata": names}]}
    assert row_labels.store_once(figure, []) == [["a", "b", "c"]]
    assert [t["customdata"] for t in figure["data"]] == [{"rowLabels": 0, "columns": 4}, {"rowLabels": 0}]


def test_a_page_reads_every_payload_through_the_script_that_puts_the_names_back():
    assert ROW_LABELS_JS in SCRIPT_START_JS and ROW_LABELS_JS in SCRIPT_START_VALUES_ONCE_JS
    assert "return withRowLabels(payload);" in SCRIPT_START_JS
    assert "return withSharedArrays(withRowLabels(payload));" in SCRIPT_START_VALUES_ONCE_JS


def test_the_option_values_once_reads_the_map_as_before(tmp_path, monkeypatch):
    """With --store-values-once the right profiles' names are no more an
    array held three times (they name the list held once)."""
    fig = _dataset_map()
    texts = []
    for options in (ReportOptions(), ReportOptions(values_once=True)):
        lf.start_page(options=options)
        lf.figure_to_div(fig)
        texts.append(next(iter(lf.LAZY_PLOT_PAYLOADS.values())))
    templates = dict(lf.LAZY_PLOT_TEMPLATES)
    assert drawn.drawn_text(texts[1], templates) == drawn.drawn_text(texts[0], templates)
    assert len(payload_text(json.loads(texts[1]))) <= len(payload_text(json.loads(texts[0])))


_NODE = shutil.which("node")


@pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")
def test_the_page_script_puts_the_names_back(tmp_path, monkeypatch):
    """The script itself (run in Node): the payload of each map, read through
    it, is the payload written before 3.1h, every trace and every control;
    each customdata put back is its own array; a payload without names
    stored once is left as it is."""
    (now, _), (before, _) = _payloads(_dataset_map(), monkeypatch)
    plain = {"figure": {"data": [{"type": "scatter", "customdata": ["a"]}], "layout": {}}, "controls": []}
    script = (f"{ROW_LABELS_JS}\n"
              f"const out = [{now}, {json.dumps(plain)}].map(withRowLabels);\n"
              "const d = out[0].figure.data;\n"
              "const heat = d.find((t) => t.type === 'heatmap');\n"
              "const profiles = d.filter((t) => t.type === 'scatter' && t.customdata);\n"
              "out.push(profiles[0].customdata !== profiles[1].customdata && heat.customdata[0] !== heat.customdata[1]);\n"
              "console.log(JSON.stringify(out));\n")
    done = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    old = json.loads(before)
    assert out[0]["figure"]["data"] == old["figure"]["data"] and out[0]["controls"] == old["controls"]
    assert list(out[0]) == list(old), "the key taken out, the others in their order"
    assert out[1] == plain
    assert out[2] is True, "each customdata its own array"


def test_compare_outputs_reads_a_page_of_either_form_as_the_same_and_finds_a_changed_name(tmp_path, monkeypatch):
    """A page whose map holds its names once and the page written before 3.1h compare equal (both modes, both
    directions); a name changed in the list held once is found."""
    import plotly.graph_objects as go  # noqa: F401  (the figure's module, as the page builds it)
    (now, templates), (before, _) = _payloads(_dataset_map(), monkeypatch)
    elements = "".join(f"<script id='{k}' class='plot-template' type='application/json'>{v}</script>"
                       for k, v in templates.items())
    page = lambda payload: (f"<html><body><div data-payload-id='lazy-payload-1'></div>\n{elements}"  # noqa: E731
                            f"<script id='lazy-payload-1' type='application/json'>{payload}</script>\n</body></html>\n")
    rel = "reports/desc-datasetQaReport_meg.html"
    folders = {}
    for name, payload in (("before", before), ("now", now), ("changed", now.replace('"MEG0007"', '"MEG0070"', 1))):
        folders[name] = tmp_path / name
        (folders[name] / rel).parent.mkdir(parents=True)
        (folders[name] / rel).write_text(page(payload), encoding="utf-8")
    for flags in ([], ["--strict-order"]):
        assert compare.main([str(folders["before"]), str(folders["now"]), *flags]) == 0
        assert compare.main([str(folders["now"]), str(folders["before"]), *flags]) == 0
        assert compare.main([str(folders["before"]), str(folders["changed"]), *flags]) == 1
