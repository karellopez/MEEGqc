"""M3.1i: a dataset-level channel x epoch map's two controls give it their
combination.

The map (``meg_qc_dataset_plots.plot_heatmap_sorted_channels_windows``, in
the dataset and multi-dataset QA reports) has "Heat" buttons (its variants:
the median, mean and upper tail across recordings) and "Channels" buttons
(the channels sorted, or in their natural order). Before 3.1i each "Heat"
button gave its variant in the sorted order whatever order was shown, and
each "Channels" button gave the first variant whatever variant was shown.
Now a "Heat" button holds its variant in both orders (``args``: sorted, none
for the variant the map is drawn with; ``args2``: natural), a "Channels"
button is a skip button holding its order and axis title, and the page's
script gives the map the combination of the two buttons shown
(``report_page.CONTROL_FORMS_JS``).

Checked here against the map's definition computed independently (the
channels sorted by the base variant's summary; each profile a quantile or
mean of the shown rows): every combination, reached by every sequence of up
to three clicks, from the payload as the page's own script reads and runs
it (in Node, with a stand-in for plotly.js's restyle, update and relayout);
the payload holds what each combination shows; a map with one variant keeps
its "Channels" buttons as before.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting.meg_qc_dataset_plots import plot_heatmap_sorted_channels_windows
from meg_qc.plotting.report_page import CONTROL_FORMS_JS, PLOTLY_CONTROL_ACTION_JS, ROW_LABELS_JS
from meg_qc.plotting.report_options import ReportOptions


def _load_drawn():
    spec = importlib.util.spec_from_file_location("payload_as_drawn", Path(__file__).resolve().parent /
                                                  "payload_as_drawn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


drawn = _load_drawn()
decoded = drawn.decoded
_NODE = shutil.which("node")
VARIANTS = ("Median", "Mean", "Upper tail")
ORDERS = ("sorted", "natural")
TITLES = {"sorted": "Sorted channel index", "natural": "Channel index (original)"}
NAMES = [f"MEG{n:04d}" for n in (11, 7, 23, 5, 31)]


def _variants() -> dict:
    """Three variants of a 5 channels x 4 epochs map that sort differently, one
    with a channel missing an epoch (NaN)."""
    rng = np.random.default_rng(3)
    base = rng.normal(10.0, 3.0, size=(5, 4))
    mean = base[::-1] * 1.3 + rng.normal(0, 0.1, size=(5, 4))
    tail = base[[2, 0, 4, 1, 3]] * 2.1
    tail[1, 3] = np.nan
    return {"Median": base, "Mean": mean, "Upper tail": tail}


def _expected(variants: dict, variant: str, order: str) -> dict:
    """What the map shows of ``variant`` in ``order``, from its definition:
    the channels sorted by the median over epochs of the base variant (the
    median), highest first; the top profiles over the shown channels, the
    right profiles over each channel's epochs."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ranking = np.argsort(np.nan_to_num(np.nanmedian(variants["Median"], axis=1), nan=-np.inf))[::-1]
        rows = ranking if order == "sorted" else np.arange(len(NAMES))
        arr = variants[variant][rows]
        top = {q: np.nanquantile(arr, q, axis=0) for q in (0.05, 0.25, 0.75, 0.95)}
        right = {q: np.nanquantile(arr, q, axis=1) for q in (0.05, 0.25, 0.75, 0.95)}
        top_mid, top_mean = np.nanmedian(arr, axis=0), np.nanmean(arr, axis=0)
        right_mid, right_mean = np.nanmedian(arr, axis=1), np.nanmean(arr, axis=1)
    epochs, channels = list(range(arr.shape[1])), list(range(arr.shape[0]))
    names = [NAMES[i] for i in rows]
    x = [epochs] * 8 + [right[0.95], right[0.05], right[0.75], right[0.25], right_mid, right_mean, right[0.95]]
    y = [top[0.95], top[0.05], top[0.75], top[0.25], top_mid, top_mean, top[0.95]] + [channels] * 8
    return {"x": [np.asarray(v, dtype=float).tolist() for v in x],
            "y": [np.asarray(v, dtype=float).tolist() for v in y],
            "z": arr.tolist(), "heat_names": [[n] * len(epochs) for n in names],
            "right_names": names, "title": TITLES[order]}


def _close(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def _shows(state: dict, expected: dict) -> bool:
    """True when the traces and title of a map's ``state`` are ``expected``."""
    traces = state["data"]
    return (all(_close(traces[i]["x"], expected["x"][i]) for i in range(15))
            and all(_close(traces[i]["y"], expected["y"][i]) for i in range(15))
            and _close(traces[7]["z"], expected["z"])
            and traces[7]["customdata"] == expected["heat_names"]
            and all(traces[i]["customdata"] == expected["right_names"] for i in (12, 13, 14))
            and state["title"] == expected["title"])


@pytest.fixture(scope="module")
def page_payload():
    """The map's payload as a dataset QA page stores it (one figure)."""
    variants = _variants()
    fig = plot_heatmap_sorted_channels_windows(variants, title="STD map", color_title="STD (fT)",
                                               channel_names=NAMES)
    lf.start_page(options=ReportOptions())
    lf.figure_to_div(fig)
    (text,) = lf.LAZY_PLOT_PAYLOADS.values()
    return variants, text


def _controls(payload: dict) -> dict:
    return {control["title"]: control for control in payload["controls"]}


def test_a_heat_button_holds_its_variant_in_both_orders_and_a_channels_button_its_order(page_payload):
    variants, text = page_payload
    payload = json.loads(text)
    controls = _controls(payload)
    heat, channels = controls["Heat summary variant"], controls["Channel order"]
    assert [b["label"].strip() for b in heat["buttons"]] == [f"Heat: {v}" for v in VARIANTS]
    assert heat["buttons"][0]["args"] == [], "the variant the map is drawn with: the map's own data"
    assert all(b["method"] == "restyle" and len(b["args"]) == 2 for b in heat["buttons"][1:])
    assert all(b["method"] == "restyle" and len(b["args2"]) == 2 for b in heat["buttons"])
    assert [b["method"] for b in channels["buttons"]] == ["skip", "skip"]
    assert [b["args"] for b in channels["buttons"]] == [[0, {"yaxis3.title.text": TITLES["sorted"]}],
                                                        [1, {"yaxis3.title.text": TITLES["natural"]}]]


def test_the_payload_holds_what_each_combination_shows(page_payload):
    """The map's traces are the first variant, sorted; each other combination
    is a "Heat" button's ``args`` (sorted) or ``args2`` (natural)."""
    variants, text = page_payload
    payload = decoded(_with_names(json.loads(text)))
    traces = payload["figure"]["data"]
    shown = {"data": traces, "title": TITLES["sorted"]}
    assert _shows(shown, _expected(variants, "Median", "sorted"))
    heat = _controls(payload)["Heat summary variant"]["buttons"]
    for index, variant in enumerate(VARIANTS):
        for order, args in (("sorted", heat[index]["args"]), ("natural", heat[index]["args2"])):
            if not args:
                continue
            update, indices = args
            assert indices == list(range(15))
            state = {"data": [dict(traces[i], **{k: update[k][i] for k in update if update[k][i] is not None})
                              for i in range(15)], "title": TITLES[order]}
            assert _shows(state, _expected(variants, variant, order)), (variant, order)


def _with_names(payload: dict) -> dict:
    drawn._with_row_labels(payload)
    return payload


#: The page's own scripts that read a payload and run a control, with a
#: stand-in for plotly.js: restyle and update give trace i entry i modulo the
#: list (an undefined entry leaves it, null takes it away), relayout sets a
#: dotted key of the layout, as plotly.js does.
_HARNESS = """
const Plotly = {
  restyle(gd, update, traces) { applyData(gd, update, traces); },
  update(gd, update, layout, traces) { applyData(gd, update, traces); Plotly.relayout(gd, layout); },
  relayout(gd, layout) { Object.keys(layout || {}).forEach((k) => { gd.layoutSet[k] = layout[k]; }); },
};
function applyData(gd, update, traces) {
  const indices = Array.isArray(traces) ? traces : gd.data.map((_, i) => i);
  Object.keys(update || {}).forEach((key) => {
    const values = update[key];
    indices.forEach((t, k) => {
      const value = Array.isArray(values) ? values[k % values.length] : values;
      if (value === undefined) return;
      if (value === null) { delete gd.data[t][key]; return; }
      gd.data[t][key] = value;
    });
  });
}
"""


def _run_node(text: str, sequences: list) -> list:
    script = (f"{_HARNESS}\n{ROW_LABELS_JS}\n{PLOTLY_CONTROL_ACTION_JS}\n"
              f"const sequences = {json.dumps(sequences)};\n"
              f"const text = {json.dumps(text)};\n"
              """
const out = sequences.map((clicks) => {
  const payload = withRowLabels(JSON.parse(text));
  const gd = {data: payload.figure.data, layoutSet: {}};
  const byLabel = {};
  payload.controls.forEach((c) => c.buttons.forEach((b) => { byLabel[b.label.trim()] = b; }));
  rememberForms(gd, payload.controls);
  clicks.forEach((label) => runPlotlyControlAction(gd, byLabel[label]));
  return {data: gd.data.map((t) => ({x: t.x, y: t.y, z: t.z, customdata: t.customdata})),
          title: gd.layoutSet['yaxis3.title.text'] || 'Sorted channel index'};
});
console.log(JSON.stringify(out));
""")
    done = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return decoded(json.loads(done.stdout))


@pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")
def test_every_combination_is_reached_in_every_order_and_shown_as_both_buttons_say(page_payload):
    """Every sequence of up to three clicks on the five buttons, from the map
    as drawn: the map then shows the variant of the last "Heat" button and the
    order of the last "Channels" button clicked (the first variant and the
    sorted order before any), every value as the definition gives it."""
    variants, text = page_payload
    buttons = [f"Heat: {v}" for v in VARIANTS] + ["Channels: Sorted (high→low)", "Channels: Natural order"]
    sequences = [list(s) for n in range(4) for s in itertools.product(buttons, repeat=n)]
    states = _run_node(text, sequences)
    reached = set()
    for clicks, state in zip(sequences, states):
        variant = next((c[6:] for c in reversed(clicks) if c.startswith("Heat: ")), "Median")
        order = next(("natural" if "Natural" in c else "sorted" for c in reversed(clicks)
                      if c.startswith("Channels")), "sorted")
        assert _shows(state, _expected(variants, variant, order)), (clicks, variant, order)
        if len(clicks) == 2 and {c[:4] for c in clicks} == {"Heat", "Chan"}:
            reached.add((variant, order, clicks[0][:4]))
    assert reached == {(v, o, first) for v in VARIANTS for o in ORDERS for first in ("Heat", "Chan")}, \
        "every combination reached by two clicks in either order"


@pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")
def test_every_combination_is_shown_as_well_with_shared_values_stored_once(page_payload):
    """With the option that stores once the values several traces hold
    (``--store-values-once``), which the page puts back first, every
    combination shows the same."""
    variants, _text = page_payload
    fig = plot_heatmap_sorted_channels_windows(variants, title="STD map", color_title="STD (fT)",
                                               channel_names=NAMES)
    lf.start_page(options=ReportOptions(values_once=True))
    lf.figure_to_div(fig)
    (text,) = lf.LAZY_PLOT_PAYLOADS.values()
    payload = json.loads(text)
    assert "sharedArrays" in payload, "the option stored the top profiles' epochs once"
    from meg_qc.plotting.report_page import SHARED_ARRAYS_JS  # the page reads them back first
    shared = json.loads(_run_node_shared(text, SHARED_ARRAYS_JS))
    for state, (variant, order) in zip(decoded(shared), itertools.product(VARIANTS, ORDERS)):
        assert _shows(state, _expected(variants, variant, order)), (variant, order)


def _run_node_shared(text: str, shared_js: str) -> str:
    script = (f"{_HARNESS}\n{ROW_LABELS_JS}\n{shared_js}\n{PLOTLY_CONTROL_ACTION_JS}\n"
              f"const text = {json.dumps(text)};\n"
              f"const targets = {json.dumps([[v, o] for v in VARIANTS for o in ORDERS])};\n"
              """
const out = targets.map(([variant, order]) => {
  const payload = withSharedArrays(withRowLabels(JSON.parse(text)));
  const gd = {data: payload.figure.data, layoutSet: {}};
  const byLabel = {};
  payload.controls.forEach((c) => c.buttons.forEach((b) => { byLabel[b.label.trim()] = b; }));
  rememberForms(gd, payload.controls);
  runPlotlyControlAction(gd, byLabel[order === 'natural' ? 'Channels: Natural order' : 'Channels: Sorted (high→low)']);
  runPlotlyControlAction(gd, byLabel['Heat: ' + variant]);
  return {data: gd.data.map((t) => ({x: t.x, y: t.y, z: t.z, customdata: t.customdata})),
          title: gd.layoutSet['yaxis3.title.text'] || 'Sorted channel index'};
});
console.log(JSON.stringify(out));
""")
    done = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_a_map_with_one_variant_keeps_its_channels_buttons():
    """No "Heat" buttons: each "Channels" button gives the map's data in its
    order itself, as before 3.1i."""
    variants = _variants()
    fig = plot_heatmap_sorted_channels_windows({"Median": variants["Median"]}, title="t", color_title="STD (fT)",
                                               channel_names=NAMES)
    lf.start_page(options=ReportOptions())
    lf.figure_to_div(fig)
    (text,) = lf.LAZY_PLOT_PAYLOADS.values()
    payload = decoded(_with_names(json.loads(text)))
    controls = _controls(payload)
    assert "Heat summary variant" not in controls
    traces = payload["figure"]["data"]
    for order, button in zip(ORDERS, controls["Channel order"]["buttons"]):
        update, layout, indices = button["args"]
        assert button["method"] == "update" and layout == {"yaxis3.title.text": TITLES[order]}
        state = {"data": [dict(traces[i], **{k: update[k][i] for k in update if update[k][i] is not None})
                          for i in indices], "title": TITLES[order]}
        assert _shows(state, _expected(variants, "Median", order)), order


def test_every_page_that_runs_controls_has_the_script():
    """The script is in what every page runs a control with, and a skip
    button of a figure without the two controls runs nothing."""
    from meg_qc.plotting import meg_qc_multi_dataset_plots
    from meg_qc.plotting.report_page import CONTROLS_PANEL_JS, PLOTLY_CONTROL_RUN_JS
    assert CONTROL_FORMS_JS in PLOTLY_CONTROL_ACTION_JS
    assert "rememberForms(plotEl, groups);" in CONTROLS_PANEL_JS
    run = PLOTLY_CONTROL_RUN_JS.lstrip()
    assert run.startswith("if (!plotEl.data) {"), "a control runs on a figure that is drawn (3.2a)"
    assert run.index("rememberRun(plotEl, control);") < run.index("control = controlInForm(plotEl, control);")
    assert "{CONTROL_FORMS_JS}" in open(meg_qc_multi_dataset_plots.__file__, encoding="utf-8").read()


def test_the_natural_forms_are_stored_as_the_sorted_ones(page_payload):
    """A "Heat" button's ``args2`` is stored as its ``args``: its arrays in
    plotly's binary form where that is shorter (the arrays without a NaN), its
    channel names named in the payload's lists held once, and with
    ``--float32-heatmaps`` its heatmap values as 32-bit floats."""
    variants, text = page_payload
    payload = json.loads(text)
    heat = _controls(payload)["Heat summary variant"]["buttons"]
    lists = payload["rowLabels"]
    form = lambda value: "binary" if isinstance(value, dict) and "bdata" in value else type(value).__name__  # noqa: E731 - a one-line rule, read where it is used
    for button in heat:
        for args in (button["args"], button["args2"]):
            if not args:
                continue
            update = args[0]
            assert update["customdata"][7] == {"rowLabels": lists.index(_names_of(update, lists)), "columns": 4}
            assert "MEG0005" not in json.dumps(update)
        if button["args"]:
            sorted_, natural = button["args"][0], button["args2"][0]
            assert [[form(v) for v in sorted_[k]] for k in ("x", "y")] == \
                [[form(v) for v in natural[k]] for k in ("x", "y")], "stored in the same forms"
            assert "binary" in [form(v) for v in natural["x"]]
    fig = plot_heatmap_sorted_channels_windows(variants, title="STD map", color_title="STD (fT)",
                                               channel_names=NAMES)
    lf.start_page(options=ReportOptions(heatmap_float32=True))
    lf.figure_to_div(fig)
    (f32,) = lf.LAZY_PLOT_PAYLOADS.values()
    heat32 = _controls(json.loads(f32))["Heat summary variant"]["buttons"]
    for button in heat32:
        for args in (button["args"], button["args2"]):
            if args:
                z = args[0]["z"][7]
                assert isinstance(z, dict) and z["dtype"] == "f4", "float32 in both forms"


def _names_of(update: dict, lists: list) -> list:
    return lists[update["customdata"][12]["rowLabels"]]


@pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")
def test_a_skip_button_of_a_figure_without_the_two_controls_runs_nothing():
    script = (f"{CONTROL_FORMS_JS}\n{PLOTLY_CONTROL_ACTION_JS}\n"
              "const calls = [];\n"
              "const Plotly = {restyle: (...a) => calls.push('restyle'), update: (...a) => calls.push('update'),\n"
              "                relayout: (...a) => calls.push('relayout')};\n"
              "const gd = {data: [{}]};\n"
              "rememberForms(gd, [{title: 't', buttons: [{label: 'a', method: 'restyle', args: [{}]}]}]);\n"
              "runPlotlyControlAction(gd, {label: 'b', method: 'skip', args: [1, {'yaxis.title.text': 'x'}]});\n"
              "runPlotlyControlAction(gd, {label: 'c', method: 'restyle', args: [{'x': [[1]]}, [0]]});\n"
              "console.log(JSON.stringify([calls, gd.__forms === undefined]));\n")
    done = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [["restyle"], True]
