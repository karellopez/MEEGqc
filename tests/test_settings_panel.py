"""M3.1h item 3: what a page's Plot settings panel lists of its figures,
written once in the page (meg_qc.plotting.settings_panel).

The panel (the button at every report page's top right) lists the controls
of the page's figures by plot kind: of each figure its kind, and of each of
its controls the title and the buttons' labels. It read them from every
figure's payload, so opening it parsed every payload of the page (MOUS's
dataset QA page: the JavaScript heap from 21 to 1,116 MB). The page now
holds them once in an element of its own, and the panel reads that element,
never a payload: on a page of each kind it is given what it read before,
lists what it listed, and parses no payload."""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import plotly.graph_objects as go
import pytest

from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import settings_panel
from meg_qc.plotting.meg_qc_plots import _PLOT_SETTINGS_JS
from meg_qc.plotting.report_options import ReportOptions

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sections = _load("report_sections_for_settings_panel", REPO / "tests" / "test_report_sections.py")
compare = sections.compare

_ELEMENT = re.compile(r"<script id='([^']+)' class='plot-settings' type='application/json'>(.*?)</script>", re.S)
_PAYLOAD = re.compile(r"<script id='([^']+)' type='application/json'>(.*?)</script>", re.S)
_PLACEHOLDER = re.compile(r"class='js-lazy-plot' data-payload-id='([^']+)'")


def test_an_entry_is_a_figure_s_kind_and_its_controls_titles_and_labels():
    controls = [{"title": "Line thickness level", "active": 1,
                 "buttons": [{"label": "   1   ", "method": "restyle", "args": [{"line.width": [1.0]}]},
                             {"label": "2", "method": "restyle", "args": [{"line.width": [2.0]}]}]},
                {"title": "X axis scale", "active": 0, "buttons": [{"label": "Linear", "method": "relayout",
                                                                     "args": [{"xaxis.type": "linear"}]}]}]
    assert json.loads(settings_panel.entry("Line / spectrum", controls)) == {
        "kind": "Line / spectrum",
        "controls": [{"title": "Line thickness level", "buttons": [{"label": "   1   "}, {"label": "2"}]},
                     {"title": "X axis scale", "buttons": [{"label": "Linear"}]}]}
    assert settings_panel.entry("Heatmap", []) is None, "the panel lists nothing of a figure without a control"


def test_the_element_holds_each_entry_once_and_each_figure_s_by_its_payload():
    a, b = settings_panel.entry("A", [{"title": "t", "buttons": [{"label": "</script>"}]}]), \
        settings_panel.entry("B", [{"title": "u", "buttons": []}])
    html = settings_panel.element_html("lazy-qc", {"lazy-qc-payload-1": a, "lazy-qc-payload-3": b,
                                                   "lazy-qc-payload-4": a})
    ident, body = _ELEMENT.fullmatch(html).groups()
    assert ident == "lazy-qc-plot-settings" and "</script>" not in body
    listed = json.loads(body.replace("<\\/", "</"))
    assert listed == {"entries": [json.loads(a), json.loads(b)],
                      "of": {"lazy-qc-payload-1": 0, "lazy-qc-payload-3": 1, "lazy-qc-payload-4": 0}}
    assert settings_panel.element_html("lazy", {}) == (
        "<script id='lazy-plot-settings' class='plot-settings' type='application/json'>"
        '{"entries":[],"of":{}}</script>')


def test_a_page_holds_what_its_panel_lists_of_every_figure_with_controls():
    lf.start_page()
    lf.figure_to_div(go.Figure(go.Scatter(x=[0, 1], y=[1, 2])))  # line and axis controls
    lf.figure_to_div(go.Figure(go.Pie(values=[1, 2])))  # no control
    lf.figure_to_div(go.Figure(go.Scatter(x=[0, 1], y=[2, 3])))
    tags = lf.payload_script_tags_html()
    ident, body = _ELEMENT.match(tags).groups()
    listed = json.loads(body)
    assert ident == "lazy-plot-settings" and list(listed["of"]) == ["lazy-payload-1", "lazy-payload-3"]
    assert listed["of"]["lazy-payload-1"] == listed["of"]["lazy-payload-3"] == 0 and len(listed["entries"]) == 1
    assert listed["entries"][0]["kind"] == "Line / spectrum"
    assert tags.index("plot-settings") < tags.index("plot-template"), "before the templates and payloads"


# --------------------------------------------------------------------------- #
# On a page of each kind: what the panel is given and what it lists
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    root = tmp_path_factory.mktemp("panel")
    datasets = sections.reports._calculated_dataset(root / "ds1", 0), \
        sections.reports._calculated_dataset(root / "ds2", 7)
    return sections._built_pages(datasets, ReportOptions())


@pytest.fixture
def subject_page(tmp_path, monkeypatch):
    page, _built, _sensors = sections._subject_report(tmp_path, monkeypatch, ReportOptions())
    return page


def _expected(page: str) -> dict:
    """What the panel read before 3.1h of each figure of the page with
    controls (its payload's kind and its controls' titles and labels)."""
    out = {}
    for pid, text in _PAYLOAD.findall(page):
        payload = json.loads(text)
        if payload.get("controls"):
            out[pid] = {"kind": payload["kind"], "controls": [
                {"title": c["title"], "buttons": [{"label": b["label"]} for b in c["buttons"]]}
                for c in payload["controls"]]}
    return out


def _check(page: str) -> None:
    (_ident, body), = _ELEMENT.findall(page)
    listed = json.loads(body.replace("<\\/", "</"))
    expected = _expected(page)
    assert {pid: listed["entries"][i] for pid, i in listed["of"].items()} == expected
    assert list(listed["of"]) == list(expected), "in the page's order"
    assert len({json.dumps(e) for e in listed["entries"]}) == len(listed["entries"]), "each entry once"
    assert compare.panel_problem(page, compare.payloads_as_drawn(page)) == ""
    _node_panel(page)


def test_a_dataset_level_page_of_each_kind_gives_the_panel_what_it_read(pages):
    assert set(pages) == {"dataset QA", "dataset QC", "multi-dataset QC", "multi-dataset QA"}
    for name, page in pages.items():
        assert page.count("class='plot-settings'") == 1, name
        assert _expected(page), f"{name}: figures with controls"
        _check(page)


def test_the_subject_page_gives_the_panel_what_it_read(subject_page):
    assert subject_page.count("class='plot-settings'") == 1
    _check(subject_page)


def test_the_panel_reads_no_payload():
    assert "getPayloadFromScript" not in _PLOT_SETTINGS_JS
    assert "__psAllPayloads" not in _PLOT_SETTINGS_JS
    assert "script.plot-settings" in _PLOT_SETTINGS_JS


def test_compare_outputs_finds_a_list_that_differs_from_the_figures(pages):
    page = pages["dataset QC"]
    payloads = compare.payloads_as_drawn(page)
    (_ident, body), = _ELEMENT.findall(page)
    listed = json.loads(body)
    listed["entries"][0]["controls"][0]["buttons"][0]["label"] = "changed"
    wrong = page.replace(body, json.dumps(listed, separators=(",", ":")))
    assert "the Plot settings list differs" in compare.panel_problem(wrong, payloads)
    first = next(iter(listed["of"]))
    del listed["of"][first]
    assert "the Plot settings list differs" in compare.panel_problem(
        page.replace(body, json.dumps(listed, separators=(",", ":"))), payloads)


_NODE = shutil.which("node")

#: The panel's reading before 3.1h (meg_qc_plots._PLOT_SETTINGS_JS at b405043c): every placeholder's payload.
_BEFORE = """
function __psFigureControlsBefore() {
  var out = [];
  Array.prototype.forEach.call(document.querySelectorAll('.js-lazy-plot'), function(el) {
    var p = (typeof getPayloadFromScript === 'function') ? getPayloadFromScript(el.dataset.payloadId) : null;
    if (p) out.push(p);
  });
  return out;
}
"""


def _node_panel(page: str) -> None:
    """The panel's script run in Node on the page (a document of its
    placeholders, its payload elements and its element of what the panel
    lists): its kinds, its controls under every scope and the kinds of each
    title, read now and as read before 3.1h, are the same; reading them now
    parses no payload."""
    if _NODE is None:
        pytest.skip("needs Node.js to run the page's script")
    (_ident, body), = _ELEMENT.findall(page)
    page_parts = {"placeholders": _PLACEHOLDER.findall(page), "payloads": dict(_PAYLOAD.findall(page)),
                  "listed": body}
    script = (f"const page = {json.dumps(page_parts)};\n"
              "let parsed = 0;\n"
              "const document = {\n"
              "  querySelectorAll: (s) => s === '.js-lazy-plot' ? page.placeholders.map((id) => ({dataset: {payloadId: id}})) : [],\n"
              "  querySelector: (s) => s.startsWith('script.plot-settings') ? {textContent: page.listed} : null,\n"
              "  getElementById: () => null,\n"
              "};\n"
              "function getPayloadFromScript(id) { parsed += 1; return page.payloads[id] ? JSON.parse(page.payloads[id]) : null; }\n"
              "function runPlotlyControlAction() {}\n"
              f"{_PLOT_SETTINGS_JS}\n{_BEFORE}\n"
              "function read() { const kinds = __psKinds(); return {kinds: kinds, titles: __psTitleKinds(),\n"
              "  scopes: ['*'].concat(kinds).map((k) => __psCollectUnique(k))}; }\n"
              "const now = read();\n"
              "const parsedNow = parsed;\n"
              "__psFigureControls = __psFigureControlsBefore;\n"
              "const before = read();\n"
              "console.log(JSON.stringify({now: now, before: before, parsedNow: parsedNow, parsedBefore: parsed}));\n")
    done = subprocess.run([_NODE], input=script, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout)
    assert out["now"] == out["before"] and out["now"]["kinds"], "the panel lists what it listed"
    assert out["parsedNow"] == 0 and out["parsedBefore"] > 0, "now no payload is parsed"


def test_every_page_of_a_split_folder_holds_what_the_panel_lists(pages, tmp_path):
    """A split folder's pages (3.1f) each hold the page's element whole: the
    panel of each file reads the entries of its own placeholders."""
    from meg_qc.plotting.report_split import fill_folder
    page = pages["dataset QA"]
    (element,) = (m.group(0) for m in _ELEMENT.finditer(page))
    fill_folder(page, tmp_path)
    files = sorted(tmp_path.glob("*.html"))
    assert len(files) > 1
    listed = json.loads(_ELEMENT.search(element).group(2))
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert text.count(element) == 1, path.name
        assert all(pid in listed["of"] for pid in _PLACEHOLDER.findall(text) if pid in _expected(page)), path.name
    assert compare.panel_problem(compare.read_page(tmp_path), compare.payloads_as_drawn(compare.read_page(tmp_path))) == ""


def test_a_split_file_s_panel_lists_its_own_figures_as_before(pages, tmp_path):
    """In a file of a split folder the panel lists, as before 3.1h, the figures of that file only (the element
    holds the whole page's; it reads the entries of the file's placeholders)."""
    from meg_qc.plotting.report_split import fill_folder
    fill_folder(pages["dataset QA"], tmp_path)
    tab_files = [p for p in sorted(tmp_path.glob("*.html")) if p.name != "index.html"]
    assert tab_files
    for path in tab_files:
        _node_panel(path.read_text(encoding="utf-8"))


def test_compare_outputs_finds_a_page_whose_list_differs(pages, tmp_path):
    page = pages["dataset QC"]
    (_ident, body), = _ELEMENT.findall(page)
    listed = json.loads(body)
    listed["entries"][0]["kind"] = "Other kind"
    wrong = page.replace(body, json.dumps(listed, separators=(",", ":")))
    for name, text in (("a/r.html", page), ("b/r.html", page), ("c/r.html", wrong)):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert compare.compare_html(tmp_path / "a/r.html", tmp_path / "b/r.html", "r.html", compare.Tally())[0] == "equal"
    status, note = compare.compare_html(tmp_path / "a/r.html", tmp_path / "c/r.html", "r.html", compare.Tally())
    assert status == "diff" and "the Plot settings list differs" in note
