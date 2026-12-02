"""M3.2a: the "How to read this" line under a figure (``meg_qc.plotting.figure_help``).

One function writes it (:func:`figure_help.help_html`), for every level's
figure block: a native ``<details>`` with its ``<summary>``, collapsed. A page
holds each explanation its figures use once, in a JSON element, and its script
puts the four parts into each line as text (a heading and a paragraph each).
Checked: the element and its texts (escaped for the page, read back as text),
the same element at the three levels, a page without explanations as it was,
the page's script filling every line in Node (with a stand-in for the DOM),
and the files of a split report each holding what their lines need.
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import plotly.graph_objects as go
import pytest

from meg_qc.calculation.objects import QC_derivative
from meg_qc.plotting import explanations, figure_help
from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import meg_qc_dataset_plots as dsp
from meg_qc.plotting import meg_qc_dataset_qc_plots as qcp
from meg_qc.plotting import meg_qc_plots as plots
from meg_qc.plotting import report_split
from meg_qc.plotting.explanations import PARTS, Explanation
from meg_qc.plotting.report_options import ReportOptions

REPO = Path(__file__).resolve().parents[1]
_NODE = shutil.which("node")
_HELP = re.compile(r"<details class='figure-help' data-explanation='([^']+)'><summary>How to read this</summary>"
                   r"</details>")
_ELEMENT = re.compile(r"<script id='([^']+)' class='figure-help-texts' type='application/json'>(.*?)</script>", re.S)


def _fig(title: str = "t") -> go.Figure:
    fig = go.Figure(go.Scatter(x=[0, 1, 2], y=[1, 3, 2]))
    fig.update_layout(title=title)
    return fig


@pytest.fixture
def tricky(monkeypatch):
    """An explanation whose texts hold what HTML would read as markup."""
    e = Explanation("tricky", ("subject",), "Shows </script><b>bold</b> & 1 < 2.", "Read 'it' \"so\".",
                    "A <problem>.", "[STD] std_lvl changes it.", ("meg_qc.plotting.figure_help.help_html",))
    monkeypatch.setitem(explanations.EXPLANATIONS, "tricky", e)
    return e


def test_a_figure_without_an_explanation_gets_nothing():
    figure_help.start()
    assert figure_help.help_html(None) == "" and figure_help.help_html("") == ""
    assert figure_help.used() == [] and figure_help.element_html("p") == ""
    assert figure_help.page_css() == "" and figure_help.page_js() == ""


def test_the_line_is_a_collapsed_native_details_with_its_summary():
    figure_help.start()
    line = figure_help.help_html("std_topomap_3d")
    assert line == ("<details class='figure-help' data-explanation='std_topomap_3d'>"
                    "<summary>How to read this</summary></details>")
    assert " open" not in line, "collapsed until the reader opens it"
    assert figure_help.used() == ["std_topomap_3d"]


def test_an_id_the_module_does_not_hold_is_refused():
    with pytest.raises(KeyError):
        figure_help.help_html("no_such_figure")


def test_the_page_holds_each_explanation_once_with_its_four_parts_in_order():
    figure_help.start()
    for ident in ("psd_spectra", "std_topomap_3d", "psd_spectra"):
        figure_help.help_html(ident)
    (prefix, body), = _ELEMENT.findall(figure_help.element_html("lazy"))
    assert prefix == "lazy-figure-help"
    texts = json.loads(body)
    assert list(texts) == ["psd_spectra", "std_topomap_3d"]
    for ident, parts in texts.items():
        e = explanations.explanation(ident)
        assert parts == [[heading, getattr(e, field)] for field, heading in PARTS]
    assert [heading for heading, _ in texts["psd_spectra"]] == [
        "What it shows", "How to read it", "What a problem looks like", "Settings that change it"]
    assert figure_help.page_css() == "\n" + figure_help.FIGURE_HELP_CSS
    assert figure_help.page_js() == figure_help.FIGURE_HELP_JS


def test_the_texts_are_escaped_for_the_page_and_read_back_as_they_are(tricky):
    figure_help.start()
    figure_help.help_html("tricky")
    element = figure_help.element_html("x")
    assert element.count("</script>") == 1, "a text never closes the element"
    (_prefix, body), = _ELEMENT.findall(element)
    parts = json.loads(body)["tricky"]
    assert [text for _heading, text in parts] == [tricky.shows, tricky.read, tricky.problem, tricky.settings]
    assert "innerHTML" not in figure_help.FIGURE_HELP_JS and "textContent = text" in figure_help.FIGURE_HELP_JS


def test_the_same_line_at_the_three_levels():
    """The subject report's figure block, the dataset QA one (shared by the
    multi-dataset QA report) and the dataset QC one (shared by the
    multi-dataset QC report) give a figure the same line, under it."""
    lf.start_page()
    expected = figure_help.help_html("std_topomap_3d")
    subject = plots._plot_block_from_derivative(
        QC_derivative(_fig(), "n", "plotly", explanation="std_topomap_3d"), display_title="t")
    dataset = dsp._figure_block(_fig(), "Read it so.", explanation="std_topomap_3d")
    switched = dsp._figure_block(_fig(), "Read it so.", normalized_variant=True, explanation="std_topomap_3d")
    quality = qcp._figure_block(_fig(), "Read it so.", explanation="std_topomap_3d")
    for block in (subject, dataset, switched, quality):
        assert block.count(expected) == 1
        assert block.index("class='plot-controls'></div></div>") < block.index(expected), "under the figure"
    assert dataset.index(expected) < dataset.index("How to interpret")
    assert switched.index("-norm' class='fig-view'>") < switched.index(expected) < switched.index("How to interpret")


def test_a_figure_block_without_an_explanation_is_as_it_was():
    """The dataset-level blocks go through the help function and write
    nothing more without an explanation: the block given one differs from
    the block without by its line alone, and a page without one holds no
    element (so the page is byte for byte the one before; the golden checker
    proves it on every page)."""
    for build in (lambda **kw: dsp._figure_block(_fig(), "Read it so.", **kw),
                  lambda **kw: dsp._figure_block(_fig(), "Read it so.", normalized_variant=True, **kw),
                  lambda **kw: qcp._figure_block(_fig(), "Read it so.", **kw)):
        lf.start_page()
        without = build()
        assert figure_help.used() == [] and "figure-help" not in without + lf.payload_script_tags_html()
        lf.start_page()
        with_line = build(explanation="psd_spectra")
        assert with_line.replace(figure_help.help_html("psd_spectra"), "", 1) == without
    lf.start_page()
    assert dsp._figure_block(None, "Read it so.", explanation="psd_spectra").count("figure-help") == 0, \
        "no line where there is no figure"


def test_every_page_builder_puts_the_style_and_the_script_with_its_help_lines():
    for module in (plots, dsp, qcp, importlib.import_module("meg_qc.plotting.meg_qc_multi_dataset_plots")):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "help_css, help_js = figure_help.page_css(), figure_help.page_js()" in source, module.__name__
        assert "{help_js}" in source and "help_css" in source.split("help_css, help_js", 1)[1], module.__name__


def _subject_page(options: ReportOptions = ReportOptions()) -> str:
    def figure(title, ident):
        return QC_derivative(content=_fig(title), name=title, content_type="plotly", explanation=ident)
    entries = {"STDs": [{"run_label": "rest", "derivatives": [figure("STD 3D", "std_topomap_3d"),
                                                              figure("STD map", "std_channel_epoch_map")],
                         "metric_note": "", "sources": []}],
               "PSDs": [{"run_label": "rest", "derivatives": [figure("PSD", "psd_spectra"),
                                                              figure("STD again", "std_topomap_3d")],
                         "metric_note": "", "sources": []}]}
    return plots._build_subject_report_html(subject="01", dataset_name="ds", metrics_payload=entries,
                                            overview_payload=[], summary_payload=[], report_options=options)


def test_a_subject_page_has_the_style_the_element_and_the_script_once():
    page = _subject_page()
    assert _HELP.findall(page) == ["std_topomap_3d", "std_channel_epoch_map", "psd_spectra", "std_topomap_3d"]
    (_prefix, body), = _ELEMENT.findall(page)
    assert list(json.loads(body)) == ["std_topomap_3d", "std_channel_epoch_map", "psd_spectra"]
    assert page.count(figure_help.FIGURE_HELP_CSS) == 1 and page.count(figure_help.FIGURE_HELP_JS) == 1
    style = page[page.index("<style>"):page.index("</style>")]
    assert figure_help.FIGURE_HELP_CSS in style
    assert page.index(figure_help.FIGURE_HELP_JS) > page.index("<script>\n    (function() {")


def test_every_file_of_a_split_report_holds_what_its_lines_need(tmp_path):
    page = _subject_page(ReportOptions(split_output=True))
    folder = tmp_path / "split"
    folder.mkdir()
    report_split.fill_folder(page, folder)
    files = sorted(folder.glob("*.html"))
    assert [p.name for p in files] == ["01-std.html", "02-psd.html", "03-qc-summary.html", "index.html"]
    (page_id, page_body), = _ELEMENT.findall(page)
    page_texts = json.loads(page_body)
    seen = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        used = _HELP.findall(text)
        seen += used
        if not used:
            assert not _ELEMENT.findall(text), path.name
            continue
        (element_id, body), = _ELEMENT.findall(text)
        # Only the explanations of this file's lines, each once, in the page's order and as the page has them.
        assert element_id == page_id and list(json.loads(body)) == [i for i in page_texts if i in used], path.name
        assert all(json.loads(body)[i] == page_texts[i] for i in used), path.name
        assert figure_help.FIGURE_HELP_CSS in text and figure_help.FIGURE_HELP_JS in text, path.name
    assert sorted(seen) == sorted(_HELP.findall(page))


def test_the_element_for_some_lines_is_the_one_the_page_would_write_for_them(tricky):
    figure_help.start()
    lines = "".join(figure_help.help_html(i) for i in ("std_topomap_3d", "tricky", "psd_spectra"))
    part = "<p>before</p>" + figure_help.element_html("lazy") + "<p>after</p>"
    assert figure_help.lines_in(lines, 0, len(lines)) == ["std_topomap_3d", "tricky", "psd_spectra"]
    assert figure_help.element_for(part, figure_help.used()) == part
    figure_help.start()
    figure_help.help_html("tricky")
    figure_help.help_html("psd_spectra")
    assert figure_help.element_for(part, ["psd_spectra", "tricky"]) == ("<p>before</p>" + figure_help.element_html("lazy")
                                                                       + "<p>after</p>")
    assert figure_help.element_for(part, []) == "<p>before</p><p>after</p>"
    assert figure_help.element_for("<p>no element</p>", ["tricky"]) == "<p>no element</p>"


#: A stand-in for the DOM the page's script fills: the details elements of
#: the page, the element of texts, and createElement / appendChild /
#: textContent / querySelector as the browser has them.
_DOM = """
class Node {
  constructor(tag) { this.tagName = tag.toUpperCase(); this.children = []; this.dataset = {}; this.textContent = ''; }
  appendChild(child) { this.children.push(child); return child; }
  querySelector(selector) { return this.children.find((c) => c.tagName === selector.toUpperCase()) || null; }
}
const details = HELP_IDS.map((id) => { const d = new Node('details'); d.dataset.explanation = id;
                                       d.appendChild(new Node('summary')); return d; });
const listed = new Node('script'); listed.textContent = ELEMENT_TEXT;
const document = {
  querySelector: (selector) => (selector.includes('figure-help-texts') ? listed : null),
  querySelectorAll: () => details,
  createElement: (tag) => new Node(tag),
};
"""


@pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")
def test_the_page_s_script_fills_every_line_with_its_four_parts_as_text(tricky):
    figure_help.start()
    ids = ["std_topomap_3d", "tricky", "std_topomap_3d"]
    for ident in ids:
        figure_help.help_html(ident)
    (_prefix, body), = _ELEMENT.findall(figure_help.element_html("p"))
    script = (_DOM.replace("HELP_IDS", json.dumps(ids)).replace("ELEMENT_TEXT", json.dumps(body))
              + figure_help.FIGURE_HELP_JS + figure_help.FIGURE_HELP_JS  # a second run adds nothing
              + "\nconsole.log(JSON.stringify(details.map((d) => d.children.map((c) => [c.tagName, c.textContent]))));")
    done = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    filled = json.loads(done.stdout)
    for ident, children in zip(ids, filled):
        e = explanations.explanation(ident)
        assert children[0] == ["SUMMARY", ""]
        expected = [x for field, heading in PARTS for x in (["H5", heading], ["P", getattr(e, field)])]
        assert children[1:] == expected, ident
    assert filled[1][2] == ["P", tricky.shows], "the text as it is, markup and all"


def test_the_style_follows_the_page_and_shows_the_headings():
    css = figure_help.FIGURE_HELP_CSS
    assert "details.figure-help" in css and "summary" in css and "h5" in css
    assert "font-family" not in css and "color: inherit" in css, "the page's own fonts and colors"
