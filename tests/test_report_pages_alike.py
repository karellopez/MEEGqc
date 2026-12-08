"""What the report pages show the same way in every report (M3.1c items 9
and 10; 3.1a's defects b and c, found when the pages' copies became one):
sub-tab labels written as text, and a figure's control button without a
label named by its number; since M3.1d, the installed plotly's plotly.js in
every page (nothing loaded from the network) and one script putting a
figure's plot template back. Each page is built empty: its script is the
same whatever it shows. (The multi-dataset QC report's page is the old dataset
QC page.) The subject and the dataset reports of M3.3 (meg_qc.report.page) draw
their figures with their own script: they hold the same plotly.js, load nothing
from the network and are ASCII too."""
from __future__ import annotations

import json
import re
import shutil
import subprocess

import pandas as pd
import pytest

from meg_qc.plotting import meg_qc_dataset_qc_plots, meg_qc_multi_dataset_plots
from meg_qc.plotting.plotly_bundle import plotly_js_html
from meg_qc.plotting.report_page import PLOT_TEMPLATE_JS, ROW_LABELS_JS, subtabs_html


def _pages() -> dict:
    return {
        "multi-dataset QC": meg_qc_dataset_qc_plots._build_report_html("ds", pd.DataFrame(), [], "", {}, {},
                                                                       allowed_tabs=[]),
        "multi-dataset QA": meg_qc_multi_dataset_plots._build_multi_dataset_report_html([], []),
    }


def test_the_loading_screen_blurs_nothing_behind_it():
    """M3.1g item 1: the dataset-level pages' loading screen (fixed over the whole window, its spinner turning
    while the page's script draws the first figures) held ``backdrop-filter: blur(2px)``. A browser compositing in
    software blurs the whole window again for every frame of the spinner (85.5 ms a frame in headless Chrome,
    SwiftShader), and every WebGL call of a figure drawn meanwhile waits for those frames: MOUS's dataset QA page
    reached DOMContentLoaded at 52.6 s, its six first figures 7.7 to 8.1 s each; without the blur 5.6 s (the
    timings in the plan, PROGRESS 3.1g). No page's styles blur what is behind an element."""
    for name, page in _pages().items():
        styles = "".join(re.findall(r"<style>(.*?)</style>", page[:page.index("</head>")], flags=re.S))
        assert ".loading-overlay {" in styles, name
        assert "backdrop-filter" not in styles and "filter:" not in styles, name
        overlay = re.search(r"\.loading-overlay \{([^}]*)\}", styles).group(1)
        assert "position: fixed" in overlay and "background: rgba(" in overlay, name


def _render_external_controls(page: str) -> str:
    """The page's ``renderExternalControls``, its blank lines left out (the
    pages differ in them only)."""
    start = page.index("      function renderExternalControls(plotEl, controls, kind) {")
    body = page[start:page.index("\n      }\n", start) + len("\n      }\n")]
    return "\n".join(line for line in body.splitlines() if line.strip())


def test_an_unnamed_control_button_is_named_by_its_number_in_every_page():
    """Item 10: the subject page labeled a button without a label '' (an
    empty button) and read the active button as
    ``Number.isFinite(group && group.active)``; the dataset-level pages
    gave its number and ``Number.isFinite(Number(group.active))``. One
    function in every page now, the dataset-level pages' (since 3.2a the
    active button read through ``shownButton``: the button last run on the
    figure, else the payload's active one)."""
    functions = {name: _render_external_controls(page) for name, page in _pages().items()}
    for name, function in functions.items():
        assert "bEl.textContent = String((btn && btn.label) || String(idx + 1));" in function, name
        assert "const activeIdx = shownButton(plotEl, groups.indexOf(group), group);" in function
        assert "|| '');" not in function, name
    assert len(set(functions.values())) == 1, "one function in every page"


def test_sub_tab_labels_are_written_as_text_in_every_report():
    """Item 9: the dataset-level reports wrote a sub-tab's label as HTML (a
    label with ``<`` or ``&`` broke the page), the subject report escaped
    it; every report escapes it now, with the subject report's call."""
    group = subtabs_html("g", [("rest <1> & co", "<p>panel</p>"), ("b", "<p>other</p>")], level=2)
    assert re.findall(r"<button class='subtab-btn[^']*'[^>]*>(.*?)</button>", group) == ["rest &lt;1&gt; &amp; co",
                                                                                        "b"]
    assert "<p>panel</p>" in group  # the panel's HTML is the page's own
    # A dataset-level report's labels: the multi-dataset QC report's tabs by dataset.
    rows = []
    for dataset in ("ds <1> & co", "ds2"):
        for subject in ("sub-01", "sub-02"):
            rows.append({"subject": subject, "task": "rest", "GQI": 90.0, "modality": "eeg", "dataset": dataset,
                         **{f"{metric}_ts_{flag}_channels_eeg_percentage": 1.0 for metric in ("STD", "PTP")
                            for flag in ("noisy", "flat")}})
    df = meg_qc_dataset_qc_plots._prepare_table(pd.DataFrame(rows))
    section = meg_qc_dataset_qc_plots._build_summary_distributions_section_qc(df, view="eeg", view_label="EEG")
    labels = re.findall(r"<button class='subtab-btn[^']*' data-tab-group='qc-summary-dist-eeg'[^>]*>(.*?)</button>",
                        section)
    assert labels == ["Pooled sample", "Dataset means", "ds &lt;1&gt; &amp; co", "ds2"]


#: An element a page loads from where its attribute points (a link the reader
#: clicks, ``<a href=...>``, loads nothing).
_LOADS = re.compile(r"<(?:script|link|img|iframe|source|embed|video|audio|object)\b[^>]*?\b(?:src|href|data)\s*=\s*"
                    r"[\"']?\s*(?:https?:)?//", re.I)


def _subject_page(kind: str = "subject") -> str:
    """A subject report (M3.3) of one empty page, as its builder writes it; ``kind`` "dataset": a dataset
    report's (the same page model, 3.3c2)."""
    from meg_qc.report.page import Page, Report, Section, one_file
    report = Report(kind, f"{kind.title()} report", "sub-01 \u00b7 ds (MEG)")
    report.pages.append(Page("overview", "Overview", "Nothing \u00b5V \u221aHz.", [Section("S", "s", [])]))
    return one_file(report)


def test_every_page_holds_the_installed_plotly_js_and_loads_nothing_from_the_network():
    """M3.1d item 1: the dataset QA, QC and multi-dataset pages loaded
    plotly.js 2.35.2 from cdn.plot.ly (nothing drawn offline, and a
    plotly.js two major versions older than the one the installed plotly
    makes its figures for); every page now holds the installed plotly's, as
    the subject page did."""
    from plotly.offline import get_plotlyjs
    original = get_plotlyjs().replace("</", "<\\/")  # a closing tag would end the element
    bundle = plotly_js_html()
    assert bundle.isascii()
    # Each character beyond ASCII as JavaScript's \\u escapes of its UTF-16 code units, the rest as it is.
    expected = "".join(c if c.isascii() else "".join(
        "\\u%04x" % int.from_bytes(c.encode("utf-16-be")[k:k + 2], "big") for k in range(0, len(c.encode("utf-16-be")), 2))
        for c in original)
    assert bundle == f"<script>{expected}</script>"
    for name, page in {**_pages(), "subject": _subject_page(), "dataset": _subject_page("dataset")}.items():
        assert page.count(bundle) == 1, name
        rest = page.replace(bundle, "")
        assert not _LOADS.findall(rest), name
        assert not re.findall(r"@import|url\(\s*[\"']?\s*(?:https?:)?//", rest, re.I), name
        assert "cdn.plot.ly" not in rest, name


def test_the_bundle_s_characters_beyond_ascii_are_escaped_and_every_page_is_ascii(monkeypatch):
    """A character beyond ASCII in plotly.js (plotly.js 4.1.1 has 25, in its
    regular expressions) would make Python hold a whole page, hundreds of
    megabytes, at two or four bytes a character: written as JavaScript's
    \\u escapes of its UTF-16 code units (a pair beyond the BMP), every page
    is ASCII."""
    from meg_qc.plotting import plotly_bundle
    for name, page in {**_pages(), "subject": _subject_page(), "dataset": _subject_page("dataset")}.items():
        assert page.isascii(), name
    assert "sub-01 &#183; ds (MEG)" in _subject_page() and "&#181;V &#8730;Hz" in _subject_page()
    monkeypatch.setattr(plotly_bundle, "get_plotlyjs", lambda: "a=/[\u00b5\u6708\U0001f600]/;'</script>'")
    plotly_bundle.plotly_js_html.cache_clear()
    plotly_bundle._bundle.cache_clear()
    try:
        assert plotly_bundle.plotly_js_html() == "<script>a=/[\\u00b5\\u6708\\ud83d\\ude00]/;'<\\/script>'</script>"
    finally:
        plotly_bundle.plotly_js_html.cache_clear()
    plotly_bundle._bundle.cache_clear()


def test_every_page_puts_a_figure_s_template_back_before_drawing_it():
    """M3.1d item 3: one script, in every page, through which the page reads
    every payload."""
    for name, page in _pages().items():
        assert page.count(PLOT_TEMPLATE_JS) == 1, name
        assert page.count("JSON.parse(payloadEl.textContent)") == 1, name
        assert "const payload = withPlotTemplate(JSON.parse(payloadEl.textContent));" in page, name


_NODE = shutil.which("node")


@pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")
def test_the_page_script_puts_back_the_template_a_payload_names():
    """The script itself (run in Node with a page of two elements): a named
    template is put back, each figure gets its own copy, a figure with no
    template or with a template of its own is left as it is, and a name the
    page does not hold leaves the figure without a template."""
    elements = {"lazy-template-1": json.dumps({"layout": {"font": {"size": 17}}})}
    payloads = [{"figure": {"data": [], "layout": {"title": "a", "template": "lazy-template-1", "height": 3}}},
                {"figure": {"data": [], "layout": {"template": "lazy-template-1"}}},
                {"figure": {"data": [], "layout": {"template": {"layout": {"font": {"size": 9}}}}}},
                {"figure": {"data": [], "layout": {}}},
                {"figure": {"data": []}},
                {"figure": {"data": [], "layout": {"template": "lazy-template-9"}}},
                None]
    script = (f"const texts = {json.dumps(elements)};\n"
              "const elements = Object.fromEntries(Object.entries(texts).map(([k, v]) => [k, {textContent: v}]));\n"
              "const document = {getElementById: (id) => elements[id] || null};\n"
              f"{ROW_LABELS_JS}\n{PLOT_TEMPLATE_JS}\n"
              f"const out = {json.dumps(payloads)}.map(withPlotTemplate);\n"
              "out.push(out[0].figure.layout.template !== out[1].figure.layout.template);\n"
              "out.push(Object.keys(out[0].figure.layout));\n"
              "console.log(JSON.stringify(out));\n")
    done = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout)
    assert out[0]["figure"]["layout"] == {"title": "a", "template": {"layout": {"font": {"size": 17}}}, "height": 3}
    assert out[1]["figure"]["layout"]["template"] == {"layout": {"font": {"size": 17}}}
    assert out[2:5] == payloads[2:5]
    assert out[5] == {"figure": {"data": [], "layout": {}}}
    assert out[6] is None
    assert out[7] is True  # each figure its own template object
    assert out[8] == ["title", "template", "height"]  # in the place it was named
