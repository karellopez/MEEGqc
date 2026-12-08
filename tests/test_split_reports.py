"""M3.1f: a report written as a folder of pages, one per top tab (the report
option ``split_output``; meg_qc.plotting.report_split, meg_qc.outputs.split_reports):
nothing lost, links between the files, plotly.js once, both forms replacing
each other as a report replaces an earlier report, one rule for an explicit
report path, found by the outputs package, converted by
``meegqc-convert-layout``, and compared by scripts/compare_outputs.py. The
multi-dataset reports are cut by meg_qc.plotting.report_split; the subject and
the dataset reports (M3.3) write their pages themselves
(tests/test_subject_report.py, tests/test_dataset_report.py), and their folders
are found, replaced and compared by the same rules here."""
from __future__ import annotations

import html
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

from meg_qc.outputs import split_reports as S
from meg_qc.outputs.formats import single_form
from meg_qc.outputs.formats import SPLIT_KINDS
from meg_qc.plotting import meg_qc_dataset_qc_plots as qcp
from meg_qc.plotting import meg_qc_multi_dataset_plots as multi
from meg_qc.plotting import report_split
from meg_qc.plotting.plotly_bundle import plotly_js_file, plotly_js_html
from meg_qc.plotting.report_options import ReportOptions

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


compare = _load("compare_outputs_for_split", REPO / "scripts" / "compare_outputs.py")
reports = _load("dataset_reports_for_split", REPO / "tests" / "test_dataset_reports_outputs.py")
trees = _load("convert_trees_for_split", REPO / "tests" / "fixtures" / "convert_trees.py")
subject_analysis = _load("subject_analysis_for_split", REPO / "tests" / "fixtures" / "subject_analysis.py")
SPLIT = ReportOptions(split_output=True)
_PAYLOAD = re.compile(r"<script id='([^']+)' type='application/json'>")
_TEMPLATE = re.compile(r"<script id='([^']+)' class='plot-template' type='application/json'>")
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
_SAID = "<p><strong>Report options:</strong> --split-output</p>"


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    """One page of each report kind report_split cuts, built from synthetic outputs as a run builds it."""
    root = tmp_path_factory.mktemp("pages")
    first = reports._calculated_dataset(root / "ds1", 0)
    second = reports._calculated_dataset(root / "ds2", 7)
    both = root / "both.html"
    made = {"multi-dataset QC": qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)],
                                                                       output_html=str(both)),
            "multi-dataset QC of one modality": both.with_name("both_meg.html"),
            "multi-dataset QA": multi.make_multi_dataset_plots_meg_qc([str(first), str(second)])["meg_report"]}
    return {name: page if isinstance(page, str) else Path(page).read_text(encoding="utf-8")
            for name, page in made.items()}


def _split(page: str, folder: Path) -> Path:
    folder.mkdir(parents=True)
    report_split.fill_folder(page, folder)
    return folder


def _tabs(page: str):
    row = page.index('<div class="tab-row">')
    return [(m.group(2), m.group(3)) for m in re.finditer(
        r"<button class='tab-btn( active)?' data-target='([^']+)'>(.*?)</button>", page[row:page.index("</div>", row)])]


def _uses(text: str):
    return re.findall(r"data-payload-id='([^']+)'", text)


@pytest.mark.parametrize("kind", ["multi-dataset QC", "multi-dataset QC of one modality", "multi-dataset QA"])
def test_a_split_report_is_its_page_cut_into_one_file_per_tab(pages, tmp_path, kind):
    page = pages[kind]
    folder = _split(page, tmp_path / "report")
    tabs = _tabs(page)
    assert tabs[-1][1] == "Settings" and len(tabs) >= 2
    others = [(target, label) for target, label in tabs[1:-1]]
    names = [f"{n:02d}-{report_split.slug(label)}.html" for n, (_t, label) in enumerate(others, start=1)]
    plotly_name, bundle = plotly_js_file()
    assert sorted(os.listdir(folder)) == sorted(["index.html", plotly_name, *names])
    # plotly.js once, the bytes the page holds in its script element.
    assert (folder / plotly_name).read_text(encoding="utf-8") == bundle
    assert plotly_js_html() == f"<script>{bundle}</script>" and plotly_js_html() in page
    every_payload = _PAYLOAD.findall(page)
    seen = []
    for name in ["index.html", *names]:
        text = (folder / name).read_text(encoding="utf-8")
        assert text.isascii() and plotly_js_html() not in text
        assert text.count(f'<script src="{plotly_name}"></script>') == 1
        # Every link is to a file of the folder, by its name alone.
        for link in re.findall(r"(?:href|src)=['\"]([^'\"]+)['\"]", text):
            assert link in os.listdir(folder), link
        held = [target for target, _label in _tabs(text)]
        want = [tabs[0][0], tabs[-1][0]] if name == "index.html" else [others[names.index(name)][0]]
        assert held == want, name
        open_now = re.search(r"<button class='tab-btn active' data-target='([^']+)'>", text).group(1)
        assert open_now == want[0] and text.count("class='tab-content active'") == 1
        # Each tab's panel is the page's (the open one's tag aside), and its figures' payloads are here.
        panels = compare._panels(text)
        assert set(panels) == set(want)
        for target in want:
            assert panels[target] == compare._panels(page)[target]
        payloads = _PAYLOAD.findall(text)
        assert payloads == [p for p in every_payload if p in {u for t in want for u in _uses(panels[t])}]
        assert _TEMPLATE.findall(text) == [t for t in _TEMPLATE.findall(page)
                                           if any(f'"{t}"' in text[text.index(f"<script id='{p}'"):]
                                                  for p in payloads)]
        assert text.count(_SAID) == 0  # fill_folder writes the page it is given (here built without the option)
        seen += payloads
    assert sorted(seen) == sorted(every_payload), "every figure in one file"
    index = (folder / "index.html").read_text(encoding="utf-8")
    for name, (_target, label) in zip(names, others):
        size = report_split._size(os.path.getsize(folder / name))
        assert f"<li><a href='{name}'>{label}</a> ({size})</li>" in index
    for k, name in enumerate(names):
        text = (folder / name).read_text(encoding="utf-8")
        assert "<a href='index.html'>Index" in text
        assert ("Previous: " in text) == (k > 0) and (k == 0 or f"Previous: <a href='{names[k - 1]}'>" in text)
        last = k + 1 == len(names)
        assert ("Next: " in text) != last and (last or f"Next: <a href='{names[k + 1]}'>" in text)
    # Lossless: the folder read back is the page, byte for byte (plotly.js put back in its element).
    rebuilt = compare.split_page(folder).replace(f'<script src="{plotly_name}"></script>', plotly_js_html())
    assert rebuilt == page


def test_a_tab_another_file_holds_is_a_link_styled_as_the_page_styles_its_tabs(pages, tmp_path):
    for kind, page in pages.items():
        folder = _split(page, tmp_path / report_split.slug(kind))
        text = (folder / "index.html").read_text(encoding="utf-8")
        head = text[:text.index("</head>")]
        own = re.search(r"\n *\.tab-btn \{([^}]*)\}", page[:page.index("</head>")]).group(1)
        assert f"a.tab-link {{{own}}}" in head, kind
        assert "a.tab-link { display: inline-block; text-decoration: none; }" in head


def test_the_links_to_the_other_pages_are_in_the_page_s_own_colors(pages, tmp_path):
    """M3.1g item 2: the index's list of the pages and a tab page's Index, Previous and Next were the browser's
    default blue, underlined; they take the page's own colors (its open tab's, in its tab buttons' weight; on
    hover its tab buttons' text color), in the folder's own style element, in every file of every kind."""
    for kind, page in pages.items():
        own_head = page[:page.index("</head>")]
        color = re.search(r"\n *\.tab-btn \{[^}]*?(?<![-\w])color: *([^;]+);", own_head).group(1)
        weight = re.search(r"\n *\.tab-btn \{[^}]*?font-weight: *([^;]+);", own_head).group(1)
        accent = re.search(r"\n *\.tab-btn\.active \{[^}]*?background: *([^;]+);", own_head).group(1)
        folder = _split(page, tmp_path / ("nav-" + report_split.slug(kind)))
        files = sorted(folder.glob("*.html"))
        assert len(files) > 1, kind
        for path in files:
            text = path.read_text(encoding="utf-8")
            head = text[:text.index("</head>")]
            assert (f".split-nav a {{ color: {accent}; font-weight: {weight}; text-decoration: none; }}"
                    in head), (kind, path.name)
            assert f".split-nav a:hover {{ color: {color}; text-decoration: underline; }}" in head, (kind, path.name)
            assert head.count("<style>") == own_head.count("<style>") + 1, "the folder's own style element"
            assert "class='split-nav'" in text


def _first_tab_and_settings(page: str) -> str:
    """``page`` without the tabs between its first and its Settings (their buttons and panels)."""
    tabs = _tabs(page)
    panels = compare._panels(page)
    for target, label in tabs[1:-1]:
        page = page.replace(f"<button class='tab-btn' data-target='{target}'>{label}</button>", "")
        page = page.replace(panels[target], "", 1)
    return page


def test_a_page_with_only_its_first_tab_and_settings_is_one_index(pages, tmp_path):
    page = _first_tab_and_settings(pages["multi-dataset QA"])
    assert len(_tabs(page)) == 2
    folder = _split(page, tmp_path / "r")
    assert sorted(os.listdir(folder)) == sorted(["index.html", plotly_js_file()[0]])
    assert "it has no tab beyond those below" in (folder / "index.html").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Writing either form
# --------------------------------------------------------------------------- #
def test_each_form_replaces_the_other_an_earlier_run_left_at_its_name(pages, tmp_path):
    page = pages["multi-dataset QA"]
    path = tmp_path / "reports" / "desc-datasetQaReport_meg.html"
    assert report_split.write_report(page, path, False) == path and path.read_text(encoding="utf-8") == page
    index = report_split.write_report(page, path, True)
    folder = tmp_path / "reports" / "desc-datasetQaReport_meg"
    assert index == folder / "index.html" and not path.exists() and S.is_split_folder(folder)
    # Again split: the earlier folder replaced, nothing left aside.
    first = sorted(folder.glob("01-*.html"))[0]
    first.write_text("an earlier run's page")
    report_split.write_report(page, path, True)
    assert "an earlier run" not in first.read_text(encoding="utf-8")
    assert sorted(p.name for p in folder.parent.iterdir()) == [folder.name]
    # A single file again: the folder goes.
    assert report_split.write_report(page, path, False) == path and not folder.exists()
    # Written through the analysis's writer too (outputs.write), as the reports in their folder are.
    report_split.write_report(page, path, True)
    written = report_split.write_report(page, path, False, lambda text: (path.write_text(text) and path))
    assert written == path and not folder.exists()


def test_the_subject_report_s_folder_replaces_its_file_and_its_file_the_folder(tmp_path):
    """--split-output reaches the subject report's writer (meg_qc.report.build): the folder named like its file,
    found by the outputs package as the report, and a run without the option writes the file and removes the
    folder, as a report replaces an earlier report of its name."""
    from meg_qc.outputs import analysis_for, path_for, scan
    from meg_qc.report.build import subject_reports

    analysis = subject_analysis.analysis(tmp_path / "ds", gqi_attempts=1)
    analysis = analysis_for(str(tmp_path / "ds"))
    subject_reports("01", analysis, "ds", SPLIT, ["meg"])
    path = path_for(analysis, "subject_report", subject="01", modality="meg")
    folder = S.folder_of(path)
    assert not path.exists() and S.is_split_folder(folder)
    (found,) = [f for f in scan(analysis).found if f.kind == "subject_report"]
    assert S.is_split(found) and Path(found.path) == folder / "index.html"
    subject_reports("01", analysis, "ds", ReportOptions(), ["meg"])
    assert path.is_file() and not folder.exists()


def test_a_folder_of_the_user_s_is_never_removed_or_written_into(pages, tmp_path):
    page = pages["multi-dataset QA"]
    path = tmp_path / "results.html"
    mine = tmp_path / "results"
    mine.mkdir()
    (mine / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError, match="is not a split report's folder"):
        report_split.write_report(page, path, True)
    report_split.write_report(page, path, False)
    assert (mine / "notes.txt").read_text() == "mine" and sorted(os.listdir(mine)) == ["notes.txt"]
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")], "no temporary folder left"


def test_a_failed_split_leaves_no_folder_and_the_earlier_report_as_it_was(pages, tmp_path, monkeypatch):
    page = pages["multi-dataset QA"]
    path = tmp_path / "r.html"
    report_split.write_report(page, path, False)
    monkeypatch.setattr(report_split, "_write_file", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        report_split.write_report(page, path, True)
    assert path.read_text(encoding="utf-8") == page and sorted(p.name for p in tmp_path.iterdir()) == ["r.html"]


@pytest.mark.parametrize("given", ["file", "folder"])
def test_one_rule_for_an_explicit_report_path_in_both_forms(tmp_path, given):
    """Item 8: an explicit path (--output_report, the GUI's report path) puts
    every dataset-level report by the dataset report's rule: beside a file
    path as <name>_<mod>.html (and the multi-dataset QC report's page of both
    modalities at the path itself), into a folder under its usual name; split,
    the folder named like that file."""
    from meg_qc.report.dataset_build import make_dataset_reports
    first = reports._calculated_dataset(tmp_path / "ds1", 0)
    second = reports._calculated_dataset(tmp_path / "ds2", 7)
    out = tmp_path / "out"
    for options in (ReportOptions(), SPLIT):
        tag = "split" if options.split_output else "single"
        where = (out / tag / "ds.html", out / tag / "mqa.html", out / tag / "mqc.html")
        if given == "folder":
            where = tuple(out / tag / name for name in ("ds", "mqa", "mqc"))
        made = {"dataset": make_dataset_reports(str(first), output_report_path=str(where[0]),
                                                report_options=options)["meg"],
                "mqa": multi.make_multi_dataset_plots_meg_qc([str(first), str(second)],
                                                             output_report_path=str(where[1]),
                                                             report_options=options)["meg_report"],
                "mqc": qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)], output_html=str(where[2]),
                                                              report_options=options)}
        for (name, path), at in zip(made.items(), where):
            if given == "file":
                single = at.with_name(f"{at.stem}_meg.html")
                expected = S.folder_of(single) / "index.html" if options.split_output else single
                if name == "mqc":  # the page of both modalities, at the path itself
                    expected = S.folder_of(at) / "index.html" if options.split_output else at
                    assert (S.folder_of(single) / "index.html" if options.split_output else single).is_file()
            else:
                found = sorted(p for p in at.iterdir())
                assert len(found) == 1, found
                expected = found[0] / "index.html" if options.split_output else found[0]
                assert S.is_split_folder(found[0]) == options.split_output
            assert Path(path) == expected and expected.is_file(), (name, path)
    assert not [p for p in out.rglob("*") if p.is_dir() and p.name in ("meg", "eeg")], "no modality folder"


def test_the_help_of_the_explicit_report_path_says_the_rule(monkeypatch, capsys):
    import meg_qc.test as cli
    monkeypatch.setattr(sys, "argv", ["run-meegqc-plotting", "--help"])
    with pytest.raises(SystemExit):
        cli.get_plots()
    text = " ".join(capsys.readouterr().out.split())
    for words in ("One rule for every report", "report_meg.html and report_eeg.html",
                  "the dataset report (--qa-dataset or --qc-dataset, one dataset)",
                  "With --split-output each report is the folder named like its file (report_meg/)"):
        assert words in text, words


# --------------------------------------------------------------------------- #
# The outputs package: found, kept out of BIDS, converted
# --------------------------------------------------------------------------- #
def _split_in_place(report: Path, tabs: int = 2) -> Path:
    """A report file of a fixture made into a split report's folder: its
    page as the index, ``tabs`` other pages and plotly.js."""
    folder = S.folder_of(report)
    folder.mkdir()
    shutil.move(report, folder / "index.html")
    for k in range(1, tabs + 1):
        (folder / f"{k:02d}-tab-{k}.html").write_text(f"<html>tab {k}</html>", encoding="utf-8")
    (folder / "plotly-4.1.1.min.js").write_text("/* plotly */", encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("built")
    return {layout: trees.analysis(trees.dataset(root / layout), layout).root for layout in ("meegqc", "bids")}


def _copy_of(built, layout: str, tmp_path: Path) -> Path:
    ds = tmp_path / layout / "ds"
    shutil.copytree(built[layout].parent.parent, ds)
    return ds / "derivatives" / "MEEGqc"


@pytest.mark.parametrize("layout", ["meegqc", "bids"])
def test_a_split_report_is_found_as_its_report_in_either_layout(built, tmp_path, layout):
    from meg_qc.outputs import Analysis, detect, scan
    root = _copy_of(built, layout, tmp_path)
    analysis = Analysis(root=root, source=root, dataset=root.parent.parent, layout=layout)
    before = {f.kind: f for f in scan(analysis).found if f.kind in SPLIT_KINDS}
    assert {"subject_report", "dataset_qa_report"} <= set(before)
    layouts = detect(root.parent.parent)
    assert {name for name, _variant in layouts} == {layout}
    for found in before.values():
        _split_in_place(Path(found.path))
    after = scan(analysis)
    split = {f.kind: f for f in after.found if f.kind in SPLIT_KINDS}
    assert set(split) == set(before) and not after.duplicates
    for kind, found in split.items():
        assert S.is_split(found) and found.path == S.folder_of(before[kind].path) / "index.html"
        assert found.relpath == before[kind].relpath[:-len(".html")] + "/index.html"
        assert (found.recording, found.params, found.layout) == (before[kind].recording, before[kind].params, layout)
    assert detect(root.parent.parent) == layouts, "one layout still, in its form"


def test_only_today_s_report_names_are_read_as_split():
    from meg_qc.outputs import layout_meegqc
    assert layout_meegqc.match("reports/sub-01/meg/sub-01_desc-subjectQaReport_meg/index.html").kind == "subject_report"
    assert layout_meegqc.match("reports/meg/sub-01/sub-01_desc-subjectQaReport_meg/index.html") is None, "1.2.0's"
    assert layout_meegqc.match("reports/sub-01/meg/sub-01_desc-MetricLog_meg/index.html") is None, "not a report"
    assert layout_meegqc.match("reports/QA_group_report_ds/index.html") is None, "0.7.0's"
    assert single_form("reports/x/index.html") == "reports/x.html" and single_form("index.html") == "index.html"


def test_the_bids_layout_keeps_split_reports_out_of_the_derivative_dataset():
    """The MEEGqc folder's .bidsignore lists reports/ whole, so a split
    report's folder (anywhere below it) is ignored by a BIDS validator; the
    derivative dataset (calculation/) holds no report."""
    from meg_qc.outputs import dataset_files, layout_bids
    lines = dataset_files.bidsignore_lines("bids", "holder_bidsignore")
    assert "reports/" in lines
    for kind in SPLIT_KINDS:
        rel = layout_bids.relpath(kind, None, {"subject": "01", "modality": "meg", "attempt": "1", "stamp": "x"})
        assert rel.startswith("reports/") and not rel.startswith("calculation/")


@pytest.mark.parametrize("source, target", [("meegqc", "bids"), ("bids", "meegqc")])
def test_a_conversion_converts_a_split_report_where_its_settings_row_is(built, tmp_path, source, target):
    """Its index gets the settings row saying the target layout (a block at a
    time), its other pages and plotly.js are copied with it, and the check
    finds the converted folder equal."""
    from meg_qc.outputs import Analysis, convert, scan
    from meg_qc.outputs import report_row as R
    root = _copy_of(built, source, tmp_path)
    analysis = Analysis(root=root, source=root, dataset=root.parent.parent, layout=source)
    found = next(f for f in scan(analysis).found if f.kind == "subject_report")
    folder = _split_in_place(Path(found.path))
    page = (folder / "index.html").read_bytes()
    assert R.SETTINGS_ROW.format(key="output_format", value=source).encode() in page
    plan = convert.plan(root, target)
    kept = [(rel, why) for part in plan.parts for rel, _s, _t, why in part.kept]
    assert sorted(rel for rel, why in kept if why == "a page of a split report, or its plotly.js") == sorted(
        f"{Path(found.relpath).parent.as_posix()}/{folder.name}/{n}" for n in
        ("01-tab-1.html", "02-tab-2.html", "plotly-4.1.1.min.js"))
    done = convert.convert(root, target, say=lambda _line: None)
    assert done.status == 0 and done.problems == []
    copy = root.parent / f"MEEGqc-{target}" / Path(found.relpath).parent / folder.name
    assert (copy / "index.html").read_bytes() == _report_bytes(page, target)
    for name in ("01-tab-1.html", "02-tab-2.html", "plotly-4.1.1.min.js"):
        assert (copy / name).read_bytes() == (folder / name).read_bytes()
    assert not (copy.parent / f"{folder.name}.html").exists()


def _row(layout: str) -> bytes:
    from meg_qc.outputs import report_row as R
    return R.SETTINGS_ROW.format(key="output_format", value=layout).encode("ascii")


def _report_bytes(data: bytes, layout: str) -> bytes:
    """A page's bytes with the settings row of the other layout changed, by
    ``bytes.replace`` on the whole page."""
    return data.replace(_row("bids" if layout == "meegqc" else "meegqc"), _row(layout))


@pytest.mark.parametrize("block", [1, 7, 52, 53, 54, 1 << 20])
def test_a_converted_report_is_written_a_block_at_a_time_with_the_bytes_of_a_whole_change(tmp_path, monkeypatch,
                                                                                         block):
    """Item 10: the converted report written from blocks is the bytes a
    change of the whole page gives, wherever the settings row falls against
    the blocks."""
    from meg_qc.outputs import convert
    from meg_qc.outputs import report_row as R
    row = _row("meegqc")
    monkeypatch.setattr(R, "BLOCK_BYTES", block)
    monkeypatch.setattr(convert, "converted_blocks", lambda path, layout: R.converted_blocks(path, layout, block))
    for k, page in enumerate([b"", row, b"x" * 51 + row + b"y" + row, ("é" * 30).encode() + row * 3, b"<p>" * 100]):
        source = tmp_path / f"a{k}.html"
        source.write_bytes(page)
        target = tmp_path / "out" / f"b{k}.html"
        assert convert._write_converted_report(source, target, "bids") == target
        assert target.read_bytes() == _report_bytes(page, "bids"), (k, block)
    assert not [p for p in (tmp_path / "out").iterdir() if p.name.startswith(".")]


def test_a_converted_report_is_never_read_whole(tmp_path, monkeypatch):
    import tracemalloc
    from meg_qc.outputs import convert
    from meg_qc.outputs import report_row as R
    page = (b"<p>" + b"x" * 4000 + b"</p>\n") * 2000 + _row("meegqc") + b"<p>end</p>"
    source = tmp_path / "a.html"
    source.write_bytes(page)
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail(f"{self.name} read whole"))
    tracemalloc.start()
    try:
        convert._write_converted_report(source, tmp_path / "b.html", "bids")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    monkeypatch.undo()
    assert (tmp_path / "b.html").read_bytes() == _report_bytes(page, "bids")
    assert peak < 5 * R.BLOCK_BYTES < len(page) / 1.5, peak


def test_changed_never_reads_a_report():
    """A report is written a block at a time by the conversion; the function
    that gives other files' converted content refuses one."""
    from meg_qc.outputs import Found
    from meg_qc.outputs import convert_changes as C
    found = Found("subject_report", Path("r.html"), "r.html", None, (), "meegqc", "M2.4")
    with pytest.raises(ValueError, match="is a report"):
        C.changed(found, "bids", {})


# --------------------------------------------------------------------------- #
# compare_outputs reads a split folder as its page
# --------------------------------------------------------------------------- #
def _changed_value(folder: Path) -> None:
    """One number of one figure of a tab page changed."""
    page = sorted(folder.glob("0*.html"))[0]
    text = page.read_text(encoding="utf-8")
    match = re.search(r'("(?:x|y)":\{"dtype":"f8","bdata":")([A-Za-z0-9+/]{4})', text)
    replacement = "AAAA" if match.group(2) != "AAAA" else "BBBB"
    page.write_text(text[:match.start(2)] + replacement + text[match.end(2):], encoding="utf-8")


def _trees(tmp_path: Path, page: str, a_split: bool, b_split: bool):
    out = []
    for side, split in (("a", a_split), ("b", b_split)):
        path = tmp_path / side / "reports" / "desc-datasetQaReport_meg.html"
        report_split.write_report(page, path, split)
        out.append(tmp_path / side)
    return out


@pytest.mark.parametrize("a_split, b_split", [(False, True), (True, False), (True, True)],
                         ids=["single and split", "split and single", "two split"])
def test_compare_outputs_reads_a_split_folder_as_its_page(pages, tmp_path, capsys, a_split, b_split):
    page = pages["multi-dataset QA"]
    a, b = _trees(tmp_path, page, a_split, b_split)
    assert compare.main([str(a), str(b), "--strict-order"]) == 0
    assert "compared: equal 1" in capsys.readouterr().out
    _changed_value(next((b if b_split else a).rglob("desc-datasetQaReport_meg")))
    assert compare.main([str(a), str(b), "--strict-order"]) == 1
    out = capsys.readouterr().out
    assert "1 differ at their position" in out


def _subject_trees(tmp_path: Path):
    """The subject reports of one analysis, built as one file (a) and as folders (b)."""
    from meg_qc.outputs import analysis_for
    from meg_qc.report.build import subject_reports

    out = []
    for side, options in (("a", ReportOptions()), ("b", SPLIT)):
        subject_analysis.analysis(tmp_path / side / "ds", gqi_attempts=1)
        analysis = analysis_for(str(tmp_path / side / "ds"))
        subject_reports("01", analysis, "ds", options, ["meg"])
        out.append(Path(analysis.root) / "reports")
    return out


def test_compare_outputs_reads_the_subject_report_s_folder_as_its_file(tmp_path, capsys):
    """A subject report (M3.3) is compared figure by figure at its place and by the text of its pages: its
    folder against its file differs in its options line alone (--split-output); a number changed is found."""
    a, b = _subject_trees(tmp_path)
    capsys.readouterr()
    compare.main([str(a), str(b)])
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if "subjectQaReport_meg.html" in x)
    assert "figures" in line and "differ (" not in line and "--split-output" in line, line
    figures, _text = compare.report_figures(next(a.rglob("sub-01_desc-subjectQaReport_meg.html")))
    same, _ = compare.report_figures(next(b.rglob("sub-01_desc-subjectQaReport_meg")))
    assert figures.keys() == same.keys() and len(figures) > 100
    _changed_value(next(b.rglob("sub-01_desc-subjectQaReport_meg")))
    capsys.readouterr()
    compare.main([str(a), str(b)])
    line = next(x for x in capsys.readouterr().out.splitlines() if "subjectQaReport_meg.html" in x)
    assert "1 differ (" in line, line


def test_compare_outputs_reads_a_page_built_split_as_the_page_built_without(tmp_path, capsys):
    """The page a run built with --split-output says so in its options line;
    read back, the folder is the page built without the option."""
    made = {}
    for name, options in (("a", ReportOptions()), ("b", SPLIT)):
        first = reports._calculated_dataset(tmp_path / name / "ds1", 0)
        second = reports._calculated_dataset(tmp_path / name / "ds2", 7)
        made[name] = Path(multi.make_multi_dataset_plots_meg_qc([str(first), str(second)], report_options=options,
                                                                output_report_path=str(tmp_path / name / "out"))
                          ["meg_report"])
    assert made["b"].name == "index.html" and made["b"].read_text(encoding="utf-8").count(_SAID) == 1
    assert compare.main([str(made["a"].parent), str(made["b"].parent.parent)]) == 0, capsys.readouterr().out


def test_compare_outputs_reads_the_dataset_report_s_folder_as_its_file(tmp_path, capsys):
    """The dataset report (3.3c2) is compared as the subject report is, figure by figure at its place and by the
    text of its pages: its folder against its file differs in its options line alone (--split-output)."""
    from meg_qc.report.dataset_build import make_dataset_reports
    made = {}
    for name, options in (("a", ReportOptions()), ("b", SPLIT)):
        first = reports._calculated_dataset(tmp_path / name / "ds", 0)
        made[name] = make_dataset_reports(str(first), report_options=options)["meg"]
    assert made["b"].name == "index.html" and S.is_split_folder(made["b"].parent)
    assert compare.is_report(made["a"]) and compare.is_report(made["b"].parent)
    figures, _text = compare.report_figures(made["a"])
    same, _ = compare.report_figures(made["b"].parent)
    assert figures.keys() == same.keys() and len(figures) >= 10
    capsys.readouterr()
    compare.main([str(made["a"].parents[1]), str(made["b"].parents[2])])
    line = next(x for x in capsys.readouterr().out.splitlines() if "datasetQaReport_meg" in x)
    assert "figures" in line and "differ (" not in line and "--split-output" in line, line


def test_the_report_timing_counts_a_split_report_s_folder(pages, tmp_path):
    timing = _load("report_timing_for_split", REPO / "scripts" / "report_timing.py")
    folder = _split(pages["multi-dataset QA"], tmp_path / "r")
    files = sorted(folder.glob("*.html"))
    total = sum(p.stat().st_size for p in folder.iterdir())
    assert sum(p.stat().st_size for p in files) + timing.split_folder_extra(files) == total
    assert timing.split_folder_extra([tmp_path / "x.html"]) == 0


def test_every_split_page_names_its_folder_s_files_in_posix_only(pages, tmp_path):
    """CROSS_PLATFORM_RULES 1.1: the links between a split report's pages are
    relative names of the folder's files (no folder, no backslash), so they
    work wherever the folder is copied, Windows included."""
    folder = _split(pages["multi-dataset QA"], tmp_path / "r")
    for page in folder.glob("*.html"):
        for link in re.findall(r"(?:href|src)=['\"]([^'\"]+)['\"]", page.read_text(encoding="utf-8")):
            assert "/" not in link and "\\" not in link and ":" not in link and html.unescape(link) == link
    assert json.dumps(sorted(os.listdir(folder))).isascii()
