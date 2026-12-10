"""M3.1f, 3.3c1 to 3.3c3: a report written as a folder of pages (the report option ``split_output``;
meg_qc.report.page.folder_pages, meg_qc.outputs.split_reports): one page per menu entry, the style, the script and
plotly.js once, links between the files, both forms replacing each other as a report replaces an earlier report,
one rule for an explicit report path, found by the outputs package, converted by ``meegqc-convert-layout``, and
compared by scripts/compare_outputs.py. Every level writes its pages itself (the subject, dataset and multi-dataset
reports); the folders are found, replaced and compared by the same rules here. (The old multi-dataset pages cut by
meg_qc.plotting.report_split went with their code in 3.3c3.)"""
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
from meg_qc.outputs.formats import SPLIT_KINDS, single_form
from meg_qc.plotting.report_options import ReportOptions

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module   # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


compare = _load("compare_outputs_for_split", REPO / "scripts" / "compare_outputs.py")
reports = _load("dataset_reports_for_split", REPO / "tests" / "test_dataset_reports_outputs.py")
trees = _load("convert_trees_for_split", REPO / "tests" / "fixtures" / "convert_trees.py")
subject_analysis = _load("subject_analysis_for_split", REPO / "tests" / "fixtures" / "subject_analysis.py")
SPLIT = ReportOptions(split_output=True)


@pytest.fixture(scope="module")
def multi(tmp_path_factory):
    """The multi-dataset report of two synthetic datasets, built as one file and as a folder (its dataset reports
    built first, once)."""
    from meg_qc.report.multi_build import make_multi_dataset_reports
    root = tmp_path_factory.mktemp("multi")
    first = reports._calculated_dataset(root / "ds1", 0)
    second = reports._calculated_dataset(root / "ds2", 7)
    single = make_multi_dataset_reports([str(first), str(second)], output_report_path=str(root / "one"))["meg"]
    index = make_multi_dataset_reports([str(first), str(second)], output_report_path=str(root / "split"),
                                       report_options=SPLIT)["meg"]
    return {"page": single.read_text(encoding="utf-8"), "folder": index.parent,
            "files": {p.name: p.read_bytes() for p in index.parent.iterdir()}}


def _fill(files: dict):
    """A split report's writer of ``files`` (name: bytes), as the builders give write_folder theirs."""
    def fill(folder: Path) -> None:
        for name, data in files.items():
            (folder / name).write_bytes(data)
    return fill


def test_a_split_report_is_one_page_per_menu_entry_linked_by_name(multi):
    """The multi-dataset report as a folder: an index and one page per menu entry, the style, the script and
    plotly.js once; every link a file of the folder by its name alone (CROSS_PLATFORM_RULES 1.1); ASCII pages; the
    single file's figures all in the folder's pages."""
    folder = multi["folder"]
    assert S.is_split_folder(folder) and (folder / "index.html").is_file()
    pages = sorted(folder.glob("*.html"))
    assert len(pages) >= 5
    names = set(os.listdir(folder))
    held = set()
    for page in pages:
        text = page.read_text(encoding="utf-8")
        assert text.isascii()
        for link in re.findall(r"(?<![-\w])(?:href|src)=['\"]([^'\"#]+)(?:#[^'\"]*)?['\"]", text):
            if link.startswith(("../", "data:")):
                continue  # a dataset report's link (beside its folder) and the inline logo
            assert "/" not in link and "\\" not in link and ":" not in link and html.unescape(link) == link
            assert link in names, (page.name, link)
        held |= set(re.findall(r"<script type=\"application/json\" id=\"(s-\d+)\">", text))
    assert held == set(re.findall(r"<script type=\"application/json\" id=\"(s-\d+)\">", multi["page"]))
    assert json.dumps(sorted(names)).isascii()


# --------------------------------------------------------------------------- #
# Writing either form
# --------------------------------------------------------------------------- #
def test_each_form_replaces_the_other_an_earlier_run_left_at_its_name(multi, tmp_path):
    page, files = multi["page"], multi["files"]
    path = tmp_path / "reports" / "desc-multiDatasetReportDate20261210Time101010_meg.html"
    assert S.write_page(path, page) == path and path.read_text(encoding="utf-8") == page
    index = S.write_folder(path, _fill(files))
    folder = S.folder_of(path)
    assert index == folder / "index.html" and not path.exists() and S.is_split_folder(folder)
    # Again split: the earlier folder replaced, nothing left aside.
    (folder / "index.html").write_text("an earlier run's page")
    S.write_folder(path, _fill(files))
    assert "an earlier run" not in (folder / "index.html").read_text(encoding="utf-8")
    assert sorted(p.name for p in folder.parent.iterdir()) == [folder.name]
    # A single file again: the folder goes.
    assert S.write_page(path, page) == path and not folder.exists()


def test_a_folder_of_the_user_s_is_never_removed_or_written_into(multi, tmp_path):
    path = tmp_path / "results.html"
    mine = tmp_path / "results"
    mine.mkdir()
    (mine / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError, match="is not a split report's folder"):
        S.write_folder(path, _fill(multi["files"]))
    S.write_page(path, multi["page"])
    assert (mine / "notes.txt").read_text() == "mine" and sorted(os.listdir(mine)) == ["notes.txt"]
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")], "no temporary folder left"


def test_a_failed_split_leaves_no_folder_and_the_earlier_report_as_it_was(multi, tmp_path):
    path = tmp_path / "r.html"
    S.write_page(path, multi["page"])

    def failing(folder: Path) -> None:
        (folder / "index.html").write_text("half")
        raise OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        S.write_folder(path, failing)
    assert path.read_text(encoding="utf-8") == multi["page"] and sorted(p.name for p in tmp_path.iterdir()) == ["r.html"]


@pytest.mark.parametrize("given", ["file", "folder"])
def test_one_rule_for_an_explicit_report_path_in_both_forms(tmp_path, given):
    """Item 8: an explicit path (--output_report, the GUI's report path) puts every dataset-level report by the
    dataset report's rule: beside a file path as <name>_<mod>.html, into a folder under its usual name; split, the
    folder named like that file."""
    from meg_qc.report.dataset_build import make_dataset_reports
    from meg_qc.report.multi_build import make_multi_dataset_reports
    first = reports._calculated_dataset(tmp_path / "ds1", 0)
    second = reports._calculated_dataset(tmp_path / "ds2", 7)
    out = tmp_path / "out"
    for options in (ReportOptions(), SPLIT):
        tag = "split" if options.split_output else "single"
        where = (out / tag / "ds.html", out / tag / "multi.html")
        if given == "folder":
            where = tuple(out / tag / name for name in ("ds", "multi"))
        made = {"dataset": make_dataset_reports(str(first), output_report_path=str(where[0]),
                                                report_options=options)["meg"],
                "multi": make_multi_dataset_reports([str(first), str(second)], output_report_path=str(where[1]),
                                                    report_options=options)["meg"]}
        for (name, path), at in zip(made.items(), where):
            if given == "file":
                single = at.with_name(f"{at.stem}_meg.html")
                expected = S.folder_of(single) / "index.html" if options.split_output else single
            else:
                found = sorted(p for p in at.iterdir() if p.name != "dataset-reports")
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
                  "the dataset report (--dataset-report, one dataset)",
                  "With --split-output each report is the folder named like its file (report_meg/)"):
        assert words in text, words


def test_compare_outputs_reads_the_multi_dataset_report_s_folder_as_its_file(multi, tmp_path, capsys):
    """The multi-dataset report (3.3c3) is compared as the other levels' reports, figure by figure at its place and
    by the text of its pages: its folder against its file differs in its options line alone (--split-output)."""
    one = next(p for p in multi["folder"].parent.parent.glob("one/*.html"))
    figures, _text = compare.report_figures(one)
    same, _ = compare.report_figures(multi["folder"])
    assert figures.keys() == same.keys() and len(figures) >= 10


def test_the_report_timing_counts_a_split_report_s_folder(multi):
    timing = _load("report_timing_for_split", REPO / "scripts" / "report_timing.py")
    folder = multi["folder"]
    files = sorted(folder.glob("*.html"))
    total = sum(p.stat().st_size for p in folder.iterdir())
    assert sum(p.stat().st_size for p in files) + timing.split_folder_extra(files) == total
    assert timing.split_folder_extra([folder.parent / "x.html"]) == 0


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
    assert layout_meegqc.match("reports/sub-01/meg/sub-01_desc-subjectReport_meg/index.html").kind == "subject_report"
    assert layout_meegqc.match("reports/meg/sub-01/sub-01_desc-subjectReport_meg/index.html") is None, "1.2.0's"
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


def _changed_value(folder: Path) -> None:
    """One number of one figure of a tab page changed."""
    page = sorted(folder.glob("0*.html"))[0]
    text = page.read_text(encoding="utf-8")
    match = re.search(r'("(?:x|y)":\{"dtype":"f8","bdata":")([A-Za-z0-9+/]{4})', text)
    replacement = "AAAA" if match.group(2) != "AAAA" else "BBBB"
    page.write_text(text[:match.start(2)] + replacement + text[match.end(2):], encoding="utf-8")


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
    line = next(x for x in out.splitlines() if "subjectReport_meg.html" in x)
    assert "figures" in line and "differ (" not in line and "--split-output" in line, line
    figures, _text = compare.report_figures(next(a.rglob("sub-01_desc-subjectReport_meg.html")))
    same, _ = compare.report_figures(next(b.rglob("sub-01_desc-subjectReport_meg")))
    assert figures.keys() == same.keys() and len(figures) > 100
    _changed_value(next(b.rglob("sub-01_desc-subjectReport_meg")))
    capsys.readouterr()
    compare.main([str(a), str(b)])
    line = next(x for x in capsys.readouterr().out.splitlines() if "subjectReport_meg.html" in x)
    assert "1 differ (" in line, line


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
    line = next(x for x in capsys.readouterr().out.splitlines() if "datasetReport_meg" in x)
    assert "figures" in line and "differ (" not in line and "--split-output" in line, line
