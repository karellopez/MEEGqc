"""M3.1f, M3.3: choosing the parts a dataset-level report builds (the report
options ``parts``, ``skip_parts`` and ``add_parts``; meg_qc.plotting.page_sections
over meg_qc.report.parts): a left-out family is not read or drawn, the
families built are the full page's figure for figure, the page's frame is
always there, and the page names what it leaves out. (The subject report's
parts: tests/test_subject_report.py.)"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from meg_qc.plotting import meg_qc_dataset_plots as dsp
from meg_qc.plotting import meg_qc_dataset_qc_plots as qcp
from meg_qc.plotting import meg_qc_multi_dataset_plots as multi
from meg_qc.plotting.report_options import ReportOptions

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


compare = _load("compare_outputs_for_sections", REPO / "scripts" / "compare_outputs.py")
reports = _load("dataset_reports_for_sections", REPO / "tests" / "test_dataset_reports_outputs.py")
PSD = ReportOptions(parts=("psd",))
#: Words a figure title of a left-out family holds (psd built).
LEFT_OUT = re.compile(r"\b(STD|PtP|ECG|EOG|Muscle|muscle|Head|head)\b")


# --------------------------------------------------------------------------- #
# The dataset-level reports
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    root = tmp_path_factory.mktemp("sections")
    return reports._calculated_dataset(root / "ds1", 0), reports._calculated_dataset(root / "ds2", 7)


_BUILT: dict = {}


def _pages(datasets, options):
    """Each dataset-level report's page built with ``options`` (built once
    per module: the datasets are the module's)."""
    key = (tuple(map(str, datasets)), options)
    if key not in _BUILT:
        _BUILT[key] = _built_pages(datasets, options)
    return _BUILT[key]


def _built_pages(datasets, options):
    first, second = datasets
    made = {"dataset QA": dsp.make_dataset_plots_meg_qc(str(first), report_options=options)["report"],
            "dataset QC": qcp.make_dataset_qc_plots_meg_qc(str(first), report_options=options),
            "multi-dataset QC": qcp.make_dataset_qc_plots_multi_meg_qc([str(first), str(second)],
                                                                       report_options=options),
            "multi-dataset QA": multi.make_multi_dataset_plots_meg_qc([str(first), str(second)],
                                                                      report_options=options)["meg_report"]}
    return {name: Path(path).read_text(encoding="utf-8") for name, path in made.items()}


def _title(payload) -> str:
    title = payload["figure"].get("layout", {}).get("title")
    return str(title.get("text") if isinstance(title, dict) else title or "")


_TOKEN = re.compile(r"<div\b([^>]*)>|</div>")
_BUTTON = re.compile(r"<button class='(?:sub)?tab-btn[^']*'(?: data-tab-group='[^']*')? data-target='([^']+)'>"
                     r"([^<]*)</button>")
_FIG_TITLE = re.compile(r"<div class='fig-title'>([^<]*)</div>")


def _contexts(page: str):
    """Each figure payload's place in the page, in the payloads' order: the
    labels of the tabs and sub-tabs it is in, and the title shown above it."""
    labels = dict(_BUTTON.findall(page))
    stack, out, title = [], {}, ""
    for m in _TOKEN.finditer(page):
        if m.group(0).startswith("</div"):
            stack.pop()
            continue
        payload = re.search(r"data-payload-id='([^']+)'", m.group(1))
        if payload:
            out[payload.group(1)] = " / ".join([labels[i] for i in stack if i in labels] + [title])
        ident = re.search(r"\bid='([^']+)'", m.group(1))
        stack.append(ident.group(1) if ident else "")
        shown = _FIG_TITLE.match(page, m.start())
        if shown:
            title = shown.group(1)
    return [out[ident] for ident, _text in compare._PAYLOAD.findall(page)]


def _subsequence(part, whole):
    """The positions in ``whole`` of the items of ``part``, in order, each
    equal value by value (compare_outputs's comparison); None when one has none."""
    at, positions = 0, []
    for item in part:
        while at < len(whole):
            out = []
            compare.compare_json_values(compare._decode(item), compare._decode(whole[at]), "", compare.Tally(), out)
            at += 1
            if not out:
                positions.append(at - 1)
                break
        else:
            return None
    return positions


@pytest.mark.parametrize("kind", ["dataset QA", "dataset QC", "multi-dataset QC", "multi-dataset QA"])
def test_a_dataset_level_report_builds_its_sections_as_the_full_page_does(datasets, kind):
    full = _pages(datasets, ReportOptions())[kind]
    page = _pages(datasets, PSD)[kind]
    a, b = compare.payloads_as_drawn(full), compare.payloads_as_drawn(page)
    positions = _subsequence(b, a)
    assert positions is not None, "every figure of the page is the full page's, in its order"
    where_a, where_b = _contexts(full), _contexts(page)
    left = [where_a[k] for k in range(len(a)) if k not in set(positions)]
    assert left and all(LEFT_OUT.search(t) for t in left), [t for t in left if not LEFT_OUT.search(t)][:5]
    assert not [t for t in where_b if LEFT_OUT.search(t) and "GQI" not in t]
    # The synthetic outputs draw STD figures and the frame: STD's are left out, the frame kept.
    assert sum("PSD" in t or "Mains" in t for t in where_b) == sum("PSD" in t or "Mains" in t for t in where_a)
    assert len(b) < len(a)
    families = "STD, PtP, ECG, EOG and Muscle" if "QC" in kind else "STD, PtP, ECG, EOG, Muscle and Head motion"
    assert f"Parts left out:</strong> this report leaves out {families} because" in page
    assert "--parts psd" in page and "Report options" not in full
    if "QC" in kind:  # the GQI is the page's frame
        assert sum("GQI" in t for t in where_b) == sum("GQI" in t for t in where_a) > 0


@pytest.mark.parametrize("kind", ["dataset QA", "dataset QC", "multi-dataset QC", "multi-dataset QA"])
def test_the_ecg_eog_provenance_belongs_to_ecg_and_eog(datasets, kind):
    """M3.1g item 4: the "ECG/EOG signal provenance" sub-tab was the frame; it is ECG's and EOG's, built when the
    page builds either, and left out (with what it would read) otherwise."""
    label = "ECG/EOG signal provenance"
    assert label in _pages(datasets, ReportOptions())[kind]
    assert label not in _pages(datasets, PSD)[kind]
    for keys in ({"ecg"}, {"eog"}, {"psd", "ecg"}):
        assert label in _pages(datasets, ReportOptions(parts=tuple(sorted(keys))))[kind], keys


def test_the_provenance_left_out_costs_nothing(datasets, monkeypatch):
    calls = []
    monkeypatch.setattr(dsp, "_reference_provenance_html", lambda *a, **k: calls.append("QA") or "")
    monkeypatch.setattr(qcp, "_qc_provenance_section_html", lambda *a, **k: calls.append("QC") or "")
    monkeypatch.setattr(multi, "_build_multi_reference_provenance_section", lambda *a, **k: calls.append("multi") or "")
    first, second = datasets
    dsp.make_dataset_plots_meg_qc(str(first), report_options=PSD)
    qcp.make_dataset_qc_plots_meg_qc(str(first), report_options=PSD)
    multi.make_multi_dataset_plots_meg_qc([str(first), str(second)], report_options=PSD)
    assert calls == []
    dsp.make_dataset_plots_meg_qc(str(first), report_options=ReportOptions(parts=("eog",)))
    assert "QA" in calls


def test_a_left_out_section_costs_nothing(datasets, monkeypatch):
    """Its figures are never made: the channel x epoch maps (STD and PtP),
    one cumulative distribution per tab (PSD's), the QC report's metric
    panels of the GQI and PSD only."""
    calls = {"heatmaps": 0, "ecdf": [], "qc panels": []}
    real_ecdf, real_panel = dsp._make_ecdf_figure, qcp._metric_tab_content
    monkeypatch.setattr(dsp, "plot_heatmap_sorted_channels_windows",
                        lambda *a, **k: calls.__setitem__("heatmaps", calls["heatmaps"] + 1))
    monkeypatch.setattr(dsp, "_make_ecdf_figure", lambda values, title, x: calls["ecdf"].append(title)
                        or real_ecdf(values, title, x))
    monkeypatch.setattr(qcp, "_metric_tab_content", lambda df, metric, **k: calls["qc panels"].append(metric)
                        or real_panel(df, metric, **k))
    first, _second = datasets
    dsp.make_dataset_plots_meg_qc(str(first), report_options=PSD)
    qcp.make_dataset_qc_plots_meg_qc(str(first), report_options=PSD)
    assert calls["heatmaps"] == 0
    assert calls["ecdf"] and all(title.startswith("Mains relative amplitude ECDF") for title in calls["ecdf"])
    assert calls["qc panels"] and set(calls["qc panels"]) == {"GQI", "PSD"}


def test_a_report_without_sections_of_a_kind_builds_its_frame_only(datasets):
    """A page left with no section of its own families (the subject's Head and
    Events in a dataset QC report) keeps its frame: header, overview tables,
    the GQI, settings; and says what it leaves out."""
    page = _pages(datasets, ReportOptions(parts=("events",)))["dataset QC"]
    places = _contexts(page)
    assert places and all("GQI" in t for t in places), [t for t in places if "GQI" not in t][:5]
    assert "leaves out STD, PtP, PSD, ECG, EOG and Muscle because it was built with --parts events" in page
    assert "Cohort QC overview" in page and ">Settings</button>" in page


def test_the_summary_strip_keeps_each_metric_in_its_block():
    """The QA summary strip's blocks hold their own metrics whatever the
    page builds; a block without a metric is left out."""
    defs = [("STD", 1), ("PSD", 2), ("ECG", 3)]
    text = dsp.noise_category_blocks_html(defs, lambda chosen: "|" + ",".join(d[0] for d in chosen) + "|")
    assert text == ("<div class='summary-category-block'><h3>Environmental/Hardware noise</h3>|STD,PSD|</div>"
                    "<div class='summary-category-block'><h3>Physiological noise</h3>|ECG|</div>")
    assert "Physiological" not in dsp.noise_category_blocks_html(defs[:2], lambda chosen: "x")
    assert json.dumps(dsp.SECTION_OF, sort_keys=True).isascii()
