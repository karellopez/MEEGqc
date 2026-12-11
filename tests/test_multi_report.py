"""The multi-dataset report (3.3c3, REDESIGN 2.5): its pages, its 21 own views where 2.5 puts them, every number it
draws checked against the calculation's stored outputs read without the report code (pandas on the dataset
summaries, the GQI tables), its links, its parts (the dataset means alone; the dataset reports' figures under a
dataset switch with ``per_dataset``), MEG and EEG. Synthetic: two datasets of tests/fixtures/dataset_analysis.py
(two MEG and two EEG recordings each, two GQI attempts)."""
from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report.figures.common import decoded, num
from meg_qc.report.multi_build import make_multi_dataset_reports

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, FIXTURES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DA = _load("dataset_analysis")
EP = _load("explained_pages")


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Two datasets' analyses and their multi-dataset reports (each dataset's report built first)."""
    root = tmp_path_factory.mktemp("multi")
    paths = [root / "ds_a", root / "ds_b"]
    for p in paths:
        DA.analysis(p)
    written = make_multi_dataset_reports([str(p) for p in paths], logger=lambda _line: None)
    return paths, written, {m: EP.read_report(path) for m, path in written.items()}


@pytest.fixture(scope="module")
def meg(made):
    return made[2]["meg"]


def _recordings(dataset: Path, modality: str) -> pd.DataFrame:
    """A dataset's DatasetRecordings table, read with pandas alone."""
    (path,) = (dataset / "derivatives" / "MEEGqc" / "calculation").glob(f"desc-DatasetRecordings_{modality}.tsv")
    return pd.read_csv(path, sep="\t")


def test_one_report_per_modality_its_pages_in_the_approved_order(made):
    _paths, written, read = made
    assert sorted(written) == ["eeg", "meg"]
    for report in read.values():
        assert report.pages[:3] == ["about", "overview", "findings"] and report.pages[-1] == "gqi"
        assert {"std", "ptp", "psd", "ecg", "eog", "muscle"} <= set(report.pages)
        assert report.meta["kind"] == "multi" and report.meta["all_types"]


def test_the_21_own_views_are_where_redesign_2_5_puts_them(meg):
    """Overview: the dataset means (QA, and QC tagged) and the datasets; What to look at: the pooled recordings (QA
    and QC); each family: the distribution by dataset (its forms, cumulative among them), the fingerprint by dataset,
    the flagged shares by dataset and task, ECG and EOG the provenance, PSD the aperiodic exponent; the Quality
    index by dataset and task; About: the datasets, each dataset's settings, the columns, the report options."""
    by_page = {}
    for c in meg.cards:
        by_page.setdefault(c.page, set()).add(c.id)
    assert {"ov-datasets", "ov-mean-std", "ov-mean-gqi-GQI", "ov-mean-std_noisy_ch-std_noisy_ch"} & by_page["overview"]
    assert "ov-mean-std" in by_page["overview"] and any(c.startswith("ov-mean-") and c.endswith("ch")
                                                        for c in by_page["overview"])
    assert {"fd-pooled-std", "fd-pooled-qc"} <= by_page["findings"]
    for family in ("std", "ptp", "psd", "ecg", "eog", "muscle"):
        assert {f"{family}-dist", f"{family}-flags", f"{family}-numbers"} <= by_page[family], family
        if family not in ("head", "drift"):
            assert f"{family}-fp" in by_page[family]
    assert {"ecg-prov"} <= by_page["ecg"] and {"eog-prov"} <= by_page["eog"]
    assert "psd-apdist" in by_page["psd"]
    assert {"gqi-dist", "gqi-table"} <= by_page["gqi"]
    assert {"about-datasets", "about-settings", "about-columns", "about-info", "about-options"} <= by_page["about"]
    # what the thresholds flag and the GQI are QC (hidden by the QC switch), the values QA
    qc = {c.id for c in meg.cards if c.qc}
    assert {"fd-pooled-qc", "std-flags", "std-numbers", "gqi-dist"} <= qc
    assert not {"std-dist", "std-fp", "fd-pooled-std", "ov-mean-std"} & qc
    assert any(c.startswith("ov-mean-") for c in qc), "the dataset means of the flags and the GQI"


def test_the_dataset_means_are_the_mean_of_each_dataset_s_stored_values(made, meg):
    paths, _written, _read = made
    (card,) = [c for c in meg.cards if c.id == "ov-mean-std"]
    assert len(card.specs) == len(card.keys) == 2   # one figure per channel type
    for key, sid in zip(card.keys, card.specs):
        ch_type = key.get("type")
        spec = meg.resolved(sid)
        (trace,) = spec["data"]
        means = dict(zip(trace["y"], decoded(trace["x"])))
        for p in paths:
            table = _recordings(p, "meg")
            # the stored summaries hold the values in the units the report shows (fT, fT/cm, uV)
            expected = table.loc[table["channel_type"] == ch_type, "std_mean"].astype(float)
            assert means[p.name] == pytest.approx(float(expected.mean()), rel=1e-9), (p.name, ch_type)


@pytest.mark.parametrize("modality", ["meg", "eeg"])
def test_the_pooled_distribution_holds_every_recording_of_each_dataset(made, modality):
    paths, _written, read = made
    report = read[modality]
    card = report.card("std-dist")
    assert card.keys
    for ch_type, sid in _view_specs(card, "recordings"):
        spec = report.resolved(sid)
        groups = {g["label"]: decoded(g["values"]) for g in spec["sets"][0]["groups"]}
        assert set(groups) == {p.name for p in paths} and spec["pooled_label"] == "All datasets"
        _check_groups(paths, modality, ch_type, groups)


def _view_specs(card, view):
    """(channel type, spec id) of one view of every key of a card."""
    out = []
    for block in card.html.split('<div class="key"')[1:]:
        ch_type = re.match(r' data-type="([^"]*)"', block).group(1)
        found = re.search(rf'data-v="{view}"[^>]*>.*?data-spec="(\d+)"', block, re.S)
        out.append((ch_type, found.group(1)))
    return out


def _check_groups(paths, modality, ch_type, groups):
    for p in paths:
        table = _recordings(p, modality)
        stored = np.sort(table.loc[table["channel_type"] == ch_type, "std_median"].astype(float).to_numpy())
        np.testing.assert_allclose(np.sort(groups[p.name]), stored, rtol=1e-12)


def test_the_gqi_is_each_dataset_s_latest_attempt_by_default(made, meg):
    paths, _written, _read = made
    spec = meg.resolved(meg.card("gqi-dist").specs[0])
    gqi = next(st for st in spec["sets"] if st["label"].startswith("GQI"))
    values = {g["label"]: sorted(decoded(g["values"])) for g in gqi["groups"]}
    for p in paths:
        (table,) = (p / "derivatives" / "MEEGqc").rglob("desc-GlobalQualityIndexAttempt2_meg.tsv")
        assert values[p.name] == pytest.approx(sorted(pd.read_csv(table, sep="\t")["GQI"].astype(float)))


def test_each_dataset_is_linked_and_its_settings_shown(meg):
    datasets = meg.card("about-datasets").html
    words = datasets.replace("<wbr>", "")
    assert datasets.count("desc-datasetReport_meg.html") == 2 and "ds_a" in words and "ds_b" in words
    # a dataset's MEEGqc folder, under its name, breaks after a "/" (or "_"), never inside a folder's name
    assert "<br><span class='mono muted'>ds_<wbr>a/<wbr>derivatives/<wbr>MEEGqc</span>" in datasets and \
        "<code>ds_a" not in datasets
    settings = meg.card("about-settings").html
    assert settings.count("class='set-host'") == 2


def test_every_aggregate_in_a_table_names_its_statistic_and_the_tables_are_explained(made, meg):
    """The datasets' table and the GQI table give each dataset's median GQI, and say so beside figures of means; the
    QC results name their medians and percentiles; each table card has its How to read this."""
    paths, _written, _read = made
    datasets, gqi = meg.card("ov-datasets"), meg.card("gqi-table")
    assert "<th>GQI, median of the recordings</th>" in datasets.html.replace("<wbr>", "")
    assert "GQI, median of the recordings" in gqi.html and "Points lost: channels (STD, PtP), median</th>" in \
        gqi.html and "The GQI and the points lost are medians of each dataset's recordings" in gqi.html and \
        "middle recording" not in gqi.html
    for p in paths:
        (table,) = (p / "derivatives" / "MEEGqc").rglob("desc-GlobalQualityIndexAttempt2_meg.tsv")
        median = float(np.median(pd.read_csv(table, sep="\t")["GQI"].astype(float)))
        assert num(median, 4) in datasets.html and num(median, 4) in gqi.html
    std = meg.card("std-numbers")
    assert "Median of the channels: median of the recordings" in std.html and \
        "Middle half of the recordings (25th to 75th percentile)" in std.html and "middle recording" not in std.html
    assert (datasets.help, gqi.help, std.help) == ("multi_datasets", "multi_gqi_table", "multi_numbers")
    assert {"multi_datasets", "multi_gqi_table", "multi_numbers"} <= set(meg.help)


def test_the_dataset_means_alone(tmp_path, made):
    """The user's example (REDESIGN 4.4): --parts dataset_means: the Overview's dataset means and the report's
    information; the page says what it leaves out."""
    paths, _written, _read = made
    written = make_multi_dataset_reports([str(p) for p in paths], output_report_path=str(tmp_path),
                                         report_options=ReportOptions(parts=("dataset_means",)),
                                         build_missing=False, logger=lambda _line: None)
    report = EP.read_report(written["meg"])
    assert report.pages == ["about", "overview"]
    assert {c.part for c in report.cards} == {"multi.overview.dataset_means", "multi.about.information"}
    assert "--parts dataset_means" in written["meg"].read_text(encoding="utf-8")


def test_the_dataset_reports_figures_under_a_dataset_switch(tmp_path, made):
    """--add-parts std.per_dataset: the STD page ends with each dataset's own STD figures (its report's), switched by
    the dataset and its task; the other pages do not use the switch."""
    paths, _written, _read = made
    written = make_multi_dataset_reports([str(p) for p in paths], output_report_path=str(tmp_path),
                                         report_options=ReportOptions(add_parts=("std.per_dataset",)),
                                         build_missing=False, logger=lambda _line: None)
    report = EP.read_report(written["meg"])
    per = report.cards_of("multi.std.per_dataset")
    assert per and all(c.id.startswith("pd-") for c in per)
    recs = {k["rec"] for c in per for k in c.keys if "rec" in k}
    assert {r.split("|")[0] for r in recs} == {"ds_a", "ds_b"}
    switches = [s["id"] for s in report.meta["switches"]]
    assert switches[:2] == ["dataset", "task"] and "type" in switches
    assert all('data-empty="This dataset holds no values for this figure' in c.html for c in per)
    assert {r["key"] for r in report.meta["recordings"]} >= recs
    text = written["meg"].read_text(encoding="utf-8")
    assert 'data-uses="rec,type"' in text and 'data-uses="type"' in text
    # nothing left out: the note says what the parts add, never "it leaves out nothing"
    note = html.unescape(re.search(r'<div class="parts-note">(.*?)</div>', text).group(1))
    assert note.startswith("This report holds every part built by default and those --add-parts std.per_dataset adds, "
                           "the dataset reports' own figures, one dataset (and task) at a time as the top bar chooses "
                           "it: Each dataset's figures on the page STD") and "leaves out" not in note
    # the dataset reports' figures stay as their reports draw them; this report's own keep their ticks level
    own = [s for c in report.cards if c.specs and not c.id.startswith("pd-") for s in c.specs]
    assert own and all(report.specs[s].get("flat_ticks") for s in own)
    assert not any(report.specs[s].get("flat_ticks") for c in per for s in c.specs)


def test_a_unit_its_title_names_is_not_said_twice(made):
    """The muscle rate's axis reads "Muscle events per minute", never "Muscle events per minute (per minute)"."""
    for path in made[1].values():
        text = path.read_text(encoding="utf-8")
        assert "Muscle events per minute" in text and "per minute (per minute)" not in text


def test_datasets_are_named_apart_and_their_commands_name_only_their_folders(tmp_path):
    """Two datasets of one folder name are told apart by their parent folder (and a number when that does not tell
    them apart either); a dataset's command names its folder and the output folder by name only, with the layout and
    profile it was read with; a list of output folders must give one per dataset."""
    from meg_qc.report.multi_build import _read_with, places_of
    from meg_qc.report.multi_reading import dataset_command, unique_names
    assert unique_names(["/a/x/ds", "/b/y/ds", "/c/y/ds", "/d/other"]) == ["x/ds", "y/ds (1)", "y/ds (2)", "other"]
    assert _read_with("/work/out", "meegqc", "reuse-profile", "20260101_000000") == (
        "--derivatives_output out --output_layout meegqc --analysis_mode reuse-profile --analysis_id 20260101_000000")
    assert _read_with(None, "bids", "non-profile", None) == ""
    assert dataset_command("/data/my ds", "--derivatives_output out") == (
        'run-meegqc-plotting --inputdata "my ds" --derivatives_output out --dataset-report')
    with pytest.raises(ValueError, match="one entry per dataset"):
        places_of([str(tmp_path / "a"), str(tmp_path / "b")], [None], "bids", "non-profile", None)


def test_a_long_dataset_name_may_wrap_in_a_table():
    """A dataset's name in a table can break after each _ . - / (Face13_BIDSVersion_1.1.0 widened the tables of the
    multi-dataset report past a 1,024 px window); the text read is the name."""
    from meg_qc.report.markup import wrappable
    assert wrappable("Face13_BIDSVersion_1.1.0") == "Face13_<wbr>BIDSVersion_<wbr>1.<wbr>1.<wbr>0"
    assert html.unescape(wrappable("a<b>_c").replace("<wbr>", "")) == "a<b>_c"


def test_one_dataset_makes_no_multi_dataset_report_and_says_why(made):
    paths, _written, _read = made
    said = []
    assert make_multi_dataset_reports([str(paths[0])], build_missing=False, logger=said.append) == {}
    assert any("only one dataset holds MEG (ds_a)" in s for s in said)
    assert any("no modality is held by two datasets or more" in s for s in said)


def test_parts_that_leave_the_report_nothing_are_refused_before_anything_is_read(tmp_path):
    with pytest.raises(ValueError, match="leave nothing of the"):
        make_multi_dataset_reports([str(tmp_path / "a"), str(tmp_path / "b")],
                                   report_options=ReportOptions(parts=("subject.std",)), logger=lambda _line: None)


@pytest.mark.parametrize("attempt, shown", [(1, "Attempt 1 (shown), Attempt 2"), (7, "Attempt 1, Attempt 2 (shown)"),
                                            (None, "Attempt 1, Attempt 2 (shown)")])
def test_the_gqi_attempt_asked_where_a_dataset_has_it_else_its_latest(tmp_path, made, attempt, shown):
    paths, _written, _read = made
    written = make_multi_dataset_reports([str(p) for p in paths], output_report_path=str(tmp_path), attempt=attempt,
                                         build_missing=False, logger=lambda _line: None)
    facts = EP.read_report(written["meg"]).card("about-datasets").html
    assert facts.count(f"<td>{shown}</td>") == 2, facts


def test_a_dataset_report_that_cannot_be_built_leaves_its_dataset_without_a_link(tmp_path, monkeypatch):
    """The dataset reports are missing (none built yet); one fails to build: the log says so and the multi-dataset
    report lists that dataset with the command that builds its report."""
    import meg_qc.report.dataset_build as DB
    paths = [tmp_path / "ds_a", tmp_path / "ds_b"]
    for p in paths:
        DA.analysis(p, gqi_attempts=1)
    real = DB.make_dataset_reports

    def flaky(path, **kw):
        if path.endswith("ds_b"):
            raise RuntimeError("disk full")
        return real(path, **kw)
    monkeypatch.setattr(DB, "make_dataset_reports", flaky)
    said = []
    written = make_multi_dataset_reports([str(p) for p in paths], logger=said.append)
    assert any("the dataset report of ds_b could not be built (RuntimeError: disk full)" in s for s in said), said
    assert any("dataset report 1 of 2 built: ds_a" in s for s in said), said
    datasets = EP.read_report(written["meg"]).card("about-datasets").html
    assert "desc-datasetReport_meg.html'>ds_<wbr>a</a>" in datasets     # a long name may wrap after its _
    assert "ds_<wbr>b <span class='muted'>(no dataset report: <code>run-meegqc-plotting --inputdata ds_b " \
           "--dataset-report</code> builds it)</span>" in datasets


@pytest.mark.parametrize("attempts", [(0, 0), (1, 0)])
def test_datasets_without_a_gqi_attempt_are_said_so(tmp_path, attempts):
    """No dataset with a GQI attempt: the Quality index page and the columns say so; one without: its row of the GQI
    table and of the datasets say "none"."""
    paths = [tmp_path / "ds_a", tmp_path / "ds_b"]
    for p, n in zip(paths, attempts):
        DA.analysis(p, gqi_attempts=n)
    written = make_multi_dataset_reports([str(p) for p in paths], build_missing=False, logger=lambda _line: None)
    report = EP.read_report(written["meg"])
    if attempts == (0, 0):
        assert "No dataset has a GQI attempt." in report.card("about-columns").html
        assert ('<div class="absent">No GQI attempt was found for these datasets\' recordings.</div>'
                in written["meg"].read_text(encoding="utf-8"))
    else:
        assert "<tr><td>ds_<wbr>b</td><td>none</td><td class=\"num\">0</td>" in report.card("gqi-table").html
        assert "<td>none</td>" in report.card("about-datasets").html


def test_a_dataset_whose_eeg_is_in_another_unit_is_left_out_and_said(tmp_path):
    """ds_b's EEG was referenced with a surface Laplacian (V/m², shown as µV/m²): its amplitudes are not compared with
    ds_a's µV; each amplitude figure leaves it out and says so, and its dataset mean is not drawn; values without a
    unit (the correlations) keep it."""
    paths = [tmp_path / "ds_a", tmp_path / "ds_b"]
    for p in paths:
        DA.analysis(p, gqi_attempts=1)
    for f in (paths[1] / "derivatives" / "MEEGqc" / "calculation").rglob("*desc-SimpleMetrics_eeg.json"):
        simple = json.loads(f.read_text(encoding="utf-8"))
        simple["EEG"] = {"reference": {"applied": "laplacian", "unit": "V/m²"}}
        f.write_text(json.dumps(simple), encoding="utf-8")
    written = make_multi_dataset_reports([str(p) for p in paths], build_missing=False, logger=lambda _line: None)
    report = EP.read_report(written["eeg"])
    assert ("Not drawn: ds_b (µV/m²): values in another unit than the other datasets' (after a surface Laplacian "
            "reference) are not compared with them.") in html.unescape(report.card("std-dist").html)
    (sid,) = report.card("ov-mean-std").specs
    assert report.resolved(sid)["data"][0]["y"] == ["ds_a"]
    (sid,) = report.card("ov-mean-ecg").specs
    assert report.resolved(sid)["data"][0]["y"] == ["ds_a", "ds_b"]


def test_many_groups_lie_in_rows_as_tall_as_they_need():
    """More than six groups (datasets, and their tasks, the pooled one counted): boxes and violins lie in rows, each
    named on the left, the figure as tall as its rows; six or fewer stand upright."""
    from meg_qc.report.figures import groups as Gr

    def spec(n):
        labels = [f"ds_{i}" for i in range(n)]
        sets = [{"label": "STD", "axis": "STD (fT)", "groups": {lb: np.arange(5.0) + i for i, lb in enumerate(labels)}}]
        return Gr.distribution(sets, labels, pooled_label="All datasets", across=True)
    many, few = spec(14), spec(5)
    assert many["across"] is True and many["size"]["pref"][1] == Gr.ROW_HEIGHT * 15 + 120
    assert many["size"]["min"][1] == Gr.ROW_HEIGHT * 15 + 120 and many["pooled_label"] == "All datasets"
    assert "across" not in few


def test_every_dataset_report_s_figures_under_the_dataset_switch(tmp_path, made):
    """--add-parts per_dataset: every family page and the Overview (each dataset's summary strip) end with the
    dataset reports' own cards, keyed by dataset and task."""
    paths, _written, _read = made
    written = make_multi_dataset_reports([str(p) for p in paths], output_report_path=str(tmp_path),
                                         report_options=ReportOptions(add_parts=("per_dataset",)),
                                         build_missing=False, logger=lambda _line: None)
    report = EP.read_report(written["meg"])
    pages = {c.page for c in report.cards if c.id.startswith("pd-")}
    assert {"overview", "std", "ptp", "psd", "ecg", "eog", "muscle"} <= pages, pages
    strip = [c for c in report.cards if c.page == "overview" and c.id.startswith("pd-")]
    assert strip and all(c.part == "multi.overview.per_dataset" for c in strip)
    keys = {k["rec"] for c in report.cards if c.id.startswith("pd-") for k in c.keys if "rec" in k}
    assert {"ds_a|all", "ds_b|all"} <= keys and any(k.startswith("ds_a|rest") for k in keys), keys


def test_a_link_through_a_folder_link_never_names_the_real_path(tmp_path):
    """The report's folder reached through a link and a dataset's report through its real path (macOS's /tmp is
    /private/tmp): the link climbs only to their common folder; it climbed to / and named private/tmp."""
    from meg_qc.report.multi_overview import relative_link
    real = tmp_path / "real"
    (real / "ds" / "reports").mkdir(parents=True)
    (real / "multi").mkdir()
    (tmp_path / "linked").symlink_to(real)
    report = real / "ds" / "reports" / "desc-datasetReport_meg.html"
    report.write_text("x")
    assert relative_link(report, tmp_path / "linked" / "multi") == "../ds/reports/desc-datasetReport_meg.html"
    assert relative_link(tmp_path / "linked" / "ds" / "reports" / report.name, real / "multi") == (
        "../ds/reports/desc-datasetReport_meg.html")


def test_a_dataset_s_meegqc_folder_is_said_from_where_it_was_given(tmp_path, made):
    """The MEEGqc folder in About: from the folder holding the dataset, or the output folder given, as the paths were
    given (a dataset or output folder reached through a link keeps its name); never an absolute path."""
    from types import SimpleNamespace
    from meg_qc.report.multi_build import shown_folder
    paths, _written, _read = made
    real = paths[0].parent
    (tmp_path / "linked").symlink_to(real)
    place = SimpleNamespace(analysis=SimpleNamespace(root=str(tmp_path / "linked" / "ds_a" / "derivatives" / "MEEGqc")),
                            path=str(tmp_path / "linked" / "ds_a"), base=None)
    assert shown_folder(place) == "ds_a/derivatives/MEEGqc"
    out = SimpleNamespace(analysis=SimpleNamespace(root=str(tmp_path / "out" / "ds_a" / "derivatives" / "MEEGqc")),
                          path=str(real / "ds_a"), base=str(tmp_path / "out"))
    assert shown_folder(out) == "out/ds_a/derivatives/MEEGqc"
    elsewhere = SimpleNamespace(analysis=SimpleNamespace(root=str(tmp_path / "a" / "MEEGqc")), path=str(real / "ds_a"),
                                base=None)
    assert shown_folder(elsewhere) == "MEEGqc"


def test_a_page_without_values_says_why(made):
    """EEG has no head motion: its page says why, in the dataset report's words, and the menu marks it."""
    text = made[1]["eeg"].read_text(encoding="utf-8")
    assert "No recording of these datasets has continuous head localization: head motion was not computed." in \
        html.unescape(text)


def test_what_the_report_says_of_an_older_report_a_gqi_without_values_and_missing_references(tmp_path):
    """ds_b's report older than its calculation: its link says so, with the command that builds it again; ds_a's GQI
    attempt without a value: the datasets table names the attempt alone; a plugin's reference named by its label in
    the provenance; no recording with EOG: no EOG provenance card."""
    import os
    from meg_qc.report.dataset_build import make_dataset_reports
    paths = [tmp_path / "ds_a", tmp_path / "ds_b"]
    for p in paths:
        DA.analysis(p, gqi_attempts=1)
        make_dataset_reports(str(p))
    calc_b = paths[1] / "derivatives" / "MEEGqc" / "calculation" / "desc-DatasetRecordings_meg.tsv"
    later = calc_b.stat().st_mtime + 60
    os.utime(calc_b, (later, later))
    (gqi_a,) = (paths[0] / "derivatives" / "MEEGqc").rglob("desc-GlobalQualityIndexAttempt1_meg.tsv")
    table = pd.read_csv(gqi_a, sep="\t")
    table["GQI"] = np.nan
    table.to_csv(gqi_a, sep="\t", index=False)
    calc_a = paths[0] / "derivatives" / "MEEGqc" / "calculation" / "desc-DatasetRecordings_meg.tsv"
    rows = pd.read_csv(calc_a, sep="\t", dtype={"ecg_signal_source": str, "ecg_signal_source_label": str})
    rows.loc[rows.index[0], ["ecg_signal_source", "ecg_signal_source_label"]] = ["megnet", "MEGnet"]
    rows.to_csv(calc_a, sep="\t", index=False)
    for p in paths:
        for f in (p / "derivatives" / "MEEGqc" / "calculation").rglob("*desc-Summary_eeg.json"):
            summary = json.loads(f.read_text(encoding="utf-8"))
            summary["eog"] = None
            f.write_text(json.dumps(summary), encoding="utf-8")
    written = make_multi_dataset_reports([str(p) for p in paths], output_report_path=str(tmp_path / "multi"),
                                         build_missing=False, logger=lambda _line: None)
    meg, eeg = (EP.read_report(written[m]) for m in ("meg", "eeg"))
    assert ("(older than its calculation: build it again with <code>run-meegqc-plotting --inputdata ds_b "
            "--dataset-report</code>)") in meg.card("ov-datasets").html
    assert "<td>Attempt 1</td>" in meg.card("ov-datasets").html
    assert "MEGnet" in meg.card("ecg-prov").html
    assert not [c for c in eeg.cards if c.id == "eog-prov"]


# --------------------------------------------------------------------------- #
# 3.3c4: how each dataset's recordings were read, implausible amplitudes by dataset, recordings without a reference.
# Values from the stored SimpleMetrics read with json alone.
# --------------------------------------------------------------------------- #
def _simples(dataset: Path, modality: str) -> list:
    """A dataset's recordings' SimpleMetrics of ``modality``, read with json alone."""
    calc = dataset / "derivatives" / "MEEGqc" / "calculation"
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(calc.rglob(f"*_desc-SimpleMetrics_{modality}.json"))]


def _cells(card_html: str) -> list:
    """A table's rows as {header: the cell's text}."""
    def text(cell):
        return html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()
    header = [text(c) for c in re.findall(r"<th[^>]*>(.*?)</th>", card_html, re.S)]
    return [dict(zip(header, (text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S))))
            for row in re.findall(r"<tr>(.*?)</tr>", card_html, re.S) if "<td" in row]


@pytest.mark.parametrize("modality", ["meg", "eeg"])
def test_how_each_dataset_s_recordings_were_read(made, modality):
    """R1: About > The datasets counts, per dataset, the recordings whose channels the calculation typed, the
    projectors (in the file, applied), the head localization's signal and the implausible typical amplitudes."""
    paths, _written, reports = made
    rows = {r["Dataset"]: r for r in _cells(reports[modality].card("about-read").html)}
    assert sorted(rows) == sorted(p.name for p in paths)
    for p in paths:
        simples, row = _simples(p, modality), rows[p.name]
        n = len(simples)
        held = sum(1 for s in simples if s["PROJECTORS"]["in_file"])
        applied = sum(1 for s in simples if s["PROJECTORS"]["applied"])
        assert row["Projectors (SSP)"].startswith(f"in the file of {held} of {n} recordings, applied in {applied}"
                                                  if held or applied else f"none in the file of any of the {n}")
        bad = sum(1 for s in simples if any(v and v["plausible"] is False for k, v in s["AMPLITUDE_CHECK"].items()
                                            if k != "description"))
        assert row["Typical amplitudes"].startswith(f"outside what the sensors can record in {bad} of {n} recordings"
                                                    if bad else "within what the sensors can record")
        chpi = [s["CHPI"] for s in simples if s.get("CHPI")]
        removed = sum(1 for c in chpi if c["removed"])
        assert (row.get("Head localization (cHPI)") or "").startswith(
            f"removed before the quality metrics in {removed} of {len(chpi)} recordings" if chpi else "")
        typed = sum(1 for s in simples if modality == "eeg")   # the fixture types a channel of every EEG recording
        assert (row.get("Channels typed by the calculation") or "") == (f"in {typed} of {n} recordings" if typed else "")


def test_implausible_amplitudes_are_said_by_dataset(made):
    """R1: the multi-dataset report's pages of amplitudes say which datasets hold recordings whose typical amplitude
    is implausible, with how many and their stored values; never on its other pages or for the MEG."""
    paths, _written, reports = made
    text = "".join(reports["eeg"].texts.values())
    for page in reports["eeg"].pages:
        start = text.index(f'id="page-{page}"')
        body = text[start:text.find('<section class="page"', start + 10)]
        alerts = re.findall(r'<div class="alert" data-type="([^"]+)" role="note">(.*?)</div></div>', body)
        if page in ("overview", "findings", "std", "ptp", "drift", "psd", "ecg", "eog"):
            assert [t for t, _x in alerts] == ["eeg"], page
            said = html.unescape(alerts[0][1])
            assert f"Implausible EEG amplitudes in {len(paths)} of {len(paths)} datasets" in said
            for p in paths:
                typical = sorted({s["AMPLITUDE_CHECK"]["eeg"]["typical"] for s in _simples(p, "eeg")})
                n = len(_simples(p, "eeg"))
                assert f"{p.name}: {n} of {n} recordings ({typical[0]:g} V)" in said
        else:
            assert not alerts, page
    assert 'class="alerts"' not in "".join(reports["meg"].texts.values())


def test_the_provenance_counts_recordings_without_a_usable_reference():
    """R1: a dataset's recordings without a usable ECG reference have a column of their own ("No usable reference:
    not measured"), always last; their dataset report says why."""
    from types import SimpleNamespace

    from meg_qc.report.multi_about import UNMEASURED, _sources

    recs = [SimpleNamespace(summary={"ecg": {"x": 1}}, text=lambda c: "recorded" if c == "ecg_signal_source" else ""),
            SimpleNamespace(summary={"ecg": {}}, text=lambda c: ""), SimpleNamespace(summary={}, text=lambda c: "")]
    assert _sources(recs, "ecg") == {"recorded": 1, UNMEASURED: 2}


def test_a_type_ranked_against_no_reference_is_counted_by_dataset(meg, made):
    """R1 (C2's flat-type sentence): the multi-dataset report's EOG provenance counts, per dataset, the recordings with
    a type the calculation ranked none of (every channel flat at the blinks)."""
    paths = made[0]
    counts = {}
    for p in paths:
        n = 0
        for f in (p / "derivatives" / "MEEGqc" / "calculation").rglob("*_desc-SimpleMetrics_meg.json"):
            ranking = json.loads(f.read_text())["EOG"]["all_channels_ranked_by_EOG_contamination_level"]
            n += any(isinstance(v, str) and v for v in ranking.values())
        counts[p.name] = n
    said = html.unescape(meg.card("eog-prov").html)
    assert "Recordings with channels not ranked against the reference" in said
    assert all(f"{name}: {n}" in said for name, n in counts.items() if n) and any(counts.values())


def test_channels_not_ranked_are_counted_by_dataset(meg, made):
    """R1 (C3's not_ranked): the multi-dataset report's ECG provenance counts, per dataset, the recordings with
    channels the calculation did not rank against the ECG (flat at the heartbeats: ``not_ranked``)."""
    counts = {}
    for p in made[0]:
        n = 0
        for f in (p / "derivatives" / "MEEGqc" / "calculation").rglob("*_desc-SimpleMetrics_meg.json"):
            ranking = json.loads(f.read_text())["ECG"]["all_channels_ranked_by_ECG_contamination_level"]
            n += any(isinstance(v, dict) and v.get("not_ranked") for v in ranking.values())
        counts[p.name] = n
    said = html.unescape(meg.card("ecg-prov").html)
    assert any(counts.values()) and "Recordings with channels not ranked against the reference" in said
    assert all(f"{name}: {n}" in said for name, n in counts.items() if n)
