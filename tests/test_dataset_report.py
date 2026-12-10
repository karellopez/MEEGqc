"""The dataset report (M3.3c2: meg_qc.report.dataset, QA and QC in one), built from a synthetic analysis of two
subjects holding a file of every kind it draws and two GQI attempts (tests/fixtures/dataset_analysis.py): what it
writes and where (one report per dataset and modality, no QC attempt page), its pages and switches (task, channel
type, GQI attempt; --attempt and --input_tsv choose the attempt it opens on), every figure explained, the values it
draws read back from the page and compared with the files they come from (tests/fixtures/dataset_values.py, pandas
and json alone), the QC tagged so the QC switch hides it, the parts a selection builds, its two forms and its detail
options, and the commands that build it."""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meg_qc.outputs import path_for, scan, select
from meg_qc.plotting.explanations import EXPLANATIONS
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report import parts as PARTS
from meg_qc.report.dataset_build import make_dataset_reports
from meg_qc.report.figures.common import decoded

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, FIXTURES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DA = _load("dataset_analysis")
EP = _load("explained_pages")
DV = _load("dataset_values")


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The analysis, the reports written, and both reports as their pages hold them."""
    dataset = tmp_path_factory.mktemp("dataset") / "ds"
    analysis = DA.analysis(dataset)
    paths = make_dataset_reports(str(dataset))
    return analysis, paths, {m: EP.read_report(p) for m, p in paths.items()}


@pytest.fixture(scope="module")
def meg(made):
    return made[2]["meg"]


def _built(tmp_path, options: ReportOptions = ReportOptions(), **kwargs):
    """The MEG report of a fresh analysis built with ``options`` (and the builder's other arguments), as its pages
    hold it; the analysis and the path written."""
    analysis = DA.analysis(tmp_path / "ds")
    path = make_dataset_reports(str(tmp_path / "ds"), report_options=options, **kwargs)["meg"]
    return analysis, EP.read_report(path.parent if path.name == "index.html" else path), path


def _visible(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", re.sub(r"<script\b.*?</script>|<style\b.*?</style>", "", text, flags=re.S))


# --------------------------------------------------------------------------- #
# What it writes, its pages and switches
# --------------------------------------------------------------------------- #
def test_one_report_per_dataset_and_modality_at_its_name_of_decision_16(made):
    analysis, paths, _reports = made
    assert sorted(paths) == ["eeg", "meg"]
    for modality, path in paths.items():
        assert path == path_for(analysis, "dataset_qa_report", modality=modality)
        assert path.name == f"desc-datasetReport_{modality}.html" and path.is_file()
    inventory = scan(analysis)
    assert len(select(inventory, "dataset_qa_report")) == 2
    assert select(inventory, "dataset_qc_report") == [], "no page per GQI attempt: every attempt is in the report"


def test_the_pages_are_in_the_menu_s_order_about_first(made):
    for report in made[2].values():
        assert report.pages == ["about", "overview", "findings", "std", "ptp", "drift", "psd", "ecg", "eog", "muscle",
                                "head", "gqi"]
        page = next(iter(report.texts.values()))
        menu = page[page.index('<nav class="menu"'):page.index("</nav>", page.index('<nav class="menu"'))]
        assert menu.index("About this report") < menu.index("Overview") < menu.index("What to look at") \
            < menu.index("Quality index")
        assert "Dataset report" in page and "data:image/png;base64," in page


def test_the_switches_hold_what_the_recordings_have(made):
    meg, eeg = made[2]["meg"].meta, made[2]["eeg"].meta
    by_id = {s["id"]: s for s in meg["switches"]}
    assert list(by_id) == ["task", "type", "attempt"], "no recording switch: the dataset's recordings are together"
    assert by_id["task"]["options"] == [["rest", "rest"], ["smt", "smt"], ["all", "All tasks"]]
    assert by_id["type"]["options"] == [["mag", "MAG"], ["grad", "GRAD"], ["both", "MAG and GRAD"]]
    assert by_id["attempt"]["options"] == [["1", "Attempt 1"], ["2", "Attempt 2"]] and meg["default_attempt"] == "2"
    eeg_by_id = {s["id"]: s for s in eeg["switches"]}
    assert eeg_by_id["task"]["options"] == [["oddball", "oddball"]], "All tasks only with two tasks or more"
    assert eeg_by_id["type"]["options"] == [["eeg", "EEG"]]
    assert meg["about"] == "ds (MEG, TRIUX): 5 recordings of 2 subjects"
    assert eeg["about"] == "ds (EEG): 2 recordings of 2 subjects"
    assert meg["kind"] == "dataset"


def test_the_attempt_it_opens_on_is_the_one_asked_for(tmp_path):
    """--attempt and --input_tsv choose the GQI attempt the report opens on (every attempt is in it); one that is
    not found is an error naming those that are."""
    analysis, report, _path = _built(tmp_path / "a", attempt=1)
    assert report.meta["default_attempt"] == "1" and report.meta["attempts"] == ["1", "2"]
    (first,) = [f for f in select(scan(analysis), "gqi_table") if f.param("attempt") == "1"
                and f.param("modality") == "meg"]
    path = make_dataset_reports(str(tmp_path / "a" / "ds"), input_tsv=str(first.path))["meg"]
    meta = EP.read_report(path).meta
    assert meta["default_attempt"] == "1" and meta["attempts"] == ["1", "2"], "the analysis's own table: no copy"
    with pytest.raises(FileNotFoundError, match="GQI attempt 7 not found; the attempts found: 1, 2"):
        make_dataset_reports(str(tmp_path / "a" / "ds"), attempt=7)
    with pytest.raises(FileNotFoundError, match="Input TSV does not exist"):
        make_dataset_reports(str(tmp_path / "a" / "ds"), input_tsv=str(tmp_path / "none.tsv"))


def test_every_figure_has_its_explanation_and_every_explanation_a_figure(made):
    _analysis, paths, reports = made
    assert EP.assert_explained(paths.values()) > 150
    drawn = {c.help for r in reports.values() for c in r.cards if c.help}
    dataset_level = {e.id for e in EXPLANATIONS.values() if "dataset" in e.levels}
    assert drawn <= dataset_level
    assert dataset_level - drawn == set(), sorted(dataset_level - drawn)


def test_every_part_of_the_dataset_level_is_drawn_by_a_card(made):
    built = {c.part for r in made[2].values() for c in r.cards}
    dataset_parts = {p.id for p in PARTS.PARTS if p.level == "dataset" and p.default}
    assert dataset_parts - built == set(), sorted(dataset_parts - built)


def test_no_text_is_cut_no_placeholder_shown_and_every_page_is_ascii(made):
    analysis = made[0]
    for report in made[2].values():
        for text in report.texts.values():
            visible = _visible(text)
            assert "…" not in visible and "..." not in visible.replace("[,SELECTOR...]", "")
            for word in ("TODO", "Lorem", "placeholder", "Coming soon", "Loading"):
                assert word not in visible, word
            assert "—" not in visible and "–" not in visible, "no em or en dash"
            assert text.isascii()
            assert str(analysis.root) not in text and str(Path.home()) not in text


# --------------------------------------------------------------------------- #
# The values it draws, read back from the page
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("modality", ["meg", "eeg"])
def test_every_value_drawn_is_the_files(made, modality):
    """Distributions (recordings, channels, epochs), what the thresholds flag (and the GQI tables' copies), the GQI,
    the channel x epoch maps, the maps, the muscle envelope and the drift (R9), read back from the page and compared
    with the calculation's files read with pandas and json alone."""
    analysis, paths, _reports = made
    result = DV.check(paths[modality], analysis.root, modality)
    assert result["failures"] == []
    for what in ("distribution group", "flag equals the GQI table's", "GQI values", "channel x epoch map",
                 "map values", "muscle envelope", "drift map values"):
        assert result["checks"].get(what, 0) > 0, what
    assert result["n_checks"] > (250 if modality == "meg" else 60)


def test_mag_and_grad_shows_both_types_side_by_side_never_pooled(meg):
    """A family's distribution has one key per MEG type (its values in its own unit, checked against the files
    above) and none of the two pooled: with "MAG and GRAD" chosen the page shows the two keys side by side."""
    for family in ("std", "ptp", "psd", "ecg", "eog"):
        assert [k.get("type") for k in meg.card(f"{family}-dist").keys] == ["mag", "grad"], family
    script = (Path(__file__).resolve().parents[1] / "meg_qc" / "report" / "assets" / "page.js").read_text()
    assert '(et === "both" ? (hasBoth ? t === "both" : (t === "mag" || t === "grad")) : t === et)' in script


def test_the_gqi_of_each_attempt_is_its_table(made, meg):
    """Each attempt's GQI figure draws its own table's GQI values, recording by recording."""
    analysis = made[0]
    tables = {f.param("attempt"): f for f in select(scan(analysis), "gqi_table") if f.param("modality") == "meg"}
    for key in meg.card("gqi-dist").keys:
        sids = re.findall(r'data-spec="(\d+)"', meg.card("gqi-dist").html.split(f'data-attempt="{key["attempt"]}"')[1]
                          .split('<div class="key"')[0])
        spec = meg.resolved(sids[0])
        (gqi,) = [st for st in spec["sets"] if st["label"].startswith("GQI")]
        drawn = np.sort(np.concatenate([decoded(g["values"]) for g in gqi["groups"] if g["label"] != "All tasks"]))
        want = np.sort(pd.read_csv(tables[key["attempt"]].path, sep="\t")["GQI"].to_numpy(float))
        np.testing.assert_allclose(drawn, want, err_msg=key["attempt"])


def test_every_recording_s_gqi_shows_its_band_as_a_dot_the_page_draws(meg):
    """The Quality index table gives each GQI its band's color as a dot beside the number and the word, and the
    page's style sheet draws that dot (it had no rule, so only the word showed)."""
    from meg_qc.report.page import ASSETS

    cards = "".join(c.html for c in meg.cards)
    dots = re.findall(r"<span class='gqi-dot' style='background:(#[0-9A-Fa-f]{6})'></span>", cards)
    assert dots, "a dot per recording's GQI"
    rule = re.search(r"\.gqi-dot \{([^}]*)\}", (ASSETS / "report.css").read_text())
    assert rule and "width" in rule.group(1) and "height" in rule.group(1) and "border-radius" in rule.group(1)


def test_every_color_a_recording_takes_is_one_its_key_names(meg):
    """A distribution's dots are drawn in their group's color (the page's dotTrace; no subject color the legend
    did not name), a fingerprint's points in their task's color with its symbol, which the legend names: no spec
    carries a color of its own for a dot or a point."""
    from meg_qc.report.figures.groups import SYMBOLS, task_color

    dists = fps = 0
    for sid in meg.specs:
        spec = meg.resolved(sid)
        if spec.get("t") == "dist":
            for st in spec["sets"]:
                for g in st["groups"]:
                    assert set(g.get("dots", {"y": 0, "text": 0})) == {"y", "text"}, sid
                    dists += "dots" in g
        if spec.get("kind") == "Scatter" and spec["layout"].get("legend", {}).get("title", {}).get("text") == "Task":
            for i, tr in enumerate(spec["data"]):
                assert tr["marker"]["color"] == task_color(i) and tr["marker"]["symbol"] == SYMBOLS[i], sid
                assert "colorscale" not in tr["marker"], sid
            fps += 1
    assert dists and fps


def test_the_overview_s_first_row_is_in_short_then_the_gqi_beside_the_key_numbers(meg):
    """D1: "In short" (a few sentences) beside the GQI card (its figure) left most of its half of the row empty; it
    has the row to itself, the GQI and the key numbers (cards of about one height) share the next."""
    widths = {c: re.match(r'<article [^>]*data-w="(\w+)"', meg.card(c).html).group(1) for c in ("ov-short", "ov-gqi", "ov-facts")}
    assert widths == {"ov-short": "full", "ov-gqi": "half", "ov-facts": "half"}
    order = [c.id for c in meg.cards if c.page == "overview"][:3]
    assert order == ["ov-short", "ov-gqi", "ov-facts"]


def test_a_violin_opens_as_a_box_when_a_task_has_too_few_recordings_for_a_density():
    """D2: with two recordings per task every "one dot per recording" card opened as a violin, a density drawn from
    two values; a figure asked for as a violin opens as a box (its dots on it) when a task's group holds fewer than
    MIN_DENSITY values, the violin a button away, and the card's text says so."""
    from meg_qc.report.figures.groups import FORMS, MIN_DENSITY, distribution

    def made(n_rest: int, n_task: int):
        rng = np.random.default_rng(1)
        st = {"label": "STD", "axis": "STD (fT)", "groups": {"rest": rng.normal(size=n_rest), "task": rng.normal(size=n_task)}}
        return distribution([st], ["rest", "task"], form="violin")

    assert made(40, 2)["form"] == "box" and made(40, MIN_DENSITY - 1)["form"] == "box"
    assert made(40, MIN_DENSITY)["form"] == "violin" and made(MIN_DENSITY, 40)["form"] == "violin"
    assert "violin" in [f for f, _ in FORMS], "still offered"
    assert f"fewer than {MIN_DENSITY} recordings" in " ".join(EXPLANATIONS["dataset_summary_strip"].read.split())


# --------------------------------------------------------------------------- #
# QA and QC in one
# --------------------------------------------------------------------------- #
def test_every_qc_mark_is_tagged_and_listed_so_the_switch_hides_it(meg):
    for sid, spec in meg.specs.items():
        qc = spec.get("qc", {"traces": [], "shapes": [], "annotations": []})
        tagged = [i for i, t in enumerate(spec.get("data", [])) if t.get("meta") == "qc"]
        assert tagged == qc["traces"], sid
        for what in ("shapes", "annotations"):
            named = [i for i, x in enumerate(spec.get("layout", {}).get(what, [])) if x.get("name") == "qc"]
            assert named == qc[what], (sid, what)


def test_the_qc_cards_are_the_flag_and_gqi_parts_and_their_views_are_tagged(meg):
    for card in meg.cards:
        assert card.qc == PARTS.BY_ID[card.part].qc, card.id
    assert {c.id for c in meg.cards if c.qc} >= {"std-flags", "ptp-flags", "psd-flags", "ecg-flags", "eog-flags",
                                                 "muscle-flags", "head-flags", "ov-gqi", "gqi-dist", "gqi-table"}
    # a QA card's QC view (what the thresholds flag, beside the measure) is tagged too
    tagged_views = [c.id for c in meg.cards if not c.qc and re.search(r'<button[^>]*data-view="[^"]+" data-qc="1"',
                                                                         c.html)]
    assert "fd-ranking" in tagged_views or "fd-map" in tagged_views, tagged_views


def test_the_flags_are_the_gqi_s_counts():
    """What the thresholds flag, read from a recording's SimpleMetrics as the GQI reads it: the stored percent of
    noisy and flat channels, the epochs marked over the epochs listed (the stored totals when there), the noise
    peaks' shares summed, the channels above the correlation threshold."""
    from meg_qc.report.dataset_reading import flags_of

    details = [{"epoch": k, "epoch_too_noisy": k in (1, 2), "epoch_too_flat": k == 3} for k in range(8)]
    simple = {"STD": {"STD_all_time_series": {"mag": {"percent_of_noisy_ch": 12.5, "percent_of_flat_ch": 0.0}},
                      "STD_epoch": {"mag": {"details": details}}},
              "PTP_MANUAL": {"ptp_manual_epoch": {"mag": {"details": details, "total_num_noisy_ep": 4}}}}
    flags = flags_of(simple, "mag", 0.8, {"muscle": {"channel_type": "mag", "n_events": 6, "seconds": 120.0}})
    assert flags["std_noisy_ch"] == 12.5 and flags["std_flat_ch"] == 0.0
    assert flags["std_noisy_ep"] == 25.0 and flags["std_flat_ep"] == 12.5
    assert flags["ptp_noisy_ep"] == 50.0, "the stored total wins"
    assert np.isnan(flags["ptp_noisy_ch"]) and np.isnan(flags["psd_noise"]) and np.isnan(flags["head_fd"])
    assert flags["muscle_events"] == 6 and flags["muscle_rate"] == 3.0
    assert np.isnan(flags_of(simple, "grad", 0.8, {"muscle": {"channel_type": "mag", "n_events": 6,
                                                              "seconds": 120.0}})["muscle_events"])


# --------------------------------------------------------------------------- #
# The parts a selection builds
# --------------------------------------------------------------------------- #
def test_parts_build_only_what_they_select_and_the_page_says_so(tmp_path):
    _analysis, report, _path = _built(tmp_path, ReportOptions(parts=("std",)))
    assert report.pages == ["about", "std"]
    assert {c.part for c in report.cards} <= {p.id for p in PARTS.PARTS if p.id.startswith("dataset.std.")} | {
        "dataset.about.information"}
    text = next(iter(report.texts.values()))
    assert "This report holds only the parts --parts std gives: it leaves out the pages" in text


def test_a_skipped_part_is_not_built(tmp_path):
    _analysis, report, _path = _built(tmp_path, ReportOptions(skip_parts=("dataset.std.map", "gqi")))
    built = {c.part for c in report.cards}
    assert "dataset.std.map" not in built and "dataset.std.distribution" in built
    assert "gqi" not in report.pages and not any(p.startswith("dataset.gqi.") for p in built)


def test_a_selection_that_leaves_the_dataset_report_nothing_is_refused(tmp_path):
    with pytest.raises(ValueError, match="--list-parts"):
        make_dataset_reports(str(tmp_path / "ds"), report_options=ReportOptions(parts=("subject.std",)))


def test_the_selected_parts_are_the_definition_s():
    assert PARTS.selected("dataset") == frozenset(p.id for p in PARTS.PARTS if p.level == "dataset" and p.default)
    only = PARTS.selected("dataset", PARTS.Selection(("psd.map",)))
    assert only == {"dataset.psd.map"} | {p.id for p in PARTS.PARTS if p.level == "dataset" and p.required}


# --------------------------------------------------------------------------- #
# Its forms, its detail and how it was built
# --------------------------------------------------------------------------- #
def test_the_folder_form_holds_the_same_report_one_page_per_file(tmp_path, meg):
    from meg_qc.outputs.split_reports import is_split_folder
    from meg_qc.report.page import asset_names

    _analysis, report, path = _built(tmp_path, ReportOptions(split_output=True))
    folder = path.parent
    assert path.name == "index.html" and is_split_folder(folder) and not folder.with_suffix(".html").exists()
    names = {p.name for p in folder.iterdir()}
    css, js = asset_names()
    pages = {"index.html"} | {f"{k:02d}-{p}.html" for k, p in enumerate([p for p in meg.pages if p != "overview"], 1)}
    assert {n for n in names if n.endswith(".html")} == pages and {css, js} <= names
    assert set(report.pages) == set(meg.pages)
    assert {c.id for c in report.cards} == {c.id for c in meg.cards}
    for name, text in report.texts.items():
        own = set(re.findall(r'data-spec="(\d+)"', text))
        held = set(re.findall(r'<script type="application/json" id="s-(\d+)">', text))
        assert own == held, name


def test_the_detail_options_store_what_they_say(tmp_path, meg):
    cems = [s for s in meg.specs.values() if s.get("t") == "cem"]
    assert cems and all(v["z"]["dtype"] == "f8" for s in cems for v in s["variants"] if "z" in v)
    _analysis, small, _path = _built(tmp_path, ReportOptions(heatmap_float32=True))
    cems = [s for s in small.specs.values() if s.get("t") == "cem"]
    assert cems and all(v["z"]["dtype"] == "f4" for s in cems for v in s["variants"] if "z" in v)


def test_about_states_the_filters_the_drift_and_the_eeg_reference_over_the_recordings(made):
    """R9, R10: the filters by kind of measure, how many recordings have drift and why the others have none, and for
    EEG the reference applied and recorded, counted over the recordings."""
    meg, eeg = (_visible(made[2][m].card("about-dataset").html).replace("&#x27;", "'") for m in ("meg", "eeg"))
    assert "Amplitude band (STD, PtP and their epochs)" in meg and "Spectral high-pass" in meg
    assert "measured in 4 of 5 recordings. Drift not measured: the recording is 24.0 s long" in meg
    assert "(30 s) (1 recording)" in meg and "EEG reference applied" not in meg
    assert "robust_average (set: robust_average) in 2 of 2 recordings" in eeg
    assert "FCz (2 recordings)" in eeg and "measured in 2 of 2 recordings" in eeg


def test_the_report_information_says_how_it_was_built(meg):
    info = _visible(meg.card("about-info").html)
    for words in ("Built", "by MEEGqc", "Report command", "--dataset-report"):
        assert words in info, words
    options = _visible(meg.card("about-options").html)
    assert "full: every heatmap value in 64-bit floats" in options and "every part" in options
    assert "--attempt" in options and "--input_tsv" in options


def test_the_dispatch_builds_one_report_per_dataset(tmp_path, monkeypatch):
    """--dataset-report (decision 16) builds the one dataset report, with the attempt and the table asked for; so does
    --all-reports. The flags of 1.1.2 and 1.2.0 stop the command with their replacement (test_report_modes.py)."""
    import meg_qc.test as cli

    calls = []
    monkeypatch.setattr("meg_qc.report.dataset_build.make_dataset_reports",
                        lambda ds, **kw: calls.append((ds, kw["attempt"], kw["input_tsv"])) or {})
    monkeypatch.setattr("meg_qc.report.build.make_subject_reports", lambda ds, **kw: [])
    DA.analysis(tmp_path / "ds", gqi_attempts=1)
    for flags in ({"dataset_report": True}, {"all_reports": True}):
        calls.clear()
        cli.run_plotting_dispatch([str(tmp_path / "ds")], attempt=1, logger=lambda *_: None, **flags)
        assert calls == [(str(tmp_path / "ds"), 1, None)], flags


def test_a_gqi_table_s_names_are_read_as_written(tmp_path):
    """A GQI table's subject, session and task as written: ds007338's sessions are "01", which read as a number
    became 1 and matched no recording."""
    from meg_qc.report.dataset_reading import _gqi_key, _gqi_table

    path = tmp_path / "desc-GlobalQualityIndexAttempt1_eeg.tsv"
    path.write_text("subject\tsession\ttask\tGQI\nsub-01\t01\trest (run-02)\t80.5\n", encoding="utf-8")
    (row,) = _gqi_table(path).to_dict("records")
    assert _gqi_key(row) == ("01", "01", "rest", "02") and row["GQI"] == 80.5
