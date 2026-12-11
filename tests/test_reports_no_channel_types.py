"""The reports of a recording with none of the channel types ``[GENERAL] ch_types`` names, as the calculation writes
it since step C5 (tests/fixtures/no_types.py): every level says the calculation's sentences where the measure's
cards would be, never a figure, number or flag of a type it did not measure, never an empty card; and the EOG
record's ``eog_without_blinks`` said from the record. Synthetic: one dataset with an EEG recording and the MEG task
smt recording in that form and the MEG task rest run 2 without blinks on its EOG channels, one dataset as usual."""
from __future__ import annotations

import html
import importlib.util
import re
import sys
from pathlib import Path

import pytest

from meg_qc.outputs import path_for
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report.build import subject_reports
from meg_qc.report.dataset_build import make_dataset_reports
from meg_qc.report.multi_build import make_multi_dataset_reports
from meg_qc.report.pages_overview import NOTHING_MEASURED
from meg_qc.report.reading import measured

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FIXTURES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


NT = _load("no_types")
EP = _load("explained_pages")
SA = NT._subject_analysis()
EEG, SMT, BLINKLESS = SA.EEG[0], SA.MEG[2], SA.MEG[1]
SENTENCES = {"std": NT.not_measured("STD"), "ptp": NT.not_measured("PTP_MANUAL"), "psd": NT.not_measured("PSD"),
             "drift": NT.not_measured("DRIFT"), "muscle": NT.not_measured("MUSCLE")}
BLINKS = "No recorded EOG channel carries blinks: the peaks found on each are not blinks"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """ds_b with the recordings of none of the types and the one without blinks, its subject, dataset and the
    multi-dataset reports beside ds_a's, as their pages hold them."""
    root = tmp_path_factory.mktemp("no_types")
    b = NT.analysis(root / "ds_b", none_of=(EEG, SMT), blinkless_ones=(BLINKLESS,), gqi_attempts=1)
    NT.analysis(root / "ds_a", gqi_attempts=1)
    NT.analysis(root / "ds_c", none_of=(EEG,), gqi_attempts=1)
    subject_reports("01", b, "ds_b", ReportOptions(), ["meg", "eeg"])
    datasets = make_dataset_reports(str(root / "ds_b"))
    multi = make_multi_dataset_reports([str(root / "ds_a"), str(root / "ds_b")], logger=lambda _line: None)
    # two datasets whose EEG recordings have none of the types: the EEG report across them measured nothing
    none = make_multi_dataset_reports([str(root / "ds_b"), str(root / "ds_c")], logger=lambda _line: None)
    subject = {m: EP.read_report(path_for(b, "subject_report", subject="01", modality=m)) for m in ("meg", "eeg")}
    return {"subject": subject, "dataset": {m: EP.read_report(p) for m, p in datasets.items()},
            "multi": {m: EP.read_report(p) for m, p in multi.items()}, "multi_none": EP.read_report(none["eeg"])}


def _text(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def _page(report, page: str) -> str:
    """A page's whole text (its cards and the sentence of a page without data)."""
    text = "".join(report.texts.values())
    start = text.find(f'id="page-{page}"')
    end = text.find('<section class="page"', start + 10)
    return _text(text[start:end if end > 0 else None])


def _cards(report, page: str):
    return [c for c in report.cards if c.page == page]


@pytest.mark.parametrize("block, expected", [
    ({"units": "uV", "n_channels": 8, "std_n_epochs": 1, "metrics": ["std", "ptp"], "std_median": None}, False),
    ({"n_channels": 8, "std_median": float("nan"), "mains_ratio": None}, False),
    ({"n_channels": 8, "std_median": 2e-6}, True), ({"ecg_mean_abs_corr": 0.0}, True), (None, False), ({}, False),
])
def test_a_type_is_measured_when_its_summary_holds_a_measured_number(block, expected):
    assert measured(block) is expected


def test_no_report_shows_a_type_it_did_not_measure_nor_an_empty_card(made):
    """Every page has a card or says why it has none; no card is empty; the EEG subject and dataset reports, whose one
    recording has none of the types, have no channel switch and nothing of a type (no key of a card is a type's)."""
    reports = [(level, modality, report) for level, by in made.items() if level != "multi_none"
               for modality, report in by.items()] + [("multi", "eeg without values", made["multi_none"])]
    for level, modality, report in reports:
        for page in report.pages:
            cards = _cards(report, page)
            assert cards or 'class="absent"' in "".join(report.texts.values()).split(f'id="page-{page}"')[1][:4000], \
                (level, modality, page)
            assert all(c.keys for c in cards), (level, modality, page)
    for eeg in (made["subject"]["eeg"], made["dataset"]["eeg"], made["multi_none"]):
        assert "type" not in [s["id"] for s in eeg.meta["switches"]], eeg.meta.get("kind")
        assert [k for c in eeg.cards for k in c.keys if k.get("type")] == [], eeg.meta.get("kind")
    assert "type" in [s["id"] for s in made["subject"]["meg"].meta["switches"]], "the measured types keep theirs"


def test_the_subject_report_says_the_calculation_s_sentences_where_the_cards_would_be(made):
    """A subject whose one EEG recording has none of the types: each measure's page holds the calculation's note and
    nothing of a type; Muscle says why it has no data, What to look at that nothing was measured; the EOG
    reference card says no channel is ranked against it; the GQI says "not measured", never "None"."""
    eeg = made["subject"]["eeg"]
    for page in ("std", "ptp", "psd", "drift"):
        assert [c.id for c in _cards(eeg, page)] == [f"{page}-note"], page
        assert SENTENCES[page] in _text(_cards(eeg, page)[0].html)
    assert SENTENCES["muscle"] in _page(eeg, "muscle") and not _cards(eeg, "muscle")
    assert _text(NOTHING_MEASURED) in _page(eeg, "findings") and not _cards(eeg, "findings")
    assert NT.not_ranked("EOG") in _text(eeg.card("eog-info").html)
    assert {c.id for c in _cards(eeg, "eog")} == {"eog-info", "eog-mean", "eog-ref"}
    table = _text(eeg.card("gqi-table").html)
    assert "not measured" in table and " None " not in f" {table} "
    assert eeg.meta["recordings"][0]["types"] == []


def test_what_to_look_at_says_there_is_nothing_to_rank_at_every_level(made):
    """Without a channel measured the What to look at page of every level says so (never hidden from the menu, never
    an empty card)."""
    from meg_qc.report import dataset_findings, multi_overview

    for report, words in ((made["subject"]["eeg"], NOTHING_MEASURED),
                          (made["dataset"]["eeg"], dataset_findings.NOTHING_MEASURED),
                          (made["multi_none"], multi_overview.NOTHING_MEASURED)):
        assert "findings" in report.pages and not _cards(report, "findings")
        assert _text(words) in _page(report, "findings")
    assert _cards(made["multi"]["eeg"], "findings"), "a dataset with values: its recordings pooled as before"


def test_a_mixed_subject_shows_the_others_and_says_it_for_that_recording(made):
    meg = made["subject"]["meg"]
    keys = {r["key"]: r["types"] for r in meg.meta["recordings"]}
    smt = next(k for k in keys if "smt" in k)
    assert keys[smt] == [] and all(t for k, t in keys.items() if k != smt)
    for page in ("std", "ptp", "psd"):
        note = meg.card(f"{page}-note")
        assert SENTENCES[page] in _text(note.html)
        assert [k for c in _cards(meg, page) if c.id != f"{page}-note" for k in c.keys if k.get("rec") == smt] == []
    assert NT.not_ranked("ECG") in _text(meg.card("ecg-info").html)


def test_the_dataset_report_says_why_a_page_has_no_data_and_names_the_recordings_without_values(made):
    eeg, meg = made["dataset"]["eeg"], made["dataset"]["meg"]
    for page in ("std", "ptp", "psd", "muscle"):
        said = _page(eeg, page)
        assert not _cards(eeg, page) and "What the calculation noted:" in said and SENTENCES[page] in said, page
    assert NT.not_ranked("ECG") in _page(eeg, "ecg")
    label = "sub-01, task smt"
    for family in ("std", "ptp", "psd", "muscle"):
        card = _text(meg.card(f"{family}-unmeasured").html)
        assert label in card and SENTENCES[family] in card, family
        assert meg.card(f"{family}-unmeasured").part == f"dataset.{family}.distribution"
    ecg = _text(meg.card("ecg-unmeasured").html)
    assert label in ecg and NT.not_ranked("ECG") in ecg
    assert "rest" not in ecg.split("What")[0], "a recording with values is not listed"


def test_the_multi_dataset_report_names_each_dataset_s_recordings_without_values(made):
    for modality, recording in (("meg", "task smt"), ("eeg", "task oddball")):
        report = made["multi"][modality]
        for family in ("std", "ptp", "psd", "muscle"):
            card = _text(report.card(f"{family}-unmeasured").html)
            assert f"ds_b: sub-01, {recording}" in card and SENTENCES[family] in card, (modality, family)
            assert "ds_a" not in card
    assert "ds_b: sub-01, task smt" in _text(made["multi"]["meg"].card("ecg-unmeasured").html)


def test_no_blinks_on_the_eog_channels_is_said_from_the_record_at_every_level(made):
    """The record's code ``eog_without_blinks``, the notes not saying it: the subject's EOG reference card, the
    dataset's provenance (the recordings with a reference whose recorded channels carry none), the multi-dataset
    provenance counted by dataset."""
    meg = made["subject"]["meg"]
    info = meg.card("eog-info")
    assert BLINKS in _text(info.html) and _text(info.html).count(BLINKS) == 1
    prov = _text(made["dataset"]["meg"].card("eog-prov").html)
    assert "The recorded EOG channels of 1 recording" in prov and BLINKS in prov and "task rest, run 2" in prov
    multi = _text(made["multi"]["meg"].card("eog-prov").html)
    assert "Recordings where no recorded EOG channel carries blinks, by dataset" in multi and "ds_b: 1" in multi


def test_no_report_code_holds_the_no_epochs_note_s_old_words():
    """C5 reworded the note of a recording that could not be epoched (ReportStrings INITIAL_INFO and STIMULUS): no
    report code matches its old words (the reports show the calculation's notes as they are)."""
    old = ("setting the stimulus channel explicitly", "in the config file", "config file")
    sources = [p for folder in ("meg_qc/report", "meg_qc/plotting") for p in (REPO / folder).rglob("*.py")]
    sources += [p for p in (REPO / "meg_qc").glob("*.py") if p.name.startswith(("summaries", "summary_"))]
    found = [f"{p.relative_to(REPO)}: {w}" for p in sources for w in old if w in p.read_text(encoding="utf-8")]
    assert sources and found == []


def test_a_recording_whose_summary_names_no_type_has_its_channel_table_s_types():
    """Outputs whose Summary has no channel types block: the types of the channel table, in the reports' order."""
    from types import SimpleNamespace

    import pandas as pd

    from meg_qc.report.reading import RecordingData

    def types(summary, kinds):
        return RecordingData.types.fget(SimpleNamespace(summary=summary, channels=pd.DataFrame({"type": kinds})))
    assert types({}, ["eeg", "mag", "grad", "mag"]) == ["mag", "grad", "eeg"]
    assert types({}, []) == []
    assert types({"channel_types": {"mag": {"n_channels": 2}}}, ["mag"]) == [], "a Summary names it, unmeasured"


def test_a_metric_log_that_cannot_be_written_is_said_and_the_report_kept(monkeypatch, capsys):
    from meg_qc.report import build

    def refused(*_a, **_k):
        raise PermissionError("read-only folder")
    monkeypatch.setattr(build, "write", refused)
    build.write_metric_log(object(), "01", ["eeg"], [], False, True)
    out = capsys.readouterr().out
    assert out.count("Could not write the metric log of sub-01: read-only folder") == 2   # the JSON and the text
