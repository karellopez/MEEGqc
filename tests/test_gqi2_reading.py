"""GQI 2 as the reports read it (meg_qc.gqi2_reading), on an analysis folder
written as a calculation and two GQI commands write it: every value the
reading returns equals the file's, read here with json and pandas alone;
which GQI each attempt shows; every absence said (a recording computed before
GQI 2, an attempt made before GQI 2, an attempt not there, a modality an
attempt has no table of, a torn file); and what a comparison of datasets may
compare."""
from __future__ import annotations

import configparser
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from meg_qc import gqi2_reading as R
from meg_qc.calculation.gqi2 import attempt as gqi2_attempt
from meg_qc.calculation.gqi2 import definitions as D
from meg_qc.calculation.settings_reading import gqi2_settings
from meg_qc.outputs import Analysis, Recording, scan, write

_spec = importlib.util.spec_from_file_location("family_records", Path(__file__).parent / "fixtures" /
                                               "family_records.py")
records = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(records)


def _recording(subject: str, modality: str = "meg") -> Recording:
    return Recording((("sub", subject), ("task", "rest")), modality)


def _settings(text: str = "") -> dict:
    parser = configparser.ConfigParser()
    parser.read_string("[GlobalQualityIndex]\n" + text)
    return gqi2_settings(parser["GlobalQualityIndex"])


def _attempt_settings(analysis: Analysis, attempt: int, text: str) -> None:
    cfg = configparser.ConfigParser()
    cfg.read_string("[GlobalQualityIndex]\ncompute_gqi = True\n" + text)
    write(analysis, "gqi_settings", cfg, attempt=attempt)


@pytest.fixture
def folder(tmp_path):
    """sub-01 and sub-02 (MEG) and sub-03 (EEG) with family measures, sub-04 (MEG) without (computed before GQI
    2); attempt 1 made before GQI 2 (its settings name no version), attempt 2 GQI 2 shown (version = 2, the
    standard GQI 2), attempt 3 a custom GQI 2 beside the standard (version = 1)."""
    root = tmp_path / "ds" / "derivatives" / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path / "ds")
    for subject, modality, share in (("01", "meg", 2.0), ("02", "meg", 25.0), ("03", "eeg", 0.0)):
        write(analysis, "family_measures", records.record(modality, share), recording=_recording(subject, modality))
    write(analysis, "simple_metrics", {"STD": {}}, recording=_recording("04"))
    write(analysis, "gqi_table", pd.DataFrame({"subject": ["sub-01"], "GQI": [80.0]}), attempt=1, modality="meg")
    _attempt_settings(analysis, 1, "")
    _attempt_settings(analysis, 2, "version = 2\nmissing = typical\nweight_channels = 1\nbad_ch_weight = 35\n")
    gqi2_attempt.write_attempt(analysis, scan(analysis), 2, _settings("version = 2"))
    custom = "version = 1\nweight_channels = 3\nbad_cardiac = 10\nexclude_synthetic_references = True\n"
    _attempt_settings(analysis, 3, custom)
    gqi2_attempt.write_attempt(analysis, scan(analysis), 3, _settings(custom))
    return analysis


def _json(analysis: Analysis, pattern: str) -> dict:
    found = sorted(analysis.root.rglob(pattern))
    assert len(found) == 1, found
    return json.loads(found[0].read_text(encoding="utf-8"))


def test_a_recording_s_family_measures_are_its_record(folder):
    inventory = scan(folder)
    measures = R.family_measures(inventory, _recording("02"))
    record = _json(folder, "sub-02_task-rest_desc-FamilyMeasures_meg.json")
    assert measures.absence is None and measures.file == "sub-02_task-rest_desc-FamilyMeasures_meg.json"
    assert (measures.modality, measures.measures_version, measures.meegqc_version) == ("meg", 1, "1.3.0.dev")
    assert measures.channel_types == ("mag", "grad") and measures.definition == tuple(D.FAMILIES)
    assert measures.duration_s == 40.0 and measures.settings == record["settings"] and measures.error == ""
    assert measures.usable == R.Usable(91.0, 90.0, 20, 40.0)
    assert list(measures.families) == list(D.FAMILIES)
    for name, family in measures.families.items():
        stored = record["families"][name]
        assert (family.family, family.status, family.value, family.unit) == (name, stored["status"], stored["value"],
                                                                             stored["unit"])
        assert family.why == stored.get("why", "") and family.measures == stored["measures"]
        assert family.types == stored.get("types", {})
        assert family.details == {k: v for k, v in stored.items()
                                  if k not in ("status", "value", "unit", "why", "measures", "types")}
    assert measures.families["muscle"].details == {"seconds": 0.4, "intervals_s": [[1.0, 1.4]]}
    assert measures.families["channels"].types["mag"]["flat"] == ["A"]


def test_a_recording_computed_before_gqi2_and_a_torn_record_say_so(folder, tmp_path):
    inventory = scan(folder)
    assert R.family_measures(inventory, _recording("04")) == R.FamilyMeasures(R.Absence(R.NO_MEASURES))
    torn = sorted(folder.root.rglob("sub-01_*FamilyMeasures*"))[0]
    torn.write_text('{"families": ', encoding="utf-8")
    found = R.family_measures(scan(folder), _recording("01"))
    assert found.absence.code == R.UNREADABLE and found.absence.detail.startswith(f"{torn.name}: JSONDecodeError")
    assert found.families == {}
    torn.write_text("[1, 2]", encoding="utf-8")
    found = R.family_measures(scan(folder), _recording("01"))
    assert found.absence == R.Absence(R.UNREADABLE, f"{torn.name}: a JSON list, not a record")


def test_the_measures_of_a_summary_s_block(folder):
    from meg_qc.summary_gqi2 import gqi2_block
    from meg_qc.outputs import select
    found = select(scan(folder), "family_measures", recording=_recording("03", "eeg"))[0]
    measures = R.measures_of_summary({"gqi2_measures": gqi2_block(found)})
    assert measures.absence is None and measures.modality == "eeg" and measures.file == ""
    assert measures.families["channels"].types == {"eeg": {"n_channels": 10, "percent_flat": 10.0,
                                                           "percent_unusually_variable": 0.0, "percent": 0.0}}
    assert measures.families["head_motion"].status == "not_applicable"
    assert measures.settings["environmental_frequencies"] == [16.7]
    assert R.measures_of_summary({}).absence == R.Absence(R.NO_MEASURES)
    assert R.measures_of_summary({"gqi2_measures": None}).absence == R.Absence(R.NO_MEASURES)
    torn = R.measures_of_summary({"gqi2_measures": {"unreadable": "ValueError: x"}})
    assert torn.absence == R.Absence(R.UNREADABLE, "ValueError: x")


def test_which_gqi_each_attempt_shows(folder):
    inventory = scan(folder)
    assert R.attempts(folder, inventory) == (1, 2, 3)
    assert R.shown_gqi(folder, inventory, 1) == R.ShownGqi(1, settings_file="desc-GlobalQualityIndexAttempt1_settings"
                                                                            ".ini")
    assert R.shown_gqi(folder, inventory, 2) == R.ShownGqi(2, 2, "2", "desc-GlobalQualityIndexAttempt2_settings.ini")
    assert R.shown_gqi(folder, inventory, 3).version == 1 and R.shown_gqi(folder, inventory, 3).setting == "1"
    assert R.shown_gqi(folder, inventory, 9) == R.ShownGqi(9)
    for text, version, known in (("2.0", 2, True), ("7", 1, False), ("two", 1, False)):
        _attempt_settings(folder, 4, f"version = {text}\n")
        shown = R.shown_gqi(folder, scan(folder), 4)
        assert (shown.version, shown.setting, shown.known) == (version, text, known)
    ini = sorted(folder.root.rglob("*Attempt4_settings.ini"))[0]
    ini.write_text("no section here", encoding="utf-8")
    assert R.shown_gqi(folder, scan(folder), 4) == R.ShownGqi(4, settings_file=ini.name)


def _expected_score(stored: dict) -> R.Score:
    """A Score built from a GQI 2 file's JSON by hand."""
    because = tuple(stored["custom_because"])
    return R.Score(
        stored["GQI"], stored["range"][0], stored["range"][1], tuple(stored["missing"]),
        {g: R.Group(g, v["score"], v["low"], v["high"], tuple(v["missing"])) for g, v in stored["groups"].items()},
        {f: R.FamilyScore(f, v["status"], v["score"], v["weight"], v["measures"], {
            m: R.Anchor(m, a["good"], a["bad"], a.get("good_from", ""), a.get("bad_means", ""),
                        tuple(e for e in ("good", "bad") if f"{e}_{m}" in because))
            for m, a in v["anchors"].items()}) for f, v in stored["families"].items()},
        stored["standard"], because)


def test_a_recording_s_gqi2_in_an_attempt_is_the_attempt_s_file(folder):
    inventory = scan(folder)
    for attempt in (2, 3):
        found = R.recording_gqi2(folder, inventory, _recording("02"), attempt)
        stored = _json(folder, f"sub-02_task-rest_desc-GlobalQualityIndex2Attempt{attempt}_meg.json")
        assert found.absence is None and found.attempt == attempt
        assert found.shown == R.shown_gqi(folder, inventory, attempt)
        assert found.standard == _expected_score(stored["standard"])
        assert found.custom == (None if stored["custom"] is None else _expected_score(stored["custom"]))
        assert (found.gqi_version, found.measures_version, found.measures_meegqc_version) == (2, 1, "1.3.0.dev")
        assert found.measures_file == "sub-02_task-rest_desc-FamilyMeasures_meg.json"
        assert found.usable == R.Usable(91.0, 90.0, 20, 40.0)
        origin = stored["anchors"]["origin"]
        assert found.anchors == R.AnchorsOrigin(stored["anchors"]["provisional"], origin["how"],
                                                tuple(origin["datasets"]), tuple(sorted(origin["recordings"].items())),
                                                origin["meegqc_version"], origin["date"])
    custom = R.recording_gqi2(folder, inventory, _recording("02"), 3).custom
    assert custom.standard is False
    assert custom.custom_because == ("weights other than equal", "bad_cardiac", "exclude_synthetic_references")
    assert custom.families["cardiac"].status == "left_out" and custom.families["cardiac"].score is None
    assert custom.families["cardiac"].anchors["cardiac"].set_by_settings == ("bad",)
    assert custom.families["cardiac"].anchors["cardiac"].bad == 10.0
    assert custom.families["channels"].weight == 3.0
    standard = R.recording_gqi2(folder, inventory, _recording("02"), 3).standard
    assert standard.families["cardiac"].status == "measured" and standard.families["cardiac"].anchors[
        "cardiac"].set_by_settings == ()


def test_a_recording_without_gqi2_in_an_attempt_says_why(folder, tmp_path):
    inventory = scan(folder)
    before = R.recording_gqi2(folder, inventory, _recording("02"), 1)
    assert before.absence == R.Absence(R.ATTEMPT_BEFORE_GQI2, "1") and before.standard is None
    assert before.shown == R.ShownGqi(1, settings_file="desc-GlobalQualityIndexAttempt1_settings.ini")
    assert R.recording_gqi2(folder, inventory, _recording("04"), 2).absence == R.Absence(R.NOT_SCORED, "2")
    assert R.recording_gqi2(folder, inventory, _recording("02"), 7).absence == R.Absence(R.ATTEMPT_NOT_FOUND, "7",
                                                                                         (1, 2, 3))
    empty = tmp_path / "empty" / "derivatives" / "MEEGqc"
    analysis = Analysis(root=empty, source=empty, dataset=tmp_path / "empty")
    write(analysis, "family_measures", records.record("meg", 1.0), recording=_recording("01"))
    assert R.recording_gqi2(analysis, scan(analysis), _recording("01"), 1).absence == R.Absence(R.NO_ATTEMPT)
    torn = sorted(folder.root.rglob("sub-01_*GlobalQualityIndex2Attempt2_meg.json"))[0]
    torn.write_text("{", encoding="utf-8")
    found = R.recording_gqi2(folder, scan(folder), _recording("01"), 2)
    assert found.absence.code == R.UNREADABLE and found.absence.detail.startswith(torn.name)
    assert (found.attempt, found.shown) == (2, R.shown_gqi(folder, scan(folder), 2))


def test_a_dataset_s_gqi2_table_in_an_attempt_is_the_table_as_written(folder):
    inventory = scan(folder)
    found = R.attempt_gqi2(folder, inventory, "meg", 3)
    path = sorted(folder.root.rglob("desc-GlobalQualityIndex2Attempt3_meg.tsv"))[0]
    oracle = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    assert found.absence is None and found.file == path.name and (found.attempt, found.modality) == (3, "meg")
    assert list(found.table.columns) == list(oracle.columns) and len(found.table) == len(oracle) == 2
    for column in oracle.columns:
        for got, text in zip(found.table[column], oracle[column]):
            if column == "anchors_provisional":
                assert got is {"True": True, "False": False}[text]
            elif column in R.TABLE_TEXTS:
                assert got == text, column
            else:
                assert (pd.isna(got) and text in ("", "n/a")) or got == float(text), column
    assert found.table["subject"].tolist() == ["sub-01", "sub-02"]
    assert found.gqi_versions == (2,) and found.measures_versions == (1,)
    assert found.custom and found.custom_because == ("bad_cardiac", "exclude_synthetic_references",
                                                     "weights other than equal")
    assert found.scoring_settings == (("bad_cardiac", "10"), ("exclude_synthetic_references", "True"),
                                      ("weight_channels", "3"))
    assert found.anchors == R.recording_gqi2(folder, inventory, _recording("01"), 3).anchors
    assert found.shown.setting == "1"
    standard = R.attempt_gqi2(folder, inventory, "meg", 2)
    assert not standard.custom and standard.scoring_settings == (("missing", "typical"), ("weight_channels", "1"))
    assert R.attempt_gqi2(folder, inventory, "eeg", 2).table["subject"].tolist() == ["sub-03"]


def test_a_dataset_without_gqi2_in_an_attempt_says_why(folder):
    inventory = scan(folder)
    assert R.attempt_gqi2(folder, inventory, "meg", 1).absence == R.Absence(R.ATTEMPT_BEFORE_GQI2, "1")
    assert R.attempt_gqi2(folder, inventory, "meg", 8).absence == R.Absence(R.ATTEMPT_NOT_FOUND, "8", (1, 2, 3))
    for table in sorted(folder.root.rglob("desc-GlobalQualityIndex2Attempt2_eeg.tsv")):
        table.unlink()
    assert R.attempt_gqi2(folder, scan(folder), "eeg", 2).absence == R.Absence(R.NO_TABLE, "2")
    table = sorted(folder.root.rglob("desc-GlobalQualityIndex2Attempt2_meg.tsv"))[0]
    table.write_bytes(b"\xff\xfe\x00broken")
    torn = R.attempt_gqi2(folder, scan(folder), "meg", 2)
    assert torn.absence.code == R.UNREADABLE and torn.absence.detail.startswith(f"{table.name}: UnicodeDecodeError")
    assert (torn.attempt, torn.modality, torn.shown) == (2, "meg", R.shown_gqi(folder, scan(folder), 2))


def test_the_attempt_s_scoring_settings_when_its_settings_are_gone_or_unreadable(folder):
    for ini in sorted(folder.root.rglob("*Attempt2_settings.ini")):
        ini.unlink()
    found = R.attempt_gqi2(folder, scan(folder), "meg", 2)
    assert found.scoring_settings == () and found.shown == R.ShownGqi(2)
    ini = sorted(folder.root.rglob("*Attempt3_settings.ini"))[0]
    ini.write_text("[GlobalQualityIndex\nweight_channels = 3\n", encoding="utf-8")
    assert R.attempt_gqi2(folder, scan(folder), "meg", 3).scoring_settings == ()


def _shown(attempt=2, absence=None, gqi=(2,), measures=(1,), anchors=None, settings=(), because=()):
    return R.AttemptGqi2(attempt, "meg", absence, None, None, "", anchors, gqi, measures, settings, because)


def test_what_a_comparison_of_datasets_may_compare():
    provisional = R.AnchorsOrigin(True, "light", ("a",), (("meg", 3),), "1.2.0", "2026-12-10")
    final = R.AnchorsOrigin(False, "full", ("a", "b"), (("meg", 30),), "1.3.0", "2027-01-10")
    same = R.comparison([_shown(anchors=provisional), _shown(anchors=provisional)])
    assert same == R.Comparison("standard", True, ())
    mixed = R.comparison([_shown(gqi=(2,), measures=(1,), anchors=provisional),
                          _shown(gqi=(3,), measures=(2,), anchors=final), _shown(absence=R.Absence(R.NO_TABLE))])
    assert mixed.score == "standard" and mixed.comparable is False
    assert mixed.differences == (R.Difference(R.GQI_VERSION, ("2", "3")), R.Difference(R.MEASURES_VERSION, ("1", "2")),
                                 R.Difference(R.ANCHORS, ("final, MEEGqc 1.3.0, 2027-01-10",
                                                          "provisional, MEEGqc 1.2.0, 2026-12-10")),
                                 R.Difference(R.WITHOUT_GQI2, ("1",)))
    weights = (("weight_channels", "3"),)
    custom = R.comparison([_shown(settings=weights, because=("weights other than equal",))] * 2)
    assert custom == R.Comparison("custom", True, ())
    apart = R.comparison([_shown(settings=weights, because=("w",)), _shown(settings=(), because=("missing = ignore",))])
    assert apart == R.Comparison("standard", True, (R.Difference(R.CUSTOM_SETTINGS, ("2",)),))
    one_custom = R.comparison([_shown(settings=weights, because=("w",)), _shown()])
    assert one_custom == R.Comparison("standard", True, ())
    unrecorded = R.comparison([_shown(anchors=None), _shown(anchors=R.AnchorsOrigin(True))])
    assert unrecorded.differences == (R.Difference(R.ANCHORS, ("not recorded", "provisional, MEEGqc unknown, "
                                                                                "undated")),)
    assert R.comparison([]) == R.Comparison("standard", True, ())
    assert R.comparison([_shown(absence=R.Absence(R.NO_ATTEMPT))]) == R.Comparison(
        "standard", True, (R.Difference(R.WITHOUT_GQI2, ("1",)),))


def test_an_attempt_s_files_are_read_from_the_gqi_folder_the_reports_read(folder, tmp_path):
    """With the reports apart from the calculation (root elsewhere), the attempts are the calculation's (its folder
    holds GQI 1's table): the GQI folder of meg_qc.outputs.gqi_of, never two folders' attempts together."""
    apart = Analysis(root=tmp_path / "reports", source=folder.root, dataset=folder.dataset)
    inventory = scan(apart)
    assert R.attempts(apart, inventory) == (1, 2, 3)
    assert R.recording_gqi2(apart, inventory, _recording("01"), 2).standard is not None


def test_an_attempt_s_table_without_recording_files_and_a_file_without_an_attempt(folder):
    """A table whose recordings' GQI 2 files are gone says no anchors' origin and no GQI version (never invented);
    a file naming no attempt number belongs to no attempt."""
    for found in sorted(folder.root.rglob("sub-03_*GlobalQualityIndex2Attempt2_eeg.json")):
        found.unlink()
    alone = R.attempt_gqi2(folder, scan(folder), "eeg", 2)
    assert alone.absence is None and alone.anchors is None and alone.gqi_versions == ()
    assert R.anchors_origin(None) is None and R.anchors_origin({}) is None
    from meg_qc.outputs import Found
    nameless = Found("gqi2_table", folder.root / "x.tsv", "x.tsv", None, (("modality", "meg"),), "meegqc", "unreleased")
    assert R._attempt_of(nameless) is None
    assert R._attempt_of(Found("gqi2_table", folder.root / "y.tsv", "y.tsv", None, (("attempt", "12"),), "meegqc",
                               "unreleased")) == 12


def test_records_and_files_lacking_keys_read_as_absent_values_never_invented():
    """A record, a Summary block or a GQI 2 file without the optional keys (an older or a foreign one) reads
    each missing value as empty, never as a value of another key."""
    measures = R._measures({"families": {"channels": {}}, "channel_types": "mag"})
    assert (measures.modality, measures.error, measures.channel_types) == ("", "", ())
    assert measures.families["channels"] == R.Family("channels", "", None, "", "", {}, {}, {})
    assert R._measures({"error": "ValueError: x"}).error == "ValueError: x"
    score = R._score({"GQI": 50.0, "families": {"cardiac": {"anchors": {"cardiac": {"good": 1, "bad": 2}}}}})
    assert score.standard is True and score.low is None and score.families["cardiac"].status == ""
    assert score.families["cardiac"].anchors["cardiac"] == R.Anchor("cardiac", 1, 2, "", "", ())
    assert R._score(None) is None and R._score({}) is None
    assert R.anchors_origin({"provisional": False}) == R.AnchorsOrigin(False, "", (), (), "", "")
    assert R._set_by(["good_cardiac", "bad_ocular"], "cardiac") == ("good",)
    assert R._custom_because(pd.DataFrame({"custom_because": ["n/a", "b,a", "", "a"]})) == ("a", "b")
    assert R._custom_because(pd.DataFrame()) == ()


def test_the_settings_and_absences_of_an_attempt_read_exactly(folder, tmp_path):
    inventory = scan(folder)
    assert R.recording_gqi2(folder, inventory, _recording("02"), 7) == R.RecordingGqi2(
        7, R.Absence(R.ATTEMPT_NOT_FOUND, "7", (1, 2, 3)), R.ShownGqi(7))
    assert R.attempt_gqi2(folder, inventory, "meg", 1) == R.AttemptGqi2(
        1, "meg", R.Absence(R.ATTEMPT_BEFORE_GQI2, "1"), R.shown_gqi(folder, inventory, 1))
    # The last of a key written twice (as MEEGqc's settings reader takes it); "%" read as written.
    from meg_qc.outputs import path_for
    path_for(folder, "gqi_settings", attempt=2).write_text(
        "[GlobalQualityIndex]\nversion = 1\nversion = 2\nweight_channels = 3%\n", encoding="utf-8")
    for text, version, known in (("2.0.0", 1, False), ("1.0", 1, True)):
        _attempt_settings(folder, 5, f"version = {text}\n")
        shown = R.shown_gqi(folder, scan(folder), 5)
        assert (shown.version, shown.known) == (version, known)
    inventory = scan(folder)
    assert R.shown_gqi(folder, inventory, 2).version == 2
    assert R.attempt_gqi2(folder, inventory, "meg", 2).scoring_settings == (("weight_channels", "3%"),)
    table = sorted(folder.root.rglob("desc-GlobalQualityIndex2Attempt2_meg.tsv"))[0]
    table.write_text(table.read_text(encoding="utf-8").replace("\tTrue\t", "\tFalse\t"), encoding="utf-8")
    assert R.attempt_gqi2(folder, scan(folder), "meg", 2).table["anchors_provisional"].tolist() == [False, False]
    write(folder, "gqi2_recording", {"standard": {"GQI": 10.0}}, recording=_recording("01"), attempt=2)
    bare = R.recording_gqi2(folder, scan(folder), _recording("01"), 2)
    assert (bare.measures_file, bare.usable, bare.anchors, bare.custom) == ("", R.Usable(), None, None)
    # Attempts of the reports' own folder are read only when it holds GQI 1's table (outputs.gqi_of).
    apart = Analysis(root=tmp_path / "reports", source=folder.root, dataset=folder.dataset)
    _attempt_settings(apart, 9, "version = 2\n")
    assert R.attempts(apart, scan(apart)) == (1, 2, 3, 5)
