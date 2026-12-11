"""GQI 2's family measures in the summaries (meg_qc.summary_gqi2): a
recording's Summary holds its family measures record without its lists (the
scores are an attempt's, never the Summary's), DatasetRecordings its gqi2_*
columns described in meg_qc.outputs.columns, a Summary is made again when the
record changes (and only then: a new GQI attempt leaves it as it is), and a
recording computed before GQI 2 has a block of None and columns n/a."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from meg_qc import summaries as S
from meg_qc import summary_freshness, summary_gqi2, summary_reading, summary_recording
from meg_qc.calculation.gqi2 import attempt as gqi2_attempt
from meg_qc.outputs import Analysis, recording_from_raw, scan, select, write
from meg_qc.outputs.columns import description, names

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, FIXTURES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


records = _load("family_records")
tables = _load("recording_tables")

MEG = recording_from_raw("sub-01_task-rest_meg.fif")
EEG = recording_from_raw("sub-02_task-rest_eeg.fif")
BEFORE = recording_from_raw("sub-03_task-rest_meg.fif")


@pytest.fixture
def analysis(tmp_path):
    """sub-01 (MEG) and sub-02 (EEG) with family measures, sub-03 (MEG) computed before GQI 2 (none)."""
    root = tmp_path / "ds" / "derivatives" / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path / "ds")
    tables.write_recording(analysis, MEG, megnet=False)
    tables.write_recording(analysis, EEG, megnet=False, eeg=True)
    tables.write_recording(analysis, BEFORE, megnet=False)
    write(analysis, "family_measures", records.record("meg", 2.0), recording=MEG)
    write(analysis, "family_measures", records.record("eeg", 0.0), recording=EEG)
    return analysis


def _summary(analysis: Analysis, recording) -> dict:
    (found,) = select(scan(analysis), "recording_summary", recording=recording)
    return json.loads(found.path.read_text(encoding="utf-8"))


def _record(analysis: Analysis, recording) -> tuple:
    (found,) = select(scan(analysis), "family_measures", recording=recording)
    return json.loads(found.path.read_text(encoding="utf-8")), hashlib.sha256(found.path.read_bytes()).hexdigest()


def test_the_summary_holds_the_family_measures_without_their_lists(analysis):
    S.summarize(analysis)
    summary = _summary(analysis, MEG)
    assert list(summary)[-2:] == ["gqi_measures", "gqi2_measures"] and list(summary) == list(
        summary_recording.SUMMARY_KEYS)
    assert summary["summary_format"] == summary_recording.SUMMARY_FORMAT == 4
    record, sha = _record(analysis, MEG)
    block = summary["gqi2_measures"]
    assert list(block) == [k for k in record if k != "description"] + ["family_measures_sha256"]
    assert block["family_measures_sha256"] == sha
    for key in ("meegqc_version", "measures_version", "modality", "duration_s", "channel_types", "definition",
                "settings", "usable"):
        assert block[key] == record[key], key
    channels = block["families"]["channels"]
    assert channels["types"]["mag"] == {"n_channels": 10, "percent_flat": 10.0, "percent_unusually_variable": 0.0,
                                        "percent": 2.0}
    line = block["families"]["line_noise"]
    assert "frequencies" not in line and "other_peaks" not in line
    assert line["types"]["grad"] == {"level_db": 12.5, "extent_percent": 40.0, "frequencies_db": {"50": 12.5}}
    assert block["families"]["muscle"] == {"status": "measured", "value": 1.0, "seconds": 0.4,
                                           "measures": {"muscle": 1.0}, "unit": "percent of time"}
    assert block["families"]["cardiac"]["synthetic"] is True and "band_hz" not in block["families"]["cardiac"]
    assert block["families"]["ocular"]["why"] == "the EOG measure found no reference events"
    assert "score" not in json.dumps(block)                     # the scores are an attempt's
    assert _summary(analysis, BEFORE)["gqi2_measures"] is None


def test_without_lists():
    assert summary_gqi2.without_lists({"a": [1], "b": {"c": [2]}, "d": {}, "e": {"f": 1, "g": (3,)}, "h": 0}) == {
        "e": {"f": 1}, "h": 0}
    assert summary_gqi2.without_lists(5) == 5


def test_a_record_that_cannot_be_read_is_said_never_read_as_measures(analysis):
    (found,) = select(scan(analysis), "family_measures", recording=MEG)
    found.path.write_text('{"families":', encoding="utf-8")
    block = summary_gqi2.gqi2_block(found)
    assert block["family_measures_sha256"] == hashlib.sha256(found.path.read_bytes()).hexdigest()
    assert block["unreadable"].startswith("JSONDecodeError: ") and list(block) == ["family_measures_sha256",
                                                                                  "unreadable"]
    found.path.write_text("[]", encoding="utf-8")
    assert summary_gqi2.gqi2_block(found)["unreadable"] == "ValueError: it holds a JSON list, not a record"
    assert summary_gqi2.gqi2_block(None) is None


def test_dataset_recordings_has_the_gqi2_columns_beside_gqi1_s_described(analysis):
    S.summarize(analysis)
    (found,) = select(scan(analysis), "dataset_recordings", modality="meg")
    table = pd.read_csv(found.path, sep="\t", dtype=str, keep_default_na=False)
    columns = names("dataset_recordings")
    first = columns.index("gqi2_measures_version")
    assert columns[first - 1] == "gqi_correlation_threshold"
    assert tuple(columns[first:first + len(summary_gqi2.COLUMNS)]) == summary_gqi2.COLUMNS
    assert len(summary_gqi2.COLUMNS) == 33 and list(table.columns) == columns
    assert all(description("dataset_recordings", c) for c in summary_gqi2.COLUMNS)
    record, _sha = _record(analysis, MEG)
    families = record["families"]
    for _index, row in table[table["run_key"] == MEG.stem].iterrows():
        kind = row["channel_type"]
        assert row["gqi2_measures_version"] == "1" and row["gqi2_ocular_status"] == "missing"
        assert row["gqi2_head_motion_status"] == "missing" and row["gqi2_head_motion_percent"] == "n/a"
        assert float(row["gqi2_line_noise_level_db"]) == 12.5 and float(row["gqi2_line_noise_extent_percent"]) == 40
        assert row["gqi2_cardiac_reference_source"] == "megnet" and row["gqi2_ocular_reference_source"] == "n/a"
        assert float(row["gqi2_muscle_seconds"]) == 0.4 and float(row["gqi2_usable_time_percent"]) == 91.0
        assert float(row["gqi2_usable_channels_percent"]) == 90.0
        assert float(row["gqi2_channels_type_percent"]) == families["channels"]["types"][kind]["percent"]
        assert float(row["gqi2_channels_type_flat_percent"]) == 10.0
        assert float(row["gqi2_segments_type_percent"]) == 5.0 and float(row["gqi2_cardiac_type_percent"]) == 3.0
        assert row["gqi2_ocular_type_percent"] == "n/a"
    before = table[table["run_key"] == BEFORE.stem]
    assert len(before) == 2 and set(before[list(summary_gqi2.COLUMNS)].to_numpy().ravel()) == {"n/a"}


def test_the_dataset_reports_read_the_gqi2_columns_as_numbers_and_texts(analysis):
    S.summarize(analysis)
    view = summary_reading.read_dataset(scan(analysis), "eeg")
    row = view.recordings.iloc[0]
    assert row["gqi2_channels_status"] == "measured" and row["gqi2_head_motion_status"] == "not_applicable"
    assert row["gqi2_cardiac_reference_source"] == "megnet"
    assert row["gqi2_channels_percent"] == 0.0 and row["gqi2_line_noise_type_level_db"] == 12.5
    assert set(summary_gqi2.TEXT_COLUMNS) <= set(summary_reading._RECORDING_TEXTS)
    assert view.by_recording[EEG.stem].summary["gqi2_measures"]["modality"] == "eeg"


def test_a_summary_is_made_again_when_its_family_measures_change_and_not_for_a_new_attempt(analysis):
    S.summarize(analysis)
    assert S.summarize(analysis).recordings == ()
    gqi2_attempt.write_attempt(analysis, scan(analysis), 1)          # a new attempt scores the same measures
    assert S.summarize(analysis).recordings == ()
    write(analysis, "family_measures", records.record("meg", 9.0), recording=MEG)   # computed again
    done = S.summarize(analysis)
    assert done.recordings == (MEG.stem,) and done.datasets == (
        ("meg", f"{MEG.stem} was computed or summarized again"),)
    assert _summary(analysis, MEG)["gqi2_measures"]["families"]["channels"]["value"] == 9.0
    write(analysis, "family_measures", records.record("meg", 0.0), recording=BEFORE)  # computed with GQI 2 now
    assert S.summarize(analysis).recordings == (BEFORE.stem,)


def test_summaries_of_form_3_are_made_again_with_the_block(analysis):
    S.summarize(analysis)
    for found in select(scan(analysis), "recording_summary"):
        content = json.loads(found.path.read_text())
        content["summary_format"] = 3
        del content["gqi2_measures"]
        found.path.write_text(json.dumps(content))
    assert "without up-to-date summaries" in summary_freshness.dataset_stale(scan(analysis), "meg")
    assert len(S.summarize(analysis).recordings) == 3
    assert _summary(analysis, EEG)["gqi2_measures"]["modality"] == "eeg"


def test_the_columns_of_a_row_from_a_block_or_from_none():
    columns = summary_gqi2.gqi2_columns(None, "mag")
    assert list(columns) == list(summary_gqi2.COLUMNS) and set(columns.values()) == {None}
    record = records.record("meg", 2.0)
    row = summary_gqi2.gqi2_columns(record, "grad")
    assert list(row) == list(summary_gqi2.COLUMNS)
    assert row["gqi2_channels_percent"] == 2.0 and row["gqi2_line_frequency_hz"] == 50.0
    assert row["gqi2_channels_type_unusually_variable_percent"] == 0.0 and row["gqi2_ocular_percent"] is None
    assert summary_gqi2.gqi2_columns(record, "eeg")["gqi2_channels_type_percent"] is None
    assert summary_gqi2.block_sha256({}) is None and summary_gqi2.block_sha256({"gqi2_measures": None}) is None
