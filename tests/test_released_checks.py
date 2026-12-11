"""The pairing of tests/fixtures/released_checks.py, which tests/realdata/test_released_outputs.py runs on the
released versions' outputs (they need MEEGQC_RELEASED_OUTPUTS): a released file and the file the conversion
makes of it have one key, by their names alone. No test data."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parent / "fixtures" / "released_checks.py"
_SPEC = importlib.util.spec_from_file_location("released_checks", _PATH)
checks = sys.modules.get("released_checks") or importlib.util.module_from_spec(_SPEC)
if "released_checks" not in sys.modules:
    sys.modules["released_checks"] = checks
    _SPEC.loader.exec_module(checks)


@pytest.mark.parametrize("released, converted", [
    # 3.3c3 named the reports subjectReport and datasetReport; the conversion names a released one so
    ("reports/meg/sub-009/sub-009_desc-subjectQaReport_meg.html", "reports/sub-009/meg/sub-009_desc-subjectReport_meg.html"),
    ("reports/sub-009/sub-009_desc-subject_qa_report_meg.html", "reports/sub-009/meg/sub-009_desc-subjectReport_meg.html"),
    ("reports/meg/desc-datasetQaReport_meg.html", "reports/desc-datasetReport_meg.html"),
    ("reports/QA_group_report_ds_meg_example_1.html", "reports/desc-datasetReport_meg.html"),
    ("reports/eeg/QA_group_report_ds_eeg_example_1_eeg.html", "reports/desc-datasetReport_eeg.html"),
    # step C names a released EEG recording's results as its raw file: run-1 becomes run-01
    ("calculation/eeg/sub-01/sub-01_ses-eeg_task-action_run-1_desc-STDs_eeg.tsv",
     "calculation/sub-01/ses-eeg/eeg/sub-01_ses-eeg_task-action_run-01_desc-STDs_eeg.tsv"),
    ("summary_reports/global_quality_index_1/sub-01/sub-01_ses-eeg_task-action_run-1_desc-GlobalSummaryReport"
     "Attempt1_eeg.json", "summary_reports/global_quality_index_1/sub-01/sub-01_ses-eeg_task-action_run-01_desc-"
     "GlobalSummaryReportAttempt1_eeg.json"),
    # the metric log, by the modality of its folder whatever its name says (3.3c5 names it by its modality)
    ("reports/eeg/sub-01/sub-01_desc-MetricLog_meg.json", "reports/sub-01/eeg/sub-01_desc-MetricLog_eeg.json"),
])
def test_a_released_file_and_its_converted_file_have_one_key(released, converted):
    assert checks.key_of(released) == checks.key_of(converted) != ("same place", converted)


@pytest.mark.parametrize("one, other", [
    ("calculation/eeg/sub-01/sub-01_task-a_run-1_desc-STDs_eeg.tsv", "calculation/eeg/sub-01/sub-01_task-a_run-2_desc-STDs_eeg.tsv"),
    ("reports/sub-009/meg/sub-009_desc-subjectReport_meg.html", "reports/sub-012/meg/sub-012_desc-subjectReport_meg.html"),
    ("reports/desc-datasetReport_meg.html", "reports/desc-datasetReport_eeg.html"),
    ("reports/desc-datasetReport_meg.html", "reports/desc-datasetQcReportAttempt1_meg.html"),
])
def test_files_that_differ_keep_their_own_keys(one, other):
    assert checks.key_of(one) != checks.key_of(other)
