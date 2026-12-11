"""A synthetic dataset for the dataset report (meg_qc.report, M3.3), small enough for the fast tests.

``analysis(dataset)`` writes the subject report's synthetic recordings (tests/fixtures/subject_analysis.py) for
two subjects: sub-01 (MEG: task rest runs 1 and 2, task smt; EEG: task oddball) and sub-02 (MEG: task rest run 1,
task smt; EEG: task oddball), each recording's results in the form the calculation writes them, the recordings'
summaries and the dataset's (:func:`meg_qc.summary_reading.prepare`), the settings the calculation used and two GQI
attempts (``gqi_attempts``).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("subject_analysis", Path(__file__).resolve().parent / "subject_analysis.py")
SA = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("subject_analysis", SA)
_spec.loader.exec_module(SA)

#: The recordings, by raw name: two subjects, MEG and EEG.
MEG = SA.MEG + ("sub-02_task-rest_run-1_meg.fif", "sub-02_task-smt_meg.fif")
EEG = SA.EEG + ("sub-02_task-oddball_eeg.set",)


def analysis(dataset: Path, *, gqi_attempts: int = 2):
    """The synthetic dataset's analysis (see the module's text)."""
    from meg_qc.calculation.settings_reading import settings_snapshot
    from meg_qc.calculation.meg_qc_pipeline import _write_settings_snapshot
    from meg_qc.calculation.metrics import summary_report_GQI as gqi
    from meg_qc.outputs import analysis_for
    from meg_qc.summary_reading import prepare

    for sub in ("sub-01", "sub-02"):
        (dataset / sub).mkdir(parents=True, exist_ok=True)
    (dataset / "dataset_description.json").write_text(json.dumps({"Name": "ds", "BIDSVersion": "1.8.0"}))
    analysis_ = analysis_for(str(dataset), create=True)
    for seed, raw in enumerate(MEG + EEG):
        SA._write_one(analysis_, raw, SA.contents(raw, seed))
    _write_settings_snapshot(analysis_, settings_snapshot(SA.SETTINGS, analysis_.layout), list(MEG + EEG))
    prepare(analysis_, log=lambda _line: None)
    for _ in range(gqi_attempts):
        gqi.generate_gqi_summary(analysis_, str(SA.SETTINGS))
    return analysis_
