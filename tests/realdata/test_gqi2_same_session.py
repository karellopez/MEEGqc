"""GQI 2's Signal integrity agrees between runs of one session (plan 9.7,
roadmap M4.4): the same participant in the same session and the same system,
in two runs or tasks, has the same equipment and room, so the group that
measures them (Channels, Segments, Line noise) should agree, while the
Physiological artifacts may not (a task changes blinks and movements).

Reads the family measures the light corpus runs stored
(``scripts/corpus_runs.py``: two minutes of each recording) from the folder
``MEEGQC_LIGHT_OUTPUTS`` names (the runs' ``out_<tag>`` folder, holding one
folder per dataset); skipped without it. The pairs: ds000246 sub-0001 run-01
and run-02, MOUS A2004 rest and auditory and V1028 rest and visual, ds_MNI
MPN0000002's two readable rests."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from meg_qc.calculation.gqi2 import scoring

pytestmark = pytest.mark.realdata

OUTPUTS = os.environ.get("MEEGQC_LIGHT_OUTPUTS")
#: How far apart two runs' Signal integrity may be (points of 100).
AGREEMENT = 10.0
PAIRS = [
    ("ds000246", "sub-0001_task-AEF_run-01", "sub-0001_task-AEF_run-02"),
    ("ds_mous", "sub-A2004_task-rest", "sub-A2004_task-auditory"),
    ("ds_mous", "sub-V1028_task-rest", "sub-V1028_task-visual"),
    ("ds_MNI", "sub-MPN0000002_ses-20241219_task-restPartlyCloudy", "sub-MPN0000002_ses-20241219_task-restThePresent"),
]


def _record(dataset: str, stem: str) -> dict:
    found = sorted(Path(OUTPUTS, dataset).rglob(f"{stem}_desc-FamilyMeasures_*.json"))
    if not found:
        pytest.skip(f"no stored family measures of {stem} under {OUTPUTS}/{dataset}")
    return json.loads(found[0].read_text(encoding="utf-8"))


@pytest.mark.skipif(not OUTPUTS, reason="set MEEGQC_LIGHT_OUTPUTS to the light corpus runs' outputs")
@pytest.mark.parametrize("dataset, first, second", PAIRS)
def test_signal_integrity_agrees_between_runs_of_one_session(dataset, first, second):
    one, two = (scoring.score_recording(_record(dataset, stem))["standard"] for stem in (first, second))
    a, b = (s["groups"]["signal_integrity"]["score"] for s in (one, two))
    assert abs(a - b) <= AGREEMENT, (dataset, first, a, second, b,
                                     {f: (one["families"][f]["score"], two["families"][f]["score"])
                                      for f in ("channels", "segments", "line_noise")})
