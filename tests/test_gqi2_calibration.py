"""GQI 2's calibration script (scripts/gqi2_calibration.py, roadmap M4.3):
the anchors of every measure pooled per modality from stored family
measures (the good anchor the corpus' best tenth, the bad anchor a stated
meaning, how the scores spread between them), each family's typical score
and its 5th and 95th percentiles, and their origin, written to the anchors
file GQI 2's scoring reads."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from meg_qc.calculation.gqi2 import definitions as D
from meg_qc.calculation.gqi2 import scoring as S

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("gqi2_calibration", REPO / "scripts" / "gqi2_calibration.py")
calibration = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(calibration)


def _write(root: Path, dataset: str, stem: str, modality: str, value: float, missing=()) -> None:
    families = {}
    for family in D.DEFINITION[modality]:
        status = D.MISSING if family in missing else D.MEASURED
        families[family] = {"status": status, "measures": {m: (value if status == D.MEASURED else None)
                                                           for m in D.SCORED[family]}}
    folder = root / dataset / "derivatives" / "MEEGqc" / "calculation" / "sub-01" / modality
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}_desc-FamilyMeasures_{modality}.json").write_text(json.dumps(
        {"modality": modality, "meegqc_version": "1.3.0", "measures_version": 1, "families": families}))


def test_the_anchors_and_typical_scores_of_a_corpus_pooled_per_modality(tmp_path):
    for k, value in enumerate(np.arange(0.0, 10.0, 1.0)):          # MEG values 0 to 9
        _write(tmp_path, f"ds{k % 3}", f"sub-{k:02d}_task-a", "meg", float(value), missing=("head_motion",))
    _write(tmp_path, "eeg1", "sub-01_task-a", "eeg", 4.0)
    _write(tmp_path, "eeg2", "sub-01_task-a", "eeg", 4.0)         # the same recording in another dataset
    out = tmp_path / "anchors.json"
    assert calibration.main([str(tmp_path), "--out", str(out), "--provisional", "--how", "a test corpus"]) == 0
    found = json.loads(out.read_text())
    assert found["provisional"] and found["gqi_version"] == D.GQI_VERSION
    assert found["origin"]["datasets"] == ["ds0", "ds1", "ds2", "eeg1"]
    assert found["origin"]["recordings"] == {"meg": 10, "eeg": 1} and found["origin"]["how"] == "a test corpus"
    meg = found["modalities"]["meg"]
    channels = meg["anchors"]["channels"]
    assert channels["good"] == pytest.approx(np.percentile(np.arange(10.0), 10)) and channels["bad"] == 20.0
    assert channels["n"] == 10 and channels["bad_means"].startswith("a fifth of the channels")
    scores = np.clip(100 * (20 - np.arange(10.0)) / (20 - channels["good"]), 1, 100)
    assert channels["scores"]["median"] == pytest.approx(np.median(scores), abs=0.01)
    assert meg["families"]["channels"]["typical"] == pytest.approx(np.median(scores), abs=0.01)
    # Never measured: the defaults, said.
    assert meg["anchors"]["head_motion"]["n"] == 0 and meg["anchors"]["head_motion"]["good"] == 0.0
    assert meg["families"]["head_motion"]["from"].startswith("0 recording(s) of the corpus measured it")
    # Too few to calibrate (the one EEG recording): the defaults, said.
    eeg = found["modalities"]["eeg"]
    assert eeg["anchors"]["channels"]["good"] == 0.0 and eeg["anchors"]["channels"]["n"] == 1
    assert eeg["families"]["channels"] == {**calibration.UNCALIBRATED, "n": 1, "from":
                                           "1 recording(s) of the corpus measured it, fewer than 5: the defaults"}
    assert set(found["modalities"]["eeg"]["families"]) == set(D.DEFINITION["eeg"])
    # EEG's own meaning of its bad ocular anchor; MEG's the shared one.
    assert found["modalities"]["eeg"]["anchors"]["ocular"]["bad"] == 80.0
    assert meg["anchors"]["ocular"]["bad"] == 20.0 and meg["anchors"]["line_noise"]["bad"] == 30.0
    # The scoring reads the file written.
    S.definition_of("meg", anchors_file=found)


def test_a_best_tenth_no_better_than_the_bad_meaning_leaves_the_good_anchor_at_0(tmp_path, capsys):
    for k in range(5):
        _write(tmp_path, "ds", f"sub-{k:02d}_task-a", "meg", 50.0 + k)
    content = calibration.calibrate(calibration.records_in([str(tmp_path)]), False, "x")
    anchors = content["modalities"]["meg"]["anchors"]["segments"]
    assert anchors["good"] == 0.0 and anchors["good_from"].startswith("0: the corpus' best tenth")
    assert anchors["scores"]["at_1_percent"] == 100.0
    assert calibration.main([str(tmp_path), "--dry-run"]) == 0
    assert '"gqi_version": 2' in capsys.readouterr().out
    assert calibration.main([str(tmp_path / "nothing")]) == 1
