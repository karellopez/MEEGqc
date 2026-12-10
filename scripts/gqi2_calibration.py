#!/usr/bin/env python
"""GQI 2's calibration (plan 9.6c, roadmap M4.3): the anchors of every scored
measure and each family's typical score, from the family measures stored over
a corpus (``desc-FamilyMeasures`` files), pooled per modality (MEG, EEG),
never per manufacturer (that would erase real differences between systems).

    python scripts/gqi2_calibration.py FOLDER [FOLDER ...] [--out anchors.json]
        [--provisional] [--how TEXT] [--dry-run]

* The good anchor of a measure: its value at the best tenth of the corpus
  (the 10th percentile: every measure is better lower).
* The bad anchor: a stated meaning (:data:`BAD_MEANINGS`, e.g. Segments: a
  fifth of the time lost), checked against the corpus: how the corpus'
  scores spread between the two anchors is written beside them (the share
  scoring 100 and 1, their 5th, 50th and 95th percentiles), so a meaning that
  leaves every recording at 100 or at 1 is seen. When the best tenth is not
  better than the meaning, the good anchor is 0 and the file says so.
* A recording found twice (the same name and measures: a test corpus holding
  one recording in two datasets) counts once.
* Each family's typical score (the median over the corpus' recordings that
  measured it) and its 5th and 95th percentiles: a missing family's score and
  the GQI's range. A family fewer than :data:`MIN_RECORDINGS` recordings of
  the corpus measured keeps the defaults of :data:`UNCALIBRATED` (and its
  good anchor 0), said.

It writes the anchors and their origin (the datasets, the recordings per
modality, the MEEGqc versions that computed the measures, the date, how) to
``--out`` (default: the package's ``meg_qc/calculation/gqi2/anchors.json``),
the file GQI 2's version freezes. ``--provisional`` marks them provisional
(a light corpus; the final anchors come from the end phase's full
recalculation). ``--dry-run`` prints them without writing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# Imported after the repository is put on the path (the script runs from a checkout).
from meg_qc.calculation.gqi2.definitions import (
    DEFINITION, GQI_VERSION, MEASURED, MEASURES_VERSION, SCORED,
)
from meg_qc.calculation.gqi2.scoring import ANCHORS_FILE, family_score

#: The bad anchor of each measure and what it means (its unit's value at
#: which a family scores 1): proposed for the user's review.
BAD_MEANINGS = {
    "channels": (20.0, "a fifth of the channels flat or unusually variable"),
    "segments": (20.0, "a fifth of the time lost"),
    "line_noise": (30.0, "the typical channel-piece's strongest line 1,000 times its background power (30 dB)"),
    "line_noise_extent": (100.0, "every channel-piece above line_noise_threshold_db"),
    "cardiac": (20.0, "the heartbeats a fifth of the median channel's variance"),
    "ocular": (20.0, "the blinks a fifth of the median channel's variance"),
    "muscle": (20.0, "a fifth of the time in muscle events"),
    "head_motion": (50.0, "the head farther than the threshold from its start half of the time"),
}
#: A modality's own meaning where the shared one leaves its corpus at 1: EEG's
#: blinks spread over the scalp (and through the average reference), the light
#: corpus' median EEG channel 38 % blinks in 1 to 10 Hz, its MEG 2 %.
BAD_BY_MODALITY = {
    "eeg": {"ocular": (80.0, "the blinks four fifths of the median EEG channel's variance in 1 to 10 Hz")},
}
#: A family's typical score and range when the corpus never measured it.
UNCALIBRATED = {"typical": 75.0, "p5": 40.0, "p95": 95.0}
#: The percentile of the corpus the good anchor is taken at (the best tenth).
GOOD_PERCENTILE = 10.0
#: Fewer recordings than this measured a measure: its good anchor 0 and its
#: family's typical score the defaults (a tenth of four recordings is none).
MIN_RECORDINGS = 5


def _same_recording(path: Path, record: dict) -> str:
    """What two copies of one recording share: its name and its measures (a
    test corpus holds the same recording in two datasets)."""
    measures = {f: (r or {}).get("measures") for f, r in (record.get("families") or {}).items()}
    return path.name.split("_desc-")[0] + json.dumps(measures, sort_keys=True)


def records_in(folders: Iterable[str]) -> List[dict]:
    """Every stored family measures record under ``folders``, with the
    dataset it belongs to (the folder holding ``derivatives``); a recording
    found twice (the same name and measures) counted once."""
    out, seen = [], set()
    for folder in folders:
        for path in sorted(Path(folder).rglob("*_desc-FamilyMeasures_*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            key = _same_recording(path, record)
            if key in seen:
                continue
            seen.add(key)
            parts = path.parts
            dataset = parts[parts.index("derivatives") - 1] if "derivatives" in parts else path.parent.name
            record["_dataset"], record["_path"] = dataset, str(path)
            out.append(record)
    return out


def measure_values(records: List[dict], measure: str, family: str) -> np.ndarray:
    """The corpus' values of ``measure`` (of ``family``) where it was measured."""
    values = []
    for record in records:
        found = (record.get("families") or {}).get(family) or {}
        value = (found.get("measures") or {}).get(measure)
        if found.get("status") == MEASURED and value is not None and np.isfinite(value):
            values.append(float(value))
    return np.array(values, dtype=float)


def _spread(scores: np.ndarray) -> dict:
    if scores.size == 0:
        return {"n": 0}
    return {"n": int(scores.size), "at_100_percent": round(100.0 * float(np.mean(scores >= 100.0)), 1),
            "at_1_percent": round(100.0 * float(np.mean(scores <= 1.0)), 1),
            "p5": round(float(np.percentile(scores, 5)), 2), "median": round(float(np.median(scores)), 2),
            "p95": round(float(np.percentile(scores, 95)), 2)}


def anchors_of(records: List[dict], measure: str, family: str, modality: str = "meg") -> dict:
    """One measure's anchors over ``records``, how its scores spread, and why."""
    bad, meaning = BAD_BY_MODALITY.get(modality, {}).get(measure, BAD_MEANINGS[measure])
    values = measure_values(records, measure, family)
    if values.size < MIN_RECORDINGS:
        return {"good": 0.0, "bad": bad, "bad_means": meaning, "n": int(values.size),
                "good_from": f"{values.size} recording(s) of the corpus measured it, fewer than {MIN_RECORDINGS}: 0"}
    good = round(float(np.percentile(values, GOOD_PERCENTILE)), 4)
    good_from = f"the corpus' best tenth (its {GOOD_PERCENTILE:g}th percentile)"
    if good >= bad:
        good, good_from = 0.0, "0: the corpus' best tenth is not better than the bad anchor's meaning"
    scores = np.clip(100.0 * (bad - values) / (bad - good), 1.0, 100.0)
    return {"good": good, "bad": bad, "bad_means": meaning, "good_from": good_from, "n": int(values.size),
            "corpus": {"p10": round(float(np.percentile(values, 10)), 4),
                       "median": round(float(np.median(values)), 4),
                       "p90": round(float(np.percentile(values, 90)), 4), "max": round(float(values.max()), 4)},
            "scores": _spread(scores)}


def family_typical(records: List[dict], family: str, anchors: Dict[str, dict]) -> dict:
    """A family's typical score and its 5th and 95th percentiles over the
    corpus' recordings that measured it."""
    scores = []
    for record in records:
        found = (record.get("families") or {}).get(family) or {}
        if found.get("status") == MEASURED:
            value = family_score(found.get("measures") or {}, family, anchors)
            if value is not None:
                scores.append(value)
    if len(scores) < MIN_RECORDINGS:
        return {**UNCALIBRATED, "n": len(scores),
                "from": f"{len(scores)} recording(s) of the corpus measured it, fewer than {MIN_RECORDINGS}: the defaults"}
    scores = np.array(scores)
    return {"typical": round(float(np.median(scores)), 2), "p5": round(float(np.percentile(scores, 5)), 2),
            "p95": round(float(np.percentile(scores, 95)), 2), "n": int(scores.size)}


def modality_block(records: List[dict], modality: str) -> dict:
    """One modality's anchors and typical scores, from its recordings."""
    chosen = [r for r in records if r.get("modality") == modality]
    families = DEFINITION[modality]
    anchors = {m: anchors_of(chosen, m, f, modality) for f in families for m in SCORED[f]}
    return {"anchors": anchors, "families": {f: family_typical(chosen, f, anchors) for f in families}}


def calibrate(records: List[dict], provisional: bool, how: str) -> dict:
    """The anchors file's content from ``records``."""
    modalities = {modality: modality_block(records, modality) for modality in DEFINITION}
    return {
        "gqi_version": GQI_VERSION, "measures_version": MEASURES_VERSION, "provisional": provisional,
        "origin": {
            "how": how,
            "datasets": sorted({r["_dataset"] for r in records}),
            "recordings": {m: sum(r.get("modality") == m for r in records) for m in DEFINITION},
            "meegqc_version": ", ".join(sorted({str(r.get("meegqc_version")) for r in records})),
            "date": dt.date.today().isoformat(),
        },
        "modalities": modalities,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folders", nargs="+", help="folders holding MEEGqc outputs (searched recursively)")
    parser.add_argument("--out", default=str(ANCHORS_FILE))
    parser.add_argument("--provisional", action="store_true")
    parser.add_argument("--how", default="the family measures of the corpus' recordings")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    records = records_in(args.folders)
    if not records:
        print("No stored family measures (desc-FamilyMeasures) found.", file=sys.stderr)
        return 1
    content = calibrate(records, args.provisional, args.how)
    text = json.dumps(content, indent=4) + "\n"
    if args.dry_run:
        print(text)
    else:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Anchors of {len(records)} recording(s) written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
