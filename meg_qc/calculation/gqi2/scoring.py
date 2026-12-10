"""GQI 2's scoring (plan 9.6c): from a recording's stored family measures
(:mod:`meg_qc.calculation.gqi2.measures`) to its GQI 2, its two groups and
each family's score, in seconds and without the metrics.

* Each scored measure between two anchors in its own unit, linear between
  them: ``100 * clip((bad - m) / (bad - good), 0, 1)``, floored at 1 (lower is
  better for every measure). A family of two measures (line noise) scores
  their geometric mean.
* GQI 2 is the weighted geometric mean of the family scores, ``prod(s **
  w)``, the weights summing to 1 over the modality's families (equal by
  default): close to the arithmetic mean when the families are alike, while
  a collapsed family drags it down. The groups, Signal integrity and
  Physiological artifacts, the same over their own families.
* A family that applies but was not measured (or was left out) takes its
  typical score on the calibration corpus (``missing = typical``), and the
  GQI gets a range, its value with every such family at the corpus' 5th and
  at its 95th percentile score; ``missing = ignore`` leaves it out and scales
  the other weights up.
* The STANDARD GQI 2 is the version's own: its anchors (:data:`ANCHORS_FILE`,
  per modality, frozen with the version), equal weights, ``missing =
  typical``, every reference counted. Settings that change any of it make a
  CUSTOM GQI 2, scored beside the standard one, which is always there.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from meg_qc.calculation.gqi2.definitions import (
    DEFINITION, FAMILIES, GQI_VERSION, GROUPS, LEFT_OUT, MEASURED, MISSING, SCORED,
)

#: The standard anchors and typical scores of this GQI version, per
#: modality, with where they came from (scripts/gqi2_calibration.py writes it).
ANCHORS_FILE = Path(__file__).with_name("anchors.json")
#: The lowest score a family gets: a collapsed family still leaves a GQI.
FLOOR = 1.0


@lru_cache(maxsize=None)
def standard_anchors(path: str = str(ANCHORS_FILE)) -> dict:
    """The anchors file (:data:`ANCHORS_FILE`), read once."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def measure_score(value: Optional[float], good: float, bad: float) -> Optional[float]:
    """A measure's score from 1 to 100 between its anchors; None for no value."""
    if value is None or not math.isfinite(value):
        return None
    share = (bad - value) / (bad - good)
    return max(FLOOR, 100.0 * min(max(share, 0.0), 1.0))


def geometric_mean(scores: Dict[str, float], weights: Dict[str, float]) -> Optional[float]:
    """The weighted geometric mean of ``scores`` (their weights scaled to
    sum to 1 over them); None when no score has weight."""
    total = sum(weights.get(name, 0.0) for name in scores)
    if not scores or total <= 0:
        return None
    return math.exp(sum(weights.get(name, 0.0) / total * math.log(s) for name, s in scores.items()))


def family_score(measures: Dict[str, Optional[float]], family: str, anchors: Dict[str, dict]) -> Optional[float]:
    """A family's score: its measures' scores' geometric mean; None when one is missing."""
    scores = [measure_score(measures.get(m), anchors[m]["good"], anchors[m]["bad"]) for m in SCORED[family]]
    if any(s is None for s in scores):
        return None
    return math.exp(sum(math.log(s) for s in scores) / len(scores))


class Definition:
    """What a GQI 2 is scored with: each measure's anchors, each family's
    weight, the rule for a missing family, each family's typical score and
    its corpus' 5th and 95th percentile, whether synthetic references count,
    and whether it is the standard."""

    def __init__(self, anchors: dict, weights: dict, missing: str, typical: dict, exclude_synthetic: bool,
                 standard: bool, why_custom: Tuple[str, ...] = ()):
        self.anchors = anchors
        self.weights = weights
        self.missing = missing
        self.typical = typical
        self.exclude_synthetic = exclude_synthetic
        self.standard = standard
        self.why_custom = why_custom


def _modality_block(modality: str, anchors_file: Optional[dict] = None) -> dict:
    found = (anchors_file or standard_anchors())["modalities"]
    return found[modality]


def _custom_anchors(settings: dict) -> List[str]:
    """The anchors the settings give (``good_<measure>``, ``bad_<measure>``)."""
    return [f"{end}_{measure}" for measure, ends in (settings.get("anchors") or {}).items()
            for end in ("good", "bad") if ends.get(end) is not None]


def why_custom(settings: Optional[dict]) -> Tuple[str, ...]:
    """What in the settings makes GQI 2 custom (nothing: the standard)."""
    settings = settings or {}
    out = []
    weights = list((settings.get("weights") or {}).values())
    if weights and any(w != weights[0] for w in weights):
        out.append("weights other than equal")
    out += _custom_anchors(settings)
    if settings.get("missing", "typical") != "typical":
        out.append(f"missing = {settings['missing']}")
    if settings.get("exclude_synthetic_references"):
        out.append("exclude_synthetic_references")
    return tuple(out)


def _with_custom_anchors(anchors: Dict[str, dict], settings: dict) -> Dict[str, dict]:
    """``anchors`` with those the settings give in their place (for the
    measures of the modality)."""
    for measure, ends in (settings.get("anchors") or {}).items():
        for end in ("good", "bad"):
            if measure in anchors and ends.get(end) is not None:
                anchors[measure][end] = float(ends[end])
    return anchors


def definition_of(modality: str, settings: Optional[dict] = None, standard: bool = True,
                  anchors_file: Optional[dict] = None) -> Definition:
    """The standard definition of GQI 2 for ``modality``, or (``standard``
    False) the one ``settings`` (``[GlobalQualityIndex]`` as
    :func:`meg_qc.calculation.settings_reading.gqi2_settings` reads it) make."""
    block = _modality_block(modality, anchors_file)
    anchors = {m: dict(block["anchors"][m]) for m in block["anchors"]}
    typical = {f: dict(block["families"][f]) for f in block["families"]}
    if standard or not settings:
        return Definition(anchors, {f: 1.0 for f in FAMILIES}, "typical", typical, False, True)
    return Definition(_with_custom_anchors(anchors, settings), dict(settings.get("weights") or {f: 1.0 for f in FAMILIES}),
                      settings.get("missing", "typical"), typical,
                      bool(settings.get("exclude_synthetic_references")), False, why_custom(settings))


def status_of(record: Optional[dict], exclude_synthetic: bool) -> str:
    """A family's status as the definition counts it: a synthetic reference
    left out when the definition excludes them."""
    status = (record or {}).get("status", MISSING)
    if status == MEASURED and exclude_synthetic and (record or {}).get("synthetic"):
        return LEFT_OUT
    return status


def _families(record: dict, definition: Definition, families: Iterable[str]) -> Dict[str, dict]:
    """Each family of ``families``: its status, its measures and its score."""
    out = {}
    for family in families:
        found = (record.get("families") or {}).get(family) or {}
        status = status_of(found, definition.exclude_synthetic)
        measures = dict(found.get("measures") or {})
        score = family_score(measures, family, definition.anchors) if status == MEASURED else None
        if status == MEASURED and score is None:
            status = MISSING
        out[family] = {"status": status, "score": None if score is None else round(score, 2),
                       "measures": measures, "weight": definition.weights.get(family, 0.0),
                       "anchors": {m: definition.anchors[m] for m in SCORED[family]}}
    return out


def combine(families: Dict[str, dict], definition: Definition, names: Iterable[str]) -> dict:
    """The weighted geometric mean of the families ``names`` (a missing one
    at its typical score, or left out), with its range: ``{"score", "low",
    "high", "missing"}``."""
    names = list(names)
    scored = {f: families[f]["score"] for f in names if families[f]["score"] is not None}
    missing = [f for f in names if families[f]["score"] is None]
    if definition.missing == "ignore" or not missing:
        value = geometric_mean(scored, definition.weights)
        return {"score": _rounded(value), "low": _rounded(value), "high": _rounded(value), "missing": missing}
    ends = {}
    for end in ("typical", "p5", "p95"):
        ends[end] = geometric_mean({**scored, **{f: definition.typical[f][end] for f in missing}},
                                   definition.weights)
    return {"score": _rounded(ends["typical"]), "low": _rounded(ends["p5"]), "high": _rounded(ends["p95"]),
            "missing": missing}


def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 2)


def score(record: dict, definition: Definition) -> dict:
    """A recording's GQI 2 under ``definition``, from its stored family
    measures: the whole score and its range, the two groups, each family."""
    names = DEFINITION[record.get("modality", "meg")]
    families = _families(record, definition, names)
    whole = combine(families, definition, names)
    groups = {group: combine(families, definition, [f for f in members if f in names])
              for group, members in GROUPS.items()}
    return {"GQI": whole["score"], "range": [whole["low"], whole["high"]], "missing": whole["missing"],
            "groups": groups, "families": families, "standard": definition.standard,
            "custom_because": list(definition.why_custom)}


def score_recording(record: dict, settings: Optional[dict] = None, anchors_file: Optional[dict] = None) -> dict:
    """A recording's GQI 2: the standard one, and the custom one beside it
    when the settings make one (``custom``, else None)."""
    modality = record.get("modality", "meg")
    anchors = anchors_file or standard_anchors()
    out = {"gqi_version": GQI_VERSION, "measures_version": record.get("measures_version"),
           "measures_meegqc_version": record.get("meegqc_version"),
           "anchors": {"provisional": bool(anchors.get("provisional")), "origin": anchors.get("origin")},
           "standard": score(record, definition_of(modality, anchors_file=anchors)), "custom": None,
           "usable": record.get("usable") or {}}
    if why_custom(settings):
        out["custom"] = score(record, definition_of(modality, settings, standard=False, anchors_file=anchors))
    return out


def rescore(records: Iterable[dict], settings: Optional[dict] = None,
            anchors_file: Optional[dict] = None) -> List[dict]:
    """GQI 2 scored again from stored family measures (any settings, any
    anchors file of a GQI 2 version): one score per record."""
    return [score_recording(r, settings, anchors_file) for r in records]
