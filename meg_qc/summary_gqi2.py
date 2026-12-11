"""GQI 2's family measures in a recording's summaries (MEEGqc plan section
9, step M4b.0): the block of its Summary (``gqi2_measures``,
:func:`gqi2_block`) and its ``gqi2_*`` columns of the dataset's
DatasetRecordings (:func:`gqi2_columns`).

What is held here, and what is not. The family measures are the
calculation's: computed with the recording's metrics and stored beside them
(``desc-FamilyMeasures``), they change only when the recording is computed
again, and a Summary made from them is made again then (the record's
SHA-256 in the block: :func:`meg_qc.summary_freshness.summaries_fresh`).
GQI 2's scores are not held: they belong to a GQI attempt (its anchors, its
weights, its rule for a missing family, the references it counts), and the
``globalqualityindex`` command makes a new attempt from the same stored
measures without computing them again, so a score held here would be an
earlier attempt's once a later one is made. The reports read the scores of
the attempt they show from that attempt's files (:mod:`meg_qc.gqi2_reading`),
as they read GQI 1's grades from its table and its measures (``gqi_measures``)
from the Summary.

The block is the record with its lists left out (the channels' names, the
lost segments, the intervals, the frequencies measured: the subject report
reads them from the record itself, :func:`meg_qc.gqi2_reading.family_measures`):
each family's status, value, why, unit, scored measures, per-type values and
single values (reference source, blink time, muscle seconds, head
displacement, line frequency...), the usable time and channels, and the
versions and settings that computed them. A recording computed before GQI 2
(MEEGqc 1.2.0 or earlier) has no record: its block is None and its columns
``n/a``.

Part of the summaries (:mod:`meg_qc.summaries`, which writes them); imports
:mod:`meg_qc.outputs`, GQI 2's definitions (pure data) and the hash of
:mod:`meg_qc.summary_recording`.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from meg_qc.calculation.gqi2.definitions import EXTRA_COLUMNS, FAMILIES, MEASURE_COLUMNS, TYPE_COLUMNS
from meg_qc.outputs import Found, read
from meg_qc.summary_recording import sha256_of

#: The block's key in a recording's Summary.
KEY = "gqi2_measures"
#: Before every column of GQI 2 in DatasetRecordings.
PREFIX = "gqi2_"
#: The record's keys the block keeps as they are (the settings hold a list:
#: the environmental frequencies, which say what was measured).
_KEPT_WHOLE = ("settings", "channel_types", "definition", "usable")


def without_lists(value):
    """``value`` with every list left out, at any depth; a dictionary that
    held only lists (or nothing) left out too."""
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        if isinstance(item, (list, tuple)):
            continue
        kept = without_lists(item)
        if not (isinstance(kept, dict) and not kept):
            out[key] = kept
    return out


def gqi2_block(found: Optional[Found]) -> Optional[dict]:
    """A Summary's ``gqi2_measures`` from the recording's family measures
    record ``found`` (the module says what it holds); None without one. A
    record that cannot be read gives its SHA-256 and why (``unreadable``)."""
    if found is None:
        return None
    sha = sha256_of(found)
    try:
        record = read(found)
        if not isinstance(record, dict):
            raise ValueError(f"it holds a JSON {type(record).__name__}, not a record")
    except Exception as exc:  # a file a crash left torn: said, never read as measures
        return {"family_measures_sha256": sha, "unreadable": f"{type(exc).__name__}: {exc}"}
    block = {key: _kept(key, value) for key, value in record.items() if key != "description"}
    block["family_measures_sha256"] = sha
    return block


def _kept(key: str, value):
    """What the block keeps of the record's ``key`` (in the record's order)."""
    if key in _KEPT_WHOLE:
        return value
    if key == "families":
        return {family: without_lists(content) for family, content in value.items()}
    return without_lists(value)


def block_sha256(summary: dict) -> Optional[str]:
    """The SHA-256 of the family measures record a Summary's block was made
    from; None when it was made without one (or before the block was)."""
    return _dict(summary.get(KEY)).get("family_measures_sha256")


# --------------------------------------------------------------------------- #
# DatasetRecordings
# --------------------------------------------------------------------------- #
#: Each family's status column.
STATUS_COLUMNS: Tuple[str, ...] = tuple(f"{PREFIX}{family}_status" for family in FAMILIES)
#: The columns of a channel type's own values, on the row of that type:
#: (family, the type record's key, column).
ROW_TYPE_COLUMNS: Tuple[Tuple[str, str, str], ...] = tuple(
    (family, key, f"{PREFIX}{family}_type_{ending}") for family, key, ending in TYPE_COLUMNS)
#: The text columns (every other one holds a number).
TEXT_COLUMNS: Tuple[str, ...] = STATUS_COLUMNS + tuple(
    f"{PREFIX}{column}" for _family, _key, column in EXTRA_COLUMNS if column.endswith("_source"))
#: Every column, in DatasetRecordings' order (:mod:`meg_qc.outputs.columns` describes them).
COLUMNS: Tuple[str, ...] = (
    (f"{PREFIX}measures_version",) + STATUS_COLUMNS
    + tuple(f"{PREFIX}{column}" for column in MEASURE_COLUMNS.values())
    + tuple(f"{PREFIX}{column}" for _family, _key, column in EXTRA_COLUMNS)
    + (f"{PREFIX}usable_time_percent", f"{PREFIX}usable_channels_percent")
    + tuple(column for _family, _key, column in ROW_TYPE_COLUMNS))


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def gqi2_columns(block: Optional[dict], ch_type: str) -> Dict[str, object]:
    """A recording's ``gqi2_*`` columns of DatasetRecordings on its row of
    ``ch_type``, from its Summary's block (None: every one missing): its
    family measures, which are the recording's on each of its rows, and the
    values of ``ch_type`` itself."""
    block = _dict(block)
    families = {family: _dict(_dict(block.get("families")).get(family)) for family in FAMILIES}
    scored = {m: value for record in families.values() for m, value in _dict(record.get("measures")).items()}
    usable = _dict(block.get("usable"))
    out: Dict[str, object] = {f"{PREFIX}measures_version": block.get("measures_version")}
    out.update({f"{PREFIX}{family}_status": families[family].get("status") for family in FAMILIES})
    out.update({f"{PREFIX}{column}": scored.get(measure) for measure, column in MEASURE_COLUMNS.items()})
    out.update({f"{PREFIX}{column}": families[family].get(key) for family, key, column in EXTRA_COLUMNS})
    out[f"{PREFIX}usable_time_percent"] = usable.get("percent_time")
    out[f"{PREFIX}usable_channels_percent"] = usable.get("percent_channels")
    out.update({column: _dict(_dict(families[family].get("types")).get(ch_type)).get(key)
                for family, key, column in ROW_TYPE_COLUMNS})
    return out
