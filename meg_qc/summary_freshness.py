"""Whether an analysis's summaries are up to date, the settings snapshot a
recording's metrics were computed with, and the parts the outputs of an
earlier MEEGqc lack.

A recording's summaries are made again when they are missing, of another
form (:data:`meg_qc.summary_recording.SUMMARY_FORMAT`) or made from another
SimpleMetrics file (:func:`summaries_fresh`); a dataset's when
:func:`dataset_stale` says why. Part of the summaries
(:mod:`meg_qc.summaries`, which acts on them).
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import meg_qc
from meg_qc.outputs import Found, Inventory, Recording, newest_first, read, select
from meg_qc.outputs.names import recording_from_raw, same_entities
from meg_qc.summary_dataset import dataset_sources
from meg_qc.summary_gqi2 import block_sha256
from meg_qc.summary_recording import SUMMARY_FORMAT, sha256_of
from meg_qc.summary_records import RunRecord, run_records

def summaries_fresh(record: RunRecord) -> bool:
    """A recording's summaries are there, of this version's form
    (:data:`SUMMARY_FORMAT`), and were made from its SimpleMetrics and its
    GQI 2 family measures as they are now (the measures change without the
    SimpleMetrics when only GQI 2's own settings changed)."""
    summary = record.files.get("Summary")
    if summary is None:
        return False
    try:
        content = read(summary)
    except Exception:
        return False
    if content.get("summary_format", 1) != SUMMARY_FORMAT:
        return False
    return (content.get("simple_metrics_sha256") == sha256_of(record.files.get("SimpleMetrics"))
            and block_sha256(content) == sha256_of(record.files.get("FamilyMeasures")))


def dataset_stale(inventory: Inventory, modality: str) -> Optional[str]:
    """Why a modality's dataset summaries must be built again, or None when
    they are up to date: no index, an index of another MEEGqc version, a
    recording with results but without summaries (added, or computed again
    since its summaries were made), a recording summarized since the index
    (added, or computed again: its summary files or its STD and PtP tables
    changed) or gone, a file the index lists missing."""
    found = select(inventory, "dataset_summary_index", modality=modality)
    current = _summarized(inventory, modality)
    unsummarized = _unsummarized(inventory, modality)
    if unsummarized:
        return f"{len(unsummarized)} recording(s) without up-to-date summaries, e.g. {unsummarized[0]}"
    if not found:
        return "no dataset summaries yet" if current else None
    try:
        index = read(found[0])
    except Exception as exc:
        return f"its index cannot be read ({type(exc).__name__})"
    return (_built_otherwise(index) or _recordings_changed(inventory, index, current)
            or _file_missing(inventory, index, modality))


def _summarized(inventory: Inventory, modality: str) -> Dict[str, Recording]:
    """The modality's recordings that have a Summary, by name."""
    return {f.recording.stem: f.recording for f in select(inventory, "recording_summary")
            if f.recording.modality == modality}


def _unsummarized(inventory: Inventory, modality: str) -> List[str]:
    """The modality's recordings with results whose summaries are not up to
    date (:func:`summaries_fresh`), by name."""
    return sorted(record.recording.stem for record in run_records(inventory).values()
                  if record.recording.modality == modality and not summaries_fresh(record))


def _built_otherwise(index: dict) -> Optional[str]:
    """Why a dataset summary index is not this version's: another MEEGqc
    version built it, or another form of the summaries; None when it is."""
    if index.get("meegqc_version") != meg_qc.__version__:
        return f"built by MEEGqc {index.get('meegqc_version')}, this is {meg_qc.__version__}"
    if index.get("summary_format", 1) != SUMMARY_FORMAT:
        return f"of form {index.get('summary_format', 1)}, this version writes form {SUMMARY_FORMAT}"
    return None


def _recordings_changed(inventory: Inventory, index: dict, current: Dict[str, Recording]) -> Optional[str]:
    """How the recordings summarized now (``current``) differ from those the
    index lists: one added, one gone, or one computed or summarized again
    (its files' hashes); None when they are the same."""
    listed = {r.get("recording"): r for r in index.get("recordings", [])}
    added = sorted(set(current) - set(listed))
    gone = sorted(set(listed) - set(current))
    if added:
        return f"{len(added)} recording(s) summarized since, e.g. {added[0]}"
    if gone:
        return f"{len(gone)} recording(s) no longer there, e.g. {gone[0]}"
    for stem, recording in sorted(current.items()):
        if dataset_sources(inventory, recording) != listed[stem].get("sources"):
            return f"{stem} was computed or summarized again"
    return None


def _file_missing(inventory: Inventory, index: dict, modality: str) -> Optional[str]:
    """A file the index lists that is not there; None when every one is."""
    for entry in index.get("files", []):
        values = {k: v for k, v in entry.items() if k != "kind"}
        if not select(inventory, entry.get("kind"), modality=modality, **values):
            return f"its {entry.get('kind')} file is missing"
    return None

# --------------------------------------------------------------------------- #
# The settings snapshot of a recording
# --------------------------------------------------------------------------- #
def settings_of(inventory: Inventory, recording: Recording) -> Optional[Found]:
    """The settings snapshot a recording's metrics were computed with, as an
    analysis folder records it: the newest snapshot whose list of recordings
    (``used_settings_recordings``) names the recording's raw file; None when
    none does."""
    snapshots = {f.param("stamp"): f for f in select(inventory, "used_settings")}
    for listing in newest_first(select(inventory, "used_settings_recordings")):
        if listing.param("stamp") in snapshots and _lists(listing, recording):
            return snapshots[listing.param("stamp")]
    return None


def _lists(listing: Found, recording: Recording) -> bool:
    """True when a snapshot's list of recordings names ``recording``'s raw file."""
    try:
        content = read(listing)
    except Exception:
        return False
    return any(_names(name, recording) for names in (content or {}).values() for name in (names or []))


def _names(raw_name: str, recording: Recording) -> bool:
    """True when the raw file ``raw_name`` is ``recording``: the same
    entities, an index's label compared as the number it is. Versions up to
    1.1.0 named the outputs through ancpbids, which wrote ``run-1`` for a raw
    ``run-01`` (MEEGqc 1.0.7 and 1.1.0 on ds_eeg_example_1); today's names
    keep the raw labels."""
    try:
        raw = recording_from_raw(raw_name, recording.modality)
    except (KeyError, ValueError):
        return False
    return same_entities(raw.entities, recording.entities)

# --------------------------------------------------------------------------- #
# What the outputs of an earlier MEEGqc lack
# --------------------------------------------------------------------------- #
def absent_parts(record: RunRecord) -> Tuple[str, ...]:
    """The parts a recording's outputs lack because an earlier MEEGqc computed
    them: its digitization table, its aperiodic slope (when its PSD is
    there). Its summaries say so (null, or no ``aperiodic_*`` values)."""
    out = []
    if "Digitization" not in record.found:
        out.append("digitization")
    if "PSDs" in record.found and "PSDAperiodic" not in record.found:
        out.append("aperiodic slope")
    return tuple(out)


def absent_in(records: Dict[str, RunRecord], done: List[str]) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    """The recordings summarized (``done``, their names) with the parts their
    outputs lack (:func:`absent_parts`)."""
    by_name = {record.recording.stem: record for record in records.values()}
    pairs = ((name, absent_parts(by_name[name])) for name in done)
    return tuple((name, parts) for name, parts in pairs if parts)


def absent_counts(absent) -> Dict[str, int]:
    """How many recordings of :attr:`Summarized.absent` lack each part, in
    the order :func:`absent_parts` names them (parts no recording lacks left
    out)."""
    counts = Counter(part for _name, parts in absent for part in parts)
    return {part: counts[part] for part in ("digitization", "aperiodic slope") if counts[part]}


def absent_said(absent) -> List[str]:
    """:func:`absent_counts` in words, one phrase per part ("2 of them with
    no digitization (computed by an earlier MEEGqc)"), for a message about
    the recordings just summarized."""
    return [f"{n} of them with no {part} (computed by an earlier MEEGqc)"
            for part, n in absent_counts(absent).items()]
