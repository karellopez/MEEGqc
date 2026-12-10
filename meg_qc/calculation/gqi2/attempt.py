"""GQI 2 in a GQI attempt, beside GQI 1: every recording's stored family
measures (``desc-FamilyMeasures``) scored (:mod:`meg_qc.calculation.gqi2.scoring`),
its score written in the attempt's folder (``desc-GlobalQualityIndex2Attempt<N>``,
JSON) and one table per modality beside GQI 1's
(``desc-GlobalQualityIndex2Attempt<N>_<modality>.tsv``), each channel type
its own columns. Made by every attempt, the calculation's and the
``globalqualityindex`` command's, which scores the stored measures again
without the metrics. A recording without stored measures (calculated by
MEEGqc 1.2.0 or earlier) has no GQI 2: said."""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from meg_qc.calculation.gqi2.definitions import CHANNEL_TYPES, FAMILIES, GROUPS
from meg_qc.calculation.gqi2.scoring import score_recording
from meg_qc.outputs import Analysis, Recording, listed_as, listed_name, path_for, read, select, write
from meg_qc.outputs.kinds import MODALITIES

#: Each family's measure in the table, named by its unit (dB of power
#: above the background is the same number as of the amplitude).
_MEASURE_COLUMNS = {
    "channels": "channels_percent", "segments": "segments_percent", "line_noise": "line_noise_level_db",
    "line_noise_extent": "line_noise_extent_percent", "cardiac": "cardiac_percent", "ocular": "ocular_percent",
    "muscle": "muscle_percent", "head_motion": "head_motion_percent",
}
#: Each channel type's own columns: (family, the type record's key, the column's ending).
_TYPE_COLUMNS = (
    ("channels", "percent", "percent"), ("channels", "percent_flat", "flat_percent"),
    ("channels", "percent_unusually_variable", "unusually_variable_percent"),
    ("segments", "percent", "percent"), ("line_noise", "level_db", "level_db"),
    ("line_noise", "extent_percent", "extent_percent"), ("cardiac", "percent", "percent"),
    ("ocular", "percent", "percent"),
)
#: Single values of a family's record in the table: (family, key, column).
_EXTRA_COLUMNS = (
    ("line_noise", "line_frequency", "line_frequency_hz"),
    ("cardiac", "reference_source", "cardiac_reference_source"),
    ("ocular", "reference_source", "ocular_reference_source"),
    ("ocular", "blink_time_percent", "ocular_blink_time_percent"),
    ("muscle", "seconds", "muscle_seconds"),
    ("head_motion", "max_displacement_mm", "head_motion_max_displacement_mm"),
    ("head_motion", "fd_mean_mm", "head_motion_fd_mean_mm"),
)


def _scores(row: dict, prefix: str, scored: Optional[dict]) -> None:
    """The whole score, its range and the groups', under ``prefix``."""
    scored = scored or {}
    low, high = (scored.get("range") or [None, None])
    row.update({f"{prefix}GQI2": scored.get("GQI"), f"{prefix}GQI2_low": low, f"{prefix}GQI2_high": high})
    for group in GROUPS:
        found = (scored.get("groups") or {}).get(group) or {}
        row.update({f"{prefix}{group}": found.get("score"), f"{prefix}{group}_low": found.get("low"),
                    f"{prefix}{group}_high": found.get("high")})


def _family_columns(row: dict, scored: dict, families: dict) -> None:
    """Each family's status, score and measures; each channel type's own values."""
    for family in FAMILIES:
        found = scored["families"].get(family) or {}
        row[f"{family}_status"] = found.get("status", (families.get(family) or {}).get("status", ""))
        row[f"{family}_score"] = found.get("score")
    for family in FAMILIES:
        for measure, value in ((families.get(family) or {}).get("measures") or {}).items():
            row[_MEASURE_COLUMNS[measure]] = value
    _type_columns(row, families)
    for family, key, column in _EXTRA_COLUMNS:
        row[column] = (families.get(family) or {}).get(key)


def _type_columns(row: dict, families: dict) -> None:
    """Each channel type's own columns (empty for a type the recording lacks)."""
    for kind in CHANNEL_TYPES:
        for family, key, ending in _TYPE_COLUMNS:
            types = (families.get(family) or {}).get("types") or {}
            row[f"{family}_{kind}_{ending}"] = (types.get(kind) or {}).get(key)


def table_row(recording: Recording, scored: dict, record: dict) -> dict:
    """One recording's row of a GQI 2 table."""
    row = {"task": recording.entity("task") or "", "run": recording.entity("run") or "",
           "session": recording.session or "", "subject": f"sub-{recording.subject}",
           "modality": recording.modality}
    _scores(row, "", scored["standard"])
    row["missing_families"] = ",".join(scored["standard"].get("missing") or [])
    _scores(row, "custom_", scored.get("custom"))
    row["custom_because"] = ",".join((scored.get("custom") or {}).get("custom_because") or [])
    _family_columns(row, scored["standard"], record.get("families") or {})
    usable = record.get("usable") or {}
    row.update({"usable_time_percent": usable.get("percent_time"),
                "usable_channels_percent": usable.get("percent_channels"),
                "anchors_provisional": scored["anchors"]["provisional"],
                "measures_version": record.get("measures_version")})
    return row


def write_attempt(analysis: Analysis, inventory, attempt: int, settings: Optional[dict] = None) -> int:
    """GQI 2 of attempt ``attempt``: every recording of ``inventory`` (a
    scan of ``analysis``) with stored family measures scored, its score and
    the tables written. ``settings``: ``[GlobalQualityIndex]``'s GQI 2
    settings (a custom GQI 2 beside the standard when they make one).
    Returns how many recordings were scored."""
    found = sorted(select(inventory, "family_measures"), key=lambda f: (listed_name(f), listed_as(f)))
    rows: Dict[str, List[dict]] = {}
    for measures in found:
        recording = measures.recording
        record = read(measures)
        scored = score_recording(record, settings)
        name = path_for(analysis, "gqi2_recording", recording, attempt=attempt).name
        write(analysis, "gqi2_recording", {"file_name": name, "measures_file": measures.path.name,
                                           "shown_version": (settings or {}).get("version", 1), **scored},
              recording=recording, attempt=attempt)
        rows.setdefault(recording.modality, []).append(table_row(recording, scored, record))
    for modality in MODALITIES:
        if rows.get(modality):
            write(analysis, "gqi2_table", pd.DataFrame(rows[modality]), attempt=attempt, modality=modality)
    without = len(select(inventory, "simple_metrics")) - len(found)
    print(f"GQI 2 of attempt {attempt}: {len(found)} recording(s) scored"
          + (f"; {without} without stored family measures (calculated before GQI 2) have none" if without > 0 else ""))
    return len(found)
