"""The ``dataset_description.json`` of MEEGqc's output, written in one place.

BIDS asks every derivative dataset for a description: its ``Name``, the
``BIDSVersion`` it follows, ``DatasetType`` ``"derivative"`` and
``GeneratedBy``, the list of the programs that produced it. MEEGqc writes it
whenever it writes into an analysis folder (the calculation, the reports, the
Global Quality Index), in that folder and in the MEEGqc folder it belongs to,
which is the derivative dataset: in non-profile mode both are
``derivatives/MEEGqc``; a profile's ``derivatives/MEEGqc/profiles/<id>`` has
its own description, and ``derivatives/MEEGqc`` keeps the history of all its
profiles.

``GeneratedBy`` keeps every MEEGqc version that wrote into the folder, each
with what it did, so an output computed by one version and given reports by
a later one says so. A new version adds an entry; it never replaces one.

MEEGqc 1.2 and earlier let ancpbids write this file, which copied the raw
dataset's own description into it (its Name, Authors, DOI) under a single
``GeneratedBy`` without a version. Those fields are not the derivative's and
are not kept; the raw dataset's DOI becomes ``SourceDatasets``.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import List, Optional

from meg_qc.outputs.location import holding_meegqc_folder, profiles_folder

#: The program in GeneratedBy.
GENERATOR = "MEEGqc"
#: Where its code is.
CODE_URL = "https://github.com/ANCPLabOldenburg/MEEGqc"
#: The BIDS version the description follows.
BIDS_VERSION = "1.10.0"
#: What a version did is written as "<lead><step>, <step>.".
_LEAD = "Written by this version: "


def _read(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _steps(entry: dict) -> List[str]:
    text = str(entry.get("Description") or "")
    if not text.startswith(_LEAD):
        return []
    return [s.strip() for s in text[len(_LEAD):].rstrip(".").split(",") if s.strip()]


def _computed_by(folder: Path) -> List[str]:
    """The versions that computed what ``folder`` holds, oldest first, from
    the profile manifests: the folder's own and, in a MEEGqc folder, each
    profile's (a manifest names the version that last computed its folder)."""
    manifests = [folder / "profile_manifest.json",
                 *sorted(Path(profiles_folder(folder)).glob("*/profile_manifest.json"))]
    found = []
    for manifest in map(_read, manifests):
        if manifest.get("meg_qc_version"):
            found.append((str(manifest.get("timestamp") or ""), str(manifest["meg_qc_version"])))
    versions: List[str] = []
    for _, version in sorted(found, key=lambda item: item[0]):
        if version not in versions:
            versions.append(version)
    return versions


def _meegqc_entries(existing: dict) -> List[dict]:
    """The GeneratedBy entries MEEGqc wrote in an earlier description (with a
    version). None in a copy of the raw description, nor in the stub 1.2.0's
    plotting wrote ("MEG QC Pipeline")."""
    entries = existing.get("GeneratedBy")
    if isinstance(entries, dict):
        entries = [entries]
    return [dict(e) for e in entries or [] if isinstance(e, dict)
            and e.get("Name") == GENERATOR and e.get("Version")]


def _history(existing: dict, folder: Path) -> List[dict]:
    """The GeneratedBy entries kept from an earlier description: MEEGqc's,
    with a version. Without any, the versions in the profile manifests start
    the history (see :func:`_computed_by`)."""
    kept = _meegqc_entries(existing)
    if kept:
        return kept
    return [{"Name": GENERATOR, "Version": version, "CodeURL": CODE_URL,
             "Description": f"{_LEAD}calculation."} for version in _computed_by(folder)]


def _source_datasets(dataset_path: Optional[str], existing: dict) -> list:
    if existing.get("SourceDatasets"):
        return existing["SourceDatasets"]
    raw = _read(Path(dataset_path) / "dataset_description.json") if dataset_path else {}
    doi = str(raw.get("DatasetDOI") or "").strip()
    if not doi:
        return []
    return [{"DOI": doi if doi.lower().startswith("doi:") else f"doi:{doi}"}]


def describe(folder, dataset_path: Optional[str] = None, step: str = "") -> dict:
    """The description ``folder`` (an analysis folder or the MEEGqc folder)
    should hold after ``step`` (``calculation``, ``subject reports``,
    ``Global Quality Index``...)."""
    from meg_qc import __version__

    folder = Path(folder)
    existing = _read(folder / "dataset_description.json")
    history = _history(existing, folder)
    if not history or history[-1].get("Version") != __version__:
        history.append({"Name": GENERATOR, "Version": __version__, "CodeURL": CODE_URL})
    current = history[-1]
    steps = _steps(current)
    if step and step not in steps:
        steps.append(step)
    if steps:
        current["Description"] = _LEAD + ", ".join(steps) + "."
    raw = _read(Path(dataset_path) / "dataset_description.json") if dataset_path else {}
    # A name is kept only from MEEGqc's own description (the user may have
    # edited it), never from a copy of the raw one or an older stub.
    name = existing.get("Name") if _meegqc_entries(existing) else None
    if not name:
        source = str(raw.get("Name") or (Path(dataset_path).name if dataset_path else "")).strip()
        name = f"MEEGqc quality assessment and control of {source}" if source else "MEEGqc quality assessment and control"
    out = {"Name": name, "BIDSVersion": BIDS_VERSION, "DatasetType": "derivative",
           "GeneratedBy": history}
    sources = _source_datasets(dataset_path, existing)
    if sources:
        out["SourceDatasets"] = sources
    return out


def described_folders(megqc_root) -> List[Path]:
    """The folders whose description an analysis in ``megqc_root`` keeps:
    ``megqc_root`` and, for a profile, the MEEGqc folder that holds it."""
    holder = holding_meegqc_folder(megqc_root)
    return [Path(megqc_root)] + ([Path(holder)] if holder else [])


def _write_one(folder: Path, dataset_path: Optional[str], step: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "dataset_description.json"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{dt.datetime.now().strftime('%H%M%S%f')}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(describe(folder, dataset_path, step), fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def write_description(megqc_root, dataset_path: Optional[str] = None, step: str = "") -> Path:
    """Write the description of every folder in :func:`described_folders`
    after ``step`` (see :func:`describe`), each atomically. Returns
    ``<megqc_root>/dataset_description.json``."""
    written = [_write_one(folder, dataset_path, step) for folder in described_folders(megqc_root)]
    return written[0]


def _leave_as_is(path) -> None:
    """ancpbids' writer for the description: write nothing (MEEGqc writes it)."""


def keep_description(derivative) -> None:
    """Stop ancpbids from writing ``derivative``'s description (it would copy
    the raw dataset's into it): :func:`write_description` writes it. The
    file keeps its name: a partly written older output can leave it blank,
    and ancpbids would then take the folder's path for the file's."""
    description = getattr(derivative, "dataset_description", None)
    if description is not None:
        if not getattr(description, "name", None):
            description.name = "dataset_description.json"
        description.content = _leave_as_is
