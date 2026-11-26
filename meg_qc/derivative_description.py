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
are not kept; the raw dataset's DOI becomes ``SourceDatasets``. No output is
written through ancpbids any more (roadmap M2.2, decision D1).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import List

from meg_qc.outputs import Analysis, Found, found_for, path_for, read, write
from meg_qc.outputs.kinds import DESCRIPTION_FILE
from meg_qc.outputs.location import profiles_folder

#: The program in GeneratedBy.
GENERATOR = "MEEGqc"
#: Where its code is.
CODE_URL = "https://github.com/ANCPLabOldenburg/MEEGqc"
#: The BIDS version the description follows.
BIDS_VERSION = "1.10.0"
#: What a version did is written as "<lead><step>, <step>.".
_LEAD = "Written by this version: "


def _read(found: Found) -> dict:
    """The JSON object an output holds (a description, a profile manifest),
    read through :func:`meg_qc.outputs.read`; {} when there is no such file
    or it cannot be read, so an unreadable description starts a new one
    rather than stopping the run that writes it."""
    if not found.path.is_file():
        return {}
    try:
        data = read(found)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _raw_description(dataset) -> dict:
    """The raw dataset's own description (an input, not an output: read
    here, not through :mod:`meg_qc.outputs`); {} without one."""
    try:
        with open(Path(dataset) / DESCRIPTION_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _steps(entry: dict) -> List[str]:
    text = str(entry.get("Description") or "")
    if not text.startswith(_LEAD):
        return []
    return [s.strip() for s in text[len(_LEAD):].rstrip(".").split(",") if s.strip()]


def _described(analysis: Analysis, kind: str) -> List[Analysis]:
    """The analyses whose results the description ``kind`` of ``analysis``
    describes: the folder it is in (the analysis folder for ``description``,
    the MEEGqc folder above a profile for ``holder_description``) and, in a
    MEEGqc folder, each of its profiles."""
    folder = Path(analysis.root if kind == "description" else analysis.holder)
    own = analysis if kind == "description" else replace(
        analysis, root=folder, source=folder, holder=None, external_root=None, profile=None)
    profiles = Path(profiles_folder(folder))
    others = sorted(p for p in profiles.iterdir() if p.is_dir()) if profiles.is_dir() else []
    return [own] + [replace(analysis, root=p, source=p, holder=folder, external_root=None, profile=p.name)
                    for p in others]


def _computed_by(analyses: List[Analysis]) -> List[str]:
    """The versions that computed what ``analyses`` hold, oldest first, from
    their profile manifests (a manifest names the version that last computed
    its folder)."""
    found = []
    for manifest in (_read(found_for(a, "profile_manifest")) for a in analyses):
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


def _history(existing: dict, analyses: List[Analysis]) -> List[dict]:
    """The GeneratedBy entries kept from an earlier description: MEEGqc's,
    with a version. Without any, the versions in the profile manifests start
    the history (see :func:`_computed_by`)."""
    kept = _meegqc_entries(existing)
    if kept:
        return kept
    return [{"Name": GENERATOR, "Version": version, "CodeURL": CODE_URL,
             "Description": f"{_LEAD}calculation."} for version in _computed_by(analyses)]


def _source_datasets(raw: dict, existing: dict) -> list:
    if existing.get("SourceDatasets"):
        return existing["SourceDatasets"]
    doi = str(raw.get("DatasetDOI") or "").strip()
    if not doi:
        return []
    return [{"DOI": doi if doi.lower().startswith("doi:") else f"doi:{doi}"}]


def describe(analysis: Analysis, kind: str = "description", step: str = "") -> dict:
    """The description ``kind`` of ``analysis`` (``description``, its own;
    ``holder_description``, the MEEGqc folder's above a profile) should hold
    after ``step`` (``calculation``, ``subject reports``, ``Global Quality
    Index``...)."""
    from meg_qc import __version__

    existing = _read(found_for(analysis, kind))
    history = _history(existing, _described(analysis, kind))
    if not history or history[-1].get("Version") != __version__:
        history.append({"Name": GENERATOR, "Version": __version__, "CodeURL": CODE_URL})
    current = history[-1]
    steps = _steps(current)
    if step and step not in steps:
        steps.append(step)
    if steps:
        current["Description"] = _LEAD + ", ".join(steps) + "."
    raw = _raw_description(analysis.dataset)
    # A name is kept only from MEEGqc's own description (the user may have
    # edited it), never from a copy of the raw one or an older stub.
    name = existing.get("Name") if _meegqc_entries(existing) else None
    if not name:
        source = str(raw.get("Name") or Path(analysis.dataset).name).strip()
        name = f"MEEGqc quality assessment and control of {source}" if source else "MEEGqc quality assessment and control"
    out = {"Name": name, "BIDSVersion": BIDS_VERSION, "DatasetType": "derivative",
           "GeneratedBy": history}
    sources = _source_datasets(raw, existing)
    if sources:
        out["SourceDatasets"] = sources
    return out


def _description_kinds(analysis: Analysis) -> List[str]:
    return ["description"] + (["holder_description"] if analysis.holder is not None else [])


def described_folders(analysis: Analysis) -> List[Path]:
    """The folders whose description ``analysis`` keeps: its own and, for a
    profile, the MEEGqc folder that holds it."""
    return [path_for(analysis, kind).parent for kind in _description_kinds(analysis)]


def write_description(analysis: Analysis, step: str = "") -> Path:
    """Write every description ``analysis`` keeps (:func:`described_folders`)
    after ``step`` (see :func:`describe`), each atomically (through
    :func:`meg_qc.outputs.write`). Returns the analysis's own."""
    written = [write(analysis, kind, describe(analysis, kind, step)) for kind in _description_kinds(analysis)]
    return written[0]
