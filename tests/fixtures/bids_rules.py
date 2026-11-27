"""MEEGqc's own BIDS rules for its BIDS layout (MEEGQC_NEXT_ROUND_PLAN 14c:
validators help, MEEGqc's tests decide).

Written from the BIDS specification, not from MEEGqc's code, so the layout is
checked against an independent statement of the rules:

* every name inside the derivative dataset parses into BIDS entities
  (``key-label`` pairs, labels alphanumeric) in the specification's order,
  then a suffix and an extension;
* folders are BIDS folders: ``sub-<label>/[ses-<label>/]<datatype>/`` with a
  datatype MEEGqc writes (``meg``, ``eeg``, ``motion``), the file's ``sub``
  and ``ses`` those of its folders, and nothing but ``sub-*`` folders at the
  top;
* the description has the keys a derivative dataset's must have;
* every table has a JSON sidecar describing its columns, by BIDS
  inheritance (a JSON at the top of the dataset whose entities are a subset
  of the table's, with the same suffix), and it describes every column of
  the table;
* a README; the ``.bidsignore`` leaves out every file no BIDS rule defines
  (a motion file whose name carries an entity the motion rule lacks
  included) and none that one defines;
* the MEEGqc folder: its own description, README and ``.bidsignore``, which
  leaves out everything else at its top.

``python tests/fixtures/bids_rules.py <derivative dataset> [<MEEGqc folder>]``
prints what breaks a rule.
"""
from __future__ import annotations

import csv
import fnmatch
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

#: The entities in the order of the BIDS specification (schema 1.11.1,
#: ``rules.entities``, by their short names).
ENTITY_ORDER = ("sub", "tpl", "ses", "cohort", "sample", "task", "tracksys", "acq", "nuc", "voi", "ce", "trc",
                "stain", "rec", "dir", "run", "mod", "echo", "flip", "inv", "mt", "part", "proc", "hemi", "space",
                "split", "recording", "chunk", "atlas", "seg", "scale", "res", "den", "label", "desc")
#: The datatypes MEEGqc's BIDS layout writes.
DATATYPES = ("meg", "eeg", "motion")
#: The suffixes a BIDS rule defines in those datatypes (validated, not ignored).
BIDS_SUFFIXES = ("motion", "channels", "events", "physio")
#: The entities a suffix's rule allows, where MEEGqc's names may carry others
#: (schema 1.11.1, ``rules.files.raw.motion.motion``): a file whose name has
#: another is outside the rule, so ignored.
RULE_ENTITIES = {"motion": ("sub", "ses", "task", "tracksys", "acq", "run")}
#: A derivative dataset's description: REQUIRED, and what GeneratedBy needs.
REQUIRED_KEYS = ("Name", "BIDSVersion", "DatasetType", "GeneratedBy")
GENERATED_BY_KEYS = ("Name", "Version", "CodeURL")
#: The dataset's own files at its top.
OWN_FILES = ("dataset_description.json", "README", ".bidsignore")

_LABEL = re.compile(r"[a-zA-Z0-9]+")
_SUFFIX = re.compile(r"[a-zA-Z0-9]+")


def parse(name: str) -> Tuple[Optional[List[Tuple[str, str]]], Optional[str], Optional[str], List[str]]:
    """``(entities, suffix, extension, problems)`` of a file name."""
    problems = []
    stem, dot, rest = name.partition(".")
    if not dot:
        return None, None, None, [f"{name}: no extension"]
    tokens = stem.split("_")
    suffix = tokens.pop()
    if not _SUFFIX.fullmatch(suffix):
        problems.append(f"{name}: the suffix {suffix!r} is not alphanumeric")
    entities = []
    for token in tokens:
        key, sep, label = token.partition("-")
        if not sep or key not in ENTITY_ORDER:
            problems.append(f"{name}: {token!r} is not a BIDS entity")
            continue
        if not _LABEL.fullmatch(label):
            problems.append(f"{name}: the label of {key} is not alphanumeric ({label!r})")
        entities.append((key, label))
    ranks = [ENTITY_ORDER.index(k) for k, _ in entities]
    if ranks != sorted(ranks) or len(set(ranks)) != len(ranks):
        problems.append(f"{name}: entities not in BIDS order ({', '.join(k for k, _ in entities)})")
    return entities, suffix, dot + rest, problems


def _ignored(rel: str, lines: List[str]) -> bool:
    """Whether a ``.bidsignore`` of ``lines`` (gitignore patterns: a pattern
    without a slash matches the name at any depth; ``dir/`` a folder) leaves
    out ``rel``."""
    parts = rel.split("/")
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("/"):
            if any(fnmatch.fnmatchcase(part, line[:-1]) for part in parts[:-1]):
                return True
        elif "/" not in line:
            if any(fnmatch.fnmatchcase(part, line) for part in parts):
                return True
        elif fnmatch.fnmatchcase(rel, line.lstrip("/")):
            return True
    return False


def _lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []


def description_problems(path: Path) -> List[str]:
    if not path.is_file():
        return [f"{path.name}: missing"]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{path}: not JSON ({exc})"]
    problems = [f"{path}: no {key}" for key in REQUIRED_KEYS if not data.get(key)]
    if data.get("DatasetType") != "derivative":
        problems.append(f"{path}: DatasetType is {data.get('DatasetType')!r}, not 'derivative'")
    generated = data.get("GeneratedBy")
    if not isinstance(generated, list) or not generated:
        problems.append(f"{path}: GeneratedBy is not a list of programs")
    else:
        for entry in generated:
            problems += [f"{path}: a GeneratedBy entry has no {key}" for key in GENERATED_BY_KEYS
                         if not (isinstance(entry, dict) and entry.get(key))]
    if "SourceDatasets" in data and not (isinstance(data["SourceDatasets"], list) and data["SourceDatasets"]):
        problems.append(f"{path}: SourceDatasets is not a list of datasets")
    if any(value is None for value in data.values()):
        problems.append(f"{path}: a key holds null")
    return problems


def _files(folder: Path) -> List[str]:
    """POSIX relpaths of every file below ``folder`` (hidden ones only at its top: .bidsignore)."""
    out = []
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder).as_posix()
        if path.is_file() and not any(part.startswith(".") for part in rel.split("/")[:-1]):
            if not rel.rsplit("/", 1)[-1].startswith(".") or rel == ".bidsignore":
                out.append(rel)
    return out


def _sidecar_for(rel: str, top_json: Dict[str, Tuple[List[Tuple[str, str]], str]]) -> List[str]:
    """The JSON files at the top that apply to ``rel`` by BIDS inheritance."""
    entities, suffix, _ext, _ = parse(rel.rsplit("/", 1)[-1])
    own = set(entities or ())
    return [name for name, (ents, suf) in top_json.items() if suf == suffix and set(ents) <= own]


def dataset_problems(folder) -> List[str]:
    """What breaks MEEGqc's BIDS rules in the derivative dataset ``folder``."""
    folder = Path(folder)
    problems = description_problems(folder / "dataset_description.json")
    readme = folder / "README"
    if not readme.is_file() or len(readme.read_text(encoding="utf-8")) < 150:
        problems.append("README: missing or too short to say what the dataset holds")
    ignore = _lines(folder / ".bidsignore")
    if not ignore:
        problems.append(".bidsignore: missing or empty")
    for entry in sorted(folder.iterdir()):
        if entry.is_dir() and not entry.name.startswith(".") and not re.fullmatch(r"sub-[a-zA-Z0-9]+", entry.name):
            problems.append(f"{entry.name}/: a folder at the top that is not sub-<label>")
    top_json = {}
    rels = _files(folder)
    for rel in rels:
        if "/" not in rel and rel.endswith(".json") and rel not in OWN_FILES:
            entities, suffix, _ext, _ = parse(rel)
            top_json[rel] = (entities or [], suffix)
    for rel in rels:
        parts = rel.split("/")
        name = parts[-1]
        if len(parts) == 1 and name in OWN_FILES:
            continue
        entities, suffix, extension, found = parse(name)
        problems += found
        if entities is None:
            continue
        keys = dict(entities)
        if len(parts) == 1:
            if "sub" in keys:
                problems.append(f"{rel}: a subject's file at the top")
        else:
            folders = parts[:-1]
            expected_sub = [f"sub-{keys.get('sub')}"] + ([f"ses-{keys['ses']}"] if "ses" in keys else [])
            if folders[:-1] != expected_sub:
                problems.append(f"{rel}: not in sub-<label>/[ses-<label>/] of its entities")
            if folders[-1] not in DATATYPES:
                problems.append(f"{rel}: the folder {folders[-1]!r} is not a datatype MEEGqc writes")
            elif folders[-1] in ("meg", "eeg") and suffix != folders[-1] and suffix not in BIDS_SUFFIXES:
                problems.append(f"{rel}: suffix {suffix} in the {folders[-1]} folder")
            elif folders[-1] == "motion" and suffix != "motion":
                problems.append(f"{rel}: suffix {suffix} in the motion folder")
        bids_defined = suffix in BIDS_SUFFIXES and set(keys) <= set(RULE_ENTITIES.get(suffix, keys))
        if _ignored(rel, ignore) == bids_defined:
            problems.append(f"{rel}: {'ignored' if bids_defined else 'not ignored'} by .bidsignore")
        if extension == ".tsv":
            sidecars = _sidecar_for(rel, top_json)
            if not sidecars:
                problems.append(f"{rel}: no JSON at the top describes its columns")
                continue
            described = set()
            for sidecar in sidecars:
                described |= set(json.loads((folder / sidecar).read_text(encoding="utf-8")))
            with open(folder / rel, encoding="utf-8", newline="") as fh:
                header = next(csv.reader(fh, delimiter="\t"), [])
            if bids_defined and suffix == "motion":
                continue  # its columns are its _channels.tsv's (roadmap 2.4b)
            missing = [c for c in header if c not in described]
            if missing:
                problems.append(f"{rel}: columns not described by {sidecars}: {missing[:5]}")
    return problems


def meegqc_folder_problems(folder) -> List[str]:
    """What breaks the rules in the MEEGqc folder ``folder``: its own
    description, README and a .bidsignore leaving out everything else at
    its top."""
    folder = Path(folder)
    problems = description_problems(folder / "dataset_description.json")
    if not (folder / "README").is_file():
        problems.append("README: missing")
    ignore = _lines(folder / ".bidsignore")
    for entry in sorted(folder.iterdir()):
        if entry.name in OWN_FILES or entry.name.startswith("."):
            continue
        rel = entry.name + ("/x" if entry.is_dir() else "")
        if not _ignored(rel, ignore):
            problems.append(f"{entry.name}: not left out by the MEEGqc folder's .bidsignore")
    return problems


if __name__ == "__main__":
    found = dataset_problems(sys.argv[1])
    if len(sys.argv) > 2:
        found += meegqc_folder_problems(sys.argv[2])
    print("\n".join(found) or "no problem")
    sys.exit(1 if found else 0)
