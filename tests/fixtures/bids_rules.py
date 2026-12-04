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
  (a file whose name carries an entity its rule lacks included) and none
  that one defines;
* the files a BIDS rule defines (the channels, events, physio and motion
  files of roadmap 2.4b) hold what their rule requires: the columns it
  requires first and in its order, the values it allows (channel types,
  status, components, onsets and durations), ``n/a`` and never an empty
  cell, one header row (none for a physio or a motion file, whose columns
  are named in its JSON or its ``_channels.tsv``), the JSON keys it requires,
  and a description of every column it does not define;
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
BIDS_SUFFIXES = ("motion", "channels", "events", "physio", "coordsystem", "headshape")
_MOTION = ("sub", "ses", "task", "tracksys", "acq", "run")
#: Each BIDS rule of a file MEEGqc writes, by (datatype folder, suffix): the
#: entities it allows, those it requires, its extensions (schema 1.11.1,
#: ``rules.files``: raw ``motion.motion``, ``channels.channels__motion``,
#: ``task.timeseries__meg`` and ``task.timeseries`` (physio: ``recording``,
#: no ``desc``); the derivative rules ``channels_channels__meg_common``,
#: ``channels_channels_common`` and ``events_common``, which allow ``desc``
#: and make ``sub`` optional). A file whose name has another entity, or
#: lacks a required one, is outside the rule, so ignored.
RULES = {
    ("motion", "motion"): (_MOTION, ("sub", "task", "tracksys"), (".tsv", ".json")),
    ("motion", "channels"): (_MOTION, ("sub", "task", "tracksys"), (".tsv", ".json")),
    ("meg", "channels"): (("sub", "ses", "task", "acq", "run", "proc", "desc"), ("task",), (".tsv", ".json")),
    ("eeg", "channels"): (("sub", "ses", "task", "acq", "run", "desc"), ("task",), (".tsv", ".json")),
    ("meg", "events"): (("sub", "ses", "task", "acq", "run", "desc"), ("task",), (".tsv", ".json")),
    ("eeg", "events"): (("sub", "ses", "task", "acq", "run", "desc"), ("task",), (".tsv", ".json")),
    ("meg", "physio"): (("sub", "ses", "task", "acq", "run", "proc", "recording"), ("sub", "task"),
                        (".tsv.gz", ".json")),
    ("eeg", "physio"): (("sub", "ses", "task", "acq", "run", "recording"), ("sub", "task"), (".tsv.gz", ".json")),
    # The derivative rules channels_coordsystem_common (MEG) and
    # channels_coordsystem__eeg_common (EEG, which also allows space), and
    # meg_headshape_common (no task: a recording's head shape is outside it).
    ("meg", "coordsystem"): (("sub", "ses", "task", "acq", "desc"), (), (".json",)),
    ("eeg", "coordsystem"): (("sub", "ses", "task", "acq", "space", "desc"), (), (".json",)),
    ("meg", "headshape"): (("sub", "ses", "acq", "space", "desc"), (), (".pos",)),
}
#: The channel types BIDS defines (``objects.columns.type__channels``).
CHANNEL_TYPES = ("ACCEL", "ADC", "ANGACCEL", "AUDIO", "DAC", "DBS", "ECG", "ECOG", "EEG", "EMG", "EOG", "EYEGAZE",
                 "FITERR", "GSR", "GYRO", "HEOG", "HLU", "JNTANG", "LATENCY", "MAGN", "MEGGRADAXIAL",
                 "MEGGRADPLANAR", "MEGMAG", "MEGOTHER", "MEGREFGRADAXIAL", "MEGREFGRADPLANAR", "MEGREFMAG", "MISC",
                 "NIRSCWAMPLITUDE", "NIRSCWFLUORESCENSEAMPLITUDE", "NIRSCWHBO", "NIRSCWHBR", "NIRSCWMUA",
                 "NIRSCWOPTICALDENSITY", "ORNT", "OTHER", "PD", "POS", "PPG", "PUPIL", "REF", "RESP", "SEEG",
                 "SYSCLOCK", "TEMP", "TRIG", "VEL", "VEOG")
#: ``status`` and a motion channel's ``component`` (``objects.columns``).
STATUS = ("good", "bad")
COMPONENTS = ("x", "y", "z", "quat_x", "quat_y", "quat_z", "quat_w")
#: The columns each table's rule defines (``rules.tabular_data``:
#: ``MEGChannels``, ``EEGChannels``, ``motionChannels``, ``Events``) and the
#: ones it requires first, in order (``initial_columns``).
TABLE_COLUMNS = {
    ("meg", "channels"): (("name", "type", "units"),
                          ("description", "sampling_frequency", "low_cutoff", "high_cutoff", "notch",
                           "software_filters", "status", "status_description")),
    ("eeg", "channels"): (("name", "type", "units"),
                          ("description", "sampling_frequency", "reference", "low_cutoff", "high_cutoff", "notch",
                           "status", "status_description")),
    ("motion", "channels"): (("name", "component", "type", "tracked_point", "units"),
                             ("placement", "reference_frame", "description", "sampling_frequency", "status",
                              "status_description")),
    ("meg", "events"): (("onset", "duration"), ("trial_type", "response_time", "HED", "stim_file", "channel")),
    ("eeg", "events"): (("onset", "duration"), ("trial_type", "response_time", "HED", "stim_file", "channel")),
}
#: The JSON keys a file's rule requires (``rules.sidecars``: ``continuous``
#: for physio, ``motion`` for motion).
REQUIRED_SIDECAR_KEYS = {("meg", "physio"): ("SamplingFrequency", "StartTime", "Columns"),
                         ("eeg", "physio"): ("SamplingFrequency", "StartTime", "Columns"),
                         ("motion", "motion"): ("TaskName", "SamplingFrequency")}
#: Files with no header row (their columns named elsewhere): physio and motion.
HEADERLESS = (("meg", "physio"), ("eeg", "physio"), ("motion", "motion"))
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
    without a slash matches the name at any depth; ``dir/`` a folder, and
    ``/dir/`` that folder at the top) leaves out ``rel``."""
    parts = rel.split("/")
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("/") and line.endswith("/"):
            if any(fnmatch.fnmatchcase("/".join(parts[:i]), line[1:-1]) for i in range(1, len(parts))):
                return True
        elif line.endswith("/"):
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


def _rule_of(rel: str) -> Optional[Tuple[str, str]]:
    """The (datatype folder, suffix) of the BIDS rule ``rel`` follows, None
    when it follows none (wrong folder, extension or entities)."""
    parts = rel.split("/")
    entities, suffix, extension, _ = parse(parts[-1])
    if entities is None or len(parts) < 2:
        return None
    key = (parts[-2], suffix)
    if key not in RULES:
        return None
    allowed, required, extensions = RULES[key]
    keys = [k for k, _ in entities]
    if extension not in extensions or not set(keys) <= set(allowed) or not set(required) <= set(keys):
        return None
    return key


def _number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _rows(path: Path) -> List[List[str]]:
    import gzip

    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as fh:
        return [row for row in csv.reader(fh, delimiter="\t")]


def _sidecar(path: Path) -> Tuple[Optional[dict], List[str]]:
    sidecar = path.with_name(path.name.split(".", 1)[0] + ".json")
    if not sidecar.is_file():
        return None, [f"{path.name}: no JSON sidecar beside it"]
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except ValueError as exc:
        return None, [f"{sidecar.name}: not JSON ({exc})"]
    problems = [] if isinstance(data, dict) else [f"{sidecar.name}: not an object"]
    if isinstance(data, dict) and any(value is None for value in data.values()):
        problems.append(f"{sidecar.name}: a key holds null")
    return (data if isinstance(data, dict) else None), problems


def bids_file_problems(folder: Path, rel: str, key: Tuple[str, str]) -> List[str]:
    """What breaks its rule in the BIDS-defined file ``rel`` (rule ``key``)."""
    path = folder / rel
    if rel.endswith(".json"):
        data, problems = _sidecar(path.with_suffix(""))
        return problems
    if key[1] == "headshape":
        # A head shape file has no form BIDS defines: MEEGqc writes a .pos
        # text, its number of points on the first line.
        lines = path.read_text(encoding="utf-8").splitlines()
        count = int(lines[0]) if lines and lines[0].strip().isdigit() else -1
        numbered = sum(1 for line in lines[1:] if line.split() and line.split()[0].isdigit())
        return [] if count == numbered > 0 else [f"{rel}: its first line does not count its points"]
    rows = _rows(path)
    sidecar, problems = _sidecar(path)
    sidecar = sidecar or {}
    if not rows:
        return problems + [f"{rel}: empty"]
    width = len(rows[0])
    problems += [f"{rel}: row {i + 1} has {len(r)} cells, not {width}" for i, r in enumerate(rows) if len(r) != width]
    if any(cell == "" for row in rows for cell in row):
        problems.append(f"{rel}: an empty cell (BIDS writes n/a)")
    for need in REQUIRED_SIDECAR_KEYS.get(key, ()):
        if need not in sidecar:
            problems.append(f"{rel}: its JSON has no {need}")
    if "Description" not in sidecar:
        problems.append(f"{rel}: its JSON has no Description (recommended for every derivative file)")
    if key in HEADERLESS:
        if any(not (_number(cell) or cell == "n/a") for cell in rows[0]):
            problems.append(f"{rel}: a header row (BIDS forbids one: the columns are named elsewhere)")
        if key[1] == "physio":
            names = sidecar.get("Columns") or []
            if len(names) != width:
                problems.append(f"{rel}: {width} columns, its JSON's Columns names {len(names)}")
            if not (isinstance(sidecar.get("SamplingFrequency"), (int, float)) and sidecar["SamplingFrequency"] > 0):
                problems.append(f"{rel}: SamplingFrequency is not a positive number")
            if not isinstance(sidecar.get("StartTime"), (int, float)):
                problems.append(f"{rel}: StartTime is not a number")
            problems += [f"{rel}: column {n} not described in its JSON" for n in names if n not in sidecar]
        else:
            entities = dict(parse(path.name)[0] or [])
            if re.sub(r"[^a-zA-Z0-9]", "", str(sidecar.get("TaskName", ""))) != entities.get("task"):
                problems.append(f"{rel}: TaskName does not give the task label {entities.get('task')}")
            channels = path.with_name(path.name.replace("_motion.tsv", "_channels.tsv"))
            if not channels.is_file():
                problems.append(f"{rel}: no _channels.tsv names its columns")
            elif len(_rows(channels)) - 1 != width:
                problems.append(f"{rel}: {width} columns, its _channels.tsv names {len(_rows(channels)) - 1}")
        return problems
    names = rows[0]
    if len(set(names)) != len(names) or "" in names:
        problems.append(f"{rel}: header with an empty or repeated column name")
    first, defined = TABLE_COLUMNS[key]
    if tuple(names[:len(first)]) != first:
        problems.append(f"{rel}: its first columns are {names[:len(first)]}, the rule requires {list(first)}")
    problems += [f"{rel}: column {n} not described in its JSON" for n in names
                 if n not in first and n not in defined and n not in sidecar]
    body = [dict(zip(names, row)) for row in rows[1:]]
    if key[1] == "channels":
        if len({row.get("name") for row in body}) != len(body):
            problems.append(f"{rel}: a channel named twice")
        for row in body:
            if row.get("type") not in CHANNEL_TYPES:
                problems.append(f"{rel}: type {row.get('type')!r} is not a BIDS channel type")
            if row.get("units") in ("", None):
                problems.append(f"{rel}: a channel without units")
            if "status" in row and row["status"] not in STATUS + ("n/a",):
                problems.append(f"{rel}: status {row['status']!r}")
            if key[0] == "motion" and row.get("component") not in COMPONENTS + ("n/a",):
                problems.append(f"{rel}: component {row.get('component')!r}")
    else:
        for row in body:
            if not (_number(row["onset"]) or row["onset"] == "n/a"):
                problems.append(f"{rel}: onset {row['onset']!r} is not a number")
            if not ((_number(row["duration"]) and float(row["duration"]) >= 0) or row["duration"] == "n/a"):
                problems.append(f"{rel}: duration {row['duration']!r} is not zero or positive")
    return problems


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
            elif folders[-1] == "motion" and suffix not in ("motion", "channels"):
                problems.append(f"{rel}: suffix {suffix} in the motion folder")
        rule = _rule_of(rel) if len(parts) > 1 else None
        bids_defined = rule is not None
        if _ignored(rel, ignore) == bids_defined:
            problems.append(f"{rel}: {'ignored' if bids_defined else 'not ignored'} by .bidsignore")
        # A file of a BIDS rule's datatype and suffix holds what the rule
        # requires, also when its name puts it outside the rule (ignored).
        form = (parts[-2], suffix) if len(parts) > 1 else None
        if form in RULES:
            problems += bids_file_problems(folder, rel, form)
            continue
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
