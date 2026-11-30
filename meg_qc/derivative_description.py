"""The files that describe MEEGqc's output, written in one place: every
``dataset_description.json``, the column descriptions of the tables, and in
the BIDS layout the READMEs and the ``.bidsignore`` files.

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
a later one says so. A new version adds an entry; it never replaces one. A
conversion of the folder from one file layout to the other
(``meegqc-convert-layout``, meg_qc.outputs.convert) adds an entry of its own,
which names both layouts and the date; a later step of the same version
names itself in a new entry after it, never in the conversion's.

MEEGqc 1.2 and earlier let ancpbids write this file, which copied the raw
dataset's own description into it (its Name, Authors, DOI) under a single
``GeneratedBy`` without a version. Those fields are not the derivative's and
are not kept; the raw dataset's DOI becomes ``SourceDatasets``. No output is
written through ancpbids any more (roadmap M2.2, decision D1).

Where each file goes is the analysis's layout's to say (MEEGQC_NEXT_ROUND_PLAN
14d, 14e). Both layouts write one column description per kind of table at
the top of ``calculation/`` (:func:`write_column_descriptions`). The MEEGqc
layout writes besides the descriptions only, as earlier versions did. The
BIDS layout makes the analysis's ``calculation/`` the derivative dataset (its
description, README and ``.bidsignore``) and gives the MEEGqc folder
MEEGqc's own description, a README and a ``.bidsignore`` leaving out the
profiles. The README texts name the folders the layout
writes (:func:`meg_qc.outputs.dataset_files.places`), the ``.bidsignore``
lines are the layout's names of every MEEGqc file
(:func:`meg_qc.outputs.dataset_files.bidsignore_lines`), and the column
descriptions come from :mod:`meg_qc.outputs.columns`.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import List

from meg_qc.outputs import LAYOUTS, Analysis, Found, found_for, header, path_for, read, scan, select, write
from meg_qc.outputs import columns, dataset_files
from meg_qc.outputs import kinds as K
from meg_qc.outputs.kinds import DESCRIPTION_FILE, NotInLayout
from meg_qc.outputs.location import profiles_folder

#: The program in GeneratedBy.
GENERATOR = "MEEGqc"
#: Where its code is.
CODE_URL = "https://github.com/ANCPLabOldenburg/MEEGqc"
#: Where its documentation is (the READMEs point at it).
DOCUMENTATION_URL = "https://ancplaboldenburg.github.io/megqc_documentation/"
#: The BIDS version the description follows.
BIDS_VERSION = "1.10.0"
#: What a version did is written as "<lead><step>, <step>.".
_LEAD = "Written by this version: "
#: How the GeneratedBy entry of a conversion from one file layout to the
#: other begins (meg_qc.outputs.convert_changes.conversion_entry): an entry
#: of its own, never the one a later step names itself in (:func:`describe`).
CONVERTED_LEAD = "Converted from "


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
    # Without profiles the MEEGqc folder is the analysis folder.
    folder = Path(analysis.root if kind == "description" else analysis.holder or analysis.root)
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


def meegqc_entries(existing: dict) -> List[dict]:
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
    kept = meegqc_entries(existing)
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


def _current(history: List[dict], version: str) -> dict:
    """The entry of ``history`` this version names its steps in: its last,
    when it is this version's and not a layout conversion's (which begins
    with :data:`CONVERTED_LEAD`); else a new one after it."""
    last = history[-1] if history else {}
    if last.get("Version") != version or str(last.get("Description", "")).startswith(CONVERTED_LEAD):
        history.append({"Name": GENERATOR, "Version": version, "CodeURL": CODE_URL})
    return history[-1]


def describe(analysis: Analysis, kind: str = "description", step: str = "") -> dict:
    """The description ``kind`` of ``analysis`` (``description``, its own;
    ``holder_description``, the MEEGqc folder's above a profile) should hold
    after ``step`` (``calculation``, ``subject reports``, ``Global Quality
    Index``...)."""
    from meg_qc import __version__

    existing = _read(found_for(analysis, kind))
    history = _history(existing, _described(analysis, kind))
    current = _current(history, __version__)
    steps = _steps(current)
    if step and step not in steps:
        steps.append(step)
    if steps:
        current["Description"] = _LEAD + ", ".join(steps) + "."
    raw = _raw_description(analysis.dataset)
    # A name is kept only from MEEGqc's own description (the user may have
    # edited it), never from a copy of the raw one or an older stub.
    name = existing.get("Name") if meegqc_entries(existing) else None
    if not name:
        source = str(raw.get("Name") or Path(analysis.dataset).name).strip()
        name = f"MEEGqc quality assessment and control of {source}" if source else "MEEGqc quality assessment and control"
    out = {"Name": name, "BIDSVersion": BIDS_VERSION, "DatasetType": "derivative",
           "GeneratedBy": history}
    sources = _source_datasets(raw, existing)
    if sources:
        out["SourceDatasets"] = sources
    return out


def _placed(analysis: Analysis, kind: str):
    """The :class:`Found` of ``kind`` where the analysis's layout puts it;
    None when it has no such file (the MEEGqc layout's README, a non-profile
    analysis's MEEGqc folder when that is the analysis's own description)."""
    try:
        return found_for(analysis, kind)
    except (NotInLayout, ValueError):
        return None


def _description_kinds(analysis: Analysis) -> List[str]:
    return [kind for kind in ("description", "holder_description") if _placed(analysis, kind) is not None]


def described_folders(analysis: Analysis) -> List[Path]:
    """The folders whose description ``analysis`` keeps: its own (in the
    BIDS layout its derivative dataset, ``calculation/``) and the MEEGqc
    folder's where that is another file (above a profile; in the BIDS
    layout, also without profiles)."""
    return [path_for(analysis, kind).parent for kind in _description_kinds(analysis)]


def _in_missing_results(analysis: Analysis, path: Path) -> bool:
    """True when ``path`` lies in the analysis's results folder and that
    folder is not there: a step other than the calculation does not make it
    (a report written apart from the calculation would make its output
    folder look like one that holds a calculation)."""
    results = Path(analysis.root) / LAYOUTS[analysis.layout].RESULTS_FOLDER
    return results in Path(path).parents and not results.is_dir()


def _text(blocks) -> str:
    """Plain text from ``blocks``: a string is a paragraph, ``(level, text)``
    a bullet at that level; wrapped at 79 columns, a blank line between
    paragraphs."""
    import textwrap

    out = []
    for block in blocks:
        level, text = (None, block) if isinstance(block, str) else block
        if level is None:
            if out:
                out.append("")
            out.append(textwrap.fill(text, 79, break_long_words=False, break_on_hyphens=False))
        else:
            indent = "  " * level
            out.append(textwrap.fill(text, 79, initial_indent=indent + "- ", subsequent_indent=indent + "  ",
                                     break_long_words=False, break_on_hyphens=False))
    return "\n".join(out) + "\n"


def _readme(analysis: Analysis) -> str:
    """The derivative dataset's README (kind ``readme``)."""
    at = dataset_files.places(analysis.layout)
    summaries = ", ".join(f"desc-{K.kind(name).desc}" for name in K.RECORDING_SUMMARIES)
    bids_defined = []
    if at["channels"]:
        bids_defined.append(
            (0, f"Beside them, the files BIDS defines, which other tools read: {at['channels']} (the channels with "
                f"their quality measures), {at['events']} (the heartbeats, blinks and muscle bursts MEEGqc "
                f"detected, the bursts as BAD_muscle) and, when a plugin made a synthetic ECG and EOG, "
                f"{at['physio']}; each with its JSON sidecar."))
    if at["motion"]:
        bids_defined.append(
            (0, f"{at['motion']}: the head motion of a MEG recording with continuous head localization, once "
                f"per second, as BIDS's motion datatype defines it: {at['motion_file']} without a header row, "
                "with its _motion.json and the _channels.tsv naming its columns. The displacement and the "
                "framewise displacement are in the recording's desc-HeadMotion table."))
    return _text([
        "MEEGqc results",
        f"This folder is a BIDS derivative dataset made by MEEGqc ({CODE_URL}): the quality measures of "
        "the MEG and EEG recordings of the dataset its dataset_description.json names. The GeneratedBy "
        "list there says which MEEGqc versions wrote here and what each did.",
        "What it holds:",
        (0, f"{at['recording']} (eeg instead of meg for EEG; without ses-<label> in a dataset without "
            "sessions): one recording's results, each file named after the recording with desc-<what>: a "
            "table or a JSON file per metric and channel type (STD, peak-to-peak amplitude, PSD, ECG, EOG, "
            "muscle, head position and head motion), the recording's channel information (desc-RawInfo, a "
            f"FIF file without data), and its summaries ({summaries})."),
        *bids_defined,
        (0, f"{at['dataset_summaries']} and the other desc-Dataset files: the dataset's summaries, one set "
            "per modality."),
        (0, f"{at['column_descriptions']} (eeg for EEG): what each column of the tables of that desc holds, "
            "for every recording's table of that name (BIDS inheritance)."),
        (0, ".bidsignore: the files above that no BIDS rule defines, so that BIDS validators leave them out "
            "(and a file BIDS defines whose name carries an entity its rule does not allow)."),
        "The reports, the Global Quality Index, the settings snapshots and the logs are beside this folder; "
        "the README of the MEEGqc folder says where.",
        f"Documentation: {DOCUMENTATION_URL}",
    ])


def _holder_readme(analysis: Analysis) -> str:
    """The MEEGqc folder's README (kind ``holder_readme``)."""
    at = dataset_files.places(analysis.layout)
    return _text([
        "MEEGqc",
        f"This folder holds what MEEGqc ({CODE_URL}) made of this dataset: the quality assessment and "
        "control of its MEG and EEG recordings.",
        (0, f"{at['profiles']}: one folder per analysis profile, when MEEGqc runs with profiles: a "
            "calculation with its settings, and everything made from it."),
        (0, "In each profile's folder, or in this folder when MEEGqc runs without profiles:"),
        (1, f"{at['results']}: the results, a BIDS derivative dataset with its own description and README;"),
        (1, f"{at['report_folder']}: the HTML reports, a subject's in {at['subject_report_folder']} (eeg for "
            f"EEG), the dataset's at the top, those across datasets in {at['multi_report_folder']} (of the "
            "first dataset of such a report);"),
        (1, f"{at['gqi']}: the Global Quality Index of each attempt;"),
        (1, f"{at['settings']}: the settings each calculation ran with;"),
        (1, f"{at['logs']}: the log of every run, with its timings;"),
        (1, f"{K.RETIRED}/, when there is one: the files an earlier version wrote that no command reads, "
            "kept unchanged by a layout conversion."),
        (0, "dataset_description.json: MEEGqc's own description of this folder."),
        (0, ".bidsignore: everything here but this description and README, so that a BIDS validator reads "
            f"this folder as the derivative dataset it is, and each {at['results']} folder on its own."),
        f"Documentation: {DOCUMENTATION_URL}",
    ])


#: A ``.bidsignore`` pattern's wildcards, each as the class that matches it alone.
_LITERAL = str.maketrans({"*": "[*]", "?": "[?]", "[": "[[]"})


def _bidsignore(analysis: Analysis, kind: str) -> str:
    """The ``.bidsignore`` ``kind`` (``bidsignore`` or ``holder_bidsignore``).
    The derivative dataset's also names each file there no kind of MEEGqc's
    matches (a user's, or one a layout conversion kept unchanged: the scan's
    ``unknown``, all in it), by its path from there, anchored, its
    wildcards written as literals."""
    what = ("MEEGqc's files that no BIDS rule defines" if kind == "bidsignore"
            else "MEEGqc's files and folders here other than its description and README")
    lines = dataset_files.bidsignore_lines(analysis.layout, kind)
    others = ["/" + rel.split("/", 1)[1].translate(_LITERAL) for rel in scan(analysis).unknown] \
        if kind == "bidsignore" else []
    if others:
        lines += ["# Files here that MEEGqc did not write."] + others
    return f"# {what} (written by MEEGqc, see README).\n" + "".join(line + "\n" for line in lines)


#: What each of a described folder's other files holds.
_TEXTS = {"readme": _readme, "holder_readme": _holder_readme,
          "bidsignore": lambda a: _bidsignore(a, "bidsignore"),
          "holder_bidsignore": lambda a: _bidsignore(a, "holder_bidsignore")}


def write_description(analysis: Analysis, step: str = "", *, calculation: bool = False) -> Path:
    """Write every description ``analysis`` keeps (:func:`described_folders`)
    after ``step`` (see :func:`describe`), and the README and
    ``.bidsignore`` beside each where the analysis's layout has them, each
    atomically (through :func:`meg_qc.outputs.write`). Returns the
    analysis's own description.

    ``calculation``: the step computes the results, so the files of the
    results folder are written even before the folder is there; any other
    step writes them only into a results folder that exists."""
    written = []
    for kind in ("description", "readme", "bidsignore", "holder_description", "holder_readme",
                 "holder_bidsignore"):
        found = _placed(analysis, kind)
        if found is None or (not calculation and _in_missing_results(analysis, found.path)):
            continue
        content = describe(analysis, kind, step) if kind.endswith("description") else _TEXTS[kind](analysis)
        written.append(write(analysis, kind, content))
    return written[0] if written else path_for(analysis, "description")


def write_column_descriptions(analysis: Analysis) -> List[Path]:
    """One column description per kind of table the analysis's results hold
    (:data:`meg_qc.outputs.kinds.RESULT_TABLES`, by desc and modality), where
    its layout puts them (the MEEGqc and the BIDS layout: at the top of
    ``calculation/``, applied by BIDS to every table of that name below);
    none in a layout without them.

    Each holds every column of the tables of its kind, in the order they
    first appear (the files in the order MEEGqc lists them), with what it
    holds (:mod:`meg_qc.outputs.columns`; a column it does not describe is
    left out). Written at the end of a calculation, from every table there
    is then; one whose tables are all gone is removed. Returns the files
    written."""
    layout = LAYOUTS[analysis.layout]
    try:
        layout.relpath("column_descriptions", None, {"table": "x", "modality": "meg"})
    except NotInLayout:
        return []
    inventory = scan(analysis)
    groups = {}
    for found in inventory.found:
        if found.kind not in K.RESULT_TABLES or Path(analysis.root) not in Path(found.path).parents:
            continue
        k = K.kind(found.kind)
        modality = found.recording.modality if found.recording is not None else found.param("modality")
        table = K.fill(k.desc, dict(found.params))
        kind_name, names = groups.setdefault((table, modality), (k.name, []))
        for column in header(found):
            if column not in names:
                names.append(column)
    written = []
    for (table, modality), (kind_name, names) in groups.items():
        written.append(write(analysis, "column_descriptions", columns.sidecar(kind_name, names),
                             table=table, modality=modality))
    for old in select(inventory, "column_descriptions"):
        if (old.param("table"), old.param("modality")) not in groups and Path(analysis.root) in Path(old.path).parents:
            Path(old.path).unlink(missing_ok=True)
    return written
