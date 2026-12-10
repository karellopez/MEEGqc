"""A third layout, for tests only, and the pairing that compares what it
holds with what the MEEGqc layout holds (roadmap M2.2, step 10).

The proof that no caller depends on where a file lives: every analysis of a
run writes through this layout instead of the MEEGqc layout, and every file
must hold what the MEEGqc layout's file of the same kind, recording and
values holds. This layout puts every output somewhere else: other folders,
other nesting, and file names that say nothing a reader could parse by
mistake. A name is ``<code>[.<recording>][.<value>...]<extension>``: the
kind's code (``k07``), the recording's name and each value of the kind's
name in hexadecimal (``~`` for an empty value), so no name holds ``desc-``,
a metric (``STDs``), a channel type (``mag``) or a modality suffix
(``_meg.``). Folders:

* a recording's results: ``qc-results/<M|E>/<subject>/<session or ~>/<code>/``;
* a recording's GQI summary: ``quality-index/<M|E>/<subject>/``; its log
  ``history/recordings/<M|E>/``;
* a subject's report and metric logs: ``people/<subject>/``; its progress
  record ``history/finished/``;
* a dataset's GQI tables and settings, its summaries and its reports:
  ``overview/``;
  reports across datasets ``overview/across/``;
* the analysis's own files (description, settings snapshots, manifest, run
  logs, timings, the excluded subjects): ``run-info/``; the MEEGqc folder's
  description above a profile in the same place of that folder.

Kept where the MEEGqc layout puts them, each for a reason that is not a
caller's: the temporary files (a run's scratch space in ``.tmp``, which no
caller reads through a scan and the run deletes at its end), and the
external output folder's description (the MEEGqc layout keeps it only for
earlier versions, decision D5). The kinds the MEEGqc layout does not write
and the BIDS layout does (the READMEs and the ``.bidsignore`` files) have a
place here too, in ``run-info/``, as the column descriptions have in
``overview/``, so that what writes them is proven not to depend on where a
file lives either; the retired kinds are written nowhere.

:func:`register` makes every analysis made from then on that no setting
chooses a layout for write this layout (a test's ``monkeypatch``, so it ends
with the test); :func:`use` makes ``output_format`` accept it in a process of
its own.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

from meg_qc.outputs import kinds as K
from meg_qc.outputs import layout_meegqc
from meg_qc.outputs.kinds import NotInLayout
from meg_qc.outputs.names import Matched, Recording, UnknownEntity, ordered

LAYOUT = "third"
VARIANT = "test"
RESULTS_FOLDER = "qc-results"
BIDS_DEFINED: dict = {}

#: Kinds placed exactly where the MEEGqc layout places them (see the module docstring).
SAME_AS_MEEGQC = frozenset({"temp_recording", "temp_plugin_recording", "temp_plugin_cache",
                            "external_root_description"})

_MOD = {"meg": "M", "eeg": "E"}
_MOD_BACK = {code: modality for modality, code in _MOD.items()}
_EMPTY = "~"
#: An opaque code per kind, in registry order.
CODES: Dict[str, str] = {k.name: f"k{i:02d}" for i, k in enumerate(K.KINDS)}
_KIND_OF_CODE = {code: name for name, code in CODES.items()}

_RECORDING = frozenset(K.IN_RECORDING_FOLDER)
_SUBJECT = frozenset({"subject_report", "metric_log", "metric_log_text"})
_DATASET = frozenset({"gqi_table", "gqi2_table", "gqi_settings", "dataset_qa_report", "dataset_qc_report",
                      "column_descriptions"} | set(K.DATASET_SUMMARIES))
_ACROSS = frozenset({"multi_qa_report", "multi_qc_report"})
_ANALYSIS = frozenset({"description", "holder_description", "readme", "holder_readme", "bidsignore",
                       "holder_bidsignore", "used_settings", "used_settings_recordings",
                       "profile_manifest", "run_log", "timings", "stage_timings", "excluded_subjects",
                       "subject_errors"})
#: The MEEGqc folder's files sit where an analysis's of the same name do.
_SAME_NAME = {"holder_description": "description", "holder_readme": "readme",
              "holder_bidsignore": "bidsignore"}


def _hex(text: str) -> str:
    return text.encode("utf-8").hex() if text else _EMPTY


def _unhex(code: str) -> Optional[str]:
    if code == _EMPTY:
        return ""
    try:
        return bytes.fromhex(code).decode("utf-8")
    except ValueError:
        return None


def _folder(k: K.Kind, recording: Optional[Recording], values: Mapping[str, str]) -> List[str]:
    if k.name in _RECORDING:
        return [RESULTS_FOLDER, _MOD[recording.modality], recording.subject, recording.session or _EMPTY,
                CODES[k.name]]
    if k.name in ("gqi_recording", "gqi2_recording"):
        return ["quality-index", _MOD[recording.modality], recording.subject]
    if k.name == "recording_log":
        return ["history", "recordings", _MOD[recording.modality]]
    if k.name in _SUBJECT:
        return ["people", values.get("subject") or _EMPTY]
    if k.name == "progress":
        return ["history", "finished"]
    if k.name in _DATASET:
        return ["overview"]
    if k.name in _ACROSS:
        return ["overview", "across"]
    if k.name in _ANALYSIS:
        return ["run-info"]
    raise NotInLayout(f"the third layout has no place for {k.name}")


def relpath(kind, recording: Optional[Recording] = None, params: Optional[Mapping] = None) -> str:
    """Where ``kind`` goes, POSIX, relative to the folder it lives in."""
    k = K.kind(kind)
    values = {key: value for key, value in dict(params or {}).items() if value is not None}
    if k.name not in layout_meegqc.NOT_WRITTEN:  # else: what the BIDS layout writes and the MEEGqc layout does not
        # The MEEGqc layout's refusals and its demands (a recording, a value
        # its name cannot do without) are this layout's too.
        meegqc = layout_meegqc.relpath(k, recording, values)
        if k.name in SAME_AS_MEEGQC:
            return meegqc
    strings = {p: "" if values.get(p) is None else str(values[p]) for p in k.params}
    code = CODES[_SAME_NAME.get(k.name, k.name)]
    name = code
    if k.level == "recording":
        name += "." + _hex(recording.stem)
    for p in k.params:
        name += "." + _hex(strings[p])
    return "/".join(_folder(k, recording, strings) + [name + k.extension])


def match(rel: str) -> Optional[Matched]:
    """Which kind ``rel`` is in this layout; None for any other name."""
    parts = rel.split("/")
    if parts[0] not in (RESULTS_FOLDER, "quality-index", "history", "people", "overview", "run-info"):
        return None
    name = parts[-1]
    code = name.split(".", 1)[0]
    if code not in _KIND_OF_CODE:
        return None
    k = K.kind(_KIND_OF_CODE[code])
    if k.extension and not name.endswith(k.extension):
        return None
    middle = name[len(code):len(name) - len(k.extension)] if k.extension else name[len(code):]
    pieces = middle.split(".")[1:] if middle else []
    recording = None
    if k.level == "recording":
        if not pieces or len(parts) < 2:
            return None
        stem = _unhex(pieces.pop(0))
        modality = next((_MOD_BACK[p] for p in parts[1:3] if p in _MOD_BACK), None)
        if not stem or modality is None:
            return None
        pairs = [tuple(token.split("-", 1)) for token in stem.split("_")]
        try:
            recording = ordered(pairs, modality)
        except (UnknownEntity, ValueError):
            return None
        if list(recording.entities) != pairs:
            return None
    if len(pieces) != len(k.params):
        return None
    strings = {}
    for p, piece in zip(k.params, pieces):
        value = _unhex(piece)
        if value is None:
            return None
        strings[p] = value
    try:
        if relpath(k, recording, strings) != rel:
            return None
    except (NotInLayout, KeyError, ValueError):
        return None
    return Matched(k.name, recording, tuple((p, strings[p]) for p in k.params), LAYOUT, VARIANT)


def layout():
    """This layout as :data:`meg_qc.outputs.files.LAYOUTS` holds a layout."""
    import types

    return types.SimpleNamespace(LAYOUT=LAYOUT, VARIANT=VARIANT, RESULTS_FOLDER=RESULTS_FOLDER,
                                 BIDS_DEFINED=BIDS_DEFINED, relpath=relpath, match=match)


_NAMESPACE = layout()


def register(monkeypatch) -> None:
    """Make this layout one ``output_format`` accepts and the default (the
    layout of every analysis no setting chooses one for, and of an analysis
    folder holding no output yet), until the test that called it ends."""
    from meg_qc.outputs import files, formats

    monkeypatch.setitem(files.LAYOUTS, LAYOUT, layout())
    monkeypatch.setattr(formats, "DEFAULT_OUTPUT_FORMAT", LAYOUT)


def use() -> None:
    """Make this layout one ``output_format`` accepts, for the rest of this
    process (a run of MEEGqc in a process of its own): the calculation is
    then told to write it (``--output_format third``), every later step
    reads it from the folder as it reads the package's layouts."""
    from meg_qc.outputs import files

    files.LAYOUTS[LAYOUT] = layout()


# --------------------------------------------------------------------------- #
# Pairing an analysis in another layout with a MEEGqc-layout one
# --------------------------------------------------------------------------- #
#: Values that differ from run to run (clocks), left out of the pairing key.
_CLOCK = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{6}(_|$)")


def _key(found) -> Tuple:
    values = []
    for name, value in found.params:
        if name in ("stamp", "started"):
            value = "<clock>"
        elif name == "run_log":
            value = _CLOCK.sub(r"<clock>\1", value)
        values.append((name, value))
    return found.kind, found.recording, tuple(values)


def _files_below(folder: Path) -> List[Path]:
    out = []
    for top, dirs, names in os.walk(folder):
        dirs.sort()
        out += [Path(top) / n for n in sorted(names) if n != ".DS_Store"]
    return out


#: The forms whose files are text, in which a path can be written.
_TEXT_FORMS = frozenset({"table", "json", "jsonl", "ini", "text", "html", "log"})


def _placed_by(layout, found) -> bool:
    """True when ``layout`` puts ``found``'s kind, recording and values at
    exactly ``found.relpath`` (a file another layout's ``match`` read first,
    because both layouts put it there)."""
    try:
        return layout.relpath(found.kind, found.recording, dict(found.params)) == found.relpath
    except (NotInLayout, KeyError, ValueError):
        return False


def _beyond(meegqc, found) -> bool:
    """True when the MEEGqc-layout analysis ``meegqc`` has no place for the
    file ``found`` (a README, a ``.bidsignore``, a column description, the
    MEEGqc folder's description where the analysis's is that folder's)."""
    from meg_qc.outputs import found_for
    try:
        found_for(meegqc, found.kind, found.recording, **dict(found.params))
    except (NotInLayout, ValueError):
        return True
    return False


def _by_construction(pairs) -> Dict[str, str]:
    """What another layout's run writes otherwise by construction, besides
    paths, as renames: the layout its settings snapshot says
    (``output_format = <layout>``, which its reports show) and its manifest
    names, and therefore the hash of every paired file whose bytes differ (a
    Summary records the snapshot's, the dataset index each Summary's)."""
    renames: Dict[str, str] = {}
    for fa, fb in pairs:
        a, b = Path(fa.path).read_bytes(), Path(fb.path).read_bytes()
        if a != b:
            renames[hashlib.sha256(b).hexdigest()] = hashlib.sha256(a).hexdigest()
        if fa.kind == "used_settings":
            said = [re.search(r"(?m)^output_format\s*[=:]\s*(\S+)", data.decode("utf-8", "replace"))
                    for data in (a, b)]
            if said[0] and said[1] and said[0].group(1) != said[1].group(1):
                renames.update(_said(said[1].group(1), said[0].group(1)))
        if fa.kind == "profile_manifest":
            va, vb = (json.loads(data).get("output_format") for data in (a, b))
            if va != vb:
                renames[f'"output_format": "{vb}"'] = f'"output_format": "{va}"'
    return renames


def _said(other: str, meegqc: str) -> Dict[str, str]:
    """The layout ``other`` a run's settings name, as the MEEGqc layout's run
    names ``meegqc``: in the settings copy, and in the reports, which show
    the settings a run used as a table (meg_qc.plotting.universal_plots.render_settings_cards)."""
    line, cell = "output_format = {}", "<td class='set-key'>output_format</td><td class='set-val'>{}</td>"
    return {form.format(other): form.format(meegqc) for form in (line, cell)}


def pair(meegqc, other, out: Path, layout=None) -> Tuple[Dict[str, List[str]], List]:
    """Copy every file of the analysis ``other`` (written through ``layout``,
    this third layout by default; the BIDS layout's module for a BIDS run) to
    where the MEEGqc layout put the same file in ``meegqc`` (kind, recording
    and values; clocks in values left out), into ``out`` (mirroring
    ``meegqc.root``), so ``scripts/compare_outputs.py`` can compare the two
    folders file by file.

    Paths differ by construction, also inside files: every relative path
    and file name of an ``other`` file written into a text file (a report
    naming its sources, a summary naming itself, the manifest naming the
    settings snapshot) is replaced by the MEEGqc layout's. So does the layout
    a run's settings snapshot and manifest name (``output_format``, when the
    two runs were told their layouts), and with it the hash of every file
    another file records (a Summary's ``settings_sha256``, the dataset
    index's sources): :func:`_by_construction`. Nothing else is changed.

    Returns ``(problems, beyond)``. ``problems``: what does not pair,
    ``unmatched_meegqc`` / ``unmatched_other`` (a file no kind of the
    analysis's layout matches, so a caller wrote it by hand),
    ``only_meegqc`` / ``only_other`` (a kind written in one layout only),
    ``ambiguous``; all empty when the two hold the same files. ``beyond``:
    the ``other`` files the MEEGqc layout has no place for (its Founds),
    which are not copied: what that layout adds."""
    from meg_qc.outputs import scan

    layout = _NAMESPACE if layout is None else layout
    problems = {"unmatched_meegqc": [], "unmatched_other": [], "only_meegqc": [], "only_other": [],
                "ambiguous": []}
    beyond = []
    sides = {}
    for label, analysis in (("meegqc", meegqc), ("other", other)):
        inventory = scan(analysis)
        root = Path(analysis.root)
        listed = {Path(f.path) for f in inventory.found + inventory.duplicates}
        for path in _files_below(root):
            if path not in listed:
                problems[f"unmatched_{label}"].append(path.relative_to(root).as_posix())
        by_key: Dict[Tuple, List] = {}
        for f in inventory.found + inventory.duplicates:
            if f.relpath.startswith(".."):
                continue  # the descriptions of the folders around the analysis
            if label == "other":
                if f.layout != layout.LAYOUT and not _placed_by(layout, f):
                    problems["unmatched_other"].append(f"{f.relpath} (a {f.layout} name)")
                    continue
                if _beyond(meegqc, f):
                    beyond.append(f)
                    continue
            by_key.setdefault(_key(f), []).append(f)
        sides[label] = by_key
    renames: Dict[str, str] = {}
    pairs = []
    for key in sorted(set(sides["meegqc"]) | set(sides["other"]), key=repr):
        a, b = sides["meegqc"].get(key, []), sides["other"].get(key, [])
        if not b:
            problems["only_meegqc"] += [f.relpath for f in a]
            continue
        if not a:
            problems["only_other"] += [f.relpath for f in b]
            continue
        if len(a) != len(b):
            problems["ambiguous"].append(f"{key[0]}: {len(a)} vs {len(b)} files")
            continue
        for fa, fb in zip(sorted(a, key=lambda f: f.relpath), sorted(b, key=lambda f: f.relpath)):
            pairs.append((fa, fb))
            renames[fb.relpath] = fa.relpath
            renames[fb.relpath.rpartition("/")[2]] = fa.relpath.rpartition("/")[2]
    renames.update(_by_construction(pairs))
    # Longest first, in one pass, so a path is never rewritten twice.
    pattern = re.compile("|".join(re.escape(r) for r in sorted(renames, key=len, reverse=True))) \
        if renames else None
    out = Path(out)
    for fa, fb in pairs:
        dest = out.joinpath(*fa.relpath.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        if K.kind(fb.kind).form in _TEXT_FORMS and pattern is not None:
            data = Path(fb.path).read_bytes()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                shutil.copyfile(fb.path, dest)
                continue
            dest.write_bytes(pattern.sub(lambda m: renames[m.group(0)], text).encode("utf-8"))
        else:
            shutil.copyfile(fb.path, dest)
    return problems, beyond
