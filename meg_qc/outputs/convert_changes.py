"""What the files of an analysis hold in the other file layout, and whether
two files hold the same values (roadmap 2.6a, :mod:`meg_qc.outputs.convert`).

Almost every file is the same in both layouts: only its place differs, and
only for a few kinds (the descriptions, the EEG metric logs, every form a
released version wrote). A few files say which layout the analysis is in,
or name another file by the SHA-256 of its bytes, and change with it:

* ``settings``: a settings snapshot says ``output_format = <layout>``
  (:func:`meg_qc.outputs.formats.recorded`: the key replaced, or added
  after its section's last setting, in the file's own line ending), so a
  rerun with ``existing_config_policy = latest_saved`` writes the layout the
  analysis is in;
* ``manifest``: the profile manifest's ``output_format``;
* ``hashes``: a recording's Summary, the dataset's DatasetRecordings and its
  summary index record the snapshot's SHA-256 (and the index each Summary's):
  every such hash is replaced by the hash of the converted file, so the
  summaries are up to date in the converted folder (no rebuild, no stale
  warning); the index's sorted list of settings hashes stays sorted;
* ``report``: a subject's and a dataset's reports show the settings the run
  used, ``output_format`` among them. The reports across datasets are not
  changed: they show other analyses' settings too.

The files the BIDS layout defines (channels, events, physio, motion) are
made from the MEEGqc tables (:func:`bids_defined`), the same way a
calculation in that layout makes them.

:func:`differences` reads a source file in its layout and the converted file
in the target's (:func:`meg_qc.outputs.read`) and says where they differ
beyond the change of their kind. "Equal" is, per form: a table, the same
DataFrame (columns in order, dtypes, every cell, NaN equal to NaN; two tables
holding the same text are, so their text is compared first, in pieces, and a
table is read whole only when its text differs: :func:`_same_table`); JSON and
JSON Lines, the same values (NaN equal to NaN); a recording's Info, no
difference by ``mne.utils.object_diff``; a settings file, every section and
key the same, ``output_format`` the target layout's; text, HTML and logs,
the same text, byte for byte (compared by SHA-256: a report can be hundreds
of MB, and its reader, which decodes it, is the same in every layout). The hashes are compared through the map of every changed
file's hash to the converted file's, taken from the files on disk.
"""
from __future__ import annotations

import configparser
import hashlib
import io
import math
import re
from itertools import zip_longest
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional

from . import formats
from . import kinds as K
from .files import Found, read, read_pieces

#: The change each kind's content undergoes (see the module docstring).
CHANGES: Mapping[str, str] = {
    "used_settings": "settings",
    "profile_manifest": "manifest",
    "recording_summary": "hashes",
    "dataset_recordings": "hashes",
    "dataset_summary_index": "hashes",
    "subject_report": "report",
    "dataset_qa_report": "report",
    "dataset_qc_report": "report",
}
#: The order the changed files are written in: a hash is known before a file
#: that records it (the snapshots, then the Summaries, then what records
#: them).
WRITE_ORDER: Mapping[str, int] = {"used_settings": 0, "recording_summary": 2, "dataset_recordings": 3,
                                  "dataset_summary_index": 4}
#: The settings row of a report's settings table, as
#: meg_qc.plotting.universal_plots.render_settings_cards writes it.
SETTINGS_ROW = "<td class='set-key'>{key}</td><td class='set-val'>{value}</td>"
#: A SHA-256 written as hexadecimal text.
_HASH = re.compile(rb"[0-9a-f]{64}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# The changes
# --------------------------------------------------------------------------- #
def _decoded(data: bytes):
    """``data`` as text, and the encoding that gives the same bytes back
    (latin-1 decodes any bytes)."""
    for encoding in ("utf-8", "latin-1"):
        try:
            return data.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise AssertionError("latin-1 decodes every byte")


def settings_bytes(data: bytes, layout: str) -> bytes:
    """A settings snapshot's bytes saying ``output_format = <layout>``."""
    text, encoding = _decoded(data)
    changed = formats.recorded(text, layout)
    return data if changed == text else changed.encode(encoding)


def mapped(value, hashes: Mapping[str, str]):
    """``value`` (a JSON value) with every string that is a key of
    ``hashes`` replaced by its value."""
    if isinstance(value, dict):
        return {key: mapped(item, hashes) for key, item in value.items()}
    if isinstance(value, list):
        return [mapped(item, hashes) for item in value]
    if isinstance(value, str):
        return hashes.get(value, value)
    return value


def mapped_bytes(data: bytes, hashes: Mapping[str, str]) -> bytes:
    """``data`` (a table's bytes) with every SHA-256 of ``hashes`` replaced."""
    return _HASH.sub(lambda m: hashes.get(m.group().decode(), m.group().decode()).encode(), data)


def manifest(content: dict, layout: str) -> dict:
    """A profile manifest saying ``output_format`` ``layout`` (where a fresh
    manifest has the key, before the version, when it had none)."""
    if formats.OUTPUT_FORMAT in content or "meg_qc_version" not in content:
        return {**content, formats.OUTPUT_FORMAT: layout}
    out = {}
    for key, value in content.items():
        if key == "meg_qc_version":
            out[formats.OUTPUT_FORMAT] = layout
        out[key] = value
    return out


def summary_hashes(kind: str, content, hashes: Mapping[str, str]):
    """A Summary's or the summary index's content with the hashes mapped;
    the index's list of settings hashes sorted, as it is built."""
    out = mapped(content, hashes)
    if kind == "dataset_summary_index" and isinstance(out.get("settings_sha256"), list):
        out["settings_sha256"] = sorted(out["settings_sha256"])
    return out


def report_bytes(data: bytes, layout: str) -> bytes:
    """A report's bytes whose settings row says ``output_format`` ``layout``.
    The row is ASCII, so it is replaced in the bytes, in any encoding that
    keeps ASCII as it is (UTF-8, as the reports are written), without
    decoding a page that can be hundreds of MB."""
    new = SETTINGS_ROW.format(key=formats.OUTPUT_FORMAT, value=layout).encode("ascii")
    for other in formats.LAYOUT_NAMES:
        if other != layout:
            data = data.replace(SETTINGS_ROW.format(key=formats.OUTPUT_FORMAT, value=other).encode("ascii"), new)
    return data


def conversion_entry(sources, target: str, when: str) -> dict:
    """The GeneratedBy entry of a conversion of the outputs from the layouts
    ``sources`` (layout names; two for a folder that held both) to
    ``target`` on the date ``when`` (``2026-11-30``): MEEGqc, this version,
    and a description that begins with
    :data:`meg_qc.derivative_description.CONVERTED_LEAD`, so that no later
    step names itself in it."""
    from meg_qc import __version__
    from meg_qc.derivative_description import CODE_URL, CONVERTED_LEAD, GENERATOR

    source = " and ".join(formats.layout_name(name) for name in sources)
    return {"Name": GENERATOR, "Version": __version__, "CodeURL": CODE_URL,
            "Description": f"{CONVERTED_LEAD}{source} to {formats.layout_name(target)} on {when} "
                           f"({formats.CONVERT_COMMAND})."}


def with_conversion(description: dict, entry: dict) -> dict:
    """A description's content with the conversion's GeneratedBy ``entry``
    after the entries it has, every other key kept."""
    entries = description.get("GeneratedBy")
    if isinstance(entries, dict):
        entries = [entries]
    return {**description, "GeneratedBy": [*(entries if isinstance(entries, list) else []), entry]}


def changed(found: Found, layout: str, hashes: Mapping[str, str]):
    """The content the converted file of ``found`` holds in ``layout``: bytes,
    or a JSON value for :func:`meg_qc.outputs.write` to write in its kind's
    style; None when the kind's content does not change."""
    change = CHANGES.get(found.kind)
    if change is None:
        return None
    if change in ("manifest", "hashes") and K.kind(found.kind).form == "json":
        content = read(found)
        return manifest(content, layout) if change == "manifest" else summary_hashes(found.kind, content, hashes)
    data = Path(found.path).read_bytes()
    if change == "settings":
        return settings_bytes(data, layout)
    if change == "report":
        return report_bytes(data, layout)
    return mapped_bytes(data, hashes)


# --------------------------------------------------------------------------- #
# The check
# --------------------------------------------------------------------------- #
def _floats_equal(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def _dicts_equal(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)


def _lists_equal(a: list, b: list) -> bool:
    return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))


#: How two JSON values of one type are compared.
_EQUAL = {float: _floats_equal, dict: _dicts_equal, list: _lists_equal}


def equal(a, b) -> bool:
    """JSON values equal, NaN equal to NaN."""
    if type(a) is not type(b):
        return False
    same = _EQUAL.get(type(a))
    return same(a, b) if same is not None else a == b


def _ini_values(text: str) -> Dict[str, Dict[str, str]]:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str
    parser.read_string(text)
    out = {name: {key: parser.get(name, key, raw=True) for key in parser.options(name)}
           for name in parser.sections()}
    out["DEFAULT"] = dict(parser.defaults())
    return out


def _settings_problems(source: Found, target: Found, layout: str) -> List[str]:
    """A snapshot: every section and key as the source's, ``output_format``
    the target layout's (in ``[GENERAL]``, an older file's ``[DEFAULT]``)."""
    before, after = _ini_values(read(source)), _ini_values(read(target))
    section = formats.SECTION if formats.SECTION in after else "DEFAULT"
    said = {k.lower(): v for k, v in after.get(section, {}).items()}.get(formats.OUTPUT_FORMAT, "")
    problems = [] if said.strip().lower() == layout else [f"says output_format = {said or 'nothing'}"]
    if _without_layout(before) != _without_layout(after):
        problems.append("its settings differ from the source's")
    return problems


def _without_layout(values: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    return {name: {k: v for k, v in keys.items() if k.lower() != formats.OUTPUT_FORMAT}
            for name, keys in values.items()}


def _table(found: Found, change: Optional[str], hashes: Mapping[str, str]):
    if change != "hashes":
        return read(found)
    import pandas as pd
    data = mapped_bytes(Path(found.path).read_bytes(), hashes)
    return pd.read_csv(io.BytesIO(data), sep="\t", low_memory=False)


def _info_problems(source: Found, target: Found) -> List[str]:
    from mne.utils import object_diff
    diff = object_diff(read(source), read(target))
    return [f"its Info differs: {diff.strip().splitlines()[0]}"] if diff else []


def _json_value(found: Found, change: Optional[str], layout: str, hashes: Mapping[str, str]):
    content = read(found)
    if change == "manifest":
        return manifest(content, layout)
    if change == "hashes":
        return summary_hashes(found.kind, content, hashes)
    return content


#: The rows of a table read at a time when two tables are compared (a
#: recording's tables of one row per sample hold about 1.2 million rows for
#: 20 minutes, which pandas held whole: the peak of a conversion).
PIECE_ROWS = 100_000


def _same_table(source: Found, target: Found, form: str, change: Optional[str], hashes: Mapping[str, str]) -> bool:
    """The two tables are the same DataFrame. The same bytes (a table a
    conversion moves) are; else their text is compared, in pieces of
    :data:`PIECE_ROWS` rows (:func:`meg_qc.outputs.read_pieces`; a table of
    one row per sample is never held whole): two tables with the same
    columns, as many rows and every cell's text the same are the same
    DataFrame. Tables whose text differs can still hold the same values
    (``1.0`` and ``1.00``): those are read whole and compared as the check
    has always compared them, so its verdict is the same on every table. A
    table whose kind changes in the other layout (its hashes) is read whole."""
    import pandas as pd
    if (form, change) == ("table", None):
        if file_sha256(source.path) == file_sha256(target.path):
            return True
        with read_pieces(source, None, PIECE_ROWS) as a, read_pieces(target, None, PIECE_ROWS) as b:
            # A table that has ended gives an empty piece where the other still has one.
            if all(x.equals(y) for x, y in zip_longest(a, b, fillvalue=pd.DataFrame())):
                return True
    whole, other = _table(source, change, hashes), read(target)
    return list(whole.columns) == list(other.columns) and whole.equals(other)


def _same_text(source: Found, target: Found, change: Optional[str], layout: str) -> bool:
    """The same text: the same bytes, the source's with a report's settings
    row changed, compared by SHA-256 (a report can be hundreds of MB)."""
    if change != "report":
        return file_sha256(source.path) == file_sha256(target.path)
    return sha256(report_bytes(Path(source.path).read_bytes(), layout)) == file_sha256(target.path)


def differences(source: Found, target: Found, layout: str, hashes: Mapping[str, str]) -> List[str]:
    """Where the converted file ``target`` (read in its layout ``layout``)
    holds other values than ``source`` (read in its own) beyond the change of
    their kind (:data:`CHANGES`); ``hashes`` maps every changed file's
    SHA-256 to its converted file's. ``[]`` when equal."""
    form, change = K.kind(source.kind).form, CHANGES.get(source.kind)
    if change == "settings":
        return _settings_problems(source, target, layout)
    if form == "info":
        return _info_problems(source, target)
    if form in ("table", "headerless"):
        same, what = _same_table(source, target, form, change, hashes), "its table differs"
    elif form in ("json", "jsonl"):
        same, what = equal(_json_value(source, change, layout, hashes), read(target)), "its values differ"
    else:
        same, what = _same_text(source, target, change, layout), "its text differs"
    return [] if same else [what]


def bytes_differ(source, target) -> List[str]:
    """A file copied byte for byte (no kind of MEEGqc's: no reader)."""
    return [] if file_sha256(source) == file_sha256(target) else ["its bytes differ"]


# --------------------------------------------------------------------------- #
# The files a BIDS rule defines, made from the tables
# --------------------------------------------------------------------------- #
def _by_recording(inventory) -> Dict[object, list]:
    out: Dict[object, list] = {}
    for found in inventory.found:
        if found.kind in K.IN_RECORDING_FOLDER and found.recording is not None:
            out.setdefault(found.recording, []).append(found)
    return out


def _computed(snapshot: Optional[Found], cache: dict, say: Callable[[str], None]):
    """What a recording was computed with that a BIDS-defined file needs
    (its crop's start, the muscle threshold), from the settings snapshot its
    metrics were computed with; the defaults without one."""
    from meg_qc import bids_files

    if snapshot is None:
        return bids_files.Computed()
    key = str(snapshot.path)
    if key not in cache:
        import configparser
        from meg_qc.calculation.initial_meg_qc import get_all_config_params
        try:
            params = get_all_config_params(key)
        except (ValueError, configparser.Error) as exc:  # a setting it cannot use, or an unreadable file
            say(f"___MEGqc___:   {snapshot.relpath} could not be read as settings ({exc}): the BIDS events "
                "files made with it have no muscle bursts.")
            params = None
        cache[key] = bids_files.Computed.from_settings(params) if params else bids_files.Computed()
    return cache[key]


def bids_defined(analysis, tables, say: Callable[[str], None] = print) -> List[Path]:
    """Write into ``analysis`` (an analysis in a layout that defines them,
    the BIDS layout) the files a BIDS rule defines, made from the tables of
    ``tables`` (a scan, :func:`meg_qc.outputs.scan`, of an analysis in any
    layout) by :func:`meg_qc.bids_files.write_files`, each recording with
    what the settings snapshot its metrics were computed with says
    (:func:`meg_qc.summaries.settings_of`). Returns the files written."""
    from meg_qc import bids_files
    from meg_qc.summaries import settings_of

    cache: dict = {}
    written: List[Path] = []
    for recording, founds in _by_recording(tables).items():
        computed = _computed(settings_of(tables, recording), cache, say)
        written += bids_files.write_files(analysis, founds, computed, log=say)
    return written
