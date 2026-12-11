#!/usr/bin/env python
"""Compare two MEEGqc output trees: the golden comparison of roadmap M2.2.

    python scripts/compare_outputs.py A B [--json-out report.json] [--show 40]
        [--strict-order] [--work DIR ...] [--source TREE ...]

A and B are folders holding MEEGqc output (a dataset's ``derivatives/``, an
external output folder, or any folder above them). Exit code 0 when the two
are equal under the rules below, 1 otherwise.

What is compared, per file (paths relative to A and B):

* File set: the same relative paths after replacing what a run cannot
  reproduce in a NAME: ``Date<YYYYMMDD>Time<HHMMSS>`` (settings snapshots,
  multi-dataset reports) and ``<YYYY-MM-DD>_<HHMMSS>[-<n>]`` (logs).
* Paths INSIDE files: a run of ``scripts/golden_runs.py`` keeps everything in
  one work folder (``<work>/data/<tag>``, ``configs/<tag>``, ``cwd/<tag>``,
  ``settings/<tag>``, ``tree_<tag>`` and the outputs in ``out_<tag>``). Every
  ``<work>/<data|configs|cwd|settings>/<tag>`` and ``<work>/out_<tag>`` prefix
  (with or without macOS' ``/private``) is replaced by a placeholder, so two
  runs on copies of the same data in different folders compare equal. The
  work folders are those A and B are in (a folder named ``out_<tag>`` above
  them; ``--work`` adds more). The run stamp ``Date<YYYYMMDD>Time<HHMMSS>``
  is masked inside files too (since 1.14 the profile manifest names the
  settings snapshot by its file name). ``--source TREE`` (once per tree)
  masks the folder a run imported MEEGqc from wherever a file names one of
  its modules (``<tree>/meg_qc/...`` in a recorded traceback), so a run of an
  exported commit and a run of a working tree compare equal.
* Numbers: equal when ``|a - b| <= RTOL * max(|a|, |b|) + ATOL`` with
  RTOL = 1e-9 and ATOL = 0 (NaN equals NaN, inf equals inf of the same sign).
  The report also counts values that are not bit-identical but within the
  tolerance, which is how run-to-run noise shows.
* TSV: header and every cell. Rows are aligned before comparing, because the
  row order of the per-channel tables changes from run to run (M1 1.4): on
  the ``Name`` column when it exists and is unique; else on the first column
  when it is an unnamed index of unique labels (channel x epoch matrices);
  GQI tables on subject, session, task, modality; a run log's timings files
  are compared by the rows they name only (levels by level and name, stages
  by level, name and stage; the one file of the timing step before step A
  by subject, recording and stage), because every other column is a clock,
  a duration, a count of parts or a process id. A cell holding a list of numbers
  as text is compared number by number. Files under 2 bytes are compared
  byte for byte (the headerless stimulus file).
* JSON: every value, recursively, except keys that hold a time or a version:
  IGNORED_KEYS below and ``GeneratedBy[*].Version``. JSON Lines (the
  progress records) as a multiset of lines without their ``t`` time (nor
  the ``timestamp`` of the errors they list).
* INI, TXT: text after path replacement; the metric log's ``Generated:``
  line is dropped.
* FIF (the recording's MNE Info): read with MNE and compared on channel
  names, kinds, units, coil types, locations, sampling rate, filters, bad
  channels, projector names, line frequency, measurement date and the
  device-to-head transform. Not byte for byte: MNE writes file ids.
* HTML reports: by their embedded figure data. Every figure payload
  (``<script id=... type='application/json'>``) is read as the page draws
  it: its plot template put back where it names one (since 3.1d a page holds
  each template once, ``<script id=... class='plot-template'
  type='application/json'>``, and a payload's layout names it by that id;
  before, every payload held its own), plotly's base64 ``bdata`` arrays
  decoded (since 3.1d a payload's numbers are in that form where they were
  lists before), and its arrays stored once put back into every trace that
  names one (since 3.1e, with the report option ``--store-values-once``, a
  payload's ``sharedArrays`` holds each array several of its traces hold, and
  a trace names it as ``{"sharedArray": <index>}``), and its channel names
  stored once put back (since 3.1h a channel x epoch map's payload holds each
  list of its channel names once, ``rowLabels``, and a ``customdata`` of its
  traces or controls names it: :func:`with_row_labels`); so a page of either
  form is compared with a page of the other value by value. What the page's
  Plot settings panel lists of its figures (since 3.1h, written once in the
  page: ``<script id=... class='plot-settings' type='application/json'>``)
  is not page text: it must list exactly each figure's kind and its
  controls' titles and labels (:func:`panel_problem`), else the page differs.
  It is compared trace by trace, number by number; a
  trace whose points are the same but in another order counts as
  ``order-only``. The rest of the page (with payloads, templates, the Plotly
  bundle and embedded images removed, and dates, durations and versions
  masked) is compared as text.
  Left out, because the report draws it at random: the vertical jitter of
  the channel dots in a subject report's distribution figures
  (universal_plots.py:3262); the dots' values are compared.
* Run logs (``*.log``): presence only. Their text is clocks, durations and
  process ids by nature.
* A split report (the report option ``--split-output``, 3.1f: a folder named
  like the report's file holding ``index.html``, one ``NN-<tab>.html`` per
  other top tab and ``plotly-<version>.min.js``) is read back as the single
  page it was cut from (:func:`split_page`): its tabs' panels in the page's
  order, every page's figure payloads ordered by their ids (the page's
  order; a split keeps the ids), its plot templates once, the folder's own
  parts (the links between its pages, their style, the plotly.js file's
  script element) taken out. It is listed under the single file's name, so
  a split folder compares with a single page and with another split folder,
  by the rules above.
* The subject report since M3.3 and the dataset report since 3.3c2
  (meg_qc.report: a page whose figures are
  specs, ``<script type="application/json" id="s-<n>">``, with the values
  several of them draw held once, ``id="r-<name>"``, and named
  ``{"$ref": name}``) is read by :func:`report_figures`: every figure by
  where the page shows it (its card, the recording or task, channel type and
  GQI attempt of the switch state, its view, its place in that view), its shared
  values put back as the page does and its binary arrays decoded; and the
  text of its pages (each page's cards and headers, the pages in their
  order, dates, durations and versions masked, and what its report
  information quotes of the calculation's run log, the command and the
  machine, masked as the run logs are read: presence only). Its folder form (one
  ``index.html``, ``NN-<page>.html`` files, plotly.js, the report's style
  sheet and script) is read as the one file. A report of this form against
  one of the form before is a difference ("the form of the report").

``--strict-order`` (added for M1 1.14, the reproducibility proof and the M2.2
refactoring steps, which must change no output at all): the same rules, except
that ORDER is part of the content and nothing a run used to draw at random is
left out:

* TSV rows are NOT aligned: row i of A is compared with row i of B, and a
  column order that differs is a difference. Timings files are compared by
  the rows they name IN ORDER.
* JSON lists are compared in order; "the same items in another order" is a
  difference. Text files likewise ("the same lines in another order").
* HTML figures are paired BY POSITION in the page (figure i of A with figure i
  of B), a figure whose traces or points come in another order is a
  difference, the page text must be in the same order, and the dots' vertical
  jitter of the subject reports' distribution figures is compared (since 1.14
  it is drawn from a seeded generator).
* Still masked in both modes, because a run cannot reproduce them: run stamps
  and dates in names and texts, durations, versions, the folder a run's copy of
  the data sat in, the ids a page gives its lazy figure payloads, and random
  element ids (UUIDs) in the page text. JSON Lines (the progress records,
  appended as recordings FINISH, so in the order the workers end) stay a
  multiset of lines.

The exit code is 0 only when nothing differs under the chosen rules; in strict
mode "order-only" and "equal-aligned" cannot occur. The summary line counts
the numbers that are within the tolerance but not bit-identical, so a strict
run that reports 0 there is bit-identical in every number.
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RTOL = 1e-9
ATOL = 0.0

#: Set by ``--strict-order`` (see the module docstring).
STRICT = False

#: JSON keys whose value is a time, a date or a version, ignored wherever
#: they appear: profile_manifest ``timestamp`` and ``meg_qc_version``,
#: metric log ``generated``, progress ``t``.
IGNORED_KEYS = {"timestamp", "generated", "t", "meg_qc_version"}

#: The work folders whose run folders are masked (see the docstring); set
#: by main from the trees compared and ``--work``.
WORK_FOLDERS: list = []
_PATH_PREFIX = re.compile(r"(?!)")  # matches nothing until main sets the work folders
_OUT_PREFIX = re.compile(r"(?!)")
_SOURCE_PREFIX = re.compile(r"(?!)")


def work_folder_of(path: Path):
    """The work folder of a golden run that ``path`` lies in: the parent of the
    nearest folder named ``out_<tag>``; None when there is none."""
    for folder in [path] + list(path.parents):
        if folder.name.startswith("out_"):
            return folder.parent
    return None


def _spellings(folders) -> list:
    """Each folder as given and resolved, without macOS' ``/private``, longest first."""
    spellings = set()
    for folder in folders:
        for text in (str(folder), str(Path(folder).resolve())):
            text = text.rstrip("/")
            spellings.add(text[len("/private"):] if text.startswith("/private/") else text)
    return sorted(spellings, key=len, reverse=True)


def set_work_folders(folders, sources=()) -> None:
    """Mask the run folders of each work folder, and the source trees a run
    imported MEEGqc from (``sources``: a traceback names the tree's files)."""
    global _PATH_PREFIX, _OUT_PREFIX, _SOURCE_PREFIX
    spellings = _spellings(folders)
    WORK_FOLDERS[:] = sorted(spellings)
    trees = _spellings(sources)
    _SOURCE_PREFIX = re.compile(r"(?!)") if not trees else re.compile(
        rf"(?:/private)?(?:{'|'.join(re.escape(s) for s in trees)})(?=/meg_qc/)")
    if not spellings:
        _PATH_PREFIX = _OUT_PREFIX = re.compile(r"(?!)")
        return
    alternatives = "|".join(re.escape(s) for s in spellings)
    _PATH_PREFIX = re.compile(
        rf"(?:/private)?(?:{alternatives})/(data|configs|cwd|settings)/[^/\"'\s<>]+")
    _OUT_PREFIX = re.compile(rf"(?:/private)?(?:{alternatives})/out_[^/\"'\s<>]+")
_NAME_STAMP = re.compile(r"Date\d{8}Time\d{6}")
_LOG_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}_\d{6}(?:-\d+)?")
_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|[-+]?inf|nan", re.I)


def norm_text(text: str) -> str:
    text = _SOURCE_PREFIX.sub("<source>", text)
    text = _PATH_PREFIX.sub(lambda m: f"<{m.group(1)}>", text)
    text = _NAME_STAMP.sub("Date<D>Time<T>", text)
    return _OUT_PREFIX.sub("<out>", text)


def norm_name(rel: str) -> str:
    return _LOG_STAMP.sub("<RUN>", _NAME_STAMP.sub("Date<D>Time<T>", rel))


# --------------------------------------------------------------------------- #
# numbers
# --------------------------------------------------------------------------- #
class Tally:
    """How many values were compared, how many were not bit-identical but
    within the tolerance, and the largest relative difference seen."""

    def __init__(self):
        self.values = 0
        self.inexact = 0
        self.max_rel = 0.0

    def add(self, other: "Tally"):
        self.values += other.values
        self.inexact += other.inexact
        self.max_rel = max(self.max_rel, other.max_rel)


def close(a: np.ndarray, b: np.ndarray, tally: Tally) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)
    same = (a == b) | both_nan
    with np.errstate(invalid="ignore", over="ignore"):
        diff = np.abs(a - b)
        scale = np.maximum(np.abs(a), np.abs(b))
        ok = same | (diff <= RTOL * scale + ATOL)
        rel = np.where(same, 0.0, np.where(scale > 0, diff / scale, np.inf))
    tally.values += a.size
    inexact = ok & ~same
    tally.inexact += int(inexact.sum())
    if inexact.any():
        tally.max_rel = max(tally.max_rel, float(np.nanmax(rel[inexact])))
    return ok


def numbers_in(text: str):
    found = _NUMBER.findall(text)
    rest = _NUMBER.sub("#", text)
    return rest, [float(x) for x in found]


def cells_equal(a: str, b: str, tally: Tally) -> bool:
    """Two TSV cells or JSON strings: equal as text, or as numbers."""
    if a == b:
        return True
    ra, na = numbers_in(a)
    rb, nb = numbers_in(b)
    if ra != rb or len(na) != len(nb) or not na:
        return False
    return bool(close(np.array(na), np.array(nb), tally).all())


# --------------------------------------------------------------------------- #
# TSV
# --------------------------------------------------------------------------- #
def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                       na_filter=False, encoding="utf-8")


def _align(df: pd.DataFrame, name: str):
    cols = list(df.columns)
    if "Name" in cols and df["Name"].is_unique:
        return df.sort_values("Name", kind="stable").reset_index(drop=True), "Name"
    if {"subject", "task"} <= set(cols) and "GlobalQuality" in name:
        keys = [c for c in ("subject", "session", "task", "modality") if c in cols]
        return df.sort_values(keys, kind="stable").reset_index(drop=True), "+".join(keys)
    first = cols[0] if cols else None
    if first is not None and (first == "" or first.startswith("Unnamed")):
        col = df[first]
        if col.is_unique and not pd.to_numeric(col, errors="coerce").notna().all():
            return df.sort_values(first, kind="stable").reset_index(drop=True), "first column"
    return df.reset_index(drop=True), "row order"


#: The ends of a run log's timings files' names: its levels and its stages.
TIMINGS_FILES = ("_timings.tsv", "_stages.tsv")


def timings_key(columns) -> list:
    """The columns that name a timings file's rows: today's levels and stages
    files (level, name, and a stage's stage_id), or the one file the timing
    step wrote before step A (subject, recording, stage)."""
    columns = list(columns)
    names = ("level", "name", "stage_id") if "name" in columns else ("subject", "recording", "stage")
    return [c for c in names if c in columns]


def compare_tsv(pa: Path, pb: Path, rel: str, tally: Tally):
    if pa.stat().st_size < 2 or pb.stat().st_size < 2:
        same = pa.read_bytes() == pb.read_bytes()
        return ("equal" if same else "diff"), ("bytes" if same else "bytes differ")
    a, b = read_tsv(pa), read_tsv(pb)
    if rel.endswith(TIMINGS_FILES):
        key = timings_key(a.columns)
        if key != timings_key(b.columns):
            return "diff", f"timings named by {key} vs {timings_key(b.columns)}"
        if STRICT:
            sa_, sb_ = list(map(tuple, a[key].values.tolist())), list(map(tuple, b[key].values.tolist()))
            first = next((i for i, (x, y) in enumerate(zip(sa_, sb_)) if x != y), None)
            same = sa_ == sb_
            return ("equal" if same else "diff"), f"rows by {key} in order" + (
                "" if same else f": {len(sa_)} vs {len(sb_)} rows, first differing row {first}")
        ka = Counter(map(tuple, a[key].values.tolist()))
        kb = Counter(map(tuple, b[key].values.tolist()))
        return ("equal" if ka == kb else "diff"), f"rows by {key}" + (
            "" if ka == kb else f": {len(ka - kb)} only in A, {len(kb - ka)} only in B")
    notes = []
    columns_differ = False
    if list(a.columns) != list(b.columns):
        in_a, in_b = set(a.columns), set(b.columns)     # built once: a table can have thousands of columns
        if in_a != in_b:
            only_a = [c for c in a.columns if c not in in_b]
            only_b = [c for c in b.columns if c not in in_a]
            notes.append(f"columns only in A {only_a[:8]} ({len(only_a)}), only in B {only_b[:8]} ({len(only_b)})")
            columns_differ = True
            common = [c for c in a.columns if c in in_b]
            a, b = a[common], b[common]
        else:
            if STRICT:
                return "diff", "column order differs"
            notes.append("column order differs")
            b = b[list(a.columns)]
    if len(a) != len(b):
        return "diff", f"rows {len(a)} vs {len(b)}"
    if STRICT:
        a2, how = a.reset_index(drop=True), "row order"
        b2 = b.reset_index(drop=True)
    else:
        a2, how = _align(a, rel)
        b2, _ = _align(b, rel)
    bad = []
    for col in a2.columns:
        va = a2[col].map(norm_text).values
        vb = b2[col].map(norm_text).values
        neq = np.nonzero(va != vb)[0]
        if not len(neq):
            continue
        fa = pd.to_numeric(pd.Series(va[neq]), errors="coerce").values
        fb = pd.to_numeric(pd.Series(vb[neq]), errors="coerce").values
        numeric = ~np.isnan(fa) & ~np.isnan(fb)
        ok = np.zeros(len(neq), dtype=bool)
        if numeric.any():
            ok[numeric] = close(fa[numeric], fb[numeric], tally)
        for i in np.nonzero(~numeric)[0]:
            ok[i] = cells_equal(str(va[neq[i]]), str(vb[neq[i]]), tally)
        if not ok.all():
            r = neq[np.nonzero(~ok)[0][0]]
            bad.append(f"{col!s}: {int((~ok).sum())} cell(s), first row {r}: "
                       f"{str(va[r])[:60]!r} vs {str(vb[r])[:60]!r}")
    if bad:
        cols = [b_.split(":")[0] for b_ in bad]
        return "diff", "; ".join(notes + [f"aligned on {how}; {len(bad)} common column(s) differ: {cols[:12]}"] + bad[:2])
    if columns_differ:
        return "diff", "; ".join(notes + ["the common columns are equal"])
    status = "equal"
    if how in ("Name", "first column"):
        key = "Name" if how == "Name" else a.columns[0]
        if a[key].tolist() != b[key].tolist():
            status = "equal-aligned"
            notes.append(f"row order differs (aligned on {how})")
    elif how != "row order":
        keys = how.split("+")
        if a[keys].values.tolist() != b[keys].values.tolist():
            status = "equal-aligned"
            notes.append(f"row order differs (aligned on {how})")
    return status, "; ".join(notes)


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def compare_json_values(a, b, path: str, tally: Tally, out: list):
    if len(out) > 20:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        a = {norm_name(k): v for k, v in a.items()}
        b = {norm_name(k): v for k, v in b.items()}
        for k in sorted(set(a) | set(b)):
            if k in IGNORED_KEYS:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'A' if k in a else 'B'}")
                continue
            if k == "Version" and "GeneratedBy" in path:
                continue
            compare_json_values(a[k], b[k], f"{path}/{k}", tally, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        if a and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a + b):
            ok = close(np.array(a, dtype=float), np.array(b, dtype=float), tally)
            if not ok.all():
                out.append(f"{path}: {int((~ok).sum())} number(s) differ")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            compare_json_values(x, y, f"{path}[{i}]", tally, out)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        if a != b:
            out.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not close(np.array([a]), np.array([b]), tally).all():
            out.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, str) and isinstance(b, str):
        if not cells_equal(norm_text(a), norm_text(b), tally):
            out.append(f"{path}: {a[:60]!r} vs {b[:60]!r}")
    elif a != b:
        out.append(f"{path}: {type(a).__name__} vs {type(b).__name__}")


def canon(obj):
    """``obj`` with every list sorted by its items' JSON text (recursively):
    two values equal under canon hold the same items in another order."""
    if isinstance(obj, dict):
        return {norm_name(k): canon(v) for k, v in obj.items() if k not in IGNORED_KEYS}
    if isinstance(obj, list):
        items = [canon(v) for v in obj]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if isinstance(obj, str):
        return norm_text(obj)
    return obj


def _flatten(obj, nums, strs):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k not in IGNORED_KEYS and k != "uid":
                _flatten(v, nums, strs)
    elif isinstance(obj, list):
        for v in obj:
            _flatten(v, nums, strs)
    elif isinstance(obj, bool) or obj is None:
        strs.append(repr(obj))
    elif isinstance(obj, (int, float)):
        nums.append(float(obj))
    else:
        strs.append(norm_text(str(obj)))


def same_items(a, b, tally: Tally) -> bool:
    """The same numbers and strings, in any order (numbers within the
    tolerance after sorting). Used only after an exact comparison failed, to
    tell a permutation (rows written in another order) from a change."""
    na, sa, nb, sb = [], [], [], []
    _flatten(a, na, sa)
    _flatten(b, nb, sb)
    if len(na) != len(nb) or sorted(sa) != sorted(sb):
        return False
    if not na:
        return True
    xa, xb = np.sort(np.array(na)), np.sort(np.array(nb))
    return bool(close(xa, xb, tally).all())


def _all_json_diffs(a, b, path, out):
    """Every differing path (no limit), for the detail line."""
    if isinstance(a, dict) and isinstance(b, dict):
        a = {norm_name(k): v for k, v in a.items()}
        b = {norm_name(k): v for k, v in b.items()}
        for k in sorted(set(a) | set(b)):
            if k in IGNORED_KEYS or (k == "Version" and "GeneratedBy" in path):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'A' if k in a else 'B'}")
            else:
                _all_json_diffs(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _all_json_diffs(x, y, f"{path}[{i}]", out)
    else:
        tmp = []
        compare_json_values(a, b, path, Tally(), tmp)
        out.extend(tmp)


def _load_json(path: Path):
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"\bNaN\b", "NaN", text)
    return json.loads(text)


def compare_json(pa: Path, pb: Path, rel: str, tally: Tally):
    a, b = _load_json(pa), _load_json(pb)
    out = []
    compare_json_values(a, b, "", tally, out)
    if not out:
        return "equal", ""
    again = []
    compare_json_values(canon(a), canon(b), "", Tally(), again)
    if not again:
        if STRICT:
            return "diff", ("the same items in another order (strict): "
                            + "; ".join(out[:3]))
        return "order-only", "the same items in another order (lists compared as sets)"
    full = []
    _all_json_diffs(a, b, "", full)
    groups = Counter("/".join(d.split(":")[0].split("/")[:3]) for d in full)
    return "diff", f"{len(full)} difference(s) under {dict(groups.most_common(12))}; first: " + "; ".join(out[:3])


def without_ignored(obj):
    """``obj`` without the keys that hold a time or a version (IGNORED_KEYS), at any depth: a
    progress record's errors carry their own ``timestamp``."""
    if isinstance(obj, dict):
        return {k: without_ignored(v) for k, v in obj.items() if k not in IGNORED_KEYS}
    if isinstance(obj, list):
        return [without_ignored(v) for v in obj]
    return obj


def compare_jsonl(pa: Path, pb: Path, rel: str, tally: Tally):
    def lines(p):
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(norm_text(json.dumps(without_ignored(json.loads(line)), sort_keys=True)))
        return Counter(rows)
    la, lb = lines(pa), lines(pb)
    note = "" if la == lb else f"{sum((la - lb).values())} line(s) only in A, {sum((lb - la).values())} only in B"
    return ("equal" if la == lb else "diff"), note


# --------------------------------------------------------------------------- #
# text, FIF
# --------------------------------------------------------------------------- #
def compare_text(pa: Path, pb: Path, rel: str, tally: Tally):
    def clean(p):
        lines = norm_text(p.read_text(encoding="utf-8", errors="replace")).splitlines()
        return [l for l in lines if not l.startswith("Generated:")]
    a, b = clean(pa), clean(pb)
    if a == b:
        return "equal", ""
    if sorted(a) == sorted(b):
        if STRICT:
            first = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            return "diff", f"the same lines in another order (strict), first at line {first}: {a[first][:70]!r}"
        return "order-only", "the same lines in another order"
    ca, cb = Counter(a), Counter(b)
    oa, ob = list((ca - cb).elements()), list((cb - ca).elements())
    if len(oa) + len(ob) <= 8:
        return "diff", f"lines only in A {[x[:70] for x in oa]}, only in B {[x[:70] for x in ob]}"
    n = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return "diff", f"{n} line(s) differ, first {first}: {a[first][:70] if first < len(a) else ''!r} vs {b[first][:70] if first < len(b) else ''!r}"


def compare_fif(pa: Path, pb: Path, rel: str, tally: Tally):
    import mne
    ia = mne.io.read_info(pa, verbose="ERROR")
    ib = mne.io.read_info(pb, verbose="ERROR")
    out = []
    for key in ("ch_names", "bads", "nchan"):
        if ia[key] != ib[key]:
            out.append(key)
    for key in ("sfreq", "highpass", "lowpass", "line_freq"):
        x, y = ia.get(key), ib.get(key)
        if (x is None) != (y is None) or (x is not None and not close(np.array([x]), np.array([y]), tally).all()):
            out.append(key)
    if str(ia.get("meas_date")) != str(ib.get("meas_date")):
        out.append("meas_date")
    if [p["desc"] for p in ia["projs"]] != [p["desc"] for p in ib["projs"]]:
        out.append("projs")
    for field in ("kind", "unit", "coil_type"):
        if [int(c[field]) for c in ia["chs"]] != [int(c[field]) for c in ib["chs"]]:
            out.append(f"chs.{field}")
    if ia["nchan"] == ib["nchan"]:
        la = np.array([c["loc"] for c in ia["chs"]])
        lb = np.array([c["loc"] for c in ib["chs"]])
        if not close(la, lb, tally).all():
            out.append("chs.loc")
    ta, tb = ia.get("dev_head_t"), ib.get("dev_head_t")
    if (ta is None) != (tb is None) or (ta is not None and not close(ta["trans"], tb["trans"], tally).all()):
        out.append("dev_head_t")
    return ("equal" if not out else "diff"), ("Info fields" if not out else "differ: " + ", ".join(out))


# --------------------------------------------------------------------------- #
# HTML reports
# --------------------------------------------------------------------------- #
_PAYLOAD = re.compile(r"<script id='([^']+)' type='application/json'>(.*?)</script>", re.S)
_TEMPLATE = re.compile(r"<script id='([^']+)' class='plot-template' type='application/json'>(.*?)</script>", re.S)
#: What a page's Plot settings panel lists of its figures (since 3.1h; meg_qc.plotting.settings_panel).
_PANEL = re.compile(r"<script id='[^']+' class='plot-settings' type='application/json'>(.*?)</script>", re.S)
#: A figure payload's id.
_PAYLOAD_ID_OF = re.compile(r"<script id='([^']+)' type='application/json'>")
_ANY_SCRIPT = re.compile(r"<script\b[^>]*>(.*?)</script>", re.S)
_IMG = re.compile(r"data:image/[a-z+]+;base64,[A-Za-z0-9+/=]+")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?")
#: A duration in every form meg_qc.timing.format_duration writes, masked whole:
#: compact (``0.4 s``, ``42 s``, ``6 min 13 s``, ``2 h 05 min 03 s``,
#: ``1 d 03 h 00 min 12 s``) and fixed width (``0 d 00 h 06 min 13 s``,
#: ``0 d 00 h 00 min 02.6 s``).
_DURATION = re.compile(r"(?:\d+ d )?(?:\d+ h )?(?:\d+ min )?\d+(?:\.\d+)? s\b")
_VERSION = re.compile(r"(MEEGqc version:</strong> |MEEGqc )\d+\.\d+\.\d+\S*")


def _decode(obj):
    """plotly's typed arrays ({dtype, bdata[, shape]}) to lists."""
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj:
            arr = np.frombuffer(base64.b64decode(obj["bdata"]), dtype=np.dtype(obj["dtype"]))
            if obj.get("shape"):
                shape = [int(s) for s in str(obj["shape"]).split(",")]
                arr = arr.reshape(shape)
            return arr.astype(float).tolist()
        return {k: _decode(v) for k, v in obj.items() if k != "uid"}
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    return obj


#: A split report's folder (meg_qc.outputs.split_reports): its first page,
#: and the names of the files it holds.
_SPLIT_INDEX = "index.html"
_SPLIT_FILE = re.compile(r"index\.html|\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*\.html|plotly-[0-9A-Za-z.+-]+\.min\.js"
                         r"|meegqc-report-[0-9A-Za-z.+-]+\.(?:css|js)")
_SPLIT_STYLE = re.compile(r"  <style>\n    a\.tab-link \{ display: inline-block;.*?  </style>\n", re.S)
_SPLIT_NAV = re.compile(r"      <nav class='split-nav'>.*?</nav>\n", re.S)
_ROW_ITEM = re.compile(r"<a class='tab-link' href='([^']+)'>(.*?)</a>|"
                       r"<button class='tab-btn(?: active)?' data-target='([^']+)'>(.*?)</button>")
_PAYLOAD_NUMBER = re.compile(r"-(\d+)$")
_BODY_END = "\n    </section>\n  </main>"
#: The first line of every page's script, after its payloads.
_SCRIPT_OPEN = "\n  <script>\n    (function() {"
#: The line a page built with report options says them in (meg_qc.plotting.page_sections.note_html),
#: when it holds --split-output: the folder's own option, not the page's.
_SPLIT_FLAG = re.compile(r"<p><strong>Report options:</strong> ([^<]*?)\s?--split-output\s?([^<]*)</p>")


def is_split_folder(folder: Path) -> bool:
    """True when ``folder`` is a split report's: its index and nothing but
    a split report's files."""
    try:
        names = [p.name for p in folder.iterdir()]
    except (FileNotFoundError, NotADirectoryError):
        return False
    return _SPLIT_INDEX in names and all(_SPLIT_FILE.fullmatch(name) for name in names)


def _panels(text: str) -> dict:
    """The panels of a split report's page ``text``, by tab: each from its
    start to the next one's, the last to the end of the page's body, the
    open one's opening tag as a closed one's."""
    row = text.index('<div class="tab-row">')
    targets = [m.group(3) for m in _ROW_ITEM.finditer(text, row, text.index("</div>", row)) if m.group(3)]
    starts = sorted((text.index(f"<div id='{t}' class='tab-content"), t) for t in targets)
    ends = [start for start, _ in starts[1:]] + [text.index(_BODY_END, starts[-1][0])]
    return {t: text[start:end].rstrip("\n").replace(f"<div id='{t}' class='tab-content active'>",
                                                     f"<div id='{t}' class='tab-content'>", 1)
            for (start, t), end in zip(starts, ends)}


def split_page(folder: Path) -> str:
    """A split report's folder read back as the single page it was cut from:
    the index with every tab's button and panel in the page's order (the
    first open), every page's plot templates and figure payloads in the
    order of their ids, and without the folder's own parts (the links, their
    style, the list of pages)."""
    pages = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in sorted(folder.glob("*.html"))}
    panels = {}
    for text in pages.values():
        panels.update(_panels(text))
    index = pages[_SPLIT_INDEX]
    row = index.index('<div class="tab-row">')
    row_end = index.index("</div>", row)
    buttons, cut = [], []
    for k, item in enumerate(_ROW_ITEM.finditer(index, row, row_end)):
        if item.group(1):
            target = re.search(r"<button class='tab-btn active' data-target='([^']+)'>", pages[item.group(1)]).group(1)
        else:
            target = item.group(3)
        label = item.group(2) if item.group(1) else item.group(4)
        buttons.append(f"<button class='tab-btn{' active' if k == 0 else ''}' data-target='{target}'>{label}</button>")
        cut.append(panels[target].replace(f"<div id='{target}' class='tab-content'>",
                                          f"<div id='{target}' class='tab-content active'>", 1) if k == 0
                   else panels[target])
    scripts = {}
    for text in pages.values():
        for kind in (_TEMPLATE, _PAYLOAD):
            for m in kind.finditer(text):
                scripts.setdefault(m.group(1), m.group(0))

    def order(ident):
        number = _PAYLOAD_NUMBER.search(ident)
        return "plot-template" not in scripts[ident], int(number.group(1)) if number else 0

    first_panel = index.index("<div id='", row_end)
    body_end = index.index(_BODY_END, first_panel)
    after = index[body_end:]
    found = list(_TEMPLATE.finditer(after)) + list(_PAYLOAD.finditer(after))
    # Where the page's templates and payloads are (in an index without a figure: before its script).
    start = min(m.start() for m in found) if found else after.index(_SCRIPT_OPEN)
    end = max(m.end() for m in found) if found else start
    after = after[:start] + "".join(scripts[i] for i in sorted(scripts, key=order)) + after[end:]
    head = _SPLIT_NAV.sub("", _SPLIT_STYLE.sub("", index[:row]))
    head = _SPLIT_FLAG.sub(lambda m: "" if m.group(1) == m.group(2) == "" else m.group(0).replace(" --split-output", "")
                           .replace("--split-output ", ""), head)
    return (head + '<div class="tab-row">\n        ' + "".join(buttons) + "\n      </div>"
            + index[row_end + len("</div>"):first_panel] + "".join(cut) + after)


def read_page(path: Path) -> str:
    """A report page's text: the file's, or a split report folder's page
    (:func:`split_page`)."""
    return split_page(path) if path.is_dir() else path.read_text(encoding="utf-8", errors="replace")


def payloads_as_drawn(page: str) -> list:
    """The page's figure payloads as its script draws them: each one's plot
    template put back where its layout names one of the page's templates (a
    name the page does not hold stays as it is, and differs), and its arrays
    stored once put back (:func:`with_shared_arrays`)."""
    templates = {tid: text for tid, text in _TEMPLATE.findall(page)}
    out = []
    for _pid, text in _PAYLOAD.findall(page):
        payload = json.loads(text)
        layout = payload.get("figure", {}).get("layout") if isinstance(payload.get("figure"), dict) else None
        if isinstance(layout, dict) and isinstance(layout.get("template"), str) and layout["template"] in templates:
            layout["template"] = json.loads(templates[layout["template"]])
        out.append(with_shared_arrays(with_row_labels(payload)))
    return out


#: A payload's channel names stored once, and how a customdata names them (meg_qc.plotting.row_labels).
_ROW_LABELS, _COLUMNS = "rowLabels", "columns"


def with_row_labels(payload: dict) -> dict:
    """A payload whose ``rowLabels`` (since 3.1h: the lists of channel names
    of a channel x epoch map, stored once) are put back, as the page's script
    does: into each trace's ``customdata`` and each ``customdata`` entry of
    its restyle and update buttons' data updates (their ``args`` and
    ``args2``) that names one
    (``{"rowLabels": i}``: the list; ``{"rowLabels": i, "columns": n}``: its
    rows, each name repeated n times); the key itself removed. A payload
    without one is given back as it is."""
    lists = payload.pop(_ROW_LABELS, None) if isinstance(payload, dict) else None
    if not isinstance(lists, list):
        return payload
    figure = payload.get("figure") if isinstance(payload.get("figure"), dict) else {}
    for trace in figure.get("data") or []:
        if isinstance(trace, dict) and "customdata" in trace:
            trace["customdata"] = _named_labels(trace["customdata"], lists)
    for control in payload.get("controls") or []:
        for button in control.get("buttons") or []:
            for args in (button.get("args"), button.get("args2")):
                update = (args[0] if button.get("method") in ("restyle", "update") and isinstance(args, list) and args
                          else None)
                if isinstance(update, dict) and isinstance(update.get("customdata"), list):
                    update["customdata"] = [_named_labels(value, lists) for value in update["customdata"]]
    return payload


def _named_labels(value, lists: list):
    """``value``, or the names it names (a name the payload does not hold
    stays as it is, and differs)."""
    if not (isinstance(value, dict) and isinstance(value.get(_ROW_LABELS), int) and value[_ROW_LABELS] in range(len(lists))):
        return value
    names = list(lists[value[_ROW_LABELS]])
    columns = value.get(_COLUMNS)
    return names if columns is None else [[name] * columns for name in names]


def panel_problem(page: str, payloads: list) -> str:
    """What is wrong with what a page's Plot settings panel lists of its
    figures (since 3.1h it is written once in the page:
    meg_qc.plotting.settings_panel), against the page's own ``payloads`` (as
    :func:`payloads_as_drawn` gives them, in the page's order): "" when it
    lists exactly each figure's kind and its controls' titles and buttons'
    labels, for the figures with controls, or when the page has no list (a
    page built before 3.1h)."""
    found = _PANEL.search(page)
    if not found:
        return ""
    listed = json.loads(found.group(1))
    expected = {}
    for pid, payload in zip(_PAYLOAD_ID_OF.findall(page), payloads):
        controls = payload.get("controls") or []
        if controls:
            expected[pid] = {"kind": payload.get("kind"), "controls": [
                {"title": c.get("title"), "buttons": [{"label": b.get("label")} for b in c.get("buttons", ())]}
                for c in controls]}
    entries, of = listed.get("entries") or [], listed.get("of") or {}
    got = {pid: entries[i] for pid, i in of.items() if isinstance(i, int) and i in range(len(entries))}
    if got != expected or len(got) != len(of):
        wrong = sorted(set(expected) ^ set(got) | {k for k in expected if k in got and got[k] != expected[k]})
        return f"the Plot settings list differs from the figures' controls ({len(wrong)} figures, e.g. {wrong[:3]})"
    return ""


#: A payload's arrays stored once, and how a trace names one (meg_qc.plotting.shared_values).
_SHARED, _NAMED = "sharedArrays", "sharedArray"


def with_shared_arrays(payload: dict) -> dict:
    """A payload whose ``sharedArrays`` (the arrays several of its traces
    hold, stored once) are put back, a copy into each trace property that
    names one (``{"sharedArray": <index>}``), as the page's script does; the
    key itself removed. A payload without one is given back as it is."""
    shared = payload.pop(_SHARED, None) if isinstance(payload, dict) else None
    if isinstance(shared, list) and isinstance(payload.get("figure"), dict):
        for trace in payload["figure"].get("data") or []:
            _put_back(trace, shared)
    return payload


def _put_back(holder: dict, shared: list) -> None:
    """Each property of ``holder`` (and of the dicts in it) that names an
    array of ``shared`` gets a copy of it; a name the payload does not hold
    stays as it is (and differs)."""
    for key, value in holder.items():
        if isinstance(value, dict) and list(value) == [_NAMED] and value[_NAMED] in range(len(shared)):
            holder[key] = copy.deepcopy(shared[value[_NAMED]])
        elif isinstance(value, dict):
            _put_back(value, shared)


def _flat_numbers(v):
    try:
        arr = np.array(v, dtype=float)
        return arr.ravel()
    except (TypeError, ValueError):
        return None


#: plotly.js loaded from a split report's folder, read as a page's own (both a script left out).
_PLOTLY_FILE_SCRIPT = re.compile(r'<script src="plotly-[0-9A-Za-z.+-]+\.min\.js"></script>')


def _page_text(html: str) -> list:
    html = _PANEL.sub("", _TEMPLATE.sub("", _PAYLOAD.sub("", html)))
    html = _ANY_SCRIPT.sub(lambda m: "<script/>" if len(m.group(1)) > 200_000 else m.group(0), html)
    html = _PLOTLY_FILE_SCRIPT.sub("<script/>", html)
    html = _IMG.sub("<img>", html)
    html = norm_text(html)
    html = _VERSION.sub(lambda m: m.group(1) + "<version>", html)
    html = _DURATION.sub("<duration>", _DATE.sub("<date>", html))
    html = re.sub(r"Date\d{8}Time\d{6}", "Date<D>Time<T>", html)
    html = _PAYLOAD_ID.sub("lazy-payload-N", _UUID.sub("<uuid>", html))
    return html.splitlines()


_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_PAYLOAD_ID = re.compile(r"lazy-(?:qc-)?payload-\d+|lazy-plot-\d+")


def _mask_random(d: dict) -> dict:
    """Leave out what a report draws at random, and only that: the vertical
    position of each channel's dot around the box of a subject report's
    distribution figure (``random.uniform(-0.2 * boxwidth, 0.2 * boxwidth)``,
    universal_plots.py:3262). The dot's value (x) is compared."""
    if d.get("kind") != "Distribution":
        return d
    for t in d.get("figure", {}).get("data", []):
        y = t.get("y")
        if (t.get("type") == "scatter" and t.get("mode") == "markers"
                and isinstance(y, list) and len(y) == 1
                and isinstance(y[0], (int, float)) and abs(y[0]) <= 0.08 + 1e-12):
            t["y"] = ["<jitter>"]
    return d


def _signature(d: dict) -> str:
    """What a figure is, independent of where the page puts it: its kind,
    title, axis titles and trace names and types."""
    fig = d.get("figure", {})
    lay = fig.get("layout", {})
    def title(t):
        return t.get("text") if isinstance(t, dict) else t
    parts = [d.get("kind"), title(lay.get("title")),
             title((lay.get("xaxis") or {}).get("title")), title((lay.get("yaxis") or {}).get("title"))]
    # Traces as a sorted list: the same figure may draw its traces (one per
    # lobe or channel) in another order when the tables' rows came in
    # another order.
    parts.append(sorted(json.dumps([t.get("type"), t.get("name")], default=str)
                        for t in fig.get("data", [])))
    return norm_text(json.dumps(parts, sort_keys=True, default=str))


#: The subject and dataset reports since M3.3 (meg_qc.report.page): its generator line, its specs and shared values, and
#: where it shows each figure.
_REPORT_GENERATOR = '<meta name="generator" content="MEEGqc">'
_REPORT_JSON = re.compile(r'<script type="application/json" id="([^"]+)">(.*?)</script>', re.S)
_REPORT_PAGE = re.compile(r'<section class="page" id="page-([^"]+)"[^>]*data-no="(\d+)"')
#: What a report's information quotes of the calculation's run log (the command as typed, the machine),
#: which the comparison reads as it reads run logs: presence only.
_RUN_LOG_FACTS = re.compile(r"(<dt>(?:Calculation command|Software and machine)</dt><dd>).*?(</dd>)", re.S)
_REPORT_PLACE = re.compile(r'<article class="card" id="card-([^"]+)"|<div class="key"([^>]*)>|'
                           r'<div class="vplot[^"]*" data-v="([^"]+)"|data-spec="(\d+)"')


def _report_texts(path: Path) -> list:
    if path.is_dir():
        return [p.read_text(encoding="utf-8", errors="replace") for p in sorted(path.glob("*.html"))]
    return [path.read_text(encoding="utf-8", errors="replace")]


def is_report(path: Path) -> bool:
    """True for a subject or dataset report of the form since M3.3 (its file, or its folder)."""
    first = (path / _SPLIT_INDEX) if path.is_dir() else path
    with open(first, encoding="utf-8", errors="replace") as fh:
        return _REPORT_GENERATOR in fh.read(4000)


def _resolved(node, shared: dict):
    if isinstance(node, dict):
        if isinstance(node.get("$ref"), str) and node["$ref"] in shared:
            value = shared[node["$ref"]]
            rest = {k: _resolved(v, shared) for k, v in node.items() if k != "$ref"}
            return {**value, **rest} if isinstance(value, dict) else value
        return {k: _resolved(v, shared) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolved(v, shared) for v in node]
    return node


def report_figures(path: Path):
    """A subject or dataset report (M3.3) as ({place: figure}, page text lines): see the module's text."""
    texts = _report_texts(path)
    specs, shared = {}, {}
    for text in texts:
        for ident, body in _REPORT_JSON.findall(text):
            if ident.startswith("s-"):
                specs[ident[2:]] = json.loads(body.replace("<\\/", "</"))
            elif ident.startswith("r-"):
                shared[ident[2:]] = json.loads(body.replace("<\\/", "</"))
    pages = []
    for text in texts:
        found = list(_REPORT_PAGE.finditer(text))
        for k, m in enumerate(found):
            end = found[k + 1].start() if k + 1 < len(found) else text.index("</main>", m.start())
            pages.append((int(m.group(2)), text[m.start():end]))
    figures, lines = {}, []
    for _number, body in sorted(pages):
        card = key = view = ""
        n = 0
        for m in _REPORT_PLACE.finditer(body):
            if m.group(1) is not None:
                card, key, view = m.group(1), "", ""
            elif m.group(2) is not None:
                key, view = " ".join(re.findall(r'data-[a-z]+="[^"]*"', m.group(2))), ""
            elif m.group(3) is not None:
                view, n = m.group(3), 0
            else:
                figures[f"{card} [{key}] {view} {n}"] = _decode(_resolved(specs[m.group(4)], shared))
                n += 1
        visible = re.sub(r"<[^>]+>", "\n", _RUN_LOG_FACTS.sub(r"\1(the run log's)\2", body))
        visible = _VERSION.sub(lambda v: v.group(1) + "<version>", norm_text(visible))
        visible = _DURATION.sub("<duration>", _DATE.sub("<date>", visible))
        lines += [line.strip() for line in visible.splitlines() if line.strip()]
    return figures, lines


def _compare_reports(pa: Path, pb: Path, tally: Tally):
    """Two reports of the M3.3 form: every figure at its place, then the text of the pages."""
    fa, ta = report_figures(pa)
    fb, tb = report_figures(pb)
    if set(fa) != set(fb):
        only_a, only_b = sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))
        return "diff", (f"figures at {len(only_a)} places only in A, {len(only_b)} only in B, e.g. "
                        f"{(only_a[:1] or [''])[0]!r} vs {(only_b[:1] or [''])[0]!r}")
    differing, order, first_bad = Counter(), 0, None
    for place in sorted(fa):
        out = []
        compare_json_values(fa[place], fb[place], "", tally, out)
        if not out:
            continue
        if not STRICT and same_items(fa[place], fb[place], tally):
            order += 1
            continue
        differing[place.split(" ")[0]] += 1
        first_bad = first_bad or f"{place}: {out[0][:120]}"
    notes = [f"{len(fa)} figures"]
    status = "equal"
    if order:
        notes.append(f"{order} hold the same values in another order")
        status = "order-only"
    if differing:
        notes.append(f"{sum(differing.values())} differ (first {first_bad}); by card {dict(differing.most_common(15))}")
        status = "diff"
    if ta != tb:
        if not STRICT and sorted(ta) == sorted(tb):
            notes.append("page text: the same lines in another order")
            status = "order-only" if status == "equal" else status
        else:
            ca, cb = Counter(ta), Counter(tb)
            only_a, only_b = list((ca - cb).elements()), list((cb - ca).elements())
            status = "diff"
            notes.append(f"page text: {len(only_a)} line(s) only in A, {len(only_b)} only in B, e.g. "
                         f"{(only_a[0][:90] if only_a else '')!r} vs {(only_b[0][:90] if only_b else '')!r}")
    return status, "; ".join(notes)


def compare_html(pa: Path, pb: Path, rel: str, tally: Tally):
    new_a, new_b = is_report(pa), is_report(pb)
    if new_a or new_b:
        if new_a and new_b:
            return _compare_reports(pa, pb, tally)
        return "diff", (f"the form of the report: A {'the report of M3.3' if new_a else 'the form before'}, "
                        f"B {'the report of M3.3' if new_b else 'the form before'}")
    sa, sb = read_page(pa), read_page(pb)
    keep = (lambda d: d) if STRICT else _mask_random
    da = [keep(_decode(p)) for p in payloads_as_drawn(sa)]
    db = [keep(_decode(p)) for p in payloads_as_drawn(sb)]
    if len(da) != len(db):
        return "diff", f"figure payloads {len(da)} vs {len(db)}"
    wrong = [f"{side}: {problem}" for side, page, payloads in (("A", sa, da), ("B", sb, db))
             for problem in [panel_problem(page, payloads)] if problem]
    if wrong:
        return "diff", "; ".join(wrong)
    if STRICT:
        return _compare_html_strict(da, db, sa, sb, tally)
    # Pair figures by what they are, in page order within one signature, so
    # a page that shows the same figures in another order still pairs them.
    by_sig = defaultdict(list)
    for item in db:
        by_sig[_signature(item)].append(item)
    pairs, unpaired = [], 0
    moved = 0
    for i, item in enumerate(da):
        sig = _signature(item)
        if by_sig.get(sig):
            other = by_sig[sig].pop(0)
            moved += other is not db[i]
            pairs.append((item, other))
        else:
            unpaired += 1
    if unpaired:
        sa_ = Counter(_signature(x) for x in da)
        sb_ = Counter(_signature(x) for x in db)
        def short(sig):
            parts = json.loads(sig)
            return f"{parts[0]}: {parts[1]}"[:90]
        only_a = sorted({short(k) for k in (sa_ - sb_)})
        only_b = sorted({short(k) for k in (sb_ - sa_)})
        return "diff", (f"{unpaired} of {len(da)} figures have no counterpart; only in A {only_a[:10]}; "
                        f"only in B {only_b[:10]}")
    counts = Counter()
    differing = Counter()
    first_bad = None
    for x, y in pairs:
        out = []
        compare_json_values(x, y, "", tally, out)
        if not out:
            counts["equal"] += 1
        elif same_items(x, y, tally):
            counts["order"] += 1
        else:
            counts["diff"] += 1
            parts = json.loads(_signature(x))
            differing[f"{parts[0]}: {parts[1]}"[:80]] += 1
            if first_bad is None:
                first_bad = f"{_signature(x)[:80]}: {out[0][:120]}"
    notes = [f"{len(da)} figures"]
    status = "equal"
    if moved:
        notes.append(f"{moved} shown at another place in the page")
        status = "order-only"
    if counts["order"]:
        notes.append(f"{counts['order']} hold the same values in another order")
        status = "order-only"
    if counts["diff"]:
        notes.append(f"{counts['diff']} differ (first {first_bad}); by title {dict(differing.most_common(15))}")
        status = "diff"
    ta, tb = _page_text(sa), _page_text(sb)
    if ta != tb:
        if sorted(ta) == sorted(tb):
            notes.append("page text: the same lines in another order")
            status = "order-only" if status == "equal" else status
        else:
            ca, cb = Counter(ta), Counter(tb)
            only_a = list((ca - cb).elements())
            only_b = list((cb - ca).elements())
            status = "diff"
            notes.append(f"page text: {len(only_a)} line(s) only in A, {len(only_b)} only in B, e.g. "
                         f"{(only_a[0][:90] if only_a else '')!r} vs {(only_b[0][:90] if only_b else '')!r}")
    return status, "; ".join(notes)


def _compare_html_strict(da, db, sa, sb, tally: Tally):
    """``--strict-order``: figure i of A against figure i of B, every list in
    order, and the page text line by line."""
    differing = Counter()
    first_bad = None
    n_diff = 0
    for x, y in zip(da, db):
        out = []
        compare_json_values(x, y, "", tally, out)
        if out:
            n_diff += 1
            parts = json.loads(_signature(x))
            other = json.loads(_signature(y))
            label = f"{parts[0]}: {parts[1]}"[:80]
            if parts[:2] != other[:2]:
                label += f" (B has {other[0]}: {str(other[1])[:40]} here)"
            differing[label] += 1
            if first_bad is None:
                order = " (same items in another order)" if same_items(x, y, Tally()) else ""
                first_bad = f"{label}: {out[0][:120]}{order}"
    notes = [f"{len(da)} figures"]
    status = "equal"
    if n_diff:
        status = "diff"
        notes.append(f"{n_diff} differ at their position (first {first_bad}); "
                     f"by title {dict(differing.most_common(15))}")
    ta, tb = _page_text(sa), _page_text(sb)
    if ta != tb:
        status = "diff"
        if sorted(ta) == sorted(tb):
            first = next(i for i, (x, y) in enumerate(zip(ta, tb)) if x != y)
            notes.append(f"page text: the same lines in another order, first at line {first}: {ta[first][:90]!r}")
        else:
            ca, cb = Counter(ta), Counter(tb)
            only_a = list((ca - cb).elements())
            only_b = list((cb - ca).elements())
            notes.append(f"page text: {len(only_a)} line(s) only in A, {len(only_b)} only in B, e.g. "
                         f"{(only_a[0][:90] if only_a else '')!r} vs {(only_b[0][:90] if only_b else '')!r}")
    return status, "; ".join(notes)


def compare_presence(pa, pb, rel, tally):
    return "present", ""


def comparer(rel: str):
    if rel.endswith(".log"):
        return compare_presence
    if rel.endswith(".tsv"):
        return compare_tsv
    if rel.endswith(".jsonl"):
        return compare_jsonl
    if rel.endswith(".json"):
        return compare_json
    if rel.endswith(".fif"):
        return compare_fif
    if rel.endswith(".html"):
        return compare_html
    return compare_text


# --------------------------------------------------------------------------- #
def tree(root: Path):
    """Every file below ``root`` by its name (:func:`norm_name`); a split
    report's folder as one file, under the name of the report's single file."""
    files = defaultdict(list)
    split: dict = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name == ".DS_Store":
            continue
        if p.parent not in split:
            split[p.parent] = is_split_folder(p.parent)
        if not split[p.parent]:
            files[norm_name(p.relative_to(root).as_posix())].append(p)
        elif p.name == _SPLIT_INDEX:
            files[norm_name(p.parent.relative_to(root).as_posix() + ".html")].append(p.parent)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--show", type=int, default=40, help="differences printed")
    ap.add_argument("--skip-html", action="store_true", help="report HTML by presence only")
    ap.add_argument("--strict-order", action="store_true",
                    help="order is content: no row alignment, figures by position, no jitter mask")
    ap.add_argument("--work", type=Path, action="append", default=[],
                    help="a golden run's work folder whose paths are masked (A's and B's are found)")
    ap.add_argument("--source", type=Path, action="append", default=[],
                    help="a source tree the runs imported MEEGqc from, whose path is masked")
    args = ap.parse_args(argv)
    global STRICT
    STRICT = args.strict_order
    found = [work_folder_of(Path(p).absolute()) for p in (args.a, args.b)]
    set_work_folders([f for f in found if f is not None] + list(args.work), args.source)

    ta, tb = tree(args.a), tree(args.b)
    only_a = sorted(set(ta) - set(tb))
    only_b = sorted(set(tb) - set(ta))
    results = []
    tally = Tally()
    for rel in sorted(set(ta) & set(tb)):
        pa_list, pb_list = ta[rel], tb[rel]
        if len(pa_list) != len(pb_list):
            results.append((rel, "diff", f"{len(pa_list)} vs {len(pb_list)} files with this name"))
            continue
        for pa, pb in zip(pa_list, pb_list):
            fn = compare_presence if (args.skip_html and rel.endswith(".html")) else comparer(rel)
            t = Tally()
            try:
                status, note = fn(pa, pb, rel, t)
            except Exception as exc:  # a file one side cannot read is a difference
                status, note = "diff", f"{type(exc).__name__}: {exc}"
            tally.add(t)
            if t.inexact:
                note = (note + "; " if note else "") + f"{t.inexact} of {t.values} numbers inexact (max rel {t.max_rel:.2e})"
            results.append((rel, status, note))

    counts = Counter(s for _, s, _ in results)
    print(f"A: {args.a}\nB: {args.b}" + ("\nmode: --strict-order" if STRICT else ""))
    print(f"files: A {sum(len(v) for v in ta.values())}, B {sum(len(v) for v in tb.values())}; "
          f"only in A {len(only_a)}, only in B {len(only_b)}")
    print("compared: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"numbers compared {tally.values}, not bit-identical but within RTOL={RTOL:g} "
          f"{tally.inexact} (max relative difference {tally.max_rel:.2e})")
    for rel in only_a[: args.show]:
        print(f"  only in A: {rel}")
    for rel in only_b[: args.show]:
        print(f"  only in B: {rel}")
    shown = 0
    for rel, status, note in results:
        if status in ("diff", "order-only", "equal-aligned") or "inexact" in note or "order differs" in note:
            if shown < args.show:
                print(f"  {status:13s} {rel}  {note}")
            shown += 1
    if args.json_out:
        args.json_out.write_text(json.dumps({
            "a": str(args.a), "b": str(args.b), "rtol": RTOL, "atol": ATOL,
            "strict_order": STRICT,
            "only_in_a": only_a, "only_in_b": only_b,
            "counts": counts, "numbers": tally.values, "inexact": tally.inexact,
            "max_rel": tally.max_rel,
            "files": [{"path": r, "status": s, "note": n} for r, s, n in results],
        }, indent=1))
    equal = not only_a and not only_b and not counts.get("diff")
    return 0 if equal else 1


if __name__ == "__main__":
    sys.exit(main())
