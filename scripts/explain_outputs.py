#!/usr/bin/env python
"""Every difference between two MEEGqc output trees, explained by kind.

    python scripts/explain_outputs.py A B [--strict-order] [--source TREE ...] [--json-out FILE] [--show 8]

``scripts/compare_outputs.py`` decides whether two output trees are equal
(its rules: run stamps, durations, versions and the run's folders masked,
numbers within a relative 1e-9). This script runs that comparison and then
says what each difference IS, grouped so a reader sees the change rather
than a list of files:

* ``file added`` / ``file gone``: an output on one side only, grouped by its
  kind (``desc-STDs_meg.tsv``, ``dataset_description.json``, a report);
* ``column added`` / ``column gone``: a table's column on one side only;
  ``key added`` / ``key gone``: the same for a JSON file's keys;
* ``rows changed``: a table with another number of rows (the row names on
  one side only, where the table names its rows);
* ``values moved``: numbers beyond the tolerance, per table column or JSON
  key: how many, the largest relative difference and where it is (the file
  and the row, such as the channel), and the median of those that moved;
* ``text changed``: a cell, a value or a text file's words that differ;
* ``report changed``: an HTML report whose figures or text differ
  (compare_outputs' first differences quoted);
* anything else compare_outputs reports, with its note.

The groups are printed with their counts; ``--json-out`` writes every item.
Exit 0 when compare_outputs finds the trees equal, 1 otherwise.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import re
import sys
import tempfile
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _sibling(name: str):
    """A script of this folder, imported once by its path."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


co = _sibling("compare_outputs")

_DESC = re.compile(r"desc-([A-Za-z0-9]+)")
_FLAGS = {"true", "false"}
#: The kinds of difference, in the order they are reported.
KINDS = ("file gone", "file added", "column gone", "column added", "key gone", "key added", "rows changed",
         "values moved", "flags changed", "text changed", "report changed", "changed")
#: The kinds grouped by the column or key they are in (its numbers masked: epoch columns, times, indexes).
BY_COLUMN = {"values moved", "flags changed", "text changed", "column gone", "column added"}
_NUMBER_IN_NAME = re.compile(r"\d+(?:\.\d+)?")
_ENTITIES = re.compile(r"^(?:[a-z]+-[A-Za-z0-9]+_)+")


def output_kind(rel: str) -> str:
    """What a file is, without the recording it belongs to: ``desc-STDs_meg.tsv``,
    ``dataset_description.json``, ``<run>_timings.tsv``."""
    name = co.norm_name(Path(rel).name)
    if (m := _DESC.search(name)) is not None:
        return name[m.start():]
    return _ENTITIES.sub("", name)


def item(kind: str, rel: str, what: str = "", **facts) -> dict:
    return {"kind": kind, "file": rel, "output": output_kind(rel), "what": what, **facts}


# ---- numbers ---------------------------------------------------------------------------------

def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b| / max(|a|, |b|), 0 where both are equal (NaN with NaN), inf where one is 0."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.maximum(np.abs(a), np.abs(b))
        rel = np.abs(a - b) / scale
    rel = np.where(np.isnan(rel), np.inf, rel)
    return np.where(same, 0.0, rel)


def moved(rel: np.ndarray, labels: list) -> dict | None:
    """How much numbers moved: None when every one is within compare_outputs' tolerance."""
    beyond = rel > co.RTOL
    if not beyond.any():
        return None
    worst = int(np.argmax(np.where(beyond, rel, -1.0)))
    return {"count": int(beyond.sum()), "of": int(rel.size), "max_rel": float(rel[worst]),
            "median_rel": float(np.median(rel[beyond])), "where": str(labels[worst]) if labels else ""}


# ---- tables ----------------------------------------------------------------------------------

def _row_labels(df) -> tuple[str | None, list]:
    """The column naming a table's rows (``Name``, or an unnamed first column of labels) and its values."""
    cols = list(df.columns)
    if "Name" in cols:
        return "Name", df["Name"].tolist()
    if cols and (cols[0] == "" or cols[0].startswith("Unnamed")):
        return cols[0], df[cols[0]].tolist()
    return None, [f"row {i}" for i in range(len(df))]


def _numbers(values) -> np.ndarray:
    out = np.full(len(values), np.nan)
    for i, v in enumerate(values):
        try:
            out[i] = float(v)
        except (TypeError, ValueError):
            pass
    return out


def _differing(va: list, vb: list) -> tuple[list, list, list]:
    """The cells that differ under compare_outputs' rules: (indexes, A's texts, B's texts), masked."""
    va = [co.norm_text(str(v)) for v in va]
    vb = [co.norm_text(str(v)) for v in vb]
    differ = [i for i, (x, y) in enumerate(zip(va, vb)) if x != y and not co.cells_equal(x, y, co.Tally())]
    return differ, va, vb


def _text_items(rel_path: str, name: str, cells: list, va: list, vb: list, labels: list) -> list[dict]:
    """Cells that differ as text: True/False flags apart from the rest."""
    out = []
    flags = [i for i in cells if va[i].lower() in _FLAGS and vb[i].lower() in _FLAGS]
    flagged = set(flags)                                    # built once: a column can differ in a million cells
    for kind, some in (("flags changed", flags), ("text changed", [i for i in cells if i not in flagged])):
        if some:
            first = some[0]
            out.append(item(kind, rel_path, name, count=len(some), where=str(labels[first]),
                            example=f"{va[first][:60]!r} -> {vb[first][:60]!r}"))
    return out


def column_changes(rel_path: str, name: str, va: list, vb: list, labels: list) -> list[dict]:
    """A common column's cells (or a JSON key's values): the numbers that moved, the text that changed."""
    differ, va, vb = _differing(va, vb)
    if not differ:
        return []
    fa, fb = _numbers([va[i] for i in differ]), _numbers([vb[i] for i in differ])
    numeric = ~np.isnan(fa) & ~np.isnan(fb)
    found = moved(relative(fa[numeric], fb[numeric]), [labels[i] for i, n in zip(differ, numeric) if n]) \
        if numeric.any() else None
    out = [item("values moved", rel_path, name, **found)] if found else []
    return out + _text_items(rel_path, name, [i for i, n in zip(differ, numeric) if not n], va, vb, labels)


def _rows_changed(rel_path: str, a, b) -> dict:
    label, la = _row_labels(a)
    _, lb = _row_labels(b)
    facts = {"count": abs(len(a) - len(b)), "example": f"rows {len(a)} -> {len(b)}"}
    if label is not None:
        in_a, in_b = set(la), set(lb)                       # built once: a table can hold a million rows
        gone, added = [str(x) for x in la if x not in in_b], [str(x) for x in lb if x not in in_a]
        facts["example"] += "".join(f"; {what} {', '.join(names[:6])}{' ...' if len(names) > 6 else ''}"
                                    for what, names in (("gone", gone), ("added", added)) if names)
    return item("rows changed", rel_path, label or "", **facts)


def _columns_on_one_side(rel_path: str, a, b) -> list[dict]:
    in_a, in_b = set(a.columns), set(b.columns)
    return [item(kind, rel_path, ", ".join(cols[:8]), count=len(cols))
            for kind, cols in (("column gone", [c for c in a.columns if c not in in_b]),
                               ("column added", [c for c in b.columns if c not in in_a])) if cols]


def table_changes(pa: Path, pb: Path, rel_path: str) -> list[dict]:
    """A table's columns on one side only, its rows, and every common column's changes (rows
    aligned as compare_outputs aligns them)."""
    a, b = co.read_tsv(pa), co.read_tsv(pb)
    out = _columns_on_one_side(rel_path, a, b)
    if len(a) != len(b):
        return out + [_rows_changed(rel_path, a, b)]
    in_b = set(b.columns)
    common = [c for c in a.columns if c in in_b]
    a2, _ = co._align(a[common], rel_path)
    b2, _ = co._align(b[common], rel_path)
    _, labels = _row_labels(a2)
    for name in common:
        out += column_changes(rel_path, name, a2[name].tolist(), b2[name].tolist(), labels)
    return out


# ---- JSON ------------------------------------------------------------------------------------

def leaves(obj, path: str = "") -> dict:
    """``{path: value}`` of every value that is no dict or list; the keys that hold a time or a version left out."""
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            if key in co.IGNORED_KEYS or (key == "Version" and "GeneratedBy" in path):
                continue
            out.update(leaves(value, f"{path}.{key}" if path else str(key)))
        return out
    if isinstance(obj, list):
        out = {}
        for i, value in enumerate(obj):
            out.update(leaves(value, f"{path}[{i}]"))
        return out
    return {path: obj}


_INDEX = re.compile(r"\[\d+\]")


def json_changes(pa: Path, pb: Path, rel_path: str) -> list[dict]:
    la, lb = leaves(co._load_json(pa)), leaves(co._load_json(pb))
    out = [item(kind, rel_path, ", ".join(keys[:6]), count=len(keys))
           for kind, keys in (("key gone", [k for k in la if k not in lb]), ("key added", [k for k in lb if k not in la]))
           if keys]
    by_key = defaultdict(lambda: ([], [], []))   # a key with its list indexes masked: values A, values B, paths
    for key in la.keys() & lb.keys():
        if co.norm_text(str(la[key])) != co.norm_text(str(lb[key])):
            group = by_key[_INDEX.sub("[]", key)]
            group[0].append(la[key])
            group[1].append(lb[key])
            group[2].append(key)
    for key, (va, vb, paths) in sorted(by_key.items()):
        out += column_changes(rel_path, key, va, vb, paths)
    return out


# ---- every file ------------------------------------------------------------------------------

def _read_again(pa: Path | None, pb: Path | None, rel_path: str) -> list[dict]:
    """A table's or a JSON file's changes; none for another kind of file (or one side missing)."""
    if pa is None or pb is None:
        return []
    if rel_path.endswith(".tsv") and not rel_path.endswith(co.TIMINGS_FILES):
        return table_changes(pa, pb, rel_path)
    if rel_path.endswith(".json"):
        return json_changes(pa, pb, rel_path)
    return []


def file_changes(ta: dict, tb: dict, entry: dict) -> list[dict]:
    """The items of one file compare_outputs found different (``ta``, ``tb``: the two trees as
    compare_outputs reads them); compare_outputs' own note where the file is not read again."""
    rel_path, note = entry["path"], entry.get("note", "")
    try:
        found = _read_again(_only(ta, rel_path), _only(tb, rel_path), rel_path)
    except Exception as exc:  # a file that cannot be read again is reported with compare_outputs' note
        found = [item("changed", rel_path, f"could not be explained ({type(exc).__name__}: {exc}); {note[:200]}")]
    return found or [item("report changed" if rel_path.endswith(".html") else "changed", rel_path, note[:300])]


def _only(files: dict, rel_path: str) -> Path | None:
    """The one file compare_outputs listed under ``rel_path`` (names masked), else None."""
    hits = files.get(rel_path, [])
    return hits[0] if len(hits) == 1 else None


def explain(a: Path, b: Path, cmp: dict) -> list[dict]:
    """Every difference of compare_outputs' result ``cmp`` (its ``--json-out``) as items."""
    items = [item("file gone", rel) for rel in cmp["only_in_a"]]
    items += [item("file added", rel) for rel in cmp["only_in_b"]]
    differ = [entry for entry in cmp["files"] if entry["status"] == "diff"]
    if differ:
        ta, tb = co.tree(a), co.tree(b)
        for entry in differ:
            items += file_changes(ta, tb, entry)
    return items


# ---- the summary -----------------------------------------------------------------------------

def _group_key(it: dict) -> tuple:
    what = _NUMBER_IN_NAME.sub("#", it["what"]) if it["kind"] in BY_COLUMN else ""
    return it["kind"], it["output"], what


def _where(it: dict) -> str:
    return it["file"] + (f" ({it['where']})" if it.get("where") else "")


def _add(g: dict, it: dict) -> None:
    """One item into its group: counted; its place kept when it moved most, or when it is the first."""
    g["files"] += 1
    g["count"] += it.get("count", 1)
    larger = it.get("max_rel") is not None and (g["max_rel"] is None or it["max_rel"] > g["max_rel"])
    if larger:
        g["max_rel"], g["where"] = it["max_rel"], _where(it)
    if not g["where"]:
        g["where"] = _where(it)
        g["example"] = g["example"] or it.get("example", "") or it.get("what", "")


def _order(g: dict) -> tuple:
    return KINDS.index(g["kind"]) if g["kind"] in KINDS else len(KINDS), g["output"], g["what"]


def groups(items: list[dict]) -> list[dict]:
    """Items grouped by (kind, output, column or key): files, how many, how much and where at most."""
    out: dict[tuple, dict] = {}
    for it in items:
        key = _group_key(it)
        g = out.setdefault(key, {"kind": key[0], "output": key[1], "what": key[2], "files": 0, "count": 0,
                                 "max_rel": None, "where": "", "example": it.get("example", "")})
        _add(g, it)
    return sorted(out.values(), key=_order)


def _of_kind(found: list[dict], kind: str) -> list[dict]:
    """The groups of one kind (``other``: of no kind of KINDS), the largest moves first."""
    some = [g for g in found if g["kind"] == kind or (kind == "other" and g["kind"] not in KINDS)]
    return sorted(some, key=lambda g: -g["max_rel"]) if kind == "values moved" else some


def report_lines(found: list[dict], per_kind: int = 8) -> list[str]:
    """The groups in words, kind by kind: at most ``per_kind`` of each (the largest moves first), and
    how many more."""
    lines = []
    for kind in KINDS + ("other",):
        some = _of_kind(found, kind)
        if some:
            lines.append(f"{kind}: {len(some)} group(s), {sum(g['count'] for g in some)} item(s)")
            lines += ["  " + sentence(g) for g in some[:per_kind]]
            lines += [f"  ... and {len(some) - per_kind} more group(s)"] if len(some) > per_kind else []
    return lines


def sentence(g: dict) -> str:
    """One group in words."""
    what = f" {g['what']}" if g["what"] else ""
    files = f"{g['files']} file{'s' if g['files'] != 1 else ''}"
    if g["kind"] == "values moved":
        return (f"values moved: {g['output']}{what}: {g['count']} value(s) in {files}, largest relative "
                f"difference {g['max_rel']:.3g} at {g['where']}")
    if g["kind"] in ("file added", "file gone"):
        return f"{g['kind']}: {g['output']} ({files}, e.g. {g['where']})"
    tail = f"; {g['example']}" if g.get("example") else ""
    return f"{g['kind']}: {g['output']}{what} ({g['count']} in {files}, e.g. {g['where']}){tail}"


def compare(a: Path, b: Path, strict: bool = False, log: Path | None = None, sources=()) -> tuple[int, dict]:
    """compare_outputs on A and B (``sources``: the source trees whose paths it masks): (its exit
    code, its JSON result); its printout into ``log``."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "cmp.json"
        args = [str(a), str(b), "--json-out", str(target), "--show", "200"] + (["--strict-order"] if strict else [])
        args += [f"--source={tree}" for tree in sources]
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = co.main(args)
        result = json.loads(target.read_text(encoding="utf-8"))
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(buffer.getvalue(), encoding="utf-8")
    return code, result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--strict-order", action="store_true", help="compare_outputs' strict mode")
    ap.add_argument("--source", type=Path, action="append", default=[],
                    help="a source tree the runs imported MEEGqc from (its path is masked)")
    ap.add_argument("--json-out", type=Path, help="every item, and the groups, as JSON")
    ap.add_argument("--show", type=int, default=8, help="groups printed of each kind of difference")
    args = ap.parse_args(argv)
    code, result = compare(args.a, args.b, args.strict_order, sources=args.source)
    items = explain(args.a, args.b, result)
    found = groups(items)
    print(f"A: {args.a}\nB: {args.b}\n{'equal' if code == 0 else 'different'}: {len(items)} difference(s) "
          f"in {len(found)} group(s)")
    for line in report_lines(found, args.show):
        print("  " + line)
    if args.json_out:
        args.json_out.write_text(json.dumps({"equal": code == 0, "groups": found, "items": items}, indent=1),
                                 encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
