"""scripts/explain_outputs.py: every difference between two output trees said by kind (step T)."""

from __future__ import annotations

import importlib.util
import json
import random
import threading
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ex = _script("explain_outputs")
REC = "ds/derivatives/MEEGqc/calculation/sub-01/meg/sub-01_task-rest"
STDS = "Name\tType\tSTD all\tFlag\nMEG0111\tmag\t1.0\tFalse\nMEG0121\tmag\t2.0\tFalse\nMEG0131\tmag\t4.0\tok\n"


def _tree(base: Path, files: dict) -> Path:
    for rel, text in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return base


def _explain(tmp_path, a_files: dict, b_files: dict):
    a, b = _tree(tmp_path / "a", a_files), _tree(tmp_path / "b", b_files)
    code, result = ex.compare(a, b)
    return code, ex.explain(a, b, result)


def _kinds(items) -> list:
    return sorted((it["kind"], it["output"], it["what"]) for it in items)


def test_equal_trees_have_nothing_to_explain(tmp_path):
    files = {f"{REC}_desc-STDs_meg.tsv": STDS, "x.json": '{"a": 1}'}
    assert _explain(tmp_path, files, files) == (0, [])


def test_values_that_moved_say_how_much_and_where(tmp_path):
    moved = STDS.replace("\t2.0\t", "\t2.2\t").replace("\t4.0\t", "\t4.0000001\t")
    code, items = _explain(tmp_path, {f"{REC}_desc-STDs_meg.tsv": STDS}, {f"{REC}_desc-STDs_meg.tsv": moved})
    assert code == 1
    (one,) = items
    assert (one["kind"], one["output"], one["what"], one["count"], one["of"]) == (
        "values moved", "desc-STDs_meg.tsv", "STD all", 2, 2)
    assert one["max_rel"] == pytest.approx(0.2 / 2.2) and one["where"] == "MEG0121"
    assert one["median_rel"] == pytest.approx((0.2 / 2.2 + 1e-7 / 4.0000001) / 2)


def test_numbers_within_the_tolerance_are_not_differences(tmp_path):
    within = STDS.replace("\t2.0\t", "\t2.0000000000001\t")
    assert _explain(tmp_path, {"t_desc-STDs_meg.tsv": STDS}, {"t_desc-STDs_meg.tsv": within}) == (0, [])


def test_columns_rows_flags_and_text_are_said_apart(tmp_path):
    a = {f"{REC}_desc-STDs_meg.tsv": STDS, f"{REC}_desc-Drift_meg.tsv": "Name\tDrift\nA\t1\nB\t2\n"}
    b = {f"{REC}_desc-STDs_meg.tsv": STDS.replace("Flag", "Mark").replace("\tok\n", "\tbad\n"),
         f"{REC}_desc-Drift_meg.tsv": "Name\tDrift\nA\t1\nC\t2\nD\t3\n"}
    code, items = _explain(tmp_path, a, b)
    assert code == 1
    assert _kinds(items) == [("column added", "desc-STDs_meg.tsv", "Mark"),
                             ("column gone", "desc-STDs_meg.tsv", "Flag"),
                             ("rows changed", "desc-Drift_meg.tsv", "Name")]
    rows = next(it for it in items if it["kind"] == "rows changed")
    assert rows["example"] == "rows 2 -> 3; gone B; added C, D"
    b[f"{REC}_desc-STDs_meg.tsv"] = STDS.replace("\tFalse\nMEG0121", "\tTrue\nMEG0121").replace("\tok\n", "\tbad\n")
    code, items = _explain(tmp_path / "again", a, b)
    assert ("flags changed", "desc-STDs_meg.tsv", "Flag") in _kinds(items)
    text = next(it for it in items if it["kind"] == "text changed")
    assert (text["where"], text["example"]) == ("MEG0131", "'ok' -> 'bad'")


def test_json_keys_added_gone_and_moved_are_said_by_their_path(tmp_path):
    a = {"m_desc-SimpleMetrics_meg.json": json.dumps({"STD": {"mag": [1.0, 2.0], "old": 1}, "timestamp": "t1"})}
    b = {"m_desc-SimpleMetrics_meg.json": json.dumps({"STD": {"mag": [1.0, 3.0], "new": 1}, "timestamp": "t2"})}
    code, items = _explain(tmp_path, a, b)
    assert code == 1
    assert _kinds(items) == [("key added", "desc-SimpleMetrics_meg.json", "STD.new"),
                             ("key gone", "desc-SimpleMetrics_meg.json", "STD.old"),
                             ("values moved", "desc-SimpleMetrics_meg.json", "STD.mag[]")]
    assert next(it for it in items if it["kind"] == "values moved")["where"] == "STD.mag[1]"


def test_files_on_one_side_and_other_files_keep_compare_outputs_note(tmp_path):
    a = {"reports/sub-01_desc-subjectReport_meg.html": "<html><body><p>one</p></body></html>\n",
         "config/settings.ini": "[GENERAL]\nSTD = True\n", f"{REC}_desc-Old_meg.tsv": "Name\nA\n"}
    b = {"reports/sub-01_desc-subjectReport_meg.html": "<html><body><p>two</p></body></html>\n",
         "config/settings.ini": "[GENERAL]\nSTD = False\n", f"{REC}_desc-New_meg.tsv": "Name\nA\n"}
    code, items = _explain(tmp_path, a, b)
    assert code == 1
    assert sorted((it["kind"], it["output"]) for it in items) == [
        ("changed", "settings.ini"), ("file added", "desc-New_meg.tsv"), ("file gone", "desc-Old_meg.tsv"),
        ("report changed", "desc-subjectReport_meg.html")]
    notes = {it["kind"]: it["what"] for it in items}                           # compare_outputs' own notes
    assert "only in A ['STD = True'], only in B ['STD = False']" in notes["changed"]
    assert "one" in notes["report changed"] and "two" in notes["report changed"]


def test_groups_count_files_and_keep_the_largest_move(tmp_path):
    rec2 = REC.replace("sub-01", "sub-02")
    a = {f"{REC}_desc-STDs_meg.tsv": STDS, f"{rec2}_desc-STDs_meg.tsv": STDS}
    b = {f"{REC}_desc-STDs_meg.tsv": STDS.replace("\t2.0\t", "\t2.1\t"),
         f"{rec2}_desc-STDs_meg.tsv": STDS.replace("\t1.0\t", "\t3.0\t")}
    _, items = _explain(tmp_path, a, b)
    (group,) = ex.groups(items)
    assert (group["files"], group["count"]) == (2, 2)
    assert group["max_rel"] == pytest.approx(2 / 3) and group["where"].endswith("sub-02_task-rest_desc-STDs_meg.tsv "
                                                                                "(MEG0111)")
    lines = ex.report_lines([group])
    assert lines[0] == "values moved: 1 group(s), 2 item(s)"
    assert "largest relative difference 0.667 at" in lines[1]


def test_report_lines_show_a_few_of_each_kind_and_count_the_rest():
    found = [{"kind": "file added", "output": f"desc-X{i}_meg.tsv", "what": "", "files": 1, "count": 1,
              "max_rel": None, "where": f"f{i}", "example": ""} for i in range(5)]
    lines = ex.report_lines(found, per_kind=2)
    assert lines[0] == "file added: 5 group(s), 5 item(s)" and lines[-1] == "  ... and 3 more group(s)"
    assert len(lines) == 4


def test_epoch_columns_are_one_group():
    items = [ex.item("flags changed", "a_desc-NoisyEpochs_meg.tsv", str(epoch), count=1) for epoch in range(4)]
    (group,) = ex.groups(items)
    assert (group["what"], group["count"]) == ("#", 4)


def test_the_command_prints_the_groups_and_writes_every_item(tmp_path, capsys):
    a = _tree(tmp_path / "a", {"t_desc-STDs_meg.tsv": STDS})
    b = _tree(tmp_path / "b", {"t_desc-STDs_meg.tsv": STDS.replace("\t2.0\t", "\t5.0\t")})
    assert ex.main([str(a), str(b), "--json-out", str(tmp_path / "out.json")]) == 1
    out = capsys.readouterr().out
    assert "different: 1 difference(s) in 1 group(s)" in out and "values moved: desc-STDs_meg.tsv STD all" in out
    written = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert not written["equal"] and len(written["items"]) == 1


# ---- large tables (C3): every set built once, so a table of a million rows is explained in seconds --------------

def _within(seconds: float, call, *args):
    """``call(*args)``'s result, failing when it has not returned within ``seconds`` (it runs on a daemon thread,
    so a regression to a loop that never ends fails the test instead of holding the run)."""
    result = []
    worker = threading.Thread(target=lambda: result.append(call(*args)), daemon=True)
    worker.start()
    worker.join(seconds)
    assert result, f"{call.__name__} did not finish within {seconds} s"
    return result[0]


def _names_table(path: Path, n: int, left_out: int | None = None) -> Path:
    path.write_text("Name\tSTD all\n" + "".join(f"MEG{i:07d}\t{i * 0.5}\n" for i in range(n) if i != left_out),
                    encoding="utf-8")
    return path


def test_a_table_of_a_million_rows_that_loses_one_row_is_explained_in_seconds(tmp_path):
    a = _names_table(tmp_path / "a_desc-Muscle_meg.tsv", 1_000_000)
    b = _names_table(tmp_path / "b_desc-Muscle_meg.tsv", 1_000_000, left_out=500_000)
    (rows,) = _within(30, ex.table_changes, a, b, "a_desc-Muscle_meg.tsv")
    assert (rows["kind"], rows["what"], rows["count"]) == ("rows changed", "Name", 1)
    assert rows["example"] == "rows 1000000 -> 999999; gone MEG0500000"


def test_a_column_that_differs_in_a_million_cells_is_explained_in_seconds():
    n = 1_000_000
    va = ["True" if i % 2 else "a" for i in range(n)]
    vb = ["False" if i % 2 else "b" for i in range(n)]
    flags, text = _within(30, ex._text_items, "t.tsv", "Flag", list(range(n)), va, vb, [f"r{i}" for i in range(n)])
    assert (flags["kind"], flags["count"], flags["where"]) == ("flags changed", n // 2, "r1")
    assert (text["kind"], text["count"], text["where"], text["example"]) == ("text changed", n // 2, "r0",
                                                                             "'a' -> 'b'")


def test_a_table_of_twenty_thousand_columns_that_gains_one_is_explained_in_seconds(tmp_path):
    head = "\t".join(f"c{i}" for i in range(20_000))
    (tmp_path / "a.tsv").write_text(head + "\n" + "\t".join("1" * 20_000) + "\n", encoding="utf-8")
    (tmp_path / "b.tsv").write_text(head + "\textra\n" + "\t".join("1" * 20_001) + "\n", encoding="utf-8")
    assert _within(30, ex.table_changes, tmp_path / "a.tsv", tmp_path / "b.tsv", "a.tsv") == [
        ex.item("column added", "a.tsv", "extra", count=1)]


# The functions as they were before C3, each set built again for every row: what they said is what the
# functions say now, on tables small enough for them.
def _old_rows_changed(rel_path, a, b):
    label, la = ex._row_labels(a)
    _, lb = ex._row_labels(b)
    facts = {"count": abs(len(a) - len(b)), "example": f"rows {len(a)} -> {len(b)}"}
    if label is not None:
        gone, added = [str(x) for x in la if x not in set(lb)], [str(x) for x in lb if x not in set(la)]
        facts["example"] += "".join(f"; {what} {', '.join(names[:6])}{' ...' if len(names) > 6 else ''}"
                                    for what, names in (("gone", gone), ("added", added)) if names)
    return ex.item("rows changed", rel_path, label or "", **facts)


def _old_columns_on_one_side(rel_path, a, b):
    return [ex.item(kind, rel_path, ", ".join(cols[:8]), count=len(cols))
            for kind, cols in (("column gone", [c for c in a.columns if c not in set(b.columns)]),
                               ("column added", [c for c in b.columns if c not in set(a.columns)])) if cols]


def _old_text_items(rel_path, name, cells, va, vb, labels):
    out = []
    flags = [i for i in cells if va[i].lower() in ex._FLAGS and vb[i].lower() in ex._FLAGS]
    for kind, some in (("flags changed", flags), ("text changed", [i for i in cells if i not in set(flags)])):
        if some:
            first = some[0]
            out.append(ex.item(kind, rel_path, name, count=len(some), where=str(labels[first]),
                               example=f"{va[first][:60]!r} -> {vb[first][:60]!r}"))
    return out


@pytest.mark.parametrize("seed", range(12))
def test_the_explainers_say_what_they_said_before_on_small_tables(seed):
    rng = random.Random(seed)
    names = [f"MEG{rng.randrange(40):04d}" for _ in range(rng.randrange(0, 30))]
    first = "Name" if seed % 3 else ("" if seed % 2 else "Unnamed: 0")
    columns = [first] + rng.sample(["A", "B", "C", "D", "E"], rng.randrange(0, 5))
    other = [first] + rng.sample(["A", "B", "C", "D", "F"], rng.randrange(0, 5))
    a = pd.DataFrame({c: (names if c == first else [str(rng.random()) for _ in names]) for c in columns})
    names_b = [n for n in names if rng.random() < 0.7] + [f"MEG{rng.randrange(40):04d}" for _ in range(rng.randrange(4))]
    b = pd.DataFrame({c: (names_b if c == first else ["1"] * len(names_b)) for c in other})
    assert ex._rows_changed("t.tsv", a, b) == _old_rows_changed("t.tsv", a, b)
    assert ex._columns_on_one_side("t.tsv", a, b) == _old_columns_on_one_side("t.tsv", a, b)
    words = ["True", "false", "ok", "bad", "", "FALSE"]
    va, vb = [rng.choice(words) for _ in names], [rng.choice(words) for _ in names]
    cells = sorted(rng.sample(range(len(names)), rng.randrange(len(names) + 1)))
    assert ex._text_items("t.tsv", "Flag", cells, va, vb, names) == _old_text_items("t.tsv", "Flag", cells, va, vb,
                                                                                    names)
