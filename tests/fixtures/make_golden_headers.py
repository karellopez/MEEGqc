"""Write ``golden_table_headers.tsv``: every column name of every table of
the golden reference outputs, by kind, so the test that no column is left
undescribed (tests/test_bids_layout.py) reads the tables' real headers
without the outputs themselves.

    python tests/fixtures/make_golden_headers.py <reference outputs folder>

The folder holds ``G1`` to ``G5`` as ``scripts/golden_runs.py`` writes them.
One row per kind of table and column name, in the order the columns first
appear (variants, then files, in sorted order); a column's name exactly as
the file's first line spells it (the unnamed index column as an empty name).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

OUT = Path(__file__).with_name("golden_table_headers.tsv")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    args = parser.parse_args(argv)
    from meg_qc.outputs import layout_meegqc
    from meg_qc.outputs import kinds as K

    seen = {}
    for variant in ("G1", "G2", "G3", "G4", "G5"):
        for path in sorted((args.reference / variant).rglob("*.tsv")):
            parts = path.relative_to(args.reference / variant).parts
            if "MEEGqc" not in parts:
                continue
            rel = parts[len(parts) - 1 - parts[::-1].index("MEEGqc") + 1:]
            if rel and rel[0] == "profiles":
                rel = rel[2:]
            found = layout_meegqc.match("/".join(rel))
            if found is None or K.kind(found.kind).form != "table":
                raise SystemExit(f"not a table of any kind: {path}")
            with open(path, encoding="utf-8", newline="") as fh:
                header = next(csv.reader(fh, delimiter="\t"), [])
            names = seen.setdefault(found.kind, [])
            names += [c for c in header if c not in names]
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        fh.write("# Every column of every table of the golden reference outputs, by kind (M2.4a).\n")
        fh.write("# Made by tests/fixtures/make_golden_headers.py; read by tests/test_bids_layout.py.\n")
        fh.write("kind\tcolumn\n")
        for kind, names in sorted(seen.items()):
            for name in names:
                fh.write(f"{kind}\t{name}\n")
    print(f"{OUT}: {sum(len(v) for v in seen.values())} columns of {len(seen)} kinds of table")
    return 0


if __name__ == "__main__":
    sys.exit(main())
