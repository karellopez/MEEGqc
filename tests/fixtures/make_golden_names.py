"""Write ``golden_output_names.tsv``: the name of every file of the golden
reference outputs, so the layout tests run without the outputs themselves.

    python tests/fixtures/make_golden_names.py <reference outputs folder>

The folder holds ``G1`` to ``G5`` as ``scripts/golden_runs.py`` writes them
(``MEEGQC_GOLDEN``). One row per file: the golden variant, where its analysis
folder sits (``in-dataset``, ``external``, ``literal``), the profile id (empty
in non-profile mode), the analysis folder relative to the variant folder, and
the file relative to the analysis folder (POSIX; ``../..`` for the
descriptions of the MEEGqc folder above a profile and of an external output
folder). Names only: no content, no absolute path.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PLACEMENT = {"G1": "in-dataset", "G2": "external", "G3": "literal", "G4": "in-dataset",
             "G5": "in-dataset"}
#: Written by the runner, not by MEEGqc.
NOT_OUTPUTS = {"inside_dataset.json", ".DS_Store"}

OUT = Path(__file__).with_name("golden_output_names.tsv")


def analysis_folders(variant: Path):
    """Each analysis folder of a golden variant: a MEEGqc folder, or each of
    its profiles."""
    found = []
    for meegqc in sorted(variant.rglob("MEEGqc")):
        profiles = meegqc / "profiles"
        if profiles.is_dir():
            found += sorted(p for p in profiles.iterdir() if p.is_dir())
        else:
            found.append(meegqc)
    return found


def owner(path: Path, roots):
    """The analysis folder ``path`` belongs to: the one it is in, else the one
    below the folder it is in (a holder's or an external root's description)."""
    for root in roots:
        if root in path.parents:
            return root
    for root in roots:
        if path.parent in root.parents:
            return root
    raise SystemExit(f"no analysis folder for {path}")


def rows(reference: Path):
    for name in ("G1", "G2", "G3", "G4", "G5"):
        variant = reference / name
        roots = analysis_folders(variant)
        for path in sorted(p for p in variant.rglob("*") if p.is_file()):
            if path.name in NOT_OUTPUTS:
                continue
            root = owner(path, roots)
            profile = root.name if root.parent.name == "profiles" else ""
            yield name, PLACEMENT[name], profile, root.relative_to(variant).as_posix(), _relative(path, root)


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        up = 0
        base = root
        while base not in path.parents:
            base = base.parent
            up += 1
        return "/".join([".."] * up + [path.relative_to(base).as_posix()])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reference", type=Path, help="the reference outputs (G1 to G5)")
    args = ap.parse_args(argv)
    lines = ["# The files of the golden reference outputs (M2.2), by name only.",
             "# Made by tests/fixtures/make_golden_names.py; read by tests/test_outputs_layouts.py.",
             "golden\tplacement\tprofile\tanalysis\tpath"]
    lines += ["\t".join(row) for row in rows(args.reference)]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(lines) - 3} files written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
