#!/usr/bin/env python
"""MEEGqc's code-quality metrics, and the ratchet that holds them.

    python scripts/quality_metrics.py [--coverage coverage.json] [--junit FILE ...] [--base REF]
        [--check | --update-baseline] [--out quality] [--baseline quality/baseline.json]

Reads the SOURCE of ``meg_qc/`` (it never imports MEEGqc) and writes
``quality/metrics.json`` (every number) and ``quality/REPORT.md`` (a summary,
the top lists, the changed code, the exclusions and the release targets). The
same tree with the same inputs gives the same files: nothing in them is a
clock. CONTRIBUTING.md ("Code-quality metrics") says what each metric means,
the standard new code meets and when to update the baseline.

What is measured, over every module of ``meg_qc/`` except EXCLUDED:

* Cyclomatic complexity (radon): per function and method, nested functions
  and the methods of nested classes included, each with radon's grade (A 1-5,
  B 6-10, C 11-20, D 21-30, E 31-40, F 41 and more) and its owner (OWNERS);
  per module the worst and the mean.
* Maintainability index (radon, multi-line strings counted as comments, as
  radon's command line does): 0 to 100 per module, grade A above 19, B 10-19,
  C 9 and below.
* Duplication: the share of code lines that are part of a block of at least
  DUPLICATE_MIN_LINES consecutive code lines found twice or more, in the same
  file or in two files. A code line is a line with at least one word
  character once comments, docstrings, import statements and function
  signatures are removed (the lines pylint's similarity checker also ignores),
  every run of whitespace read as one space. Exact copies only (no renamed
  variables). pylint's checker is not used: it compares files pairwise, so it
  never finds a block repeated inside one file (where most copies of a large
  module are), and it cuts a line at a ``#`` even inside a string.
* Coupling, from an import graph built by reading every ``import`` and
  ``from ... import`` statement (module level, inside functions, relative
  ones resolved against the module's package): per module the fan-in (how
  many modules of meg_qc import it), fan-out (how many it imports),
  instability = fan-out / (fan-in + fan-out), and its blast radius: every
  module that depends on it directly or through others, the modules a change
  to it can break. ``import a.b.c`` is an edge to ``a.b.c`` only, as in grimp
  and import-linter. Modules started by name (``python -m``, plugin entry
  points, ``importlib.import_module(variable)``) are not edges. The graph
  holds every module, EXCLUDED ones too: a dependency is one whoever wrote it.
  Import cycles: groups of modules that import each other around a loop.
* Class coupling (CBO, coupling between objects): per class, the number of
  distinct other classes and modules its code names (bases, decorators,
  annotations, method bodies), resolved statically through its module's
  imports. A class of meg_qc counts as itself; a function or constant of a
  meg_qc module as that module; a name imported from another package counts
  on its own when written in CapWords (a class by Python's naming
  convention), else as its module. Builtins and the class's own module do not
  count; attributes reached through ``self`` or a parameter are not followed.
* Coverage, when ``--coverage`` names a coverage.py JSON report: line and
  branch coverage per module, per package and in total.
* Changed code, when ``--base`` names a git reference: the lines of the
  working tree that differ from it (``git diff -U0 REF``) and every line of a
  file of the package git does not track. A function or class is changed when
  a changed line falls between its first and its last line. A line of a hunk
  that changed only comments (each line's indentation and tokens, comments
  left out, as the line it replaced) is no changed code: it is counted apart. With
  ``--coverage`` too: the coverage of the changed lines (the report must be
  measured on this tree).
* Exclusions: everything that leaves code out of a measurement, each with its
  stated reason: a ``# pragma: no cover``, ``no branch`` or ``no mutate``
  comment in the package (the reason follows it: ``# pragma: no cover -
  <reason>``), a ``# noqa`` comment (code left out of the lint: it names its
  rules and gives its reason the same way, ``# noqa: F401 - <reason>``), an
  entry of pyproject.toml's coverage omit and exclude lists or of mutmut's
  do_not_mutate lists (the reason is a comment on the entry's line), and the
  modules EXCLUDED here.
* The release targets of decision 19 (MEEGQC_NEXT_ROUND_PLAN M6), measured
  over the package but the desktop GUI, with the distance to each and, per
  owner, the functions, modules, classes and coverage still short of them.
  A report section, never a regression.
* Tests: test functions in ``tests/`` per tier (unit, gui, realdata), the
  test cases run when ``--junit`` names pytest JUnit files, and the
  test-to-code ratio (source lines of ``tests/`` over those of ``meg_qc/``).

``--check`` compares with ``quality/baseline.json`` and exits 1 with a
sentence per regression: the ratchet (RULES below). ``--update-baseline``
writes the baseline from this measurement.
"""

import argparse
import ast
import codecs
import fnmatch
import io
import json
import re
import subprocess
import sys
import tokenize
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import radon
from radon.complexity import cc_rank, cc_visit, cc_visit_ast
from radon.metrics import mi_rank, mi_visit
from radon.raw import analyze
from radon.visitors import Class, Function

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "meg_qc"

# Left out of complexity, maintainability and duplication (still nodes of the
# import graph). Not measured at all: tests/ (measured as tests), scripts/
# (developer tools), plugins/template/ (the skeleton plugin authors copy, not
# part of MEEGqc).
EXCLUDED = {
    "meg_qc/miscellaneous/optimizations/artifact_detection_ancp.py":
        "adapted from MNE-Python (BSD-3-Clause, MNE's copyright header), kept close to its source",
}


# ---- Owners ---------------------------------------------------------------------------------
# Who brings each part of the package to the release targets (decision 19, MEEGQC_NEXT_ROUND_PLAN
# M6). Every module has exactly one owner: the first whose folders hold it.

@dataclass(frozen=True)
class Owner:
    name: str
    part: str                   # in words
    folders: tuple[str, ...]    # inside the package; () holds every module the owners before it leave
    release: bool               # held to the release targets (M5 deletes its code instead)
    # Its targets met: from then on every function it owns may have at most CC_THRESHOLD, whatever
    # the baseline says, and --update-baseline records no function of it above CC_THRESHOLD. A rule,
    # so it sits here beside the thresholds, not in the baseline (which --update-baseline rewrites)
    # nor in a switch (a verdict must not depend on how the script was started).
    done: bool = False


OWNERS = (
    Owner("M5", "the desktop GUI (miscellaneous/GUI/), deleted when M5's new GUI replaces it",
          ("miscellaneous/GUI/",), release=False),
    Owner("Q1", "the calculation and its metrics (calculation/)", ("calculation/",), release=True, done=True),
    Owner("Q2", "everything else: the plots, the summaries, the reports, the outputs and the rest",
          (), release=True),
)


def owner_of(path: str, package: str = PACKAGE) -> Owner:
    """The owner of a module path (POSIX, relative to the root: meg_qc/calculation/x.py)."""
    inner = path[len(package) + 1:] if path.startswith(package + "/") else path
    for owner in OWNERS:
        if not owner.folders or inner.startswith(owner.folders):
            return owner
    raise ValueError(f"no owner for {path}: the last of OWNERS must hold every module")


# ---- The standard and the ratchet -----------------------------------------------------------
# Cyclomatic complexity: the top of radon's grade B, McCabe's own limit of 10 (NIST SP 500-235).
CC_THRESHOLD = 10
# Maintainability index: a module may lose at most this much against the baseline.
# Python 3.12 to 3.14 give the same values; 3.11 (another tokenizer) at most 0.4 apart.
MI_TOLERANCE = 1.0
# A module not in the baseline: at least 20 (radon grades above 19 as A).
MI_NEW_MODULE_MIN = 20.0
# The index mostly measures a module's size (its parts are held on their own: complexity, module length,
# duplication). True: the two rules above are regressions; False: the check reports them as information
# only, never a failure (the user's decision, 2026-12-10).
MAINTAINABILITY_ENFORCED = False
# Module length, in source lines (radon's SLOC: comments and blank lines do not count): a module not
# above it in the baseline may have at most this many, one above it in the baseline may not grow.
# 1,000 is pylint's default max-module-lines (which counts every line). False: information only.
MODULE_LINES_MAX = 1000
MODULE_LENGTH_ENFORCED = True
# Coupling between objects: the most a class not in the baseline may use (a class above it in the
# baseline may not rise; the median class uses 4).
CBO_THRESHOLD = 15
# Total coverage, in percentage points (two runs of the same tree differed by 0.04 point of branch
# coverage).
COVERAGE_TOLERANCE = 0.1
# A module's coverage, in statements and branches (not points: a point is a fraction of one
# statement in a large module and many in a small one). The most covered statements (branches) a
# module may fall short of its floor's share: the largest difference of one module between runs of
# the same tree (Q0, 2026-12-10, macOS: three runs with MEGnet installed, two without as in CI). No
# statement ever differed; three branches of meg_qc/calculation/meg_qc_pipeline.py did, which walks a
# set of file extensions in the order of the process's hash seed.
MODULE_COVERAGE_TOLERANCE = {"line": 0, "branch": 3}
# Coverage of the changed lines (with --base and --coverage), in percent.
CHANGED_LINES_MIN = 95.0
CHANGED_BRANCHES_MIN = 90.0
# The smallest duplicated block: at 4 and 6 lines, the smallest blocks found in meg_qc
# are coincidences (one template line repeated, the keyword arguments plotly calls share).
DUPLICATE_MIN_LINES = 8

# ---- The release targets (decision 19): a report section, not the ratchet --------------------
RELEASE_LINE_COVERAGE = 95.0
RELEASE_BRANCH_COVERAGE = 90.0
RELEASE_COMPLEXITY_STEP = 15    # the step between: no function above 15 first, then none above 10
RELEASE_CBO_MAX = 20
RELEASE_MAINTAINABILITY_MIN = 20.0
# "target": no module below RELEASE_MAINTAINABILITY_MIN, counted like the other targets.
# "warning": each module below it listed with its owner, and it needs a stated reason in
# MAINTAINABILITY_REASONS. The user decides (decision 19); until then, a warning.
MAINTAINABILITY_AT_RELEASE = "warning"
MAINTAINABILITY_REASONS: dict[str, str] = {}
RELEASE_MUTATION = "85 to 90 % of the mutants caught in the calculation modules"

_SWITCH = {True: "enforced", False: "reported as information only"}
RULES = f"""\
* Complexity: a new or changed function may have a cyclomatic complexity of at most {CC_THRESHOLD}
  (grade B). A function above {CC_THRESHOLD} in the baseline is owned by Q1 (the calculation), Q2 (the
  rest outside the desktop GUI) or M5 (the desktop GUI) and may not rise; once its owner is marked
  done in OWNERS, every function of that owner may have at most {CC_THRESHOLD}.
* Module length ({_SWITCH[MODULE_LENGTH_ENFORCED]}): a module not above {MODULE_LINES_MAX:,} source lines in
  the baseline (a new one too) may have at most {MODULE_LINES_MAX:,}; a module above it may not grow.
* Maintainability ({_SWITCH[MAINTAINABILITY_ENFORCED]}): a new module needs an index of at least
  {MI_NEW_MODULE_MIN:g}; a module may not fall more than {MI_TOLERANCE} below its baseline.
* Coupling: a new class may use at most {CBO_THRESHOLD} other classes and modules; a class above
  {CBO_THRESHOLD} in the baseline may not rise. A module's fan-out (the modules of {PACKAGE} it imports)
  and its blast radius may not grow.
* Duplication: the number of duplicated code lines (blocks of {DUPLICATE_MIN_LINES} or more lines found
  twice or more) may not rise; a block that only moved adds none.
* Import cycles: no new cycle, and no cycle gains a module.
* Coverage: total line and branch coverage may not fall more than {COVERAGE_TOLERANCE} percentage point
  below the baseline. A module may cover no fewer statements and branches than its floor's share of
  them, less its run-to-run noise ({MODULE_COVERAGE_TOLERANCE['line']} statements, {MODULE_COVERAGE_TOLERANCE['branch']} branches); a module
  with code must be in the coverage data.
* Changed lines (with --base and --coverage): at least {CHANGED_LINES_MIN:g} % of the changed executable
  lines and {CHANGED_BRANCHES_MIN:g} % of the branches that start on a changed line were run by the tests
  (a line whose comment alone changed is no changed code).
* Exclusions: every `# pragma: no cover`, `no branch` or `no mutate`, every `# noqa` (which also names
  its rules), every coverage omit or exclude entry and mutmut do_not_mutate entry, and every module
  this script leaves out states its reason; their number may not grow beyond the baseline's."""


# ---- Reading the source -------------------------------------------------------------------

@dataclass
class Module:
    path: str            # POSIX, relative to the root: meg_qc/timing.py
    name: str            # dotted: meg_qc.timing
    source: str
    tree: ast.Module
    excluded: str | None = None
    lines: int = 0       # source lines (radon's SLOC)

    @property
    def is_package(self) -> bool:
        return self.path.endswith("/__init__.py")

    @property
    def has_code(self) -> bool:
        """A statement other than a docstring (an empty ``__init__.py`` has none)."""
        body = self.tree.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]
        return bool(body)


def discover(root: Path, package: str, excluded: dict[str, str]) -> list[Module]:
    """Every ``*.py`` of the package, sorted by path."""
    modules = []
    for file in sorted((root / package).rglob("*.py")):
        rel = file.relative_to(root)
        if any(part == "__pycache__" or part.startswith(".") for part in rel.parts):
            continue
        path = rel.as_posix()
        source = file.read_text(encoding="utf-8")
        parts = list(rel.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        tree = ast.parse(source, filename=path)
        modules.append(Module(path, ".".join(parts), source, tree, excluded.get(path),
                              analyze(source).sloc))
    return modules


def _unique(items: list[tuple]) -> list[tuple]:
    """(name, line, ...) items; a name repeated in a module (a property's setter, a
    redefinition) becomes #2, #3 by line."""
    seen: dict[str, int] = defaultdict(int)
    out = []
    for item in sorted(items, key=lambda i: (i[1], i[0])):
        name = item[0]
        seen[name] += 1
        out.append((name if seen[name] == 1 else f"{name}#{seen[name]}", *item[1:]))
    return out


# ---- Cyclomatic complexity and maintainability --------------------------------------------

def _span(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> tuple[int, int]:
    """The first line (its first decorator's, if any) and the last line of a definition."""
    return min([node.lineno] + [d.lineno for d in node.decorator_list]), node.end_lineno


def function_complexities(source: str, tree: ast.Module | None = None) -> list[tuple[str, int, int, int, int]]:
    """(qualified name, line of its def, first line, last line, complexity) of
    every function and method.

    radon reports a nested function only inside its parent and a class
    defined inside a function not at all: both are walked here."""
    found: list[tuple[str, int, int, int, int]] = []
    tree = tree or ast.parse(source)
    spans = {(n.lineno, n.name): _span(n) for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    def add_function(fn: Function, prefix: str) -> None:
        name = prefix + fn.name
        found.append((name, fn.lineno, *spans.get((fn.lineno, fn.name), (fn.lineno, fn.endline)), fn.complexity))
        for closure in fn.closures:
            add_function(closure, name + ".")

    def add_class(cls: Class, prefix: str) -> None:
        for method in cls.methods:
            add_function(method, f"{prefix}{cls.name}.")
        for inner in cls.inner_classes:
            add_class(inner, f"{prefix}{cls.name}.")

    def add_blocks(blocks: list, prefix: str) -> None:
        for block in blocks:
            if isinstance(block, Class):
                add_class(block, prefix)
            elif isinstance(block, Function) and not block.is_method:
                add_function(block, prefix)

    add_blocks(cc_visit(source), "")
    for owner, cls in _classes_in_functions(tree):
        add_blocks([b for b in cc_visit_ast(ast.Module(body=[cls], type_ignores=[]))
                    if isinstance(b, Class)], owner + ".")
    return _unique(found)


def _classes_in_functions(tree: ast.Module) -> list[tuple[str, ast.ClassDef]]:
    """Classes defined inside a function, with the function's qualified name
    (the outermost such class only: radon walks what is inside it)."""
    out = []

    def walk(node: ast.AST, prefix: str, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                if in_function:
                    out.append((prefix.rstrip("."), child))
                    continue
                walk(child, prefix + child.name + ".", False)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, prefix + child.name + ".", True)
            else:
                walk(child, prefix, in_function)

    walk(tree, "", False)
    return out


def complexity_metrics(modules: list[Module], package: str) -> tuple[dict, dict]:
    functions: dict[str, dict] = {}
    per_module: dict[str, dict] = {}
    for mod in modules:
        if mod.excluded:
            continue
        found = function_complexities(mod.source, mod.tree)
        owner = owner_of(mod.path, package).name
        for name, line, first, end, cc in found:
            functions[f"{mod.path}::{name}"] = {"module": mod.path, "name": name, "line": line, "first": first,
                                                "end": end, "complexity": cc, "grade": cc_rank(cc), "owner": owner}
        values = [cc for *_, cc in found]
        mi = mi_visit(mod.source, True)
        per_module[mod.path] = {
            "functions": len(values),
            "complexity_mean": _round(sum(values) / len(values)) if values else None,
            "complexity_max": max(values) if values else None,
            "maintainability": _round(mi),
            "maintainability_grade": mi_rank(mi),
        }
    return functions, per_module


# ---- Duplication ----------------------------------------------------------------------------

_WORD = re.compile(r"\w")


def code_lines(source: str, tree: ast.Module | None = None) -> list[tuple[int, str]]:
    """(line number, normalized text) of every code line, in order.

    The line as written, its comment cut off and every run of whitespace
    made one space (indentation and layout do not count, words and symbols
    do). Docstrings, import statements and function signatures are left out,
    and so is a line with no word character (a closing bracket)."""
    tree = tree or ast.parse(source)
    skipped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            skipped.update(range(node.lineno, node.end_lineno + 1))
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                skipped.update(range(body[0].lineno, body[0].end_lineno + 1))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0].lineno
            if first > node.lineno:
                skipped.update(range(node.lineno, first))
    # A comment runs to the end of its line: cut by its text, not by its column
    # (Python 3.12's tokenizer reports columns inside f-strings unreliably).
    comments = {tok.start[0]: tok.string for tok in tokenize.generate_tokens(io.StringIO(source).readline)
                if tok.type == tokenize.COMMENT}
    out = []
    for number, raw in enumerate(io.StringIO(source).readlines(), 1):
        if number in skipped:
            continue
        text = raw.rstrip()
        if number in comments and text.endswith(comments[number]):
            text = text[:len(text) - len(comments[number])]
        text = " ".join(text.split())
        if _WORD.search(text):
            out.append((number, text))
    return out


def _period(lines: tuple[str, ...]) -> int:
    """The smallest p with lines[i] == lines[i + p] for every i (Knuth-Morris-Pratt)."""
    border = [0] * len(lines)
    k = 0
    for i in range(1, len(lines)):
        while k and lines[i] != lines[k]:
            k = border[k - 1]
        if lines[i] == lines[k]:
            k += 1
        border[i] = k
    return len(lines) - (border[-1] if lines else 0)


def duplication(modules: list[Module], min_lines: int = DUPLICATE_MIN_LINES) -> dict:
    """Blocks of at least ``min_lines`` consecutive code lines found twice or more.

    Every window of ``min_lines`` code lines is indexed by its text. Two
    places with the same window start a block where the windows before them
    differ, and the block grows while the next windows match too. Two places
    in one file closer than the block is long are one block repeated back to
    back: each repetition is a place (a repetition shorter than ``min_lines``,
    such as one line written ten times, is no block). The duplicated lines are
    the lines of every place of every block."""
    files = [(mod.path, code_lines(mod.source, mod.tree)) for mod in modules if not mod.excluded]
    windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    keys: dict[tuple[int, int], str] = {}
    for f, (_, lines) in enumerate(files):
        texts = [text for _, text in lines]
        for i in range(len(texts) - min_lines + 1):
            key = "\n".join(texts[i:i + min_lines])
            windows[key].append((f, i))
            keys[(f, i)] = key
    duplicated: dict[int, set[int]] = defaultdict(set)
    classes: dict[tuple[str, ...], set[tuple[int, int, int]]] = defaultdict(set)
    for places in windows.values():
        for a in range(len(places)):
            for b in range(a + 1, len(places)):
                (fa, ia), (fb, ib) = places[a], places[b]   # in file and line order
                if ia and ib and keys[(fa, ia - 1)] == keys[(fb, ib - 1)]:
                    continue  # inside a block that starts earlier
                length = min_lines
                while (nxt := keys.get((fa, ia + length - min_lines + 1))) is not None \
                        and nxt == keys.get((fb, ib + length - min_lines + 1)):
                    length += 1
                if fa == fb and ib - ia < length:   # back to back: one block, repeated
                    found = [(fa, ia + k * (ib - ia), ib - ia) for k in range((ib - ia + length) // (ib - ia))]
                else:
                    found = [(fa, ia, length), (fb, ib, length)]
                text = tuple(t for _, t in files[fa][1][ia:ia + found[0][2]])
                if _period(text) < min_lines:
                    continue  # lines repeating a shorter unit (one line written ten times): no copy
                for f, i, n in found:
                    duplicated[f].update(range(i, i + n))
                classes[text].update(found)
    total = sum(len(lines) for _, lines in files)
    dup_total = sum(len(v) for v in duplicated.values())
    blocks = []
    for text, places in classes.items():
        located = sorted({(files[f][0], files[f][1][i][0], files[f][1][i + n - 1][0]) for f, i, n in places})
        blocks.append({"lines": len(text), "places": [{"module": p, "start": s, "end": e} for p, s, e in located]})
    blocks.sort(key=lambda b: (-b["lines"] * (len(b["places"]) - 1), -b["lines"],
                               [(p["module"], p["start"]) for p in b["places"]]))
    per_file = {path: {"code_lines": len(lines), "duplicated_lines": len(duplicated.get(f, ()))}
                for f, (path, lines) in enumerate(files)}
    return {"min_lines": min_lines, "lines": total, "duplicated_lines": dup_total,
            "ratio": _round(100 * dup_total / total) if total else 0.0,
            "blocks": blocks, "modules": per_file}


# ---- The import graph and coupling ----------------------------------------------------------

def _package_parts(mod: Module) -> list[str]:
    parts = mod.name.split(".")
    return parts if mod.is_package else parts[:-1]


def _from_base(mod: Module, node: ast.ImportFrom) -> str | None:
    """The module a ``from ... import`` reads from, relative imports resolved."""
    if not node.level:
        return node.module
    parts = _package_parts(mod)
    if node.level - 1 > len(parts):
        return None
    base = parts[:len(parts) - (node.level - 1)]
    return ".".join(base + (node.module.split(".") if node.module else []))


def _longest_known(name: str, known: set[str]) -> str | None:
    parts = name.split(".")
    for n in range(len(parts), 0, -1):
        if ".".join(parts[:n]) in known:
            return ".".join(parts[:n])
    return None


def module_imports(mod: Module, known: set[str], package: str) -> tuple[set[str], set[str], set[str]]:
    """(modules of the package, those of them imported only inside a function,
    other top-level packages) that ``mod`` imports, from every import
    statement in it, wherever it is."""
    internal: dict[str, bool] = {}   # module -> imported when the module itself is
    external: set[str] = set()

    def add(name: str, at_import: bool) -> None:
        internal[name] = internal.get(name, False) or at_import

    def target(dotted: str, at_import: bool) -> None:
        hit = _longest_known(dotted, known)
        if hit:
            add(hit, at_import)
        elif dotted.split(".")[0] != package:
            external.add(dotted.split(".")[0])

    def visit(node: ast.AST, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import):
                for alias in child.names:
                    target(alias.name, not in_function)
            elif isinstance(child, ast.ImportFrom):
                base = _from_base(mod, child)
                for alias in child.names if base else ():
                    if alias.name != "*" and f"{base}.{alias.name}" in known:
                        add(f"{base}.{alias.name}", not in_function)
                    else:
                        target(base, not in_function)
            else:
                visit(child, in_function or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)))

    visit(mod.tree, False)
    internal.pop(mod.name, None)
    return set(internal), {name for name, at_import in internal.items() if not at_import}, external


def coupling(modules: list[Module], package: str) -> dict:
    known = {mod.name for mod in modules}
    by_name = {mod.name: mod for mod in modules}
    imports, deferred, externals = {}, {}, {}
    for mod in modules:
        imports[mod.name], deferred[mod.name], externals[mod.name] = module_imports(mod, known, package)
    importers: dict[str, set[str]] = defaultdict(set)
    for name, targets in imports.items():
        for t in targets:
            importers[t].add(name)
    total_lines = sum(mod.lines for mod in modules)
    out = {}
    for mod in modules:
        reach: set[str] = set()
        stack = [mod.name]
        while stack:
            for dependent in importers.get(stack.pop(), ()):
                if dependent not in reach and dependent != mod.name:
                    reach.add(dependent)
                    stack.append(dependent)
        fan_in, fan_out = len(importers.get(mod.name, ())), len(imports[mod.name])
        others = len(modules) - 1
        other_lines = total_lines - mod.lines
        out[mod.path] = {
            "name": mod.name,
            "imports": sorted(imports[mod.name]),
            "imports_in_functions": sorted(deferred[mod.name]),
            "external": sorted(externals[mod.name]),
            "fan_in": fan_in,
            "fan_out": fan_out,
            "instability": _round(fan_out / (fan_in + fan_out)) if fan_in + fan_out else None,
            "blast_radius": len(reach),
            "blast_share": _round(100 * len(reach) / others) if others else 0.0,
            "blast_lines_share": _round(100 * sum(by_name[r].lines for r in reach) / other_lines)
            if other_lines else 0.0,
        }
    cycles = []
    for group in _cycles(imports):
        members = set(group)
        cycles.append({"modules": group, "imports": [
            {"from": a, "to": b, "in_function": b in deferred[a]}
            for a in group for b in sorted(imports[a] & members)]})
    return {"modules": out, "cycles": cycles}


def _cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Groups of modules that import each other, directly or around a loop
    (strongly connected components of more than one module, Tarjan)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    groups: list[list[str]] = []
    counter = [0]

    def visit(v: str) -> None:
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph.get(v, ())):
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            group = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                group.append(w)
                if w == v:
                    break
            if len(group) > 1:
                groups.append(sorted(group))

    for v in sorted(graph):
        if v not in index:
            visit(v)
    return sorted(groups)


# ---- Class coupling (CBO) -----------------------------------------------------------------------

@dataclass
class _Namespace:
    """What a module's names stand for, read from its source."""
    classes: set[str] = field(default_factory=set)
    imported_modules: dict[str, str] = field(default_factory=dict)   # alias -> dotted module
    from_names: dict[str, tuple[str, str]] = field(default_factory=dict)  # name -> (module, name)


def _namespaces(modules: list[Module]) -> dict[str, _Namespace]:
    spaces = {}
    for mod in modules:
        ns = _Namespace(classes={n.name for n in mod.tree.body if isinstance(n, ast.ClassDef)})
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        ns.imported_modules[alias.asname] = alias.name
                    else:  # import a.b.c binds a; chains are resolved where used
                        ns.imported_modules.setdefault(alias.name.split(".")[0], alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                base = _from_base(mod, node)
                if base:
                    for alias in node.names:
                        if alias.name != "*":
                            ns.from_names[alias.asname or alias.name] = (base, alias.name)
        spaces[mod.name] = ns
    return spaces


def _is_capwords(name: str) -> bool:
    return name[:1].isupper() and not name.isupper()


def _resolve_from(base: str, name: str, spaces: dict[str, _Namespace], package: str,
                  depth: int = 0) -> tuple[str, str] | None:
    """What ``from base import name`` stands for: ("class", a class of the
    package), ("module", a module of the package) or ("external", a name of
    another package); None for a folder of the package without code."""
    if f"{base}.{name}" in spaces:
        return "module", f"{base}.{name}"
    if base in spaces:
        ns = spaces[base]
        if name in ns.classes:
            return "class", f"{base}.{name}"
        if name in ns.from_names and depth < 5:  # re-exported
            return _resolve_from(*ns.from_names[name], spaces, package, depth + 1)
        return "module", base
    if base.split(".")[0] == package:
        return None
    return "external", (f"{base}.{name}" if _is_capwords(name) else base)


def _dotted(node: ast.AST) -> list[str] | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return parts[::-1]
    return None


def _in_module(module: str, rest: list[str], spaces: dict[str, _Namespace]) -> tuple[str, str]:
    if rest and rest[0] in spaces[module].classes:
        return "class", f"{module}.{rest[0]}"
    return "module", module


def _entity(parts: list[str], ns: _Namespace, spaces: dict[str, _Namespace], package: str,
            module: str) -> tuple[str, str] | None:
    """What a name or an attribute chain (``np.zeros``, ``kinds.Kind``,
    ``meg_qc.outputs.files.write``) of a class's code stands for, or None."""
    root, rest = parts[0], parts[1:]
    if root in ns.from_names:
        hit = _resolve_from(*ns.from_names[root], spaces, package)
        if hit and hit[0] == "module":
            return _in_module(hit[1], rest, spaces)
        return hit
    if root in ns.imported_modules:
        target = ns.imported_modules[root].split(".")
        dotted = parts if target == [root] else target + rest
        internal = _longest_known(".".join(dotted), set(spaces))
        if internal:
            return _in_module(internal, dotted[len(internal.split(".")):], spaces)
        if dotted[0] == package:
            return None
        for i, part in enumerate(dotted[len(target):]):
            if _is_capwords(part):
                return "external", ".".join(dotted[:len(target) + i + 1])
        return "external", ".".join(target)
    if root in ns.classes:
        return "class", f"{module}.{root}"
    return None


def _class_nodes(tree: ast.Module) -> list[tuple[str, ast.ClassDef]]:
    out = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                out.append((prefix + child.name, child))
                walk(child, prefix + child.name + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, prefix + child.name + ".")
            else:
                walk(child, prefix)

    walk(tree, "")
    return out


def _class_couples(cls: ast.ClassDef, ns: _Namespace, spaces: dict[str, _Namespace], package: str,
                   module: str, qualname: str) -> list[str]:
    """The other classes and modules a class's code names, its nested classes
    left out (they are measured as classes of their own)."""
    found: set[tuple[str, str]] = set()
    stack: list[ast.AST] = [*cls.bases, *(k.value for k in cls.keywords), *cls.decorator_list, *cls.body]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.ClassDef):
            continue
        if isinstance(node, (ast.Attribute, ast.Name)):
            parts = _dotted(node)
            if parts:
                hit = _entity(parts, ns, spaces, package, module)
                if hit:
                    found.add(hit)
                continue
        stack.extend(ast.iter_child_nodes(node))
    found.discard(("module", module))
    found.discard(("class", f"{module}.{qualname}"))
    return sorted(f"{kind} {name}" for kind, name in found)


def class_coupling(modules: list[Module], package: str) -> dict:
    spaces = _namespaces(modules)
    out = {}
    for mod in modules:
        if mod.excluded:
            continue
        found = [(q, cls.lineno, *_span(cls), _class_couples(cls, spaces[mod.name], spaces, package, mod.name, q))
                 for q, cls in _class_nodes(mod.tree)]
        owner = owner_of(mod.path, package).name
        for key, line, first, end, couples in _unique(found):
            out[f"{mod.path}::{key}"] = {"module": mod.path, "name": key, "line": line, "first": first, "end": end,
                                          "cbo": len(couples), "couples": couples, "owner": owner}
    return out


# ---- Coverage and tests --------------------------------------------------------------------------

def read_coverage(report: Path, root: Path, package: str) -> tuple[bool, dict[str, dict], dict]:
    """(branches measured, the report's entry of each module of the package by
    its POSIX path, the report's totals) of a coverage.py JSON report."""
    data = json.loads(report.read_text(encoding="utf-8"))
    files = {}
    for name, entry in data["files"].items():
        p = Path(name)
        if p.is_absolute():
            try:
                p = p.relative_to(root)
            except ValueError:
                continue
        path = p.as_posix()
        if path.startswith(package + "/"):
            files[path] = entry
    return bool(data.get("meta", {}).get("branch_coverage")), files, data["totals"]


def coverage_metrics(branches: bool, files: dict[str, dict], totals: dict) -> dict:
    """Line and branch coverage per module, per package and in total."""
    modules = {}
    for path, entry in files.items():
        s = entry["summary"]
        modules[path] = _coverage_counts(s["num_statements"], s["covered_lines"],
                                         s.get("num_branches", 0), s.get("covered_branches", 0), branches)
    packages: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for path, c in modules.items():
        acc = packages[".".join(Path(path).parent.parts)]
        for i, k in enumerate(("statements", "covered_lines", "branches", "covered_branches")):
            acc[i] += c[k] or 0
    return {
        "branch_measured": branches,
        "total": _coverage_counts(totals["num_statements"], totals["covered_lines"], totals.get("num_branches", 0),
                                  totals.get("covered_branches", 0), branches),
        "packages": {name: _coverage_counts(*acc, branches) for name, acc in sorted(packages.items())},
        "modules": dict(sorted(modules.items())),
    }


def _coverage_counts(statements: int, covered: int, branches: int, covered_branches: int,
                     measured: bool) -> dict:
    return {
        "statements": statements, "covered_lines": covered,
        "line": _round(100 * covered / statements) if statements else None,
        "branches": branches if measured else None,
        "covered_branches": covered_branches if measured else None,
        "branch": _round(100 * covered_branches / branches) if measured and branches else None,
    }


TIERS = {"unit": "tests", "gui": "tests/gui", "realdata": "tests/realdata"}


def _test_functions(tree: ast.Module) -> int:
    """pytest's default collection: test* functions, and test* methods of Test* classes."""
    count = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            count += 1
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            count += sum(1 for n in node.body
                         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"))
    return count


def test_metrics(root: Path, junit: list[Path], code_lines_total: int) -> dict:
    tests = root / "tests"
    tiers = {}
    for tier, folder in TIERS.items():
        files = sorted((root / folder).glob("test_*.py")) if (root / folder).is_dir() else []
        tiers[tier] = {"files": len(files),
                       "test_functions": sum(_test_functions(ast.parse(f.read_text(encoding="utf-8")))
                                             for f in files)}
    lines = 0
    if tests.is_dir():
        for f in sorted(tests.rglob("*.py")):
            if not any(p in ("__pycache__", "_local") for p in f.relative_to(tests).parts):
                lines += analyze(f.read_text(encoding="utf-8")).sloc
    run = None
    if junit:
        run = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        for f in junit:
            xml = ET.parse(f).getroot()
            for suite in ([xml] if xml.tag == "testsuite" else xml.iter("testsuite")):
                for k in run:
                    run[k] += int(suite.get(k, 0))
        run["passed"] = run["tests"] - run["failures"] - run["errors"] - run["skipped"]
    return {"tiers": tiers, "test_functions": sum(t["test_functions"] for t in tiers.values()),
            "lines": lines, "code_lines": code_lines_total,
            "test_to_code": _round(lines / code_lines_total) if code_lines_total else None, "run": run}


# ---- Changed code ------------------------------------------------------------------------------

class GitError(RuntimeError):
    """git could not answer: not installed (``returncode`` None), not a
    repository, an unknown reference."""

    def __init__(self, message: str, returncode: int | None = None):
        super().__init__(message)
        self.returncode = returncode


@dataclass
class Changes:
    """What differs from a git reference, per module path (POSIX, relative to the root)."""
    base: str
    commit: str
    lines: dict[str, set[int]]       # added or changed lines of the working tree
    deletions: dict[str, set[int]]   # lines removed right after line n (0: before the first line)
    new: set[str]                    # files the reference does not have (added, or not tracked by git)
    comments: dict[str, set[int]] = field(default_factory=dict)   # lines whose comments alone changed


def _git(root: Path, *args: str) -> str:
    """git's output, run in ``root`` without a shell (the same on every system)."""
    try:
        run = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8",
                             errors="replace", check=False)
    except OSError as exc:
        raise GitError(f"git could not be started ({exc}): --base needs git on the PATH.") from exc
    if run.returncode != 0:
        raise GitError(f"'git {' '.join(args)}' in {root} ended with exit code {run.returncode}: "
                       f"{run.stderr.strip() or 'git said nothing'}.", run.returncode)
    return run.stdout


def _unquote(path: str) -> str:
    """A path as git prints it in a diff header: C-quoted when it holds a quote,
    a backslash or a control character."""
    if len(path) >= 2 and path[0] == path[-1] == '"':
        return codecs.escape_decode(path[1:-1].encode("utf-8"))[0].decode("utf-8")
    return path


_HUNK = re.compile(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _commit_of(root: Path, base: str) -> str:
    try:
        return _git(root, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}").strip()
    except GitError as exc:
        if exc.returncode is None:
            raise
        raise GitError(f"--base {base}: no such commit in {root} (a shallow clone may not have fetched it, or "
                       f"this is no git repository). {exc}", exc.returncode) from exc


def _diff_target(line: str, old: str | None) -> tuple[str | None, bool]:
    """(the Python file a diff's ``+++`` line names, or None; whether it is new)."""
    target = _unquote(line[4:])
    path = target[2:] if target != "/dev/null" and target.endswith(".py") else None
    return path, bool(path) and old == "/dev/null"


def _add_hunk(line: str, path: str, lines: dict, deletions: dict) -> None:
    """A hunk's lines of the working tree: added or changed, or a deletion after one line."""
    hunk = _HUNK.match(line)
    if not hunk:
        return
    start, count = int(hunk[1]), int(hunk[2]) if hunk[2] is not None else 1
    if count:
        lines[path].update(range(start, start + count))
    else:
        deletions[path].add(start)


def parse_diff(diff: str) -> tuple[dict[str, set[int]], dict[str, set[int]], set[str]]:
    """(changed lines, deletion points, new files) per Python file of a ``git
    diff -U0``; a line inside a hunk is never read as a header, whatever its text."""
    lines: dict[str, set[int]] = defaultdict(set)
    deletions: dict[str, set[int]] = defaultdict(set)
    new: set[str] = set()
    path = old = None
    header = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            header, path, old = True, None, None
        elif header and line.startswith("--- "):
            old = line[4:]
        elif header and line.startswith("+++ "):
            path, is_new = _diff_target(line, old)
            new.update([path] if is_new else [])
        elif line.startswith("@@"):
            header = False
            if path:
                _add_hunk(line, path, lines, deletions)
    return lines, deletions, new


_HUNK_RANGES = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_NOT_CODE = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}


def code_by_line(source: str) -> dict[int, tuple] | None:
    """Each line's code: its indentation and its tokens but comments (a token over several lines,
    such as a string, counts on each of them). None when the source does not tokenize."""
    lines = source.splitlines()
    out: dict[int, list] = {n: [line[: len(line) - len(line.lstrip())]] for n, line in enumerate(lines, 1)}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type not in _NOT_CODE:
                for n in range(tok.start[0], tok.end[0] + 1):
                    out.setdefault(n, [""]).append(tok.string)
    except (tokenize.TokenError, SyntaxError):
        return None
    return {n: tuple(v) for n, v in out.items()}


def _file_header(line: str, paths: list) -> bool:
    """A diff line that starts a file or names its two sides, kept in ``paths`` ([old, new])."""
    if line.startswith("diff --git "):
        paths[:] = [None, None]
    elif line.startswith(("--- ", "+++ ")) and paths[1] is None:
        paths[0 if line[0] == "-" else 1] = _unquote(line[4:])[2:]
    else:
        return False
    return True


def _hunks(diff: str):
    """(old path, new path, old start, new start, lines) of every hunk that replaces as many lines as it
    removes, in a ``git diff -U0`` of Python files."""
    paths: list = [None, None]
    for line in diff.splitlines():
        if _file_header(line, paths) or not (line.startswith("@@") and (m := _HUNK_RANGES.match(line))):
            continue
        before, after = int(m[2] or 1), int(m[4] or 1)
        if paths[1] and paths[1].endswith(".py") and before == after:
            yield paths[0], paths[1], int(m[1]), int(m[3]), before


def comment_only(diff: str, source_of) -> dict[str, set[int]]:
    """The working tree's lines of each file whose hunk changed nothing but comments: the code of each
    line (:func:`code_by_line`) equal to that of the line it replaced. ``source_of(path, old)`` gives
    a file's text before (``old``) or now; None when it has none."""
    out: dict[str, set[int]] = defaultdict(set)
    codes: dict[tuple, dict | None] = {}
    for old, new, at_old, at_new, count in _hunks(diff):
        for key in ((old, True), (new, False)):
            if key not in codes:
                text = source_of(*key)
                codes[key] = code_by_line(text) if text is not None else None
        before, after = codes[(old, True)], codes[(new, False)]
        if before is None or after is None:
            continue
        if all(before.get(at_old + i) == after.get(at_new + i) for i in range(count)):
            out[new].update(range(at_new, at_new + count))
    return dict(out)


def changed_lines(root: Path, package: str, base: str) -> Changes:
    """The lines of the package's Python files in the working tree that differ
    from ``base`` (``git diff -U0``, renames followed, so a moved file is not
    new), and every line of a Python file of the package git does not track."""
    commit = _commit_of(root, base)
    diff = _git(root, "-c", "core.quotepath=off", "diff", "-U0", "--no-color", "--no-ext-diff", "--no-textconv",
                "--relative", "-M", "--src-prefix=a/", "--dst-prefix=b/", commit, "--", package)
    lines, deletions, new = parse_diff(diff)
    comments = comment_only(diff, lambda path, old: _source(root, commit, path, old))
    for path, numbers in comments.items():
        lines[path] -= numbers
    others = _git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", package)
    for name in sorted(n for n in others.split("\0") if n.endswith(".py")):
        count = len((root / name).read_text(encoding="utf-8").splitlines())
        lines[name] = set(range(1, count + 1))
        new.add(name)
    return Changes(base, commit, {p: v for p, v in sorted(lines.items()) if v}, dict(sorted(deletions.items())),
                   new, dict(sorted(comments.items())))


def _source(root: Path, commit: str, path: str, old: bool) -> str | None:
    """A file's text at ``commit`` (``old``) or in the working tree; None where it has none."""
    try:
        return _git(root, "show", f"{commit}:{path}") if old else (root / path).read_text(encoding="utf-8")
    except (GitError, OSError):
        return None


def _touched(changes: Changes, path: str, first: int, last: int) -> bool:
    """A changed line between ``first`` and ``last``, or a line removed inside them."""
    return any(first <= n <= last for n in changes.lines.get(path, ())) \
        or any(first <= n < last for n in changes.deletions.get(path, ()))


def _innermost(functions: list[dict], line: int) -> str | None:
    """The name of the innermost function holding ``line``, or None (module level)."""
    holding = [f for f in functions if f["first"] <= line <= f["end"]]
    return min(holding, key=lambda f: f["end"] - f["first"])["name"] if holding else None


@dataclass
class _ChangedCoverage:
    lines: int = 0
    covered_lines: int = 0
    branches: int = 0
    covered_branches: int = 0
    uncovered_lines: list[str] = field(default_factory=list)
    uncovered_branches: list[str] = field(default_factory=list)

    def add_file(self, path: str, entry: dict, changed: set[int], where) -> None:
        """One file's changed statements, and the branches that start on a changed line."""
        missing = set(entry["missing_lines"])
        statements = (set(entry["executed_lines"]) | missing) & changed
        self.lines += len(statements)
        self.covered_lines += len(statements - missing)
        self.uncovered_lines += [where(path, n) for n in sorted(statements & missing)]
        hit = [a for a in entry.get("executed_branches", []) if a[0] in changed]
        lost = sorted(a for a in entry.get("missing_branches", []) if a[0] in changed)
        self.branches += len(hit) + len(lost)
        self.covered_branches += len(hit)
        self.uncovered_branches += [f"{where(path, a)} to {'the exit' if b < 0 else f'line {b}'}" for a, b in lost]

    def as_dict(self, branches: bool, unmeasured: list[str]) -> dict:
        line = _round(100 * self.covered_lines / self.lines) if self.lines else None
        branch = _round(100 * self.covered_branches / self.branches) if branches and self.branches else None
        return {"lines": self.lines, "covered_lines": self.covered_lines, "line": line,
                "branches": self.branches if branches else None,
                "covered_branches": self.covered_branches if branches else None, "branch": branch,
                "uncovered_lines": self.uncovered_lines, "uncovered_branches": self.uncovered_branches,
                "not_in_coverage_data": unmeasured}


def changed_coverage(branches: bool, files: dict[str, dict], changes: Changes, functions: dict) -> dict:
    """The coverage of the changed lines: the changed lines coverage.py counts
    as statements, and the branches that start on a changed line."""
    by_module: dict[str, list[dict]] = defaultdict(list)
    for f in functions.values():
        by_module[f["module"]].append(f)

    def where(path: str, line: int) -> str:
        name = _innermost(by_module[path], line)
        return f"{path}:{line}" + (f" ({name})" if name else "")

    found = _ChangedCoverage()
    for path, changed in changes.lines.items():
        if path in files:
            found.add_file(path, files[path], changed, where)
    return found.as_dict(branches, [p for p in changes.lines if p not in files])


# ---- Exclusions ----------------------------------------------------------------------------------

# A comment that leaves code out of a measurement: coverage.py's "no cover" (lines) and "no branch"
# (partial branches), mutmut's "no mutate" (a line, a block, or from "start" to "end"). The reason
# follows it after " - ", the form the package already writes its reasons in.
_PRAGMA = re.compile(r"pragma[:\s]?\s*no\s*(cover|branch|mutate)(?:\s*:?\s*(block|start|end)\b)?", re.IGNORECASE)
_PRAGMA_REASON = re.compile(r"\s*-\s+(\S.*?)\s*$")
# The lists of pyproject.toml that leave code out: (table, key).
CONFIG_EXCLUSIONS = (
    ("tool.coverage.run", "omit"),
    ("tool.coverage.report", "omit"),
    ("tool.coverage.report", "exclude_lines"),
    ("tool.coverage.report", "exclude_also"),
    ("tool.coverage.report", "partial_branches"),
    ("tool.coverage.report", "partial_also"),
    ("tool.mutmut", "do_not_mutate"),
    ("tool.mutmut", "do_not_mutate_patterns"),
    ("tool.mutmut", "disable_mutation_types"),
)
_TOML_ENTRY = re.compile(r"""^\s*(?:[\w.-]+\s*=\s*\[?\s*)?    # a key and its bracket, if on this line
                              ("(?:[^"\\]|\\.)*"|'[^']*')         # one string entry
                              \s*,?\s*\]?\s*(?:\#\s*(.*?))?\s*$""", re.VERBOSE)


# ruff's noqa comment (rules left unchecked on its line). Counted with the exclusions: it leaves code
# out of the lint, as a pragma leaves it out of a measurement. It names its rules (RUF100 in
# pyproject.toml refuses one that silences nothing) and gives its reason after " - ".
_NOQA = re.compile(r"#\s*noqa\b(?::\s*(?P<codes>[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*))?", re.IGNORECASE)


def noqa_exclusions(modules: list[Module]) -> list[dict]:
    """Every ``# noqa`` of the package: its rules, and its reason (None when it names no rule or gives none)."""
    out = []
    for mod in modules:
        for tok in tokenize.generate_tokens(io.StringIO(mod.source).readline):
            if tok.type != tokenize.COMMENT or not (m := _NOQA.search(tok.string)):
                continue
            codes = ",".join(c.strip().upper() for c in m["codes"].split(",")) if m["codes"] else ""
            kind = f"noqa: {codes}" if codes else "noqa"
            reason = _PRAGMA_REASON.match(tok.string[m.end():]) if codes else None
            out.append({"kind": kind, "where": f"{mod.path}:{tok.start[0]}", "reason": reason[1] if reason else None,
                        "id": f"{kind} {mod.path}"})
    return out


def pragma_exclusions(modules: list[Module]) -> list[dict]:
    out = []
    for mod in modules:
        for tok in tokenize.generate_tokens(io.StringIO(mod.source).readline):
            if tok.type != tokenize.COMMENT or not (m := _PRAGMA.search(tok.string)):
                continue
            kind = f"pragma: no {m[1].lower()}" + (f" {m[2].lower()}" if m[2] else "")
            if kind == "pragma: no mutate end":
                continue   # closes a "start", which is counted
            reason = _PRAGMA_REASON.match(tok.string[m.end():])
            out.append({"kind": kind, "where": f"{mod.path}:{tok.start[0]}", "reason": reason[1] if reason else None,
                        "id": f"{kind} {mod.path}"})
    return out


def _entry_comments(text: str, table: str) -> dict[str, str | None]:
    """{entry: the comment on its line} of the string entries written one per
    line in one ``[table]`` of a TOML file."""
    out: dict[str, str | None] = {}
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]") and not stripped.startswith("[["):
            inside = stripped == f"[{table}]"
            continue
        if inside and (m := _TOML_ENTRY.match(line)):
            literal = m[1]
            value = json.loads(literal) if literal.startswith('"') else literal[1:-1]
            out[value] = m[2] or None
    return out


def config_exclusions(root: Path) -> list[dict]:
    path = root / "pyproject.toml"
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    data = tomllib.loads(text)
    out = []
    for table, key in CONFIG_EXCLUSIONS:
        node = data
        for part in table.split("."):
            node = node.get(part, {}) if isinstance(node, dict) else {}
        values = node.get(key, []) if isinstance(node, dict) else []
        comments = _entry_comments(text, table)
        for value in [values] if isinstance(values, str) else values:
            out.append({"kind": f"{key} entry", "where": f"pyproject.toml [{table}] {key}: {value}",
                        "reason": comments.get(value), "id": f"[{table}] {key} {value}", "value": value})
    return out


def exclusions(root: Path, modules: list[Module]) -> list[dict]:
    """Everything that leaves code out of a measurement, each with its reason (None when none is stated)."""
    script = [{"kind": "left out by scripts/quality_metrics.py", "where": m.path, "reason": m.excluded or None,
               "id": f"quality_metrics.py {m.path}"} for m in modules if m.excluded is not None]
    return pragma_exclusions(modules) + noqa_exclusions(modules) + config_exclusions(root) + script


def _omitted(path: str, found: list[dict]) -> bool:
    """Left out of the coverage data by an omit entry of pyproject.toml."""
    patterns = [e["value"] for e in found if e["kind"] == "omit entry"]
    return any(fnmatch.fnmatch(path, p) for p in patterns)


# ---- Measuring everything ----------------------------------------------------------------------

def _round(value: float) -> float:
    return round(value + 0.0, 2)


def _module_table(modules: list[Module], package: str, per_module: dict, dup: dict, graph: dict) -> dict:
    """Every number of every module, by its path."""
    table = {}
    for mod in modules:
        row = {"name": mod.name, "lines": mod.lines, "owner": owner_of(mod.path, package).name,
               "has_code": mod.has_code}
        if mod.excluded:
            row["excluded"] = mod.excluded
        row.update(per_module.get(mod.path, {}))
        row.update(dup["modules"].get(mod.path, {}))
        row.update({k: v for k, v in graph["modules"][mod.path].items() if k != "name"})
        table[mod.path] = row
    return table


def _changed_metrics(changes: Changes, functions: dict, classes: dict, read: tuple | None) -> dict:
    """The changed modules, functions and classes, and the coverage of the changed lines."""
    def touched(items: dict) -> list[str]:
        return sorted(k for k, x in items.items() if _touched(changes, x["module"], x["first"], x["end"]))

    return {"base": changes.base, "commit": changes.commit,
            "files": {p: {"lines": len(changes.lines.get(p, ())), "new": p in changes.new}
                      for p in sorted(set(changes.lines) | set(changes.deletions))},
            "comment_lines": {p: len(v) for p, v in changes.comments.items()},
            "functions": touched(functions), "classes": touched(classes),
            "coverage": changed_coverage(read[0], read[1], changes, functions) if read else None}


def _mean(values: list) -> float | None:
    return _round(sum(values) / len(values)) if values else None


def _complexity_summary(functions: dict, per_module: dict) -> dict:
    values = [f["complexity"] for f in functions.values()]
    grades = [m["maintainability_grade"] for m in per_module.values()]
    return {
        "functions": len(values),
        "complexity_mean": _mean(values),
        "complexity_max": max(values, default=None),
        "complexity_grades": {g: sum(f["grade"] == g for f in functions.values()) for g in "ABCDEF"},
        "functions_above_threshold": sum(v > CC_THRESHOLD for v in values),
        "maintainability_mean": _mean([m["maintainability"] for m in per_module.values()]),
        "maintainability_grades": {g: grades.count(g) for g in "ABC"},
    }


def _coupling_summary(graph: dict, classes: dict, modules: list[Module]) -> dict:
    rows = graph["modules"].values()
    cbo = [c["cbo"] for c in classes.values()]
    return {
        "fan_out_mean": _round(sum(r["fan_out"] for r in rows) / len(modules)) if modules else None,
        "fan_out_max": max((r["fan_out"] for r in rows), default=None),
        "blast_radius_max": max((r["blast_radius"] for r in rows), default=None),
        "import_cycles": len(graph["cycles"]),
        "classes": len(cbo),
        "cbo_mean": _mean(cbo),
        "cbo_max": max(cbo, default=None),
        "classes_above_cbo_threshold": sum(v > CBO_THRESHOLD for v in cbo),
    }


def _settings(min_lines: int) -> dict:
    return {"complexity_threshold": CC_THRESHOLD, "maintainability_tolerance": MI_TOLERANCE,
            "maintainability_new_module_min": MI_NEW_MODULE_MIN, "cbo_threshold": CBO_THRESHOLD,
            "coverage_tolerance": COVERAGE_TOLERANCE, "duplicate_min_lines": min_lines,
            "module_coverage_tolerance": MODULE_COVERAGE_TOLERANCE,
            "changed_lines_min": CHANGED_LINES_MIN, "changed_branches_min": CHANGED_BRANCHES_MIN,
            "maintainability_enforced": MAINTAINABILITY_ENFORCED, "module_lines_max": MODULE_LINES_MAX,
            "module_length_enforced": MODULE_LENGTH_ENFORCED,
            "owners": {o.name: {"part": o.part, "release": o.release, "done": o.done} for o in OWNERS}}


def _scope(modules: list[Module], package: str) -> dict:
    excluded = {m.path: m.excluded for m in modules if m.excluded}
    return {"package": package, "modules": len(modules), "measured_modules": len(modules) - len(excluded),
            "excluded": excluded, "lines": sum(m.lines for m in modules)}


def measure(root: Path = ROOT, package: str = PACKAGE, excluded: dict[str, str] | None = None,
            coverage: Path | None = None, junit: list[Path] | None = None,
            min_lines: int = DUPLICATE_MIN_LINES, base: str | None = None) -> dict:
    modules = discover(root, package, EXCLUDED if excluded is None else excluded)
    functions, per_module = complexity_metrics(modules, package)
    graph = coupling(modules, package)
    classes = class_coupling(modules, package)
    dup = duplication(modules, min_lines)
    scope = _scope(modules, package)
    read = read_coverage(coverage, root, package) if coverage else None
    changes = changed_lines(root, package, base) if base else None
    found = exclusions(root, modules)
    metrics = {
        "about": "Written by scripts/quality_metrics.py; CONTRIBUTING.md says what each number means.",
        "tools": {"python": f"{sys.version_info.major}.{sys.version_info.minor}", "radon": radon.__version__},
        "scope": scope,
        "settings": _settings(min_lines),
        "summary": {**_complexity_summary(functions, per_module),
                    "duplication_ratio": dup["ratio"], "duplicated_lines": dup["duplicated_lines"],
                    "duplicate_blocks": len(dup["blocks"]), **_coupling_summary(graph, classes, modules),
                    "exclusions": len(found), "exclusions_without_reason": sum(not e["reason"] for e in found)},
        "modules": _module_table(modules, package, per_module, dup, graph),
        "functions": dict(sorted(functions.items())),
        "classes": dict(sorted(classes.items())),
        "duplication": {k: dup[k] for k in ("min_lines", "lines", "duplicated_lines", "ratio", "blocks")},
        "import_cycles": graph["cycles"],
        "coverage": coverage_metrics(*read) if read else None,
        "changed": _changed_metrics(changes, functions, classes, read) if changes else None,
        "exclusions": found,
        "tests": test_metrics(root, junit or [], scope["lines"]),
    }
    metrics["release"] = release_targets(metrics)
    return metrics


# ---- The release targets -------------------------------------------------------------------------

def _need(covered: int, total: int, percent: float) -> int:
    """How many more of ``total`` must be covered to reach ``percent``."""
    return max(0, -(-int(percent * 100) * total // 10000) - covered)


_COUNTS = ("statements", "covered_lines", "branches", "covered_branches")


def _summed_coverage(parts: list[dict | None], branches: bool) -> dict:
    """The coverage of several modules (or owners) together."""
    return _coverage_counts(*[sum((part or {}).get(k) or 0 for part in parts) for k in _COUNTS], branches)


def _coverage_short(cov_modules: dict) -> list[dict]:
    """The modules short of the release's coverage, with what is still to cover."""
    short = []
    for path, c in sorted(cov_modules.items()):
        lines = _need(c["covered_lines"], c["statements"], RELEASE_LINE_COVERAGE)
        branches = _need(c["covered_branches"] or 0, c["branches"] or 0, RELEASE_BRANCH_COVERAGE)
        if lines or branches:
            short.append({"module": path, "line": c["line"], "branch": c["branch"], "statements_to_cover": lines,
                          "branches_to_cover": branches})
    return short


def _above(items: dict, owner: str, value: str, limit: float) -> list[tuple[str, dict]]:
    """An owner's functions, classes or modules whose ``value`` is above ``limit``, the largest first."""
    found = [(key, item) for key, item in items.items() if item["owner"] == owner and item.get(value, 0) > limit]
    return sorted(found, key=lambda kv: (-kv[1][value], kv[0]))


def _owners_of(paths: list[str], package: str) -> set[str]:
    return {owner_of(path, package).name for path in paths}


def _low_maintainability(measured: dict, name: str) -> list[dict]:
    """An owner's modules below the release's maintainability, the lowest first, with their stated reasons."""
    low = [(p, m) for p, m in measured.items() if m["owner"] == name and m["maintainability"]
           < RELEASE_MAINTAINABILITY_MIN]
    return [{"module": p, "maintainability": m["maintainability"], "reason": MAINTAINABILITY_REASONS.get(p)}
            for p, m in sorted(low, key=lambda pm: (pm[1]["maintainability"], pm[0]))]


def _owner_items(name: str, metrics: dict) -> dict:
    """An owner's functions, classes and modules short of the release targets."""
    measured = {p: m for p, m in metrics["modules"].items() if not m.get("excluded")}
    return {
        "functions_above": [{"function": k, "complexity": f["complexity"], "line": f["line"]}
                            for k, f in _above(metrics["functions"], name, "complexity", CC_THRESHOLD)],
        "modules_below_maintainability": _low_maintainability(measured, name),
        "modules_above_length": [{"module": p, "lines": m["lines"]}
                                 for p, m in _above(measured, name, "lines", MODULE_LINES_MAX)],
        "classes_above": [{"class": k, "cbo": c["cbo"]}
                          for k, c in _above(metrics["classes"], name, "cbo", CBO_THRESHOLD)],
    }


def _owner_coverage(name: str, metrics: dict) -> dict:
    cov = metrics["coverage"]
    if not cov:
        return {"coverage": None, "coverage_short": []}
    mine = {p: c for p, c in cov["modules"].items() if metrics["modules"][p]["owner"] == name}
    return {"coverage": _summed_coverage(list(mine.values()), cov["branch_measured"]),
            "coverage_short": _coverage_short(mine)}


def _owner_shared(name: str, metrics: dict) -> dict:
    """The duplicated blocks and import cycles that touch an owner's modules."""
    package = metrics["scope"]["package"]
    path_of = {m["name"]: p for p, m in metrics["modules"].items()}
    return {"duplicate_blocks": [b for b in metrics["duplication"]["blocks"]
                                 if name in _owners_of([pl["module"] for pl in b["places"]], package)],
            "import_cycles": [c["modules"] for c in metrics["import_cycles"]
                              if name in _owners_of([path_of[n] for n in c["modules"]], package)]}


def _owner_work(owner: Owner, metrics: dict) -> dict:
    """What an owner still has to do to meet the release targets."""
    return {"part": owner.part, "release": owner.release, "done": owner.done,
            **_owner_items(owner.name, metrics), **_owner_coverage(owner.name, metrics),
            **_owner_shared(owner.name, metrics)}


def _row(target: str, today: str, distance: str) -> dict:
    return {"target": target, "today": today, "distance": distance}


def _coverage_rows(cov: dict | None, inside: list[dict]) -> list[dict]:
    if not cov:
        return [_row(f"Coverage {RELEASE_LINE_COVERAGE:g} % of lines, {RELEASE_BRANCH_COVERAGE:g} % of branches",
                     "not measured (no --coverage)", "n/a")]
    c = _summed_coverage([o["coverage"] for o in inside], cov["branch_measured"])
    lines = _need(c["covered_lines"], c["statements"], RELEASE_LINE_COVERAGE)
    branches = _need(c["covered_branches"] or 0, c["branches"] or 0, RELEASE_BRANCH_COVERAGE)
    return [_row(f"Line coverage {RELEASE_LINE_COVERAGE:g} %", _pct(c["line"]), f"{lines:,} statements more to cover"),
            _row(f"Branch coverage {RELEASE_BRANCH_COVERAGE:g} %", _pct(c["branch"]),
                 f"{branches:,} branches more to cover")]


def _maintainability_row(low: list[dict]) -> dict:
    if MAINTAINABILITY_AT_RELEASE == "target":
        distance = f"{len(low)} modules to split or simplify"
    else:
        distance = (f"a warning: each of the {len(low)} needs a stated reason "
                    f"({sum(not m['reason'] for m in low)} without one)")
    return _row(f"No module below maintainability {RELEASE_MAINTAINABILITY_MIN:g}", f"{len(low)} modules below it",
                distance)


def _count_rows(inside: list[dict]) -> list[dict]:
    def every(key: str) -> list:
        return [x for o in inside for x in o[key]]

    def distinct(key: str) -> list:
        out: list = []
        for x in every(key):
            if x not in out:
                out.append(x)
        return out

    functions, long = every("functions_above"), every("modules_above_length")
    wide = [c for c in every("classes_above") if c["cbo"] > RELEASE_CBO_MAX]
    step = sum(f["complexity"] > RELEASE_COMPLEXITY_STEP for f in functions)
    blocks, cycles = distinct("duplicate_blocks"), distinct("import_cycles")
    return [
        _row(f"No function above complexity {CC_THRESHOLD} ({RELEASE_COMPLEXITY_STEP} as the step between)",
             f"{len(functions)} above {CC_THRESHOLD}, {step} above {RELEASE_COMPLEXITY_STEP}",
             f"{len(functions)} functions to split"),
        _maintainability_row(every("modules_below_maintainability")),
        _row(f"No module above {MODULE_LINES_MAX:,} source lines (the module-length rule)",
             f"{len(long)} modules above it", f"{len(long)} modules to split by purpose"),
        _row("No duplicated block", f"{len(blocks)} blocks", f"{len(blocks)} blocks to share"),
        _row("No import cycle", f"{len(cycles)} cycles", f"{len(cycles)} cycles to break"),
        _row(f"No class above coupling {RELEASE_CBO_MAX} (new classes at most {CBO_THRESHOLD})",
             f"{len(wide)} above {RELEASE_CBO_MAX}", f"{len(wide)} classes to split"),
        _row(f"Mutation testing: {RELEASE_MUTATION}", "not measured here: scripts/mutation.py (CONTRIBUTING.md)",
             "n/a"),
    ]


def release_targets(metrics: dict) -> dict:
    """Decision 19's targets over the package but the desktop GUI: today's
    value and the distance to each; per owner, what is still short."""
    owners = {o.name: _owner_work(o, metrics) for o in OWNERS}
    scope = [o.name for o in OWNERS if o.release]
    inside = [owners[name] for name in scope]
    return {"scope": scope, "maintainability_at_release": MAINTAINABILITY_AT_RELEASE,
            "targets": _coverage_rows(metrics["coverage"], inside) + _count_rows(inside), "owners": owners}


# ---- The ratchet -------------------------------------------------------------------------------

BASELINE_KEYS = ("about", "tools", "functions_above_threshold", "classes_above_threshold", "maintainability",
                 "modules_above_length", "imports", "blast_radius", "import_cycles", "duplication", "coverage",
                 "coverage_modules", "exclusions")


def _floor_kept(then: float | None, now: float | None, tolerance: float) -> float | None:
    """The floor to write: the measurement, but the previous floor when the
    measurement is below it by no more than the tolerance (noise, which would
    sink a floor a little at every update); a lower value beyond the tolerance
    is written (the check refused it, and updating says it was meant)."""
    if then is not None and now is not None and 0 < round(then - now, 6) <= tolerance:
        return then
    return now


# A module's coverage floor: (kind, its total, its covered part, what they are).
_FLOOR_KINDS = (("line", "statements", "covered_lines", "statements"),
                ("branch", "branches", "covered_branches", "branches"))


def _shortfall(floor: dict, now: dict, total: str, covered: str) -> float | None:
    """How many of ``now``'s statements (branches) it covers fewer than the
    floor's share of them; None when either has none."""
    if not floor.get(total) or not now.get(total):
        return None
    return (floor[covered] * now[total] - now[covered] * floor[total]) / floor[total]


def _module_floor_kept(then: dict | None, now: dict) -> dict:
    """A module's coverage floor ({statements, covered_lines, branches,
    covered_branches}), each kind kept as _floor_kept keeps a total, in
    statements and branches."""
    out = dict(now)
    for kind, total, covered, _ in _FLOOR_KINDS:
        short = _shortfall(then or {}, now, total, covered)
        if short is not None and 0 < short <= MODULE_COVERAGE_TOLERANCE[kind]:
            out[total], out[covered] = then[total], then[covered]
    return out


def _coverage_floors(cov: dict | None, previous: dict) -> tuple[dict | None, dict]:
    """The total coverage floor and each module's, kept from ``previous``
    when this measurement has no coverage."""
    if not cov:
        return previous.get("coverage"), previous.get("coverage_modules", {})
    then = previous.get("coverage") or {}
    floors = previous.get("coverage_modules", {})
    total = {k: _floor_kept(then.get(k), cov["total"][k], COVERAGE_TOLERANCE) for k in ("line", "branch")}
    modules = {p: _module_floor_kept(floors.get(p), {k: c[k] for k in _COUNTS}) for p, c in cov["modules"].items()}
    return total, modules


def _debts(metrics: dict) -> dict:
    """What the baseline holds above the standard: functions (with their
    owner, none of a done owner), classes, and long modules."""
    package = metrics["scope"]["package"]
    functions = {k: {"complexity": f["complexity"], "owner": f["owner"]} for k, f in metrics["functions"].items()
                 if f["complexity"] > CC_THRESHOLD and not owner_of(f["module"], package).done}
    long = {p: m["lines"] for p, m in metrics["modules"].items()
            if not m.get("excluded") and m["lines"] > MODULE_LINES_MAX}
    return {"functions_above_threshold": functions,
            "classes_above_threshold": {k: c["cbo"] for k, c in metrics["classes"].items() if c["cbo"] > CBO_THRESHOLD},
            "modules_above_length": long}


def _duplication_floor(metrics: dict) -> dict:
    """The duplicated lines in all and per module (the modules that hold any)."""
    per_module = {p: m["duplicated_lines"] for p, m in metrics["modules"].items() if m.get("duplicated_lines")}
    return {**{k: metrics["duplication"][k] for k in ("lines", "duplicated_lines", "ratio")}, "modules": per_module}


def baseline_from(metrics: dict, previous: dict | None = None) -> dict:
    """The numbers the ratchet holds. Coverage is kept from ``previous`` when
    this measurement has none; a floor (maintainability, coverage) the
    measurement is below by no more than its tolerance stays (_floor_kept)."""
    previous = previous or {}
    coverage, coverage_modules = _coverage_floors(metrics["coverage"], previous)
    modules, mi_then = metrics["modules"], previous.get("maintainability", {})
    return {
        "about": "The ratchet's baseline: scripts/quality_metrics.py --update-baseline writes it; "
                 "CONTRIBUTING.md (Code-quality metrics) says when.",
        "tools": metrics["tools"],
        **_debts(metrics),
        "maintainability": {p: _floor_kept(mi_then.get(p), m["maintainability"], MI_TOLERANCE)
                            for p, m in modules.items() if "maintainability" in m},
        "imports": {p: m["imports"] for p, m in modules.items()},
        "blast_radius": {p: m["blast_radius"] for p, m in modules.items()},
        "import_cycles": [c["modules"] for c in metrics["import_cycles"]],
        "duplication": _duplication_floor(metrics),
        "coverage": coverage,
        "coverage_modules": coverage_modules,
        "exclusions": sorted(e["id"] for e in metrics["exclusions"]),
    }


def _complexity_sentence(f: dict, owner: Owner, then: int | None) -> str | None:
    """The regression of one function, or None: at most CC_THRESHOLD, or its
    baseline while its owner has not met its targets."""
    limit = CC_THRESHOLD if owner.done or then is None else max(then, CC_THRESHOLD)
    if f["complexity"] <= limit:
        return None
    where = f"{f['name']} ({f['module']}, line {f['line']})"
    if owner.done:
        return (f"{where} has a cyclomatic complexity of {f['complexity']}; its owner {owner.name} has met its "
                f"targets, so every function of it may have at most {CC_THRESHOLD}: split it.")
    if then is not None:
        return (f"{where} has a cyclomatic complexity of {f['complexity']}, above its baseline of {then} (owned "
                f"by {owner.name}, which brings it to {CC_THRESHOLD}): bring it back to {then} or less.")
    return (f"{where} has a cyclomatic complexity of {f['complexity']} (grade {f['grade']}); a new or changed "
            f"function may have at most {CC_THRESHOLD} (grade B): split it.")


def _check_complexity(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    package, functions = metrics["scope"]["package"], metrics["functions"]
    debt = base.get("functions_above_threshold", {})
    for key, f in functions.items():
        sentence = _complexity_sentence(f, owner_of(f["module"], package), debt.get(key, {}).get("complexity"))
        if sentence:
            bad.append(sentence)
    gone = sorted(set(debt) - set(functions))
    if gone:
        notes.append(f"{len(gone)} function(s) of the baseline's list no longer exist under that name "
                     f"(removed, renamed or moved): {', '.join(gone[:5])}{' ...' if len(gone) > 5 else ''}.")
    better = sum(functions[k]["complexity"] < d["complexity"] for k, d in debt.items() if k in functions)
    if better:
        notes.append(f"{better} function(s) are simpler than the baseline records: --update-baseline locks that in.")


def _check_coupling(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    debt = base.get("classes_above_threshold", {})
    for key, c in metrics["classes"].items():
        if c["cbo"] <= max(debt.get(key, 0), CBO_THRESHOLD):
            continue
        where = f"Class {c['name']} ({c['module']}, line {c['line']})"
        if key in debt:
            bad.append(f"{where} uses {c['cbo']} other classes and modules, more than its baseline of {debt[key]}: "
                       "give part of its work to another class.")
        else:
            bad.append(f"{where} uses {c['cbo']} other classes and modules; a class not in the baseline may use at "
                       f"most {CBO_THRESHOLD}: give part of its work to another class.")


def _switched(found: list[str], enforced: bool, what: str, bad: list[str], notes: list[str]) -> None:
    """A rule's sentences as regressions, or as information only when the rule is not enforced."""
    if enforced:
        bad += found
    else:
        notes += [f"For information ({what} is not enforced): {line}" for line in found]


def _check_maintainability(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    mi_base = base.get("maintainability", {})
    found: list[str] = []
    for path, m in metrics["modules"].items():
        mi = m.get("maintainability")
        if mi is None:
            continue
        if path in mi_base and round(mi_base[path] - mi, 6) > MI_TOLERANCE:
            found.append(f"{path}: maintainability index {mi:.2f}, down from {mi_base[path]:.2f} in the baseline "
                         f"(more than {MI_TOLERANCE} lower): simplify what changed, or move part of the module into "
                         "another.")
        elif path not in mi_base and mi < MI_NEW_MODULE_MIN:
            found.append(f"{path} is new with a maintainability index of {mi:.2f}; a new module needs at least "
                         f"{MI_NEW_MODULE_MIN:g}: split it by purpose or simplify its functions.")
    _switched(found, MAINTAINABILITY_ENFORCED, "maintainability", bad, notes)


def _check_module_length(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    long = base.get("modules_above_length", {})
    found: list[str] = []
    for path, m in metrics["modules"].items():
        if m.get("excluded") or m["lines"] <= max(long.get(path, 0), MODULE_LINES_MAX):
            continue
        if path in long:
            found.append(f"{path} has {m['lines']:,} source lines, {long[path]:,} in the baseline: a module above "
                         f"{MODULE_LINES_MAX:,} may not grow; move what was added, or more, into a module of its own.")
        else:
            found.append(f"{path} has {m['lines']:,} source lines; a module not above {MODULE_LINES_MAX:,} in the "
                         f"baseline (a new one too) may have at most {MODULE_LINES_MAX:,}: split it by purpose.")
    _switched(found, MODULE_LENGTH_ENFORCED, "module length", bad, notes)


def _new_copies(metrics: dict, then: dict) -> list[str]:
    """The blocks with a place in a module that holds more duplicated lines
    than the baseline records, each place with its lines and function."""
    grown = {p for p, m in metrics["modules"].items() if m.get("duplicated_lines", 0) > then.get(p, 0)}
    by_module: dict[str, list[dict]] = defaultdict(list)
    for f in metrics["functions"].values():
        by_module[f["module"]].append(f)

    def place(pl: dict) -> str:
        name = _innermost(by_module[pl["module"]], pl["start"])
        return f"{pl['module']} {pl['start']}-{pl['end']}" + (f" ({name})" if name else "")

    return [f"{b['lines']} lines at " + ", ".join(place(pl) for pl in b["places"])
            for b in metrics["duplication"]["blocks"] if any(pl["module"] in grown for pl in b["places"])]


def _check_duplication(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    d, bd = metrics["duplication"], base.get("duplication")
    if bd and d["duplicated_lines"] > bd["duplicated_lines"]:
        copies = "; ".join(_new_copies(metrics, bd.get("modules", {}))) or "listed in quality/REPORT.md"
        bad.append(f"The duplicated code lines rose from {bd['duplicated_lines']} to {d['duplicated_lines']} "
                   f"({bd['ratio']:.2f} % to {d['ratio']:.2f} % of the code lines): {copies}; share the code "
                   "instead of copying it.")


def _check_fan_out(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    old_imports = base.get("imports", {})
    for path, m in metrics["modules"].items():
        if path in old_imports and m["fan_out"] > len(old_imports[path]):
            added = sorted(set(m["imports"]) - set(old_imports[path]))
            bad.append(f"{path} imports {m['fan_out']} modules of the package, {len(old_imports[path])} in the "
                       f"baseline (new: {', '.join(added)}): do without the new import, or update the baseline "
                       "if the design calls for it.")
    removed = sorted(set(old_imports) - set(metrics["modules"]))
    if removed:
        notes.append(f"{len(removed)} module(s) of the baseline no longer exist: {', '.join(removed[:5])}.")


def _check_blast_radius(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    old_imports, blast = base.get("imports", {}), base.get("blast_radius", {})
    new_edges = sorted(f"{metrics['modules'][p]['name']} -> {t}" for p, m in metrics["modules"].items()
                       for t in set(m["imports"]) - set(old_imports.get(p, [])))
    cause = f" (new imports: {', '.join(new_edges[:6])})" if new_edges else ""
    for path, m in metrics["modules"].items():
        if path in blast and m["blast_radius"] > blast[path]:
            depend = "module depends" if m["blast_radius"] == 1 else "modules depend"
            bad.append(f"{path}: {m['blast_radius']} {depend} on it, {blast[path]} in the baseline{cause}: a change "
                       "to it reaches more modules; do without the new import, or update the baseline if the "
                       "design calls for it.")


def _cycle_sentence(cycle: dict, then: list[set[str]]) -> str | None:
    """The regression of one import cycle, or None when the baseline holds it."""
    now = set(cycle["modules"])
    if any(now <= old for old in then):
        return None
    edges = "; ".join(f"{e['from']} -> {e['to']}{' (in a function)' if e['in_function'] else ''}"
                      for e in cycle["imports"])
    overlap = [old for old in then if now & old]
    if not overlap:
        return (f"A new import cycle of {len(now)} modules ({edges}): one of them imports another that imports it "
                "back; move what both need into a module of its own.")
    nearest = max(overlap, key=lambda old: (len(now & old), sorted(old)))
    return (f"The import cycle of {', '.join(sorted(nearest))} gained {', '.join(sorted(now - nearest))} ({edges}): "
            "do without the import that closes the loop.")


def _check_cycles(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    then = [set(c) for c in base.get("import_cycles", [])]
    bad += [s for s in (_cycle_sentence(c, then) for c in metrics["import_cycles"]) if s]
    now = set().union(*[c["modules"] for c in metrics["import_cycles"]])
    gone = [old for old in then if not old & now]
    if gone:
        notes.append(f"{len(gone)} import cycle(s) of the baseline are gone: --update-baseline locks that in.")


def _check_coverage_total(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    cov, bc = metrics["coverage"], base.get("coverage")
    if not cov:
        notes.append("Coverage not checked: no coverage report given (--coverage coverage.json).")
        return
    for kind in ("line", "branch"):
        now, then = cov["total"][kind], (bc or {}).get(kind)
        if now is not None and then is not None and round(then - now, 6) > COVERAGE_TOLERANCE:
            bad.append(f"Total {kind} coverage fell from {then:.2f} % to {now:.2f} %: test the new code.")


def _floor_sentences(path: str, c: dict, floor: dict) -> list[str]:
    """A module's line and branch coverage against its floor."""
    out = []
    for kind, total, covered, what in _FLOOR_KINDS:
        short = _shortfall(floor, c, total, covered)
        tolerance = MODULE_COVERAGE_TOLERANCE[kind]
        if short is None or short <= tolerance:
            continue
        allowed = f", more than the {tolerance} allowed" if tolerance else ""
        out.append(f"{path}: {kind} coverage {100 * c[covered] / c[total]:.2f} % ({c[covered]} of {c[total]} {what}), "
                   f"down from {100 * floor[covered] / floor[total]:.2f} % in the baseline: {short:.1f} {what} short "
                   f"of its floor{allowed}: test what lost its tests.")
    return out


def _check_coverage_modules(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    cov = metrics["coverage"]
    if not cov:
        return
    floors = base.get("coverage_modules", {})
    for path, c in cov["modules"].items():
        bad += _floor_sentences(path, c, floors.get(path) or {})
    for path, m in metrics["modules"].items():
        if m["has_code"] and path not in cov["modules"] and not _omitted(path, metrics["exclusions"]):
            bad.append(f"{path} is not in the coverage data, and no omit entry of pyproject.toml leaves it out: no "
                       "test imports it; test it (or omit it, with the reason on the entry's line).")


def _changed_coverage_sentences(cc: dict, base: str) -> list[str]:
    out = []
    if cc["lines"] and cc["covered_lines"] * 100 < CHANGED_LINES_MIN * cc["lines"]:
        listed = ", ".join(cc["uncovered_lines"][:12]) + (" ..." if len(cc["uncovered_lines"]) > 12 else "")
        out.append(f"{cc['covered_lines']} of the {cc['lines']} executable lines changed since {base} "
                   f"({cc['line']:.1f} %) ran in the tests, below {CHANGED_LINES_MIN:g} %; not run: {listed} (all in "
                   "quality/REPORT.md): test them.")
    if cc["branches"] and cc["covered_branches"] * 100 < CHANGED_BRANCHES_MIN * cc["branches"]:
        listed = ", ".join(cc["uncovered_branches"][:8]) + (" ..." if len(cc["uncovered_branches"]) > 8 else "")
        out.append(f"{cc['covered_branches']} of the {cc['branches']} branches on lines changed since {base} "
                   f"({cc['branch']:.1f} %) were taken in the tests, below {CHANGED_BRANCHES_MIN:g} %; not taken: "
                   f"{listed}: test both ways out of each decision.")
    return out


def _check_changed_lines(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    changed = metrics.get("changed")
    if changed is None:
        notes.append("Changed code not checked: no git reference given (--base REF); the coverage of the changed "
                     "lines needs --base and --coverage.")
        return
    cc = changed["coverage"]
    if cc is None:
        notes.append(f"The coverage of the lines changed since {changed['base']} not checked: no coverage report "
                     "given (--coverage coverage.json).")
        return
    bad += _changed_coverage_sentences(cc, changed["base"])
    notes += [f"{path} changed, and coverage leaves it out (an omit entry of pyproject.toml)."
              for path in cc["not_in_coverage_data"] if _omitted(path, metrics["exclusions"])]


def _how_to_state(kind: str) -> str:
    if kind.startswith("pragma:"):
        return f"write it as '# {kind} - <the reason>'"
    if kind.startswith("noqa"):
        return f"write it as '# {kind if ':' in kind else 'noqa: <the rule>'} - <the reason>'"
    if kind.endswith(" entry"):
        return "write the reason as a comment on the entry's line, the entry alone on it"
    return "say why in EXCLUDED of scripts/quality_metrics.py"


def _check_exclusions(metrics: dict, base: dict, bad: list[str], notes: list[str]) -> None:
    bad += [f"{e['where']}: {e['kind']} without a reason: {_how_to_state(e['kind'])}."
            for e in metrics["exclusions"] if not e["reason"]]
    now, then = Counter(e["id"] for e in metrics["exclusions"]), Counter(base.get("exclusions", []))
    if now.total() > then.total():
        added = sorted((now - then).elements())
        bad.append(f"{now.total()} exclusions leave code out of a measurement, {then.total()} in the baseline (new: "
                   f"{', '.join(added)}): leave the code in; if the reason holds, update the baseline so the review "
                   "sees it.")


# The rules of the ratchet, in the order the report lists their sentences.
RULE_CHECKS = (_check_complexity, _check_coupling, _check_maintainability, _check_module_length, _check_duplication,
               _check_fan_out, _check_blast_radius, _check_cycles, _check_coverage_total, _check_coverage_modules,
               _check_changed_lines, _check_exclusions)


def check(metrics: dict, base: dict) -> tuple[list[str], list[str]]:
    """(regressions, notes): one plain sentence each."""
    bad: list[str] = []
    notes: list[str] = []
    if base.get("tools") != metrics["tools"]:
        notes.append(f"The baseline was measured with {_tools(base.get('tools', {}))}, this run with "
                     f"{_tools(metrics['tools'])}: maintainability can differ slightly between them.")
    for rule in RULE_CHECKS:
        rule(metrics, base, bad, notes)
    return bad, notes


def _tools(tools: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(tools.items())) or "unknown tools"


# ---- The report ----------------------------------------------------------------------------------

def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f} %"


def _code(text: str) -> str:
    return f"`{text}`"


def _na(value) -> str:
    return "n/a" if value is None else str(value)


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _count(value: int | None) -> str:
    return "n/a" if value is None else f"{value:,}"


def _table(title: str, header: str, rows: list[str]) -> list[str]:
    """A titled Markdown table (the header with its alignment row), nothing when it has no rows."""
    if not rows:
        return []
    names = header.split("|")[1:-1]
    align = "|" + "|".join("---:" if name.strip().startswith("#") else "---" for name in names) + "|"
    return [title, "", header.replace("| # ", "| "), align, *rows, ""]


def _head(metrics: dict, result: tuple[list[str], list[str]] | None) -> list[str]:
    scope = metrics["scope"]
    out = ["# MEEGqc code-quality metrics", "",
           f"Measured by `scripts/quality_metrics.py` over `{scope['package']}/`: {scope['modules']} modules, "
           f"{scope['lines']:,} source lines; complexity, maintainability, duplication and class coupling over "
           f"{scope['measured_modules']} of them. Tools: {_tools(metrics['tools'])}."]
    out += [f"Left out of complexity, maintainability and duplication: `{path}` ({why})."
            for path, why in scope["excluded"].items()]
    out += ["Not measured as product code: `tests/` (measured as tests below), `scripts/` (developer tools), "
            "`plugins/template/` (the skeleton plugin authors copy).", ""]
    if result is None:
        return out
    bad, notes = result
    verdict = (f"**{len(bad)} regression(s)** against `quality/baseline.json`." if bad
               else "No metric is worse than `quality/baseline.json`.")
    return out + ["## The ratchet", "", verdict, ""] + [f"- {line}" for line in bad + notes] + [""]


def _changed_coverage_words(cc: dict | None) -> list[str]:
    if cc is None:
        return ["Coverage of the changed lines: not measured (no `--coverage`)."]
    out = [f"Coverage of the changed lines: {cc['covered_lines']} of {cc['lines']} executable lines "
           f"({_pct(cc['line'])}, at least {CHANGED_LINES_MIN:g} %), {_count(cc['covered_branches'])} of "
           f"{_count(cc['branches'])} branches ({_pct(cc['branch'])}, at least {CHANGED_BRANCHES_MIN:g} %).", ""]
    out += _table("Changed lines the tests did not run:", "| Line |",
                  [f"| {_code(w)} |" for w in cc["uncovered_lines"]])
    out += _table("Branches on changed lines the tests did not take:", "| Branch |",
                  [f"| {_code(w)} |" for w in cc["uncovered_branches"]])
    if cc["not_in_coverage_data"]:
        out.append("Changed, and not in the coverage data: " + ", ".join(_code(p) for p in cc["not_in_coverage_data"])
                   + ".")
    return out


def _changed_section(metrics: dict) -> list[str]:
    ch = metrics["changed"]
    if ch is None:
        return ["## Changed code", "", "Not measured: no git reference given (`--base REF`); the coverage of the "
                "changed lines needs it and `--coverage`.", ""]
    files, funcs, classes = ch["files"], metrics["functions"], metrics["classes"]
    out = ["## Changed code", "",
           f"Against `{ch['base']}` (commit `{ch['commit'][:12]}`): {len(files)} module(s) changed, "
           f"{sum(f['lines'] for f in files.values()):,} lines added or changed, "
           f"{sum(f['new'] for f in files.values())} new; {sum(ch.get('comment_lines', {}).values()):,} more "
           "lines changed only in their comments, not counted as changed code (their code is the "
           "reference's; a pragma or a noqa among them is counted with the exclusions).", ""]
    out += _table("Changed functions:", "| Function | # Complexity | Owner |",
                  [f"| {_code(k)} | {funcs[k]['complexity']} | {funcs[k]['owner']} |" for k in ch["functions"]])
    out += _table("Changed classes:", "| Class | # Coupling (CBO) | Owner |",
                  [f"| {_code(k)} | {classes[k]['cbo']} | {classes[k]['owner']} |" for k in ch["classes"]])
    return out + _changed_coverage_words(ch["coverage"]) + [""]


def _owner_summary(o: dict) -> str:
    if o["done"]:
        state = "Done: every function of it at most 10"
    else:
        state = "Held to the release targets" if o["release"] else "Excepted from the release targets"
    c = o["coverage"]
    cov_words = (f"coverage {_pct(c['line'])} of lines, {_pct(c['branch'])} of branches" if c
                 else "coverage not measured")
    return (f"{state}; {len(o['functions_above'])} functions above {CC_THRESHOLD}, "
            f"{len(o['modules_below_maintainability'])} modules below maintainability "
            f"{RELEASE_MAINTAINABILITY_MIN:g}, {len(o['modules_above_length'])} modules above {MODULE_LINES_MAX:,} "
            f"source lines, {len(o['classes_above'])} classes above coupling {CBO_THRESHOLD}, "
            f"{len(o['duplicate_blocks'])} duplicated blocks, {len(o['import_cycles'])} import cycles; {cov_words}.")


def _owner_section(name: str, o: dict) -> list[str]:
    warn = " (a warning at the release: each needs a stated reason)" if MAINTAINABILITY_AT_RELEASE == "warning" else ""
    out = [f"### {name}: {o['part']}", "", _owner_summary(o), ""]
    return out + _owner_tables(o, warn) + _owner_shared_lines(o)


def _owner_shared_lines(o: dict) -> list[str]:
    places = [", ".join(f"{_code(p['module'])} {p['start']}-{p['end']}" for p in b["places"])
              for b in o["duplicate_blocks"]]
    extras = [f"- Duplicated block: {where}" for where in places]
    extras += [f"- Import cycle: {', '.join(cycle)}" for cycle in o["import_cycles"]]
    return extras + ([""] if extras else [])


def _owner_tables(o: dict, warn: str) -> list[str]:
    out: list[str] = []
    out += _table(f"Functions above complexity {CC_THRESHOLD}:", "| # Complexity | Function | # Line |",
                  [f"| {f['complexity']} | {_code(f['function'])} | {f['line']} |" for f in o["functions_above"]])
    out += _table(f"Modules below maintainability {RELEASE_MAINTAINABILITY_MIN:g}{warn}:",
                  "| # Index | Module | Reason |",
                  [f"| {m['maintainability']:.2f} | {_code(m['module'])} | {m['reason'] or 'none stated'} |"
                   for m in o["modules_below_maintainability"]])
    out += _table(f"Modules above {MODULE_LINES_MAX:,} source lines:", "| # Source lines | Module |",
                  [f"| {m['lines']:,} | {_code(m['module'])} |" for m in o["modules_above_length"]])
    out += _table(f"Classes above coupling {CBO_THRESHOLD} (the release allows {RELEASE_CBO_MAX}):",
                  "| # CBO | Class |", [f"| {c['cbo']} | {_code(c['class'])} |" for c in o["classes_above"]])
    out += _table(f"Modules short of {RELEASE_LINE_COVERAGE:g} % of lines or {RELEASE_BRANCH_COVERAGE:g} % of "
                  "branches:", "| Module | # Line | # Branch | # Statements to cover | # Branches to cover |",
                  [f"| {_code(s['module'])} | {_pct(s['line'])} | {_pct(s['branch'])} | {s['statements_to_cover']} | "
                   f"{s['branches_to_cover']} |" for s in o["coverage_short"]])
    return out


def _release_section(metrics: dict) -> list[str]:
    rel = metrics["release"]
    out = ["## Release targets", "",
           "Decision 19 (MEEGQC_NEXT_ROUND_PLAN M6), measured over the package but the desktop GUI (owner M5, "
           "excepted until M5 deletes it). Not part of the ratchet: the distance still to go, and per owner the "
           "work Q1 and Q2 take on.", "", "| Target | Today | Distance |", "|---|---|---|"]
    out += [f"| {t['target']} | {t['today']} | {t['distance']} |" for t in rel["targets"]] + [""]
    for name, o in rel["owners"].items():
        out += _owner_section(name, o)
    return out


def _summary_section(metrics: dict) -> list[str]:
    s, scope, dup, cov, tests = (metrics[k] for k in ("summary", "scope", "duplication", "coverage", "tests"))
    t = tests["run"]
    tests_value = f"{tests['test_functions']:,} test functions"
    if t:
        tests_value = f"{t['tests']:,} run ({t['passed']:,} passed, {t['skipped']} skipped); " + tests_value
    total = cov["total"] if cov else {"line": None, "branch": None}
    rows = [
        ("Cyclomatic complexity",
         f"mean {s['complexity_mean']} over {s['functions']:,} functions; {s['functions_above_threshold']} above "
         f"{CC_THRESHOLD} (grade C or worse); worst {s['complexity_max']}",
         "Independent paths through a function: each one is a case to understand and to test."),
        ("Maintainability index",
         f"mean {s['maintainability_mean']}; modules by grade A {s['maintainability_grades']['A']}, "
         f"B {s['maintainability_grades']['B']}, C {s['maintainability_grades']['C']}",
         "0 to 100 per module from its size, complexity and comments; below 10 a module is hard to change."),
        ("Duplication ratio",
         f"{dup['ratio']:.2f} % ({dup['duplicated_lines']:,} of {dup['lines']:,} code lines, "
         f"{len(dup['blocks'])} blocks of {dup['min_lines']}+ lines)",
         "Code lines that are copies: a fix made in one copy is missed in the others."),
        ("Module fan-out", f"mean {s['fan_out_mean']}, most {s['fan_out_max']}",
         "Modules of the package a module imports: what it needs to work."),
        ("Blast radius", f"largest {s['blast_radius_max']} of {scope['modules'] - 1} other modules",
         "Modules that depend on a module directly or through others: what a change to it can break."),
        ("Import cycles", f"{s['import_cycles']}",
         "Groups of modules that import each other around a loop: they load, test and change together."),
        ("Class coupling (CBO)",
         f"mean {s['cbo_mean']} over {s['classes']} classes; {s['classes_above_cbo_threshold']} above "
         f"{CBO_THRESHOLD}; most {s['cbo_max']}",
         "Other classes and modules a class uses: what it breaks with."),
        ("Line coverage", _pct(total["line"]) if cov else "not measured", "Statements the tests without data ran."),
        ("Branch coverage", _pct(total["branch"]) if cov else "not measured",
         "Both ways out of every decision taken by the tests."),
        ("Exclusions", f"{s['exclusions']} ({s['exclusions_without_reason']} without a reason)",
         "Code left out of a measurement on purpose, each with its stated reason."),
        ("Tests", tests_value, "Test cases run by the coverage measurement; functions defined in tests/."),
        ("Test-to-code ratio", f"{tests['test_to_code']} ({tests['lines']:,} test lines)",
         "Source lines of tests/ per source line of the package."),
    ]
    return ["## Summary", "", "| Metric | Value | What it means |", "|---|---|---|"] + \
        [f"| {a} | {b} | {c} |" for a, b, c in rows] + [""]


def _complexity_sections(metrics: dict) -> list[str]:
    top = sorted(metrics["functions"].values(), key=lambda f: (-f["complexity"], f["module"], f["line"]))[:15]
    out = _table("## The 15 most complex functions", "| # Complexity | Grade | Function | Module | # Line | Owner |",
                 [f"| {f['complexity']} | {f['grade']} | {_code(f['name'])} | {_code(f['module'])} | {f['line']} | "
                  f"{f['owner']} |" for f in top])
    measured = [(p, m) for p, m in metrics["modules"].items() if "maintainability" in m]
    lowest = sorted(measured, key=lambda x: (x[1]["maintainability"], x[0]))[:10]
    out += _table("## The 10 modules with the lowest maintainability index",
                  "| # Index | Grade | Module | # Lines | # Functions | # Mean complexity | # Worst |",
                  [f"| {m['maintainability']:.2f} | {m['maintainability_grade']} | {_code(p)} | {m['lines']:,} | "
                   f"{m['functions']} | {_num(m['complexity_mean'])} | {_na(m['complexity_max'])} |"
                   for p, m in lowest])
    return out


def _duplication_section(metrics: dict) -> list[str]:
    dup = metrics["duplication"]
    measured = [(p, m) for p, m in metrics["modules"].items() if m.get("duplicated_lines")]
    hot = sorted(measured, key=lambda x: (-x[1]["duplicated_lines"], x[0]))[:10]
    rows = [f"| {_code(p)} | {m['duplicated_lines']:,} | {100 * m['duplicated_lines'] / m['code_lines']:.1f} % |"
            for p, m in hot]
    blocks = [f"| {b['lines']} | {len(b['places'])} | "
              + "<br>".join(f"{_code(p['module'])} {p['start']}-{p['end']}" for p in b["places"]) + " |"
              for b in dup["blocks"][:15]]
    return ["## Duplication hotspots", "", "Modules with the most duplicated code lines:", "",
            "| Module | Duplicated lines | Share of its code lines |", "|---|---:|---:|", *rows, "",
            f"The 15 largest duplicated blocks (lines repeated, by lines x extra copies; {len(dup['blocks'])} in all, "
            "every one in quality/metrics.json):", "", "| Lines | Copies | Places |", "|---:|---:|---|", *blocks, ""]


def _coupling_section(metrics: dict) -> list[str]:
    mods, classes = metrics["modules"], metrics["classes"]
    widest = sorted(mods.items(), key=lambda x: (-x[1]["blast_radius"], x[0]))[:10]
    out = ["## Coupling", "", "The 10 modules with the largest blast radius:", "",
           "| Module | Blast radius | Share of the other modules | Share of their lines | Fan-in | Fan-out | "
           "Instability |", "|---|---:|---:|---:|---:|---:|---:|"]
    out += [f"| {_code(p)} | {m['blast_radius']} | {m['blast_share']:.1f} % | {m['blast_lines_share']:.1f} % | "
            f"{m['fan_in']} | {m['fan_out']} | {_num(m['instability'])} |" for p, m in widest]
    coupled = sorted(classes.values(), key=lambda c: (-c["cbo"], c["module"], c["line"]))[:10]
    out += ["", "The 10 most coupled classes:", "", "| CBO | Class | Module | Line | Of which in the package |",
            "|---:|---|---|---:|---:|"]
    out += [f"| {c['cbo']} | {_code(c['name'])} | {_code(c['module'])} | {c['line']} | "
            f"{sum(not x.startswith('external ') for x in c['couples'])} |" for c in coupled]
    if metrics["import_cycles"]:
        out += ["", "Import cycles (an import made inside a function runs when the function is called, "
                "which is how a cycle is kept from failing at import):", ""]
        out += [f"- {len(c['modules'])} modules: " + "; ".join(
            f"{e['from']} -> {e['to']}{' (in a function)' if e['in_function'] else ''}" for e in c["imports"])
            for c in metrics["import_cycles"]]
    return out + [""]


def _coverage_section(metrics: dict) -> list[str]:
    cov = metrics["coverage"]
    if not cov:
        return ["## Coverage", "", "Not measured: pass `--coverage coverage.json` (CONTRIBUTING.md says how to make "
                "it).", ""]
    tc = cov["total"]
    out = ["## Coverage", "", "Measured on the tests without data and the GUI tests, as CI runs them; the tests with "
           "real recordings need the fixture bundle and are not part of it. The floors of quality/baseline.json are "
           "the measurement of the machine that wrote it; CI measures on Linux, so a floor measured on another "
           "system is checked on the Linux testbench before its first push.", "",
           "| Package | Statements | Line | Branches | Branch |", "|---|---:|---:|---:|---:|"]
    out += [f"| {_code(name)} | {c['statements']:,} | {_pct(c['line'])} | {_count(c['branches'])} | "
            f"{_pct(c['branch'])} |"
            for name, c in cov["packages"].items()]
    out.append(f"| **total** | {tc['statements']:,} | {_pct(tc['line'])} | {_count(tc['branches'])} | "
               f"{_pct(tc['branch'])} |")
    low = sorted(((p, c) for p, c in cov["modules"].items() if c["statements"] >= 20),
                 key=lambda x: (x[1]["line"], -x[1]["statements"], x[0]))[:10]
    out += ["", "The 10 least covered modules (of 20 statements or more):", "",
            "| Module | Statements | Line | Branch |", "|---|---:|---:|---:|"]
    out += [f"| {_code(p)} | {c['statements']:,} | {_pct(c['line'])} | {_pct(c['branch'])} |" for p, c in low]
    missing = sorted(set(metrics["modules"]) - set(cov["modules"]))
    if missing:
        out += ["", "Not in the coverage data (left out by `[tool.coverage.run] omit`, or never imported): "
                + ", ".join(_code(p) for p in missing) + "."]
    return out + [""]


def _exclusions_section(metrics: dict) -> list[str]:
    return ["## Exclusions", "", "Code left out of a measurement on purpose (the ratchet counts them; each states its "
            "reason):", "", "| Kind | Where | Reason |", "|---|---|---|"] + \
        [f"| {e['kind']} | {_code(e['where'])} | {e['reason'] or '**none stated**'} |" for e in metrics["exclusions"]] \
        + [""]


def _tests_section(metrics: dict) -> list[str]:
    tests = metrics["tests"]
    out = ["## Tests", "", "| Tier | Files | Test functions |", "|---|---:|---:|"]
    out += [f"| {tier} | {t['files']} | {t['test_functions']:,} |" for tier, t in tests["tiers"].items()]
    r = tests["run"]
    if r:
        out += ["", f"Run by the coverage measurement: {r['tests']:,} test cases, {r['passed']:,} passed, "
                f"{r['skipped']} skipped, {r['failures']} failed, {r['errors']} errors."]
    return out + [""]


def _modules_section(metrics: dict) -> list[str]:
    cov = (metrics["coverage"] or {}).get("modules", {})
    out = ["## Every module", "",
           "| Module | Owner | Lines | Mean CC | Worst CC | MI | Duplicated | Fan-in | Fan-out | Blast radius | "
           "Line cov. | Branch cov. |", "|---|:-:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p, m in metrics["modules"].items():
        c = cov.get(p, {})
        out.append(f"| {_code(p)} | {m['owner']} | {m['lines']:,} | {_num(m.get('complexity_mean'))} | "
                   f"{_na(m.get('complexity_max'))} | {_num(m.get('maintainability'))} | "
                   f"{_na(m.get('duplicated_lines'))} | {m['fan_in']} | {m['fan_out']} | {m['blast_radius']} | "
                   f"{_pct(c.get('line'))} | {_pct(c.get('branch'))} |")
    return out


def render_report(metrics: dict, result: tuple[list[str], list[str]] | None = None) -> str:
    sections = (_changed_section, _summary_section, _complexity_sections, _duplication_section, _coupling_section,
                _coverage_section, _exclusions_section, _release_section, _tests_section, _modules_section)
    out = _head(metrics, result)
    for section in sections:
        out += section(metrics)
    return "\n".join(out + ["", "## The ratchet's rules", "", RULES, ""])


# ---- Command line --------------------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--coverage", type=Path, help="coverage.py JSON report (coverage json) of this tree")
    parser.add_argument("--junit", type=Path, nargs="*", default=[], help="pytest JUnit XML files")
    parser.add_argument("--base", help="git reference the changed code is measured against (git diff REF of the "
                                       "working tree, plus the files of the package git does not track)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 when a metric is worse than the baseline")
    mode.add_argument("--update-baseline", action="store_true", help="write the baseline from this measurement")
    parser.add_argument("--out", type=Path, default=ROOT / "quality", help="folder of metrics.json and REPORT.md")
    parser.add_argument("--baseline", type=Path, default=ROOT / "quality" / "baseline.json")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--package", default=PACKAGE, help=argparse.SUPPRESS)
    return parser


def _read_baseline(parser: argparse.ArgumentParser, path: Path) -> dict:
    """The baseline --check compares with, refused with a sentence when missing or written by an older script."""
    if not path.is_file():
        parser.error(f"no baseline at {path}: write it with --update-baseline")
    baseline = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in BASELINE_KEYS if k not in baseline]
    if missing:
        parser.error(f"the baseline {path} has no {', '.join(missing)}: it was written by an older script; write it "
                     "again with --update-baseline")
    return baseline


def _write_baseline(path: Path, metrics: dict) -> None:
    previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline_from(metrics, previous), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote the baseline {path}.")


def _verdict(result: tuple[list[str], list[str]]) -> int:
    bad, notes = result
    for line in notes:
        print(f"Note: {line}")
    for line in bad:
        print(f"Regression: {line}")
    print(f"{len(bad)} regression(s) against the baseline." if bad else "No metric is worse than the baseline.")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.coverage and not args.coverage.is_file():
        parser.error(f"no coverage report at {args.coverage}: make it with 'coverage json -o {args.coverage}'")
    baseline = _read_baseline(parser, args.baseline) if args.check else None
    try:
        metrics = measure(args.root.resolve(), args.package, EXCLUDED if args.package == PACKAGE else {},
                          args.coverage, args.junit, base=args.base)
    except GitError as exc:
        parser.error(str(exc))
    result = check(metrics, baseline) if baseline is not None else None
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out / "REPORT.md").write_text(render_report(metrics, result), encoding="utf-8")
    print(f"Wrote {args.out / 'metrics.json'} and {args.out / 'REPORT.md'}.")
    if args.update_baseline:
        _write_baseline(args.baseline, metrics)
    return _verdict(result) if result is not None else 0


if __name__ == "__main__":
    sys.exit(main())
