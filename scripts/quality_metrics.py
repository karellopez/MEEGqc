#!/usr/bin/env python
"""MEEGqc's code-quality metrics, and the ratchet that holds them.

    python scripts/quality_metrics.py [--coverage coverage.json] [--junit FILE ...]
        [--check | --update-baseline] [--out quality] [--baseline quality/baseline.json]

Reads the SOURCE of ``meg_qc/`` (it never imports MEEGqc) and writes
``quality/metrics.json`` (every number) and ``quality/REPORT.md`` (a summary
and the top lists). The same tree with the same inputs gives the same files:
nothing in them is a clock. CONTRIBUTING.md ("Code-quality metrics") says what
each metric means and when to update the baseline.

What is measured, over every module of ``meg_qc/`` except EXCLUDED:

* Cyclomatic complexity (radon): per function and method, nested functions
  and the methods of nested classes included, each with radon's grade (A 1-5,
  B 6-10, C 11-20, D 21-30, E 31-40, F 41 and more); per module the worst and
  the mean.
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
* Tests: test functions in ``tests/`` per tier (unit, gui, realdata), the
  test cases run when ``--junit`` names pytest JUnit files, and the
  test-to-code ratio (source lines of ``tests/`` over those of ``meg_qc/``).

``--check`` compares with ``quality/baseline.json`` and exits 1 with a
sentence per regression: the ratchet (RULES below). ``--update-baseline``
writes the baseline from this measurement.
"""

import argparse
import ast
import io
import json
import re
import sys
import tokenize
import xml.etree.ElementTree as ET
from collections import defaultdict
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

# ---- Thresholds and the ratchet ---------------------------------------------------------
# Cyclomatic complexity: the top of radon's grade B, McCabe's own limit of 10.
CC_THRESHOLD = 10
# Maintainability index: a module may lose at most this much against the baseline.
# Python 3.12 to 3.14 give the same values; 3.11 (another tokenizer) at most 0.4 apart.
MI_TOLERANCE = 1.0
# A module not in the baseline: at least radon's grade B.
MI_NEW_MODULE_MIN = 10.0
# Coupling between objects: the most a class not in the baseline may use (today six
# GUI classes use more; the median class uses 4).
CBO_THRESHOLD = 20
# Coverage, in percentage points (two runs of the same tree differed by 0.04 point
# of branch coverage).
COVERAGE_TOLERANCE = 0.1
# The smallest duplicated block: at 4 and 6 lines, the smallest blocks found in meg_qc
# are coincidences (one template line repeated, the keyword arguments plotly calls share).
DUPLICATE_MIN_LINES = 8

RULES = f"""\
* A function's cyclomatic complexity may not rise above max(its baseline, {CC_THRESHOLD}); a
  function not in the baseline (new, renamed, or within {CC_THRESHOLD} before) may have at
  most {CC_THRESHOLD} (grade B).
* A module's maintainability index may not fall more than {MI_TOLERANCE} below its baseline; a
  new module needs at least {MI_NEW_MODULE_MIN:g} (grade B).
* The duplication ratio may not rise while the number of duplicated lines rises.
* A module's fan-out (the modules of {PACKAGE} it imports) and its blast radius may not grow.
* A class's coupling (CBO) may not rise above max(its baseline, {CBO_THRESHOLD}).
* Total line and branch coverage may not fall more than {COVERAGE_TOLERANCE} percentage point
  below the baseline."""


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


def _unique(items: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Name repeated in a module (a property's setter, a redefinition): #2, #3 by line."""
    seen: dict[str, int] = defaultdict(int)
    out = []
    for name, line, value in sorted(items, key=lambda i: (i[1], i[0])):
        seen[name] += 1
        out.append((name if seen[name] == 1 else f"{name}#{seen[name]}", line, value))
    return out


# ---- Cyclomatic complexity and maintainability --------------------------------------------

def function_complexities(source: str, tree: ast.Module | None = None) -> list[tuple[str, int, int]]:
    """(qualified name, line, complexity) of every function and method.

    radon reports a nested function only inside its parent and a class
    defined inside a function not at all: both are walked here."""
    found: list[tuple[str, int, int]] = []

    def add_function(fn: Function, prefix: str) -> None:
        name = prefix + fn.name
        found.append((name, fn.lineno, fn.complexity))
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
    tree = tree or ast.parse(source)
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


def complexity_metrics(modules: list[Module]) -> tuple[dict, dict]:
    functions: dict[str, dict] = {}
    per_module: dict[str, dict] = {}
    for mod in modules:
        if mod.excluded:
            continue
        found = function_complexities(mod.source, mod.tree)
        for name, line, cc in found:
            functions[f"{mod.path}::{name}"] = {"module": mod.path, "name": name, "line": line,
                                                "complexity": cc, "grade": cc_rank(cc)}
        values = [cc for _, _, cc in found]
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
        found = [(q, cls.lineno, _class_couples(cls, spaces[mod.name], spaces, package, mod.name, q))
                 for q, cls in _class_nodes(mod.tree)]
        for key, line, couples in _unique(found):
            out[f"{mod.path}::{key}"] = {"module": mod.path, "name": key, "line": line,
                                          "cbo": len(couples), "couples": couples}
    return out


# ---- Coverage and tests --------------------------------------------------------------------------

def coverage_metrics(report: Path, root: Path, package: str) -> dict:
    """Line and branch coverage from a coverage.py JSON report (``coverage json``)."""
    data = json.loads(report.read_text(encoding="utf-8"))
    branches = bool(data.get("meta", {}).get("branch_coverage"))
    files = {}
    for name, entry in data["files"].items():
        p = Path(name)
        if p.is_absolute():
            try:
                p = p.relative_to(root)
            except ValueError:
                continue
        path = p.as_posix()
        if not path.startswith(package + "/"):
            continue
        s = entry["summary"]
        files[path] = _coverage_counts(s["num_statements"], s["covered_lines"],
                                       s.get("num_branches", 0), s.get("covered_branches", 0), branches)
    packages: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for path, c in files.items():
        acc = packages[".".join(Path(path).parent.parts)]
        for i, k in enumerate(("statements", "covered_lines", "branches", "covered_branches")):
            acc[i] += c[k] or 0
    t = data["totals"]
    return {
        "branch_measured": branches,
        "total": _coverage_counts(t["num_statements"], t["covered_lines"], t.get("num_branches", 0),
                                  t.get("covered_branches", 0), branches),
        "packages": {name: _coverage_counts(*acc, branches) for name, acc in sorted(packages.items())},
        "modules": dict(sorted(files.items())),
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


# ---- Measuring everything ----------------------------------------------------------------------

def _round(value: float) -> float:
    return round(value + 0.0, 2)


def measure(root: Path = ROOT, package: str = PACKAGE, excluded: dict[str, str] | None = None,
            coverage: Path | None = None, junit: list[Path] | None = None,
            min_lines: int = DUPLICATE_MIN_LINES) -> dict:
    excluded = EXCLUDED if excluded is None else excluded
    modules = discover(root, package, excluded)
    functions, per_module = complexity_metrics(modules)
    graph = coupling(modules, package)
    classes = class_coupling(modules, package)
    dup = duplication(modules, min_lines)
    measured = [m for m in modules if not m.excluded]
    code_total = sum(m.lines for m in modules)
    table = {}
    for mod in modules:
        row = {"name": mod.name, "lines": mod.lines}
        if mod.excluded:
            row["excluded"] = mod.excluded
        row.update(per_module.get(mod.path, {}))
        row.update(dup["modules"].get(mod.path, {}))
        row.update({k: v for k, v in graph["modules"][mod.path].items() if k != "name"})
        table[mod.path] = row
    cov = coverage_metrics(coverage, root, package) if coverage else None
    values = [f["complexity"] for f in functions.values()]
    grades = {g: sum(1 for f in functions.values() if f["grade"] == g) for g in "ABCDEF"}
    indexes = [per_module[m.path]["maintainability"] for m in measured]
    return {
        "about": "Written by scripts/quality_metrics.py; CONTRIBUTING.md says what each number means.",
        "tools": {"python": f"{sys.version_info.major}.{sys.version_info.minor}", "radon": radon.__version__},
        "scope": {
            "package": package,
            "modules": len(modules),
            "measured_modules": len(measured),
            "excluded": {m.path: m.excluded for m in modules if m.excluded},
            "lines": code_total,
        },
        "settings": {"complexity_threshold": CC_THRESHOLD, "maintainability_tolerance": MI_TOLERANCE,
                     "maintainability_new_module_min": MI_NEW_MODULE_MIN, "cbo_threshold": CBO_THRESHOLD,
                     "coverage_tolerance": COVERAGE_TOLERANCE, "duplicate_min_lines": min_lines},
        "summary": {
            "functions": len(values),
            "complexity_mean": _round(sum(values) / len(values)) if values else None,
            "complexity_max": max(values) if values else None,
            "complexity_grades": grades,
            "functions_above_threshold": sum(1 for v in values if v > CC_THRESHOLD),
            "maintainability_mean": _round(sum(indexes) / len(indexes)) if indexes else None,
            "maintainability_grades": {g: sum(1 for m in measured
                                              if per_module[m.path]["maintainability_grade"] == g) for g in "ABC"},
            "duplication_ratio": dup["ratio"],
            "duplicated_lines": dup["duplicated_lines"],
            "duplicate_blocks": len(dup["blocks"]),
            "fan_out_mean": _round(sum(r["fan_out"] for r in graph["modules"].values()) / len(modules))
            if modules else None,
            "fan_out_max": max((r["fan_out"] for r in graph["modules"].values()), default=None),
            "blast_radius_max": max((r["blast_radius"] for r in graph["modules"].values()), default=None),
            "import_cycles": len(graph["cycles"]),
            "classes": len(classes),
            "cbo_mean": _round(sum(c["cbo"] for c in classes.values()) / len(classes)) if classes else None,
            "cbo_max": max((c["cbo"] for c in classes.values()), default=None),
            "classes_above_cbo_threshold": sum(1 for c in classes.values() if c["cbo"] > CBO_THRESHOLD),
        },
        "modules": table,
        "functions": dict(sorted(functions.items())),
        "classes": dict(sorted(classes.items())),
        "duplication": {k: v for k, v in dup.items() if k != "modules"},
        "import_cycles": graph["cycles"],
        "coverage": cov,
        "tests": test_metrics(root, junit or [], code_total),
    }


# ---- The ratchet -------------------------------------------------------------------------------

def baseline_from(metrics: dict, previous: dict | None = None) -> dict:
    """The numbers the ratchet holds. Coverage is kept from ``previous`` when
    this measurement has none."""
    cov = metrics["coverage"]
    coverage = ({"line": cov["total"]["line"], "branch": cov["total"]["branch"]} if cov
                else (previous or {}).get("coverage"))
    modules = metrics["modules"]
    return {
        "about": "The ratchet's baseline: scripts/quality_metrics.py --update-baseline writes it; "
                 "CONTRIBUTING.md (Code-quality metrics) says when.",
        "tools": metrics["tools"],
        "functions_above_threshold": {k: f["complexity"] for k, f in metrics["functions"].items()
                                      if f["complexity"] > CC_THRESHOLD},
        "classes_above_threshold": {k: c["cbo"] for k, c in metrics["classes"].items()
                                    if c["cbo"] > CBO_THRESHOLD},
        "maintainability": {p: m["maintainability"] for p, m in modules.items() if "maintainability" in m},
        "imports": {p: m["imports"] for p, m in modules.items()},
        "blast_radius": {p: m["blast_radius"] for p, m in modules.items()},
        "duplication": {"lines": metrics["duplication"]["lines"],
                        "duplicated_lines": metrics["duplication"]["duplicated_lines"],
                        "ratio": metrics["duplication"]["ratio"]},
        "coverage": coverage,
    }


def check(metrics: dict, base: dict) -> tuple[list[str], list[str]]:
    """(regressions, notes): one plain sentence each."""
    bad: list[str] = []
    notes: list[str] = []
    if base.get("tools") != metrics["tools"]:
        notes.append(f"The baseline was measured with {_tools(base.get('tools', {}))}, this run with "
                     f"{_tools(metrics['tools'])}: maintainability can differ slightly between them.")

    debt = base.get("functions_above_threshold", {})
    for key, f in metrics["functions"].items():
        limit = max(debt.get(key, 0), CC_THRESHOLD)
        if f["complexity"] > limit:
            where = f"{f['name']} ({f['module']}, line {f['line']})"
            if key in debt:
                bad.append(f"{where} has a cyclomatic complexity of {f['complexity']}, above its baseline of "
                           f"{debt[key]}: bring it back to {debt[key]} or less.")
            else:
                bad.append(f"{where} has a cyclomatic complexity of {f['complexity']} (grade {f['grade']}); a "
                           f"function not in the baseline may have at most {CC_THRESHOLD} (grade B): split it.")
    gone = sorted(set(debt) - set(metrics["functions"]))
    if gone:
        notes.append(f"{len(gone)} function(s) of the baseline's list no longer exist under that name "
                     f"(removed, renamed or moved): {', '.join(gone[:5])}{' ...' if len(gone) > 5 else ''}.")
    better = [k for k, cc in debt.items() if k in metrics["functions"] and metrics["functions"][k]["complexity"] < cc]
    if better:
        notes.append(f"{len(better)} function(s) are simpler than the baseline records: --update-baseline "
                     "locks that in.")

    cbo_debt = base.get("classes_above_threshold", {})
    for key, c in metrics["classes"].items():
        limit = max(cbo_debt.get(key, 0), CBO_THRESHOLD)
        if c["cbo"] > limit:
            where = f"Class {c['name']} ({c['module']}, line {c['line']})"
            if key in cbo_debt:
                bad.append(f"{where} uses {c['cbo']} other classes and modules, more than its baseline of "
                           f"{cbo_debt[key]}: give part of its work to another class.")
            else:
                bad.append(f"{where} uses {c['cbo']} other classes and modules; a class not in the baseline may "
                           f"use at most {CBO_THRESHOLD}: give part of its work to another class.")

    mi_base = base.get("maintainability", {})
    for path, m in metrics["modules"].items():
        if "maintainability" not in m:
            continue
        if path in mi_base:
            if round(mi_base[path] - m["maintainability"], 6) > MI_TOLERANCE:
                bad.append(f"{path}: maintainability index {m['maintainability']:.2f}, down from "
                           f"{mi_base[path]:.2f} in the baseline (more than {MI_TOLERANCE} lower): simplify what "
                           "changed, or move part of the module into another.")
        elif m["maintainability"] < MI_NEW_MODULE_MIN:
            bad.append(f"{path} is new with a maintainability index of {m['maintainability']:.2f} (grade "
                       f"{m['maintainability_grade']}); a new module needs at least {MI_NEW_MODULE_MIN:g}: "
                       "split it or simplify its functions.")

    d, bd = metrics["duplication"], base.get("duplication")
    if bd and d["duplicated_lines"] > bd["duplicated_lines"] \
            and d["duplicated_lines"] * bd["lines"] > bd["duplicated_lines"] * d["lines"]:
        bad.append(f"The duplication ratio rose from {bd['ratio']:.2f} % to {d['ratio']:.2f} % "
                   f"({bd['duplicated_lines']} to {d['duplicated_lines']} duplicated lines): the blocks are "
                   "listed in quality/REPORT.md; share the code instead of copying it.")

    old_imports = base.get("imports", {})
    for path, m in metrics["modules"].items():
        if path not in old_imports:
            continue
        added = sorted(set(m["imports"]) - set(old_imports[path]))
        if m["fan_out"] > len(old_imports[path]):
            bad.append(f"{path} imports {m['fan_out']} modules of the package, {len(old_imports[path])} in the "
                       f"baseline (new: {', '.join(added)}): do without the new import, or update the baseline "
                       "if the design calls for it.")
    new_edges = sorted(f"{metrics['modules'][p]['name']} -> {t}" for p, m in metrics["modules"].items()
                       for t in set(m["imports"]) - set(old_imports.get(p, [])))
    blast = base.get("blast_radius", {})
    for path, m in metrics["modules"].items():
        if path in blast and m["blast_radius"] > blast[path]:
            cause = f" (new imports: {', '.join(new_edges[:6])})" if new_edges else ""
            depend = "module depends" if m["blast_radius"] == 1 else "modules depend"
            bad.append(f"{path}: {m['blast_radius']} {depend} on it, {blast[path]} in the baseline{cause}: a change "
                       "to it reaches more modules; do without the new import, or update the baseline if the "
                       "design calls for it.")
    removed = sorted(set(old_imports) - set(metrics["modules"]))
    if removed:
        notes.append(f"{len(removed)} module(s) of the baseline no longer exist: {', '.join(removed[:5])}.")

    cov, bc = metrics["coverage"], base.get("coverage")
    if not cov:
        notes.append("Coverage not checked: no coverage report given (--coverage coverage.json).")
    elif bc:
        for kind in ("line", "branch"):
            now, then = cov["total"][kind], bc.get(kind)
            if now is not None and then is not None and round(then - now, 6) > COVERAGE_TOLERANCE:
                bad.append(f"Total {kind} coverage fell from {then:.2f} % to {now:.2f} %: test the new code.")
    return bad, notes


def _tools(tools: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(tools.items())) or "unknown tools"


# ---- The report ----------------------------------------------------------------------------------

def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f} %"


def _code(text: str) -> str:
    return f"`{text}`"


def render_report(metrics: dict, result: tuple[list[str], list[str]] | None = None) -> str:
    s, scope = metrics["summary"], metrics["scope"]
    mods, funcs, classes = metrics["modules"], metrics["functions"], metrics["classes"]
    dup, cov, tests = metrics["duplication"], metrics["coverage"], metrics["tests"]
    out = ["# MEEGqc code-quality metrics", ""]
    out.append(f"Measured by `scripts/quality_metrics.py` over `{scope['package']}/`: {scope['modules']} modules, "
               f"{scope['lines']:,} source lines; complexity, maintainability, duplication and class coupling over "
               f"{scope['measured_modules']} of them. Tools: {_tools(metrics['tools'])}.")
    for path, why in scope["excluded"].items():
        out.append(f"Left out of complexity, maintainability and duplication: `{path}` ({why}).")
    out.append("Not measured as product code: `tests/` (measured as tests below), `scripts/` (developer tools), "
               "`plugins/template/` (the skeleton plugin authors copy).")
    out.append("")
    if result is not None:
        bad, notes = result
        out += ["## The ratchet", ""]
        out.append(f"**{len(bad)} regression(s)** against `quality/baseline.json`." if bad
                   else "No metric is worse than `quality/baseline.json`.")
        out.append("")
        out += [f"- {line}" for line in bad + notes]
        out.append("")
    t = tests["run"]
    tests_value = (f"{t['tests']:,} run ({t['passed']:,} passed, {t['skipped']} skipped); "
                   f"{tests['test_functions']:,} test functions" if t
                   else f"{tests['test_functions']:,} test functions")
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
        ("Module fan-out",
         f"mean {s['fan_out_mean']}, most {s['fan_out_max']}",
         "Modules of the package a module imports: what it needs to work."),
        ("Blast radius",
         f"largest {s['blast_radius_max']} of {scope['modules'] - 1} other modules",
         "Modules that depend on a module directly or through others: what a change to it can break."),
        ("Import cycles", f"{s['import_cycles']}",
         "Groups of modules that import each other around a loop: they load, test and change together."),
        ("Class coupling (CBO)",
         f"mean {s['cbo_mean']} over {s['classes']} classes; {s['classes_above_cbo_threshold']} above "
         f"{CBO_THRESHOLD}; most {s['cbo_max']}",
         "Other classes and modules a class uses: what it breaks with."),
        ("Line coverage", _pct(cov["total"]["line"]) if cov else "not measured",
         "Statements the tests without data ran."),
        ("Branch coverage", _pct(cov["total"]["branch"]) if cov else "not measured",
         "Both ways out of every decision taken by the tests."),
        ("Tests", tests_value, "Test cases run by the coverage measurement; functions defined in tests/."),
        ("Test-to-code ratio", f"{tests['test_to_code']} ({tests['lines']:,} test lines)",
         "Source lines of tests/ per source line of the package."),
    ]
    out += ["## Summary", "", "| Metric | Value | What it means |", "|---|---|---|"]
    out += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    out.append("")

    out += ["## The 15 most complex functions", "", "| Complexity | Grade | Function | Module | Line |",
            "|---:|:-:|---|---|---:|"]
    top = sorted(funcs.values(), key=lambda f: (-f["complexity"], f["module"], f["line"]))[:15]
    out += [f"| {f['complexity']} | {f['grade']} | {_code(f['name'])} | {_code(f['module'])} | {f['line']} |"
            for f in top]
    out.append("")

    measured = [(p, m) for p, m in mods.items() if "maintainability" in m]
    out += ["## The 10 modules with the lowest maintainability index", "",
            "| Index | Grade | Module | Lines | Functions | Mean complexity | Worst |", "|---:|:-:|---|---:|---:|---:|---:|"]
    for p, m in sorted(measured, key=lambda x: (x[1]["maintainability"], x[0]))[:10]:
        out.append(f"| {m['maintainability']:.2f} | {m['maintainability_grade']} | {_code(p)} | {m['lines']:,} | "
                   f"{m['functions']} | {_num(m['complexity_mean'])} | {_na(m['complexity_max'])} |")
    out.append("")

    out += ["## Duplication hotspots", "", "Modules with the most duplicated code lines:", "",
            "| Module | Duplicated lines | Share of its code lines |", "|---|---:|---:|"]
    hot = sorted(((p, m) for p, m in measured if m.get("duplicated_lines")),
                 key=lambda x: (-x[1]["duplicated_lines"], x[0]))[:10]
    for p, m in hot:
        share = 100 * m["duplicated_lines"] / m["code_lines"]
        out.append(f"| {_code(p)} | {m['duplicated_lines']:,} | {share:.1f} % |")
    out += ["", f"The 15 largest duplicated blocks (lines repeated, by lines x extra copies; {len(dup['blocks'])} "
            "in all, every one in quality/metrics.json):", "",
            "| Lines | Copies | Places |", "|---:|---:|---|"]
    for b in dup["blocks"][:15]:
        places = "<br>".join(f"{_code(p['module'])} {p['start']}-{p['end']}" for p in b["places"])
        out.append(f"| {b['lines']} | {len(b['places'])} | {places} |")
    out.append("")

    out += ["## Coupling", "", "The 10 modules with the largest blast radius:", "",
            "| Module | Blast radius | Share of the other modules | Share of their lines | Fan-in | Fan-out | "
            "Instability |", "|---|---:|---:|---:|---:|---:|---:|"]
    for p, m in sorted(mods.items(), key=lambda x: (-x[1]["blast_radius"], x[0]))[:10]:
        inst = "n/a" if m["instability"] is None else f"{m['instability']:.2f}"
        out.append(f"| {_code(p)} | {m['blast_radius']} | {m['blast_share']:.1f} % | {m['blast_lines_share']:.1f} % | "
                   f"{m['fan_in']} | {m['fan_out']} | {inst} |")
    out += ["", "The 10 most coupled classes:", "", "| CBO | Class | Module | Line | Of which in the package |",
            "|---:|---|---|---:|---:|"]
    for c in sorted(classes.values(), key=lambda c: (-c["cbo"], c["module"], c["line"]))[:10]:
        own = sum(1 for x in c["couples"] if not x.startswith("external "))
        out.append(f"| {c['cbo']} | {_code(c['name'])} | {_code(c['module'])} | {c['line']} | {own} |")
    if metrics["import_cycles"]:
        out += ["", "Import cycles (an import made inside a function runs when the function is called, "
                "which is how a cycle is kept from failing at import):", ""]
        for cycle in metrics["import_cycles"]:
            edges = "; ".join(f"{e['from']} -> {e['to']}{' (in a function)' if e['in_function'] else ''}"
                              for e in cycle["imports"])
            out.append(f"- {len(cycle['modules'])} modules: {edges}")
    out.append("")

    out += ["## Coverage", ""]
    if not cov:
        out += ["Not measured: pass `--coverage coverage.json` (CONTRIBUTING.md says how to make it).", ""]
    else:
        out += ["Measured on the tests without data and the GUI tests, as CI runs them; the tests with real "
                "recordings need the fixture bundle and are not part of it.", "",
                "| Package | Statements | Line | Branches | Branch |", "|---|---:|---:|---:|---:|"]
        for name, c in cov["packages"].items():
            out.append(f"| {_code(name)} | {c['statements']:,} | {_pct(c['line'])} | {_count(c['branches'])} | "
                       f"{_pct(c['branch'])} |")
        tc = cov["total"]
        out.append(f"| **total** | {tc['statements']:,} | {_pct(tc['line'])} | {_count(tc['branches'])} | "
                   f"{_pct(tc['branch'])} |")
        out += ["", "The 10 least covered modules (of 20 statements or more):", "",
                "| Module | Statements | Line | Branch |", "|---|---:|---:|---:|"]
        low = sorted(((p, c) for p, c in cov["modules"].items() if c["statements"] >= 20),
                     key=lambda x: (x[1]["line"], -x[1]["statements"], x[0]))[:10]
        out += [f"| {_code(p)} | {c['statements']:,} | {_pct(c['line'])} | {_pct(c['branch'])} |" for p, c in low]
        missing = sorted(set(mods) - set(cov["modules"]))
        if missing:
            out += ["", "Not in the coverage data (left out by `[tool.coverage.run] omit`, or never imported): "
                    + ", ".join(_code(p) for p in missing) + "."]
        out.append("")

    out += ["## Tests", "", "| Tier | Files | Test functions |", "|---|---:|---:|"]
    for tier, t in tests["tiers"].items():
        out.append(f"| {tier} | {t['files']} | {t['test_functions']:,} |")
    if tests["run"]:
        r = tests["run"]
        out += ["", f"Run by the coverage measurement: {r['tests']:,} test cases, {r['passed']:,} passed, "
                f"{r['skipped']} skipped, {r['failures']} failed, {r['errors']} errors."]
    out.append("")

    out += ["## Every module", "",
            "| Module | Lines | Mean CC | Worst CC | MI | Duplicated | Fan-in | Fan-out | Blast radius | Line cov. |"
            " Branch cov. |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p, m in mods.items():
        c = cov["modules"].get(p) if cov else None
        out.append(f"| {_code(p)} | {m['lines']:,} | {_num(m.get('complexity_mean'))} | {_na(m.get('complexity_max'))} | "
                   f"{_num(m.get('maintainability'))} | {_na(m.get('duplicated_lines'))} | {m['fan_in']} | "
                   f"{m['fan_out']} | {m['blast_radius']} | {_pct(c['line']) if c else 'n/a'} | "
                   f"{_pct(c['branch']) if c else 'n/a'} |")
    out += ["", "## The ratchet's rules", "", RULES, ""]
    return "\n".join(out)


def _na(value) -> str:
    return "n/a" if value is None else str(value)


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _count(value: int | None) -> str:
    return "n/a" if value is None else f"{value:,}"


# ---- Command line --------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--coverage", type=Path, help="coverage.py JSON report (coverage json)")
    parser.add_argument("--junit", type=Path, nargs="*", default=[], help="pytest JUnit XML files")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 when a metric is worse than the baseline")
    mode.add_argument("--update-baseline", action="store_true", help="write the baseline from this measurement")
    parser.add_argument("--out", type=Path, default=ROOT / "quality", help="folder of metrics.json and REPORT.md")
    parser.add_argument("--baseline", type=Path, default=ROOT / "quality" / "baseline.json")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--package", default=PACKAGE, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.coverage and not args.coverage.is_file():
        parser.error(f"no coverage report at {args.coverage}: make it with 'coverage json -o {args.coverage}'")
    metrics = measure(args.root.resolve(), args.package,
                      EXCLUDED if args.package == PACKAGE else {}, args.coverage, args.junit)
    result = None
    if args.check:
        if not args.baseline.is_file():
            parser.error(f"no baseline at {args.baseline}: write it with --update-baseline")
        result = check(metrics, json.loads(args.baseline.read_text(encoding="utf-8")))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out / "REPORT.md").write_text(render_report(metrics, result), encoding="utf-8")
    print(f"Wrote {args.out / 'metrics.json'} and {args.out / 'REPORT.md'}.")
    if args.update_baseline:
        previous = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.is_file() else None
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(baseline_from(metrics, previous), indent=1, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
        print(f"Wrote the baseline {args.baseline}.")
    if result is not None:
        bad, notes = result
        for line in notes:
            print(f"Note: {line}")
        for line in bad:
            print(f"Regression: {line}")
        print(f"{len(bad)} regression(s) against the baseline." if bad else "No metric is worse than the baseline.")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
