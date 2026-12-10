"""scripts/quality_metrics.py on small synthetic packages: complexity,
duplication, the import graph and blast radius, class coupling, coverage, the
owners, the changed code (in small git repositories), the exclusions, the
release targets, and the ratchet's decisions (the real measurement is the CI
job in quality.yml)."""

import dataclasses
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("quality_metrics", REPO / "scripts" / "quality_metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


qm = _script()


def _write(base: Path, files: dict) -> Path:
    for rel, text in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return base


def _measure(root: Path, **kwargs) -> dict:
    return qm.measure(root, "pkg", {}, **kwargs)


def _branchy(name: str, n: int) -> str:
    """A function of complexity n + 1 (no line in common with another)."""
    body = "".join(f"    if x == {i}:\n        return '{name}{i}'\n" for i in range(n))
    return f"def {name}(x):\n{body}    return '{name}'\n"


def _about(bad: list[str], words: str) -> list[str]:
    """The regressions of one metric (a change of complexity also moves the
    maintainability index: a real side effect, checked where it is the point)."""
    return [b for b in bad if words in b]


BLOCK = """\
    total = 0
    for i in range(x):
        total += i * 2
        total -= i // 3
        total ^= i << 1
        print(total, i)
    seen.add(total)
    seen.discard(x)
    return total
"""


# ---- Complexity and maintainability ---------------------------------------------------------

def test_complexity_counts_every_decision_and_grades_it(tmp_path):
    root = _write(tmp_path, {"pkg/a.py": """
        def decide(a, b):
            if a and b:
                return 1
            elif a:
                return 2
            for item in b:
                if item:
                    break
            return 0
        """, "pkg/b.py": _branchy("big", 10)})
    m = _measure(root)
    decide = m["functions"]["pkg/a.py::decide"]
    assert (decide["complexity"], decide["grade"], decide["line"]) == (6, "B", 1)
    assert m["functions"]["pkg/b.py::big"]["complexity"] == 11
    assert m["functions"]["pkg/b.py::big"]["grade"] == "C"
    assert m["summary"]["functions_above_threshold"] == 1


def test_nested_functions_and_classes_are_measured_on_their_own(tmp_path):
    root = _write(tmp_path, {"pkg/a.py": """
        def outer(x):
            def inner(y):
                if y:
                    return 1
                if y > 2:
                    return 2
                return 0
            return inner(x)

        class Outer:
            class Inner:
                def method(self, a):
                    if a:
                        return 1
                    return 0

        def factory():
            class Made:
                def run(self, a):
                    if a:
                        return 1
                    return 0
            return Made
        """})
    functions = _measure(root)["functions"]
    assert functions["pkg/a.py::outer"]["complexity"] == 1      # radon leaves its closure out
    assert functions["pkg/a.py::outer.inner"]["complexity"] == 3
    assert functions["pkg/a.py::Outer.Inner.method"]["complexity"] == 2
    assert functions["pkg/a.py::factory.Made.run"]["complexity"] == 2


def test_a_name_used_twice_in_a_module_is_numbered_by_line(tmp_path):
    root = _write(tmp_path, {"pkg/a.py": """
        class K:
            @property
            def value(self):
                return 1

            @value.setter
            def value(self, v):
                if v:
                    pass
        """})
    functions = _measure(root)["functions"]
    assert functions["pkg/a.py::K.value"]["complexity"] == 1
    assert functions["pkg/a.py::K.value#2"]["complexity"] == 2


def test_per_module_worst_mean_and_maintainability(tmp_path):
    root = _write(tmp_path, {"pkg/a.py": "def one():\n    return 1\n\n\n" + _branchy("five", 4)})
    row = _measure(root)["modules"]["pkg/a.py"]
    assert (row["functions"], row["complexity_max"], row["complexity_mean"]) == (2, 5, 3.0)
    assert 0 <= row["maintainability"] <= 100 and row["maintainability_grade"] == "A"


def test_an_excluded_module_is_left_out_of_code_metrics_but_not_of_the_graph(tmp_path):
    root = _write(tmp_path, {"pkg/a.py": "from pkg import vendored\n", "pkg/vendored.py": _branchy("big", 30)})
    m = qm.measure(root, "pkg", {"pkg/vendored.py": "third-party"})
    assert "pkg/vendored.py::big" not in m["functions"]
    assert m["modules"]["pkg/vendored.py"]["excluded"] == "third-party"
    assert "maintainability" not in m["modules"]["pkg/vendored.py"]
    assert m["modules"]["pkg/vendored.py"]["fan_in"] == 1
    assert m["scope"]["excluded"] == {"pkg/vendored.py": "third-party"}


# ---- Duplication ------------------------------------------------------------------------------

def _dup(tmp_path, files, min_lines=8):
    root = _write(tmp_path, files)
    return qm.measure(root, "pkg", {}, min_lines=min_lines)["duplication"]


def test_what_a_code_line_is():
    source = textwrap.dedent('''\
        """Module docstring."""
        import os
        from sys import (
            argv,
        )


        def f(a,
              b):
            """Docstring
            of two lines."""
            x  =  {"k": "#000"}   # a comment
            return (
                x
            )
        ''')
    assert qm.code_lines(source) == [(12, 'x = {"k": "#000"}'), (13, "return ("), (14, "x")]


def test_a_block_copied_inside_one_file_is_found(tmp_path):
    # What pylint's similarity checker misses: it compares files pairwise.
    d = _dup(tmp_path, {"pkg/a.py": "def a(x, seen):\n" + BLOCK + "\n\ndef b(x, seen):\n" + BLOCK})
    assert d["duplicated_lines"] == 18 and d["lines"] == 18 and d["ratio"] == 100.0
    [block] = d["blocks"]
    assert block["lines"] == 9
    assert [(p["module"], p["start"], p["end"]) for p in block["places"]] == [("pkg/a.py", 2, 10), ("pkg/a.py", 14, 22)]


def test_a_block_copied_into_another_file_is_found(tmp_path):
    d = _dup(tmp_path, {"pkg/a.py": "def a(x, seen):\n" + BLOCK + "\n\nUNIQUE_A = 1\n",
                        "pkg/b.py": "def b(x, seen):\n" + BLOCK})
    assert d["duplicated_lines"] == 18 and d["lines"] == 19
    assert d["ratio"] == round(100 * 18 / 19, 2)
    assert {p["module"] for p in d["blocks"][0]["places"]} == {"pkg/a.py", "pkg/b.py"}


def test_comments_docstrings_imports_signatures_and_layout_do_not_count(tmp_path):
    other = BLOCK.replace("total += i * 2", "total  +=  i*2  # same code").replace("    ", "        ")
    d = _dup(tmp_path, {
        "pkg/a.py": 'import os\nimport sys\n\n\ndef a(x, seen):\n    """One thing."""\n' + BLOCK,
        "pkg/b.py": "import os\nimport sys\n\n\ndef b(x, seen, extra=None):\n    # a comment\n"
                    "    if True:\n" + other.replace("total  +=  i*2", "total += i * 2"),
    })
    assert d["duplicated_lines"] == 18
    # The normalized text keeps symbols: "i*2" is not "i * 2".
    d2 = _dup(tmp_path / "2", {"pkg/a.py": "def a(x, seen):\n" + BLOCK,
                              "pkg/b.py": "def b(x, seen):\n" + BLOCK.replace("i * 2", "i*2")})
    assert d2["duplicated_lines"] == 0


def test_a_hash_inside_a_string_is_not_a_comment(tmp_path):
    css = 'CSS = """\n' + "".join(f"td{i} {{ color: #d5e3f3; width: {i}px; }}\n" for i in range(9)) + '"""\n'
    d = _dup(tmp_path, {"pkg/a.py": css, "pkg/b.py": css.replace("#d5e3f3", "#d3e2f2")})
    assert d["duplicated_lines"] == 0
    d2 = _dup(tmp_path / "2", {"pkg/a.py": css, "pkg/b.py": css})
    assert d2["duplicated_lines"] == 20


def test_blocks_shorter_than_the_minimum_and_repeated_lines_are_no_copies(tmp_path):
    short = "".join(f"    value_{i} = compute({i})\n" for i in range(7))
    d = _dup(tmp_path, {"pkg/a.py": "def a():\n" + short + "\n\ndef b():\n" + short})
    assert d["duplicated_lines"] == 0
    d = _dup(tmp_path / "2", {"pkg/a.py": "def a(items):\n" + "    items.append(None)\n" * 30})
    assert d["duplicated_lines"] == 0 and d["blocks"] == []
    d = _dup(tmp_path / "3", {"pkg/a.py": "def a():\n" + short + "\n\ndef b():\n" + short}, min_lines=7)
    assert d["duplicated_lines"] == 14


def test_a_block_repeated_back_to_back_counts_every_copy(tmp_path):
    body = "".join(f"    x{i} = f({i})\n" for i in range(8))
    d = _dup(tmp_path, {"pkg/a.py": "def a(f):\n" + body * 3})
    assert d["duplicated_lines"] == 24
    [block] = [b for b in d["blocks"] if b["lines"] == 8]
    assert [p["start"] for p in block["places"]] == [2, 10, 18]


# ---- Import graph, coupling, blast radius --------------------------------------------------------

GRAPH = {
    "pkg/__init__.py": "from pkg.core import helper\n",
    "pkg/core.py": "import os\n\n\ndef helper():\n    return os.sep\n",
    "pkg/util.py": "from . import core\nfrom .core import helper\n",
    "pkg/sub/__init__.py": "",
    "pkg/sub/deep.py": "from .. import util\nimport pkg.sub.leaf\nimport numpy as np\n",
    "pkg/sub/leaf.py": "def later():\n    from pkg import core\n    return core\n",
    # a folder without __init__.py (a namespace package): its modules count
    "pkg/space/mod.py": "from pkg.sub import deep\nfrom pkg import helper\nfrom pkg.space import mod\n",
    "pkg/lonely.py": "from pkg.core import *\n",
}


def test_the_import_graph_reads_every_kind_of_import(tmp_path):
    mods = _measure(_write(tmp_path, GRAPH))["modules"]
    imports = {p: m["imports"] for p, m in mods.items()}
    assert imports == {
        "pkg/__init__.py": ["pkg.core"],
        "pkg/core.py": [],
        "pkg/lonely.py": ["pkg.core"],                       # from x import *
        "pkg/space/mod.py": ["pkg", "pkg.sub.deep"],          # helper is a name of pkg; itself left out
        "pkg/sub/__init__.py": [],
        "pkg/sub/deep.py": ["pkg.sub.leaf", "pkg.util"],      # relative, two levels; import a.b.c
        "pkg/sub/leaf.py": ["pkg.core"],                      # inside a function
        "pkg/util.py": ["pkg.core"],                          # from . import core
    }
    assert mods["pkg/sub/leaf.py"]["imports_in_functions"] == ["pkg.core"]
    assert mods["pkg/util.py"]["imports_in_functions"] == []
    assert mods["pkg/core.py"]["external"] == ["os"] and mods["pkg/sub/deep.py"]["external"] == ["numpy"]


def test_fan_in_fan_out_instability_and_blast_radius(tmp_path):
    mods = _measure(_write(tmp_path, GRAPH))["modules"]
    core = mods["pkg/core.py"]
    # core <- __init__, util, leaf, lonely; util <- deep; leaf <- deep; deep <- space.mod; pkg <- space.mod
    assert (core["fan_in"], core["fan_out"], core["instability"]) == (4, 0, 0.0)
    assert core["blast_radius"] == 6 and core["blast_share"] == round(100 * 6 / 7, 2)
    deep = mods["pkg/sub/deep.py"]
    assert (deep["fan_in"], deep["fan_out"], deep["instability"], deep["blast_radius"]) == (1, 2, 0.67, 1)
    assert mods["pkg/space/mod.py"]["blast_radius"] == 0
    assert mods["pkg/sub/__init__.py"]["instability"] is None


def test_import_cycles_are_found_with_the_imports_that_close_them(tmp_path):
    root = _write(tmp_path, {"pkg/a.py": "import pkg.b\n", "pkg/b.py": "def f():\n    import pkg.a\n",
                             "pkg/c.py": "import pkg.a\n"})
    m = _measure(root)
    assert m["import_cycles"] == [{"modules": ["pkg.a", "pkg.b"], "imports": [
        {"from": "pkg.a", "to": "pkg.b", "in_function": False},
        {"from": "pkg.b", "to": "pkg.a", "in_function": True}]}]
    assert m["modules"]["pkg/a.py"]["blast_radius"] == 2   # b, and c through a's importers


# ---- Class coupling ---------------------------------------------------------------------------------

def test_class_coupling_counts_other_classes_and_modules(tmp_path):
    root = _write(tmp_path, {
        "pkg/__init__.py": "from pkg.models import Model\n",
        "pkg/models.py": "class Model:\n    pass\n\n\ndef build():\n    return Model()\n",
        "pkg/tools.py": "def tool():\n    return 1\n",
        "pkg/view.py": """
            import numpy as np
            import pyqtgraph as pg
            import pkg.tools
            from PyQt6.QtWidgets import QFrame, QLabel, QWidget
            from pkg import Model
            from pkg.models import build


            class Helper:
                pass


            class View(QWidget):
                class Nested(QFrame):
                    pass

                def __init__(self):
                    super().__init__()
                    self.label = QLabel()
                    self.plot = pg.PlotWidget()
                    self.data = np.zeros(3) + np.ones(3)
                    self.model = Model()
                    self.other = build()
                    self.helper = Helper()
                    self.value = pkg.tools.tool()
                    self.copy = View()
                    self.n = len(str(1))
            """,
    })
    classes = _measure(root)["classes"]
    view = classes["pkg/view.py::View"]
    assert view["couples"] == [
        "class pkg.models.Model",                   # re-exported by pkg, resolved to where it is
        "class pkg.view.Helper",                    # another class of the same module
        "external PyQt6.QtWidgets.QLabel",
        "external PyQt6.QtWidgets.QWidget",
        "external numpy",                           # a function of another package: its module
        "external pyqtgraph.PlotWidget",            # a CapWords name: a class of its own
        "module pkg.models",                        # a function of the package: its module
        "module pkg.tools",                         # import a.b chain resolved to the module
    ]
    assert view["cbo"] == 8
    assert classes["pkg/view.py::View.Nested"]["couples"] == ["external PyQt6.QtWidgets.QFrame"]
    assert classes["pkg/view.py::Helper"]["cbo"] == 0


# ---- Coverage and tests --------------------------------------------------------------------------------

def _coverage_json(path: Path, files: dict, branches: bool = True) -> Path:
    """A coverage.py JSON report: per file (statements, covered, branches, covered branches), or a dict of the
    lines and branches (executed, missing, executed_branches, missing_branches) its summary is counted from."""
    def summary(st, cov, br, cbr):
        return {"num_statements": st, "covered_lines": cov, "num_branches": br, "covered_branches": cbr}

    entries = {}
    for name, v in files.items():
        if isinstance(v, dict):
            ex, mi = v.get("executed", []), v.get("missing", [])
            exb, mib = v.get("executed_branches", []), v.get("missing_branches", [])
            entries[name] = {"executed_lines": ex, "missing_lines": mi, "executed_branches": exb,
                             "missing_branches": mib,
                             "summary": summary(len(ex) + len(mi), len(ex), len(exb) + len(mib), len(exb))}
        else:
            entries[name] = {"summary": summary(*v)}
    totals = [sum(e["summary"][k] for e in entries.values())
              for k in ("num_statements", "covered_lines", "num_branches", "covered_branches")]
    data = {"meta": {"branch_coverage": branches}, "files": entries, "totals": summary(*totals)}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_line_and_branch_coverage_per_module_package_and_total(tmp_path):
    root = _write(tmp_path, {"pkg/a.py": "A = 1\n", "pkg/c.py": "C = 1\n", "pkg/sub/b.py": "B = 1\n"})
    report = _coverage_json(tmp_path / "coverage.json", {"pkg/a.py": (10, 5, 4, 1), "pkg/c.py": (10, 10, 0, 0),
                                                         "pkg/sub/b.py": (30, 30, 4, 4), "elsewhere/c.py": (5, 0, 0, 0)})
    cov = _measure(root, coverage=report)["coverage"]
    assert cov["modules"]["pkg/a.py"]["line"] == 50.0 and cov["modules"]["pkg/a.py"]["branch"] == 25.0
    assert cov["packages"] == {
        "pkg": {"statements": 20, "covered_lines": 15, "line": 75.0, "branches": 4, "covered_branches": 1,
                "branch": 25.0},
        "pkg.sub": {"statements": 30, "covered_lines": 30, "line": 100.0, "branches": 4, "covered_branches": 4,
                    "branch": 100.0}}
    assert "elsewhere/c.py" not in cov["modules"]
    assert cov["total"]["statements"] == 55   # coverage's own total, as its report prints it


def test_test_counts_junit_and_the_test_to_code_ratio(tmp_path):
    root = _write(tmp_path, {
        "pkg/a.py": "A = 1\nB = 2\n",
        "tests/test_a.py": "def test_one():\n    pass\n\n\nclass TestThing:\n    def test_two(self):\n"
                           "        pass\n\n    def helper(self):\n        pass\n\n\ndef helper():\n    pass\n",
        "tests/gui/test_window.py": "def test_window():\n    pass\n",
        "tests/fixtures/data.py": "X = 1\n",
    })
    junit = tmp_path / "junit.xml"
    junit.write_text('<testsuites><testsuite name="pytest" tests="5" failures="0" errors="0" skipped="1"/>'
                     '</testsuites>', encoding="utf-8")
    tests = _measure(root, junit=[junit, junit])["tests"]
    assert tests["tiers"]["unit"] == {"files": 1, "test_functions": 2}
    assert tests["tiers"]["gui"] == {"files": 1, "test_functions": 1}
    assert tests["tiers"]["realdata"] == {"files": 0, "test_functions": 0}
    assert tests["run"] == {"tests": 10, "failures": 0, "errors": 0, "skipped": 2, "passed": 8}
    assert tests["lines"] == 12 and tests["code_lines"] == 2 and tests["test_to_code"] == 6.0


# ---- Owners ----------------------------------------------------------------------------------------------

def test_every_module_has_one_owner():
    assert [qm.owner_of(p, "pkg").name for p in ("pkg/calculation/a.py", "pkg/calculation/metrics/b.py",
                                                 "pkg/miscellaneous/GUI/w.py", "pkg/miscellaneous/x.py",
                                                 "pkg/plotting/p.py", "pkg/__init__.py")] == \
        ["Q1", "Q1", "M5", "Q2", "Q2", "Q2"]
    assert qm.owner_of("meg_qc/calculation/eeg_reference.py").name == "Q1"
    assert [o.name for o in qm.OWNERS if o.release] == ["Q1", "Q2"]
    assert [o.name for o in qm.OWNERS if o.done] == ["Q1"]   # Q2 has not met its targets yet


def test_functions_classes_and_modules_carry_their_owner(tmp_path):
    root = _write(tmp_path, {"pkg/calculation/c.py": "class K:\n    pass\n", "pkg/miscellaneous/GUI/g.py": "G = 1\n"})
    m = _measure(root)
    assert m["classes"]["pkg/calculation/c.py::K"]["owner"] == "Q1"
    assert (m["modules"]["pkg/miscellaneous/GUI/g.py"]["owner"], m["modules"]["pkg/calculation/c.py"]["owner"]) == \
        ("M5", "Q1")


# ---- The ratchet ---------------------------------------------------------------------------------------

def _ratchet(tmp_path, before: dict, after: dict, coverage=(None, None)):
    """Measure ``before``, make it the baseline, change the tree to ``after``, check."""
    root = tmp_path / "tree"
    _write(root, before)
    base = qm.baseline_from(qm.measure(root, "pkg", {}, coverage=coverage[0]))
    for rel, text in after.items():
        if text is None:
            (root / rel).unlink()
    _write(root, {k: v for k, v in after.items() if v is not None})
    return qm.check(qm.measure(root, "pkg", {}, coverage=coverage[1]), base)


NO_BASE = "Changed code not checked: no git reference given (--base REF); the coverage of the changed lines " \
          "needs --base and --coverage."


def test_the_ratchet_passes_an_unchanged_tree(tmp_path):
    bad, notes = _ratchet(tmp_path, GRAPH | {"pkg/big.py": _branchy("big", 15)}, {})
    assert bad == []
    assert notes == ["Coverage not checked: no coverage report given (--coverage coverage.json).", NO_BASE]


def test_complexity_may_not_rise_above_its_baseline_or_the_threshold(tmp_path):
    def tree(legacy, fine):
        return {"pkg/a.py": _branchy("legacy", legacy) + "\n\n" + _branchy("fine", fine)}
    before = tree(15, 5)
    bad, _ = _ratchet(tmp_path / "1", before, tree(15, 9))
    assert _about(bad, "complexity") == []                    # up to the threshold (10)
    bad, _ = _ratchet(tmp_path / "2", before, tree(15, 10))
    [only] = _about(bad, "complexity")
    assert only.startswith("fine (pkg/a.py, line 35) has a cyclomatic complexity of 11 (grade C)") \
        and "at most 10" in only
    bad, _ = _ratchet(tmp_path / "3", before, tree(16, 5))     # a function of the baseline, changed, rising
    [only] = _about(bad, "complexity")
    assert only == ("legacy (pkg/a.py, line 1) has a cyclomatic complexity of 17, above its baseline of 16 (owned "
                    "by Q2, which brings it to 10): bring it back to 16 or less.")
    bad, notes = _ratchet(tmp_path / "4", before, tree(12, 5))
    assert bad == [] and any("simpler than the baseline" in n for n in notes)
    bad, _ = _ratchet(tmp_path / "5", before, {"pkg/b.py": _branchy("new", 10)})   # a new function of 11
    assert bad == ["new (pkg/b.py, line 1) has a cyclomatic complexity of 11 (grade C); a new or changed function "
                   "may have at most 10 (grade B): split it."]
    bad, _ = _ratchet(tmp_path / "6", before, {"pkg/b.py": _branchy("new", 9)})    # 10: allowed
    assert bad == []


def test_the_baseline_records_the_owner_of_each_function_above_the_threshold(tmp_path, monkeypatch):
    # Every owner at work (an owner marked done records none: the next test).
    monkeypatch.setattr(qm, "OWNERS", tuple(dataclasses.replace(o, done=False) for o in qm.OWNERS))
    root = _write(tmp_path, {"pkg/calculation/c.py": _branchy("calc", 15), "pkg/miscellaneous/GUI/g.py":
                             _branchy("gui", 12), "pkg/x.py": _branchy("rest", 11) + "\n\n" + _branchy("small", 3)})
    debt = qm.baseline_from(_measure(root))["functions_above_threshold"]
    assert debt == {"pkg/calculation/c.py::calc": {"complexity": 16, "owner": "Q1"},
                    "pkg/miscellaneous/GUI/g.py::gui": {"complexity": 13, "owner": "M5"},
                    "pkg/x.py::rest": {"complexity": 12, "owner": "Q2"}}


def test_an_owner_marked_done_may_have_no_function_above_the_threshold(tmp_path, monkeypatch):
    tree = {"pkg/calculation/c.py": _branchy("calc", 15), "pkg/x.py": _branchy("rest", 15)}
    root = _write(tmp_path, tree)
    base = qm.baseline_from(_measure(root))                    # Q1's function recorded while Q1 is at work
    done = tuple(dataclasses.replace(o, done=o.name == "Q1") for o in qm.OWNERS)
    monkeypatch.setattr(qm, "OWNERS", done)
    bad, _ = qm.check(_measure(root), base)
    assert bad == ["calc (pkg/calculation/c.py, line 1) has a cyclomatic complexity of 16; its owner Q1 has met its "
                   "targets, so every function of it may have at most 10: split it."]
    assert list(qm.baseline_from(_measure(root))["functions_above_threshold"]) == ["pkg/x.py::rest"]


def test_maintainability_may_not_fall_more_than_the_tolerance(tmp_path, monkeypatch):
    monkeypatch.setattr(qm, "MAINTAINABILITY_ENFORCED", True)        # the rule, as it reads when enforced
    module = "\n\n".join(_branchy(f"g{i}", 4) for i in range(10))
    bigger = module + "\n\n" + "\n\n".join(_branchy(f"h{i}", 9) for i in range(12))
    bad, _ = _ratchet(tmp_path / "1", {"pkg/a.py": module}, {"pkg/a.py": bigger})
    [only] = bad
    assert re.fullmatch(r"pkg/a\.py: maintainability index \d+\.\d\d, down from \d+\.\d\d in the baseline "
                        r"\(more than 1\.0 lower\): simplify what changed, or move part of the module into "
                        r"another\.", only)
    bad, _ = _ratchet(tmp_path / "2", {"pkg/a.py": module}, {"pkg/a.py": module + "\n\nX = 1\n"})
    assert bad == []                                          # a little lower: within the tolerance


def test_a_new_module_needs_a_maintainability_index_of_20(tmp_path, monkeypatch):
    monkeypatch.setattr(qm, "MAINTAINABILITY_ENFORCED", True)        # the rule, as it reads when enforced

    def module(n):
        return "\n\n".join(_branchy(f"k{i}", 3) for i in range(n))
    low, fine = (_measure(_write(tmp_path / str(n), {"pkg/b.py": module(n)}))["modules"]["pkg/b.py"]["maintainability"]
                 for n in (23, 22))
    assert 19 <= low < 20 <= fine                              # 19.25 (radon's grade A all the same) and 20.24
    bad, _ = _ratchet(tmp_path / "1", {"pkg/a.py": "A = 1\n"}, {"pkg/b.py": module(23)})
    assert bad == [f"pkg/b.py is new with a maintainability index of {low:.2f}; a new module needs at least 20: "
                   "split it by purpose or simplify its functions."]
    bad, _ = _ratchet(tmp_path / "2", {"pkg/a.py": "A = 1\n"}, {"pkg/b.py": module(22)})
    assert bad == []


def test_the_maintainability_rules_are_information_only(tmp_path):
    assert qm.MAINTAINABILITY_ENFORCED is False                                # the user's decision, 2026-12-10
    module = "\n\n".join(_branchy(f"k{i}", 3) for i in range(23))           # a new module of 19.25
    bad, notes = _ratchet(tmp_path / "1", {"pkg/a.py": "A = 1\n"}, {"pkg/b.py": module})
    assert bad == []
    assert [n for n in notes if "maintainability" in n] == [
        "For information (maintainability is not enforced): pkg/b.py is new with a maintainability index of 19.25; "
        "a new module needs at least 20: split it by purpose or simplify its functions."]
    smaller = "\n\n".join(_branchy(f"g{i}", 4) for i in range(10))
    bigger = smaller + "\n\n" + "\n\n".join(_branchy(f"h{i}", 9) for i in range(12))
    bad, notes = _ratchet(tmp_path / "2", {"pkg/a.py": smaller}, {"pkg/a.py": bigger})
    assert bad == [] and any(n.startswith("For information (maintainability is not enforced): pkg/a.py: "
                                          "maintainability index") for n in notes)


def _lines(n: int, name: str = "V") -> str:
    """A module of ``n`` source lines."""
    return "".join(f"{name}{i} = {i}\n" for i in range(n))


def test_a_module_may_have_1000_source_lines_and_one_above_may_not_grow(tmp_path, monkeypatch):
    assert _measure(_write(tmp_path / "count", {"pkg/a.py": _lines(1001)}))["modules"]["pkg/a.py"]["lines"] == 1001
    before = {"pkg/long.py": _lines(1200), "pkg/short.py": _lines(900)}
    bad, _ = _ratchet(tmp_path / "1", before, {"pkg/new.py": _lines(1000)})
    assert _about(bad, "source lines") == []
    bad, _ = _ratchet(tmp_path / "2", before, {"pkg/new.py": _lines(1001)})
    assert _about(bad, "source lines") == ["pkg/new.py has 1,001 source lines; a module not above 1,000 in the "
                                           "baseline (a new one too) may have at most 1,000: split it by purpose."]
    bad, _ = _ratchet(tmp_path / "3", before, {"pkg/short.py": _lines(1001)})   # grown past 1,000
    assert len(_about(bad, "pkg/short.py has 1,001 source lines")) == 1
    bad, _ = _ratchet(tmp_path / "4", before, {"pkg/long.py": _lines(1201)})
    assert _about(bad, "source lines") == ["pkg/long.py has 1,201 source lines, 1,200 in the baseline: a module "
                                           "above 1,000 may not grow; move what was added, or more, into a module of "
                                           "its own."]
    bad, _ = _ratchet(tmp_path / "5", before, {"pkg/long.py": _lines(1100)})    # shorter: fine
    assert _about(bad, "source lines") == []
    assert qm.baseline_from(_measure(_write(tmp_path / "b", before)))["modules_above_length"] == {"pkg/long.py": 1200}
    monkeypatch.setattr(qm, "MODULE_LENGTH_ENFORCED", False)
    bad, notes = _ratchet(tmp_path / "6", before, {"pkg/long.py": _lines(1201)})
    assert _about(bad, "source lines") == [] and any(n.startswith("For information (module length is not enforced): "
                                                                  "pkg/long.py has 1,201") for n in notes)


def test_duplicated_lines_may_not_rise_and_a_moved_block_is_no_new_copy(tmp_path):
    before = {"pkg/a.py": "def a(x, seen):\n" + BLOCK + "".join(f"\n\nU{i} = {i}\n" for i in range(20))}
    bad, _ = _ratchet(tmp_path / "1", before, {"pkg/b.py": "def b(x, seen):\n" + BLOCK})
    assert bad == ["The duplicated code lines rose from 0 to 18 (0.00 % to 47.37 % of the code lines): 9 lines at "
                   "pkg/a.py 2-10 (a), pkg/b.py 2-10 (b); share the code instead of copying it."]
    copies = {"pkg/a.py": before["pkg/a.py"], "pkg/b.py": "def b(x, seen):\n" + BLOCK}
    # Deleting code that was no copy raises the ratio, but adds no duplicated line.
    bad, _ = _ratchet(tmp_path / "2", copies, {"pkg/a.py": "def a(x, seen):\n" + BLOCK})
    assert bad == []
    # A copy moved to another module (and the function renamed): the same lines, no new copy.
    bad, _ = _ratchet(tmp_path / "3", copies, {"pkg/b.py": None, "pkg/c.py": "def c(x, seen):\n" + BLOCK})
    assert _about(bad, "duplicated") == []


def test_fan_out_and_blast_radius_may_not_grow(tmp_path):
    before = {"pkg/a.py": "", "pkg/b.py": "", "pkg/c.py": "import pkg.a\n"}
    bad, _ = _ratchet(tmp_path / "1", before, {"pkg/c.py": "import pkg.a\nimport pkg.b\n"})
    assert any(b.startswith("pkg/c.py imports 2 modules of the package, 1 in the baseline (new: pkg.b)")
               for b in bad)
    assert ("pkg/b.py: 1 module depends on it, 0 in the baseline (new imports: pkg.c -> pkg.b): a change to it "
            "reaches more modules; do without the new import, or update the baseline if the design calls for "
            "it.") in bad
    assert len(bad) == 2
    bad, _ = _ratchet(tmp_path / "2", before, {"pkg/c.py": "import pkg.b\n"})   # one import for another
    assert len(bad) == 1 and bad[0].startswith("pkg/b.py: 1 module depends on it")
    bad, _ = _ratchet(tmp_path / "3", before, {"pkg/d.py": "import pkg.c\n"})   # a new module
    assert len(bad) == 2 and {b.split(":")[0] for b in bad} == {"pkg/a.py", "pkg/c.py"}


def test_no_new_import_cycle_and_no_cycle_gains_a_module(tmp_path):
    before = {"pkg/a.py": "import pkg.b\n", "pkg/b.py": "def f():\n    import pkg.a\n", "pkg/c.py": "",
              "pkg/d.py": "", "pkg/e.py": ""}
    bad, _ = _ratchet(tmp_path / "1", before, {})
    assert bad == []
    bad, _ = _ratchet(tmp_path / "2", before, {"pkg/d.py": "import pkg.e\n", "pkg/e.py": "import pkg.d\n"})
    assert _about(bad, "cycle") == ["A new import cycle of 2 modules (pkg.d -> pkg.e; pkg.e -> pkg.d): one of them "
                                    "imports another that imports it back; move what both need into a module of "
                                    "its own."]
    bad, _ = _ratchet(tmp_path / "3", before, {"pkg/b.py": "def f():\n    import pkg.c\n",
                                               "pkg/c.py": "import pkg.a\n"})
    assert _about(bad, "cycle") == ["The import cycle of pkg.a, pkg.b gained pkg.c (pkg.a -> pkg.b; pkg.b -> pkg.c "
                                    "(in a function); pkg.c -> pkg.a): do without the import that closes the loop."]
    bad, notes = _ratchet(tmp_path / "4", before, {"pkg/b.py": ""})            # the cycle broken
    assert bad == [] and any("cycle(s) of the baseline are gone" in n for n in notes)


def test_class_coupling_may_not_rise_above_its_baseline_or_the_threshold(tmp_path):
    def cls(n):
        names = ", ".join(f"Part{i}" for i in range(n))
        return f"from ext import {names}\n\n\nclass Big:\n    def f(self):\n        return [{names}]\n"
    bad, _ = _ratchet(tmp_path / "1", {"pkg/a.py": cls(25)}, {"pkg/a.py": cls(25)})
    assert bad == []
    bad, _ = _ratchet(tmp_path / "2", {"pkg/a.py": cls(25)}, {"pkg/a.py": cls(26)})
    assert _about(bad, "Class") == ["Class Big (pkg/a.py, line 4) uses 26 other classes and modules, more than "
                                    "its baseline of 25: give part of its work to another class."]
    bad, _ = _ratchet(tmp_path / "3", {"pkg/a.py": cls(5)}, {"pkg/a.py": cls(15)})
    assert _about(bad, "Class") == []
    bad, _ = _ratchet(tmp_path / "4", {"pkg/a.py": cls(5)}, {"pkg/a.py": cls(16)})
    assert _about(bad, "Class") == ["Class Big (pkg/a.py, line 4) uses 16 other classes and modules; a class not in "
                                    "the baseline may use at most 15: give part of its work to another class."]


def test_coverage_may_not_fall_more_than_the_tolerance(tmp_path):
    files = {"pkg/a.py": "A = 1\n"}
    then = _coverage_json(tmp_path / "then.json", {"pkg/a.py": (1000, 800, 100, 60)})
    for covered, branches, expected in [(799, 60, 0), (798, 60, 1), (800, 59, 1), (700, 40, 2), (900, 90, 0)]:
        now = _coverage_json(tmp_path / "now.json", {"pkg/a.py": (1000, covered, 100, branches)})
        bad, _ = _ratchet(tmp_path / f"{covered}_{branches}", files, {}, coverage=(then, now))
        assert len(_about(bad, "Total")) == expected, (covered, branches, bad)
    now = _coverage_json(tmp_path / "now.json", {"pkg/a.py": (1000, 700, 100, 40)})
    bad, _ = _ratchet(tmp_path / "words", files, {}, coverage=(then, now))
    assert _about(bad, "Total") == ["Total line coverage fell from 80.00 % to 70.00 %: test the new code.",
                                    "Total branch coverage fell from 60.00 % to 40.00 %: test the new code."]


def test_a_module_may_not_lose_coverage_beyond_its_tolerance(tmp_path):
    # pkg/big.py keeps the total within its own tolerance: only the module's floor can catch pkg/a.py.
    files = {"pkg/a.py": "A = 1\n", "pkg/big.py": "B = 1\n"}
    tl, tb = qm.MODULE_COVERAGE_TOLERANCE["line"], qm.MODULE_COVERAGE_TOLERANCE["branch"]
    then = _coverage_json(tmp_path / "then.json", {"pkg/a.py": (100, 80, 40, 30),
                                                    "pkg/big.py": (90000, 90000, 9000, 9000)})

    def run(name, a):
        now = _coverage_json(tmp_path / f"{name}.json", {"pkg/a.py": a, "pkg/big.py": (90000, 90000, 9000, 9000)})
        bad, _ = _ratchet(tmp_path / name, files, {}, coverage=(then, now))
        assert _about(bad, "Total") == []
        return _about(bad, "pkg/a.py")

    assert run("within", (100, 80 - tl, 40, 30 - tb)) == []
    allowed = f", more than the {tl} allowed" if tl else ""
    assert run("lines", (100, 79 - tl, 40, 30)) == [
        f"pkg/a.py: line coverage {79 - tl:.2f} % ({79 - tl} of 100 statements), down from 80.00 % in the baseline: "
        f"{tl + 1:.1f} statements short of its floor{allowed}: test what lost its tests."]
    [only] = run("branches", (100, 80, 40, 29 - tb))
    assert only.startswith("pkg/a.py: branch coverage ") and f"{tb + 1:.1f} branches short of its floor" in only
    # Measured against the floor's share, not its count: 100 new statements, covered as well as the old ones.
    assert run("grown", (200, 160 - tl, 40, 30)) == []
    assert len(run("grown_less", (200, 159 - tl, 40, 30))) == 1


def test_a_module_with_code_must_be_in_the_coverage_data(tmp_path):
    files = {"pkg/a.py": "A = 1\n", "pkg/b.py": "B = 1\n", "pkg/empty.py": '"""Only a docstring."""\n',
             "pkg/gone.py": "C = 1\n"}
    report = _coverage_json(tmp_path / "c.json", {"pkg/a.py": (1, 1, 0, 0)})
    bad, _ = _ratchet(tmp_path / "1", files, {}, coverage=(report, report))
    assert bad == [f"pkg/{m}.py is not in the coverage data, and no omit entry of pyproject.toml leaves it out: no "
                   "test imports it; test it (or omit it, with the reason on the entry's line)." for m in ("b", "gone")]
    toml = '[tool.coverage.run]\nomit = [\n    "pkg/b.py",  # a script for a user to run by hand\n    "pkg/go*",  # ' \
           'generated\n]\n'
    bad, _ = _ratchet(tmp_path / "2", files | {"pyproject.toml": toml}, {}, coverage=(report, report))
    assert bad == []


# ---- Changed code: git, the changed lines and their coverage ------------------------------------------------

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(root: Path, *args: str) -> str:
    run = subprocess.run(["git", "-c", "user.name=Q0", "-c", "user.email=q0@example.invalid", "-c",
                          "commit.gpgsign=false", "-c", "core.autocrlf=false", *args], cwd=root,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    return run.stdout


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """An empty git repository; git reads none of the user's configuration."""
    config = tmp_path / "gitconfig"
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    root = tmp_path / "tree"
    root.mkdir()
    _git(root, "init", "-q")
    return root


def _commit(root: Path, files: dict) -> None:
    _write(root, files)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")


MODULE_A = '''\
def one(x):
    y = x + 1
    z = y * 2
    return z


def two(x):
    a = 1
    b = 2
    c = 3
    return a + b + c + x


class K:
    def m(self):
        return 1


NOTE = """
-- a line that looks like a diff header when it is removed
"""
'''
LONG = "".join(f"V{i} = {i}\n" for i in range(12))


@needs_git
def test_the_changed_lines_are_git_diffs_and_files_git_does_not_track(repo):
    _commit(repo, {"pkg/__init__.py": "", "pkg/a.py": MODULE_A, "pkg/moved.py": LONG, "pkg/kept.py": LONG,
                   "pkg/data.txt": "x\n"})
    _write(repo, {"pkg/a.py": MODULE_A.replace("z = y * 2", "z = y * 3").replace("    b = 2\n", "")
                  .replace("-- a line", "++ a line"),
                  "pkg/new.py": "def n():\n    return 2\n", "pkg/data.txt": "y\n"})
    _git(repo, "mv", "pkg/moved.py", "pkg/renamed.py")          # moved, and one line changed
    _write(repo, {"pkg/renamed.py": LONG.replace("V5 = 5", "V5 = 50")})
    changes = qm.changed_lines(repo, "pkg", "HEAD")
    assert changes.lines == {"pkg/a.py": {3, 19}, "pkg/new.py": {1, 2}, "pkg/renamed.py": {6}}
    assert changes.deletions == {"pkg/a.py": {8}}               # "b = 2" (line 9) removed after line 8
    assert changes.new == {"pkg/new.py"}
    changed = qm.measure(repo, "pkg", {}, base="HEAD")["changed"]
    assert changed["functions"] == ["pkg/a.py::one", "pkg/a.py::two", "pkg/new.py::n"]   # not K.m
    assert changed["classes"] == []
    assert changed["files"]["pkg/new.py"] == {"lines": 2, "new": True}


COMMENTED = '''\
def f(x):
    try:
        return 1 / x
    except ZeroDivisionError:  # noqa: BLE001
        return 0  # nothing to divide by


TEXT = """
the value # a hash inside a string
"""
'''


@needs_git
def test_a_line_whose_comment_alone_changed_is_no_changed_code(repo):
    """Step T: removing an unused noqa changed only comments; such a line keeps its code, cannot be
    run by a test of its own, and is counted apart (a pragma or noqa among them is an exclusion)."""
    _commit(repo, {"pkg/a.py": COMMENTED})
    _write(repo, {"pkg/a.py": COMMENTED.replace("  # noqa: BLE001", "  # the reason, as a plain comment")
                  .replace("# nothing to divide by", "")})
    changes = qm.changed_lines(repo, "pkg", "HEAD")
    assert changes.lines == {} and changes.comments == {"pkg/a.py": {4, 5}}
    changed = qm.measure(repo, "pkg", {}, base="HEAD")["changed"]
    assert changed["functions"] == [] and changed["comment_lines"] == {"pkg/a.py": 2}


@pytest.mark.parametrize("change, line", [
    (("return 0  # nothing to divide by", "return 1  # nothing to divide by"), 5),    # the code
    (("        return 0", "            return 0"), 5),                                 # its indentation
    (("the value # a hash", "the value # another hash"), 9),                           # a string's text
])
@needs_git
def test_a_change_of_code_with_its_comment_is_changed_code(repo, change, line):
    _commit(repo, {"pkg/a.py": COMMENTED})
    _write(repo, {"pkg/a.py": COMMENTED.replace(*change)})
    changes = qm.changed_lines(repo, "pkg", "HEAD")
    assert changes.lines == {"pkg/a.py": {line}} and changes.comments == {}


@needs_git
def test_a_hunk_that_adds_lines_is_changed_code_even_beside_a_comment(repo):
    _commit(repo, {"pkg/a.py": COMMENTED})
    _write(repo, {"pkg/a.py": COMMENTED.replace("        return 0  # nothing to divide by\n",
                                                "        return 0  # changed\n        x = 2\n")})
    assert qm.changed_lines(repo, "pkg", "HEAD").lines == {"pkg/a.py": {5, 6}}


def test_the_code_of_a_line_leaves_out_comments_only():
    code = qm.code_by_line('x = 1  # one\ny = """a\n# b"""\n    # alone\n')
    assert code[1] == ("", "x", "=", "1")
    assert code[2][-1] == code[3][-1] == '"""a\n# b"""'                  # the string counts on both its lines
    assert code[4] == ("    ",)
    assert qm.code_by_line("x = (\n") is None                           # does not tokenize: all changed


@needs_git
def test_a_clean_tree_has_no_changed_lines_and_passes(repo):
    _commit(repo, {"pkg/a.py": MODULE_A + "\n\n" + _branchy("legacy", 15)})
    base = qm.baseline_from(qm.measure(repo, "pkg", {}))
    metrics = qm.measure(repo, "pkg", {}, base="HEAD")
    assert metrics["changed"]["files"] == {} and metrics["changed"]["functions"] == []
    bad, notes = qm.check(metrics, base)
    assert bad == [] and NO_BASE not in notes


def _lines_and_branches(ifs: int, missed_lines=(), missed_branches=()):
    """The coverage entry of ``def f(x):`` with ``ifs`` decisions from line 2 (if, then its body), and
    ``return x``: every line and branch run but the missed ones."""
    lines = list(range(1, 2 + 2 * ifs + 1))
    arcs = [[2 + 2 * i, 3 + 2 * i] for i in range(ifs)] + [[2 + 2 * i, 4 + 2 * i] for i in range(ifs)]
    return {"executed": [n for n in lines if n not in missed_lines], "missing": list(missed_lines),
            "executed_branches": [a for a in arcs if a not in missed_branches], "missing_branches":
            [a for a in arcs if a in missed_branches]}


@needs_git
def test_changed_lines_must_be_run_and_their_branches_taken(repo, tmp_path):
    _commit(repo, {"pkg/a.py": "def f(x):\n    return x\n"})
    base = qm.baseline_from(qm.measure(repo, "pkg", {}))
    _write(repo, {"pkg/a.py": "def f(x):\n" + "".join(f"    if x == {i}:\n        x += {i}\n" for i in range(5))
                  + "    return x\n"})                       # lines 2 to 11 changed: 10 statements, 10 branches

    def run(name, **missed):
        report = _coverage_json(tmp_path / f"{name}.json", {"pkg/a.py": _lines_and_branches(5, **missed)})
        metrics = qm.measure(repo, "pkg", {}, coverage=report, base="HEAD")
        return _about(qm.check(metrics, base)[0], "changed since"), metrics["changed"]["coverage"]

    bad, cov = run("all")
    assert bad == []
    assert (cov["lines"], cov["covered_lines"], cov["branches"], cov["covered_branches"]) == (10, 10, 10, 10)
    bad, cov = run("one_line", missed_lines=[11])               # 9 of 10: 90 %
    assert bad == ["9 of the 10 executable lines changed since HEAD (90.0 %) ran in the tests, below 95 %; not run: "
                   "pkg/a.py:11 (f) (all in quality/REPORT.md): test them."]
    assert cov["uncovered_lines"] == ["pkg/a.py:11 (f)"]
    bad, _ = run("one_branch", missed_branches=[[10, 12]])       # 9 of 10 branches: 90 %, enough
    assert bad == []
    bad, cov = run("two_branches", missed_branches=[[10, 12], [8, 9]])
    assert bad == ["8 of the 10 branches on lines changed since HEAD (80.0 %) were taken in the tests, below 90 %; "
                   "not taken: pkg/a.py:8 (f) to line 9, pkg/a.py:10 (f) to line 12: test both ways out of each "
                   "decision."]


@needs_git
def test_a_changed_module_no_test_imports_fails_and_an_omitted_one_is_noted(repo, tmp_path):
    toml = '[tool.coverage.run]\nomit = [\n    "pkg/tool.py",  # a script for a user to run by hand\n]\n'
    _commit(repo, {"pkg/a.py": "A = 1\n", "pyproject.toml": toml})
    report = _coverage_json(tmp_path / "c.json", {"pkg/a.py": (1, 1, 0, 0)})
    base = qm.baseline_from(qm.measure(repo, "pkg", {}, coverage=report))
    _write(repo, {"pkg/new.py": "def g():\n    return 1\n", "pkg/tool.py": "T = 1\n"})
    bad, notes = qm.check(qm.measure(repo, "pkg", {}, coverage=report, base="HEAD"), base)
    assert bad == ["pkg/new.py is not in the coverage data, and no omit entry of pyproject.toml leaves it out: no "
                   "test imports it; test it (or omit it, with the reason on the entry's line)."]
    assert "pkg/tool.py changed, and coverage leaves it out (an omit entry of pyproject.toml)." in notes


@needs_git
@pytest.mark.parametrize("flag", ["--check", "--update-baseline"])
def test_an_unknown_base_is_refused_with_a_sentence(repo, tmp_path, capsys, flag):
    _commit(repo, {"pkg/a.py": "A = 1\n"})
    out = tmp_path / "q"
    assert _main(repo, out, "--update-baseline") == 0
    with pytest.raises(SystemExit) as exc:
        _main(repo, out, flag, "--base", "no-such-ref")
    assert exc.value.code == 2
    assert "--base no-such-ref: no such commit in" in capsys.readouterr().err


def test_a_base_outside_a_git_repository_is_refused(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))   # git looks no higher for a repository
    root = _write(tmp_path / "tree", {"pkg/a.py": "A = 1\n"})
    with pytest.raises(SystemExit) as exc:
        _main(root, tmp_path / "q", "--base", "HEAD")
    assert exc.value.code == 2 and "--base HEAD: no such commit in" in capsys.readouterr().err


def test_git_paths_are_unquoted():
    assert qm._unquote('"b/pkg/a\\"b.py"') == 'b/pkg/a"b.py'
    assert qm._unquote("b/pkg/plain.py") == "b/pkg/plain.py"


# ---- Exclusions ------------------------------------------------------------------------------------------

def test_every_exclusion_states_its_reason(tmp_path):
    source = ("x = 1  # pragma: no cover\n"
              "y = 2  # pragma: no cover - Windows only\n"
              "if y:  # pragma: no branch - y is always set\n"
              "    pass\n"
              "def f():  # pragma: no mutate block\n"
              "    # pragma: no mutate start - a log line\n"
              "    print('# pragma: no cover')\n"
              "    # pragma: no mutate end\n")
    toml = ('[tool.coverage.run]\nsource = ["pkg"]\nomit = [\n    "pkg/gen/*",  # generated by the build\n'
            '    "pkg/x.py",\n]\n\n[tool.mutmut]\ndo_not_mutate = [\n    "pkg/slow.py",  # minutes per mutant\n]\n')
    root = _write(tmp_path, {"pkg/a.py": source, "pkg/v.py": "V = 1\n", "pyproject.toml": toml})
    found = qm.measure(root, "pkg", {"pkg/v.py": "third-party"})["exclusions"]
    assert [(e["kind"], e["where"], e["reason"]) for e in found] == [
        ("pragma: no cover", "pkg/a.py:1", None),
        ("pragma: no cover", "pkg/a.py:2", "Windows only"),
        ("pragma: no branch", "pkg/a.py:3", "y is always set"),
        ("pragma: no mutate block", "pkg/a.py:5", None),
        ("pragma: no mutate start", "pkg/a.py:6", "a log line"),     # its "end" is no exclusion of its own
        ("omit entry", "pyproject.toml [tool.coverage.run] omit: pkg/gen/*", "generated by the build"),
        ("omit entry", "pyproject.toml [tool.coverage.run] omit: pkg/x.py", None),
        ("do_not_mutate entry", "pyproject.toml [tool.mutmut] do_not_mutate: pkg/slow.py", "minutes per mutant"),
        ("left out by scripts/quality_metrics.py", "pkg/v.py", "third-party"),
    ]
    base = qm.baseline_from(qm.measure(root, "pkg", {"pkg/v.py": "third-party"}))
    bad, _ = qm.check(qm.measure(root, "pkg", {"pkg/v.py": "third-party"}), base)
    assert bad == [
        "pkg/a.py:1: pragma: no cover without a reason: write it as '# pragma: no cover - <the reason>'.",
        "pkg/a.py:5: pragma: no mutate block without a reason: write it as '# pragma: no mutate block - <the reason>'.",
        "pyproject.toml [tool.coverage.run] omit: pkg/x.py: omit entry without a reason: write the reason as a "
        "comment on the entry's line, the entry alone on it.",
    ]


def test_the_number_of_exclusions_may_not_grow(tmp_path):
    before = {"pkg/a.py": "x = 1  # pragma: no cover - Windows only\n"}
    bad, _ = _ratchet(tmp_path / "1", before, {})
    assert bad == []
    bad, _ = _ratchet(tmp_path / "2", before, {"pkg/b.py": "y = 1  # pragma: no cover - macOS only\n"})
    assert bad == ["2 exclusions leave code out of a measurement, 1 in the baseline (new: pragma: no cover "
                   "pkg/b.py): leave the code in; if the reason holds, update the baseline so the review sees it."]
    bad, _ = _ratchet(tmp_path / "3", before, {"pkg/a.py": "x = 1  # pragma: no cover - Linux only\n"})
    assert bad == []                                             # the same exclusion, its reason reworded


def test_every_noqa_names_its_rule_and_states_its_reason(tmp_path):
    source = ("import os  # noqa: F401 - re-exported for callers\n"
              "import re  # noqa: F401\n"
              "import io  # noqa\n"
              "f = lambda: 1  # NOQA: E731, F401 - two rules\n"
              "s = '# noqa: F401'\n")
    root = _write(tmp_path, {"pkg/a.py": source})
    found = qm.measure(root, "pkg", {})["exclusions"]
    assert [(e["kind"], e["where"], e["reason"]) for e in found] == [
        ("noqa: F401", "pkg/a.py:1", "re-exported for callers"),
        ("noqa: F401", "pkg/a.py:2", None),
        ("noqa", "pkg/a.py:3", None),
        ("noqa: E731,F401", "pkg/a.py:4", "two rules"),            # a string holding the words is no comment
    ]
    bad, _ = qm.check(qm.measure(root, "pkg", {}), qm.baseline_from(qm.measure(root, "pkg", {})))
    assert bad == ["pkg/a.py:2: noqa: F401 without a reason: write it as '# noqa: F401 - <the reason>'.",
                   "pkg/a.py:3: noqa without a reason: write it as '# noqa: <the rule> - <the reason>'."]


def test_the_number_of_noqa_may_not_grow(tmp_path):
    before = {"pkg/a.py": "import os  # noqa: F401 - re-exported\n"}
    bad, _ = _ratchet(tmp_path / "1", before, {"pkg/b.py": "import re  # noqa: F401 - re-exported too\n"})
    assert bad == ["2 exclusions leave code out of a measurement, 1 in the baseline (new: noqa: F401 pkg/b.py): "
                   "leave the code in; if the reason holds, update the baseline so the review sees it."]


# ---- The baseline ----------------------------------------------------------------------------------------

def test_update_baseline_keeps_the_coverage_when_none_is_given(tmp_path):
    root = _write(tmp_path / "tree", {"pkg/a.py": "A = 1\n"})
    report = _coverage_json(tmp_path / "cov.json", {"pkg/a.py": (10, 8, 4, 2)})
    first = qm.baseline_from(qm.measure(root, "pkg", {}, coverage=report))
    assert first["coverage"] == {"line": 80.0, "branch": 50.0}
    assert first["coverage_modules"] == {"pkg/a.py": {"statements": 10, "covered_lines": 8, "branches": 4,
                                                      "covered_branches": 2}}
    again = qm.baseline_from(qm.measure(root, "pkg", {}), first)
    assert (again["coverage"], again["coverage_modules"]) == (first["coverage"], first["coverage_modules"])


def test_update_baseline_keeps_a_floor_the_measurement_is_below_within_the_tolerance(tmp_path):
    root = _write(tmp_path / "tree", {"pkg/a.py": "A = 1\n"})
    tl, tb = qm.MODULE_COVERAGE_TOLERANCE["line"], qm.MODULE_COVERAGE_TOLERANCE["branch"]
    report = _coverage_json(tmp_path / "cov.json", {"pkg/a.py": (1000, 800, 100, 60)})
    measured = qm.measure(root, "pkg", {}, coverage=report)

    def module(lines, branches):
        return {"pkg/a.py": {"statements": 1000, "covered_lines": lines, "branches": 100, "covered_branches": branches}}

    within = {"coverage": {"line": 80.05, "branch": 60.0}, "coverage_modules": module(800 + tl, 60 + tb),
              "maintainability": {"pkg/a.py": 100.5}}
    new = qm.baseline_from(measured, within)
    assert new["coverage"] == {"line": 80.05, "branch": 60.0}     # 0.05 below: noise, the floor stays
    assert new["coverage_modules"] == module(800 + tl, 60 + tb)
    assert new["maintainability"]["pkg/a.py"] == 100.5
    beyond = {"coverage": {"line": 81.0, "branch": 60.0}, "coverage_modules": module(801 + tl, 61 + tb),
              "maintainability": {"pkg/a.py": 102.0}}
    new = qm.baseline_from(measured, beyond)
    assert new["coverage"]["line"] == 80.0 and new["maintainability"]["pkg/a.py"] == 100.0   # beyond: written
    assert new["coverage_modules"] == module(800, 60)


# ---- The release targets ----------------------------------------------------------------------------------

def test_the_release_targets_leave_the_desktop_gui_out_and_list_each_owners_work(tmp_path, monkeypatch):
    root = _write(tmp_path, {"pkg/calculation/c.py": _branchy("calc", 15) + "\n\n" + _branchy("ok", 2),
                             "pkg/miscellaneous/GUI/g.py": _branchy("gui", 11),
                             "pkg/x.py": _branchy("rest", 10)})
    report = _coverage_json(tmp_path / "c.json", {"pkg/calculation/c.py": (100, 90, 10, 9),
                                                  "pkg/miscellaneous/GUI/g.py": (100, 10, 10, 1),
                                                  "pkg/x.py": (100, 100, 10, 10)})
    release = _measure(root, coverage=report)["release"]
    assert release["scope"] == ["Q1", "Q2"]
    assert release["targets"][:3] == [
        {"target": "Line coverage 95 %", "today": "95.0 %", "distance": "0 statements more to cover"},
        {"target": "Branch coverage 90 %", "today": "95.0 %", "distance": "0 branches more to cover"},
        {"target": "No function above complexity 10 (15 as the step between)", "today": "2 above 10, 1 above 15",
         "distance": "2 functions to split"}]
    q1 = release["owners"]["Q1"]
    assert q1["functions_above"] == [{"function": "pkg/calculation/c.py::calc", "complexity": 16, "line": 1}]
    assert q1["coverage_short"] == [{"module": "pkg/calculation/c.py", "line": 90.0, "branch": 90.0,
                                     "statements_to_cover": 5, "branches_to_cover": 0}]
    assert [f["function"] for f in release["owners"]["M5"]["functions_above"]] == ["pkg/miscellaneous/GUI/g.py::gui"]
    assert release["owners"]["Q2"]["modules_above_length"] == []
    long = _measure(_write(tmp_path / "long", {"pkg/calculation/big.py": _lines(1001)}))["release"]
    assert long["owners"]["Q1"]["modules_above_length"] == [{"module": "pkg/calculation/big.py", "lines": 1001}]
    assert {"target": "No module above 1,000 source lines (the module-length rule)", "today": "1 modules above it",
            "distance": "1 modules to split by purpose"} in long["targets"]
    mi = [t for t in release["targets"] if "maintainability" in t["target"]][0]
    assert mi["distance"].startswith("a warning")
    monkeypatch.setattr(qm, "MAINTAINABILITY_AT_RELEASE", "target")
    mi = [t for t in _measure(root)["release"]["targets"] if "maintainability" in t["target"]][0]
    assert mi["distance"] == "0 modules to split or simplify"


# ---- The command line --------------------------------------------------------------------------------

def _main(root: Path, out: Path, *flags) -> int:
    return qm.main(["--root", str(root), "--package", "pkg", "--out", str(out),
                    "--baseline", str(out / "baseline.json"), *flags])


def test_check_exits_1_with_a_sentence_per_regression_and_0_otherwise(tmp_path, capsys):
    root = _write(tmp_path / "tree", {"pkg/a.py": _branchy("f", 3)})
    out = tmp_path / "quality"
    assert _main(root, out, "--update-baseline") == 0
    assert _main(root, out, "--check") == 0
    assert "No metric is worse than the baseline." in capsys.readouterr().out
    _write(root, {"pkg/a.py": _branchy("f", 12)})
    assert _main(root, out, "--check") == 1
    printed = capsys.readouterr().out
    assert "Regression: f (pkg/a.py, line 1) has a cyclomatic complexity of 13" in printed
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "regression(s)** against `quality/baseline.json`." in report
    assert "- f (pkg/a.py, line 1) has a cyclomatic complexity of 13" in report
    assert "## Release targets" in report and "## Exclusions" in report and "## Changed code" in report
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8"))["functions"]["pkg/a.py::f"]["complexity"] == 13


def test_a_baseline_written_by_an_older_script_is_refused(tmp_path, capsys):
    root = _write(tmp_path / "tree", {"pkg/a.py": "A = 1\n"})
    out = tmp_path / "quality"
    assert _main(root, out, "--update-baseline") == 0
    old = json.loads((out / "baseline.json").read_text(encoding="utf-8"))
    del old["coverage_modules"], old["exclusions"]
    (out / "baseline.json").write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _main(root, out, "--check")
    assert exc.value.code == 2
    assert "has no coverage_modules, exclusions: it was written by an older script" in capsys.readouterr().err


def test_the_files_are_the_same_for_the_same_tree(tmp_path):
    # Two processes with other hash seeds: a set or dict walked in hash order shows.
    root = _write(tmp_path / "tree", GRAPH | {"pkg/dup.py": "def a(x, seen):\n" + BLOCK + "\n\ndef b(x, seen):\n" + BLOCK,
                                              "pkg/cls.py": "import os\nimport sys\n\n\nclass K:\n"
                                                            "    def f(self):\n        return os, sys\n"})
    for seed in ("1", "2"):
        run = subprocess.run([sys.executable, str(REPO / "scripts" / "quality_metrics.py"), "--root", str(root),
                              "--package", "pkg", "--out", str(tmp_path / seed)], capture_output=True, text=True,
                             env={**os.environ, "PYTHONHASHSEED": seed}, timeout=120)
        assert run.returncode == 0, run.stderr
    for name in ("metrics.json", "REPORT.md"):
        assert (tmp_path / "1" / name).read_bytes() == (tmp_path / "2" / name).read_bytes()


def test_the_script_imports_neither_meegqc_nor_its_libraries(tmp_path):
    root = _write(tmp_path / "tree", GRAPH)
    code = ("import runpy, sys\n"
            f"sys.argv = ['quality_metrics', '--root', {str(root)!r}, '--package', 'pkg', '--out', {str(tmp_path)!r}]\n"
            f"try:\n    runpy.run_path({str(REPO / 'scripts' / 'quality_metrics.py')!r}, run_name='__main__')\n"
            "except SystemExit:\n    pass\n"
            "heavy = sorted(m for m in sys.modules if m.split('.')[0] in "
            "{'meg_qc', 'numpy', 'mne', 'PyQt6', 'pandas', 'scipy', 'plotly'})\n"
            "print('HEAVY', heavy)\n")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path, timeout=120)
    assert run.returncode == 0, run.stderr
    assert "HEAVY []" in run.stdout


def test_ci_installs_the_radon_the_baseline_was_measured_with():
    # The maintainability index depends on radon's version: CI, the dev extra
    # and the committed baseline must name the same one.
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    workflow = (REPO / ".github" / "workflows" / "quality.yml").read_text(encoding="utf-8")
    pin = re.search(r'"(radon[^"]+)"', pyproject).group(1)
    assert f'"{pin}"' in workflow
    baseline = json.loads((REPO / "quality" / "baseline.json").read_text(encoding="utf-8"))
    assert pin == f"radon>={baseline['tools']['radon']},<={baseline['tools']['radon']}"


def test_ci_checks_the_changed_code_against_the_base_of_the_change():
    workflow = (REPO / ".github" / "workflows" / "quality.yml").read_text(encoding="utf-8")
    metrics = workflow[workflow.index("  metrics:"):]
    assert "fetch-depth: 2" in metrics
    assert re.search(r"quality_metrics\.py --check[^\n]*\\\n[^\n]*--coverage coverage-data/coverage\.json", metrics)
    assert '--base "$BASE"' in metrics


def test_the_committed_baseline_matches_the_script(tmp_path):
    baseline = json.loads((REPO / "quality" / "baseline.json").read_text(encoding="utf-8"))
    assert set(baseline) == set(qm.BASELINE_KEYS)
    debt = baseline["functions_above_threshold"]
    assert all(d["complexity"] > qm.CC_THRESHOLD for d in debt.values())
    assert all(d["owner"] == qm.owner_of(key.split("::")[0]).name for key, d in debt.items())
    assert all(cbo > qm.CBO_THRESHOLD for cbo in baseline["classes_above_threshold"].values())
    assert all(set(f) == {"statements", "covered_lines", "branches", "covered_branches"}
               for f in baseline["coverage_modules"].values())


def test_every_exclusion_of_the_package_states_its_reason():
    found = qm.exclusions(REPO, qm.discover(REPO, qm.PACKAGE, qm.EXCLUDED))
    assert found and [e["where"] for e in found if not e["reason"]] == []


def test_mutmut_is_a_pinned_developer_tool_that_writes_nothing_into_the_repository():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert not any(d.startswith("mutmut") for d in pyproject["project"]["dependencies"])
    [pin] = [d for d in pyproject["project"]["optional-dependencies"]["dev"] if d.startswith("mutmut")]
    low, high = re.fullmatch(r"mutmut>=([\d.]+),<=([\d.]+); .*", pin).groups()
    assert low and high
    # libcst, which mutmut needs, publishes no build for Intel Macs: without it there the dev extra installs.
    assert "platform_machine != 'x86_64'" in pin
    assert pyproject["tool"]["mutmut"]["source_paths"] == ["meg_qc/"]
    assert "mutants/" in (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("flag", ["--check", "--update-baseline"])
def test_a_missing_coverage_report_is_refused_with_a_sentence(tmp_path, capsys, flag):
    root = _write(tmp_path / "tree", {"pkg/a.py": "A = 1\n"})
    with pytest.raises(SystemExit) as exc:
        _main(root, tmp_path / "q", flag, "--coverage", str(tmp_path / "missing.json"))
    assert exc.value.code == 2
    assert "no coverage report at" in capsys.readouterr().err
