"""scripts/quality_metrics.py on small synthetic packages: complexity,
duplication, the import graph and blast radius, class coupling, coverage, and
the ratchet's decisions (the real measurement is the CI job in quality.yml)."""

import importlib.util
import json
import os
import re
import subprocess
import sys
import textwrap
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
    def summary(st, cov, br, cbr):
        return {"num_statements": st, "covered_lines": cov, "num_branches": br, "covered_branches": cbr}
    totals = [sum(v[i] for v in files.values()) for i in range(4)]
    data = {"meta": {"branch_coverage": branches},
            "files": {name: {"summary": summary(*v)} for name, v in files.items()},
            "totals": summary(*totals)}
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


def test_the_ratchet_passes_an_unchanged_tree(tmp_path):
    bad, notes = _ratchet(tmp_path, GRAPH | {"pkg/big.py": _branchy("big", 15)}, {})
    assert bad == []
    assert notes == ["Coverage not checked: no coverage report given (--coverage coverage.json)."]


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
    bad, _ = _ratchet(tmp_path / "3", before, tree(16, 5))
    [only] = _about(bad, "complexity")
    assert only == ("legacy (pkg/a.py, line 1) has a cyclomatic complexity of 17, above its baseline of 16: "
                    "bring it back to 16 or less.")
    bad, notes = _ratchet(tmp_path / "4", before, tree(12, 5))
    assert bad == [] and any("simpler than the baseline" in n for n in notes)
    bad, _ = _ratchet(tmp_path / "5", before, {"pkg/b.py": _branchy("new", 11)})
    assert bad == ["new (pkg/b.py, line 1) has a cyclomatic complexity of 12 (grade C); a function not in the "
                   "baseline may have at most 10 (grade B): split it."]


def test_maintainability_may_not_fall_more_than_the_tolerance(tmp_path):
    module = "\n\n".join(_branchy(f"g{i}", 4) for i in range(10))
    bigger = module + "\n\n" + "\n\n".join(_branchy(f"h{i}", 9) for i in range(12))
    bad, _ = _ratchet(tmp_path / "1", {"pkg/a.py": module}, {"pkg/a.py": bigger})
    [only] = bad
    assert re.fullmatch(r"pkg/a\.py: maintainability index \d+\.\d\d, down from \d+\.\d\d in the baseline "
                        r"\(more than 1\.0 lower\): simplify what changed, or move part of the module into "
                        r"another\.", only)
    bad, _ = _ratchet(tmp_path / "2", {"pkg/a.py": module}, {"pkg/a.py": module + "\n\nX = 1\n"})
    assert bad == []                                          # a little lower: within the tolerance
    huge = "\n\n".join(_branchy(f"k{i}", 9) for i in range(60))
    bad, _ = _ratchet(tmp_path / "3", {"pkg/a.py": module}, {"pkg/b.py": huge})
    [only] = bad
    assert only.startswith("pkg/b.py is new with a maintainability index of") and "at least 10" in only


def test_duplication_may_not_rise(tmp_path):
    before = {"pkg/a.py": "def a(x, seen):\n" + BLOCK + "".join(f"\n\nU{i} = {i}\n" for i in range(20))}
    bad, _ = _ratchet(tmp_path / "1", before, {"pkg/b.py": "def b(x, seen):\n" + BLOCK})
    assert len(bad) == 1 and bad[0].startswith("The duplication ratio rose from 0.00 %")
    # Deleting code that was no copy raises the ratio, but adds no duplicated line.
    copies = {"pkg/a.py": before["pkg/a.py"], "pkg/b.py": "def b(x, seen):\n" + BLOCK}
    bad, _ = _ratchet(tmp_path / "2", copies, {"pkg/a.py": "def a(x, seen):\n" + BLOCK})
    assert bad == []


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


def test_class_coupling_may_not_rise_above_its_baseline_or_the_threshold(tmp_path):
    def cls(n):
        names = ", ".join(f"Part{i}" for i in range(n))
        return f"from ext import {names}\n\n\nclass Big:\n    def f(self):\n        return [{names}]\n"
    bad, _ = _ratchet(tmp_path / "1", {"pkg/a.py": cls(25)}, {"pkg/a.py": cls(25)})
    assert bad == []
    bad, _ = _ratchet(tmp_path / "2", {"pkg/a.py": cls(25)}, {"pkg/a.py": cls(26)})
    assert _about(bad, "Class") == ["Class Big (pkg/a.py, line 4) uses 26 other classes and modules, more than "
                                    "its baseline of 25: give part of its work to another class."]
    bad, _ = _ratchet(tmp_path / "3", {"pkg/a.py": cls(5)}, {"pkg/a.py": cls(20)})
    assert _about(bad, "Class") == []
    bad, _ = _ratchet(tmp_path / "4", {"pkg/a.py": cls(5)}, {"pkg/a.py": cls(21)})
    [only] = _about(bad, "Class")
    assert "uses 21" in only and "may use at most 20" in only


def test_coverage_may_not_fall_more_than_the_tolerance(tmp_path):
    files = {"pkg/a.py": "A = 1\n"}
    then = _coverage_json(tmp_path / "then.json", {"pkg/a.py": (1000, 800, 100, 60)})
    for covered, branches, expected in [(799, 60, 0), (798, 60, 1), (800, 59, 1), (700, 40, 2), (900, 90, 0)]:
        now = _coverage_json(tmp_path / "now.json", {"pkg/a.py": (1000, covered, 100, branches)})
        bad, _ = _ratchet(tmp_path / f"{covered}_{branches}", files, {}, coverage=(then, now))
        assert len(bad) == expected, (covered, branches, bad)
    now = _coverage_json(tmp_path / "now.json", {"pkg/a.py": (1000, 700, 100, 40)})
    bad, _ = _ratchet(tmp_path / "words", files, {}, coverage=(then, now))
    assert bad == ["Total line coverage fell from 80.00 % to 70.00 %: test the new code.",
                   "Total branch coverage fell from 60.00 % to 40.00 %: test the new code."]


def test_update_baseline_keeps_the_coverage_when_none_is_given(tmp_path):
    root = _write(tmp_path / "tree", {"pkg/a.py": "A = 1\n"})
    report = _coverage_json(tmp_path / "cov.json", {"pkg/a.py": (10, 8, 4, 2)})
    first = qm.baseline_from(qm.measure(root, "pkg", {}, coverage=report))
    assert first["coverage"] == {"line": 80.0, "branch": 50.0}
    assert qm.baseline_from(qm.measure(root, "pkg", {}), first)["coverage"] == {"line": 80.0, "branch": 50.0}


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
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8"))["functions"]["pkg/a.py::f"]["complexity"] == 13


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


def test_the_committed_baseline_matches_the_script(tmp_path):
    baseline = json.loads((REPO / "quality" / "baseline.json").read_text(encoding="utf-8"))
    expected = {"about", "tools", "functions_above_threshold", "classes_above_threshold", "maintainability",
                "imports", "blast_radius", "duplication", "coverage"}
    assert set(baseline) == expected
    assert all(cc > qm.CC_THRESHOLD for cc in baseline["functions_above_threshold"].values())
    assert all(cbo > qm.CBO_THRESHOLD for cbo in baseline["classes_above_threshold"].values())


@pytest.mark.parametrize("flag", ["--check", "--update-baseline"])
def test_a_missing_coverage_report_is_refused_with_a_sentence(tmp_path, capsys, flag):
    root = _write(tmp_path / "tree", {"pkg/a.py": "A = 1\n"})
    with pytest.raises(SystemExit) as exc:
        _main(root, tmp_path / "q", flag, "--coverage", str(tmp_path / "missing.json"))
    assert exc.value.code == 2
    assert "no coverage report at" in capsys.readouterr().err
