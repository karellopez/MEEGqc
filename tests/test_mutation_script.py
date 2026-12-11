"""scripts/mutation.py without running mutmut: the work folder it prepares,
what it refuses, how it reads mutmut's results back (CONTRIBUTING.md,
"Mutation testing")."""

import importlib.util
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("mutation", REPO / "scripts" / "mutation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mutation = _script()
MODULE = "meg_qc/calculation/metrics/drift_meg_qc.py"


def test_the_work_folder_holds_the_package_the_tests_and_the_chosen_settings(tmp_path, capsys):
    before = sorted(p.name for p in REPO.iterdir())
    work = tmp_path / "work"
    assert mutation.main([MODULE, "--tests", "tests/test_drift.py", "--work", str(work), "--prepare-only"]) == 0
    assert (work / MODULE).read_text(encoding="utf-8") == (REPO / MODULE).read_text(encoding="utf-8")
    assert (work / "tests" / "test_drift.py").is_file() and not list(work.rglob("__pycache__"))
    settings = tomllib.loads((work / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["mutmut"]
    repo_settings = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["mutmut"]
    assert settings == {**repo_settings, "only_mutate": [MODULE],
                        "pytest_add_cli_args_test_selection": ["tests/test_drift.py"]}
    assert sorted(p.name for p in REPO.iterdir()) == before          # nothing written into the repository
    assert "Prepared" in capsys.readouterr().out


@pytest.mark.parametrize("args, words", [
    (["meg_qc/no_such.py", "--tests", "tests/test_drift.py"], "is no module of meg_qc/"),
    ([MODULE, "--tests", "tests/test_no_such.py"], "not in the repository: tests/test_no_such.py"),
    ([MODULE, "--tests", "tests/test_drift.py", "--work", str(REPO / "mutation_work")], "is inside the repository"),
])
def test_what_it_refuses(args, words, capsys):
    with pytest.raises(SystemExit) as exc:
        mutation.main(args + ["--prepare-only"])
    assert exc.value.code == 2 and words in capsys.readouterr().err
    assert not (REPO / "mutation_work").exists()


def test_a_work_folder_that_is_not_empty_is_refused(tmp_path, capsys):
    (tmp_path / "left.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit):
        mutation.main([MODULE, "--tests", "tests/test_drift.py", "--work", str(tmp_path), "--prepare-only"])
    assert "is not empty" in capsys.readouterr().err


SOURCE = '''\
import math


def first(x):
    return x


class Box:
    def size(self, x):
        y = x + 1
        if y > 2:
            return y
        return 0
'''


def test_a_survivor_is_found_on_its_line_of_the_module():
    # mutmut numbers a mutant's diff from its function's first line.
    diff = ("--- pkg/mod.py\n+++ pkg/mod.py\n@@ -2,4 +2,4 @@\n     y = x + 1\n-    if y > 2:\n+    if y >= 2:\n"
            "         return y\n")
    found = mutation.survivor("pkg.mod.xǁBoxǁsize__mutmut_3", diff, {"pkg/mod.py": SOURCE})
    assert found == {"mutant": "pkg.mod.xǁBoxǁsize__mutmut_3", "module": "pkg/mod.py", "line": 11,
                     "from": "if y > 2:", "to": "if y >= 2:"}
    assert mutation._module_of("meg_qc.calculation.eeg_reference.x_parse_pairs__mutmut_16") == \
        ("meg_qc/calculation/eeg_reference.py", "x_parse_pairs")


def test_the_counts_and_the_share_caught():
    counts = mutation._counts(["killed"] * 6 + ["timeout", "survived", "survived", "no tests"])
    assert (counts["mutants"], counts["killed"], counts["survived"], counts["no_tests"]) == (10, 6, 2, 1)
    assert counts["caught_of_tested"] == round(100 * 7 / 9, 1) and counts["caught_of_all"] == 70.0


def test_one_thread_per_numeric_library():
    # A forked mutant crashed in SciPy's SVD with Accelerate's thread pool (Q0).
    assert mutation.ONE_THREAD["VECLIB_MAXIMUM_THREADS"] == mutation.ONE_THREAD["OPENBLAS_NUM_THREADS"] == "1"


def test_mutmut_runs_without_joblib_workers(tmp_path, monkeypatch, capsys):
    """Q2a's defect 3: a test that starts loky workers in mutmut's own process (``n_jobs=2``) made mutmut 3.10.0
    stop with a KeyError when they exited; the runs set ``JOBLIB_MULTIPROCESSING=0`` (and one thread per numeric
    library), and the prepared command says both."""
    seen = []
    monkeypatch.setattr(mutation.subprocess, "run", lambda command, **kw: seen.append((command, kw["env"])) or
                        type("Done", (), {"returncode": 3})())
    assert mutation.main([MODULE, "--tests", "tests/test_drift.py", "--work", str(tmp_path / "run")]) == 3
    ((command, env),) = seen
    assert command[-1] == "run" and env["JOBLIB_MULTIPROCESSING"] == "0" and env["OMP_NUM_THREADS"] == "1"
    assert "mutmut ended with exit code 3 before testing a mutant" in capsys.readouterr().out
    assert mutation.main([MODULE, "--tests", "tests/test_drift.py", "--work", str(tmp_path / "ready"),
                          "--prepare-only"]) == 0
    assert "JOBLIB_MULTIPROCESSING=0 " in capsys.readouterr().out
