#!/usr/bin/env python
"""Mutation testing of chosen modules with chosen tests (mutmut, a developer tool).

    python scripts/mutation.py MODULE [MODULE ...] --tests TEST [TEST ...]
        [--work FOLDER] [--max-children N] [--prepare-only]

mutmut changes a module's code in small ways, one change (a "mutant") at a
time: a ``<`` made ``<=``, a number plus one, an ``and`` made ``or``, a value
made ``None``, a text changed. For each mutant it runs the tests that reach
the changed function. A mutant the tests fail on is caught ("killed"); one
they pass ("survived") is either a gap in the tests or a change no input can
tell apart from the original (an "equivalent" mutant).

mutmut writes its copies and its results into ``mutants/`` in the folder it
is started in, and reads its settings from the ``pyproject.toml`` there. So
this script copies ``meg_qc/``, ``tests/`` and ``pyproject.toml`` into a work
folder (a new temporary folder unless ``--work`` names one outside the
repository), adds the chosen modules and tests to the copy's
``[tool.mutmut]`` (beside the repository's own settings), and runs
``mutmut run`` there. Nothing is written into the repository.

At the end it prints, and writes into ``<work>/mutation.json``: per module
and in all, the mutants made, caught, survived, timed out and not reached by
the chosen tests, the share caught, and every survivor with its line and its
change. The work folder is kept: ``python -m mutmut browse`` started in it
shows every mutant.

    python scripts/mutation.py meg_qc/calculation/eeg_reference.py \\
        --tests tests/test_eeg_reference.py
"""

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "meg_qc"
#: Left out of the copies: caches, and the test runner's local output (tests/run_local.py).
IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "_local")
#: One thread for the numeric libraries. mutmut forks a process per mutant from one that has run
#: the tests, and a thread pool of Accelerate or OpenBLAS does not survive a fork: on macOS a
#: forked mutant crashed in scipy's SVD, so 190 of eeg_reference.py's 1,100 mutants were
#: reported as crashes, most of them survivors (Q0, 2026-12-10).
ONE_THREAD = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}
#: No worker processes for joblib. mutmut runs the tests once in its own process before it forks
#: the mutants, and a test that starts joblib's loky workers there (``n_jobs=2``) leaves them as
#: children of that process: when one exits, mutmut 3.10.0's wait for its mutants collects it
#: and stops with a KeyError (Q2a, 2026-12-11). joblib then runs those cases one after the
#: other, with the same results.
NO_JOBLIB_WORKERS = {"JOBLIB_MULTIPROCESSING": "0"}
#: mutmut's words for what became of a mutant, grouped: caught (a test failed, or the tests ran
#: too long), survived, and not tested (no chosen test reaches the function, or it was skipped).
CAUGHT = {"killed", "timeout", "caught by type check"}
MISSED = {"survived", "suspicious", "segfault"}


def _toml(value) -> str:
    """A TOML value of the kinds [tool.mutmut] holds (text, numbers, booleans and lists of them)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    raise ValueError(f"[tool.mutmut] holds a value this script cannot write: {value!r}")


def mutmut_settings(pyproject: str, modules: list[str], tests: list[str]) -> str:
    """pyproject.toml's text with its [tool.mutmut] table holding the
    repository's settings, the modules to mutate and the tests to run."""
    settings = dict(tomllib.loads(pyproject).get("tool", {}).get("mutmut", {}))
    settings["only_mutate"] = modules
    settings["pytest_add_cli_args_test_selection"] = tests
    kept, inside = [], False
    for line in pyproject.splitlines(keepends=True):
        header = line.strip()
        if header.startswith("[") and header.endswith("]") and not header.startswith("[["):
            inside = header == "[tool.mutmut]"
        if not inside:
            kept.append(line)
    table = "[tool.mutmut]\n" + "".join(f"{key} = {_toml(value)}\n" for key, value in settings.items())
    return "".join(kept).rstrip("\n") + "\n\n" + table


def prepare(work: Path, modules: list[str], tests: list[str]) -> None:
    """The work folder: the package, the tests and the settings, copied."""
    shutil.copytree(ROOT / PACKAGE, work / PACKAGE, ignore=IGNORED)
    shutil.copytree(ROOT / "tests", work / "tests", ignore=IGNORED)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    (work / "pyproject.toml").write_text(mutmut_settings(pyproject, modules, tests), encoding="utf-8")


def _mutmut(work: Path, *args: str, env: dict) -> str:
    run = subprocess.run([sys.executable, "-m", "mutmut", *args], cwd=work, env=env, text=True, encoding="utf-8",
                         errors="replace", capture_output=True, check=False)
    return run.stdout


def _function_spans(source: str) -> dict[str, tuple[int, int]]:
    """mutmut's name of every function of a module (``x_name``,
    ``xǁClassǁmethod``), with its first and last line."""
    spans: dict[str, tuple[int, int]] = {}

    def walk(node: ast.AST, cls: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                walk(child, child.name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"xǁ{cls}ǁ{child.name}" if cls else f"x_{child.name}"
                spans.setdefault(name, (child.lineno, child.end_lineno))

    walk(ast.parse(source), None)
    return spans


def _changed_rows(diff: str) -> tuple[int, list[str], list[str]]:
    """(the hunk's first line in the function, the lines removed, the lines added) of a mutant's diff."""
    start, removed, added = 1, [], []
    for row in diff.splitlines():
        hunk = re.match(r"^@@ -(\d+)", row)
        if hunk:
            start = int(hunk[1])
        elif row.startswith("-") and not row.startswith("---"):
            removed.append(row[1:])
        elif row.startswith("+") and not row.startswith("+++"):
            added.append(row[1:])
    return start, removed, added


def _module_of(name: str) -> tuple[str, str]:
    """(the module's path, mutmut's name of the function) of a mutant's name
    (``meg_qc.calculation.x.xǁClassǁmethod__mutmut_3``)."""
    module, _, mangled = name.rsplit("__mutmut_", 1)[0].rpartition(".")
    return module.replace(".", "/") + ".py", mangled


def survivor(name: str, diff: str, sources: dict[str, str]) -> dict:
    """A surviving mutant: its module, the line of the module it changes, and the change.

    mutmut numbers a mutant's diff from its function's first line, so the
    line is found in the module, inside the function, by its text."""
    module, mangled = _module_of(name)
    start, removed, added = _changed_rows(diff)
    lines = sources[module].splitlines()
    first, last = _function_spans(sources[module]).get(mangled, (1, len(lines)))
    hits = [n for n in range(first, last + 1) if removed and lines[n - 1].strip() == removed[0].strip()]
    line = min(hits, key=lambda n: abs(n - first - start + 1)) if hits else first
    return {"mutant": name, "module": module, "line": line, "from": " / ".join(r.strip() for r in removed),
            "to": " / ".join(a.strip() for a in added)}


def _counts(statuses: list[str]) -> dict:
    c = Counter(statuses)
    caught, missed = sum(c[s] for s in CAUGHT), sum(c[s] for s in MISSED)
    return {"mutants": len(statuses), "killed": c["killed"], "survived": c["survived"], "timeout": c["timeout"],
            "no_tests": c["no tests"], "skipped": c["skipped"], "suspicious": c["suspicious"],
            "segfault": c["segfault"],
            "caught_of_tested": round(100 * caught / (caught + missed), 1) if caught + missed else None,
            "caught_of_all": round(100 * caught / len(statuses), 1) if statuses else None}


def results(work: Path, env: dict) -> dict:
    """The run's numbers, per module and in all, and its survivors, read back from mutmut."""
    listed = _mutmut(work, "results", "--all", "true", env=env)
    status = dict(re.findall(r"^\s+(\S+): (.+?)\s*$", listed, flags=re.MULTILINE))
    by_module = defaultdict(list)
    for name, state in status.items():
        by_module[_module_of(name)[0]].append(state)
    sources = {m: (work / m).read_text(encoding="utf-8") for m in by_module}
    survivors = [survivor(n, _mutmut(work, "show", n, env=env), sources)
                 for n in sorted(n for n, s in status.items() if s in MISSED)]
    for s in survivors:
        s["status"] = status[s["mutant"]]
    return {**_counts(list(status.values())), "modules": {m: _counts(s) for m, s in sorted(by_module.items())},
            "survivors": sorted(survivors, key=lambda s: (s["module"], s["line"], s["mutant"]))}


def _work_folder(parser: argparse.ArgumentParser, chosen: Path | None) -> Path:
    work = chosen.resolve() if chosen else Path(tempfile.mkdtemp(prefix="meegqc-mutation-"))
    if work.is_relative_to(ROOT):
        parser.error(f"the work folder {work} is inside the repository: mutmut would write its files there")
    if chosen and work.exists() and any(work.iterdir()):
        parser.error(f"the work folder {work} is not empty")
    work.mkdir(parents=True, exist_ok=True)
    return work


def _chosen(parser: argparse.ArgumentParser, modules: list[str], tests: list[str]) -> tuple[list[str], list[str]]:
    """The modules and the tests, as POSIX paths from the repository, checked."""
    modules = [Path(m).as_posix() for m in modules]
    for module in modules:
        if not (module.startswith(PACKAGE + "/") and module.endswith(".py") and (ROOT / module).is_file()):
            parser.error(f"{module} is no module of {PACKAGE}/: give its path from the repository, as "
                         f"{PACKAGE}/calculation/eeg_reference.py")
    tests = [Path(t.split("::")[0]).as_posix() + t[len(t.split("::")[0]):] for t in tests]
    missing = [t for t in tests if not (ROOT / t.split("::")[0]).exists()]
    if missing:
        parser.error(f"not in the repository: {', '.join(missing)}")
    return modules, tests


def _print(found: dict, work: Path) -> None:
    print(f"\n{found['mutants']} mutants: {found['killed']} caught, {found['timeout']} timed out, "
          f"{found['survived']} survived, {found['no_tests']} not reached by the chosen tests; caught "
          f"{found['caught_of_tested']} % of those the tests reach ({found['caught_of_all']} % of all), in "
          f"{found['seconds']} s.")
    for module, c in found["modules"].items():
        print(f"  {module}: {c['mutants']} mutants, {c['killed']} caught, {c['survived']} survived, "
              f"{c['no_tests']} not reached; {c['caught_of_tested']} % of those reached")
    for s in found["survivors"]:
        print(f"  {s['status']}: {s['module']}:{s['line']}: {s['from']}  ->  {s['to']}")
    print(f"Written: {work / 'mutation.json'}; browse the mutants with 'python -m mutmut browse' in {work}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("modules", nargs="+", help="modules of meg_qc/ to mutate (paths, as meg_qc/x/y.py)")
    parser.add_argument("--tests", nargs="+", required=True, help="the tests to run (files or pytest node ids)")
    parser.add_argument("--work", type=Path, help="the work folder (new temporary folder by default)")
    parser.add_argument("--max-children", type=int, help="mutants tested at once (mutmut's default: every CPU)")
    parser.add_argument("--prepare-only", action="store_true", help="copy and configure, print the command, stop")
    args = parser.parse_args(argv)
    modules, tests = _chosen(parser, args.modules, args.tests)
    work = _work_folder(parser, args.work)
    prepare(work, modules, tests)
    command = [sys.executable, "-m", "mutmut", "run"] + (["--max-children", str(args.max_children)]
                                                          if args.max_children else [])
    print(f"Work folder: {work}\nMutating {', '.join(modules)} with {', '.join(tests)}.")
    if args.prepare_only:
        variables = " ".join(f"{k}={v}" for k, v in {**ONE_THREAD, **NO_JOBLIB_WORKERS}.items())
        print(f"Prepared; run in the work folder: {variables} " + " ".join(command))
        return 0
    # The tests' settings in the work folder (tests/conftest.py sets one per session), Qt offscreen.
    env = {**os.environ, **ONE_THREAD, **NO_JOBLIB_WORKERS, "MEEGQC_SETTINGS_DIR": str(work / "settings"),
           "QT_QPA_PLATFORM": "offscreen"}
    started = time.monotonic()
    run = subprocess.run(command, cwd=work, env=env, check=False)
    if not (work / "mutants" / "mutmut-stats.json").exists():
        print(f"mutmut ended with exit code {run.returncode} before testing a mutant: its output is above.")
        return run.returncode or 1
    found = {**results(work, env), "chosen_modules": modules, "tests": tests,
             "seconds": round(time.monotonic() - started), "mutmut_exit_code": run.returncode}
    (work / "mutation.json").write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    _print(found, work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
