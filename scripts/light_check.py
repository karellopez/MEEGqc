#!/usr/bin/env python
"""The light check: every check a step of the round runs, in one command
(roadmap M6, step T; decisions 20 and 21).

    python scripts/light_check.py [--base REF] [--parts PARTS] [--skip PARTS]
        [--work DIR] [--data BUNDLE] [--corpus DIR ...] [--workers N] [--datasets NAME,...]

The parts, and what each passes on:

* ``ruff``, ``codespell``: no finding (``ruff check meg_qc tests plugins
  scripts``; ``codespell``).
* ``unit``: the tests without data pass, measured for coverage the way CI's
  quality job measures it (``scripts/ci_coverage.py``: the packages beyond
  the ``dev`` extra hidden), spread over ``--workers`` processes.
* ``gui``: each GUI test file passes in its own process, judged by its exit
  code (coverage appended, as CI does).
* ``quality``: ``scripts/quality_metrics.py --check --base REF`` with that
  coverage passes (``unit`` and ``gui`` run first when it is chosen).
* ``golden``: the five golden runs of the tree (``scripts/golden_runs.py`` on
  the fixture bundle) equal those of the commit ``--base``, order included
  (``compare_outputs.py --strict-order``); the base's runs are built when
  missing.
* ``light``: the light corpus runs (``scripts/corpus_runs.py``: every dataset
  of the corpus, two minutes, two subjects, its reports; the MEGnet run)
  equal those of the base, built when missing.
* ``megnet``: MEGnet's tests pass and ran with MEGnet installed and the
  bundle: every test file whose name names MEGnet, and every test that skips
  where MEGnet is not installed, found by its own skip (its reason names
  MEGnet: :func:`megnet_tests`; never a list kept by hand); the golden G2 run
  (MEGnet always) and the light MEGnet run both made MEGnet's references, and
  its subject report names them. Skipped, said, where MEGnet is not installed
  or there is no bundle. Its tests run while the runs go on (a GUI file in a
  process of its own); its verdict waits for them.

``--parts`` chooses (comma separated, default ``all``; ``code`` = ruff,
codespell, unit, gui, quality; ``runs`` = golden, light, megnet); ``--skip``
leaves parts out (a step that changes only the reports: ``--skip light``).
The runs go on in the background while the tests run. At the end a summary
gives each part's verdict, its time and, for a failure, a sentence that says
what; it is written to ``<work>/summary.md`` and ``summary.json``. Exit 0 when
no part failed.

The bundle is ``--data`` or ``MEEGQC_TEST_DATA``; the corpus ``--corpus`` or
``MEEGQC_CORPUS``; a part that needs one and has none is skipped, said. The
work folder (``--work``, else ``MEEGQC_LIGHT_WORK``, else
``<temp>/meegqc_light``) keeps the base's runs between checks: a check after
the base moved builds the new base's runs once.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
ORDER = ("ruff", "codespell", "unit", "gui", "quality", "golden", "light", "megnet")
PRESETS = {"all": ORDER, "code": ("ruff", "codespell", "unit", "gui", "quality"),
           "runs": ("golden", "light", "megnet")}
VARIANTS = ("G1", "G2", "G3", "G4", "G5")
#: How a test that needs MEGnet says why it skips where MEGnet is not installed: its skip's reason (or its skipif
#: condition, or the module importorskip asks for) names MEGnet as MEEGqc's texts name it, or its settings section.
MEGNET_NAMED = re.compile(r"MEGnet|MEGNET")
#: The calls and marks that skip a test.
SKIPS = ("skip", "skipif", "importorskip")
#: How long one command of a part may take (seconds).
LIMIT = 3600


def _sibling(name: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@dataclass
class Result:
    part: str
    verdict: str = "pass"           # pass, fail or skip
    seconds: float = 0.0
    sentence: str = ""
    details: dict = field(default_factory=dict)


def run(argv: list, log: Path, env: dict | None = None, cwd: Path = REPO) -> int:
    """A command, its output in ``log``; its exit code (124 when it ran out of time)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as fh:
        try:
            return subprocess.run(argv, cwd=cwd, env=env or dict(os.environ), stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=LIMIT).returncode
        except subprocess.TimeoutExpired:
            fh.write(f"\nstopped after {LIMIT} s\n")
            return 124


def last_lines(log: Path, n: int = 3) -> str:
    lines = [x.strip() for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    return " | ".join(lines[-n:])


def junit_cases(paths) -> dict:
    """{"failed": [test ids], "skipped": [(test id, reason)], "run": count} of pytest JUnit files."""
    out = {"failed": [], "skipped": [], "run": 0}
    for path in paths:
        if not Path(path).is_file():
            continue
        for case in ET.parse(path).getroot().iter("testcase"):
            out["run"] += 1
            name = f"{case.get('classname', '')}::{case.get('name', '')}"
            if case.find("failure") is not None or case.find("error") is not None:
                out["failed"].append(name)
            elif (skip := case.find("skipped")) is not None:
                out["skipped"].append((name, skip.get("message", "")))
    return out


def failed_sentence(what: str, cases: dict, log: Path) -> str:
    if cases["failed"]:
        shown = ", ".join(cases["failed"][:5])
        return f"{what}: {len(cases['failed'])} test(s) failed: {shown}{' ...' if len(cases['failed']) > 5 else ''}"
    return f"{what} did not pass: {last_lines(log)}"


# ---- MEGnet's tests, found in the tests' own code ------------------------------------------------

def _skips_naming_megnet(node: ast.AST, source: str) -> bool:
    """Whether ``node`` (a function with its decorators, or a statement) holds a skip whose reason or condition
    names MEGnet (:data:`MEGNET_NAMED`)."""
    for call in ast.walk(node):
        func = getattr(call, "func", None)
        name = getattr(func, "attr", getattr(func, "id", ""))
        if isinstance(call, ast.Call) and name in SKIPS and MEGNET_NAMED.search(
                ast.get_source_segment(source, call) or ""):
            return True
    return False


def _parsed(path: Path) -> tuple[ast.Module, str]:
    source = path.read_text(encoding="utf-8")
    return ast.parse(source), source


def _tests_of(tree: ast.Module):
    """``(node id within the file, the function)`` of every test function and test method of a module."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
            yield node.name, node
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            yield from ((f"{node.name}::{f.name}", f) for f in node.body
                        if isinstance(f, ast.FunctionDef) and f.name.startswith("test"))


def _fixtures_naming_megnet(tree: ast.Module, source: str) -> set[str]:
    """The fixtures of a module (a conftest's too) that skip naming MEGnet."""
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef)
            and any("fixture" in ast.unparse(d) for d in node.decorator_list) and _skips_naming_megnet(node, source)}


def _conftest_fixtures(path: Path, root: Path) -> set[str]:
    """The fixtures naming MEGnet of every conftest.py a test file sees (its folder's and those above, to tests/)."""
    found, folder = set(), path.parent
    while folder == root / "tests" or (root / "tests") in folder.parents:
        if (folder / "conftest.py").is_file():
            found |= _fixtures_naming_megnet(*_parsed(folder / "conftest.py"))
        folder = folder.parent
    return found


def _skipping_tests(path: Path, root: Path) -> list[str]:
    """The node ids of a test file that skip where MEGnet is not installed: the file itself when a statement
    at its top skips naming MEGnet (``pytest.skip(..., allow_module_level=True)``, ``pytestmark``), else each
    test whose own code, or a fixture it asks for, does."""
    tree, source = _parsed(path)
    rel = path.relative_to(root).as_posix()
    if any(_skips_naming_megnet(node, source) for node in tree.body
           if not isinstance(node, (ast.FunctionDef, ast.ClassDef))):
        return [rel]
    fixtures = _fixtures_naming_megnet(tree, source) | _conftest_fixtures(path, root)
    return [f"{rel}::{name}" for name, func in _tests_of(tree)
            if _skips_naming_megnet(func, source) or fixtures & {a.arg for a in func.args.args}]


def megnet_tests(root: Path = REPO) -> dict:
    """The tests MEGnet's part runs, found in the tests' own code, never in a list kept by hand (C5.4: a hand-kept
    list missed a test of ``tests/test_ecg_eog_reference.py`` for weeks): ``{"named": every test file whose name
    names MEGnet, "skipping": the node ids of every other test that skips where MEGnet is not installed, by
    :func:`_skipping_tests`}``, paths relative to ``root``."""
    paths = sorted((root / "tests").rglob("test_*.py"))
    named = [p.relative_to(root).as_posix() for p in paths if "megnet" in p.name.lower()]
    skipping = [nid for p in paths if p.relative_to(root).as_posix() not in named
                for nid in _skipping_tests(p, root)]
    return {"named": named, "skipping": skipping}


def processes_for(node_ids: list[str]) -> list[tuple[str, list[str]]]:
    """``(label, node ids)`` of each pytest process that runs ``node_ids``: the GUI files each in a process of
    its own (as CI runs them: a process can crash after its last test passed), the others together."""
    gui: dict[str, list[str]] = {}
    other = []
    for nid in node_ids:
        path = nid.split("::")[0]
        (gui.setdefault(Path(path).stem, []) if path.startswith("tests/gui/") else other).append(nid)
    return ([("tests", other)] if other else []) + [(f"gui-{stem}", ids) for stem, ids in sorted(gui.items())]


# ---- the parts -------------------------------------------------------------------------------

class Check:
    """One light check: its options, its work folder, and each part's result."""

    def __init__(self, args):
        self.args = args
        self.work = args.work.absolute()
        self.logs = self.work / "logs"
        self.coverage = self.work / "coverage"
        self.results: dict[str, Result] = {}
        self.env = dict(os.environ, QT_QPA_PLATFORM="offscreen",
                        MEEGQC_SETTINGS_DIR=str(self.work / "settings"),
                        PATH=os.pathsep.join([sysconfig.get_path("scripts"), os.environ.get("PATH", "")]))

    def timed(self, part: str, func) -> Result:
        t0 = time.monotonic()
        try:
            result = func()
        except (Exception, SystemExit) as exc:  # a part that breaks is a failed part, said; the others go on
            result = Result(part, "fail", sentence=f"{part} could not run: {type(exc).__name__}: {exc}")
        result.seconds = result.seconds or round(time.monotonic() - t0, 1)   # a part may time itself
        self.results[part] = result
        print(f"[{time.strftime('%H:%M:%S')}] {part}: {result.verdict} ({result.seconds:.0f} s)"
              + (f": {result.sentence}" if result.sentence else ""), flush=True)
        return result

    # ruff, codespell
    def ruff(self) -> Result:
        log = self.logs / "ruff.log"
        code = run([sys.executable, "-m", "ruff", "check", "meg_qc", "tests", "plugins", "scripts"], log)
        return Result("ruff") if code == 0 else Result("ruff", "fail", sentence=f"ruff: {last_lines(log, 4)}")

    def codespell(self) -> Result:
        log = self.logs / "codespell.log"
        code = run([sys.executable, "-m", "codespell_lib"], log)
        return Result("codespell") if code == 0 else \
            Result("codespell", "fail", sentence=f"codespell: {last_lines(log, 4)}")

    # unit, gui: one coverage run
    def tests(self) -> tuple[Result, Result]:
        parts = [p for p in ("unit", "gui") if p in self.args.chosen or "quality" in self.args.chosen]
        run([sys.executable, str(HERE / "ci_coverage.py"), "--out", str(self.coverage), "--parts", ",".join(parts),
             "--workers", str(self.args.workers)], self.logs / "coverage.log", env=dict(os.environ))
        status = json.loads((self.coverage / "status.json").read_text(encoding="utf-8"))
        unit = [p for p in status["processes"] if p["label"] == "unit"]
        gui = [p for p in status["processes"] if p["label"].startswith("gui/")]
        return (self._verdict("unit", unit, [self.coverage / "junit" / "unit.xml"]),
                self._verdict("gui", gui, sorted((self.coverage / "junit").glob("gui-*.xml"))))

    def _verdict(self, name: str, procs: list[dict], junit: list[Path]) -> Result:
        """A test part's verdict from its processes' exit codes, the failures named from their JUnit files."""
        res = Result(name, seconds=round(sum(p["seconds"] for p in procs), 1))
        cases = junit_cases(junit)
        res.details = {"tests run": cases["run"], "skipped": len(cases["skipped"]), "processes": procs}
        bad = [p for p in procs if p["exit"] != 0]
        if not procs:
            res.verdict, res.sentence = "skip", f"{name}: not run"
        elif bad and cases["failed"]:
            res.verdict, res.sentence = "fail", failed_sentence(name, cases, Path())
        elif bad:
            res.verdict = "fail"
            res.sentence = f"{name}: {', '.join(p['label'] for p in bad)} exited with {bad[0]['exit']}: " + \
                last_lines(self.coverage / "logs" / f"{bad[0]['label'].replace('/', '-')}.log")
        return res

    def quality(self) -> Result:
        log = self.logs / "quality.log"
        junit = sorted(str(p) for p in (self.coverage / "junit").glob("*.xml"))
        argv = [sys.executable, str(HERE / "quality_metrics.py"), "--check", "--base", self.args.base,
                "--out", str(self.work / "quality")]
        if (self.coverage / "coverage.json").is_file():
            argv += ["--coverage", str(self.coverage / "coverage.json")] + (["--junit", *junit] if junit else [])
        code = run(argv, log)
        if code == 0:
            return Result("quality")
        text = log.read_text(encoding="utf-8", errors="replace").splitlines()
        sentences = [x[len("Regression: "):] for x in text if x.startswith("Regression: ")] or [last_lines(log)]
        return Result("quality", "fail", sentence=f"quality: {len(sentences)} regression(s): {sentences[0]}",
                      details={"regressions": sentences})

    # golden
    def golden(self) -> Result:
        data = self.args.data
        if not data or not Path(data).is_dir():
            return Result("golden", "skip", sentence="golden: no fixture bundle (--data or MEEGQC_TEST_DATA)")
        explain = _sibling("explain_outputs")
        work = self.work / "golden"
        sha = _sibling("corpus_runs").commit_of(self.args.base)
        ref = f"ref-{sha[:12]}"
        if not self._golden_complete(work, ref):
            self._golden_clear(work, ref)
            run([sys.executable, str(HERE / "golden_runs.py"), "--ref", sha, "--tag", ref, "--work", str(work),
                 "--data", str(data)], self.logs / "golden_reference.log", env=self.env)
        self._golden_clear(work, "tree")
        code = run([sys.executable, str(HERE / "golden_runs.py"), "--tree", str(REPO), "--tag", "tree",
                    "--work", str(work), "--data", str(data)], self.logs / "golden_tree.log", env=self.env)
        if code != 0:
            return Result("golden", "fail", sentence=f"golden: a run of the tree failed: "
                                                     f"{last_lines(self.logs / 'golden_tree.log')}")
        corpus = _sibling("corpus_runs")

        def compared(variant):
            return variant, corpus.explain_in_process(work / f"out_{ref}" / variant, work / "out_tree" / variant,
                                                      [work / f"tree_{ref}", REPO], self.logs / f"golden_{variant}",
                                                      strict=True)
        with ThreadPoolExecutor(max_workers=len(VARIANTS)) as pool:
            found = dict(pool.map(compared, VARIANTS))
        differ, details = [], {}
        for variant, (code, explained) in found.items():
            lines = explain.report_lines(explained["groups"]) if code == 1 else []
            details[variant] = {"equal": code == 0, "lines": lines}
            if code:
                differ.append(f"{variant} ({lines[1].strip() if len(lines) > 1 else explained})")
        details["megnet_G2"] = corpus.megnet_seen(work / "out_tree" / "G2")
        if differ:
            return Result("golden", "fail", sentence="golden: differs from the base: " + "; ".join(differ),
                          details=details)
        return Result("golden", details=details)

    @staticmethod
    def _golden_complete(work: Path, tag: str) -> bool:
        summary = work / "logs" / tag / f"summary_{'_'.join(VARIANTS)}.json"
        if not summary.is_file():
            return False
        return all(step["rc"] == 0 for step in json.loads(summary.read_text(encoding="utf-8"))["steps"])

    @staticmethod
    def _golden_clear(work: Path, tag: str) -> None:
        for folder in (work / f"out_{tag}", work / f"tree_{tag}", *(work / k / tag for k in
                                                                     ("data", "configs", "cwd", "settings", "logs",
                                                                      "meta"))):
            shutil.rmtree(folder, ignore_errors=True)

    # light
    def light(self) -> Result:
        if not self.args.corpus:
            return Result("light", "skip", sentence="light: no corpus (--corpus or MEEGQC_CORPUS)")
        log = self.logs / "light.log"
        path = self.work / "corpus" / "light" / "comparison.json"
        path.unlink(missing_ok=True)                    # never an earlier check's comparison
        argv = [sys.executable, str(HERE / "corpus_runs.py"), "--base", self.args.base, "--work",
                str(self.work / "corpus"), "--corpus", *map(str, self.args.corpus)]
        argv += ["--datasets", self.args.datasets] if self.args.datasets else []
        code = run(argv, log, env=dict(os.environ))
        if not path.is_file():
            return Result("light", "fail", sentence=f"light: no comparison: {last_lines(log)}")
        comparison = json.loads(path.read_text(encoding="utf-8"))
        details = {"comparison": str(path.with_suffix(".md")), "runs": {r["run"]: r for r in comparison["runs"]}}
        if code == 0:
            return Result("light", details=details)
        return Result("light", "fail", sentence=light_sentence(comparison["runs"]), details=details)

    # megnet: its tests run while the runs go on; its verdict waits for the runs
    def megnet_tests(self) -> None:
        if importlib.util.find_spec("MEGnet") is not None:
            t0 = time.monotonic()
            self.megnet_problems = self._megnet_tests()
            self.megnet_seconds = round(time.monotonic() - t0, 1)

    def megnet(self) -> Result:
        if importlib.util.find_spec("MEGnet") is None:
            return Result("megnet", "skip", sentence="megnet: MEGnet is not installed in this Python "
                                                      "(pip install -e \".[dev,megnet]\")")
        if not self.args.data:
            return Result("megnet", "skip", sentence="megnet: no fixture bundle (--data or MEEGQC_TEST_DATA)")
        if not hasattr(self, "megnet_problems"):
            self.megnet_tests()
        problems = self.megnet_problems + self._megnet_runs()
        found = getattr(self, "megnet_found", {})
        ran = (f"{found.get('tests_run', 0)} test(s) run with MEGnet: the files named for it "
               f"({len(found.get('named', []))}) and what skips without it ({len(found.get('skipping', []))} "
               f"test(s) or file(s))")
        return Result("megnet", "fail" if problems else "pass", seconds=getattr(self, "megnet_seconds", 0.0),
                      sentence="megnet: " + "; ".join(problems + [ran]), details={"tests": found})

    def _megnet_runs(self) -> list[str]:
        """What the golden G2 run and the light MEGnet run show of MEGnet, when they ran."""
        out = []
        golden = self.results.get("golden")
        if golden is not None and golden.verdict != "skip" and not _shows_megnet(golden.details.get("megnet_G2")):
            out.append(f"the golden G2 run shows no MEGnet reference ({golden.details.get('megnet_G2')})")
        light = self.results.get("light")
        if light is not None and light.verdict != "skip":
            run_ = light.details.get("runs", {}).get("megnet", {})
            if run_.get("verdict") != "equal" or not _shows_megnet(run_.get("megnet")):
                out.append(f"the light MEGnet run: {run_.get('verdict', 'missing')}, {run_.get('megnet')}")
        return out

    def _megnet_tests(self) -> list[str]:
        """MEGnet's tests (:func:`megnet_tests`) run with MEGnet installed and the bundle: their problems (a
        failure, a process that crashed, a test still skipped for MEGnet); what ran in ``megnet_found``."""
        if not self.args.data:
            return []
        found = megnet_tests()
        env = dict(self.env, MEEGQC_TEST_DATA=str(self.args.data))
        failed, junits = [], []
        shutil.rmtree(self.work / "megnet_junit", ignore_errors=True)     # never an earlier check's results
        for label, ids in processes_for(found["named"] + found["skipping"]):
            junits.append(self.work / "megnet_junit" / f"{label}.xml")
            log = self.logs / f"megnet_{label}.log"
            if run([sys.executable, "-m", "pytest", *ids, "-q", "-p", "no:cacheprovider", "-rs",
                    f"--basetemp={self.work / 'pytest_megnet'}", f"--junitxml={junits[-1]}"], log, env=env):
                failed.append(log)
        shutil.rmtree(self.work / "pytest_megnet", ignore_errors=True)
        cases = junit_cases(junits)
        self.megnet_found = dict(found, tests_run=cases["run"])
        out = [failed_sentence("MEGnet's tests", cases, failed[0])] if failed else []
        skipped = [name for name, reason in cases["skipped"] if MEGNET_NAMED.search(reason)]
        return out + ([f"{len(skipped)} of MEGnet's tests skipped: {skipped[0]}"] if skipped else [])


def light_sentence(runs: list[dict]) -> str:
    """The runs not equal to the base's, each with its first kind of difference or why it failed."""
    bad = [r for r in runs if r["verdict"] != "equal"]
    words = [f"{r['run']} {r['verdict']}" + (f" ({r['lines'][1].strip()})" if len(r.get("lines", [])) > 1 else "")
             + (f" ({r['detail']})" if r.get("detail") else "") for r in bad]
    return f"light: {len(bad)} run(s) not equal to the base: " + "; ".join(words[:4])


def _shows_megnet(seen: dict | None) -> bool:
    """MEGnet ran: its files in the calculation, its reference named in a subject report."""
    return bool(seen and seen.get("files") and seen.get("report_names_its_reference"))


# ---- running and the summary -----------------------------------------------------------------

def _words(text: str) -> list[str]:
    words = [w for w in text.split(",") if w]
    unknown = [w for w in words if w not in PRESETS and w not in ORDER]
    if unknown:
        raise SystemExit(f"no part {unknown[0]!r}; the parts are {', '.join(ORDER)} (or {', '.join(PRESETS)})")
    return words


def chosen_parts(text: str, skip: str) -> list[str]:
    """The parts ``--parts`` names (presets expanded) but those ``--skip`` names, in their order."""
    chosen = {p for w in _words(text) for p in PRESETS.get(w, (w,))}
    left_out = {p for w in _words(skip) for p in PRESETS.get(w, (w,))}
    return [p for p in ORDER if p in chosen and p not in left_out]


def run_check(check: Check) -> dict:
    chosen = check.args.chosen
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as background:
        runs = background.submit(_runs, check, chosen)
        for part in ("ruff", "codespell"):
            if part in chosen:
                check.timed(part, getattr(check, part))
        if {"unit", "gui", "quality"} & set(chosen):
            _tests(check, chosen)
        if "quality" in chosen:
            check.timed("quality", check.quality)
        if "megnet" in chosen:
            check.megnet_tests()
        runs.result()
    if "megnet" in chosen:
        check.timed("megnet", check.megnet)
    return {"base": check.args.base, "parts": [asdict(check.results[p]) for p in ORDER if p in check.results],
            "wall_seconds": round(time.monotonic() - t0, 1)}


def _runs(check: Check, chosen: list[str]) -> None:
    """The golden and the light runs, in the background while the tests run."""
    for part in ("golden", "light"):
        if part in chosen:
            check.timed(part, getattr(check, part))


def _tests(check: Check, chosen: list[str]) -> None:
    """One coverage run gives the unit and gui verdicts (both run when quality needs the coverage)."""
    for res in check.tests():
        if res.part in chosen:
            check.results[res.part] = res
            print(f"[{time.strftime('%H:%M:%S')}] {res.part}: {res.verdict} ({res.seconds:.0f} s)"
                  + (f": {res.sentence}" if res.sentence else ""), flush=True)


def summary_lines(summary: dict) -> list[str]:
    lines = [f"Light check against {summary['base']}: wall time {summary['wall_seconds']:.0f} s", "",
             "| Part | Verdict | Seconds | What |", "|---|---|---:|---|"]
    for p in summary["parts"]:
        lines.append(f"| {p['part']} | {p['verdict']} | {p['seconds']:.0f} | {p['sentence']} |")
    failed = [p["part"] for p in summary["parts"] if p["verdict"] == "fail"]
    lines += ["", f"Verdict: {'FAILED (' + ', '.join(failed) + ')' if failed else 'passed'}."]
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="HEAD", help="the commit the step started from (default HEAD)")
    ap.add_argument("--parts", default="all", help=f"comma separated: {', '.join(ORDER)}, or all, code, runs")
    ap.add_argument("--skip", default="", help="parts left out, comma separated")
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("MEEGQC_LIGHT_WORK") or
                                                      Path(tempfile.gettempdir()) / "meegqc_light"))
    ap.add_argument("--data", type=Path, default=os.environ.get("MEEGQC_TEST_DATA"),
                    help="the fixture bundle (default MEEGQC_TEST_DATA)")
    ap.add_argument("--corpus", nargs="+", type=Path,
                    default=[Path(p) for p in os.environ.get("MEEGQC_CORPUS", "").split(os.pathsep) if p])
    ap.add_argument("--workers", type=int, default=4, help="test processes for the tests without data")
    ap.add_argument("--datasets", default="", help="the light runs of these datasets only, comma separated")
    args = ap.parse_args(argv)
    args.chosen = chosen_parts(args.parts, args.skip)
    args.work.mkdir(parents=True, exist_ok=True)
    summary = run_check(Check(args))
    lines = summary_lines(summary)
    (args.work / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    (args.work / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 1 if any(p["verdict"] == "fail" for p in summary["parts"]) else 0


if __name__ == "__main__":
    sys.exit(main())
