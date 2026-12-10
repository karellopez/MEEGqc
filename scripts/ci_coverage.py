#!/usr/bin/env python
"""Coverage measured the way CI measures it, in any environment.

    python scripts/ci_coverage.py [--out DIR] [--parts unit,gui] [--workers N]
        [--as-installed] [--print-hidden]

CI's quality job (``.github/workflows/quality.yml``) installs MEEGqc with its
``dev`` extra only, then runs the tests without data and each GUI test file
in its own process, all appending to one coverage data file. An environment
with more installed (MEGnet's megnet-neuro with PyTorch and Keras, or any
other package) runs other paths: the code MEGnet reaches is covered more,
the code that says MEGnet is missing less, so its coverage report is not
CI's and the floors of ``quality/baseline.json`` (measured CI's way) do not
apply to it.

This script makes such an environment look like CI's for the measurement:
it finds the distributions the ``dev`` extra brings (the requirements of
``pyproject.toml`` and ``dev``, followed through the installed packages'
own requirements, markers evaluated for this Python and system) and hides
every other installed distribution from the test processes. A hidden
package cannot be imported, ``importlib.util.find_spec`` does not find it
and ``importlib.metadata`` does not list it: a ``sitecustomize`` module in
``<out>/site``, put first on ``PYTHONPATH``, so every process the tests start
(pytest's workers, the MEEGqc commands a test runs) gets it too. pip,
setuptools and wheel stay visible: they are the installers' own tools, and
the floors of Q0 were measured with them.

Then it runs what quality.yml runs, with the data file and every report in
``<out>`` (default ``<temp>/meegqc_ci_coverage``): the tests without data
(``--workers N`` > 1 spreads them over N processes with pytest-xdist), each
GUI test file in its own process judged by its exit code, then
``coverage json``. It writes ``<out>/coverage.json``, ``<out>/junit/*.xml``
(for ``quality_metrics.py --junit``), ``<out>/status.json`` (each process:
its exit code and seconds; the hidden distributions) and prints the totals.
Exit 0 when every process passed.

    python scripts/ci_coverage.py --out /tmp/cov
    python scripts/quality_metrics.py --check --base origin/main \\
        --coverage /tmp/cov/coverage.json --junit /tmp/cov/junit/*.xml

``--as-installed`` measures with everything installed (no hiding): what
this environment covers, which is not CI's figure.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement

ROOT = Path(__file__).resolve().parents[1]
#: Never hidden: the installers' own tools (CI's Python has pip; Q0's floors were measured with all three).
KEEP = {"pip", "setuptools", "wheel"}
#: The extra CI installs (quality.yml: ``pip install -e ".[dev]"``).
EXTRA = "dev"
PARTS = ("unit", "gui")
#: How long one test process may take (seconds).
LIMIT = 3600

SITECUSTOMIZE = '''\
"""Written by MEEGqc's scripts/ci_coverage.py: this Python looks like CI's,
which has MEEGqc with its dev extra only. The distributions of hidden.json
beside this file cannot be imported, and importlib.metadata does not find
them. Loaded through PYTHONPATH by every process of a coverage run."""
import importlib.abc
import importlib.metadata as _md
import importlib.util as _util
import json as _json
import re as _re
import sys as _sys
from pathlib import Path as _Path

_HIDDEN = _json.loads(_Path(__file__).with_name("hidden.json").read_text(encoding="utf-8"))
_DISTS = set(_HIDDEN["distributions"])
_MODULES = set(_HIDDEN["modules"])


def _norm(name):
    return _re.sub(r"[-_.]+", "-", name or "").lower()


class _Hide(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in _MODULES:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


_sys.meta_path.insert(0, _Hide())
_distribution, _distributions, _entry_points = _md.distribution, _md.distributions, _md.entry_points
_find_spec = _util.find_spec


def distribution(name):
    if _norm(name) in _DISTS:
        raise _md.PackageNotFoundError(name)
    return _distribution(name)


def distributions(**kwargs):
    return (d for d in _distributions(**kwargs) if _norm(d.metadata["Name"]) not in _DISTS)


def entry_points(**params):
    found = _entry_points(**params)
    return _md.EntryPoints(ep for ep in found if not (ep.dist and _norm(ep.dist.name) in _DISTS))


def version(name):
    return distribution(name).version


def metadata(name):
    return distribution(name).metadata


def find_spec(name, package=None):
    if not name.startswith(".") and name.split(".")[0] in _MODULES:
        return None
    return _find_spec(name, package)


_md.distribution, _md.distributions, _md.entry_points = distribution, distributions, entry_points
_md.version, _md.metadata = version, metadata
_util.find_spec = find_spec
'''


def normalized(name: str) -> str:
    """A distribution's name as packaging compares them (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def dev_requirements(root: Path = ROOT, extra: str = EXTRA) -> list[str]:
    """The requirements CI installs: pyproject.toml's dependencies and its ``extra``."""
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return list(project.get("dependencies", [])) + list(project.get("optional-dependencies", {}).get(extra, []))


def _applies(requirement: Requirement, extras: set[str]) -> bool:
    """A requirement's marker holds for this Python and system, for one of the extras asked of its parent."""
    if requirement.marker is None:
        return True
    return any(requirement.marker.evaluate({"extra": e}) for e in extras | {""})


def closure(requirements: list[str], installed: dict) -> tuple[dict[str, set[str]], set[str]]:
    """The distributions ``requirements`` bring, followed through the installed ones' own
    requirements: ``({name: the extras asked of it}, {required but not installed})``.
    ``installed`` maps normalized names to distributions (their ``requires``)."""
    found: dict[str, set[str]] = {}
    missing: set[str] = set()
    queue = [(text, set()) for text in requirements]
    while queue:
        text, parent_extras = queue.pop()
        try:
            req = Requirement(text)
        except InvalidRequirement:
            continue
        name = normalized(req.name)
        if not _applies(req, parent_extras) or (name in found and set(req.extras) <= found[name]):
            continue
        found.setdefault(name, set()).update(req.extras)
        if name not in installed:
            missing.add(name)
            continue
        queue += [(child, found[name]) for child in installed[name].requires or []]
    return found, missing


def installed_distributions() -> dict:
    """Every distribution of this Python, by normalized name."""
    return {normalized(d.metadata["Name"]): d for d in metadata.distributions() if d.metadata["Name"]}


#: First parts of a distribution's files that are no module: its metadata, scripts and caches.
_NOT_MODULES = ("..", "__pycache__")
_NOT_MODULE_ENDINGS = (".dist-info", ".egg-info", ".pth", ".data")


def _module_name(first: str) -> str | None:
    """The module a file's first path part installs (``x.py`` gives ``x``), None for no module."""
    if first in _NOT_MODULES or first.endswith(_NOT_MODULE_ENDINGS):
        return None
    name = first[:-3] if first.endswith(".py") else first
    return name if name.isidentifier() else None


def top_level_modules(dist) -> set[str]:
    """The modules a distribution installs at the top level (``top_level.txt``, else its files)."""
    text = dist.read_text("top_level.txt")
    if text:
        return {line.strip() for line in text.splitlines() if line.strip()}
    names = {_module_name(item.parts[0]) for item in dist.files or [] if item.parts}
    return names - {None}


def hidden(root: Path = ROOT) -> dict:
    """What CI's environment lacks of this one: ``{"distributions", "modules", "missing"}``."""
    installed = installed_distributions()
    found, missing = closure(dev_requirements(root), installed)
    own = normalized(tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["name"])
    names = sorted(set(installed) - set(found) - KEEP - {own})
    kept = set().union(*(top_level_modules(installed[n]) for n in set(installed) - set(names)))
    modules = set().union(*(top_level_modules(installed[n]) for n in names)) - kept
    return {"distributions": names, "modules": sorted(modules), "missing": sorted(missing)}


def write_site(folder: Path, hide: dict) -> Path:
    """``<folder>/sitecustomize.py`` and its ``hidden.json``."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "hidden.json").write_text(json.dumps(hide, indent=1), encoding="utf-8")
    (folder / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
    return folder


def process_environment(out: Path, site: Path | None) -> dict:
    """The environment of every test process: CI's settings (MEEGqc's commands on PATH, as an
    installation puts them; Qt offscreen), this run's data file and settings folder."""
    env = dict(os.environ)
    env.update(QT_QPA_PLATFORM="offscreen", COVERAGE_FILE=str(out / ".coverage"),
               MEEGQC_SETTINGS_DIR=str(out / "settings"), PYTHONDONTWRITEBYTECODE="1",
               PATH=os.pathsep.join([sysconfig.get_path("scripts"), os.environ.get("PATH", "")]))
    env.pop("MEEGQC_TEST_DATA", None)   # CI's quality job has no fixture bundle: its real-data tests skip
    if site is not None:
        env["PYTHONPATH"] = os.pathsep.join([str(site)] + [p for p in [os.environ.get("PYTHONPATH")] if p])
    return env


def commands(parts: list[str], out: Path, workers: int, root: Path = ROOT) -> list[tuple[str, list[str]]]:
    """(label, argv) of each test process, in CI's order: the tests without data, then each GUI file."""
    base = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--cov", "--cov-report=", "-q"]
    out_ = []
    if "unit" in parts:
        spread = ["-n", str(workers)] if workers > 1 else []
        out_.append(("unit", base + ["tests", "--ignore=tests/gui", "--ignore=tests/realdata", *spread,
                                     f"--basetemp={out / 'pytest_unit'}", f"--junitxml={out / 'junit' / 'unit.xml'}"]))
    if "gui" in parts:
        for path in sorted((root / "tests" / "gui").glob("test_*.py")):
            name = path.stem
            out_.append((f"gui/{name}", base + ["--cov-append", str(path.relative_to(root)),
                                                f"--basetemp={out / 'pytest_gui'}",
                                                f"--junitxml={out / 'junit' / f'gui-{name}.xml'}"]))
    if out_ and "unit" not in parts:
        out_[0][1].remove("--cov-append")   # the first process starts the data file
    return out_


def run(argv: list[str], env: dict, log: Path, root: Path = ROOT) -> tuple[int, float]:
    """One test process, its output in ``log``: (exit code, seconds)."""
    t0 = time.monotonic()
    with open(log, "w", encoding="utf-8") as fh:
        try:
            code = subprocess.run(argv, cwd=root, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=LIMIT).returncode
        except subprocess.TimeoutExpired:
            fh.write(f"\nstopped after {LIMIT} s\n")
            code = 124
    return code, round(time.monotonic() - t0, 1)


def totals(out: Path, env: dict, root: Path = ROOT) -> dict:
    """``coverage json`` of the run, and its totals."""
    target = out / "coverage.json"
    subprocess.run([sys.executable, "-m", "coverage", "json", "-q", "-o", str(target)], cwd=root, env=env,
                   check=True, capture_output=True)
    t = json.loads(target.read_text(encoding="utf-8"))["totals"]
    return {k: t[k] for k in ("covered_lines", "num_statements", "covered_branches", "num_branches",
                              "percent_covered")}


def measure(out: Path, parts: list[str], workers: int, as_installed: bool, root: Path = ROOT) -> dict:
    """Run every part; return the status written to ``<out>/status.json``."""
    for stale in (out / ".coverage", out / "coverage.json"):
        stale.unlink(missing_ok=True)
    for stale in (out / "junit", out / "logs"):
        shutil.rmtree(stale, ignore_errors=True)
    (out / "junit").mkdir(parents=True)
    (out / "logs").mkdir()
    hide = None if as_installed else hidden(root)
    env = process_environment(out, None if hide is None else write_site(out / "site", hide))
    status = {"hidden": hide, "processes": []}
    for label, argv in commands(parts, out, workers, root):
        code, seconds = run(argv, env, out / "logs" / f"{label.replace('/', '-')}.log", root)
        status["processes"].append({"label": label, "exit": code, "seconds": seconds})
        print(f"{label}: exit {code}, {seconds:.0f} s", flush=True)
    status["totals"] = totals(out, env, root)
    for scratch in ("pytest_unit", "pytest_gui"):
        shutil.rmtree(out / scratch, ignore_errors=True)
    (out / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    return status


def _say_hidden(hide: dict | None) -> None:
    if hide is None:
        return
    names = hide["distributions"]
    print(f"hidden: {len(names)} distributions ({', '.join(names[:8])}{' ...' if len(names) > 8 else ''})")
    if hide["missing"]:
        print(f"required by the {EXTRA} extra but not installed here: {', '.join(hide['missing'])}; "
              "CI has them, so this measurement may differ from CI's")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "meegqc_ci_coverage",
                    help="where the data file, coverage.json, junit/ and the logs go")
    ap.add_argument("--parts", default=",".join(PARTS), help="unit, gui or both (default)")
    ap.add_argument("--workers", type=int, default=1, help="test processes for the tests without data (pytest-xdist)")
    ap.add_argument("--as-installed", action="store_true", help="hide nothing: this environment's coverage")
    ap.add_argument("--print-hidden", action="store_true", help="print what would be hidden, run nothing")
    args = ap.parse_args(argv)
    parts = [p for p in args.parts.split(",") if p]
    if not parts or set(parts) - set(PARTS):
        ap.error(f"--parts takes {' and '.join(PARTS)}, comma separated")
    if args.print_hidden:
        print(json.dumps(hidden(), indent=1))
        return 0
    out = args.out.absolute()
    out.mkdir(parents=True, exist_ok=True)
    status = measure(out, parts, args.workers, args.as_installed)
    _say_hidden(status["hidden"])
    t = status["totals"]
    print(f"coverage: {t['covered_lines']}/{t['num_statements']} lines, {t['covered_branches']}/{t['num_branches']} "
          f"branches ({t['percent_covered']:.2f} % together); {out / 'coverage.json'}")
    return 0 if all(p["exit"] == 0 for p in status["processes"]) else 1


if __name__ == "__main__":
    sys.exit(main())
