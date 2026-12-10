#!/usr/bin/env python
"""Released outputs: the output folders RELEASED versions of MEEGqc write,
made by running those versions, for the tests that read and convert them
(roadmap 2.6b, ``tests/realdata/test_released_outputs.py``).

    python scripts/released_outputs.py --work DIR [--only 0.6.4,1.2.0]
        [--data BUNDLE] [--uv UV]

Each release gets its own environment, built by uv from the package index
(the PyPI releases) or from this repository's commit (1.2.0, ``git archive``
into ``<work>/src/<release>``, never a checkout), with ``--exclude-newer`` one
day after the release, so that its libraries resolve as they did then. Every
uv command runs with ``UV_PYTHON_INSTALL_DIR=<work>/python``,
``UV_CACHE_DIR=<work>/uvcache`` and ``UV_NO_CONFIG=1``, its Pythons
installed there with ``--no-bin``: nothing is installed or cached outside the
work folder. Then the release runs on copies of the fixture bundle's datasets
(``MEEGQC_TEST_DATA`` or ``--data``, never written; an APFS clone on macOS):
its own default settings (copied out of the package by its
``get-megqc-config`` or ``get-meegqc-config``), two jobs, the calculation,
its Global Quality Index and every report its plotting command offers, each
command a process of its own through the release's console scripts, with
``HOME``, ``MEEGQC_SETTINGS_DIR`` and the caches in the work folder.

What is written (``<work>`` is ``--work``):

* ``envs/<release>/``: the environment (``<release>.freeze.txt``: what was
  installed), ``python/`` and ``uvcache/``: uv's;
* ``released/<release>/<run>/``: the dataset copy (its ``derivatives/``),
  ``out/`` for a run into an output folder, ``logs/`` every command's output,
  and ``manifest.json``: the release, its Python, where it came from, the
  mode, the dataset, every command with its exit code and duration, the
  settings file, the MEEGqc folder and the analysis folder it wrote, its
  number of files, and ``status`` (``ok``, ``failed`` or ``skipped``) with the
  reason.

A release that cannot be installed, or whose run takes longer than 30
minutes, is recorded so (status ``skipped``, the reason) and the next one is
built. A run folder that exists is not overwritten (remove it first).

| Release | From | Python | Runs |
|---|---|---|---|
| 0.6.4 | PyPI, 2025-11-03 | 3.10 (x86_64 on Apple silicon: see ``X86_64_ONLY``) | G1 in the dataset |
| 0.7.9 | PyPI, 2026-03-25 | 3.10 (it accepts no other) | G1 in the dataset; a profile; the external BIDS-style folder |
| 1.0.7 | PyPI, 2026-06-24 | 3.10 | G1, G4 in the dataset |
| 1.1.0 | PyPI, 2026-07-09 | 3.10 | G1, G4 in the dataset |
| 1.1.2 | PyPI, 2026-07-16 | 3.10 | G1, G4 in the dataset |
| 1.2.0 | git ``e8d87520``, 2026-11-24 | 3.10 | G1, G4 in the dataset; the literal placement with a profile |

G1 is ``ds_meg_example_1`` (MEG, two subjects, sessions), G4
``ds_eeg_example_1`` (EEG; read by 1.0.7 on). The whole set takes about 20
minutes on an Apple M1 Pro (most of it building the environments).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
DATASETS = {"G1": "ds_meg_example_1", "G4": "ds_eeg_example_1"}
#: How long one installation or one command may take (seconds).
LIMIT = 30 * 60
#: Two jobs, where the release takes ``--n_jobs`` (every one does).
N_JOBS = "2"
#: Releases whose pinned libraries have no wheel for Apple silicon: their
#: environment uses an x86_64 Python there (Rosetta), the one an Intel Mac
#: user of that release had. 0.6.4 pins pyqt6-tools 6.4.2.3.3, whose
#: pyqt6-plugins 6.4.2.2.3 has wheels for macOS x86_64, Linux x86_64 and
#: Windows only.
X86_64_ONLY = {"0.6.4": "pyqt6-tools 6.4.2.3.3 (pinned by 0.6.4) needs pyqt6-plugins 6.4.2.2.3, which has no "
                        "macOS arm64 wheel: an x86_64 Python, run by Rosetta"}


@dataclass(frozen=True)
class RunSpec:
    """One output folder: a dataset, and where and how the release writes it."""

    name: str
    dataset: str
    #: ``in-dataset``, ``external`` (the BIDS-style output folder) or ``literal``.
    placement: str
    #: The release's own word for the mode, and a profile's id (None: non-profile).
    mode: str
    profile: Optional[str] = None


@dataclass(frozen=True)
class Release:
    version: str
    #: The day the release was uploaded (PyPI) or committed (git); the
    #: libraries are those published until the day after.
    published: str
    runs: Tuple[RunSpec, ...]
    #: A commit of this repository to install from; None: the package index.
    git_ref: Optional[str] = None
    python: str = "3.10"
    #: The console scripts' names: (calculation, plotting, GQI, settings).
    scripts: Tuple[str, str, str, str] = ("run-meegqc", "run-meegqc-plotting", "globalqualityindex",
                                          "get-meegqc-config")
    #: The plotting command's flag for every report (None: it has no choice).
    all_reports: Optional[str] = "--all"
    #: Its non-profile mode, its new-profile and reuse-profile modes (None: no modes).
    modes: Optional[Tuple[str, str, str]] = ("non-profile", "new-profile", "reuse-profile")
    #: Answers to the calculation's questions (0.6.4 asks whether to plot).
    calculation_input: bytes = b""
    #: Why the dataset copy gets an empty ``derivatives`` folder before the
    #: run (None: it does not).
    derivatives_first: Optional[str] = None

    @property
    def exclude_newer(self) -> str:
        day = dt.date.fromisoformat(self.published) + dt.timedelta(days=1)
        return day.isoformat()


_OLD_SCRIPTS = ("run-megqc", "run-megqc-plotting", "globalqualityindex", "get-megqc-config")
G1 = RunSpec("G1-non-profile", "G1", "in-dataset", "non-profile")
G4 = RunSpec("G4-non-profile", "G4", "in-dataset", "non-profile")

RELEASES: Dict[str, Release] = {r.version: r for r in (
    Release("0.6.4", "2025-11-03", (G1,), scripts=_OLD_SCRIPTS, all_reports=None, modes=None,
            calculation_input=b"n\n", derivatives_first=(
                "0.6.4 loads the dataset, then makes its derivatives folder and asks ancpbids for that "
                "folder's entities, which it does not know of: query_entities fails on None "
                "(meg_qc_pipeline.check_config_saved_ask_user); a dataset that has the folder runs")),
    Release("0.7.9", "2026-03-25", (
        RunSpec("G1-non-profile", "G1", "in-dataset", "legacy"),
        RunSpec("G1-profile", "G1", "in-dataset", "new", "p079"),
        RunSpec("G1-external", "G1", "external", "legacy")),
        scripts=_OLD_SCRIPTS, modes=("legacy", "new", "reuse")),
    Release("1.0.7", "2026-06-24", (
        RunSpec("G1-non-profile", "G1", "in-dataset", "legacy"),
        RunSpec("G4-non-profile", "G4", "in-dataset", "legacy")),
        modes=("legacy", "new", "reuse")),
    Release("1.1.0", "2026-07-09", (G1, G4)),
    Release("1.1.2", "2026-07-16", (G1, G4)),
    Release("1.2.0", "2026-11-24", (G1, G4, RunSpec("G1-literal-profile", "G1", "literal", "new-profile", "p120")),
            git_ref="e8d87520"),
)}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files_below(folder: Path) -> List[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.is_file()) if Path(folder).is_dir() else []


def clone(source: Path, dest: Path) -> Path:
    """A copy of a dataset of the bundle (an APFS clone on macOS)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        done = subprocess.run(["cp", "-cR", str(source), str(dest)], capture_output=True)
        if done.returncode == 0:
            return dest
        shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(source, dest, symlinks=True)
    return dest


def run_logged(argv, log: Path, *, env: dict, cwd: Path, stdin: bytes = b"", limit: int = LIMIT) -> dict:
    """Run ``argv`` with its output in ``log``; its exit code (``None`` when
    stopped at ``limit`` seconds) and duration. The whole process group is
    stopped at the limit (a release's workers with it)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(log, "wb") as fh:
        fh.write(("$ " + " ".join(str(a) for a in argv) + "\n").encode())
        fh.flush()
        proc = subprocess.Popen([str(a) for a in argv], cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.PIPE, start_new_session=True)
        try:
            proc.communicate(stdin, timeout=limit)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code = None
    return {"argv": [str(a) for a in argv], "exit_code": code, "seconds": round(time.time() - started, 1),
            "log": str(log)}


# --------------------------------------------------------------------------- #
# Environments
# --------------------------------------------------------------------------- #
class Builder:
    """The work folder: uv's folders, the environments and the runs."""

    def __init__(self, work: Path, bundle: Path, uv: str):
        self.work, self.bundle, self.uv = work, bundle, uv
        for name in ("python", "uvcache", "envs", "src", "released", "home", "settings", "cwd"):
            (work / name).mkdir(parents=True, exist_ok=True)

    def uv_env(self) -> dict:
        """The environment of every uv command: its Pythons and cache in the
        work folder, no configuration file read."""
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("UV_", "PYTHON", "VIRTUAL_ENV", "CONDA", "PIP_"))}
        env.update(UV_PYTHON_INSTALL_DIR=str(self.work / "python"), UV_CACHE_DIR=str(self.work / "uvcache"),
                   UV_NO_CONFIG="1", HOME=str(self.work / "home" / "uv"))
        (self.work / "home" / "uv").mkdir(parents=True, exist_ok=True)
        return env

    def python_request(self, release: Release) -> Tuple[str, str]:
        """The Python uv is asked for, and why it is that one. On Apple silicon the machine is named
        for every release: once an x86_64 Python is installed in the work folder (for X86_64_ONLY),
        uv gives it to a plain "3.10" too, and the newer releases' libraries (llvmlite 0.47, which
        numba needs) have no x86_64 macOS build: their installation failed (step T, 2026-12-10)."""
        if sys.platform == "darwin" and platform.machine() == "arm64":
            if release.version in X86_64_ONLY:
                return f"cpython-{release.python}-macos-x86_64-none", X86_64_ONLY[release.version]
            return f"cpython-{release.python}-macos-aarch64-none", (
                f"Python {release.python}, which the release accepts, built for this Mac's arm64")
        return release.python, f"Python {release.python}, which the release accepts"

    def env_dir(self, release: Release) -> Path:
        return self.work / "envs" / release.version

    def export(self, release: Release) -> Path:
        """The release's commit of this repository as a folder (``git archive``)."""
        dest = self.work / "src" / release.version
        if (dest / "pyproject.toml").is_file():
            return dest
        dest.mkdir(parents=True, exist_ok=True)
        archive = dest.with_suffix(".tar")
        with open(archive, "wb") as fh:
            subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", release.git_ref], stdout=fh,
                           check=True)
        with tarfile.open(archive) as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dest, filter="data")
            else:
                tar.extractall(dest)
        archive.unlink()
        return dest

    def build(self, release: Release) -> dict:
        """The release's environment; what was done and how it went."""
        env_dir, logs = self.env_dir(release), self.work / "envs" / f"{release.version}.logs"
        request, why = self.python_request(release)
        record = {"python_request": request, "python_why": why, "exclude_newer": release.exclude_newer,
                  "source": f"git {release.git_ref} (git archive)" if release.git_ref else
                  f"PyPI meg_qc=={release.version}", "steps": []}
        marker = env_dir / ".meegqc_released_ok.json"
        if marker.is_file():
            record.update(json.loads(marker.read_text()))
            record["reused"] = True
            return record
        shutil.rmtree(env_dir, ignore_errors=True)
        what = str(self.export(release)) if release.git_ref else f"meg_qc=={release.version}"
        steps = [
            ("python", [self.uv, "python", "install", request, "--no-bin"]),
            ("venv", [self.uv, "venv", "--python", request, "--managed-python", "--no-config", str(env_dir)]),
            ("install", [self.uv, "pip", "install", "--python", str(env_dir / "bin" / "python"),
                         "--exclude-newer", release.exclude_newer, what]),
        ]
        started = time.time()
        for label, argv in steps:
            left = LIMIT - (time.time() - started)
            done = run_logged(argv, logs / f"{label}.log", env=self.uv_env(), cwd=self.work, limit=max(1, int(left)))
            record["steps"].append({"step": label, **done})
            if done["exit_code"] != 0:
                tail = Path(done["log"]).read_text(errors="replace").strip().splitlines()[-12:]
                record["failed"] = (f"{label} {'took longer than 30 minutes' if done['exit_code'] is None else 'failed'}"
                                    f": " + " | ".join(line.strip() for line in tail))
                return record
        py = env_dir / "bin" / "python"
        facts = subprocess.run([str(py), "-I", "-c",
                                "import platform, sys, importlib.metadata as m; print(platform.python_version()); "
                                "print(platform.machine()); print(m.version('meg_qc'))"],
                               capture_output=True, text=True)
        version, machine, installed = (facts.stdout.split() + ["", "", ""])[:3]
        freeze = subprocess.run([self.uv, "pip", "freeze", "--python", str(py)], capture_output=True, text=True,
                                env=self.uv_env())
        (self.work / "envs" / f"{release.version}.freeze.txt").write_text(freeze.stdout)
        facts = {"python": version, "machine": machine, "installed": installed,
                 "freeze": str(self.work / "envs" / f"{release.version}.freeze.txt"),
                 "build_seconds": round(time.time() - started, 1)}
        if installed != release.version:
            record["failed"] = f"the environment holds meg_qc {installed or 'nothing'}, not {release.version}"
            return record
        marker.write_text(json.dumps(facts, indent=1))
        record.update(facts)
        return record

    # ----------------------------------------------------------------------- #
    # Runs
    # ----------------------------------------------------------------------- #
    def run_env(self, release: Release) -> dict:
        """The environment of every command of a release: its scripts first
        on PATH, its home, settings and caches in the work folder."""
        home = self.work / "home" / release.version
        settings = self.work / "settings" / release.version
        for folder in (home, settings):
            folder.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("PYTHON", "VIRTUAL_ENV", "CONDA", "MEEGQC_", "UV_", "PIP_", "QT_", "MPL",
                                    "NUMBA_", "XDG_"))}
        env.update(PATH=os.pathsep.join([str(self.env_dir(release) / "bin"), "/usr/bin", "/bin", "/usr/sbin",
                                         "/sbin"]),
                   HOME=str(home), MEEGQC_SETTINGS_DIR=str(settings), MPLBACKEND="Agg",
                   MPLCONFIGDIR=str(home / "matplotlib"), QT_QPA_PLATFORM="offscreen",
                   NUMBA_CACHE_DIR=str(home / "numba"), XDG_CONFIG_HOME=str(home / ".config"),
                   XDG_CACHE_HOME=str(home / ".cache"), PYTHONUNBUFFERED="1")
        return env

    def mode_flags(self, release: Release, spec: RunSpec, step: str, out: Optional[Path]) -> List[str]:
        flags = []
        if out is not None:
            flags += ["--derivatives_output", str(out)]
            if spec.placement == "literal":
                flags += ["--output_layout", "literal"]
        if release.modes is None:
            return flags
        if spec.profile is None:
            return flags + ["--analysis_mode", release.modes[0]]
        mode = release.modes[1] if step == "calculation" else release.modes[2]
        return flags + ["--analysis_mode", mode, "--analysis_id", spec.profile]

    def run(self, release: Release, spec: RunSpec) -> dict:
        """One run of a release: the calculation, its GQI and its reports."""
        folder = self.work / "released" / release.version / spec.name
        if folder.exists():
            raise SystemExit(f"{folder} exists: remove it to run it again")
        logs, scripts = folder / "logs", self.env_dir(release) / "bin"
        env, cwd = self.run_env(release), self.work / "cwd" / release.version
        cwd.mkdir(parents=True, exist_ok=True)
        dataset = clone(self.bundle / DATASETS[spec.dataset], folder / DATASETS[spec.dataset])
        if release.derivatives_first:
            (dataset / "derivatives").mkdir(exist_ok=True)
        out = None if spec.placement == "in-dataset" else folder / "out"
        if out is not None:
            out.mkdir()
        record = {"run": spec.name, "dataset": DATASETS[spec.dataset], "dataset_copy": str(dataset),
                  "placement": spec.placement, "analysis_mode": spec.mode, "analysis_id": spec.profile,
                  "derivatives_folder_made_first": release.derivatives_first, "commands": []}
        calc, plot, gqi, get_config = (scripts / name for name in release.scripts)
        config_dir = folder / "config"
        config_dir.mkdir()
        steps = [("settings", [get_config, "--target_directory", config_dir], b"")]
        config = config_dir / "settings.ini"
        steps.append(("calculation", [calc, "--inputdata", dataset, "--config", config, "--n_jobs", N_JOBS,
                                      *self.mode_flags(release, spec, "calculation", out)],
                      release.calculation_input))
        steps.append(("gqi", [gqi, "--inputdata", dataset, *self.mode_flags(release, spec, "gqi", out)], b""))
        reports = [release.all_reports] if release.all_reports else []
        steps.append(("reports", [plot, "--inputdata", dataset, *self.mode_flags(release, spec, "reports", out),
                                  *reports], b""))
        for label, argv, answers in steps:
            done = run_logged(argv, logs / f"{label}.log", env=env, cwd=cwd, stdin=answers)
            record["commands"].append({"step": label, **done})
            if done["exit_code"] != 0:
                record["status"] = "skipped" if done["exit_code"] is None else "failed"
                record["reason"] = (f"{label} took longer than 30 minutes" if done["exit_code"] is None
                                    else f"{label} exited with {done['exit_code']}: see {done['log']}")
                break
        else:
            record["status"] = "ok"
        packaged = self.packaged_settings(release)
        record["settings"] = {"file": str(config), "sha256": sha256_of(config) if config.is_file() else None,
                              "the_package_s": bool(packaged and config.is_file()
                                                    and sha256_of(config) == sha256_of(packaged)),
                              "changed": "nothing"}
        record.update(self.what_was_written(dataset, out, spec))
        if record["status"] == "ok" and record.get("analysis_folder") is None:
            record["status"], record["reason"] = "failed", "no MEEGqc folder was written"
        return record

    def packaged_settings(self, release: Release) -> Optional[Path]:
        py = self.env_dir(release) / "bin" / "python"
        done = subprocess.run([str(py), "-I", "-c", "import importlib.util as u, os; "
                               "print(os.path.dirname(u.find_spec('meg_qc').origin))"],
                              capture_output=True, text=True, env=self.run_env(release))
        path = Path(done.stdout.strip()) / "settings" / "settings.ini"
        return path if path.is_file() else None

    def what_was_written(self, dataset: Path, out: Optional[Path], spec: RunSpec) -> dict:
        """The MEEGqc folder and the analysis folder the run wrote, and what
        is where (found on disk, not assumed)."""
        bases = [dataset / "derivatives"]
        if out is not None:
            bases = [out / dataset.name / "derivatives", out, dataset / "derivatives"]
        holder = next((b / name for b in bases for name in ("MEEGqc", "Meg_QC") if (b / name).is_dir()), None)
        analysis = holder
        if holder is not None and spec.profile is not None:
            analysis = holder / "profiles" / spec.profile
        files = files_below(holder) if holder is not None else []
        inside = [str(p.relative_to(dataset)) for p in files_below(dataset / "derivatives")]
        return {"meegqc_folder": str(holder) if holder else None,
                "analysis_folder": str(analysis) if analysis is not None and analysis.is_dir() else None,
                "files": len(files), "bytes": sum(p.stat().st_size for p in files),
                "in_the_dataset": len(inside) if out is not None else None}

    def release(self, release: Release) -> List[dict]:
        """Build a release's environment and run each of its runs; one
        manifest per run."""
        print(f"[{release.version}] building its environment", flush=True)
        env = self.build(release)
        manifests = []
        for spec in release.runs:
            base = {"release": release.version, "built": env,
                    "python": env.get("python"), "machine": env.get("machine"),
                    "exclude_newer": release.exclude_newer, "source": env["source"],
                    "written": dt.datetime.now().isoformat(timespec="seconds")}
            if "failed" in env:
                record = {"run": spec.name, "dataset": DATASETS[spec.dataset], "placement": spec.placement,
                          "analysis_mode": spec.mode, "analysis_id": spec.profile, "commands": [],
                          "status": "skipped", "reason": f"the release could not be installed: {env['failed']}"}
                folder = self.work / "released" / release.version / spec.name
                folder.mkdir(parents=True, exist_ok=True)
            else:
                print(f"[{release.version}] {spec.name}", flush=True)
                record = self.run(release, spec)
                folder = Path(record["dataset_copy"]).parent
            manifest = {**base, **record}
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))
            took = sum(c["seconds"] for c in record["commands"])
            print(f"[{release.version}] {spec.name}: {record['status']} in {took:.0f} s"
                  + (f" ({record['reason']})" if record.get("reason") else ""), flush=True)
            manifests.append(manifest)
        return manifests


def manifests(work) -> List[dict]:
    """Every run's manifest under ``<work>/released``, release by release."""
    found = sorted(Path(work).glob("released/*/*/manifest.json"))
    return [json.loads(p.read_text()) for p in found]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work", type=Path, required=True, help="where everything goes")
    ap.add_argument("--only", default=",".join(RELEASES), help="the releases, comma separated")
    ap.add_argument("--data", type=Path, default=os.environ.get("MEEGQC_TEST_DATA"),
                    help="the fixture bundle (default: MEEGQC_TEST_DATA)")
    ap.add_argument("--uv", default=shutil.which("uv"), help="the uv to use (default: the one on PATH)")
    args = ap.parse_args(argv)
    if not args.data or not Path(args.data).is_dir():
        raise SystemExit("no fixture bundle: set MEEGQC_TEST_DATA or give --data")
    if not args.uv:
        raise SystemExit("no uv: install it (https://docs.astral.sh/uv/) or give --uv")
    wanted = [v for v in args.only.split(",") if v]
    unknown = [v for v in wanted if v not in RELEASES]
    if unknown:
        raise SystemExit(f"no release {unknown[0]}; the releases are {', '.join(RELEASES)}")
    work = args.work.absolute()
    builder = Builder(work, Path(args.data).absolute(), args.uv)
    done = [m for version in wanted for m in builder.release(RELEASES[version])]
    summary = [{k: m.get(k) for k in ("release", "run", "status", "reason", "files", "analysis_folder")} for m in done]
    print(json.dumps(summary, indent=1))
    return 0 if all(m["status"] == "ok" for m in done) else 1


if __name__ == "__main__":
    sys.exit(main())
