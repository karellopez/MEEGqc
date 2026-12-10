"""The outputs of RELEASED versions of MEEGqc read and converted by this one
(roadmap 2.6b), on output folders those versions wrote.

``scripts/released_outputs.py --work DIR`` runs each released version (0.6.4,
0.7.9, 1.0.7, 1.1.0, 1.1.2 from PyPI; 1.2.0 from its commit) in an
environment of its own on copies of the fixture bundle's datasets and writes
one manifest per output folder; ``MEEGQC_RELEASED_OUTPUTS=DIR`` points these
tests at it (tests/README.md, "Outputs of released versions"). Without it
every test is skipped, and a run its manifest records as skipped (a release
that could not be installed or run) is skipped with the manifest's reason.
The released folders are never written: every test works on a copy.

For each output folder: ``detect`` names the form the release wrote; a copy
converted ``--to meegqc`` and one ``--to bids`` (the installed
``meegqc-convert-layout``, ``--output``, its own check passing) are today's
form of that layout, and every table cell, JSON value and setting of the
released folder is in the converted one, files paired by their names and
read with pandas and json alone (tests/fixtures/released_checks.py); then
today's ``globalqualityindex`` and ``run-meegqc-plotting --all-reports`` read each
converted folder where it is (``--derivatives_output <it> --output_layout
literal``, the profile flags) and exit 0, and the reports show the
recordings, metrics and channels the release computed. One output folder
of each release is also converted in place, then read where it is
(:data:`IN_PLACE`).

The conversions and the reports of every selected test run first, three at
a time (each in processes of its own); about 20 minutes for the whole set.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.realdata

REPO = Path(__file__).resolve().parents[2]
WORK = os.environ.get("MEEGQC_RELEASED_OUTPUTS")
#: The console scripts of this MEEGqc, beside this Python.
BIN = Path(sys.executable).parent
#: How long one command may take (seconds).
LIMIT = 1800


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tool = _load("released_outputs", REPO / "scripts" / "released_outputs.py")
checks = _load("released_checks", REPO / "tests" / "fixtures" / "released_checks.py")

RUNS = [(release.version, spec.name) for release in tool.RELEASES.values() for spec in release.runs]
#: The output folder of each release converted in place, and the layout it
#: goes to: every placement (the dataset, the external BIDS-style folder,
#: the literal one with a profile), MEG and EEG, both layouts.
IN_PLACE = {"0.6.4": ("G1-non-profile", "bids"), "0.7.9": ("G1-external", "meegqc"),
            "1.0.7": ("G1-non-profile", "bids"), "1.1.0": ("G4-non-profile", "meegqc"),
            "1.1.2": ("G1-non-profile", "bids"), "1.2.0": ("G1-literal-profile", "meegqc")}
#: What ``detect`` names in each release's folders: the generation the
#: release belongs to (kinds.GENERATIONS) and the newer ones whose writers
#: wrote the same names (a file's form is the newest that could have written
#: it; a folder named Meg_QC holds none newer than 0.9.0). 0.6.4 also wrote
#: the GQI figure and the per-metric reports (0.6.1).
FORMS = {
    "0.6.4": {("meegqc", "0.6.1"), ("meegqc", "0.7.0"), ("meegqc", "0.9.0")},
    "0.7.9": {("meegqc", "0.7.0"), ("meegqc", "0.9.0")},
    "1.0.7": {("meegqc", "0.9.0")},
    "1.1.0": {("meegqc", "1.0.8"), ("meegqc", "1.1.1"), ("meegqc", "M2.4")},
    "1.1.2": {("meegqc", "1.1.1"), ("meegqc", "M2.4")},
    "1.2.0": {("meegqc", "1.1.1"), ("meegqc", "M2.4")},
}
#: Today's form of each layout.
TODAY = {"meegqc": {("meegqc", "M2.4")}, "bids": {("bids", "unreleased")}}
#: The files of a kind no version writes any more (0.6.4's GQI figures and
#: per-metric reports) stay at their place in the MEEGqc layout, where it
#: reads them as theirs (in the BIDS layout they go to retired/).
KEPT_AT_THEIR_PLACE = {("0.6.4", "meegqc"): {("meegqc", "0.6.1")}}


def _manifest(release: str, run: str) -> dict:
    if not WORK:
        pytest.skip("set MEEGQC_RELEASED_OUTPUTS to the work folder of scripts/released_outputs.py")
    path = Path(WORK) / "released" / release / run / "manifest.json"
    if not path.is_file():
        pytest.skip(f"no {path}: run scripts/released_outputs.py --work {WORK} --only {release}")
    manifest = json.loads(path.read_text())
    if manifest["status"] != "ok":
        pytest.skip(f"MEEGqc {release} {run}: {manifest['status']}: {manifest.get('reason')}")
    return manifest


def _run(argv, log: Path, cwd: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        fh.write("$ " + " ".join(str(a) for a in argv) + "\n")
        fh.flush()
        try:
            return subprocess.run([str(a) for a in argv], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=LIMIT).returncode
        except subprocess.TimeoutExpired:
            return -1


def _copy(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True)
    for entry in src.iterdir():
        if sys.platform == "darwin" and subprocess.run(["cp", "-cR", str(entry), str(dest / entry.name)]).returncode == 0:
            continue
        if entry.is_dir():
            shutil.copytree(entry, dest / entry.name, symlinks=True)
        else:
            shutil.copy2(entry, dest / entry.name)


def _flags(manifest: dict, out, literal: bool) -> list:
    flags = ["--derivatives_output", str(out)] if out is not None else []
    flags += ["--output_layout", "literal"] if literal else []
    if manifest["analysis_id"]:
        return flags + ["--analysis_mode", "reuse-profile", "--analysis_id", manifest["analysis_id"]]
    return flags + ["--analysis_mode", "non-profile"]


def _unit(manifest: dict, mode: str, base: Path) -> dict:
    """A copy of one released output folder converted (``mode``: a layout,
    with ``--output``; or ``in-place``), its values checked, then today's
    GQI and reports run on it where it is."""
    from meg_qc.outputs import detect
    src_run = Path(manifest["dataset_copy"]).parent
    work = base / manifest["release"] / manifest["run"] / mode
    _copy(src_run, work / "copy")

    def here(path) -> Path:
        return work / "copy" / Path(path).relative_to(src_run)

    holder, dataset, logs = here(manifest["meegqc_folder"]), here(manifest["dataset_copy"]), work / "logs"
    inside = Path(manifest["analysis_folder"]).relative_to(manifest["meegqc_folder"])
    target = IN_PLACE[manifest["release"]][1] if mode == "in-place" else mode
    if mode == "in-place":
        argv, converted = ["--in-place"], holder.parent / "MEEGqc"
        out = None if manifest["placement"] == "in-dataset" else work / "copy" / "out"
        where = _flags(manifest, out, manifest["placement"] == "literal")
    else:
        argv, converted = ["--output", work / "converted"], work / "converted" / "MEEGqc"
        where = _flags(manifest, work / "converted", True)
    done = {"target": target, "started": time.time(),
            "convert": _run([BIN / "meegqc-convert-layout", holder, "--to", target, *argv], logs / "convert.log", work)}
    if done["convert"] != 0:
        return done
    done["detect"] = detect(converted)
    manifest_file = Path(manifest["analysis_folder"]) / "profile_manifest.json"
    computed = json.loads(manifest_file.read_text()).get("meg_qc_version") if manifest_file.is_file() else None
    context = {"raw": json.loads((dataset / "dataset_description.json").read_text()),
               "computed_by": [computed] if computed else []}
    done["values"] = checks.compare_values(Path(manifest["analysis_folder"]), converted / inside, target, context)
    if manifest["analysis_id"]:
        problems = checks.compare_pair("description", Path(manifest["meegqc_folder"]) / "dataset_description.json",
                                       converted / "dataset_description.json", target, context, Counter())
        done["values"]["problems"] += [f"the MEEGqc folder's description: {p}" for p in problems]
    done["gqi"] = _run([BIN / "globalqualityindex", "--inputdata", dataset, *where], logs / "gqi.log", work)
    done["reports"] = _run([BIN / "run-meegqc-plotting", "--inputdata", dataset, *where, "--all-reports"],
                           logs / "reports.log", work)
    done["shown"] = checks.reports_show(converted / inside, checks.source_holds(Path(manifest["analysis_folder"])))
    done["logs"] = str(logs)
    return done


@pytest.fixture(scope="module")
def converted(request, tmp_path_factory):
    """Every selected test's conversions and reports, three at a time; a
    function of (release, run, mode) that waits for its own."""
    if not WORK:
        pytest.skip("set MEEGQC_RELEASED_OUTPUTS to the work folder of scripts/released_outputs.py")
    base = tmp_path_factory.mktemp("released")
    wanted = []
    for item in request.session.items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        if item.module is request.module and "release" in params:
            run = params.get("run", IN_PLACE[params["release"]][0])
            modes = ["in-place"] if "run" not in params else ["meegqc", "bids"]
            wanted += [(params["release"], run, mode) for mode in modes]
    pool = ThreadPoolExecutor(max_workers=3)
    futures = {}
    for release, run, mode in dict.fromkeys(wanted):
        path = Path(WORK) / "released" / release / run / "manifest.json"
        manifest = json.loads(path.read_text()) if path.is_file() else {}
        if manifest.get("status") == "ok":
            futures[(release, run, mode)] = pool.submit(_unit, manifest, mode, base)
    yield lambda release, run, mode: futures[(release, run, mode)].result()
    pool.shutdown(wait=True)


@pytest.mark.parametrize("release, run", RUNS, ids=[f"{r}-{n}" for r, n in RUNS])
def test_detect_names_the_form_the_release_wrote(release, run):
    from meg_qc.outputs import detect
    from meg_qc.outputs.kinds import generation_of
    manifest = _manifest(release, run)
    found = detect(Path(manifest["meegqc_folder"]))
    assert found == FORMS[release]
    assert min(variant for _layout, variant in found) == generation_of(release)


@pytest.mark.parametrize("release, run", RUNS, ids=[f"{r}-{n}" for r, n in RUNS])
def test_converted_both_ways_every_value_kept_and_read_by_today_s_gqi_and_reports(converted, release, run):
    _manifest(release, run)
    for layout in ("meegqc", "bids"):
        done = converted(release, run, layout)
        assert done["convert"] == 0, f"meegqc-convert-layout --to {layout}: see {done.get('logs')}"
        assert done["detect"] == TODAY[layout] | KEPT_AT_THEIR_PLACE.get((release, layout), set())
        values = done["values"]
        assert values["problems"] == [], values["problems"][:10]
        assert values["compared"]["cells"] > 10_000 and values["compared"]["json_values"] > 100
        assert values["compared"]["settings"] > 50, "the settings snapshot"
        assert (done["gqi"], done["reports"]) == (0, 0), f"see {done['logs']}"
        assert done["shown"]["problems"] == [], done["shown"]["problems"]


@pytest.mark.parametrize("release", list(IN_PLACE))
def test_converted_in_place_and_read_where_it_is(converted, release):
    manifest = _manifest(release, IN_PLACE[release][0])
    done = converted(release, IN_PLACE[release][0], "in-place")
    assert done["convert"] == 0, f"meegqc-convert-layout --in-place: see {done.get('logs')}"
    assert done["detect"] == TODAY[done["target"]] | KEPT_AT_THEIR_PLACE.get((release, done["target"]), set())
    holder = Path(manifest["meegqc_folder"])
    work_holder = Path(done["logs"]).parent / "copy" / holder.parent.relative_to(
        Path(manifest["dataset_copy"]).parent)
    assert sorted(p.name for p in work_holder.iterdir()) == ["MEEGqc"], "nothing left beside it"
    assert done["values"]["problems"] == [], done["values"]["problems"][:10]
    assert (done["gqi"], done["reports"]) == (0, 0), f"see {done['logs']}"
    assert done["shown"]["problems"] == [], done["shown"]["problems"]
