"""Converting a whole run from one file layout to the other (roadmap 2.6a),
on real recordings.

The calculation, the Global Quality Index and the subject, dataset QA and
QC reports of G1 (ds_meg_example_1: MEG, sessions) run once in each layout,
each step in a process of its own as the golden runs do
(tests/fixtures/layout_runs.py). Each run is converted to the other layout
by ``meegqc-convert-layout`` (in a process of its own, ``--output``) and
``scripts/compare_outputs.py --strict-order`` finds it equal to the other
layout's run: every number, every row in order, every figure and page text
of the reports, the settings copies, the summaries and their hashes. What
differs is listed and is what a conversion is: the conversion's log and its
timings (only in the converted folder), each description's GeneratedBy entry
for the conversion, and the calculation's stages file, which in the BIDS
layout times the BIDS-defined files of each recording (a stage the MEEGqc
layout's calculation has not; the conversion copies the stages a run
recorded). Then the GQI and a dataset QA report run on the converted BIDS
folder, read through the literal placement, and add to it in its layout.

Needs the fixture bundle (``MEEGQC_TEST_DATA``); about four minutes, the
two runs side by side.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.realdata

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _command(runner, entry: str, argv, log: Path) -> int:
    code = f"import sys; from meg_qc.test import {entry} as f; sys.argv = {json.dumps(argv)}; sys.exit(f())"
    with open(log, "w") as fh:
        return subprocess.run([sys.executable, "-c", code], cwd=runner.cwd, env=runner.env, stdout=fh,
                              stderr=subprocess.STDOUT).returncode


def _stage_rows(text: str) -> list:
    return [line.split("\t")[3] for line in text.splitlines()[1:]]


def test_a_whole_run_converted_to_the_other_layout_equals_that_layout_s_run(bundle, tmp_path):
    golden = _load("golden_runs", REPO / "scripts" / "golden_runs.py")
    compare = _load("compare_outputs", REPO / "scripts" / "compare_outputs.py")
    runs = _load("layout_runs", FIXTURES / "layout_runs.py")
    work = tmp_path / "work"
    with ThreadPoolExecutor(max_workers=2) as pool:
        datasets = dict(zip(("meegqc", "bids"), pool.map(
            lambda tag: runs.run(golden, work, bundle, tag, "G1"), ("meegqc", "bids"))))
    runner = golden.Runner(REPO, "convert", work, bundle)
    from meg_qc.outputs import detect, held
    for source, target in (("meegqc", "bids"), ("bids", "meegqc")):
        ds = datasets[source]
        out = work / "converted" / target / ds.name / "derivatives"
        log = runner.logs / f"convert_to_{target}.log"
        argv = ["meegqc-convert-layout", str(ds / "derivatives" / "MEEGqc"), "--to", target, "--output", str(out)]
        assert _command(runner, "run_convert_layout", argv, log) == 0, f"see {log}"
        assert detect(out) == {(target, {"meegqc": "M2.4", "bids": "unreleased"}[target])}
        report = work / f"compare_{target}.json"
        compare.main([str(datasets[target] / "derivatives"), str(out), "--strict-order", "--work", str(work),
                      "--json-out", str(report)])
        found = json.loads(report.read_text())
        assert found["only_in_a"] == []
        assert sorted(found["only_in_b"]) == sorted(
            f"MEEGqc/logs/<RUN>_convert-layout{end}" for end in (".log", "_stages.tsv", "_timings.tsv")), found
        differ = sorted(f["path"] for f in found["files"] if f["status"] not in ("equal", "present"))
        descriptions = ["MEEGqc/dataset_description.json"] + (
            ["MEEGqc/calculation/dataset_description.json"] if target == "bids" else [])
        stages = "MEEGqc/logs/<RUN>_calculation_stages.tsv"
        assert differ == sorted(descriptions + [stages]), differ
        assert found["inexact"] == 0
        for rel in descriptions:
            a = json.loads((datasets[target] / "derivatives" / rel).read_text())
            b = json.loads((out / rel).read_text())
            assert b["GeneratedBy"][:-1] == a["GeneratedBy"]
            name = {"meegqc": "MEEGqc", "bids": "BIDS"}[source]
            assert b["GeneratedBy"][-1]["Description"].startswith(f"Converted from the {name} layout")
        # The stages differ by the BIDS-defined files' stage alone.
        (a,) = (datasets[target] / "derivatives" / "MEEGqc" / "logs").glob("*_calculation_stages.tsv")
        (b,) = (out / "MEEGqc" / "logs").glob("*_calculation_stages.tsv")
        rows_a, rows_b = _stage_rows(a.read_text()), _stage_rows(b.read_text())
        bids_rows = rows_a if target == "bids" else rows_b
        assert [r for r in bids_rows if r != "bids_files"] == (rows_b if target == "bids" else rows_a)
        assert bids_rows.count("bids_files") == 2
    # The GQI and a dataset QA report on the converted BIDS folder.
    out = work / "converted" / "bids" / datasets["meegqc"].name / "derivatives"
    where = ["--inputdata", str(datasets["meegqc"]), "--analysis_mode", "non-profile", "--derivatives_output",
             str(out), "--output_layout", "literal"]
    for entry, extra in (("run_gqi", []), ("get_plots", ["--dataset-report"])):
        log = runner.logs / f"converted_{entry}.log"
        assert _command(runner, entry, [entry] + where + extra, log) == 0, f"see {log}"
    root = out / "MEEGqc"
    assert held(root).layouts == {"bids"}
    assert len(list((root / "summary_reports" / "group_metrics").rglob("*Attempt3_meg.tsv"))) == 1
    entries = json.loads((root / "dataset_description.json").read_text())["GeneratedBy"]
    assert entries[-2]["Description"].startswith("Converted from") and "Global Quality Index" in entries[-1][
        "Description"]
