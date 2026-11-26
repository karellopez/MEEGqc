"""No caller depends on where a file lives (MEEGQC_NEXT_ROUND_PLAN M2.2,
step 10), on real recordings.

The calculation, the Global Quality Index, the subject reports and the
dataset QA and QC reports of G1 (ds_meg_example_1: MEG, sessions) and G4
(ds_eeg_example_1: EEG) run twice, each step in a process of its own as the
golden runs do: once in the MEEGqc layout, once with a third layout
registered (tests/fixtures/third_layout.py: every output at another place,
under another name). Every file of the second run is copied to where the
first run has the file of the same kind, recording and values, its paths
inside files translated (paths differ by construction), and
``scripts/compare_outputs.py --strict-order`` must find the two folders
equal: every number, every row in order, every figure in place, every page
text. A difference is a caller that still depends on where a file lives.

Needs the fixture bundle (``MEEGQC_TEST_DATA``). Each variant takes about
two (G4) to four (G1) minutes, the two layouts side by side.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.realdata

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
DATASETS = {"G1": "ds_meg_example_1", "G4": "ds_eeg_example_1"}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(golden, work: Path, bundle: Path, tag: str, variant: str) -> Path:
    """One variant in one layout (``tag``: meegqc or third): its dataset copy."""
    runner = golden.Runner(REPO, tag, work, bundle)
    config = golden.write_config(REPO, runner.cfg, "all7", golden.ALL7)
    dataset = runner.clone(DATASETS[variant], variant)
    common = ["--inputdata", dataset, "--analysis_mode", "non-profile"]
    register = (f"sys.path.insert(0, {str(FIXTURES)!r}); import third_layout; third_layout.use(); "
                if tag == "third" else "")
    for label, entry, args in (
            ("calc", "run_megqc", ["--config", config, "--n_jobs", "1", "--mem-reserve-gb", "0"]),
            ("gqi", "run_gqi", []),
            ("plot", "get_plots", ["--qa-subject", "--qa-dataset", "--qc-dataset"])):
        argv = [entry] + [str(a) for a in common + args]
        code = f"import sys; {register}from meg_qc.test import {entry} as f; sys.argv = {json.dumps(argv)}; f()"
        log = runner.logs / f"{variant}_{label}.log"
        started = time.time()
        with open(log, "w") as fh:
            done = subprocess.run([sys.executable, "-c", code], cwd=runner.cwd, env=runner.env,
                                  stdout=fh, stderr=subprocess.STDOUT)
        assert done.returncode == 0, f"{tag} {variant} {label} failed after {time.time() - started:.0f} s: see {log}"
    return dataset


@pytest.mark.parametrize("variant", sorted(DATASETS))
def test_every_output_written_through_a_third_layout_equals_the_meegqc_layout_s(bundle, tmp_path, variant):
    golden = _load("golden_runs", REPO / "scripts" / "golden_runs.py")
    compare = _load("compare_outputs", REPO / "scripts" / "compare_outputs.py")
    third = _load("third_layout", FIXTURES / "third_layout.py")
    work = tmp_path / "work"
    with ThreadPoolExecutor(max_workers=2) as pool:
        meegqc_ds, third_ds = pool.map(lambda tag: _run(golden, work, bundle, tag, variant), ("meegqc", "third"))

    from meg_qc.outputs import Analysis, files
    files.LAYOUTS[third.LAYOUT] = third.layout()  # this process reads the third run
    try:
        analyses = [Analysis(root=ds / "derivatives" / "MEEGqc", source=ds / "derivatives" / "MEEGqc", dataset=ds,
                             layout=layout) for ds, layout in ((meegqc_ds, "meegqc"), (third_ds, "third"))]
        paired = work / "out_paired" / variant / third_ds.name / "derivatives"
        problems = third.pair(analyses[0], analyses[1], paired / "MEEGqc")
    finally:
        del files.LAYOUTS[third.LAYOUT]
    assert not any(problems.values()), problems
    report = work / f"compare_{variant}.json"
    assert compare.main([str(meegqc_ds / "derivatives"), str(paired), "--strict-order", "--work", str(work),
                         "--json-out", str(report)]) == 0, f"see {report}"
    counts = json.loads(report.read_text())["counts"]
    assert counts.get("equal", 0) > 60 and set(counts) <= {"equal", "present"}, counts
