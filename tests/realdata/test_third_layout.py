"""No caller depends on where a file lives (MEEGQC_NEXT_ROUND_PLAN M2.2,
step 10), on real recordings.

The calculation, the Global Quality Index, the subject reports and the
dataset QA and QC reports of G1 (ds_meg_example_1: MEG, sessions) and G4
(ds_eeg_example_1: EEG) run twice, each step in a process of its own as the
golden runs do (tests/fixtures/layout_runs.py): once in the MEEGqc layout,
once with a third layout registered (tests/fixtures/third_layout.py: every
output at another place, under another name). Every file of the second run
is copied to where the first run has the file of the same kind, recording
and values, its paths inside files translated (paths differ by
construction), and ``scripts/compare_outputs.py --strict-order`` must find
the two folders equal: every number, every row in order, every figure in
place, every page text. A difference is a caller that still depends on where
a file lives.

The third layout also places what the MEEGqc layout does not write and the
BIDS layout does (roadmap 2.4a): the README and the ``.bidsignore`` must be
there too. The column descriptions, which the MEEGqc layout writes as well
(2.4a+), are paired and compared like every other file, and each holds
every column of its tables in both runs, found wherever the layout put them.

Needs the fixture bundle (``MEEGQC_TEST_DATA``). Each variant takes about
two (G4) to four (G1) minutes, the two layouts side by side.
"""
from __future__ import annotations

import importlib.util
import json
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


@pytest.mark.parametrize("variant", ["G1", "G4"])
def test_every_output_written_through_a_third_layout_equals_the_meegqc_layout_s(bundle, tmp_path, variant):
    golden = _load("golden_runs", REPO / "scripts" / "golden_runs.py")
    compare = _load("compare_outputs", REPO / "scripts" / "compare_outputs.py")
    third = _load("third_layout", FIXTURES / "third_layout.py")
    runs = _load("layout_runs", FIXTURES / "layout_runs.py")
    work = tmp_path / "work"
    with ThreadPoolExecutor(max_workers=2) as pool:
        meegqc_ds, third_ds = pool.map(lambda tag: runs.run(golden, work, bundle, tag, variant), ("meegqc", "third"))

    from meg_qc.outputs import Analysis, files, scan
    files.LAYOUTS[third.LAYOUT] = third.layout()  # this process reads the third run
    try:
        analyses = [Analysis(root=ds / "derivatives" / "MEEGqc", source=ds / "derivatives" / "MEEGqc", dataset=ds,
                             layout=layout) for ds, layout in ((meegqc_ds, "meegqc"), (third_ds, "third"))]
        paired = work / "out_paired" / variant / third_ds.name / "derivatives"
        problems, beyond = third.pair(analyses[0], analyses[1], paired / "MEEGqc")
        columns_problems = [runs.column_descriptions_problems(scan(a)) for a in analyses]
    finally:
        del files.LAYOUTS[third.LAYOUT]
    assert not any(problems.values()), problems
    assert {f.kind for f in beyond} == {"readme", "bidsignore"}, sorted({f.kind for f in beyond})
    assert columns_problems == [[], []]
    report = work / f"compare_{variant}.json"
    assert compare.main([str(meegqc_ds / "derivatives"), str(paired), "--strict-order", "--work", str(work),
                         "--json-out", str(report)]) == 0, f"see {report}"
    counts = json.loads(report.read_text())["counts"]
    assert counts.get("equal", 0) > 60 and set(counts) <= {"equal", "present"}, counts
