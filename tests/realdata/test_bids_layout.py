"""A whole run in the BIDS layout (MEEGQC_NEXT_ROUND_PLAN 2.4a), on real
recordings.

The calculation, the Global Quality Index, the subject reports and the
dataset QA and QC reports of G1 (ds_meg_example_1: MEG, sessions) and G4
(ds_eeg_example_1: EEG) run twice, each step in a process of its own as the
golden runs do: once in the MEEGqc layout, once in the BIDS layout. Then:

(a) every file of the MEEGqc layout has its BIDS-layout counterpart (paired
    by kind, recording and values; paths inside files translated, since
    paths differ by construction), and ``scripts/compare_outputs.py
    --strict-order`` finds the two equal: every number, every row in order,
    every figure, every page text, the reports included;
(b) the BIDS layout's other files are exactly the descriptions (MEEGqc's
    own, in the MEEGqc folder), the READMEs and the ``.bidsignore`` files;
    the column descriptions, which the MEEGqc layout writes too (2.4a+), are
    paired and compared in (a), and in both runs each describes every column
    of the tables of its kind;
(c) MEEGqc's own BIDS rules (tests/fixtures/bids_rules.py) hold for the
    derivative dataset ``calculation/`` and for the MEEGqc folder.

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

#: What the BIDS layout writes and the MEEGqc layout does not (without
#: profiles: the MEEGqc folder is the analysis folder, so its own
#: description is another file than the derivative dataset's).
BEYOND_MEEGQC = {"readme", "bidsignore", "holder_description", "holder_readme", "holder_bidsignore"}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("variant", ["G1", "G4"])
def test_a_whole_run_in_the_bids_layout_equals_the_meegqc_layout_s_and_follows_bids(bundle, tmp_path, variant):
    golden = _load("golden_runs", REPO / "scripts" / "golden_runs.py")
    compare = _load("compare_outputs", REPO / "scripts" / "compare_outputs.py")
    third = _load("third_layout", FIXTURES / "third_layout.py")
    runs = _load("layout_runs", FIXTURES / "layout_runs.py")
    rules = _load("bids_rules", FIXTURES / "bids_rules.py")
    work = tmp_path / "work"
    with ThreadPoolExecutor(max_workers=2) as pool:
        meegqc_ds, bids_ds = pool.map(lambda tag: runs.run(golden, work, bundle, tag, variant), ("meegqc", "bids"))

    from meg_qc.outputs import Analysis, layout_bids, scan
    meegqc, bids = (Analysis(root=ds / "derivatives" / "MEEGqc", source=ds / "derivatives" / "MEEGqc", dataset=ds,
                             layout=layout) for ds, layout in ((meegqc_ds, "meegqc"), (bids_ds, "bids")))
    paired = work / "out_paired" / variant / bids_ds.name / "derivatives"
    problems, beyond = third.pair(meegqc, bids, paired / "MEEGqc", layout=layout_bids)
    # (a) every MEEGqc-layout file has its counterpart, equal.
    assert not any(problems.values()), problems
    report = work / f"compare_{variant}.json"
    assert compare.main([str(meegqc_ds / "derivatives"), str(paired), "--strict-order", "--work", str(work),
                         "--json-out", str(report)]) == 0, f"see {report}"
    counts = json.loads(report.read_text())["counts"]
    assert counts.get("equal", 0) > 60 and set(counts) <= {"equal", "present"}, counts
    # (b) and nothing else but the descriptions, READMEs and .bidsignore
    # files; the column descriptions complete in both layouts.
    assert {f.kind for f in beyond} == BEYOND_MEEGQC, sorted({f.kind for f in beyond})
    assert [runs.column_descriptions_problems(scan(a)) for a in (meegqc, bids)] == [[], []]
    # (c) MEEGqc's own BIDS rules.
    assert rules.dataset_problems(bids.root / "calculation") == []
    assert rules.meegqc_folder_problems(bids.root) == []
