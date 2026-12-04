"""A whole run in the BIDS layout (MEEGQC_NEXT_ROUND_PLAN 2.4a, 2.4b), on
real recordings.

The calculation, the Global Quality Index, the subject reports and the
dataset QA and QC reports of G1 (ds_meg_example_1: MEG, sessions) and G4
(ds_eeg_example_1: EEG) run twice, each step in a process of its own as the
golden runs do: once in the MEEGqc layout, once in the BIDS layout, chosen by
the setting (``run-meegqc --output_format bids``; the GQI and the reports
read it from the folder, roadmap 2.5). Then:

(a) every file of the MEEGqc layout has its BIDS-layout counterpart (paired
    by kind, recording and values; paths inside files translated, since
    paths differ by construction), and ``scripts/compare_outputs.py
    --strict-order`` finds the two equal: every number, every row in order,
    every figure, every page text, the reports included;
(b) the BIDS layout's other files are exactly the descriptions (MEEGqc's
    own, in the MEEGqc folder), the READMEs, the ``.bidsignore`` files and
    the files a BIDS rule defines (2.4b: each recording's channels and events
    files with their JSON; no recording of G1 or G4 has head motion or a
    plugin's physio), each holding its MEEGqc tables' values
    (tests/fixtures/bids_round_trip.py); the column descriptions, which the
    MEEGqc layout writes too (2.4a+), are paired and compared in (a), and in
    both runs each describes every column of the tables of its kind;
(c) MEEGqc's own BIDS rules (tests/fixtures/bids_rules.py) hold for the
    derivative dataset ``calculation/`` and for the MEEGqc folder.

Needs the fixture bundle (``MEEGQC_TEST_DATA``). Each variant takes about
two (G4) to four (G1) minutes, the two layouts side by side.

The recordings of G1 and G4 are 10 s crops, on which no head position is
estimated: the motion files are checked on ds_mous of G5 (CTF, continuous
head localization), its calculation alone in the BIDS layout.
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
#: description is another file than the derivative dataset's), but the files
#: a BIDS rule defines.
BEYOND_MEEGQC = {"readme", "bidsignore", "holder_description", "holder_readme", "holder_bidsignore"}
#: The files a BIDS rule defines each variant has: two recordings, each a
#: channels and an events file with their sidecars.
BIDS_DEFINED = {"bids_channels": 2, "bids_channels_sidecar": 2, "bids_events": 2, "bids_events_sidecar": 2}
#: And each recording's coordinate system file, with a MEG recording's head
#: shape (G1's two MEG recordings; G4's two EEG recordings have none).
WITH_DIGITIZATION = {"G1": {"bids_coordsystem": 2, "bids_headshape": 2}, "G4": {"bids_coordsystem": 2}}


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
    round_trip = _load("bids_round_trip", FIXTURES / "bids_round_trip.py")
    work = tmp_path / "work"
    with ThreadPoolExecutor(max_workers=2) as pool:
        meegqc_ds, bids_ds = pool.map(lambda tag: runs.run(golden, work, bundle, tag, variant), ("meegqc", "bids"))

    from meg_qc.outputs import Analysis, detect, layout_bids, scan
    from meg_qc.outputs.kinds import CURRENT
    # The setting chose each run's layout; the GQI and the reports followed it.
    assert detect(meegqc_ds) == {("meegqc", CURRENT)} and detect(bids_ds) == {("bids", "unreleased")}
    meegqc, bids = (Analysis(root=ds / "derivatives" / "MEEGqc", source=ds / "derivatives" / "MEEGqc", dataset=ds,
                             layout=layout) for ds, layout in ((meegqc_ds, "meegqc"), (bids_ds, "bids")))
    paired = work / "out_paired" / variant / bids_ds.name / "derivatives"
    problems, beyond = third.pair(meegqc, bids, paired / "MEEGqc", layout=layout_bids)
    # (a) every MEEGqc-layout file has its counterpart, equal. The BIDS
    # layout's calculation also times its BIDS-defined files, a stage of its
    # own the MEEGqc layout has not: one row per recording of the stages
    # file, left out here (the levels file counts it among a recording's
    # parts, which the comparison does not read: it names rows by level and
    # name).
    assert not any(problems.values()), problems
    timed = 0
    for timings in paired.rglob("*_stages.tsv"):
        lines = timings.read_text(encoding="utf-8").splitlines(keepends=True)
        stage = lines[0].rstrip("\n").split("\t").index("stage_id")
        extra = [line for line in lines[1:] if line.rstrip("\n").split("\t")[stage] == "bids_files"]
        timed += len(extra)
        timings.write_text("".join(line for line in lines if line not in extra), encoding="utf-8")
    assert timed == BIDS_DEFINED["bids_channels"], "one row per recording"
    report = work / f"compare_{variant}.json"
    assert compare.main([str(meegqc_ds / "derivatives"), str(paired), "--strict-order", "--work", str(work),
                         "--json-out", str(report)]) == 0, f"see {report}"
    counts = json.loads(report.read_text())["counts"]
    assert counts.get("equal", 0) > 60 and set(counts) <= {"equal", "present"}, counts
    # (b) and nothing else but the descriptions, READMEs and .bidsignore
    # files and the files a BIDS rule defines, which hold the tables' values;
    # the column descriptions complete in both layouts.
    from meg_qc.outputs.kinds import BIDS_FILES
    assert {f.kind for f in beyond if f.kind not in BIDS_FILES} == BEYOND_MEEGQC, sorted({f.kind for f in beyond})
    defined = {**BIDS_DEFINED, **WITH_DIGITIZATION[variant]}
    assert round_trip.counts(bids) == defined
    assert sum(f.kind in BIDS_FILES for f in beyond) == sum(defined.values())
    assert round_trip.problems(bids) == []
    assert [runs.column_descriptions_problems(scan(a)) for a in (meegqc, bids)] == [[], []]
    # (c) MEEGqc's own BIDS rules.
    assert rules.dataset_problems(bids.root / "calculation") == []
    assert rules.meegqc_folder_problems(bids.root) == []


def test_a_ctf_recording_s_head_motion_follows_bids_in_the_bids_layout(bundle, tmp_path):
    """ds_mous's calculation in the BIDS layout: every recording's head motion
    in the motion datatype (no header row, its _motion.json and
    _channels.tsv), equal to its MEEGqc head motion table, which stays beside
    the recording's other results; MEEGqc's own BIDS rules hold."""
    golden = _load("golden_runs", REPO / "scripts" / "golden_runs.py")
    runs = _load("layout_runs", FIXTURES / "layout_runs.py")
    rules = _load("bids_rules", FIXTURES / "bids_rules.py")
    round_trip = _load("bids_round_trip", FIXTURES / "bids_round_trip.py")
    ds = runs.run(golden, tmp_path / "work", bundle, "bids", "G5", steps=("calc",))

    from meg_qc.outputs import Analysis, detect, scan, select
    root = ds / "derivatives" / "MEEGqc"
    assert detect(ds) == {("bids", "unreleased")}
    bids = Analysis(root=root, source=root, dataset=ds, layout="bids")
    counts = round_trip.counts(bids)
    assert {kind: counts.get(kind) for kind in ("bids_motion", "bids_motion_sidecar", "bids_motion_channels",
                                                "bids_motion_channels_sidecar")} == dict.fromkeys(
        ("bids_motion", "bids_motion_sidecar", "bids_motion_channels", "bids_motion_channels_sidecar"), 2)
    assert round_trip.problems(bids) == []
    assert all(f.path.parent.name == "meg" for f in select(scan(bids), "head_motion"))
    assert rules.dataset_problems(root / "calculation") == []
    assert rules.meegqc_folder_problems(root) == []
