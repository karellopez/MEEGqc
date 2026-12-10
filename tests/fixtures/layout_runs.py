"""A whole MEEGqc run written through a given layout, each step in a process
of its own as the golden runs do: the calculation, the Global Quality Index,
and the subject, dataset QA and dataset QC reports (tests/realdata:
test_third_layout.py and test_bids_layout.py).

The calculation is told the layout by the setting (``run-meegqc
--output_format <layout>``; the MEEGqc layout is the settings' default); the
GQI and the reports read it from the folder, as they read any analysis.
``REGISTER`` is Python run in each process before MEEGqc's entry point: the
third layout of the tests makes itself one ``output_format`` accepts
(tests/fixtures/third_layout.py); the BIDS layout is one of the package's.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
#: The golden variants a layout's proof runs (MEG with sessions; EEG), and
#: ds_mous of G5 (CTF with continuous head localization: head motion).
DATASETS = {"G1": "ds_meg_example_1", "G4": "ds_eeg_example_1", "G5": "ds_mous"}
#: The steps of a whole run.
STEPS = ("calc", "gqi", "plot")
#: What a process runs first, so that it knows each layout.
REGISTER = {
    "meegqc": "",
    "bids": "",
    "third": f"sys.path.insert(0, {str(FIXTURES)!r}); import third_layout; third_layout.use(); ",
}
#: The calculation's choice of each layout (none: the settings' default).
CHOSEN = {"meegqc": [], "bids": ["--output_format", "bids"], "third": ["--output_format", "third"]}


def run(golden, work: Path, bundle: Path, tag: str, variant: str, steps=STEPS) -> Path:
    """One variant in the layout ``tag`` (a key of :data:`REGISTER`): its
    dataset copy, the outputs in its ``derivatives/MEEGqc``; ``steps`` of
    :data:`STEPS` (all by default). ``golden`` is scripts/golden_runs.py,
    loaded."""
    runner = golden.Runner(REPO, tag, work, bundle)
    config = golden.write_config(REPO, runner.cfg, "all", golden.MEASURES)
    dataset = runner.clone(DATASETS[variant], variant)
    common = ["--inputdata", dataset, "--analysis_mode", "non-profile"]
    for label, entry, args in (
            ("calc", "run_megqc", ["--config", config, "--n_jobs", "1", "--mem-reserve-gb", "0", *CHOSEN[tag]]),
            ("gqi", "run_gqi", []),
            ("plot", "get_plots", ["--qa-subject", "--qa-dataset", "--qc-dataset"])):
        if label not in steps:
            continue
        argv = [entry] + [str(a) for a in common + args]
        code = (f"import sys; {REGISTER[tag]}from meg_qc.test import {entry} as f; "
                f"sys.argv = {json.dumps(argv)}; f()")
        log = runner.logs / f"{variant}_{label}.log"
        started = time.time()
        with open(log, "w") as fh:
            done = subprocess.run([sys.executable, "-c", code], cwd=runner.cwd, env=runner.env,
                                  stdout=fh, stderr=subprocess.STDOUT)
        assert done.returncode == 0, f"{tag} {variant} {label} failed after {time.time() - started:.0f} s: see {log}"
    return dataset


def column_descriptions_problems(inventory):
    """What the column descriptions of an analysis (its scan) miss: one per
    kind of table (desc and modality) its results hold, each holding every
    column of those tables, in the order they first appear, with the
    registry's text. Every layout writes them (roadmap 2.4a+)."""
    from meg_qc.outputs import columns, header, read
    from meg_qc.outputs import kinds as K
    expected = {}
    for found in inventory.found:
        if found.kind in K.RESULT_TABLES:
            k = K.kind(found.kind)
            modality = found.recording.modality if found.recording else found.param("modality")
            kind_name, names = expected.setdefault((K.fill(k.desc, dict(found.params)), modality), (k.name, []))
            names += [c for c in header(found) if c not in names]
    written = {(f.param("table"), f.param("modality")): f for f in inventory.found
               if f.kind == "column_descriptions"}
    problems = [f"no column description for {key}" for key in expected if key not in written]
    problems += [f"a column description without a table: {key}" for key in written if key not in expected]
    for key, (kind_name, names) in expected.items():
        if key in written and read(written[key]) != columns.sidecar(kind_name, names):
            problems.append(f"{key}: not every column of its tables, or another text")
        undescribed = columns.undescribed(kind_name, names)
        if undescribed:
            problems.append(f"{key}: columns the registry does not describe: {undescribed[:5]}")
    return problems
