#!/usr/bin/env python
"""Corpus runs: MEEGqc on every dataset of the test corpus, compared with the
same runs of a git commit (roadmap M6, step T; decisions 20 and 21).

    python scripts/corpus_runs.py [--base REF] [--tree DIR] [--full]
        [--corpus DIR ...] [--work DIR] [--datasets NAME,...] [--parallel N]
        [--jobs N] [--hashseed N|random] [--no-megnet] [--reference-only]

The corpus is every BIDS dataset (a folder holding ``dataset_description.json``)
in the folders ``--corpus`` names (default: ``MEEGQC_CORPUS``, folders separated
as in PATH). It is read, never written: every output goes to
``--derivatives_output`` in the work folder, and a run that leaves a file newer
than its start in a dataset fails.

Light (the default), for every step: each dataset with the tree's default
settings but ``[GENERAL] data_crop_tmax = 120`` (two minutes of each
recording), at most two subjects (LIGHT_SUBJECTS says which and why), then its
subject and dataset reports; and the MEGnet run: one ds_camcan subject with
``[MEGNET] ecg = always`` and ``eog = always``. ``--full``, for the end phase:
every subject, whole recordings, and MEGnet on every MEG dataset.

The reference is the same runs of the commit ``--base`` (default HEAD),
exported with ``git archive`` (never a checkout) into the work folder; it is
built when it is missing or incomplete (macOS deletes /tmp files untouched for
three days, so nothing depends on old scratch). The tree (default: this
repository's working tree, as it is) is run every time. Then each run's
outputs are compared with the reference's through compare_outputs.py and every
difference is explained by kind (explain_outputs.py: values moved, how much
and where; a file, column or key added or gone; a report changed).

Everything is in ``<work>/<light|full>/`` (default work: ``MEEGQC_CORPUS_WORK``,
else ``<temp>/meegqc_corpus``): ``tree_ref-<commit>/`` the exported commit,
``out_<tag>/<run>/`` the outputs (``<run>/<dataset>/derivatives/MEEGqc``) and
``runs.json`` (each run's commands, exit codes, seconds), ``logs/<tag>/``,
``configs/<tag>/``, ``settings/<tag>/`` (MEEGQC_SETTINGS_DIR), ``cwd/<tag>/``
and the comparison: ``comparison.md`` (per run: the verdict, the seconds of
both, the differences explained; per dataset and channel type the medians
before and after) and ``comparison.json``. Exit 0 when every run passed and
every output equals the reference's (but run times), 1 when outputs differ,
2 when a run failed or wrote into a dataset.

Every MEEGqc process gets the same PYTHONHASHSEED (0 unless ``--hashseed``
says otherwise) in the reference and the tree: the comparison is about the
code, not about the order a set gives (``meg_qc_pipeline.py`` picks a
subject's EEG file from a set of extensions; step C makes it deterministic).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def _sibling(name: str):
    """A script of this folder, imported once by its path."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


golden = _sibling("golden_runs")
explain_outputs = _sibling("explain_outputs")

#: Seconds of each recording a light run computes ([GENERAL] data_crop_tmax).
LIGHT_SECONDS = 120
#: The subjects of each dataset a light run computes: at most two, so that every format, system
#: and special case of the corpus is reached, and one where a subject holds six or more
#: recordings. A dataset of the corpus not listed here runs its first two subjects.
LIGHT_SUBJECTS = {
    # MEG
    "ds000246": ("0001",),                     # CTF, two runs, EEG channels in the MEG file (the only subject)
    "ds000247": ("0002", "0003"),              # CTF, resting state
    "ds004837": ("2218A", "2221A"),            # MEGIN with continuous head localization (cHPI)
    "ds005356": ("M87100058", "M87100403"),    # MEGIN; M87100058's recording is split in two FIF files
    "ds006035": ("sm04",),                     # MEGIN with EEG, three runs
    "ds_1": ("009", "012"),                    # MEGIN, a session of two tasks each
    "ds_MNI": ("MPN0000002",),                 # CTF, four recordings, one of them an empty room
    "ds_camcan": ("CC320904", "CC321025"),     # MEGIN with cHPI, recorded ECG and EOG
    "ds_meg_example_1": ("009", "012"),        # MEGIN, two tasks each (the golden G1's dataset, whole)
    "ds_meg_example_2": ("CC321053",),         # MEGIN with cHPI: the third camcan subject
    "ds_mous": ("A2004", "V1028"),             # CTF; task recordings in three and four .meg4 files
    # EEG
    "Face13_BIDSVersion_1.1.0": ("OTT166", "OTT167"),   # EDF, BioSemi, one template of positions
    "ds007315": ("G01",),                      # EEGLAB, seven tasks
    "ds007338": ("EP10",),                     # EDF, EGI 129 (the only subject)
    "ds007347": ("001", "005"),                # EEGLAB with PSG channels, channels.tsv types n/a
    "ds_007176": ("CTR009",),                  # BrainVision, eight runs
    "ds_007180": ("01", "04"),                 # BrainVision
    "ds_007181": ("02", "04"),                 # EDF, long recordings
    "ds_007262": ("001", "004"),               # BrainVision, implausible amplitudes
    "ds_007353": ("01",),                      # MEGIN MEG and EEGLAB EEG sessions of one person, 16 runs
    "ds_eeg_example_1": ("01",),               # EEGLAB, CapTrak positions with fiducials, eight runs
}
#: The light MEGnet run: a recording MEGnet takes (MEGIN, at least 105 s once cropped to 120 s).
LIGHT_MEGNET = ("ds_camcan", ("CC320904",))
#: Report flags (golden_runs.plot_flags maps them to those the tree's command offers).
REPORTS = ("--subject-report", "--dataset-report")
#: How long one MEEGqc command may take (seconds).
LIMIT = {"light": 30 * 60, "full": 4 * 3600}


@dataclass(frozen=True)
class RunSpec:
    """One run: a dataset, the subjects (None: every one) and its settings."""

    key: str
    dataset: str
    raw: str
    subjects: tuple | None
    config: str           # light, full, light_megnet, full_megnet

    def signature(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


# ---- the corpus and the plan -----------------------------------------------------------------

def find_datasets(folders) -> dict[str, Path]:
    """{name: folder} of every BIDS dataset directly in ``folders`` (the first of a name wins)."""
    found: dict[str, Path] = {}
    for folder in folders:
        for entry in sorted(Path(folder).iterdir()) if Path(folder).is_dir() else []:
            if (entry / "dataset_description.json").is_file() and entry.name not in found:
                found[entry.name] = entry
    return found


def subjects_of(raw: Path) -> list[str]:
    return sorted(p.name[4:] for p in raw.glob("sub-*") if p.is_dir())


def is_meg(raw: Path) -> bool:
    return any(raw.glob("sub-*/meg")) or any(raw.glob("sub-*/ses-*/meg"))


def light_subjects(name: str, raw: Path) -> tuple:
    """The subjects a light run computes; refuses a listed subject the dataset lacks."""
    have = subjects_of(raw)
    chosen = LIGHT_SUBJECTS.get(name, tuple(have[:2]))
    missing = [s for s in chosen if s not in have]
    if missing:
        raise SystemExit(f"{name} has no subject {', '.join(missing)}: update LIGHT_SUBJECTS in {__file__}")
    return tuple(chosen)


def plan(datasets: dict[str, Path], full: bool, megnet: bool) -> list[RunSpec]:
    """Every run of a light or full set (run_set starts the longest first)."""
    mode = "full" if full else "light"
    runs = [RunSpec(name, name, str(raw), None if full else light_subjects(name, raw), mode)
            for name, raw in sorted(datasets.items())]
    if not megnet:
        return runs
    if full:
        return runs + [RunSpec(f"megnet_{n}", n, str(raw), None, "full_megnet")
                       for n, raw in sorted(datasets.items()) if is_meg(raw)]
    name, subjects = LIGHT_MEGNET
    return runs + ([RunSpec("megnet", name, str(datasets[name]), subjects, "light_megnet")] if name in datasets else [])


# ---- running a set ---------------------------------------------------------------------------

def write_configs(tree: Path, folder: Path) -> None:
    """The tree's own settings.ini, cropped for the light runs, and with MEGnet always for the MEGnet runs."""
    folder.mkdir(parents=True, exist_ok=True)
    text = (tree / "meg_qc" / "settings" / "settings.ini").read_text(encoding="utf-8")
    light = re.sub(r"(?m)^data_crop_tmax\s*=.*$", f"data_crop_tmax = {LIGHT_SECONDS}", text)
    megnet = "\n[MEGNET]\necg = always\neog = always\n"
    for name, body in (("full", text), ("light", light), ("full_megnet", text + megnet),
                       ("light_megnet", light + megnet)):
        (folder / f"{name}.ini").write_text(body, encoding="utf-8")


def newer_files(raw: Path, since: float) -> list[str]:
    """Files of a dataset modified after ``since`` (a run must write none)."""
    out = []
    for folder, _, files in os.walk(raw):
        out += [os.path.join(folder, f) for f in files
                if f != ".DS_Store" and os.path.getmtime(os.path.join(folder, f)) > since]
    return sorted(out)


class Set:
    """The runs of one tree in one mode: ``<root>/out_<tag>``, ``logs/<tag>`` ..."""

    def __init__(self, root: Path, tag: str, tree: Path, hashseed, jobs: int):
        self.root, self.tag, self.tree, self.jobs = root, tag, tree, jobs
        self.out = root / f"out_{tag}"
        self.logs = root / "logs" / tag
        self.cwd = root / "cwd" / tag
        for folder in (self.out, self.logs, self.cwd):
            folder.mkdir(parents=True, exist_ok=True)
        write_configs(tree, root / "configs" / tag)
        self.env = golden.child_environment(tree, root, tag, hashseed)

    def command(self, entry: str, args: list) -> list:
        code = (f"import sys; from meg_qc.test import {entry} as f; "
                f"sys.argv = {json.dumps([entry] + [str(a) for a in args])}; f()")
        return [sys.executable, "-c", code]

    def steps(self, spec: RunSpec) -> list[tuple[str, list]]:
        """(label, argv) of a run: the calculation, then the subject and dataset reports."""
        where = ["--inputdata", spec.raw, "--derivatives_output", str(self.out / spec.key)]
        calc = where + ["--config", str(self.root / "configs" / self.tag / f"{spec.config}.ini"),
                        "--n_jobs", str(self.jobs)] + (["--subs", *spec.subjects] if spec.subjects else [])
        plots = where + golden.plot_flags(self.tree, self.env, REPORTS) + ["--njobs", str(self.jobs)]
        return [("calculation", self.command("run_megqc", calc)),
                ("reports", self.command("get_plots", plots))]

    def run(self, spec: RunSpec, limit: int) -> dict:
        shutil.rmtree(self.out / spec.key, ignore_errors=True)
        record = {"spec": asdict(spec), "signature": spec.signature(), "steps": []}
        start = time.time()
        for label, argv in self.steps(spec):
            record["steps"].append(self._step(spec, label, argv, limit))
            if record["steps"][-1]["exit"] != 0:
                break
        record["seconds"] = round(time.time() - start, 1)
        record["written_into_dataset"] = newer_files(Path(spec.raw), start)[:20]
        record["ok"] = all(s["exit"] == 0 for s in record["steps"]) and not record["written_into_dataset"]
        print(f"[{self.tag}] {spec.key}: {'ok' if record['ok'] else 'FAILED'} {record['seconds']:.0f} s", flush=True)
        return record

    def _step(self, spec: RunSpec, label: str, argv: list, limit: int) -> dict:
        log = self.logs / f"{spec.key}_{label}.log"
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            fh.write(f"$ {argv[-1]}\n")
            fh.flush()
            try:
                code = subprocess.run(argv, cwd=self.cwd, env=self.env, stdout=fh, stderr=subprocess.STDOUT,
                                      timeout=limit).returncode
            except subprocess.TimeoutExpired:
                code = 124
                fh.write(f"\nstopped after {limit} s\n")
        return {"step": label, "exit": code, "seconds": round(time.time() - t0, 1), "log": str(log)}


def previous_seconds(root: Path) -> dict[str, float]:
    """Each run's seconds in the newest record of this mode, to start the longest runs first."""
    records = sorted(root.glob("out_*/runs.json"), key=lambda p: p.stat().st_mtime)
    if not records:
        return {}
    return {k: r.get("seconds", 0) for k, r in json.loads(records[-1].read_text()).get("runs", {}).items()}


def run_set(work_set: Set, specs: list[RunSpec], parallel: int, limit: int, keep: dict | None = None,
            then=None) -> dict:
    """Run ``specs`` (``parallel`` at once, the longest first); ``keep``: records reused as they are;
    ``then(record)`` is called as each run ends (its comparison starts while the others run)."""
    keep = dict(keep or {})
    todo = [s for s in specs if s.key not in keep]
    longest = previous_seconds(work_set.root)
    todo.sort(key=lambda s: -longest.get(s.key, 0))
    t0 = time.time()

    def one(spec):
        record = work_set.run(spec, limit)
        if then is not None:
            then(record)
        return record
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        done = list(pool.map(one, todo))
    runs = {**keep, **{r["spec"]["key"]: r for r in done}}
    record = {"tag": work_set.tag, "tree": str(work_set.tree), "version": golden.tree_version(work_set.tree),
              "hashseed": work_set.env.get("PYTHONHASHSEED"), "parallel": parallel, "jobs": work_set.jobs,
              "megnet_installed": importlib.util.find_spec("MEGnet") is not None,
              "wall_seconds": round(time.time() - t0, 1), "runs": {s.key: runs[s.key] for s in specs}}
    (work_set.out / "runs.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def reusable(out: Path, specs: list[RunSpec]) -> dict:
    """The runs of an earlier reference set that are complete and planned the same."""
    runs = _recorded(out)
    wanted = {s.key: s.signature() for s in specs}
    return {k: r for k, r in runs.items()
            if wanted.get(k) == r.get("signature") and all(st["exit"] == 0 for st in r["steps"])
            and (out / k).is_dir()}


def commit_of(ref: str, repo: Path = REPO) -> str:
    """The commit a git reference names, in full."""
    done = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{ref!r} names no commit of {repo}: give --base a branch, a tag or a commit")
    return done.stdout.strip()


def reference(root: Path, ref: str, specs: list[RunSpec], args) -> dict:
    """The reference set of commit ``ref``: built where missing or incomplete, else reused."""
    sha = commit_of(ref)
    tag = f"ref-{sha[:12]}"
    tree = root / f"tree_{tag}"
    if not (tree / "pyproject.toml").is_file():
        shutil.rmtree(tree, ignore_errors=True)
        golden.export_ref(sha, tree, REPO)
    keep = reusable(root / f"out_{tag}", specs)
    work_set = Set(root, tag, tree, args.hashseed, args.jobs)
    if len(keep) == len(specs):
        print(f"reference {tag}: complete, reused")
        return json.loads((work_set.out / "runs.json").read_text(encoding="utf-8"))
    print(f"reference {tag}: {len(specs) - len(keep)} of {len(specs)} runs to build", flush=True)
    earlier = _recorded(work_set.out)
    record = run_set(work_set, specs, args.parallel, LIMIT[args.mode], keep)
    record.update(commit=sha, runs={**earlier, **record["runs"]})   # the runs of other plans stay recorded
    (work_set.out / "runs.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def _recorded(out: Path) -> dict:
    path = out / "runs.json"
    return json.loads(path.read_text(encoding="utf-8")).get("runs", {}) if path.is_file() else {}


# ---- comparing -------------------------------------------------------------------------------

def megnet_seen(out: Path) -> dict:
    """What says MEGnet ran: its files in the calculation, its reference named in a subject report."""
    files = [p for p in out.rglob("*") if p.is_file() and "megnet" in p.name.lower()]
    reports = [p for p in out.rglob("*.html") if "subject" in p.name.lower()]
    named = any("MEGnet_ECG" in p.read_text(encoding="utf-8", errors="replace") for p in reports)
    return {"files": len(files), "report_names_its_reference": named}


def compare_run(root: Path, key: str, ref: dict, tree: dict) -> dict:
    """One run of the tree against the reference: its verdict, both times, the differences explained."""
    a, b = root / f"out_{ref['tag']}" / key, root / f"out_{tree['tag']}" / key
    out = {"run": key, "seconds": [ref["runs"][key]["seconds"], tree["runs"][key]["seconds"]]}
    if not tree["runs"][key]["ok"]:
        return {**out, "verdict": "failed", "detail": _failure(tree["runs"][key])}
    if not ref["runs"][key]["ok"]:
        return {**out, "verdict": "reference failed", "detail": _failure(ref["runs"][key])}
    code, explained = explain_in_process(a, b, [ref["tree"], tree["tree"]], root / "logs" / tree["tag"] / key)
    if code not in (0, 1):
        return {**out, "verdict": "not compared", "detail": explained}
    groups = explained["groups"]
    out.update(verdict="equal" if code == 0 else "differs", groups=groups,
               lines=explain_outputs.report_lines(groups))
    if key.startswith("megnet"):
        out["megnet"] = megnet_seen(b)
    return out


def explain_in_process(a: Path, b: Path, sources: list, stem: Path, strict: bool = False) -> tuple[int, dict | str]:
    """explain_outputs.py on A and B in a process of its own (runs are compared side by side):
    (its exit code, its JSON; or the end of its output when it did not finish), its printout in
    ``<stem>_compare.txt``."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    target, log = stem.with_name(stem.name + "_compare.json"), stem.with_name(stem.name + "_compare.txt")
    argv = [sys.executable, str(HERE / "explain_outputs.py"), str(a), str(b), "--json-out", str(target)]
    argv += [f"--source={tree}" for tree in sources] + (["--strict-order"] if strict else [])
    with open(log, "w", encoding="utf-8") as fh:
        code = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT).returncode
    if code in (0, 1) and target.is_file():
        return code, json.loads(target.read_text(encoding="utf-8"))
    return 2, " | ".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:])


def _failure(record: dict) -> str:
    if record["written_into_dataset"]:
        return f"wrote into the dataset: {', '.join(record['written_into_dataset'][:3])}"
    step = next((s for s in record["steps"] if s["exit"] != 0), record["steps"][-1])
    tail = Path(step["log"]).read_text(encoding="utf-8", errors="replace").splitlines()[-3:] \
        if Path(step["log"]).is_file() else []
    return f"{step['step']} exit {step['exit']}: " + " | ".join(t.strip() for t in tail)


# ---- before and after ------------------------------------------------------------------------

#: The calculation's tables a before/after reads, by the name they end with.
STD_TABLE, PTP_TABLE, DRIFT_TABLE = "_desc-STDs_{m}.tsv", "_desc-PtPsManual_{m}.tsv", "_desc-Drift_{m}.tsv"
METRICS_FILE = "_desc-SimpleMetrics_{m}.json"
#: The dataset's table of recordings (its mains share per channel type) and the GQI table of an attempt.
RECORDINGS_TABLE, GQI_TABLE = "desc-DatasetRecordings_{m}.tsv", "desc-GlobalQualityIndexAttempt*_{m}.tsv"
_EMPTY = {"std": [], "ptp": [], "drift": [], "noisy": 0, "flat": 0, "recordings": 0}


def _column_of(path: Path, kind: str, column: str) -> list:
    """A table's values of one channel type; none when the table is absent (a measure switched off)."""
    if not path.is_file():
        return []
    table = pd.read_csv(path, sep="\t")
    return table.loc[table["Type"] == kind, column].astype(float).tolist()


def _add_recording(per: dict, std_file: Path, modality: str) -> None:
    """One recording's channels into the per-type collections: values, flags and the names flagged."""
    std = pd.read_csv(std_file, sep="\t")
    stem = str(std_file)[: -len(STD_TABLE.format(m=modality))]
    metrics = json.loads(Path(stem + METRICS_FILE.format(m=modality)).read_text(encoding="utf-8"))
    for kind in std["Type"].unique():
        d = per.setdefault(kind, {**_EMPTY, "std": [], "ptp": [], "drift": [], "noisy_names": Counter(),
                                  "flat_names": Counter()})
        d["recordings"] += 1
        d["std"] += std.loc[std["Type"] == kind, "STD all"].astype(float).tolist()
        d["ptp"] += _column_of(Path(stem + PTP_TABLE.format(m=modality)), kind, "PtP all")
        d["drift"] += _column_of(Path(stem + DRIFT_TABLE.format(m=modality)), kind, "Drift")
        flags = ((metrics.get("STD") or {}).get("STD_all_time_series") or {}).get(kind) or {}
        details = flags.get("details") or {}
        d["noisy"] += flags.get("number_of_noisy_ch") or 0
        d["flat"] += flags.get("number_of_flat_ch") or 0
        d["noisy_names"].update((details.get("noisy_ch") or {}).keys())
        d["flat_names"].update((details.get("flat_ch") or {}).keys())


def _dataset_measures(out: Path, modality: str) -> tuple[dict, float | None]:
    """The median mains share per channel type over the recordings, and the median GQI of the last attempt."""
    mains = {}
    for table in out.rglob(RECORDINGS_TABLE.format(m=modality)):
        t = pd.read_csv(table, sep="\t")
        if {"channel_type", "mains_ratio"} <= set(t.columns):
            mains.update({k: _median(pd.to_numeric(g["mains_ratio"], errors="coerce").dropna().tolist())
                          for k, g in t.groupby("channel_type")})
    attempts = sorted(out.rglob(GQI_TABLE.format(m=modality)), key=_attempt_number)
    gqi = None
    if attempts:
        t = pd.read_csv(attempts[-1], sep="\t")
        gqi = _median(pd.to_numeric(t["GQI"], errors="coerce").dropna().tolist()) if "GQI" in t else None
    return mains, gqi


def _attempt_number(path: Path) -> int:
    found = re.search(r"Attempt(\d+)", path.name)
    return int(found[1]) if found else 0


def _medians(out: Path, modality: str) -> dict:
    """Per channel type: the median whole-recording STD, PtP and drift over every channel of every
    recording, the channels flagged noisy and flat (whole-recording STD) with the names flagged most
    often, the recordings, the median mains share and the median GQI."""
    per: dict[str, dict] = {}
    for std_file in sorted(out.rglob("*" + STD_TABLE.format(m=modality))):
        _add_recording(per, std_file, modality)
    mains, gqi = _dataset_measures(out, modality)
    for kind, d in per.items():
        d.update(mains=mains.get(kind), gqi=gqi)
    return per


def before_after(root: Path, ref: dict, tree: dict, specs: list[RunSpec]) -> list[dict]:
    """Per dataset and channel type: the medians and flags of the reference and of the tree."""
    rows = []
    for spec in specs:
        for modality in ("meg", "eeg"):
            a = _medians(root / f"out_{ref['tag']}" / spec.key, modality)
            b = _medians(root / f"out_{tree['tag']}" / spec.key, modality)
            for kind in sorted(set(a) | set(b)):
                rows.append(_row(spec.key, kind, a.get(kind), b.get(kind)))
    return rows


def _median(values: list) -> float | None:
    return float(np.median(values)) if values else None


def _most(names: Counter | None) -> str:
    """The channels flagged most often, with how many recordings flagged each (when more than one)."""
    return ", ".join(f"{k} {v}" if v > 1 else k for k, v in (names or Counter()).most_common(4)) or "none"


def _row(key: str, kind: str, a: dict | None, b: dict | None) -> dict:
    row = {"run": key, "type": kind}
    for side, d in (("before", a), ("after", b)):
        d = d or {**_EMPTY, "noisy": None, "flat": None}
        row.update({f"{m}_{side}": _median(d[m]) for m in ("std", "ptp", "drift")})
        row.update({f"noisy_{side}": d["noisy"], f"flat_{side}": d["flat"], f"recordings_{side}": d["recordings"],
                    f"noisy_names_{side}": _most(d.get("noisy_names")), f"flat_names_{side}": _most(d.get("flat_names")),
                    f"mains_{side}": d.get("mains"), f"gqi_{side}": d.get("gqi")})
    return row


def _number(v) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.4g}"


def _before_after_lines(rows: list[dict]) -> list[str]:
    lines = ["", "## Per dataset and channel type (before = reference, after = tree)", "",
             "Medians over every channel of every recording, in SI units (T, T/m, V); the channels flagged noisy and "
             "flat by the whole-recording STD, summed over the recordings, with those flagged most often (and in how "
             "many recordings); mains: the median share of the spectrum at the line frequency (DatasetRecordings "
             "mains_ratio); GQI: the median of the last attempt.", "",
             "| Run | Type | Rec. | STD | PtP | Drift | Noisy | Flat | Mains | GQI |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        pair = {m: f"{_number(r[f'{m}_before'])} / {_number(r[f'{m}_after'])}"
                for m in ("std", "ptp", "drift", "mains", "gqi")}
        lines.append(f"| {r['run']} | {r['type']} | {r['recordings_before']} / {r['recordings_after']} | "
                     f"{pair['std']} | {pair['ptp']} | {pair['drift']} | {r['noisy_before']} ({r['noisy_names_before']})"
                     f" / {r['noisy_after']} ({r['noisy_names_after']}) | {r['flat_before']} ({r['flat_names_before']})"
                     f" / {r['flat_after']} ({r['flat_names_after']}) | {pair['mains']} | {pair['gqi']} |")
    return lines


def markdown(comparison: dict) -> str:
    """comparison.md: the verdicts, the times, the differences explained, the medians before and after."""
    lines = [f"# Corpus runs ({comparison['mode']}): {comparison['tree']} against {comparison['reference']}", "",
             f"Verdict: **{comparison['verdict']}**. Wall time: reference {comparison['wall'][0]:.0f} s (when "
             f"built), tree {comparison['wall'][1]:.0f} s.", "",
             "| Run | Verdict | Seconds reference / tree |", "|---|---|---|"]
    for r in comparison["runs"]:
        lines.append(f"| {r['run']} | {r['verdict']} | {r['seconds'][0]:.0f} / {r['seconds'][1]:.0f} |")
    for r in comparison["runs"]:
        if r["verdict"] != "equal" or r.get("megnet"):
            lines += ["", f"## {r['run']}: {r['verdict']}", ""] + [f"    {x}" for x in r.get("lines", [])]
            lines += [f"    {r['detail']}"] if r.get("detail") else []
            lines += [f"    MEGnet: {r['megnet']}"] if r.get("megnet") else []
    lines += _before_after_lines(comparison["before_after"])
    return "\n".join(lines) + "\n"


def compare_sets(root: Path, ref: dict, tree: dict, specs: list[RunSpec], parallel: int = 4,
                 compared: dict | None = None) -> dict:
    """Every run of the tree against the reference (``parallel`` at once; ``compared``: the runs
    compared already, by key), and the medians before and after."""
    compared = compared or {}
    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        runs = list(pool.map(lambda s: compared.get(s.key) or compare_run(root, s.key, ref, tree), specs))
    failed = any(r["verdict"] in ("failed", "reference failed", "not compared") for r in runs)
    verdict = "failed" if failed else ("equal" if all(r["verdict"] == "equal" for r in runs) else "differs")
    return {"mode": specs[0].config.split("_")[0] if specs else "light", "verdict": verdict,
            "reference": ref["tag"], "tree": tree["tag"], "wall": [ref.get("wall_seconds", 0), tree["wall_seconds"]],
            "megnet_installed": tree.get("megnet_installed"), "runs": runs,
            "before_after": before_after(root, ref, tree, specs)}


def run_and_compare(root: Path, ref: dict, work_set: Set, specs: list[RunSpec], args) -> tuple[dict, dict]:
    """The tree's runs, each compared with the reference's as soon as it ends: (the runs' record,
    {key: its comparison})."""
    futures = {}
    with ThreadPoolExecutor(max_workers=max(args.parallel, 4)) as comparing:
        def then(run_record):
            key = run_record["spec"]["key"]
            alone = {"tag": work_set.tag, "tree": str(work_set.tree), "runs": {key: run_record}}
            futures[key] = comparing.submit(compare_run, root, key, ref, alone)
        record = run_set(work_set, specs, args.parallel, LIMIT[args.mode], then=then)
        return record, {key: f.result() for key, f in futures.items()}


# ---- the command -----------------------------------------------------------------------------

def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="HEAD", help="the commit whose runs are the reference (default HEAD)")
    ap.add_argument("--tree", type=Path, default=REPO, help="the source tree to run (default this repository)")
    ap.add_argument("--full", action="store_true", help="every subject, whole recordings (the end phase)")
    ap.add_argument("--corpus", nargs="+", type=Path,
                    default=[Path(p) for p in os.environ.get("MEEGQC_CORPUS", "").split(os.pathsep) if p],
                    help="folders holding the datasets (default: MEEGQC_CORPUS)")
    ap.add_argument("--work", type=Path, default=Path(os.environ.get("MEEGQC_CORPUS_WORK") or
                                                      Path(tempfile.gettempdir()) / "meegqc_corpus"))
    ap.add_argument("--datasets", default="", help="only these datasets, comma separated")
    ap.add_argument("--parallel", type=int, default=None, help="datasets at once (light 4, full 1)")
    ap.add_argument("--jobs", type=int, default=None, help="MEEGqc's --n_jobs per dataset (light 2, full 3)")
    ap.add_argument("--hashseed", default="0", help="PYTHONHASHSEED of every run, or 'random'")
    ap.add_argument("--no-megnet", action="store_true", help="leave the MEGnet run out")
    ap.add_argument("--reference-only", action="store_true", help="build the reference, run nothing else")
    args = ap.parse_args(argv)
    args.mode = "full" if args.full else "light"
    args.parallel = args.parallel or (1 if args.full else 4)
    args.jobs = args.jobs or (3 if args.full else 2)
    args.hashseed = None if args.hashseed == "random" else args.hashseed
    return ap, args


def chosen_datasets(ap, args) -> dict[str, Path]:
    datasets = find_datasets(args.corpus)
    if not datasets:
        ap.error("no dataset found: give --corpus (or set MEEGQC_CORPUS) to the folders holding the datasets")
    wanted = [d for d in args.datasets.split(",") if d]
    unknown = [d for d in wanted if d not in datasets]
    if unknown:
        ap.error(f"no dataset {unknown[0]} in {', '.join(map(str, args.corpus))}")
    return {k: v for k, v in datasets.items() if not wanted or k in wanted}


def main(argv=None) -> int:
    ap, args = parse(argv)
    specs = plan(chosen_datasets(ap, args), args.full, not args.no_megnet)
    root = (args.work / args.mode).absolute()
    root.mkdir(parents=True, exist_ok=True)
    ref = reference(root, args.base, specs, args)
    if args.reference_only:
        return 0
    tree = args.tree.absolute()
    shutil.rmtree(root / "out_tree", ignore_errors=True)
    record, compared = run_and_compare(root, ref, Set(root, "tree", tree, args.hashseed, args.jobs), specs, args)
    comparison = compare_sets(root, ref, record, specs, max(args.parallel, 4), compared)
    comparison["tree"] = str(tree)
    (root / "comparison.json").write_text(json.dumps(comparison, indent=1, default=str), encoding="utf-8")
    (root / "comparison.md").write_text(markdown(comparison), encoding="utf-8")
    for r in comparison["runs"]:
        print(f"{r['run']}: {r['verdict']} ({r['seconds'][0]:.0f} s / {r['seconds'][1]:.0f} s)")
    print(f"corpus runs ({args.mode}): {comparison['verdict']}; {root / 'comparison.md'}")
    return {"equal": 0, "differs": 1}.get(comparison["verdict"], 2)


if __name__ == "__main__":
    sys.exit(main())
