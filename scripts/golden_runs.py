#!/usr/bin/env python
"""Golden runs: the same five variants of a whole MEEGqc run on one source
tree, to compare its outputs with a reference (roadmap M2.2, section 6).

    python scripts/golden_runs.py (--tree DIR | --ref GITREF) --tag TAG
        [--work DIR] [--only G1,G4] [--hashseed N] [--megnet always]

Then, for each variant, ``python scripts/compare_outputs.py --strict-order
<reference>/<G> <work>/out_<TAG>/<G>``: exit 0 means the tree changed no
output.

``--tree`` runs a folder as it is (a checkout, a frozen copy); ``--ref``
exports that commit of this repository (``git archive``) to
``<work>/tree_<TAG>`` first. Everything a run writes is in the work folder
(default ``/tmp/meegqc_golden_<TAG>``): ``data/<TAG>/<G>/`` (a copy of the
datasets; on macOS an APFS clone), ``configs/<TAG>/``, ``cwd/<TAG>/`` (a working
folder without MEEGqc in it), ``settings/<TAG>/`` (MEEGQC_SETTINGS_DIR),
``logs/<TAG>/`` (every command's output and its time) and ``out_<TAG>/<G>/``
(the outputs; for an in-dataset variant the dataset's ``derivatives/``). The
fixture bundle is read from ``MEEGQC_TEST_DATA`` (or ``--data``) and never
written; the runs use this Python (``sys.executable``), with MEEGqc imported
from the tree through PYTHONPATH.

The version a run records (descriptions, manifests, logs) is the tree's own
(its ``pyproject.toml``), not the version installed in this Python: a
``meg_qc-<version>.dist-info`` holding only METADATA is put first on
PYTHONPATH, where ``importlib.metadata`` finds it before the installed one and
before a stale ``meg_qc.egg-info`` in the tree (the folder holds no package,
so ``import meg_qc`` still finds the tree's). The runs call MEEGqc's
functions, not its console scripts. The report flags are those the tree's own
plotting command offers (``plot_flags``: decision 16's ``--subject-report``,
``--dataset-report``, ``--multi-dataset-report`` and ``--all-reports``, the QA and QC
flags of each for a commit made before it), so the runs of a commit made before a
rename can be the reference of a tree made after it.

| Variant | Data | Where the output goes | Settings | Steps |
|---|---|---|---|---|
| G1 | ds_meg_example_1 | in the dataset, non-profile | all eight measures, 2 jobs | calculation, GQI, every report |
| G2 | ds_meg_example_1_complete | external BIDS-style folder, profile p1 | all eight, MEGnet ``--megnet`` | calculation, GQI, subject and dataset reports |
| G3 | ds_meg_example_1 + ds_meg_example_2 | literal, profile lit | STD, PSD | calculation, GQI, subject, dataset and multi-dataset reports |
| G4 | ds_eeg_example_1 | in the dataset, non-profile | all eight, 2 jobs | calculation, GQI, subject and dataset reports |
| G5 | ds005356 (split FIF), ds_mous (CTF) | in the dataset, non-profile | all eight, 2 jobs | calculation, GQI, subject reports |

A full set takes about 21 minutes on an Apple M1 Pro.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VARIANTS = ("G1", "G2", "G3", "G4", "G5")
#: The measures a settings file switches in [GENERAL] (Drift since 3.3c2n).
MEASURES = ("STD", "PSD", "PTP_manual", "ECG", "EOG", "Head", "Muscle", "Drift")
FAST = ("STD", "PSD")


def default_work(tag: str) -> Path:
    base = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    return base / f"meegqc_golden_{tag}"


def tree_version(tree: Path) -> str:
    """The version a tree declares in its pyproject.toml."""
    text = (Path(tree) / "pyproject.toml").read_text(encoding="utf-8")
    found = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    if not found:
        raise SystemExit(f"{tree}/pyproject.toml declares no version")
    return found.group(1)


def version_folder(tree: Path, work: Path, tag: str) -> Path:
    """A folder holding only ``meg_qc-<version>.dist-info/METADATA`` with
    the tree's version, for PYTHONPATH before the tree."""
    version = tree_version(tree)
    folder = work / "meta" / tag
    shutil.rmtree(folder, ignore_errors=True)
    info = folder / f"meg_qc-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: meg_qc\nVersion: {version}\n",
                                   encoding="utf-8")
    return folder


def child_environment(tree: Path, work: Path, tag: str, hashseed=None) -> dict:
    """The environment of every MEEGqc process of a run."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(version_folder(tree, work, tag)), str(tree)])
    env["MEEGQC_SETTINGS_DIR"] = str(work / "settings" / tag)
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("MEEGQC_TEST_DATA", None)
    # A fixed hash seed only for a comparison that needs one; since 1.14 the
    # outputs do not depend on it. The loky workers inherit it.
    if hashseed is not None:
        env["PYTHONHASHSEED"] = str(hashseed)
    else:
        env.pop("PYTHONHASHSEED", None)
    return env


def export_ref(ref: str, dest: Path, repo: Path = REPO) -> Path:
    """Commit ``ref`` of ``repo`` as a folder (``git archive``)."""
    if dest.exists():
        raise SystemExit(f"{dest} exists; choose a new --tag or remove it")
    dest.mkdir(parents=True)
    archive = dest.with_suffix(".tar")
    with open(archive, "wb") as fh:
        subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", ref], stdout=fh, check=True)
    with tarfile.open(archive) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)
    archive.unlink()
    return dest


#: The plotting command's report flags that do the same, oldest first: before decision 16 (3.3c3)
#: QA and QC had flags of their own. A run of a commit gets the newest of each group its own
#: command offers, so a reference can be built from a commit made before a rename; asked by a newer
#: name, a commit made before the rename gets every flag of the group it offers (the QA and the QC
#: reports it built for what is one report since).
EQUIVALENT_FLAGS = (("--qa-subject", "--subject-report"),
                    ("--qa-dataset", "--qc-dataset", "--dataset-report"),
                    ("--qa-multi-dataset", "--qc-multi-dataset", "--multi-dataset-report"),
                    ("--all", "--all-reports"))
_FLAG = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")
_OFFERED: dict = {}


def offered_flags(tree: Path, env: dict) -> set:
    """The flags the plotting command of ``tree`` lists in its help (cached per tree)."""
    key = str(Path(tree).absolute())
    if key not in _OFFERED:
        code = ("import sys; from meg_qc.test import get_plots as f; "
                "sys.argv = ['run-meegqc-plotting', '--help']; f()")
        # run in the tree: "python -c" puts the current folder first on the path, so a run started in another
        # checkout would read that checkout's command (its flags) instead of the tree's
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", cwd=str(tree))
        _OFFERED[key] = set(_FLAG.findall(done.stdout))
    return _OFFERED[key]


def _flags_for(flag: str, offered: set) -> list:
    """The flags the command offering ``offered`` takes for ``flag``: the newest name of its group when offered;
    else the flag itself when offered; else, for a newer name asked of an older command, every flag of its group
    the command offers (the QA and the QC flags of what is one report since decision 16)."""
    group = next((g for g in EQUIVALENT_FLAGS if flag in g), (flag,))
    if group[-1] in offered:
        return [group[-1]]
    if flag in offered:
        return [flag]
    return [f for f in group if f in offered] or [flag]


def plot_flags(tree: Path, env: dict, flags) -> list:
    """``flags`` as the plotting command of ``tree`` takes them (:func:`_flags_for`), duplicates dropped."""
    offered = offered_flags(tree, env)
    out = []
    for flag in flags:
        for chosen in _flags_for(flag, offered):
            if chosen not in out:
                out.append(chosen)
    return out


def write_config(tree: Path, folder: Path, name: str, enabled, megnet=None) -> Path:
    """The tree's own settings.ini with the metric switches set."""
    text = (tree / "meg_qc" / "settings" / "settings.ini").read_text()
    for key in MEASURES:
        text = re.sub(rf"(?m)^{key}\s*=.*$", f"{key} = {'True' if key in enabled else 'False'}", text)
    if megnet:
        text += f"\n[MEGNET]\necg = {megnet}\neog = {megnet}\n"
    out = folder / f"{name}.ini"
    out.write_text(text)
    return out


class Runner:
    def __init__(self, tree: Path, tag: str, work: Path, bundle: Path, hashseed=None):
        self.tree, self.tag, self.work, self.bundle = tree, tag, work, bundle
        self.logs = work / "logs" / tag
        self.cfg = work / "configs" / tag
        self.cwd = work / "cwd" / tag
        for folder in (self.logs, self.cfg, self.cwd):
            folder.mkdir(parents=True, exist_ok=True)
        self.env = child_environment(tree, work, tag, hashseed)
        self.times = []

    def flags(self, *flags) -> list:
        """The plotting command's flags as this tree takes them (:func:`plot_flags`)."""
        return plot_flags(self.tree, self.env, flags)

    def out(self, variant: str) -> Path:
        return self.work / f"out_{self.tag}" / variant

    def clone(self, name: str, variant: str) -> Path:
        """A fresh copy of a dataset of the bundle (an APFS clone on macOS)."""
        dest_parent = self.work / "data" / self.tag / variant
        dest_parent.mkdir(parents=True, exist_ok=True)
        dest = dest_parent / name
        if dest.exists():
            shutil.rmtree(dest)
        if sys.platform == "darwin":
            done = subprocess.run(["cp", "-cR", str(self.bundle / name), str(dest)], capture_output=True)
            if done.returncode == 0:
                return dest
            shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(self.bundle / name, dest, symlinks=True)
        return dest

    def call(self, label: str, entry: str, args):
        code = (f"import sys; from meg_qc.test import {entry} as f; "
                f"sys.argv = {json.dumps([entry] + [str(a) for a in args])}; f()")
        log = self.logs / f"{label}.log"
        t0 = time.time()
        with open(log, "w") as fh:
            fh.write("$ " + " ".join(str(a) for a in args) + "\n")
            fh.flush()
            proc = subprocess.run([sys.executable, "-c", code], cwd=self.cwd, env=self.env,
                                  stdout=fh, stderr=subprocess.STDOUT)
        seconds = time.time() - t0
        self.times.append({"label": label, "rc": proc.returncode, "seconds": round(seconds, 1)})
        print(f"[{self.tag}] {label}: rc={proc.returncode} {seconds:.1f} s", flush=True)
        return proc.returncode

    def keep_derivatives(self, dataset: Path, variant: str):
        out = self.out(variant) / dataset.name
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(dataset / "derivatives", out / "derivatives", symlinks=True)


def variant_G1(r: Runner, megnet: str):
    cfg = write_config(r.tree, r.cfg, "all", MEASURES)
    ds = r.clone("ds_meg_example_1", "G1")
    common = ["--inputdata", ds, "--analysis_mode", "non-profile"]
    r.call("G1_calc", "run_megqc", common + ["--config", cfg, "--n_jobs", "2", "--mem-reserve-gb", "0"])
    r.call("G1_gqi", "run_gqi", common)
    r.call("G1_plot", "get_plots", common + r.flags("--all-reports"))
    r.keep_derivatives(ds, "G1")


def variant_G2(r: Runner, megnet: str):
    cfg = write_config(r.tree, r.cfg, "all_megnet", MEASURES, megnet=megnet)
    ds = r.clone("ds_meg_example_1_complete", "G2")
    ext = r.out("G2") / "ext"
    if ext.exists():
        shutil.rmtree(ext)
    ext.mkdir(parents=True)
    common = ["--inputdata", ds, "--derivatives_output", ext, "--output_layout", "bids",
              "--analysis_mode", "new-profile", "--analysis_id", "p1"]
    r.call("G2_calc", "run_megqc", common + ["--config", cfg, "--n_jobs", "1", "--mem-reserve-gb", "0"])
    r.call("G2_gqi", "run_gqi", common)
    r.call("G2_plot", "get_plots", common + r.flags("--subject-report", "--dataset-report"))
    # Nothing is written into the dataset itself in this variant; record that.
    inside = sorted(str(p.relative_to(ds)) for p in (ds / "derivatives").rglob("*")) \
        if (ds / "derivatives").exists() else []
    (r.out("G2") / "inside_dataset.json").write_text(json.dumps(inside, indent=1))


def variant_G3(r: Runner, megnet: str):
    cfg = write_config(r.tree, r.cfg, "fast", FAST)
    d1 = r.clone("ds_meg_example_1", "G3")
    d2 = r.clone("ds_meg_example_2", "G3")
    lit = r.out("G3") / "lit"
    if lit.exists():
        shutil.rmtree(lit)
    lit.mkdir(parents=True)
    common = ["--inputdata", d1, d2, "--derivatives_output", lit, "--output_layout", "literal",
              "--analysis_mode", "new-profile", "--analysis_id", "lit"]
    r.call("G3_calc", "run_megqc", common + ["--config", cfg, "--n_jobs", "1", "--mem-reserve-gb", "0"])
    r.call("G3_gqi", "run_gqi", common)
    r.call("G3_plot", "get_plots", common + r.flags("--subject-report", "--dataset-report",
                                                    "--multi-dataset-report"))


def variant_G4(r: Runner, megnet: str):
    cfg = write_config(r.tree, r.cfg, "all", MEASURES)
    ds = r.clone("ds_eeg_example_1", "G4")
    common = ["--inputdata", ds, "--analysis_mode", "non-profile"]
    r.call("G4_calc", "run_megqc", common + ["--config", cfg, "--n_jobs", "2", "--mem-reserve-gb", "0"])
    r.call("G4_gqi", "run_gqi", common)
    r.call("G4_plot", "get_plots", common + r.flags("--subject-report", "--dataset-report"))
    r.keep_derivatives(ds, "G4")


def variant_G5(r: Runner, megnet: str):
    cfg = write_config(r.tree, r.cfg, "all", MEASURES)
    for name in ("ds005356", "ds_mous"):
        ds = r.clone(name, "G5")
        common = ["--inputdata", ds, "--analysis_mode", "non-profile"]
        r.call(f"G5_{name}_calc", "run_megqc", common + ["--config", cfg, "--n_jobs", "2",
                                                        "--mem-reserve-gb", "0"])
        r.call(f"G5_{name}_gqi", "run_gqi", common)
        r.call(f"G5_{name}_plot", "get_plots", common + r.flags("--subject-report"))
        r.keep_derivatives(ds, "G5")


RUNS = {"G1": variant_G1, "G2": variant_G2, "G3": variant_G3, "G4": variant_G4, "G5": variant_G5}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--tree", type=Path, help="a source tree to run as it is")
    which.add_argument("--ref", help="a commit of this repository to export and run")
    ap.add_argument("--tag", required=True, help="names this run's folders (out_<tag>)")
    ap.add_argument("--work", type=Path, help="where everything goes (default /tmp/meegqc_golden_<tag>)")
    ap.add_argument("--data", type=Path, default=os.environ.get("MEEGQC_TEST_DATA"),
                    help="the fixture bundle (default: MEEGQC_TEST_DATA)")
    ap.add_argument("--only", default=",".join(VARIANTS))
    ap.add_argument("--hashseed", default=None,
                    help="PYTHONHASHSEED for every run (default: random, as a user's run)")
    ap.add_argument("--megnet", default="always", help="MEGnet mode of G2 (always; 1.2.0: independent)")
    args = ap.parse_args(argv)
    if not args.data or not Path(args.data).is_dir():
        raise SystemExit("no fixture bundle: set MEEGQC_TEST_DATA or give --data")
    variants = [v for v in args.only.split(",") if v]
    unknown = [v for v in variants if v not in RUNS]
    if unknown:
        raise SystemExit(f"no variant {unknown[0]}; the variants are {', '.join(VARIANTS)}")
    work = (args.work or default_work(args.tag)).absolute()
    taken = [v for v in variants if (work / f"out_{args.tag}" / v).exists()]
    if taken:
        raise SystemExit(f"{work}/out_{args.tag}/{taken[0]} exists; choose a new --tag")
    tree = export_ref(args.ref, work / f"tree_{args.tag}") if args.ref else args.tree.absolute()
    runner = Runner(tree, args.tag, work, Path(args.data).absolute(), args.hashseed)
    t0 = time.time()
    for variant in variants:
        RUNS[variant](runner, args.megnet)
    summary = {"tree": str(tree), "ref": args.ref, "version": tree_version(tree), "tag": args.tag,
               "only": args.only, "hashseed": args.hashseed, "total_seconds": round(time.time() - t0, 1),
               "steps": runner.times, "outputs": str(work / f"out_{args.tag}")}
    (runner.logs / f"summary_{'_'.join(variants)}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if all(step["rc"] == 0 for step in runner.times) else 1


if __name__ == "__main__":
    sys.exit(main())
