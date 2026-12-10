"""scripts/corpus_runs.py without running MEEGqc: the plan, the settings, the reference kept or
rebuilt, the comparison and its table (step T). The runs themselves are the light check's."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


cr = _script("corpus_runs")


def _write(base: Path, files: dict) -> Path:
    for rel, text in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return base


def _corpus(tmp_path: Path) -> Path:
    """A corpus of three datasets: a MEG one of three subjects, an EEG one, and a folder that is none."""
    root = tmp_path / "corpus"
    _write(root, {"ds_camcan/dataset_description.json": "{}", "ds_camcan/sub-CC320904/meg/x_meg.fif": "",
                  "ds_camcan/sub-CC321025/meg/x_meg.fif": "", "ds_camcan/sub-CC321053/meg/x_meg.fif": "",
                  "ds_new/dataset_description.json": "{}", "ds_new/sub-3/eeg/x_eeg.edf": "",
                  "ds_new/sub-1/eeg/x_eeg.edf": "", "ds_new/sub-2/eeg/x_eeg.edf": "", "notes/readme.txt": ""})
    return root


def test_the_corpus_is_every_dataset_of_its_folders(tmp_path):
    root = _corpus(tmp_path)
    assert sorted(cr.find_datasets([root, tmp_path / "absent"])) == ["ds_camcan", "ds_new"]


def test_a_light_set_runs_the_listed_subjects_and_a_new_dataset_its_first_two(tmp_path):
    datasets = cr.find_datasets([_corpus(tmp_path)])
    specs = cr.plan(datasets, full=False, megnet=True)
    assert [(s.key, s.subjects, s.config) for s in specs] == [
        ("ds_camcan", ("CC320904", "CC321025"), "light"), ("ds_new", ("1", "2"), "light"),
        ("megnet", ("CC320904",), "light_megnet")]
    assert all(len(subjects) <= 2 for subjects in cr.LIGHT_SUBJECTS.values())


def test_a_full_set_runs_every_subject_and_megnet_on_every_meg_dataset(tmp_path):
    specs = cr.plan(cr.find_datasets([_corpus(tmp_path)]), full=True, megnet=True)
    assert [(s.key, s.subjects, s.config) for s in specs] == [
        ("ds_camcan", None, "full"), ("ds_new", None, "full"), ("megnet_ds_camcan", None, "full_megnet")]
    assert [s.key for s in cr.plan(cr.find_datasets([_corpus(tmp_path)]), full=True, megnet=False)] == [
        "ds_camcan", "ds_new"]


def test_a_listed_subject_the_dataset_lacks_is_refused_with_its_name(tmp_path, monkeypatch):
    monkeypatch.setitem(cr.LIGHT_SUBJECTS, "ds_new", ("1", "9"))
    with pytest.raises(SystemExit, match="ds_new has no subject 9"):
        cr.plan(cr.find_datasets([_corpus(tmp_path)]), full=False, megnet=False)


def test_the_settings_are_the_trees_own_cropped_and_with_megnet_always(tmp_path):
    cr.write_configs(REPO, tmp_path)
    own = (REPO / "meg_qc" / "settings" / "settings.ini").read_text(encoding="utf-8")
    assert (tmp_path / "full.ini").read_text(encoding="utf-8") == own
    light = (tmp_path / "light.ini").read_text(encoding="utf-8")
    assert "\ndata_crop_tmax = 120\n" in light and light.count("data_crop_tmax") == own.count("data_crop_tmax")
    assert (tmp_path / "light_megnet.ini").read_text(encoding="utf-8") == light + \
        "\n[MEGNET]\necg = always\neog = always\n"


def test_a_file_a_run_leaves_in_a_dataset_is_found(tmp_path):
    root = _corpus(tmp_path)
    start = time.time()
    os.utime(root / "ds_new" / "dataset_description.json", (start - 100, start - 100))
    for path in (root / "ds_new").rglob("*"):
        os.utime(path, (start - 100, start - 100))
    assert cr.newer_files(root / "ds_new", start - 1) == []
    (root / "ds_new" / "derivatives").mkdir()
    (root / "ds_new" / "derivatives" / "x.tsv").write_text("x")
    assert cr.newer_files(root / "ds_new", start - 1) == [str(root / "ds_new" / "derivatives" / "x.tsv")]


def test_the_steps_are_the_calculation_then_the_subject_and_dataset_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(cr.golden, "plot_flags", lambda tree, env, flags: list(flags))
    work_set = cr.Set(tmp_path, "tree", REPO, "0", 2)
    spec = cr.RunSpec("ds", "ds", "/data/ds", ("01", "02"), "light")
    (calc_label, calc), (plot_label, plots) = work_set.steps(spec)
    assert (calc_label, plot_label) == ("calculation", "reports")
    assert "from meg_qc.test import run_megqc" in calc[2] and "from meg_qc.test import get_plots" in plots[2]
    calc_args = json.loads(calc[2].split("sys.argv = ")[1].split("; f()")[0])
    assert calc_args == ["run_megqc", "--inputdata", "/data/ds", "--derivatives_output", str(tmp_path / "out_tree" / "ds"),
                         "--config", str(tmp_path / "configs" / "tree" / "light.ini"), "--n_jobs", "2",
                         "--subs", "01", "02"]
    assert work_set.env["PYTHONHASHSEED"] == "0" and work_set.env["MEEGQC_SETTINGS_DIR"].endswith("settings/tree")
    plot_args = json.loads(plots[2].split("sys.argv = ")[1].split("; f()")[0])
    assert plot_args[-4:] == ["--subject-report", "--dataset-report", "--njobs", "2"]


def _record(tmp_path: Path, tag: str, runs: dict) -> dict:
    record = {"tag": tag, "tree": str(REPO), "wall_seconds": 1.0, "runs": runs}
    (tmp_path / f"out_{tag}").mkdir(parents=True, exist_ok=True)
    (tmp_path / f"out_{tag}" / "runs.json").write_text(json.dumps(record))
    return record


def _run_record(spec, ok=True, seconds=10.0):
    return {"spec": dataclasses.asdict(spec), "signature": spec.signature(), "seconds": seconds, "written_into_dataset": [],
            "ok": ok, "steps": [{"step": "calculation", "exit": 0 if ok else 1, "seconds": seconds, "log": "x"}]}


def test_a_reference_run_is_kept_only_when_complete_and_planned_the_same(tmp_path):
    a, b = cr.RunSpec("a", "a", "/a", ("1",), "light"), cr.RunSpec("b", "b", "/b", ("1",), "light")
    _record(tmp_path, "ref-1", {"a": _run_record(a), "b": _run_record(b, ok=False)})
    (tmp_path / "out_ref-1" / "a").mkdir()
    (tmp_path / "out_ref-1" / "b").mkdir()
    assert sorted(cr.reusable(tmp_path / "out_ref-1", [a, b])) == ["a"]          # b failed: built again
    changed = cr.RunSpec("a", "a", "/a", ("2",), "light")
    assert cr.reusable(tmp_path / "out_ref-1", [changed]) == {}                   # other subjects: built again
    assert cr.reusable(tmp_path / "nowhere", [a]) == {}


def test_the_commit_of_a_reference_is_resolved_or_refused_with_a_sentence(tmp_path):
    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), *args], capture_output=True, text=True, check=True,
                              env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                                   "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}).stdout.strip()
    git("init", "-q")
    (tmp_path / "a.txt").write_text("a")
    git("add", "a.txt")
    git("commit", "-q", "-m", "one")
    git("tag", "v1")
    assert cr.commit_of("HEAD", tmp_path) == cr.commit_of("v1", tmp_path) == git("rev-parse", "HEAD")
    with pytest.raises(SystemExit, match="'nothing' names no commit of"):
        cr.commit_of("nothing", tmp_path)


STDS = ("Name\tType\tSTD all\nMEG0111\tmag\t{a}\nMEG0112\tgrad\t{g}\n")
METRICS = json.dumps({"STD": {"STD_all_time_series": {
    "mag": {"number_of_noisy_ch": 1, "number_of_flat_ch": 0, "details": {"noisy_ch": {"MEG0111": 2.5}}},
    "grad": {"number_of_noisy_ch": 0, "number_of_flat_ch": 2, "details": {"flat_ch": {"MEG0112": 0.1}}}}}})


def _outputs(root: Path, mag: float) -> None:
    ds = "ds/ds/derivatives/MEEGqc"
    rec = f"{ds}/calculation/sub-01/meg/sub-01_task-rest"
    _write(root, {f"{rec}_desc-STDs_meg.tsv": STDS.format(a=mag, g=3.0),
                  f"{rec}_desc-PtPsManual_meg.tsv": "Name\tType\tPtP all\nMEG0111\tmag\t5\nMEG0112\tgrad\t6\n",
                  f"{rec}_desc-SimpleMetrics_meg.json": METRICS,
                  f"{ds}/calculation/desc-DatasetRecordings_meg.tsv": "channel_type\tmains_ratio\nmag\t0.25\n",
                  f"{ds}/summary_reports/group_metrics/meg/desc-GlobalQualityIndexAttempt1_meg.tsv": "GQI\n80\n",
                  f"{ds}/summary_reports/group_metrics/meg/desc-GlobalQualityIndexAttempt10_meg.tsv": f"GQI\n{mag}\n"})


def test_runs_are_compared_and_explained_with_both_times_and_the_medians(tmp_path):
    spec = cr.RunSpec("ds", "ds", "/ds", ("01",), "light")
    ref = _record(tmp_path, "ref-1", {"ds": _run_record(spec, seconds=20)})
    tree = _record(tmp_path, "tree", {"ds": _run_record(spec, seconds=12)})
    _outputs(tmp_path / "out_ref-1", 1.0)
    _outputs(tmp_path / "out_tree", 1.0)
    same = cr.compare_sets(tmp_path, ref, tree, [spec])
    assert same["verdict"] == "equal" and same["runs"][0]["seconds"] == [20, 12]
    _outputs(tmp_path / "out_tree", 1.5)
    moved = cr.compare_sets(tmp_path, ref, tree, [spec])
    assert moved["verdict"] == "differs"
    assert any("values moved: desc-STDs_meg.tsv STD all: 1 value(s) in 1 file" in line
               for line in moved["runs"][0]["lines"])
    mag = next(r for r in moved["before_after"] if r["type"] == "mag")
    assert (mag["std_before"], mag["std_after"], mag["ptp_after"], mag["noisy_after"]) == (1.0, 1.5, 5.0, 1)
    assert (mag["noisy_names_after"], mag["mains_after"], mag["gqi_before"], mag["gqi_after"]) == (
        "MEG0111", 0.25, 1.0, 1.5)                                    # the last GQI attempt
    text = cr.markdown(dict(moved, tree="tree"))
    assert "| ds | differs | 20 / 12 |" in text
    assert "| ds | mag | 1 / 1 | 1 / 1.5 | 5 / 5 | n/a / n/a | 1 (MEG0111) / 1 (MEG0111) | 0 (none) / 0 (none) | " \
           "0.25 / 0.25 | 1 / 1.5 |" in text
    assert "| ds | grad | 1 / 1 | 3 / 3 | 6 / 6 | n/a / n/a | 0 (none) / 0 (none) | 2 (MEG0112) / 2 (MEG0112) | " \
           "n/a / n/a | 1 / 1.5 |" in text


def test_a_failed_run_is_said_with_its_step_and_log(tmp_path):
    spec = cr.RunSpec("ds", "ds", "/ds", ("01",), "light")
    log = tmp_path / "calc.log"
    log.write_text("Traceback\nValueError: no such channel\n")
    failed = _run_record(spec, ok=False)
    failed["steps"][0]["log"] = str(log)
    ref = _record(tmp_path, "ref-1", {"ds": _run_record(spec)})
    tree = _record(tmp_path, "tree", {"ds": failed})
    result = cr.compare_sets(tmp_path, ref, tree, [spec])
    assert result["verdict"] == "failed"
    assert result["runs"][0]["detail"] == "calculation exit 1: Traceback | ValueError: no such channel"
    wrote = _run_record(spec, ok=False)
    wrote["written_into_dataset"] = ["/ds/derivatives/x.tsv"]
    tree = _record(tmp_path, "tree", {"ds": wrote})
    assert cr.compare_sets(tmp_path, ref, tree, [spec])["runs"][0]["detail"] == \
        "wrote into the dataset: /ds/derivatives/x.tsv"


def test_megnet_is_seen_by_its_files_and_its_reference_in_a_subject_report(tmp_path):
    assert cr.megnet_seen(tmp_path) == {"files": 0, "report_names_its_reference": False}
    _write(tmp_path, {"c/x_desc-ECGsmegnet_meg.tsv": "", "r/sub-1_desc-subjectReport_meg.html": "MEGnet_ECG"})
    assert cr.megnet_seen(tmp_path) == {"files": 1, "report_names_its_reference": True}


def test_without_a_corpus_the_command_says_where_to_give_it(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MEEGQC_CORPUS", raising=False)
    with pytest.raises(SystemExit):
        cr.main(["--work", str(tmp_path)])
    assert "give --corpus (or set MEEGQC_CORPUS)" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cr.main(["--work", str(tmp_path), "--corpus", str(_corpus(tmp_path)), "--datasets", "ds_x"])
    assert "no dataset ds_x" in capsys.readouterr().err


def test_a_comparison_runs_in_a_process_of_its_own_and_says_why_it_could_not(tmp_path, monkeypatch):
    a = _write(tmp_path / "a", {"t_desc-STDs_meg.tsv": "Name\tSTD all\nA\t1.0\n"})
    b = _write(tmp_path / "b", {"t_desc-STDs_meg.tsv": "Name\tSTD all\nA\t2.0\n"})
    code, explained = cr.explain_in_process(a, b, [], tmp_path / "logs" / "ds")
    assert code == 1 and explained["groups"][0]["kind"] == "values moved"
    assert (tmp_path / "logs" / "ds_compare.txt").is_file()
    assert cr.explain_in_process(a, a, [], tmp_path / "logs" / "same", strict=True)[0] == 0
    broken = _write(tmp_path / "broken", {"explain_outputs.py": "raise RuntimeError('cannot read the outputs')\n"})
    monkeypatch.setattr(cr, "HERE", broken)
    code, why = cr.explain_in_process(a, b, [], tmp_path / "logs" / "broken")
    assert code == 2 and why.endswith("RuntimeError: cannot read the outputs")


class _FakeSet:
    """A set whose runs write outputs at once (no MEEGqc): what run_and_compare drives."""

    def __init__(self, root: Path, mag: float):
        self.root, self.tag, self.tree, self.env, self.jobs = root, "tree", REPO, {}, 1
        self.out, self.mag, self.ended = root / "out_tree", mag, []

    def run(self, spec, limit):
        _outputs(self.out, self.mag) if spec.key == "ds" else None
        self.ended.append(spec.key)
        return _run_record(spec, seconds=1.0)


def test_each_run_is_compared_as_soon_as_it_ends(tmp_path):
    specs = [cr.RunSpec("ds", "ds", "/ds", ("01",), "light"), cr.RunSpec("other", "other", "/o", ("1",), "light")]
    ref = _record(tmp_path, "ref-1", {s.key: _run_record(s, seconds=20) for s in specs})
    _outputs(tmp_path / "out_ref-1", 1.0)
    (tmp_path / "out_ref-1" / "other").mkdir()
    (tmp_path / "out_tree" / "other").mkdir(parents=True)
    args = type("Args", (), {"parallel": 2, "mode": "light"})()
    work_set = _FakeSet(tmp_path, 2.0)
    record, compared = cr.run_and_compare(tmp_path, ref, work_set, specs, args)
    assert sorted(work_set.ended) == ["ds", "other"] and sorted(record["runs"]) == ["ds", "other"]
    assert compared["ds"]["verdict"] == "differs" and compared["other"]["verdict"] == "equal"
    whole = cr.compare_sets(tmp_path, ref, record, specs, 2, compared)
    assert [r["run"] for r in whole["runs"]] == ["ds", "other"] and whole["verdict"] == "differs"
