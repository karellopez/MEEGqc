"""scripts/compare_outputs.py and scripts/golden_runs.py, on synthetic trees
(the golden runs themselves are tests/realdata/test_golden_outputs.py)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _script("compare_outputs")
golden = _script("golden_runs")


def _tree(base: Path, files: dict) -> Path:
    for rel, text in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return base


STDS = "Name\tType\tSTD all\nMEG0111\tmag\t1.0\nMEG0121\tmag\t2.0\n"
STDS_REORDERED = "Name\tType\tSTD all\nMEG0121\tmag\t2.0\nMEG0111\tmag\t1.0\n"


def _run(a, b, *flags):
    return compare.main([str(a), str(b), *flags])


def test_equal_trees_compare_equal_in_both_modes(tmp_path):
    files = {"calculation/x_desc-STDs_meg.tsv": STDS, "profile_manifest.json": '{"a": 1}'}
    a, b = _tree(tmp_path / "a", files), _tree(tmp_path / "b", files)
    assert _run(a, b) == 0
    assert _run(a, b, "--strict-order") == 0


def test_rows_in_another_order_pass_only_without_strict_order(tmp_path):
    a = _tree(tmp_path / "a", {"t_desc-STDs_meg.tsv": STDS})
    b = _tree(tmp_path / "b", {"t_desc-STDs_meg.tsv": STDS_REORDERED})
    assert _run(a, b) == 0                       # aligned on Name: equal-aligned
    assert _run(a, b, "--strict-order") == 1     # order is content


_LEVELS = ("level\tname\tparts\tstarted\tended\telapsed_seconds\telapsed\tsummed_seconds\tsummed\n"
           "dataset\tds\t2 recordings\t{t}\t{t}\t{s}\t{s} s\t{s}\t{s} s\n"
           "subject\tsub-01\t1 recording\t{t}\t{t}\t{s}\t{s} s\t{s}\t{s} s\n")
_STAGES = ("level\tname\tstage\tstage_id\tstarted\tended\telapsed_seconds\telapsed\tprocess\n"
           "dataset\tds\tSettings and the list of recordings\tsetup\t{t}\t{t}\t{s}\t{s} s\t{p}\n"
           "recording\tsub-01_task-x_meg\tSTD\tSTD\t{t}\t{t}\t{s}\t{s} s\t{p}\n")
_OLD_TIMINGS = ("subject\trecording\tstage\tstarted\tseconds\tprocess\tlevel\tended\tsummed_seconds\tparts\n"
                "sub-01\tsub-01_task-x_meg\tSTD\t{t}\t{s}\t{p}\tstage\t{t}\tn/a\tn/a\n")


@pytest.mark.parametrize("name, text", [("_timings.tsv", _LEVELS), ("_stages.tsv", _STAGES),
                                        ("_timings.tsv", _OLD_TIMINGS)], ids=["levels", "stages", "until step A"])
def test_timings_files_are_compared_by_the_rows_they_name(tmp_path, name, text):
    rel = f"logs/2026-11-29_101010_calculation{name}"
    a = _tree(tmp_path / "a", {rel: text.format(t="2026-11-29T10:10:10.000", s="1.5", p="7")})
    b = _tree(tmp_path / "b", {rel: text.format(t="2026-11-29T11:11:11.111", s="2.6", p="8")})
    # Clocks, durations and process ids differ from run to run.
    assert _run(a, b) == 0 and _run(a, b, "--strict-order") == 0
    c = _tree(tmp_path / "c", {rel: text.format(t="2026-11-29T10:10:10.000", s="1.5", p="7")
                               .replace("sub-01", "sub-02")})
    assert _run(a, c) == 1 and _run(a, c, "--strict-order") == 1


def test_timings_files_of_another_shape_differ_and_say_so(tmp_path):
    rel = "logs/2026-11-29_101010_calculation_timings.tsv"
    a = _tree(tmp_path / "a", {rel: _OLD_TIMINGS.format(t="x", s="1", p="1")})
    b = _tree(tmp_path / "b", {rel: _LEVELS.format(t="x", s="1", p="1")})
    report = tmp_path / "report.json"
    assert _run(a, b, "--json-out", str(report)) == 1
    (entry,) = json.loads(report.read_text())["files"]
    assert entry["status"] == "diff"
    assert entry["note"] == "timings named by ['subject', 'recording', 'stage'] vs ['level', 'name']"


def test_numbers_within_the_tolerance_are_equal_and_counted(tmp_path, capsys):
    a = _tree(tmp_path / "a", {"t.tsv": "Name\tv\nA\t1.0\n"})
    b = _tree(tmp_path / "b", {"t.tsv": "Name\tv\nA\t1.0000000000001\n"})
    c = _tree(tmp_path / "c", {"t.tsv": "Name\tv\nA\t1.001\n"})
    assert _run(a, b, "--strict-order") == 0
    assert "within RTOL=1e-09 1 " in capsys.readouterr().out
    assert _run(a, c, "--strict-order") == 1


def test_a_file_on_one_side_only_is_a_difference(tmp_path):
    a = _tree(tmp_path / "a", {"x.json": "{}", "y.json": "{}"})
    b = _tree(tmp_path / "b", {"x.json": "{}"})
    assert _run(a, b) == 1


def test_run_stamps_and_times_are_masked(tmp_path):
    a = _tree(tmp_path / "a", {"logs/2026-11-25_193347_calculation.log": "anything",
                               "config/desc-UsedSettingsDate20261125Time193347_settings.ini": "[x]\n",
                               "profile_manifest.json": json.dumps({"timestamp": "2026-11-25T19:33:47",
                                                                    "meg_qc_version": "1.2.0", "mode": "x"})})
    b = _tree(tmp_path / "b", {"logs/2026-11-26_080000_calculation.log": "other text",
                               "config/desc-UsedSettingsDate20261126Time080000_settings.ini": "[x]\n",
                               "profile_manifest.json": json.dumps({"timestamp": "2026-11-26T08:00:00",
                                                                    "meg_qc_version": "1.3.0", "mode": "x"})})
    assert _run(a, b, "--strict-order") == 0
    (b / "profile_manifest.json").write_text(json.dumps({"timestamp": "t", "mode": "y"}), encoding="utf-8")
    assert _run(a, b, "--strict-order") == 1


def test_lists_in_another_order_pass_only_without_strict_order(tmp_path):
    a = _tree(tmp_path / "a", {"m.json": json.dumps({"metrics": [{"m": "STD"}, {"m": "PSD"}]})})
    b = _tree(tmp_path / "b", {"m.json": json.dumps({"metrics": [{"m": "PSD"}, {"m": "STD"}]})})
    assert _run(a, b) == 0
    assert _run(a, b, "--strict-order") == 1


def test_the_paths_of_two_runs_copies_of_the_data_are_masked(tmp_path):
    """Each tree's work folder is found above its out_<tag> folder: a path into
    a run's copy of the data, wherever the run was made, compares equal."""
    one = tmp_path / "work1" / "out_a" / "G1"
    two = tmp_path / "elsewhere" / "work2" / "out_b" / "G1"
    _tree(one, {"r.json": json.dumps({"source": str(tmp_path / "work1" / "data" / "a" / "G1" / "ds" / "x.fif")})})
    _tree(two, {"r.json": json.dumps({"source": str(tmp_path / "elsewhere" / "work2" / "data" / "b" / "G1"
                                                    / "ds" / "x.fif")})})
    assert _run(one, two, "--strict-order") == 0
    three = tmp_path / "work3" / "out_c" / "G1"
    _tree(three, {"r.json": json.dumps({"source": str(tmp_path / "work3" / "data" / "c" / "G1" / "other.fif")})})
    assert _run(one, three, "--strict-order") == 1


def test_a_headerless_one_byte_table_is_compared_as_bytes(tmp_path):
    a = _tree(tmp_path / "a", {"x_desc-stimulus_eeg.tsv": "\n"})
    b = _tree(tmp_path / "b", {"x_desc-stimulus_eeg.tsv": "\n"})
    c = _tree(tmp_path / "c", {"x_desc-stimulus_eeg.tsv": "x"})
    assert _run(a, b, "--strict-order") == 0
    assert _run(a, c, "--strict-order") == 1


# --------------------------------------------------------------------------- #
# The runner records the tree's version
# --------------------------------------------------------------------------- #
def test_a_run_records_the_version_of_the_tree_it_runs(tmp_path):
    """Not the version installed in this Python (PROGRESS 1.14, observation f)."""
    tree = tmp_path / "tree"
    (tree / "meg_qc").mkdir(parents=True)
    shutil.copy(REPO / "meg_qc" / "__init__.py", tree / "meg_qc" / "__init__.py")
    (tree / "pyproject.toml").write_text('[project]\nname = "meg_qc"\nversion = "9.8.7"\n', encoding="utf-8")
    stale = tree / "meg_qc.egg-info"  # left in a checkout by an old build
    stale.mkdir()
    (stale / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: meg_qc\nVersion: 0.0.1\n", encoding="utf-8")
    env = golden.child_environment(tree, tmp_path / "work", "t")
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    done = subprocess.run([sys.executable, "-c", "import meg_qc, sys; print(meg_qc.__version__, meg_qc.__file__)"],
                          cwd=elsewhere, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    version, where = done.stdout.split()
    assert version == "9.8.7"
    assert Path(where).parent == tree / "meg_qc"


def test_the_runner_refuses_a_run_without_the_bundle(tmp_path, monkeypatch):
    monkeypatch.delenv("MEEGQC_TEST_DATA", raising=False)
    with pytest.raises(SystemExit, match="no fixture bundle"):
        golden.main(["--tree", str(REPO), "--tag", "x", "--work", str(tmp_path)])
    with pytest.raises(SystemExit, match="no variant G9"):
        golden.main(["--tree", str(REPO), "--tag", "x", "--work", str(tmp_path), "--data", str(tmp_path),
                     "--only", "G9"])
