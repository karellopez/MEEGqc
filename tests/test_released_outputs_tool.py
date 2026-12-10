"""scripts/released_outputs.py, the tool that runs released versions of
MEEGqc for tests/realdata/test_released_outputs.py (roadmap 2.6b), without
running any: its table of releases, the commands it would run, its
environments kept in its work folder, and its refusals."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("released_outputs", REPO / "scripts" / "released_outputs.py")
tool = importlib.util.module_from_spec(spec)
sys.modules["released_outputs"] = tool
spec.loader.exec_module(tool)


def test_one_release_per_form_each_with_its_libraries_of_the_day_after():
    """0.6.4, 0.7.9, 1.0.7, 1.1.0, 1.1.2 from PyPI and 1.2.0 from its commit,
    each resolved as on the day after its release."""
    days = {version: release.exclude_newer for version, release in tool.RELEASES.items()}
    assert days == {"0.6.4": "2025-11-04", "0.7.9": "2026-03-26", "1.0.7": "2026-06-25", "1.1.0": "2026-07-10",
                    "1.1.2": "2026-07-17", "1.2.0": "2026-11-25"}
    assert [r.version for r in tool.RELEASES.values() if r.git_ref] == ["1.2.0"]
    assert {r.python for r in tool.RELEASES.values()} == {"3.10"}
    runs = {version: [spec.name for spec in release.runs] for version, release in tool.RELEASES.items()}
    assert runs["0.6.4"] == ["G1-non-profile"]
    assert runs["0.7.9"] == ["G1-non-profile", "G1-profile", "G1-external"]
    assert runs["1.2.0"] == ["G1-non-profile", "G4-non-profile", "G1-literal-profile"]
    assert all("G4-non-profile" in runs[v] for v in ("1.0.7", "1.1.0", "1.1.2", "1.2.0"))


def test_each_step_reads_the_folder_the_calculation_wrote(tmp_path):
    builder = tool.Builder(tmp_path / "work", tmp_path, "uv")
    old, new = tool.RELEASES["0.7.9"], tool.RELEASES["1.2.0"]
    profile = old.runs[1]
    assert builder.mode_flags(old, profile, "calculation", None) == ["--analysis_mode", "new", "--analysis_id", "p079"]
    assert builder.mode_flags(old, profile, "reports", None) == ["--analysis_mode", "reuse", "--analysis_id", "p079"]
    out = tmp_path / "out"
    assert builder.mode_flags(old, old.runs[2], "gqi", out) == ["--derivatives_output", str(out),
                                                                "--analysis_mode", "legacy"]
    assert builder.mode_flags(new, new.runs[2], "calculation", out) == [
        "--derivatives_output", str(out), "--output_layout", "literal", "--analysis_mode", "new-profile",
        "--analysis_id", "p120"]
    assert builder.mode_flags(tool.RELEASES["0.6.4"], tool.RELEASES["0.6.4"].runs[0], "calculation", None) == []


def test_uv_and_the_releases_keep_everything_in_the_work_folder(tmp_path, monkeypatch):
    builder = tool.Builder(tmp_path / "work", tmp_path, "uv")
    monkeypatch.setenv("UV_CACHE_DIR", "/elsewhere")
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    env = builder.uv_env()
    assert env["UV_PYTHON_INSTALL_DIR"] == str(tmp_path / "work" / "python")
    assert env["UV_CACHE_DIR"] == str(tmp_path / "work" / "uvcache") and env["UV_NO_CONFIG"] == "1"
    assert "PYTHONPATH" not in env
    run = builder.run_env(tool.RELEASES["1.1.2"])
    for key in ("HOME", "MEEGQC_SETTINGS_DIR", "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "XDG_CONFIG_HOME"):
        assert run[key].startswith(str(tmp_path / "work")), key
    assert run["PATH"].split(":")[0] == str(tmp_path / "work" / "envs" / "1.1.2" / "bin")


def test_0_6_4_runs_on_an_intel_python_on_apple_silicon(tmp_path, monkeypatch):
    """pyqt6-tools 6.4.2.3.3 (pinned by 0.6.4) has no macOS arm64 wheel."""
    builder = tool.Builder(tmp_path, tmp_path, "uv")
    monkeypatch.setattr(tool.sys, "platform", "darwin")
    monkeypatch.setattr(tool.platform, "machine", lambda: "arm64")
    assert builder.python_request(tool.RELEASES["0.6.4"])[0] == "cpython-3.10-macos-x86_64-none"
    # named too: uv would give the x86_64 Python installed for 0.6.4 to a plain "3.10"
    assert builder.python_request(tool.RELEASES["1.1.2"])[0] == "cpython-3.10-macos-aarch64-none"
    monkeypatch.setattr(tool.platform, "machine", lambda: "x86_64")
    assert builder.python_request(tool.RELEASES["0.6.4"])[0] == "3.10"
    assert builder.python_request(tool.RELEASES["1.1.2"])[0] == "3.10"


def test_the_command_refuses_an_unknown_release_and_a_missing_bundle(tmp_path):
    with pytest.raises(SystemExit, match="no release 0.8.0; the releases are 0.6.4, 0.7.9"):
        tool.main(["--work", str(tmp_path), "--data", str(tmp_path), "--uv", "uv", "--only", "0.8.0"])
    with pytest.raises(SystemExit, match="no fixture bundle"):
        tool.main(["--work", str(tmp_path), "--data", str(tmp_path / "missing"), "--uv", "uv"])


def test_a_run_is_never_overwritten_and_manifests_are_read_release_by_release(tmp_path):
    builder = tool.Builder(tmp_path / "work", tmp_path, "uv")
    folder = tmp_path / "work" / "released" / "1.1.2" / "G1-non-profile"
    folder.mkdir(parents=True)
    with pytest.raises(SystemExit, match="exists: remove it to run it again"):
        builder.run(tool.RELEASES["1.1.2"], tool.RELEASES["1.1.2"].runs[0])
    (folder / "manifest.json").write_text(json.dumps({"release": "1.1.2", "run": "G1-non-profile"}))
    assert tool.manifests(tmp_path / "work") == [{"release": "1.1.2", "run": "G1-non-profile"}]
