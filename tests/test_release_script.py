"""release.py bumps every place that names the release, and nothing else.

The script runs on copies of the files it edits (no build, no upload)."""
from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(tmp_path: Path):
    for rel in ("pyproject.toml", "packaging/meeg-qc/pyproject.toml", "CITATION.cff", "README.md"):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, dst)
    spec = importlib.util.spec_from_file_location("release_under_test", REPO / "release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REPO_ROOT = tmp_path
    mod.MAIN_PYPROJECT = tmp_path / "pyproject.toml"
    mod.WRAPPER_DIR = tmp_path / "packaging" / "meeg-qc"
    mod.WRAPPER_PYPROJECT = mod.WRAPPER_DIR / "pyproject.toml"
    mod.CITATION = tmp_path / "CITATION.cff"
    mod.README = tmp_path / "README.md"
    return mod


def test_bump_reaches_every_version_and_pin(tmp_path, monkeypatch):
    mod = _load(tmp_path)
    monkeypatch.setattr(sys, "argv", ["release.py", "9.8.7", "--no-build"])
    assert mod.main() == 0
    main = (tmp_path / "pyproject.toml").read_text()
    wrapper = (tmp_path / "packaging/meeg-qc/pyproject.toml").read_text()
    assert re.search(r'^version = "9\.8\.7"$', main, re.M)
    assert re.search(r'^version = "9\.8\.7"$', wrapper, re.M)
    assert '"meg_qc==9.8.7"' in wrapper
    assert '"meg_qc[megnet]==9.8.7"' in wrapper
    cff = (tmp_path / "CITATION.cff").read_text()
    assert 'version: "9.8.7"' in cff
    assert re.search(r'^date-released: "\d{4}-\d{2}-\d{2}"$', cff, re.M)
    assert "cff-version: 1.2.0" in cff  # the schema version is not the release
    assert re.search(r"version\s*=\s*\{9\.8\.7\}", (tmp_path / "README.md").read_text())
    # dependency pins of other packages are untouched
    assert main.count("9.8.7") == 1


def test_dry_run_changes_nothing(tmp_path, monkeypatch):
    mod = _load(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", ["release.py", "9.8.7", "--dry-run"])
    assert mod.main() == 0
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_repository_is_consistent():
    """The checked-in files agree with each other (what release.py writes)."""
    version = re.search(r'^version = "([^"]+)"', (REPO / "pyproject.toml").read_text(), re.M).group(1)
    wrapper = (REPO / "packaging/meeg-qc/pyproject.toml").read_text()
    assert re.search(rf'^version = "{re.escape(version)}"$', wrapper, re.M)
    assert f'"meg_qc=={version}"' in wrapper
    assert f'"meg_qc[megnet]=={version}"' in wrapper
    assert f'version: "{version}"' in (REPO / "CITATION.cff").read_text()
    assert re.search(rf"version\s*=\s*\{{{re.escape(version)}\}}", (REPO / "README.md").read_text())
    for f in ("pyproject.toml", "packaging/meeg-qc/pyproject.toml"):
        # license = "MIT" (SPDX) needs setuptools 77
        assert 'requires = ["setuptools>=77"' in (REPO / f).read_text()


@pytest.mark.parametrize("bad", ["1.2", "v", "one.two.three"])
def test_rejects_malformed_versions(tmp_path, monkeypatch, bad):
    mod = _load(tmp_path)
    monkeypatch.setattr(sys, "argv", ["release.py", bad, "--dry-run"])
    with pytest.raises(SystemExit):
        mod.main()
