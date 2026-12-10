"""``existing_config_policy``: which settings a calculation runs with when
the analysis already holds settings snapshots (decision D9).

Up to 1.2.0 ``latest_saved`` and ``stop`` never found a snapshot: they
looked for ``*_desc-UsedSettings*_meg.ini`` while the snapshot is written as
``desc-UsedSettings<stamp>_settings.ini`` (finding F4). They find it now
through meg_qc.outputs, and the newest is chosen by the stamp in its name,
not by modification time, which a copy of the folder changes (D10).
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from meg_qc.calculation import meg_qc_pipeline as pipe
from meg_qc.calculation import settings_reading
from meg_qc.outputs import Analysis

OLDER, NEWER = "Date20261101Time090000", "Date20261124Time180000"


def _analysis(root: Path) -> Analysis:
    return Analysis(root=root, source=root, dataset=root.parent)


@pytest.fixture
def given(tmp_path):
    path = tmp_path / "my_settings.ini"
    path.write_text("[DEFAULT]\n")
    return str(path)


@pytest.fixture
def with_snapshots(tmp_path):
    """An analysis holding two snapshots, the older one modified last."""
    root = tmp_path / "derivatives" / "MEEGqc"
    config = root / "config"
    config.mkdir(parents=True)
    for stamp in (OLDER, NEWER):
        (config / f"desc-UsedSettings{stamp}_settings.ini").write_text(f"[DEFAULT]\n# {stamp}\n")
        (config / f"desc-UsedSettings{stamp}_settings.json").write_text("{}")
    os.utime(config / f"desc-UsedSettings{NEWER}_settings.ini", (1, 1))
    return _analysis(root)


def test_provided_runs_with_the_file_given(given, with_snapshots):
    assert pipe._resolve_config_by_policy(given, with_snapshots, "provided") == given


def test_latest_saved_runs_with_the_newest_snapshot_by_its_stamp(given, with_snapshots):
    chosen = pipe._resolve_config_by_policy(given, with_snapshots, "latest_saved")
    assert Path(chosen) == with_snapshots.root / "config" / f"desc-UsedSettings{NEWER}_settings.ini"


def test_latest_saved_without_a_snapshot_runs_with_the_file_given(given, tmp_path):
    assert pipe._resolve_config_by_policy(given, _analysis(tmp_path / "MEEGqc"), "latest_saved") == given


def test_stop_stops_when_the_analysis_holds_a_snapshot(given, with_snapshots):
    with pytest.raises(RuntimeError, match="Existing config snapshots were found"):
        pipe._resolve_config_by_policy(given, with_snapshots, "stop")


def test_stop_without_a_snapshot_runs_with_the_file_given(given, tmp_path):
    assert pipe._resolve_config_by_policy(given, _analysis(tmp_path / "MEEGqc"), "stop") == given


def test_an_unknown_policy_is_refused(given, tmp_path):
    with pytest.raises(ValueError, match="Invalid existing_config_policy"):
        pipe._resolve_config_by_policy(given, _analysis(tmp_path), "newest")


def test_snapshots_of_released_versions_are_found_too(given, tmp_path):
    """0.7.x wrote the snapshot with the suffix ``meg``."""
    root = tmp_path / "MEEGqc"
    (root / "config").mkdir(parents=True)
    (root / "config" / f"desc-UsedSettings{OLDER}_meg.ini").write_text("[DEFAULT]\n")
    chosen = pipe._resolve_config_by_policy(given, _analysis(root), "latest_saved")
    assert Path(chosen).name == f"desc-UsedSettings{OLDER}_meg.ini"


def _dataset(tmp_path: Path) -> Path:
    ds = tmp_path / "ds"
    (ds / "sub-01" / "meg").mkdir(parents=True)
    (ds / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    (ds / "sub-01" / "meg" / "sub-01_task-rest_meg.fif").touch()
    return ds


def _snapshot_in(ds: Path, stamp: str) -> Path:
    path = ds / "derivatives" / "MEEGqc" / "config" / f"desc-UsedSettings{stamp}_settings.ini"
    path.parent.mkdir(parents=True)
    path.write_text("[DEFAULT]\n")
    return path


class _Snapshot(ValueError):
    """What reading settings raises for a file it cannot use (a ValueError, as
    ``settings_reading.SettingError``)."""


def test_a_calculation_with_latest_saved_reads_the_snapshot(tmp_path, monkeypatch, given):
    """Through the calculation itself: the file given is read before any
    dataset starts, then the dataset's snapshot (the run stops right there:
    its settings cannot be read)."""
    ds = _dataset(tmp_path)
    snapshot = _snapshot_in(ds, NEWER)
    read = []

    def settings(path):
        read.append(Path(path))
        if Path(path) == snapshot:
            raise _Snapshot("stopped at the snapshot")
        return {"default": {}}

    monkeypatch.setattr(settings_reading, "get_all_config_params", settings)
    monkeypatch.setattr(pipe, "get_internal_config_params", lambda path: {})
    with pytest.raises(ValueError, match="stopped at the snapshot"):
        pipe.make_derivative_meg_qc(given, "internal.ini", str(ds), existing_config_policy="latest_saved")
    assert read == [Path(given), snapshot]


def test_a_calculation_with_stop_stops(tmp_path, monkeypatch, given):
    ds = _dataset(tmp_path)
    _snapshot_in(ds, NEWER)
    monkeypatch.setattr(pipe, "get_internal_config_params", lambda path: {})
    monkeypatch.setattr(settings_reading, "get_all_config_params",
                        lambda path: {"default": {}} if Path(path) == Path(given)
                        else pytest.fail("the run went on to read its settings"))
    with pytest.raises(RuntimeError, match="Existing config snapshots were found"):
        pipe.make_derivative_meg_qc(given, "internal.ini", str(ds), existing_config_policy="stop")
