"""The raw dataset is loaded once, through meg_qc.raw_dataset, without its
``derivatives`` folder (decision D13), and lists the same subjects and
recordings as a load with it: MEEGqc's outputs are never read through
ancpbids by the calculation any more. Real fixture datasets:
tests/realdata/test_raw_dataset_lists.py."""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ancpbids = pytest.importorskip("ancpbids")

from meg_qc.calculation.meg_qc_pipeline import check_sub_list, get_files_list  # noqa: E402
from meg_qc.raw_dataset import load_raw_dataset  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CHOICES = (["mag", "grad"], ["eeg"], ["mag", "grad", "eeg"])


def _touch(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _dataset(root: Path) -> Path:
    """MEG with sessions, a split recording, EEG, and MEEGqc's outputs (plus
    a subject that exists only in derivatives)."""
    _touch(root / "dataset_description.json", '{"Name": "ds", "BIDSVersion": "1.8.0"}')
    meg = root / "sub-01" / "ses-1" / "meg"
    for name in ("sub-01_ses-1_task-rest_run-01_split-01_meg.fif", "sub-01_ses-1_task-rest_run-01_split-02_meg.fif",
                 "sub-01_ses-1_task-rest_run-02_meg.fif", "sub-01_ses-1_task-rest_run-02_meg.json"):
        _touch(meg / name, "{}" if name.endswith(".json") else "")
    _touch(root / "sub-02" / "meg" / "sub-02_task-rest_meg.fif")
    _touch(root / "sub-03" / "eeg" / "sub-03_task-oddball_eeg.vhdr")
    _touch(root / "sub-03" / "eeg" / "sub-03_task-oddball_eeg.json", "{}")
    out = root / "derivatives" / "MEEGqc"
    for sub, stem, mod in (("01", "sub-01_ses-1_task-rest_run-02", "meg"),
                           ("03", "sub-03_task-oddball", "eeg"), ("99", "sub-99_task-rest", "meg")):
        folder = out / "calculation" / mod / f"sub-{sub}"
        for desc, ext in (("RawInfo", ".fif"), ("STDs", ".tsv"), ("SimpleMetrics", ".json")):
            _touch(folder / f"{stem}_desc-{desc}_{mod}{ext}", "{}" if ext == ".json" else "")
    _touch(out / "dataset_description.json", '{"Name": "MEEGqc", "BIDSVersion": "1.10.0", "DatasetType": "derivative"}')
    _touch(out / "config" / "desc-UsedSettingsDate20261125Time193347_settings.ini", "[DEFAULT]\n")
    return root


def _listing(dataset, path: Path):
    subjects = check_sub_list("all", dataset)
    out = {"subjects": subjects}
    for sub in subjects:
        for choice in CHOICES:
            files, entities = get_files_list(sub, str(path), dataset, m_or_g_chosen=choice)
            out[(sub, tuple(choice))] = (
                files,
                [(e["name"], sorted((x["key"], str(x["value"])) for x in e.get("entities", [])))
                 for e in entities])
    return out


def test_the_raw_lists_are_the_same_without_derivatives(tmp_path):
    path = _dataset(tmp_path / "ds")
    full = ancpbids.load_dataset(str(path), ancpbids.DatasetOptions(lazy_loading=True))
    raw = load_raw_dataset(path)
    listed = _listing(raw, path)
    assert listed["subjects"] == ["01", "02", "03"], "a subject of derivatives/ only is not one"
    assert listed == _listing(full, path)
    assert [Path(f).name for f in listed[("01", ("mag", "grad"))][0]] == [
        "sub-01_ses-1_task-rest_run-01_split-01_meg.fif", "sub-01_ses-1_task-rest_run-02_meg.fif"]
    assert [Path(f).name for f in listed[("03", ("eeg",))][0]] == ["sub-03_task-oddball_eeg.vhdr"]


def test_the_raw_load_does_not_index_the_outputs(tmp_path):
    path = _dataset(tmp_path / "ds")
    full = ancpbids.load_dataset(str(path), ancpbids.DatasetOptions(lazy_loading=True))
    raw = load_raw_dataset(path)
    assert any(".tsv" in f for f in full.query(return_type="filename"))
    assert not [f for f in raw.query(return_type="filename") if "derivatives" in Path(f).parts]


def test_an_empty_json_file_does_not_stop_the_load(tmp_path):
    """A dataset can ship an empty (0-byte) or ``null`` JSON file; ancpbids
    fails on it unless MEEGqc's fix is in place, which the raw load applies.
    In a fresh interpreter, so that the fix is not already applied."""
    path = _dataset(tmp_path / "ds")
    (path / "dataset_description.json").write_text("")
    (path / "sub-02" / "meg" / "sub-02_task-rest_meg.json").write_text("null")
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(REPO)!r})
        import ancpbids
        try:
            ancpbids.load_dataset({str(path)!r}, ancpbids.DatasetOptions(lazy_loading=True, ignore=["derivatives"]))
            print("ancpbids alone: loaded")
        except AttributeError:
            print("ancpbids alone: failed")
        from meg_qc.raw_dataset import load_raw_dataset
        print("raw load:", sorted(load_raw_dataset({str(path)!r}).query_entities(scope="raw")["subject"]))
        """)
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "ancpbids alone: failed" in out.stdout, "the case the fix is for no longer fails without it"
    assert "raw load: ['01', '02', '03']" in out.stdout
