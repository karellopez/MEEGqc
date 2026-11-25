"""Every fixture dataset lists the same subjects and recordings (names and
entities) whether its ``derivatives`` folder is indexed or left out (the raw
load of meg_qc.raw_dataset, decision D13), as it is and with MEEGqc's outputs
(and another pipeline's) inside ``derivatives``. The fixture bundle is only
read: the second case works on a copy (an APFS clone on macOS)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.realdata

ancpbids = pytest.importorskip("ancpbids")

from meg_qc.calculation.meg_qc_pipeline import check_sub_list, get_files_list  # noqa: E402
from meg_qc.outputs import recording_from_raw  # noqa: E402
from meg_qc.raw_dataset import load_raw_dataset  # noqa: E402

CHOICES = (["mag", "grad"], ["eeg"], ["mag", "grad", "eeg"])
DESCS = (("RawInfo", ".fif"), ("STDs", ".tsv"), ("SimpleMetrics", ".json"), ("Sensors", ".tsv"))


def _listing(dataset, path: Path):
    subjects = check_sub_list("all", dataset) or []
    out = {"subjects": subjects}
    for sub in subjects:
        for choice in CHOICES:
            try:
                files, entities = get_files_list(sub, str(path), dataset, m_or_g_chosen=choice)
            except ValueError as exc:  # no recording of that kind: the same either way
                out[(sub, tuple(choice))] = str(exc)
                continue
            out[(sub, tuple(choice))] = (
                [Path(f).relative_to(path).as_posix() for f in files],
                [(e["name"], sorted((x["key"], str(x["value"])) for x in e.get("entities", [])))
                 for e in entities])
    return out


def _both(path: Path):
    full = ancpbids.load_dataset(str(path), ancpbids.DatasetOptions(lazy_loading=True))
    return _listing(load_raw_dataset(path), path), _listing(full, path)


def _copy(source: Path, dest: Path) -> Path:
    if sys.platform == "darwin":
        done = subprocess.run(["cp", "-cR", str(source), str(dest)], capture_output=True)
        if done.returncode == 0:
            return dest
    shutil.copytree(source, dest, symlinks=True)
    return dest


def _with_outputs(path: Path, listing) -> int:
    """MEEGqc's outputs for every recording listed, a subject that exists
    only in derivatives, and a raw-like FIF of another pipeline."""
    written = 0
    out = path / "derivatives" / "MEEGqc"
    for key, value in listing.items():
        if key == "subjects" or isinstance(value, str):
            continue
        for rel in value[0]:
            rec = recording_from_raw(rel)
            folder = out / "calculation" / rec.modality / f"sub-{rec.subject}"
            if rec.session:
                folder = folder / f"ses-{rec.session}"
            folder.mkdir(parents=True, exist_ok=True)
            for desc, ext in DESCS:
                (folder / f"{rec.stem}_desc-{desc}_{rec.modality}{ext}").write_text("{}" if ext == ".json" else "")
                written += 1
    extra = out / "calculation" / "meg" / "sub-zz99"
    extra.mkdir(parents=True)
    (extra / "sub-zz99_task-rest_desc-STDs_meg.tsv").write_text("")
    other = path / "derivatives" / "otherpipeline" / "sub-zz98" / "meg"
    other.mkdir(parents=True)
    (other / "sub-zz98_task-rest_meg.fif").write_text("")
    (out / "dataset_description.json").write_text('{"Name": "MEEGqc", "BIDSVersion": "1.10.0", '
                                                  '"DatasetType": "derivative"}')
    return written


def test_the_raw_lists_do_not_depend_on_the_derivatives(any_dataset, tmp_path):
    name, path = any_dataset
    raw, full = _both(path)
    assert raw == full, f"{name}: the raw lists differ when derivatives/ is left out"
    assert raw["subjects"], f"{name}: no subject listed"

    copy = _copy(path, tmp_path / name)
    assert _with_outputs(copy, raw) > 0
    raw_after, full_after = _both(copy)
    assert raw_after == full_after == raw, f"{name}: MEEGqc's outputs changed the raw lists"
