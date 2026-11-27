"""Every fixture dataset lists the same subjects and recordings whether its
``derivatives`` folder is indexed or left out (the raw load of
meg_qc.raw_dataset, decision D13), as it is and with MEEGqc's outputs (and
another pipeline's) inside ``derivatives``; and the recordings listed once for
all subjects (roadmap 2.2 step 5) are those each subject listed before
(tests/fixtures/files_list_before_step5.py). The fixture bundle is only read:
the second case works on a copy (an APFS clone on macOS)."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.realdata

ancpbids = pytest.importorskip("ancpbids")

from meg_qc.calculation.meg_qc_pipeline import check_sub_list, get_files_list, list_raw_recordings  # noqa: E402
from meg_qc.outputs import recording_from_raw  # noqa: E402
from meg_qc.raw_dataset import load_raw_dataset  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CHOICES = (None, ["mag", "grad"], ["eeg"], ["mag", "grad", "eeg"])
DESCS = (("RawInfo", ".fif"), ("STDs", ".tsv"), ("SimpleMetrics", ".json"), ("Sensors", ".tsv"))


def _before():
    """The listing before 2.2 step 5 (the oracle)."""
    path = REPO / "tests" / "fixtures" / "files_list_before_step5.py"
    spec = importlib.util.spec_from_file_location("files_list_before_step5", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _listing(dataset, path: Path, before=None):
    """Every subject's files (relative to the dataset) for each channel
    choice, or the error's text: today's listing, or the one before."""
    with contextlib.redirect_stdout(io.StringIO()):
        subjects = check_sub_list("all", dataset) or []
        recordings = list_raw_recordings(str(path), dataset)
    out = {"subjects": subjects}
    for sub in subjects:
        for choice in CHOICES:
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    if before is None:
                        files = get_files_list(sub, recordings, m_or_g_chosen=choice)
                    else:
                        files = before.get_files_list(sub, str(path), dataset, m_or_g_chosen=choice)[0]
                except ValueError as exc:  # no recording of that kind
                    out[(sub, None if choice is None else tuple(choice))] = str(exc)
                    continue
            out[(sub, None if choice is None else tuple(choice))] = [
                Path(f).relative_to(path).as_posix() for f in files]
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
        for rel in value:
            rec = recording_from_raw(rel)
            folder = out / "calculation" / f"sub-{rec.subject}"
            if rec.session:
                folder = folder / f"ses-{rec.session}"
            folder = folder / rec.modality
            folder.mkdir(parents=True, exist_ok=True)
            for desc, ext in DESCS:
                (folder / f"{rec.stem}_desc-{desc}_{rec.modality}{ext}").write_text("{}" if ext == ".json" else "")
                written += 1
    extra = out / "calculation" / "sub-zz99" / "meg"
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
    assert raw == _listing(load_raw_dataset(path), path, before=_before()), \
        f"{name}: listed once for all subjects, the recordings differ from each subject's own listing"

    copy = _copy(path, tmp_path / name)
    assert _with_outputs(copy, raw) > 0
    raw_after, full_after = _both(copy)
    assert raw_after == full_after == raw, f"{name}: MEEGqc's outputs changed the raw lists"
