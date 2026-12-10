"""The raw dataset is loaded once, through meg_qc.raw_dataset, without its
``derivatives`` folder (decision D13), and lists the same subjects and
recordings as a load with it: MEEGqc's outputs are never read through
ancpbids by the calculation any more. Its recordings are listed ONCE for all
subjects (roadmap 2.2 step 5: each subject took four queries and a walk of
the whole dataset), and the lists are those of the listing before
(tests/fixtures/files_list_before_step5.py). Real fixture datasets:
tests/realdata/test_raw_dataset_lists.py."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from meg_qc.calculation import raw_recordings as calc_raw_recordings

ancpbids = pytest.importorskip("ancpbids")

from meg_qc.calculation import meg_qc_pipeline as pipe
from meg_qc.calculation import settings_reading
from meg_qc.calculation.raw_recordings import check_sub_list, get_files_list, list_raw_recordings
from meg_qc.raw_dataset import load_raw_dataset

REPO = Path(__file__).resolve().parents[1]
CHOICES = (["mag", "grad"], ["eeg"], ["mag", "grad", "eeg"])


def _before():
    """The listing before 2.2 step 5 (the oracle)."""
    path = REPO / "tests" / "fixtures" / "files_list_before_step5.py"
    spec = importlib.util.spec_from_file_location("files_list_before_step5", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def _listing(dataset, path: Path, choices=CHOICES, before=None):
    """Every subject's files for each channel choice (the error's text when
    there are none): today's listing, or the one before 2.2 step 5."""
    with contextlib.redirect_stdout(io.StringIO()):
        subjects = check_sub_list("all", dataset) or []
        recordings = list_raw_recordings(str(path), dataset)
    out = {"subjects": subjects}
    for sub in subjects:
        for choice in choices:
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    if before is None:
                        files = get_files_list(sub, recordings, m_or_g_chosen=choice)
                    else:
                        files = before.get_files_list(sub, str(path), dataset, m_or_g_chosen=choice)[0]
                except ValueError as exc:
                    files = str(exc)
            out[(sub, None if choice is None else tuple(choice))] = files
    return out


def test_the_raw_lists_are_the_same_without_derivatives(tmp_path):
    path = _dataset(tmp_path / "ds")
    full = ancpbids.load_dataset(str(path), ancpbids.DatasetOptions(lazy_loading=True))
    raw = load_raw_dataset(path)
    listed = _listing(raw, path)
    assert listed["subjects"] == ["01", "02", "03"], "a subject of derivatives/ only is not one"
    assert listed == _listing(full, path)
    assert [Path(f).name for f in listed[("01", ("mag", "grad"))]] == [
        "sub-01_ses-1_task-rest_run-01_split-01_meg.fif", "sub-01_ses-1_task-rest_run-02_meg.fif"]
    assert [Path(f).name for f in listed[("03", ("eeg",))]] == ["sub-03_task-oddball_eeg.vhdr"]


def test_the_raw_load_does_not_index_the_outputs(tmp_path):
    path = _dataset(tmp_path / "ds")
    full = ancpbids.load_dataset(str(path), ancpbids.DatasetOptions(lazy_loading=True))
    raw = load_raw_dataset(path)
    assert any(".tsv" in f for f in full.query(return_type="filename"))
    assert not [f for f in raw.query(return_type="filename") if "derivatives" in Path(f).parts]


def test_a_recordings_subject_is_read_from_either_form_of_ancpbids():
    """ancpbids 0.4 holds an artifact's entities as a dict, 0.3 as a list of
    entity objects, and MEEGqc's range admits both."""
    from types import SimpleNamespace as Obj
    assert calc_raw_recordings._subject_of(Obj(entities={"sub": "01", "task": "rest"})) == "01"
    assert calc_raw_recordings._subject_of(Obj(entities=[Obj(key="task", value="rest"), Obj(key="sub", value="01")])) == "01"
    assert calc_raw_recordings._subject_of(Obj(entities={"task": "rest"})) is None
    assert calc_raw_recordings._subject_of(Obj(entities=[])) is None


def test_a_pickle_in_the_dataset_folder_is_never_read(tmp_path):
    """ancpbids 0.4 loads a ``.ancpbids-dataset.pickle`` found in a dataset's
    folder in place of the folder: a stale one lists the files of when it was
    made, and unpickling runs whatever code it holds. The raw load reads the
    folder itself (ancpbids 0.3 never reads such a file)."""
    path = _dataset(tmp_path / "ds")
    (path / ".ancpbids-dataset.pickle").write_bytes(b"not a pickle")
    assert _listing(load_raw_dataset(path), path)["subjects"] == ["01", "02", "03"]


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


# --------------------------------------------------------------------------- #
# One listing for every subject, the same lists as before
# --------------------------------------------------------------------------- #
def _description(root: Path) -> None:
    _touch(root / "dataset_description.json", '{"Name": "ds", "BIDSVersion": "1.8.0"}')


def _fif(root: Path) -> None:
    """FIF with sessions, split parts, sidecars, a crosstalk file, and a
    subject with no recording of its own (only a scans table)."""
    _description(root)
    meg = root / "sub-01" / "ses-1" / "meg"
    for name in ("sub-01_ses-1_task-rest_run-01_split-01_meg.fif", "sub-01_ses-1_task-rest_run-01_split-02_meg.fif",
                 "sub-01_ses-1_task-rest_run-02_meg.fif", "sub-01_ses-1_task-rest_run-02_meg.json",
                 "sub-01_ses-1_task-rest_run-02_channels.tsv"):
        _touch(meg / name, "{}" if name.endswith(".json") else "")
    _touch(root / "sub-01" / "ses-2" / "meg" / "sub-01_ses-2_task-rest_meg.fif")
    _touch(root / "sub-02" / "meg" / "sub-02_task-rest_meg.fif")
    _touch(root / "sub-02" / "meg" / "sub-02_acq-crosstalk_meg.fif")
    _touch(root / "sub-03" / "sub-03_scans.tsv", "filename\n")


def _ctf(root: Path, *, with_fif: bool = False) -> None:
    """CTF ``.ds`` folders (one subject with two), optionally beside a FIF
    subject (a dataset recorded on two systems)."""
    _description(root)
    for sub, tasks in (("01", ("rest",)), ("02", ("rest", "noise"))):
        for task in tasks:
            stem = f"sub-{sub}_task-{task}_meg"
            ds = root / f"sub-{sub}" / "meg" / f"{stem}.ds"
            for ext in (".res4", ".meg4", ".infods", ".hc"):
                _touch(ds / f"{stem}{ext}")
            _touch(ds / "BadChannels")
            _touch(root / f"sub-{sub}" / "meg" / f"{stem}.json", "{}")
    if with_fif:
        _touch(root / "sub-03" / "meg" / "sub-03_task-rest_meg.fif")


def _eeg(root: Path) -> None:
    """Every EEG format, with their companion files, and one subject whose
    data file is not indexed (the glob fallback)."""
    _description(root)
    eeg = root / "sub-01" / "eeg"
    for ext in (".vhdr", ".eeg", ".vmrk"):
        _touch(eeg / f"sub-01_task-a_eeg{ext}")
    _touch(eeg / "sub-01_task-a_eeg.json", "{}")
    _touch(root / "sub-02" / "eeg" / "sub-02_task-a_eeg.edf")
    for ext in (".set", ".fdt"):
        _touch(root / "sub-03" / "ses-1" / "eeg" / f"sub-03_ses-1_task-a_eeg{ext}")
    _touch(root / "sub-04" / "eeg" / "sub-04_task-a_eeg.bdf")
    _touch(root / "sub-05" / "eeg" / "sub-05_task-a_eeg.cnt")
    _touch(root / "sub-06" / "eeg" / "sub-06_task-a_eeg.EDF")
    _touch(root / "sub-08" / "eeg" / "sub-08_task-a_eeg.fif")   # EEG in FIF: no glob fallback for it
    fallback = root / "sub-07" / "eeg"
    _touch(fallback / "sub-07_task-a_eeg.json", "{}")
    _touch(fallback / "sub-07_task-a_eeg.edf.gz")
    _touch(fallback / "sub-07_task-a_x_eeg.edf")   # not a BIDS name: ancpbids skips it


def _multimodal(root: Path) -> None:
    """MEG and EEG of one subject, and of one subject each."""
    _description(root)
    _touch(root / "sub-01" / "meg" / "sub-01_task-rest_meg.fif")
    _touch(root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.vhdr")
    _touch(root / "sub-02" / "ses-meg" / "meg" / "sub-02_ses-meg_task-rest_meg.fif")
    _touch(root / "sub-03" / "ses-eeg" / "eeg" / "sub-03_ses-eeg_task-rest_eeg.edf")


@pytest.mark.parametrize("build", [_fif, _ctf, lambda root: _ctf(root, with_fif=True), _eeg, _multimodal],
                         ids=["fif", "ctf", "fif-and-ctf", "eeg", "multimodal"])
def test_one_listing_gives_every_subject_the_files_it_had_before(tmp_path, build):
    path = tmp_path / "ds"
    build(path)
    dataset = load_raw_dataset(path)
    choices = (None,) + CHOICES
    now = _listing(dataset, path, choices)
    assert len(now["subjects"]) >= 2
    assert now == _listing(dataset, path, choices, before=_before())
    assert any(isinstance(v, list) and v for k, v in now.items() if k != "subjects")


def test_the_fallback_and_the_formats_are_listed(tmp_path):
    """What the comparison above covers, spelled out."""
    path = tmp_path / "ds"
    _eeg(path)
    listed = _listing(load_raw_dataset(path), path, (["eeg"],))
    names = {k[0]: [Path(f).name for f in v] for k, v in listed.items() if k != "subjects"}
    assert names == {"01": ["sub-01_task-a_eeg.vhdr"], "02": ["sub-02_task-a_eeg.edf"],
                     "03": ["sub-03_ses-1_task-a_eeg.set"], "04": ["sub-04_task-a_eeg.bdf"],
                     "05": ["sub-05_task-a_eeg.cnt"], "06": ["sub-06_task-a_eeg.EDF"],
                     "07": ["sub-07_task-a_x_eeg.edf"], "08": ["sub-08_task-a_eeg.fif"]}
    _ctf(tmp_path / "ctf")
    ctf = _listing(load_raw_dataset(tmp_path / "ctf"), tmp_path / "ctf", (["mag", "grad"],))
    assert [Path(f).name for f in ctf[("02", ("mag", "grad"))]] == [
        "sub-02_task-noise_meg.ds", "sub-02_task-rest_meg.ds"]
    fif = _listing(load_raw_dataset(tmp_path / "ds"), tmp_path / "ds", ())
    assert fif["subjects"] == ["01", "02", "03", "04", "05", "06", "07", "08"]


def test_the_calculation_lists_the_dataset_once(tmp_path, monkeypatch):
    """One query of the raw dataset and one walk of its folders for every
    subject; the recordings queued are those each subject listed before."""
    path = tmp_path / "ds"
    _description(path)
    subjects = [f"{i:02d}" for i in range(1, 7)]
    for sub in subjects:
        _touch(path / f"sub-{sub}" / "ses-1" / "meg" / f"sub-{sub}_ses-1_task-rest_meg.fif")
    settings = tmp_path / "settings.ini"
    settings.write_text("[DEFAULT]\n")

    counts = {"query": 0, "walk": 0}
    loaded = []
    load = pipe.load_raw_dataset

    def counting_load(where):
        dataset = load(where)
        query = dataset.query

        def counted(*args, **kwargs):
            counts["query"] += 1
            return query(*args, **kwargs)

        dataset.query = counted
        loaded.append(dataset)
        return dataset

    walk = os.walk

    def counted_walk(top, *args, **kwargs):
        # The calculation's own walks of the dataset (ancpbids walks it to load it).
        if Path(top) == path and sys._getframe(1).f_globals.get("__name__") in (pipe.__name__, calc_raw_recordings.__name__):
            counts["walk"] += 1
        return walk(top, *args, **kwargs)

    queued = []

    class Queue:
        def __init__(self, n_jobs=None, **kwargs):
            pass

        def __call__(self, tasks):
            out = []
            for _func, _args, kwargs in tasks:
                queued.append(kwargs["data_file"])
                out.append({"sub": kwargs["sub"], "status": "skipped", "errors": []})
            return out

    monkeypatch.setattr(pipe, "load_raw_dataset", counting_load)
    monkeypatch.setattr(pipe.os, "walk", counted_walk)
    monkeypatch.setattr(pipe, "Parallel", Queue)
    monkeypatch.setattr(pipe, "get_internal_config_params", lambda where: {})
    monkeypatch.setattr(settings_reading, "get_all_config_params",
                        lambda where: {"default": {"m_or_g_chosen": ["mag", "grad"]}})
    monkeypatch.setattr(pipe, "generate_gqi_summary", lambda *a, **k: None)
    pipe.make_derivative_meg_qc(str(settings), "internal.ini", str(path), n_jobs=1, memory_guard=False)

    assert counts == {"query": 1, "walk": 1}
    before = _before()
    with contextlib.redirect_stdout(io.StringIO()):
        expected = [f for sub in subjects
                    for f in before.get_files_list(sub, str(path), loaded[0], m_or_g_chosen=["mag", "grad"])[0]]
    assert queued == expected and len(queued) == len(subjects)
