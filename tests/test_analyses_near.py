"""meg_qc.outputs.analyses_near: the one search for MEEGqc's results of a raw
recording (the QC Viewer's), on synthetic trees of every placement and on
the golden outputs' names (MEEGQC_NEXT_ROUND_PLAN M2.2 step 8)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from meg_qc.outputs import analyses_near, recording_from_raw, scan, select
from meg_qc.outputs import kinds as K
from meg_qc.outputs.location import DERIVATIVES_FOLDER, MEEGQC_FOLDER, OLD_MEEGQC_FOLDER, PROFILES_FOLDER

FIXTURE = Path(__file__).parent / "fixtures" / "golden_output_names.tsv"
STEM = "sub-01_ses-1_task-rest_run-1"


def dataset(base: Path, name: str = "ds", raw_stem: str = STEM, description: bool = True) -> Path:
    """A raw dataset holding one recording; returns the raw file."""
    root = base / name
    rec = recording_from_raw(f"{raw_stem}_meg.fif")
    folder = root / f"sub-{rec.subject}"
    if rec.session:
        folder = folder / f"ses-{rec.session}"
    folder = folder / "meg"
    folder.mkdir(parents=True)
    raw = folder / f"{raw_stem}_meg.fif"
    raw.touch()
    if description:
        (root / K.DESCRIPTION_FILE).write_text(json.dumps({"Name": name, "BIDSVersion": "1.8.0"}))
    return raw


def results(analysis_folder: Path, stem: str = STEM, session: str | None = "1", modality: str = "meg") -> Path:
    """An analysis folder holding one recording's STD table in today's form."""
    folder = analysis_folder / K.CALCULATION / modality / f"sub-{stem.split('_')[0][4:]}"
    if session:
        folder = folder / f"ses-{session}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}_desc-STDs_{modality}.tsv").write_text("Name\tSTD\n")
    return analysis_folder


def roots(analyses):
    return [a.root for a in analyses]


# --------------------------------------------------------------------------- #
# In the dataset
# --------------------------------------------------------------------------- #
def test_the_datasets_own_meegqc_folder(tmp_path):
    raw = dataset(tmp_path)
    meegqc = results(tmp_path / "ds" / DERIVATIVES_FOLDER / MEEGQC_FOLDER)
    [analysis] = analyses_near(raw)
    assert analysis.root == meegqc and analysis.source == meegqc
    assert analysis.dataset == tmp_path / "ds"
    assert analysis.profile is None and analysis.holder is None and analysis.external_root is None


def test_profiles_come_after_the_folder_itself_newest_first_and_need_a_calculation(tmp_path):
    raw = dataset(tmp_path)
    meegqc = results(tmp_path / "ds" / DERIVATIVES_FOLDER / MEEGQC_FOLDER)
    profiles = meegqc / PROFILES_FOLDER
    # Named so that their names sort the other way round from their times.
    old, new = results(profiles / "a_older"), results(profiles / "b_newer")
    (profiles / "reports_only" / K.REPORTS).mkdir(parents=True)
    os.utime(old, (1_000_000, 1_000_000))
    os.utime(new, (2_000_000, 2_000_000))
    found = analyses_near(raw)
    assert roots(found) == [meegqc, new, old]
    assert [a.profile for a in found] == [None, "b_newer", "a_older"]
    assert found[1].holder == meegqc


def test_a_hidden_folder_in_profiles_is_no_profile(tmp_path):
    """M3.0b item 8: every folder in profiles/ was a profile, a hidden one too
    (a conversion's staging folder, a tool's cache), the newest one even
    when it was hidden: the GUI's profile list, latest-profile, the QC
    Viewer and the layout check all read it as one."""
    from meg_qc.outputs import analysis_for, detect
    from meg_qc.outputs.location import list_analysis_profiles, resolve_analysis_root
    raw = dataset(tmp_path)
    ds = tmp_path / "ds"
    profiles = ds / DERIVATIVES_FOLDER / MEEGQC_FOLDER / PROFILES_FOLDER
    p1 = results(profiles / "p1")
    hidden = results(profiles / ".p2.123.converting")
    # A file only the BIDS layout writes: detect would report that layout.
    (hidden / K.CALCULATION / K.DESCRIPTION_FILE).write_text("{}")
    os.utime(p1, (1_000_000, 1_000_000))
    os.utime(hidden, (2_000_000, 2_000_000))
    assert list_analysis_profiles(str(ds)) == ["p1"]
    assert resolve_analysis_root(str(ds), analysis_mode="latest-profile")[3] == "p1"
    assert analysis_for(ds, analysis_mode="latest-profile").profile == "p1"
    assert roots(analyses_near(raw)) == [p1]
    assert detect(ds) == detect(p1) and not {layout for layout, _ in detect(ds)} - {"meegqc"}


def test_a_dataset_with_only_profiles(tmp_path):
    raw = dataset(tmp_path)
    p1 = results(tmp_path / "ds" / DERIVATIVES_FOLDER / MEEGQC_FOLDER / PROFILES_FOLDER / "p1")
    assert roots(analyses_near(raw)) == [p1]


def test_an_old_meg_qc_folder_is_searched_too(tmp_path):
    raw = dataset(tmp_path)
    old = results(tmp_path / "ds" / DERIVATIVES_FOLDER / OLD_MEEGQC_FOLDER, session=None)
    [analysis] = analyses_near(raw)
    assert analysis.root == old
    # Its files are read in the form that version wrote (scan caps the variant).
    assert {f.variant for f in scan(analysis).found} == {"0.9.0"}


def test_nothing_when_the_dataset_has_no_results(tmp_path):
    raw = dataset(tmp_path)
    (tmp_path / "ds" / DERIVATIVES_FOLDER / MEEGQC_FOLDER / K.REPORTS).mkdir(parents=True)
    assert analyses_near(raw) == []


def test_a_dataset_without_a_description_is_the_folder_above_the_subject(tmp_path):
    raw = dataset(tmp_path, description=False)
    meegqc = results(tmp_path / "ds" / DERIVATIVES_FOLDER / MEEGQC_FOLDER)
    assert roots(analyses_near(raw)) == [meegqc]


def test_a_ctf_folder_and_a_name_without_session(tmp_path):
    folder = tmp_path / "ds" / "sub-A2002" / "meg" / "sub-A2002_task-rest_meg.ds"
    folder.mkdir(parents=True)
    (tmp_path / "ds" / K.DESCRIPTION_FILE).write_text("{}")
    meegqc = results(tmp_path / "ds" / DERIVATIVES_FOLDER / MEEGQC_FOLDER, "sub-A2002_task-rest", session=None)
    assert roots(analyses_near(folder)) == [meegqc]


# --------------------------------------------------------------------------- #
# Folders given by the user
# --------------------------------------------------------------------------- #
def test_an_external_bids_style_output_folder(tmp_path):
    raw = dataset(tmp_path)
    out = tmp_path / "out"
    own = results(out / "ds" / DERIVATIVES_FOLDER / MEEGQC_FOLDER)
    p1 = results(own / PROFILES_FOLDER / "p1")
    found = analyses_near(raw, [out])
    assert roots(found) == [own, p1]
    assert all(a.external_root == out / "ds" and a.dataset == tmp_path / "ds" for a in found)


def test_a_literal_output_folder_of_one_dataset_and_of_several(tmp_path):
    raw = dataset(tmp_path)
    single = results(tmp_path / "lit1" / MEEGQC_FOLDER / PROFILES_FOLDER / "lit")
    several = results(tmp_path / "lit2" / "ds" / MEEGQC_FOLDER)
    other = results(tmp_path / "lit2" / "another_dataset" / MEEGQC_FOLDER)
    found = analyses_near(raw, [tmp_path / "lit1", tmp_path / "lit2"])
    assert roots(found) == [single, several]
    assert other not in roots(found)
    assert all(a.external_root is None for a in found)


@pytest.mark.parametrize("below", ["", K.CALCULATION, f"{K.CALCULATION}/meg", f"{K.CALCULATION}/meg/sub-01",
                                   f"{K.CALCULATION}/meg/sub-01/ses-1"])
def test_a_folder_in_an_analysis_gives_that_analysis(tmp_path, below):
    meegqc = results(tmp_path / "somewhere" / MEEGQC_FOLDER / PROFILES_FOLDER / "p1")
    given = meegqc.joinpath(*below.split("/")) if below else meegqc
    [analysis] = analyses_near(None, [given])
    assert analysis.root == meegqc and analysis.profile == "p1"


def test_a_profiles_folder_gives_its_profiles(tmp_path):
    meegqc = results(tmp_path / MEEGQC_FOLDER)
    p1 = results(meegqc / PROFILES_FOLDER / "p1")
    assert roots(analyses_near(None, [meegqc / PROFILES_FOLDER])) == [p1]
    assert roots(analyses_near(None, [meegqc])) == [meegqc, p1]


def test_a_folder_named_calculation_far_above_is_not_an_analysis(tmp_path):
    raw = dataset(tmp_path / K.CALCULATION / "a" / "b" / "c")
    meegqc = results(raw.parents[3] / DERIVATIVES_FOLDER / MEEGQC_FOLDER)
    assert roots(analyses_near(raw)) == [meegqc]
    assert roots(analyses_near(None, [raw.parents[3]])) == [meegqc]


@pytest.mark.skipif(sys.platform == "win32", reason="a symbolic link needs a privilege on Windows "
                    "(CROSS_PLATFORM_RULES 2.2)")
def test_each_analysis_once_spelled_from_the_folders_given(tmp_path):
    raw = dataset(tmp_path)
    meegqc = results(tmp_path / "ds" / DERIVATIVES_FOLDER / MEEGQC_FOLDER)
    link = tmp_path / "through-a-link"
    link.symlink_to(tmp_path / "ds", target_is_directory=True)
    linked_raw = link / raw.relative_to(tmp_path / "ds")
    found = analyses_near(linked_raw, [meegqc, link / DERIVATIVES_FOLDER / MEEGQC_FOLDER])
    assert roots(found) == [link / DERIVATIVES_FOLDER / MEEGQC_FOLDER]
    # And a scan spells the files from there (CROSS_PLATFORM_RULES 1.5).
    assert all(str(f.path).startswith(str(link)) for f in scan(found[0]).found)


def test_raw_file_none_searches_the_given_folders_only(tmp_path):
    dataset(tmp_path)
    results(tmp_path / "ds" / DERIVATIVES_FOLDER / MEEGQC_FOLDER)
    elsewhere = results(tmp_path / "elsewhere" / MEEGQC_FOLDER)
    assert roots(analyses_near(None, [tmp_path / "elsewhere"])) == [elsewhere]
    assert analyses_near(None) == []


# --------------------------------------------------------------------------- #
# The golden outputs, by name
# --------------------------------------------------------------------------- #
def golden_rows():
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#") and not line.startswith("golden\t"):
            yield tuple(line.split("\t"))


def test_every_golden_recording_is_found_in_its_analysis_and_nowhere_else(tmp_path):
    """The five golden runs' trees as empty files (in the dataset, an
    external BIDS-style folder with a profile, two literal profiles of
    several datasets), each recording given a raw file in its dataset: the
    search finds its one analysis, and the scan finds exactly the
    recording's files of its calculation folder."""
    trees = tmp_path / "out"
    expected = {}   # (golden, raw file) -> (analysis folder, set of relpaths)
    extra = {}
    for golden, placement, profile, folder, rel in golden_rows():
        root = trees / golden / folder
        path = Path(os.path.normpath(root / rel))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        if not rel.startswith(K.CALCULATION + "/") or rel.count("/") == 1:
            continue  # not a recording's (the dataset's summaries are at the top of calculation/)
        name = rel.rsplit("/", 1)[1]
        stem, modality = name.split("_desc-")[0], name.rsplit("_", 1)[1].split(".")[0]
        if placement == "in-dataset":
            ds = trees / golden / folder.split("/")[0]
        else:   # ext/<dataset>/derivatives/MEEGqc/..., lit/<dataset>/MEEGqc/...
            ds = tmp_path / "raw" / golden / folder.split("/")[1]
            extra[golden] = trees / golden / folder.split("/")[0]
        rec = recording_from_raw(f"{stem}_{modality}.fif")
        sub = ds / f"sub-{rec.subject}" / (f"ses-{rec.session}" if rec.session else "") / modality
        raw = sub / f"{stem}_{modality}.fif"
        expected.setdefault((golden, raw), (root, set()))[1].add(rel)
    for golden, raw in expected:
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.touch()
        (raw.parents[3 if "ses-" in str(raw) else 2] / K.DESCRIPTION_FILE).touch()

    # G1 2, G2 1, G3 2 + 2 (two datasets), G4 2, G5 2 + 2 (ds005356 with its split, ds_mous)
    assert len(expected) == 13
    for (golden, raw), (root, rels) in expected.items():
        found = analyses_near(raw, [extra[golden]] if golden in extra else [])
        assert roots(found) == [root], (golden, raw.name)
        rec = recording_from_raw(raw)
        files = [f for f in select(scan(found[0]), recording=rec) if f.kind in K.IN_RECORDING_FOLDER]
        assert {f.relpath for f in files} == rels, (golden, raw.name)
