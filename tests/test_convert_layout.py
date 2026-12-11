"""Converting MEEGqc's outputs from one file layout to the other (roadmap
2.6a): ``meegqc-convert-layout`` and meg_qc.outputs.convert.

No test data: analysis folders written by today's writers in either layout,
and the forms released versions wrote (tests/fixtures/convert_trees.py). A
conversion to the BIDS layout gives what a calculation in the BIDS layout
writes, byte for byte but the descriptions' conversion entry and the
conversion's log, and the other way round; the round trip gives the source
back; the copy, ``--output``, ``--in-place`` and ``--dry-run``; the refusals;
a failure before and during the swap; files no kind matches; a folder of
both layouts; a folder in the target layout already; profiles; the summaries'
hashes; a ``latest_saved`` rerun, the GQI and the reports' description on a
converted folder; released forms; the check finding every kind of
difference; and the command's exit codes and sentences.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from meg_qc.outputs import Analysis, analysis_for, detect, find, held, read, scan, select, write
from meg_qc.outputs import convert
from meg_qc.outputs import convert_changes as C
from meg_qc.outputs import report_row as R
from meg_qc.outputs.released import EMPTY_WHY
from meg_qc.outputs import kinds as K
from meg_qc.outputs.folders import MEEGQC_FOLDER, PROFILES_FOLDER

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


trees = _load("convert_trees", REPO / "tests" / "fixtures" / "convert_trees.py")
#: Who says what: the lines are not needed here.
QUIET = dict(say=lambda _line: None)


def _hashes(folder: Path) -> dict:
    """Every file below ``folder`` (hidden ones too) with its SHA-256."""
    out = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file():
            out[path.relative_to(folder).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _entries(folder: Path) -> list:
    return sorted(p.name for p in Path(folder).iterdir())


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """An analysis in each layout, written once for the module."""
    root = tmp_path_factory.mktemp("built")
    return {layout: trees.analysis(trees.dataset(root / layout), layout).root for layout in ("meegqc", "bids")}


def _copy_of(built, layout: str, tmp_path: Path) -> Path:
    """A copy of the module's ``layout`` analysis, in its dataset, in ``tmp_path``."""
    source = built[layout]
    ds = tmp_path / layout / "ds"
    shutil.copytree(source.parent.parent, ds)
    return ds / "derivatives" / MEEGQC_FOLDER


def _analysis(root: Path, layout: str) -> Analysis:
    return Analysis(root=root, source=root, dataset=root.parent.parent, layout=layout)


def _conversion_files(folder: Path) -> set:
    return {rel for rel in _hashes(folder) if "convert-layout" in rel}


def _descriptions(folder: Path) -> set:
    return {rel for rel in _hashes(folder) if rel.endswith("dataset_description.json")}


def _only_the_entry(source: dict, converted: dict, sources=("meegqc",), target="bids") -> None:
    """``converted`` is ``source`` with one GeneratedBy entry more, the
    conversion's: MEEGqc, this version, the layouts and the date."""
    import datetime as dt
    import meg_qc
    from meg_qc.outputs.formats import layout_name
    *kept, entry = converted["GeneratedBy"]
    assert {**converted, "GeneratedBy": kept} == source
    names = " and ".join(layout_name(s) for s in sources)
    assert entry == {"Name": "MEEGqc", "Version": meg_qc.__version__,
                     "CodeURL": "https://github.com/ANCPLabOldenburg/MEEGqc",
                     "Description": f"Converted from {names} to {layout_name(target)} on "
                                    f"{dt.date.today().isoformat()} (meegqc-convert-layout)."}


# --------------------------------------------------------------------------- #
# The two directions: what a calculation in the target layout writes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("source, target", [("meegqc", "bids"), ("bids", "meegqc")])
def test_a_conversion_gives_what_a_calculation_in_the_target_layout_writes(built, tmp_path, source, target):
    """Byte for byte the analysis today's writers write in the target layout,
    but each description (the source's with the conversion's GeneratedBy
    entry after its own) and the conversion's log and timings; the
    original is not touched."""
    root = _copy_of(built, source, tmp_path)
    before = _hashes(root.parent)
    done = convert.convert(root, target, **QUIET)
    assert done.status == 0 and done.problems == []
    assert _hashes(root.parent) == {**before, **{f"MEEGqc-{target}/{rel}": h
                                                for rel, h in _hashes(root.parent / f"MEEGqc-{target}").items()}}
    copy, fresh = root.parent / f"MEEGqc-{target}", built[target]
    assert detect(copy) == {(target, convert.LAYOUTS[target].VARIANT)}
    a, b = _hashes(fresh), _hashes(copy)
    assert set(b) - set(a) == _conversion_files(copy) and len(_conversion_files(copy)) == 3
    assert set(a) == set(b) - _conversion_files(copy)
    differ = {rel for rel in a if a[rel] != b[rel]}
    assert differ == _descriptions(fresh), differ
    for rel in differ:
        _only_the_entry(json.loads((fresh / rel).read_text()), json.loads((copy / rel).read_text()), (source,), target)


@pytest.mark.parametrize("source, target", [("meegqc", "bids"), ("bids", "meegqc")])
def test_the_round_trip_gives_the_source_back(built, tmp_path, source, target):
    """Converted and converted back: every file of the source byte for byte,
    but the descriptions, which keep both conversions' entries; besides them
    only the two conversions' logs."""
    root = _copy_of(built, source, tmp_path)
    assert convert.convert(root, target, **QUIET).status == 0
    back = tmp_path / "back"
    assert convert.convert(root.parent / f"MEEGqc-{target}", source, output=back, **QUIET).status == 0
    a, b = _hashes(root), _hashes(back / MEEGQC_FOLDER)
    assert set(b) - set(a) == _conversion_files(back / MEEGQC_FOLDER) and len(_conversion_files(back / MEEGQC_FOLDER)) == 6
    assert {rel for rel in a if a[rel] != b[rel]} == _descriptions(root)
    for rel in _descriptions(root):
        converted = json.loads((back / MEEGQC_FOLDER / rel).read_text())
        assert len(converted["GeneratedBy"]) == len(json.loads((root / rel).read_text())["GeneratedBy"]) + 2


def test_the_converted_summaries_are_up_to_date_and_name_the_converted_snapshot(built, tmp_path):
    """Every hash that names the settings snapshot names the converted one,
    and the summary index each Summary's as it is now: the summaries are
    up to date (nothing to rebuild), and MEEGqc says what computed them."""
    from meg_qc import summaries
    from meg_qc import summary_freshness
    root = _copy_of(built, "meegqc", tmp_path)
    convert.convert(root, "bids", **QUIET)
    copy = _analysis(root.parent / "MEEGqc-bids", "bids")
    inventory = scan(copy)
    (snapshot,) = select(inventory, "used_settings")
    digest = C.file_sha256(snapshot.path)
    assert digest != C.file_sha256(select(scan(_analysis(root, "meegqc")), "used_settings")[0].path)
    assert {read_json(f)["settings_sha256"] for f in select(inventory, "recording_summary")} == {digest}
    for modality in ("meg", "eeg"):
        assert summary_freshness.dataset_stale(inventory, modality) is None
        (index,) = select(inventory, "dataset_summary_index", modality=modality)
        assert read_json(index)["settings_sha256"] == [digest]
        (table,) = select(inventory, "dataset_recordings", modality=modality)
        assert set(read(table)["settings_sha256"]) == {digest}
    done = summaries.summarize(copy, log=lambda _line: None)
    assert done.recordings == () and done.datasets == () and done.files == ()
    assert summaries.provenance_of(inventory, trees.recordings()[0]).settings_sha256 == digest


def read_json(found):
    return json.loads(Path(found.path).read_text())


# --------------------------------------------------------------------------- #
# A converted folder works as one written in its layout
# --------------------------------------------------------------------------- #
def test_a_latest_saved_rerun_and_the_gqi_run_on_a_converted_folder(tmp_path):
    """A real calculation in the MEEGqc layout, converted in place: a rerun
    with ``existing_config_policy = latest_saved`` (the newest snapshot's
    settings, which now say bids) adds to it without a refusal, in the BIDS
    layout, and so does the GQI; the next description keeps the
    conversion's entry and adds its own after it."""
    from meg_qc.calculation.metrics.summary_report_GQI import generate_gqi_summary
    from meg_qc.test import run_calculation_dispatch
    settings = REPO / "meg_qc" / "settings"
    ds = trees.dataset(tmp_path)
    (ds / "sub-01" / "meg").mkdir(parents=True)
    (ds / "sub-01" / "meg" / "sub-01_task-rest_meg.fif").write_bytes(b"not a FIF file" * 100)
    args = ([str(ds)], str(settings / "settings.ini"), str(settings / "settings_internal.ini"))
    (first,) = run_calculation_dispatch(*args, logger=lambda _: None)
    assert first.layout == "meegqc"
    assert convert.convert(first.root, "bids", in_place=True, **QUIET).status == 0
    assert detect(first.root) == {("bids", "unreleased")}
    (again,) = run_calculation_dispatch(*args, logger=lambda _: None, existing_config_policy="latest_saved",
                                        processed_subjects_policy="rerun")
    assert again.layout == "bids" and detect(first.root) == {("bids", "unreleased")}
    generate_gqi_summary(analysis_for(ds, create=True), str(settings / "settings.ini"))
    assert held(first.root).layouts == {"bids"} and find(analysis_for(ds), "gqi_settings")
    entries = json.loads((first.root / "dataset_description.json").read_text())["GeneratedBy"]
    assert [e["Description"].split(" ", 1)[0] for e in entries] == ["Written", "Converted", "Written"]
    assert entries[-1]["Description"] == "Written by this version: calculation, Global Quality Index."


# --------------------------------------------------------------------------- #
# Where the converted folder goes
# --------------------------------------------------------------------------- #
def test_output_writes_the_copy_as_dir_meegqc_which_the_literal_placement_reads(built, tmp_path):
    root = _copy_of(built, "meegqc", tmp_path)
    out = tmp_path / "out" / "new"
    assert convert.convert(root, "bids", output=out, **QUIET).status == 0
    assert _entries(out) == [MEEGQC_FOLDER]
    analysis = analysis_for(root.parent.parent, out, "literal")
    assert analysis.root == out / MEEGQC_FOLDER and analysis.layout == "bids"
    assert select(scan(analysis), "std_per_channel")


def test_in_place_replaces_the_folder_and_leaves_nothing_beside_it(built, tmp_path):
    """The folder holds what a copy would, in the target layout; nothing of
    the conversion (its temporary folder, the original set aside) is left
    in the folder above it."""
    root = _copy_of(built, "meegqc", tmp_path)
    other = _copy_of(built, "meegqc", tmp_path / "other")
    assert convert.convert(other, "bids", **QUIET).status == 0
    assert convert.convert(root, "bids", in_place=True, **QUIET).status == 0
    assert _entries(root.parent) == [MEEGQC_FOLDER]
    a, b = _hashes(root), _hashes(other.parent / "MEEGqc-bids")
    assert {rel for rel in a if "convert-layout" not in rel} == {rel for rel in b if "convert-layout" not in rel}
    assert all(a[rel] == b[rel] for rel in a if "convert-layout" not in rel and "description" not in rel)


@pytest.mark.parametrize("mode", ["beside", "output", "in-place"])
def test_a_destination_that_exists_or_lies_inside_is_refused_before_anything_is_written(built, tmp_path, mode):
    root = _copy_of(built, "meegqc", tmp_path)
    if mode == "beside":
        (root.parent / "MEEGqc-bids").mkdir()
        where = {}
    elif mode == "output":
        (tmp_path / "out" / MEEGQC_FOLDER).mkdir(parents=True)
        where = {"output": tmp_path / "out"}
    else:
        where = {"output": root / "inside"}
    before = _hashes(tmp_path)
    with pytest.raises(convert.Refused) as exc:
        convert.convert(root, "bids", **where, **QUIET)
    assert ("exists already" in str(exc.value)) is (mode != "in-place")
    assert ("would be inside" in str(exc.value)) is (mode == "in-place")
    assert _hashes(tmp_path) == before and sorted(p.name for p in root.parent.iterdir())[0] != "."


# --------------------------------------------------------------------------- #
# A failure leaves the original as it was
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("in_place", [False, True], ids=["copy", "in place"])
def test_a_failure_while_writing_leaves_the_original_and_removes_the_temporary_folder(built, tmp_path, monkeypatch,
                                                                                       in_place):
    root = _copy_of(built, "meegqc", tmp_path)
    before = _hashes(root.parent)
    calls = []

    def failing(source, target):
        calls.append(target)
        if len(calls) == 20:
            raise OSError(28, "No space left on device")
        shutil.copy2(source, target)
    monkeypatch.setattr(convert.shutil, "copy2", failing)
    with pytest.raises(OSError, match="No space left"):
        convert.convert(root, "bids", in_place=in_place, **QUIET)
    assert _hashes(root.parent) == before and _entries(root.parent) == [MEEGQC_FOLDER]


@pytest.mark.parametrize("in_place", [False, True], ids=["copy", "in place"])
def test_a_difference_found_by_the_check_stops_the_conversion_with_the_list(built, tmp_path, monkeypatch,
                                                                             capsys, in_place):
    """A snapshot written without its layout (a writer that went wrong):
    the check reads it, nothing is put in place, and the command says
    where it differs, exit 1."""
    from meg_qc.test import run_convert_layout
    root = _copy_of(built, "meegqc", tmp_path)
    before = _hashes(root.parent)
    monkeypatch.setattr(C, "settings_bytes", lambda data, layout: data)
    argv = [str(root), "--to", "bids"] + (["--in-place"] if in_place else [])
    assert run_convert_layout(argv) == 1
    out = capsys.readouterr().out
    assert "Nothing was converted: the converted files differ from the source in 1 place(s):" in out
    assert f"config/desc-UsedSettings{trees.STAMP}_settings.ini: says output_format = meegqc" in out
    assert _hashes(root.parent) == before and _entries(root.parent) == [MEEGQC_FOLDER]


def test_a_failure_during_the_swap_puts_the_original_back(built, tmp_path, monkeypatch, capsys):
    from meg_qc.test import run_convert_layout
    root = _copy_of(built, "meegqc", tmp_path)
    before = _hashes(root.parent)
    real, calls = convert._rename, []

    def rename(source, target):
        calls.append((source, target))
        if len(calls) == 2:  # the converted folder into the original's place
            raise PermissionError(13, "Permission denied")
        real(source, target)
    monkeypatch.setattr(convert, "_rename", rename)
    assert run_convert_layout([str(root), "--to", "bids", "--in-place"]) == 1
    assert "nothing was put in place" in capsys.readouterr().out
    assert [c[1] for c in calls][2] == root, "the original put back"
    assert _hashes(root.parent) == before and _entries(root.parent) == [MEEGQC_FOLDER]


def test_an_original_that_cannot_be_put_back_is_said_where_it_is(built, tmp_path, monkeypatch, capsys):
    from meg_qc.test import run_convert_layout
    root = _copy_of(built, "meegqc", tmp_path)
    before = _hashes(root)
    real, calls = convert._rename, []

    def rename(source, target):
        calls.append((source, target))
        if len(calls) >= 2:
            raise PermissionError(13, "Permission denied")
        real(source, target)
    monkeypatch.setattr(convert, "_rename", rename)
    assert run_convert_layout([str(root), "--to", "bids", "--in-place"]) == 1
    aside = calls[0][1]
    out = capsys.readouterr().out
    assert f"the original is {aside}; rename it {root}." in out
    assert _hashes(aside) == before and not root.exists()


def test_a_folder_rename_waits_for_a_program_that_holds_a_file_open(tmp_path, monkeypatch):
    """Windows refuses to rename a folder while a file in it is open
    (CROSS_PLATFORM_RULES 2.1): the rename is tried again, 0.2 s apart, for
    10 s, then the refusal is raised."""
    (tmp_path / "a").mkdir()
    real, tries = os.rename, []

    def rename(source, target):
        tries.append(source)
        if len(tries) < 3:
            raise PermissionError(5, "Access is denied")
        real(source, target)
    monkeypatch.setattr(convert.os, "rename", rename)
    monkeypatch.setattr(convert.time, "sleep", lambda s: None)
    convert._rename(tmp_path / "a", tmp_path / "b")
    assert len(tries) == 3 and (tmp_path / "b").is_dir()
    tries.clear()

    def refused(source, target):
        tries.append(source)
        raise PermissionError(5, "Access is denied")
    monkeypatch.setattr(convert.os, "rename", refused)
    with pytest.raises(PermissionError):
        convert._rename(tmp_path / "b", tmp_path / "c")
    assert len(tries) == 50
    with pytest.raises(FileExistsError):
        convert._rename(tmp_path / "b", tmp_path)


# --------------------------------------------------------------------------- #
# What is said, and what a dry run writes
# --------------------------------------------------------------------------- #
def test_a_dry_run_writes_nothing_and_says_what_it_would_do(built, tmp_path):
    root = _copy_of(built, "meegqc", tmp_path)
    before = _hashes(tmp_path)
    lines = []
    done = convert.convert(root, "bids", dry_run=True, say=lines.append)
    assert done.status == 0 and _hashes(tmp_path) == before and _entries(root.parent) == [MEEGQC_FOLDER]
    text = "\n".join(lines)
    assert f"{root}: 129 file(s) in the MEEGqc layout (form M2.4)." in text
    assert "by kind: recording_info 3, " in text and "used_settings 1, " in text
    # Every file at its place: the EEG subject's metric log too, named by its modality in both layouts since 3.3c5.
    assert "written in the BIDS layout: 128 file(s), 0 at another place, changed where they name the layout or a " \
           "file's hash: hashes, manifest, report, settings." in text
    assert "made: the files a BIDS rule defines, for each of its 3 recording(s); its descriptions (each with the " \
           "conversion's GeneratedBy entry), README and .bidsignore files." in text
    assert lines[-2] == f"___MEGqc___: The converted folder, in the BIDS layout: a copy, {root.parent / 'MEEGqc-bids'}."
    assert lines[-1] == "___MEGqc___: Dry run: nothing was written."
    lines.clear()
    bids = _copy_of(built, "bids", tmp_path / "b")
    convert.convert(bids, "meegqc", dry_run=True, say=lines.append)
    text = "\n".join(lines)
    assert ("calculation/dataset_description.json: the derivative dataset's description: the MEEGqc layout keeps one "
            "here, the MEEGqc folder's (it says the same)") in text
    assert "calculation/README: made from the folder's names by the BIDS layout" in text
    assert "_desc-meegqc_events.tsv: made from the tables by the BIDS layout: checked to be made again equal" in text


def test_the_conversion_s_log_says_what_it_did_with_its_timings(built, tmp_path):
    root = _copy_of(built, "meegqc", tmp_path)
    convert.convert(root, "bids", **QUIET)
    copy = _analysis(root.parent / "MEEGqc-bids", "bids")
    (log,) = [f for f in select(scan(copy), "run_log") if f.param("run") == "convert-layout"]
    text = Path(log.path).read_text(encoding="utf-8")
    assert "MEEGqc convert-layout log" in text and f"  Into: {copy.root}" in text
    assert "checked: 128 file(s) read in both layouts, every value equal." in text
    assert "Every file read in both layouts and compared" in text
    (timings,) = select(scan(copy), "timings", run_log=log.param("started") + "_convert-layout")
    assert "128 files converted" in Path(timings.path).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Files no kind matches, and what is not carried over
# --------------------------------------------------------------------------- #
def test_files_no_kind_matches_are_copied_to_their_place_and_listed(built, tmp_path):
    """Copied unchanged to the same relative place and listed; in the BIDS
    layout those in calculation/ are in its .bidsignore, also after the next
    step writes it again. A run's temporary files and the operating
    system's are not copied, and said so."""
    from meg_qc.derivative_description import write_description
    root = _copy_of(built, "meegqc", tmp_path)
    kept = ["calculation/sub-009/ses-1/meg/notes [1].txt", "calculation/readme.md", "reports/extra.html",
            "my notes.txt"]
    for rel in kept:
        (root / rel).write_text(f"user's {rel}\n")
    (root / ".tmp" / "sub-009").mkdir(parents=True)
    (root / ".tmp" / "sub-009" / "x_FILTERED.fif").write_bytes(b"x")
    (root / "calculation" / ".DS_Store").write_bytes(b"x")
    lines = []
    assert convert.convert(root, "bids", say=lines.append).status == 0
    copy = root.parent / "MEEGqc-bids"
    assert all((copy / rel).read_text() == f"user's {rel}\n" for rel in kept)
    assert not (copy / ".tmp").exists() and not (copy / "calculation" / ".DS_Store").exists()
    text = "\n".join(lines)
    assert "copied unchanged to the same place (4):" in text
    assert all(f"{rel}: no kind of MEEGqc's" in text for rel in kept)
    assert ".tmp/: a run's temporary files, deleted by the next run" in text
    assert "calculation/.DS_Store: a file the operating system keeps" in text
    ignored = (copy / "calculation" / ".bidsignore").read_text().splitlines()
    expected = ["# Files here that MEEGqc did not write.", "/readme.md", "/sub-009/ses-1/meg/notes [[]1].txt"]
    assert ignored[-3:] == expected
    # The one at the top of the MEEGqc folder in that folder's .bidsignore (M3.0b item 9).
    holder = ["# Files here that MEEGqc did not write.", "/my notes.txt"]
    assert (copy / ".bidsignore").read_text().splitlines()[-2:] == holder
    write_description(_analysis(copy, "bids"), "subject reports")
    assert (copy / "calculation" / ".bidsignore").read_text().splitlines()[-3:] == expected
    assert (copy / ".bidsignore").read_text().splitlines()[-2:] == holder


@pytest.mark.parametrize("kind, generation, rel", trees.RETIRED, ids=[r[0] for r in trees.RETIRED])
def test_a_file_of_a_kind_no_version_writes_any_more_is_kept_unchanged_and_read_by_no_command(tmp_path, kind,
                                                                                               generation, rel):
    """A released version's file of a kind today's layouts have no place for
    (the GQI figure and the per-metric reports of 0.6.4, PtP auto's
    annotations of 0.9.x). Converted to the MEEGqc layout it stays at its
    place; to the BIDS layout it would make the folder hold both layouts
    (every later run would refuse it), so it is kept, unchanged, in the
    analysis folder's ``retired/`` folder, which no kind reads and the
    BIDS layout's MEEGqc folder's ``.bidsignore`` and README name. Both are said (the
    lines, the log, the last lines); nothing is dropped; and that BIDS
    folder converted back to the MEEGqc layout keeps ``retired/`` as it is
    and is today's form, which every command reads."""
    root = trees.released(trees.dataset(tmp_path) / "derivatives" / MEEGQC_FOLDER, generation)
    path = root.joinpath(*rel.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"written by MEEGqc " + generation.encode())
    assert {f.kind for f in scan(_analysis(root, "meegqc")).found} >= {kind}
    said = "kept unchanged, written by an earlier version, read by no command"
    for target, place in (("meegqc", rel), ("bids", f"{K.RETIRED}/{rel}")):
        lines = []
        done = convert.convert(root, target, say=lines.append)
        assert done.status == 0, done.problems
        copy = root.parent / f"MEEGqc-{target}"
        assert (copy / place).read_bytes() == path.read_bytes()
        assert detect(copy) == ({("bids", "unreleased")} if target == "bids" else
                                {("meegqc", K.CURRENT), ("meegqc", "0.6.1" if generation == "0.7.0" else "0.9.0")})
        assert any(said in line for line in lines) and f"___MEGqc___:     {rel}: " in "\n".join(lines)
        kept = "___MEGqc___: Kept unchanged, written by an earlier version, read by no command: 1 file(s), in "
        assert [line for line in lines if line.startswith(kept)] == [
            kept + (f"{copy / K.RETIRED}." if target == "bids" else f"{copy} (at their places).")]
        (log,) = (copy / "logs").glob("*_convert-layout.log")
        assert said in log.read_text()
        if target == "bids":
            assert f"\n{K.RETIRED}/\n" in (copy / ".bidsignore").read_text()
            assert f"{K.RETIRED}/, when there is one: the files an earlier version wrote" in " ".join(
                (copy / "README").read_text().split())
            # One layout: no later run refuses it (roadmap 2.5's rule is this judgment).
            assert held(copy).layouts == {"bids"}
    # The BIDS folder back to the MEEGqc layout: retired/ kept as it is.
    lines = []
    back = tmp_path / "back"
    assert convert.convert(root.parent / "MEEGqc-bids", "meegqc", output=back, say=lines.append).status == 0
    assert (back / MEEGQC_FOLDER / K.RETIRED / rel).read_bytes() == path.read_bytes()
    assert detect(back / MEEGQC_FOLDER) == {("meegqc", K.CURRENT)}
    assert any(f"{K.RETIRED}/{rel}: at its place" in line for line in lines)
    assert select(scan(_analysis(back / MEEGQC_FOLDER, "meegqc")), "std_per_channel")


def test_each_per_metric_report_of_0_6_4_is_kept_none_is_taken_for_an_older_copy(tmp_path):
    """0.6.4 wrote one report per metric of a recording, the metric as its
    desc (the released 0.6.4 run: STDs, PSDs, ECGs, EOGs, Muscle, stimulus):
    each is a file of its own, none an older copy of another, so every one
    is kept in both layouts."""
    root = trees.released(trees.dataset(tmp_path) / "derivatives" / MEEGQC_FOLDER, "0.7.0")
    metrics = ("STDs", "PSDs", "ECGs", "EOGs", "Muscle", "stimulus")
    rels = [f"reports/sub-01/sub-01_ses-1_task-rest_desc-{metric}_meg.html" for metric in metrics]
    for n, rel in enumerate(rels):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(f"<html>{rel}</html>")
        os.utime(root / rel, (n + 1, n + 1))
    inventory = scan(_analysis(root, "meegqc"))
    assert inventory.duplicates == ()
    assert sorted(f.param("report") for f in select(inventory, "metric_report")) == sorted(metrics)
    for target, place in (("meegqc", ""), ("bids", f"{K.RETIRED}/")):
        assert convert.convert(root, target, **QUIET).status == 0
        copy = root.parent / f"MEEGqc-{target}"
        assert [(copy / f"{place}{rel}").read_text() for rel in rels] == [f"<html>{rel}</html>" for rel in rels]


def test_an_older_copy_of_a_file_is_not_converted_and_said_so(built, tmp_path):
    """1.2.0's name of a split recording's table beside today's: the newest is
    converted, the other is said (a released form of today's file)."""
    root = _copy_of(built, "meegqc", tmp_path)
    old = root / "calculation" / "meg" / "sub-009" / "ses-1"
    old.mkdir(parents=True)
    today = root / "calculation" / "sub-009" / "ses-1" / "meg" / "sub-009_ses-1_task-deduction_run-1_desc-STDs_meg.tsv"
    shutil.copy2(today, old / "sub-009_ses-1_task-deduction_run-1_split-01_desc-STDs_meg.tsv")
    os.utime(old / "sub-009_ses-1_task-deduction_run-1_split-01_desc-STDs_meg.tsv", (1, 1))
    lines = []
    assert convert.convert(root, "bids", say=lines.append).status == 0
    assert any("calculation/meg/sub-009/ses-1/sub-009_ses-1_task-deduction_run-1_split-01_desc-STDs_meg.tsv: an older "
               "copy of a file that is converted (the newest one)" in line for line in lines)
    assert not (root.parent / "MEEGqc-bids" / "calculation" / "meg").exists()


# --------------------------------------------------------------------------- #
# A folder of both layouts, one in the target layout, profiles
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("target", ["meegqc", "bids"])
def test_a_folder_holding_both_layouts_converts_to_either(built, tmp_path, target):
    """The folder 2.5 refuses to add to (and names this command for): a
    MEEGqc-layout analysis with a BIDS-layout README and description. Either
    conversion gives one layout, every value kept. The MEEGqc layout's is one
    of before 3.3c5, its EEG subject's metric log named _meg: no other file of
    today's MEEGqc layout is its alone."""
    root = _copy_of(built, "meegqc", tmp_path)
    (log,) = select(scan(_analysis(root, "meegqc")), "metric_log", modality="eeg")
    log.path.rename(log.path.with_name(log.path.name.replace("_eeg.json", "_meg.json")))
    bids = _analysis(root, "bids")
    write(bids, "readme", "x\n")
    derivative = {"Name": "the derivative dataset", "BIDSVersion": "1.10.0", "DatasetType": "derivative",
                  "GeneratedBy": [{"Name": "MEEGqc", "Version": "1.2.0"}]}
    write(bids, "description", derivative)
    folder = json.loads((root / "dataset_description.json").read_text())
    assert held(root).layouts == {"meegqc", "bids"}
    done = convert.convert(root, target, **QUIET)
    assert done.status == 0
    copy = root.parent / f"MEEGqc-{target}"
    assert detect(copy) == {(target, convert.LAYOUTS[target].VARIANT)}
    (converted,) = select(scan(_analysis(copy, target)), "metric_log", modality="eeg")
    assert converted.path.name == log.path.name and json.loads(converted.path.read_text()) == \
        json.loads(log.path.with_name(log.path.name.replace("_eeg.json", "_meg.json")).read_text())
    # Read as the BIDS layout's: the MEEGqc folder's description apart from the derivative dataset's.
    _only_the_entry(folder, json.loads((copy / "dataset_description.json").read_text()), ("bids", "meegqc"), target)
    if target == "bids":
        _only_the_entry(derivative, json.loads((copy / "calculation" / "dataset_description.json").read_text()),
                        ("bids", "meegqc"), target)


def test_a_folder_in_the_target_layout_is_left_alone(built, tmp_path, capsys):
    from meg_qc.test import run_convert_layout
    root = _copy_of(built, "bids", tmp_path)
    before = _hashes(tmp_path)
    assert run_convert_layout([str(root), "--to", "bids"]) == 0
    assert capsys.readouterr().out == f"___MEGqc___: {root} is in the BIDS layout already: nothing to convert.\n"
    assert _hashes(tmp_path) == before


def _with_profiles(tmp_path: Path, layouts=("meegqc", "meegqc"), own=None) -> Path:
    ds = trees.dataset(tmp_path)
    if own:
        trees.analysis(ds, own)
    for n, layout in enumerate(layouts, start=1):
        trees.analysis(ds, layout, profile=f"p{n}")
        os.utime(ds / "derivatives" / MEEGQC_FOLDER / PROFILES_FOLDER / f"p{n}", ns=(10 ** 18 + n, 10 ** 18 + n))
    return ds / "derivatives" / MEEGQC_FOLDER


def test_a_meegqc_folder_converts_with_its_profiles_and_their_order(tmp_path):
    """Every profile converted in its folder, the MEEGqc folder's own files
    (its description, and in the BIDS layout its README and .bidsignore)
    with them; each profile folder keeps its times, so the latest profile is
    the same one."""
    from meg_qc.outputs.location import _scan_profile_dir
    root = _with_profiles(tmp_path)
    assert convert.convert(root, "bids", **QUIET).status == 0
    copy = root.parent / "MEEGqc-bids"
    assert sorted(p.name for p in (copy / PROFILES_FOLDER).iterdir()) == ["p1", "p2"]
    assert detect(copy) == {("bids", "unreleased")}
    assert {"README", ".bidsignore", "dataset_description.json"} <= set(_entries(copy))
    for name in ("p1", "p2"):
        assert os.stat(copy / PROFILES_FOLDER / name).st_mtime_ns == os.stat(root / PROFILES_FOLDER / name).st_mtime_ns
    assert [name for name, _ in _scan_profile_dir(str(copy / PROFILES_FOLDER))] == ["p2", "p1"]
    entries = json.loads((copy / "dataset_description.json").read_text())["GeneratedBy"]
    assert entries[-1]["Description"].startswith("Converted from the MEEGqc layout to the BIDS layout on ")


def test_a_bids_meegqc_folder_of_profiles_converts_and_only_its_profiles_get_a_log(tmp_path):
    """The MEEGqc folder's own files (its description, README and
    .bidsignore) are no analysis of their own: converted with the profiles,
    each profile's log in its own logs folder, none at the top."""
    root = _with_profiles(tmp_path, layouts=("bids", "bids"))
    assert convert.convert(root, "meegqc", **QUIET).status == 0
    copy = root.parent / "MEEGqc-meegqc"
    assert _entries(copy) == ["dataset_description.json", PROFILES_FOLDER]
    for name in ("p1", "p2"):
        assert len(list((copy / PROFILES_FOLDER / name / "logs").glob("*_convert-layout.log"))) == 1
    assert detect(copy) == {("meegqc", K.CURRENT)}


@pytest.mark.skipif(os.name == "nt", reason="a symbolic link needs a privilege on Windows (CROSS_PLATFORM_RULES 2.2)")
def test_a_link_is_not_converted_in_place(built, tmp_path):
    root = _copy_of(built, "meegqc", tmp_path)
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    with pytest.raises(convert.Refused, match="is a link: convert the folder it points to in place"):
        convert.convert(link, "bids", in_place=True, **QUIET)
    assert convert.convert(link, "bids", **QUIET).status == 0, "a copy is fine"
    assert detect(tmp_path / "link-bids") == {("bids", "unreleased")}


def test_one_profile_converts_beside_itself_and_nothing_else_changes(tmp_path):
    """A copy beside the profile, ``<id>-bids``, written into a hidden folder
    beside the MEEGqc folder's profiles (never in ``profiles/``, where it
    would be listed as a profile while it is written)."""
    root = _with_profiles(tmp_path)
    assert convert.staging_of(root / PROFILES_FOLDER / "p1-bids", "converting").parent == root
    before = _hashes(root)
    assert convert.convert(root / PROFILES_FOLDER / "p1", "bids", **QUIET).status == 0
    copy = root / PROFILES_FOLDER / "p1-bids"
    assert detect(copy) == {("bids", "unreleased")}
    after = _hashes(root)
    assert {rel: h for rel, h in after.items() if not rel.startswith(f"{PROFILES_FOLDER}/p1-bids/")} == before
    analysis = analysis_for(root.parent.parent, analysis_mode="reuse-profile", analysis_id="p1-bids")
    assert analysis.layout == "bids" and select(scan(analysis), "std_per_channel")


def test_a_profile_is_refused_beside_an_analysis_of_the_other_layout_and_goes_with_output(tmp_path):
    root = _with_profiles(tmp_path, layouts=("meegqc",), own="meegqc")
    before = _hashes(root)
    with pytest.raises(convert.Refused, match="holds an analysis in the MEEGqc layout, and the profile p1 in the "
                                              "BIDS layout needs README and .bidsignore beside it"):
        convert.convert(root / PROFILES_FOLDER / "p1", "bids", **QUIET)
    assert _hashes(root) == before
    out = tmp_path / "out"
    assert convert.convert(root / PROFILES_FOLDER / "p1", "bids", output=out, **QUIET).status == 0
    copy = out / MEEGQC_FOLDER
    assert _entries(copy) == [".bidsignore", "README", "dataset_description.json", PROFILES_FOLDER]
    assert detect(copy) == {("bids", "unreleased")}
    analysis = analysis_for(root.parent.parent, out, "literal", "reuse-profile", "p1")
    assert analysis.layout == "bids" and select(scan(analysis), "std_per_channel")


# --------------------------------------------------------------------------- #
# Forms released versions wrote
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("generation, name", [("0.7.0", "MEEGqc"), ("0.9.0", "MEEGqc"), ("1.0.8", "MEEGqc"),
                                              ("1.1.1", "MEEGqc"), ("0.9.0", "Meg_QC")])
def test_a_released_form_converts_to_either_layout(tmp_path, generation, name):
    """Every table at today's place in either layout, its values kept, the
    summaries it lacked written, the settings saying the layout; through
    the BIDS layout and back it is what a conversion to the MEEGqc layout
    gives. A ``Meg_QC`` folder's copy is named after today's folder."""
    root = trees.released(trees.dataset(tmp_path) / "derivatives" / name, generation)
    source = scan(_analysis(root, "meegqc"))
    tables = [f for f in source.found if f.kind in K.IN_RECORDING_FOLDER]
    reports = [f for f in source.found if f.kind in ("subject_report", "dataset_qa_report", "dataset_qc_report")]
    assert len(reports) == 3
    (empty,) = [f for f in source.found if f.kind == "stimulus"]
    for target in ("meegqc", "bids"):
        done = convert.convert(root, target, **QUIET)
        assert done.status == 0, done.problems
        assert not [kept for part in done.plan.parts for kept in part.kept], "every file has a place"
        # The one-byte stimulus file holds nothing (a recording without a stimulus channel).
        assert (empty.relpath, EMPTY_WHY) in done.plan.parts[0].left
        copy = _analysis(root.parent / f"MEEGqc-{target}", target)
        assert detect(copy.root) == {(target, convert.LAYOUTS[target].VARIANT)}
        inventory = scan(copy)
        by_key = {(f.kind, f.recording, f.params): f for f in inventory.found}
        for found in reports:
            # At today's place, as it was (0.7.x computed MEG only: its dataset reports are the MEG ones).
            converted = by_key[(found.kind, found.recording, found.params)]
            assert converted.relpath == convert.LAYOUTS[target].relpath(found.kind, None, dict(found.params))
            assert Path(converted.path).read_bytes() == Path(found.path).read_bytes()
        assert not select(inventory, "stimulus")
        for found in tables:
            if found == empty:
                continue
            converted = by_key[(found.kind, found.recording, found.params)]
            assert converted.relpath == convert.LAYOUTS[target].relpath(found.kind, found.recording,
                                                                        dict(found.params))
            assert C.differences(found, converted, target, {}) == []
        assert len(select(inventory, "recording_summary")) == 2 and select(inventory, "column_descriptions")
        (snapshot,) = select(inventory, "used_settings")
        assert f"\noutput_format = {target}\n" in Path(snapshot.path).read_text()
    back = tmp_path / "back"
    assert convert.convert(root.parent / "MEEGqc-bids", "meegqc", output=back, **QUIET).status == 0
    a, b = _hashes(root.parent / "MEEGqc-meegqc"), _hashes(back / MEEGQC_FOLDER)
    same = {rel for rel in a if "convert-layout" not in rel} - {"dataset_description.json"}
    assert same <= set(b) and all(a[rel] == b[rel] for rel in same)


def test_a_run_label_written_without_its_zeros_is_the_raw_file_s_run(tmp_path):
    """MEEGqc 1.0.7 and 1.1.0 named the outputs of a raw ``run-01`` with
    ``run-1`` (through ancpbids; their released runs on ds_eeg_example_1),
    and listed the raw file under its own name in the settings snapshot's
    list. ``run-01`` is ``run-1`` (an index), so the summaries a conversion
    writes find the snapshot the metrics were computed with and record its
    hash, as they do for every other folder."""
    raws = ("sub-01_ses-1_task-rest_run-1_meg.fif", "sub-02_ses-1_task-rest_run-1_meg.fif")
    root = trees.released(trees.dataset(tmp_path) / "derivatives" / MEEGQC_FOLDER, "1.0.8", raws=raws,
                          listed=[raw.replace("run-1", "run-01") for raw in raws])
    assert convert.convert(root, "bids", **QUIET).status == 0
    inventory = scan(_analysis(root.parent / "MEEGqc-bids", "bids"))
    (snapshot,) = select(inventory, "used_settings")
    summaries = select(inventory, "recording_summary")
    assert len(summaries) == 2
    assert {read_json(f)["settings_sha256"] for f in summaries} == {C.file_sha256(snapshot.path)}


#: Two EEG recordings as 1.0.7 and 1.1.0 named their outputs, and as their raw files are named.
RUN_1 = ("sub-01_ses-1_task-rest_run-1_eeg.set", "sub-02_ses-1_task-rest_run-1_eeg.set")
RUN_01 = tuple(raw.replace("run-1", "run-01") for raw in RUN_1)


def _released_run_1(tmp_path, *, beside: bool, listed=RUN_01) -> Path:
    """A 1.0.7/1.1.0 EEG folder (``run-1`` names), its raw files ``run-01``:
    in the dataset beside it (``beside``), else only in its settings
    snapshot's list (``listed``)."""
    ds = trees.dataset(tmp_path)
    for raw in RUN_01 if beside else ():
        folder = ds / raw.split("_")[0] / "ses-1" / "eeg"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / raw).write_bytes(b"")
    return trees.released(ds / "derivatives" / MEEGQC_FOLDER, "1.0.8", raws=RUN_1, listed=listed)


def _stems(folder: Path) -> set:
    """The recordings' names of the files of ``folder`` named after a run."""
    stems = {rel.split("/")[-1].split("_desc-")[0] for rel in _hashes(folder) if "_desc-" in rel}
    return {stem for stem in stems if "_run-" in stem}


@pytest.mark.parametrize("target", ["meegqc", "bids"])
@pytest.mark.parametrize("beside", [True, False], ids=["dataset-beside", "listed-only"])
def test_a_run_1_output_of_a_raw_run_01_is_named_run_01(tmp_path, target, beside):
    """Step C, item 9 (open question 3): 1.0.7 and 1.1.0 named, through
    ancpbids, a raw ``run-01``'s outputs ``run-1``; the conversion names them
    as the raw file is (the raw dataset beside the folder, else the settings
    snapshot's list), so one raw recording has one name and a later
    calculation does not compute it again beside them; the plan lists what it
    renamed; the original stays as it was."""
    root = _released_run_1(tmp_path, beside=beside, listed=RUN_01 if not beside else RUN_1)
    before = _hashes(root)
    lines = []
    assert convert.convert(root, target, say=lines.append).status == 0
    assert _hashes(root) == before
    converted = root.parent / f"MEEGqc-{target}"
    assert {stem.split("_run-")[1] for stem in _stems(converted)} == {"01"}
    assert {stem.split("_run-")[1] for stem in _stems(root)} == {"1"}
    assert any("named as the raw file names its recording" in line for line in lines)
    inventory = scan(_analysis(converted, target))
    assert {f.recording.entity("run") for f in inventory.found if f.recording is not None} == {"01"}


def test_in_place_a_run_1_output_takes_its_raw_file_s_name_and_an_unclear_one_keeps_its_own(tmp_path):
    """``--in-place`` renames in the folder itself; a raw dataset holding both
    ``run-1`` and ``run-01`` of a recording leaves its outputs as named (no
    file is guessed for)."""
    root = _released_run_1(tmp_path / "a", beside=True)
    assert convert.convert(root, "meegqc", in_place=True, **QUIET).status == 0
    assert {stem.split("_run-")[1] for stem in _stems(root)} == {"01"}
    both = _released_run_1(tmp_path / "b", beside=True)
    for raw in RUN_1:   # a second spelling of each raw file: two raw files, which one is meant is unclear
        (both.parent.parent / raw.split("_")[0] / "ses-1" / "eeg" / raw).write_bytes(b"")
    assert convert.convert(both, "bids", **QUIET).status == 0
    assert {stem.split("_run-")[1] for stem in _stems(both.parent / "MEEGqc-bids")} == {"1"}


@pytest.mark.parametrize("profile, literal", [(False, False), (True, False), (True, True)],
                         ids=["non-profile", "profile", "literal-profile"])
def test_a_description_meegqc_did_not_write_itself_becomes_meegqc_s_own(tmp_path, profile, literal):
    """Every version up to 1.2.0 let ancpbids write the MEEGqc folder's
    description: a copy of the raw dataset's (its Name, Authors, license and
    DOI, ``DatasetType`` null, a GeneratedBy "MEG QC Pipeline" without a
    version), and 0.7.x a stub in a profile's folder. Carried over, the
    BIDS layout's derivative dataset would claim to be the raw dataset. A
    conversion writes MEEGqc's own description in their place, as the next
    step of today's version would (the version the manifest names as the one
    that computed it, the raw dataset's DOI as SourceDatasets), with the
    conversion's entry, and says so. In a literal output folder no dataset
    is beside it: the raw dataset's name and DOI are those of the copy."""
    holder = (tmp_path / "out" if literal else trees.dataset(tmp_path) / "derivatives") / MEEGQC_FOLDER
    root = trees.released(holder / PROFILES_FOLDER / "p1" if profile else holder, "1.1.1")
    (holder / "dataset_description.json").write_text(json.dumps(trees.ANCPBIDS_COPY, indent=2))
    if profile:
        (root / "dataset_description.json").write_text(json.dumps(trees.PROFILE_STUB, indent=2))
    own = {"Name": "MEEGqc quality assessment and control of A study", "BIDSVersion": "1.10.0",
           "DatasetType": "derivative",
           "GeneratedBy": [{"Name": "MEEGqc", "Version": "1.1.2", "CodeURL": "https://github.com/ANCPLabOldenburg/MEEGqc",
                            "Description": "Written by this version: calculation."}],
           "SourceDatasets": [{"DOI": "doi:10.18112/openneuro.ds000000.v1.0.0"}]}
    for target in ("meegqc", "bids"):
        lines = []
        assert convert.convert(holder, target, say=lines.append).status == 0
        copy = holder.parent / f"MEEGqc-{target}"
        analysis = copy / PROFILES_FOLDER / "p1" if profile else copy
        places = [copy / "dataset_description.json"]
        places.append(analysis / "calculation" / "dataset_description.json" if target == "bids"
                      else analysis / "dataset_description.json")
        for place in dict.fromkeys(places):
            _only_the_entry(own, json.loads(place.read_text()), ("meegqc",), target)
        assert sum("a description that names no version of MEEGqc" in line for line in lines) == 1 + profile


def test_a_meg_qc_folder_converted_in_place_takes_today_s_name(tmp_path):
    root = trees.released(trees.dataset(tmp_path) / "derivatives" / "Meg_QC", "0.9.0")
    assert convert.convert(root, "meegqc", in_place=True, **QUIET).status == 0
    assert _entries(root.parent) == [MEEGQC_FOLDER]
    assert detect(root.parent / MEEGQC_FOLDER) == {("meegqc", K.CURRENT)}


def test_the_reports_and_the_gqi_refuse_a_meg_qc_folder_and_say_how_to_convert_it(tmp_path):
    """Decision D3: no report and no GQI is built from a folder named as up to
    1.0.7 (``Meg_QC``); the sentence names ``meegqc-convert-layout`` and the
    command for each dataset's folder; that very command converts it, and
    then the GQI reads it in place."""
    from meg_qc.commands.datasets import LegacyOutputs
    from meg_qc.test import run_convert_layout, run_gqi_dispatch, run_plotting_dispatch
    settings = REPO / "meg_qc" / "settings" / "settings.ini"
    ds = trees.dataset(tmp_path)
    old = trees.released(ds / "derivatives" / "Meg_QC", "0.9.0")
    before = _hashes(ds)
    said = []
    with pytest.raises(LegacyOutputs):
        run_plotting_dispatch([str(ds)], dataset_report=True, logger=said.append)
    with pytest.raises(LegacyOutputs):
        run_gqi_dispatch([str(ds)], str(settings), logger=said.append)
    command = f"meegqc-convert-layout {old} --to meegqc --in-place"
    hint = ("___MEGqc___: Outputs written by MEEGqc 1.0.7 or earlier found: they are in a folder named 'Meg_QC', "
            "which the reports and the Global Quality Index of this version do not read. Convert them first with "
            "`meegqc-convert-layout <that folder> --to meegqc --in-place`: the folder becomes 'derivatives/MEEGqc' "
            "in today's form, every value kept (without --in-place the converted copy is written beside it). Or "
            "run the calculation again.")
    assert said == [hint, f"___MEGqc___:   {ds}: {command}"] * 2
    assert _hashes(ds) == before, "nothing written"
    assert run_convert_layout(command.split()[1:]) == 0
    run_gqi_dispatch([str(ds)], str(settings), logger=lambda _line: None)
    assert find(analysis_for(ds), "gqi_table", attempt="1", modality="meg")


@pytest.mark.parametrize("command", ["run-meegqc-plotting", "globalqualityindex"])
def test_the_commands_that_refuse_a_meg_qc_folder_exit_with_status_1(tmp_path, command):
    """M3.0b item 10: both exited 0 after refusing (the plotting dispatcher
    returned {}, the GQI's None), so a script could not tell. The lines that
    say why and how to convert are printed, then the command ends with 1
    (through its console script's ``sys.exit``); nothing is written."""
    ds = trees.dataset(tmp_path)
    old = trees.released(ds / "derivatives" / "Meg_QC", "0.9.0")
    before = _hashes(ds)
    function = "get_plots" if command == "run-meegqc-plotting" else "run_gqi"
    extra = ', "--dataset-report"' if command == "run-meegqc-plotting" else ""
    code = (f"import sys; sys.argv = [{command!r}, '--inputdata', {str(ds)!r}{extra}]; "
            f"from meg_qc.test import {function}; sys.exit({function}())")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                          env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"meegqc-convert-layout {old} --to meegqc --in-place" in done.stdout
    assert "Traceback" not in done.stderr
    assert _hashes(ds) == before, "nothing written"


def test_the_gui_s_worker_ends_a_refused_gqi_with_status_1_and_its_lines(tmp_path):
    """The GUI runs the GQI dispatcher in a worker process
    (``worker_entry``): it ended 0 after the refusal, so the GUI said "GQI
    finished". Now the worker ends with the refusal's status, 1, after the
    lines (no traceback), and the GUI says "GQI error ...: Process exited
    with code 1" below them. Its plotting checks the folder itself before
    starting a worker (the "Incompatible derivatives" dialog)."""
    ds = trees.dataset(tmp_path)
    old = trees.released(ds / "derivatives" / "Meg_QC", "0.9.0")
    payload = json.dumps({"args": [[str(ds)], str(REPO / "meg_qc" / "settings" / "settings.ini")], "kwargs": {}})
    done = subprocess.run([sys.executable, "-m", "meg_qc.miscellaneous.GUI.worker_entry",
                           "--func", "meg_qc.test:run_gqi_dispatch", "--args", payload],
                          capture_output=True, text=True, timeout=300,
                          env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"meegqc-convert-layout {old} --to meegqc --in-place" in done.stdout
    assert "Traceback" not in done.stderr


def test_the_gui_s_worker_still_shows_the_traceback_of_any_other_error():
    payload = json.dumps({"args": [[]], "kwargs": {}})
    done = subprocess.run([sys.executable, "-m", "meg_qc.miscellaneous.GUI.worker_entry",
                           "--func", "meg_qc.test:run_gqi_dispatch", "--args", payload],
                          capture_output=True, text=True, timeout=300,
                          env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert done.returncode == 5 and "Traceback" in done.stderr


# --------------------------------------------------------------------------- #
# The check finds every kind of difference
# --------------------------------------------------------------------------- #
def _found(analysis, kind, **filters):
    (found,) = select(scan(analysis), kind, **filters)
    return found


@pytest.mark.parametrize("kind, filters, edit", [
    ("std_per_channel", {}, lambda t: t.replace("TRIUX", "TRIUY", 1)),
    ("simple_metrics", {}, lambda t: t.replace("STD", "STX", 1)),
    ("subject_report", {"subject": "009"}, lambda t: t.replace("Report", "Rapport")),
    ("progress", {"subject": "009"}, lambda t: t.replace("ok", "partial")),
    ("used_settings", {}, lambda t: t.replace("data_crop_tmin = 0", "data_crop_tmin = 1")),
    ("used_settings", {}, lambda t: t.replace("output_format = meegqc", "output_format = meegqc\nx = 1")),
    ("recording_summary", {}, lambda t: t.replace('"settings_sha256": "', '"settings_sha256": "0', 1)),
    ("profile_manifest", {}, lambda t: t.replace('"skip"', '"rerun"')),
])
def test_the_check_finds_a_value_that_differs(built, tmp_path, kind, filters, edit):
    root = _copy_of(built, "meegqc", tmp_path)
    analysis = _analysis(root, "meegqc")
    found = _found(analysis, kind, **({"recording": trees.recordings()[0]} if kind in K.IN_RECORDING_FOLDER else {}),
                   **filters)
    other = tmp_path / "other" / Path(found.relpath).name
    other.parent.mkdir()
    other.write_bytes(Path(found.path).read_bytes())
    copy = type(found)(found.kind, other, found.relpath, found.recording, found.params, found.layout, found.variant)
    hashes = {}
    if kind == "used_settings":
        other.write_bytes(C.settings_bytes(other.read_bytes(), "meegqc"))
    assert C.differences(found, copy, "meegqc", hashes) == []
    other.write_text(edit(other.read_text(encoding="utf-8")), encoding="utf-8")
    assert C.differences(found, copy, "meegqc", hashes) != []


def test_the_check_finds_another_recording_information(built, tmp_path):
    import mne
    root = _copy_of(built, "meegqc", tmp_path)
    found = _found(_analysis(root, "meegqc"), "recording_info", recording=trees.recordings()[0])
    other = tmp_path / "x_meg.fif"
    info = mne.io.read_info(found.path, verbose="ERROR")
    with info._unlock():
        info["sfreq"] = 999.0
    mne.io.write_info(other, info)
    copy = type(found)(found.kind, other, found.relpath, found.recording, found.params, found.layout, found.variant)
    assert C.differences(found, found, "meegqc", {}) == []
    assert C.differences(found, copy, "meegqc", {})[0].startswith("its Info differs")
    assert C.bytes_differ(found.path, other) == ["its bytes differ"]


def test_the_check_reads_the_bids_files_made_again_and_finds_one_that_differs(built, tmp_path):
    """Converted to the MEEGqc layout, which has no channels file: the BIDS
    layout's is made again from the converted tables and compared; an
    edited one stops the conversion."""
    root = _copy_of(built, "bids", tmp_path)
    channels = _found(_analysis(root, "bids"), "bids_channels", recording=trees.recordings()[0])
    text = Path(channels.path).read_text()
    Path(channels.path).write_text(text.replace("MEGMAG", "MEGGRADAXIAL", 1))
    done = convert.convert(root, "meegqc", **QUIET)
    assert done.status == 1
    assert done.problems == [f"{root}: {channels.relpath}: its table differs from the one made again from the "
                             "converted tables"]


# --------------------------------------------------------------------------- #
# The command
# --------------------------------------------------------------------------- #
def test_the_command_converts_and_says_where_the_copy_is_and_how_to_read_it(built, tmp_path, capsys):
    from meg_qc.test import run_convert_layout
    root = _copy_of(built, "meegqc", tmp_path)
    assert run_convert_layout([str(root), "--to", "bids", "--output", str(tmp_path / "out")]) == 0
    last = capsys.readouterr().out.splitlines()[-2:]
    assert last[0].startswith(f"___MEGqc___: Converted {root} to the BIDS layout in ")
    assert last[1] == (f"___MEGqc___: The copy is {tmp_path / 'out' / MEEGQC_FOLDER}: every command reads it with "
                       f"--derivatives_output {tmp_path / 'out'} --output_layout literal.")
    assert run_convert_layout([str(root), "--to", "bids"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"___MEGqc___: The copy is {root.parent / 'MEEGqc-bids'}. The QC Viewer and meegqc-summarize read it there; "
        f"to use it in place of {root}, move that away and rename the copy MEEGqc (or convert with --in-place).")
    assert run_convert_layout([str(root), "--to", "bids", "--in-place"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == (
        f"___MEGqc___: {root} is in the BIDS layout now; every command reads it as before.")


def test_the_command_refuses_with_one_sentence_and_exit_status_2(built, tmp_path, capsys, monkeypatch):
    from meg_qc.test import run_convert_layout
    monkeypatch.setattr(sys, "argv", ["/env/bin/meegqc-convert-layout"])
    root = _copy_of(built, "meegqc", tmp_path)
    (root.parent / "MEEGqc-bids").mkdir()
    before = _hashes(tmp_path)
    cases = [
        ([str(root), "--to", "bids"], f"{root.parent / 'MEEGqc-bids'} exists already: remove or rename it, or "
                                      "choose another folder with --output."),
        ([str(root.parent.parent), "--to", "bids"], f"{root.parent.parent} is neither a MEEGqc folder nor a "
                                                    f"profile's folder: give the MEEGqc folder itself ({root})."),
        ([str(tmp_path / "none"), "--to", "bids"], f"{tmp_path / 'none'} is not a folder."),
    ]
    for argv, sentence in cases:
        with pytest.raises(SystemExit) as exc:
            run_convert_layout(argv)
        assert exc.value.code == 2
        assert capsys.readouterr().err == f"meegqc-convert-layout: error: {sentence}\n"
    for argv in ([str(root), "--to", "nifti"], [str(root)], [str(root), "--to", "bids", "--in-place", "--output", "x"]):
        with pytest.raises(SystemExit) as exc:
            run_convert_layout(argv)
        assert exc.value.code == 2
    assert _hashes(tmp_path) == before


def test_a_folder_without_outputs_is_said_so_with_exit_status_1(tmp_path, capsys):
    from meg_qc.test import run_convert_layout
    empty = tmp_path / "derivatives" / MEEGQC_FOLDER
    empty.mkdir(parents=True)
    assert run_convert_layout([str(empty), "--to", "bids"]) == 1
    assert capsys.readouterr().out == f"___MEGqc___: {empty} holds no MEEGqc outputs: nothing to convert.\n"


def test_the_command_is_a_console_script():
    text = (REPO / "pyproject.toml").read_text()
    assert 'meegqc-convert-layout = "meg_qc.test:run_convert_layout"' in text
    from meg_qc.outputs import formats
    assert formats.CONVERT_COMMAND == "meegqc-convert-layout"


# --------------------------------------------------------------------------- #
# The changes, one by one
# --------------------------------------------------------------------------- #
def test_the_settings_say_the_layout_where_they_said_it_or_after_their_section_s_last_setting():
    text = "[GENERAL]\r\nch_types = mag\r\n\r\n[STD]\r\nx = 1\r\n"
    assert C.settings_bytes(text.encode(), "bids") == (
        b"[GENERAL]\r\nch_types = mag\r\noutput_format = bids\r\n\r\n[STD]\r\nx = 1\r\n")
    said = "[GENERAL]\noutput_format = meegqc\n".encode()
    assert C.settings_bytes(said, "bids") == b"[GENERAL]\noutput_format = bids\n"
    assert C.settings_bytes(said, "meegqc") is said
    latin = "[GENERAL]\nname = Müller\n".encode("latin-1")
    assert C.settings_bytes(latin, "bids") == "[GENERAL]\nname = Müller\noutput_format = bids\n".encode("latin-1")


def test_the_manifest_the_hashes_and_the_reports_change_only_where_they_name_them():
    old, new, other = "a" * 64, "c" * 64, "b" * 64
    assert C.manifest({"timestamp": "t", "meg_qc_version": "1.1.2"}, "bids") == {
        "timestamp": "t", "output_format": "bids", "meg_qc_version": "1.1.2"}
    assert list(C.manifest({"timestamp": "t", "meg_qc_version": "1"}, "bids")) == ["timestamp", "output_format",
                                                                                 "meg_qc_version"]
    assert C.manifest({"output_format": "meegqc", "x": 1}, "bids") == {"output_format": "bids", "x": 1}
    index = {"settings_sha256": [other, old], "recordings": [{"settings_sha256": old, "sources": {"s": old}}]}
    assert C.summary_hashes("dataset_summary_index", index, {old: new}) == {
        "settings_sha256": [other, new], "recordings": [{"settings_sha256": new, "sources": {"s": new}}]}
    assert C.summary_hashes("dataset_summary_index", {"settings_sha256": [old, other]}, {old: "d" * 64}) == {
        "settings_sha256": [other, "d" * 64]}, "sorted, as the index is built"
    assert C.mapped_bytes(f"x\t{old}\t{other}\n".encode(), {old: new}) == f"x\t{new}\t{other}\n".encode()
    row = R.SETTINGS_ROW.format(key="output_format", value="meegqc")
    page = f"<p>output_format meegqc é</p>{row}".encode("utf-8")
    assert _report_bytes(page, "bids") == ("<p>output_format meegqc é</p>" + R.SETTINGS_ROW.format(
        key="output_format", value="bids")).encode("utf-8")


# --------------------------------------------------------------------------- #
# The check compares two tables in pieces (M3.1d item 6)
# --------------------------------------------------------------------------- #
def _table_at(path: Path, text: str):
    from meg_qc.outputs import Found
    path.write_text(text, encoding="utf-8")
    return Found("ecg_reference", path, path.name, None, (), "meegqc", "unreleased")


def _rows(n: int, *, cell=lambda i: f"{i * 0.001:.6f}") -> str:
    """A table of ``n`` rows: a signal, a text column empty but in its first row, a rate."""
    lines = ["ECG063\tsignal_source\tfs"] + [f"{cell(i)}\t{'recorded' if i == 0 else ''}\t1000" for i in range(n)]
    return "\n".join(lines) + "\n"


def _whole_verdict(a, b) -> bool:
    """Equal as the check read every table before 3.1d: whole, the same DataFrame."""
    x, y = read(a), read(b)
    return list(x.columns) == list(y.columns) and x.equals(y)


def _changed_row(text: str, row: int, new: str) -> str:
    lines = text.split("\n")
    cells = lines[row + 1].split("\t")
    lines[row + 1] = "\t".join([new] + cells[1:])
    return "\n".join(lines)


@pytest.fixture
def pieces_of_ten(monkeypatch):
    """Pieces of 10 rows: a table of 35 rows is read in four (0-9, 10-19, 20-29, 30-34); every whole read
    the check makes is counted."""
    monkeypatch.setattr(C, "PIECE_ROWS", 10)
    whole = []
    monkeypatch.setattr(C, "read", lambda found, *a, **k: whole.append(found.path.name) or read(found, *a, **k))
    return whole


def test_two_tables_with_the_same_text_are_equal_and_never_read_whole(tmp_path, pieces_of_ten, monkeypatch):
    """The same bytes (a table a conversion moves): equal, not even read. The same text in other bytes (line
    endings): equal, read in pieces only."""
    pieces = []
    read_pieces = C.read_pieces
    monkeypatch.setattr(C, "read_pieces", lambda found, *a: pieces.append(found.path.name) or read_pieces(found, *a))
    a, b = _table_at(tmp_path / "a.tsv", _rows(35)), _table_at(tmp_path / "b.tsv", _rows(35))
    assert C.differences(a, b, "meegqc", {}) == []
    assert pieces_of_ten == [] and pieces == []
    crlf = tmp_path / "crlf.tsv"
    crlf.write_bytes(_rows(35).replace("\n", "\r\n").encode())
    other = type(b)(b.kind, crlf, crlf.name, None, (), "meegqc", "unreleased")
    assert C.differences(a, other, "meegqc", {}) == []
    assert pieces_of_ten == [] and sorted(pieces) == ["a.tsv", "crlf.tsv"]
    empty_a, empty_b = _table_at(tmp_path / "c.tsv", _rows(0)), _table_at(tmp_path / "d.tsv", _rows(0))
    assert C.differences(empty_a, empty_b, "meegqc", {}) == [] and pieces_of_ten == []


@pytest.mark.parametrize("change", [
    "a cell in the first piece", "a cell in the last piece", "the last cell of a piece", "the first cell of a piece",
    "the header", "one row more", "a piece more", "a whole piece more", "one row fewer",
    "a cell of the text column"])
def test_a_table_that_differs_anywhere_differs_with_the_same_message(tmp_path, pieces_of_ten, change):
    text = _rows(30) if change == "a whole piece more" else _rows(35)
    other = {
        "a cell in the first piece": lambda: _changed_row(text, 0, "9.9"),
        "a cell in the last piece": lambda: _changed_row(text, 34, "9.9"),
        "the last cell of a piece": lambda: _changed_row(text, 9, "9.9"),
        "the first cell of a piece": lambda: _changed_row(text, 10, "9.9"),
        "the header": lambda: text.replace("ECG063", "ECG064", 1),
        "one row more": lambda: _rows(36),
        "a piece more": lambda: _rows(45),
        "a whole piece more": lambda: _rows(40),  # the shorter table ends where a piece ends: a piece on one side
        "one row fewer": lambda: _rows(34),
        "a cell of the text column": lambda: text.replace("recorded", "mne_reconstructed", 1),
    }[change]()
    a, b = _table_at(tmp_path / "a.tsv", text), _table_at(tmp_path / "b.tsv", other)
    assert _whole_verdict(a, b) is False
    assert C.differences(a, b, "meegqc", {}) == ["its table differs"]
    assert C.differences(b, a, "meegqc", {}) == ["its table differs"]


@pytest.mark.parametrize("cells, equal", [
    ((lambda i: f"{i * 0.5:.1f}", lambda i: f"{i * 0.5:.2f}"), True),    # 0.5 and 0.50: one value, two texts
    ((lambda i: str(i), lambda i: f"{i}.0"), False),                     # ints against floats: other dtypes
])
def test_tables_whose_text_differs_get_the_verdict_of_a_whole_read(tmp_path, pieces_of_ten, cells, equal):
    """Text that differs can hold the same values: such tables are read whole and compared as before, so
    the verdict is the one the check gave every table before 3.1d."""
    a = _table_at(tmp_path / "a.tsv", _rows(35, cell=cells[0]))
    b = _table_at(tmp_path / "b.tsv", _rows(35, cell=cells[1]))
    assert _whole_verdict(a, b) is equal
    assert (C.differences(a, b, "meegqc", {}) == []) is equal
    assert sorted(pieces_of_ten) == ["a.tsv", "b.tsv"]  # read whole, once each


# --------------------------------------------------------------------------- #
# The check reads a report in blocks (M3.1e, 3.1d's defect a)
# --------------------------------------------------------------------------- #
def _row(layout: str) -> bytes:
    return R.SETTINGS_ROW.format(key="output_format", value=layout).encode("ascii")


def _report_bytes(data: bytes, layout: str) -> bytes:
    """A page's bytes with every settings row saying another layout changed
    to say ``layout``, by ``bytes.replace`` on the whole page: what the
    conversion's reading in blocks must give."""
    from meg_qc.outputs.formats import LAYOUT_NAMES
    for other in LAYOUT_NAMES:
        if other != layout:
            data = data.replace(_row(other), _row(layout))
    return data


def _report_at(path: Path, data: bytes):
    from meg_qc.outputs import Found
    path.write_bytes(data)
    return Found("subject_report", path, path.name, None, (), "meegqc", "unreleased")


@pytest.mark.parametrize("layout", ["bids", "meegqc"])
def test_a_report_s_hash_read_in_blocks_is_that_of_its_bytes_with_the_row_changed(tmp_path, layout):
    """Every place the settings row can fall against the blocks: none, at the start, at the end, twice side by
    side, split at every byte, cut off at the end, and bytes beyond ASCII (latin-1)."""
    other = _row("meegqc" if layout == "bids" else "bids")
    pages = [b"", b"<html></html>", other, b"<p>" + other + b"</p>", other + other + b"x" + other,
             ("<p>output_format meegqc é</p>".encode("utf-8") + other) * 3, b"ab" + other[:-3],
             _row(layout) + other, "Müller".encode("latin-1") + other]
    path = tmp_path / "report.html"
    for page in pages:
        path.write_bytes(page)
        expected = C.sha256(_report_bytes(page, layout))
        for block in (1, 2, 5, len(other) - 1, len(other), len(other) + 1, 64, R.BLOCK_BYTES):
            assert R.report_sha256(path, layout, block) == expected, (page[:40], block)


def test_the_check_of_a_report_never_holds_the_page(tmp_path, monkeypatch):
    """The source report is never read whole (it was read whole and copied with its row changed: twice the page,
    1.65 to 1.74 GB for G2's 402 MB subject report); what the check holds is a few blocks (a block read, the
    bytes held back with it, the block with the row changed), whatever the page."""
    import tracemalloc
    page = (b"<p>" + b"x" * 4000 + b"</p>\n") * 2000 + _row("meegqc") + b"<p>end</p>"
    source = _report_at(tmp_path / "a.html", page)
    target = _report_at(tmp_path / "b.html", _report_bytes(page, "bids"))
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail(f"{self.name} read whole"))
    tracemalloc.start()
    try:
        assert C.differences(source, target, "bids", {}) == []
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(page) > 7_000_000 and peak < 5 * R.BLOCK_BYTES < len(page) / 1.5, peak


def test_a_report_check_s_verdict_and_message_are_as_before(tmp_path):
    """The converted report says the target layout: equal; its settings row says another layout, or a byte
    elsewhere differs: "its text differs", as when the page was read whole."""
    page = b"<html>" + _row("meegqc") + b"<p>" + b"y" * 3_000_000 + b"</p></html>"
    source = _report_at(tmp_path / "a.html", page)
    cases = {"converted": _report_bytes(page, "bids"), "row not changed": page,
             "row of a third layout": page.replace(_row("meegqc"), _row("third")),
             "a byte elsewhere": _report_bytes(page, "bids").replace(b"yyy</p>", b"yyz</p>")}
    for name, data in cases.items():
        target = _report_at(tmp_path / f"{name}.html", data)
        before = C.sha256(_report_bytes(page, "bids")) == C.file_sha256(target.path)
        assert C.differences(source, target, "bids", {}) == ([] if before else ["its text differs"]), name
        assert before == (name == "converted")


def test_the_raw_names_skip_a_name_no_output_is_named_after_and_an_unreadable_list(tmp_path):
    """The raw names a conversion reads (:func:`meg_qc.outputs.released.raw_recordings`): a listed name no
    output can be named after (no subject, an unknown entity) and a snapshot list that cannot be read are
    passed over; no raw names, no renaming."""
    from meg_qc.outputs import released
    from meg_qc.outputs.names import recording_from_raw

    root = _released_run_1(tmp_path, beside=False,
                           listed=list(RUN_01) + ["task-rest_eeg.set", "sub-01_foo-1_eeg.set", "notes.txt"])
    analysis = _analysis(root, "meegqc")
    raws = released.raw_recordings(analysis, scan(analysis))
    assert [r.stem for r in raws] == [r.replace("_eeg.set", "") for r in RUN_01]
    (listing,) = select(scan(analysis), "used_settings_recordings")
    Path(listing.path).write_text("{not json", encoding="utf-8")
    assert released.raw_recordings(analysis, scan(analysis)) == ()
    one = recording_from_raw(RUN_1[0])
    assert released.raw_named(one, ()) == one and released.raw_named(None, raws) is None
