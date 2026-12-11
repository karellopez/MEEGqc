"""meg_qc.outputs.files: writing exactly what today's writers write, reading it
back, atomic replacement, scanning, and the analysis folder."""

from __future__ import annotations

import configparser
import json
import os
from dataclasses import replace
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from meg_qc.outputs import (
    Analysis,
    analysis_for,
    find,
    find_one,
    next_attempt,
    path_for,
    read,
    recording_from_raw,
    scan,
    select,
    write,
)
from meg_qc.outputs import files as F
from meg_qc.outputs import kinds as K
from meg_qc.outputs import layout_meegqc
from meg_qc.outputs import location

RAW = "sub-01_ses-02_task-rest_acq-x_run-01_proc-sss_split-01_meg.fif"


def _analysis(root: Path, **kw) -> Analysis:
    return Analysis(root=root, source=kw.pop("source", root), dataset=root.parent / "dataset", **kw)


def _info():
    info = mne.create_info(["MEG0111", "MEG0112", "EEG001"], 250.0, ["mag", "grad", "eeg"])
    info["line_freq"] = 50.0
    return info


def _tables():
    by_channel = pd.DataFrame({"0": [1.5, np.nan], "mean": [0.25, 1e-13]},
                              index=pd.Index(["MEG0111", "MEG0112"]))
    plain = pd.DataFrame({"Name": ["MEG0111", "MEG0112"], "Type": ["mag", "grad"], "STD all": [1e-12, 3.5e-13]})
    return by_channel, plain


# --------------------------------------------------------------------------- #
# The same bytes as today's writers
# --------------------------------------------------------------------------- #
def _written_through_ancpbids(dataset, raw, derivs):
    """How MEEGqc 1.2.0 wrote a recording's results (meg_qc_pipeline.
    _register_and_write, through ancpbids, removed in roadmap 2.2 step 3):
    one derivative, a folder per level, an artifact per result with the raw
    file's labels put back, then write_derivative. Kept here as the oracle
    the calculation's names and bytes are held to (risk R1)."""
    import ancpbids
    import re

    labels = dict(re.findall(r"([a-zA-Z]+)-([a-zA-Z0-9]+)", raw["name"].split(".")[0]))
    derivative = dataset.create_derivative(name="MEEGqc")
    derivative.dataset_description.content = lambda path: None
    folder = derivative.create_folder(name="calculation").create_folder(name="meg")
    folder = folder.create_folder(type_=dataset.get_schema().Subject, name="sub-" + labels["sub"])
    if "ses" in labels:
        folder = folder.create_folder(name="ses-" + labels["ses"])
    for deriv in derivs:
        artifact = folder.create_artifact(raw=raw)
        for key, value in labels.items():
            artifact.add_entity(key, value)
        artifact.add_entity("desc", deriv.name)
        artifact.suffix = "meg"
        if deriv.content_type == "df":
            artifact.extension = ".tsv"
            artifact.content = lambda path, c=deriv.content: c.to_csv(
                path, sep="\t", index=not isinstance(c.index, pd.RangeIndex))
        elif deriv.content_type == "json":
            artifact.extension = ".json"

            def dump(path, c=deriv.content):
                with open(path, "w") as fh:
                    json.dump(c, fh, indent=4)
            artifact.content = dump
        else:
            artifact.extension = ".fif"
            artifact.content = lambda path, c=deriv.content: mne.io.write_info(path, c, overwrite=True)
    ancpbids.write_derivative(dataset, derivative)


def test_a_recording_s_files_are_the_bytes_and_names_ancpbids_wrote(tmp_path):
    """The calculation's writer (meg_qc_pipeline._write_recording, through
    ``write``) against what 1.2.0 wrote through ancpbids: the same files
    (risk R1, an entity order and labels kept verbatim; 1.2.0's names, the
    modality's folder first and the raw file's split-01 kept, read as the same
    kinds, recording and values as today's, the subject's folder first and
    no split, 14e) and the same bytes."""
    import ancpbids
    from meg_qc.calculation.meg_qc_pipeline import _write_recording
    from meg_qc.calculation.objects import QC_derivative

    source = tmp_path / "dataset"
    (source / "sub-01" / "ses-02" / "meg").mkdir(parents=True)
    (source / "dataset_description.json").write_text('{"Name": "s", "BIDSVersion": "1.8.0"}', encoding="utf-8")
    (source / "sub-01" / "ses-02" / "meg" / RAW).touch()
    dataset = ancpbids.load_dataset(str(source))
    (raw,) = dataset.query(suffix="meg", extension=".fif", scope="raw")
    by_channel, plain = _tables()
    summary = {"STD": {"value": 0.5, "nan": float("nan"), "text": "µV ü"}, "n": [1, 2]}
    derivs = [QC_derivative(by_channel, "NoisyEpochsOnSTDBaseMag", "df"),
              QC_derivative(plain, "STDs", "df"),
              QC_derivative(summary, "SimpleMetrics", "json"),
              QC_derivative(_info(), "RawInfo", "info")]
    _written_through_ancpbids(dataset, raw, derivs)
    theirs = source / "derivatives" / "MEEGqc"
    mine = tmp_path / "mine" / "MEEGqc"
    founds = _write_recording({"meg_system": "MEG", "QC_derivs": {"all": derivs}}, _analysis(mine),
                             recording_from_raw(RAW))
    written = sorted(p for p in mine.rglob("*") if p.is_file())
    theirs_files = sorted(p.relative_to(theirs).as_posix() for p in theirs.rglob("*") if p.is_file())
    assert sorted(f.path for f in founds) == written
    assert all("_split-01_" in rel and rel.startswith("calculation/meg/sub-01/ses-02/") for rel in theirs_files)
    assert all("split" not in p.name and p.relative_to(mine).as_posix().startswith("calculation/sub-01/ses-02/meg/")
               for p in written)

    def key(rel):
        m = layout_meegqc.match(rel)
        return m.kind, m.recording, m.params

    old_form = {key(rel): rel for rel in theirs_files}
    assert {layout_meegqc.match(rel).variant for rel in theirs_files} == {"1.1.1"}
    assert sorted(old_form) == sorted(key(p.relative_to(mine).as_posix()) for p in written)
    for path in written:
        other = theirs / old_form[key(path.relative_to(mine).as_posix())]
        if path.suffix == ".fif":  # MNE writes a file id with the time: compare the Info
            a, b = mne.io.read_info(path, verbose="ERROR"), mne.io.read_info(other, verbose="ERROR")
            assert a["ch_names"] == b["ch_names"] and a["sfreq"] == b["sfreq"]
            assert [c["kind"] for c in a["chs"]] == [c["kind"] for c in b["chs"]]
        else:
            assert path.read_bytes() == other.read_bytes(), path.name


def test_the_settings_snapshot_is_the_given_file_with_the_plugins_sections(tmp_path):
    from meg_qc.calculation.settings_reading import settings_snapshot
    from meg_qc.calculation.meg_qc_pipeline import _write_settings_snapshot
    from meg_qc.plugins.registry import with_plugin_sections

    text = "[GENERAL]\nrun_STD = True\n; commentaire é\n"
    settings = tmp_path / "given.ini"
    settings.write_bytes(text.encode("utf-8"))
    analysis = _analysis(tmp_path / "M")
    stamp = _write_settings_snapshot(analysis, settings_snapshot(settings), ["sub-01_task-rest_meg.fif"])
    path = analysis.root / "config" / f"desc-UsedSettings{stamp}_settings.ini"
    assert path.read_bytes() == with_plugin_sections(text).encode("utf-8")
    # The snapshot is written from its bytes, never from a path (which a
    # text kind would write as its text).
    with pytest.raises(TypeError, match="from its bytes"):
        write(analysis, "used_settings", str(settings), stamp=stamp)

    # 1.2.0 wrote the list with json.dump(cont, open(path, "w"), indent=4).
    listing = {f"UsedSettings{stamp}": ["sub-01_task-rest_meg.fif"]}
    expected_json = tmp_path / "expected.json"
    with open(expected_json, "w") as fh:
        json.dump(listing, fh, indent=4)
    assert path.with_suffix(".json").read_bytes() == expected_json.read_bytes()
    assert sorted(p.name for p in (analysis.root / "config").iterdir()) == [
        f"desc-UsedSettings{stamp}_settings.ini", f"desc-UsedSettings{stamp}_settings.json"]


def test_the_manifest_and_the_descriptions_are_today_s_bytes(tmp_path):
    from meg_qc.calculation.meg_qc_pipeline import _write_profile_manifest
    from meg_qc.derivative_description import write_description

    theirs = tmp_path / "theirs"
    settings = tmp_path / "s.ini"
    settings.write_text("[GENERAL]\n", encoding="utf-8")
    _write_profile_manifest(_analysis(theirs), analysis_mode="non-profile",
                            config_file_path=str(settings), existing_config_policy="provided",
                            processed_subjects_policy="skip")
    # 1.2.0's writer: json.dump(manifest, f, indent=2) into a UTF-8 file.
    manifest = json.loads((theirs / "profile_manifest.json").read_text(encoding="utf-8"))
    assert (theirs / "profile_manifest.json").read_text(encoding="utf-8") == json.dumps(manifest, indent=2)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "dataset_description.json").write_text('{"Name": "Ünïcode", "BIDSVersion": "1.8.0"}',
                                                      encoding="utf-8")
    write_description(_analysis(theirs), "calculation")
    mine = _analysis(tmp_path / "mine")
    for kind, name in (("profile_manifest", "profile_manifest.json"), ("description", "dataset_description.json")):
        content = json.loads((theirs / name).read_text(encoding="utf-8"))
        assert write(mine, kind, content).read_bytes() == (theirs / name).read_bytes(), name


def test_the_external_root_s_description_is_written_through_the_analysis(tmp_path):
    """The external output folder's description (decision D5) is written
    through the analysis and its layout: the raw dataset's description byte
    for byte, else the stub 1.2.0 wrote (``json.dump``, indent 2), never over
    an existing one; none in the BIDS layout. It was written by name before
    an analysis existed, in every layout."""
    from meg_qc.outputs.location import ensure_root_description

    out = tmp_path / "out" / "ds"
    mine = _analysis(out / "derivatives" / "MEEGqc", external_root=out)  # its dataset has no description
    ensure_root_description(mine)
    stub = tmp_path / "stub.json"
    with open(stub, "w", encoding="utf-8") as fh:
        json.dump({"Name": "ds", "BIDSVersion": "1.8.0"}, fh, indent=2)
    assert (out / "dataset_description.json").read_bytes() == stub.read_bytes()

    dataset = tmp_path / "raw"
    dataset.mkdir()
    raw_bytes = '{ "Name" : "Ünïcode",\n"BIDSVersion": "1.9.0" }'.encode("utf-8")
    (dataset / "dataset_description.json").write_bytes(raw_bytes)
    other = tmp_path / "other" / "raw"
    copied = Analysis(root=other / "derivatives" / "MEEGqc", source=other / "derivatives" / "MEEGqc",
                      dataset=dataset, external_root=other)
    ensure_root_description(copied)
    assert (other / "dataset_description.json").read_bytes() == raw_bytes
    (dataset / "dataset_description.json").write_text("{}", encoding="utf-8")
    ensure_root_description(copied)
    assert (other / "dataset_description.json").read_bytes() == raw_bytes, "an existing one is kept"

    bids = tmp_path / "bids" / "raw"
    ensure_root_description(replace(copied, root=bids / "derivatives" / "MEEGqc", external_root=bids, layout="bids"))
    assert not bids.exists()


def test_the_other_writers_options(tmp_path):
    """Writers whose call is inline today: the exact call, copied (file:line)."""
    mine = _analysis(tmp_path / "M")
    expected = tmp_path / "expected"
    expected.mkdir()
    # meg_qc_plots._write_subject_metric_log: indent 2, ensure_ascii=False
    log = {"subject": "009", "metrics": [{"message": "Fehler: Größe"}]}
    with open(expected / "log.json", "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2, ensure_ascii=False)
    got = write(mine, "metric_log", log, subject="009", modality="meg")
    assert got.read_bytes() == (expected / "log.json").read_bytes()
    assert got.as_posix().endswith("reports/sub-009/meg/sub-009_desc-MetricLog_meg.json")
    # meg_qc_pipeline.make_derivative_meg_qc: excluded_subjects_errors.json
    errors = [{"subject": "01", "failure_type": "total", "error_message": "ä"}]
    with open(expected / "errors.json", "w", encoding="utf-8") as fh:
        json.dump(errors, fh, indent=4)
    assert write(mine, "subject_errors", errors).read_bytes() == (expected / "errors.json").read_bytes()
    # summary_report_GQI.generate_gqi_summary: the group table and the settings
    table = pd.DataFrame([{"task": "rest", "subject": "sub-01", "GQI": 88.5}])
    table.to_csv(expected / "gqi.tsv", sep="\t", index=False)
    got = write(mine, "gqi_table", table, attempt=2, modality="meg")
    assert got.read_bytes() == (expected / "gqi.tsv").read_bytes()
    cfg = configparser.ConfigParser()
    cfg["GlobalQualityIndex"] = {"compute_gqi": "True", "ch_weight": "0.3"}
    with open(expected / "gqi.ini", "w") as fh:
        cfg.write(fh)
    assert write(mine, "gqi_settings", cfg, attempt=2).read_bytes() == (expected / "gqi.ini").read_bytes()
    # The reports (write_text) and the plain list of excluded subjects.
    html = "<html><body>é\nline</body></html>\n"
    (expected / "r.html").write_text(html, encoding="utf-8")
    assert write(mine, "dataset_qa_report", html, modality="meg").read_bytes() == \
        (expected / "r.html").read_bytes()
    with open(expected / "excl", "w", encoding="utf-8") as fh:
        for sub in ("01", "02"):
            fh.write(str(sub) + "\n")
    assert write(mine, "excluded_subjects", "01\n02\n").read_bytes() == (expected / "excl").read_bytes()


def test_the_timings_and_the_progress_are_written_as_their_modules_write_them(tmp_path):
    from meg_qc import timing
    from meg_qc.calculation.recording_progress import RecordingProgress

    units = timing.units_from_results([{"sub": "009", "recording": "sub-009_task-x_meg", "process": 77,
                                        "timings": [{"stage": "STD", "started": 1.7e9, "seconds": 1.23456}]}])
    timings = timing.timings_of(units, span=timing.Span(1.7e9, 1.7e9 + 2.0), name="ds",
                                phases=[timing.Phase("setup", 1.7e9, 0.5)], process=78)
    mine = _analysis(tmp_path / "M")
    for kind, data, name in (("timings", timing.timings_tsv(timings.levels), "timings"),
                             ("stage_timings", timing.stage_timings_tsv(timings.stages), "stages")):
        got = write(mine, kind, data, run_log="2026-11-25_193347_calculation")
        assert got.as_posix().endswith(f"logs/2026-11-25_193347_calculation_{name}.tsv")
        assert got.read_bytes() == data
        with pytest.raises(TypeError, match=f"{kind} file is written from its bytes"):
            write(mine, kind, list(timings.levels), run_log="2026-11-25_193347_calculation")

    progress = RecordingProgress(_analysis(tmp_path / "theirs"), "009")
    progress.record("sub-009_task-x_meg.fif", "ok")
    progress.record("sub-009_task-y_meg.fif", "failed", [{"metric": "ECG"}])
    entries = [json.loads(line) for line in progress.path.read_text(encoding="utf-8").splitlines()]
    got = write(mine, "progress", entries, subject="009")
    assert got.read_bytes() == progress.path.read_bytes()


# --------------------------------------------------------------------------- #
# Reading back
# --------------------------------------------------------------------------- #
def test_every_form_reads_back_as_written(tmp_path):
    analysis = _analysis(tmp_path / "M")
    rec = recording_from_raw(RAW, "meg")
    by_channel, plain = _tables()
    write(analysis, "std_noisy_epochs", by_channel, recording=rec, ch="Mag")
    write(analysis, "std_per_channel", plain, recording=rec)
    write(analysis, "simple_metrics", {"a": [1, 2.5]}, recording=rec)
    write(analysis, "recording_info", _info(), recording=rec)
    write(analysis, "progress", [{"recording": "r", "status": "ok"}], subject="01")
    write(analysis, "subject_report", "<html></html>", subject="01", modality="meg")
    inventory = scan(analysis)
    one = {f.kind: f for f in inventory.found}
    # An index that is not a RangeIndex is written (channel names) and comes back as the first column.
    epochs = read(one["std_noisy_epochs"])
    assert epochs.columns[0] == "Unnamed: 0" and list(epochs["Unnamed: 0"]) == ["MEG0111", "MEG0112"]
    pd.testing.assert_frame_equal(read(one["std_per_channel"]), plain)
    assert read(one["std_per_channel"], columns=["Name"], rows=1)["Name"].tolist() == ["MEG0111"]
    assert read(one["std_per_channel"], dtype=str)["STD all"].tolist() == ["1e-12", "3.5e-13"]
    assert read(one["simple_metrics"]) == {"a": [1, 2.5]}
    assert read(one["recording_info"])["ch_names"] == ["MEG0111", "MEG0112", "EEG001"]
    assert read(one["progress"]) == [{"recording": "r", "status": "ok"}]
    assert read(one["subject_report"]) == "<html></html>"


# --------------------------------------------------------------------------- #
# Atomic
# --------------------------------------------------------------------------- #
def _leftovers(folder: Path):
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("."))


def test_a_write_leaves_no_temporary_file(tmp_path):
    analysis = _analysis(tmp_path / "M")
    path = write(analysis, "profile_manifest", {"a": 1})
    assert _leftovers(path.parent) == []
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}


def test_a_write_that_fails_keeps_the_old_file_and_leaves_nothing(tmp_path):
    analysis = _analysis(tmp_path / "M")
    rec = recording_from_raw(RAW, "meg")
    _, plain = _tables()
    path = write(analysis, "std_per_channel", plain, recording=rec)
    before = path.read_bytes()

    class Broken(pd.DataFrame):
        def to_csv(self, target, *args, **kwargs):
            Path(target).write_text("half a tab", encoding="utf-8")  # a partial file, then a crash
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        write(analysis, "std_per_channel", Broken(plain), recording=rec)
    assert path.read_bytes() == before
    assert _leftovers(path.parent) == []
    with pytest.raises(TypeError):
        write(analysis, "simple_metrics", {"not json": object()}, recording=rec)
    assert _leftovers(path.parent) == []


def test_a_file_another_program_holds_is_retried_then_named(tmp_path, monkeypatch):
    analysis = _analysis(tmp_path / "M")
    real = os.replace
    calls = []

    def busy_twice(a, b):
        calls.append(b)
        if len(calls) <= 2:
            raise PermissionError(13, "in use")
        return real(a, b)

    monkeypatch.setattr(F, "_REPLACE_WAIT", 0.0)
    monkeypatch.setattr(F.os, "replace", busy_twice)
    path = write(analysis, "profile_manifest", {"a": 1})
    assert len(calls) == 3 and json.loads(path.read_text(encoding="utf-8")) == {"a": 1}

    monkeypatch.setattr(F.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError(13, "in use")))
    with pytest.raises(PermissionError, match="could not write .*profile_manifest.json: another program"):
        write(analysis, "profile_manifest", {"a": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}
    assert _leftovers(path.parent) == []


def test_a_long_windows_path_gets_the_extended_prefix():
    long_path = "C:\\Users\\someone\\" + "x" * 250 + "\\file.tsv"
    assert F.os_path(long_path, windows=True) == "\\\\?\\" + long_path
    unc = "\\\\server\\share\\" + "y" * 250
    assert F.os_path(unc, windows=True) == "\\\\?\\UNC\\server\\share\\" + "y" * 250
    assert F.os_path("C:\\short\\file.tsv", windows=True) == "C:\\short\\file.tsv"
    assert F.os_path("/" + "z" * 300, windows=False) == "/" + "z" * 300


def test_write_refuses_a_kind_no_version_writes_any_more(tmp_path):
    with pytest.raises(ValueError, match="not written since MEEGqc 0.9.5"):
        write(_analysis(tmp_path / "M"), "ptp_auto_annotations", pd.DataFrame(),
              recording=recording_from_raw(RAW, "meg"), ch="Mag")


def test_the_bids_layout_refuses_to_write_what_it_does_not_write(tmp_path):
    from meg_qc.outputs import NotInLayout

    analysis = _analysis(tmp_path / "M", layout="bids", external_root=tmp_path)
    with pytest.raises(NotInLayout, match="no description into an external output folder"):
        write(analysis, "external_root_description", {"Name": "x"})
    with pytest.raises(ValueError, match="not written since MEEGqc 0.9.5"):
        write(analysis, "ptp_auto_annotations", pd.DataFrame(), recording=recording_from_raw(RAW, "meg"), ch="Mag")
    assert not (tmp_path / "M").exists() and not (tmp_path / "dataset_description.json").exists()


# --------------------------------------------------------------------------- #
# Scanning and selecting
# --------------------------------------------------------------------------- #
def _touch(root: Path, rel: str) -> Path:
    path = root.joinpath(*rel.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


STEM = "sub-009_ses-1_task-deduction_run-1"


def test_a_scan_skips_temporary_files_other_profiles_and_system_files(tmp_path, monkeypatch):
    root = tmp_path / "MEEGqc"
    kept = [f"calculation/sub-009/ses-1/meg/{STEM}_desc-STDs_meg.tsv", ".progress/sub-009.jsonl",
            "dataset_description.json"]
    for rel in kept + [".tmp/sub-009/x_meg_CROPPED.fif", "temp/old.fif", ".DS_Store",
                       "calculation/sub-009/._ses-1", f"calculation/sub-009/ses-1/meg/.{STEM}_desc-STDs_meg.tsv.1.2.tmp",
                       f"profiles/p1/calculation/sub-009/ses-1/meg/{STEM}_desc-PSDs_meg.tsv",
                       "calculation/sub-009/notes.txt"]:
        _touch(root, rel)
    listed = []
    real_scandir = F.os.scandir

    def recording_scandir(folder):
        listed.append(Path(folder))
        return real_scandir(folder)

    monkeypatch.setattr(F.os, "scandir", recording_scandir)
    inventory = scan(_analysis(root))
    assert sorted(f.relpath for f in inventory.found) == sorted(kept)
    assert inventory.unknown == ("calculation/sub-009/notes.txt",)
    # The folders of other analyses (profiles) and of temporary files are not even listed.
    assert not any(part in ("profiles", ".tmp", "temp") for folder in listed for part in folder.parts)
    # In a profile, its own folder is scanned (and nothing above it but the descriptions).
    profile = root / "profiles" / "p1"
    inventory = scan(_analysis(profile, holder=root, profile="p1"))
    assert [f.relpath for f in inventory.found] == ["../../dataset_description.json",
                                                    f"calculation/sub-009/ses-1/meg/{STEM}_desc-PSDs_meg.tsv"]
    assert inventory.found[0].kind == "holder_description"


def test_reports_apart_from_the_calculation_read_both_folders(tmp_path):
    """Scenario C: the calculation in the dataset, the reports elsewhere."""
    source = tmp_path / "ds" / "derivatives" / "MEEGqc"
    root = tmp_path / "out" / "ds" / "derivatives" / "MEEGqc"
    _touch(source, f"calculation/sub-009/ses-1/meg/{STEM}_desc-STDs_meg.tsv")
    _touch(source, "dataset_description.json")
    _touch(root, "reports/desc-datasetReport_meg.html")
    _touch(root, "dataset_description.json")
    _touch(root.parent.parent, "dataset_description.json")
    analysis = Analysis(root=root, source=source, dataset=tmp_path / "ds", external_root=root.parent.parent)
    inventory = scan(analysis)
    paths = {(f.kind, f.path) for f in inventory.found}
    assert ("std_per_channel", source / "calculation" / "sub-009" / "ses-1" / "meg"
            / f"{STEM}_desc-STDs_meg.tsv") in paths
    assert ("dataset_qa_report", root / "reports" / "desc-datasetReport_meg.html") in paths
    # Each folder's own description, not one the duplicate of the other.
    assert ("description", source / "dataset_description.json") in paths
    assert ("description", root / "dataset_description.json") in paths
    assert ("external_root_description", root.parent.parent / "dataset_description.json") in paths
    assert inventory.duplicates == ()


def test_paths_are_spelled_from_the_folder_given(tmp_path):
    """Through a link, a found path keeps the caller's spelling
    (CROSS_PLATFORM_RULES 1.5)."""
    real = tmp_path / "real"
    _touch(real, f"calculation/sub-009/ses-1/meg/{STEM}_desc-STDs_meg.tsv")
    link = tmp_path / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links need a privilege on Windows (CROSS_PLATFORM_RULES 2.2)")
    found = scan(_analysis(link)).found
    assert len(found) == 1 and found[0].path.parts[: len(link.parts)] == link.parts


def test_select_by_kind_recording_subject_and_values(tmp_path):
    root = tmp_path / "MEEGqc"
    for rel in (f"calculation/sub-009/ses-1/meg/{STEM}_desc-ECGchannel_meg.tsv",
                f"calculation/sub-009/ses-1/meg/{STEM}_desc-ECGchannelmegnet_meg.tsv",
                f"calculation/sub-009/ses-1/meg/{STEM}_desc-PSDwavesMag_meg.tsv",
                f"calculation/sub-009/ses-1/meg/{STEM}_desc-PSDwavesGrad_meg.tsv",
                "calculation/sub-012/ses-1/meg/sub-012_ses-1_task-deduction_run-1_desc-PSDwavesMag_meg.tsv",
                "reports/sub-009/meg/sub-009_desc-subjectReport_meg.html",
                "summary_reports/group_metrics/meg/desc-GlobalQualityIndexAttempt1_meg.tsv",
                "summary_reports/group_metrics/meg/desc-GlobalQualityIndexAttempt2_meg.tsv"):
        _touch(root, rel)
    analysis = _analysis(root)
    inventory = scan(analysis)
    rec = recording_from_raw(f"{STEM}_meg.fif", "meg")
    assert [f.param("source") for f in select(inventory, "ecg_reference", recording=rec)] == ["", "megnet"]
    assert [f.param("source") for f in select(inventory, "ecg_reference", source="")] == [""]
    assert len(select(inventory, "psd_waves", ch="Mag")) == 2
    assert len(select(inventory, "psd_waves", subject="009")) == 2
    assert len(select(inventory, subject="009")) == 5  # four calculation files and the report
    assert select(inventory, "head_motion") == []
    assert find_one(analysis, "gqi_table", attempt=2).relpath.endswith("Attempt2_meg.tsv")
    assert find_one(analysis, "muscle") is None
    with pytest.raises(LookupError, match="2 files of gqi_table match"):
        find_one(analysis, "gqi_table")
    assert len(find(analysis, "psd_waves")) == 3


def test_next_attempt(tmp_path):
    analysis = _analysis(tmp_path / "M")
    assert next_attempt(analysis) == 1
    for name in ("global_quality_index_1", "global_quality_index_10", "global_quality_index_2",
                 "global_quality_index_x", "group_metrics"):
        (tmp_path / "M" / "summary_reports" / name).mkdir(parents=True)
    assert next_attempt(analysis) == 11


def test_path_for_names_the_folder_a_description_belongs_to(tmp_path):
    analysis = _analysis(tmp_path / "MEEGqc")
    with pytest.raises(ValueError, match="is not a profile"):
        path_for(analysis, "holder_description")
    with pytest.raises(ValueError, match="has no external BIDS-style output folder"):
        path_for(analysis, "external_root_description")
    with pytest.raises(ValueError, match="named after a recording"):
        path_for(analysis, "std_per_channel")


# --------------------------------------------------------------------------- #
# The analysis folder
# --------------------------------------------------------------------------- #
def _dataset(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "dataset_description.json").write_text('{"Name": "d", "BIDSVersion": "1.8.0"}', encoding="utf-8")
    return path


@pytest.mark.parametrize("mode, profile", [("non-profile", None), ("new-profile", "p1")])
@pytest.mark.parametrize("output, layout", [(None, "bids"), ("out", "bids"), ("out", "literal")])
def test_analysis_for_follows_resolve_analysis_root(tmp_path, mode, profile, output, layout):
    ds = _dataset(tmp_path / "ds")
    out = str(tmp_path / output) if output else None
    analysis = analysis_for(ds, out, layout, mode, profile, create=True)
    *_, megqc_root, resolved, _segments = location.resolve_analysis_root(
        str(ds), out, mode, profile, create_if_missing=True, output_layout=layout)
    assert analysis.root == Path(megqc_root) and analysis.profile == resolved
    assert (analysis.holder is not None) == (profile is not None)
    if profile:
        assert analysis.holder / "profiles" / profile == analysis.root
    assert (analysis.external_root is not None) == (output is not None and layout == "bids")
    if analysis.external_root is not None:
        assert analysis.external_root == tmp_path / "out" / "ds"
    # With an output folder and no calculation there, the calculation is the dataset's own.
    if output:
        assert analysis.source == ds.joinpath("derivatives", "MEEGqc", *(["profiles", profile] if profile else []))
        (analysis.root / "calculation").mkdir(parents=True)
        assert analysis_for(ds, out, layout, mode, profile).source == analysis.root
    else:
        assert analysis.source == analysis.root


@pytest.mark.parametrize("layout", ["bids", "literal"])
def test_a_calculation_reads_only_its_own_folder(tmp_path, layout):
    """The reports read the dataset's own calculation when an output folder
    holds none (D4); a calculation writing into that output folder must not:
    what it computed before and its settings snapshots are its own."""
    ds = _dataset(tmp_path / "ds")
    (ds / "derivatives" / "MEEGqc" / "calculation").mkdir(parents=True)
    out = tmp_path / "out"
    reports = analysis_for(ds, out, layout, create=True)
    calculation = analysis_for(ds, out, layout, create=True, calculation=True)
    assert reports.source == ds / "derivatives" / "MEEGqc"
    assert calculation.source == calculation.root == reports.root


def test_an_analysis_travels_to_a_worker():
    import pickle

    analysis = Analysis(root=Path("/a/M"), source=Path("/a/M"), dataset=Path("/a"), profile="p")
    assert pickle.loads(pickle.dumps(analysis)) == analysis


def test_beside_names_another_kind_of_the_same_recording(tmp_path):
    """A per-channel table's reference table, in the same folder, whichever
    form the folder has (its Found as a scan would make it); nothing for a
    file that is no recording's output."""
    from meg_qc.outputs import beside
    root = tmp_path / "MEEGqc"
    folder = root / "calculation" / "meg" / "sub-01" / "ses-02"
    table = folder / "sub-01_ses-02_task-rest_run-01_desc-ECGsmegnet_meg.tsv"
    older = root / "calculation" / "meg" / "sub-02" / "sub-02_ses-02_task-rest_desc-STDs_meg.tsv"   # 1.0.8
    group = root / "summary_reports" / "group_metrics" / "meg" / "desc-GlobalQualityIndexAttempt1_meg.tsv"
    for path in (table, older, group):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("a\n1\n")
    inventory = scan(Analysis(root=root, source=root, dataset=tmp_path))
    found = {f.path.name: f for f in inventory.found}
    reference = beside(found[table.name], "ecg_reference", source="megnet")
    assert reference.path == folder / "sub-01_ses-02_task-rest_run-01_desc-ECGchannelmegnet_meg.tsv"
    assert (reference.kind, reference.params, reference.recording) == (
        "ecg_reference", (("source", "megnet"),), found[table.name].recording)
    assert reference.relpath == "calculation/meg/sub-01/ses-02/" + reference.path.name
    assert reference.variant == "1.1.1"
    eog = beside(found[table.name], "eog_reference", source="")
    assert eog.path == folder / "sub-01_ses-02_task-rest_run-01_desc-EOGchannel_meg.tsv"
    info = beside(found[older.name], "recording_info")
    assert info.path == older.with_name("sub-02_ses-02_task-rest_desc-RawInfo_meg.fif") and info.variant == "1.0.8"
    assert beside(found[group.name], "ecg_reference", source="") is None   # no recording's output
    # Beside a name released versions wrote (0.9.0 to 1.0.7): today's name, of today's form.
    old = root / "calculation" / "meg" / "sub-03" / "sub-03_task-rest_desc-Noisy_epochs_on_std_base_mag_meg.tsv"
    old.parent.mkdir(parents=True)
    old.write_text("a\n1\n")
    (released,) = [f for f in scan(Analysis(root=root, source=root, dataset=tmp_path)).found
                   if f.path == old]
    assert released.variant == "0.9.0"
    channel = beside(released, "ecg_reference", source="")
    assert channel.path.name == "sub-03_task-rest_desc-ECGchannel_meg.tsv" and channel.variant == "1.1.1"
    with pytest.raises(ValueError):
        beside(found[table.name], "gqi_table", attempt=1, modality="meg")


def test_beside_a_split_recording_s_file_of_1_2_0_and_today_s(tmp_path):
    """1.2.0 named a split recording's files with split-01: the other file
    beside one is that version's name (what it wrote there, read), and what
    is written beside it today gets today's name, without split; in today's
    form both are today's names, the subject first."""
    from meg_qc.outputs import beside, write_beside
    root = tmp_path / "MEEGqc"
    old = root / "calculation" / "meg" / "sub-05" / "ses-1" / "sub-05_ses-1_task-rest_split-01_desc-ECGs_meg.tsv"
    today = root / "calculation" / "sub-06" / "ses-1" / "meg" / "sub-06_ses-1_task-rest_desc-ECGs_meg.tsv"
    for path in (old, today):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("a\n1\n")
    found = {f.path: f for f in scan(Analysis(root=root, source=root, dataset=tmp_path)).found}
    assert found[old].recording == recording_from_raw("sub-05_ses-1_task-rest_split-02_meg.fif")
    assert (found[old].variant, found[today].variant) == ("1.1.1", K.CURRENT)
    channel = beside(found[old], "ecg_reference", source="")
    assert channel.path == old.with_name("sub-05_ses-1_task-rest_split-01_desc-ECGchannel_meg.tsv")
    assert (channel.variant, channel.recording) == ("1.1.1", found[old].recording)
    summary = pd.DataFrame({"name": ["MEG0111"]})
    assert write_beside(found[old], "channel_summary", summary) == \
        old.with_name("sub-05_ses-1_task-rest_desc-ChannelSummary_meg.tsv")
    assert beside(found[today], "ecg_reference", source="").path == \
        today.with_name("sub-06_ses-1_task-rest_desc-ECGchannel_meg.tsv")
    assert write_beside(found[today], "channel_summary", summary) == \
        today.with_name("sub-06_ses-1_task-rest_desc-ChannelSummary_meg.tsv")


def test_found_for_is_what_a_reader_reads_back(tmp_path):
    """The Found of a file this run wrote, without a scan: the same as the
    scan's afterwards, and read through it gives what was written."""
    from meg_qc.outputs import found_for, read
    root = tmp_path / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path)
    recording = recording_from_raw("sub-01_ses-1_task-rest_meg.fif")
    write(analysis, "gqi_recording", {"GQI": 81.5}, recording=recording, attempt=3)
    made = found_for(analysis, "gqi_recording", recording, attempt=3)
    (scanned,) = select(scan(analysis), "gqi_recording")
    assert made == scanned
    assert read(made) == {"GQI": 81.5}


def test_the_gqi_of_an_analysis_is_one_folders(tmp_path):
    """Reports apart from the calculation: the analysis folder's own GQI when
    it holds one, else the one beside the calculation, never both."""
    from meg_qc.outputs import gqi_of
    root, source = tmp_path / "out" / "MEEGqc", tmp_path / "ds" / "derivatives" / "MEEGqc"
    analysis = Analysis(root=root, source=source, dataset=tmp_path / "ds")
    for base in (source, root):
        table = base / "summary_reports" / "group_metrics" / "meg" / "desc-GlobalQualityIndexAttempt1_meg.tsv"
        settings = base / "summary_reports" / "config" / "desc-GlobalQualityIndexAttempt1_settings.ini"
        for path in (table, settings):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x\n")
        folder, tables, configs = gqi_of(analysis, scan(analysis))
        assert folder == base
        assert [f.path for f in tables] == [table] and [f.path for f in configs] == [settings]


def test_newest_first_by_the_stamp_not_the_clock(tmp_path):
    from meg_qc.outputs import newest_first
    config = tmp_path / "config"
    config.mkdir()
    stamps = ("Date20261124Time180000", "Date20261101Time090000", "Date20261124Time175959")
    for i, stamp in enumerate(stamps):
        path = config / f"desc-UsedSettings{stamp}_settings.ini"
        path.write_text("")
        os.utime(path, (10 - i, 10 - i))   # the newest name modified first
    found = newest_first(find(_analysis(tmp_path), "used_settings"))
    assert [f.param("stamp") for f in found] == sorted(stamps, reverse=True)


def test_a_table_is_read_whole_and_verbatim_when_asked(tmp_path):
    """A column's type does not depend on where pandas cuts a long file
    (low_memory parses it in pieces: numbers in one, text in another), and
    verbatim gives every cell as written, the way csv.DictReader did."""
    from meg_qc.outputs import Found
    path = tmp_path / "sub-01_task-rest_desc-STDs_meg.tsv"
    columns = {f"c{i}": np.arange(20000) for i in range(64)}
    columns["c0"] = [str(i) for i in range(19999)] + ["text"]
    pd.DataFrame(columns).to_csv(path, sep="\t", index=False)
    found = Found("std_per_channel", path, path.name, None, (), "meegqc", "1.1.1")
    assert {type(v) for v in read(found)["c0"]} == {str}
    small = tmp_path / "sub-01_task-rest_desc-ECGchannel_meg.tsv"
    small.write_text("ECG\tsignal_source\tsignal_source_label\tn_events\n0.1\tNone\t\t16.0\n0.2\tn/a\t\t\n")
    ref = Found("ecg_reference", small, small.name, None, (("source", ""),), "meegqc", "1.1.1")
    assert read(ref, verbatim=True).to_dict("records") == [
        {"ECG": "0.1", "signal_source": "None", "signal_source_label": "", "n_events": "16.0"},
        {"ECG": "0.2", "signal_source": "n/a", "signal_source_label": "", "n_events": ""}]
    from meg_qc.plotting.reference_sources import first_row
    assert first_row(ref) == {"ECG": "0.1", "signal_source": "None", "signal_source_label": "",
                              "n_events": "16.0"}
    assert first_row(Found("ecg_reference", tmp_path / "gone.tsv", "gone.tsv", None, (), "meegqc", "1.1.1")) == {}


def test_an_appended_file_a_kill_tore_is_read_as_far_as_it_goes(tmp_path, found_file):
    """The progress records and the recordings' logs are appended to by
    processes that can be killed mid-line. Read as ``appended``, a torn
    JSON line is skipped and a torn character replaced; read as any other
    output, the torn line is an error and the text another encoding."""
    progress = tmp_path / ".progress" / "sub-01.jsonl"
    progress.parent.mkdir()
    progress.write_text('{"recording": "a", "status": "ok"}\n{"recording": "b", "sta\n'
                        '{"recording": "c", "status": "ok"}\n', encoding="utf-8")
    found = found_file(progress, "progress", subject="01")
    assert [e["recording"] for e in read(found, appended=True)] == ["a", "c"]
    with pytest.raises(ValueError):
        read(found)
    log = tmp_path / "logs" / "run" / "sub-01_task-rest_meg.log"
    log.parent.mkdir(parents=True)
    log.write_bytes("Gemessen: 5 µV\n".encode("utf-8") + "Fehler: ü".encode("utf-8")[:-1])
    found = found_file(log, "recording_log", run_log="run")
    assert read(found, appended=True) == "Gemessen: 5 µV\nFehler: �"
    assert "Gemessen: 5 µV" not in read(found), "without appended the file is not read as UTF-8"


def test_only_a_table_has_a_header_or_pieces(tmp_path):
    from meg_qc.outputs import header, read_pieces
    analysis = _analysis(tmp_path / "M")
    write(analysis, "simple_metrics", {"STD": {}}, recording=recording_from_raw("sub-01_task-x_meg.fif"))
    (found,) = select(scan(analysis), "simple_metrics")
    for reader in (header, lambda f: read_pieces(f, None, 10)):
        with pytest.raises(ValueError, match=f"^simple_metrics is not a table: {found.relpath}$"):
            reader(found)
