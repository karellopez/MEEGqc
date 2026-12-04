"""The files a BIDS rule defines, in the BIDS layout (MEEGQC_NEXT_ROUND_PLAN
2.4b, meg_qc.bids_files): each written from a recording's MEEGqc tables
(tests/fixtures/recording_tables.py) holds what its rule requires
(tests/fixtures/bids_rules.py) and the tables' values, read back through
meg_qc.outputs (the round trip); MNE-BIDS finds the channels, events and
physio files and reads the events as annotations; the MEEGqc layout writes
none of them. On real recordings: tests/realdata/test_bids_layout.py.
"""
from __future__ import annotations

import gzip
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from meg_qc import bids_files as B
from meg_qc.outputs import Analysis, found_for, read, recording_from_raw, scan

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rules = _load("bids_rules", REPO / "tests" / "fixtures" / "bids_rules.py")
tables = _load("recording_tables", REPO / "tests" / "fixtures" / "recording_tables.py")

REC = recording_from_raw("sub-009_ses-1_task-deduction_run-1_meg.fif")
EEG = recording_from_raw("sub-01_task-action_eeg.set")
COMPUTED = B.Computed(crop_tmin=0.0, muscle_threshold=tables.THRESHOLD, muscle_min_length_good=tables.MIN_LENGTH_GOOD)


def _analysis(tmp_path, layout="bids"):
    root = tmp_path / "MEEGqc"
    return Analysis(root=root, source=root, dataset=tmp_path, layout=layout)


def _written(tmp_path, recording=REC, computed=COMPUTED, layout="bids", **options):
    analysis = _analysis(tmp_path, layout)
    founds = tables.write_recording(analysis, recording, **options)
    return analysis, founds, B.write_files(analysis, founds, computed, log=lambda line: None)


def _found(analysis, kind, recording=REC, **params):
    return found_for(analysis, kind, recording, **params)


def _table(analysis, kind, recording=REC, **params):
    return read(_found(analysis, kind, recording, **params), verbatim=True)


def test_every_file_of_a_recording_is_written_where_the_bids_layout_puts_it_and_follows_its_rule(tmp_path):
    analysis, _founds, written = _written(tmp_path, digitization=True)
    calculation = analysis.root / "calculation"
    names = sorted(Path(p).relative_to(calculation).as_posix() for p in written)
    stem = REC.stem
    assert names == sorted([
        f"sub-009/ses-1/meg/{stem}_desc-meegqc_channels.tsv", f"sub-009/ses-1/meg/{stem}_desc-meegqc_channels.json",
        f"sub-009/ses-1/meg/{stem}_desc-meegqc_events.tsv", f"sub-009/ses-1/meg/{stem}_desc-meegqc_events.json",
        f"sub-009/ses-1/meg/{stem}_desc-meegqc_coordsystem.json", f"sub-009/ses-1/meg/{stem}_desc-meegqc_headshape.pos",
        f"sub-009/ses-1/meg/{stem}_recording-megnet_physio.tsv.gz",
        f"sub-009/ses-1/meg/{stem}_recording-megnet_physio.json",
        "sub-009/ses-1/motion/sub-009_ses-1_task-deduction_tracksys-chpi_run-1_motion.tsv",
        "sub-009/ses-1/motion/sub-009_ses-1_task-deduction_tracksys-chpi_run-1_motion.json",
        "sub-009/ses-1/motion/sub-009_ses-1_task-deduction_tracksys-chpi_run-1_channels.tsv",
        "sub-009/ses-1/motion/sub-009_ses-1_task-deduction_tracksys-chpi_run-1_channels.json"])
    for rel in names:
        rule = rules._rule_of(rel)
        if rel.endswith(("_headshape.pos", "_coordsystem.json")):
            # BIDS's head shape rule allows no task and its coordinate system
            # rule no run: this recording's are outside them (.bidsignore
            # lists them), and hold what MEEGqc writes.
            assert rule is None
            rule = ("meg", rel.rsplit("_", 1)[1].split(".", 1)[0])
        assert rule is not None, rel
        assert rules.bids_file_problems(calculation, rel, rule) == [], rel
    # Every one read back as its kind.
    kinds = {f.kind for f in scan(analysis).found if f.kind.startswith("bids_")}
    assert kinds == set(B.K.BIDS_FILES)


def test_the_channels_hold_the_tables_values(tmp_path):
    analysis, _founds, _written_ = _written(tmp_path)
    channels = _table(analysis, "bids_channels")
    sidecar = read(_found(analysis, "bids_channels_sidecar"))
    assert list(channels.columns) == list(B.CHANNEL_COLUMNS)
    std, ptp = _table(analysis, "std_per_channel"), _table(analysis, "ptp_per_channel")
    summary, ecg = _table(analysis, "channel_summary"), _table(analysis, "ecg_per_channel", source="")
    assert list(channels["name"]) == list(std["Name"])
    # The values are the tables' text, cell for cell.
    assert list(channels["std"]) == list(std["STD all"]) and list(channels["ptp"]) == list(ptp["PtP all"])
    for column in ("std_noisy_epochs_percent", "mains_ratio", "mains_harmonics_ratio"):
        assert list(channels[column]) == list(summary[column]), column
    assert list(channels["ecg_corr_coeff"]) == list(ecg["ecg_corr_coeff"])
    assert set(channels["status"]) == {"n/a"} and set(channels["status_description"]) == {"n/a"}
    # The flags are SimpleMetrics' noisy and flat channels of each type.
    metrics = read(_found(analysis, "simple_metrics"))
    flags = dict(zip(channels["name"], channels["meegqc_std_flag"]))
    for ch_type, content in metrics["STD"]["STD_all_time_series"].items():
        if content:
            for name in content["details"]["noisy_ch"]:
                assert flags.pop(name) == "noisy"
            for name in content["details"]["flat_ch"]:
                assert flags.pop(name) == "flat"
    assert set(flags.values()) == {"normal"}
    assert set(channels["meegqc_ptp_flag"]) == {"normal"}
    assert list(channels["type"]) == ["MEGMAG", "MEGGRADPLANAR", "MEGGRADPLANAR"] * 2
    assert list(channels["units"]) == ["T", "T/m", "T/m"] * 2
    assert set(sidecar["meegqc_std_flag"]["Levels"]) == {"noisy", "flat", "normal"}
    assert "desc-Sensors, desc-STDs, desc-PtPsManual, desc-ChannelSummary, desc-ECGs" in sidecar["Description"]
    assert "Sources" not in sidecar  # schema 1.11.1's format for it refuses BIDS URIs (bids_files._made_from)
    # Read through meg_qc.outputs, a missing value is missing.
    assert read(_found(analysis, "bids_channels"))["eog_corr_coeff"].notna().all()


@pytest.mark.parametrize("meegqc_type, system, coil, expected", [
    ("mag", "TRIUX", "FIFFV_COIL_VV_MAG_T3", "MEGMAG"),
    ("grad", "TRIUX", "FIFFV_COIL_VV_PLANAR_T1", "MEGGRADPLANAR"),
    # MEEGqc reads a CTF axial gradiometer as grad and its coil type is gone.
    ("grad", "CTF", None, "MEGGRADAXIAL"),
    ("grad", "CTF", "FIFFV_COIL_NONE", "MEGGRADAXIAL"),
    # MNE types a KIT sensor as mag; its coil is an axial gradiometer.
    ("mag", "OTHER", "FIFFV_COIL_KIT_GRAD", "MEGGRADAXIAL"),
    ("eeg", "EEG", "FIFFV_COIL_EEG", "EEG"),
    ("eeg", "TRIUX", "FIFFV_COIL_EEG_BIPOLAR", "EEG"),
])
def test_bids_channel_types(meegqc_type, system, coil, expected):
    from mne.io.constants import FIFF
    assert B.bids_channel_type(meegqc_type, system, int(getattr(FIFF, coil)) if coil else None) == expected
    assert B.UNITS[expected] in ("T", "T/m", "V")


def test_the_events_hold_the_references_and_muscle_tables_events(tmp_path):
    analysis, _founds, _written_ = _written(tmp_path, megnet=False)
    events = read(_found(analysis, "bids_events"))
    sidecar = read(_found(analysis, "bids_events_sidecar"))
    ecg = read(_found(analysis, "ecg_reference", source=""))
    eog = read(_found(analysis, "eog_reference", source=""))
    beats = events[events["trial_type"] == "heartbeat"]
    assert np.array_equal(beats["onset"].to_numpy(), ecg["event_indexes"].dropna().to_numpy() / ecg["fs"][0])
    assert set(beats["duration"]) == {0.0} and set(beats["reference_channel"]) == {"ECG062"}
    assert set(beats["signal_source"]) == {"recorded"}
    blinks = events[events["trial_type"] == "blink"]
    assert np.array_equal(blinks["onset"].to_numpy(), eog["event_indexes"].dropna().to_numpy() / eog["fs"][0])
    # Muscle: one row per MEEGqc muscle event, its peak and z-score the
    # table's, its span where the z-scores are above the threshold.
    muscle = read(_found(analysis, "muscle"))
    bursts = events[events["trial_type"] == "BAD_muscle"]
    assert list(bursts["peak_time"]) == list(muscle["high_scores_muscle_times"].dropna())
    assert list(bursts["zscore"]) == list(muscle["high_scores_muscle"].dropna())
    times, scores = muscle["data_times"].to_numpy(), muscle["scores_muscle"].to_numpy()
    for row in bursts.itertuples():
        assert row.onset <= row.peak_time <= row.onset + row.duration
        # The span's samples (its end is the first sample after it, to the nanosecond).
        half = 0.5 / tables.MUSCLE_SFREQ
        inside = (times > row.onset - half) & (times < row.onset + row.duration - half)
        assert (scores[inside] > tables.THRESHOLD).all()
        assert scores[np.searchsorted(times, row.onset) - 1] <= tables.THRESHOLD
    assert list(events["onset"]) == sorted(events["onset"])
    assert set(sidecar["trial_type"]["Levels"]) == {"heartbeat", "blink", "BAD_muscle"}
    assert "mag channels" in sidecar["trial_type"]["Levels"]["BAD_muscle"]
    assert sidecar["onset"]["Units"] == "s"


def test_muscle_spans_are_mne_s_bad_muscle(tmp_path):
    """The spans MNE's annotate_muscle_zscore marks from the same z-scores:
    above the threshold, gaps shorter than min_length_good joined."""
    import mne
    from mne.preprocessing.artifact_detection import _annotations_from_mask
    from scipy.ndimage import label

    sfreq, threshold, min_good = 250.0, 4.0, 0.2
    rng = np.random.default_rng(3)
    scores = np.abs(rng.normal(size=5000)) * 3
    times = np.arange(scores.size) / sfreq
    mask = scores > threshold
    comps, count = label(mask == 0)
    for com in range(1, count + 1):
        idx = np.nonzero(comps == com)[0]
        if len(idx) < min_good * sfreq:
            mask[idx] = True
    mne_spans = _annotations_from_mask(times, mask, "BAD_muscle")
    first, stop = B.muscle_spans(times, scores, threshold, min_good)
    assert np.allclose(times[first], mne_spans.onset)
    assert np.allclose(times[np.minimum(stop, len(times) - 1)] - times[first], mne_spans.duration)
    assert isinstance(mne_spans, mne.Annotations)


def test_a_crop_s_start_moves_every_time_to_the_recording_s(tmp_path):
    start = round(2.5 * tables.SFREQ) / tables.SFREQ
    analysis, _founds, _written_ = _written(tmp_path, computed=replace(COMPUTED, crop_tmin=2.5))
    events = read(_found(analysis, "bids_events"))
    ecg = read(_found(analysis, "ecg_reference", source=""))
    beats = events[events["trial_type"] == "heartbeat"]["onset"].to_numpy()
    assert np.allclose(beats - start, ecg["event_indexes"].dropna().to_numpy() / tables.SFREQ, atol=1e-12)
    assert read(_found(analysis, "bids_physio_sidecar", source="megnet"))["StartTime"] == start
    motion = B.head_motion_of(_found(analysis, "bids_motion"), start)
    assert np.allclose(motion["t"], read(_found(analysis, "head_motion"))["t"], atol=1e-12)
    # On the recording's sample grid, as MNE's crop keeps the first sample at or after it.
    assert B.analyzed_start(1200.0, B.Computed(crop_tmin=2.0004)) == 2.0
    assert B.analyzed_start(1200.0, B.Computed(crop_tmin=2.0005)) == 2401 / 1200.0
    assert B.analyzed_start(1000.0, B.Computed()) == 0.0


def test_a_recording_whose_eog_carries_no_blinks_has_no_blink_events(tmp_path):
    analysis = _analysis(tmp_path)
    founds = tables.write_recording(analysis, REC, megnet=False)
    eog = read(_found(analysis, "eog_reference", source=""))
    eog["carries_blinks"] = [False] + [None] * (len(eog) - 1)
    from meg_qc.outputs import write
    write(analysis, "eog_reference", eog, recording=REC, source="")
    B.write_files(analysis, founds, COMPUTED, log=lambda line: None)
    assert "blink" not in set(read(_found(analysis, "bids_events"))["trial_type"])


def test_a_plugin_s_eye_movement_component_gives_saccades(tmp_path):
    """A plugin standing in for the EOG (its table is the main one) whose
    component is an eye movement, not a blink."""
    analysis = _analysis(tmp_path)
    founds = tables.write_recording(analysis, REC)
    from meg_qc.outputs import write
    main = read(_found(analysis, "eog_reference", source="megnet"))
    write(analysis, "eog_reference", main, recording=REC, source="")
    components = read(_found(analysis, "reference_components", metric="ECG", source="megnet"))
    components.loc[components["used_for"] == "EOG", "class"] = "saccade"
    write(analysis, "reference_components", components, recording=REC, metric="ECG", source="megnet")
    B.write_files(analysis, founds, COMPUTED, log=lambda line: None)
    events = read(_found(analysis, "bids_events"))
    assert "saccade" in set(events["trial_type"]) and "blink" not in set(events["trial_type"])
    assert set(events[events["trial_type"] == "saccade"]["signal_source"]) == {"megnet"}


def test_a_plugin_s_synthetic_signals_are_one_physio_file(tmp_path):
    analysis, _founds, _written_ = _written(tmp_path)
    found = _found(analysis, "bids_physio", source="megnet")
    sidecar = read(_found(analysis, "bids_physio_sidecar", source="megnet"))
    assert sidecar["Columns"] == ["cardiac", "eog"] and sidecar["SamplingFrequency"] == tables.SFREQ
    assert sidecar["StartTime"] == 0.0 and sidecar["PhysioType"] == "generic"
    physio = read(found, verbatim=True)
    ecg = _table(analysis, "ecg_reference", source="megnet")
    eog = _table(analysis, "eog_reference", source="megnet")
    assert list(physio["cardiac"]) == list(ecg["MEGnet_ECG"]) and list(physio["eog"]) == list(eog["MEGnet_EOG"])
    # No header row; equal content gives equal bytes (no time in the gzip header).
    raw = Path(found.path).read_bytes()
    assert raw[4:8] == b"\0\0\0\0", "no time in the gzip header (its MTIME field)"
    first = gzip.decompress(raw).split(b"\n", 1)[0]
    assert first.split(b"\t")[0] == ecg["MEGnet_ECG"][0].encode()
    from meg_qc.outputs.files import bids_table_bytes
    assert bids_table_bytes("bids_physio", read(found, verbatim=True)) == raw


def test_the_head_motion_is_the_motion_datatype_s_and_round_trips(tmp_path):
    analysis, _founds, _written_ = _written(tmp_path)
    found = _found(analysis, "bids_motion")
    head = read(_found(analysis, "head_motion"))
    # No header row: every cell of the first line is a number.
    first = Path(found.path).read_text(encoding="utf-8").split("\n", 1)[0].split("\t")
    assert all(float(cell) == float(cell) for cell in first)
    channels = read(_found(analysis, "bids_motion_channels"))
    assert list(channels.columns[:5]) == ["name", "component", "type", "tracked_point", "units"]
    assert list(channels["name"]) == list(read(found).columns)
    assert list(channels["type"]) == ["LATENCY"] + ["POS"] * 3 + ["ORNT"] * 4 + ["POS"] * 3
    sidecar = read(_found(analysis, "bids_motion_sidecar"))
    assert sidecar["TaskName"] == "deduction" and sidecar["SamplingFrequency"] == 1.0
    assert (sidecar["POSChannelCount"], sidecar["ORNTChannelCount"], sidecar["LATENCYChannelCount"]) == (6, 4, 1)
    back = B.head_motion_of(found)
    for column in ("t", "x", "y", "z", "origin_x", "origin_y", "origin_z"):
        assert np.array_equal(back[column].to_numpy(), head[column].to_numpy()), column
    for column in ("rot_x", "rot_y", "rot_z"):
        assert np.allclose(back[column], head[column], atol=1e-12, rtol=0), column
    quats = read(found)[["head_quat_x", "head_quat_y", "head_quat_z", "head_quat_w"]].to_numpy()
    assert np.allclose(np.linalg.norm(quats, axis=1), 1.0)
    # The MEEGqc table stays beside the recording's other results.
    assert Path(_found(analysis, "head_motion").path).parent.name == "meg"


def test_the_meegqc_layout_writes_none_of_them(tmp_path):
    analysis, _founds, written = _written(tmp_path, layout="meegqc")
    assert written == [] and not B.defined(analysis)
    assert not [p for p in analysis.root.rglob("*") if "meegqc_" in p.name or "physio" in p.name
                or "motion" in p.parent.name]


def test_an_eeg_recording_has_channels_and_events_and_no_motion(tmp_path):
    analysis, _founds, written = _written(tmp_path, recording=EEG, megnet=False, head=False, eeg=True)
    assert sorted(Path(p).name for p in written) == [
        "sub-01_task-action_desc-meegqc_channels.json", "sub-01_task-action_desc-meegqc_channels.tsv",
        "sub-01_task-action_desc-meegqc_events.json", "sub-01_task-action_desc-meegqc_events.tsv"]
    assert set(_table(analysis, "bids_channels", EEG)["type"]) == {"EEG"}
    assert set(_table(analysis, "bids_channels", EEG)["units"]) == {"V"}


def test_without_a_task_or_with_a_recording_entity_a_file_is_left_out_and_said(tmp_path):
    lines = []
    no_task = recording_from_raw("sub-02_run-1_meg.fif")
    analysis = _analysis(tmp_path)
    founds = tables.write_recording(analysis, no_task)
    assert B.write_files(analysis, founds, COMPUTED, log=lines.append) == []
    assert len(lines) == 1 and "has no task" in lines[0], "said once, not for every file"
    lines.clear()
    with_recording = recording_from_raw("sub-03_task-x_recording-b_meg.fif")
    founds = tables.write_recording(analysis, with_recording)
    written = B.write_files(analysis, founds, COMPUTED, log=lines.append)
    assert not [p for p in written if "physio" in Path(p).name] and written
    assert any("recording entity already" in line for line in lines)


def test_a_file_the_recording_no_longer_has_is_removed(tmp_path):
    analysis, founds, _written_ = _written(tmp_path)
    motion = Path(_found(analysis, "bids_motion").path)
    assert motion.is_file()
    Path(_found(analysis, "head_motion").path).unlink()
    founds = [f for f in founds if f.kind != "head_motion"]
    B.write_files(analysis, founds, COMPUTED, log=lambda line: None)
    assert not motion.exists() and not list(motion.parent.glob("*_channels.tsv"))


def test_mne_bids_finds_the_channels_events_and_physio_files_and_reads_the_events(tmp_path):
    """MNE-BIDS 0.20 (the dev extra) finds the files by their entities and
    turns the events into annotations, BAD_muscle spans left out of the
    data read with reject_by_annotation. It does not find the motion files
    (its find_matching_paths never returns a file carrying tracksys), so
    meg_qc.outputs reads those (test above)."""
    mne_bids = pytest.importorskip("mne_bids")
    import mne

    analysis, _founds, _written_ = _written(tmp_path)
    root = analysis.root / "calculation"
    found = mne_bids.find_matching_paths(root, descriptions="meegqc", extensions=".tsv")
    assert sorted(p.basename for p in found) == [f"{REC.stem}_desc-meegqc_channels.tsv",
                                                 f"{REC.stem}_desc-meegqc_events.tsv"]
    physio = mne_bids.find_matching_paths(root, recordings="megnet", suffixes="physio", extensions=".tsv.gz")
    assert [p.basename for p in physio] == [f"{REC.stem}_recording-megnet_physio.tsv.gz"]
    assert mne_bids.find_matching_paths(root, suffixes="motion") == []
    events = _found(analysis, "bids_events")
    kwargs = mne_bids.events_file_to_annotation_kwargs(events.path)
    table = read(events)
    assert np.allclose(kwargs["onset"], table["onset"]) and list(kwargs["description"]) == list(table["trial_type"])
    info = mne.create_info(["MEG0111"], tables.SFREQ, ["mag"])
    raw = mne.io.RawArray(np.zeros((1, int(tables.SFREQ * tables.SECONDS))), info, verbose=False)
    raw.set_annotations(mne.Annotations(kwargs["onset"], kwargs["duration"], kwargs["description"]))
    kept = raw.get_data(reject_by_annotation="omit").shape[1]
    bursts = table[table["trial_type"] == "BAD_muscle"].drop_duplicates("onset")
    assert len(bursts) and all(str(d).startswith("BAD_") for d in kwargs["description"] if "muscle" in str(d))
    assert kept == pytest.approx(raw.n_times - bursts["duration"].sum() * tables.SFREQ, abs=len(bursts) + 1)


# --------------------------------------------------------------------------- #
# M3.1c item 2: the tables of one row per sample are read in pieces
# --------------------------------------------------------------------------- #
def _columns_before(found, wanted):
    """B._columns before 3.1c: the table read whole."""
    import pandas as pd
    have = B.header(found)
    names = [c for c in wanted if c in have]
    return read(found, columns=names, verbatim=True) if names else pd.DataFrame()


def _physio_before(files):
    """B.physio's table before 3.1c: both references read whole as text,
    then one DataFrame."""
    import pandas as pd
    columns = {}
    for desc, name in (("ECGchannelmegnet", "cardiac"), ("EOGchannelmegnet", "eog")):
        signal = B.header(files[desc])[0]
        columns[name] = [B._text(v) for v in _columns_before(files[desc], (signal, "fs"))[signal]]
    return pd.DataFrame(columns, columns=list(columns))


@pytest.mark.parametrize("rows", [97, 4096], ids=["97 rows a piece", "4096 rows a piece"])
def test_the_files_made_from_tables_read_in_pieces_are_those_read_whole(tmp_path, monkeypatch, rows):
    """The references (20,000 rows each) and the muscle z-scores (5,000) read
    in pieces, a piece ending anywhere (97 rows: between two heartbeats, in
    a muscle burst): every file byte for byte what the tables read whole
    gave before 3.1c, and the physio file what its table read whole and
    written at once gave."""
    from meg_qc.outputs.files import bids_table_bytes
    from meg_qc.summaries import record_of
    whole_dir, pieces_dir = tmp_path / "whole", tmp_path / "pieces"
    with monkeypatch.context() as before:
        before.setattr(B, "_columns", _columns_before)
        before.setattr(B, "PIECE_ROWS", 10 ** 9)  # the physio file's rows in one piece
        _whole, founds, written_whole = _written(whole_dir)
    monkeypatch.setattr(B, "PIECE_ROWS", rows)
    pieces, _founds, written_pieces = _written(pieces_dir)
    assert len(written_pieces) == len(written_whole) == 10
    for one, other in zip(written_whole, written_pieces):
        assert Path(one).relative_to(whole_dir).as_posix() == Path(other).relative_to(pieces_dir).as_posix()
        assert Path(one).read_bytes() == Path(other).read_bytes(), Path(one).name
    physio = Path(_found(pieces, "bids_physio", source="megnet").path).read_bytes()
    assert physio == bids_table_bytes("bids_physio", _physio_before(record_of(founds).files))


def test_a_physio_file_holds_its_table_once_at_most(tmp_path, monkeypatch):
    """The physio file was made from both references read whole as text
    (1.2 million rows each for a 20-minute recording), their cells as Python
    strings, then a DataFrame, its text and its bytes: about 6.5 times its
    text at the highest, for its Python objects alone (tracemalloc). Read in
    pieces, its text is made into one buffer, then compressed once: about
    1.5 times its text before it is compressed (the buffer, one piece) and
    2.1 times while it is (the compressed file too). The text held twice
    fails: copied before it is compressed (2.1 times before), or kept while
    it is (3.1 times)."""
    import gzip
    import tracemalloc

    from meg_qc.outputs import write
    from meg_qc.outputs.files import bids_table_bytes
    monkeypatch.setattr(B, "PIECE_ROWS", 1000)
    analysis, n = _analysis(tmp_path), 60_000
    files = {}
    for kind, column, desc in (("ecg_reference", "MEGnet_ECG", "ECGchannelmegnet"),
                               ("eog_reference", "MEGnet_EOG", "EOGchannelmegnet")):
        table = tables._reference(column, np.arange(100, n - 100, 850), n, tables.SFREQ, "megnet")
        write(analysis, kind, table, recording=REC, source="megnet")
        files[desc] = _found(analysis, kind, source="megnet")
    compress, before = gzip.compress, []
    monkeypatch.setattr(gzip, "compress", lambda data, *a, **k: before.append(tracemalloc.get_traced_memory()[1])
                        or compress(data, *a, **k))
    tracemalloc.start()
    try:
        data = bids_table_bytes("bids_physio", B.physio(files, 0.0)["megnet"][0])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(before) == 1, "compressed once"
    text = gzip.decompress(data)
    assert text.count(b"\n") == n and data == bids_table_bytes("bids_physio", _physio_before(files))
    assert before[0] < 1.9 * len(text), f"{before[0] / len(text):.2f} times the text before it is compressed"
    assert peak < 2.75 * len(text), f"{peak / len(text):.2f} times the text"


def test_the_tables_of_one_row_per_sample_are_never_read_whole(tmp_path, monkeypatch):
    """pandas reads every cell of a table read whole before it keeps the
    columns asked for (about 0.5 GB for a 20-minute recording's reference
    table, a cost tracemalloc does not see): the references and the muscle
    z-scores are read in pieces only."""
    whole, pieces = [], []
    read_whole, read_in_pieces = B.read, B.read_pieces
    monkeypatch.setattr(B, "read", lambda found, **kw: whole.append(found.kind) or read_whole(found, **kw))
    monkeypatch.setattr(B, "read_pieces", lambda found, *a: pieces.append(found.kind) or read_in_pieces(found, *a))
    _analysis_, _founds, written = _written(tmp_path)
    assert len(written) == 10
    assert not {"ecg_reference", "eog_reference", "muscle"} & set(whole), whole
    assert {"ecg_reference", "eog_reference", "muscle"} <= set(pieces)
