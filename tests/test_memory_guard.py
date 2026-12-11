"""The memory guard: on by default, can be switched off, and how permissive it
is comes from named levels or three numbers, the same in the GUI and the CLI.

The laptop below is a 32 GB MacBook with 16 GB available: the old fixed
32 GB reserve left nothing there, so every request ran one recording at a
time. Its four recordings are EEG recordings whose data take 0.15 to 0.21 GB
in memory (ds_eeg_example_1's take 0.21 GB): what the guard sizes a recording
by since 3.4b (its data on disk counted 4 times, which a BrainVision header,
a split FIF or an EDF read at a faster rate made wrong).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pytest

import meg_qc.calculation.recording_size as rs
import meg_qc.calculation.resource_budget as rb

GB = 1024 ** 3
LAPTOP_TOTAL = 32 * GB
LAPTOP_AVAILABLE = 16 * GB
# Their data in memory, largest first.
RECORDINGS = {"a": int(0.21 * GB), "b": int(0.20 * GB),
              "c": int(0.17 * GB), "d": int(0.15 * GB)}


@pytest.fixture
def laptop(monkeypatch):
    """Pretend to be the 32 GB laptop, with the four recordings' sizes."""
    monkeypatch.setattr(rb, "memory_total_bytes", lambda: LAPTOP_TOTAL)
    monkeypatch.setattr(rb, "memory_available_bytes", lambda: LAPTOP_AVAILABLE)
    monkeypatch.setattr(rb, "memory_bytes", lambda p: RECORDINGS[p])
    return list(RECORDINGS)


# ── levels ───────────────────────────────────────────────────────────────

def test_levels_are_ordered_from_strict_to_permissive():
    assert list(rb.GUARD_LEVELS) == ["cautious", "balanced", "permissive"]
    assert rb.DEFAULT_GUARD_LEVEL == "balanced"
    c, b, p = (rb.GUARD_LEVELS[k] for k in rb.GUARD_LEVELS)
    assert c.mem_fraction < b.mem_fraction < p.mem_fraction
    assert c.reserve_share > b.reserve_share > p.reserve_share
    assert c.expansion >= b.expansion >= p.expansion


@pytest.mark.parametrize("total_gb, reserve", [(16, 2.0), (32, 4.0), (64, 8.0),
                                                (256, 32.0), (896, 32.0)])
def test_balanced_reserve_scales_with_the_machine(total_gb, reserve):
    """12.5% of total RAM, never more than 32 GB."""
    assert rb.level_values("balanced", total_gb * GB) == (0.5, reserve, rb.DEFAULT_EXPANSION)


def test_balanced_keeps_the_old_share_and_reserve_on_a_large_machine():
    """From 256 GB up the default uses the share and keeps the reserve the
    guard always did."""
    assert rb.level_values("balanced", 896 * GB) == (0.5, 32.0, rb.DEFAULT_EXPANSION)


def test_unknown_total_ram_keeps_the_cap(monkeypatch):
    monkeypatch.setattr(rb, "memory_total_bytes", lambda: None)
    assert rb.default_reserve_gb() == 32.0


# ── switching it off ─────────────────────────────────────────────────────

def test_off_returns_the_request_and_says_so(laptop):
    jobs, note = rb.effective_jobs(4, laptop, enabled=False)
    assert jobs == 4
    assert note.startswith("memory guard off")


def test_off_keeps_all_cores_as_minus_one(laptop):
    jobs, note = rb.effective_jobs(-1, laptop, enabled=False)
    assert jobs == -1 and "memory guard off" in note


def test_one_job_needs_no_decision(laptop):
    assert rb.effective_jobs(1, laptop) == (1, None)
    assert rb.effective_jobs(1, laptop, enabled=False) == (1, None)


# ── how permissive ───────────────────────────────────────────────────────

def test_old_fixed_reserve_ran_one_at_a_time_on_the_laptop(laptop):
    jobs, note = rb.effective_jobs(4, laptop, mem_reserve_gb=32.0)
    assert jobs == 1 and "reduced to 1" in note


def test_default_now_runs_two_on_the_laptop(laptop):
    """(16 - 4 GB) x 0.5 = 6 GB: room for the two largest (0.5 GB and 11 times
    0.21 and 0.20 GB), not a third."""
    jobs, note = rb.effective_jobs(4, laptop)
    assert jobs == 2
    assert "reduced to 2" in note and "reserve 4.0 GB" in note


@pytest.mark.parametrize("level, expected", [("cautious", 1), ("balanced", 2),
                                             ("permissive", 4)])
def test_each_level_on_the_laptop(laptop, level, expected):
    fraction, reserve, expansion = rb.level_values(level)
    jobs, _ = rb.effective_jobs(4, laptop, mem_fraction=fraction,
                                mem_reserve_gb=reserve, expansion=expansion)
    assert jobs == expected


def test_note_when_everything_fits(laptop):
    jobs, note = rb.effective_jobs(4, laptop, mem_fraction=1.0, mem_reserve_gb=0.0)
    assert jobs == 4
    assert note.startswith("memory guard: all 4 recording(s) fit")


def test_note_when_the_request_fits_but_not_everything(laptop):
    """The default level has room for 2 of the 4 here; asking for 2 is fine."""
    jobs, note = rb.effective_jobs(2, laptop)
    assert jobs == 2
    assert note.startswith("memory guard: the 2 requested worker(s) fit")


def test_usable_bytes_is_never_negative():
    avail, usable = rb.usable_bytes(mem_fraction=0.5, mem_reserve_gb=32.0,
                                    available=16 * GB)
    assert avail == 16 * GB and usable == 0.0
    _, usable = rb.usable_bytes(mem_fraction=0.5, mem_reserve_gb=4.0,
                                available=16 * GB)
    assert usable == 6 * GB


# ── the CLI ──────────────────────────────────────────────────────────────

def _ns(**kw):
    base = dict(memory_guard="balanced", mem_fraction=None, mem_reserve_gb=None,
                assume_expansion=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_cli_level_sets_all_three_numbers(laptop):
    from meg_qc.commands.parsers import memory_guard_kwargs
    assert memory_guard_kwargs(_ns(memory_guard="cautious")) == {
        "memory_guard": True, "mem_fraction": 0.35, "mem_reserve_gb": 8.0,
        "assume_expansion": rb.GUARD_LEVELS["cautious"].expansion}


def test_cli_explicit_numbers_override_the_level(laptop):
    from meg_qc.commands.parsers import memory_guard_kwargs
    kw = memory_guard_kwargs(_ns(memory_guard="permissive", mem_reserve_gb=10.0))
    assert kw == {"memory_guard": True, "mem_fraction": 0.8,
                  "mem_reserve_gb": 10.0, "assume_expansion": rb.GUARD_LEVELS["permissive"].expansion}


def test_cli_off_switches_the_guard_off(laptop):
    from meg_qc.commands.parsers import memory_guard_kwargs
    assert memory_guard_kwargs(_ns(memory_guard="off"))["memory_guard"] is False


@pytest.mark.parametrize("run_all", [False, True])
def test_cli_passes_the_guard_to_the_dispatcher(monkeypatch, laptop, run_all):
    """Through the real argument parser. --run-all used to crash here: it passed
    the guard numbers to run_all_dispatch, which did not accept them."""
    import meg_qc.test as cli
    seen = {}

    def fake_dispatch(**kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(cli, "run_all_dispatch" if run_all else "run_calculation_dispatch",
                        fake_dispatch)
    argv = ["run-meegqc", "--inputdata", "/data/ds", "--n_jobs", "4",
            "--memory-guard", "permissive", "--assume-expansion", "5"]
    if run_all:
        argv.append("--run-all")
    monkeypatch.setattr(sys, "argv", argv)
    cli.run_megqc()
    assert (seen["memory_guard"], seen["mem_fraction"], seen["mem_reserve_gb"],
            seen["assume_expansion"]) == (True, 0.8, 2.0, 5.0)


def test_cli_rejects_an_unknown_level(monkeypatch):
    import meg_qc.test as cli
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", "/d",
                                      "--memory-guard", "reckless"])
    with pytest.raises(SystemExit):
        cli.run_megqc()


# ── the dispatchers reach the pipeline ───────────────────────────────────

def test_run_all_dispatch_forwards_the_guard(monkeypatch):
    import meg_qc.test as cli
    seen = {}
    monkeypatch.setattr(cli, "run_calculation_dispatch", lambda **kw: seen.update(kw))
    monkeypatch.setattr(cli, "run_plotting_dispatch", lambda **kw: None)
    cli.run_all_dispatch(["/d"], "c.ini", "i.ini", memory_guard=False,
                         mem_fraction=0.7, mem_reserve_gb=3.0, assume_expansion=6.0,
                         logger=lambda *_: None)
    assert (seen["memory_guard"], seen["mem_fraction"], seen["mem_reserve_gb"],
            seen["assume_expansion"]) == (False, 0.7, 3.0, 6.0)


def test_run_calculation_dispatch_forwards_the_guard(monkeypatch):
    import meg_qc.calculation.meg_qc_pipeline as pipe
    import meg_qc.test as cli
    seen = {}
    monkeypatch.setattr(pipe, "make_derivative_meg_qc", lambda **kw: seen.update(kw))
    cli.run_calculation_dispatch(["/d"], "c.ini", "i.ini", memory_guard=False,
                                 mem_fraction=0.7, mem_reserve_gb=3.0,
                                 assume_expansion=6.0, logger=lambda *_: None)
    assert (seen["memory_guard"], seen["mem_fraction"], seen["mem_reserve_gb"],
            seen["assume_expansion"]) == (False, 0.7, 3.0, 6.0)


def test_pipeline_defaults_to_the_guard_on_with_the_machine_reserve():
    import inspect
    import meg_qc.calculation.meg_qc_pipeline as pipe
    params = inspect.signature(pipe.make_derivative_meg_qc).parameters
    assert params["memory_guard"].default is True
    assert params["mem_reserve_gb"].default is None


# ── the GUI's worker process takes named arguments ───────────────────────

def test_worker_entry_passes_positional_and_named_arguments():
    payload = json.dumps({"args": ["a", "b"], "kwargs": {"sep": "|"}})
    out = subprocess.run(
        [sys.executable, "-m", "meg_qc.miscellaneous.GUI.worker_entry",
         "--func", "builtins:print", "--args", payload],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "a|b"


def test_worker_entry_rejects_a_bare_list():
    from meg_qc.miscellaneous.GUI.worker_entry import _decode_args
    with pytest.raises(ValueError):
        _decode_args(json.dumps(["a"]))


# ── what a recording is, on disk and in memory (step 3.4b) ───────────────

def _write(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    return path


def test_a_brainvision_recording_is_sized_with_the_files_its_header_names(tmp_path):
    """Sized by its .vhdr alone, ds_007180's 0.71 GB recordings read as 0.00 GB.
    The data file is the one the header names, which need not share its name."""
    vhdr = tmp_path / "sub-01_task-x_eeg.vhdr"
    vhdr.write_text("Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\n"
                    "DataFile=recorded.eeg\nMarkerFile=recorded.vmrk\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n",
                    encoding="latin-1")
    _write(tmp_path / "recorded.eeg", 4000)
    _write(tmp_path / "recorded.vmrk", 100)
    _write(tmp_path / "sub-01_task-x_eeg.eeg", 999)      # not its data: the header names another
    assert rs.recording_files(vhdr) == [vhdr, tmp_path / "recorded.eeg", tmp_path / "recorded.vmrk"]
    total = vhdr.stat().st_size + 4100
    assert rs.recording_size_bytes(vhdr) == total
    assert rs.memory_bytes(vhdr) == total * 8 // 4          # float32 samples become float64
    # A header that names nothing: the .eeg and .vmrk of its name; INT_16, or nothing said: 4 times.
    other = tmp_path / "b.vhdr"
    other.write_text("[Common Infos]\n[Binary Infos]\nBinaryFormat=INT_16\n")
    _write(tmp_path / "b.eeg", 2000)
    assert rs.recording_size_bytes(other) == other.stat().st_size + 2000
    assert rs.memory_bytes(other) == (other.stat().st_size + 2000) * 4


def test_eeglab_ctf_and_egi_recordings_are_sized_with_their_data(tmp_path):
    s = _write(tmp_path / "a_eeg.set", 300)
    _write(tmp_path / "a_eeg.fdt", 8000)
    assert rs.recording_size_bytes(s) == 8300 and rs.memory_bytes(s) == 8300 * 2
    alone = _write(tmp_path / "b_eeg.set", 5000)               # samples inside the .set
    assert rs.recording_size_bytes(alone) == 5000 and rs.memory_bytes(alone) == 10000
    ds = tmp_path / "c_meg.ds"
    for name, size in (("c.meg4", 6000), ("c.1_meg4", 2000), ("c.res4", 100), ("c.hc", 10)):
        _write(ds / name, size)
    assert rs.recording_size_bytes(ds) == 8110 and rs.memory_bytes(ds) == 8110 * 2
    mff = tmp_path / "d_eeg.mff"
    _write(mff / "signal1.bin", 4000)
    _write(mff / "info.xml", 50)
    assert rs.recording_size_bytes(mff) == 4050 and rs.memory_bytes(mff) == 4050 * 2


def test_every_part_of_a_split_fif_is_sized(tmp_path):
    """BIDS's _split-01, _split-02 (ds005356's second part was left out) and MNE's name-1.fif."""
    first = _write(tmp_path / "sub-1_task-x_split-01_meg.fif", 3000)
    _write(tmp_path / "sub-1_task-x_split-02_meg.fif", 1000)
    _write(tmp_path / "sub-1_task-y_split-01_meg.fif", 777)    # another recording
    assert rs.recording_size_bytes(first) == 4000
    mne_named = _write(tmp_path / "raw.fif", 500)
    _write(tmp_path / "raw-1.fif", 200)
    assert rs.recording_size_bytes(mne_named) == 700
    assert rs.recording_size_bytes(tmp_path / "missing.fif") == 0


@pytest.mark.parametrize("fmt, per_sample", [("short", 2), ("int", 4), ("single", 4), ("double", 8)])
def test_a_fif_recording_in_memory_follows_the_type_of_its_samples(tmp_path, fmt, per_sample):
    """int16 raw data take 4 times their size in memory, int32 and float32 twice:
    read from the file's first data buffer."""
    import mne
    import numpy as np
    info = mne.create_info(40, 1000.0, "mag")
    raw = mne.io.RawArray(np.random.default_rng(0).normal(0, 1e-12, (40, 60000)), info, verbose=False)
    path = tmp_path / f"r_{fmt}_meg.fif"
    raw.save(path, fmt=fmt, verbose=False)
    assert rs._fif_sample_bytes(path) == per_sample
    in_memory = 40 * 60000 * 8
    assert abs(rs.memory_bytes(path) - in_memory) < 0.02 * in_memory     # the header is the rest


def _edf(path, samples, records=60, labels=None, bdf=False):
    """A minimal EDF (or BDF) file: ``samples`` per one-second record per signal."""
    ns = len(samples)
    labels = labels or [f"S{k}" for k in range(ns)]
    width = 3 if bdf else 2

    def field(values, size):
        return b"".join(str(v).encode("latin-1").ljust(size)[:size] for v in values)

    head = (b"\xffBIOSEMI" if bdf else b"0".ljust(8)) + b"".ljust(80) + b"".ljust(80) + b"01.01.01" + b"00.00.00"
    head += str(256 * (ns + 1)).encode().ljust(8) + (b"24BIT" if bdf else b"").ljust(44)
    head += str(records).encode().ljust(8) + b"1".ljust(8) + str(ns).encode().ljust(4)
    head += field(labels, 16) + field([""] * ns, 80) + field(["uV"] * ns, 8)
    head += field([-3200] * ns, 8) + field([3200] * ns, 8)
    head += field([-(2 ** (8 * width - 1))] * ns, 8) + field([2 ** (8 * width - 1) - 1] * ns, 8)
    head += field([""] * ns, 80) + field(samples, 8) + field([""] * ns, 32)
    assert len(head) == 256 * (ns + 1)
    path.write_bytes(head + b"\0" * (records * sum(samples) * width))
    return path


@pytest.mark.parametrize("bdf", [False, True])
def test_an_edf_recording_in_memory_is_every_signal_at_its_fastest_rate(tmp_path, bdf):
    """ds_007181's polysomnography: 23 signals at 256 Hz and one at 1024 Hz,
    read by MNE all at 1024 Hz, 14 times the file's size in memory; the
    annotations signal is not a channel. Equal to what MNE holds."""
    import mne
    samples = [256] * 4 + [1024, 6]
    labels = ["C3", "C4", "O1", "O2", "ECG", "EDF Annotations" if not bdf else "BDF Annotations"]
    path = _edf(tmp_path / ("p.bdf" if bdf else "p.edf"), samples, labels=labels, bdf=bdf)
    expected = 5 * 1024 * 60 * 8
    assert rs.memory_bytes(path) == expected
    raw = (mne.io.read_raw_bdf if bdf else mne.io.read_raw_edf)(path, verbose="ERROR")
    assert len(raw.ch_names) * raw.n_times * 8 == expected
    # The number of records unstated in the header (-1): counted from the file's size.
    unstated = _edf(tmp_path / ("q.bdf" if bdf else "q.edf"), samples, records=60, labels=labels, bdf=bdf)
    data = bytearray(unstated.read_bytes())
    data[236:244] = b"-1".ljust(8)
    unstated.write_bytes(bytes(data))
    assert rs.memory_bytes(unstated) == expected


def test_an_unreadable_header_is_sized_as_the_most_a_sample_grows(tmp_path):
    edf = _write(tmp_path / "broken.edf", 1000)
    assert rs.memory_bytes(edf) == 4000
    fif = _write(tmp_path / "broken_meg.fif", 1000)
    assert rs._fif_sample_bytes(fif) is None and rs.memory_bytes(fif) == 4000


# ── what a recording needs, and the note that says it (step 3.4b) ────────

def test_a_recording_needs_what_every_worker_holds_and_a_multiple_of_its_data():
    assert rb.need_bytes(0) == rb.WORKER_GB * GB
    assert rb.need_bytes(2 * GB, 3.0) == rb.WORKER_GB * GB + 6 * GB
    assert rb.need_bytes(GB) == rb.WORKER_GB * GB + rb.DEFAULT_EXPANSION * GB


def test_the_guard_reads_a_recording_by_its_data_in_memory(monkeypatch):
    """ds_007181: 0.43 GB on disk, 6.1 GB in memory (its EDF signals read at
    1024 Hz): the guard sizes it by the second."""
    monkeypatch.setattr(rb, "memory_available_bytes", lambda: 21 * GB)
    monkeypatch.setattr(rb, "memory_total_bytes", lambda: 32 * GB)
    monkeypatch.setattr(rb, "memory_bytes", lambda p: int(6.1 * GB))
    jobs, note = rb.effective_jobs(3, ["a", "b", "c", "d", "e"])
    assert jobs == 1
    assert "the largest, 6.10 GB in memory, needs" in note
    assert "it alone needs more than the 8.5 GB, so one at a time" in note


def test_the_note_says_why_when_recordings_fit(monkeypatch):
    monkeypatch.setattr(rb, "memory_available_bytes", lambda: 21 * GB)
    monkeypatch.setattr(rb, "memory_total_bytes", lambda: 32 * GB)
    monkeypatch.setattr(rb, "memory_bytes", lambda p: int(0.05 * GB))
    jobs, note = rb.effective_jobs(3, ["a", "b", "c", "d"])
    assert jobs == 3 and "one at a time" not in note
    assert "8.5 GB for recordings" in note and f"({rb.WORKER_GB:g} GB + {rb.DEFAULT_EXPANSION:g} x its data)" in note
