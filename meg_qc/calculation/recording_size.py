"""What a recording is, on disk and in memory: every file MNE reads for it
(:func:`recording_files`), their size (:func:`recording_size_bytes`), and the
size of its samples as MNE holds them (:func:`memory_bytes`): what the memory
guard (:mod:`meg_qc.calculation.resource_budget`) sizes a recording by.

Formats store a sample in 2, 3 or 4 bytes (int16, int24, int32 or float32)
and MNE holds every one in 8 (float64); an EDF or BDF file whose signals are
sampled at different rates is read at its fastest rate for all. So the size
in memory is read from each format's own header (FIF, BrainVision, EDF,
BDF), not assumed from the size on disk. Qt-free, and without MNE: plain
reads of the headers.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import List, Optional


def _named_in_header(vhdr: Path, key: str) -> Optional[Path]:
    """The file a BrainVision header names for ``key`` (DataFile,
    MarkerFile), beside the header, when it is there."""
    try:
        text = vhdr.read_bytes().decode("latin-1")
    except OSError:
        return None
    found = re.search(rf"(?mi)^\s*{key}\s*=\s*(.+?)\s*$", text)
    named = vhdr.parent / found.group(1) if found else None
    return named if named is not None and named.is_file() else None


def _brainvision_files(vhdr: Path) -> List[Path]:
    """A BrainVision header, its data and its markers: the files its
    ``[Common Infos]`` name, else the ``.eeg`` and ``.vmrk`` of its name."""
    files = [vhdr]
    for key, suffix in (("DataFile", ".eeg"), ("MarkerFile", ".vmrk")):
        named = _named_in_header(vhdr, key) or vhdr.with_suffix(suffix)
        if named.is_file():
            files.append(named)
    return files


def _fif_parts(fif: Path) -> List[Path]:
    """Every part of a split FIF recording MNE reads as one: BIDS's
    ``_split-01``, ``_split-02``, ... and MNE's ``name.fif``, ``name-1.fif``."""
    name = fif.name
    if re.search(r"_split-\d+", name):
        return sorted(fif.parent.glob(re.sub(r"_split-\d+", "_split-*", name)))
    return [fif, *sorted(fif.parent.glob(f"{name[:-4]}-[0-9]*.fif"))]


def recording_files(path) -> List[Path]:
    """Every file MNE reads for one recording.

    ``Path.stat().st_size`` of the path MEEGqc is given misses most of a
    recording:

    * a CTF (``.ds``) or EGI (``.mff``) recording is a **folder**;
    * a BrainVision header (``.vhdr``) keeps its samples in the data file it
      names (``.eeg``) and its markers in another (``.vmrk``);
    * an EEGLAB ``.set`` keeps its samples in a sibling ``.fdt``;
    * a FIF recording may be split (``_split-01_meg.fif``, ``_split-02_meg.fif``,
      or MNE's ``name.fif``, ``name-1.fif``), and MNE reads every part;
    * in a datalad/git-annex dataset the data files are symlinks (``stat``
      follows them, ``lstat`` does not).
    """
    p = Path(path)
    if p.is_dir():
        return sorted(c for c in p.rglob("*") if c.is_file())
    suffix = p.suffix.lower()
    if suffix == ".vhdr":
        return _brainvision_files(p)
    if suffix == ".set":
        fdt = p.with_suffix(".fdt")
        return [p, fdt] if fdt.is_file() else [p]
    if suffix == ".fif":
        return _fif_parts(p)
    return [p]


def recording_size_bytes(path) -> int:
    """On-disk bytes MNE reads for one recording (:func:`recording_files`).

    Returns 0 when the path cannot be measured; callers treat that as
    "unknown" rather than "free", so an unmeasurable file never inflates the
    budget.
    """
    total = 0
    try:
        for f in recording_files(path):
            try:
                total += f.stat().st_size
            except OSError:
                continue
    except OSError:
        return 0
    return total


#: Bytes MNE reads per sample of a FIF data buffer, by the buffer's type
#: (FIFFT_SHORT, FIFFT_INT, FIFFT_FLOAT, FIFFT_DOUBLE, FIFFT_DAU_PACK16,
#: FIFFT_COMPLEX_FLOAT, FIFFT_COMPLEX_DOUBLE).
_FIF_SAMPLE_BYTES = {2: 2, 3: 4, 4: 4, 5: 8, 16: 2, 20: 8, 21: 16}
_FIF_DATA_BUFFER = 300
#: How far into a FIF file its first data buffer is looked for (its
#: measurement information comes first: a few megabytes at most).
_FIF_SCAN_BYTES = 64 * 1024 ** 2


def _fif_sample_bytes(fif: Path) -> Optional[int]:
    """Bytes per sample of a FIF recording, from the type of its first data
    buffer (int16 raw data, int32, float32 after Maxwell filtering), by
    walking its tags from the start; None when none is found."""
    try:
        with open(fif, "rb") as fh:
            pos = 0
            while pos < _FIF_SCAN_BYTES:
                fh.seek(pos)
                head = fh.read(16)
                if len(head) < 16:
                    return None
                kind, kind_type, size, following = struct.unpack(">iiii", head)
                if kind == _FIF_DATA_BUFFER:
                    return _FIF_SAMPLE_BYTES.get(kind_type)
                if size < 0:
                    return None
                pos = pos + 16 + size if following == 0 else following
                if following == -1:
                    return None
    except (OSError, struct.error):
        return None
    return None


def _edf_in_memory(edf: Path) -> Optional[int]:
    """Bytes an EDF or BDF recording takes in memory as MNE holds it: every
    signal but the annotations, at the highest signal's rate (MNE gives a
    recording one rate; a polysomnography's one 1024 Hz signal among 256 Hz
    ones makes it 14 times its size on disk), 8 bytes a sample. From the
    header; None when it cannot be read."""
    try:
        with open(edf, "rb") as fh:
            head = fh.read(256)
            n_signals = int(head[252:256])
            signals = fh.read(256 * n_signals)
        records = int(head[236:244])
        labels = [signals[16 * k:16 * k + 16].decode("latin-1").strip() for k in range(n_signals)]
        at = 216 * n_signals
        samples = [int(signals[at + 8 * k:at + 8 * k + 8]) for k in range(n_signals)]
    except (OSError, ValueError):
        return None
    data = [n for label, n in zip(labels, samples) if not label.endswith("Annotations")]
    if not data:
        return None
    if records < 0:   # unknown in the header: from the file's size
        per_sample = 3 if head[:1] == b"\xff" else 2
        records = max(0, (edf.stat().st_size - 256 * (n_signals + 1)) // (per_sample * sum(samples)))
    return len(data) * max(data) * records * 8


#: BrainVision's BinaryFormat, as bytes per sample.
_BRAINVISION_SAMPLE_BYTES = {"INT_16": 2, "UINT_16": 2, "INT_32": 4, "IEEE_FLOAT_32": 4}


def _brainvision_sample_bytes(vhdr: Path) -> int:
    """Bytes per sample of a BrainVision recording (its BinaryFormat); 2 when
    it does not say (the most a sample grows in memory)."""
    try:
        text = vhdr.read_bytes().decode("latin-1")
    except OSError:
        return 2
    found = re.search(r"(?mi)^\s*BinaryFormat\s*=\s*(\S+)", text)
    return _BRAINVISION_SAMPLE_BYTES.get(found.group(1).upper(), 2) if found else 2


def _samples_bytes(p: Path) -> int:
    """Bytes per sample on disk of a recording other than EDF and BDF: CTF
    int32, EEGLAB and EGI float32, a FIF's and a BrainVision's own, else 2
    (the most a sample grows in memory)."""
    suffix = p.suffix.lower()
    if suffix in (".ds", ".set", ".mff"):
        return 4
    if suffix == ".fif":
        return _fif_sample_bytes(p) or 2
    if suffix == ".vhdr":
        return _brainvision_sample_bytes(p)
    return 2


def memory_bytes(path) -> int:
    """Bytes the recording's samples take in memory as MNE holds them
    (float64: 8 bytes a sample of every channel): its data on disk
    (:func:`recording_size_bytes`) times 8 over the bytes a sample takes in
    its format, an EDF or BDF recording from its header (its signals at its
    highest rate). 0 when it cannot be measured."""
    p = Path(path)
    if p.suffix.lower() in (".edf", ".bdf"):
        found = _edf_in_memory(p)
        if found is not None:
            return found
        return recording_size_bytes(p) * (8 // (3 if p.suffix.lower() == ".bdf" else 2))
    return recording_size_bytes(p) * 8 // _samples_bytes(p)


__all__ = ["memory_bytes", "recording_files", "recording_size_bytes"]
