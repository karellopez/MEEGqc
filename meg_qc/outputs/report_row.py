"""A report's settings row in the other layout (roadmap 2.6a, M3.1e, M3.1f).

A subject's and a dataset's reports show the settings the run used,
``output_format`` among them, in a row of their settings table
(:data:`SETTINGS_ROW`): a conversion writes the converted report with that
row saying the target layout, and its check compares the converted report
with the source's bytes so changed, by their SHA-256 (:func:`report_sha256`).
A report can be hundreds of megabytes: both read it a block at a time
(:func:`converted_blocks`) and never hold it whole (the check held it twice:
1.65 to 1.74 GB for a 402 MB report; the writing read it whole and copied
it), and give the bytes ``bytes.replace`` gives on the whole file. A split
report's (:mod:`meg_qc.outputs.split_reports`) row is in its ``index.html``.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Iterator, List, Tuple

from . import formats

#: The settings row of a report's settings table, as
#: meg_qc.plotting.universal_plots.render_settings_cards writes it.
SETTINGS_ROW = "<td class='set-key'>{key}</td><td class='set-val'>{value}</td>"
#: The bytes of a report read at a time by :func:`report_sha256`.
BLOCK_BYTES = 1 << 20


def converted_blocks(path, layout: str, block: int = BLOCK_BYTES) -> Iterator[bytes]:
    """The report's bytes with its settings row saying ``output_format``
    ``layout`` (the bytes ``bytes.replace`` of each row change gives on the
    whole file), the file read in blocks of ``block`` bytes: never a whole
    report held."""
    with open(path, "rb") as fh:
        blocks: Iterable[bytes] = iter(lambda: fh.read(block), b"")
        for old, new in _row_changes(layout):
            blocks = replaced(blocks, old, new)
        yield from blocks


def report_sha256(path, layout: str, block: int = BLOCK_BYTES) -> str:
    """The SHA-256 of :func:`converted_blocks` ``(path, layout, block)``: never
    a whole report held, let alone twice."""
    digest = hashlib.sha256()
    for data in converted_blocks(path, layout, block):
        digest.update(data)
    return digest.hexdigest()


def _row_changes(layout: str) -> List[Tuple[bytes, bytes]]:
    """Each settings row saying another layout, with the row saying
    ``layout`` (ASCII bytes)."""
    rows = {name: SETTINGS_ROW.format(key=formats.OUTPUT_FORMAT, value=name).encode("ascii")
            for name in [layout, *formats.LAYOUT_NAMES]}
    return [(rows[other], rows[layout]) for other in formats.LAYOUT_NAMES if other != layout]


def replaced(blocks: Iterable[bytes], old: bytes, new: bytes) -> Iterator[bytes]:
    """The bytes of ``blocks`` with every ``old`` replaced by ``new``, as
    ``bytes.replace`` replaces them in the whole (left to right, never
    overlapping): a match is complete before the last ``len(old) - 1`` bytes
    of what is held, which wait for the next block."""
    held = b""
    for data in blocks:
        held += data
        out, pos = [], 0
        at = held.find(old)
        while at >= 0:
            out += [held[pos:at], new]
            pos = at + len(old)
            at = held.find(old, pos)
        cut = max(pos, len(held) - len(old) + 1)
        out.append(held[pos:cut])
        held = held[cut:]
        yield b"".join(out)
    yield held
