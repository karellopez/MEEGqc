"""A report's settings row in the other layout (roadmap 2.6a, M3.1e).

A subject's and a dataset's reports show the settings the run used,
``output_format`` among them, in a row of their settings table
(:data:`SETTINGS_ROW`): a conversion writes the converted report with that
row saying the target layout (:func:`report_bytes`), and its check compares
the converted report with the source's bytes so changed, by their SHA-256
(:func:`report_sha256`). A report can be hundreds of megabytes: the check
reads it a block at a time and never holds it whole (it held it twice:
1.65 to 1.74 GB for a 402 MB report), and hashes the bytes
``bytes.replace`` gives on the whole file.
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


def report_bytes(data: bytes, layout: str) -> bytes:
    """A report's bytes whose settings row says ``output_format`` ``layout``.
    The row is ASCII, so it is replaced in the bytes, in any encoding that
    keeps ASCII as it is (UTF-8, as the reports are written), without
    decoding a page that can be hundreds of MB."""
    for old, new in _row_changes(layout):
        data = data.replace(old, new)
    return data


def report_sha256(path, layout: str, block: int = BLOCK_BYTES) -> str:
    """``sha256(report_bytes(<the file's bytes>, layout))``, the file read in
    blocks of ``block`` bytes: never a whole report held, let alone twice."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        blocks: Iterable[bytes] = iter(lambda: fh.read(block), b"")
        for old, new in _row_changes(layout):
            blocks = replaced(blocks, old, new)
        for data in blocks:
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
