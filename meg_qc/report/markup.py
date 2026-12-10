"""The small pieces of HTML the reports' pages are written with (M3.3): escaped text, tables in their frame,
tables of facts, and numbers read from what the calculation stored.

A table (since 3.3c2) right-aligns a number column with its header, leaves out a column with no value in any row,
and, when it has more than :data:`LONG_TABLE` rows, scrolls inside its frame and says how many rows it holds; it
never scrolls sideways (the page gives its card the width it needs).
"""
from __future__ import annotations

import html
import re
from typing import List, Sequence

import numpy as np

E = html.escape


def table(header: Sequence[str], rows: Sequence[Sequence[str]], *, num_cols=(), cls: str = "t",
          whole: bool = False, keep_empty: bool = False) -> str:
    """A table in its frame. A number column is right-aligned, its header too; a column with no value in any row
    is not drawn (``keep_empty`` keeps it). A table is never wider than its card: the page gives its card the
    width the table needs (page.js). One of many rows scrolls inside its frame, its header kept in view, and
    says how many rows it holds; a table only a little taller than the frame, and ``whole`` (a table of facts),
    shows every row."""
    keep = _kept(header, rows, keep_empty)
    thead = f"<thead><tr>{_cells(header, keep, num_cols, 'th', escape=True)}</tr></thead>" if any(header) else ""
    body = "".join(f"<tr>{_cells(r, keep, num_cols, 'td')}</tr>" for r in rows)
    long_ = not whole and len(rows) > LONG_TABLE
    count = f'<p class="note table-count">{len(rows)} rows; the table scrolls.</p>' if long_ else ""
    return (f'<div class="table-wrap{"" if long_ else " whole"}"><table class="{cls}">{thead}<tbody>{body}'
            f'</tbody></table></div>{count}')


#: A table of more rows than this scrolls inside its frame; one of this many or fewer shows every row.
LONG_TABLE = 28


def _kept(header: Sequence[str], rows: Sequence[Sequence[str]], keep_empty: bool) -> List[int]:
    """The columns a table draws: the first, and every other holding a value in some row (all with
    ``keep_empty``)."""
    return [j for j in range(len(header)) if keep_empty or j == 0 or any(_text_of(r[j]) for r in rows if j < len(r))]


def _cells(values: Sequence[str], keep: Sequence[int], num_cols, tag: str, escape: bool = False) -> str:
    """The cells of one row (``tag`` "th" or "td") in the columns kept, a number column's right-aligned; a header's
    text escaped (``escape``), a row's cells already HTML."""
    return "".join(f'<{tag}{_NUM if j in num_cols else ""}>{E(values[j]) if escape else values[j]}</{tag}>'
                   for j in keep if j < len(values))


#: The class a number column's cells carry, its header's too.
_NUM = ' class="num"'


def _text_of(cell) -> str:
    """A cell's text without its tags and spaces ("" for an empty cell)."""
    return re.sub(r"<[^>]+>|&#160;|&nbsp;|\s", "", str(cell))


def numbers_in(value) -> List[float]:
    """The numbers a stored field holds (one, a list, or a text listing them: "17.0", "[9, 17]", "9;17")."""
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)] if np.isfinite(value) else []
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value if isinstance(v, (int, float)) and np.isfinite(v)]
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", str(value))]


def kv(rows: Sequence[Sequence[str]]) -> str:
    """A table of facts: a name and its value per row, every row shown, no header."""
    return table(["", ""], [[E(str(a)), E(str(b))] for a, b in rows], cls="t kv", whole=True)


def as_float(value) -> float:
    """A stored value as a float (NaN for one that is not a number)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def wrappable(text: str) -> str:
    """``text`` escaped, with a place to break after each ``_ . - /``: a long name (a dataset's, ``ds_eeg_example_1``)
    wraps in a narrow table instead of widening it."""
    return re.sub(r"([_./-])", r"\1<wbr>", E(str(text)))


__all__ = ["E", "LONG_TABLE", "as_float", "kv", "numbers_in", "table", "wrappable"]
