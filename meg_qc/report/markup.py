"""The small pieces of HTML the subject report's pages are written with (M3.3): escaped text, tables in their
frame, tables of facts, and numbers read from what the calculation stored."""
from __future__ import annotations

import html
import re
from typing import List, Sequence

import numpy as np

E = html.escape


def table(header: Sequence[str], rows: Sequence[Sequence[str]], *, num_cols=(), cls: str = "t",
          whole: bool = False) -> str:
    """A table in its frame: one of many rows scrolls inside it (its header kept in view); ``whole`` shows every
    row (a table of facts, a few dozen rows at most)."""
    head = "".join(f"<th>{E(h)}</th>" for h in header)
    body = []
    for r in rows:
        tds = "".join(f'<td class="num">{c}</td>' if j in num_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        body.append(f"<tr>{tds}</tr>")
    thead = f"<thead><tr>{head}</tr></thead>" if any(header) else ""
    return (f'<div class="table-wrap{" whole" if whole else ""}"><table class="{cls}">{thead}<tbody>{"".join(body)}'
            '</tbody></table></div>')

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
    return table(["", ""], [[E(str(a)), E(str(b))] for a, b in rows], cls="t kv", whole=True)


def as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


__all__ = ["E", "as_float", "kv", "numbers_in", "table"]
