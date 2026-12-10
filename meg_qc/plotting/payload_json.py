"""The JSON of a report figure's spec, as plotly writes it.

A report holds each figure's spec as JSON in its page (:mod:`meg_qc.report.page`), written by plotly's
``PlotlyJSONEncoder`` (a numpy array in binary form since plotly 6, as a list before; dates as text; a NaN or an
infinity as null), faster (:func:`payload_text`): plotly's encoder writes the JSON and then, whenever the text holds
the letters ``NaN`` or ``Infinity`` anywhere, parses the whole text back and writes it again, so that a NaN or an
infinity becomes null. The letters turn up in a label, or by chance in the base64 text plotly makes of a numeric
array, so most of those second writings change nothing; :func:`payload_text` writes plotly's text once where the
second writing would give the same text.
"""

from __future__ import annotations

import json

import numpy as np
from plotly.utils import PlotlyJSONEncoder

SEPARATORS = (",", ":")


class _WrittenOnce(PlotlyJSONEncoder):
    """Plotly's encoder without its second writing; with ``allow_nan=False``
    it refuses a NaN or an infinity (ValueError) instead of writing one."""

    def encode(self, o):
        return json.JSONEncoder.encode(self, o)


_ONCE = _WrittenOnce(separators=SEPARATORS, allow_nan=False)

#: Values written as they are: no dict can be inside them.
_LEAVES = (str, int, float, type(None), np.generic)


def payload_text(payload) -> str:
    """``json.dumps(payload, cls=PlotlyJSONEncoder, separators=(",", ":"))``,
    the same text.

    A payload holding no NaN and no infinity is written once: plotly's
    second writing, which parses the text back, gives the text it parsed
    when every key of every dict in the payload is a string (a dict with the
    key 1 and the key "1" would come back with one of them). A payload with
    a NaN or an infinity, or one this cannot tell, is written by plotly's
    encoder itself."""
    try:
        text = _ONCE.encode(payload)
    except ValueError:  # a NaN or an infinity: plotly's encoder makes each null
        return json.dumps(payload, cls=PlotlyJSONEncoder, separators=SEPARATORS)
    if ("NaN" in text or "Infinity" in text) and not _string_keys_only(payload):
        return json.dumps(payload, cls=PlotlyJSONEncoder, separators=SEPARATORS)
    return text


def _string_keys_only(value) -> bool:
    """True when every dict in ``value`` (and in its dicts, lists, tuples
    and numpy arrays of objects) has only string keys and nothing in it is
    of a kind plotly's encoder turns into something else (a plotly object,
    a pandas value, a date): False when that cannot be told."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                return False
            children = item.values()
        elif isinstance(item, np.ndarray):
            children = item.flat if item.dtype == object else ()
        elif isinstance(item, (list, tuple)):
            children = item
        else:
            return False
        stack.extend(child for child in children if not isinstance(child, _LEAVES))
    return True


__all__ = ["SEPARATORS", "payload_text"]
