"""The arrays several traces of one figure hold, stored once in its payload.

With the report option ``values_once`` (:mod:`meg_qc.plotting.report_options`)
a figure's payload holds once each array that more than one property of its
traces holds (a violin, its box and its dots draw one group's values; every
channel's spectrum draws the same frequencies): the payload's
``sharedArrays`` lists them, and each property that held one names it,
``{"sharedArray": <its index>}``. The page's script puts a copy of the array
back into each such property before the figure is drawn
(:data:`meg_qc.plotting.report_page.SHARED_ARRAYS_JS`), so every trace is
drawn from the values it had. An array is told apart by its JSON text as the
page writes it (:func:`meg_qc.plotting.payload_json.payload_text`; a typed
array by its strings, which give that text), so the array put back is the
text it was; it is stored once only where that makes the payload shorter.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from meg_qc.plotting.payload_json import payload_text

#: The key of a payload's arrays stored once, and the key a property names one by.
PAYLOAD_KEY = "sharedArrays"
REFERENCE = "sharedArray"

#: A property holding an array: the dict holding it, its key, the array.
_Held = Tuple[dict, str, object]


def store_once(figure: dict) -> list:
    """Take out of ``figure``'s traces (its JSON, changed in place) once each
    array that several of their properties hold, where that makes the
    payload shorter: each property then names it. Returns the arrays, in the
    order the traces first hold them (empty when none is stored once)."""
    by_signature: Dict[tuple, List[_Held]] = defaultdict(list)
    for trace in figure.get("data") or []:
        for held in _arrays_in(trace):
            by_signature[_signature(held[2])].append(held)
    shared: list = []
    for group in by_signature.values():
        if len(group) > 1:
            _share(group, shared)
    return shared


def _arrays_in(holder: dict) -> List[_Held]:
    """Every array a trace's JSON holds (in it and in its nested
    properties): a list, a numpy array, or plotly's typed array
    (``{"dtype", "bdata"}``)."""
    found: List[_Held] = []
    for key, value in holder.items():
        if isinstance(value, dict) and not _typed(value):
            found += _arrays_in(value)
        elif isinstance(value, (list, np.ndarray)) or (isinstance(value, dict) and _typed(value)):
            found.append((holder, key, value))
    return found


def _typed(value: dict) -> bool:
    return "dtype" in value and "bdata" in value


def _signature(value) -> tuple:
    """What arrays with the same text share, cheap to tell: their kind and
    size (the text of only those that share it is compared)."""
    if isinstance(value, dict):
        return ("typed", value.get("dtype"), value.get("shape"), len(str(value.get("bdata"))))
    if isinstance(value, np.ndarray):
        return ("numpy", value.dtype.str, value.shape)
    return ("list", len(value))


def _share(group: List[_Held], shared: list) -> None:
    """Store once each array the properties of ``group`` hold with the same
    text (:func:`_identity`), where that makes the payload shorter: n
    properties holding text of length L take n * L, stored once n references
    and the array."""
    by_identity: Dict[object, List[_Held]] = defaultdict(list)
    for held in group:
        by_identity[_identity(held[2])].append(held)
    for same in by_identity.values():
        reference = {REFERENCE: len(shared)}
        if len(same) > 1 and (len(same) - 1) * len(payload_text(same[0][2])) > len(same) * len(payload_text(reference)) + 1:
            shared.append(same[0][2])
            for holder, key, _value in same:
                holder[key] = dict(reference)


def _identity(value):
    """What arrays of the same text share: plotly's typed array, its strings
    in their order (the same text exactly when they are the same, and no
    text made: a figure's arrays of one size are many megabytes of base64);
    any other array, its text."""
    if isinstance(value, dict) and all(isinstance(item, str) for item in value.values()):
        return tuple(value.items())
    return payload_text(value)
