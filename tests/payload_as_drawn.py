"""A report figure's payload as its page draws it (M3.1d), for the tests
that compare payloads written in two ways.

Since step 3.1d a page holds each plot template once and a payload names it
in its layout's ``template`` (:data:`meg_qc.plotting.lazy_figures.
LAZY_PLOT_TEMPLATES`), and a payload's numbers held as lists before are
plotly's base64 typed arrays (plotly 6 and later; plotly 5 writes the
lists). With the report option ``values_once`` (3.1e) a payload holds once
each array several of its traces hold (its ``sharedArrays``, each named in a
trace by ``{"sharedArray": <index>}``). :func:`as_drawn` puts the template
back where it was and the arrays stored once into every trace that names
one, and decodes every typed array (ints as ints, floats as floats), so a
payload written today reads as the one written before, value by value and
key by key: :func:`drawn_text` of the two is the same text.
"""
from __future__ import annotations

import base64
import json
from typing import Dict, Optional

import numpy as np


def decoded(value):
    """``value`` (parsed JSON) with every typed array (``{"dtype", "bdata"
    [, "shape"]}``) as the list it holds."""
    if isinstance(value, dict):
        if "bdata" in value and "dtype" in value:
            array = np.frombuffer(base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"]))
            if value.get("shape"):
                array = array.reshape([int(n) for n in str(value["shape"]).split(",")])
            return array.tolist()
        return {key: decoded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decoded(item) for item in value]
    return value


def as_drawn(text: str, templates: Optional[Dict[str, str]] = None) -> dict:
    """A payload's text as its page draws it: parsed, its template put back
    from ``templates`` (element id to its JSON) where its layout names one,
    its arrays stored once put back, its typed arrays decoded."""
    payload = json.loads(text.replace("<\\/", "</"))
    layout = (payload.get("figure") or {}).get("layout")
    if isinstance(layout, dict) and isinstance(layout.get("template"), str):
        layout["template"] = json.loads(templates[layout["template"]].replace("<\\/", "</"))
    shared = payload.pop("sharedArrays", None)
    if shared is not None:
        for trace in (payload.get("figure") or {}).get("data") or []:
            _put_back(trace, shared)
    return decoded(payload)


def _put_back(holder: dict, shared: list) -> None:
    """Each property of ``holder`` (and of the dicts in it) that names an
    array stored once gets a copy of it."""
    for key, value in holder.items():
        if isinstance(value, dict) and list(value) == ["sharedArray"]:
            holder[key] = json.loads(json.dumps(shared[value["sharedArray"]]))
        elif isinstance(value, dict):
            _put_back(value, shared)


def drawn_text(text: str, templates: Optional[Dict[str, str]] = None) -> str:
    """:func:`as_drawn` written back as JSON text (in its keys' order)."""
    return json.dumps(as_drawn(text, templates))
