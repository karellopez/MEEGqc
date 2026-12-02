"""A report figure's payload as its page draws it (M3.1d), for the tests
that compare payloads written in two ways.

Since step 3.1d a page holds each plot template once and a payload names it
in its layout's ``template`` (:data:`meg_qc.plotting.lazy_figures.
LAZY_PLOT_TEMPLATES`), and a payload's numbers held as lists before are
plotly's base64 typed arrays (plotly 6 and later; plotly 5 writes the
lists). With the report option ``values_once`` (3.1e) a payload holds once
each array several of its traces hold (its ``sharedArrays``, each named in a
trace by ``{"sharedArray": <index>}``). Since 3.1h a channel x epoch map's
payload holds each list of its channel names once (its ``rowLabels``, named
in a ``customdata`` of its traces and controls by ``{"rowLabels": i}`` or
``{"rowLabels": i, "columns": n}``). :func:`as_drawn` puts the template
back where it was, the channel names and the arrays stored once into every
place that names them, and decodes every typed array (ints as ints, floats
as floats), so a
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
    _with_row_labels(payload)
    shared = payload.pop("sharedArrays", None)
    if shared is not None:
        for trace in (payload.get("figure") or {}).get("data") or []:
            _put_back(trace, shared)
    return decoded(payload)


def _with_row_labels(payload: dict) -> None:
    """The channel names stored once put back into each trace's
    ``customdata`` and each ``customdata`` entry of the controls' data
    updates (their ``args`` and ``args2``) that names them (as the page's
    script does)."""
    lists = payload.pop("rowLabels", None)
    if lists is None:
        return

    def named(value):
        if not (isinstance(value, dict) and "rowLabels" in value):
            return value
        names = list(lists[value["rowLabels"]])
        return names if "columns" not in value else [[name] * value["columns"] for name in names]

    for trace in (payload.get("figure") or {}).get("data") or []:
        if "customdata" in trace:
            trace["customdata"] = named(trace["customdata"])
    for control in payload.get("controls") or []:
        for button in control.get("buttons") or []:
            for args in (button.get("args") or [], button.get("args2") or []):
                if button.get("method") in ("restyle", "update") and args and isinstance(args[0], dict) \
                        and isinstance(args[0].get("customdata"), list):
                    args[0]["customdata"] = [named(value) for value in args[0]["customdata"]]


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
