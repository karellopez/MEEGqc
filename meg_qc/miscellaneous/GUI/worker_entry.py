"""Entry point for subprocesses spawned by the MEEGqc GUI.

Each GUI action launches a fresh Python interpreter using
``python -m meg_qc.miscellaneous.GUI.worker_entry`` so that joblib
workers live in a dedicated process tree.  The script imports the
requested callable and executes it with the JSON-encoded arguments.
It mirrors the robust termination model from the BIDS-Manager GUI.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Tuple

from meg_qc.logs import utf8_console


def _become_session_leader() -> None:
    """Create a new POSIX session so ``killpg`` can terminate child workers."""

    try:
        os.setsid()
    except AttributeError:
        # ``setsid`` is not available on Windows; process groups are handled via
        # ``TerminateProcess`` when the GUI issues ``QProcess.kill``.
        pass


def _decode_args(payload: str) -> Tuple[List[Any], Dict[str, Any]]:
    """Deserialize the GUI's ``{"args": [...], "kwargs": {...}}`` payload."""

    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("payload must be a JSON object with 'args' and 'kwargs'")
    return list(data.get("args", [])), dict(data.get("kwargs", {}))


def main() -> int:
    utf8_console()
    parser = argparse.ArgumentParser(description="MEEGqc GUI worker entry point")
    parser.add_argument("--func", required=True, help="module:function path to invoke")
    parser.add_argument("--args", required=True,
                        help='JSON object {"args": [...], "kwargs": {...}}')
    ns = parser.parse_args()

    _become_session_leader()

    try:
        module_path, func_name = ns.func.rsplit(":", 1)
    except ValueError:
        print(f"Invalid function path: {ns.func}", file=sys.stderr)
        return 2

    try:
        module = importlib.import_module(module_path)
        func = getattr(module, func_name)
    except Exception as exc:  # noqa: BLE001 - report import errors verbosely
        print(f"Failed to import {ns.func}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 3

    try:
        args, kwargs = _decode_args(ns.args)
    except (json.JSONDecodeError, ValueError) as exc:
        print(f"Invalid argument payload: {exc}", file=sys.stderr)
        return 4

    try:
        func(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - propagate stack trace to stderr
        status = getattr(exc, "exit_status", None)
        if isinstance(status, int):
            # A refusal that has said why already (its lines are in the
            # output): its exit status, no traceback.
            return status
        traceback.print_exc()
        return 5

    return 0


if __name__ == "__main__":
    sys.exit(main())
