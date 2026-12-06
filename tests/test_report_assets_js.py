"""The subject report's page script without the DOM (M3.3: meg_qc/report/assets core.js, kinds.js, layout.js),
run in Node (tests/js/report_assets.test.js) against what Python computes for the same inputs: binary arrays as
numpy wrote them, numpy's quantiles and meg_qc.summaries' robust normalization, the palette's tokens, the shared
resources put back, the channel x epoch map sorted and profiled as numpy would, the long trace's envelope, the
boxes, and the layout's rules (a card's columns, the heights, when a row of buttons folds, what leaves its
panel)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from meg_qc.report import palette
from meg_qc.report.figures.amplitude import channel_epoch_map
from meg_qc.report.figures.artifacts import long_trace
from meg_qc.report.figures.common import arr
from meg_qc.report.measures import Amplitude
from meg_qc.summaries import robust_normalize

_NODE = shutil.which("node")
SCRIPT = Path(__file__).resolve().parent / "js" / "report_assets.test.js"
pytestmark = pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")


def _inputs() -> dict:
    rng = np.random.default_rng(11)
    values = np.r_[rng.lognormal(0, 1, 40), np.nan, np.inf]
    arrays = []
    for dtype in ("f8", "f4", "i4", "u1"):
        a = rng.normal(size=9) * (100 if dtype[0] != "f" else 1)
        a = np.abs(a) if dtype == "u1" else a
        if dtype[0] == "f":
            a[3] = np.nan
        typed = a.astype({"f8": np.float64, "f4": np.float32, "i4": np.int32, "u1": np.uint8}[dtype])
        arrays.append([dtype, arr(typed, dtype), [None if not np.isfinite(v) else float(v) for v in typed]])
    finite = values[np.isfinite(values)]
    names = [f"MEG{k:04d}" for k in range(12)]
    matrix = rng.lognormal(0, 0.4, (12, 9))
    noisy = np.zeros(matrix.shape, bool)
    noisy[2, 3] = noisy[7, 0] = True
    amp = Amplitude("std", "mag", "fT", names, matrix.mean(axis=1), matrix, list(range(9)), [], [], 1.0,
                    {"noisy_channel_multiplier": 1.8, "flat_multiplier": 0.4}, noisy, None, [3], [3], [])
    spec = channel_epoch_map(amp, {n: "Left Frontal" for n in names})
    medians = np.median(matrix, axis=1)
    order = sorted(range(12), key=lambda i: (-medians[i], i))
    t = np.arange(30_000) / 1000.0
    trace = long_trace(np.sin(t * 3), fs=1000.0, name="z", hover="", x_title="Time (s)", y_title="z",
                       events=[{"x": [4.0], "y": [0.9], "name": "events", "qc": True}],
                       thresholds=[{"y": 0.8, "label": "threshold"}])
    cells = np.array([[0.0, 0.0, 0.1, 0.1], [0.2, 0.0, 0.3, 0.1], [0.4, 0.0, 0.5, 0.1]])
    boxes = {"t": "boxes", "layout": {"margin": {"l": 0}}, "areas": ["Left Frontal", "Right Frontal"],
             "zones": {"Left Frontal": [arr([0, 0, 0.3, 0, 0.3, 0.2, 0, 0.2])],
                       "Right Frontal": [arr([0.3, 0, 0.6, 0, 0.6, 0.2, 0.3, 0.2])]},
             "layers": [{"label": "MAG", "what": "STD", "unit": "fT", "cells": arr(cells.ravel(), "f4"),
                         "names": ["A", "B", "C"], "values": arr([5.0, 1.0, 9.0]), "range": [1.0, 9.0]}],
             "frames": arr([0, 0, 0.1, 0.1, 0.2, 0, 0.5, 0.1], "f4"), "frame_area": ["Left Frontal", "Right Frontal"],
             "hover": {"x": [0.05, 0.25, 0.45], "y": [0.05] * 3, "text": ["A", "B", "C"]}, "marks": []}
    colors = palette.page_json()
    light = colors["palettes"][colors["default"]]["light"]
    return {
        "arrays": arrays,
        "stats": {"values": [float(v) if np.isfinite(v) else None for v in values],
                  "quantiles": [[q, float(np.quantile(finite, q))] for q in (0.0, 0.02, 0.25, 0.5, 0.75, 0.98, 1.0)],
                  "robust": [None if not np.isfinite(v) else float(v) for v in robust_normalize(
                      np.where(np.isfinite(values), values, np.nan))],
                  "flat": [2.0, 2.0, 2.0, 2.0, 5.0], "flat_robust": [float(v) for v in robust_normalize(
                      np.array([2.0, 2.0, 2.0, 2.0, 5.0]))]},
        "colors": colors,
        "expect": {"std_light": light["metric.STD"], "std_dark": colors["palettes"][colors["default"]]["dark"]["metric.STD"],
                   "fg_light": colors["ui"]["dash"]["light"]["fg"], "fg_read_dark": colors["ui"]["read"]["dark"]["fg"],
                   "left_frontal_light": light["area.Left Frontal"], "extra_light": light["area.Extra"],
                   "lowest_cell": 1},
        "cem": {"spec": spec, "sorted_names": [names[i] for i in order],
                "sorted_rows": matrix[order].tolist(), "top_median": np.median(matrix, axis=0).tolist(),
                "flagged_cells": [[names[r], int(c)] for r, c in zip(*np.nonzero(noisy))], "flagged_epochs": 1},
        "longtrace": trace,
        "boxes": boxes,
    }


def test_the_page_script_computes_what_python_computes(tmp_path):
    data = tmp_path / "inputs.json"
    data.write_text(json.dumps(_inputs(), allow_nan=False), encoding="utf-8")
    done = subprocess.run([_NODE, str(SCRIPT), str(data)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    passed = [line for line in done.stdout.splitlines() if line.startswith("ok ")]
    assert len(passed) == SCRIPT.read_text(encoding="utf-8").count('\ncheck("'), done.stdout
