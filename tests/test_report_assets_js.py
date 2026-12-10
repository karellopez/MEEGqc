"""The subject report's page script without the DOM (M3.3: meg_qc/report/assets core.js, kinds.js, layout.js),
run in Node (tests/js/report_assets.test.js) against what Python computes for the same inputs: binary arrays as
numpy wrote them, numpy's quantiles and meg_qc.summaries' robust normalization, the palette's tokens, the shared
resources put back, the channel x epoch map sorted and profiled as numpy would, the long trace's envelope, the
boxes, and the layout's rules (a card's columns, the heights, when a row of buttons becomes a pick (3.3c2, A15:
the markup's rule the same), what a pick's search and steps find, where a hover label is moved back inside its
card (A14), what leaves its panel), a value per sphere given to each of its vertices and the Color choice of
a 3-D EEG map (A13), its camera's distance for a figure's size (L1, L2).
The dataset report's (3.3c2): a distribution by task in each of its forms (its density the reports' own
curve, its normalization meg_qc.summaries'), a channel x epoch map whose equal variants are held once, and the rows
of a page filled."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from meg_qc.report import page, palette
from meg_qc.report.figures.amplitude import channel_epoch_map
from meg_qc.report.figures.artifacts import long_trace
from meg_qc.report.figures import groups
from meg_qc.report.figures.common import arr
from meg_qc.report.figures import scene3d
from meg_qc.report import head3d
from meg_qc.report.figures.common import num
from meg_qc.report.figures.surface import surface_visible
from meg_qc.report.measures import Amplitude
from meg_qc.summaries import robust_normalize

_NODE = shutil.which("node")
#: A 3-D map's traces, by role (meg_qc.report.figures.scalp.electrodes builds them in this order).
ROLES = {"sensors_plain": 0, "surface_field": 1, "sensors_colored": 2, "surface_plain": 3, "rims": 4}
SCRIPT = Path(__file__).resolve().parent / "js" / "report_assets.test.js"
pytestmark = pytest.mark.skipif(_NODE is None, reason="needs Node.js to run the page's script")


def _kde_curve(values: np.ndarray, n_points: int = 220):
    """The density the dataset-level reports drew (meg_qc.plotting.meg_qc_dataset_plots._kde_curve until 3.3c3,
    which deleted that module): a Gaussian kernel with Silverman's bandwidth, over the values' range; the page's
    K.kde must give the same curve."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return None
    vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    if vmin == vmax:
        return None
    std = float(np.nanstd(vals))
    iqr = float(np.nanquantile(vals, 0.75) - np.nanquantile(vals, 0.25))
    scale = std if std > 0 else iqr / 1.34
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        return None
    bw = max(1.06 * scale * (vals.size ** (-1.0 / 5.0)), np.finfo(float).eps)
    x = np.linspace(vmin, vmax, num=n_points)
    u = (x[:, None] - vals[None, :]) / bw
    y = np.exp(-0.5 * (u ** 2)).sum(axis=1) / (vals.size * bw * np.sqrt(2.0 * np.pi))
    return x, y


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
    rest, smt = rng.lognormal(0, 0.5, 15), np.r_[rng.lognormal(1, 0.3, 9), np.nan]
    dist = groups.distribution([{"label": "Median", "axis": "STD (fT)", "groups": {"rest": rest, "smt": smt},
                                 "dots": {"rest": (rest, [f"r{k}" for k in range(15)])}}],
                               ["rest", "smt"], help=None)
    x, y = _kde_curve(rest)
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
        "dist": {"spec": dist, "kde_x": x.tolist(), "kde_y": y.tolist(), "rest": rest.tolist(),
                 "rest_robust": robust_normalize(rest).tolist(), "smt_n": 9},
        "max_buttons": page.MAX_BUTTONS,
        "color": {"roles": ROLES, "visible": [[c, shown, {str(k): v for k, v in surface_visible(ROLES, c, shown).items()}]
                                              for c in range(3) for shown in (True, False)]},
        "field": _field(),
        "num": [[v, num(v)] for v in (1440.0, 1.44, 0.0123, 0.000456, 123456.7, -2.5, 0.0, 7.0, 3_456_789.0, 99.95)],
        "each": {"spec": {"$each": arr(np.array([1.5, -2.25, 7.0]), "f4"), "times": 42}, "values": [1.5, -2.25, 7.0],
                 "times": 42, "text": ["Fp1, EEG electrode", "Fp2, EEG electrode", "Cz, EEG electrode"]},
        "camera": _camera(),
    }


def _field() -> dict:
    """A field over a surface: the weights worked out once (meg_qc.report.head3d.field_weights), the values spread as
    Python spreads them (with sensors without a value), and the reach."""
    rng = np.random.default_rng(3)
    sensors = rng.normal(size=(30, 3))
    sensors /= np.linalg.norm(sensors, axis=1, keepdims=True)
    vertices = rng.normal(size=(200, 3)) * 1.3
    w = head3d.field_weights(vertices * 0.1, sensors * 0.1)
    values = rng.lognormal(0, 1, 30)
    values[[2, 7]] = np.nan
    return {"weights": {"k": w["k"], "index": arr(w["index"].ravel(), "i2"), "weight": arr(w["weight"].ravel(), "f4"),
                        "reach": arr(w["reach"], "f4")},
            "values": arr(values, "f4"), "spread": head3d.spread(
                {"k": w["k"], "index": w["index"], "weight": w["weight"]}, values.astype(np.float32)).tolist(),
            "reach": w["reach"].astype(float).tolist()}


def _camera() -> dict:
    """An EEG head's frame (an elongated cloud of points) and the camera's distance for figures of several shapes and
    heights, as Python computes them."""
    rng = np.random.default_rng(5)
    points = rng.normal(size=(400, 3)) * [0.07, 0.09, 0.1] + [0.0, 0.01, -0.02]
    scene, frame3d, shared = scene3d.frame(points, points[:40])
    hull = scene3d._outline(points, np.array(frame3d["mid"]), frame3d["unit"])
    eyes = [[1.2, 1.1, 0.7], [-2.0, 0.1, 0.3], [0.0, 0.0, 2.4]]
    outline = hull.ravel().astype(np.float32).astype(float)
    return {"frame": frame3d, "eye": [scene["camera"]["eye"][a] for a in "xyz"], "outline": arr(hull.ravel(), "f4"),
            "distances": [[e, a, scene3d.fit_distance(outline, e, a)] for e in eyes[:2] for a in (0.5, 1.0, 1.3, 2.5)]}


def test_the_page_script_computes_what_python_computes(tmp_path):
    data = tmp_path / "inputs.json"
    data.write_text(json.dumps(_inputs(), allow_nan=False), encoding="utf-8")
    done = subprocess.run([_NODE, str(SCRIPT), str(data)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    passed = [line for line in done.stdout.splitlines() if line.startswith("ok ")]
    assert len(passed) == SCRIPT.read_text(encoding="utf-8").count('\ncheck("'), done.stdout
