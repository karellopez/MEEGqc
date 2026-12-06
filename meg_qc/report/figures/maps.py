"""One value per channel on the head: the 2-D map, the boxes by brain area and the coils in 3-D (M3.3).

The reports' topographic figures, after BIDS Manager's sensor maps (rounds 2 to
6), drawn with plotly:

* :func:`map_2d`: the field interpolated over the head (Clough-Tocher, the head
  circle with nose and ears, contour lines), the sensors as dots; for planar
  gradiometers one value per location, the root mean square of the pair (as MNE
  maps them), every channel's own value in the hover. Zoom and pan.
* :func:`boxes`: every sensor location a box, each channel a cell colored by its
  value (a MEGIN location's two gradiometers above its magnetometer when both
  types are shown), the head divided into the brain areas' zones, each box
  framed in its area's color; a click on an area in the legend hides or shows
  it. The page colors the cells (:file:`assets/kinds.js`, ``boxes``), so a
  color map or palette change draws nothing new on the server.
* :func:`coils_3d`: each coil a tile lying flat in its own plane on MNE's helmet
  for the system, with the generic head (fsaverage's) inside: both types at one
  location when both are shown, each with its color bar; turntable rotation.

The QC marks (noisy and flat channels, channels above the correlation threshold,
poor fits) are rings and squares over a bright halo, placed on the flagged
channel's own cell or tile (with MAG and GRAD at one location too), each tagged
so the QC switch hides it. Every hover names the channel, what it is, its brain
area and its value.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from meg_qc.report import geometry as G
from meg_qc.report.figures.common import (HALO, add_trace, arr, color_bar, hover_line, num, qc_marks, spec)
from meg_qc.report.palette import area_order

#: The marks of the flags a map can show: (key, symbol, color token, ring or square).
MARKS = (("noisy", "circle-open", "@p:flag.noisy"), ("flat", "square-open", "@p:flag.flat"),
         ("high", "circle-open", "@p:flag.high"), ("poor", "square-open", "@p:flag.poor_fit"))


@dataclass
class Layer:
    """One channel type's values on a map."""

    ch_type: str
    names: List[str]
    values: np.ndarray
    what: str                         # "STD", "|r|", "exponent" ...
    unit: str                         # "" for a ratio
    label: str                        # "MAG", "GRAD", "EEG"


@dataclass
class Place:
    """Where a recording's channels are: head-frame positions and axes, types, areas, the system, the Info
    (for MNE's layouts) and the shared 3-D geometry (resource names the page holds once)."""

    sensors: List[dict]
    types: Dict[str, str]
    areas: Dict[str, str]
    system: str
    info: object = None
    dev_head: Optional[np.ndarray] = None
    helmet_ref: Optional[str] = None
    head_ref: Optional[str] = None
    _layouts: Dict[Tuple[str, ...], G.Layout2D] = field(default_factory=dict)

    @property
    def positions(self) -> Dict[str, np.ndarray]:
        return {s["name"]: s["pos"] for s in self.sensors}

    def layout(self, names: Sequence[str]) -> G.Layout2D:
        key = tuple(sorted(names))
        if key not in self._layouts:
            self._layouts[key] = G.layout_2d(list(names), self.positions, self.info)
        return self._layouts[key]


@dataclass
class Flags:
    """What the thresholds flag on a map: names by mark key, and each mark's legend label."""

    names: Dict[str, List[str]] = field(default_factory=dict)
    labels: Dict[str, str] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return any(self.names.values())


def _outline():
    out = G.head_outline()
    xs, ys = [], []
    for part in ("head", "nose", "left_ear", "right_ear"):
        xs += list(out[part][:, 0]) + [np.nan]
        ys += list(out[part][:, 1]) + [np.nan]
    return arr(xs, "f4"), arr(ys, "f4")


#: The head under every 2-D map (its circle, nose and ears), held once in a page.
HEAD_XY = _outline()

#: Sizes (CSS px): ((min width, min height), (preferred width, preferred height)).
SIZE_2D = ((320, 360), (470, 470))
SIZE_BOXES = ((380, 400), (560, 520))
SIZE_3D = ((380, 400), (560, 540))


def _ordered_group(group: Sequence[str], types: Dict[str, str]) -> List[str]:
    """A location's channels: its gradiometers (by name) first, then its magnetometer (the Neuromag box)."""
    return sorted(group, key=lambda n: (types.get(n) != "grad", n))


def _hover_location(names: Sequence[str], layer_of: Dict[str, Layer], place: Place) -> str:
    lines = []
    for n in names:
        layer = layer_of[n]
        value = layer.values[layer.names.index(n)]
        lines.append(hover_line(n, layer.ch_type, place.areas.get(n, ""), layer.what, value, layer.unit, place.system))
    return "<br>".join(lines)


# ----------------------------------------------------------------------------------- the 2-D map

def map_2d(layer: Layer, place: Place, flags: Flags = Flags(), *, help: Optional[str] = None,
           title_for_bar: Optional[str] = None) -> Optional[dict]:
    """The interpolated map of one layer (see the module's text); None when no channel is placed."""
    lay = place.layout(layer.names)
    names = [n for n in layer.names if n in lay.xy]
    if len(names) < 3:
        return None
    groups, xy, loc_values = _locations(layer, names, lay, place)
    grid = G.TopoGrid(xy)
    image = grid.image(loc_values)
    rng = G.value_range(loc_values) or (0.0, 1.0)
    cx, cy = _contour_lines(image, rng, grid)
    combined = any(len(g) > 1 for g in groups)
    field_name = f"{layer.what}" + (" (root mean square of each location's pair)" if combined else "")
    data = [
        {"type": "heatmap", "x": arr(grid.axis), "y": arr(grid.axis), "z": arr(image, "f4"), "zsmooth": "best",
         "colorscale": "@cs:topo", "zmin": rng[0], "zmax": rng[1], "hoverinfo": "skip", "name": "field",
         "colorbar": color_bar(title_for_bar or layer.what, layer.unit, length=0.72), "showscale": True},
        {"type": "scatter", "x": cx, "y": cy, "mode": "lines", "line": {"width": 0.8, "color": "@u:fg/0.32"},
         "hoverinfo": "skip", "showlegend": False, "name": "contours"},
    ]
    data.append({"type": "scatter", "x": {"$ref": "head_x"}, "y": {"$ref": "head_y"}, "mode": "lines",
                 "line": {"width": 1.6, "color": "@u:fg2"}, "hoverinfo": "skip", "showlegend": False, "name": "head"})
    data.append(_sensor_dots(groups, xy, {n: layer for n in names}, place))
    sensor_index = len(data) - 1
    s = spec(data, {
        "xaxis": {"visible": False, "range": [-1.18, 1.18], "constrain": "domain"},
        "yaxis": {"visible": False, "range": [-1.14, 1.2], "scaleanchor": "x", "scaleratio": 1},
        "margin": {"l": 6, "r": 6, "t": 6, "b": 6}, "dragmode": "pan", "showlegend": bool(flags),
        "legend": {"orientation": "h", "x": 0, "y": -0.02, "yanchor": "top", "bgcolor": "rgba(0,0,0,0)"},
        "hovermode": "closest",
    }, kind="Topography 2D", size=SIZE_2D, help=help, config={"scrollZoom": True},
        note=f"Sensor positions: {lay.source}. {field_name} interpolated between the sensors.",
        shared={"head_x": HEAD_XY[0], "head_y": HEAD_XY[1], "grid": arr(grid.axis)})
    data[0]["x"] = data[0]["y"] = {"$ref": "grid"}
    s["controls"] = _map_controls(sensor_index, loc_values, rng)
    if flags:
        _flag_rings_2d(s, groups, xy, flags, place)
    return s


def _locations(layer: Layer, names: List[str], lay, place: Place):
    """The layer's sensor locations (a location's channels together), their places on the map and each one's
    value (the root mean square of a location's pair)."""
    values = {n: float(layer.values[layer.names.index(n)]) for n in names}
    groups = [_ordered_group(g, place.types) for g in G.locations(names, lay.xy)]
    xy = np.array([lay.xy[g[0]] for g in groups])
    loc_values = np.array([values[g[0]] if len(g) == 1 else G.combine_rms([values[n] for n in g]) for g in groups])
    return groups, xy, loc_values


def _contour_lines(image: np.ndarray, rng, grid):
    """Six contour lines between the range's ends: each segment's two ends and a NaN (a gap), in 32-bit floats
    (the lines as drawn, a fraction of the text)."""
    levels = np.linspace(rng[0], rng[1], 8)[1:-1]
    segs = G.contours(image, levels, grid.axis)
    pieces = [np.column_stack([seg[:, 0], seg[:, 2], np.full(len(seg), np.nan),
                               seg[:, 1], seg[:, 3], np.full(len(seg), np.nan)]) for seg in segs if len(seg)]
    both = np.vstack(pieces) if pieces else np.zeros((0, 6))
    return arr(both[:, :3].ravel(), "f4"), arr(both[:, 3:].ravel(), "f4")


def _sensor_dots(groups, xy, layer_of: Dict[str, Layer], place: Place) -> dict:
    """The sensors as dots, each location's channels and values in its hover, its names as its label."""
    hover = [_hover_location(g, layer_of, place) for g in groups]
    labels = [g[0] if len(g) == 1 else "/".join([g[0]] + [n[-1] for n in g[1:]]) for g in groups]
    return {"type": "scatter", "x": arr(xy[:, 0]), "y": arr(xy[:, 1]), "mode": "markers", "name": "sensors",
            "marker": {"size": 5.5, "color": "@u:fg", "line": {"width": 0.8, "color": "@u:plot"}},
            "customdata": hover, "text": labels, "textposition": "top center", "textfont": {"size": 9},
            "hovertemplate": "%{customdata}<extra></extra>", "showlegend": False}


def _map_controls(sensor_index: int, loc_values: np.ndarray, rng) -> List[dict]:
    """The 2-D map's buttons: how the sensors are shown, the field with or without contours, the color map."""
    return [
        {"title": "Sensors", "group": "view", "active": 0, "buttons": [
            {"label": "Dots", "method": "restyle", "args": [{"mode": "markers", "marker.color": "@u:fg",
                                                             "marker.size": 5.5, "visible": True}, [sensor_index]]},
            {"label": "Colored", "method": "restyle", "args": [{"mode": "markers", "marker.color": [arr(loc_values)],
                                                                "marker.colorscale": "@cs:topo", "marker.cmin": rng[0],
                                                                "marker.cmax": rng[1], "marker.size": 9,
                                                                "visible": True}, [sensor_index]]},
            {"label": "Names", "method": "restyle", "args": [{"mode": "markers+text", "marker.color": "@u:fg",
                                                              "marker.size": 4, "visible": True}, [sensor_index]]},
            {"label": "Hidden", "method": "restyle", "args": [{"visible": False}, [sensor_index]]}]},
        {"title": "Field", "group": "view", "active": 0, "buttons": [
            {"label": "Interpolated", "method": "restyle", "args": [{"visible": [True, True]}, [0, 1]]},
            {"label": "Without contours", "method": "restyle", "args": [{"visible": [True, False]}, [0, 1]]},
            {"label": "Hidden", "method": "restyle", "args": [{"visible": [False, False]}, [0, 1]]}]},
        {"title": "Color map", "group": "style", "colormap": [0], "active": 0},
    ]


def _flag_rings_2d(s: dict, groups, xy, flags: Flags, place: Place) -> None:
    for key, symbol, color in MARKS:
        flagged = set(flags.names.get(key) or [])
        idx = [k for k, g in enumerate(groups) if flagged & set(g)]
        if not idx:
            continue
        label = flags.labels.get(key, key)
        qc_marks(s, xy[idx, 0], xy[idx, 1], symbol=symbol, color=color, size=13,
                 text=_ring_text(groups, idx, flagged, label), name=f"{label} ({_n_flagged(groups, flagged)})")


def _ring_text(groups, idx: List[int], flagged: set, label: str) -> List[str]:
    """Each ringed location's flagged channels and what flags them."""
    return [", ".join(n for n in groups[k] if n in flagged) + f": {label}" for k in idx]


def _n_flagged(groups, flagged: set) -> int:
    """How many of the map's channels are flagged."""
    return len(flagged & set(n for g in groups for n in g))


# ----------------------------------------------------------------------------------- boxes by brain area

def boxes(layers: Sequence[Layer], place: Place, flags: Flags = Flags(), *, help: Optional[str] = None) -> Optional[dict]:
    """The boxes by brain area of one or two layers (both MEG types at one location), as data the page draws
    (``t``: "boxes")."""
    names = [n for layer in layers for n in layer.names]
    lay = place.layout(names)
    names = [n for n in names if n in lay.xy]
    if len(names) < 2:
        return None
    groups = [_ordered_group(g, place.types) for g in G.locations(names, lay.xy)]
    blist = G.box_layout(groups, np.array([lay.xy[g[0]] for g in groups]))
    cells, cell_names, cell_values, (hx, hy, ht) = _box_cells(blist, layers, place)
    frames, frame_area = _box_frames(blist, place)
    zones, areas = _box_zones(blist, place)
    s = spec([], {"xaxis": {"visible": False, "constrain": "domain"},
                  "yaxis": {"visible": False, "scaleanchor": "x", "scaleratio": 1},
                  "margin": {"l": 6, "r": 6, "t": 6, "b": 6}, "dragmode": "pan", "showlegend": True,
                  "legend": {"orientation": "h", "x": 0, "y": -0.02, "yanchor": "top", "bgcolor": "rgba(0,0,0,0)",
                             "itemclick": "toggle"}, "hovermode": "closest"},
             kind="Topography 2D", size=SIZE_BOXES, help=help, config={"scrollZoom": True},
             note=f"Box positions: {lay.source}.")
    s.update({"t": "boxes", "layers": _box_layers(layers, cells, cell_names, cell_values),
              "frames": arr(frames), "frame_area": frame_area,
              "zones": zones, "areas": areas,
              "hover": {"x": arr(hx), "y": arr(hy), "text": ht}})
    s["controls"] = [{"title": "Color map", "group": "style", "colormap": "boxes", "active": 0}]
    if flags:
        s["marks"] = _box_marks(blist, flags)
    return s


def _box_layers(layers: Sequence[Layer], cells, cell_names, cell_values) -> List[dict]:
    """Each layer's cells, channels and values, and its value range, for the page to color."""
    return [{"label": layer.label, "what": layer.what, "unit": layer.unit, "cells": arr(cells[li]),
             "names": cell_names[li], "values": arr(cell_values[li]),
             "range": list(G.value_range(cell_values[li]) or (0, 1))} for li, layer in enumerate(layers)]


def _box_cells(blist, layers: Sequence[Layer], place: Place):
    """Each layer's cells (x0, y0, x1, y1 in a row), their channels and values, and every cell's hover (its
    center and its line)."""
    layer_of = {n: li for li, layer in enumerate(layers) for n in layer.names}
    value_of = {n: float(layer.values[layer.names.index(n)]) for layer in layers for n in layer.names}
    cells: List[List[float]] = [[] for _ in layers]
    cell_names: List[List[str]] = [[] for _ in layers]
    cell_values: List[List[float]] = [[] for _ in layers]
    hx, hy, ht = [], [], []
    for box in blist:
        for n, (x0, y0, x1, y1) in zip(box.channels, box.cells):
            li = layer_of[n]
            cells[li] += [x0, y0, x1, y1]
            cell_names[li].append(n)
            cell_values[li].append(value_of[n])
            hx.append((x0 + x1) / 2)
            hy.append((y0 + y1) / 2)
            layer = layers[li]
            ht.append(hover_line(n, layer.ch_type, place.areas.get(n, ""), layer.what, value_of[n], layer.unit,
                                 place.system))
    return cells, cell_names, cell_values, (hx, hy, ht)


def _box_frames(blist, place: Place):
    """Each box's frame (x0, y0, x1, y1 in a row) and its brain area (its first channel's)."""
    frames, frame_area = [], []
    for box in blist:
        frames += [box.center[0] - box.side / 2, box.center[1] - box.side / 2, box.center[0] + box.side / 2,
                   box.center[1] + box.side / 2]
        frame_area.append(place.areas.get(box.channels[0], ""))
    return frames, frame_area


def _box_zones(blist, place: Place):
    """The head divided into the brain areas' zones around the boxes (each area's polygons as arrays), and the
    areas in their order."""
    centers = np.array([b.center for b in blist])
    side = blist[0].side if blist else 0.1
    reach = float(np.max(np.linalg.norm(centers, axis=1))) + side * 0.9
    zones = G.region_zones(centers, [place.areas.get(b.channels[0], "") for b in blist], G.circle(reach, 72))
    areas = area_order(list(zones))
    return {a: [arr(poly.ravel()) for poly in zones[a]] for a in areas}, areas


def _box_marks(blist, flags: Flags) -> List[dict]:
    """The flagged channels' cells, a mark per flag (a ring or a square), for the page to draw (QC)."""
    marks = []
    box_of = {n: (b, k) for b in blist for k, n in enumerate(b.channels)}
    for key, symbol, color in MARKS:
        flagged = [n for n in (flags.names.get(key) or []) if n in box_of]
        if not flagged:
            continue
        boxes_ = []
        for n in flagged:
            box, k = box_of[n]
            boxes_ += list(box.cells[k])
        marks.append({"key": key, "shape": "circle" if symbol.startswith("circle") else "rect", "color": color,
                      "cells": arr(boxes_), "names": flagged, "label": flags.labels.get(key, key)})
    return marks


# ----------------------------------------------------------------------------------- the coils in 3-D

def coils_3d(layers: Sequence[Layer], place: Place, flags: Flags = Flags(), *, help: Optional[str] = None,
             style: str = "tiles") -> Optional[dict]:
    """The coils in 3-D of one or two layers on the helmet, the generic head inside (see the module's text)."""
    names = {n for layer in layers for n in layer.names}
    sensors = [s for s in place.sensors if s["name"] in names]
    if len(sensors) < 3:
        return None
    layer_of = {n: li for li, layer in enumerate(layers) for n in layer.names}
    tiles = G.coil_tiles(sensors, layer_of, len(layers), style=style)
    data = _coil_meshes(layers, sensors, tiles, place)
    mesh_idx = list(range(len(data)))
    helmet_idx, head_idx = _helmet_and_head(data, place)
    s = spec(data, {"margin": {"l": 0, "r": 0, "t": 0, "b": 0}, "showlegend": False,
                    "scene": {"aspectmode": "data", "dragmode": "turntable",
                              "xaxis": {"visible": False}, "yaxis": {"visible": False}, "zaxis": {"visible": False},
                              "camera": {"eye": {"x": 1.35, "y": 1.2, "z": 0.75}, "up": {"x": 0, "y": 0, "z": 1}}}},
             kind="Topography 3D", size=SIZE_3D, help=help, three_d=True)
    controls = [{"title": "Color map", "group": "style", "colormap": mesh_idx, "active": 0}]
    s["controls"] = controls + _shown_or_hidden("Head", head_idx) + _shown_or_hidden("Helmet", helmet_idx)
    if flags:
        _flag_marks_3d(s, sensors, flags, tiles, layer_of)
    return s


def _coil_meshes(layers: Sequence[Layer], sensors: List[dict], tiles, place: Place) -> List[dict]:
    """A mesh of tiles per layer, each colored by its channel's value, with its color bar (two side by side)."""
    value_of = {n: float(layer.values[layer.names.index(n)]) for layer in layers for n in layer.names}
    two = len(layers) > 1
    return [_coil_mesh(layer, li, t, sensors, value_of, place, two) for li, (layer, t) in enumerate(zip(layers, tiles))
            if t.vertices]


def _coil_mesh(layer: Layer, li: int, t, sensors: List[dict], value_of: Dict[str, float], place: Place,
               two: bool) -> dict:
    """One layer's tiles, each colored by its channel's value, with its color bar (the second beside the first)."""
    v = np.array(t.vertices)
    owners = [sensors[o]["name"] for o in t.owner]
    intensity = np.array([value_of[n] for n in owners])
    rng = G.value_range([value_of[n] for n in layer.names]) or (0.0, 1.0)
    text = {n: hover_line(n, layer.ch_type, place.areas.get(n, ""), layer.what, value_of[n], layer.unit,
                          place.system) for n in set(owners)}
    return {"type": "mesh3d", "x": arr(v[:, 0], "f4"), "y": arr(v[:, 1], "f4"), "z": arr(v[:, 2], "f4"),
            "i": arr(t.i, "i4"), "j": arr(t.j, "i4"), "k": arr(t.k, "i4"), "intensity": arr(intensity, "f4"),
            "intensitymode": "vertex", "colorscale": "@cs:topo", "cmin": rng[0], "cmax": rng[1],
            "flatshading": True, "lighting": {"ambient": 0.95, "diffuse": 0.12, "specular": 0.0},
            "text": [text[n] for n in owners], "hoverinfo": "text", "name": layer.label,
            "showscale": True, "colorbar": color_bar(layer.what if not two else f"{layer.label} {layer.what}",
                                                     layer.unit, length=0.6, two=two, index=li)}


def _helmet_and_head(data: List[dict], place: Place):
    """The helmet (see-through) and the head (opaque) added to ``data`` when the place has them; their places in
    it (None for one not drawn)."""
    helmet_idx = head_idx = None
    if place.helmet_ref:
        data.append({"type": "mesh3d", "$ref": place.helmet_ref, "color": "@u:muted", "opacity": 0.14,
                     "hoverinfo": "skip", "name": "helmet", "showscale": False,
                     "lighting": {"ambient": 0.7, "diffuse": 0.4, "specular": 0.1}})
        helmet_idx = len(data) - 1
    if place.head_ref:
        # opaque: a see-through surface draws its own back faces through itself, a weave over the head
        data.append({"type": "mesh3d", "$ref": place.head_ref, "color": "#D9BBA4", "opacity": 1.0,
                     "hoverinfo": "skip", "showscale": False, "flatshading": False,
                     "name": "average head (fsaverage)" if place.helmet_ref else "head fitted to the electrodes",
                     "lighting": {"ambient": 0.55, "diffuse": 0.6, "specular": 0.05, "roughness": 0.9}})
        head_idx = len(data) - 1
    return helmet_idx, head_idx


def _shown_or_hidden(title: str, idx: Optional[int]) -> List[dict]:
    """The buttons that show or hide one surface ([] when it is not drawn)."""
    if idx is None:
        return []
    return [{"title": title, "group": "style", "active": 0, "buttons": [
        {"label": "Shown", "method": "restyle", "args": [{"visible": True}, [idx]]},
        {"label": "Hidden", "method": "restyle", "args": [{"visible": False}, [idx]]}]}]


def _flag_marks_3d(s: dict, sensors: List[dict], flags: Flags, tiles: List[G.Tiles], layer_of: Dict[str, int]) -> None:
    """A ring or square over each flagged channel's own tile (its tile's center lifted off the coil), over a
    bright halo."""
    center_of = _tile_centers(tiles, sensors)
    normal_of = {x["name"]: _unit_normal(x.get("ez")) for x in sensors}
    spacing = G.spacing_of(np.array([x["pos"] for x in sensors]))
    for key, symbol, color in MARKS:
        flagged = [n for n in (flags.names.get(key) or []) if n in center_of]
        if not flagged:
            continue
        p = np.array([center_of[n] + normal_of[n] * spacing * 0.08 for n in flagged])
        label = flags.labels.get(key, key)
        common = {"type": "scatter3d", "x": arr(p[:, 0], "f4"), "y": arr(p[:, 1], "f4"), "z": arr(p[:, 2], "f4"),
                  "mode": "markers", "showlegend": False}
        add_trace(s, dict(common, name=label, hoverinfo="skip",
                          marker={"symbol": symbol, "size": 11, "color": HALO, "line": {"width": 6, "color": HALO}}),
                  qc=True)
        add_trace(s, dict(common, name=label, text=[f"{n}: {label}" for n in flagged], hoverinfo="text",
                          marker={"symbol": symbol, "size": 9, "color": color, "line": {"width": 3, "color": color}}),
                  qc=True)


def _tile_centers(tiles: List[G.Tiles], sensors: List[dict]) -> Dict[str, np.ndarray]:
    """Each channel's tile center (the mean of its tile's vertices)."""
    center_of: Dict[str, np.ndarray] = {}
    for t in tiles:
        if not t.vertices:
            continue
        v = np.array(t.vertices)
        owners = np.array(t.owner)
        for o in np.unique(owners):
            center_of[sensors[o]["name"]] = v[owners == o].mean(axis=0)
    return center_of


def _unit_normal(ez) -> np.ndarray:
    """A coil's normal as a unit vector (zeros when unknown)."""
    ez = np.asarray(ez, dtype=float)
    return ez / np.linalg.norm(ez) if np.all(np.isfinite(ez)) and np.linalg.norm(ez) > 0 else np.zeros(3)


# ----------------------------------------------------------------------------------- the views of a card

#: The view buttons of a map card, in order: 3-D first (maps open in 3-D), then the 2-D map, then the boxes.
VIEWS = (("3d", "3-D"), ("2d", "2-D map"), ("boxes", "Boxes by brain area"))


def map_views(layers: Sequence[Layer], place: Place, flags: Flags = Flags(), *, help_2d: str, help_boxes: str,
              help_3d: str) -> Dict[str, List[dict]]:
    """Every view of one map card's key: {"3d": [spec], "2d": [spec per layer], "boxes": [spec]} (a view that
    cannot be drawn is left out)."""
    out: Dict[str, List[dict]] = {}
    c3 = coils_3d(layers, place, flags, help=help_3d) if place.sensors else None
    if c3 is not None:
        out["3d"] = [c3]
    two = [map_2d(layer, place, _flags_for(flags, layer), help=help_2d) for layer in layers]
    two = [x for x in two if x is not None]
    if two:
        out["2d"] = two
    bx = boxes(layers, place, flags, help=help_boxes)
    if bx is not None:
        out["boxes"] = [bx]
    return out


def _flags_for(flags: Flags, layer: Layer) -> Flags:
    names = set(layer.names)
    return Flags({k: [n for n in v if n in names] for k, v in flags.names.items()}, flags.labels)


def described_range(values) -> str:
    rng = G.value_range(values)
    return "" if rng is None else f"{num(rng[0])} to {num(rng[1])}"


__all__ = ["Flags", "Layer", "MARKS", "Place", "SIZE_2D", "SIZE_3D", "SIZE_BOXES", "VIEWS", "boxes", "coils_3d",
           "map_2d", "map_views"]
