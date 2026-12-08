"""Heartbeats and blinks, muscle and head motion (M3.3).

* :func:`long_trace`: a reference over the recording (an ECG or EOG channel, a
  component a plugin gave, the muscle z score) as data the page draws (``t``:
  "longtrace", :file:`assets/kinds.js`): every stored sample kept (in 32-bit
  floats with --float32-traces), drawn as the lowest and highest sample of each
  span at the screen's resolution and in full as one zooms in; the events as dots;
  with QC on, the threshold and the events above it. With --trace-envelope a
  trace of more than 4,000 samples keeps only its envelope (its first and last
  sample and the lowest and highest of each of 2,000 equal spans:
  :func:`meg_qc.plotting.lossy_arrays.envelope_indices`), each at its real time.
* :func:`mean_wave`: the reference's mean heartbeat or blink (and, for the ECG,
  the wave shifted to align with the heartbeats on the MEG channels).
* :func:`correlated`: each channel's mean heartbeat or blink, by brain area, for
  the channels most, moderately and least similar to the reference's (the
  similarity score: the correlation times the amplitude ratio), ONE figure with
  three buttons; the hover gives every score.
* :func:`components`: a plugin's class probabilities of every ICA component.
* :func:`head_displacement`, :func:`head_translation_rotation`,
  :func:`head_fit_quality`: today's head motion figures.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from meg_qc.report.figures.common import add_annotation, add_shape, arr, axis, num, spec
from meg_qc.report.palette import area_order
from meg_qc.report.measures import Correlated, Reference

#: The words of each reference kind.
WORDS = {"ecg": ("ECG", "heartbeat", "heartbeats"), "eog": ("EOG", "blink", "blinks")}


def reference_unit(ref: Reference) -> tuple:
    """(factor, unit, words) of a reference's signal: a recorded channel in µV, MNE's ECG reconstructed from
    the MEG channels in fT (MNE builds it in tesla from the magnetometers, or a CTF recording's axial
    gradiometers), a plugin's component in arbitrary units."""
    source = (ref.info.get("signal_source") or ref.info.get("recorded_or_reconstructed") or "").lower()
    if source == "recorded":
        return 1e6, "µV", "recorded"
    if "reconstructed" in source:
        return 1e15, "fT", "reconstructed by MNE from the MEG channels"
    return 1.0, "a.u.", f"a component {ref.info.get('signal_source_label') or source or 'a plugin'} chose"


def long_trace(y: np.ndarray, *, fs: float, t0: float = 0.0, x: Optional[np.ndarray] = None, name: str,
               hover: str, x_title: str, y_title: str, dtype: str = "f8", envelope: bool = False,
               events: Sequence[dict] = (), thresholds: Sequence[dict] = (), color: str = "@p:line.trace",
               height: int = 330, help: Optional[str] = None) -> dict:
    """See the module's text. ``events``: {x, y, name, qc, color, symbol, size}; ``thresholds``: {y, label}."""
    y = np.asarray(y, float)
    x, y, enveloped = _enveloped(y, x, fs, t0, envelope)
    s = spec([], {"xaxis": axis(x_title), "yaxis": axis(y_title, exponentformat="power"),
                  "margin": {"l": 10, "r": 10, "t": 26, "b": 10}, "showlegend": True,
                  "legend": {"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"},
                  "hovermode": "closest"}, kind="Line / spectrum", size=((520, 260), (1100, height)), help=help)
    s.update({"t": "longtrace", "y": arr(y, dtype), "fs": float(fs), "t0": float(t0), "name": name,
              "hover": hover, "color": color})
    if enveloped:
        s["envelope"] = True
    if x is not None:
        s["x"] = arr(np.asarray(x, float), dtype)
    s["events"] = _event_arrays(events)
    s["thresholds"] = [t for t in thresholds if t.get("y") is not None and np.isfinite(t["y"])]
    return s


def _enveloped(y: np.ndarray, x: Optional[np.ndarray], fs: float, t0: float, envelope: bool):
    """A trace as stored: its envelope (with each kept sample's time) when asked for and longer than twice the
    envelope's spans, else as it is; and whether it was enveloped."""
    from meg_qc.plotting.lossy_arrays import ENVELOPE_BINS, envelope_indices

    if not (bool(envelope) and y.size > 2 * ENVELOPE_BINS):
        return x, y, False
    keep = envelope_indices(y)
    x = (np.asarray(x, float) if x is not None else float(t0) + np.arange(y.size) / float(fs))[keep]
    return x, y[keep], True


def _event_arrays(events: Sequence[dict]) -> List[dict]:
    """The events that hold any, their times and values as arrays."""
    return [dict(ev, x=arr(np.asarray(ev["x"], float)), y=arr(np.asarray(ev["y"], float))) for ev in events
            if len(ev["x"])]


def reference_trace(ref: Reference, *, dtype: str = "f8", envelope: bool = False,
                    help: Optional[str] = None) -> Optional[dict]:
    if not len(ref.signal) or not np.isfinite(ref.fs):
        return None
    factor, unit, _words = reference_unit(ref)
    short, one, many = WORDS[ref.kind]
    y = ref.signal * factor
    ev = ref.events[(ref.events >= 0) & (ref.events < len(y))]
    events = [{"x": ev / ref.fs, "y": y[ev], "name": f"{one} found ({len(ev)})", "color": "@p:line.events",
               "size": 6}] if len(ev) else []
    return long_trace(y, fs=ref.fs, name=ref.channel, hover=f"%{{x:.3f}} s: %{{y:,.4~r}} {unit}<extra>{ref.channel}</extra>",
                      x_title="Time (s)", y_title=f"{ref.channel} ({unit})", dtype=dtype, envelope=envelope,
                      events=events, help=help)


def mean_wave(ref: Reference, *, help: Optional[str] = None) -> Optional[dict]:
    if not len(ref.wave) or not np.isfinite(ref.wave).any():
        return None
    factor, unit, words = reference_unit(ref)
    short, one, many = WORDS[ref.kind]
    # around zero, as the channels' mean waves: the shape is read, a channel's offset would only move the axis
    with np.errstate(all="ignore"):
        wave = (ref.wave - np.nanmean(ref.wave)) * factor
        shifted = None if ref.wave_shifted is None else (ref.wave_shifted - np.nanmean(ref.wave_shifted)) * factor
    data = [{"type": "scatter", "x": arr(ref.wave_time), "y": arr(wave), "mode": "lines",
             "line": {"width": 2.2, "color": "@p:line.trace"}, "name": f"Mean {one} of {ref.channel}",
             "hovertemplate": f"%{{x:.3f}} s: %{{y:,.4~r}} {unit}<extra>mean {one}</extra>"}]
    if ref.wave_shifted is not None and np.isfinite(ref.wave_shifted).any():
        data.append({"type": "scatter", "x": arr(ref.wave_time), "y": arr(shifted), "mode": "lines",
                     "line": {"width": 2.2, "color": "@p:line.trace2", "dash": "dash"},
                     "name": f"Shifted to the MEG channels' {many}",
                     "hovertemplate": f"%{{x:.3f}} s: %{{y:,.4~r}} {unit}<extra>shifted</extra>"})
    s = spec(data, {"xaxis": axis(f"Time from the {one} (s)"),
                    "yaxis": axis(f"Amplitude, its mean removed ({unit})", exponentformat="power"),
                    "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True,
                    "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"},
                    "hovermode": "x unified"}, kind="Line / spectrum", size=((360, 300), (560, 360)), help=help)
    if ref.kind == "ecg" and ref.wave_shifted is None:
        add_annotation(s, {"xref": "paper", "x": 0, "xanchor": "left", "yref": "paper", "y": 1.0, "yanchor": "bottom",
                           "showarrow": False, "font": {"size": 11, "color": "@u:warn"},
                           "text": "The mean heartbeat did not pass the shape check: no shifted wave"})
    return s


#: The three groups of channels: (label, start, end) as shares of the ranking by similarity.
THIRDS = (("Highest", 0), ("Middle", 1), ("Lowest", 2))


def correlated(c: Correlated, system: str, *, help: Optional[str] = None) -> Optional[dict]:
    """ONE figure of the channels' mean waves with three buttons: the third most, moderately and least similar
    to the reference's (today's split: the channels ranked by |similarity| and cut in three equal groups)."""
    if not len(c.names):
        return None
    short, one, many = WORDS[c.kind]
    # each wave around zero: its mean over the window removed (a channel's offset, as a CTF recording's stored
    # waves keep, would set the lines apart by their offsets and hide their shapes); the shape is what is read
    with np.errstate(all="ignore"):
        waves = c.waves - np.nanmean(c.waves, axis=1, keepdims=True)
    order = np.argsort(-np.abs(np.nan_to_num(c.similarity, nan=-np.inf)), kind="stable")
    third = len(order) // 3
    groups = [order[:third], order[third:2 * third], order[2 * third:]]
    data, owner = [], []
    for g, members in enumerate(groups):
        traces = _group_waves(c, waves, members, g)
        data += traces
        owner += [g] * len(traces)
    buttons = [_third_button(c, label, g, groups[g], owner) for g, (label, _k) in enumerate(THIRDS)]
    s = spec(data, {"xaxis": axis(f"Time from the {one} (s)"),
                    "yaxis": axis(f"Mean {one} on the channel, smoothed, its mean removed ({c.unit})",
                                  exponentformat="power"),
                    "margin": {"l": 10, "r": 10, "t": 10, "b": 10}, "showlegend": True,
                    "legend": {"groupclick": "togglegroup", "bgcolor": "rgba(0,0,0,0)", "tracegroupgap": 4},
                    "hovermode": "closest"}, kind="Line / spectrum", size=((480, 380), (980, 480)), help=help,
             shared={"wave_time": arr(c.time)})
    s["controls"] = [{"title": "Channels", "group": "view", "active": 0, "buttons": buttons}]
    return s


def _group_waves(c: Correlated, waves: np.ndarray, members, g: int) -> List[dict]:
    """The mean waves of one third of the channels, by brain area (an area's first line its legend entry), shown
    for the first third."""
    by_area = {}
    for i in members:
        by_area.setdefault(c.areas[i] or "Extra", []).append(i)
    data = []
    for area in area_order(list(by_area)):
        for k, i in enumerate(by_area[area]):
            name = c.names[i]
            data.append({"type": "scatter", "x": {"$ref": "wave_time"}, "y": arr(waves[i], "f4"), "mode": "lines",
                         "line": {"width": 1.2, "color": f"@p:area.{area}"}, "name": name if k else area,
                         "legendgroup": f"{g}-{area}", "showlegend": k == 0, "visible": g == 0,
                         "hovertemplate": (f"<b>{name}</b> ({area})<br>%{{x:.3f}} s: %{{y:,.3~r}} {c.unit}<br>"
                                           f"r {num(c.corr[i], 2)}, p {num(c.pval[i], 2)}, amplitude ratio "
                                           f"{num(c.amp_ratio[i], 2)}, similarity {num(c.similarity[i], 2)}"
                                           "<extra></extra>")})
    return data


def _third_button(c: Correlated, label: str, g: int, members, owner: List[int]) -> dict:
    """The button that shows one third of the channels, saying how many and their range of |similarity|."""
    sims = np.abs(c.similarity[members]) if len(members) else np.array([np.nan])
    return {"label": f"{label} third", "method": "restyle",
            "args": [{"visible": [o == g for o in owner]}, list(range(len(owner)))],
            "note": (f"{label} third: {len(members)} channels, |similarity| {num(np.nanmin(sims), 2)} to "
                     f"{num(np.nanmax(sims), 2)}")}


def components(df: pd.DataFrame, *, help: Optional[str] = None) -> Optional[dict]:
    prob = [c for c in df.columns if str(c).startswith("p_")]
    if df.empty or not prob:
        return None
    rows = _component_names(df)
    z = df[prob].apply(pd.to_numeric, errors="coerce").to_numpy(float).T
    label = _source_label(df)
    s = spec([{"type": "heatmap", "z": arr(z), "x": rows, "y": [c[2:] for c in prob], "zmin": 0, "zmax": 1,
               "colorscale": "Blues", "text": np.round(z, 2).tolist(), "texttemplate": "%{text}",
               "textfont": {"size": 10}, "colorbar": {"title": {"text": "probability", "side": "top"},
                                                      "thickness": 12, "outlinewidth": 0},
               "hovertemplate": "component %{x}<br>%{y}: %{z:.3f}<extra>" + label + "</extra>"}],
             {"xaxis": axis("ICA component (used for)", type="category", tickangle=-45),
              "yaxis": axis("class"), "margin": {"l": 10, "r": 10, "t": 10, "b": 10}},
             kind="Heatmap", size=((520, 300), (980, 380)), help=help)
    return s


def _component_names(df: pd.DataFrame) -> List[str]:
    """Each component's number, and what it was used for when it was."""
    used = df["used_for"].fillna("").astype(str) if "used_for" in df else pd.Series([""] * len(df))
    return [f"{int(c)}{'  (' + u + ')' if u else ''}" for c, u in zip(df["component"], used)]


def _source_label(df: pd.DataFrame) -> str:
    """The plugin that classified the components, as it names itself."""
    if "source_label" in df and df["source_label"].notna().any():
        return str(df["source_label"].dropna().iloc[0])
    return "The plugin"


# ----------------------------------------------------------------------------------- muscle and head motion

def muscle(df: pd.DataFrame, threshold: Optional[float], *, band=(110.0, 140.0), dtype: str = "f8",
           envelope: bool = False, help: Optional[str] = None) -> Optional[dict]:
    """The muscle z score over time (``band``: the frequencies whose envelope it scores), its events and threshold
    as QC."""
    if df is None or "scores_muscle" not in df or df["scores_muscle"].isna().all():
        return None
    t = pd.to_numeric(df["data_times"], errors="coerce").to_numpy(float)
    z = pd.to_numeric(df["scores_muscle"], errors="coerce").to_numpy(float)
    ev_t = pd.to_numeric(df.get("high_scores_muscle_times"), errors="coerce").dropna().to_numpy(float)
    ev_z = pd.to_numeric(df.get("high_scores_muscle"), errors="coerce").dropna().to_numpy(float)
    step = np.diff(t[: min(len(t), 2000)])
    fs = 1.0 / float(np.median(step)) if len(step) else 1.0
    regular = len(step) and np.allclose(np.diff(t), 1.0 / fs, rtol=1e-6, atol=1e-9)
    events = [{"x": ev_t, "y": ev_z, "name": f"muscle events ({len(ev_t)})", "qc": True, "color": "@p:flag.noisy",
               "size": 9}] if len(ev_t) else []
    thresholds = [{"y": float(threshold), "label": f"threshold z {num(threshold)}"}] if threshold is not None else []
    return long_trace(z, fs=fs, t0=float(t[0]), x=None if regular else t, name="Muscle z score",
                      hover="%{x:.3f} s: z %{y:,.3~r}<extra>muscle</extra>", x_title="Time (s)",
                      y_title=f"z score ({num(band[0])} to {num(band[1])} Hz envelope)", dtype=dtype, envelope=envelope, events=events,
                      thresholds=thresholds, help=help)


def head_displacement(df: pd.DataFrame, *, help: Optional[str] = None) -> Optional[dict]:
    if df is None or df.empty or "displacement" not in df:
        return None
    t = pd.to_numeric(df["t"], errors="coerce").to_numpy(float)
    data = [{"type": "scatter", "x": arr(t), "y": arr(pd.to_numeric(df["displacement"], errors="coerce")), "mode": "lines",
             "line": {"width": 1.6, "color": "@p:metric.Head"}, "name": "Displacement from the start",
             "hovertemplate": "%{x:.0f} s: %{y:.2f} mm<extra>displacement</extra>"},
            {"type": "scatter", "x": arr(t), "y": arr(pd.to_numeric(df["fd"], errors="coerce")), "mode": "lines",
             "line": {"width": 1.2, "color": "@p:line.trace"}, "name": "Framewise displacement",
             "xaxis": "x2", "yaxis": "y2", "hovertemplate": "%{x:.0f} s: %{y:.3f} mm<extra>framewise</extra>"}]
    s = spec(data, {"xaxis": {"anchor": "y", "matches": "x2", "showticklabels": False},
                    "yaxis": axis("Displacement (mm)", domain=[0.56, 1.0], rangemode="tozero"),
                    "xaxis2": axis("Time (s)", anchor="y2"), "yaxis2": axis("Framewise (mm)", domain=[0.0, 0.44],
                                                                            rangemode="tozero"),
                    "margin": {"l": 10, "r": 10, "t": 26, "b": 10}, "showlegend": True,
                    "legend": {"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"}},
             kind="Line / spectrum", size=((480, 420), (980, 520)), help=help)
    for col, yref in (("displacement_threshold_mm", "y"), ("fd_threshold_mm", "y2")):
        if col in df and df[col].notna().any():
            thr = float(pd.to_numeric(df[col], errors="coerce").dropna().iloc[0])
            add_shape(s, {"type": "line", "xref": "paper", "x0": 0, "x1": 1, "yref": yref, "y0": thr, "y1": thr,
                          "line": {"color": "@p:flag.threshold", "width": 1.2, "dash": "dash"}}, qc=True)
            add_annotation(s, {"xref": "paper", "x": 0, "xanchor": "left", "yref": yref, "y": thr, "yanchor": "bottom",
                               "text": f"threshold {num(thr)} mm", "showarrow": False,
                               "font": {"size": 11, "color": "@p:flag.threshold"}}, qc=True)
    return s


def head_translation_rotation(df: pd.DataFrame, *, help: Optional[str] = None) -> Optional[dict]:
    if df is None or df.empty or not {"x", "y", "z", "rot_x", "rot_y", "rot_z"} <= set(df.columns):
        return None
    t = arr(pd.to_numeric(df["t"], errors="coerce"))
    data = []
    for k, (col, name) in enumerate((("x", "x (right)"), ("y", "y (front)"), ("z", "z (up)"))):
        data.append({"type": "scatter", "x": t, "y": arr(pd.to_numeric(df[col], errors="coerce")), "mode": "lines",
                     "name": name, "legendgroup": "t", "line": {"width": 1.3, "color": f"@p:series.{k}"},
                     "hovertemplate": "%{x:.0f} s: %{y:.2f} mm<extra>" + name + "</extra>"})
    for k, (col, name) in enumerate((("rot_x", "about x"), ("rot_y", "about y"), ("rot_z", "about z"))):
        data.append({"type": "scatter", "x": t, "y": arr(pd.to_numeric(df[col], errors="coerce")), "mode": "lines",
                     "name": name, "legendgroup": "r", "xaxis": "x2", "yaxis": "y2",
                     "line": {"width": 1.3, "color": f"@p:series.{k + 3}"},
                     "hovertemplate": "%{x:.0f} s: %{y:.2f} degrees<extra>" + name + "</extra>"})
    return spec(data, {"xaxis": {"anchor": "y", "matches": "x2", "showticklabels": False},
                       "yaxis": axis("Translation (mm)", domain=[0.56, 1.0]), "xaxis2": axis("Time (s)", anchor="y2"),
                       "yaxis2": axis("Rotation (degrees)", domain=[0.0, 0.44]),
                       "margin": {"l": 10, "r": 10, "t": 26, "b": 10}, "showlegend": True,
                       "legend": {"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom",
                                  "bgcolor": "rgba(0,0,0,0)"}},
                kind="Line / spectrum", size=((420, 420), (620, 480)), help=help)


def head_fit_quality(df: pd.DataFrame, *, help: Optional[str] = None) -> Optional[dict]:
    if df is None or df.empty or not {"t", "gof", "err"} <= set(df.columns):
        return None
    t = arr(pd.to_numeric(df["t"], errors="coerce"))
    data = [{"type": "scatter", "x": t, "y": arr(pd.to_numeric(df["gof"], errors="coerce")), "mode": "lines",
             "name": "Goodness of fit", "line": {"width": 1.3, "color": "@p:metric.Head"},
             "hovertemplate": "%{x:.1f} s: %{y:.4f}<extra>goodness of fit</extra>"},
            {"type": "scatter", "x": t, "y": arr(1000 * pd.to_numeric(df["err"], errors="coerce")), "mode": "lines",
             "name": "Coil fit error", "xaxis": "x2", "yaxis": "y2", "line": {"width": 1.3, "color": "@p:line.trace"},
             "hovertemplate": "%{x:.1f} s: %{y:.2f} mm<extra>fit error</extra>"}]
    return spec(data, {"xaxis": {"anchor": "y", "matches": "x2", "showticklabels": False},
                       "yaxis": axis("Goodness of fit (0 to 1)", domain=[0.56, 1.0]),
                       "xaxis2": axis("Time (s)", anchor="y2"),
                       "yaxis2": axis("Fit error (mm)", domain=[0.0, 0.44], rangemode="tozero"),
                       "margin": {"l": 10, "r": 10, "t": 26, "b": 10}, "showlegend": True,
                       "legend": {"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom",
                                  "bgcolor": "rgba(0,0,0,0)"}},
                kind="Line / spectrum", size=((420, 420), (620, 480)), help=help)


def first_value(df: Optional[pd.DataFrame], column: str):
    if df is None or column not in df:
        return None
    values = df[column].dropna()
    return values.iloc[0] if len(values) else None


__all__ = ["THIRDS", "WORDS", "components", "correlated", "first_value", "head_displacement", "head_fit_quality",
           "head_translation_rotation", "long_trace", "mean_wave", "muscle", "reference_trace", "reference_unit"]
