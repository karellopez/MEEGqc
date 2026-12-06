"""What the dataset-level report pages and the calculation share of the old figure module (M3.3).

The subject report's figures are made by :mod:`meg_qc.report.figures`. What
stays here serves the calculation (``QC_derivative``, ``get_tit_and_unit``,
``assign_epoched_std_ptp_to_channels``) and the dataset QA and QC and the
multi-dataset QA and QC pages until their own steps replace them: the
settings tab of those pages and two controls of their 3-D maps.
"""
import configparser
import html
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go

from meg_qc.calculation.objects import QC_derivative  # noqa: F401 - the calculation imports it from here
from meg_qc.outputs import Found, read
from meg_qc.plotting.topomap_2d import COLORMAP_OPTIONS


def _add_solid_cap_toggle_to_3d_figure(fig: go.Figure, x_vals, y_vals, z_vals) -> None:

    """
    Add an optional solid-cap overlay to a 3D channel topomap.

    The cap is off by default and can be toggled on to improve spatial depth
    perception and channel occlusion, similar to an EEG-cap shell.
    """
    if fig is None:
        return

    xyz = np.column_stack([
        np.asarray(x_vals, dtype=float).reshape(-1),
        np.asarray(y_vals, dtype=float).reshape(-1),
        np.asarray(z_vals, dtype=float).reshape(-1),
    ])
    mask = np.all(np.isfinite(xyz), axis=1)
    xyz = xyz[mask]
    if xyz.shape[0] < 4:
        return

    point_trace_idx = len(fig.data) - 1
    # Inset the shell slightly so markers remain visually outside the cap.
    center = np.nanmean(xyz, axis=0, keepdims=True)
    inset_factor = 0.965
    cap_xyz = center + (xyz - center) * inset_factor

    fig.add_trace(
        go.Mesh3d(
            x=cap_xyz[:, 0],
            y=cap_xyz[:, 1],
            z=cap_xyz[:, 2],
            alphahull=0,
            color='#B0BEC5',
            opacity=1.0,
            hoverinfo='skip',
            showscale=False,
            name='Solid cap',
            visible=False,
            flatshading=True,
            lighting=dict(ambient=0.45, diffuse=0.55, specular=0.08, roughness=0.85, fresnel=0.03),
            lightposition=dict(x=100, y=120, z=220),
        )
    )
    cap_trace_idx = len(fig.data) - 1
    menus = list(fig.layout.updatemenus) if fig.layout.updatemenus else []
    menus.append(
        dict(
            type='buttons',
            direction='right',
            x=0.02,
            y=1.03,
            xanchor='left',
            yanchor='bottom',
            showactive=True,
            bgcolor='#F7FBFF',
            bordercolor='#2B6CB0',
            borderwidth=1.2,
            font=dict(size=12, color='#0F3D6E'),
            pad=dict(r=8, t=4, l=8, b=4),
            buttons=[
                dict(
                    label='Cap: Off',
                    method='restyle',
                    args=[{'visible': [True, False]}, [point_trace_idx, cap_trace_idx]],
                ),
                dict(
                    label='Cap: On',
                    method='restyle',
                    args=[{'visible': [True, True]}, [point_trace_idx, cap_trace_idx]],
                ),
            ],
        )
    )
    fig.update_layout(updatemenus=menus)


def _add_colormap_menu_3d(fig: go.Figure, trace_idx: int = 0) -> None:
    """Add a color-map dropdown to a 3D topomap (same options as the 2D maps).

    Default convention: high values red, low values blue (RdBu reversed).
    """
    # ``marker.colorscale`` is array-valued, so for a single-trace restyle the
    # value must be wrapped in a list — otherwise Plotly reads the color stops
    # as per-trace values and the option (e.g. Red-Blue) never re-applies.
    buttons = [
        dict(label=lab, method="restyle",
             args=[{"marker.colorscale": [cs], "marker.reversescale": [False]}, [trace_idx]])
        for lab, cs in COLORMAP_OPTIONS
    ]
    menus = list(fig.layout.updatemenus) if fig.layout.updatemenus else []
    # ``name`` becomes the control title in the report's external control panel.
    menus.append(dict(
        type="dropdown", name="Color map", direction="down", x=0.42, y=1.03,
        xanchor="left", yanchor="top", showactive=True, bgcolor="#F7FBFF",
        bordercolor="#2B6CB0", borderwidth=1.0, font=dict(size=11, color="#0F3D6E"),
        pad=dict(r=2, t=2, l=2, b=2), buttons=buttons,
    ))
    fig.update_layout(updatemenus=menus)


# QA reports must not reveal QC thresholds; keys/values containing one of these
# tokens are hidden from the QA-safe snapshot view.
QA_DISALLOWED_TOKENS = ("bad", "good", "reject", "flag", "exceed", "pass", "fail", "threshold")


# CSS shared by every report's Settings tab. Injected verbatim into each report
# template via a ``{settings_css}`` placeholder (f-string substitution does not
# re-scan the value, so the single braces below are safe).
SETTINGS_TAB_CSS = """
    .settings-snapshot .settings-intro { color: #334e68; font-size: 13px; margin: 4px 0 10px; }
    .settings-snapshot .settings-ds {
      margin: 16px 0 6px;
      font-size: 15px;
      color: #0f3d6e;
      border-left: 4px solid #2b6cb0;
      padding-left: 10px;
    }
    .settings-snapshot .settings-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 14px;
      margin-top: 8px;
    }
    .settings-card {
      border: 1px solid #d7e6f7;
      border-radius: 12px;
      background: #fbfdff;
      box-shadow: 0 3px 12px rgba(7, 41, 74, 0.06);
      overflow: hidden;
      min-width: 0;
    }
    .settings-card > summary {
      cursor: pointer;
      list-style: none;
      padding: 10px 14px;
      font-weight: 700;
      color: #0f3d6e;
      background: linear-gradient(135deg, #eaf3ff, #f5f9ff);
      border-bottom: 1px solid #e1edfa;
    }
    .settings-card > summary::-webkit-details-marker { display: none; }
    .settings-card > summary::before { content: "\\25B8  "; color: #2b6cb0; }
    .settings-card[open] > summary::before { content: "\\25BE  "; }
    .settings-card .settings-note { padding: 8px 14px; color: #51657d; font-style: italic; font-size: 13px; }
    table.settings-table { width: 100%; border-collapse: collapse; font-size: 13px; table-layout: fixed; }
    table.settings-table td {
      padding: 6px 12px;
      border-bottom: 1px solid #eef4fb;
      vertical-align: top;
    }
    table.settings-table td.set-key {
      color: #334e68;
      font-weight: 600;
      width: 46%;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    table.settings-table td.set-val {
      color: #0b1f33;
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
      overflow-wrap: anywhere;
      word-break: break-word;
    }
    .machine-readable { margin-top: 14px; max-width: 100%; }
    .machine-readable .mr-intro { color: #334e68; font-size: 13px; margin: 4px 0 8px; }
    .machine-readable .mr-box {
      max-width: 100%;
      max-height: 360px;
      overflow: auto;
      border: 1px solid #d8e4f3;
      border-radius: 10px;
      background: #f7fbff;
    }
    .machine-readable ul { list-style: none; margin: 0; padding: 0; }
    .machine-readable li {
      padding: 6px 12px;
      border-bottom: 1px solid #eef4fb;
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
      font-size: 12px;
      color: #0b1f33;
      overflow-wrap: anywhere;
      word-break: break-word;
      white-space: normal;
    }
    .machine-readable li:last-child { border-bottom: none; }
    .machine-readable code {
      overflow-wrap: anywhere;
      word-break: break-word;
      white-space: normal;
      background: none;
    }
"""


def default_settings_path() -> Optional[Path]:
    """The package's default ``settings.ini``: what a report's Settings tab
    shows when the analysis holds no settings snapshot (the snapshot itself
    is found through :mod:`meg_qc.outputs`, newest by the stamp in its name:
    :func:`meg_qc.plotting.meg_qc_plots.latest_settings_snapshot`)."""
    default = Path(__file__).resolve().parent.parent / "settings" / "settings.ini"
    return default if default.exists() else None


def parse_ini_settings_to_sections(
    settings,
    *,
    disallowed_tokens: Optional[Sequence[str]] = None,
    sections: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Parse an .ini settings file into a structured, render-ready snapshot.

    ``settings`` is an output (a settings snapshot or a GQI attempt's
    settings, a :class:`meg_qc.outputs.Found`, read through
    :func:`meg_qc.outputs.read`) or the path of the package's own settings
    file (:func:`default_settings_path`), or None.

    Returns ``{"source": <file name or None>, "sections": [...]}`` where each
    section is either ``{"name": str, "items": [(key, value), ...]}`` or, when a
    section is fully filtered out, ``{"name": str, "note": str}``.

    ``disallowed_tokens`` hides any key/value containing one of the tokens (used
    for the QA-safe view so QC thresholds never leak into QA reports).
    ``sections`` restricts and orders which sections are shown (defaults to the
    file's own order). Parsing via ``configparser`` keeps values containing
    commas/equals intact, unlike re-splitting a flattened text snapshot.
    """
    if settings is None:
        return {"source": None, "sections": []}
    p = Path(settings.path) if isinstance(settings, Found) else Path(settings)
    if not p.exists():
        return {"source": None, "sections": []}
    parser = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    try:
        if isinstance(settings, Found):
            parser.read_file(io.StringIO(read(settings), newline=None), source=p.name)
        else:
            parser.read(p, encoding="utf-8")
    except Exception:
        return {"source": p.name, "sections": []}

    tokens = tuple(t.lower() for t in (disallowed_tokens or ()))
    order = list(sections) if sections is not None else parser.sections()
    out_sections: List[Dict[str, Any]] = []
    for section in order:
        if section not in parser:
            continue
        raw = list(parser.items(section))
        if not raw:
            continue  # genuinely empty section — skip in every mode
        items: List[Tuple[str, str]] = []
        for key, value in raw:
            if tokens and (any(t in key.lower() for t in tokens)
                           or any(t in str(value).lower() for t in tokens)):
                continue
            items.append((key, value))
        if items:
            out_sections.append({"name": section, "items": items})
        elif tokens:
            # Had settings, but all were QA-sensitive and hidden from this view.
            out_sections.append({"name": section, "note": "QA-safe settings view active"})
    return {"source": p.name, "sections": out_sections}


def render_settings_cards(snapshot: Optional[Dict[str, Any]], *, heading: Optional[str] = None) -> str:
    """Render one structured snapshot as a grid of collapsible key/value cards."""
    if not snapshot or not snapshot.get("sections"):
        head = f"<h3 class='settings-ds'>{html.escape(heading)}</h3>" if heading else ""
        return head + "<p class='settings-note'>No settings could be located for this analysis.</p>"

    cards: List[str] = []
    for section in snapshot["sections"]:
        name = html.escape(str(section.get("name", "")))
        if "items" in section:
            rows = "".join(
                f"<tr><td class='set-key'>{html.escape(str(k))}</td>"
                f"<td class='set-val'>{html.escape(str(v)) if str(v).strip() else '<em>(empty)</em>'}</td></tr>"
                for k, v in section["items"]
            )
            cards.append(
                "<details class='settings-card' open>"
                f"<summary>{name}</summary>"
                f"<table class='settings-table'><tbody>{rows}</tbody></table>"
                "</details>"
            )
        else:
            note = html.escape(str(section.get("note", "")))
            cards.append(
                "<details class='settings-card'>"
                f"<summary>{name}</summary>"
                f"<div class='settings-note'>{note}</div>"
                "</details>"
            )

    parts: List[str] = []
    if heading:
        parts.append(f"<h3 class='settings-ds'>{html.escape(heading)}</h3>")
    src = snapshot.get("source")
    if src:
        parts.append(f"<p class='settings-intro'>Source: <code>{html.escape(str(src))}</code></p>")
    parts.append(f"<div class='settings-grid'>{''.join(cards)}</div>")
    return "".join(parts)


def render_machine_readable_subsection(
    rows: Sequence[str],
    *,
    intro: Optional[str] = None,
    max_lines: int = 300,
) -> str:
    """Render a machine-readable input list that always fits its box.

    Long paths wrap inside a bordered, scrollable box so the text never spills
    beyond the report column or window.
    """
    rows = [str(r) for r in rows]
    if not rows:
        inner = "<p class='settings-note'>No machine-readable inputs were consumed.</p>"
    else:
        visible = rows[:max_lines]
        hidden = max(0, len(rows) - max_lines)
        items = "".join(f"<li><code>{html.escape(r)}</code></li>" for r in visible)
        if hidden > 0:
            items += f"<li>... {hidden} additional entries omitted for brevity.</li>"
        inner = f"<div class='mr-box'><ul>{items}</ul></div>"
    intro_html = f"<p class='mr-intro'>{html.escape(intro)}</p>" if intro else ""
    return (
        "<div class='machine-readable'>"
        "<h3>Machine-readable input</h3>"
        f"{intro_html}{inner}"
        "</div>"
    )


def build_settings_tab_html(
    snapshots: Sequence[Tuple[Optional[str], Dict[str, Any]]],
    *,
    intro: Optional[str] = None,
    machine_readable_rows: Optional[Sequence[str]] = None,
    machine_readable_intro: Optional[str] = None,
) -> str:
    """Assemble a full Settings tab: snapshot card-grids + machine-readable subsection.

    ``snapshots`` is a sequence of ``(heading, snapshot_dict)`` pairs; pass
    ``heading=None`` for a single unlabelled snapshot.
    """
    parts: List[str] = ["<section class='settings-snapshot'>", "<h2>Settings snapshot</h2>"]
    if intro:
        parts.append(f"<p class='settings-intro'>{html.escape(intro)}</p>")
    if snapshots:
        for heading, snap in snapshots:
            parts.append(render_settings_cards(snap, heading=heading))
    else:
        parts.append("<p class='settings-note'>No settings snapshot is available.</p>")
    if machine_readable_rows is not None:
        parts.append(render_machine_readable_subsection(machine_readable_rows, intro=machine_readable_intro))
    parts.append("</section>")
    return "".join(parts)


def get_tit_and_unit(m_or_g: str, psd: bool = False):

    """
    Return title and unit for a given type of data (magnetometers or gradiometers) and type of plot (psd or not)
    
    Parameters
    ----------
    m_or_g : str
        'mag' or 'grad'
    psd : bool, optional
        True if psd plot, False if not, by default False

    Returns
    -------
    m_or_g_tit : str
        'Magnetometers' or 'Gradiometers'
    unit : str
        'T' or 'T/m' or 'T/Hz' or 'T/m / Hz'

    """
    
    if m_or_g=='mag':
        m_or_g_tit='Magnetometers'
        if psd is False:
            unit='Tesla'
        elif psd is True:
            unit='Tesla/Hz'
    elif m_or_g=='grad':
        m_or_g_tit='Gradiometers'
        if psd is False:
            unit='Tesla/m'
        elif psd is True:
            unit='Tesla/m / Hz'
    elif m_or_g=='eeg':
        m_or_g_tit='EEG channels'
        if psd is False:
            unit='Volts'
        elif psd is True:
            unit='Volts/Hz'
    elif m_or_g == 'ECG':
        m_or_g_tit = 'ECG channel'
        unit = 'V'
    elif m_or_g == 'EOG':
        m_or_g_tit = 'EOG channel'
        unit = 'V'
    else:
        m_or_g_tit = '?'
        unit='?'

    return m_or_g_tit, unit


def assign_epoched_std_ptp_to_channels(what_data, chs_by_lobe, df_std_ptp):

    """
    Assign std or ptp values of each epoch as list to each channel.
    This is done for easier plotting when need to plot epochs per channel and also color coded by lobes.

    Parameters
    ----------
    what_data : str
        'peaks' for peak-to-peak amplitudes or 'stds'
    chs_by_lobe : dict
        dictionary with channel objects sorted by lobe.
    df_std_ptp : pd.DataFrame
        Data Frame containing std or ptp value for each channel and each epoch


    Returns
    -------
    chs_by_lobe : dict
        updated dictionary with channel objects sorted by lobe - with info about std or ptp of epochs.
    """

    if what_data=='peaks':
        #Add the data about std of each epoch (as a list, 1 std for 1 epoch) into each channel object inside the chs_by_lobe dictionary:
        for lobe in chs_by_lobe:
            for ch in chs_by_lobe[lobe]:
                ch.ptp_epoch = df_std_ptp.loc[ch.name].values
    elif what_data=='stds':
        for lobe in chs_by_lobe:
            for ch in chs_by_lobe[lobe]:
                ch.std_epoch = df_std_ptp.loc[ch.name].values
    else:
        print('what_data should be either peaks or stds')

    return chs_by_lobe

