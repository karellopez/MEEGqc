"""How released versions wrote a report's settings table (1.0.8 to 1.2.0, ``meg_qc.plotting.universal_plots`` of
those versions, deleted with the old report code in 3.3c3): the conversion between file layouts still finds and
rewrites the settings row of such a report (:mod:`meg_qc.outputs.report_row`), and its tests make such reports with
this copy (tests/fixtures/convert_trees.py)."""
from __future__ import annotations

import configparser
import html
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from meg_qc.outputs import Found, read


# QA reports must not reveal QC thresholds; keys/values containing one of these
# tokens are hidden from the QA-safe snapshot view.
QA_DISALLOWED_TOKENS = ("bad", "good", "reject", "flag", "exceed", "pass", "fail", "threshold")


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
    file (the package's settings.ini), or None.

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
            continue  # genuinely empty section: skip in every mode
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
