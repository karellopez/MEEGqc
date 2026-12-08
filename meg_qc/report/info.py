"""About a report: the report information and the settings viewer (M3.3).

* :func:`report_information`: when the report was built and by which MEEGqc,
  which MEEGqc computed what it shows (each recording's summary says), the
  calculation's command, software and machine (the header of its newest log),
  the GQI attempts, the report's own command and options; the header of the
  calculation's newest run log is :func:`calculation_header` (the subject and
  the dataset reports read it alike).
* :func:`settings_viewer`: every setting the calculation used, by section in the
  order the MEEGqc app's settings window shows them, with its value, its default
  in the package's settings.ini, a mark when the two differ and its description
  from that file's comments; a search box, "only the changed ones", and buttons
  that copy and download the exact .ini (the page's script, which works on a page
  opened from a file); and every GQI attempt's settings. The page marks the
  changed settings and counts them, from each row's value and default: a
  conversion between file layouts rewrites the ``output_format`` row's value
  (:data:`meg_qc.outputs.report_row.SETTINGS_ROW`) and nothing else, so nothing
  else of the report may follow from that value.
"""
from __future__ import annotations

import datetime as dt
import html
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

E = html.escape
#: The package's own settings file: the defaults and the descriptions.
PACKAGE_INI = Path(__file__).resolve().parents[1] / "settings" / "settings.ini"


def meegqc_version() -> str:
    try:
        from importlib.metadata import version

        return version("meg_qc")
    except Exception:  # noqa: BLE001 - a source tree without metadata
        return "unknown"


def parse_ini_with_comments(text: str) -> List[Tuple[str, List[Tuple[str, str, str]]]]:
    """[(section, [(key, value, description)])] in the file's order: the comment lines just above a key are
    its description."""
    out: List[Tuple[str, List[Tuple[str, str, str]]]] = []
    section, rows, pending = None, [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            pending = []
            continue
        if line.startswith("[") and line.endswith("]"):
            if section is not None:
                out.append((section, rows))
            section, rows, pending = line[1:-1], [], []
            continue
        if line.startswith(("#", ";")):
            pending.append(line.lstrip("#; ").rstrip())
            continue
        if "=" in line and section is not None:
            key, value = line.split("=", 1)
            rows.append((key.strip(), value.strip(), " ".join(pending).strip()))
            pending = []
    if section is not None:
        out.append((section, rows))
    return out


def _norm(value: str) -> str:
    return re.sub(r"\s*,\s*", ",", str(value).strip()).lower()


def settings_model(text: str) -> List[Tuple[str, List[dict]]]:
    """Each section of an .ini text, its settings with their defaults and descriptions (see the module's text)."""
    package = parse_ini_with_comments(PACKAGE_INI.read_text(encoding="utf-8")) if PACKAGE_INI.exists() else []
    defaults = {(s, k.lower()): (v, d) for s, rows in package for k, v, d in rows}
    order = [s for s, _rows in package]
    used = parse_ini_with_comments(text)
    used.sort(key=lambda sr: (sr[0] != "GENERAL", order.index(sr[0]) if sr[0] in order else 999))
    model = []
    for section, rows in used:
        items = []
        for key, value, _desc in rows:
            default, desc = defaults.get((section, key.lower()), (None, ""))
            items.append({"key": key, "value": value, "default": default, "desc": desc,
                          "changed": default is not None and _norm(default) != _norm(value)})
        model.append((section, items))
    return model


def settings_viewer(text: Optional[str], file_name: str, element_id: str,
                    attempts: Sequence[Tuple[int, str, str]] = ()) -> Tuple[str, str]:
    """(HTML of the viewer, the element holding the .ini's text). ``attempts``: (attempt, file name, text) of
    each GQI attempt's settings."""
    if not text:
        return "<p class='note'>The analysis holds no snapshot of the settings the calculation used.</p>", ""
    model = settings_model(text)
    n = sum(len(rows) for _s, rows in model)
    sections = [_section_html(section, rows) for section, rows in model]
    tools = (f"<div class='set-tools'><input type='search' class='settings-search' "
             f"placeholder='Search the settings: a key, a value or a description' aria-label='Search the settings'>"
             f"<label class='muted'><input type='checkbox' class='settings-changed'> only the "
             f"<span class='set-changed-total'></span> changed from the defaults</label><span class='settings-count muted' aria-live='polite'></span>"
             f"<button type='button' class='tool' data-copy-ini data-src='{element_id}'>Copy the .ini</button>"
             f"<button type='button' class='tool' data-download-ini data-src='{element_id}' "
             f"data-name='{E(file_name)}'>Download the .ini</button></div>")
    intro = (f"<p class='note'>The settings the calculation used, as it saved them in <code>{E(file_name)}</code>: "
             f"{n} settings in {len(model)} sections, in the order the MEEGqc app's settings window shows them, each "
             f"beside its default in the package's settings.ini (MEEGqc {E(meegqc_version())}) and its description. "
             f"Changed from the defaults: <span class='set-changed-total'></span>.</p>")
    gqi = [_attempt_html(attempt, name, gtext) for attempt, name, gtext in attempts]
    # The .ini as a JSON string: an element's text is read as it is (HTML's entities are not), and JSON's escapes
    # keep the page ASCII.
    held = json.dumps(text, ensure_ascii=True).replace("</", "<\\/")
    raw = f'<script type="application/json" id="{element_id}">{held}</script>'
    return intro + tools + f"<div class='set-sections'>{''.join(sections)}</div>" + "".join(gqi), raw


def _section_html(section: str, rows: List[dict]) -> str:
    """One section of the settings: its name, how many settings (and, written by the page, how many changed),
    and its rows."""
    items = [_setting_row(r) for r in rows]
    return (f"<section class='set-section'><h3><span>[{E(section)}]</span><span class='muted'>"
            f"{len(rows)} settings<span class='set-n-changed'></span></span></h3>"
            f"<table class='set-table'><tbody>{''.join(items)}</tbody></table></section>")


def _setting_row(r: dict) -> str:
    """One setting: its key, its value and, beside them, its default and description. The row holds its default
    as the page compares it (``data-default``, none for a setting the package does not have): the page marks it
    changed when its value differs."""
    if r["default"] is None:
        default, held = "<span class='def'>not in the package's settings.ini</span>", ""
    else:
        default = f"<span class='def'>default {E(r['default']) or '(empty)'}</span>"
        held = f" data-default='{E(_norm(r['default']))}'"
    # The key and value cells are the settings row a conversion between layouts changes for output_format
    # (meg_qc.outputs.report_row.SETTINGS_ROW): nothing between them.
    return (f"<tr class='set-row'{held}>"
            f"<td class='set-key'>{E(r['key'])}</td><td class='set-val'>{E(r['value']) or '(empty)'}</td>"
            f"<td class='set-about'>{default}"
            + (f"<span class='set-desc'>{E(r['desc'])}</span>" if r["desc"] else "") + "</td></tr>")


def _attempt_html(attempt: int, name: str, text: str) -> str:
    """A GQI attempt's settings: each setting, its value and the package's default (a table of the report's own
    rule: whole up to its row limit, never scrolling sideways)."""
    from meg_qc.report.markup import table

    rows = [[f"<code>[{E(s)}] {E(r['key'])}</code>", E(r["value"]), E(r["default"] or "")]
            for s, rr in settings_model(text) for r in rr]
    return (f"<h4>GQI attempt {attempt}: <code>{E(name)}</code></h4>"
            + table(["Setting", "Value", "Package default"], rows, num_cols=(1, 2), keep_empty=True))


def log_header(path: Optional[Path]) -> Dict[str, str]:
    """The header of a MEEGqc run log: when it started, the versions, the command, the machine, the output."""
    if path is None or not Path(path).exists():
        return {}
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[:24]
    out = {"file": Path(path).name}
    if lines:
        m = re.search(r"started (\S+)", lines[0])
        if m:
            out["started"] = m.group(1).replace("T", " ")
    software = []
    for line in lines[1:]:
        text = line.strip()
        if not text:
            break
        if ":" in text and not text.startswith(("MEEGqc ", "Python ")):
            key, value = text.split(":", 1)
            out[key.strip().lower()] = value.strip()
        else:
            software.append(text)
    if software:
        out["software"] = "; ".join(software)
    return out


def calculation_header(inventory) -> Dict[str, str]:
    """The header of the calculation's newest run log (its kind of run, as meg_qc.calculation.meg_qc_pipeline
    names it); {} without one."""
    logs = [f for f in inventory.found if f.kind == "run_log" and f.param("run") == "calculation"]
    if not logs:
        return {}
    return log_header(max(logs, key=lambda f: (f.param("started") or "", f.param("n") or "")).path)


def now() -> str:
    """The local time now, as the report information writes when a report was built."""
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def report_information(*, built: str, calc: Dict[str, str], summaries: Sequence[dict], attempts: Sequence[dict],
                       report_command: str, options: Sequence[Tuple[str, str]], parts_note: str) -> str:
    """The report information block (see the module's text), as a definition list."""
    rows = [("Built", f"{E(built)} by MEEGqc {E(meegqc_version())}"),
            ("Calculation", _calculation_words(calc, summaries))] + _run_log_rows(calc)
    for a in attempts:
        rows.append((f"GQI attempt {a['attempt']}", E(a.get("text", ""))))
    rows.append(("Report command", f"<code>{E(report_command)}</code>"))
    for label, value in options:
        rows.append((label, value))
    if parts_note:
        rows.append(("Parts", parts_note))
    return "<dl class='facts'>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows) + "</dl>"



def _calculation_words(calc: Dict[str, str], summaries: Sequence[dict]) -> str:
    """The MEEGqc versions that calculated (and summarized, when another) and when the calculation started."""
    versions = sorted({str(s.get("meegqc_version")) for s in summaries if s.get("meegqc_version")})
    summarized = sorted({str(s.get("summarized_by")) for s in summaries if s.get("summarized_by")})
    return (f"MEEGqc {E(', '.join(versions) or 'unknown')}" +
            (f", summarized by {E(', '.join(summarized))}" if summarized and summarized != versions else "") +
            (f"; started {E(calc['started'])}" if calc.get("started") else ""))


#: What the report information says of the calculation's run log: (its key, label, as code). Not its file layout:
#: the settings show it (output_format), in the row a conversion between layouts rewrites.
_RUN_LOG = (("command", "Calculation command", True), ("software", "Software and machine", False),
            ("output", "Output", True))


def _run_log_rows(calc: Dict[str, str]) -> List[Tuple[str, str]]:
    """The calculation's command, software and machine and output, those its run log holds."""
    return [(label, f"<code>{E(calc[key])}</code>" if code else E(calc[key]))
            for key, label, code in _RUN_LOG if calc.get(key)]


__all__ = ["PACKAGE_INI", "calculation_header", "log_header", "meegqc_version", "now", "parse_ini_with_comments", "report_information",
           "settings_model", "settings_viewer"]
