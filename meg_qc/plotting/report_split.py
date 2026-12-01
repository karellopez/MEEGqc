"""A report page written as a folder of pages, one per top tab (the report
option ``split_output``, M3.1f).

Every report page (subject, dataset QA and QC, multi-dataset QA and QC) is
made of the same parts, in this order: its head with the installed plotly's
plotly.js (:func:`meg_qc.plotting.plotly_bundle.plotly_js_html`), its header,
its row of top tab buttons (:func:`meg_qc.plotting.report_page.tab_row_html`),
the tabs' panels one after another, the end of its body
(:data:`~meg_qc.plotting.report_page.BODY_END_HTML`), its plot templates and
figure payloads (:func:`meg_qc.plotting.lazy_figures.payload_script_tags_html`)
and its script. :func:`fill_folder` cuts a page built as always into:

* ``index.html``: the page with its first tab and its Settings tab, and
  before the tab row the list of the other files, each with its size;
* ``NN-<tab>.html`` for each other tab, numbered in the page's order: the
  page with that tab alone, open, and before the tab row the links to the
  index and to the previous and next tab;
* ``plotly-<version>.min.js``: the plotly.js the page holds, as a file
  (:func:`meg_qc.plotting.plotly_bundle.plotly_js_file`), which every page
  loads by its name instead of holding it.

Each file holds the payloads of the figures in its panels and the plot
templates those name, in the page's order, and nothing else of the page
changes (every file is written as the single page is, in the platform's
line endings, so the folder is its page on every system): the tab buttons of the tabs another file holds become links to
that file (``a.tab-link``, styled as the page styles its tab buttons), and
the open tab's panel and button are the active ones. So every figure of the
folder is the page's, drawn by the page's own script.
"""
from __future__ import annotations

import html
import os
import re
from pathlib import Path
from typing import Dict, List, NamedTuple, Sequence, Tuple

from meg_qc.outputs.files import os_path
from meg_qc.outputs.formats import SPLIT_INDEX
from meg_qc.outputs.split_reports import drop_other_form, write_folder, write_page
from meg_qc.plotting.plotly_bundle import plotly_js_file, plotly_js_html
from meg_qc.plotting.report_page import BODY_END_HTML

#: The row of top tab buttons (report_page.tab_row_html).
_ROW = '<div class="tab-row">'
#: A top tab's button in that row.
_BUTTON = re.compile(r"<button class='tab-btn( active)?' data-target='([^']+)'>(.*?)</button>")
#: A plot template's or a figure payload's script element.
_SCRIPT = re.compile(r"<script id='([^']+)'( class='plot-template')? type='application/json'>")
#: A figure placeholder's payload.
_USES = re.compile(r"data-payload-id='([^']+)'")
#: The first line of every page's script (report_page._SCRIPT_OPEN_JS).
_SCRIPT_OPEN = "\n  <script>\n    (function() {"
#: The label of the tab the index holds besides the first.
SETTINGS = "Settings"
#: Styles of the folder's own parts: a tab of another file, the list of the
#: files, the links to the other pages.
_STYLE = """\
  <style>
    a.tab-link {{ display: inline-block; text-decoration: none; }}
    .split-nav {{ margin: 12px 0 4px; font-size: 14px; line-height: 1.5; }}
    .split-nav ul {{ margin: 6px 0 0 18px; padding: 0; }}
{tab_style}
  </style>
"""


class _Tab(NamedTuple):
    target: str
    label: str
    start: int
    end: int


class _Script(NamedTuple):
    ident: str
    template: bool
    start: int
    end: int


class _Page(NamedTuple):
    """Where a page's parts are (string positions)."""

    bundle: Tuple[int, int]
    head_end: int
    row: Tuple[int, int]
    tabs: List[_Tab]
    body_end: int
    scripts: List[_Script]
    script: int


def _parts(page: str) -> _Page:
    bundle = plotly_js_html()
    at = page.index(bundle)
    head_end = page.index("</head>", at)
    row = page.index(_ROW, head_end)
    row_start = page.rindex("\n", 0, row) + 1
    row_end = page.index("</div>", row) + len("</div>")
    buttons = [(m.group(2), m.group(3)) for m in _BUTTON.finditer(page, row, row_end)]
    starts = [page.index(f"<div id='{target}' class='tab-content", row_end) for target, _ in buttons]
    body_end = page.index(BODY_END_HTML, starts[-1])
    # The last panel ends before the line break that ends the panels.
    last_end = body_end - 1 if page[body_end - 1] == "\n" else body_end
    tabs = [_Tab(target, label, start, end)
            for (target, label), start, end in zip(buttons, starts, starts[1:] + [last_end])]
    script = page.index(_SCRIPT_OPEN, body_end)
    scripts = [_Script(m.group(1), bool(m.group(2)), m.start(), page.index("</script>", m.end()) + len("</script>"))
               for m in _SCRIPT.finditer(page, body_end, script)]
    return _Page((at, at + len(bundle)), head_end, (row_start, row_end), tabs, body_end, scripts, script)


def slug(label: str) -> str:
    """A tab's label as the name of its file (``Combined (mag+grad)`` gives
    ``combined-mag-grad``)."""
    return re.sub(r"[^a-z0-9]+", "-", html.unescape(label).lower()).strip("-") or "tab"


def _tab_style(page: str) -> str:
    """The page's own style of its tab buttons, given to the links of the
    tabs another file holds (each kind of page styles them its own way)."""
    rules = re.findall(r"\n( *)\.tab-btn \{([^}]*)\}", page[:page.index("</head>")])
    return "\n".join(f"{indent}a.tab-link {{{body}}}" for indent, body in rules)


def _uses(page: str, parts: _Page, tabs: Sequence[_Tab]) -> List[_Script]:
    """The plot templates and payloads the figures of ``tabs`` need, in the
    page's order."""
    ids = {m.group(1) for tab in tabs for m in _USES.finditer(page, tab.start, tab.end)}
    payloads = [s for s in parts.scripts if not s.template and s.ident in ids]
    templates = [s for s in parts.scripts if s.template
                 and any(page.find(f'"{s.ident}"', p.start, p.end) >= 0 for p in payloads)]
    return templates + payloads


def _file_names(tabs: Sequence[_Tab]) -> Dict[str, str]:
    """Each tab's file: the first and Settings in the index, the others
    numbered in the page's order."""
    names = {tabs[0].target: SPLIT_INDEX}
    others = [tab for tab in tabs[1:] if tab.label != SETTINGS]
    names.update({tab.target: f"{n:02d}-{slug(tab.label)}.html" for n, tab in enumerate(others, start=1)})
    names.update({tab.target: SPLIT_INDEX for tab in tabs if tab.label == SETTINGS})
    return names


def _row(tabs: Sequence[_Tab], names: Dict[str, str], here: str, open_target: str) -> str:
    """The tab row of the file ``here``: its own tabs as buttons (the open
    one active), the others as links to their files."""
    items = []
    for tab in tabs:
        if names[tab.target] != here:
            items.append(f"<a class='tab-link' href='{names[tab.target]}'>{tab.label}</a>")
            continue
        active = " active" if tab.target == open_target else ""
        items.append(f"<button class='tab-btn{active}' data-target='{tab.target}'>{tab.label}</button>")
    return f'      <div class="tab-row">\n        {"".join(items)}\n      </div>'


def _size(nbytes: int) -> str:
    return f"{nbytes / 1e6:.1f} MB" if nbytes >= 100_000 else f"{max(1, round(nbytes / 1e3))} kB"


def _list_html(others: Sequence[Tuple[_Tab, str]], sizes: Dict[str, int]) -> str:
    """The index's list of the folder's other pages, each with its size."""
    if not others:
        return ("      <nav class='split-nav'><p>This report is split into one file per tab; it has no tab "
                "beyond those below.</p></nav>\n")
    items = "".join(f"<li><a href='{name}'>{tab.label}</a> ({_size(sizes[name])})</li>" for tab, name in others)
    return ("      <nav class='split-nav'><p>This report is split into one file per tab. The first tab and "
            f"the settings are below; each other tab is a page of its own (keep the folder whole: every page "
            f"loads plotly.js from it):</p><ul>{items}</ul></nav>\n")


def _links_html(others: Sequence[Tuple[_Tab, str]], k: int) -> str:
    """A tab page's links: to the index, and to the previous and next tab."""
    first = "<a href='index.html'>Index (the first tab and the settings)</a>"
    before = others[k - 1] if k > 0 else None
    after = others[k + 1] if k + 1 < len(others) else None
    links = [first]
    if before is not None:
        links.append(f"Previous: <a href='{before[1]}'>{before[0].label}</a>")
    if after is not None:
        links.append(f"Next: <a href='{after[1]}'>{after[0].label}</a>")
    return f"      <nav class='split-nav'><p>{' | '.join(links)}</p></nav>\n"


def _write_file(path: Path, page: str, parts: _Page, *, script_src: str, style: str, before_row: str,
                tabs: Sequence[_Tab], all_tabs: Sequence[_Tab], names: Dict[str, str], open_target: str) -> int:
    """Write one file of the folder: the page with ``tabs`` alone (``open_target``
    the open one), ``before_row`` before its tab row. Returns its size."""
    here = names[tabs[0].target]
    scripts = _uses(page, parts, tabs)
    first_script = parts.scripts[0].start if parts.scripts else parts.script
    last_script = parts.scripts[-1].end if parts.scripts else parts.script
    with open(os_path(os.fspath(path)), "w", encoding="utf-8") as fh:
        fh.write(page[:parts.bundle[0]])
        fh.write(script_src)
        fh.write(page[parts.bundle[1]:parts.head_end])
        fh.write(style)
        fh.write(page[parts.head_end:parts.row[0]])
        fh.write(before_row)
        fh.write(_row(all_tabs, names, here, open_target))
        fh.write(page[parts.row[1]:all_tabs[0].start])
        for tab in tabs:
            panel = page[tab.start:tab.end]
            if tab.target == open_target and tab is not all_tabs[0]:
                panel = panel.replace(f"<div id='{tab.target}' class='tab-content'>",
                                      f"<div id='{tab.target}' class='tab-content active'>", 1)
            fh.write(panel)
        fh.write(page[all_tabs[-1].end:first_script])
        for script in scripts:
            fh.write(page[script.start:script.end])
        fh.write(page[last_script:])
    return os.path.getsize(os_path(os.fspath(path)))


def fill_folder(page: str, folder: Path) -> None:
    """Write the split form of the report ``page`` (built as always) into
    ``folder`` (see the module's docstring)."""
    parts = _parts(page)
    name, bundle = plotly_js_file()
    with open(os_path(os.fspath(folder / name)), "w", encoding="utf-8") as fh:
        fh.write(bundle)
    script_src = f'<script src="{name}"></script>'
    style = _STYLE.format(tab_style=_tab_style(page))
    names = _file_names(parts.tabs)
    others = [(tab, names[tab.target]) for tab in parts.tabs if names[tab.target] != SPLIT_INDEX]
    sizes = {}
    for k, (tab, file_name) in enumerate(others):
        sizes[file_name] = _write_file(folder / file_name, page, parts, script_src=script_src, style=style,
                                       before_row=_links_html(others, k), tabs=[tab], all_tabs=parts.tabs,
                                       names=names, open_target=tab.target)
    in_index = [tab for tab in parts.tabs if names[tab.target] == SPLIT_INDEX]
    _write_file(folder / SPLIT_INDEX, page, parts, script_src=script_src, style=style,
                before_row=_list_html(others, sizes), tabs=in_index, all_tabs=parts.tabs, names=names,
                open_target=parts.tabs[0].target)


def write_report(page: str, path, split: bool, write_file=None) -> Path:
    """Write the report ``page`` for the file ``path``: as that file
    (``write_file(page)`` when given, which returns the path, else
    :func:`meg_qc.outputs.split_reports.write_page`), or, ``split``, as the
    folder of its split form (:func:`meg_qc.outputs.split_reports.write_folder`).
    Either form replaces the other an earlier run left at that name.
    Returns the file written, or the folder's ``index.html``."""
    if split:
        return write_folder(path, lambda folder: fill_folder(page, folder))
    if write_file is None:
        return write_page(path, page)
    written = write_file(page)
    drop_other_form(written)
    return written
