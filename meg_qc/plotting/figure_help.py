"""The "How to read this" line under a report's figures (M3.2).

Under a figure that has an explanation (:mod:`meg_qc.plotting.explanations`),
every report page (subject, dataset QA and QC, multi-dataset QA and QC) shows
one element, the same at the three levels: a native ``<details>`` whose
``<summary>`` reads "How to read this" and which unfolds into the
explanation's four parts, each under its heading. It is collapsed until the
reader opens it, with the keyboard as with the mouse, and a screen reader
announces it as what it is. :func:`help_html` writes it, for every level's
figure block; a figure without an explanation gets nothing.

Where the texts are kept. Written into the page under every figure, the four
parts (1.3 kB a figure on average, 0.7 to 2.3 kB) would add more than 1 % of
some report kinds (measured in step 3.2a on the full data of M3.1: a dataset
QC page 4.3 to 5.4 %, the multi-dataset QC page 3.7 %, CamCAN's dataset QA
page 1.6 %; a subject report 0.03 to 0.06 %), so a page holds each
explanation it uses once, in a JSON element of class
``figure-help-texts`` (:func:`element_html`, written first with the Plot
settings panel's element; a file of a split report holds the explanations
its own lines use: :func:`element_for`), and the page's script
(:data:`FIGURE_HELP_JS`) puts each figure's parts into its ``<details>`` when
the page opens, as text (never as markup). A page whose figures have no
explanation holds no element, no script and no style for it (:func:`used`),
so it is the page it was.
"""
from __future__ import annotations

import html
import json
import re
from typing import Dict, Iterable, List, Optional

from meg_qc.plotting.explanations import PARTS, explanation
from meg_qc.plotting.payload_json import payload_text

#: The class of the page's element holding the explanations its figures use.
ELEMENT_CLASS = "figure-help-texts"
#: What the line under a figure says.
SUMMARY = "How to read this"

#: The explanations the figures of the page being built use, in the order
#: they first appear (:func:`start`, called with every page's start).
_used: Dict[str, None] = {}
#: A page's element of explanations: its id and its JSON.
_ELEMENT = re.compile(r"<script id='([^']+)' class='figure-help-texts' type='application/json'>(.*?)</script>", re.S)
#: A help line: the explanation it names.
_LINE = re.compile(r"<details class='figure-help' data-explanation='([^']+)'>")


def start() -> None:
    """Start a page: no explanation used yet."""
    _used.clear()


def used() -> List[str]:
    """The ids of the explanations the page's figures use, in their order."""
    return list(_used)


def note(ids: Iterable[str]) -> None:
    """Count ``ids`` as used on the page (a part of the page built in a
    process of its own: :mod:`meg_qc.plotting.tab_processes`)."""
    _used.update(dict.fromkeys(ids))


def help_html(explanation_id: Optional[str]) -> str:
    """The "How to read this" line of a figure whose explanation is
    ``explanation_id``: collapsed, its parts filled in by the page's script
    from the page's element; '' for a figure without one. An id the
    explanations do not hold raises KeyError: a figure never points at
    nothing."""
    if not explanation_id:
        return ""
    explanation(explanation_id)
    _used[explanation_id] = None
    return (f"<details class='figure-help' data-explanation='{html.escape(explanation_id, quote=True)}'>"
            f"<summary>{SUMMARY}</summary></details>")


def element_html(prefix: str) -> str:
    """The page's element of the explanations its figures use: each one's
    parts as [heading, text] pairs, by id; '' when none is used."""
    if not _used:
        return ""
    texts = {ident: [[heading, getattr(explanation(ident), field)] for field, heading in PARTS] for ident in _used}
    return _element(f"{prefix}-figure-help", texts)


def _element(element_id: str, texts: dict) -> str:
    body = payload_text(texts).replace("</", "<\\/")
    return f"<script id='{element_id}' class='{ELEMENT_CLASS}' type='application/json'>{body}</script>"


def lines_in(page: str, start: int, end: int) -> List[str]:
    """The explanations the help lines of ``page[start:end]`` name."""
    return [found.group(1) for found in _LINE.finditer(page, start, end)]


def element_for(part: str, used: Iterable[str]) -> str:
    """``part`` of a page, its element of explanations holding only those in
    ``used`` (in the element's order), or without it when none is: a file of
    a split report holds what its own figures' lines need
    (:mod:`meg_qc.plotting.report_split`)."""
    found = _ELEMENT.search(part)
    if found is None:
        return part
    used = set(used)
    texts = {ident: parts for ident, parts in json.loads(found.group(2)).items() if ident in used}
    element = _element(found.group(1), texts) if texts else ""
    return part[:found.start()] + element + part[found.end():]


#: The style of the line and its parts, in the page's own fonts and colors
#: (inherited); one rule set for every page. Put in a page that has help lines.
FIGURE_HELP_CSS = """\
    details.figure-help {
      margin: 6px 2px 10px;
      font-size: 13px;
      line-height: 1.45;
      color: inherit;
    }
    details.figure-help > summary {
      cursor: pointer;
      font-weight: 600;
    }
    details.figure-help h5 {
      margin: 8px 0 2px;
      font-size: 13px;
      font-weight: 700;
    }
    details.figure-help p {
      margin: 0 0 4px;
    }"""

#: Script putting each figure's explanation into its "How to read this" line
#: when the page opens: a heading and a paragraph per part, as text, from the
#: page's element (:func:`element_html`). Put in a page that has help lines.
FIGURE_HELP_JS = """\

      (function fillFigureHelp() {
        const listed = document.querySelector("script.figure-help-texts[type='application/json']");
        let texts = {};
        try {
          texts = listed ? JSON.parse(listed.textContent) : {};
        } catch (err) {
          texts = {};
        }
        document.querySelectorAll('details.figure-help[data-explanation]').forEach((el) => {
          const parts = texts[el.dataset.explanation];
          if (!Array.isArray(parts) || el.querySelector('h5')) {
            return;
          }
          parts.forEach(([heading, text]) => {
            const h = document.createElement('h5');
            h.textContent = heading;
            const p = document.createElement('p');
            p.textContent = text;
            el.appendChild(h);
            el.appendChild(p);
          });
        });
      })();"""


def page_css() -> str:
    """The style a page needs for its help lines ('' when it has none)."""
    return f"\n{FIGURE_HELP_CSS}" if _used else ""


def page_js() -> str:
    """The script a page needs for its help lines ('' when it has none)."""
    return FIGURE_HELP_JS if _used else ""
