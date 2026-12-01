"""The style element of a split report's pages (the report option
``split_output``, :mod:`meg_qc.plotting.report_split`), made from the page's
own styles.

Each page of a split report's folder holds the page's styles and one more
style element, the folder's own (:func:`folder_style`): the tab buttons of
the tabs another file holds are links (``a.tab-link``) styled by the page's
own tab-button rule (each kind of page styles them its own way), and the
folder's links to its other files (the index's list of the pages, a tab
page's Index, Previous and Next, in ``nav.split-nav``) are in the page's own
colors (M3.1g): the color of its open tab's button, in its tab buttons'
weight, and on hover its tab buttons' text color, underlined. Without them a
browser draws those links in its default blue, underlined.
"""
from __future__ import annotations

import re

#: The folder's own style element: a tab of another file, the list of the
#: files, the links to the other pages.
_STYLE = """\
  <style>
    a.tab-link {{ display: inline-block; text-decoration: none; }}
    .split-nav {{ margin: 12px 0 4px; font-size: 14px; line-height: 1.5; }}
    .split-nav ul {{ margin: 6px 0 0 18px; padding: 0; }}
{tab_style}
{nav_style}
  </style>
"""


def folder_style(page: str) -> str:
    """The style element a split report's pages add to the page's styles."""
    head = page[:page.index("</head>")]
    return _STYLE.format(tab_style=_tab_style(head), nav_style=_nav_style(head))


def _tab_style(head: str) -> str:
    """The page's own style of its tab buttons, given to the links of the
    tabs another file holds."""
    rules = re.findall(r"\n( *)\.tab-btn \{([^}]*)\}", head)
    return "\n".join(f"{indent}a.tab-link {{{body}}}" for indent, body in rules)


def _nav_style(head: str) -> str:
    """The page's own colors for the folder's links; none where the page
    styles no tab button."""
    accent, text = _declared(head, ".tab-btn.active", "background"), _declared(head, ".tab-btn", "color")
    weight = _declared(head, ".tab-btn", "font-weight") or "normal"
    rules = [f"    .split-nav a {{ color: {accent}; font-weight: {weight}; text-decoration: none; }}" if accent else "",
             f"    .split-nav a:hover {{ color: {text}; text-decoration: underline; }}" if text else ""]
    return "\n".join(rule for rule in rules if rule)


def _declared(head: str, selector: str, prop: str) -> str:
    """The value the page's first rule for ``selector`` gives ``prop`` ("" when none)."""
    rule = re.search(r"\n *" + re.escape(selector) + r" \{([^}]*)\}", head)
    value = re.search(r"(?<![-\w])" + re.escape(prop) + r"\s*:\s*([^;}]+);", rule.group(1)) if rule else None
    return value.group(1).strip() if value else ""
