"""A report as a page: the model (menu, pages, cards, keys, views) and its HTML (M3.3).

One design for every level: the top bar (the MEEGqc logo and name, what the
report is about, the switches of the page shown, the QC switch, Dashboard or
Read, light or dark, Hide grids, Plot settings, Layout, Print), the side menu
(at most two levels, made from :mod:`meg_qc.report.parts`), and the pages, each
opening with its index of subsections, then its cards. A card holds one figure
(or text) per key (a recording, a channel type, a GQI attempt: the top bar's
switches choose the key shown) and per view (the buttons above it choose the
view); the page script (:file:`assets/`) draws a figure only when it is shown.

Every figure's spec is a JSON element of its own, parsed when first drawn; what
several specs hold (the helmet, the head, a spectrum's frequencies) is a shared
resource held once. The page is one file (plotly.js, the typefaces, the style
and the script inside), or a folder of pages, one per menu entry, sharing one
plotly.js, one style sheet with the typefaces and one script.
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from meg_qc.plotting.payload_json import payload_text
from meg_qc.report import palette
from meg_qc.report.info import meegqc_version
from meg_qc.report.parts import BY_ID

E = html.escape
ASSETS = Path(__file__).resolve().parent / "assets"
#: The page script, in the order its parts are put together.
SCRIPTS = ("core.js", "kinds.js", "layout.js", "page.js")
#: The typefaces a page holds: (family, weight, file).
FACES = (("Inter", 400, "Inter-Regular.ttf"), ("Inter", 600, "Inter-SemiBold.ttf"),
         ("JetBrains Mono NL", 400, "JetBrainsMonoNL-Regular.ttf"))
FONTS = Path(__file__).resolve().parents[1] / "miscellaneous" / "GUI" / "assets" / "fonts"
LOGO = Path(__file__).resolve().parents[1] / "miscellaneous" / "GUI" / "assets" / "macos" / "AppIcon128.png"


# ----------------------------------------------------------------------------------- the model

@dataclass
class Key:
    """One switch state of a card: the recording, channel type and GQI attempt it is for (None: any), its
    figures by view (spec ids, several side by side), its HTML by view (``htmls``: a view made of a table), or its
    HTML, and a label (shown with MAG and GRAD)."""

    rec: Optional[str] = None
    type: Optional[str] = None
    attempt: Optional[str] = None
    views: Dict[str, List[str]] = field(default_factory=dict)
    html: str = ""
    label: str = ""
    notes: Dict[str, str] = field(default_factory=dict)
    htmls: Dict[str, str] = field(default_factory=dict)


@dataclass
class Card:
    """A card of a page: one part's figure or text (see the module's text)."""

    id: str
    title: str
    part: str
    keys: List[Key]
    views: Sequence[Tuple[str, str]] = ()
    width: str = "full"
    help: Optional[str] = None
    sub: str = ""
    unit: str = ""
    empty: str = ""
    qa_only: bool = False
    view_label: str = "View"
    #: The values a card's figures can show, one choice away (``(suffix, label, title)``: a key's views for the value
    #: are named ``<view>.<suffix>``, the first value's have no suffix; the card's title then says which).
    values: Sequence[Tuple[str, str, str]] = ()
    #: True for a card of what the thresholds flag inside a part that also holds QA cards (the multi-dataset report's
    #: dataset means and pooled recordings: one part, its QA and its QC cards): QC like the parts of role flag.
    flags: bool = False
    #: What the Value buttons choose (the multi-dataset report's "Groups": by dataset, or by dataset and task).
    value_label: str = "Value"

    @property
    def qc(self) -> bool:
        return self.flags or (BY_ID[self.part].qc if self.part in BY_ID else False)


@dataclass
class Section:
    """A subsection of a page: its title, its anchor and its cards (the page's index lists the subsections)."""

    title: str
    anchor: str
    cards: List[Card]
    text: str = ""


@dataclass
class Page:
    """A page of the report: its menu entry, its sections, the switches it uses, a sentence when it has no data,
    and its alerts: what a reader must know before reading its values (keys: the recording, channel type and GQI
    attempt each alert is for, shown when the top bar's switches choose them, as a card's keys are)."""

    id: str
    title: str
    lede: str
    sections: List[Section]
    uses: Sequence[str] = ()
    group: Optional[str] = None
    absent: str = ""
    qc: bool = False
    alerts: List[Key] = field(default_factory=list)


@dataclass
class Report:
    """A whole report: its kind and what it is about, the switches, the pages, the figure specs and the shared
    resources."""

    kind: str
    title: str
    about: str
    pages: List[Page] = field(default_factory=list)
    specs: Dict[str, dict] = field(default_factory=dict)
    shared: Dict[str, object] = field(default_factory=dict)
    meta: Dict[str, object] = field(default_factory=dict)
    help: Dict[str, list] = field(default_factory=dict)
    tail: List[str] = field(default_factory=list)
    note: str = ""
    _hashes: Dict[str, str] = field(default_factory=dict)

    def add(self, spec: Optional[dict]) -> Optional[str]:
        """Hold a figure spec; its shared values become the page's shared resources (one per distinct value).
        Returns the spec's id, None for no spec."""
        if spec is None:
            return None
        local = spec.pop("shared", None) or {}
        names = {name: self.share(value) for name, value in local.items()}
        if names:
            _rename_refs(spec, names)
        sid = str(len(self.specs) + 1)
        self.specs[sid] = spec
        return sid

    def share(self, value, name: Optional[str] = None) -> str:
        """A shared resource's name, ``value`` held once (by its content)."""
        text = json.dumps(value, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        if digest in self._hashes:
            return self._hashes[digest]
        rid = name or f"r{len(self.shared) + 1}"
        self.shared[rid] = value
        self._hashes[digest] = rid
        return rid


def _rename_refs(node, names: Dict[str, str]) -> None:
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref in names:
            node["$ref"] = names[ref]
        for value in node.values():
            _rename_refs(value, names)
    elif isinstance(node, list):
        for value in node:
            _rename_refs(value, names)


# ----------------------------------------------------------------------------------- pieces of HTML

ICON = {
    "style": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/></svg>',
    "large": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7"/></svg>',
    "more": '<svg viewBox="0 0 24 24" fill="currentColor"><circle cx="5" cy="12" r="1.7"/><circle cx="12" cy="12" r="1.7"/><circle cx="19" cy="12" r="1.7"/></svg>',
    "grip": '<svg viewBox="0 0 24 24" fill="currentColor"><circle cx="9" cy="6" r="1.5"/><circle cx="15" cy="6" r="1.5"/><circle cx="9" cy="12" r="1.5"/><circle cx="15" cy="12" r="1.5"/><circle cx="9" cy="18" r="1.5"/><circle cx="15" cy="18" r="1.5"/></svg>',
    "mode": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg>',
    "sliders": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/></svg>',
    "layout": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="3" width="8" height="8" rx="1.5"/><rect x="13" y="3" width="8" height="5" rx="1.5"/><rect x="13" y="10" width="8" height="11" rx="1.5"/><rect x="3" y="13" width="8" height="8" rx="1.5"/></svg>',
    "menu": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 7h16M4 12h16M4 17h16"/></svg>',
    "print": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M6 9V3h12v6M6 18H4v-7h16v7h-2"/><rect x="6" y="14" width="12" height="7"/></svg>',
    "grid": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/></svg>',
    "download": '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11M7 10l5 5 5-5M5 19h14"/></svg>',
}


@lru_cache(maxsize=1)
def logo_uri() -> str:
    return "data:image/png;base64," + base64.b64encode(LOGO.read_bytes()).decode("ascii")


@lru_cache(maxsize=1)
def fonts_css() -> str:
    """The typefaces as data in @font-face rules."""
    out = []
    for family, weight, name in FACES:
        data = base64.b64encode((FONTS / name).read_bytes()).decode("ascii")
        out.append(f"@font-face{{font-family:'{family}';font-style:normal;font-weight:{weight};font-display:swap;"
                   f"src:url(data:font/ttf;base64,{data}) format('truetype')}}")
    return "\n".join(out)


def ui_css() -> str:
    """The interface colors as CSS variables, per reading mode and theme."""
    out = []
    for read, modes in palette.UI.items():
        for mode, tokens in modes.items():
            sel = f':root[data-mode="{mode}"][data-read="{read}"]'
            out.append(sel + "{" + ";".join(f"--{k.replace('_', '-')}:{v}" for k, v in tokens.items()) + "}")
    return "\n".join(out)


@lru_cache(maxsize=1)
def style_text() -> str:
    return ui_css() + "\n" + (ASSETS / "report.css").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def script_text() -> str:
    return "\n".join((ASSETS / name).read_text(encoding="utf-8") for name in SCRIPTS)


def _attrs(key: Key) -> str:
    out = ""
    for name in ("rec", "type", "attempt"):
        value = getattr(key, name)
        if value:
            out += f' data-{name}="{E(str(value))}"'
    return out


def card_html(card: Card) -> str:
    qc = ' data-qc="1"' if card.qc else ""
    qa = ' data-qa-only="1"' if card.qa_only else ""
    views = _views_of(card)
    keys = [_key_html(key) for key in card.keys]
    empty = f' data-empty="{E(card.empty)}"' if card.empty else ""
    help_ = (f'<details class="figure-help" data-explanation="{E(card.help)}"><summary>How to read this</summary>'
             '</details>' if card.help else "")
    sub = f'<p class="card-sub">{card.sub}</p>' if card.sub else ""
    first_view = f' data-view="{E(views[0][0])}"' if views else ""
    first_view += ' data-figvalue=""' if card.values else ""
    return (f'<article class="card" id="card-{E(card.id)}" data-card="{E(card.id)}" data-part="{E(card.part)}" '
            f'data-w="{card.width}"{first_view}{qc}{qa}>'
            f'<div class="card-head"><div class="card-titles"><div class="fig-no"></div><h3 class="card-title">'
            f'{E(card.title)}{_chips(card)}</h3></div><div class="card-icons">'
            f'{_card_icons(any(key.views for key in card.keys))}</div></div>{sub}{_view_bar(views, card.view_label)}'
            f'{_value_bar(card.values, card.value_label)}'
            f'<div class="keys"{empty}>{"".join(keys)}</div>{help_}'
            '<div class="resize-grip" aria-hidden="true" title="Resize: drag"></div></article>')


def _views_of(card: Card):
    """The card's views (view, label) some key has a figure for, in the card's order."""
    return [v for v in card.views if any(v[0] in key.views or v[0] in key.htmls for key in card.keys)]


def _chips(card: Card) -> str:
    """The chips beside a card's title: its unit, and QC on a card of what the thresholds flag."""
    chips = ""
    if card.unit:
        chips += f'<span class="chip unit">{E(card.unit)}</span>'
    if card.qc:
        chips += '<span class="chip qc" title="What the thresholds flag: hidden when QC is off">QC</span>'
    return chips


def _card_icons(has_plot: bool) -> str:
    """A card's corner icons: Style, Download and Open large (a card with a figure), the card menu and the grip."""
    icons = ""
    if has_plot:
        icons += f'<button type="button" class="icon-btn" data-style aria-label="Style" title="Style">{ICON["style"]}</button>'
        icons += (f'<button type="button" class="icon-btn" data-download aria-haspopup="menu" aria-label="Download the '
                  f'figure as an image" title="Download">{ICON["download"]}</button>')
        icons += (f'<button type="button" class="icon-btn" data-large aria-label="Open large" title="Open large">'
                  f'{ICON["large"]}</button>')
    icons += (f'<button type="button" class="icon-btn" data-card-menu aria-label="Card layout" title="Card layout">'
              f'{ICON["more"]}</button>')
    icons += (f'<button type="button" class="icon-btn grip-drag" draggable="true" '
              f'aria-label="Move the card: drag it, or Alt and an arrow key" title="Move">{ICON["grip"]}</button>')
    return icons


def _view_bar(views, label: str = "View") -> str:
    """The card's view buttons when it has more than one view ("" otherwise), under ``label``; a view of what the
    thresholds flag (a third item True) is tagged QC: hidden with QC off, the card then showing its first other
    view."""
    if len(views) <= 1:
        return ""
    buttons = "".join(f'<button type="button" role="radio" data-view="{E(v[0])}"'
                      f'{_QC_ATTR if len(v) > 2 and v[2] else ""}>{E(v[1])}</button>' for v in views)
    return (f'<div class="vbar"><span class="ctl-label">{E(label)}</span><div class="seg" role="radiogroup" '
            f'aria-label="{E(label)}">{buttons}</div></div>')


def _value_bar(values, label: str = "Value") -> str:
    """The card's Value buttons (the values its figures can show: :attr:`Card.values`, under ``label``), each with the
    card's title for it; "" for a card of one value."""
    if len(values) <= 1:
        return ""
    buttons = "".join(f'<button type="button" role="radio" data-figvalue="{E(v[0])}" data-title="{E(v[2])}">{E(v[1])}'
                      '</button>' for v in values)
    return (f'<div class="vbar"><span class="ctl-label">{E(label)}</span><div class="seg" role="radiogroup" '
            f'aria-label="{E(label)}">{buttons}</div></div>')


_QC_ATTR = ' data-qc="1"'


def _key_html(key: Key) -> str:
    """One key of a card: its figures by view (each with its note), or its HTML."""
    inner = "".join(_view_html(view, sids, key.notes.get(view)) for view, sids in key.views.items()) \
        if key.views else ("" if key.htmls else key.html)
    inner += "".join(f'<div class="vplot vhtml" data-v="{E(view)}">{body}</div>' for view, body in key.htmls.items())
    label = f'<div class="key-label">{E(key.label)}</div>' if key.label else ""
    return f'<div class="key"{_attrs(key)}>{label}{inner}</div>'


def _view_html(view: str, sids: List[str], note: Optional[str]) -> str:
    """One view of a key: a cell per figure, and its note."""
    cells = "".join(f'<div class="vcell"><div class="plot" data-spec="{sid}"></div>'
                    f'<div class="ctl-rows"></div></div>' for sid in sids)
    note = f'<p class="note">{note}</p>' if note else ""
    return (f'<div class="vplot{" multi" if len(sids) > 1 else ""}" data-v="{E(view)}" '
            f'data-n="{len(sids)}">{cells}{note}</div>')


def page_html(page: Page, number: str) -> str:
    sections = [s for s in page.sections if s.cards]
    body = "".join(_section_html(s) for s in sections)
    absent = f'<div class="absent">{page.absent}</div>' if page.absent else ""
    qc = ' data-qc-page="1"' if page.qc else ""
    return (f'<section class="page" id="page-{E(page.id)}" data-title="{E(page.title)}" data-no="{number}" '
            f'data-uses="{",".join(page.uses)}"{qc} hidden>'
            f'<header class="page-head"><div class="eyebrow">{E(page.group or "")}</div>'
            f'<h1 class="page-title">{E(page.title)}</h1><p class="lede">{page.lede}</p></header>{absent}'
            f'{_alerts_html(page.alerts)}{_page_index(sections)}'
            '<div class="hidden-bar" hidden><span>Hidden cards:</span> <span class="hidden-list"></span></div>'
            f'{body}</section>')


def _alerts_html(alerts: List[Key]) -> str:
    """A page's alerts, each shown when the switches choose its recording, type and attempt ("" for none)."""
    if not alerts:
        return ""
    items = "".join(f'<div class="alert"{_attrs(a)} role="note"><span class="alert-mark" aria-hidden="true">!</span>'
                    f'<div class="alert-body">{a.html}</div></div>' for a in alerts)
    return f'<div class="alerts">{items}</div>'


def _page_index(sections: List[Section]) -> str:
    """The links to a page's sections when it has more than one ("" otherwise); a section of QC cards only is tagged
    QC (hidden with QC off, as its section)."""
    if len(sections) <= 1:
        return ""
    links = "".join(f'<a href="#{E(s.anchor)}" data-anchor="{E(s.anchor)}"{_section_qc(s)}>{E(s.title)}</a>'
                    for s in sections)
    return f'<nav class="page-index" aria-label="On this page">{links}</nav>'


def _section_qc(s: Section) -> str:
    """The QC tag of a section whose cards are all QC (its QC results): the QC switch hides the whole section."""
    return _QC_ATTR if s.cards and all(c.qc for c in s.cards) else ""


def _section_html(s: Section) -> str:
    """A section's heading (and text) and its grid of cards."""
    text = f'<p>{s.text}</p>' if s.text else ""
    qc = _section_qc(s)
    return (f'<div class="section-head" id="{E(s.anchor)}"{qc}><h2>{E(s.title)}</h2>{text}</div>'
            f'<div class="grid"{qc}>{"".join(card_html(c) for c in s.cards)}</div>')


def menu_html(report: Report, link_of=None) -> str:
    """The side menu: the entries in order, the groups (Measures, About this report) as their second level."""
    link_of = link_of or (lambda pid, anchor=None: f"#{anchor or pid}")
    out = ['<nav class="menu" aria-label="Report menu"><ul>']
    group_open = None
    for page in report.pages:
        if page.group != group_open:
            if group_open:
                out.append("</ul></li>")
            if page.group:
                out.append(f'<li class="menu-group"><button type="button" aria-expanded="true">{E(page.group)}</button><ul>')
            group_open = page.group
        out.append(_menu_entry(page, link_of))
    if group_open:
        out.append("</ul></li>")
    out.append("</ul></nav>")
    return "".join(out)


def _menu_entry(page: Page, link_of) -> str:
    """A page's menu entry (dimmed and tagged without data, hidden with QC off for a QC page), About's sections
    under it."""
    cls = [c for c, on in (("dim", bool(page.absent)), ("qc-only", page.qc)) if on]
    # the absent sentence, without the notes that may follow it
    title = f' title="{E(re.sub("<[^>]+>", "", page.absent.split("<div", 1)[0]))}"' if page.absent else ""
    tag = '<span class="tag">no data</span>' if page.absent else ""
    out = (f'<li class="{" ".join(cls)}"><a href="{link_of(page.id)}" data-page="{E(page.id)}"{title}>'
           f'{E(page.title)}{tag}</a>')
    subs = [s for s in page.sections if s.cards] if page.id == "about" else []
    if len(subs) > 1:
        out += '<ul class="sub">' + "".join(
            f'<li><a href="{link_of(page.id, s.anchor)}" data-page="about" data-anchor="{E(s.anchor)}">'
            f'{E(s.title)}</a></li>' for s in subs) + "</ul>"
    return out + "</li>"


#: More choices than this are one dropdown (a pick), never a row of buttons: the page's rule
#: (assets/layout.js, ``L.MAX_BUTTONS``; a shorter row becomes one where it does not fit).
MAX_BUTTONS = 12


def pick_html(label: str, current: str) -> str:
    """The dropdown a row of choices is when it does not fit as buttons (the page's pick, assets/page.js): the
    previous choice, the current one (whole; it opens the list) and the next."""
    step = ('<button type="button" class="pick-step" data-step="{s}" aria-label="{w}: {label}" title="{w}">'
            '</button>')
    return ('<div class="pick">' + step.format(s=-1, w="Previous", label=E(label))
            + f'<button type="button" class="pick-btn" aria-haspopup="listbox" aria-expanded="false">{E(current)}</button>'
            + step.format(s=1, w="Next", label=E(label)) + '</div>')


def switches_html(meta: dict) -> str:
    """The top bar's switches: each a row of buttons, or a pick for more than :data:`MAX_BUTTONS` choices (its
    buttons kept, hidden: they are the choices)."""
    out = []
    for sw in meta.get("switches", []):
        buttons = "".join(f'<button type="button" role="radio" data-value="{E(str(v))}">{E(label)}</button>'
                          for v, label in sw["options"])
        many = len(sw["options"]) > MAX_BUTTONS
        out.append(f'<div class="switch-wrap" data-switch-wrap="{E(sw["id"])}"><span class="switch-label">'
                   f'{E(sw["label"])}</span><div class="seg{" folded" if many else ""}" role="radiogroup" '
                   f'aria-label="{E(sw["label"])}" data-switch="{E(sw["id"])}">{buttons}</div>'
                   + (pick_html(sw["label"], sw["options"][0][1]) if many else "") + '</div>')
    return "".join(out)


def _brand_version() -> str:
    """The version of MEEGqc that wrote the report, beside its name in the brand ("" when the version is not known)."""
    version = meegqc_version()
    return f' <span class="brand-version">{E(version)}</span>' if version and version != "unknown" else ""


def topbar_html(report: Report) -> str:
    qc = ('<button type="button" class="tool qc-switch" data-qc-toggle aria-pressed="true" '
          'title="Show or hide what the thresholds flag (QC): thresholds, flagged channels and epochs, noise and '
          'correlation marks, the quality index"><span class="dot" aria-hidden="true"></span>QC</button>')
    return (
        '<header class="topbar"><div class="brandline" aria-hidden="true"></div><div class="topbar-row">'
        f'<button type="button" class="tool icon menu-btn" data-menu-toggle aria-label="Show or hide the menu">{ICON["menu"]}</button>'
        f'<a class="brand" href="#about" title="About this report"><img class="logo" src="{logo_uri()}" alt="MEEGqc logo">'
        f'<span class="brand-text"><span class="brand-name">MEEGqc{_brand_version()}</span>'
        f'<span class="brand-kind">{E(report.title)}</span></span></a>'
        f'<div class="report-about">{E(report.about)}</div>'
        f'<div class="switches">{switches_html(report.meta)}</div>'
        '<div class="tools">' + qc +
        '<div class="seg reading" role="radiogroup" aria-label="Reading mode"><button type="button" role="radio" '
        'data-reading="dash">Dashboard</button><button type="button" role="radio" data-reading="read">Read</button></div>'
        f'<button type="button" class="tool icon" data-mode-toggle aria-label="Light or dark">{ICON["mode"]}</button>'
        f'<button type="button" class="tool icon" data-grids-toggle aria-pressed="false" aria-label="Hide grids" '
        f'title="Hide grids">{ICON["grid"]}</button>'
        f'<button type="button" class="tool" data-drawer-open aria-haspopup="dialog">{ICON["sliders"]}<span>Plot settings</span></button>'
        f'<button type="button" class="tool icon" data-layout-menu aria-haspopup="menu" aria-label="Layout" title="Layout">{ICON["layout"]}</button>'
        f'<button type="button" class="tool icon" data-print aria-label="Print (in Read mode)" title="Print">{ICON["print"]}</button>'
        '</div></div></header>')


_DRAWER = (
    '<div class="drawer" id="drawer" hidden aria-hidden="true"><div class="drawer-scrim" data-drawer-close></div>'
    '<div class="drawer-panel" role="dialog" aria-label="Plot settings"><div class="drawer-title"><h2>Plot settings</h2>'
    '<button type="button" class="icon-btn" data-drawer-close aria-label="Close">&#x2715;</button></div>'
    '<label class="switch-label" for="drawer-palette">Colors</label><select id="drawer-palette"></select>'
    '<p class="note">A display choice set here applies to every figure of a kind; a figure\'s own later choice wins. '
    'Choose the kind of figure, then a value.</p>'
    '<label class="switch-label" for="drawer-scope">Figures</label><select id="drawer-scope"></select>'
    '<div id="drawer-body"></div></div></div>')
_LAYOUT_MENU = (
    '<template id="layout-menu"><div class="popover menu-pop" role="menu"><div class="pop-title">Layout</div>'
    '<button type="button" role="menuitem" data-preset="dashboard">Dashboard: as built</button>'
    '<button type="button" role="menuitem" data-preset="read">Read: every figure full width</button>'
    '<button type="button" role="menuitem" data-preset="compare">Compare: figures side by side</button>'
    '<div class="pop-sep"></div><button type="button" role="menuitem" data-layout-export>Save the layout as a file</button>'
    '<button type="button" role="menuitem" data-layout-import>Open a layout file</button>'
    '<button type="button" role="menuitem" data-layout-reset>Reset the layout</button>'
    '<p class="pop-note">Drag a card by its grip (or Alt and an arrow key), its lower right corner to resize it; the '
    'card menu sets its width, hides it or opens it large. Remembered for every report of this kind.</p></div></template>')


def head_script() -> str:
    """Sets the theme and the reading mode before the first paint (the reader's last, else the system's theme
    and Dashboard)."""
    return ("(function(){var d=document.documentElement;try{var p=JSON.parse(localStorage.getItem('meegqc-report-prefs')||'{}');"
            "d.dataset.mode=p.mode||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');"
            "d.dataset.read=p.read?'read':'dash';d.dataset.palette=p.palette||'" + palette.DEFAULT_PALETTE + "';}"
            "catch(e){d.dataset.mode='light';d.dataset.read='dash';}})();")


def ascii_html(text: str) -> str:
    """HTML text with every character beyond ASCII as its character reference (``&#181;``): a page made of ASCII
    pieces is ASCII, which Python holds at one byte a character (one character beyond ASCII and a page of
    hundreds of megabytes takes two or four). Only for markup: an element's text in a script is read as it is
    (its JSON uses JSON's escapes, :func:`_json`)."""
    return text if text.isascii() else text.encode("ascii", "xmlcharrefreplace").decode("ascii")


def document(report: Report, pages: Sequence[Page], *, plotly: str, style: str, script: str, link_of=None,
             entry: Optional[str] = None) -> str:
    """The HTML of a page holding ``pages`` (all of them in the one-file form); ``plotly``, ``style`` and
    ``script`` the elements that load them (inline or by file). ASCII: its markup by :func:`ascii_html`, its
    JSON by JSON's escapes."""
    numbers = {p.id: str(i + 1) for i, p in enumerate(report.pages)}
    body = ascii_html("".join(page_html(p, numbers[p.id]) for p in pages))
    specs, shared = _figures_html(report, pages)
    meta = dict(report.meta, kind=report.kind, entry=entry, pages=[p.id for p in report.pages],
                files={p.id: (link_of(p.id) if link_of else None) for p in report.pages})
    helps = _helps_of(report, pages)
    note = ascii_html(f'<div class="parts-note">{report.note}</div>') if report.note else ""
    return (
        '<!doctype html>\n<html lang="en" data-mode="light" data-read="dash" data-palette="today"><head>'
        '<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<meta name="generator" content="MEEGqc">'
        f'<title>{ascii_html(E(report.title))}: {ascii_html(E(report.about))}</title><script>{head_script()}</script>'
        f'{style}</head><body>'
        f'{ascii_html(topbar_html(report))}<div class="shell">{ascii_html(menu_html(report, link_of))}<main>{note}{body}'
        '</main></div>'
        f'{_DRAWER}{_LAYOUT_MENU}'
        '<div class="large" id="large" hidden><div class="large-body"><button type="button" class="tool large-close">'
        'Close</button></div></div><input type="file" id="layout-file" accept="application/json,.json" hidden>'
        '<div class="toast" id="toast" role="status" hidden></div>'
        f'<script type="application/json" id="report-meta">{_json(meta)}</script>'
        f'<script type="application/json" id="report-colors">{_json(palette.page_json())}</script>'
        f'<script type="application/json" id="help-texts">{_json(helps)}</script>'
        f'{specs}{shared}{"".join(report.tail)}{plotly}{script}</body></html>')


def _figures_html(report: Report, pages: Sequence[Page]) -> Tuple[str, str]:
    """The figures the pages show and the shared resources they name, each in its own JSON element."""
    used = _used_specs(pages)
    specs = "".join(f'<script type="application/json" id="s-{sid}">{_json(report.specs[sid])}</script>'
                    for sid in sorted(used, key=int))
    refs = _refs_of([report.specs[s] for s in used])
    shared = "".join(f'<script type="application/json" id="r-{E(rid)}">{_json(report.shared[rid])}</script>'
                     for rid in sorted(refs) if rid in report.shared)
    return specs, shared


def _helps_of(report: Report, pages: Sequence[Page]) -> dict:
    """The explanations the pages' cards name (How to read this)."""
    help_ids = sorted({c.help for p in pages for s in p.sections for c in s.cards if c.help})
    return {h: report.help[h] for h in help_ids if h in report.help}


def _json(value) -> str:
    return payload_text(value).replace("</", "<\\/")


def _used_specs(pages: Sequence[Page]) -> List[str]:
    out = []
    for p in pages:
        for s in p.sections:
            for c in s.cards:
                for k in c.keys:
                    for sids in k.views.values():
                        out += sids
    return list(dict.fromkeys(out))


def _refs_of(specs) -> set:
    found = set()

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("$ref"), str):
                found.add(node["$ref"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    for s in specs:
        walk(s)
    return found


def one_file(report: Report) -> str:
    from meg_qc.plotting.plotly_bundle import plotly_js_html

    style = f"<style>{fonts_css()}\n{style_text()}</style>"
    script = f"<script>{script_text()}</script>"
    return document(report, report.pages, plotly=plotly_js_html(), style=style, script=script)


#: The split form's shared files (meg_qc.outputs.split_reports knows their names).
def asset_names() -> Tuple[str, str]:
    from meg_qc.report.info import meegqc_version

    version = re.sub(r"[^0-9A-Za-z.+-]", "", meegqc_version()) or "0"
    return f"meegqc-report-{version}.css", f"meegqc-report-{version}.js"


def folder_pages(report: Report) -> Dict[str, str]:
    """The split form: {file name: text}: ``index.html`` the Overview, ``NN-<entry>.html`` every other entry,
    plotly.js, the style sheet (with the typefaces) and the script once."""
    from meg_qc.plotting.plotly_bundle import plotly_js_file

    css_name, js_name = asset_names()
    plotly_name, plotly_text = plotly_js_file()
    first = "overview" if any(p.id == "overview" for p in report.pages) else report.pages[0].id
    files = {}
    n = 0
    for p in report.pages:
        if p.id == first:
            files[p.id] = "index.html"
        else:
            n += 1
            files[p.id] = f"{n:02d}-{p.id}.html"

    def link_of(pid, anchor=None):
        return f"{files[pid]}#{anchor or pid}"

    out = {plotly_name: plotly_text, css_name: fonts_css() + "\n" + style_text(), js_name: script_text()}
    for p in report.pages:
        out[files[p.id]] = document(report, [p], plotly=f'<script src="{plotly_name}"></script>',
                                    style=f'<link rel="stylesheet" href="{css_name}">',
                                    script=f'<script src="{js_name}"></script>', link_of=link_of, entry=p.id)
    return out


__all__ = ["ASSETS", "Card", "Key", "MAX_BUTTONS", "Page", "Report", "Section", "asset_names", "card_html", "document",
           "folder_pages", "fonts_css", "logo_uri", "one_file", "page_html", "pick_html", "script_text", "style_text"]
