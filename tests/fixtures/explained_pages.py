"""Reading a subject or a dataset report as the page holds it (M3.3), and the
check that every figure of it has its "How to read this" line (M3.2a).

:func:`read_report` reads a report (its one file, or the folder of its pages): the figure specs, the shared resources, the report's switches
(``report-meta``), the explanations it holds (``help-texts``), and its pages
with their cards (the part each draws, its explanation and its figures by
switch state). :func:`assert_explained` checks every page given: each card
holding a figure names one explanation the module holds for the report's level
(``subject`` or ``dataset``, the report's kind), every figure spec naming an
explanation names one of that level, and the page holds the texts of the
explanations its cards use, each with its four parts. The real-data tests call
it on every report they build.
"""

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from meg_qc.plotting.explanations import EXPLANATIONS, PARTS

_JSON = re.compile(r'<script type="application/json" id="([^"]+)">(.*?)</script>', re.S)
_PAGE = re.compile(r'<section class="page" id="page-([^"]+)"[^>]*data-title="([^"]*)" data-no="(\d+)"[^>]*>')
_CARD = re.compile(r'<article class="card" id="card-([^"]+)" data-card="[^"]+" data-part="([^"]+)"([^>]*)>')
_HELP = re.compile(r'<details class="figure-help" data-explanation="([^"]+)">')
_KEY = re.compile(r'<div class="key"([^>]*)>')
_SPEC = re.compile(r'data-spec="(\d+)"')


@dataclass
class CardRead:
    id: str
    part: str
    page: str
    qc: bool
    help: str = ""
    specs: List[str] = field(default_factory=list)
    keys: List[Dict[str, str]] = field(default_factory=list)
    html: str = ""


@dataclass
class ReportRead:
    specs: Dict[str, dict] = field(default_factory=dict)
    shared: Dict[str, object] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    help: Dict[str, list] = field(default_factory=dict)
    pages: List[str] = field(default_factory=list)
    titles: Dict[str, str] = field(default_factory=dict)
    cards: List[CardRead] = field(default_factory=list)
    texts: Dict[str, str] = field(default_factory=dict)

    def card(self, card_id: str) -> CardRead:
        (found,) = [c for c in self.cards if c.id == card_id]
        return found

    def cards_of(self, part: str) -> List[CardRead]:
        return [c for c in self.cards if c.part == part]

    def resolved(self, sid: str) -> dict:
        """A spec with its shared resources put back (``{"$ref": name}`` replaced or merged), as the page does."""
        def walk(node):
            if isinstance(node, dict):
                if "$ref" in node and isinstance(node["$ref"], str):
                    value = self.shared[node["$ref"]]
                    rest = {k: walk(v) for k, v in node.items() if k != "$ref"}
                    return {**value, **rest} if isinstance(value, dict) else value
                return {k: walk(v) for k, v in node.items()}
            if isinstance(node, list):
                return [walk(v) for v in node]
            return node
        return walk(self.specs[sid])


def _json(text: str):
    return json.loads(text.replace("<\\/", "</"))


def _texts(path: Path) -> Dict[str, str]:
    if path.is_dir():
        return {p.name: p.read_text(encoding="utf-8") for p in sorted(path.glob("*.html"))}
    return {path.name: path.read_text(encoding="utf-8")}


def read_report(path) -> ReportRead:
    """A subject report (its file, or its folder of pages) as its pages hold it, the pages in the menu's order
    (their numbers: a folder's files are named by page, its index the entry page)."""
    out = ReportRead()
    numbers = {}
    for name, text in _texts(Path(path)).items():
        out.texts[name] = text
        for ident, body in _JSON.findall(text):
            if ident.startswith("s-"):
                out.specs[ident[2:]] = _json(body)
            elif ident.startswith("r-"):
                out.shared[html.unescape(ident[2:])] = _json(body)
            elif ident == "report-meta":
                out.meta = _json(body)
            elif ident == "help-texts":
                out.help.update(_json(body))
        starts = [(m.start(), m.group(1), html.unescape(m.group(2)), int(m.group(3))) for m in _PAGE.finditer(text)]
        for k, (start, page, title, number) in enumerate(starts):
            end = starts[k + 1][0] if k + 1 < len(starts) else text.find("</main>", start)
            out.pages.append(page)
            numbers[page] = number
            out.titles[page] = title
            body = text[start:end]
            cards = list(_CARD.finditer(body))
            for j, m in enumerate(cards):
                stop = cards[j + 1].start() if j + 1 < len(cards) else len(body)
                block = body[m.start():stop]
                helps = _HELP.findall(block)
                keys = [dict(re.findall(r'data-([a-z]+)="([^"]*)"', attrs)) for attrs in _KEY.findall(block)]
                out.cards.append(CardRead(m.group(1), m.group(2), page, 'data-qc="1"' in m.group(3),
                                          helps[0] if helps else "", _SPEC.findall(block), keys, block))
    out.pages.sort(key=numbers.get)
    return out


def assert_explained(pages) -> int:
    """Check every report of ``pages`` (paths of subject or dataset reports: files or folders); returns the number
    of figures checked."""
    checked = 0
    for path in pages:
        report = read_report(path)
        assert report.pages, f"{path}: no page"
        level = report.meta.get("kind") or "subject"
        used = []
        for card in report.cards:
            helps = _HELP.findall(card.html)
            assert len(helps) <= 1, f"{path}: card {card.id} has {len(helps)} help lines"
            if card.specs:
                assert helps, f"{path}: card {card.id} draws a figure without a help line"
            if helps:
                assert level in EXPLANATIONS[helps[0]].levels, f"{path}: {helps[0]}"
                used.append(helps[0])
            for sid in card.specs:
                named = report.specs[sid].get("help")
                assert named is None or level in EXPLANATIONS[named].levels, f"{path}: spec {sid}: {named}"
            checked += len(card.specs)
        assert set(report.help) == set(used), f"{path}: the page holds {sorted(report.help)}, its cards use " \
                                               f"{sorted(set(used))}"
        for ident, parts in report.help.items():
            e = EXPLANATIONS[ident]
            assert parts == [[heading, getattr(e, name)] for name, heading in PARTS], f"{path}: {ident}"
    return checked
