"""M3.2a: every figure of a subject QA report has its "How to read this" line.

``assert_explained(pages)`` reads each subject report page given: every figure
block holds exactly one line, after the figure, naming an explanation the
module holds for the subject level, and the page holds the texts of the
explanations its lines use, once. The real-data tests call it on every subject
page they build."""
from __future__ import annotations

import json
import re
from pathlib import Path

from meg_qc.plotting.explanations import EXPLANATIONS

_CARD = re.compile(r"<div class='figure-card'>")
_LINE = re.compile(r"<details class='figure-help' data-explanation='([^']+)'><summary>How to read this</summary>"
                   r"</details></div>")
_ELEMENT = re.compile(r"<script id='[^']+' class='figure-help-texts' type='application/json'>(.*?)</script>", re.S)


def assert_explained(pages) -> int:
    """Check every page of ``pages`` (paths of subject report pages); returns the number of figures checked."""
    checked = 0
    for path in pages:
        page = Path(path).read_text(encoding="utf-8")
        starts = [m.start() for m in _CARD.finditer(page)] + [len(page)]
        assert len(starts) - 1 == page.count("class='js-lazy-plot'"), f"{path}: a figure outside a figure block"
        used = []
        for start, end in zip(starts, starts[1:]):
            block = page[start:end]
            lines = _LINE.findall(block)
            assert len(lines) == 1, f"{path}: a figure block with {len(lines)} help lines"
            assert block.index("class='plot-controls'></div></div>") < block.index("<details class='figure-help'"), \
                f"{path}: a help line not under its figure"
            assert "subject" in EXPLANATIONS[lines[0]].levels, f"{path}: {lines[0]}"
            used.append(lines[0])
        if used:
            (element,) = _ELEMENT.findall(page)
            assert list(json.loads(element.replace("<\\/", "</"))) == list(dict.fromkeys(used)), path
        checked += len(used)
    return checked
