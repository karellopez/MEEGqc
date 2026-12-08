"""The top bar's switches scale to real data (M3.3c2, A15): a switch with more choices than buttons can show is one
pick (a dropdown: the previous choice, the current one whole, the next; its list searched), written so by the page
(meg_qc/report/page.py) and made the same by the page's script for any row that does not fit
(meg_qc/report/assets/page.js; its rules in layout.js, tested in Node by tests/test_report_assets_js.py)."""
from __future__ import annotations

import re

from meg_qc.report import page


def _meta(n: int, label: str = "Run") -> dict:
    return {"switches": [{"id": "run", "label": label,
                          "options": [[f"{k:02d}", f"{k:02d}"] for k in range(1, n + 1)]}]}


def test_a_switch_with_few_choices_stays_a_row_of_buttons():
    html = page.switches_html(_meta(2))
    assert '<div class="seg" role="radiogroup" aria-label="Run" data-switch="run">' in html
    assert html.count('role="radio"') == 2
    assert "pick" not in html


def test_a_switch_with_more_choices_than_buttons_can_show_is_one_pick_its_buttons_kept():
    html = page.switches_html(_meta(page.MAX_BUTTONS + 48))
    assert 'class="seg folded"' in html, "the buttons hidden"
    assert html.count('role="radio"') == page.MAX_BUTTONS + 48, "every choice kept: they are the pick's choices"
    pick = re.search(r'<div class="pick">(.*?)</div>', html).group(1)
    assert re.findall(r'class="(pick-[a-z]+)"', pick) == ["pick-step", "pick-btn", "pick-step"]
    assert 'aria-label="Previous: Run"' in pick and 'aria-label="Next: Run"' in pick
    assert '<button type="button" class="pick-btn" aria-haspopup="listbox" aria-expanded="false">01</button>' in pick
    assert html.index('data-switch="run"') < html.index('class="pick"'), "the pick follows its buttons"


def test_the_last_row_of_buttons_and_the_first_pick_are_the_rule_s():
    assert "pick" not in page.switches_html(_meta(page.MAX_BUTTONS))
    assert "pick" in page.switches_html(_meta(page.MAX_BUTTONS + 1))
    assert re.search(r"L\.MAX_BUTTONS = (\d+);", (page.ASSETS / "layout.js").read_text()).group(1) == str(
        page.MAX_BUTTONS), "the page's script folds by the same number"


def test_a_pick_names_its_choice_as_written():
    html = page.pick_html('Task <"a">', "rest & <b>")
    assert "Previous: Task &lt;&quot;a&quot;&gt;" in html and ">rest &amp; &lt;b&gt;</button>" in html


def test_the_old_fold_menu_is_gone_and_the_pick_is_styled():
    css = (page.ASSETS / "report.css").read_text()
    script = (page.ASSETS / "page.js").read_text()
    assert "fold-btn" not in css + script and "shouldFold" not in (page.ASSETS / "layout.js").read_text()
    for rule in (".pick ", ".pick-btn ", ".pick-step ", ".pick-pop ", ".pick-search ", ".pick-list ", ".pick-opt "):
        assert rule in css, rule
    assert not re.search(r"text-overflow\s*:", css), "never a cut choice"
