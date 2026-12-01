"""The installed plotly's plotly.js, as every report page holds it.

Every MEEGqc report page (subject, dataset QA and QC, multi-dataset QA and
QC) holds the plotly.js of the installed plotly in a script element of its
own: the plotly.js the installed plotly makes its figures for, so the page
draws them as they were made, without a network connection (an archived
report, an offline computer, a clinic's network). Before M3.1d the
dataset-level pages loaded plotly.js 2.35.2 from cdn.plot.ly.
"""

import re
from functools import lru_cache
from typing import Tuple

from plotly.offline import get_plotlyjs, get_plotlyjs_version


@lru_cache(maxsize=1)
def plotly_js_html() -> str:
    """The installed plotly's plotly.js in a script element. A closing tag
    inside the bundle is escaped, or it would end the element, and so is
    each of its few characters beyond ASCII (as JavaScript's \\u escapes;
    in plotly.js 4.1.1, 25 characters in its regular expressions): one would
    make Python hold the whole page, hundreds of megabytes, at two bytes a
    character instead of one."""
    return f"<script>{_bundle()}</script>"


def plotly_js_file() -> Tuple[str, str]:
    """The installed plotly's plotly.js as a file of a split report's folder
    (:mod:`meg_qc.plotting.report_split`): its name, ``plotly-<version>.min.js``,
    and its text, the same as a page holds in its script element."""
    return f"plotly-{get_plotlyjs_version()}.min.js", _bundle()


@lru_cache(maxsize=1)
def _bundle() -> str:
    """plotly.js with its closing tags and characters beyond ASCII escaped."""
    return re.sub(r"[^\x00-\x7f]", _escaped, get_plotlyjs().replace("</", "<\\/"))


def _escaped(character) -> str:
    """A character (a match) as JavaScript's \\u escapes of its UTF-16 code units."""
    units = character.group().encode("utf-16-be")
    return "".join(f"\\u{units[k:k + 2].hex()}" for k in range(0, len(units), 2))
